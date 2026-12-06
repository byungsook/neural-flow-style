"""ENST perspective frustum sampling and a differentiable absorption proxy.

Physical scene XYZ is mapped to imported CZYX density with its reversed Y.
Voxel values live at cell centers, with border extension inside the volume and
zero density outside. This proxy is distinct from a scattering-renderer VJP.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

import torch
from torch import nn
from torch.nn import functional as F

from neural_flow_style.optimization.enst import _field


def contrast_cdf(image, bins=256):
    """Equation 7 with a linear soft histogram, omitting exactly black pixels.

Bin membership is piecewise constant, while bin weights, their cumulative sums
and the sampled CDF remain differentiable. The bin count and interpolation are
declared choices where the paper does not prescribe an approximation.
"""
    if (image.ndim != 4 or image.shape[1] != 1 or type(bins) is not int or bins < 2
            or not bool(torch.isfinite(image).all()) or bool((image < 0).any()) or bool((image > 1).any())):
        raise ValueError('Finite N1HW grayscale in [0,1] and at least two bins required')
    # Float32 atomic histogram sums made repeatable images yield materially
    # different tiny parameter gradients after Adam. Float64 bin weights and
    # CDF arithmetic keep native recovery within its existing tolerance.
    values = image.flatten(1).double()
    occupied = (values > 0).to(values.dtype)
    coordinate = values * (bins - 1)
    low = coordinate.floor().to(torch.int64).clamp(0, bins - 2)
    fraction = coordinate - low
    histogram = values.new_zeros((values.shape[0], bins))
    histogram = histogram.scatter_add(1, low, (1 - fraction) * occupied)
    histogram = histogram.scatter_add(1, low + 1, fraction * occupied)
    counts = occupied.sum(1, keepdim=True).clamp_min(1)
    cdf = histogram.cumsum(1) / counts
    sampled = cdf.gather(1, low) * (1 - fraction) + cdf.gather(1, low + 1) * fraction
    return (values * sampled).to(image.dtype).reshape_as(image)


def camera_basis(camera):
    origin, target, up = (torch.tensor(camera[key], dtype=torch.float64) for key in ('origin', 'target', 'up'))
    if any(value.shape != (3,) or not bool(torch.isfinite(value).all()) for value in (origin, target, up)):
        raise ValueError('Finite camera origin/target/up XYZ required')
    forward = target - origin
    right = torch.linalg.cross(forward, up)
    if float(forward.norm()) <= 1e-12 or float(right.norm()) <= 1e-12:
        raise ValueError('Nondegenerate camera basis required')
    forward, right = forward / forward.norm(), right / right.norm()
    return origin, forward, right, torch.linalg.cross(right, forward)


def projected_resolution(shape_zyx, extent_xyz, camera, aspect):
    """Pixel count at the closest AABB plane, measured in native voxel cells."""
    origin, forward, right, up = camera_basis(camera)
    extent = torch.tensor(extent_xyz, dtype=torch.float64)
    if extent.shape != (3,) or not bool(torch.isfinite(extent).all()) or bool((extent <= 0).any()) or aspect <= 0:
        raise ValueError('Positive finite extent and film aspect required')
    corners = torch.tensor(list(itertools.product(*((0., float(size)) for size in extent))), dtype=torch.float64)
    closest = float(((corners - origin) @ forward).min())
    if closest <= 0:
        raise ValueError('Camera must lie before the volume bounding planes')
    if camera.get('projection') == 'perspective':
        fov = camera['fov_x']
        if not math.isfinite(fov) or not 0 < fov < 180:
            raise ValueError('Perspective horizontal FOV must be in (0,180) degrees')
        width_world = 2 * closest * math.tan(math.radians(fov) / 2)
    elif camera.get('projection') == 'orthographic':
        width_world = 2 * camera['half_width']
    else:
        raise ValueError('Explicit perspective or orthographic projection required')
    spacing = extent / torch.tensor(tuple(reversed(shape_zyx)), dtype=torch.float64)
    horizontal = float((right.abs() / spacing).sum())
    vertical = float((up.abs() / spacing).sum())
    # Use one conservative pixel density and retain the actual film aspect.
    # Separate X/Y rounding would change camera rays at an oblique orientation.
    ratio = Fraction(aspect).limit_denominator(4096)
    width = max(ratio.numerator * 2, math.ceil(width_world * max(horizontal, vertical) - 1e-9))
    multiple = math.ceil(width / ratio.numerator)
    width, height = ratio.numerator * multiple, ratio.denominator * multiple
    return height, width


def frustum_grid(shape_zyx, extent_xyz, camera, resolution_hw, samples=None, *, dtype=torch.float32, device=None):
    """Return pullback grid, voxel-length quadrature weights and volume mask."""
    origin, forward, right, up = camera_basis(camera)
    extent = torch.tensor(extent_xyz, dtype=torch.float64)
    if extent.shape != (3,) or bool((extent <= 0).any()) or not bool(torch.isfinite(extent).all()):
        raise ValueError('Positive finite XYZ volume extent required')
    if len(shape_zyx) != 3 or min(shape_zyx) < 2 or len(resolution_hw) != 2 or min(resolution_hw) < 2:
        raise ValueError('Nondegenerate grid and film dimensions required')
    height, width = resolution_hw
    corners = torch.tensor(list(itertools.product(*((0., float(size)) for size in extent))), dtype=torch.float64)
    depths = (corners - origin) @ forward
    near, far = float(depths.min()), float(depths.max())
    if near <= 0 or far <= near:
        raise ValueError('Camera must lie before nondegenerate volume depth planes')
    minimum_spacing = float((extent / torch.tensor(tuple(reversed(shape_zyx)))).min())
    samples = max(2, math.ceil((far - near) / minimum_spacing - 1e-9)) if samples is None else samples
    if type(samples) is not int or samples < 2:
        raise ValueError('At least two depth samples required')
    origin, forward, right, up, extent = (item.to(device=device) for item in (origin, forward, right, up, extent))
    vertical = 1 - 2 * (torch.arange(height, dtype=torch.float64, device=device) + .5) / height
    horizontal = 2 * (torch.arange(width, dtype=torch.float64, device=device) + .5) / width - 1
    yy, xx = torch.meshgrid(vertical, horizontal, indexing='ij')
    if camera.get('projection') == 'perspective':
        fov = camera['fov_x']
        if not math.isfinite(fov) or not 0 < fov < 180:
            raise ValueError('Valid horizontal perspective FOV required')
        half_width = math.tan(math.radians(fov) / 2)
        directions = forward + right * (xx * half_width)[..., None] + up * (yy * half_width * height / width)[..., None]
        origins = origin.expand(height, width, 3)
    elif camera.get('projection') == 'orthographic':
        half_width = camera['half_width']
        if not math.isfinite(half_width) or half_width <= 0:
            raise ValueError('Positive finite orthographic half width required')
        origins = origin + right * (xx * half_width)[..., None] + up * (yy * half_width * height / width)[..., None]
        directions = forward.expand(height, width, 3)
    else:
        raise ValueError('Explicit perspective or orthographic projection required')
    depth = near + (torch.arange(samples, dtype=torch.float64, device=device) + .5) * (far - near) / samples
    points = origins[None] + depth[:, None, None, None] * directions[None]
    mask = ((points >= 0) & (points <= extent)).all(-1)
    # Match the imported density layout and cell centers used by grid volumes.
    cells = points / extent * torch.tensor(tuple(reversed(shape_zyx)), device=device) - .5
    cells[..., 1] = shape_zyx[1] - 1 - cells[..., 1]
    grid = 2 * cells / torch.tensor(tuple(size - 1 for size in reversed(shape_zyx)), device=device) - 1
    lengths = directions.norm(dim=-1) * ((far - near) / samples / minimum_spacing)
    return grid[None].to(dtype), lengths[None, None, None].to(dtype), mask[None, None].to(dtype)


class ENSTRenderer(nn.Module):
    def __init__(self, shape_zyx, extent_xyz, camera, *, aspect=1., resolution_hw=None,
                 samples=None, absorption=.1, feature_scale=2, contrast=True, bins=256, dtype=torch.float32, device=None):
        super().__init__()
        if not math.isfinite(absorption) or absorption <= 0 or type(feature_scale) is not int or feature_scale < 1:
            raise ValueError('Positive absorption and integer feature scale required')
        resolution_hw = projected_resolution(shape_zyx, extent_xyz, camera, aspect) if resolution_hw is None else tuple(resolution_hw)
        grid, lengths, mask = frustum_grid(shape_zyx, extent_xyz, camera, resolution_hw, samples, dtype=dtype, device=device)
        self.shape_zyx = tuple(shape_zyx)
        self.absorption, self.feature_scale, self.contrast, self.bins = absorption, feature_scale, contrast, bins
        self.register_buffer('grid', grid)
        self.register_buffer('lengths', lengths)
        self.register_buffer('mask', mask)
        self.specification = {'camera': camera, 'extent_xyz': list(extent_xyz), 'shape_zyx': list(shape_zyx),
                              'resolution_hw': list(resolution_hw), 'depth_samples': grid.shape[1],
                              'absorption_per_minimum_voxel_cell': absorption, 'feature_scale': feature_scale,
                              'contrast': contrast, 'soft_cdf_bins': bins,
                              'cdf_precision': 'Float64 weights/histogram/CDF; result cast to input dtype',
                              'quadrature': 'midpoint, inclusive back-to-front transmittance',
                              'intensity': 'per-image maximum normalization',
                              'sampling': 'cell centers, border within volume, zero outside',
                              'scope': 'ENST absorption proxy; no Mitsuba scattering derivative'}

    def forward(self, density):
        _field(density, 1)
        if tuple(density.shape[2:]) != self.shape_zyx or bool((density < 0).any()):
            raise ValueError('Nonnegative density matching renderer grid required')
        sampled = F.grid_sample(density, self.grid, mode='bilinear', padding_mode='border', align_corners=True)
        optical = sampled * self.mask * self.lengths
        remaining = optical.flip(2).cumsum(2).flip(2)
        image = (optical * torch.exp(-self.absorption * remaining)).sum(2)
        maximum = image.amax(dim=(2, 3), keepdim=True)
        image = image / torch.where(maximum > 0, maximum, torch.ones_like(maximum))
        if self.contrast:
            image = contrast_cdf(image, self.bins)
        return F.interpolate(image, scale_factor=self.feature_scale, mode='bilinear', align_corners=False)


def patch_camera():
    """Unit-cube front perspective with the accepted front rig's framing margin."""
    return {'projection': 'perspective', 'origin': [.5, .5, 3.25], 'target': [.5, .5, .5], 'up': [0., 1., 0.],
            'fov_x': math.degrees(2 * math.atan(.56 / 2.25))}


def orbit_camera(camera, extent_xyz, x_degrees, y_degrees, *, aspect=1., margin=1.12):
    """Rotate a camera around its target and fit the complete volume AABB.

    The input density and predicted controls remain in the same world frame.
    Sampling this camera after prediction trains actual viewing directions;
    rotating only the network input would not check views of one styled volume.
    """
    if camera.get('projection') != 'perspective' or not all(math.isfinite(value) for value in (x_degrees, y_degrees, aspect, margin)) or aspect <= 0 or margin < 1:
        raise ValueError('Perspective orbit, finite angles, positive aspect and margin >=1 required')
    theta, phi = math.radians(x_degrees), math.radians(y_degrees)
    rx = torch.tensor([[1, 0, 0], [0, math.cos(theta), -math.sin(theta)], [0, math.sin(theta), math.cos(theta)]], dtype=torch.float64)
    ry = torch.tensor([[math.cos(phi), 0, math.sin(phi)], [0, 1, 0], [-math.sin(phi), 0, math.cos(phi)]], dtype=torch.float64)
    origin, _, _, _ = camera_basis(camera)
    target, old_up = (torch.tensor(camera[key], dtype=torch.float64) for key in ('target', 'up'))
    rotation = ry @ rx
    result = dict(camera, origin=(target + rotation @ (origin - target)).tolist(), up=(rotation @ old_up).tolist())
    origin, forward, right, up = camera_basis(result)
    extent = torch.tensor(extent_xyz, dtype=torch.float64)
    if extent.shape != (3,) or bool((extent <= 0).any()) or not bool(torch.isfinite(extent).all()):
        raise ValueError('Positive finite XYZ extent required')
    corners = torch.tensor(list(itertools.product(*((0., float(size)) for size in extent))), dtype=torch.float64)
    relative = corners - origin
    depths = relative @ forward
    if float(depths.min()) <= 0:
        raise ValueError('Orbit camera must remain before the complete volume')
    tangent = max(float(((relative @ right).abs() / depths).max()),
                  float(((relative @ up).abs() / depths).max()) * aspect) * margin
    result['fov_x'] = math.degrees(2 * math.atan(tangent))
    return result
