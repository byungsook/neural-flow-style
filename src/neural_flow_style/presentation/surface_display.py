"""Final-render filtering and boundary closure of an archived liquid field."""
from __future__ import annotations

import math

import torch

from neural_flow_style.particles.surface import surface_mesh, validate_closed


def smooth_density(density, sigma_zyx):
    """Separable Gaussian on a display copy, in ZYX voxel units.

    Replicated boundary samples preserve an inlet at the domain edge. Three
    standard deviations of support keep this small final-display filter bounded.
    This does not modify the reconstruction or its optimization derivatives.
    """
    if (len(sigma_zyx) != 3
            or any(not math.isfinite(v) or not 0 <= v <= 4 for v in sigma_zyx)):
        raise ValueError('Three finite surface smoothing sigmas in 0..4 voxel units required')
    filtered = density
    radii = [int(3 * sigma + .5) for sigma in sigma_zyx]
    for axis, (sigma, radius) in enumerate(zip(sigma_zyx, radii)):
        if not radius:
            continue
        coordinate = density.new_tensor(range(-radius, radius + 1))
        weights = torch.exp(-.5 * (coordinate / sigma).square())
        kernel_shape = [1, 1, 1, 1, 1]
        kernel_shape[axis + 2] = len(weights)
        kernel = (weights / weights.sum()).reshape(kernel_shape)
        padding = [0] * 6
        padding[2 * (2 - axis):2 * (2 - axis) + 2] = [radius, radius]
        filtered = torch.nn.functional.conv3d(
            torch.nn.functional.pad(filtered, padding, mode='replicate'), kernel)
    return filtered, radii


def display_surface(density, domain, color_rgb, isovalue, smoothing_sigma_zyx=(0., 0., 0.)):
    """Close an inlet at the domain edge using one exterior vacuum cell.

    A selectable Gaussian filters a display copy before meshing. The original
    density stays unchanged, and cell centers keep their world coordinates. The interpolated
    closure lies between the boundary cell and the exterior vacuum cell.
    This explicit display adaptation is not admitted by the optimizer's closed
    interior-surface contract, and does not qualify topology-event derivatives.
    """
    if (density.requires_grad or density.ndim != 5 or density.shape[:2] != (1, 1)
            or len(domain) != 3 or len(color_rgb) != 3
            or any(not math.isfinite(v) or v <= 0 for v in domain)
            or any(not math.isfinite(v) or not 0 <= v <= 1 for v in color_rgb)):
        raise ValueError('Detached scalar 3D field, positive domain and constant RGB in 0..1 required')
    shape = density.shape[2:]
    cell = [extent / size for extent, size in zip(domain, shape)]
    expanded_domain = [extent + 2 * spacing for extent, spacing in zip(domain, cell)]
    filtered, radii = smooth_density(density, smoothing_sigma_zyx)
    padded = torch.nn.functional.pad(filtered, (1, 1, 1, 1, 1, 1), value=0.)
    color = density.new_tensor(color_rgb)[None, :, None, None, None].expand(1, 3, *padded.shape[2:])
    node_precision = str(padded.dtype)
    precision_fallback = False
    try:
        mesh = surface_mesh(padded, color, expanded_domain, isovalue)
    except ValueError as error:
        if (padded.dtype != torch.float32
                or str(error) != 'Isosurface coincides with a grid node; choose a different isovalue'):
            raise
        # A decimal threshold can round to a float32 sample even though the
        # stored sample differs from that threshold in float64. Promote the
        # exact display samples, keeping both the density and threshold fixed.
        # True coincidences still fail the unchanged surface operator guard.
        mesh = surface_mesh(padded.double(), color.double(), expanded_domain, isovalue)
        for name in ('vertices', 'normals', 'color', 'color_grid'):
            mesh[name] = mesh[name].to(density.dtype)
        node_precision = 'torch.float64'
        precision_fallback = True
    mesh['vertices'] = mesh['vertices'] - mesh['vertices'].new_tensor(cell[::-1])
    # Constant material needs only a tiny texture, independent of the collar.
    mesh['color_grid'] = density.new_tensor(color_rgb).expand(2, 2, 2, 3).contiguous()
    closed = validate_closed(mesh)
    mesh['display_boundary'] = {
        'policy': 'One exterior vacuum cell; preserve original cell-center world coordinates',
        'padding_cells': 1, 'cell_size_zyx': cell, 'original_domain_zyx': list(domain),
        'isovalue': isovalue,
        'node_classification_precision': node_precision,
        'node_precision_fallback': precision_fallback,
        'density_filter': {
            'type': 'separable Gaussian', 'sigma_zyx_voxels': list(smoothing_sigma_zyx),
            'sigma_zyx_world': [sigma * spacing for sigma, spacing in zip(smoothing_sigma_zyx, cell)],
            'kernel_radius_cells_zyx': radii, 'truncate': 3., 'boundary': 'replicate',
            'scope': 'Display copy only; archived field and particle controls are unchanged',
        },
        'closed_mesh': closed, 'render_only': True, 'gradients_qualified': False,
    }
    return mesh
