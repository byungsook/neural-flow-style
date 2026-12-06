"""Carried scalar coverage on fixed liquid geometry; no foam-fluid dynamics."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as functional

from neural_flow_style.particles.reconstruction import particle_to_grid
from neural_flow_style.particles.surface import surface_mesh, validate_closed


def smooth(value):
    kernel = value.new_tensor([1., 3., 1.])
    kernel = torch.einsum('i,j,k->ijk', kernel, kernel, kernel)
    # Coverage is a linear carried attribute for frozen occupancy. TF32's
    # input rounding breaks that correspondence in the normalized surface
    # lookup; retain float32 arithmetic in both numerator and denominator.
    with torch.backends.cudnn.flags(allow_tf32=False):
        return functional.conv3d(value, (kernel / kernel.sum())[None, None], padding=1)


def occupancy(positions, metadata, chunk=16384):
    """Bounded SPH accumulation, retaining every source particle and sample."""
    options = {key: tuple(metadata[key]) if key in ('domain', 'resolution') else metadata[key]
               for key in ('domain', 'resolution', 'radius', 'neighbors')}
    value = positions.new_zeros((1, 1, *metadata['resolution']))
    for start in range(0, len(positions), chunk):
        value += particle_to_grid(positions[start:start + chunk][None],
            rest_density=metadata['rest_density'], **options) / metadata['rest_density']
    return smooth(value)


def coverage_grid(positions, coverage, metadata, density, chunk=16384):
    """Smooth numerator and denominator alike; interior coverage stays 0–1."""
    if coverage.shape != (len(positions), 1) or not torch.isfinite(coverage).all():
        raise ValueError('One finite foam coverage per stable particle ID required')
    if bool((coverage < 0).any()) or bool((coverage > 1).any()):
        raise ValueError('Foam coverage must be in 0–1')
    options = {key: tuple(metadata[key]) if key in ('domain', 'resolution') else metadata[key]
               for key in ('domain', 'resolution', 'radius', 'neighbors')}
    numerator = positions.new_zeros((1, 1, *metadata['resolution']))
    for start in range(0, len(positions), chunk):
        numerator = numerator + particle_to_grid(positions[start:start + chunk][None],
            attributes=coverage[start:start + chunk][None], **options)
    numerator = smooth(numerator)
    return torch.where(density > 1e-8, numerator / density.clamp_min(1e-8), numerator).clamp(0, 1)


def fixed_surface(positions, metadata, isovalue=.350123):
    if positions.requires_grad:
        raise ValueError('Foam coverage keeps primary liquid positions fixed')
    density = occupancy(positions, metadata)
    # Classify the exact accumulated samples in float64. This preserves the
    # decimal threshold without creating a float32 node-coincidence exception.
    field = density.to(torch.float64)
    mesh = surface_mesh(field, torch.zeros_like(field).expand(-1, 3, -1, -1, -1), metadata['domain'], isovalue)
    closed = validate_closed(mesh)
    for key in ('vertices', 'normals', 'color', 'color_grid'):
        mesh[key] = mesh[key].to(positions.dtype)
    return density, mesh, closed


def texture_grid(value):
    """N1ZYX/Y-down cells to Mitsuba ZYX1/Y-up volume storage."""
    return value[0].flip(2).movedim(0, -1).contiguous()


def srgb_image(radiance, exposure_ev=0.):
    value = radiance.clamp_min(0) * 2 ** exposure_ev
    encoded = torch.where(value <= .0031308, value * 12.92,
        1.055 * value.clamp_min(.0031308).pow(1 / 2.4) - .055)
    return encoded.clamp(0, 1).permute(2, 0, 1)[None]


def proxy_radiance(coverage, prepared):
    """Known-camera first-hit interpolation between two calibrated films.

    This is a Torch appearance proxy, not a path-tracer derivative. Surface
    geometry, first-hit locations and neighbor weights are fixed.
    """
    neighbors, weights = prepared['neighbors'], prepared['weights']
    alpha = (coverage[neighbors, 0] * weights).sum(-1)
    water, foam, pixels = prepared['water'], prepared['foam'], prepared['pixels']
    flat = water.reshape(-1, 3)
    values = flat[pixels] + alpha[:, None] * (foam.reshape(-1, 3)[pixels] - flat[pixels])
    radiance = flat.index_copy(0, pixels, values).reshape_as(water)
    return radiance, alpha


def prepare_neighbors(positions, hit_zyx, pixel_indices, radius, count=16):
    """Frozen local interpolation; source IDs/rows remain unchanged."""
    from scipy.spatial import cKDTree
    distance, indices = cKDTree(positions).query(hit_zyx, k=min(count, len(positions)), workers=8)
    if distance.ndim == 1:
        distance, indices = distance[:, None], indices[:, None]
    weights = np.exp(-np.square(distance / max(radius * 2, 1e-6)))
    weights /= weights.sum(-1, keepdims=True).clip(1e-30)
    return {'pixels': np.asarray(pixel_indices, dtype=np.int64),
        'neighbors': indices.astype(np.int64), 'weights': weights.astype(np.float32)}
