"""Torch adaptation of the original LNST compact particle-to-grid operators.

Positions are normalized YX/ZYX, with Y up; grids are NCHW/NCDHW, with Y down.
See resources/licenses/lnst-MIT.txt and differentiable-point-clouds-MIT.txt.
"""
from __future__ import annotations

import itertools
import math
from numbers import Real

import torch


def kernel_weight(q: torch.Tensor, support_radius: float, dimensions: int,
                  kernel: str = 'cubic') -> torch.Tensor:
    if kernel == 'linear':
        return (1 - q).clamp_min(0)
    if kernel == 'smooth':
        return (1 - q.square()).clamp_min(0)
    if kernel != 'cubic':
        raise ValueError('Supported kernels: cubic, linear, smooth')
    sigma = (40 / (7 * math.pi * support_radius ** 2) if dimensions == 2
             else 8 / (math.pi * support_radius ** 3))
    value = torch.where(q <= .5, 6 * (q ** 3 - q.square()) + 1, 2 * (1 - q) ** 3)
    return torch.where(q <= 1, value * sigma, torch.zeros_like(q))


def _geometry(positions, domain, resolution, radius, neighbors, support, clip):
    if (positions.ndim != 3 or positions.shape[-1] not in (2, 3) or positions.shape[0] < 1
            or positions.dtype not in (torch.float32, torch.float64) or not torch.isfinite(positions).all()):
        raise ValueError('Finite BND float32/float64 positions, D=2 or 3, required')
    dimensions = positions.shape[-1]
    if (len(domain) != dimensions or len(resolution) != dimensions
            or any(not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x) or x <= 0 for x in domain)
            or any(type(x) is not int or x < 2 for x in resolution)
            or not math.isfinite(radius) or radius <= 0 or not math.isfinite(support) or support <= 0
            or type(neighbors) is not int or not 0 <= neighbors <= 8 or type(clip) is not bool):
        raise ValueError('Positive domain/grid/radius/support and integer neighborhood 0..8 required')
    cells = [extent / size for extent, size in zip(domain, resolution)]
    if any(not math.isclose(cells[0], cell, rel_tol=1e-6) for cell in cells):
        raise ValueError('Original LNST reconstruction requires isotropic cells')
    physical = positions * positions.new_tensor(domain)
    if clip:
        physical = torch.minimum(physical.clamp_min(0), positions.new_tensor(domain) - 1e-6)
        valid = torch.ones(positions.shape[:2], dtype=torch.bool, device=positions.device)
    else:
        valid = ((physical >= 0) & (physical < positions.new_tensor(domain))).all(-1)
    base = torch.floor(physical / cells[0]).to(torch.int64)
    offsets = torch.tensor(list(itertools.product(range(-neighbors, neighbors + 1), repeat=dimensions)),
                           device=positions.device, dtype=torch.int64)
    indices = base[:, :, None] + offsets
    centers = (indices.to(positions.dtype) + .5) * cells[0]
    distance = torch.linalg.vector_norm(physical[:, :, None] - centers, dim=-1)
    weights = kernel_weight(distance / (radius * support), radius * support, dimensions)
    valid = valid[:, :, None] & ((indices >= 0) & (indices < positions.new_tensor(resolution))).all(-1)
    linear = indices[..., 0]
    for axis in range(1, dimensions):
        linear = linear * resolution[axis] + indices[..., axis]
    linear = linear + torch.arange(positions.shape[0], device=positions.device)[:, None, None] * math.prod(resolution)
    return linear[valid], weights[valid], valid


def _attributes(positions, values):
    if (values.ndim != 3 or values.shape[:2] != positions.shape[:2] or values.shape[-1] < 1
            or values.dtype != positions.dtype or values.device != positions.device or not torch.isfinite(values).all()):
        raise ValueError('Finite BNC attributes matching position dtype, device and particles required')


def _scatter(positions, values, domain, resolution, radius, neighbors, support, clip):
    _attributes(positions, values)
    indices, weights, valid = _geometry(positions, domain, resolution, radius, neighbors, support, clip)
    # Gather only compact cell neighborhoods, never an N-particles × full-grid array.
    updates = (values[:, :, None] * weights.new_ones(valid.shape)[..., None])[valid] * weights[:, None]
    grid = values.new_zeros((positions.shape[0] * math.prod(resolution), values.shape[-1]))
    grid = grid.index_add(0, indices, updates)
    return grid.reshape(positions.shape[0], *resolution, values.shape[-1]).movedim(-1, 1).flip(-2)


def particle_to_grid(positions: torch.Tensor, domain: tuple, resolution: tuple, radius: float,
                     rest_density: float = 1000., neighbors: int = 1, *,
                     attributes: torch.Tensor | None = None, particle_density: torch.Tensor | None = None,
                     support: float = 4., clip: bool = False) -> torch.Tensor:
    """SPH density, or mass/rho-weighted attributes, using the original cubic law.

    Invalid particles are discarded unless clip=True. Contributions outside the
    grid are discarded on both CPU and CUDA; they are never wrapped or clamped.
    """
    if not math.isfinite(rest_density) or rest_density <= 0:
        raise ValueError('Positive rest density required')
    if attributes is None:
        if particle_density is not None:
            raise ValueError('Particle density applies only to attribute reconstruction')
        values = positions.new_full((*positions.shape[:2], 1), rest_density)
    else:
        _attributes(positions, attributes)
        values = attributes
        if particle_density is not None:
            _attributes(positions, particle_density)
            if particle_density.shape[-1] != 1 or not (particle_density > 0).all():
                raise ValueError('Positive single-channel particle density required')
            values = values * rest_density / particle_density
    volume = .8 * (2 * radius) ** positions.shape[-1]
    return _scatter(positions, values * volume, domain, resolution, radius, neighbors, support, clip)


def weighted_particle_to_grid(positions: torch.Tensor, attributes: torch.Tensor, domain: tuple,
                              resolution: tuple, radius: float, neighbors: int = 1, *,
                              support: float = 4., clip: bool = False, eps: float = 1e-6) -> torch.Tensor:
    """Kernel-weighted average of signed attributes; empty cells remain zero."""
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError('Positive finite normalization epsilon required')
    numerator = _scatter(positions, attributes, domain, resolution, radius, neighbors, support, clip)
    denominator = _scatter(positions, positions.new_ones((*positions.shape[:2], 1)),
                           domain, resolution, radius, neighbors, support, clip)
    return torch.where(denominator > eps, numerator / denominator.clamp_min(eps), numerator)
