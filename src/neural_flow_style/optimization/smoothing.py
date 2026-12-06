"""Source-aligned Gaussian filtering in Torch with explicit layout and axis order."""
from __future__ import annotations

import math

import torch


def reflection_indices(size: int, offset: int, device: torch.device) -> torch.Tensor:
    if type(size) is not int or size < 1 or type(offset) is not int:
        raise ValueError('Positive integer size and integer offset required')
    positions = (torch.arange(size, device=device) + offset).remainder(2 * size)
    return torch.where(positions < size, positions, 2 * size - 1 - positions)


def gaussian_axes(field: torch.Tensor, sigma: float, axes: tuple[int, ...]) -> torch.Tensor:
    if (field.ndim < 1 or any(size < 1 for size in field.shape)
            or field.dtype not in (torch.float32, torch.float64) or not torch.isfinite(field).all()
            or not isinstance(sigma, (int, float)) or isinstance(sigma, bool) or not math.isfinite(sigma)
            or len(set(axes)) != len(axes) or any(type(axis) is not int or not 0 <= axis < field.ndim for axis in axes)):
        raise ValueError('Finite float32/float64 array, finite sigma and unique valid axes required')
    if sigma <= 1e-15 or not axes:
        return field
    radius = int(4 * sigma + 0.5)
    weights = [math.exp(-0.5 * (offset / sigma) ** 2) for offset in range(-radius, radius + 1)]
    normalization = sum(weights)
    result = field
    for axis in axes:
        accumulated = torch.zeros_like(result, dtype=torch.float64)
        for offset, weight in zip(range(-radius, radius + 1), weights):
            indices = reflection_indices(result.shape[axis], offset, result.device)
            values = result.index_select(axis, indices).to(torch.float64)
            accumulated = accumulated + values * (weight / normalization)
        result = accumulated.to(field.dtype)
    return result


def smooth_gradient(field: torch.Tensor, sigma: float) -> torch.Tensor:
    if field.ndim != 5 or field.shape[0] != 1:
        raise ValueError('One NCDHW gradient frame required; frames are not filtered together')
    return gaussian_axes(field, sigma, (0, 2, 3, 4, 1))


def smooth_masks(densities: torch.Tensor, sigma: float) -> torch.Tensor:
    if densities.ndim != 4:
        raise ValueError('Complete FDHW scalar-density sequence required for mask construction')
    return gaussian_axes(densities, sigma, (0, 1, 2, 3))


def smooth_mask_frames(densities: list[torch.Tensor], sigma: float, device: str) -> list[torch.Tensor]:
    """Identical frame-first filtering while retaining only one GPU frame at a time."""
    if not math.isfinite(sigma):
        raise ValueError('Finite sigma required')
    if sigma <= 1e-15:
        return list(densities)
    radius = int(4 * sigma + .5)
    offsets = range(-radius, radius + 1)
    weights = [math.exp(-.5 * (offset / sigma) ** 2) for offset in offsets]
    normalization = sum(weights)
    indices = [reflection_indices(len(densities), offset, torch.device('cpu')).tolist() for offset in offsets]
    result = []
    for frame in range(len(densities)):
        accumulated = torch.zeros_like(densities[frame][0, 0], device=device, dtype=torch.float64)
        for rows, weight in zip(indices, weights):
            value = densities[rows[frame]][0, 0].to(device=device, dtype=torch.float64)
            accumulated = accumulated + value * (weight / normalization)
        temporal = accumulated.to(densities[frame].dtype)
        result.append(gaussian_axes(temporal, sigma, (0, 1, 2)).cpu()[None, None])
    return result
