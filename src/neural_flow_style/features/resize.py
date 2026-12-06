"""Torch implementation of the explicit skimage 0.15.0 TNST resize contract."""
from __future__ import annotations

import math

import torch

CONTRACT = 'skimage-0.15.0-order3-reflect-antialias'


def mirror_indices(indices: torch.Tensor, size: int) -> torch.Tensor:
    if type(size) is not int or size < 1:
        raise ValueError('Positive mirror-axis size required')
    if size == 1:
        return torch.zeros_like(indices)
    wrapped = indices.remainder(2 * (size - 1))
    return torch.minimum(wrapped, 2 * (size - 1) - wrapped)


def antialias(field: torch.Tensor, output_shape: tuple[int, ...]) -> torch.Tensor:
    result = field
    for axis, (original, target) in enumerate(zip(field.shape, output_shape)):
        sigma = max(0., (original / target - 1) / 2)
        if sigma <= 1e-15:
            continue
        radius = int(4 * sigma + .5)
        weights = [math.exp(-.5 * (offset / sigma) ** 2) for offset in range(-radius, radius + 1)]
        normalization = sum(weights)
        accumulated = torch.zeros_like(result, dtype=torch.float64)
        positions = torch.arange(original, device=field.device)
        for offset, weight in zip(range(-radius, radius + 1), weights):
            indices = mirror_indices(positions + offset, original)
            accumulated = accumulated + result.index_select(axis, indices).double() * (weight / normalization)
        result = accumulated.to(field.dtype)
    return result


def cubic_matrix(original: int, target: int, device: torch.device, *, spline: bool) -> torch.Tensor:
    if any(type(size) is not int or size < 1 for size in (original, target)):
        raise ValueError('Positive integer cubic-axis sizes required')
    coordinates = (torch.arange(target, dtype=torch.float64, device=device) + .5) * (original / target) - .5
    cells = coordinates.floor().long()
    indices = cells[:, None] + torch.arange(-1, 3, device=device)[None]
    distance = (coordinates[:, None] - indices).abs()
    if spline:
        weights = torch.where(distance < 1, 2 / 3 - distance.square() + .5 * distance.pow(3),
                              (2 - distance).clamp_min(0).pow(3) / 6)
    else:
        weights = torch.where(distance <= 1, 1.5 * distance.pow(3) - 2.5 * distance.square() + 1,
                              -.5 * distance.pow(3) + 2.5 * distance.square() - 4 * distance + 2)
        weights = torch.where(distance < 2, weights, 0.)
    mirrored = mirror_indices(indices, original)
    matrix = torch.zeros(target, original, dtype=torch.float64, device=device)
    for tap in range(4):
        matrix = matrix.scatter_add(1, mirrored[:, tap:tap + 1], weights[:, tap:tap + 1])
    if spline and original > 1:
        identity = torch.eye(original, dtype=torch.float64, device=device)
        equations = identity * (2 / 3)
        positions = torch.arange(original, device=device)
        for offset in (-1, 1):
            equations[positions, mirror_indices(positions + offset, original)] += 1 / 6
        matrix = torch.linalg.solve(equations.T, matrix.T).T
    return matrix


def interpolate_cubic(field: torch.Tensor, output_shape: tuple[int, ...]) -> torch.Tensor:
    if (field.ndim not in (2, 3) or len(output_shape) != field.ndim
            or any(type(size) is not int or size < 1 for size in output_shape)
            or min(field.shape) < 1 or field.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(field).all()):
        raise ValueError('Finite floating 2D/3D field and matching positive output shape required')
    planar = field.ndim == 2 or output_shape[2] == field.shape[2]
    result = field.double()
    axes = (1, 0) if planar else tuple(range(field.ndim))
    for axis in axes:
        matrix = cubic_matrix(field.shape[axis], output_shape[axis], field.device, spline=not planar)
        result = (result.movedim(axis, -1) @ matrix.T).movedim(-1, axis)
    return result


def _resize_array(field: torch.Tensor, output_shape: tuple[int, ...]) -> torch.Tensor:
    filtered = antialias(field, output_shape)
    resized = interpolate_cubic(filtered, output_shape)
    return resized.clamp(filtered.amin(), filtered.amax()).float()


def resize(field: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
    if (field.ndim not in (2, 3, 4) or field.dtype not in (torch.float32, torch.float64)
            or min(field.shape) < 1 or not torch.isfinite(field).all()
            or any(type(value) is not int or value < 1 for value in size)):
        raise ValueError('Finite floating HW/HWC/DHW/DHWC field and positive integer sizes required')
    shape = tuple(size)
    if field.ndim == 4:
        if len(shape) == 4:
            shape = shape[:-1]
        if len(shape) != 3:
            raise ValueError('DHWC volume resizing needs three spatial sizes')
    elif len(shape) == field.ndim - 1:
        shape += (field.shape[-1],)
    if len(shape) != min(field.ndim, 3):
        raise ValueError('Output dimensions must match the source resize layout')
    lower, upper = field.amin(), field.amax()
    scaled = bool(lower < -1 or upper > 1)
    if scaled and bool(lower == upper):
        raise ValueError('Historical normalization is undefined for constant inputs outside [-1,1]')
    working = (field - lower) / (upper - lower) if scaled else field
    if field.ndim == 4:
        result = torch.stack([_resize_array(working[..., channel], shape) for channel in range(field.shape[-1])], dim=-1)
    else:
        result = _resize_array(working, shape)
    result = result * (upper - lower) + lower if scaled else result
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite cubic resize result')
    return result


def resize_volume(field: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    if field.ndim != 5 or field.shape[0] != 1:
        raise ValueError('Single-frame NCDHW volume required')
    values = resize(field[0].movedim(0, -1), shape)
    return values.movedim(-1, 0)[None]
