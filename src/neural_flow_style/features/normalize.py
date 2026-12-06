"""Independent Torch implementation of the pinned TNST 3D pyramid normalizer.

Used by the explicit experimental source-operator profile, not the corrected default.
See docs/TNST_OPERATOR_ALIGNMENT.md for provenance, conventions and validation scope.
"""
from __future__ import annotations

import torch
from torch.nn import functional


def public_kernel(field: torch.Tensor) -> torch.Tensor:
    powers = torch.tensor([1, 16, 36, 16, 1], dtype=torch.int64)
    products = powers[:, None, None] * powers[None, :, None] * powers[None, None, :]
    cubes = torch.arange(38, dtype=torch.int64).pow(3)
    integers = torch.searchsorted(cubes, products, right=True) - 1
    weights = integers.to(torch.float32)
    weights = weights / weights.sum()
    return weights.to(device=field.device, dtype=field.dtype)[None, None].expand(field.shape[1], 1, 5, 5, 5)


def same_padding(shape: tuple[int, int, int]) -> tuple[tuple[int, int], ...]:
    if len(shape) != 3 or any(type(size) is not int or size < 1 for size in shape):
        raise ValueError('Three positive integer spatial dimensions required')
    pairs = []
    for size in shape:
        required = ((size + 1) // 2 - 1) * 2 + 5 - size
        pairs.append((required // 2, required - required // 2))
    return tuple(pairs)


def downsample(field: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    padding = tuple(amount for pair in reversed(same_padding(tuple(field.shape[-3:]))) for amount in pair)
    return functional.conv3d(functional.pad(field, padding), kernel, stride=2, groups=field.shape[1])


def upsample(field: torch.Tensor, shape: tuple[int, int, int], kernel: torch.Tensor) -> torch.Tensor:
    padding = same_padding(shape)
    if tuple(field.shape[-3:]) != tuple((size + 1) // 2 for size in shape):
        raise ValueError('Low-resolution shape must be the SAME stride-two image of the target')
    expanded = functional.conv_transpose3d(field, kernel * 5, stride=2, groups=field.shape[1])
    selection = tuple(slice(pair[0], pair[0] + size) for pair, size in zip(padding, shape))
    return expanded[(slice(None), slice(None), *selection)]


def laplacian_normalize(field: torch.Tensor, levels: int = 3) -> torch.Tensor:
    if (type(levels) is not int or levels < 0 or field.ndim != 5 or field.shape[0] != 1
            or field.shape[1] not in (1, 3, 5) or min(field.shape[-3:]) < 1
            or field.dtype not in (torch.float32, torch.float64) or not torch.isfinite(field).all()):
        raise ValueError('Finite single-frame NCDHW float32/float64 data,1/3/5 channels and nonnegative levels required')
    if levels == 0:
        return field / field.abs().mean().clamp_min(1e-7)
    kernel = public_kernel(field)
    residuals = []
    coarse = field
    for _ in range(levels):
        low = downsample(coarse, kernel)
        residuals.append(coarse - upsample(low, tuple(coarse.shape[-3:]), kernel))
        coarse = low
    result = coarse / coarse.square().mean().sqrt().clamp_min(1e-10)
    for residual in reversed(residuals):
        result = upsample(result, tuple(residual.shape[-3:]), kernel)
        result = result + residual / residual.square().mean().sqrt().clamp_min(1e-10)
    return result
