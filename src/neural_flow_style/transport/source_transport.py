"""Torch 3D transport with the public TNST normalized-coordinate limiter semantics."""
from __future__ import annotations

import torch
import torch.nn.functional as functional


def _validate_field(field: torch.Tensor) -> None:
    if (field.ndim != 5 or field.shape[0] != 1 or min(field.shape[1:]) < 1
            or field.dtype not in (torch.float32, torch.float64) or not torch.isfinite(field).all()):
        raise ValueError('Finite single-frame NCDHW float32/float64 field required')


def _validate_velocity(field: torch.Tensor, velocity: torch.Tensor) -> None:
    _validate_field(field)
    if (velocity.shape != (1, 3, *field.shape[2:]) or velocity.dtype != field.dtype
            or velocity.device != field.device or not torch.isfinite(velocity).all()):
        raise ValueError('Finite matching N3DHW velocity in normalized XYZ units required')


def normalized_grid(field: torch.Tensor) -> torch.Tensor:
    _validate_field(field)
    axes = [torch.linspace(-1, 1, size, dtype=field.dtype, device=field.device) for size in field.shape[2:]]
    depth, vertical, horizontal = torch.meshgrid(*axes, indexing='ij')
    return torch.stack((horizontal, vertical, depth), dim=-1).unsqueeze(0)


def sample(field: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    _validate_field(field)
    if (coordinates.ndim != 5 or coordinates.shape[0] != 1 or coordinates.shape[-1] != 3
            or min(coordinates.shape[1:4]) < 1 or coordinates.dtype != field.dtype
            or coordinates.device != field.device or not torch.isfinite(coordinates).all()):
        raise ValueError('Finite matching NDHW3 normalized XYZ sampling coordinates required')
    depth, height, width = field.shape[2:]
    extent = field.new_tensor((width - 1, height - 1, depth - 1))
    cell = (coordinates + 1) * extent * .5
    if not torch.isfinite(cell).all():
        raise ValueError('Sampling coordinates overflow the cell-coordinate representation')
    result = _sample_cells(field, cell)
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite sampled field')
    return result


def _sample_cells(field: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """Pure interpolation arithmetic; callers validate values before entry."""
    depth, height, width = field.shape[2:]
    extent = field.new_tensor((width - 1, height - 1, depth - 1))
    floored = cell.floor()
    lower = torch.minimum(floored.clamp_min(0), extent).long()
    upper = torch.minimum((floored + 1).clamp_min(0), extent).long()
    fraction = cell - lower.to(field.dtype)
    result = field.new_zeros((1, field.shape[1], *cell.shape[1:4]))
    flat = field.flatten(2)
    for depth_high, vertical_high, horizontal_high in (
            (False, False, False), (False, False, True), (False, True, False), (False, True, True),
            (True, False, False), (True, False, True), (True, True, False), (True, True, True)):
        horizontal_index = upper[..., 0] if horizontal_high else lower[..., 0]
        vertical_index = upper[..., 1] if vertical_high else lower[..., 1]
        depth_index = upper[..., 2] if depth_high else lower[..., 2]
        index = (depth_index * height + vertical_index) * width + horizontal_index
        selected = flat.gather(2, index.flatten(1)[:, None].expand(-1, field.shape[1], -1)).reshape_as(result)
        depth_weight = fraction[..., 2] if depth_high else 1 - fraction[..., 2]
        vertical_weight = fraction[..., 1] if vertical_high else 1 - fraction[..., 1]
        horizontal_weight = fraction[..., 0] if horizontal_high else 1 - fraction[..., 0]
        weight = depth_weight * vertical_weight * horizontal_weight
        result = result + selected * weight[:, None]
    return result


def semi_lagrangian(field: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    _validate_velocity(field, velocity)
    return sample(field, normalized_grid(field) - velocity.movedim(1, -1))


def normalized_index_bounds(field: torch.Tensor, velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_velocity(field, velocity)
    departure = normalized_grid(field) - velocity.movedim(1, -1)
    truncated = torch.trunc(departure)
    pooled_high = functional.max_pool3d(functional.pad(field, (0, 1, 0, 1, 0, 1), value=-torch.inf), 2, stride=1)
    pooled_low = -functional.max_pool3d(functional.pad(-field, (0, 1, 0, 1, 0, 1), value=-torch.inf), 2, stride=1)
    return sample(pooled_low, truncated), sample(pooled_high, truncated)


def maccormack(field: torch.Tensor, velocity: torch.Tensor, limited: bool = True) -> torch.Tensor:
    if type(limited) is not bool:
        raise ValueError('The limiter switch must be a boolean')
    forward = semi_lagrangian(field, velocity)
    backward = semi_lagrangian(forward, -velocity)
    corrected = forward + .5 * (field - backward)
    if not torch.isfinite(corrected).all():
        raise ValueError('Nonfinite MacCormack correction')
    if not limited:
        return corrected
    lower, upper = normalized_index_bounds(field, velocity)
    return torch.where((corrected < lower) | (corrected > upper), forward, corrected)
