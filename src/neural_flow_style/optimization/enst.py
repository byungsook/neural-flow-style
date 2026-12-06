"""Experimental ENST controls from Aurand et al. (2022), Sections 3.1-3.3.

Fields use [1,C,Z,Y,X]. Displacements use XYZ voxel cells, not velocities per
second. Transport samples at grid + control; temporal alignment samples at
grid - simulation motion. Border extension is an explicit adaptation. These
operators do not qualify a complete paper reproduction or renderer derivative.
"""
from __future__ import annotations

import math

import torch

from neural_flow_style.transport.primitives import advect


def _field(value: torch.Tensor, channels: int | None = None) -> None:
    if (value.ndim != 5 or value.shape[0] != 1 or min(value.shape[2:]) < 2
            or value.shape[1] < 1 or (channels is not None and value.shape[1] != channels)
            or value.dtype not in (torch.float32, torch.float64) or not torch.isfinite(value).all()):
        raise ValueError('Finite floating [1,C,Z,Y,X] field with spatial dimensions >=2 required')


def _paired(field: torch.Tensor, control: torch.Tensor, channels: int) -> None:
    _field(field)
    _field(control, channels)
    if (field.shape[2:] != control.shape[2:] or field.device != control.device
            or field.dtype != control.dtype):
        raise ValueError('Control and field must share their spatial grid, dtype and device')


def _normalized(cells: torch.Tensor) -> torch.Tensor:
    depth, height, width = cells.shape[2:]
    scale = cells.new_tensor([2 / (width - 1), 2 / (height - 1), 2 / (depth - 1)])
    return cells * scale.view(1, 3, 1, 1, 1)


def linear_transport(field: torch.Tensor, displacement_cells_xyz: torch.Tensor) -> torch.Tensor:
    """Equation 2: trilinear pullback at grid + displacement, without a potential.

    Work in voxel coordinates: a normalized-coordinate round trip changes
    integer sample positions, so even zero transport can create tiny densities
    in vacuum. Integer cell locations must preserve values and support exactly.
    """
    _paired(field, displacement_cells_xyz, 3)
    depth, height, width = field.shape[2:]
    z, y, x = torch.meshgrid(*(torch.arange(n, device=field.device, dtype=field.dtype)
                              for n in (depth, height, width)), indexing='ij')
    cells = torch.stack((x, y, z), -1)[None] + displacement_cells_xyz.movedim(1, -1)
    maximum = field.new_tensor([width - 1, height - 1, depth - 1])
    cells = torch.minimum(cells.clamp_min(0), maximum)
    lower = cells.floor().long()
    fraction = cells - lower
    flat = field.flatten(2)
    result = torch.zeros_like(field)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                index = torch.minimum(lower + lower.new_tensor([dx, dy, dz]), maximum.long())
                index = (index[..., 2] * height + index[..., 1]) * width + index[..., 0]
                sampled = flat.gather(2, index.flatten(1)[:, None].expand(-1, field.shape[1], -1)).reshape_as(field)
                weight = torch.ones_like(fraction[..., 0])
                for axis, high in enumerate((dx, dy, dz)):
                    weight = weight * (fraction[..., axis] if high else 1 - fraction[..., axis])
                result = result + sampled * weight[:, None]
    return result


def limit_displacement(control: torch.Tensor, maximum_cells: float) -> torch.Tensor:
    """Bound the XYZ vector norm, preserving its direction inside each voxel."""
    _field(control, 3)
    if not math.isfinite(maximum_cells) or maximum_cells < 0:
        raise ValueError('Nonnegative finite displacement bound in voxel cells required')
    if maximum_cells == 0:
        return control * 0
    norm = torch.linalg.vector_norm(control, dim=1, keepdim=True)
    outside = norm > maximum_cells
    denominator = torch.where(outside, norm, torch.ones_like(norm))
    factor = torch.where(outside, maximum_cells / denominator, torch.ones_like(norm))
    return control * factor


def modulate_density(density: torch.Tensor, scaling: torch.Tensor, *,
                     minimum: float = 0., maximum: float = 2.) -> torch.Tensor:
    """Equation 5: bounded density multiplication; empty source voxels stay empty."""
    _paired(density, scaling, 1)
    _field(density, 1)
    if (not math.isfinite(minimum) or not math.isfinite(maximum)
            or not 0 <= minimum < maximum or bool((density < 0).any())):
        raise ValueError('Nonnegative density and finite 0 <= minimum < maximum required')
    return density * scaling.clamp(minimum, maximum)


def sweep_indices(frame_count: int, iteration: int) -> range:
    """Algorithm 1 alternates chronological and reverse traversal by iteration."""
    if type(frame_count) is not int or frame_count < 1 or type(iteration) is not int or iteration < 0:
        raise ValueError('Positive integer frame count and nonnegative iteration required')
    return range(frame_count) if iteration % 2 == 0 else range(frame_count - 1, -1, -1)


def ema_step(current: torch.Tensor, neighbor: torch.Tensor | None,
             simulation_motion_cells_xyz: torch.Tensor | None, *, alpha: float,
             reverse: bool = False) -> torch.Tensor:
    """Equation 4: one advected neighbor, weighted by alpha (not 1-alpha).

    Supply the already updated neighbor in the current sweep. At its endpoint
    both neighbor and motion are None. Reverse uses negated forward interval
    motion, an explicit approximation rather than an exact inverse flow. A
    per-frame optimizer detaches carried state before making a new leaf tensor.
    """
    _field(current)
    if not math.isfinite(alpha) or not 0 <= alpha <= 1 or type(reverse) is not bool:
        raise ValueError('EMA alpha in [0,1] and boolean traversal direction required')
    if neighbor is None or simulation_motion_cells_xyz is None:
        if neighbor is not None or simulation_motion_cells_xyz is not None:
            raise ValueError('Sweep endpoint requires both neighbor and motion to be absent')
        return current.clone()
    _paired(current, neighbor, current.shape[1])
    _paired(current, simulation_motion_cells_xyz, 3)
    if alpha == 0:
        return current.clone()
    motion = _normalized(simulation_motion_cells_xyz)
    aligned = advect(neighbor, -motion if reverse else motion)
    return current * (1 - alpha) + aligned * alpha
