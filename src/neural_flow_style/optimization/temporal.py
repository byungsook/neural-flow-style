"""Torch frame-ordered TNST averaging with an explicitly supplied transport operator."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

Transport = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def interval_path(source_frame: int, target_frame: int, frame_count: int) -> tuple[tuple[int, int], ...]:
    if (any(type(value) is not int for value in (source_frame, target_frame, frame_count))
            or frame_count < 1 or not 0 <= source_frame < frame_count or not 0 <= target_frame < frame_count):
        raise ValueError('Source and target must index the same nonempty frame sequence')
    if source_frame < target_frame:
        return tuple((interval, 1) for interval in range(source_frame, target_frame))
    return tuple((interval, -1) for interval in reversed(range(target_frame, source_frame)))


def ordered_average(updates: Sequence[torch.Tensor], velocities: Sequence[torch.Tensor],
                    window_size: int, transport: Transport) -> list[torch.Tensor]:
    if type(window_size) is not int or window_size < 1 or window_size % 2 != 1 or not updates or not callable(transport):
        raise ValueError('Nonempty updates, positive odd window and explicit transport callable required')
    first = updates[0]
    if first.ndim != 5 or first.shape[0] != 1 or min(first.shape[1:]) < 1 or first.dtype not in (torch.float32, torch.float64):
        raise ValueError('Single-frame NCDHW float32/float64 updates required')
    if any(value.shape != first.shape or value.dtype != first.dtype or value.device != first.device
           or not torch.isfinite(value).all() for value in updates):
        raise ValueError('Updates must be finite and share shape, dtype and device')
    if len(velocities) != len(updates) - 1:
        raise ValueError('Exactly one velocity per adjacent frame interval required')
    if any(value.shape != (1, 3, *first.shape[2:]) or value.dtype != first.dtype or value.device != first.device
           or not torch.isfinite(value).all() for value in velocities):
        raise ValueError('Finite matching N3DHW interval velocities required')
    working = list(updates)
    radius = (window_size - 1) // 2
    for target_frame in range(len(working)):
        lower, upper = max(0, target_frame - radius), min(len(working), target_frame + radius + 1)
        weight = 1 / (upper - lower)
        accumulated = working[target_frame] * weight
        for source_frame in range(lower, upper):
            if source_frame == target_frame:
                continue
            value = working[source_frame].clone()
            for interval, sign in interval_path(source_frame, target_frame, len(working)):
                value = transport(value, velocities[interval] * sign)
                if (value.shape != first.shape or value.dtype != first.dtype or value.device != first.device
                        or not torch.isfinite(value).all()):
                    raise ValueError('Transport must return a finite matching field')
            accumulated = accumulated + value * weight
        if not torch.isfinite(accumulated).all():
            raise ValueError('Nonfinite temporal average')
        working[target_frame] = accumulated
    return working
