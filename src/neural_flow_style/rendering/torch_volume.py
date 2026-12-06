"""Standalone source-semantic TNST absorption renderer, not an execution profile."""
from __future__ import annotations

from numbers import Real

import numpy as np
import torch

from neural_flow_style.rendering.source_camera import rotate


def render(density: torch.Tensor, transmit: float,
           view: tuple[float, float] | list[float] | None = None) -> torch.Tensor:
    """Return normalized grayscale RGB; clamp density before the camera only."""
    if (density.ndim != 5 or density.shape[:2] != (1, 1) or min(density.shape[2:]) < 1
            or density.dtype not in (torch.float32, torch.float64) or not torch.isfinite(density).all()):
        raise ValueError('Finite single-frame N1DHW float32/float64 density required')
    if (isinstance(transmit, (bool, np.bool_)) or not isinstance(transmit, Real)
            or not np.isfinite(transmit) or transmit < 0):
        raise ValueError('Finite nonnegative scalar extinction required')
    if view is not None and (not isinstance(view, (list, tuple)) or len(view) != 2):
        raise ValueError('Camera view must be a pair of finite scalar angles or None')
    working = density.clamp_min(0)
    if view is not None:
        working = rotate(working, *view)
    working = working.flip(2)
    image = (working * torch.exp(-transmit * working.cumsum(2))).sum(2)
    return (image / image.amax().clamp_min(1e-12)).expand(-1, 3, -1, -1)
