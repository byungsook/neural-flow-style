"""Source-semantic TNST camera primitive; not integrated into execution profiles."""
from __future__ import annotations

from numbers import Real

import numpy as np
import torch

from neural_flow_style.transport.source_transport import normalized_grid, sample


def rotation_matrix(phi: float, theta: float, *, dtype: torch.dtype = torch.float32,
                    device: torch.device | str | None = None) -> torch.Tensor:
    if (any(isinstance(angle, (bool, np.bool_)) or not isinstance(angle, Real) for angle in (phi, theta))
            or not np.isfinite((phi, theta)).all() or dtype not in (torch.float32, torch.float64)):
        raise ValueError('Finite scalar camera angles and float32/float64 dtype required')
    pitch, yaw = np.asarray((phi, theta), dtype=np.float64) / 180. * np.pi
    pitch_cosine, pitch_sine = np.cos(pitch), np.sin(pitch)
    yaw_cosine, yaw_sine = np.cos(yaw), np.sin(yaw)
    pitch_matrix = np.asarray(((pitch_cosine, -pitch_sine, 0.),
                               (pitch_sine, pitch_cosine, 0.), (0., 0., 1.)))
    yaw_matrix = np.asarray(((yaw_cosine, 0., -yaw_sine),
                             (0., 1., 0.), (yaw_sine, 0., yaw_cosine)))
    return torch.as_tensor(yaw_matrix @ pitch_matrix, dtype=dtype, device=device)


def rotate(field: torch.Tensor, phi: float, theta: float) -> torch.Tensor:
    """Rotate normalized storage ZYX directly, retaining source border weights."""
    coordinates = normalized_grid(field)
    matrix = rotation_matrix(phi, theta, dtype=field.dtype, device=field.device)
    storage = coordinates.flip(-1).reshape(-1, 3).T
    transformed = (matrix @ storage).T.reshape_as(coordinates).flip(-1)
    return sample(field, transformed)
