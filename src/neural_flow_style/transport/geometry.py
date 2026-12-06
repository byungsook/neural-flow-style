"""Explicit precision adaptation: float64 camera geometry, field-dtype sampling."""
from itertools import product
from numbers import Real

import numpy as np
import torch

from neural_flow_style.rendering.source_camera import rotation_matrix
from neural_flow_style.transport.source_transport import _validate_field


CONTRACT = {
    'contract_version': 1,
    'camera_coordinates': 'float64 normalized storage ZYX matrix/grid/cell conversion',
    'boundary': 'continuous cell clipping, algebraically equivalent constant border without outside-weight cancellation',
    'weights': 'float64 geometry weights cast to input dtype before field products',
    'field_and_accumulation': 'input dtype; no full-density or image float64 promotion',
    'density_clamp': 'before rotation only',
    'normalization_floor': 1e-12,
    'historical_rounding_equivalent': False,
}


def rotate(field, phi, theta):
    _validate_field(field)
    shape = field.shape[2:]
    matrix = rotation_matrix(phi, theta, dtype=torch.float64, device=field.device)
    axes = [torch.linspace(-1, 1, size, dtype=torch.float64, device=field.device) for size in shape]
    storage = torch.stack(torch.meshgrid(*axes, indexing='ij'))
    transformed = (matrix @ storage.reshape(3, -1)).reshape_as(storage)
    extent = torch.tensor([size - 1 for size in shape], dtype=torch.float64, device=field.device).reshape(3, 1, 1, 1)
    cells = torch.minimum(((transformed + 1) * extent * .5).clamp_min(0), extent)
    lower = cells.floor().long()
    upper = torch.minimum(lower + 1, extent.long())
    fraction = cells - lower
    result = torch.zeros_like(field)
    flat = field.flatten(2)
    for corner in product((False, True), repeat=3):
        indices = [upper[axis] if high else lower[axis] for axis, high in enumerate(corner)]
        weights = [fraction[axis] if high else 1 - fraction[axis] for axis, high in enumerate(corner)]
        linear = (indices[0] * shape[1] + indices[1]) * shape[2] + indices[2]
        weight = (weights[0] * weights[1] * weights[2]).to(field.dtype)
        selected = flat.gather(2, linear.reshape(1, 1, -1).expand(1, field.shape[1], -1)).reshape_as(field)
        result = result + selected * weight[None, None]
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite sampled field')
    return result


def render(density, transmit, view=None):
    _validate_field(density)
    if density.shape[1] != 1:
        raise ValueError('Scalar density required')
    if (isinstance(transmit, (bool, np.bool_)) or not isinstance(transmit, Real)
            or not np.isfinite(transmit) or transmit < 0):
        raise ValueError('Finite nonnegative scalar extinction required')
    if view is not None and (not isinstance(view, (list, tuple)) or len(view) != 2):
        raise ValueError('A constant angle pair or None is required')
    working = density.clamp_min(0)
    if view is not None:
        working = rotate(working, *view)
    working = working.flip(2)
    image = (working * torch.exp(-transmit * working.cumsum(2))).sum(2)
    return (image / image.amax().clamp_min(1e-12)).expand(-1, 3, -1, -1)
