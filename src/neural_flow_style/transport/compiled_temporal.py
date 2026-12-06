"""Optional CUDA compilation of bounded, frame-ordered temporal transport.

The cell sampler and limiter match the eager source operator. Inductor fuses
float32 arithmetic, so this is an explicit adaptation, not rounding parity.
"""
from __future__ import annotations

from functools import lru_cache

import torch
from torch.nn import functional

from neural_flow_style.transport.source_transport import _sample_cells, _validate_velocity, normalized_grid

CONTRACT = {'name': 'torch-inductor-temporal-v1', 'backend': 'inductor',
            'fullgraph': True, 'dynamic': False, 'compile_threads': 8,
            'max_autotune': False, 'max_velocity': 1., 'max_field': 1e6,
            'max_axis': 4096, 'rounding': 'Compiler-fused input-dtype arithmetic'}


def _sample(field, coordinates):
    depth, height, width = field.shape[2:]
    extent = field.new_tensor((width - 1, height - 1, depth - 1))
    return _sample_cells(field, (coordinates + 1) * extent * .5)


def _core(field, velocity, coordinates):
    forward = _sample(field, coordinates - velocity.movedim(1, -1))
    backward = _sample(forward, coordinates - (-velocity).movedim(1, -1))
    corrected = forward + .5 * (field - backward)
    truncated = torch.trunc(coordinates - velocity.movedim(1, -1))
    high = functional.max_pool3d(functional.pad(field, (0, 1, 0, 1, 0, 1), value=-torch.inf), 2, stride=1)
    low = -functional.max_pool3d(functional.pad(-field, (0, 1, 0, 1, 0, 1), value=-torch.inf), 2, stride=1)
    lower, upper = _sample(low, truncated), _sample(high, truncated)
    return torch.where((corrected < lower) | (corrected > upper), forward, corrected), corrected


@lru_cache(maxsize=2)
def _grid(shape, dtype, device):
    # Construct outside compilation to retain the eager linspace coordinates.
    return normalized_grid(torch.zeros((1, 1, *shape), dtype=dtype, device=device))


@lru_cache(maxsize=1)
def _compiler():
    return torch.compile(_core, backend='inductor', fullgraph=True, dynamic=False,
                         options={'compile_threads': 8, 'max_autotune': False})


def maccormack(field: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    _validate_velocity(field, velocity)
    if (field.device.type != 'cuda' or field.requires_grad or velocity.requires_grad
            or min(field.shape[2:]) < 2 or max(field.shape[2:]) > CONTRACT['max_axis']
            or field.abs().max() > CONTRACT['max_field'] or velocity.abs().max() > CONTRACT['max_velocity']):
        raise ValueError('Compiled temporal transport requires bounded CUDA fields without autograd')
    result, corrected = _compiler()(field, velocity, _grid(tuple(field.shape[2:]), field.dtype, field.device))
    if not torch.isfinite(corrected).all() or not torch.isfinite(result).all():
        raise ValueError('Nonfinite compiled MacCormack correction/result')
    return result


def metadata():
    import triton

    return {**CONTRACT, 'torch': str(torch.__version__), 'triton': str(triton.__version__)}
