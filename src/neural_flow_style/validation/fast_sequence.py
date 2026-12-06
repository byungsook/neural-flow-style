"""Bounded compiled-operator checks for the explicit TNST fast sequence option."""
from pathlib import Path

import torch

from neural_flow_style.features.export import digest
from neural_flow_style.transport.profiles import GEOMETRY_PRECISION_PROFILE


def validate_option(enabled, profile, device, sequence=True):
    if type(enabled) is not bool:
        raise ValueError('Fast sequence selection must be a boolean')
    if enabled and (profile != GEOMETRY_PRECISION_PROFILE or device != 'cuda' or not sequence):
        raise ValueError('--fast-sequence requires a CUDA sequence and the geometry-precision profile')


def fingerprints():
    package = Path(__file__).resolve().parents[1]
    names = ('transport/compiled_temporal.py', 'optimization/view_gradients.py', 'validation/fast_sequence.py')
    return {name: digest(package / name) for name in names}


def check_temporal():
    from neural_flow_style.optimization.temporal import ordered_average
    from neural_flow_style.transport.compiled_temporal import maccormack as compiled, metadata
    from neural_flow_style.transport.source_transport import maccormack as eager

    generator = torch.Generator().manual_seed(7309)
    fields = [torch.randn((1, 3, 8, 12, 10), generator=generator).cuda() * .02 for _ in range(3)]
    velocities = [torch.randn((1, 3, 8, 12, 10), generator=generator).cuda() * .015 for _ in range(2)]
    rows = []
    with torch.no_grad():
        for name, motion in (('zero', torch.zeros_like(velocities[0])), ('forward', velocities[0]),
                             ('reverse', -velocities[0])):
            actual, expected = compiled(fields[0], motion), eager(fields[0], motion)
            rows.append(compare(name, actual, expected))
        actual = ordered_average(fields, velocities, 3, compiled)
        expected = ordered_average(fields, velocities, 3, eager)
        rows.extend(compare(f'ordered-frame-{i}', a, b) for i, (a, b) in enumerate(zip(actual, expected)))
    return {'passed': all(row['passed'] for row in rows), 'checks': rows, 'compiler': metadata(),
            'scope': 'Bounded signed three-channel transport and frame-ordered averaging; not native run parity'}


def compare(name, actual, expected):
    difference = (actual - expected).double()
    return {'name': name, 'passed': bool(torch.isfinite(actual).all()
             and torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)),
            'max_absolute': float(difference.abs().max()),
            'relative_l2': float(difference.norm() / expected.double().norm().clamp_min(1e-12))}
