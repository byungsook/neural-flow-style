"""Absorption for the ENST training projection, measured per minimum fine-grid cell."""
from __future__ import annotations

import math
from numbers import Real


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return float(value)


def loss_optics(absorption=.1, octave_opacity='cell'):
    if octave_opacity not in ('cell', 'world'):
        raise ValueError('Choose cell or world for octave opacity')
    return {'absorption_per_fine_cell': _positive(absorption, 'Loss absorption'), 'octave_opacity': octave_opacity}


DEFAULT_LOSS_OPTICS = loss_optics()


def stage_absorption(policy, fine_spacing, spacing):
    fine = _positive(fine_spacing, 'Minimum fine cell spacing')
    current = _positive(spacing, 'Minimum octave cell spacing')
    settings = loss_optics(policy['absorption_per_fine_cell'], policy['octave_opacity'])
    value = settings['absorption_per_fine_cell']
    if settings['octave_opacity'] == 'world':
        value *= current / fine
    return _positive(value, 'Octave loss absorption')


def recorded_optics(report):
    if 'loss_optics' not in report:
        return DEFAULT_LOSS_OPTICS
    settings = report['loss_optics']
    if not isinstance(settings, dict) or set(settings) != set(DEFAULT_LOSS_OPTICS):
        raise ValueError('Expected the fine-cell absorption and octave opacity in the loss optics')
    return loss_optics(settings['absorption_per_fine_cell'], settings['octave_opacity'])


def fit_loss_optics(report):
    """Check the policy against the actual optical coefficient of every fitted camera."""
    levels = report['octaves']
    rows = [stage['renderers'] for stage in levels]
    if not rows or any(not isinstance(row, list) or not row for row in rows):
        raise ValueError('The fit needs at least one renderer per octave')
    recorded = [cam.get('absorption_per_minimum_voxel_cell') for row in rows for cam in row]
    if any(gamma is None for gamma in recorded):
        if (any(gamma is not None for gamma in recorded) or recorded_optics(report) != DEFAULT_LOSS_OPTICS
                or any('depth_samples' in cam or 'absorption_per_minimum_voxel_cell' in cam for row in rows for cam in row)):
            raise ValueError('Incomplete fitted loss absorption in the recorded cameras')
        return DEFAULT_LOSS_OPTICS
    fine_gamma = rows[-1][0]['absorption_per_minimum_voxel_cell']
    policy = recorded_optics(report)
    if 'loss_optics' not in report:
        octave = 'cell' if all(g == fine_gamma for g in recorded) else 'world'
        policy = loss_optics(fine_gamma, octave)

    def spacing(spec):
        shape, extent = spec.get('shape_zyx'), spec.get('extent_xyz')
        if (not isinstance(shape, list) or len(shape) != 3 or any(type(v) is not int or v < 1 for v in shape)
                or not isinstance(extent, list) or len(extent) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in extent)):
            raise ValueError('World loss opacity requires a positive native grid and world extent at every camera')
        return min(v / n for v, n in zip(extent, reversed(shape), strict=True))

    world = policy['octave_opacity'] == 'world'
    fine_spacing = spacing(rows[-1][0]) if world else 1.
    for stage, row in zip(levels, rows, strict=True):
        first = row[0]
        expected = stage_absorption(policy, fine_spacing, spacing(first) if world else 1.)
        for spec in row:
            if ('shape_zyx' in stage and spec.get('shape_zyx') != stage['shape_zyx']
                    or spec.get('shape_zyx') != first.get('shape_zyx')
                    or spec.get('extent_xyz') != rows[-1][0].get('extent_xyz')):
                raise ValueError('The fitted camera grid or extent differs within the loss optics')
            gamma = spec['absorption_per_minimum_voxel_cell']
            if type(gamma) not in (int, float) or not math.isclose(gamma, expected, rel_tol=1e-12):
                raise ValueError('The fitted cameras disagree with the recorded loss absorption or octave opacity')
    return policy
