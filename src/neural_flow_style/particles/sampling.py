"""Cell-centered cubic grid sampling and LNST's historical RK advection stages."""
from __future__ import annotations

import itertools

import torch


def grid_to_particles(grid, positions):
    """Catmull-Rom interpolation with replicated boundary samples.

    Grid is 1,C,Z,Y,X with Y down; positions are normalized ZYX with Y up.
    Like original g2p, the four samples are clamped after fractional coordinates
    are formed. Cell centers live at (index + .5) / extent.
    """
    if grid.ndim != 5 or grid.shape[0] != 1 or positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError('Single CZYX grid and N,3 positions required')
    if grid.dtype != positions.dtype or grid.device != positions.device or not torch.isfinite(grid).all():
        raise ValueError('Matching finite sampler dtype/device required')
    canonical = torch.stack((positions[:, 0], 1 - positions[:, 1], positions[:, 2]), -1)
    coordinates = canonical * positions.new_tensor(grid.shape[2:]) - .5
    base = coordinates.floor().long()
    fraction = coordinates - base
    weights = []
    for axis in range(3):
        x = fraction[:, axis]
        weights.append(torch.stack((-.5 * x + x.square() - .5 * x ** 3,
            1 - 2.5 * x.square() + 1.5 * x ** 3,
            .5 * x + 2 * x.square() - 1.5 * x ** 3,
            -.5 * x.square() + .5 * x ** 3), -1))
    flat = grid[0].flatten(1)
    result = positions.new_zeros((len(positions), grid.shape[1]))
    for offsets in itertools.product(range(4), repeat=3):
        indices = [(base[:, a] + o - 1).clamp(0, grid.shape[2 + a] - 1) for a, o in enumerate(offsets)]
        linear = (indices[0] * grid.shape[3] + indices[1]) * grid.shape[4] + indices[2]
        weight = weights[0][:, offsets[0]] * weights[1][:, offsets[1]] * weights[2][:, offsets[2]]
        result = result + flat[:, linear].T * weight[:, None]
    return result


def advect_particles(positions, velocity, timestep=.5):
    """Original LNST stages (.5,.5,1), followed by its .5 timestep multiplier.

    Velocity components are normalized XYZ, Y down (the public volume cache).
    This deliberately preserves the original stage convention, rather than
    claiming a standard RK4 integration with timestep-scaled intermediate stages.
    """
    def sample(p):
        value = grid_to_particles(velocity, p)
        return torch.stack((value[:, 2], -value[:, 1], value[:, 0]), -1)
    a = sample(positions)
    b = sample(positions + a * .5)
    c = sample(positions + b * .5)
    d = sample(positions + c)
    return positions + (a + 2 * b + 2 * c + d) * (timestep / 6)
