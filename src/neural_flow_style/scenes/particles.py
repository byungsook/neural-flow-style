"""Authored moving particle fixtures for LNST diagnosis, not fluid simulations."""
from __future__ import annotations

import numpy as np

from neural_flow_style.particles.cache import write_cache


def generate_fixture(output, dimensions=3, particles=1024, frames=3, seed=777):
    if dimensions not in (2, 3) or type(particles) is not int or not 1 <= particles <= 200000 or not 1 <= frames <= 120:
        raise ValueError('Dimension 2/3, 1..200000 particles and 1..120 frames required')
    rng = np.random.default_rng(seed)
    centers = np.array([.5, .34, .5] if dimensions == 3 else [.38, .35])
    scales = np.array([.12, .15, .12] if dimensions == 3 else [.15, .17])
    base = np.clip(rng.normal(centers, scales, (particles, dimensions)), .12, .82)
    ids = np.arange(particles, dtype=np.int64) * 7 + 19
    density = rng.uniform(.15, .65, (particles, 2 if dimensions == 3 else 1)).astype(np.float32)
    if dimensions == 2:
        density.fill(1000.)
    color = np.tile(np.array([.48, .45, .4], dtype=np.float32), (particles, 1))
    sequence = []
    for index in range(frames):
        positions = base.copy()
        phase = index * .1
        positions[:, -2] += .035 * np.sin(phase)
        positions[:, -1] += .07 * np.sin(phase + base[:, -2] * 5)
        order = rng.permutation(particles)
        sequence.append({'positions': positions[order].astype(np.float32), 'ids': ids[order],
                         'density': density[order], 'color': color[order]})
    domain = (1., 1.5, 1.) if dimensions == 3 else (1., 2.)
    resolution = (48, 72, 48) if dimensions == 3 else (48, 96)
    return write_cache(output, sequence, domain=domain, resolution=resolution, radius=1 / 96,
                       neighbors=2, description='Authored moving Gaussian particle fixture; stable sparse IDs; not a fluid solver',
                       density_units='physical-rest-density' if dimensions == 2 else 'normalized-kernel-attribute')
