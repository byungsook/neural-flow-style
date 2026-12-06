"""Particle attribute state, ID mapping and temporal update filtering."""
from __future__ import annotations

import math

import torch

from neural_flow_style.transport.primitives import align_particle_updates


def initial_attributes(frames, mode, policy, seed=777, noise=False):
    """Shared state uses a sparse ID union; per-frame state permits births/deaths."""
    ids = [frame['ids'] for frame in frames]
    if any(not torch.equal(i, i.sort().values) or torch.unique(i).numel() != len(i) for i in ids):
        raise ValueError('Canonical sorted unique particle IDs required')
    union = torch.unique(torch.cat(ids), sorted=True)
    mapping = [torch.searchsorted(union, i) for i in ids]
    if mode == 'color':
        channels = 3
    else:
        channels = frames[0]['positions' if mode == 'position' else 'density'].shape[1]
    generator = torch.Generator().manual_seed(seed)
    source = frames[0]['positions']
    initial = source.new_zeros((len(union), channels))
    if mode == 'color':
        initial[:] = source.new_tensor([.485, .456, .406])
        if noise:
            initial += (torch.rand(initial.shape, generator=generator).to(source) * 10 - 5) / 255
        else:
            # First observed source color initializes every ID, including later births.
            seen = torch.zeros(len(union), dtype=torch.bool, device=source.device)
            for frame, rows in zip(frames, mapping):
                new = ~seen[rows]
                if 'color' in frame:
                    initial[rows[new]] = frame['color'][new]
                seen[rows] = True
    if policy == 'shared':
        values = [initial]
    elif policy == 'per-frame':
        values = [initial[rows].clone() for rows in mapping]
    else:
        raise ValueError('Shared or per-frame temporal policy required')
    return union, mapping, values


def temporal_updates(ids, updates, sigma):
    if not math.isfinite(sigma) or sigma < 0 or len(ids) != len(updates) or not ids:
        raise ValueError('Matched ID/update frames and finite nonnegative temporal sigma required')
    for i, update in zip(ids, updates):
        if update.ndim != 2 or len(update) != len(i) or not torch.isfinite(update).all():
            raise ValueError('Finite per-particle updates required')
    return align_particle_updates(ids, updates, sigma)


def interpolate_attributes(ids, values, anchors):
    """Interpolate in time by ID; IDs absent at an anchor use the available side.

    A particle born between anchors keeps its initial value until first observed
    at an optimized anchor. Missing IDs never become zero-filled measurements.
    """
    result = [value.clone() for value in values]
    for index in range(len(values)):
        if index in anchors:
            continue
        left = max((a for a in anchors if a < index), default=None)
        right = min((a for a in anchors if a > index), default=None)
        total = torch.zeros_like(result[index])
        weights = result[index].new_zeros((len(ids[index]), 1))
        for anchor, weight in ((left, 1. if right is None else (right - index) / (right - left) if left is not None else 0.),
                               (right, 1. if left is None else (index - left) / (right - left) if right is not None else 0.)):
            if anchor is None:
                continue
            source = ids[anchor]
            rows = torch.searchsorted(source, ids[index]).clamp_max(len(source) - 1)
            valid = source[rows] == ids[index]
            total[valid] += values[anchor][rows[valid]] * weight
            weights[valid] += weight
        present = weights[:, 0] > 0
        result[index][present] = total[present] / weights[present]
    return result
