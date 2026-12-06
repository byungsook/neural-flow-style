"""Time-linked grid and particle updates for the common Figure 4 objective."""

from __future__ import annotations

import time

import numpy as np
import torch
from torch.nn import functional as F

from neural_flow_style.data.cache import center_public_velocity
from neural_flow_style.optimization.enst import sweep_indices
from neural_flow_style.particles.attributes import temporal_updates


def interval_maps(mac, durations, shape, device):
    """Trace output voxel centers to the neighbor under every certified MAC step.

    MAC speeds converted by center_public_velocity are fractions of each axis per
    time unit. grid_sample coordinates span two units across the same physical
    domain. Both forward and reverse maps sample the original staggered data
    after centering, even at a coarse optimization octave.
    """
    axes = [(torch.arange(size, dtype=torch.float32, device=device) + .5) * (2 / size) - 1
            for size in shape]
    z, y, x = torch.meshgrid(*axes, indexing='ij')
    centers = torch.stack((x, y, z), dim=-1)[None]
    maps = []
    for sign, order in ((-1, reversed(range(len(durations)))), (1, range(len(durations)))):
        coordinates = centers
        for idx in order:
            velocity = torch.from_numpy(center_public_velocity(mac[idx]))[None].to(device)
            velocity = F.grid_sample(velocity, coordinates, padding_mode='border', align_corners=False)
            coordinates = coordinates + (sign * 2 * float(durations[idx])) * velocity.movedim(1, -1)
        maps.append(coordinates)
    return maps


def solve(args, cache, frames, arrays, metadata, shapes, renderers, objective, load_mac):
    from neural_flow_style.optimization.enst_density_comparison import (
        density_field, initial_particle_control, synchronize,
    )

    device = torch.device(args.device)
    densities = [torch.from_numpy(cache.load(n).copy())[None].to(device) for n in frames]
    particles = [{k: torch.from_numpy(v).to(device) for k, v in arrays[n].items()} for n in frames]
    if any(not (density > 0).any() for density in densities):
        raise ValueError('An occupied source is required at every linked frame')
    ids = [frame['ids'] for frame in particles]
    edges = []
    for a, b, previous, current in zip(frames, frames[1:], ids, ids[1:]):
        common = len(np.intersect1d(previous.cpu().numpy(), current.cpu().numpy(), assume_unique=True))
        edges.append(dict(first=a, second=b, survivors=common, births=len(current) - common, deaths=len(previous) - common))

    def loss_for(kind, i, shape, control):
        field = density_field(kind, densities[i], particles[i], control, metadata, shape,
                              args.particle_smoothing, args.particle_control)
        return objective(renderers[shape](field).expand(-1, 3, -1, -1))

    fitted = {}
    runs = []
    for rep in range(args.timing_repetitions):
        order = ('grid', 'particle') if rep % 2 == 0 else ('particle', 'grid')
        for kind in order:
            learning_rate = args.grid_learning_rate if kind == 'grid' else args.particle_learning_rate
            controls = []
            history = [[] for _ in frames]
            for shape in shapes:
                maps = []
                if kind == 'grid' and args.grid_ema_alpha:
                    maps = [interval_maps(*load_mac(n), shape, device) for n in frames[:-1]]
                if not controls:
                    if kind == 'grid':
                        controls = [torch.ones((1, 1, *shape), device=device) for _ in frames]
                    else:
                        controls = [initial_particle_control(frame, args.particle_control) for frame in particles]
                elif kind == 'grid':
                    controls = [F.interpolate(c.detach(), size=shape, mode='trilinear', align_corners=False)
                                for c in controls]
                controls = [torch.nn.Parameter(c.detach()) for c in controls]
                optimizers = [torch.optim.Adam([value], lr=learning_rate) for value in controls]
                stages = [dict(shape_zyx=list(shape), steps=args.iterations, learning_rate=learning_rate,
                               warmups=args.warmups, optimization_seconds=0., losses_before_updates=[]) for _ in frames]
                for i, variable in enumerate(controls):
                    for _ in range(args.warmups):
                        torch.autograd.grad(loss_for(kind, i, shape, variable), variable)
                synchronize(device)
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)
                start = time.perf_counter()
                for sweep in range(args.iterations):
                    reverse = bool(sweep % 2)
                    indices = sweep_indices(len(frames), sweep) if kind == 'grid' else range(len(frames))
                    previous = [v.detach().clone() for v in controls] if kind == 'particle' else []
                    neighbor = None
                    for i in indices:
                        variable = controls[i]
                        tick = time.perf_counter()
                        if maps and neighbor is not None:
                            with torch.no_grad():
                                warped = F.grid_sample(controls[neighbor], maps[min(i, neighbor)][int(reverse)],
                                                       padding_mode='border', align_corners=False)
                                variable.lerp_(warped, args.grid_ema_alpha)
                        optimizers[i].zero_grad(set_to_none=True)
                        loss = loss_for(kind, i, shape, variable)
                        if not torch.isfinite(loss):
                            raise ValueError('Nonfinite time-linked density loss')
                        loss.backward()
                        if variable.grad is None or not torch.isfinite(variable.grad).all():
                            raise ValueError('Invalid time-linked density-control derivative')
                        optimizers[i].step()
                        if kind == 'grid':
                            with torch.no_grad():
                                variable.clamp_(0., 2.)
                        stages[i]['losses_before_updates'].append(float(loss.detach()))
                        synchronize(device)
                        stages[i]['optimization_seconds'] += time.perf_counter() - tick
                        neighbor = i
                    if kind == 'particle':
                        with torch.no_grad():
                            delta = [value - before for value, before in zip(controls, previous)]
                            filtered = temporal_updates(ids, delta, args.particle_window_sigma)
                            for value, before, change in zip(controls, previous, filtered):
                                value.copy_(before + change)
                                if args.particle_control == 'bounded-gain':
                                    value.clamp_(0., 2.)
                synchronize(device)
                elapsed = time.perf_counter() - start
                runs.append(dict(repetition=rep, method=kind, shape_zyx=list(shape),
                                 whole_sequence_optimization_seconds=elapsed,
                                 peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None))
                for record, stage in zip(history, stages):
                    record.append(stage)
            for n, control, stages in zip(frames, controls, history):
                fitted[n, rep, kind] = (control.detach().cpu(), stages)
    return fitted, dict(particle_correspondences=edges, stages=runs,
        timing_scope='Whole sequence includes grid EMA and particle ID filtering. Per-frame optimization time covers '
                     'the local solve, excluding the shared particle filter. Setup and export are separate.')
