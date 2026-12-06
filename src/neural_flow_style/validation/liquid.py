"""Independent sampling checks of particle-to-Mitsuba geometry/color derivatives."""
from __future__ import annotations

import numpy as np
import torch

from neural_flow_style.particles.surface import liquid_fields, surface_mesh, validate_closed


def check_mitsuba(device='cuda'):
    from neural_flow_style.rendering.liquid import LiquidRenderer, scene_config

    metadata = {'domain': [1.] * 3, 'resolution': [24] * 3, 'radius': 1 / 48,
                'rest_density': 1000., 'neighbors': 3}
    axis = torch.arange(8, device=device, dtype=torch.float32) / 24 + .347
    positions = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
    frame = {'positions': positions, 'color': positions.new_tensor([.28, .095, .035]).expand(len(positions), -1)}
    config = scene_config(metadata['domain'])
    rows = []
    for mode in ('position', 'color'):
        initial = torch.zeros_like(positions) if mode == 'position' else frame['color'].clone()
        direction = torch.zeros_like(initial)
        direction[:, 2 if mode == 'position' else 0] = 1.
        epsilon = .002 if mode == 'position' else .01
        def mesh_at(value):
            density, rgb = liquid_fields(frame, value, mode, metadata)
            return surface_mesh(density, rgb, metadata['domain'], .35)
        mesh = mesh_at(initial)
        closed = validate_closed(mesh)
        renderer = LiquidRenderer(mesh, config, film=(48, 48), device=device)
        x = torch.linspace(-1, 1, 48, device=device)[None, :, None]
        cotangent = (x.expand(48, 48, 3) if mode == 'position' else torch.ones(48, 48, 3, device=device)) / (48 * 48 * 3)
        analytic, finite = [], []
        topology_changed = False
        for seed in (1049, 2081, 4099, 8191):
            variable = initial.clone().requires_grad_(True)
            mesh = mesh_at(variable)
            image = renderer.render(mesh, spp=1024, seed=seed, reverse_seed=seed + 101)
            gradient, = torch.autograd.grad(image, variable, cotangent)
            if not torch.isfinite(gradient).all():
                raise ValueError('Nonfinite Mitsuba particle gradient')
            analytic.append(float((gradient * direction).sum()))
            pair = []
            for sign in (-1, 1):
                other = mesh_at(initial + sign * epsilon * direction)
                topology_changed |= other['topology_sha256'] != mesh['topology_sha256']
                candidate = LiquidRenderer(other, config, film=(48, 48), device=device, differentiable=False)
                image = candidate.mean(other, spp=4096, seed=seed, batch_spp=256)
                pair.append(float((torch.from_numpy(image).to(device) * cotangent).sum()))
            finite.append((pair[1] - pair[0]) / (2 * epsilon))
        actual, expected = float(np.mean(analytic)), float(np.mean(finite))
        # Two independently sampled estimators: report uncertainty rather than
        # pretending stochastic pixels can meet a deterministic gradcheck.
        standard_error = float(np.sqrt(np.var(analytic, ddof=1) / len(analytic) + np.var(finite, ddof=1) / len(finite)))
        difference = abs(actual - expected)
        threshold = .12 * max(abs(actual), abs(expected)) + 3 * standard_error
        significant = abs(expected) > 3 * float(np.std(finite, ddof=1) / np.sqrt(len(finite)))
        rows.append({'mode': mode, 'autograd_mean': actual, 'finite_difference_mean': expected,
            'analytic_samples': analytic, 'finite_difference_samples': finite, 'epsilon': epsilon,
            'combined_standard_error': standard_error, 'absolute_difference': difference,
            'acceptance_threshold': threshold, 'finite_difference_significant': bool(significant),
            'remeshed_fd_topology_changed': topology_changed, 'mesh': closed,
            'passed': bool(np.isfinite(actual) and significant and actual * expected > 0 and difference < threshold)})
    return {'complete': True, 'passed': all(row['passed'] for row in rows), 'checks': rows,
            'identity': renderer.identity,
            'scope': 'Two sampled particle/surface/render VJPs against independent path-traced finite differences; '
                     'fixed camera/glossy scene; local meshing derivative, not topology-event or clear-water qualification'}
