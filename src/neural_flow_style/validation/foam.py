"""Coverage/proxy feature derivatives and sampled fixed-geometry water VJPs."""
from __future__ import annotations

import json
import hashlib

import numpy as np
import torch

from neural_flow_style.features.export import digest
from neural_flow_style.features.foam import projected_coverage, whitecap_target
from neural_flow_style.features.vgg import load_lnst_model
from neural_flow_style.optimization.lnst import source_identity as particle_sources
from neural_flow_style.particles.foam import coverage_grid, fixed_surface, proxy_radiance, srgb_image, texture_grid
from neural_flow_style.paths import PACKAGE_ROOT, RESOURCE_ROOT


def source_identity():
    names = ('features/foam.py', 'particles/foam.py', 'rendering/foam.py', 'optimization/foam.py',
             'particles/foam_sampling.py', 'presentation/foam.py', 'presentation/foam_sampling.py', 'presentation/foam_looks.py',
             'workflows/foam.py', 'validation/foam.py', 'cli.py')
    return particle_sources() | {name: digest(PACKAGE_ROOT / name) for name in names} | {
        'lnst-foam-scene-v1.json': digest(RESOURCE_ROOT / 'configs/lnst-foam-scene-v1.json'),
        'lnst-foam-looks-v1.json': digest(RESOURCE_ROOT / 'configs/lnst-foam-looks-v1.json')}


def configuration_digest(configuration):
    return hashlib.sha256(json.dumps(configuration, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def admit_prepared(report):
    """Admit model/objective-independent films without rewriting their identity.

    Older complete reports bind a superset of sources. Require the exact current
    reconstruction, physical renderer, first-hit calibration and rig sources;
    unrelated objective or CLI changes do not alter these frozen measurements.
    """
    names = ('particles/cache.py', 'particles/reconstruction.py', 'particles/surface.py',
             'particles/foam.py', 'rendering/foam.py', 'presentation/foam.py')
    required = {name: digest(PACKAGE_ROOT / name) for name in names} | {
        'lnst-foam-scene-v1.json': digest(RESOURCE_ROOT / 'configs/lnst-foam-scene-v1.json')}
    if not report.get('complete') or not report.get('passed') or any(
            report.get('sources', {}).get(key) != value for key, value in required.items()):
        raise ValueError('Complete foam calibration with current physical/reconstruction sources required')
    if report.get('sampling') == 'exact-surface-coverage':
        for name in ('particles/foam_sampling.py', 'presentation/foam_sampling.py'):
            if report.get('sources', {}).get(name) != digest(PACKAGE_ROOT / name):
                raise ValueError('Current exact surface sampling sources required')
    if report.get('look'):
        if (report.get('sources', {}).get('presentation/foam_looks.py') != digest(PACKAGE_ROOT / 'presentation/foam_looks.py') or
                report.get('look_profile_sha256') != digest(RESOURCE_ROOT / 'configs/lnst-foam-looks-v1.json')):
            raise ValueError('Current hash-bound lighting look required')
    return required


def run_checks(args):
    from neural_flow_style.features.lnst import LNSTObjective
    before = source_identity()
    model = load_lnst_model(args.model, 'vgg19').to(device=args.device, dtype=torch.float64)
    rng = np.random.default_rng(7119)
    side, count = 64, 256
    prepared = {name: torch.from_numpy(value).to(args.device) for name, value in {
        'water': rng.uniform(.02, .2, (side, side, 3)), 'foam': rng.uniform(.4, .8, (side, side, 3)),
        'pixels': np.arange(side * side), 'neighbors': rng.integers(0, count, (side * side, 4)),
        'weights': np.full((side * side, 4), .25)}.items()}
    target = torch.from_numpy(rng.uniform(.1, .9, (1, 3, side, side))).to(args.device)
    prepared.update(surface_rows=torch.arange(side * side, device=args.device).repeat_interleave(4),
        surface_neighbors=prepared['neighbors'].flatten(), surface_weights=prepared['weights'].flatten())
    # A textured interior avoids the repeated exact ReLU boundaries of a flat
    # grayscale film. Keep a finite-difference ladder to check local convergence.
    variable = torch.from_numpy(rng.normal(-.5, .2, (count, 1))).to(args.device).requires_grad_(True)
    direction = torch.from_numpy(rng.normal(size=(count, 1))).to(args.device)
    direction /= direction.norm()
    rows = []
    for kind in ('foam-mask', 'appearance'):
        objective = LNSTObjective(model, style_rgb=whitecap_target(target) if kind == 'foam-mask' else target,
            style_endpoints=('conv1_1', 'conv2_1', 'conv3_1'), layer_weights=(.2, .4, .4)).to(args.device)
        def loss(value):
            if kind == 'foam-mask':
                image, _ = projected_coverage(value.sigmoid(), prepared)
            else:
                radiance, _ = proxy_radiance(value.sigmoid(), prepared)
                image = srgb_image(radiance)
            return objective(image)
        gradient, = torch.autograd.grad(loss(variable), variable)
        actual = float((gradient * direction).sum())
        finite = []
        for epsilon in (1e-3, 1e-4, 1e-5):
            value = float((loss(variable.detach() + epsilon * direction) - loss(variable.detach() - epsilon * direction)) / (2 * epsilon))
            finite.append({'epsilon': epsilon, 'finite_difference': value})
        expected = finite[-1]['finite_difference']
        relative = abs(actual - expected) / max(abs(actual), abs(expected), 1e-8)
        converged = abs(finite[-2]['finite_difference'] - expected) / max(abs(expected), 1e-8) < 2e-3
        rows.append({'kind': 'Torch sigmoid/carried coverage/known-camera ' + kind + '/VGG19',
            'autograd': actual, 'finite_difference': expected, 'relative_error': relative,
            'finite_difference_ladder': finite, 'converged': converged,
            'passed': bool(np.isfinite(actual) and converged and relative < 2e-3)})
    mitsuba = None
    configuration = None
    if getattr(args, 'prepared', None):
        prepared_report = json.loads((args.prepared / 'report.json').read_text())
        admit_prepared(prepared_report)
        configuration = prepared_report['configuration']
    if args.renderer == 'mitsuba':
        from neural_flow_style.rendering.foam import FoamRenderer, scene_config
        configuration = configuration or scene_config([1.] * 3)
        if configuration['domain_zyx'] != [1.] * 3:
            raise ValueError('The current optical certificate qualifies the authored unit-cube FLIP source')
        metadata = {'domain': [1.] * 3, 'resolution': [24] * 3,
                    'radius': 1 / 48, 'neighbors': 3, 'rest_density': 1000.}
        axis = torch.arange(8, device=args.device, dtype=torch.float32) / 24 + .347
        positions = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
        density, mesh, closed = fixed_surface(positions, metadata)
        initial = positions.new_full((len(positions), 1), .18)
        renderer = FoamRenderer(mesh, configuration,
            texture_grid(coverage_grid(positions, initial, metadata, density)), film=(48, 48), device=args.device, differentiable=True)
        final = FoamRenderer(mesh, configuration,
            texture_grid(coverage_grid(positions, initial, metadata, density)), film=(48, 48), device=args.device)
        analytic, finite = [], []
        epsilon = .03
        for seed in (1049, 2081, 4099, 8191):
            values = initial.clone().requires_grad_(True)
            grid = texture_grid(coverage_grid(positions, values, metadata, density))
            image = renderer.render(grid, spp=1024, seed=seed, reverse_seed=seed + 101)
            derivative, = torch.autograd.grad(image.mean(), values)
            if not torch.isfinite(derivative).all():
                raise ValueError('Nonfinite fixed-geometry coverage derivative')
            analytic.append(float(derivative.sum()))
            pair = [float(final.mean(texture_grid(coverage_grid(positions, initial + sign * epsilon,
                metadata, density)), spp=4096, seed=seed).mean()) for sign in (-1, 1)]
            finite.append((pair[1] - pair[0]) / (2 * epsilon))
        actual, expected = float(np.mean(analytic)), float(np.mean(finite))
        se = float(np.sqrt(np.var(analytic, ddof=1) / len(analytic) + np.var(finite, ddof=1) / len(finite)))
        threshold = .12 * max(abs(actual), abs(expected)) + 3 * se
        significant = abs(expected) > 3 * float(np.std(finite, ddof=1) / np.sqrt(len(finite)))
        mitsuba = {'passed': bool(significant and actual * expected > 0 and abs(actual - expected) < threshold),
            'autograd_mean': actual, 'finite_difference_mean': expected, 'analytic_samples': analytic,
            'finite_difference_samples': finite, 'combined_standard_error': se, 'acceptance_threshold': threshold,
            'epsilon': epsilon, 'mesh': closed, 'renderer': renderer.identity,
            'scope': 'One sampled particle-coverage/3D-texture/refractive-water derivative; frozen geometry, roughness, IOR and absorption'}
    unchanged = before == source_identity()
    return {'complete': True, 'passed': unchanged and all(row['passed'] for row in rows) and (not mitsuba or mitsuba['passed']),
        'sources': before, 'model_manifest_sha256': model.manifest_sha256, 'device': args.device,
        'renderer': args.renderer, 'checks': rows, 'mitsuba': mitsuba,
        'configuration_sha256': configuration_digest(configuration) if configuration else None,
        'scope': 'Bounded foam-coverage derivatives; no moving geometry, whitewater dynamics or universal production certification'}


def admit_checks(path, model, device, renderer, prepared=None):
    report = json.loads(path.read_text())
    if (not report.get('complete') or not report.get('passed') or report.get('sources') != source_identity()
            or report.get('device') != device or report.get('model_manifest_sha256') != digest(model / 'model.json')
            or renderer == 'mitsuba' and not (report.get('renderer') == 'mitsuba' and report.get('mitsuba', {}).get('passed'))):
        raise ValueError('Fresh passing foam coverage certificate for this source/model/device required')
    if renderer == 'mitsuba' and prepared is not None:
        calibration = json.loads((prepared / 'report.json').read_text())
        if report.get('configuration_sha256') != configuration_digest(calibration['configuration']):
            raise ValueError('Mitsuba coverage certificate must bind the selected physical lighting/camera/material configuration')
    return digest(path)
