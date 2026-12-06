"""Torch-only directional checks of each preset's potential-to-neural-loss chain."""
from __future__ import annotations
from neural_flow_style.paths import source_file

import argparse
import json
import math
import os
from pathlib import Path
import time

from neural_flow_style.features.export import digest
from neural_flow_style.recipes.catalog import CATALOG, ROOT
from neural_flow_style.transport.profiles import CORRECTED_PROFILE, PROFILES, SOURCE_RENDERER_PROFILES, TorchProfile, profile_sources

EPSILONS = (1e-5, 5e-6, 1e-6, 5e-7, 1e-7, 5e-8)


def directional_converged(samples: list[dict]) -> bool:
    if tuple(sample.get('epsilon') for sample in samples) != EPSILONS:
        return False
    if any(not math.isfinite(sample.get('analytic', float('nan')))
           or not math.isfinite(sample.get('numeric', float('nan'))) for sample in samples):
        return False
    return all(abs(sample['analytic'] - sample['numeric']) <= 1e-6 + 1e-4 * abs(sample['numeric'])
               for sample in samples[-2:])


def fingerprints(profile: str = CORRECTED_PROFILE, fast: bool = False) -> dict:
    names = ('check_tnst_transport.py', 'tnst_example_ops.py', 'baseline_ops.py', 'tnst_ops.py',
             'tnst_inception.py', 'tnst_example_specs.py', 'export_tnst_inception.py', 'tnst_graphdef.py')
    names += profile_sources(profile) + ('paths.py', 'resources.py', 'styles.py', 'style_assets.py')
    from neural_flow_style.validation.fast_sequence import fingerprints as fast_fingerprints

    return {**{name: digest(source_file(name)) for name in names}, 'catalog': digest(CATALOG),
            **(fast_fingerprints() if fast else {})}


def admit_checks(checks: dict, profile: str, model_manifest: str, device: str, fast: bool = False) -> None:
    from neural_flow_style.recipes.catalog import load_catalog

    from neural_flow_style.validation.fast_sequence import validate_option

    validate_option(fast, profile, device)
    if checks.get('fast_sequence', False) is not fast:
        raise ValueError('Checks must bind the selected fast-sequence mode')
    if fast:
        from neural_flow_style.transport.compiled_temporal import metadata

        temporal = checks.get('compiled_temporal', {})
        required = {'zero', 'forward', 'reverse', 'ordered-frame-0', 'ordered-frame-1', 'ordered-frame-2'}
        if (temporal.get('passed') is not True or temporal.get('compiler') != metadata()
                or len(temporal.get('checks', [])) != len(required)
                or {row.get('name') for row in temporal.get('checks', [])} != required
                or not all(row.get('passed') is True for row in temporal.get('checks', []))):
            raise ValueError('Current passing compiled temporal checks required')
    if profile in SOURCE_RENDERER_PROFILES and checks.get('renderer') != TorchProfile(profile).renderer_metadata:
        raise ValueError('Current source-renderer metadata is required for this profile')
    expected = {(entry['name'], direction) for entry in load_catalog()['examples'] for direction in range(2)}
    if (checks.get('passed') is not True or checks.get('profile') != profile
            or checks.get('source_sha256') != fingerprints(profile, fast)
            or checks.get('model_manifest_sha256') != model_manifest or checks.get('device') != device
            or len(checks.get('checks', [])) != len(expected)
            or {(item.get('name'), item.get('direction')) for item in checks.get('checks', [])} != expected
            or not all(item.get('passed') and directional_converged(item.get('samples', [])) for item in checks.get('checks', []))):
        raise ValueError('Current passing transport/feature checks for this profile, recipe and device are required')


def check(model_directory: Path, device: str, output: Path, profile: str = CORRECTED_PROFILE, fast: bool = False) -> dict:
    import numpy as np
    import torch

    from neural_flow_style.transport.primitives import gaussian_smooth
    from neural_flow_style.optimization.operations import channels
    from neural_flow_style.recipes.catalog import load_catalog, resolve_example
    from neural_flow_style.features.inception import TNSTInception, TNSTObjective

    from neural_flow_style.validation.fast_sequence import validate_option

    validate_option(fast, profile, device)
    operations = TorchProfile(profile)
    deform = operations.deform
    render = operations.render
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    sources = fingerprints(profile, fast)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = TNSTInception(model_directory).to(device=device, dtype=torch.float64)
    generator = torch.Generator().manual_seed(9127)
    density = .1 + gaussian_smooth(torch.rand(1, 1, 8, 12, 10, generator=generator, dtype=torch.float64), .6)
    density = density.to(device)
    style = torch.rand(1, 3, 12, 10, generator=generator, dtype=torch.float64).to(device)
    checks, inputs = [], {'density': density.cpu().numpy(), 'style': style.cpu().numpy()}
    for entry in load_catalog()['examples']:
        parameters = resolve_example(entry['name'])['parameters']
        shape = (1, channels(parameters), 8, 12, 10)
        potential = (.001 * torch.randn(shape, generator=generator, dtype=torch.float64)).to(device).requires_grad_(True)
        inputs[entry['name'] + '/potential'] = potential.detach().cpu().numpy()
        objective = TNSTObjective(model, parameters, style if parameters['w_style'] else None)
        current_views = [[parameters['phi0'] + fraction * (parameters['phi1'] - parameters['phi0']),
                          parameters['theta0'] + fraction * (parameters['theta1'] - parameters['theta0'])]
                         for fraction in ((.25, .5, .75) if fast else (.5,))]

        def loss(value):
            return torch.stack([objective(render(deform(density, value, parameters), parameters['transmit'], view))
                                for view in current_views]).mean()

        if fast:
            from neural_flow_style.optimization.view_gradients import factorized_view_gradient

            gradient, _ = factorized_view_gradient(density, potential, parameters, current_views, operations, objective)
        else:
            gradient, = torch.autograd.grad(loss(potential), potential)
        for direction_index in range(2):
            direction = torch.randn(shape, generator=generator, dtype=torch.float64).to(device)
            direction /= direction.norm()
            inputs[f'{entry["name"]}/direction-{direction_index}'] = direction.cpu().numpy()
            analytic = float((gradient * direction).sum().detach())
            samples = []
            for epsilon in EPSILONS:
                with torch.no_grad():
                    numeric = float((loss(potential + epsilon * direction) - loss(potential - epsilon * direction)) / (2 * epsilon))
                finite = bool(np.isfinite(analytic) and np.isfinite(numeric))
                error = abs(analytic - numeric) if finite else None
                samples.append({'epsilon': epsilon, 'analytic': analytic if finite else None,
                                'numeric': numeric if finite else None, 'absolute_error': error,
                                'within_tolerance': bool(finite and error <= 1e-6 + 1e-4 * abs(numeric))})
            checks.append({'name': entry['name'], 'direction': direction_index,
                           'passed': all(sample['analytic'] is not None for sample in samples) and directional_converged(samples),
                           'samples': samples})
        print('Checked ' + entry['name'], flush=True)
    np.savez_compressed(output / 'inputs.npz', **inputs)
    temporal = None
    if fast:
        from neural_flow_style.validation.fast_sequence import check_temporal

        temporal = check_temporal()
    report = {'passed': all(item['passed'] for item in checks) and sources == fingerprints(profile, fast)
              and (not fast or temporal['passed']), 'checks': checks,
              'fast_sequence': fast, 'compiled_temporal': temporal,
              'profile': profile, 'adaptations': operations.adaptations, 'preprocessing_contract': operations.preprocessing_contract,
              'renderer': operations.renderer_metadata,
              'source_sha256': sources, 'sources_unchanged': sources == fingerprints(profile, fast), 'model_manifest_sha256': model.manifest_sha256,
              'inputs_sha256': digest(output / 'inputs.npz'), 'device': device, 'torch': torch.__version__,
              'scope': ('Bounded three-view float64 adjoint derivatives and compiled float32 temporal checks; not native or production qualification' if fast else
                        'bounded nonzero-potential per-frame float64 derivatives; not native optimization, temporal or production qualification'),
              'thresholds': {'absolute': 1e-6, 'relative': 1e-4}, 'epsilon_ladder': EPSILONS,
              'acceptance': 'Both fixed finest steps must agree with autograd; every coarse disagreement is retained. This checks local derivatives, not finite-step smoothness.',
              'seconds': time.perf_counter() - started}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fast-sequence', action='store_true')
    parser.add_argument('--profile', choices=PROFILES, default=CORRECTED_PROFILE)
    arguments = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    report = check(arguments.model, arguments.device, arguments.output, arguments.profile, arguments.fast_sequence)
    print(json.dumps({'passed': report['passed'], 'seconds': report['seconds'],
                      'failures': [item for item in report['checks'] if not item['passed']]}, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
