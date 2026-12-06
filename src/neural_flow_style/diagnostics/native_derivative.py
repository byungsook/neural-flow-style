"""Localize a saved native directional discrepancy without changing the optimizer."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from neural_flow_style.validation.native_chain import fixed_directions
from neural_flow_style.validation.transport import EPSILONS, admit_checks
from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.optimization.operations import render
from neural_flow_style.recipes.catalog import ROOT
from neural_flow_style.features.inception import TNSTInception, TNSTObjective
from neural_flow_style.transport.profiles import CUBIC_PROFILE, TorchProfile
from neural_flow_style.data.cache import read_cache


def decomposition(analytic, plus_loss, minus_loss, plus_density, minus_density,
                  plus_image, minus_image, density_gradient, image_gradient, epsilon):
    if not np.isfinite([analytic, plus_loss, minus_loss, epsilon]).all() or epsilon <= 0:
        raise ValueError('Finite losses, derivative and positive epsilon required')
    for plus, minus, gradient in ((plus_density, minus_density, density_gradient),
                                   (plus_image, minus_image, image_gradient)):
        if (plus.shape != minus.shape or plus.shape != gradient.shape
                or any(value.dtype != torch.float64 or value.device.type != 'cpu'
                       or not torch.isfinite(value).all() for value in (plus, minus, gradient))):
            raise ValueError('Matching finite CPU float64 stages and gradients required')
    numeric = (plus_loss - minus_loss) / (2 * epsilon)
    density_linear = float((density_gradient * ((plus_density - minus_density) / (2 * epsilon))).sum())
    image_linear = float((image_gradient * ((plus_image - minus_image) / (2 * epsilon))).sum())
    return {'epsilon': epsilon, 'analytic': analytic, 'numeric': numeric,
            'density_linear': density_linear, 'image_linear': image_linear,
            'transport_residual': density_linear - analytic,
            'camera_renderer_residual': image_linear - density_linear,
            'neural_residual': numeric - image_linear,
            'total_residual': numeric - analytic,
            'original_allowed_error': 1e-6 + 1e-4 * abs(numeric)}


def fingerprint():
    names = ('diagnose_tnst_native_derivative.py', 'check_tnst_native_chain.py',
             'check_tnst_transport.py', 'compare_tnst_examples.py')
    return {**source_identity(CUBIC_PROFILE), **{name: digest(source_file(name)) for name in names}}


def diagnose(arguments, output):
    started = time.perf_counter()
    sources, inputs, artifacts = fingerprint(), {}, {}

    def record(path, expected=None):
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f'Input evidence changed: {path}')
        inputs[str(path)] = actual

    def save(name, value):
        path = output / (name + '.npy')
        np.save(path, value.detach().numpy(), allow_pickle=False)
        artifacts[path.name] = digest(path)

    case_path = arguments.case / 'case.json'
    record(case_path)
    case = json.loads(case_path.read_text())
    if (case['name'] != 'net' or case['shape'] != [1, 1, 200, 300, 200] or case['seed'] != 9182
            or len(case['directions']) != 2 or len(case['views']) != 9
            or not 0 <= arguments.view_index < len(case['views'])):
        raise ValueError('Completed native net case, both directions and a recorded camera required')
    for relative, expected in case['output_sha256'].items():
        path = arguments.case / relative
        if not path.resolve().is_relative_to(arguments.case):
            raise ValueError('Native evidence path escaped its case')
        record(path, expected)
    trial = Path(case['trial'])
    for path in (trial / 'run/report.json', trial / 'owner.json'):
        record(path)
    report = json.loads((trial / 'run/report.json').read_text())
    admit(report, json.loads((trial / 'owner.json').read_text()))
    parameters = report['identity']['parameters']
    if (report['example']['name'] != 'net' or report['profile'] != CUBIC_PROFILE
            or report['grid_xyz'] != [200, 300, 200] or parameters['num_frames'] != 1
            or parameters['w_style'] != 0 or parameters['w_field'] != 1
            or report['identity']['sources'] != source_identity(CUBIC_PROFILE)
            or report['evaluation_views'] != case['views']):
        raise ValueError('Matching completed native scalar semantic trial required')
    for path in (arguments.cache / 'manifest.json', arguments.model / 'model.json',
                 arguments.model / 'constants.npz', arguments.checks):
        record(path)
    if (report['identity']['cache_manifest'] != inputs[str(arguments.cache / 'manifest.json')]
            or report['identity']['model_manifest'] != inputs[str(arguments.model / 'model.json')]):
        raise ValueError('Trial model/cache identities changed')
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    model = TNSTInception(arguments.model).double()
    admit_checks(json.loads(arguments.checks.read_text()), CUBIC_PROFILE, model.manifest_sha256, 'cpu')
    manifest, frames = read_cache(arguments.cache, 70, 1)
    if manifest.get('simulation_provenance_verified') is not True or manifest['grid_xyz'] != [200, 300, 200]:
        raise ValueError('Verified original native source required')
    source = torch.from_numpy(frames[0]['density'])[None].double()
    del frames
    for saved in manifest['saved']:
        if saved['frame'] == 70:
            record(arguments.cache / saved['path'], saved['sha256'])
    evaluation, = report['evaluation']
    if evaluation['frame'] != 70:
        raise ValueError('Native source frame70 required')
    saved = load_arrays(trial, report, evaluation)
    record(trial / 'run' / evaluation['path'], evaluation['sha256'])
    potential = torch.from_numpy(np.load(arguments.case / 'potential.npy', allow_pickle=False))
    if potential.dtype != torch.float64 or not np.array_equal(potential.numpy(), saved['potential'].astype(np.float64)):
        raise ValueError('Exact cast of the original saved native potential required')
    del saved
    directions = fixed_directions(tuple(potential.shape), case['seed'])
    for index, direction in enumerate(directions):
        if not np.array_equal(direction.numpy(), np.load(arguments.case / f'direction-{index}.npy', allow_pickle=False)):
            raise ValueError('Saved seeded full-field direction changed')
    operations, objective = TorchProfile(CUBIC_PROFILE), TNSTObjective(model, parameters)
    camera = case['views'][arguments.view_index]
    potential.requires_grad_(True)
    density = operations.deform(source, potential, parameters)
    image = render(density, parameters['transmit'], camera)
    loss = objective(image)
    gradients = torch.autograd.grad(loss, (potential, density, image))
    if not all(torch.isfinite(value).all() for value in gradients):
        raise ValueError('Nonfinite component derivative')
    base_loss = float(loss.detach())
    if base_loss != case['base_losses'][arguments.view_index]:
        raise ValueError('Native base camera loss did not reproduce exactly')
    potential_gradient, density_gradient, image_gradient = gradients
    for name, value in (('potential', potential), ('density', density), ('image', image),
                        ('potential_gradient', potential_gradient), ('density_gradient', density_gradient),
                        ('image_gradient', image_gradient)):
        save(name, value)
    potential = potential.detach()
    del density, image, loss
    results = []
    for direction_index, direction in enumerate(directions):
        save(f'direction-{direction_index}', direction)
        analytic = float((potential_gradient * direction).sum())
        original = case['directions'][direction_index]['views'][arguments.view_index]
        if analytic != original['samples'][0]['analytic']:
            raise ValueError('Native directional autograd did not reproduce exactly')
        steps = []
        for step, epsilon in enumerate(EPSILONS):
            pairs = []
            with torch.no_grad():
                for sign, label in ((1, 'plus'), (-1, 'minus')):
                    perturbed_density = operations.deform(source, potential + sign * epsilon * direction, parameters)
                    perturbed_image = render(perturbed_density, parameters['transmit'], camera)
                    value = float(objective(perturbed_image))
                    if value != original['samples'][step][label + '_loss']:
                        raise ValueError('Native perturbed loss did not reproduce exactly')
                    prefix = f'direction-{direction_index}-step-{step}-{label}'
                    save(prefix + '-density', perturbed_density)
                    save(prefix + '-image', perturbed_image)
                    pairs.append((value, perturbed_density, perturbed_image))
            plus, minus = pairs
            measured = decomposition(analytic, plus[0], minus[0], plus[1], minus[1], plus[2], minus[2],
                                     density_gradient, image_gradient, epsilon)
            steps.append(measured)
            print(json.dumps({'direction': direction_index, **measured}), flush=True)
            del pairs, plus, minus, perturbed_density, perturbed_image
        results.append({'direction': direction_index, 'original_check_passed': original['passed'], 'steps': steps})
    if sources != fingerprint() or any(digest(Path(path)) != expected for path, expected in inputs.items()):
        raise ValueError('Input evidence or numerical source changed during diagnosis')
    return {'complete': True, 'passed': True, 'diagnostic_integrity_passed': True,
            'original_view_checks_passed': all(entry['original_check_passed'] for entry in results),
            'native_case_passed': case['passed'], 'native_full_run_admitted': False,
            'case': str(arguments.case), 'view_index': arguments.view_index, 'camera': camera,
            'shape': list(potential.shape), 'base_loss': base_loss, 'profile': CUBIC_PROFILE,
            'device': 'cpu', 'dtype': 'float64', 'epsilon_ladder': list(EPSILONS), 'results': results,
            'source_sha256': sources, 'input_sha256': inputs, 'artifact_sha256': artifacts,
            'seconds': time.perf_counter() - started, 'renderer': report['renderer'],
            'scope': 'Post-failure localization at one recorded native camera with both original seeded directions. Exact base, autograd and all perturbed losses must reproduce. Component pairings are diagnostic, not a replacement numerical gate, full-run admission, optimization, historical or production qualification.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'cache', 'model', 'checks', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--view-index', type=int, required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    for name, value in vars(arguments).items():
        if isinstance(value, Path):
            setattr(arguments, name, value.resolve())
    output = arguments.output
    if not output.is_relative_to(ROOT / 'outputs') or output.is_relative_to(arguments.case):
        parser.error('Use a fresh ignored output directory outside the input case')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', timeout=1800, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    try:
        report = diagnose(arguments, output)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
