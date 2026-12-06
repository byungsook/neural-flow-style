"""Check full native saved-field neural derivatives in CPU float64, without optimization."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from neural_flow_style.validation.transport import EPSILONS, admit_checks, directional_converged
from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity, style_image
from neural_flow_style.optimization.operations import channels, evaluation_views
from neural_flow_style.recipes.catalog import ROOT, REVISION, audit_reference
from neural_flow_style.features.inception import TNSTInception, TNSTObjective
from neural_flow_style.transport.profiles import CUBIC_PREPROCESSING_PROFILES, CUBIC_PROFILE, SOURCE_RENDERER_PROFILES, TorchProfile
from neural_flow_style.data.cache import read_cache

CASES = ('net', 'fire', 'net_str')
SHAPE = (200, 300, 200)


def fixed_directions(shape, seed):
    if len(shape) != 5 or shape[0] != 1 or min(shape) < 1 or type(seed) is not int:
        raise ValueError('Single-frame positive NCDHW shape and integer seed required')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    values = []
    for _ in range(2):
        direction = torch.randn(shape, generator=generator, dtype=torch.float64)
        direction /= direction.norm()
        values.append(direction)
    return values


def convergence_record(analytic, losses):
    if len(losses) != len(EPSILONS):
        raise ValueError('Every fixed finite-difference step required')
    samples = []
    for epsilon, pair in zip(EPSILONS, losses):
        plus, minus = pair
        numeric = (plus - minus) / (2 * epsilon)
        if not all(np.isfinite(value) for value in (analytic, plus, minus, numeric)):
            raise ValueError('Finite losses and derivatives required')
        samples.append({'epsilon': epsilon, 'analytic': float(analytic), 'numeric': float(numeric),
                        'plus_loss': float(plus), 'minus_loss': float(minus),
                        'absolute_error': float(abs(analytic - numeric)),
                        'allowed_error': float(1e-6 + 1e-4 * abs(numeric))})
    return {'passed': directional_converged(samples), 'samples': samples,
            'analytic_absolute_signal': abs(float(analytic)),
            'signal_above_absolute_floor': abs(float(analytic)) > 1e-6}


def measure(loss_for_view, potential, cameras, directions, directory, notify, losses_for_views=None):
    if (potential.dtype != torch.float64 or potential.device.type != 'cpu'
            or not torch.isfinite(potential).all() or len(directions) != 2
            or not cameras or any(direction.shape != potential.shape or direction.dtype != potential.dtype
                                  or not torch.isfinite(direction).all() for direction in directions)):
        raise ValueError('Finite CPU float64 fields, two matching directions and nonempty cameras required')
    potential = potential.detach().requires_grad_(True)
    gradient_mean = torch.zeros_like(potential)
    analytic = np.zeros((2, len(cameras)), dtype=np.float64)
    base_losses = []
    for index, camera in enumerate(cameras):
        loss = loss_for_view(potential, camera)
        derivative, = torch.autograd.grad(loss, potential)
        if not torch.isfinite(derivative).all() or not torch.isfinite(loss):
            raise ValueError('Nonfinite native neural loss gradient')
        gradient_mean.add_(derivative / len(cameras))
        for direction_index, direction in enumerate(directions):
            analytic[direction_index, index] = float((derivative * direction).sum())
        base_losses.append(float(loss.detach()))
        notify({'phase': 'gradient', 'view': index, 'loss': base_losses[-1]})
        del derivative, loss
    paths = {}
    for name, values in [('potential', potential.detach()), ('gradient_mean', gradient_mean),
                         *[(f'direction-{index}', direction) for index, direction in enumerate(directions)]]:
        path = directory / (name + '.npy')
        np.save(path, values.numpy(), allow_pickle=False)
        paths[path.name] = digest(path)
    def values_for_views(field):
        values = ([float(loss_for_view(field, camera)) for camera in cameras]
                  if losses_for_views is None else losses_for_views(field, cameras))
        if len(values) != len(cameras) or not np.isfinite(values).all():
            raise ValueError('One finite loss per configured view required')
        return values

    with torch.no_grad():
        repeated_losses = values_for_views(potential)
    repeats_exact = base_losses == repeated_losses
    records = []
    for direction_index, direction in enumerate(directions):
        perturbed = np.zeros((len(EPSILONS), 2, len(cameras)), dtype=np.float64)
        for step, epsilon in enumerate(EPSILONS):
            with torch.no_grad():
                for sign_index, sign in enumerate((1, -1)):
                    candidate = potential + sign * epsilon * direction
                    perturbed[step, sign_index] = values_for_views(candidate)
                    del candidate
            notify({'phase': 'finite-difference', 'direction': direction_index, 'epsilon': epsilon,
                    'mean_numeric': float((perturbed[step, 0].mean() - perturbed[step, 1].mean()) / (2 * epsilon)),
                    'mean_analytic': float(analytic[direction_index].mean())})
        views = [convergence_record(analytic[direction_index, index], perturbed[:, :, index].tolist())
                 for index in range(len(cameras))]
        mean = convergence_record(float(analytic[direction_index].mean()), perturbed.mean(axis=2).tolist())
        records.append({'direction': direction_index, 'views': views, 'mean': mean,
                        'passed': mean['passed'] and all(view['passed'] for view in views)})
        (directory / f'direction-{direction_index}.json').write_text(json.dumps(records[-1], indent=2) + '\n')
        path = directory / f'losses-{direction_index}.npz'
        np.savez_compressed(path, perturbed=perturbed, analytic=analytic[direction_index],
                            base=np.asarray(base_losses), repeated=np.asarray(repeated_losses))
        paths[path.name] = digest(path)
    return {'passed': repeats_exact and all(record['passed'] for record in records),
            'base_losses': base_losses, 'repeated_losses': repeated_losses, 'loss_repeat_exact': repeats_exact,
            'gradient_norm': float(gradient_mean.norm()), 'directions': records, 'output_sha256': paths}


def fingerprint(profile=CUBIC_PROFILE):
    if profile not in CUBIC_PREPROCESSING_PROFILES:
        raise ValueError('A source-cubic or source-renderer native profile is required')
    names = ('check_tnst_native_chain.py', 'check_tnst_transport.py', 'compare_tnst_examples.py')
    return {**source_identity(profile), **{name: digest(source_file(name)) for name in names}}


def admit_trial(report, owner, name, profile, model_manifest, cache_manifest):
    admit(report, owner)
    identity, parameters = report['identity'], report['identity']['parameters']
    if (profile not in CUBIC_PREPROCESSING_PROFILES or name not in CASES
            or report['example']['name'] != name or report['profile'] != profile
            or report['grid_xyz'] != [200, 300, 200] or report.get('simulation_provenance_verified') is not True
            or identity['sources'] != source_identity(profile) or parameters['num_frames'] != 1
            or identity['model_manifest'] != model_manifest or identity['cache_manifest'] != cache_manifest):
        raise ValueError('Matching native completed scalar/style/curl trials for the selected profile required')
    if profile in SOURCE_RENDERER_PROFILES:
        metadata = report.get('renderer')
        if not isinstance(metadata, dict) or any(metadata.get(key) != value
                for key, value in TorchProfile(profile).renderer_metadata.items()):
            raise ValueError('Native trial source-renderer metadata mismatch')


def check(arguments, output):
    started = time.perf_counter()
    profile = getattr(arguments, 'profile', CUBIC_PROFILE)
    sources = fingerprint(profile)
    hashes = {str(path): digest(path) for path in (arguments.cache / 'manifest.json', arguments.model / 'model.json',
              arguments.model / 'constants.npz', arguments.checks)}
    revision = subprocess.check_output(['git', '-C', str(arguments.reference), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION or not audit_reference(arguments.reference)['passed']:
        raise ValueError('Pinned public recipe audit required')
    for name in ('styler.py', 'transform.py', 'LICENSE'):
        path = arguments.reference / name
        expected = subprocess.check_output(['git', '-C', str(arguments.reference), 'rev-parse', 'HEAD:' + name], text=True).strip()
        actual = subprocess.check_output(['git', '-C', str(arguments.reference), 'hash-object', name], text=True).strip()
        if actual != expected:
            raise ValueError('Public source/license changed')
        hashes[str(path)] = digest(path)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    model = TNSTInception(arguments.model).double()
    admit_checks(json.loads(arguments.checks.read_text()), profile, model.manifest_sha256, 'cpu')
    manifest, frames = read_cache(arguments.cache, 70, 1)
    if manifest.get('simulation_provenance_verified') is not True or manifest['grid_xyz'] != [200, 300, 200]:
        raise ValueError('Verified native original-source cache required')
    source = torch.from_numpy(frames[0]['density'])[None].double()
    del frames
    for entry in manifest['saved']:
        if entry['frame'] == 70:
            hashes[str(arguments.cache / entry['path'])] = entry['sha256']
    operations = TorchProfile(profile)
    render = operations.render
    results = []
    trials = (arguments.net_trial, arguments.style_trial, arguments.curl_trial)
    for case_index, (name, trial) in enumerate(zip(CASES, trials)):
        report_path, owner_path = trial / 'run/report.json', trial / 'owner.json'
        hashes.update({str(path): digest(path) for path in (report_path, owner_path)})
        report = json.loads(report_path.read_text())
        admit_trial(report, json.loads(owner_path.read_text()), name, profile, model.manifest_sha256,
                    hashes[str(arguments.cache / 'manifest.json')])
        identity, parameters = report['identity'], report['identity']['parameters']
        entry, = report['evaluation']
        if entry['frame'] != 70:
            raise ValueError('Native frame70 required')
        saved = load_arrays(trial, report, entry)
        if saved['potential'].shape != (1, channels(parameters), *SHAPE):
            raise ValueError('Full native field required; no crop or downsampling')
        potential = torch.from_numpy(saved['potential']).double()
        hashes[str(trial / 'run' / entry['path'])] = entry['sha256']
        del saved
        style = style_image(arguments.reference, parameters, SHAPE, 'cpu', profile, SHAPE)
        if style is not None:
            style = style.double()
            hashes[str(arguments.reference / parameters['style_target'])] = identity['style_sha256']
        objective = TNSTObjective(model, parameters, style)
        cameras = evaluation_views(parameters)
        if len(cameras) != 9:
            raise ValueError('All nine fixed recipe views required')
        directory = output / name
        directory.mkdir(exist_ok=False)
        directions = fixed_directions(tuple(potential.shape), 9182 + case_index)

        def loss_for_view(field, camera, objective=objective):
            return objective(render(operations.deform(source, field, parameters), parameters['transmit'], camera))

        def losses_for_views(field, selected_cameras, objective=objective):
            deformed = operations.deform(source, field, parameters)
            return [float(objective(render(deformed, parameters['transmit'], camera))) for camera in selected_cameras]

        def notify(message):
            print(json.dumps({'name': name, **message}), flush=True)

        tick = time.perf_counter()
        measured = measure(loss_for_view, potential, cameras, directions, directory, notify, losses_for_views)
        result = {'name': name, 'trial': str(trial), 'views': cameras, 'seed': 9182 + case_index,
                  'shape': list(potential.shape), 'seconds': time.perf_counter() - tick, **measured}
        if style is not None:
            path = directory / 'style.npy'
            np.save(path, style.numpy(), allow_pickle=False)
            result['output_sha256'][path.name] = digest(path)
        (directory / 'case.json').write_text(json.dumps(result, indent=2) + '\n')
        results.append(result)
        notify({'phase': 'complete', 'passed': result['passed'], 'seconds': result['seconds']})
        del potential, directions, objective, style
    if sources != fingerprint(profile) or any(digest(Path(path)) != expected for path, expected in hashes.items()):
        raise ValueError('Source or native inputs changed during derivative check')
    return {'complete': True, 'passed': all(result['passed'] for result in results), 'results': results,
            'source_sha256': sources, 'input_sha256': hashes, 'epsilon_ladder': list(EPSILONS),
            'thresholds': {'absolute': 1e-6, 'relative': 1e-4}, 'seconds': time.perf_counter() - started,
            'device': 'cpu', 'dtype': 'float64', 'torch': str(torch.__version__), 'profile': profile,
            'optimization_executed': False, 'density_cropped_or_resized': False,
            'renderer': operations.renderer_metadata['name'] + ', native300x200, all nine fixed recipe cameras, extinction0.1',
            'renderer_metadata': operations.renderer_metadata,
            'scope': 'Two seeded unit-L2 directions per full native saved scalar/style/curl field, per-view and mean neural-loss derivatives in CPU float64. Not native CUDA float32 equivalence, all-recipe/all-direction, sampled-trajectory, temporal-gradient, optimizer-update or production qualification.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('net-trial', 'style-trial', 'curl-trial', 'cache', 'model', 'reference', 'checks', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--profile', choices=CUBIC_PREPROCESSING_PROFILES, default=CUBIC_PROFILE)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    for name, value in vars(arguments).items():
        if isinstance(value, Path):
            setattr(arguments, name, value.resolve())
    output = arguments.output
    if not output.is_relative_to(ROOT / 'outputs'):
        parser.error('Use a fresh ignored output directory')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', timeout=7200, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    try:
        report = check(arguments, output)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
