"""Independently read back native Torch derivative evidence without neural reruns."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file, RESOURCE_ROOT

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from neural_flow_style.diagnostics.examples import admit, admit_owner
from neural_flow_style.features.export import digest
from neural_flow_style.recipes.catalog import ROOT
from neural_flow_style.transport.profiles import CUBIC_PREPROCESSING_PROFILES, CUBIC_PROFILE, SOURCE_RENDERER_PROFILES, TorchProfile


CASES = ('net', 'fire', 'net_str')
EPSILONS = (1e-5, 5e-6, 1e-6, 5e-7, 1e-7, 5e-8)
THRESHOLDS = {'absolute': 1e-6, 'relative': 1e-4}


def read_json(path):
    return json.loads(path.read_text())


def require_float64(values, shape, label):
    if values.shape != shape or values.dtype != np.float64 or not np.isfinite(values).all():
        raise ValueError(f'Invalid float64 {label}')


def verify_header(report, profile=CUBIC_PROFILE):
    if (profile not in CUBIC_PREPROCESSING_PROFILES
            or report.get('complete') is not True or type(report.get('passed')) is not bool or report.get('error')
            or report.get('device') != 'cpu' or report.get('dtype') != 'float64'
            or report.get('profile') != profile or report.get('optimization_executed') is not False
            or report.get('density_cropped_or_resized') is not False):
        raise ValueError('Complete native CPU float64 report required, including negative results')
    if profile in SOURCE_RENDERER_PROFILES and report.get('renderer_metadata') != TorchProfile(profile).renderer_metadata:
        raise ValueError('Native source-renderer metadata mismatch')
    if report.get('epsilon_ladder') != list(EPSILONS) or report.get('thresholds') != THRESHOLDS:
        raise ValueError('Directional acceptance rule changed')
    if [entry['name'] for entry in report['results']] != list(CASES):
        raise ValueError('Exactly three ordered native cases required')
    for case_index, entry in enumerate(report['results']):
        shape = [1, 3 if entry['name'] == 'net_str' else 1, 200, 300, 200]
        if (entry['shape'] != shape or entry['seed'] != 9182 + case_index or len(entry['views']) != 9
                or len(entry['directions']) != 2 or type(entry['passed']) is not bool):
            raise ValueError('Full native shape, seed, nine cameras and two directions required')


def verify_direction(record, values, gradient, direction):
    if set(values) != {'perturbed', 'analytic', 'base', 'repeated'} or len(record['views']) != 9:
        raise ValueError('Exactly nine view records and the complete loss archive required')
    for name, shape in (('perturbed', (6, 2, 9)), ('analytic', (9,)), ('base', (9,)), ('repeated', (9,))):
        require_float64(values[name], shape, name)
    require_float64(direction, gradient.shape, 'direction')
    require_float64(gradient, direction.shape, 'gradient')
    analytic, perturbed = values['analytic'], values['perturbed']
    averaged_dot = float(np.sum(gradient * direction, dtype=np.float64))
    if not np.isclose(averaged_dot, analytic.mean(), rtol=1e-10, atol=1e-10):
        raise ValueError('Saved mean gradient disagrees with per-view directional derivatives')
    comparisons = [(float(analytic[index]), record['views'][index], perturbed[:, :, index]) for index in range(9)]
    comparisons.append((float(analytic.mean()), record['mean'], perturbed.mean(axis=2)))
    checks = []
    for view_index, (actual, recorded, pairs) in enumerate(comparisons):
        numeric = (pairs[:, 0] - pairs[:, 1]) / (2 * np.asarray(EPSILONS))
        errors = np.abs(actual - numeric)
        allowed = 1e-6 + 1e-4 * np.abs(numeric)
        passed = bool(np.all(errors[-2:] <= allowed[-2:]))
        if recorded['passed'] is not passed or len(recorded['samples']) != 6:
            raise ValueError('Directional decision disagrees with saved arrays')
        for step, sample in enumerate(recorded['samples']):
            expected = {'epsilon': EPSILONS[step], 'analytic': actual, 'numeric': float(numeric[step]),
                        'plus_loss': float(pairs[step, 0]), 'minus_loss': float(pairs[step, 1]),
                        'absolute_error': float(errors[step]), 'allowed_error': float(allowed[step])}
            if sample != expected:
                raise ValueError('Reported finite-difference arithmetic changed')
        strong_signal = abs(actual) > 1e-6
        if (recorded['analytic_absolute_signal'] != abs(actual)
                or recorded['signal_above_absolute_floor'] is not strong_signal):
            raise ValueError('Directional signal metadata changed')
        checks.append({'view': view_index if view_index < 9 else 'mean', 'numerical_passed': passed,
                       'weak_signal': not strong_signal, 'analytic': actual,
                       'finest_error_to_limit': (errors[-2:] / allowed[-2:]).tolist(),
                       'coarse_failed_steps': int(np.count_nonzero(errors[:-2] > allowed[:-2]))})
    if record['passed'] is not all(check['numerical_passed'] for check in checks):
        raise ValueError('Per-direction aggregate decision changed')
    return checks


def verify_case(directory, entry, report, track):
    name = entry['name']
    case = directory / name
    track(case / 'case.json')
    if read_json(case / 'case.json') != entry:
        raise ValueError('Case sidecar differs from final report')
    required = {'potential.npy', 'gradient_mean.npy', 'direction-0.npy', 'direction-1.npy',
                'losses-0.npz', 'losses-1.npz'} | ({'style.npy'} if name == 'fire' else set())
    if set(entry['output_sha256']) != required:
        raise ValueError('Complete native field, direction and loss archive seals required')
    for relative, expected in entry['output_sha256'].items():
        track(case / relative, expected)
    trial = Path(entry['trial'])
    trial = trial if trial.is_absolute() else ROOT / trial
    trial_report_path, owner_path = trial / 'run/report.json', trial / 'owner.json'
    for path in (trial_report_path, owner_path):
        track(path, report['input_sha256'][str(path)])
    trial_report = read_json(trial_report_path)
    admit(trial_report, read_json(owner_path))
    identity = trial_report['identity']
    expected_sources = set(identity['sources']) | {'check_tnst_native_chain.py', 'check_tnst_transport.py',
                                                 'compare_tnst_examples.py'}
    profile = report.get('profile', CUBIC_PROFILE)
    if (profile not in CUBIC_PREPROCESSING_PROFILES
            or trial_report['example']['name'] != name or trial_report['profile'] != profile
            or trial_report['grid_xyz'] != [200, 300, 200] or entry['views'] != trial_report['evaluation_views']
            or trial_report.get('simulation_provenance_verified') is not True
            or set(report['source_sha256']) != expected_sources
            or any(report['source_sha256'][key] != value for key, value in identity['sources'].items())):
        raise ValueError('Matching native trial, source identities and camera ordering required')
    if profile in SOURCE_RENDERER_PROFILES:
        metadata = trial_report.get('renderer')
        expected = TorchProfile(profile).renderer_metadata
        if report.get('renderer_metadata') != expected or not isinstance(metadata, dict) or any(
                metadata.get(key) != value for key, value in expected.items()):
            raise ValueError('Native trial renderer differs from its derivative report')
    trial_entry, = trial_report['evaluation']
    if trial_entry['frame'] != 70:
        raise ValueError('Native source frame70 required')
    archive_path = trial / 'run' / trial_entry['path']
    if not archive_path.resolve().is_relative_to((trial / 'run').resolve()):
        raise ValueError('Trial archive escapes its result directory')
    track(archive_path, report['input_sha256'][str(archive_path)])
    track(archive_path, trial_entry['sha256'])
    shape = tuple(entry['shape'])
    potential = np.load(case / 'potential.npy', mmap_mode='r', allow_pickle=False)
    require_float64(potential, shape, 'native potential')
    with np.load(archive_path, allow_pickle=False) as archive:
        saved = archive['potential']
        if saved.dtype != np.float32 or not np.array_equal(potential, saved.astype(np.float64)):
            raise ValueError('Checker did not use the unchanged saved float32 native potential')
    gradient = np.load(case / 'gradient_mean.npy', mmap_mode='r', allow_pickle=False)
    require_float64(gradient, shape, 'native mean gradient')
    if not np.isclose(float(torch.from_numpy(np.array(gradient)).norm()), entry['gradient_norm'], rtol=1e-13, atol=0):
        raise ValueError('Saved gradient magnitude changed')
    if name == 'fire':
        style = np.load(case / 'style.npy', mmap_mode='r', allow_pickle=False)
        if style.ndim != 4 or style.shape[:2] != (1, 3) or min(style.shape[2:]) < 1:
            raise ValueError('Native style input required')
        require_float64(style, style.shape, 'style')
    generator = torch.Generator(device='cpu').manual_seed(entry['seed'])
    all_checks = []
    for direction_index, recorded in enumerate(entry['directions']):
        if recorded['direction'] != direction_index:
            raise ValueError('Direction order changed')
        sidecar = case / f'direction-{direction_index}.json'
        track(sidecar)
        if read_json(sidecar) != recorded:
            raise ValueError('Direction sidecar differs from final report')
        direction = np.load(case / f'direction-{direction_index}.npy', mmap_mode='r', allow_pickle=False)
        expected = torch.randn(shape, generator=generator, dtype=torch.float64)
        expected /= expected.norm()
        if not np.array_equal(direction, expected.numpy()):
            raise ValueError('Direction is not the prespecified seeded full-field unit vector')
        del expected
        with np.load(case / f'losses-{direction_index}.npz', allow_pickle=False) as archive:
            values = {key: archive[key] for key in archive.files}
        if values['base'].tolist() != entry['base_losses'] or values['repeated'].tolist() != entry['repeated_losses']:
            raise ValueError('Base/repeated view-loss records differ from final report')
        all_checks.extend({'direction': direction_index, **check}
                          for check in verify_direction(recorded, values, gradient, direction))
    exact = entry['base_losses'] == entry['repeated_losses']
    numerical_passed = exact and all(check['numerical_passed'] for check in all_checks)
    if entry['loss_repeat_exact'] is not exact or entry['passed'] is not numerical_passed:
        raise ValueError('Case numerical verdict changed')
    return {'name': name, 'integrity_passed': True, 'numerical_passed': numerical_passed,
            'loss_repeat_exact': exact, 'checks': all_checks,
            'weak_signal_checks': sum(check['weak_signal'] for check in all_checks),
            'cpu_float64_mean_objective': float(np.mean(entry['base_losses'])),
            'saved_trial_device': identity['device'], 'saved_float32_mean_objective': trial_entry['final_loss'],
            'objective_difference': float(np.mean(entry['base_losses']) - trial_entry['final_loss'])}


def verify(directory, profile=CUBIC_PROFILE):
    started = time.perf_counter()
    hashes = {}

    def track(path, expected=None):
        path = path.resolve()
        actual = digest(path)
        if actual != hashes.get(str(path), actual) or (expected is not None and actual != expected):
            raise ValueError(f'Evidence changed: {path}')
        hashes[str(path)] = actual

    report_path, owner_path = directory / 'report.json', directory / 'owner.json'
    for path in (report_path, owner_path, Path(__file__)):
        track(path)
    report = read_json(report_path)
    verify_header(report, profile)
    admit_owner(read_json(owner_path), report['passed'])
    for path, expected in report['input_sha256'].items():
        track(Path(path), expected)
    for name, expected in report['source_sha256'].items():
        path = (RESOURCE_ROOT / 'configs/tnst-examples-v1.json' if name == 'catalog' else source_file(name))
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError('Source seal escapes the repository')
        track(path, expected)
    torch.set_num_threads(8)
    results = [verify_case(directory, entry, report, track) for entry in report['results']]
    numerical_passed = all(entry['numerical_passed'] for entry in results)
    if report['passed'] is not numerical_passed:
        raise ValueError('Full numerical verdict changed')
    for path, expected in list(hashes.items()):
        track(Path(path), expected)
    return {'complete': True, 'passed': True, 'profile': profile, 'integrity_passed': True, 'numerical_passed': numerical_passed,
            'results': results, 'input_sha256': hashes, 'seconds': time.perf_counter() - started,
            'per_view_checks': 54, 'mean_checks': 6,
            'scope': 'Independent saved native fields, seeded directions, gradients, per-view loss arithmetic and unchanged verdict readback. No neural/render rerun, new numerical acceptance, historical or production qualification.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--profile', choices=CUBIC_PREPROCESSING_PROFILES, default=CUBIC_PROFILE)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    directory, output = arguments.input.resolve(), arguments.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs') or output == directory or output.is_relative_to(directory):
        parser.error('Use a fresh ignored output directory outside the input evidence')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', timeout=300, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    try:
        report = verify(directory, arguments.profile)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'integrity_passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key not in ('input_sha256', 'results')}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
