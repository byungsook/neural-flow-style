"""Read standalone source-renderer native evidence without creating a profile."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import PACKAGE_ROOT
from neural_flow_style.paths import source_file, RESOURCE_ROOT

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

from neural_flow_style.diagnostics.examples import admit_owner
from neural_flow_style.features.export import digest
from neural_flow_style.diagnostics.native_chain import (CASES, EPSILONS, THRESHOLDS, read_json, require_float64,
                                    verify as verify_original, verify_direction,
                                    verify_header as verify_original_header)
from neural_flow_style.recipes.catalog import ROOT
from neural_flow_style.transport.profiles import CUBIC_PROFILE


COMPOSITION = 'standalone-source-camera-renderer-v1'


def original_model_identity(original):
    inputs = original.get('input_sha256')
    if not isinstance(inputs, dict):
        raise ValueError('Sealed original model inputs required')
    manifests = [name for name in inputs if Path(name).name == 'model.json']
    if len(manifests) != 1:
        raise ValueError('Exactly one sealed original model.json required')
    manifest = manifests[0]
    constants = str(Path(manifest).with_name('constants.npz'))
    if not Path(manifest).is_absolute() or constants not in inputs or any(
            not isinstance(inputs[name], str) or re.fullmatch('[0-9a-f]{64}', inputs[name]) is None
            for name in (manifest, constants)):
        raise ValueError('Original model manifest and companion constants require absolute paths and SHA256 seals')
    return {'manifest': manifest, 'manifest_sha256': inputs[manifest],
            'constants': constants, 'constants_sha256': inputs[constants]}


def verify_header(report, original):
    verify_original_header(original)
    if (report.get('complete') is not True or type(report.get('passed')) is not bool or report.get('error')
            or report.get('device') != 'cpu' or report.get('dtype') != 'float64'
            or report.get('composition') != COMPOSITION or report.get('deformation_profile') != CUBIC_PROFILE
            or 'profile' in report or report.get('execution_profile_integrated') is not False
            or report.get('profile_certificate') is not False or report.get('production_qualified') is not False
            or report.get('optimization_executed') is not False or report.get('density_cropped_or_resized') is not False
            or report.get('sources_unchanged') is not True):
        raise ValueError('Complete standalone native CPU float64 evidence required, not a profile certificate')
    if report.get('epsilon_ladder') != list(EPSILONS) or report.get('thresholds') != THRESHOLDS:
        raise ValueError('Original directional gates required')
    if (report.get('original_native_numerical_passed') is not original['passed']
            or report.get('model_manifest_sha256') != original_model_identity(original)['manifest_sha256']):
        raise ValueError('Original numerical verdict and model identity must remain unchanged')
    if [entry['name'] for entry in report['results']] != list(CASES):
        raise ValueError('Exactly three ordered native cases required')
    for entry, original_case in zip(report['results'], original['results']):
        if (any(entry[key] != original_case[key] for key in ('name', 'trial', 'shape', 'seed', 'views'))
                or len(entry['directions']) != 2 or type(entry['passed']) is not bool):
            raise ValueError('Unchanged original trial, native shape, seed, cameras and two directions required')


def verify_case(directory, baseline, entry, original_case, track):
    case, original_directory = directory / entry['name'], baseline / entry['name']
    track(case / 'case.json')
    if read_json(case / 'case.json') != entry:
        raise ValueError('Case sidecar differs from final report')
    required = {'potential.npy', 'gradient_mean.npy', 'direction-0.npy', 'direction-1.npy',
                'losses-0.npz', 'losses-1.npz'} | ({'style.npy'} if entry['name'] == 'fire' else set())
    if set(entry['output_sha256']) != required:
        raise ValueError('Complete native field, direction and loss archive seals required')
    for name, expected in entry['output_sha256'].items():
        track(case / name, expected)
    matched_inputs = ['potential.npy', 'direction-0.npy', 'direction-1.npy']
    if entry['name'] == 'fire':
        matched_inputs.append('style.npy')
    for name in matched_inputs:
        track(original_directory / name, original_case['output_sha256'][name])
        actual = np.load(case / name, mmap_mode='r', allow_pickle=False)
        expected = np.load(original_directory / name, mmap_mode='r', allow_pickle=False)
        require_float64(actual, expected.shape, name)
        if not np.array_equal(actual, expected):
            raise ValueError('Standalone input differs from original native input: ' + name)
    shape = tuple(entry['shape'])
    potential = np.load(case / 'potential.npy', mmap_mode='r', allow_pickle=False)
    require_float64(potential, shape, 'native potential')
    gradient = np.load(case / 'gradient_mean.npy', mmap_mode='r', allow_pickle=False)
    require_float64(gradient, shape, 'native mean gradient')
    if not np.isclose(float(torch.from_numpy(np.array(gradient)).norm()), entry['gradient_norm'], rtol=1e-13, atol=0):
        raise ValueError('Saved gradient magnitude changed')
    checks = []
    for direction_index, recorded in enumerate(entry['directions']):
        if recorded['direction'] != direction_index:
            raise ValueError('Direction order changed')
        sidecar = case / f'direction-{direction_index}.json'
        track(sidecar)
        if read_json(sidecar) != recorded:
            raise ValueError('Direction sidecar differs from final report')
        direction = np.load(case / f'direction-{direction_index}.npy', mmap_mode='r', allow_pickle=False)
        with np.load(case / f'losses-{direction_index}.npz', allow_pickle=False) as archive:
            values = {key: archive[key] for key in archive.files}
        if values['base'].tolist() != entry['base_losses'] or values['repeated'].tolist() != entry['repeated_losses']:
            raise ValueError('Base/repeated loss records differ from final report')
        checks.extend({'direction': direction_index, **check}
                      for check in verify_direction(recorded, values, gradient, direction))
    exact = entry['base_losses'] == entry['repeated_losses']
    numerical_passed = exact and all(check['numerical_passed'] for check in checks)
    if entry['loss_repeat_exact'] is not exact or entry['passed'] is not numerical_passed:
        raise ValueError('Case numerical verdict changed')
    return {'name': entry['name'], 'integrity_passed': True, 'numerical_passed': numerical_passed,
            'original_numerical_passed': original_case['passed'], 'loss_repeat_exact': exact,
            'matched_original_inputs': matched_inputs, 'checks': checks,
            'weak_signal_checks': sum(check['weak_signal'] for check in checks),
            'mean_objective': float(np.mean(entry['base_losses'])),
            'original_mean_objective': float(np.mean(original_case['base_losses']))}


def verify(directory, baseline):
    directory, baseline = directory.resolve(), baseline.resolve()
    if directory == baseline:
        raise ValueError('Standalone and original evidence must be separate')
    started, hashes = time.perf_counter(), {}

    def track(path, expected=None):
        path = path.resolve()
        actual = digest(path)
        if actual != hashes.get(str(path), actual) or (expected is not None and actual != expected):
            raise ValueError('Evidence changed: ' + str(path))
        hashes[str(path)] = actual

    report_path, original_path = directory / 'report.json', baseline / 'report.json'
    for path in (report_path, original_path, directory / 'owner.json', baseline / 'owner.json', Path(__file__),
                 source_file('read_tnst_native_chain.py')):
        track(path)
    report, original = read_json(report_path), read_json(original_path)
    verify_header(report, original)
    owner, original_owner = read_json(directory / 'owner.json'), read_json(baseline / 'owner.json')
    admit_owner(owner, report['passed'])
    admit_owner(original_owner, original['passed'])
    if (owner['unit'] == original_owner['unit']
            or owner['last_properties']['InvocationID'] == original_owner['last_properties']['InvocationID']):
        raise ValueError('Independent original and standalone process owners required')
    required_inputs = {str(original_path): hashes[str(original_path)],
                       str(baseline / 'owner.json'): hashes[str(baseline / 'owner.json')],
                       **original['input_sha256']}
    for entry in original['results']:
        case = baseline / entry['name']
        required_inputs[str(case / 'case.json')] = digest(case / 'case.json')
        names = ['potential.npy', 'direction-0.npy', 'direction-1.npy']
        if entry['name'] == 'fire':
            names.append('style.npy')
        for name in names:
            required_inputs[str(case / name)] = entry['output_sha256'][name]
    for name, expected in original['source_sha256'].items():
        path = (RESOURCE_ROOT / 'configs/tnst-examples-v1.json' if name == 'catalog' else source_file(name))
        required_inputs[str(path)] = expected
    for name in ('tnst_public_camera.py', 'tnst_public_renderer.py'):
        path = source_file(name)
        required_inputs[str(path)] = digest(path)
    if any(report['input_sha256'].get(path) != expected for path, expected in required_inputs.items()):
        raise ValueError('Standalone evidence must bind original inputs, sources and source-renderer primitives')
    for path, expected in report['input_sha256'].items():
        track(Path(path), expected)
    model = original_model_identity(original)
    if read_json(Path(model['manifest'])).get('constants_sha256') != model['constants_sha256']:
        raise ValueError('Original model manifest and constants binding disagree')
    original_readback = verify_original(baseline)
    if (original_readback['complete'] is not True or original_readback['integrity_passed'] is not True
            or original_readback['numerical_passed'] is not original['passed']):
        raise ValueError('Verified original evidence and unchanged numerical verdict required')
    for path, expected in original_readback['input_sha256'].items():
        track(Path(path), expected)
    torch.set_num_threads(8)
    results = [verify_case(directory, baseline, entry, original_case, track)
               for entry, original_case in zip(report['results'], original['results'])]
    numerical_passed = all(entry['numerical_passed'] for entry in results)
    if report['passed'] is not numerical_passed:
        raise ValueError('Full standalone numerical verdict changed')
    for path, expected in list(hashes.items()):
        track(Path(path), expected)
    return {'complete': True, 'passed': True, 'integrity_passed': True, 'numerical_passed': numerical_passed,
            'original_numerical_passed': original_readback['numerical_passed'], 'results': results,
            'composition': COMPOSITION, 'execution_profile_integrated': False, 'profile_certificate': False,
            'input_sha256': hashes, 'seconds': time.perf_counter() - started, 'per_view_checks': 54, 'mean_checks': 6,
            'scope': 'Independent full native original and standalone evidence readback. Input identity, saved losses, '
                     'directional arithmetic and verdicts only; no neural/render rerun or new profile, historical or production qualification.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    directory, baseline, output = (path.resolve() for path in (arguments.input, arguments.baseline, arguments.output))
    if (not output.is_relative_to(ROOT / 'outputs') or output == ROOT / 'outputs'
            or any(output == path or output.is_relative_to(path) for path in (directory, baseline))):
        parser.error('Use a fresh ignored output directory outside both input evidence directories')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        command = ['/usr/bin/env', 'PYTHONPATH=' + os.pathsep.join((str(ROOT), str(PACKAGE_ROOT.parent))),
                   'CUDA_VISIBLE_DEVICES=', 'PYTHONNOUSERSITE=1', 'OMP_NUM_THREADS=8', 'OPENBLAS_NUM_THREADS=8',
                   sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker']
        (output / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
        owner = run_job(command, output / 'run.log', timeout=300, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    try:
        report = verify(directory, baseline)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'integrity_passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key not in ('input_sha256', 'results')}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
