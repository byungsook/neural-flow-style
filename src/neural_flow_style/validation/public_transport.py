"""Check native saved-potential public-limiter transport against an independent SciPy oracle."""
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
import scipy
from scipy import ndimage
import torch

from neural_flow_style.validation.public_normalize import difference
from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.transport.profiles import CORRECTED_PROFILE
from neural_flow_style.recipes.catalog import ROOT, REVISION, audit_reference
from neural_flow_style.transport.operators import departure_bounds, maccormack as corrected_maccormack
from neural_flow_style.transport.source_transport import maccormack, normalized_grid, normalized_index_bounds, semi_lagrangian
from neural_flow_style.data.cache import read_cache

LIMITS = {'relative_l2': 2e-5, 'relative_max': 1e-4}


def scipy_sample(field: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    extent = np.array(field.shape[:1:-1], dtype=coordinates.dtype) - 1
    cell = (coordinates[0] + 1) * extent * .5
    storage_coordinates = np.moveaxis(np.clip(cell, 0, extent)[..., ::-1], -1, 0)
    return np.stack([ndimage.map_coordinates(channel, storage_coordinates, order=1,
                                             mode='nearest', prefilter=False) for channel in field[0]])[None]


def scipy_components(field: np.ndarray, velocity: np.ndarray, coordinates: np.ndarray) -> dict[str, np.ndarray]:
    displacement = np.moveaxis(velocity, 1, -1)
    departure = coordinates - displacement
    forward = scipy_sample(field, departure)
    backward = scipy_sample(forward, coordinates + displacement)
    candidate = forward + .5 * (field - backward)
    upper = ndimage.maximum_filter(field, size=(1, 1, 2, 2, 2), origin=(0, 0, -1, -1, -1), mode='nearest')
    lower = ndimage.minimum_filter(field, size=(1, 1, 2, 2, 2), origin=(0, 0, -1, -1, -1), mode='nearest')
    lower = scipy_sample(lower, np.trunc(departure))
    upper = scipy_sample(upper, np.trunc(departure))
    fallback = (candidate < lower) | (candidate > upper)
    result = np.where(fallback, forward, candidate)
    return dict(forward=forward, backward=backward, candidate=candidate,
                lower=lower, upper=upper, result=result, fallback=fallback)


def fingerprints(profile: str = CORRECTED_PROFILE) -> dict:
    names = ('tnst_public_transport.py', 'check_tnst_public_transport.py', 'compare_tnst_examples.py',
             'tnst_public_normalize.py', 'check_tnst_public_normalize.py')
    return {**source_identity(profile), **{name: digest(source_file(name)) for name in names}}


def check(trial: Path, reference: Path, cache: Path, output: Path, case: str) -> dict:
    paths = [trial / 'run/report.json', trial / 'owner.json', cache / 'manifest.json',
             reference / 'transform.py', reference / 'LICENSE']
    hashes = [digest(path) for path in paths]
    report = json.loads(paths[0].read_text())
    profile = report['profile']
    sources = fingerprints(profile)
    admit(report, json.loads(paths[1].read_text()))
    if (report['identity']['sources'] != source_identity(profile) or report['identity']['cache_manifest'] != hashes[2]
            or report.get('input_kind') != 'simulation' or report.get('simulation_provenance_verified') is not True
            or report['example']['name'] != ('fire_seq' if case == 'scalar' else 'net_str')
            or not audit_reference(reference)['passed']):
        raise ValueError('Matching original-source native scalar/curl trial, cache and pinned reference required')
    revision = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD'], text=True).strip()
    for name in ('transform.py', 'LICENSE'):
        expected = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD:' + name], text=True).strip()
        actual = subprocess.check_output(['git', '-C', str(reference), 'hash-object', name], text=True).strip()
        if revision != REVISION or expected != actual:
            raise ValueError('Reference transport or license differs from the pinned commit')
    entry = next(item for item in report['evaluation'] if item['frame'] == 70)
    arrays = load_arrays(trial, report, entry)
    potential = arrays['potential']
    del arrays
    paths.append(trial / 'run' / entry['path'])
    hashes.append(entry['sha256'])
    manifest, records = read_cache(cache, 70, 2)
    if manifest.get('simulation_provenance_verified') is not True:
        raise ValueError('Verified source-simulation cache required')
    for item in manifest['saved']:
        if item['frame'] in (70, 71):
            paths.append(cache / item['path'])
            hashes.append(item['sha256'])
    velocity = records[0]['velocity'][None]
    del records
    tensor, motion = torch.from_numpy(potential), torch.from_numpy(velocity)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    tick = time.perf_counter()
    with torch.no_grad():
        coordinates = normalized_grid(tensor).numpy()
        forward = semi_lagrangian(tensor, motion)
        backward = semi_lagrangian(forward, -motion)
        candidate = forward + .5 * (tensor - backward)
        lower, upper = normalized_index_bounds(tensor, motion)
        fallback = (candidate < lower) | (candidate > upper)
        composed = torch.where(fallback, forward, candidate)
        actual = maccormack(tensor, motion)
        repeat = maccormack(tensor, motion)
        donor_low, donor_high = departure_bounds(tensor, motion)
        donor_fallback = (candidate < donor_low) | (candidate > donor_high)
        donor_result = torch.where(donor_fallback, forward, candidate)
        adapted = corrected_maccormack(tensor, motion).numpy()
        torch_arrays = {name: value.numpy() for name, value in dict(
            forward=forward, backward=backward, candidate=candidate, lower=lower, upper=upper,
            result=actual, fallback=fallback).items()}
    torch_seconds = time.perf_counter() - tick
    print(json.dumps({'stage': 'torch', 'seconds': torch_seconds}), flush=True)
    tick = time.perf_counter()
    expected = scipy_components(potential, velocity, coordinates)
    scipy_seconds = time.perf_counter() - tick
    checks = {name: difference(torch_arrays[name], expected[name]) for name in torch_arrays if name != 'fallback'}
    exact_repeat = bool(torch.equal(actual, repeat))
    exact_composition = bool(torch.equal(actual, composed))
    passed = exact_repeat and exact_composition and all(value[key] <= bound for value in checks.values()
                                                       for key, bound in LIMITS.items())
    saved = {'potential': potential, 'velocity': velocity, 'repeat': repeat.numpy(),
             'adapted': adapted, 'donor_same_candidate': donor_result.numpy()}
    saved.update({'torch_' + name: value for name, value in torch_arrays.items()})
    saved.update({'scipy_' + name: value for name, value in expected.items()})
    archive = output / 'arrays.npz'
    np.savez_compressed(archive, **saved)
    if sources != fingerprints(profile) or hashes != [digest(path) for path in paths]:
        raise ValueError('Source or input evidence changed during transport check')
    refreshed, _ = read_cache(cache, 70, 2)
    if refreshed != manifest:
        raise ValueError('Source-cache provenance changed during transport check')
    return {'complete': True, 'passed': passed, 'case': case, 'frame': 70, 'velocity_interval': [70, 71], 'input_profile': profile,
            'shape': list(potential.shape), 'dtype': str(potential.dtype), 'device': 'cpu',
            'torch': str(torch.__version__), 'scipy': scipy.__version__, 'reference_revision': revision,
            'torch_calls_seconds': torch_seconds, 'scipy_seconds': scipy_seconds, 'limits': LIMITS,
            'source_aligned_vs_scipy': checks, 'exact_within_process_repeat': exact_repeat,
            'exact_component_composition': exact_composition,
            'source_vs_donor_same_candidate': difference(actual.numpy(), donor_result.numpy()),
            'source_vs_current_adaptation': difference(actual.numpy(), adapted),
            'source_fallback_count': int(fallback.sum()), 'scipy_fallback_count': int(expected['fallback'].sum()),
            'oracle_branch_disagreement_count': int(np.count_nonzero(torch_arrays['fallback'] != expected['fallback'])),
            'donor_branch_disagreement_count': int((fallback != donor_fallback).sum()),
            'source_sha256': sources, 'input_sha256': {str(path.resolve()): sha for path, sha in zip(paths, hashes)},
            'arrays_sha256': digest(archive), 'new_rendering': False, 'renderer_of_input_trial': report['renderer'],
            'oracle_coordinate_scope': 'Shared resolved float32 XYZ grid; independent SciPy interpolation/pooling, not historical linspace or reduction rounding',
            'scope': 'Native saved-potential operator probe, not raw gradients, optimization, historical runtime or production rendering'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trial', 'reference', 'cache', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--case', choices=('scalar', 'curl'), required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs'):
        parser.error('Use a fresh ignored outputs directory')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', timeout=1800, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=2)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        try:
            admit_owner(owner, True)
        except ValueError:
            raise SystemExit(1)
        return
    try:
        report = check(arguments.trial.resolve(), arguments.reference.resolve(), arguments.cache.resolve(), output, arguments.case)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
