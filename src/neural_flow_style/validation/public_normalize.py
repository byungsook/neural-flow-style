"""Check source-aligned Torch normalization on a saved native potential, not a gradient."""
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
from scipy import ndimage
import torch

from neural_flow_style.transport.primitives import laplacian_normalize as adapted_normalize
from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.transport.profiles import CORRECTED_PROFILE
from neural_flow_style.recipes.catalog import ROOT, REVISION, audit_reference
from neural_flow_style.features.normalize import laplacian_normalize, public_kernel

LIMITS = {'relative_l2': 2e-5, 'relative_max': 1e-4}


def oracle_kernel() -> np.ndarray:
    octant = np.array([[[1, 2, 3], [2, 6, 8], [3, 8, 10]],
                      [[2, 6, 8], [6, 16, 20], [8, 20, 27]],
                      [[3, 8, 10], [8, 20, 27], [10, 27, 36]]], dtype=np.float32)
    indices = [0, 1, 2, 1, 0]
    return (octant[np.ix_(indices, indices, indices)] / np.float32(1054)).astype(np.float64)


def oracle_normalize(field: np.ndarray, levels: int) -> np.ndarray:
    kernel = oracle_kernel()
    coarse = np.array(field, dtype=np.float64, copy=True)
    if levels == 0:
        return coarse / max(float(np.abs(coarse).mean()), 1e-7)

    def expand(low, shape):
        full_shape = tuple(2 * (size - 1) + 5 for size in low.shape[-3:])
        result = np.empty(shape, dtype=np.float64)
        for channel in range(low.shape[1]):
            impulses = np.zeros(full_shape, dtype=np.float64)
            impulses[2:-2:2, 2:-2:2, 2:-2:2] = low[0, channel]
            correlated = ndimage.correlate(impulses, kernel * 5, mode='constant', cval=0)
            crop = tuple(slice(2 if size % 2 else 1, (2 if size % 2 else 1) + size) for size in shape[-3:])
            result[0, channel] = correlated[crop]
        return result

    residuals = []
    for _ in range(levels):
        selection = tuple(slice(0 if size % 2 else 1, None, 2) for size in coarse.shape[-3:])
        low = np.stack([ndimage.correlate(channel, kernel, mode='constant', cval=0)[selection]
                        for channel in coarse[0]])[None]
        residuals.append(coarse - expand(low, coarse.shape))
        coarse = low
    result = coarse / max(float(np.sqrt(np.mean(coarse ** 2))), 1e-10)
    for residual in reversed(residuals):
        result = expand(result, residual.shape) + residual / max(float(np.sqrt(np.mean(residual ** 2))), 1e-10)
    return result


def difference(actual: np.ndarray, expected: np.ndarray) -> dict:
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('Matching finite arrays required')
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    return {'relative_l2': float(np.linalg.norm(delta.ravel()) / max(np.linalg.norm(expected.ravel()), 1e-20)),
            'relative_max': float(np.max(np.abs(delta)) / max(np.max(np.abs(expected)), 1e-20))}


def fingerprints(profile: str = CORRECTED_PROFILE) -> dict:
    return {**source_identity(profile), **{name: digest(source_file(name)) for name in
                                  ('tnst_public_normalize.py', 'check_tnst_public_normalize.py', 'compare_tnst_examples.py')}}


def check(trial: Path, reference: Path, output: Path, frame: int) -> dict:
    files = [trial / 'run/report.json', trial / 'owner.json', reference / 'util.py', reference / 'LICENSE']
    hashes = [digest(path) for path in files]
    report = json.loads(files[0].read_text())
    profile = report['profile']
    sources = fingerprints(profile)
    admit(report, json.loads(files[1].read_text()))
    if (report['identity']['sources'] != source_identity(profile) or report.get('input_kind') != 'simulation'
            or report.get('simulation_provenance_verified') is not True or not audit_reference(reference)['passed']):
        raise ValueError('Current source, original recipe and verified simulation trial required')
    revision = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD'], text=True).strip()
    for name in ('util.py', 'LICENSE'):
        expected = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD:' + name], text=True).strip()
        actual = subprocess.check_output(['git', '-C', str(reference), 'hash-object', name], text=True).strip()
        if revision != REVISION or expected != actual:
            raise ValueError('Reference normalizer or license differs from the pinned commit')
    selected = [entry for entry in report['evaluation'] if entry['frame'] == frame]
    if len(selected) != 1:
        raise ValueError('Select exactly one saved frame')
    arrays = load_arrays(trial, report, selected[0])
    potential = arrays['potential']
    del arrays
    files.append(trial / 'run' / selected[0]['path'])
    hashes.append(selected[0]['sha256'])
    torch.set_num_threads(2)
    levels = report['identity']['parameters']['lap_n']
    tensor = torch.from_numpy(potential)
    tick = time.perf_counter()
    with torch.no_grad():
        actual = laplacian_normalize(tensor, levels).numpy()
        repeat = laplacian_normalize(tensor, levels).numpy()
        adapted = adapted_normalize(tensor, levels).numpy()
    torch_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    oracle = oracle_normalize(potential, levels)
    oracle_seconds = time.perf_counter() - tick
    errors = difference(actual, oracle)
    adapted_difference = difference(adapted, oracle)
    exact_repeat = np.array_equal(actual, repeat)
    passed = exact_repeat and all(errors[key] <= limit for key, limit in LIMITS.items())
    archive = output / 'arrays.npz'
    np.savez_compressed(archive, potential=potential, source_aligned=actual, adapted=adapted, oracle=oracle,
                        kernel=public_kernel(tensor).numpy())
    if sources != fingerprints(profile) or hashes != [digest(path) for path in files]:
        raise ValueError('Sources or evidence changed during normalization check')
    return {'complete': True, 'passed': passed, 'example': report['example']['name'], 'frame': frame, 'input_profile': profile,
            'shape': list(potential.shape), 'levels': levels, 'device': 'cpu', 'torch': str(torch.__version__),
            'reference_revision': revision, 'source_sha256': sources,
            'input_sha256': {str(path.resolve()): sha for path, sha in zip(files, hashes)},
            'limits': LIMITS, 'source_aligned_vs_oracle': errors, 'adapted_vs_oracle': adapted_difference,
            'exact_within_process_repeat': exact_repeat, 'torch_calls_seconds': torch_seconds,
            'oracle_seconds': oracle_seconds, 'arrays_sha256': digest(archive), 'new_rendering': False,
            'renderer_of_input_trial': report['renderer'],
            'scope': 'Native saved-potential preconditioner probe only, not an optimizer gradient, optimization outcome or original TensorFlow-runtime equivalence'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trial', 'reference', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--frame', type=int, default=70)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs'):
        parser.error('Use a fresh ignored outputs directory')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', timeout=900, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=2)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        try:
            admit_owner(owner, True)
        except ValueError:
            raise SystemExit(1)
        return
    try:
        report = check(arguments.trial, arguments.reference, output, arguments.frame)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
