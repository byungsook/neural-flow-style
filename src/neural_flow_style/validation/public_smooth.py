"""Validate source-aligned smoothing on native sequence masks or saved curl potentials."""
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
from scipy.ndimage import gaussian_filter
import torch

from neural_flow_style.transport.primitives import gaussian_smooth
from neural_flow_style.validation.public_normalize import difference
from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.transport.profiles import CORRECTED_PROFILE
from neural_flow_style.recipes.catalog import ROOT, REVISION, audit_reference
from neural_flow_style.optimization.smoothing import smooth_gradient, smooth_masks
from neural_flow_style.data.cache import read_cache

LIMITS = {'relative_l2': 2e-6, 'relative_max': 1e-5}


def fingerprints(profile: str = CORRECTED_PROFILE) -> dict:
    return {**source_identity(profile), **{name: digest(source_file(name)) for name in
                                  ('tnst_public_smooth.py', 'check_tnst_public_smooth.py', 'compare_tnst_examples.py',
                                   'check_tnst_public_normalize.py', 'tnst_public_normalize.py')}}


def check(trial: Path, reference: Path, cache: Path | None, output: Path, case: str) -> dict:
    paths = [trial / 'run/report.json', trial / 'owner.json', reference / 'util.py', reference / 'LICENSE']
    hashes = [digest(path) for path in paths]
    report = json.loads(paths[0].read_text())
    profile = report['profile']
    sources = fingerprints(profile)
    admit(report, json.loads(paths[1].read_text()))
    if (report['identity']['sources'] != source_identity(profile) or report.get('input_kind') != 'simulation'
            or report.get('simulation_provenance_verified') is not True or not audit_reference(reference)['passed']):
        raise ValueError('Completed current-source trial and verified simulation provenance required')
    revision = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD'], text=True).strip()
    for name in ('util.py', 'LICENSE'):
        expected = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD:' + name], text=True).strip()
        actual = subprocess.check_output(['git', '-C', str(reference), 'hash-object', name], text=True).strip()
        if revision != REVISION or expected != actual:
            raise ValueError('Reference smoothing source or license is not the pinned version')
    parameters = report['identity']['parameters']
    sigma = parameters['g_sigma']
    torch.set_num_threads(2)
    frames = [entry['frame'] for entry in report['evaluation']]
    if case == 'masks':
        if cache is None or report['example']['name'] != 'fire_seq':
            raise ValueError('Native20-frame fire_seq trial and its source cache required for masks')
        paths.append(cache / 'manifest.json')
        hashes.append(digest(paths[-1]))
        if report['identity']['cache_manifest'] != hashes[-1]:
            raise ValueError('Source cache identity differs from the completed trial')
        manifest, records = read_cache(cache, frames[0], len(frames))
        if not manifest.get('simulation_provenance_verified'):
            raise ValueError('Full source cache provenance required')
        values = np.stack([record['density'][0] for record in records])
        del records
        operation = smooth_masks
        expected = gaussian_filter(values, sigma)
    else:
        if report['example']['name'] != 'net_str':
            raise ValueError('Native net_str saved curl-potential trial required')
        entry = report['evaluation'][0]
        arrays = load_arrays(trial, report, entry)
        values = arrays['potential']
        del arrays
        paths.append(trial / 'run' / entry['path'])
        hashes.append(entry['sha256'])
        operation = smooth_gradient
        expected = gaussian_filter(values.transpose(0, 2, 3, 4, 1), sigma).transpose(0, 4, 1, 2, 3)
    tensor = torch.from_numpy(values)
    tick = time.perf_counter()
    with torch.no_grad():
        actual = operation(tensor, sigma).numpy()
        repeat = operation(tensor, sigma).numpy()
        exact_repeat = np.array_equal(actual, repeat)
        del repeat
        if case == 'masks':
            adapted = np.empty_like(values)
            for index, density in enumerate(tensor):
                adapted[index] = gaussian_smooth(density[None, None], sigma).numpy()[0, 0]
        else:
            adapted = gaussian_smooth(tensor, sigma).numpy()
    seconds = time.perf_counter() - tick
    errors = difference(actual, expected)
    adapted_difference = difference(adapted, expected)
    per_frame = []
    if case == 'masks':
        for index, frame in enumerate(frames):
            per_frame.append({'frame': frame, 'source_aligned_vs_scipy': difference(actual[index], expected[index]),
                              'adapted_vs_scipy': difference(adapted[index], expected[index])})
    passed = exact_repeat and all(errors[key] <= limit for key, limit in LIMITS.items())
    archive = output / 'arrays.npz'
    np.savez_compressed(archive, input=values, source_aligned=actual, adapted=adapted, scipy_reference=expected)
    if sources != fingerprints(profile) or hashes != [digest(path) for path in paths]:
        raise ValueError('Source or input evidence changed during smoothing check')
    return {'complete': True, 'passed': passed, 'case': case, 'trial': str(trial.resolve()), 'frames': frames, 'input_profile': profile,
            'shape': list(values.shape), 'dtype': str(values.dtype), 'sigma': sigma,
            'radius': int(4 * sigma + .5), 'mode': 'half-sample reflect',
            'axis_order': 'FDHW' if case == 'masks' else 'NDHWC using NCDHW storage',
            'torch': str(torch.__version__), 'scipy': scipy.__version__, 'device': 'cpu',
            'torch_calls_seconds': seconds, 'limits': LIMITS, 'source_aligned_vs_scipy': errors,
            'adapted_vs_scipy': adapted_difference, 'per_frame': per_frame, 'exact_within_process_repeat': exact_repeat,
            'source_sha256': sources, 'input_sha256': {str(path.resolve()): sha for path, sha in zip(paths, hashes)},
            'arrays_sha256': digest(archive), 'reference_revision': revision, 'new_rendering': False,
            'renderer_of_input_trial': report['renderer'],
            'scope': 'Source-call mask construction or saved-potential smoothing only; no raw-gradient, optimization-quality, historical-library or temporal-control equivalence claim'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trial', 'reference', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--case', choices=('masks', 'curl'), required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.case == 'masks' and arguments.cache is None:
        parser.error('--case masks requires --cache')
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
        report = check(arguments.trial, arguments.reference, arguments.cache, output, arguments.case)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
