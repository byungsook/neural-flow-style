"""Measure frame-order effects on native saved potentials with explicit corrected transport."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from neural_flow_style.validation.public_normalize import difference
from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.transport.profiles import CORRECTED_PROFILE
from neural_flow_style.recipes.catalog import ROOT
from neural_flow_style.transport.operators import maccormack
from neural_flow_style.optimization.temporal import ordered_average
from neural_flow_style.data.cache import read_cache


def fingerprints(profile: str = CORRECTED_PROFILE) -> dict:
    return {**source_identity(profile), **{name: digest(source_file(name)) for name in
                                  ('tnst_public_temporal.py', 'check_tnst_public_temporal.py', 'compare_tnst_examples.py',
                                   'check_tnst_public_normalize.py', 'tnst_public_normalize.py')}}


def snapshot_average(updates, velocities, window_size, transport):
    radius = (window_size - 1) // 2
    result = []
    for target, field in enumerate(updates):
        lower, upper = max(0, target - radius), min(len(updates), target + radius + 1)
        weight = 1 / (upper - lower)
        total = field * weight
        for source in range(lower, upper):
            if source == target:
                continue
            value = updates[source].clone()
            if source < target:
                for interval in range(source, target):
                    value = transport(value, velocities[interval])
            else:
                for interval in range(source - 1, target - 1, -1):
                    value = transport(value, -velocities[interval])
            total = total + value * weight
        result.append(total)
    return result


def check(trial: Path, cache: Path, output: Path, device: str) -> dict:
    paths = [trial / 'run/report.json', trial / 'owner.json', cache / 'manifest.json']
    hashes = [digest(path) for path in paths]
    report = json.loads(paths[0].read_text())
    profile = report['profile']
    sources = fingerprints(profile)
    admit(report, json.loads(paths[1].read_text()))
    if (report['example']['name'] != 'fire_seq' or report['identity']['sources'] != source_identity(profile)
            or report['identity']['cache_manifest'] != hashes[2] or report.get('input_kind') != 'simulation'
            or report.get('simulation_provenance_verified') is not True):
        raise ValueError('A completed current-source fire_seq trial and matching verified cache are required')
    frames = [entry['frame'] for entry in report['evaluation']]
    manifest, records = read_cache(cache, frames[0], len(frames))
    if manifest.get('simulation_provenance_verified') is not True:
        raise ValueError('Verified source simulation required')
    velocities = [torch.from_numpy(record['velocity'])[None] for record in records[:-1]]
    del records
    updates = []
    for entry in report['evaluation']:
        arrays = load_arrays(trial, report, entry)
        updates.append(torch.from_numpy(arrays['potential']))
        del arrays
        paths.append(trial / 'run' / entry['path'])
        hashes.append(entry['sha256'])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    window = report['identity']['parameters']['window_size']
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    outputs, timings, counts = {}, {}, {}
    with torch.no_grad():
        for mode in ('ordered', 'repeat', 'snapshot'):
            calls = 0
            started = time.perf_counter()

            def transport(value, velocity):
                nonlocal calls
                result = maccormack(value.to(device), velocity.to(device)).cpu()
                calls += 1
                if calls % 20 == 0:
                    print(json.dumps({'mode': mode, 'transport_calls': calls, 'seconds': time.perf_counter() - started}), flush=True)
                return result

            operation = snapshot_average if mode == 'snapshot' else ordered_average
            outputs[mode] = operation(updates, velocities, window, transport)
            if device == 'cuda':
                torch.cuda.synchronize()
            timings[mode] = time.perf_counter() - started
            counts[mode] = calls
            print(json.dumps({'mode': mode, 'complete': True, 'transport_calls': calls, 'seconds': timings[mode]}), flush=True)
    comparisons = []
    for index, frame in enumerate(frames):
        arrays = {mode: values[index].numpy() for mode, values in outputs.items()}
        exact = np.array_equal(arrays['ordered'], arrays['repeat'])
        diagnostics = difference(arrays['ordered'], arrays['snapshot'])
        path = output / f'frame-{frame:03d}.npz'
        np.savez_compressed(path, **arrays)
        comparisons.append({'frame': frame, 'exact_repeat': exact, 'ordered_vs_snapshot': diagnostics,
                            'path': path.name, 'sha256': digest(path)})
    if sources != fingerprints(profile) or hashes != [digest(path) for path in paths]:
        raise ValueError('Source or input evidence changed during temporal-order check')
    return {'complete': True, 'passed': all(entry['exact_repeat'] for entry in comparisons), 'frames': frames, 'input_profile': profile,
            'shape_per_frame': list(updates[0].shape), 'window_size': window, 'device': device,
            'torch': str(torch.__version__), 'gpu': torch.cuda.get_device_name() if device == 'cuda' else None,
            'peak_cuda_allocated': torch.cuda.max_memory_allocated() if device == 'cuda' else None,
            'source_sha256': sources, 'input_sha256': {str(path.resolve()): sha for path, sha in zip(paths, hashes)},
            'transport': 'Existing corrected donor-cell MacCormack; NOT the source normalized-index limiter',
            'motion': 'Original-source centered normalized interval velocities, no resampling',
            'snapshot_scope': 'Frozen input fields with self-first accumulation matching ordered mode; not bit-exact runner snapshot summation',
            'timings': timings, 'transport_calls': counts, 'comparisons': comparisons, 'new_rendering': False,
            'renderer_of_input_trial': report['renderer'],
            'scope': 'Native saved-potential frame-order probe and within-process repeat only; not raw optimizer gradients, historical transport, visual quality or sequence-control acceptance'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trial', 'cache', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs'):
        parser.error('Use a fresh ignored outputs directory')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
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
        report = check(arguments.trial, arguments.cache, output, arguments.device)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
