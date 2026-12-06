"""Recompute full TNST sequence/control metrics and verify independent repeats."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file

import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from neural_flow_style.diagnostics.examples import admit, compare, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.recipes.catalog import ROOT


def fingerprints() -> dict:
    names = ('compare_tnst_temporal.py', 'compare_tnst_examples.py', 'baseline_ops.py',
             'tnst_source_cache.py', 'tnst_source_provenance.py', 'export_tnst_inception.py', 'tnst_example_specs.py',
             'tnst_profiles.py')
    return {name: digest(source_file(name)) for name in names}


def paired_configuration(reports: list[dict], owners: list[dict]) -> None:
    run, repeat, control = reports
    if any(report.get('profile') != run.get('profile') for report in (repeat, control)):
        raise ValueError('Temporal comparisons require one matching execution profile')
    if any(report['example']['name'] != 'fire_seq' or report.get('resumed_from') for report in reports):
        raise ValueError('Fresh native fire_seq trials are required for the temporal comparison')
    if any(report['identity']['no_temporal'] is not expected or report['no_temporal_control'] is not expected
           for report, expected in zip(reports, (False, False, True))):
        raise ValueError('Require temporal run/repeat and an explicit no-temporal control')
    if len({owner['unit'] for owner in owners}) != 3 or len({owner['last_properties']['InvocationID'] for owner in owners}) != 3:
        raise ValueError('Three distinct owned process invocations are required')
    keys = set(run['identity']) - {'no_temporal'}
    for report in (repeat, control):
        if set(report['identity']) != set(run['identity']) or any(report['identity'][key] != run['identity'][key] for key in keys):
            raise ValueError('Temporal/control source, cache, model, runtime or recipe mismatch')
        if (report['renderer'] != run['renderer'] or report['evaluation_views'] != run['evaluation_views']
                or [step['views'] for step in report['history']] != [step['views'] for step in run['history']]):
            raise ValueError('Temporal/control cameras or renderer differ')


def edit_transport_metrics(before, after, velocity) -> dict:
    import torch

    from neural_flow_style.transport.primitives import advect, grid

    with torch.no_grad():
        if (before.shape != after.shape or before.ndim != 5 or before.shape[1] != 1
                or velocity.shape != (before.shape[0], 3, *before.shape[2:])):
            raise ValueError('Incompatible edit/velocity dimensions')
        if not all(torch.isfinite(value).all() for value in (before, after, velocity)):
            raise ValueError('Nonfinite edit or velocity')
        coordinates = grid(before.shape[2:], device=before.device, dtype=before.dtype) - velocity.movedim(1, -1)
        valid = ((coordinates >= -1) & (coordinates <= 1)).all(-1)[:, None]
        if not valid.any():
            raise ValueError('No valid pullback domain remains')
        residual = after - advect(before, velocity)
        return {'native_rms': float(residual.square().mean().sqrt()),
                'valid_domain_rms': float(residual[valid].square().mean().sqrt()),
                'valid_fraction': float(valid.float().mean()),
                'edit_rms_before': float(before.square().mean().sqrt()),
                'edit_rms_after': float(after.square().mean().sqrt())}


def metric_summary(run: list[dict], control: list[dict]) -> dict:
    if not run or len(run) != len(control):
        raise ValueError('Nonempty matching temporal intervals are required')
    summary = {}
    for key in ('native_rms', 'valid_domain_rms'):
        actual = [item[key] for item in run]
        baseline = [item[key] for item in control]
        if not all(math.isfinite(value) and value >= 0 for value in (*actual, *baseline)):
            raise ValueError('Invalid recomputed temporal metric')
        first, second = float(np.mean(actual)), float(np.mean(baseline))
        summary[key] = {'run_mean': first, 'control_mean': second, 'improved': first < second,
                        'relative_reduction': 1 - first / second if second > 0 else None}
    return summary


def evaluate(run: Path, repeat: Path, control: Path, cache: Path) -> dict:
    import torch

    from neural_flow_style.data.cache import read_cache

    paths = (run, repeat, control)
    if len({path.resolve() for path in paths}) != 3:
        raise ValueError('Distinct trial directories required')
    sources = fingerprints()
    report_hashes = [digest(path / 'run/report.json') for path in paths]
    owner_hashes = [digest(path / 'owner.json') for path in paths]
    reports = [json.loads((path / 'run/report.json').read_text()) for path in paths]
    owners = [json.loads((path / 'owner.json').read_text()) for path in paths]
    for report, owner, improvement in zip(reports, owners, (True, True, False)):
        admit(report, owner, require_improvement=improvement)
    paired_configuration(reports, owners)
    repeated = compare(run, repeat)
    identity = reports[0]['identity']
    if digest(cache / 'manifest.json') != identity['cache_manifest']:
        raise ValueError('Metric source cache does not match the optimization input')
    manifest, inputs = read_cache(cache, 70, 20)
    if manifest.get('simulation_provenance_verified') is not True:
        raise ValueError('Full source-generation provenance is required for sequence acceptance')
    for report in reports:
        if report.get('input_kind') != 'simulation' or report.get('simulation_provenance_verified') is not True:
            raise ValueError('Trial did not record verified source simulation')
    if identity['sources'].get('baseline_ops.py') != digest(source_file('baseline_ops.py')):
        raise ValueError('Temporal evaluator transport differs from the recorded runner')
    if identity['torch'] != str(torch.__version__):
        raise ValueError('Use the recorded Torch runtime for metric recomputation')
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    device = identity['device']
    if device == 'cuda' and any(report.get('gpu') != torch.cuda.get_device_name() for report in reports):
        raise ValueError('Evaluation GPU does not match the recorded GPU model')
    metrics = []
    for path, report in zip((run, control), (reports[0], reports[2])):
        previous = None
        intervals = []
        for offset, entry in enumerate(report['evaluation']):
            arrays = load_arrays(path, report, entry)
            if path == control:
                reference = load_arrays(run, reports[0], reports[0]['evaluation'][offset])
                if not np.array_equal(reference['original_image'], arrays['original_image']):
                    raise ValueError('Original image differs between paired arms')
                del reference
            edited = torch.from_numpy(arrays['density']).to(device) - torch.from_numpy(inputs[offset]['density'])[None].to(device)
            if previous is not None:
                velocity = torch.from_numpy(inputs[offset - 1]['velocity'])[None].to(device)
                interval = edit_transport_metrics(previous, edited, velocity)
                interval['frame_interval'] = [entry['frame'] - 1, entry['frame']]
                intervals.append(interval)
            previous = edited
        recorded = report['temporal_edit_rms']
        if len(recorded) != 19 or not all(math.isfinite(value) and value >= 0 for value in recorded):
            raise ValueError('Incomplete or invalid recorded temporal metrics')
        if not np.allclose(recorded, [item['native_rms'] for item in intervals], rtol=1e-5, atol=1e-7):
            raise ValueError('Saved scalar metric disagrees with full-volume recomputation')
        metrics.append(intervals)
    summary = metric_summary(*metrics)
    if (fingerprints() != sources or report_hashes != [digest(path / 'run/report.json') for path in paths]
            or owner_hashes != [digest(path / 'owner.json') for path in paths]
            or digest(cache / 'manifest.json') != identity['cache_manifest']):
        raise ValueError('Comparison sources or input receipts changed during evaluation')
    return {'complete': True, 'passed': repeated['passed'] and all(item['improved'] for item in summary.values()),
            'repeat': repeated, 'summary': summary, 'run_intervals': metrics[0], 'control_intervals': metrics[1],
            'control_objective_improved': reports[2]['passed'],
            'objectives': {label: report['evaluation'] for label, report in zip(('run', 'repeat', 'control'), reports)},
            'reports_sha256': report_hashes, 'owners_sha256': owner_hashes,
            'cache_manifest_sha256': identity['cache_manifest'],
            'renderer': reports[0]['renderer'], 'device': device, 'torch': str(torch.__version__),
            'profile': reports[0]['profile'],
            'source_sha256': sources,
            'scope': 'Within-profile sequence/control numerical evidence with two declared metrics; not artistic, LNST or production qualification'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'repeat', 'control', 'cache', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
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
                        output / 'run.log', timeout=900, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        if owner.get('exit_code') != 0 or not owner.get('reaped') or owner.get('cleanup_errors') or owner.get('error'):
            raise SystemExit(1)
        return
    output.mkdir(parents=True, exist_ok=True)
    try:
        report = evaluate(arguments.run, arguments.repeat, arguments.control, arguments.cache)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'summary', 'error') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
