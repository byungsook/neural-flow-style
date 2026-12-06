"""Run the unchanged pinned smoke_gun generator and certify its saved raw arrays."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import BUNDLED_REFERENCE
from neural_flow_style.paths import source_file

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from neural_flow_style.features.export import digest
from neural_flow_style.simulation.build import REQUIREMENTS, verify_source
from neural_flow_style.recipes.catalog import ROOT

NATIVE_SHAPE = (200, 300, 200)


def successful_owner(receipt: dict) -> bool:
    return (receipt.get('exit_code') == 0 and receipt.get('reaped') is True
            and receipt.get('active_after_cleanup') == 0 and not receipt.get('error')
            and not receipt.get('cleanup_errors') and bool(receipt.get('unit'))
            and bool(receipt.get('last_properties', {}).get('InvocationID')))


def validate_raw(raw: Path, frames: int, shape: tuple = NATIVE_SHAPE) -> list[dict]:
    import numpy as np

    expected = {f'{frame:03d}.npz' for frame in range(frames)}
    for field in ('d', 'v'):
        if {path.name for path in (raw / field).glob('*.npz')} != expected:
            raise ValueError(f'Incomplete or unexpected source frames: {field}')
    evidence = []
    for frame in range(frames):
        entry = {'frame': frame}
        for field, dimensions in (('d', shape), ('v', shape + (3,))):
            path = raw / field / f'{frame:03d}.npz'
            before = digest(path)
            with np.load(path, allow_pickle=False) as archive:
                if archive.files != ['x']:
                    raise ValueError('Unexpected source array keys')
                array = archive['x']
            if array.dtype != np.float32 or array.shape != dimensions or not np.isfinite(array).all():
                raise ValueError(f'Invalid native source array: {path}')
            if field == 'd' and (array.min() < 0 or array.max() <= 0):
                raise ValueError('Source density must be nonnegative and nonempty')
            if digest(path) != before:
                raise ValueError('Source array changed during validation')
            entry[field] = {'sha256': before, 'minimum': float(array.min()), 'maximum': float(array.max()),
                            'sum': float(array.sum(dtype=np.float64))}
        evidence.append(entry)
    if frames > 1 and len({entry['d']['sha256'] for entry in evidence}) < 2:
        raise ValueError('The source sequence contains no density evolution')
    return evidence


def build_identity(build: Path, build_evidence: Path, source: Path, reference: Path) -> dict:
    report_path = build / 'report.json'
    owner_path = build_evidence / 'owner.json'
    report = json.loads(report_path.read_text())
    if report.get('complete') is not True or not successful_owner(json.loads(owner_path.read_text())):
        raise ValueError('A successful, fully reaped source-simulator build is required')
    binary = build / 'build/manta'
    if binary.resolve() != Path(report['binary']).resolve() or digest(binary) != report['binary_sha256']:
        raise ValueError('Simulator binary identity mismatch')
    if report['reference'] != verify_source(source, reference):
        raise ValueError('Source simulator/reference identity mismatch')
    if report['source_sha256']['requirements'] != digest(REQUIREMENTS):
        raise ValueError('Simulator dependency profile changed')
    if any(report['runtime']['other_frameworks'].values()):
        raise ValueError('Unexpected ML/autograd framework in simulator environment')
    return {'build_report': str(report_path.resolve()), 'build_report_sha256': digest(report_path),
            'build_owner': str(owner_path.resolve()), 'build_owner_sha256': digest(owner_path),
            'binary_sha256': report['binary_sha256'], 'reference': report['reference'],
            'runtime': report['runtime']}


def execute(arguments: argparse.Namespace) -> dict:
    output = arguments.output.resolve()
    started = time.perf_counter()
    frames = 3 if arguments.probe else 120
    sources = {'generator_wrapper': digest(Path(__file__)),
               'source_setup': digest(source_file('setup_tnst_source.py'))}
    report = {'schema_version': 1, 'complete': False, 'probe_complete': False, 'passed': False,
              'frames': frames, 'grid_xyz': list(reversed(NATIVE_SHAPE)), 'input_kind': 'simulation',
              'source_sha256': sources, 'scope': 'Pinned source simulation execution; not original binary/teaser pixel equivalence'}
    try:
        identity = build_identity(arguments.build, arguments.build_evidence, arguments.source, arguments.reference)
        report['identity'] = identity
        runtime = identity['runtime']
        environment = dict(os.environ, OMP_NUM_THREADS=str(arguments.threads), OPENBLAS_NUM_THREADS='1',
                           CUDA_VISIBLE_DEVICES='', PYTHONHOME=runtime['base_prefix'], PYTHONPATH=runtime['site_packages'])
        environment['PATH'] = str(arguments.build / 'environment/bin') + os.pathsep + environment.get('PATH', '')
        command = [str((arguments.build / 'build/manta').resolve()), str((arguments.reference / 'scene/smoke_gun.py').resolve()),
                   '--data_dir', str(output / 'raw'), '--num_frames', str(frames)]
        report.update(command=command, threads=arguments.threads,
                      simulation_settings='Unchanged pinned smoke_gun defaults; only output directory and frame count are explicit')
        (output / 'invocation.json').write_text(json.dumps(report, indent=2) + '\n')
        with (output / 'simulation.log').open('x') as log:
            subprocess.run(command, cwd=arguments.reference, env=environment, stdout=log, stderr=subprocess.STDOUT,
                           timeout=arguments.timeout, check=True)
        report['simulation_seconds'] = time.perf_counter() - started
        report['saved'] = validate_raw(output / 'raw', frames)
        if identity != build_identity(arguments.build, arguments.build_evidence, arguments.source, arguments.reference):
            raise ValueError('Build or source changed during generation')
        if sources != {'generator_wrapper': digest(Path(__file__)),
                       'source_setup': digest(source_file('setup_tnst_source.py'))}:
            raise ValueError('Generation tools changed during execution')
        report.update(passed=True, complete=not arguments.probe, probe_complete=arguments.probe)
    except Exception as error:
        report['error'] = repr(error)
    report['seconds'] = time.perf_counter() - started
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, default=ROOT / 'work/simulation')
    parser.add_argument('--build-evidence', type=Path, default=ROOT / 'outputs/simulation-build')
    parser.add_argument('--source', type=Path, help='Defaults to the source recorded by the completed build')
    parser.add_argument('--reference', type=Path, default=BUNDLED_REFERENCE, help='Optional historical reference; bundled source is the default')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--timeout', type=float, default=10800)
    parser.add_argument('--probe', action='store_true', help='Three native-size simulated frames, not the full source sequence')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.source is None:
        arguments.source = Path(json.loads((arguments.build / 'report.json').read_text())['source'])
    for name in ('build', 'build_evidence', 'source', 'reference', 'output'):
        setattr(arguments, name, getattr(arguments, name).resolve())
    if (not arguments.output.is_relative_to(ROOT / 'outputs') or arguments.threads < 1
            or not math.isfinite(arguments.timeout) or arguments.timeout <= 0):
        parser.error('Use a new ignored outputs directory and positive finite run settings')
    if arguments.worker:
        report = execute(arguments)
        print(json.dumps({key: report[key] for key in ('passed', 'complete', 'probe_complete', 'seconds', 'error') if key in report}))
        if not report['passed']:
            raise SystemExit(1)
        return
    from neural_flow_style.runtime.linux import GIB, run_job

    build_identity(arguments.build, arguments.build_evidence, arguments.source, arguments.reference)
    arguments.output.mkdir(parents=True, exist_ok=False)
    python = arguments.build / 'environment/bin/python'
    receipt = run_job([str(python), '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                      arguments.output / 'run.log', timeout=arguments.timeout + 300, cap=None, reserve=8 * GIB,
                      cwd=ROOT, cpu_cores=arguments.threads)
    (arguments.output / 'owner.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    if not successful_owner(receipt):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
