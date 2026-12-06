"""Replay the packaged billowy Mantaflow scene and certify its full advection input."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.diagnostics.examples import admit_owner
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.enst_training import storage_admit
from neural_flow_style.paths import BUNDLED_REFERENCE, RESOURCE_ROOT, ROOT
from neural_flow_style.runtime.linux import GIB, run_job
from neural_flow_style.simulation.generate import build_identity

MODULE = 'neural_flow_style.reproductions.enst_billowy_trajectory'
RESOURCE = RESOURCE_ROOT / 'reproductions/enst-density-fire-v1'
SCENE = RESOURCE / 'enst_billowy_trajectory_scene.py'
KIND = 'enst-billowy-trajectory-v1'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def sources():
    return {path.name: digest(path) for path in (
        Path(__file__), SCENE, RESOURCE / 'enst_large_puff_scene_v2.py',
        RESOURCE / 'enst_large_puff_fields_v1.py', RESOURCE / 'enst_puff_source_LICENSE.MIT.txt')}


def simulator(build, evidence):
    return build_identity(build, evidence, Path(read(build / 'report.json')['source']), BUNDLED_REFERENCE)


def audit_capture(output, shape, burn, frames, reference):
    raw = read(output / 'capture.json')
    legacy = read(output / 'legacy/simulation.json')
    if (not legacy['complete'] or not legacy['passed'] or legacy['shape_zyx'] != list(shape)
            or legacy['burn_steps'] != burn or legacy['saved_frames'] != frames):
        raise ValueError('Billowy scene history does not match the requested run')
    count = burn + frames
    history = legacy['history']
    if len(raw['observed_dt']) != count or [row['simulation_step'] for row in history] != list(range(count)):
        raise ValueError('Billowy native and observation intervals differ')
    ref = DensityFrames(reference) if reference is not None else None
    reference_history = read(reference / 'simulation.json') if ref is not None else None
    if ref is not None and (ref.shape_zyx != shape or ref.frames != tuple(range(frames))
                            or reference_history != legacy):
        raise ValueError('Billowy replay does not reproduce the reference simulation history')
    seen = []
    for frame, expected in enumerate(history):
        field = output / 'cache/density' / f'{frame:03d}.npz'
        flow = output / 'cache/velocity' / f'{frame:03d}.npz'
        with np.load(field, allow_pickle=False) as archive:
            values = archive['density']
        with np.load(flow, allow_pickle=False) as archive:
            dt, mac = archive['dt'], archive['mac']
        recorded_dt = np.asarray([s['dt'] for s in expected['substeps']], dtype=np.float32)
        if (dt.dtype != np.float64 or not np.array_equal(dt, recorded_dt.astype(np.float64))
                or not np.array_equal(dt, raw['observed_dt'][frame])
                or not np.isfinite(dt).all() or not (dt > 0).all() or abs(float(dt.sum()) - .5) > 1e-6
                or mac.shape != (len(dt), *shape, 3) or mac.dtype != np.float32 or not np.isfinite(mac).all()
                or values.shape != (1, *shape) or values.dtype != np.float32 or not np.isfinite(values).all()
                or values.min() < 0 or values.max() > 1 or values.max() == 0):
            raise ValueError(f'Unexpected captured density, MAC or solver dt at macro {frame}')
        if frame >= burn:
            sample = frame - burn
            with np.load(output / 'legacy/density' / f'{sample:03d}.npz', allow_pickle=False) as archive:
                if not np.array_equal(values, archive['density']):
                    raise ValueError(f'Captured density differs from ordinary billowy output at {frame}')
            if ref is not None and not np.array_equal(values, ref.load(sample)):
                raise ValueError(f'Captured density differs from the reference at {frame}')
            if sample in (4, 8):
                root = reference if ref is not None else output / 'legacy'
                with np.load(root / 'velocity' / f'{sample:03d}.npz', allow_pickle=False) as archive:
                    if not np.array_equal(mac[0], archive['x']):
                        raise ValueError(f'Captured pre-advection MAC differs at {frame}')
        seen.append(dict(frame=frame, path=f'density/{field.name}', sha256=digest(field),
                         velocity=f'velocity/{flow.name}', velocity_sha256=digest(flow), substeps=len(dt)))
    if ref is not None:
        ref.verify()
    return seen, ref.manifest_sha256 if ref is not None else None


def execute(args):
    began = time.monotonic()
    output = args.output
    identity = simulator(args.build, args.build_evidence)
    numerical_sources = sources()
    shape = (args.resolution, args.resolution * 3 // 2, args.resolution)
    runtime = identity['runtime']
    environment = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS='1',
                       CUDA_VISIBLE_DEVICES='', PYTHONHOME=runtime['base_prefix'],
                       PYTHONPATH=runtime['site_packages'])
    environment['PATH'] = str(args.build / 'environment/bin') + os.pathsep + environment.get('PATH', '')
    command = [str(args.build / 'build/manta'), str(SCENE), '--output', str(output), '--resolution',
               str(args.resolution), '--burn', str(args.burn), '--frames', str(args.frames),
               '--artifact-mib', str(args.artifact_mib)]
    report = dict(complete=False, passed=False, kind=KIND, simulator=identity, command=command,
                  sources=numerical_sources, grid_zyx=list(shape), burn=args.burn, review_frames=args.frames)
    try:
        storage_admit(output, cap=args.artifact_mib * 1024**2)
        with (output / 'simulation.log').open('x') as stream:
            subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                           timeout=args.timeout, check=True)
        report['simulation_seconds'] = time.monotonic() - began
        saved, matched_reference = audit_capture(output, shape, args.burn, args.frames, args.reference_cache)
        if sources() != numerical_sources or simulator(args.build, args.build_evidence) != identity:
            raise ValueError('Billowy source or simulator identity changed during execution')
        origin = dict(kind=KIND, scene_sha256=numerical_sources['enst_large_puff_scene_v2.py'],
                      observer_sha256=numerical_sources[SCENE.name], binary_sha256=identity['binary_sha256'],
                      capture_sha256=digest(output / 'capture.json'),
                      simulation_sha256=digest(output / 'legacy/simulation.json'),
                      velocity_layout='native MAC lower faces in ZYX/XYZ, Y up, cell lengths per unit time')
        manifest = output / 'cache/manifest.json'
        write(manifest, dict(schema_version=1, complete=True, grid_xyz=list(reversed(shape)),
                             frame_start=0, frame_count=len(saved), source_provenance=origin, saved=saved))
        DensityFrames(manifest.parent).verify()
        storage = storage_admit(output, cap=args.artifact_mib * 1024**2)
        report.update(complete=True, passed=True, manifest_sha256=digest(manifest), origin=origin,
                      reference_manifest_sha256=matched_reference, total_frames=len(saved),
                      total_substeps=sum(row['substeps'] for row in saved), storage=storage)
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - began
        write(output / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--build-evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-cache', type=Path)
    parser.add_argument('--resolution', type=int, default=64, choices=(8, 64))
    parser.add_argument('--burn', type=int, default=16)
    parser.add_argument('--frames', type=int, default=12)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--timeout', type=int, default=300)
    parser.add_argument('--artifact-mib', type=int, default=1024)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ('build', 'build_evidence', 'output', 'reference_cache'):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    if (not args.output.is_relative_to(ROOT / 'outputs') or args.burn < 0 or args.frames < 1
            or min(args.threads, args.timeout, args.artifact_mib) < 1):
        parser.error('Use a fresh workspace outputs directory and positive run and storage limits')
    if args.worker:
        execute(args)
        return
    simulator(args.build, args.build_evidence)
    args.output.mkdir(parents=True, exist_ok=False)
    owner = run_job([sys.executable, '-m', MODULE, *sys.argv[1:], '--worker'], args.output / 'run.log',
                    timeout=args.timeout + 60, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=args.threads)
    write(args.output / 'owner.json', owner)
    admit_owner(owner, True)
    report = read(args.output / 'report.json')
    print(json.dumps({key: report[key] for key in ('passed', 'total_frames', 'total_substeps', 'elapsed_seconds')}))


if __name__ == '__main__':
    main()
