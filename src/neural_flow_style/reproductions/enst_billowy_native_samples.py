"""Capture several genuine solver states per macro of the packaged billowy smoke."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time

import numpy as np


KIND = 'enst-billowy-native-samples-v1'
MODULE = 'neural_flow_style.reproductions.enst_billowy_native_samples'


def sample_spans(timesteps, sample_count):
    """Choose native step starts nearest equal divisions of one half-unit macro."""
    if (not 1 <= sample_count <= 4 or len(timesteps) < sample_count
            or not all(math.isfinite(dt) and dt > 0 for dt in timesteps)
            or abs(sum(timesteps) - .5) > 1e-6):
        raise ValueError('Expected a half-unit macro of positive solver timesteps')
    starts = list(itertools.accumulate(timesteps, initial=0.))[:-1]
    indices = [min(range(len(starts)), key=lambda j: abs(starts[j] - i * .5 / sample_count))
               for i in range(sample_count)]
    if len(set(indices)) != sample_count:
        raise ValueError('Requested samples exceed the distinct native step starts')
    return list(zip(indices, indices[1:] + [len(starts)], strict=True))


def verify_timeline(capture, legacy, burn, samples_per_macro):
    """Validate sample-to-substep mapping against the original simulator's own history."""
    history = legacy['history']
    if (legacy.get('complete') is not True or legacy.get('passed') is not True
            or legacy.get('burn_steps') != burn or len(history) != burn + legacy['saved_frames']
            or len(capture['observed_dt']) != len(capture['samples'])):
        raise ValueError('Native-sample capture and original simulation have different coverage')
    index = 0
    durations = []
    for macro, row in enumerate(history):
        if row['simulation_step'] != macro:
            raise ValueError('Simulation history is missing an ordered macro')
        # Mantaflow stores the actual solver timestep in its native float32 Real.
        steps = [float(np.float32(s['dt'])) for s in row['substeps']]
        for start, end in sample_spans(steps, 1 if macro < burn else samples_per_macro):
            expected = {'macro': macro, 'first_substep': start, 'stop_substep': end,
                        'time': macro * .5 + sum(steps[:start])}
            if (index >= len(capture['samples']) or capture['samples'][index] != expected
                    or capture['observed_dt'][index] != steps[start:end]):
                raise ValueError('Saved sample does not cover its actual solver interval')
            durations.append(sum(steps[start:end]))
            index += 1
    if index != len(capture['samples']):
        raise ValueError('Unexpected samples beyond the end of the source simulation')
    return durations


def observe(args):
    """Run inside Mantaflow. Observe before density advection without changing solver calls."""
    import manta

    directory = args.output
    shape = (args.resolution, args.resolution * 3 // 2, args.resolution)
    cache = directory / 'cache'
    for name in ('density', 'velocity'):
        (cache / name).mkdir(parents=True, exist_ok=False)
    rho = np.empty(shape, dtype='f4')
    velocity = np.empty((*shape, 3), dtype='f4')
    densities, macs, durations, times, samples = [], [], [], [], []
    state = None
    macro = 0
    bytes_written = 0
    create = manta.Solver
    advect = manta.advectSemiLagrange

    def make_solver(*pos, **opts):
        nonlocal state
        state = create(*pos, **opts)
        return state

    def before_advect(*pos, **opts):
        nonlocal macro, bytes_written
        if opts['grid'] is not opts['vel']:
            manta.copyGridToArrayReal(source=opts['grid'], target=rho)
            manta.copyGridToArrayMAC(source=opts['vel'], target=velocity)
            densities.append(np.ascontiguousarray(rho[:, ::-1, :][None]))
            macs.append(velocity.copy())
            durations.append(float(state.timestep))
            if sum(durations) > .500001:
                raise ValueError('Observed a solver interval longer than one macro')
            if abs(sum(durations) - .5) < 1e-6:
                count = 1 if macro < args.burn else args.samples_per_macro
                for first, stop in sample_spans(durations, count):
                    number = len(samples)
                    field = cache / 'density' / f'{number:03d}.npz'
                    flow = cache / 'velocity' / f'{number:03d}.npz'
                    allowance = rho.nbytes + (stop - first) * velocity.nbytes + 1024**2
                    if (bytes_written + allowance > args.artifact_mib * 1024**2
                            or shutil.disk_usage(cache).free - allowance < 2 * 1024**3):
                        raise RuntimeError('Billowy sample storage allowance or disk reserve exceeded')
                    np.savez_compressed(field, density=densities[first])
                    np.savez(flow, mac=np.stack(macs[first:stop]), dt=np.array(durations[first:stop], dtype='f8'))
                    bytes_written += field.stat().st_size + flow.stat().st_size
                    times.append(durations[first:stop])
                    samples.append({'macro': macro, 'first_substep': first, 'stop_substep': stop,
                                    'time': macro * .5 + sum(durations[:first])})
                macro += 1
                densities.clear()
                macs.clear()
                durations.clear()
        return advect(*pos, **opts)

    argv = sys.argv
    try:
        sys.argv = [str(args.scene), '--helper-dir', str(args.scene.parent), '--output',
                    str(directory / 'legacy'), '--mode', 'generate', '--nx', str(args.resolution),
                    '--burn', str(args.burn), '--frames', str(args.review_macros)]
        manta.Solver = make_solver
        manta.advectSemiLagrange = before_advect
        runpy.run_path(str(args.scene), run_name='__main__')
    finally:
        manta.Solver, manta.advectSemiLagrange, sys.argv = create, advect, argv
    if durations or macro != args.burn + args.review_macros:
        raise ValueError('Incomplete billowy native capture')
    (directory / 'capture.json').write_text(json.dumps({'samples': samples, 'observed_dt': times}, indent=2) + '\n')


def numerical_sources():
    from neural_flow_style.features.export import digest
    from neural_flow_style.reproductions.enst_billowy_trajectory import sources

    return {**sources(), Path(__file__).name: digest(Path(__file__))}


def audit(output, shape, burn, samples_per_macro):
    from neural_flow_style.features.export import digest
    from neural_flow_style.reproductions.enst_billowy_trajectory import read

    cap = read(output / 'capture.json')
    legacy = read(output / 'legacy/simulation.json')
    verify_timeline(cap, legacy, burn, samples_per_macro)
    saved = []
    for frame, (row, steps) in enumerate(zip(cap['samples'], cap['observed_dt'], strict=True)):
        field = output / 'cache/density' / f'{frame:03d}.npz'
        velocity = output / 'cache/velocity' / f'{frame:03d}.npz'
        with np.load(field, allow_pickle=False) as arr:
            values = arr['density']
        with np.load(velocity, allow_pickle=False) as arr:
            dt, mac = arr['dt'], arr['mac']
        if (values.shape != (1, *shape) or values.dtype != np.float32 or not np.isfinite(values).all()
                or values.min() < 0 or mac.shape != (len(steps), *shape, 3) or mac.dtype != np.float32
                or not np.isfinite(mac).all() or dt.dtype != np.float64 or not np.array_equal(dt, steps)):
            raise ValueError(f'Invalid billowy state or velocity packet at sample {frame}')
        review_macro = row['macro'] - burn
        if review_macro >= 0 and row['first_substep'] == 0:
            with np.load(output / 'legacy/density' / f'{review_macro:03d}.npz', allow_pickle=False) as arr:
                if not np.array_equal(values, arr['density']):
                    raise ValueError(f'Native-sampled density disagrees with the ordinary macro at {frame}')
            if review_macro in (4, 8):
                with np.load(output / 'legacy/velocity' / f'{review_macro:03d}.npz', allow_pickle=False) as arr:
                    if not np.array_equal(mac[0], arr['x']):
                        raise ValueError(f'Native MAC differs from the ordinary snapshot at {frame}')
        saved.append(dict(frame=frame, path=f'density/{field.name}', sha256=digest(field),
                          velocity=f'velocity/{velocity.name}', velocity_sha256=digest(velocity),
                          substeps=len(steps), **row))
    return saved


def execute(args):
    from neural_flow_style.data.enst import DensityFrames
    from neural_flow_style.features.export import digest
    from neural_flow_style.optimization.enst_training import storage_admit
    from neural_flow_style.reproductions.enst_billowy_trajectory import RESOURCE, simulator, write

    output = args.output
    identity = simulator(args.build, args.build_evidence)
    refs = numerical_sources()
    shape = (args.resolution, args.resolution * 3 // 2, args.resolution)
    runtime = identity['runtime']
    environment = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS='1',
                       CUDA_VISIBLE_DEVICES='', PYTHONHOME=runtime['base_prefix'], PYTHONPATH=runtime['site_packages'])
    environment['PATH'] = str(args.build / 'environment/bin') + os.pathsep + environment.get('PATH', '')
    cmd = [str(args.build / 'build/manta'), str(Path(__file__).resolve()), '--observe', '--scene',
           str(RESOURCE / 'enst_large_puff_scene_v2.py'), '--output', str(output), '--resolution',
           str(args.resolution), '--burn', str(args.burn), '--review-macros', str(args.review_macros),
           '--samples-per-macro', str(args.samples_per_macro), '--artifact-mib', str(args.artifact_mib)]
    report = dict(complete=False, passed=False, kind=KIND, simulator=identity, command=cmd, sources=refs,
                  grid_zyx=list(shape), burn=args.burn, review_macros=args.review_macros,
                  samples_per_macro=args.samples_per_macro, review_frames=args.samples_per_macro * args.review_macros)
    start = time.monotonic()
    try:
        storage_admit(output, cap=args.artifact_mib * 1024**2)
        with (output / 'simulation.log').open('x') as stream:
            subprocess.run(cmd, env=environment, stdout=stream, stderr=subprocess.STDOUT, timeout=args.timeout, check=True)
        saved = audit(output, shape, args.burn, args.samples_per_macro)
        if numerical_sources() != refs or simulator(args.build, args.build_evidence) != identity:
            raise ValueError('Billowy source files or simulator identity changed during capture')
        origin = dict(kind=KIND, scene_sha256=refs['enst_large_puff_scene_v2.py'],
                      observer_sha256=refs[Path(__file__).name], binary_sha256=identity['binary_sha256'],
                      capture_sha256=digest(output / 'capture.json'), simulation_sha256=digest(output / 'legacy/simulation.json'),
                      velocity_layout='native MAC lower faces in ZYX/XYZ, Y up, cell lengths per unit time')
        manifest = output / 'cache/manifest.json'
        write(manifest, dict(schema_version=1, complete=True, grid_xyz=list(reversed(shape)), frame_start=0,
                             frame_count=len(saved), source_provenance=origin, saved=saved))
        DensityFrames(manifest.parent).verify()
        report.update(complete=True, passed=True, origin=origin, manifest_sha256=digest(manifest),
                      total_frames=len(saved), total_substeps=sum(i['substeps'] for i in saved),
                      storage=storage_admit(output, cap=args.artifact_mib * 1024**2))
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - start
        write(output / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path)
    parser.add_argument('--build-evidence', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resolution', type=int, choices=(8, 64), default=64)
    parser.add_argument('--burn', type=int, default=16)
    parser.add_argument('--review-macros', type=int, default=30)
    parser.add_argument('--samples-per-macro', type=int, choices=range(1, 5), default=3)
    parser.add_argument('--artifact-mib', type=int, default=3072)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--scene', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--observe', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.observe:
        return observe(args)
    from neural_flow_style.diagnostics.examples import admit_owner
    from neural_flow_style.paths import ROOT
    from neural_flow_style.reproductions.enst_billowy_trajectory import simulator, write
    from neural_flow_style.runtime.linux import GIB, run_job

    if args.build is None or args.build_evidence is None:
        parser.error('Provide the qualified Mantaflow build and its evidence')
    args.output, args.build, args.build_evidence = (p.resolve() for p in (args.output, args.build, args.build_evidence))
    if (not args.output.is_relative_to(ROOT / 'outputs') or args.burn < 0
            or min(args.review_macros, args.artifact_mib, args.threads, args.timeout) < 1):
        parser.error('Use a fresh workspace outputs path and positive run limits')
    if args.worker:
        return execute(args)
    simulator(args.build, args.build_evidence)
    args.output.mkdir(parents=True, exist_ok=False)
    owner = run_job([sys.executable, '-m', MODULE, *sys.argv[1:], '--worker'], args.output / 'run.log',
                    timeout=args.timeout + 60, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=args.threads)
    write(args.output / 'owner.json', owner)
    admit_owner(owner, True)


if __name__ == '__main__':
    main()
