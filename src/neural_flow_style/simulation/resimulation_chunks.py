"""Run billowy resampling across owned, hash-bound ranges from initialization."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

import numpy as np

from neural_flow_style.data.billowy_trajectory import BillowyTrajectory
from neural_flow_style.diagnostics.examples import admit_owner
from neural_flow_style.features.export import digest
from neural_flow_style.paths import PACKAGE_ROOT, ROOT
from neural_flow_style.runtime.linux import GIB, host_memory, run_job

MODULE = 'neural_flow_style.simulation.resimulation_chunks'
KIND = 'lnst-owned-particle-segments-v1'
FILES = ('simulation/resimulation_chunks.py', 'simulation/resimulation.py', 'particles/cache.py',
         'particles/sampling.py', 'particles/reconstruction.py', 'data/cache.py', 'data/billowy_trajectory.py')
SETTINGS = ('steps', 'lr', 'kernel_scale', 'kernels', 'threshold')


def read(path):
    return json.loads(path.read_text())


def publish(path, value):
    temporary = path.with_name('.' + path.name + '.pending')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def state_identity(frame, positions, ids, next_id):
    if (positions.dtype != np.float32 or positions.shape != (len(ids), 3) or not np.isfinite(positions).all()
            or ids.dtype != np.int64 or not len(ids) or not np.array_equal(ids, np.arange(len(ids), dtype=np.int64))
            or next_id != len(ids)):
        raise ValueError('Billowy boundary requires original float32 positions and consecutive int64 birth IDs')
    return dict(frame=frame, next_id=next_id, positions_sha256=hashlib.sha256(positions.tobytes()).hexdigest(),
                ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest())


def recipe(args):
    trajectory = BillowyTrajectory(args.generation)
    if args.frames > len(trajectory.cache.frames):
        raise ValueError('Requested particle trajectory exceeds the simulated source')
    return dict(kind=KIND, generation=str(args.generation.resolve()), origin=trajectory.identity,
                frames=args.frames, start=args.save_start if args.save_start is not None else 0,
                stop=args.save_stop if args.save_stop is not None else args.frames,
                chunk_frames=args.chunk_frames, device=args.device, artifact_mib=args.artifact_mib,
                settings={key: getattr(args, key) for key in SETTINGS}, sources={s: digest(PACKAGE_ROOT / s) for s in FILES})


def accepted(root, start):
    return root / f'accepted-{start:03d}.json'


def segment(root, start):
    pointer = read(accepted(root, start))
    directory = root / pointer['attempt']
    if directory.parent != root or not directory.name.startswith(f'part-{start:03d}-'):
        raise ValueError('Invalid particle segment path')
    for name in ('owner.json', 'report.json', 'cache/manifest.json'):
        if digest(directory / name) != pointer['files'][name]:
            raise ValueError('Sealed particle segment evidence changed')
    admit_owner(read(directory / 'owner.json'), True)
    report = read(directory / 'report.json')
    if not report.get('passed') or not report.get('complete') or report['cache_manifest_sha256'] != pointer['files']['cache/manifest.json']:
        raise ValueError('Successful particle segment is required')
    return directory, report, read(directory / 'cache/manifest.json')


def load_boundary(root, start, config):
    if not start:
        return None, None
    previous = start - config['chunk_frames']
    directory, report, manifest = segment(root, previous)
    identity = report['boundary']
    if (report['plan_sha256'] != digest(root / 'plan.json') or identity['frame'] != start - 1
            or manifest['simulation']['eulerian'] != config['origin']):
        raise ValueError('Predecessor came from another particle trajectory')
    entry = manifest['frames'][-1]
    archive = directory / 'cache' / entry['path']
    if entry['frame'] != start - 1 or digest(archive) != entry['sha256']:
        raise ValueError('Predecessor particle archive changed')
    with np.load(archive, allow_pickle=False) as data:
        positions, ids = data['positions'], data['ids']
    if identity != state_identity(start - 1, positions, ids, identity['next_id']):
        raise ValueError('Saved particle positions, IDs or birth cursor differ from the live solver boundary')
    return dict(positions=positions, ids=ids, next_id=identity['next_id']), digest(accepted(root, previous))


def compute(root, stage, start):
    import torch
    from neural_flow_style.simulation.resimulation import execute

    torch.set_num_threads(8)
    config = read(root / 'plan.json')
    stop = min(start + config['chunk_frames'], config['frames'])
    args = argparse.Namespace(generation=Path(config['generation']), generation_kind='billowy', frame_start=start,
                              frames=stop - start, device=config['device'], artifact_mib=config['artifact_mib'],
                              **config['settings'])
    if args.artifact_mib is not None:
        # Segment archives live under one user-specified output allowance.
        used = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
        args.artifact_mib -= (used + 1024**2 - 1) // 1024**2
    initial, parent = load_boundary(root, start, config)
    boundary = {}
    result = execute(args, stage, initial_state=initial, boundary=boundary)
    result.update(boundary=boundary, predecessor_sha256=parent, plan_sha256=digest(root / 'plan.json'))
    publish(stage / 'report.json', result)


def verified_segments(root, config):
    plan_sha = digest(root / 'plan.json')
    previous = None
    for start in range(0, config['frames'], config['chunk_frames']):
        directory, report, manifest = segment(root, start)
        stop = min(start + config['chunk_frames'], config['frames'])
        history = report['history']
        sim = manifest['simulation']
        if (report['predecessor_sha256'] != previous or report['plan_sha256'] != plan_sha
                or sim != report['identity'] or sim['eulerian'] != config['origin']
                or {k: config['sources'].get(k) for k in sim['sources']} != sim['sources']
                or sim['resimulated_frame_range'] != [start, stop]
                or {k: sim[k] for k in SETTINGS} != config['settings']
                or [r['frame'] for r in history] != list(range(start, stop))
                or [r['frame'] for r in manifest['frames']] != list(range(start, stop))
                or report['boundary']['frame'] != stop - 1):
            raise ValueError('Incomplete or inconsistent particle segment chain')
        previous = digest(accepted(root, start))
        yield directory, report, manifest, previous


def verify_chain(root, producer):
    config = read(root / 'plan.json')
    seals = [seal for _, _, _, seal in verified_segments(root, config)]
    if (producer['plan_sha256'] != digest(root / 'plan.json') or seals != producer['segment_sha256']
            or producer['identity']['eulerian'] != config['origin']
            or producer['identity']['resimulated_frame_range'] != [0, config['frames']]):
        raise ValueError('Particle producer differs from its owned segment chain')


def assemble(root, stage):
    config = read(root / 'plan.json')
    trajectory = BillowyTrajectory(Path(config['generation']))
    if trajectory.identity != config['origin'] or any(digest(PACKAGE_ROOT / s) != h for s, h in config['sources'].items()):
        raise ValueError('Particle source or numerical code changed')
    cache = stage / 'cache'
    cache.mkdir()
    rows, history, seals = [], [], []
    charged, seconds, peak_gpu, peak_host = 0., 0., 0, 0
    previous_count = None
    for directory, report, manifest, seal in verified_segments(root, config):
        seals.append(seal)
        history.extend(report['history'])
        owner = read(directory / 'owner.json')
        charged += owner['charged_seconds']
        seconds += report['elapsed_seconds']
        peak_gpu = max(peak_gpu, report['peak_cuda_bytes'] or 0)
        peak_host = max(peak_host, owner['peak_cgroup_bytes'])
        for row, entry in zip(report['history'], manifest['frames'], strict=True):
            frame = row['frame']
            source = trajectory.cache.entries[frame]
            origin = dict(density=source['sha256'])
            if frame:
                origin['previous_velocity'] = trajectory.cache.entries[frame - 1]['velocity_sha256']
            archive = directory / 'cache' / entry['path']
            if (archive.resolve().parent != (directory / 'cache').resolve() or digest(archive) != entry['sha256']
                    or row['particles'] != entry['particles'] or row['raw_sha256'] != origin
                    or row['advection_substeps'] != (len(trajectory.timesteps[frame - 1]) if frame else 0)
                    or len(row['pressure_losses']) != config['settings']['steps']
                    or not np.isfinite(row['pressure_losses']).all()
                    or previous_count is not None and previous_count + row['new_particles'] != row['particles']):
                raise ValueError('Stored particle state or its trajectory history changed')
            previous_count = row['particles']
            if config['start'] <= frame < config['stop']:
                name = f'frame-{len(rows):03d}.npz'
                os.link(archive, cache / name)
                rows.append(dict(entry, path=name))
    sim = dict(manifest['simulation'], resimulated_frame_range=[0, config['frames']],
               saved_frame_range=[config['start'], config['stop']], sources=config['sources'])
    manifest.update(frames=rows, simulation=sim)
    publish(cache / 'manifest.json', manifest)
    result = dict(complete=True, passed=True, kind=KIND, cache=str(root / 'cache'), frames=len(rows),
                  cache_manifest_sha256=digest(cache / 'manifest.json'), resimulated_frames=len(history),
                  history=history, particle_counts=[h['particles'] for h in history], identity=sim,
                  segment_sha256=seals, plan_sha256=digest(root / 'plan.json'),
                  elapsed_seconds=seconds, owned_conversion_seconds=charged, peak_segment_owner_bytes=peak_host,
                  peak_cuda_bytes=peak_gpu if config['device'] == 'cuda' else None, device=config['device'],
                  torch=report['torch'], artifact_cap_bytes=None if config['artifact_mib'] is None else config['artifact_mib']*1024**2,
                  disk_reserve_bytes=2*GIB)
    verify_chain(root, result)
    publish(stage / 'report.json', result)


def owned(root, stage, start, deadline):
    stage.mkdir()
    worker = [sys.executable, '-m', MODULE, str(root), str(stage), str(start)]
    while host_memory()['available_ram'] < 10 * GIB and time.monotonic() < deadline:
        time.sleep(1)
    owner = run_job(worker, stage / 'run.log', timeout=deadline - time.monotonic(), cap=None,
                    reserve=8*GIB, cwd=ROOT, cpu_cores=8)
    publish(stage / 'owner.json', owner)
    return owner


def run(args, root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.conversion.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = recipe(args)
        plan = root / 'plan.json'
        if plan.exists():
            if config != read(plan):
                raise ValueError('Resume using the same particle settings, source, code and chunk size')
        elif any(p.name != '.conversion.lock' for p in root.iterdir()):
            raise ValueError('Fresh directory or the matching segmented conversion required')
        else:
            publish(plan, config)
        if (root / 'owner.json').exists():
            admit_owner(read(root / 'owner.json'), True)
            verify_chain(root, read(root / 'report.json'))
            return
        deadline = time.monotonic() + args.budget_seconds
        for start in [*range(0, config['frames'], config['chunk_frames']), -1]:
            if start >= 0 and accepted(root, start).exists():
                segment(root, start)
                continue
            prefix = 'join' if start == -1 else f'part-{start:03d}'
            # A controller may itself stop after the worker and before publishing the accepted pointer.
            stages = sorted(root.glob(prefix + '-*'))
            stage = None
            for candidate in stages:
                receipt = candidate / 'owner.json'
                if receipt.exists():
                    owner = read(receipt)
                    if owner.get('exit_code') == 0 and not owner.get('stopped'):
                        stage = candidate
                        break
            while stage is None:
                stage = root / (prefix + '-' + uuid.uuid4().hex)
                owner = owned(root, stage, start, deadline)
                if owner.get('stopped') == 'host_headroom_reserve' and time.monotonic() < deadline:
                    stage = None
                    continue
                admit_owner(owner, True)
            admit_owner(read(stage / 'owner.json'), True)
            if start >= 0:
                files = {n: digest(stage / n) for n in ('owner.json', 'report.json', 'cache/manifest.json')}
                publish(accepted(root, start), dict(attempt=stage.name, files=files))
                segment(root, start)
            else:
                # Re-entry after any of these renames reuses the genuine successful verification owner.
                for name in ('cache', 'report.json', 'run.log', 'owner.json'):
                    if not (root / name).exists():
                        os.replace(stage / name, root / name)
                return


if __name__ == '__main__':
    directory, stage, start = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    if start == -1:
        assemble(directory, stage)
    else:
        compute(directory, stage, start)
