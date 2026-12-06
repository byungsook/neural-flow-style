"""Generate a moving Stanford Bunny smoke input in the pinned Mantaflow runtime."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import numpy as np

from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.diagnostics.examples import admit_owner
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.enst_training import storage_admit
from neural_flow_style.paths import BUNDLED_REFERENCE, RESOURCE_ROOT
from neural_flow_style.rendering.scene import write_json
from neural_flow_style.runtime.linux import GIB, run_job
from neural_flow_style.simulation.generate import build_identity

ARCHIVE_HASH = 'a5720bd96d158df403d153381b8411a727a1d73cff2f33dc9b212d6f75455b84'
ARCHIVE_URL = 'https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz'
REPOSITORY_URL = 'https://graphics.stanford.edu/data/3Dscanrep/'
MEMBER = 'bunny/reconstruction/bun_zipper.ply'
SCENE = RESOURCE_ROOT/'experiments/enst_bunny_smoke.py'


def write_mesh(archive, destination):
    if digest(archive) != ARCHIVE_HASH:
        raise ValueError('The official Stanford Bunny archive hash changed')
    with tarfile.open(archive) as downloaded:
        member = downloaded.getmember(MEMBER)
        if not member.isfile() or member.size != 3033195:
            raise ValueError('Unexpected Bunny archive member')
        with downloaded.extractfile(member) as stream:
            fields = stream.read().decode('ascii').splitlines()
    split = fields.index('end_header')+1
    if fields[:2] != ['ply', 'format ascii 1.0']:
        raise ValueError('Expected the archived ASCII reconstruction')
    vertices, triangles = 35947, 69451
    if len(fields) != split+vertices+triangles:
        raise ValueError('Unexpected reconstructed mesh size')
    xyz = np.array([line.split()[:3] for line in fields[split:split+vertices]], dtype=np.float64)
    faces = np.array([line.split() for line in fields[split+vertices:]], dtype=np.int64)
    if (xyz.shape != (vertices,3) or faces.shape != (triangles,4) or not np.isfinite(xyz).all()
            or not (faces[:,0] == 3).all() or faces[:,1:].min() < 0 or faces[:,1:].max() >= vertices):
        raise ValueError('Invalid archived triangle reconstruction')
    lo,hi = xyz.min(axis=0),xyz.max(axis=0)
    center = (lo+hi)/2
    center[1] = lo[1]
    placed = (xyz-center)*(.51/(hi-lo)[1])+[.5,.075,.5]
    with destination.open('x') as out:
        for x,y,z in placed:
            out.write(f'v {x:.12g} {y:.12g} {z:.12g}\n')
        for i,j,k in faces[:,1:]+1:
            out.write(f'f {i} {j} {k}\n')
    return {'archive_url': ARCHIVE_URL, 'archive_sha256': ARCHIVE_HASH, 'scan_repository': REPOSITORY_URL,
            'member': MEMBER, 'vertices': vertices, 'triangles': triangles, 'obj_sha256': digest(destination),
            'mesh_bounds_xyz': [placed.min(axis=0).tolist(),placed.max(axis=0).tolist()]}


def generate(args):
    origin = Path(json.loads((args.build/'report.json').read_text())['source'])
    identity = build_identity(args.build, args.build_evidence, origin, BUNDLED_REFERENCE)
    n = args.resolution
    shape = (n, 3*n//2,n)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    reserve_output = math.prod(shape)*args.frames*4
    storage_admit(root, additional=reserve_output, cap=args.artifact_gib*GIB)
    model = root/'input.obj'
    asset = write_mesh(args.archive, model)
    runtime = identity['runtime']
    env = dict(os.environ, OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='',
               PYTHONHOME=runtime['base_prefix'], PYTHONPATH=runtime['site_packages'])
    env['PATH'] = str(args.build/'environment/bin')+os.pathsep+env.get('PATH','')
    cache = root/'cache'
    density = cache/'density'
    command = [str(args.build/'build/manta'), str(SCENE), '--output', str(density), '--mesh', str(model),
               '--resolution', str(n), '--frames', str(args.frames)]
    scene_digest = digest(SCENE)
    started = time.perf_counter()
    report = {'complete': False, 'passed': False, 'grid_xyz': list(reversed(shape)), 'source': asset,
              'simulator': identity, 'scene_sha256': scene_digest, 'command': command, 'scope':
              'Local dynamic Mantaflow smoke initialized from the Stanford Bunny scan. Figure 8 source substitution.'}
    try:
        with (root/'simulation.log').open('x') as log:
            subprocess.run(command, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT, timeout=21600, check=True)
        report['simulation_seconds'] = time.perf_counter()-started
        paths = sorted(density.glob('*.npz'))
        if [p.stem for p in paths] != [f'{frame:03d}' for frame in range(args.frames)]:
            raise ValueError('Incomplete generated Bunny density sequence')
        records = [{'frame': frame, 'path': f'density/{p.name}', 'sha256': digest(p)}
                   for frame, p in enumerate(paths)]
        if len({r['sha256'] for r in records}) < 2:
            raise ValueError('Bunny smoke did not evolve')
        if digest(SCENE) != scene_digest or digest(model) != asset['obj_sha256'] or digest(args.archive) != ARCHIVE_HASH:
            raise ValueError('Bunny scene or source asset changed')
        if build_identity(args.build, args.build_evidence, origin, BUNDLED_REFERENCE) != identity:
            raise ValueError('Pinned Mantaflow build changed')
        cache_manifest = cache/'manifest.json'
        write_json(cache_manifest, {'schema_version': 1, 'complete': True, 'grid_xyz': list(reversed(shape)),
            'frame_start': 0, 'frame_count': args.frames, 'saved': records,
            'source_provenance': {'scene_sha256': scene_digest, 'build': identity, 'asset': asset,
                'coordinates': 'CZYX, Y reversed from Mantaflow', 'frame_interval': .5,
                'normalization': 1., 'scope': report['scope']}})
        checked = DensityFrames(cache)
        observation = []
        for frame in checked.frames:
            field = checked.load(frame)
            mass = float(field.sum(dtype=np.float64))
            if mass <= 0:
                raise ValueError(f'Bunny smoke is empty at frame {frame}')
            y_mass = field.sum(axis=(0, 1, 3), dtype=np.float64)
            centroid_y = float(y_mass @ (shape[1]-.5-np.arange(shape[1]))/mass)
            observation.append(dict(frame=frame, mass=mass, upward_centroid_cells=centroid_y))
        checked.verify()
        report['saved'] = observation
        report.update(complete=True, passed=True, cache_sha256=digest(root/'cache/manifest.json'),
                      storage=storage_admit(root, cap=args.artifact_gib*GIB), frame_count=args.frames)
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter()-started
        write_json(root/'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('archive','build','build-evidence','output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--resolution', type=int, default=200)
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--artifact-gib', type=float, default=8.)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.resolution < 32 or args.resolution%8 or args.frames < 2
            or not math.isfinite(args.artifact_gib) or args.artifact_gib <= 0):
        parser.error('Resolution must be a multiple of 8 and at least 32, with at least two frames and a positive storage cap')
    for name in ('archive','build','build_evidence','output'):
        setattr(args,name,getattr(args,name).resolve())
    if args.worker:
        generate(args)
        return
    from neural_flow_style.runtime.execution import launch_worker
    owner = args.output.with_name(args.output.name + '-owner')
    launch_worker(
        [sys.executable, '-m', 'neural_flow_style.simulation.enst_bunny', *sys.argv[1:], '--worker'],
        owner, timeout=22200, cpu_cores=8, threads=None,
    )


if __name__ == '__main__':
    main()
