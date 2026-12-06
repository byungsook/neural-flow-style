"""Generate an independent obstacle-jet volume for ENST generalization checks.

Reuse the licensed bundled Mantaflow generator and an already qualified
simulator build. Only command-line source, resolution and obstacle parameters
change. This is a new simulated input, not the authors' Houdini billowy scene.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from neural_flow_style.data.cache import import_cache
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.enst_training import GIB, storage_admit
from neural_flow_style.paths import BUNDLED_REFERENCE, PACKAGE_ROOT
from neural_flow_style.simulation.generate import build_identity, validate_raw


def execute(args):
    source = Path(json.loads((args.build / 'report.json').read_text())['source'])
    identity = build_identity(args.build, args.build_evidence, source, BUNDLED_REFERENCE)
    shape = (args.resolution, args.resolution * 3 // 2, args.resolution)
    sources = {name: digest(PACKAGE_ROOT / Path(name.replace('.', '/')).with_suffix('.py'))
               for name in ('simulation.enst', 'simulation.generate', 'simulation.build', 'data.cache', 'runtime.linux')}
    args.output.mkdir(parents=True, exist_ok=False)
    # Raw density + MAC velocity + canonical density, without assuming compression.
    storage_admit(args.output, additional=shape[0] * shape[1] * shape[2] * args.frames * 20,
                  cap=args.artifact_gib * GIB)
    runtime = identity['runtime']
    environment = dict(os.environ, OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='',
                       PYTHONHOME=runtime['base_prefix'], PYTHONPATH=runtime['site_packages'])
    environment['PATH'] = str(args.build / 'environment/bin') + os.pathsep + environment.get('PATH', '')
    command = [str((args.build / 'build/manta').absolute()), str(BUNDLED_REFERENCE / 'scene/smoke_gun.py'),
               '--data_dir', str(args.output / 'raw'), '--num_frames', str(args.frames),
               '--resolution_x', str(shape[2]), '--resolution_y', str(shape[1]), '--resolution_z', str(shape[0])]
    scene = getattr(args, 'scene', 'obstacle-jet')
    if scene == 'obstacle-jet':
        command += ['--src_x_pos', '.18', '--src_y_pos', '.4', '--src_z_pos', '.5', '--src_radius', '.09',
                    '--src_inflow', '4', '--strength', '.06', '--obstacle', 'True']
    report = {'schema_version': 1, 'complete': False, 'passed': False, 'identity': identity,
              'source': sources, 'command': command, 'frames': args.frames, 'grid_xyz': list(reversed(shape)),
              'input_kind': 'simulation', 'scene': scene,
              'scope': f'Actual {scene} adaptation using unchanged bundled generator; no Houdini equivalence'}
    began = time.perf_counter()
    try:
        with (args.output / 'simulation.log').open('x') as log:
            subprocess.run(command, env=environment, cwd=BUNDLED_REFERENCE, stdout=log, stderr=subprocess.STDOUT,
                           timeout=6 * 3600, check=True)
        report['saved'] = validate_raw(args.output / 'raw', args.frames, shape)
        if build_identity(args.build, args.build_evidence, source, BUNDLED_REFERENCE) != identity:
            raise ValueError('Qualified simulator changed during generation')
        cache = import_cache(args.output / 'raw', args.output / 'cache', 0, args.frames, 'simulation',
                             f'ENST {scene} adaptation; density CZYX with reversed Y', storage='reference-velocity')
        if not cache['complete']:
            raise ValueError('Independent ENST cache import failed')
        if sources != {name: digest(PACKAGE_ROOT / Path(name.replace('.', '/')).with_suffix('.py')) for name in sources}:
            raise ValueError('ENST scene-generation implementation changed')
        report.update(complete=True, passed=True, cache_manifest_sha256=digest(args.output / 'cache/manifest.json'),
                      storage=storage_admit(args.output, cap=args.artifact_gib * GIB))
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter() - began
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('build', 'build-evidence', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--resolution', type=int, default=128)
    parser.add_argument('--scene', choices=('smoke', 'obstacle-jet'), default='obstacle-jet',
                        help='Unchanged smoke emitter defaults or independent obstacle-jet parameters')
    parser.add_argument('--frames', type=int, default=32)
    parser.add_argument('--artifact-gib', type=int, default=3)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.resolution < 32 or args.resolution % 8 or args.frames < 4 or args.artifact_gib < 1:
        parser.error('Resolution >=32 and multiple of eight, at least four frames and positive artifact budget required')
    for name in ('build', 'build_evidence', 'output'):
        setattr(args, name, getattr(args, name).absolute())
    if args.worker:
        execute(args)
        return
    from neural_flow_style.runtime.execution import launch_worker
    owner_dir = args.output.parent / (args.output.name + '-owner')
    launch_worker(
        [sys.executable, '-m', 'neural_flow_style.simulation.enst', *sys.argv[1:], '--worker'],
        owner_dir, timeout=6 * 3600 + 300, cpu_cores=8,
    )


if __name__ == '__main__':
    main()
