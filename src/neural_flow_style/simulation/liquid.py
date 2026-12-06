"""Owned liquid simulation and conversion to stable-ID particle caches."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import numpy as np

from neural_flow_style.features.export import digest
from neural_flow_style.particles.cache import write_cache
from neural_flow_style.paths import BUNDLED_REFERENCE, PACKAGE_ROOT, RESOURCE_ROOT
from neural_flow_style.simulation.generate import build_identity


def execute(args, output):
    identity = build_identity(args.build, args.build_evidence, args.source, BUNDLED_REFERENCE)
    scene = PACKAGE_ROOT / 'scenes/liquid_manta.py'
    script_sha = digest(scene)
    profiles = RESOURCE_ROOT / 'configs/lnst-liquid-source-v1.json'
    profiles_sha = digest(profiles)
    profile = json.loads(profiles.read_text())['profiles'][args.scene]
    runtime = identity['runtime']
    environment = dict(os.environ, OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1',
        CUDA_VISIBLE_DEVICES='', PYTHONHOME=runtime['base_prefix'], PYTHONPATH=runtime['site_packages'])
    command = [str((args.build / 'build/manta').resolve()), str(scene), '--output', str(output / 'raw'),
               '--resolution', str(args.resolution), '--frames', str(args.frames), '--scene', args.scene]
    with (output / 'simulation.log').open('x') as log:
        subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=args.budget_seconds)
    frames = []
    for index in range(args.frames):
        with np.load(output / 'raw' / f'frame-{index:03d}.npz', allow_pickle=False) as archive:
            frames.append({name: archive[name] for name in archive.files})
    if len(frames) > 1 and all(np.array_equal(frames[0]['positions'], frame['positions']) for frame in frames[1:]):
        raise ValueError('Liquid simulation produced no particle motion')
    actual_scene = json.loads((output / 'raw/scene.json').read_text())
    if actual_scene != {'scene': args.scene, 'profile': profile}:
        raise ValueError('Loaded FLIP source profile differs from selected scene')
    if (identity != build_identity(args.build, args.build_evidence, args.source, BUNDLED_REFERENCE)
            or digest(scene) != script_sha or digest(profiles) != profiles_sha):
        raise ValueError('Simulator or scene changed during generation')
    manifest = write_cache(output / 'cache', frames, domain=(1., 1., 1.),
        resolution=(args.resolution * 2,) * 3, radius=1 / (args.resolution * 4),
        neighbors=3, description=profile['description'] + '; no particle resampling; constant rest-density labels',
        input_kind='simulation', density_units='physical-rest-density')
    manifest.update(simulation_provenance_verified=True, simulation={
        'method': 'Mantaflow FLIP, .97 blend, closed box, pressure tolerance 1e-5',
        'scene_sha256': script_sha, 'build': identity, 'resolution': args.resolution,
        'scene': args.scene, 'profile': profile, 'profiles_sha256': profiles_sha,
        'timestep': .5, 'gravity_grid': [0., -.06, 0.],
        'particle_discretization': 2, 'resampling': False,
        'scope': 'Authored liquid experiment, not an original LNST simulation reproduction'})
    (output / 'cache/manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return {'complete': True, 'passed': True, 'identity': manifest['simulation'],
            'frames': args.frames, 'particles': len(frames[0]['ids']), 'cache': str(output / 'cache')}
