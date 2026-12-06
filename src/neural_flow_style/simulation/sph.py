"""Execute historical SPH scene adaptations and certify canonical particle caches."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np

from neural_flow_style.features.export import digest
from neural_flow_style.particles.cache import write_cache
from neural_flow_style.paths import PACKAGE_ROOT, ROOT, worker_environment


def execute(args, output):
    python = args.sph_python.absolute()
    if not python.is_file():
        raise ValueError('Prepare nfs runtime prepare sph --execute first')
    sources = {name: digest(PACKAGE_ROOT / name) for name in ('simulation/sph.py', 'simulation/sph_worker.py', 'scenes/lnst_sph.py')}
    command = [str(python), '-m', 'neural_flow_style.simulation.sph_worker', '--scene', args.scene,
               '--resolution', str(args.resolution), '--frames', str(args.frames), '--output', str(output / 'raw')]
    with (output / 'simulation.log').open('x') as log:
        environment = dict(worker_environment(), OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='8')
        subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                       timeout=args.budget_seconds, check=True)
    metadata = json.loads((output / 'raw/manifest.json').read_text())
    frames = []
    for entry in metadata['frames']:
        path = output / 'raw' / entry['path']
        if digest(path) != entry['sha256']:
            raise ValueError('SPH particle export changed')
        with np.load(path, allow_pickle=False) as data:
            frames.append({name: data[name] for name in data.files})
    if all(np.array_equal(frames[0]['positions'], frame['positions']) for frame in frames[1:]):
        raise ValueError('SPH simulation has no motion')
    if any(digest(PACKAGE_ROOT / name) != sha for name, sha in sources.items()):
        raise ValueError('Scene/worker changed during simulation')
    manifest = write_cache(output / 'cache', frames, domain=tuple(metadata['domain']),
        resolution=tuple(metadata['resolution']), radius=metadata['radius'], neighbors=metadata['neighbors'],
        input_kind='simulation', density_units='physical-rest-density', description=metadata['scope'])
    manifest.update(simulation_provenance_verified=True, simulation=metadata, sources=sources,
        raw_manifest=dict(path=str((output / 'raw/manifest.json').resolve()), sha256=digest(output / 'raw/manifest.json')))
    (output / 'cache/manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return dict(complete=True, passed=True, scene=args.scene, frames=len(frames),
        particle_counts=[len(frame['ids']) for frame in frames], cache=str(output / 'cache'), identity=metadata)
