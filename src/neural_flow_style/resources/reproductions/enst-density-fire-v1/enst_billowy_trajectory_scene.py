"""Observe the packaged MIT-licensed billowy Mantaflow scene at density advection."""
import argparse
import json
from pathlib import Path
import runpy
import shutil
import sys

import manta
import numpy as np


def capture(arguments):
    scene = Path(__file__).with_name('enst_large_puff_scene_v2.py')
    shape = (arguments.resolution, arguments.resolution * 3 // 2, arguments.resolution)
    cache = arguments.output / 'cache'
    for name in ('density', 'velocity'):
        (cache / name).mkdir(parents=True, exist_ok=False)
    legacy = arguments.output / 'legacy'
    density = np.empty(shape, dtype=np.float32)
    mac = np.empty(shape + (3,), dtype=np.float32)
    states, steps, lengths = [], [], []
    solver = None
    advect = manta.advectSemiLagrange
    create_solver = manta.Solver
    trajectory_bytes = 0

    def observe_solver(*args, **kwargs):
        nonlocal solver
        solver = create_solver(*args, **kwargs)
        return solver

    def observe_advection(*args, **kwargs):
        nonlocal trajectory_bytes
        # The original scene advects its RealGrid before advecting the MACGrid.
        if kwargs['grid'] is not kwargs['vel']:
            if not steps:
                manta.copyGridToArrayReal(source=kwargs['grid'], target=density)
            manta.copyGridToArrayMAC(source=kwargs['vel'], target=mac)
            steps.append(mac.copy())
            lengths.append(float(solver.timestep))
            end = sum(lengths)
            if end > .500001:
                raise ValueError('Observed more than one half-unit macro interval')
            if abs(end - .5) <= 1e-6:
                estimate = density.nbytes + sum(a.nbytes for a in steps) + 1024**2
                if (trajectory_bytes + estimate > arguments.artifact_mib * 1024**2
                        or shutil.disk_usage(cache).free - estimate < 2 * 1024**3):
                    raise RuntimeError('Billowy trajectory artifact allowance or disk reserve exceeded')
                number = len(states)
                field = cache / 'density' / f'{number:03d}.npz'
                flow = cache / 'velocity' / f'{number:03d}.npz'
                np.savez_compressed(field, density=np.ascontiguousarray(density[:, ::-1, :][None]))
                np.savez(flow, mac=np.stack(steps), dt=np.asarray(lengths, dtype=np.float64))
                trajectory_bytes += field.stat().st_size + flow.stat().st_size
                states.append(list(lengths))
                steps.clear()
                lengths.clear()
        return advect(*args, **kwargs)

    original_argv = sys.argv
    try:
        sys.argv = [str(scene), '--helper-dir', str(scene.parent), '--output', str(legacy),
                    '--mode', 'generate', '--nx', str(arguments.resolution), '--burn',
                    str(arguments.burn), '--frames', str(arguments.frames)]
        manta.Solver = observe_solver
        manta.advectSemiLagrange = observe_advection
        runpy.run_path(str(scene), run_name='__main__')
    finally:
        manta.Solver = create_solver
        manta.advectSemiLagrange = advect
        sys.argv = original_argv
    if steps or len(states) != arguments.burn + arguments.frames:
        raise ValueError('Incomplete billowy density/advection observation')
    (arguments.output / 'capture.json').write_text(json.dumps(
        {'observed_dt': states, 'trajectory_bytes': trajectory_bytes}, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resolution', type=int, required=True)
    parser.add_argument('--burn', type=int, required=True)
    parser.add_argument('--frames', type=int, required=True)
    parser.add_argument('--artifact-mib', type=int, required=True)
    capture(parser.parse_args())
