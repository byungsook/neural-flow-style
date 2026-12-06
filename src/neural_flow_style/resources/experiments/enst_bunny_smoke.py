"""Mantaflow input scene for the local Stanford Bunny smoke transfer."""
import argparse
from pathlib import Path

import numpy as np
from manta import (FlagGrid, MACGrid, Mesh, RealGrid, Solver, addBuoyancy,
                   advectSemiLagrange, copyGridToArrayReal, densityInflowMesh,
                   resetOutflow, setOpenBound, setWallBcs, solvePressure, vec3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--resolution', type=int, required=True)
    parser.add_argument('--frames', type=int, required=True)
    args = parser.parse_args()
    nx = nz = args.resolution
    ny = 3*nx//2
    args.output.mkdir(parents=True)
    solver = Solver(name='bunny_smoke', gridSize=vec3(nx, ny, nz), dim=3)
    solver.timestep = .5
    flags = solver.create(FlagGrid)
    velocity = solver.create(MACGrid)
    density = solver.create(RealGrid)
    pressure = solver.create(RealGrid)
    surface = solver.create(Mesh)
    flags.initDomain(boundaryWidth=1)
    flags.fillGrid()
    # FlagOutflow and FlagEmpty from the pinned Mantaflow defines.py.
    setOpenBound(flags, 1, 'xXyYzZ', 16 | 4)
    surface.load(str(args.mesh))
    surface.scale(vec3(nx))
    densityInflowMesh(flags=flags, density=density, mesh=surface, value=.92, cutoff=7, sigma=1.)
    velocity.setConst(vec3(0, .7*nx/200, 0))
    d = np.empty((nz, ny, nx), dtype=np.float32)
    for frame in range(args.frames):
        copyGridToArrayReal(target=d, source=density)
        field = np.ascontiguousarray(np.clip(d[:, ::-1, :], 0, 1)[None])
        np.savez_compressed(args.output/f'{frame:03d}.npz', density=field)
        print(frame, float(field.sum(dtype=np.float64)), flush=True)
        if frame + 1 < args.frames:
            advectSemiLagrange(flags=flags, vel=velocity, grid=density, order=2)
            advectSemiLagrange(flags=flags, vel=velocity, grid=velocity, order=2)
            resetOutflow(flags=flags, real=density)
            setWallBcs(flags=flags, vel=velocity)
            addBuoyancy(density=density, vel=velocity, gravity=vec3(0, -.0014, 0), flags=flags)
            solvePressure(flags=flags, vel=velocity, pressure=pressure, cgMaxIterFac=1.5, cgAccuracy=5e-4)
            setWallBcs(flags=flags, vel=velocity)
            density.multConst(.995)
            solver.step()


if __name__ == '__main__':
    main()
