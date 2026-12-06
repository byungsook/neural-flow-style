"""Authored 3D FLIP dam-break scene for the provisioned Mantaflow executable.

Run through nfs lnst simulate, not the Torch interpreter. This is a new test
scene, not the LNST paper's SPlisHSPlasH chocolate simulation.
"""
from manta import *
import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--resolution', type=int, default=32)
parser.add_argument('--frames', type=int, default=20)
parser.add_argument('--scene', choices=('liquid', 'dambreak3d'), default='liquid')
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
profiles = json.loads((Path(__file__).resolve().parents[1] /
    'resources/configs/lnst-liquid-source-v1.json').read_text())['profiles']
profile = profiles[args.scene]
(args.output / 'scene.json').write_text(json.dumps({'scene': args.scene, 'profile': profile}, indent=2) + '\n')
res = args.resolution
solver = Solver(name='lnst-liquid', gridSize=vec3(res, res, res), dim=3)
solver.timestep = .5
flags = solver.create(FlagGrid)
velocity = solver.create(MACGrid)
old_velocity = solver.create(MACGrid)
pressure = solver.create(RealGrid)
weight = solver.create(VecGrid)
particles = solver.create(BasicParticleSystem)
particle_velocity = particles.create(PdataVec3)
particle_position = particles.create(PdataVec3)
particle_id = particles.create(PdataInt)
flags.initDomain(boundaryWidth=1)
box = Box(parent=solver, p0=vec3(*(res * value for value in profile['box_min_xyz'])),
          p1=vec3(*(res * value for value in profile['box_max_xyz'])))
flags.updateFromLevelset(box.computeLevelset())
sampleFlagsWithParticles(flags=flags, parts=particles, discretization=2, randomness=0.)
count = particles.pySize()
identifiers = (np.arange(count, dtype=np.int32) * 7 + 19)
copyArrayToPdataInt(source=identifiers, target=particle_id)
for frame in range(args.frames):
    particles.advectInGrid(flags=flags, vel=velocity, integrationMode=IntRK4, deleteInObstacle=False)
    particles.projectOutOfBnd(flags=flags, bnd=2.)
    mapPartsToMAC(vel=velocity, flags=flags, velOld=old_velocity, parts=particles,
                  partVel=particle_velocity, weight=weight)
    extrapolateMACFromWeight(vel=velocity, distance=2, weight=weight)
    markFluidCells(parts=particles, flags=flags)
    addGravity(flags=flags, vel=velocity, gravity=vec3(0, -.06, 0))
    setWallBcs(flags=flags, vel=velocity)
    solvePressure(flags=flags, vel=velocity, pressure=pressure, cgAccuracy=1e-5)
    setWallBcs(flags=flags, vel=velocity)
    extrapolateMACSimple(flags=flags, vel=velocity)
    flipVelocityUpdate(vel=velocity, velOld=old_velocity, flags=flags, parts=particles,
                       partVel=particle_velocity, flipRatio=.97)
    particles.getPosPdata(target=particle_position)
    xyz = np.empty((count, 3), dtype=np.float32)
    ids = np.empty(count, dtype=np.int32)
    copyPdataToArrayVec3(source=particle_position, target=xyz)
    copyPdataToArrayInt(source=particle_id, target=ids)
    if particles.pySize() != count or not np.array_equal(ids, identifiers):
        raise RuntimeError('Unexpected particle birth, death or ID change')
    np.savez_compressed(args.output / ('frame-%03d.npz' % frame),
        positions=(xyz[:, [2, 1, 0]] / res).astype(np.float32), ids=ids.astype(np.int64),
        density=np.full((count, 1), 1000., dtype=np.float32),
        color=np.tile(np.array(profile['color_rgb'], dtype=np.float32), (count, 1)))
    solver.step()
    print(json.dumps({'frame': frame, 'particles': count, 'simulation_time': solver.timeTotal}), flush=True)
