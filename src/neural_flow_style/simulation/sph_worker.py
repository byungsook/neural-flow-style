"""Isolated SPlisHSPlasH worker; executed within the owner's cgroup."""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import sys

import numpy as np

from neural_flow_style.features.export import digest
from neural_flow_style.scenes.lnst_sph import scene
from neural_flow_style.paths import RESOURCE_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', choices=('chocolate', 'dambreak2d'), required=True)
    parser.add_argument('--resolution', type=int, default=128)
    parser.add_argument('--frames', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # The wheel bundles GLVND while Ubuntu's libGLX also loads system GLVND.
    # Loading system dispatch first avoids its conflicting ELF initialization.
    # No simulator library is modified. This applies only in this subprocess.
    ctypes.CDLL('libGLdispatch.so.0', mode=ctypes.RTLD_GLOBAL)
    import importlib.metadata
    import pysplishsplash as sph

    if importlib.metadata.version('pysplishsplash') != '2.16.1':
        raise ValueError('Use the separately locked sph environment')
    data = Path(sys.executable).absolute().parent / 'data'
    configuration, metadata = scene(args.scene, data, args.resolution, args.frames)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / 'scene.json'
    path.write_text(json.dumps(configuration, indent=2) + '\n')
    assets = {str(Path(body['geometryFile']).resolve()): digest(Path(body['geometryFile']))
              for body in configuration['RigidBodies']}
    base = sph.Exec.SimulatorBase()
    base.init(sceneFile=str(path), useGui=False, initialPause=False, useCache=False,
              outputDir=str(args.output / 'simulator'), stopAt=args.frames / metadata['fps'])
    base.initSimulation()
    # The wheel's executable-relative resources miss the emitter boundary
    # meshes. Redirect those models before deferred boundary initialization.
    bundled = RESOURCE_ROOT / 'scenes/sph-emitter-boundary'
    provenance = json.loads((bundled / 'provenance.json').read_text())
    relocations = []
    for boundary in sph.Exec.SceneConfiguration.getCurrent().getScene().boundaryModels:
        name = Path(boundary.meshFile).name
        if name in provenance['assets']:
            target = bundled / name
            if digest(target) != provenance['assets'][name]['sha256']:
                raise ValueError('Bundled emitter boundary asset changed')
            relocations.append(dict(original=boundary.meshFile, path=str(target), sha256=digest(target)))
            boundary.meshFile = str(target)
            assets[str(target)] = digest(target)
    if args.scene == 'chocolate' and len(relocations) != 1:
        raise ValueError('Expected one initialized chocolate emitter boundary')
    simulation = sph.Simulation.getCurrent()
    fluid = simulation.getFluidModel(0)
    clock = sph.TimeManager.getCurrent()
    if (simulation.getSimulationMethod() != 4 or fluid.getViscosityMethod() != (1 if args.scene == 'dambreak2d' else 6)
            or fluid.getDensity0() != 1000.):
        raise ValueError('Simulator did not select the requested DFSPH/material parameters')
    viscosity = fluid.getViscosityBase()
    requested = configuration['Materials'][0]['Standard viscosity' if args.scene == 'dambreak2d' else 'Weiler et al. 2018']
    loaded_material = dict(solver=type(viscosity).__name__, rest_density=fluid.getDensity0(),
        viscosity=viscosity.getValueFloat(viscosity.VISCOSITY_COEFFICIENT),
        viscosity_boundary=viscosity.getValueFloat(viscosity.VISCOSITY_COEFFICIENT_BOUNDARY),
        viscosity_parameterization='kinematic')
    if (not np.isclose(loaded_material['viscosity'], requested['viscosity'], rtol=1e-7, atol=0.)
            or not np.isclose(loaded_material['viscosity_boundary'], requested.get('viscosityBoundary', 0.), rtol=1e-7, atol=0.)):
        raise ValueError('Simulator viscosity coefficients differ from the requested scene')
    if args.scene == 'chocolate':
        loaded_material.update(max_iterations=viscosity.getValueUInt(viscosity.MAX_ITERATIONS),
            max_error=viscosity.getValueFloat(viscosity.MAX_ERROR))
        if (loaded_material['max_iterations'] != requested['viscoMaxIter']
                or not np.isclose(loaded_material['max_error'], requested['viscoMaxError'], rtol=1e-7, atol=0.)):
            raise ValueError('Loaded viscosity solve accuracy differs from the requested scene')
    steps = dict(count=0, timestep_seconds_min=float('inf'), timestep_seconds_max=0.,
                 max_viscosity_iterations=0, viscosity_iteration_cap_hits=0)
    entries = []
    seen_ids = set()
    def save_frame():
        timestep = float(clock.getTimeStepSize())
        if (not np.isfinite(timestep) or timestep <= 0
                or timestep > configuration['Configuration']['cflMaxTimeStepSize'] * (1 + 1e-6)):
            raise ValueError('Actual simulator timestep exceeds the requested accuracy cap')
        steps['count'] += 1
        steps['timestep_seconds_min'] = min(steps['timestep_seconds_min'], timestep)
        steps['timestep_seconds_max'] = max(steps['timestep_seconds_max'], timestep)
        if args.scene == 'chocolate':
            iterations = viscosity.getValueUInt(viscosity.ITERATIONS)
            steps['max_viscosity_iterations'] = max(steps['max_viscosity_iterations'], iterations)
            steps['viscosity_iteration_cap_hits'] += int(iterations >= loaded_material['max_iterations'])
        index = len(entries)
        if index >= args.frames or clock.getTime() < (index + 1) / metadata['fps']:
            return
        count = fluid.numActiveParticles()
        if count == 0:
            raise ValueError('No particles at requested output frame')
        xyz = np.array([fluid.getPosition(i) for i in range(count)], dtype=np.float32)
        ids = np.array([fluid.getParticleId(i) for i in range(count)], dtype=np.int64)
        density = np.array([fluid.getDensity(i) for i in range(count)], dtype=np.float32)[:, None]
        unknown = density[:, 0] == 0
        newborn = np.array([int(i) not in seen_ids for i in ids])
        if (not np.isfinite(xyz).all() or not np.isfinite(density).all() or np.any(density < 0)
                or np.any(unknown & ~newborn)):
            np.savez_compressed(args.output / f'failure-{index:03d}.npz', positions_xyz=xyz, ids=ids, density=density,
                                newborn=newborn)
            raise ValueError('Nonfinite particle positions or invalid physical density')
        # Emission happens at the end of a simulator step. Newly emitted particles
        # have not undergone a neighbor density evaluation yet; use rho0 for
        # those source labels and record the substitution explicitly.
        density[unknown] = fluid.getDensity0()
        seen_ids.update(int(i) for i in ids)
        positions = xyz[:, [1, 0]] if args.scene == 'dambreak2d' else xyz[:, [2, 1, 0]]
        positions = positions / np.asarray(metadata['domain'], dtype=np.float32)
        tolerance = 4 * metadata['radius'] / np.asarray(metadata['domain'], dtype=np.float32)
        contained = ((positions >= -tolerance) & (positions <= 1 + tolerance)).all(1).mean()
        if contained < .95:
            np.savez_compressed(args.output / f'failure-{index:03d}.npz', positions_xyz=xyz, ids=ids, density=density)
            raise ValueError('SPH particles escaped the configured boundary domain')
        output = args.output / f'frame-{index:03d}.npz'
        np.savez_compressed(output, positions=positions, ids=ids, density=density,
            color=np.tile(np.array([.28, .095, .035] if args.scene == 'chocolate' else [.485, .456, .406], np.float32), (count, 1)))
        entry = dict(frame=index, particles=count, time=clock.getTime(), path=output.name, sha256=digest(output),
                     newborn_rest_density_labels=int(unknown.sum()), domain_particle_fraction=float(contained))
        if args.scene == 'chocolate':
            # A height-interval diagnostic, not a mesh-connectedness claim.
            low, high = np.asarray(metadata['domain'])[1] * np.array([.3125, .859375])
            y = np.sort(xyz[(xyz[:, 1] >= low) & (xyz[:, 1] <= high), 1])
            entry['mid_sheet_max_raw_y_gap'] = float(np.diff(y).max()) if len(y) > 1 else None
            entry['mid_sheet_y_interval'] = [float(low), float(high)]
        entries.append(entry)
        print(json.dumps(entry), flush=True)
    # runSimulation performs the solver's deferred boundary initialization.
    # Calling timeStepNoGUI directly after initSimulation skips that stage.
    base.setTimeStepCB(save_frame)
    base.runSimulation()
    if len(entries) != args.frames:
        raise ValueError('SPH run ended before the requested frame count')
    metadata.update(boundaries_initialized=True, emitter_resource_relocations=relocations,
        frames=entries, scene_sha256=digest(path), version='2.16.1',
        binary_sha256=digest(Path(sph.__file__)), geometry=assets,
        viscosity_method=fluid.getViscosityMethod(), simulation_method=simulation.getSimulationMethod(),
        loaded_material=loaded_material, solver_steps=steps,
        gl_dispatch='Preloaded system libGLdispatch.so.0 in isolated worker')
    (args.output / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
