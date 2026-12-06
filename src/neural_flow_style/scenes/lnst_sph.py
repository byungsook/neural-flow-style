"""Portable adaptations of the licensed LNST chocolate and 2D dam-break scenes.

Original parameters: Copyright 2020 ETH Zurich, Byungsoo Kim, MIT.
SPlisHSPlasH 2.16 uses Materials and named solver blocks. In particular the
historical chocolate viscosity selection is expressed as Weiler et al. 2018.
Its old dynamic viscosity must be divided by rest density for the modern
kinematic parameter. This does not establish old-binary equivalence.
"""
from __future__ import annotations

from pathlib import Path


def scene(name: str, data: Path, resolution: int, frames: int) -> tuple[dict, dict]:
    if name not in ('chocolate', 'dambreak2d') or not 16 <= resolution <= 256 or frames < 2:
        raise ValueError('Chocolate/dambreak2d, resolution 16..256 and at least two frames required')
    is_2d = name == 'dambreak2d'
    radius, cell, fps = .025, .1, 25 if is_2d else 30
    xyz = [2 * resolution, resolution, 1] if is_2d else [resolution] * 3
    domain = [size * cell for size in xyz]
    dx, dy, dz = domain
    configuration = dict(pause=False, sim2D=is_2d, particleRadius=radius,
        timeStepSize=.001 if is_2d else .0005, simulationMethod=4,
        gravitation=[0., -9.81, 0. if is_2d else .1], cflMethod=1,
        cflFactor=1., cflMaxTimeStepSize=.0025 if is_2d else .0005, boundaryHandlingMethod=2,
        enableZSort=False, stopAt=frames / fps, enablePartioExport=False,
        dataExportFPS=fps, particleAttributes='density;id',
        DFSPH=dict(maxIterations=100, maxError=.1, maxIterationsV=100,
                   maxErrorV=.1, enableDivergenceSolver=True))
    box = dict(geometryFile=str((data / 'models/UnitBox.obj').resolve()),
        translation=[dx / 2, dy / 2, 0. if is_2d else dz / 2],
        rotationAxis=[1, 0, 0], rotationAngle=0, scale=[dx, dy, 1. if is_2d else dz],
        isDynamic=False, isWall=True, mapInvert=True, mapThickness=0.,
        mapResolution=[30, 30, 20 if is_2d else 30])
    material = dict(id='Fluid', density0=1000., surfaceTensionMethod=0,
                    viscosityMethod=1 if is_2d else 6)
    result = dict(Configuration=configuration, Materials=[material], RigidBodies=[box])
    if is_2d:
        material.update(vorticityMethod=1)
        material['Standard viscosity'] = dict(viscosity=.01)
        material['Bender et al. 2017'] = dict(vorticity=.1, viscosityOmega=.05, inertiaInverse=.5)
        result['FluidBlocks'] = [dict(denseMode=0, start=[0., 0., -1.],
            end=[dx * .35, dy * .6, 1.], translation=[radius, radius, 0.], scale=[1., 1., 1.])]
    else:
        # Historical Weiler uses mu directly; 2.16 multiplies its parameter by
        # rho0. Preserve mu=5000 rather than entering nu=5000 (mu=5,000,000).
        kinematic_viscosity = 5000. / material['density0']
        material['Weiler et al. 2018'] = dict(viscosity=kinematic_viscosity, viscosityBoundary=kinematic_viscosity,
                                             viscoMaxIter=200, viscoMaxError=.0001)
        material.update(maxEmitterParticles=1000000, emitterReuseParticles=False,
            emitterBoxMin=[dx * .3, dy * .95, dz * .49], emitterBoxMax=[dx * .7, dy, dz * .51])
        result['RigidBodies'].append(dict(geometryFile=str((data / 'models/sphere.obj').resolve()),
            translation=[dx / 2, 0., dz / 2.5], rotationAxis=[0, 1, 0], rotationAngle=0.,
            scale=[dx / 4, dy / 4, dz / 4], isDynamic=False, isWall=False,
            mapInvert=False, mapThickness=0., mapResolution=[20, 20, 20]))
        result['Emitters'] = [dict(width=2, height=100, translation=[dx * .5, dy, dz * .5],
            rotationAxis=[0, 0, 1], rotationAngle=-1.5707963267948966, velocity=5.,
            type=0, emitStartTime=0., emitEndTime=10000000., id='Fluid')]
    metadata = dict(domain=list(reversed(domain[:2] if is_2d else domain)),
        resolution=[resolution, 2 * resolution] if is_2d else [200] * 3 if resolution == 128 else [resolution] * 3,
        radius=radius, neighbors=1 if is_2d or resolution != 128 else 2,
        fps=fps, scene=name, simulation_resolution=resolution,
        native_scene_parameters=resolution == 128,
        scope='Licensed original scene adapted to SPlisHSPlasH 2.16; not original binary equivalence')
    if not is_2d:
        # Both controls are needed: full four-second modern-solver tests at
        # unchanged viscosity avoid the large empty horizontal source bands.
        # This improves numerical accuracy; it is not an old-binary match.
        metadata['solver_accuracy'] = dict(max_timestep_seconds=.0005,
            viscosity_relative_tolerance=.0001, viscosity_max_iterations=200,
            scope='Modern-solver accuracy adaptation; original binary equivalence unverified')
        metadata['viscosity_conversion'] = dict(historical_dynamic_viscosity=5000.,
            historical_dynamic_boundary_viscosity=5000., rest_density=material['density0'],
            modern_kinematic_viscosity=kinematic_viscosity,
            modern_kinematic_boundary_viscosity=kinematic_viscosity, formula='nu = mu / rho0',
            historical_solver_revision='ee26ef34e504191125997fc343aa2b05743c8891',
            modern_solver_revision='6bff55a6eaf14083d34650f22a268ce156b62b54',
            original_binary_equivalence_verified=False)
    return result, metadata
