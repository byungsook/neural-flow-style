"""Experimental larger-puff source screen, not author/Houdini equivalence.

Simulation-loop portions adapted from bundled scene/smoke_gun.py.
Copyright(c)2019 Byungsoo Kim, MIT. Full notice: enst_puff_source_LICENSE.MIT.txt.
The initial fields, adaptive-time policy and density-only output are local.
"""
import argparse
import json
from pathlib import Path
import sys

import manta as m
import numpy as np

parser=argparse.ArgumentParser();parser.add_argument('--helper-dir',required=True);parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--mode',choices=('oracle','generate'),required=True);parser.add_argument('--nx',type=int,required=True)
parser.add_argument('--burn',type=int,default=16);parser.add_argument('--frames',type=int,default=12)
args=parser.parse_args();sys.path.insert(0,args.helper_dir)
from enst_large_puff_fields_v1 import initial_fields,timestep,confinement

nx=8 if args.mode=='oracle' else args.nx;ny=nx*3//2;nz=nx
s=m.Solver(name='larger-puff',gridSize=m.vec3(nx,ny,nz),dim=3)
flags=s.create(m.FlagGrid);vel=s.create(m.MACGrid);density=s.create(m.RealGrid);pressure=s.create(m.RealGrid)
flags.initDomain(boundaryWidth=1);flags.fillGrid();m.setOpenBound(flags,1,'xXyYzZ')
initial,initial_velocity=initial_fields((nz,ny,nx));a=np.empty_like(initial);v=np.empty_like(initial_velocity)
args.output.mkdir(parents=True,exist_ok=True)

def reset():
    m.copyArrayToGridReal(source=initial,target=density);m.copyArrayToGridMAC(source=initial_velocity,target=vel)
    m.copyGridToArrayReal(source=density,target=a);m.copyGridToArrayMAC(source=vel,target=v)
    assert np.array_equal(a,initial) and np.array_equal(v,initial_velocity)


def advance():
    remaining=.5;steps=[]
    while remaining>1e-10:
        m.copyGridToArrayMAC(source=vel,target=v);speed=float(np.linalg.norm(v.astype(np.float64),axis=-1).max())
        dt=timestep(remaining,speed);s.timestep=dt;strength=confinement(nx,dt)
        m.advectSemiLagrange(flags=flags,vel=vel,grid=density,order=2,openBounds=True,boundaryWidth=1,clampMode=2)
        m.advectSemiLagrange(flags=flags,vel=vel,grid=vel,order=2,openBounds=True,boundaryWidth=1,clampMode=2)
        m.vorticityConfinement(vel=vel,flags=flags,strength=strength);m.setWallBcs(flags=flags,vel=vel)
        m.addBuoyancy(density=density,vel=vel,gravity=m.vec3(0,-.012,0),flags=flags)
        m.solvePressure(flags=flags,vel=vel,pressure=pressure,cgMaxIterFac=10.,cgAccuracy=.0001);m.setWallBcs(flags=flags,vel=vel)
        m.copyGridToArrayReal(source=density,target=a);m.copyGridToArrayMAC(source=vel,target=v)
        after=float(np.linalg.norm(v.astype(np.float64),axis=-1).max())
        assert np.isfinite(a).all() and np.isfinite(v).all() and float(a.min())>=-1e-6 and float(a.max())<=1
        assert max(speed,after)*dt<=1,(speed,after,dt)
        steps.append(dict(dt=dt,confinement=strength,pre_speed=speed,post_speed=after,CFL=max(speed,after)*dt))
        s.step();remaining-=dt;assert len(steps)<512
    assert abs(sum(x['dt'] for x in steps)-.5)<1e-8 and abs(sum(x['confinement'] for x in steps)-.12*(nx/64))<1e-8
    return steps


reset()
if args.mode=='oracle':
    # Actual legacy buoyancy interior against its independent dt/dx formula.
    zero=np.zeros_like(initial_velocity);uniform=np.full_like(initial,.5);s.timestep=.125
    m.copyArrayToGridReal(source=uniform,target=density);m.copyArrayToGridMAC(source=zero,target=vel)
    m.addBuoyancy(density=density,vel=vel,gravity=m.vec3(0,-.012,0),flags=flags);m.copyGridToArrayMAC(source=vel,target=v)
    expected=.5*.012*.125*max(nx,ny,nz);buoyancy_error=float(np.max(np.abs(v[3:-2,3:-2,3:-2,1]-expected)))
    skipped_row_error=float(np.max(np.abs(v[3:-2,2,3:-2,1])))
    # KnAddBuoyancy requires both adjacent cells fluid; row2 neighbors open row1.
    assert skipped_row_error==0,skipped_row_error
    assert buoyancy_error<1e-7 and np.count_nonzero(v[...,0])==np.count_nonzero(v[...,2])==0
    responses=[]
    for dt,strength in ((.125,.03),(.25,.03),(.125,.015)):
        s.timestep=dt;m.copyArrayToGridMAC(source=initial_velocity,target=vel)
        m.vorticityConfinement(vel=vel,flags=flags,strength=strength);m.copyGridToArrayMAC(source=vel,target=v)
        responses.append(v.copy()-initial_velocity)
    assert np.array_equal(responses[0],responses[1])
    linear_error=float(np.max(np.abs(responses[0]-2*responses[2])));assert linear_error<2e-7
    reset();steps=advance();assert not np.array_equal(a,initial)
    receipt=dict(complete=True,passed=True,roundtrips_exact=True,buoyancy_interior_max_abs=buoyancy_error,
        first_fluid_row2_skipped_max_abs=skipped_row_error,interior_region_start_zyx=[3,3,3],confinement_dt_independent_exact=True,confinement_strength_linearity_max_abs=linear_error,actual_macro_steps=steps)
    (args.output/'oracle.json').write_text(json.dumps(receipt,indent=2)+'\n')
else:
    (args.output/'density').mkdir();(args.output/'velocity').mkdir();history=[];saved=[]
    for t in range(args.burn+args.frames):
        m.copyGridToArrayReal(source=density,target=a);m.copyGridToArrayMAC(source=vel,target=v)
        assert np.isfinite(a).all() and np.isfinite(v).all() and float(a.min())>=0 and float(a.max())<=1
        if t>=args.burn:
            frame=t-args.burn;path=args.output/'density'/f'{frame:03d}.npz'
            canonical=np.ascontiguousarray(a[:,::-1,:][None],dtype=np.float32)
            np.savez_compressed(path,density=canonical)
            with np.load(path,allow_pickle=False) as disk:assert np.array_equal(disk['density'],canonical)
            if frame in (4,8):np.savez_compressed(args.output/'velocity'/f'{frame:03d}.npz',x=v)
            saved.append(dict(frame=frame,simulation_step=t,mass=float(a.sum(dtype=np.float64)),maximum_density=float(a.max())))
        steps=advance();history.append(dict(simulation_step=t,mass_raw=float(a.sum(dtype=np.float64)),substeps=steps))
        if (t+1)%4==0:print(json.dumps(dict(step=t+1,substeps=len(steps),max_CFL=max(x['CFL'] for x in steps))),flush=True)
    receipt=dict(complete=True,passed=True,shape_zyx=[nz,ny,nx],burn_steps=args.burn,saved_frames=args.frames,frame_interval=.5,
        initial_mass=float(initial.sum(dtype=np.float64)),saved=saved,history=history,density_normalization=1.,per_frame_normalization=False,
        coordinate_conversion='NativeZYXpositiveYup -> CZYXreverseY; rawMACretainedonlyframes4and8',continuous_injection=False,
        initial_radius_fraction=.28,initial_center_fraction_xyz=[.5,.28,.5],initial_speed_cells=.8*(nx/64),
        force_policy='buoyancy-.012 API dt/dx; confinement .12*(Nx/64)*(dt/.5); sourceapproximationnotauthorHoudini')
    (args.output/'simulation.json').write_text(json.dumps(receipt,indent=2)+'\n')
