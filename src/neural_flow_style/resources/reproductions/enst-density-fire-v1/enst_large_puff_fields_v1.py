"""Larger physical puff and dt-aware legacy confinement policy for source screening."""
import numpy as np

if __package__:
    from .enst_puff_initial_fields_v1 import divergence
else:
    from enst_puff_initial_fields_v1 import divergence


def initial_fields(shape_zyx):
    nz,ny,nx=shape_zyx
    z,y,x=np.ogrid[:nz,:ny,:nx]
    center=np.array([.5*nx,.28*ny,.5*nz]);radius=.28*nx
    distance=np.sqrt((x+.5-center[0])**2+(y+.5-center[1])**2+(z+.5-center[2])**2)
    base=.65*np.clip(radius+.5-distance,0,1)
    modulation=np.sin(2*np.pi*7*(x+.5)/nx+.31)*np.sin(2*np.pi*5*(y+.5)/ny+.73)*np.sin(2*np.pi*6*(z+.5)/nz+1.17)
    density=base*(1+.25*modulation);density*=base.sum()/density.sum()
    velocity=np.zeros((*shape_zyx,3),dtype=np.float64)
    sx=np.sin(4*np.pi*(x+.5)/nx+.37);cx=np.cos(4*np.pi*(x+.5)/nx+.37)
    sy=np.sin(4*np.pi*(y+.5)/ny+.91);cy=np.cos(4*np.pi*(y+.5)/ny+.91)
    sz=np.sin(4*np.pi*(z+.5)/nz+1.43);cz=np.cos(4*np.pi*(z+.5)/nz+1.43)
    velocity[...,0]=sz+.69*cy;velocity[...,1]=.83*sx+cz;velocity[...,2]=.69*sy+.83*cx
    angles=4*np.pi*center/np.array([nx,ny,nz])+np.array([.37,.91,1.43])
    velocity-=np.array([np.sin(angles[2])+.69*np.cos(angles[1]),.83*np.sin(angles[0])+np.cos(angles[2]),.69*np.sin(angles[1])+.83*np.cos(angles[0])])
    velocity*=.8*(nx/64)/np.sqrt((velocity**2).sum(-1)).max()
    return np.ascontiguousarray(density,dtype=np.float32),np.ascontiguousarray(velocity,dtype=np.float32)


def timestep(remaining,maximum_speed):
    assert 0<remaining<=.5+1e-12 and np.isfinite(maximum_speed) and maximum_speed>=0
    return min(remaining,.125,.65/max(maximum_speed,1e-20))


def confinement(nx,dt):return .12*(nx/64)*(dt/.5)


def oracle():
    # Known variable speeds force both the fixed cap and CFL-limited branches.
    result=[]
    for nx in (64,128):
        remaining=.5;dts=[];forces=[];speed=(.4,2.,8.,20.,1.)
        while remaining>1e-12:
            v=speed[len(dts)%len(speed)];dt=timestep(remaining,v)
            assert 0<dt<=.125 and v*dt<=.65+1e-15
            dts.append(dt);forces.append(confinement(nx,dt));remaining-=dt
            assert len(dts)<100
        assert abs(sum(dts)-.5)<1e-12 and abs(sum(forces)-.12*(nx/64))<1e-12
        result.append(dict(nx=nx,dt_sum=sum(dts),confinement_sum=sum(forces),substeps=len(dts)))
    # A smooth U_cells=N*U_world sine has the same physical curl at refinement;
    # the legacy no-dx CurlOp multiplies its centered difference by strength.
    errors=[]
    for n in (64,128):
        k=4*np.pi;h=1/n
        discrete=n*np.sin(k*h);analytic=k
        errors.append(abs(discrete-analytic)/analytic)
        force_world=confinement(n,.125)*discrete/n
        assert abs(force_world/(.03*k/64)-1)<.007
    assert 3.9<errors[0]/errors[1]<4.1
    return dict(variable_dt_partition=result,smooth_world_curl_errors=errors,world_confinement_policy='.12*(Nx/64)*(dt/.5); buoyancy API already dt/dx')
