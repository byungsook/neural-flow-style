"""Deterministic initial density and solenoidal ABC face velocities."""
import numpy as np


def initial_fields(shape_zyx,perturbed,velocity_amplitude=.8):
    nz,ny,nx=shape_zyx
    z,y,x=np.meshgrid(np.arange(nz,dtype=np.float64),np.arange(ny,dtype=np.float64),np.arange(nx,dtype=np.float64),indexing='ij')
    center=np.array([.5*nx,.14*ny,.5*nz]);radius=.14*nx
    distance=np.sqrt((x+.5-center[0])**2+(y+.5-center[1])**2+(z+.5-center[2])**2)
    base=.65*np.clip(radius+.5-distance,0,1)
    density=base.copy();velocity=np.zeros((*shape_zyx,3),dtype=np.float64)
    if perturbed:
        modulation=(np.sin(2*np.pi*7*(x+.5)/nx+.31)*np.sin(2*np.pi*5*(y+.5)/ny+.73)
                    *np.sin(2*np.pi*6*(z+.5)/nz+1.17))
        density*=1+.25*modulation
        density*=base.sum()/density.sum()
        # Each component is independent of its own normal coordinate. This is
        # solenoidal on the stored MAC faces before boundary/projection changes.
        sx=np.sin(4*np.pi*(x+.5)/nx+.37);cx=np.cos(4*np.pi*(x+.5)/nx+.37)
        sy=np.sin(4*np.pi*(y+.5)/ny+.91);cy=np.cos(4*np.pi*(y+.5)/ny+.91)
        sz=np.sin(4*np.pi*(z+.5)/nz+1.43);cz=np.cos(4*np.pi*(z+.5)/nz+1.43)
        velocity[...,0]=sz+.69*cy
        velocity[...,1]=.83*sx+cz
        velocity[...,2]=.69*sy+.83*cx
        center_angles=4*np.pi*center/np.array([nx,ny,nz])+np.array([.37,.91,1.43])
        offset=np.array([np.sin(center_angles[2])+.69*np.cos(center_angles[1]),
            .83*np.sin(center_angles[0])+np.cos(center_angles[2]),
            .69*np.sin(center_angles[1])+.83*np.cos(center_angles[0])])
        velocity-=offset
        velocity*=velocity_amplitude/np.sqrt((velocity**2).sum(-1)).max()
    density=np.ascontiguousarray(density,dtype=np.float32)
    velocity=np.ascontiguousarray(velocity,dtype=np.float32)
    assert density.min()>=0 and density.max()<=1 and np.isfinite(velocity).all()
    return density,velocity


def divergence(velocity):
    return (velocity[1:-1,1:-1,2:,0]-velocity[1:-1,1:-1,1:-1,0]
            +velocity[1:-1,2:,1:-1,1]-velocity[1:-1,1:-1,1:-1,1]
            +velocity[2:,1:-1,1:-1,2]-velocity[1:-1,1:-1,1:-1,2])
