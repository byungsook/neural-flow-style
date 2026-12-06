"""TNST MacCormack and view operations; corrected bounds, explicit XYZ axes.

These are new Torch operations, not silently corrected public TF source.
"""
import math

import torch

from neural_flow_style.transport.primitives import advect, grid


def departure_bounds(field, velocity):
    size = field.shape[-3:]
    xyz = grid(size, device=field.device, dtype=field.dtype)-velocity.movedim(1, -1)
    scale = field.new_tensor([size[2]-1, size[1]-1, size[0]-1])
    cell = torch.minimum(((xyz+1)*scale/2).clamp_min(0), scale)
    low = cell.floor().long()
    values = []
    for z in (0, 1):
        for y in (0, 1):
            for x in (0, 1):
                idx = torch.minimum(low+low.new_tensor([x,y,z]), scale.long())
                index = (idx[...,2]*size[1]+idx[...,1])*size[2]+idx[...,0]
                values.append(field.flatten(2).gather(2, index.flatten(1)[:,None].expand(-1,field.shape[1],-1)).reshape_as(field))
    samples = torch.stack(values)
    return samples.amin(0), samples.amax(0)


def maccormack(field, velocity, limited=True):
    """Forward/back correction; revert to SL outside eight donor-cell extrema.

    Unlike public TF's normalized-coordinate int cast, donor bounds are gathered
    at floor(cell-coordinate). This limiter correction is a labeled adaptation.
    """
    forward = advect(field, velocity)
    corrected = forward+0.5*(field-advect(forward, -velocity))
    if not limited:
        return corrected
    low, high = departure_bounds(field, velocity)
    return torch.where((corrected < low) | (corrected > high), forward, corrected)


def rotation_matrix(phi, theta, *, device, dtype):
    """Pullback R_y(theta) R_x(phi) in XYZ: yaw around vertical Y, pitch X.

    Explicit physical axes replace the public storage-axis R_y R_z convention.
    """
    p, t = math.radians(phi), math.radians(theta)
    cp, sp, ct, st = math.cos(p), math.sin(p), math.cos(t), math.sin(t)
    rx = torch.tensor([[1,0,0],[0,cp,-sp],[0,sp,cp]], device=device, dtype=dtype)
    ry = torch.tensor([[ct,0,st],[0,1,0],[-st,0,ct]], device=device, dtype=dtype)
    return ry@rx


def rotate_volume(density, phi, theta):
    coordinates = grid(density.shape[-3:], device=density.device, dtype=density.dtype)
    matrix = rotation_matrix(phi, theta, device=density.device, dtype=density.dtype)
    pullback = coordinates@matrix.T
    result = advect(density, (coordinates-pullback).movedim(-1,1))
    valid = (pullback.abs() <= 1).all(-1)[:,None]
    return result*valid


def transport_gradients(updates, velocities, radius):
    result = []
    for t in range(len(updates)):
        aligned = []
        for s in range(max(0,t-radius), min(len(updates),t+radius+1)):
            value = updates[s]
            if s < t:
                for j in range(s,t):
                    value = maccormack(value, velocities[j])
            elif s > t:
                for j in reversed(range(t,s)):
                    value = maccormack(value, -velocities[j])
            aligned.append(value)
        result.append(torch.stack(aligned).mean(0))
    return result
