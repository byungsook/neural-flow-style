"""Rectangular physical-footprint operations and pinned public Poisson views."""
import importlib.util
import math

import numpy as np
import torch
import torch.nn.functional as F

from neural_flow_style.features.preprocessing import ROOT, sha256
from neural_flow_style.transport.primitives import advect, grid
from neural_flow_style.transport.operators import rotation_matrix


def rotate_physical(density, phi, theta):
    """Rotate cell-centered positions in isotropic world cells, not a unit cube.

    Storage ZYX; center domain at zero; physical XYZ extent (1,1.5,1).
    Sampling normalization uses N-1, physical cell spacing uses N.
    """
    size = density.new_tensor(list(reversed(density.shape[-3:])))
    coords = grid(density.shape[-3:], device=density.device, dtype=density.dtype)
    cell_position = coords*(size-1)/2
    matrix = rotation_matrix(phi, theta, device=density.device, dtype=density.dtype)
    pullback = (cell_position@matrix.T)*2/(size-1)
    result = advect(density, (coords-pullback).movedim(-1,1))
    return result*(pullback.abs()<=1).all(-1)[:,None]


def render_footprint(density, image_hw=None):
    """Historical per-voxel extinction .1; explicitly NOT resolution invariant.

    Rendering at native HxW preserves original voxel-to-pixel footprint. At lower
    octaves both volume and style use their own native size, as in public code.
    """
    d = density.clamp_min(0).flip(2)
    image=(d*torch.exp(-d.cumsum(2)*.1)).sum(2)
    image=image/image.amax().clamp_min(1e-12)
    if image_hw is not None and tuple(image.shape[-2:]) != tuple(image_hw):
        image=F.interpolate(image,image_hw,mode='bilinear',align_corners=False)
    return image.expand(-1,3,-1,-1)


def view_generator(seed):
    path=ROOT/'work/tnst-public/poisson.py'
    spec=importlib.util.spec_from_file_location('tnst_public_poisson',path)
    if spec is None or spec.loader is None:
        raise RuntimeError('public Poisson module unavailable')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return np.random.RandomState(seed), module.PoissonDisc, sha256(path)


def poisson_views(rng, cls):
    """Public transform.py rot_mat rules for (-5..5,-10..10), nine views.

    Sampling package stays local/ignored; numerical axes are explicit XYZ.
    """
    def sample():
        points=cls(rng,height=10,width=20,r=5).sample()
        return [[float(p[1]-5),float(p[0]-10)] for p in points]
    views=sample()+[[0.,0.]]
    if len(views)>9:
        views=views[-9:]
    elif len(views)<9:
        views+=sample()[:9-len(views)]
    if len(views)!=9:
        raise RuntimeError('public Poisson sampling returned fewer than nine views')
    return views


def fixed_views():
    return [[float(p),float(t)] for p in (-5,0,5) for t in (-10,0,10)]


def interval_roundoff_bound(size, max_density):
    """Conservative float32 trilinear coordinate error budget, not tuned per run.

    O(eps*N) coordinate error per axis times local donor amplitude. This bounds
    arithmetic conversion only, not wrong velocity timing/solver differences.
    """
    return float(8*np.finfo(np.float32).eps*max(size)*max(max_density,1.))
