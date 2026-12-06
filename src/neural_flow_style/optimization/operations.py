"""Torch TNST recipe operations; explicit public camera/potential conventions."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import torch

from neural_flow_style.transport.primitives import advect, grid, potential_velocity
from neural_flow_style.features.export import digest
from neural_flow_style.transport.operators import maccormack

POISSON_SHA256 = 'a8bbb3c3b6d84c3fb97f82ffa8d95a8069429b3b5f04ffb6a0fe6bdac3d3961d'
ADAPTATIONS = [
    'Corrected donor-cell MacCormack limiter, not the public normalized-index limiter.',
    'Torch trilinear volume and bilinear style resizing, not historical skimage cubic resizing.',
    'Spatial-only Gaussian smoothing with replicated boundaries; no legacy channel/frame-axis blur.',
    'Torch symmetric-zero-pad Laplacian pyramid, not TF SAME transpose padding on odd dimensions.',
    'Snapshot temporal averaging, not the reference in-place frame-order-dependent update.',
    'Finite vacuum normalization guard; public code divides by zero for an empty image.',
]

STYLE_SHA256 = {
    'data/image/fire.png': '650e27b5cc84ed87b7b946d22fe1cb49ce021b510dff4ccf994f7af13f5fca29',
    'data/image/volcano.png': '72f2bba37f14d806b536d5c3c3f8bc464d368bcfc72fbd930b615a5599138626',
    'data/image/seated-nude.jpg': 'f398757cfb5346842c3bc309ca65d03381b38b1f5f8d7c60abe68a804a405cf1',
    'data/image/starry.jpg': 'bd7efa364a0bc3ffcd10abb27d4aaffe97cda3bc4e40011a971202c7febe04c4',
    'data/image/blue_strokes.jpg': '4f19cf514fef7e2dce5d357b9a65414de12c03ed4c219fe4a41d653d3b9b509a',
    'data/image/pattern1.png': '5651124468a1113b2366af8c4b9d029570f4344ce4c093f1798de8d7a4f1686d',
}


def load_poisson(reference: Path):
    path = reference / 'poisson.py'
    if digest(path) != POISSON_SHA256:
        raise ValueError('Pinned public Poisson source mismatch')
    specification = importlib.util.spec_from_file_location('tnst_example_public_poisson', path)
    if specification is None or specification.loader is None:
        raise ValueError('Public Poisson module unavailable')
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module.PoissonDisc


def views(parameters: dict, random_state, sampler) -> list[list[float]]:
    if not parameters['rotate']:
        return [[0., 0.]]
    phi_start, phi_end = parameters['phi0'], parameters['phi1']
    theta_start, theta_end = parameters['theta0'], parameters['theta1']
    radius = max(parameters['phi_unit'], parameters['theta_unit']) / 2

    def sample():
        points = sampler(random_state, height=phi_end - phi_start, width=theta_end - theta_start, r=radius).sample()
        return [[float(point[1] + phi_start), float(point[0] + theta_start)] for point in points]

    sampled = sample() + [[float((phi_end - phi_start) / 2), float((theta_end - theta_start) / 2)]]
    count = parameters['n_views']
    if len(sampled) > count:
        sampled = sampled[-count:]
    elif len(sampled) < count:
        sampled += sample()[:count - len(sampled)]
    if len(sampled) != count:
        raise ValueError('Public sampler did not produce the configured number of views')
    return sampled


def evaluation_views(parameters: dict) -> list[list[float]]:
    if not parameters['rotate']:
        return [[0., 0.]]
    return [[float(phi), float(theta)] for phi in np.linspace(parameters['phi0'], parameters['phi1'], 3)
            for theta in np.linspace(parameters['theta0'], parameters['theta1'], 3)]


def octaves(dimensions: tuple, parameters: dict) -> list[tuple]:
    sizes = [dimensions]
    for _ in range(parameters['octave_n'] - 1):
        sizes.append(tuple(int(np.float32(size) / parameters['octave_scale']) for size in sizes[-1]))
    if min(sizes[-1]) < 2:
        raise ValueError('Source dimensions are too small for the prescribed octaves')
    return list(reversed(sizes))


def channels(parameters: dict) -> int:
    return 1 if parameters['w_field'] == 1 else 3 if parameters['w_field'] == 0 else 4


def field_velocity(potential: torch.Tensor, mixture: float) -> torch.Tensor:
    working = potential.flip(-2)
    if mixture == 0:
        working = torch.cat((torch.zeros_like(working[:, :1]), working), dim=1)
    velocity = potential_velocity(working, mixture).flip(-2)
    return velocity * velocity.new_tensor([1, -1, 1]).view(1, 3, 1, 1, 1)


def deform(source: torch.Tensor, potential: torch.Tensor, parameters: dict) -> torch.Tensor:
    velocity = field_velocity(potential, parameters['w_field'])
    return (maccormack(source, velocity) if parameters['adv_order'] == 2 else advect(source, velocity)).clamp_min(0)


def rotate_public(density: torch.Tensor, phi: float, theta: float) -> torch.Tensor:
    pitch, yaw = math.radians(phi), math.radians(theta)
    cosine_pitch, sine_pitch = math.cos(pitch), math.sin(pitch)
    cosine_yaw, sine_yaw = math.cos(yaw), math.sin(yaw)
    pitch_matrix = density.new_tensor([[cosine_pitch, -sine_pitch, 0], [sine_pitch, cosine_pitch, 0], [0, 0, 1]])
    yaw_matrix = density.new_tensor([[cosine_yaw, 0, -sine_yaw], [0, 1, 0], [sine_yaw, 0, cosine_yaw]])
    coordinates = grid(density.shape[-3:], device=density.device, dtype=density.dtype)
    pullback = (coordinates.flip(-1) @ (yaw_matrix @ pitch_matrix).T).flip(-1)
    return advect(density, (coordinates - pullback).movedim(-1, 1))


def render(density: torch.Tensor, transmit: float, view: list[float] | None = None) -> torch.Tensor:
    working = rotate_public(density, *view) if view is not None else density
    working = working.clamp_min(0).flip(2)
    image = (working * torch.exp(-transmit * working.cumsum(2))).sum(2)
    return (image / image.amax().clamp_min(1e-12)).expand(-1, 3, -1, -1)
