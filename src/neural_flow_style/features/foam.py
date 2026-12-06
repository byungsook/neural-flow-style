"""Explicit whitecap targets and fixed-camera coverage images for foam styling."""
from __future__ import annotations

import torch
from torch.nn import functional as functional


WHITECAP_TRANSFORM = {'luminance_rgb': [.2126, .7152, .0722],
    'luminance_start': .65, 'luminance_width': .2,
    'blue_minus_red_start': -.15, 'blue_minus_red_width': .1}


def whitecap_target(rgb):
    """Retain cool, light artwork regions; suppress the warm sky and dark water.

    This is an authored appearance adaptation, not a paper segmentation model.
    The original RGB artwork remains available through the appearance objective.
    """
    if rgb.ndim != 4 or rgb.shape[1] != 3 or not torch.isfinite(rgb).all():
        raise ValueError('Finite NCHW RGB style required')
    weights = rgb.new_tensor(WHITECAP_TRANSFORM['luminance_rgb'])[None, :, None, None]
    luminance = (rgb * weights).sum(1, keepdim=True)
    light = ((luminance - WHITECAP_TRANSFORM['luminance_start']) /
        WHITECAP_TRANSFORM['luminance_width']).clamp(0, 1)
    cool = ((rgb[:, 2:3] - rgb[:, :1] - WHITECAP_TRANSFORM['blue_minus_red_start']) /
        WHITECAP_TRANSFORM['blue_minus_red_width']).clamp(0, 1)
    return (light * cool).expand(-1, 3, -1, -1).contiguous()


def projected_coverage(coverage, prepared):
    """Differentiable scalar coverage at frozen primary-surface first hits."""
    if 'surface_rows' in prepared:
        contributions = coverage[prepared['surface_neighbors'].long(), 0] * prepared['surface_weights']
        alpha = coverage.new_zeros(len(prepared['pixels'])).index_add(0, prepared['surface_rows'], contributions)
    else:
        alpha = (coverage[prepared['neighbors'], 0] * prepared['weights']).sum(-1)
    height, width = prepared['water'].shape[:2]
    flat = alpha.new_zeros(height * width)
    return flat.index_copy(0, prepared['pixels'], alpha).reshape(1, 1, height, width).expand(-1, 3, -1, -1), alpha


def radiance_coverage(radiance, prepared):
    """Calibrated radiance contrast for an actual renderer's coverage objective.

    Fixed zero/full-coverage films define an appearance scale; the derivative
    still passes through the actual transport result, not through those films.
    This estimate need not equal the physical BSDF mixture at every pixel.
    """
    if radiance.shape != prepared['water'].shape:
        raise ValueError('Renderer and fixed calibration film dimensions must agree')
    pixels = prepared['pixels']
    water = prepared['water'].reshape(-1, 3)[pixels]
    difference = prepared['foam'].reshape(-1, 3)[pixels] - water
    alpha = (((radiance.reshape(-1, 3)[pixels] - water) * difference).sum(-1) /
             difference.square().sum(-1).clamp_min(1e-6)).clamp(0, 1)
    flat = alpha.new_zeros(radiance.shape[0] * radiance.shape[1])
    return flat.index_copy(0, pixels, alpha).reshape(1, 1, *radiance.shape[:2]).expand(-1, 3, -1, -1)


def surface_crop(image, prepared, side):
    """Features see the visible liquid; final films retain the full fixed camera."""
    height, width = prepared['water'].shape[:2]
    pixels = prepared['pixels']
    y, x = pixels // width, pixels % width
    left, right, top, bottom = int(x.min()), int(x.max()) + 1, int(y.min()), int(y.max()) + 1
    padding = max(2, round(max(right - left, bottom - top) * .05))
    left, right = max(0, left - padding), min(width, right + padding)
    top, bottom = max(0, top - padding), min(height, bottom + padding)
    return functional.interpolate(image[..., top:bottom, left:right], size=(side, side),
        mode='bilinear', align_corners=False)
