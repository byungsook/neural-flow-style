"""LNST objective/input preparation, multiscale grids and state projection."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as functional

from neural_flow_style.features.export import digest
from neural_flow_style.features.lnst import LNSTObjective
from neural_flow_style.environment.styles import load_original_style


def image_target(path, name=None, tiling=1):
    if path is not None:
        before = digest(path)
        with Image.open(path) as image:
            rgba = np.asarray(image.convert('RGBA')).copy().astype(np.float32) / 255
        pixels = rgba[..., :3] * rgba[..., 3:]
        if before != digest(path):
            raise ValueError('User image changed while decoding')
        identity = dict(kind='user-image', path=str(path.resolve()), sha256=before,
                        alpha='Premultiplied into RGB before feature extraction')
    elif name:
        image, identity = load_original_style(name)
        pixels = np.asarray(image).copy().astype(np.float32) / 255
    else:
        return None, None
    return torch.from_numpy(np.tile(pixels, (tiling, tiling, 1))).permute(2, 0, 1)[None], identity


def grid_metadata(metadata, args, octave):
    result = dict(metadata)
    resolution = metadata['resolution']
    base = math.gcd(*resolution)
    factor = args.grid_scale / args.octave_scale ** (args.octaves - octave - 1)
    scaled = max(2, round(base * factor))
    result['resolution'] = [size // base * scaled for size in resolution]
    result['neighbors'] = max(1, math.ceil(metadata['neighbors'] * scaled / base))
    if result['neighbors'] > 8:
        raise ValueError('Scaled reconstruction neighborhood exceeds supported radius 8')
    return result


def feature_film(metadata, args):
    if args.renderer == 'mitsuba' or args.refine_steps:
        return (args.film_side, args.film_side)
    size = metadata['resolution'][-2:]
    side = args.feature_side or max(64, min(size))
    return tuple(round(n * side / min(size)) for n in size)


def objective(model, args, film, style, content, device):
    endpoints = tuple(args.style_layers.split(',')) if args.style_layers else (
        ('conv2_1', 'conv3_1') if args.network == 'vgg19' else ('conv2d2', 'mixed3b', 'mixed4b'))
    weights = tuple(float(v) for v in args.layer_weights.split(',')) if args.layer_weights else (1.,) * len(endpoints)
    from neural_flow_style.features.resize import resize as cubic_resize

    def resize(image):
        if image is None:
            return None
        height, width = image.shape[-2:]
        ratio = film[1] / film[0]
        crop_width, crop_height = (max(1, int(height * ratio)), height) if width / height > ratio else (
            width, max(1, int(width / ratio)))
        left, top = (width - crop_width) // 2, (height - crop_height) // 2
        cropped = image[0, :, top:top + crop_height, left:left + crop_width].to(device)
        return cubic_resize(cropped.permute(1, 2, 0), tuple(film)).permute(2, 0, 1)[None]
    layer = args.content_layer
    if args.network == 'vgg19' and layer.startswith('mixed'):
        layer = 'conv3_1'
    return LNSTObjective(model, semantic_endpoint=layer, semantic_channel=args.content_channel,
        style_rgb=resize(style), content_rgb=resize(content), style_endpoints=endpoints, layer_weights=weights,
        mask_style=args.mode == 'color' and args.renderer == 'torch' if args.style_mask is None else args.style_mask,
        semantic_weight=args.content_weight, style_weight=args.style_weight,
        histogram_weight=args.histogram_weight, tv_weight=args.tv_weight, mask_reference=args.mask_reference).to(device)


def project(variable, frame, args):
    if args.mode == 'color':
        variable.clamp_(0, 1)
    elif args.mode == 'position':
        lower = (args.boundary_margin - frame['positions']).clamp_min(-args.position_limit)
        upper = (1 - args.boundary_margin - frame['positions']).clamp_max(args.position_limit)
        if (lower > upper).any():
            raise ValueError('Source particles lie outside the bounded position-control domain')
        variable.copy_(torch.maximum(torch.minimum(variable, upper), lower))
    if not torch.isfinite(variable).all():
        raise ValueError('Nonfinite particle state')


def cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [cpu_state(item) for item in value]
    return value
