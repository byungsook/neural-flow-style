"""Frozen PyTorch VGG19 and Gram objectives for the experimental ENST port.

Weights are provisioned from TorchVision IMAGENET1K_V1, not the TF-Slim LNST
checkpoint. RGB mean/std and max pooling follow that model; image resizing is
controlled by stylization, rather than the classification center crop.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from neural_flow_style.features.export import digest

CHECKPOINT_URL = 'https://download.pytorch.org/models/vgg19-dcbb9e9d.pth'
CHECKPOINT_PREFIX = 'dcbb9e9d'
CHECKPOINT_SHA256 = 'dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44'
BLOCKS = (2, 2, 4, 4, 4)
CHANNELS = (64, 128, 256, 512, 512)
MEAN = (.485, .456, .406)
STD = (.229, .224, .225)
DEFAULT_LAYERS = ('conv1_1', 'conv2_1', 'conv3_1', 'conv4_1', 'conv5_1')


def convolution_keys():
    """Map named convolutions to official sequential feature state keys."""
    index, previous = 0, 3
    for block, (count, channels) in enumerate(zip(BLOCKS, CHANNELS), 1):
        for layer in range(1, count + 1):
            yield f'conv{block}_{layer}', f'features.{index}', (channels, previous, 3, 3)
            previous, index = channels, index + 2
        index += 1  # MaxPool2d


def normalize_rgb(rgb):
    if (rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.is_floating_point()
            or not bool(torch.isfinite(rgb).all()) or bool((rgb < 0).any()) or bool((rgb > 1).any())):
        raise ValueError('Finite RGB NCHW values in [0,1] required')
    return (rgb - rgb.new_tensor(MEAN)[None, :, None, None]) / rgb.new_tensor(STD)[None, :, None, None]


class ENSTVGG19(nn.Module):
    def __init__(self, directory: Path):
        super().__init__()
        directory = Path(directory)
        metadata = json.loads((directory / 'model.json').read_text())
        weights_path = directory / 'features.pt'
        if (metadata.get('schema_version') != 1 or metadata.get('network') != 'torchvision-vgg19-imagenet1k-v1'
                or metadata.get('checkpoint_url') != CHECKPOINT_URL
                or metadata.get('complete') is not True or metadata.get('checkpoint_sha256') != CHECKPOINT_SHA256
                or metadata.get('weights_sha256') != digest(weights_path)):
            raise ValueError('Hash-verified official TorchVision VGG19 features required')
        weights = torch.load(weights_path, map_location='cpu', weights_only=True)
        required = {name + suffix for name, _, _ in convolution_keys() for suffix in ('.weight', '.bias')}
        if set(weights) != required:
            raise ValueError('Exactly sixteen official VGG19 convolutions required')
        self.layers = nn.ModuleDict()
        for name, _, shape in convolution_keys():
            weight, bias = weights[name + '.weight'], weights[name + '.bias']
            if (weight.shape != shape or bias.shape != (shape[0],)
                    or weight.dtype != torch.float32 or bias.dtype != torch.float32
                    or not bool(torch.isfinite(weight).all()) or not bool(torch.isfinite(bias).all())):
                raise ValueError('Malformed VGG19 convolution tensor')
            conv = nn.Conv2d(shape[1], shape[0], 3, padding=1)
            conv.weight = nn.Parameter(weight, requires_grad=False)
            conv.bias = nn.Parameter(bias, requires_grad=False)
            self.layers[name] = conv
        self.manifest_sha256 = digest(directory / 'model.json')
        self.eval().requires_grad_(False)

    def forward(self, rgb, endpoints=DEFAULT_LAYERS):
        if not endpoints or len(set(endpoints)) != len(endpoints) or set(endpoints) - set(self.layers):
            raise ValueError('Unique nonempty VGG19 convolution endpoints required')
        value, result = normalize_rgb(rgb), {}
        for block, count in enumerate(BLOCKS, 1):
            for layer in range(1, count + 1):
                name = f'conv{block}_{layer}'
                value = F.relu(self.layers[name](value))
                if name in endpoints:
                    result[name] = value
                if len(result) == len(endpoints):
                    return result
            value = F.max_pool2d(value, 2, 2)
        return result


def gram(features):
    """Channel second moment per spatial sample, independently per batch item."""
    if features.ndim != 4 or min(features.shape) < 1:
        raise ValueError('Nonempty NCHW features required')
    flattened = features.flatten(2)
    return flattened @ flattened.transpose(1, 2) / flattened.shape[-1]


class ENSTStyleLoss(nn.Module):
    def __init__(self, model: ENSTVGG19, style_rgb, layers=DEFAULT_LAYERS):
        super().__init__()
        self.model, self.endpoints = model, tuple(layers)
        with torch.no_grad():
            targets = model(style_rgb, self.endpoints)
        for name in self.endpoints:
            self.register_buffer('target_' + name, gram(targets[name]).detach())

    def forward(self, rgb):
        features = self.model(rgb, self.endpoints)
        return sum(F.mse_loss(gram(features[name]), getattr(self, 'target_' + name))
                   for name in self.endpoints) / len(self.endpoints)
