"""Torch VGG19 features using the official TF-Slim convolution checkpoint.

LNST uses RGB * 255 minus [123.675, 116.28, 103.53], without division by
standard deviation, and average pooling. Torchvision's preprocessing and max
pooling are different. No TensorFlow dependency is loaded by this module.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional

from neural_flow_style.features.export import digest
from neural_flow_style.features.vgg_constants import BLOCKS, CHECKPOINT_SHA256, LAYERS, MEAN


class LNSTVGG19(nn.Module):
    def __init__(self, directory: Path):
        super().__init__()
        self.manifest_sha256 = digest(directory / 'model.json')
        metadata = json.loads((directory / 'model.json').read_text())
        if (metadata.get('schema_version') != 1 or metadata.get('network') != 'vgg19'
                or metadata.get('checkpoint_sha256') != CHECKPOINT_SHA256
                or metadata.get('weights_sha256') != digest(directory / 'weights.npz')):
            raise ValueError('Official exported LNST VGG19 model identity required')
        self.register_buffer('mean', torch.tensor(MEAN)[None, :, None, None])
        self.layers = nn.ModuleDict()
        previous = 3
        with np.load(directory / 'weights.npz', allow_pickle=False) as archive:
            for block, (count, channels) in enumerate(zip(BLOCKS, (64, 128, 256, 512, 512)), 1):
                for layer in range(1, count + 1):
                    name = f'conv{block}_{layer}'
                    weight, bias = archive[name + '.weight'], archive[name + '.bias']
                    if (weight.shape != (channels, previous, 3, 3) or bias.shape != (channels,)
                            or weight.dtype != np.float32 or bias.dtype != np.float32
                            or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
                        raise ValueError('Malformed official VGG19 convolution')
                    conv = nn.Conv2d(previous, channels, 3, padding=1)
                    conv.weight = nn.Parameter(torch.from_numpy(weight.copy()), requires_grad=False)
                    conv.bias = nn.Parameter(torch.from_numpy(bias.copy()), requires_grad=False)
                    self.layers[name] = conv
                    previous = channels
        self.eval().requires_grad_(False)

    def forward(self, rgb, endpoints=('conv2_1', 'conv3_1')):
        if rgb.ndim != 4 or rgb.shape[1] != 3 or not endpoints or len(set(endpoints)) != len(endpoints):
            raise ValueError('NCHW RGB and unique nonempty endpoints required')
        if set(endpoints) - set((*LAYERS, *(f'pool{i}' for i in range(1, 6)), 'input')):
            raise ValueError('Unsupported VGG19 endpoint')
        result = {'input': rgb * 255} if 'input' in endpoints else {}
        value = rgb * 255 - self.mean
        for block, count in enumerate(BLOCKS, 1):
            for layer in range(1, count + 1):
                name = f'conv{block}_{layer}'
                value = functional.relu(self.layers[name](value))
                if name in endpoints:
                    result[name] = value
                if len(result) == len(endpoints):
                    return result
            value = functional.avg_pool2d(value, 2, 2)
            name = f'pool{block}'
            if name in endpoints:
                result[name] = value
            if len(result) == len(endpoints):
                return result
        return result


def load_lnst_model(directory: Path, network='inception'):
    if network == 'vgg19':
        return LNSTVGG19(directory)
    if network != 'inception':
        raise ValueError('Select inception or vgg19')
    from neural_flow_style.features.inception import TNSTInception
    return TNSTInception(directory, pool1=False, input_mean=MEAN)
