"""Torch execution of the official TNST feature graph and public loss recipes."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional

from neural_flow_style.features.export import ENDPOINTS, GRAPH_SHA256


def same_padding(image: torch.Tensor, kernel: tuple[int, int], stride: tuple[int, int],
                 fill: float = 0.) -> torch.Tensor:
    height, width = image.shape[-2:]
    pad_height = max((height - 1) // stride[0] * stride[0] + kernel[0] - height, 0)
    pad_width = max((width - 1) // stride[1] * stride[1] + kernel[1] - width, 0)
    return functional.pad(image, (pad_width // 2, pad_width - pad_width // 2,
                                 pad_height // 2, pad_height - pad_height // 2), value=fill)


def response_normalize(image: torch.Tensor, radius: int, alpha: float,
                       beta: float, bias: float) -> torch.Tensor:
    padded = functional.pad(image.square(), (0, 0, 0, 0, radius, radius))
    total = torch.zeros_like(image)
    for offset in range(2 * radius + 1):
        total = total + padded[:, offset:offset + image.shape[1]]
    return image / (bias + alpha * total).pow(beta)


class TNSTInception(nn.Module):
    def __init__(self, model_directory: Path, pool1: bool = True, input_mean=117.):
        super().__init__()
        manifest_path = model_directory / 'model.json'
        self.manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        self.metadata = json.loads(manifest_path.read_text())
        if self.metadata['schema_version'] != 1 or self.metadata['graph_sha256'] != GRAPH_SHA256:
            raise ValueError('Unexpected feature model identity')
        constants_path = model_directory / 'constants.npz'
        if hashlib.sha256(constants_path.read_bytes()).hexdigest() != self.metadata['constants_sha256']:
            raise ValueError('Feature weights hash mismatch')
        graph_path = model_directory / 'tensorflow_inception_graph.pb'
        if hashlib.sha256(graph_path.read_bytes()).hexdigest() != GRAPH_SHA256:
            raise ValueError('Feature GraphDef hash mismatch')
        self.operations = self.metadata['operations']
        self.nodes = {node['name']: node for node in self.operations}
        self.pool1 = pool1
        mean = torch.as_tensor(input_mean, dtype=torch.float32).flatten()
        if mean.numel() not in (1, 3) or not torch.isfinite(mean).all():
            raise ValueError('Finite scalar or RGB feature mean required')
        self.register_buffer('input_mean', mean[None, :, None, None])
        self.constants = {}
        self.axes = {}
        with np.load(constants_path, allow_pickle=False) as archive:
            for index, name in enumerate(archive.files):
                array = archive[name]
                if array.ndim == 0:
                    self.axes[name] = int(array)
                else:
                    buffer_name = f'constant_{index}'
                    tensor = torch.from_numpy(array.copy())
                    if tensor.ndim == 4:
                        tensor = tensor.permute(3, 2, 0, 1).contiguous()
                    self.register_buffer(buffer_name, tensor)
                    self.constants[name] = buffer_name
        self.eval()

    def forward(self, rgb: torch.Tensor, endpoints: tuple[str, ...] = ENDPOINTS) -> dict[str, torch.Tensor]:
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError('Expected NCHW RGB input in 0..1 units')
        if not endpoints or len(set(endpoints)) != len(endpoints) or set(endpoints) - set(ENDPOINTS):
            raise ValueError('Unsupported or duplicate feature endpoints')
        required = set()

        def visit(name: str) -> None:
            if name in required:
                return
            required.add(name)
            for source in self.nodes[name]['inputs']:
                visit(source)

        for endpoint in endpoints:
            visit(endpoint)
        operations = [node for node in self.operations if node['name'] in required]
        consumers = Counter(source for node in operations for source in node['inputs'])
        values = {'input': rgb * 255 - self.input_mean}
        for node in operations:
            name, operation, inputs = node['name'], node['op'], node['inputs']
            if operation in ('Const', 'Placeholder'):
                continue
            arguments = [getattr(self, self.constants[source]) if source in self.constants
                         else self.axes[source] if source in self.axes else values[source] for source in inputs]
            if operation == 'Conv2D':
                image, weight = arguments
                stride = tuple(node['strides'][1:3])
                if name == 'conv2d0_pre_relu/conv' and self.pool1:
                    stride = (1, 1)
                if node['padding'] == 'SAME':
                    image = same_padding(image, tuple(weight.shape[-2:]), stride)
                elif node['padding'] != 'VALID':
                    raise ValueError('Unsupported convolution padding')
                values[name] = functional.conv2d(image, weight, stride=stride)
            elif operation == 'BiasAdd':
                values[name] = arguments[0] + arguments[1][None, :, None, None]
            elif operation == 'Relu':
                values[name] = functional.relu(arguments[0])
            elif operation == 'MaxPool':
                kernel, stride = tuple(node['ksize'][1:3]), tuple(node['strides'][1:3])
                image = arguments[0]
                if node['padding'] == 'SAME':
                    image = same_padding(image, kernel, stride, float('-inf'))
                elif node['padding'] != 'VALID':
                    raise ValueError('Unsupported pooling padding')
                values[name] = functional.max_pool2d(image, kernel, stride)
            elif operation == 'LRN':
                values[name] = response_normalize(arguments[0], node['depth_radius'],
                                                  node['alpha'], node['beta'], node['bias'])
            elif operation == 'Concat':
                if arguments[0] != 3:
                    raise ValueError('Only NHWC channel concatenation is supported')
                values[name] = torch.cat(arguments[1:], dim=1)
            else:
                raise ValueError(f'Unsupported feature operation: {operation}')
            for source in inputs:
                consumers[source] -= 1
                if consumers[source] == 0 and source not in endpoints:
                    values.pop(source, None)
        return {endpoint: values[endpoint] for endpoint in endpoints}


def semantic_loss(feature: torch.Tensor, channel: int) -> torch.Tensor:
    if not 0 < channel < feature.shape[1] - 1:
        raise ValueError('Public example channels must have both suppression groups')
    return (-feature[:, channel].mean() + feature[:, :channel].abs().mean()
            + feature[:, channel + 1:].abs().mean())


def gram(feature: torch.Tensor) -> torch.Tensor:
    flattened = feature.flatten(2)
    return flattened @ flattened.transpose(1, 2)


class TNSTObjective(nn.Module):
    def __init__(self, model: TNSTInception, parameters: dict, style_rgb: torch.Tensor | None = None):
        super().__init__()
        self.model = model
        self.style_weight = float(parameters['w_style'])
        self.semantic_weight = float(parameters['w_content'])
        self.semantic_endpoint = parameters['content_layer']
        self.semantic_channel = int(parameters['content_channel'])
        if parameters.get('content_target'):
            raise ValueError('Image-content matching is not a branch semantic recipe')
        self.style_endpoints = tuple(parameters['style_layer'].split(','))
        self.layer_weights = tuple(float(value) for value in parameters['w_style_layer'].split(','))
        if len(self.style_endpoints) != len(self.layer_weights):
            raise ValueError('Style layer weights must match endpoints')
        endpoints = list(self.style_endpoints) if self.style_weight else []
        if self.semantic_weight:
            endpoints.append(self.semantic_endpoint)
        self.endpoints = tuple(dict.fromkeys(endpoints))
        if not self.endpoints or set(self.endpoints) - set(ENDPOINTS):
            raise ValueError('Unsupported or empty objective endpoints')
        if self.style_weight:
            if style_rgb is None:
                raise ValueError('Style RGB is required for image-style transfer')
            with torch.no_grad():
                targets = model(style_rgb, self.style_endpoints)
                for index, endpoint in enumerate(self.style_endpoints):
                    feature = targets[endpoint]
                    self.register_buffer(f'target_{index}', gram(feature))
                    denominator = 4 * (feature.shape[1] * feature.shape[2] * feature.shape[3]) ** 2 * 1e6
                    self.register_buffer(f'denominator_{index}', feature.new_tensor(denominator))

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        features = self.model(rgb, self.endpoints)
        loss = rgb.new_zeros(())
        if self.style_weight:
            for index, endpoint in enumerate(self.style_endpoints):
                difference = gram(features[endpoint]) - getattr(self, f'target_{index}')
                loss = loss + self.style_weight * self.layer_weights[index] * difference.square().sum() / getattr(self, f'denominator_{index}')
        if self.semantic_weight:
            loss = loss + self.semantic_weight * semantic_loss(features[self.semantic_endpoint], self.semantic_channel)
        return loss
