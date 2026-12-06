"""LNST feature objectives and auxiliary losses for Inception or VGG19."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as functional

from neural_flow_style.features.inception import gram, semantic_loss


class LNSTObjective(nn.Module):
    def __init__(self, model, *, semantic_endpoint='mixed3b_3x3_bottleneck_pre_relu',
                 semantic_channel=44, style_rgb=None, mask_style=False,
                 style_endpoints=('conv2d2', 'mixed3b', 'mixed4b'), layer_weights=(1., 1., 1.),
                 semantic_weight=None, style_weight=None, histogram_weight=0., tv_weight=0.,
                 content_rgb=None, content_amplitude=1., mask_reference=False):
        super().__init__()
        self.model = model
        self.semantic_endpoint = semantic_endpoint
        self.semantic_channel = semantic_channel
        self.mask_style = mask_style
        self.style_endpoints = tuple(style_endpoints)
        self.layer_weights = tuple(layer_weights)
        self.semantic_weight = float((0. if style_rgb is not None else 1.) if semantic_weight is None else semantic_weight)
        self.style_weight = float((1. if style_rgb is not None else 0.) if style_weight is None else style_weight)
        self.histogram_weight, self.tv_weight = float(histogram_weight), float(tv_weight)
        self.content_amplitude, self.mask_reference = float(content_amplitude), mask_reference
        if any(not __import__('math').isfinite(x) or x < 0 for x in (
                self.semantic_weight, self.style_weight, self.histogram_weight, self.tv_weight, *self.layer_weights)):
            raise ValueError('Nonnegative finite objective weights required')
        if len(self.style_endpoints) != len(self.layer_weights) or not self.style_endpoints:
            raise ValueError('Nonempty style endpoints and matching weights required')
        self.is_style = style_rgb is not None
        if not self.is_style and (self.style_weight or self.histogram_weight):
            raise ValueError('Style image required for style/histogram objectives')
        endpoints = list(self.style_endpoints) if self.style_weight or self.histogram_weight else []
        if self.semantic_weight:
            endpoints.append(self.semantic_endpoint)
        self.endpoints = tuple(dict.fromkeys(endpoints))
        if not self.endpoints and not self.tv_weight:
            raise ValueError('At least one active feature/image objective required')
        if content_rgb is not None:
            with torch.no_grad():
                self.register_buffer('content_target', model(content_rgb, (semantic_endpoint,))[semantic_endpoint])
        if self.is_style:
            with torch.no_grad():
                targets = model(style_rgb, self.style_endpoints)
                for index, endpoint in enumerate(self.style_endpoints):
                    feature = targets[endpoint]
                    self.register_buffer(f'target_{index}', gram(feature) / (2 * feature[0].numel()))
                    if histogram_weight or mask_reference:
                        self.register_buffer(f'reference_{index}', feature)

    def forward(self, rgb, mask=None):
        features = self.model(rgb, self.endpoints) if self.endpoints else {}
        loss = rgb.new_zeros(())
        if self.semantic_weight:
            feature = features[self.semantic_endpoint]
            if hasattr(self, 'content_target'):
                term = (feature - self.content_target * self.content_amplitude).square().mean()
            elif self.semantic_channel == 0:
                term = -feature.mean()
            else:
                term = semantic_loss(feature, self.semantic_channel)
            loss = loss + self.semantic_weight * term
        for index, endpoint in enumerate(self.style_endpoints):
            if not self.style_weight and not self.histogram_weight:
                break
            feature = features[endpoint]
            denominator = feature.new_tensor(2 * feature[0].numel())
            resized = None
            if self.mask_style:
                if mask is None:
                    raise ValueError('Occupancy mask required for masked LNST style loss')
                resized = functional.interpolate(mask, size=feature.shape[-2:], mode='bicubic', align_corners=False)
                feature = feature * resized
                denominator = (2 * resized.sum((2, 3)) * feature.shape[1]).clamp_min(1e-6)[:, :, None]
            target = getattr(self, f'target_{index}')
            if self.mask_style and self.mask_reference:
                reference = getattr(self, f'reference_{index}')
                if reference.shape[-2:] != feature.shape[-2:]:
                    raise ValueError('Reference masking requires matching style/output feature size')
                target = gram(reference * resized) / denominator
            if self.style_weight:
                loss = loss + self.style_weight * self.layer_weights[index] * (gram(feature) / denominator - target).square().sum()
            if self.histogram_weight:
                reference = getattr(self, f'reference_{index}')
                loss = loss + self.histogram_weight * self.layer_weights[index] * histogram_loss(
                    features[endpoint], reference, resized)
        if self.tv_weight:
            loss = loss + self.tv_weight * total_variation(rgb * 255)
        return loss


def total_variation(image):
    """TF image.total_variation: spatial absolute differences, sum then batch mean."""
    return (image[..., 1:, :] - image[..., :-1, :]).abs().sum((1, 2, 3)).mean() + (
        image[..., :, 1:] - image[..., :, :-1]).abs().sum((1, 2, 3)).mean()


def histogram_loss(feature, reference, mask=None, bins=255):
    """Fixed-width CDF matching with detached targets, by batch and channel.

    The CDF/bin assignment is discrete. Targets are stop-gradient, as in iterative
    histogram matching; derivatives through bin boundaries are not claimed.
    """
    loss = feature.new_zeros(())
    for batch in range(len(feature)):
        for channel in range(feature.shape[1]):
            source = feature[batch, channel].flatten()
            if mask is not None:
                source = source[mask[batch, 0].flatten() != 0]
            if not source.numel():
                continue
            target = reference[min(batch, len(reference) - 1), channel].flatten().detach()
            with torch.no_grad():
                low = torch.minimum(source.min(), target.min())
                high = torch.maximum(source.max(), target.max())
                if high <= low:
                    matched = target.mean().expand_as(source)
                else:
                    delta = (high - low) / bins
                    a = ((source.detach() - low) / delta).long().clamp(0, bins - 1)
                    b = ((target - low) / delta).long().clamp(0, bins - 1)
                    cdf_a = torch.bincount(a, minlength=bins).cumsum(0).to(feature.dtype) / source.numel()
                    cdf_b = torch.bincount(b, minlength=bins).cumsum(0).to(feature.dtype) / target.numel()
                    right = torch.searchsorted(cdf_b, cdf_a).clamp(0, bins - 1)
                    left = (right - 1).clamp_min(0)
                    fraction = (cdf_a - cdf_b[left]) / (cdf_b[right] - cdf_b[left]).clamp_min(1e-12)
                    indices = (left + fraction.clamp(0, 1)).round().long()
                    matched = low + (indices[a] + .5) * delta
            loss = loss + (source - matched).square().sum()
    return loss


def particle_regularization(field, attribute, *, pressure_weight=0., density_weight=0.):
    result = attribute.new_zeros(())
    if pressure_weight:
        if field.ndim != 5 or field.shape[1] != 1:
            raise ValueError('Pressure regularization requires a scalar 3D SPH field')
        pressure = torch.where(field > 0, field - 1, 0.)
        result = result + pressure_weight * pressure.square().mean()
    if density_weight:
        clipped = attribute.clamp(-1, 1)
        result = result + density_weight * (clipped.sum().square() - 1000 * torch.log(clipped.abs() + 1e-6).sum())
    return result
