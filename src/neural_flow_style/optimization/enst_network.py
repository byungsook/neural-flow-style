"""Experimental single-style 3D encoder-decoder following ENST Figure 9.

Channel widths, zero padding, interpolation alignment and neutral head
initialization are explicit reproduction choices not specified by the paper.
There is no trained model or arbitrary-style conditioning bundled here.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as functional

from neural_flow_style.optimization.enst import (
    _field, limit_displacement, linear_transport, modulate_density,
)


class ENSTNetwork(nn.Module):
    def __init__(self, *, mode: str = 'density', widths: tuple[int, int] = (16, 32),
                 minimum: float = 0., maximum: float = 2., maximum_cells: float = 2., density_head: str = 'atan',
                 displacement_head: str = 'hard'):
        super().__init__()
        if (mode not in ('density', 'displacement') or len(widths) != 2
                or any(type(size) is not int or size < 1 for size in widths)
                or not all(math.isfinite(value) for value in (minimum, maximum, maximum_cells))
                or not 0 <= minimum <= 1 <= maximum or minimum >= maximum or maximum_cells <= 0
                or density_head not in ('atan', 'clamp') or displacement_head not in ('hard', 'smooth')
                or mode == 'density' and density_head == 'atan' and not minimum < 1 < maximum):
            raise ValueError('Select valid mode, two positive widths and finite bounds containing the neutral control')
        self.mode, self.widths = mode, tuple(widths)
        self.minimum, self.maximum, self.maximum_cells = minimum, maximum, maximum_cells
        self.density_head = density_head
        self.displacement_head = displacement_head
        self.head_offset = math.tan(math.pi * ((1 - minimum) / (maximum - minimum) - .5)) if mode == 'density' and density_head == 'atan' else 0.
        self.encoder = nn.ModuleList((nn.Conv3d(1, widths[0], 5, stride=2, padding=2),
                                      nn.Conv3d(widths[0], widths[1], 3, stride=2, padding=1)))
        self.middle = nn.ModuleList(nn.Conv3d(widths[1], widths[1], 3, padding=1) for _ in range(4))
        self.decoder = nn.ModuleList((nn.Conv3d(widths[1], widths[0], 3, padding=1),
                                      nn.Conv3d(widths[0], widths[0], 3, padding=1)))
        self.head = nn.Conv3d(widths[0], 1 if mode == 'density' else 3, 3, padding=1)
        for convolution in (*self.encoder, *self.middle, *self.decoder):
            nn.init.kaiming_normal_(convolution.weight, a=.01, nonlinearity='leaky_relu')
            nn.init.zeros_(convolution.bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def configuration(self) -> dict:
        return {'mode': self.mode, 'widths': list(self.widths), 'minimum': self.minimum,
                'maximum': self.maximum, 'maximum_cells': self.maximum_cells,
                'padding': 'zero', 'upsampling': 'trilinear-align_corners=False-to-encoder-shapes',
                'density_head': self.density_head, 'density_head_offset': self.head_offset,
                'hidden_initialization': 'Kaiming-normal-LeakyReLU-0.01; zero biases',
                'displacement_head': ('Smooth radial bound with nonzero radial derivative outside unit logits'
                                      if self.displacement_head == 'smooth' else 'Unit logits times maximum_cells, then Euclidean norm cap'),
                'displacement_head_type': self.displacement_head,
                'smooth_displacement_formula': 'maximum_cells * logits / hypot(1,L2(logits)); float64 norm/scale, output input dtype',
                'activation': 'LeakyReLU-0.01', 'head_initialization': 'zero-neutral-control',
                'input': 'normalized-density-[0,1]', 'scope': 'experimental ENST architecture adaptation'}

    def forward(self, density: torch.Tensor) -> torch.Tensor:
        """Return a bounded scalar modulation or XYZ displacement in voxel cells."""
        _field(density, 1)
        if bool((density < 0).any()) or bool((density > 1).any()):
            raise ValueError('ENST network expects density already normalized to [0,1]')
        activate = lambda value: functional.leaky_relu(value, negative_slope=.01)
        first = activate(self.encoder[0](density))
        value = activate(self.encoder[1](first))
        for convolution in self.middle:
            value = activate(convolution(value))
        for convolution, size in zip(self.decoder, (first.shape[2:], density.shape[2:])):
            value = functional.interpolate(value, size=size, mode='trilinear', align_corners=False)
            value = activate(convolution(value))
        control = self.head(value)
        if self.mode == 'density':
            if self.density_head == 'atan':
                # Smooth bounded CDF: unlike hard clipping, its derivative stays
                # nonzero for finite logits well beyond the old clipping limits.
                return self.minimum + (self.maximum - self.minimum) * (.5 + torch.atan(control + self.head_offset) / math.pi)
            return (control + 1).clamp(self.minimum, self.maximum)
        if self.displacement_head == 'smooth':
            # Avoid the radial zero-gradient region outside the hard ball.
            # Float64 norm/scale avoids float32 squared-norm overflow.
            raw = control.double()
            norm = torch.linalg.vector_norm(raw, dim=1, keepdim=True)
            scale = self.maximum_cells / torch.hypot(torch.ones_like(norm), norm)
            return (raw * scale).to(control.dtype)
        return limit_displacement(control * self.maximum_cells, self.maximum_cells)

    def stylize(self, density: torch.Tensor, *, return_control=False):
        control = self(density)
        if self.mode == 'density':
            result = modulate_density(density, control, minimum=self.minimum, maximum=self.maximum)
        else:
            result = linear_transport(density, control)
        return (result, control) if return_control else result
