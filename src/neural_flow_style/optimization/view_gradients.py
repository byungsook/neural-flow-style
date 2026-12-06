"""Accumulate view adjoints before one VJP through a frame's deformation."""
from __future__ import annotations

import torch


def factorized_view_gradient(source, potential, parameters, views, profile, objective):
    if not views:
        raise ValueError('At least one optimization view required')
    stylized = profile.deform(source, potential, parameters)
    adjoint = torch.zeros_like(stylized)
    losses = []
    for view in views:
        loss = objective(profile.render(stylized, parameters['transmit'], view))
        derivative, = torch.autograd.grad(loss, stylized)
        adjoint += derivative / len(views)
        losses.append(float(loss.detach()))
        del loss, derivative
    gradient, = torch.autograd.grad(stylized, potential, grad_outputs=adjoint)
    return gradient, losses
