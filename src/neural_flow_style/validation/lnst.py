"""Finite differences through particle reconstruction, rendering and features."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as functional

from neural_flow_style.features.export import digest
from neural_flow_style.features.vgg import load_lnst_model
from neural_flow_style.features.lnst import LNSTObjective
from neural_flow_style.optimization.lnst import MODES, preview, source_identity
from neural_flow_style.paths import RESOURCE_ROOT


def audit_source():
    manifest = json.loads((RESOURCE_ROOT / 'configs/lnst-source-v1.json').read_text())
    checks = {name: digest(RESOURCE_ROOT / 'licenses' / name) == sha
              for name, sha in manifest['license_files_sha256'].items()}
    if not all(checks.values()):
        raise ValueError('LNST source notices changed')
    return {'passed': True, 'checks': checks, 'source_revision': manifest['source_revision'],
            'scope': 'Licensed adaptation provenance; original TensorFlow runtime not executed'}


def run_checks(device: str, model_directory: Path, renderer='torch', network='inception') -> dict:
    audit_source()
    before = source_identity()
    rng = np.random.default_rng(9041)
    model = load_lnst_model(model_directory, network).to(device=device, dtype=torch.float64)
    endpoints = ('conv2_1', 'conv3_1') if network == 'vgg19' else ('conv2d2', 'mixed3b', 'mixed4b')
    semantic = 'conv3_1' if network == 'vgg19' else 'mixed3b_3x3_bottleneck_pre_relu'
    rows = []
    for mode, dimensions in [(mode, 2 if mode == 'color' else 3) for mode in MODES] + [('color', 3)]:
        metadata = {'domain': [1.] * dimensions, 'resolution': [24] * dimensions,
                    'radius': .02, 'neighbors': 2, 'rest_density': 1000.}
        positions = torch.tensor(rng.uniform(.18, .82, (48, dimensions)), device=device, dtype=torch.float64)
        density = torch.tensor(rng.uniform(.2, .8, (48, 2 if dimensions == 3 else 1)), device=device, dtype=torch.float64)
        if mode == 'color' and dimensions == 2:
            density.fill_(1000.)
        frame = {'positions': positions, 'density': density, 'color': positions.new_full((48, 3), .45)}
        shape = density.shape if mode == 'density' else (48, dimensions if mode == 'position' else 3)
        variable = torch.tensor(rng.uniform(-.002, .002, shape), device=device, dtype=torch.float64)
        if mode == 'color':
            variable += .45
            target = torch.tensor(rng.uniform(.1, .9, (1, 3, 64, 64)), device=device, dtype=torch.float64)
        else:
            target = None
        objective = LNSTObjective(model, style_rgb=target, mask_style=mode == 'color',
            semantic_endpoint=semantic, style_endpoints=endpoints, layer_weights=(1.,) * len(endpoints)).to(device)
        def evaluate(field):
            rgb, mask, _ = preview(frame, field, mode, metadata,
                appearance='liquid' if mode == 'color' and dimensions == 3 else 'smoke', transmit=.1)
            return objective(functional.interpolate(rgb, size=(64, 64), mode='bilinear', align_corners=False),
                functional.interpolate(mask, size=(64, 64), mode='bilinear', align_corners=False))
        variable.requires_grad_(True)
        gradient, = torch.autograd.grad(evaluate(variable), variable)
        direction = torch.tensor(rng.normal(size=shape), device=device, dtype=torch.float64)
        direction = direction / direction.norm()
        eps = 1e-5
        with torch.no_grad():
            finite = float((evaluate(variable + eps * direction) - evaluate(variable - eps * direction)) / (2 * eps))
        analytic = float((gradient * direction).sum())
        error = abs(finite - analytic) / max(abs(finite), abs(analytic), 1e-8)
        rows.append({'mode': mode, 'dimensions': dimensions, 'autograd': analytic, 'finite_difference': finite,
                     'relative_error': error, 'passed': bool(np.isfinite(error) and error < .005)})
    liquid = None
    if renderer == 'mitsuba':
        from neural_flow_style.validation.liquid import check_mitsuba
        liquid = check_mitsuba(device)
    unchanged = before == source_identity()
    return {'complete': True, 'passed': all(row['passed'] for row in rows) and unchanged,
        'device': device, 'dtype': 'float64', 'model_manifest_sha256': model.manifest_sha256,
        'sources': before, 'sources_unchanged': unchanged, 'checks': rows, 'renderer': renderer,
        'mitsuba': liquid, 'network': network,
        'scope': 'Four bounded Torch particle-to-feature derivatives and optional sampled surface-render VJPs; '
                 'not original-runtime or universal certification'} | (
                     {'passed': all(row['passed'] for row in rows) and unchanged and liquid['passed']} if liquid else {})


def admit_checks(path: Path, device: str, model_directory: Path, renderer='torch', network='inception'):
    report = json.loads(path.read_text())
    if (report.get('complete') is not True or report.get('passed') is not True
            or report.get('device') != device or report.get('sources') != source_identity()
            or report.get('network') != network
            or report.get('model_manifest_sha256') != digest(model_directory / 'model.json')
            or renderer == 'mitsuba' and not (report.get('renderer') == 'mitsuba' and report.get('mitsuba', {}).get('passed'))):
        raise ValueError('Fresh passing particle/feature certificate for this source, model and device required')
    return digest(path)
