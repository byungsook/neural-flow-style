"""Native ENST training-path, official-feature and independent derivative gates."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from neural_flow_style.data.enst import DensityFrames, augment_density, augmentation, sample_patch, split_frames
from neural_flow_style.features.enst import BLOCKS, DEFAULT_LAYERS, ENSTStyleLoss, ENSTVGG19, convolution_keys
from neural_flow_style.optimization.enst_network import ENSTNetwork
from neural_flow_style.optimization.enst_training import (
    GIB, base_identity, configure_torch, read_style, restore_training_state, save_training_state,
    octave_arguments, octave_objectives, stylize_octave, network_arguments, network_widths,
    training_camera, training_density,
    phase_consistency,
)
from neural_flow_style.rendering.enst import ENSTRenderer, orbit_camera, patch_camera


def feature_readback(model):
    """Independent functional convolutions, ReLUs and max pools using the weights."""
    rgb = torch.rand((1, 3, 37, 43), device=next(model.parameters()).device)
    actual = model(rgb, tuple(model.layers))
    value = (rgb - rgb.new_tensor([.485, .456, .406])[None, :, None, None]) / rgb.new_tensor([.229, .224, .225])[None, :, None, None]
    errors = {}
    with torch.no_grad():
        for block, count in enumerate(BLOCKS, 1):
            for layer in range(1, count + 1):
                name = f'conv{block}_{layer}'
                convolution = model.layers[name]
                value = torch.relu(F.conv2d(value, convolution.weight, convolution.bias, padding=1))
                errors[name] = float((actual[name] - value).abs().max())
                torch.testing.assert_close(actual[name], value, atol=0, rtol=0)
            if block < 5:
                value = F.max_pool2d(value, 2, 2)
    return {'convolution_count': len(errors), 'maximum_errors': errors, 'passed': True}


def derivative_check(model, style, layers=DEFAULT_LAYERS):
    model = model.cpu().double()
    source = (.2 + .6 * torch.rand((1, 1, 4, 5, 6), dtype=torch.float64)).requires_grad_()
    direction = torch.randn_like(source)
    direction /= direction.norm()
    renderer = ENSTRenderer((4, 5, 6), (1., 1., 1.), orbit_camera(patch_camera(), (1.,) * 3, 31., -13., aspect=1.2), resolution_hw=(20, 24),
                            bins=256, dtype=torch.float64)
    objective = ENSTStyleLoss(model, style.cpu().double(), layers).double()

    def loss(density):
        return objective(renderer(density).expand(-1, 3, -1, -1))

    value = loss(source)
    gradient = torch.autograd.grad(value, source)[0]
    actual = float((gradient * direction).sum())
    ladder = []
    for epsilon in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7):
        with torch.no_grad():
            difference = float((loss(source + epsilon * direction) - loss(source - epsilon * direction)) / (2 * epsilon))
        ladder.append({'epsilon': epsilon, 'finite_difference': difference, 'absolute_error': abs(difference - actual),
                       'relative_error': abs(difference - actual) / max(abs(actual), abs(difference), 1e-12)})
    passed = any(math.isclose(item['finite_difference'], actual, rel_tol=2e-4, abs_tol=1e-7) for item in ladder)
    return {'passed': passed, 'directional_autograd': actual, 'ladder': ladder,
            'scope': 'Float64 CPU density -> perspective absorption -> differentiable CDF -> selected official VGG19 Gram layers'}


def check(args):
    configure_torch(257)
    identity = base_identity(args.model, args.style, args.device)
    output = args.output
    report = {'schema_version': 1, 'passed': False, 'identity': identity, 'mode': args.mode,
              'maximum_patch': args.patch, 'scope': 'Native streamed training path and derivatives; no trained-model or final-render quality'}
    began = time.perf_counter()
    try:
        model = ENSTVGG19(args.model).to(args.device)
        report['official_features'] = feature_readback(model)
        style = read_style(args.style, args.style_size, args.device, args.style_grayscale)
        report['derivative'] = derivative_check(model, style, args.layers)
        if not report['derivative']['passed']:
            raise ValueError('Independent ENST renderer/CDF/official-feature derivative failed')
        model = model.to(device=args.device, dtype=torch.float32)
        stages, objectives = octave_objectives(args, model)
        cache = DensityFrames(args.cache)
        frames, _ = split_frames(cache.frames)
        rng = np.random.RandomState(257)
        source, selection = sample_patch(cache, frames, args.patch, rng)
        transform = augmentation(rng, y_degrees=args.y_rotation)
        source = training_density(source.to(args.device), transform, args.view_training)
        network = ENSTNetwork(mode=args.mode, widths=network_widths(args), maximum=args.maximum_scale, density_head=args.density_head,
                              maximum_cells=args.maximum_cells, displacement_head=args.displacement_head).to(args.device)
        optimizer = torch.optim.Adam(network.parameters(), lr=5e-6)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-4, total_steps=4, div_factor=20)
        sizes = tuple(stage['size'] for stage in stages)
        view = training_camera(transform, args.view_training)
        renderers = {stage['size']: ENSTRenderer((stage['size'],) * 3, (1.,) * 3, view,
                                                absorption=stage['absorption'], device=args.device) for stage in stages}
        reference = ENSTRenderer((args.patch,) * 3, (1.,) * 3, view)
        for name in ('grid', 'lengths', 'mask'):
            torch.testing.assert_close(getattr(renderers[args.patch], name).cpu(), getattr(reference, name), rtol=0, atol=0)
        report['device_frustum_parity'] = {'passed': True, 'scope': 'Native sampled camera; CPU and device grid/lengths/mask exactly equal'}
        if torch.device(args.device).type == 'cuda':
            torch.cuda.reset_peak_memory_stats()

        def update(net, opt, schedule):
            opt.zero_grad(set_to_none=True)
            losses = []
            for stage in stages:
                size = stage['size']
                field = source if size == args.patch else F.interpolate(source, size=(size,) * 3, mode='trilinear', align_corners=False)
                image = renderers[size](stylize_octave(net, field, stage['displacement_scale'])).expand(-1, 3, -1, -1)
                loss = objectives[size](image)
                if not bool(torch.isfinite(loss)):
                    raise ValueError('Nonfinite native ENST objective')
                (loss / len(sizes)).backward()
                losses.append(float(loss.detach()))
            if args.phase_consistency:
                penalty = args.phase_consistency * phase_consistency(net, source, int(schedule.last_epoch))
                penalty.backward()
                losses.append(float(penalty.detach()))
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            if not math.isfinite(float(norm)) or float(norm) <= 0:
                raise ValueError('Native ENST head requires a finite nonzero gradient')
            opt.step()
            schedule.step()
            return losses

        first = update(network, optimizer, scheduler)
        save_training_state(output, network, optimizer, scheduler, rng, 1, [], identity)
        second = update(network, optimizer, scheduler)
        expected = {key: value.detach().clone() for key, value in network.state_dict().items()}
        recovered = ENSTNetwork(mode=args.mode, widths=network_widths(args), maximum=args.maximum_scale, density_head=args.density_head,
                                maximum_cells=args.maximum_cells, displacement_head=args.displacement_head).to(args.device)
        recovered_optimizer = torch.optim.Adam(recovered.parameters(), lr=5e-6)
        recovered_scheduler = torch.optim.lr_scheduler.OneCycleLR(recovered_optimizer, max_lr=1e-4, total_steps=4, div_factor=20)
        start, _ = restore_training_state(output / 'checkpoint.json', recovered, recovered_optimizer, recovered_scheduler, rng, identity)
        repeated = update(recovered, recovered_optimizer, recovered_scheduler)
        errors = {}
        for key, value in recovered.state_dict().items():
            errors[key] = float((value - expected[key]).abs().max())
            torch.testing.assert_close(value, expected[key], rtol=1e-6, atol=3e-7)
        for actual, reference in zip(repeated, second):
            if not math.isclose(actual, reference, rel_tol=1e-5, abs_tol=1e-5):
                raise ValueError('Actual ENST checkpoint recovery objective mismatch')
        cache.verify()
        if base_identity(args.model, args.style, args.device) != identity:
            raise ValueError('ENST gate source/model/style/device changed')
        report.update(passed=True, network_configuration=network.configuration(), style_grayscale=args.style_grayscale,
                      style_size=args.style_size, y_rotation=args.y_rotation,
                      layers=list(args.layers),
                      native_patch=selection, augmentation=transform, normalized_augmented_range=[float(source.min()), float(source.max())],
                      camera=view, view_training=args.view_training,
                      phase_consistency_weight=args.phase_consistency,
                      augmentation_placement='Input patch rotation or camera orbit explicitly selected and certificate-bound',
                      octave_sizes=list(sizes), losses_first=first, losses_second=second,
                      octave_objectives=stages,
                      recovery={'start_step': start, 'losses_repeated': repeated, 'maximum_parameter_error': max(errors.values()),
                                'scope': 'Actual fixed-patch state recovery with CUDA tolerance; exact CPU recovery is covered separately'},
                      source_unchanged=True, cache_unchanged=True,
                      peak_cuda_bytes=torch.cuda.max_memory_allocated() if torch.device(args.device).type == 'cuda' else None)
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter() - began
        (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'model', 'style', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--patch', type=int, default=128)
    parser.add_argument('--octaves', type=int, choices=(1, 2), default=2)
    octave_arguments(parser)
    network_arguments(parser)
    parser.add_argument('--mode', choices=('density', 'displacement'), default='displacement')
    parser.add_argument('--density-head', choices=('atan', 'clamp'), default='atan')
    parser.add_argument('--displacement-head', choices=('hard', 'smooth'), default='hard')
    parser.add_argument('--maximum-scale', type=float, default=2.)
    parser.add_argument('--maximum-cells', type=float, default=16.)
    parser.add_argument('--layers', nargs='+', choices=tuple(name for name, _, _ in convolution_keys()), default=DEFAULT_LAYERS)
    parser.add_argument('--style-size', type=int, default=256)
    parser.add_argument('--style-grayscale', action='store_true')
    parser.add_argument('--y-rotation', type=float, default=20.)
    parser.add_argument('--view-training', choices=('sampled', 'fixed', 'patch'), default='sampled')
    parser.add_argument('--phase-consistency', type=float, default=0.)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    network_widths(args)
    if (args.patch < 32 or args.patch % 4 or args.style_size < 32 or not 0 <= args.y_rotation <= 90
            or not math.isfinite(args.maximum_scale) or args.maximum_scale <= 1
            or not math.isfinite(args.maximum_cells) or args.maximum_cells <= 0
            or len(set(args.layers)) != len(args.layers)
            or not math.isfinite(args.phase_consistency) or args.phase_consistency < 0
            or args.phase_consistency > 0 and (args.patch < 96 or args.mode != 'displacement')):
        parser.error('--patch must be a multiple of four, at least 32')
    if args.worker:
        report = check(args)
        print(json.dumps({'passed': report['passed'], 'elapsed_seconds': report['elapsed_seconds']}))
        return
    from neural_flow_style.diagnostics.examples import admit_owner
    from neural_flow_style.runtime.linux import run_job
    args.output.mkdir(parents=True, exist_ok=False)
    command = ['/usr/bin/env', 'OMP_NUM_THREADS=8', 'OPENBLAS_NUM_THREADS=8', sys.executable, '-m',
               'neural_flow_style.validation.enst', *sys.argv[1:], '--worker']
    owner = run_job(command, args.output / 'run.log', timeout=1800, cap=None, reserve=8 * GIB, cwd=Path.cwd(), cpu_cores=8)
    (args.output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
    admit_owner(owner, True)


if __name__ == '__main__':
    main()
