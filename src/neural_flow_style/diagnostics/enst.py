"""Matched native ENST style-loss and optional source-motion diagnostics.

This evaluates exported densities with one common perspective/CDF/VGG setup.
It neither differentiates Mitsuba nor treats original-motion residuals as a
perceptual temporal-quality score. Full and diagnostic ranges are explicit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.features.enst import DEFAULT_LAYERS, ENSTStyleLoss, ENSTVGG19
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.enst import linear_transport
from neural_flow_style.optimization.enst_direct import MotionFrames, proxy_image
from neural_flow_style.optimization.enst_training import (
    GIB, configure_torch, device_identity, read_style, source_identity, storage_admit,
)
from neural_flow_style.paths import PACKAGE_ROOT, RESOURCE_ROOT
from neural_flow_style.rendering.enst import ENSTRenderer
from neural_flow_style.rendering.enst_final import load_result, load_source, matches_cache, result_inputs


def admit_comparison(direct_identity, network_manifest, cache_identity, evaluator):
    """Reject unrelated caches, styles, features and incompatible evaluations."""
    model = network_manifest.get('model', {})
    base = model.get('identity', {}).get('base', {})
    config = model.get('identity', {}).get('configuration', {})
    if (network_manifest.get('complete') is not True or network_manifest.get('passed') is not True
            or model.get('training_complete') is not True):
        raise ValueError('Complete trained-network exports required for comparison')
    if (direct_identity.get('cache') != cache_identity
            or not matches_cache(network_manifest, cache_identity, source_units=True)):
        raise ValueError('Both results must bind the same evaluated source cache')
    pairs = (('style_sha256', 'style_sha256'), ('model_sha256', 'model_manifest_sha256'),
             ('weights_sha256', 'model_weights_sha256'))
    for direct_key, network_key in pairs:
        if direct_identity.get(direct_key) != evaluator[direct_key] or base.get(network_key) != evaluator[direct_key]:
            raise ValueError('Style and feature-model identities must agree')
    if direct_identity.get('scene_sha256') != evaluator['scene_sha256']:
        raise ValueError('Use the direct optimizer scene for matched front-view evaluation')
    for settings in (direct_identity.get('configuration', {}), config):
        if any(settings.get(name) != evaluator[name] for name in ('layers', 'style_size', 'style_grayscale')):
            raise ValueError('Common style size, color treatment and Gram layers required')


def density_residual(actual, previous, forward_motion):
    """Align previous density by raw forward interval motion and measure error."""
    aligned = linear_transport(previous, -forward_motion)
    error = actual - aligned
    occupied = (actual > .01) | (aligned > .01)
    return {'all_space_mse': float(error.square().double().mean()),
            'all_space_mae': float(error.abs().double().mean()),
            'occupied_union_mse': float(error[occupied].square().double().mean()) if bool(occupied.any()) else 0.,
            'occupied_cells': int(occupied.sum())}


def evaluation_sources():
    extras = ('diagnostics.enst', 'optimization.enst_direct', 'data.cache', 'rendering.enst_final')
    return {**source_identity(), **{name: digest(PACKAGE_ROOT / Path(name.replace('.', '/')).with_suffix('.py'))
                                    for name in extras}}


def verify_input_bindings(bindings):
    """Read back admitted input files, including JSON string path keys."""
    if any(digest(Path(path)) != value for path, value in bindings.items()):
        raise ValueError('Comparison admitted input changed')


def compare(args):
    configure_torch(257)
    cache = DensityFrames(args.cache)
    direct_records = result_inputs(args.direct, cache)
    network_records = result_inputs(args.network, cache, source_units=True)
    direct_identity_path = args.direct.parent.parent / 'identity.json'
    direct_identity = json.loads(direct_identity_path.read_text())
    network_manifest = json.loads(args.network.read_text())
    evaluator = {'style_sha256': digest(args.style), 'model_sha256': digest(args.model / 'model.json'),
                 'weights_sha256': digest(args.model / 'features.pt'), 'scene_sha256': digest(args.scene),
                 'layers': list(DEFAULT_LAYERS), 'style_size': args.style_size, 'style_grayscale': args.style_grayscale}
    admit_comparison(direct_identity, network_manifest, cache.identity, evaluator)
    selected = cache.frames if args.start is None else tuple(range(args.start, args.start + args.frames))
    if not selected or set(selected) - (set(direct_records) & set(network_records)):
        raise ValueError('Both results must contain every requested comparison frame')
    if args.temporal and len(selected) < 2:
        raise ValueError('Temporal diagnostics need at least two adjacent frames')
    scene = json.loads(args.scene.read_text())
    quality = scene['presets']['production']
    renderer = ENSTRenderer(cache.shape_zyx, scene['extent_xyz'], scene['camera'],
                            aspect=quality['width'] / quality['height'])
    model = ENSTVGG19(args.model).to(args.device)
    objective = ENSTStyleLoss(model, read_style(args.style, args.style_size, args.device,
                                               args.style_grayscale), DEFAULT_LAYERS).to(args.device)
    motion = MotionFrames(cache, selected) if args.temporal else None
    bindings = {str(path.absolute()): digest(path) for path in
                (args.direct, args.network, direct_identity_path, args.style,
                 args.scene, args.model / 'model.json', args.model / 'features.pt')}
    sources = evaluation_sources()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'schema_version': 1, 'passed': False, 'complete': False, 'frames': list(selected),
              'native_grid_xyz': list(reversed(cache.shape_zyx)), 'cache': cache.identity,
              'evaluator': evaluator, 'camera': scene['camera'], 'source': sources, 'input_sha256': bindings,
              'compared_density_units': 'source_cache', 'network_input_cache': network_manifest['cache'],
              'execution': device_identity(args.device), 'renderer': renderer.specification,
              'evaluation': 'CPU perspective absorption/CDF, CUDA or CPU official VGG19, same native frame and target',
              'frame_range': 'complete source sequence' if args.start is None else 'explicit diagnostic range',
              'temporal_scope': 'Original source-motion density residual; transformed styled velocity and perception untested',
              'style_loss': [], 'temporal': [], 'scope': 'Matched field diagnostics; no paper runtime or artistic-equivalence claim'}
    began = time.perf_counter()
    previous = None
    labels = ('source', 'direct', 'network')
    try:
        with torch.no_grad():
            for frame in selected:
                fields = {'source': load_source(cache, frame),
                          'direct': load_result(direct_records[frame], cache.shape_zyx),
                          'network': load_result(network_records[frame], cache.shape_zyx)}
                losses = {'frame': frame}
                for name, field in fields.items():
                    rgb = proxy_image(renderer, field.to(args.device)).expand(-1, 3, -1, -1)
                    value = objective(rgb)
                    if not bool(torch.isfinite(value)):
                        raise ValueError('Nonfinite native comparison objective')
                    losses[name] = float(value)
                report['style_loss'].append(losses)
                if previous is not None and motion is not None:
                    interval = frame - 1
                    velocity = motion.load(interval, cache.shape_zyx, 'cpu')
                    row = {'from': interval, 'to': frame}
                    row.update({name: density_residual(fields[name], previous[name], velocity) for name in labels})
                    report['temporal'].append(row)
                previous = fields
                print(json.dumps({'frame': frame, 'total': len(selected), 'loss': losses}), flush=True)
                storage_admit(args.output, cap=GIB)
        cache.verify()
        if motion:
            motion.verify()
        if evaluation_sources() != sources:
            raise ValueError('Comparison source changed')
        verify_input_bindings(bindings)
        if any(digest(record['path']) != record['sha256'] for records in (direct_records, network_records)
               for record in records.values()):
            raise ValueError('Compared density payload changed')
        report['style_summary'] = {name: {'mean': float(np.mean([row[name] for row in report['style_loss']])),
                                         'minimum': min(row[name] for row in report['style_loss']),
                                         'maximum': max(row[name] for row in report['style_loss'])} for name in labels}
        if motion:
            report['temporal_summary'] = {name: {metric: float(np.mean([row[name][metric] for row in report['temporal']]))
                                               for metric in ('all_space_mse', 'all_space_mae', 'occupied_union_mse')}
                                          for name in labels}
        report.update(passed=True, complete=True)
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter() - began
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'model', 'style', 'direct', 'network', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--scene', type=Path, default=RESOURCE_ROOT / 'configs/enst-smoke-perspective-v1.json')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--style-size', type=int, default=256)
    parser.add_argument('--style-grayscale', action='store_true')
    parser.add_argument('--start', type=int)
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--temporal', action='store_true', help='Use admitted raw source interval motion')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.frames < 1 or args.style_size < 32 or args.start is None and args.frames != 120:
        parser.error('Positive counts; use --start for a diagnostic frame range')
    if args.worker:
        result = compare(args)
        print(json.dumps({'passed': result['passed'], 'frames': len(result['frames'])}))
        return
    from neural_flow_style.runtime.execution import launch_worker
    owner_dir = args.output.parent / (args.output.name + '-owner')
    launch_worker(
        [sys.executable, '-m', 'neural_flow_style.diagnostics.enst', *sys.argv[1:], '--worker'],
        owner_dir, timeout=8 * 3600, cpu_cores=8,
    )


if __name__ == '__main__':
    main()
