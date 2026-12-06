"""Public ENST density export with checkpoint-bound input normalization."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.features.export import digest
from neural_flow_style.optimization import enst_inference
from neural_flow_style.optimization.enst_inference import admit_inference_cache, infer_density
from neural_flow_style.optimization.enst_training import GIB, configure_torch, device_identity, source_identity, storage_admit


def export_sources():
    return {**source_identity(), 'optimization.enst_inference': digest(Path(enst_inference.__file__)),
            'optimization.enst_export': digest(Path(__file__))}


def load_model(training, device, *, allow_partial=False):
    return enst_inference.load_model(training, device, allow_partial=allow_partial)


def inference_cache(directory, model, *, normalization=None, unseen_scene=False):
    identity = model['identity']
    divisor = identity['cache']['normalization']
    if divisor != identity['configuration'].get('density_normalization', divisor):
        raise ValueError('Checkpoint cache and training configuration disagree on density normalization')
    if normalization is None or normalization == divisor:
        return DensityFrames(directory, normalization=divisor)
    if not unseen_scene:
        raise ValueError('An input density unit conversion requires an unseen scene')
    cache = DensityFrames(directory, normalization=normalization)
    if cache.manifest_sha256 == identity['cache']['manifest_sha256']:
        raise ValueError('The training cache must use its checkpoint density divisor')
    return cache


def native_prediction(network, normalized, divisor, **options):
    """Return dimensionless/cell controls and density in the source cache's units."""
    control, field = infer_density(network, normalized, **options)
    if divisor != 1:
        field = field * divisor
    return control, field


def export(args):
    configure_torch(257)
    network, model = load_model(args.training, args.device, allow_partial=args.allow_partial)
    cache = inference_cache(args.cache, model, normalization=args.normalization, unseen_scene=args.unseen_scene)
    relationship = admit_inference_cache(cache.identity, model['identity']['cache'], unseen_scene=args.unseen_scene)
    selected = cache.frames if args.start is None else tuple(range(args.start, args.start + args.frames))
    if not selected or set(selected) - set(cache.frames):
        raise ValueError('Requested inference frames are outside the complete source')
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'schema_version': 1, 'complete': False, 'passed': False, 'model': model,
              'source': export_sources(),
              'execution': device_identity(args.device), 'cache': cache.identity, 'grid_xyz': list(reversed(cache.shape_zyx)),
              'frame_start': selected[0], 'frame_count': len(selected), 'saved': [], 'tile': args.tile, 'halo': args.halo,
              'density_units': 'source_cache',
              'inference_lattice': 'Zero-pad positive edges to multiples of four; predict then crop controls',
              'inference_execution': {'prediction_device': str(next(network.parameters()).device),
                                      'transport_device': str(next(network.parameters()).device) if args.tile is None else 'cpu',
                                      'return': 'CPU controls and native density; crop source before transport'},
              'scope': 'Actual native-grid density inference; no final-render or temporal-quality certificate',
              'diagnostic_partial_model': not model['training_complete'], 'source_relationship': relationship}
    began = time.perf_counter()
    try:
        if torch.device(args.device).type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        for frame in selected:
            additional = int(np.prod(cache.shape_zyx)) * 4 + 1024 * 1024
            storage_admit(args.output, additional=additional, cap=args.artifact_gib * GIB)
            density = torch.from_numpy(cache.load(frame))[None]
            before = time.perf_counter()
            control, inferred = native_prediction(network, density, cache.normalization, tile=args.tile, halo=args.halo)
            result = inferred.numpy()[0]
            if not np.isfinite(result).all() or float(result.min()) < 0:
                raise ValueError('Nonfinite/negative ENST inferred density')
            path = args.output / f'{frame:03d}.npz'
            np.savez_compressed(path, density=result)
            with np.load(path, allow_pickle=False) as archive:
                if not np.array_equal(archive['density'], result):
                    raise ValueError('ENST native density export did not roundtrip exactly')
            entry = {'frame': frame, 'path': path.name, 'sha256': digest(path), 'shape': list(result.shape),
                     'inference_and_export_seconds': time.perf_counter() - before,
                     'density_sum_source': float(density.double().sum()) * cache.normalization,
                     'density_sum_result': float(result.astype(np.float64).sum()),
                     'control_minimum': float(control.min()), 'control_maximum': float(control.max())}
            report['saved'].append(entry)
            print(json.dumps({'frame': frame, 'seconds': entry['inference_and_export_seconds']}), flush=True)
        cache.verify()
        if any(digest(args.training / name) != value for name, value in model['training_files'].items()):
            raise ValueError('ENST trained-model inputs changed during inference')
        if export_sources() != report['source']:
            raise ValueError('ENST inference numerical source changed')
        report.update(complete=True, passed=True, storage=storage_admit(args.output, cap=args.artifact_gib * GIB))
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        report.update(elapsed_seconds=time.perf_counter() - began,
                      peak_cuda_bytes=torch.cuda.max_memory_allocated() if torch.device(args.device).type == 'cuda' else None)
        (args.output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('training', 'cache', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--tile', type=int, help='256 with halo 50 is the paper-sized example')
    parser.add_argument('--halo', type=int, default=50)
    parser.add_argument('--start', type=int)
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--artifact-gib', type=int, default=3)
    parser.add_argument('--allow-partial', action='store_true', help='Diagnostic model export, not trained-model qualification')
    parser.add_argument('--unseen-scene', action='store_true', help='Admit a new scene as inference input; preserve the training-source identity')
    parser.add_argument('--normalization', type=float,
                        help='Input density divisor for a new scene in different units. Defaults to the training divisor.')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.frames < 1 or args.artifact_gib < 1 or args.start is None and args.frames != 120:
        parser.error('Positive frame/artifact counts required; use --start for a partial source range')
    if args.worker:
        report = export(args)
        print(json.dumps({'passed': report['passed'], 'frames': len(report['saved'])}))
        return
    from neural_flow_style.runtime.execution import launch_worker
    owner = args.output.parent / (args.output.name + '-owner')
    command = [sys.executable, '-m', 'neural_flow_style.optimization.enst_export', *sys.argv[1:], '--worker']
    launch_worker(command, owner, timeout=4 * 3600, cpu_cores=8)


if __name__ == '__main__':
    main()
