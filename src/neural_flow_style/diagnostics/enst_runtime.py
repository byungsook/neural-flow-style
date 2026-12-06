"""Measure the actual trained ENST inference path separately from export.

This times CPU-source padding, upload, network prediction, transport/modulation
on the network device and CPU control/density returns. It does not time simulation, training,
source-file loading, compression or rendering, and makes no quality/speedup
claim. Compare actual output quality before relating these times to a baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from neural_flow_style.diagnostics.examples import admit_owner
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.enst_export import inference_cache, load_model, native_prediction
from neural_flow_style.optimization.enst_inference import admit_inference_cache
from neural_flow_style.optimization.enst_training import (
    GIB, configure_torch, cpu_tree, device_identity, source_identity, storage_admit,
)
from neural_flow_style.paths import PACKAGE_ROOT, ROOT


def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


@torch.no_grad()
def inference_once(network, source, divisor=1.):
    """Exactly the public exporter's inference work, with no serialization."""
    _, density = native_prediction(network, source, divisor)
    return density


def output_digest(field):
    return hashlib.sha256(field.contiguous().numpy().tobytes()).hexdigest()


def timed_inference(network, source, device, divisor=1.):
    synchronize(device)
    started = time.perf_counter()
    field = inference_once(network, source, divisor)
    synchronize(device)
    return field, time.perf_counter() - started


def sources(model_profile='default'):
    if model_profile != 'default':
        raise ValueError(f'Unknown timing model profile: {model_profile}')
    return source_identity() | {name: digest(PACKAGE_ROOT / Path(name.replace('.', '/')).with_suffix('.py'))
        for name in ('diagnostics.enst_runtime', 'optimization.enst_export', 'optimization.enst_inference', 'diagnostics.examples')}


def load_timed_model(directory, device, model_profile='default', *, allow_partial=False):
    if model_profile != 'default':
        raise ValueError(f'Unknown timing model profile: {model_profile}')
    return load_model(directory, device, allow_partial=allow_partial)


def execute(args, report):
    began = time.perf_counter()
    configure_torch(257)
    before = sources(args.model_profile)
    network, model = load_timed_model(args.training, args.device, args.model_profile, allow_partial=args.allow_partial)
    cache = inference_cache(args.cache, model, normalization=args.normalization, unseen_scene=args.unseen_scene)
    relationship = admit_inference_cache(cache.identity, model['identity']['cache'], unseen_scene=args.unseen_scene)
    frames = tuple(range(args.start, args.start + args.frames))
    if set(frames) - set(cache.frames):
        raise ValueError('Requested timed inference frames are outside the source cache')
    synchronize(args.device)
    execution = device_identity(args.device)
    execution.update(cpu_model=next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                                    if line.startswith('model name')), None),
                     logical_cpu_count=os.cpu_count(), torch_cpu_threads=torch.get_num_threads(),
                     platform=platform.platform(), python=platform.python_version(), numpy=str(np.__version__))
    report.update(model=model, source=before, cache=cache.identity, execution=execution,
                  model_and_cache_setup_seconds=time.perf_counter() - began,
                  source_relationship=relationship, frames=list(frames),
                  diagnostic_partial_model=not model.get('training_complete', True),
                  configuration=dict(model_profile=args.model_profile, warmups=args.warmups, repetitions=args.repetitions,
                    tile=None, timing='CPU padding + upload + network + native device transport/modulation + CPU control/density returns',
                    excluded='Source loading, model setup, checksum computation, compression, export, training and final rendering'))
    if hasattr(network, 'working_grid'):
        report['configuration'].update(working_grid=network.working_grid,
            timing='CPU resampling of native source, network gain prediction, CPU gain resampling and native modulation')
    original = cpu_tree(network.state_dict())
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = [value.clone() for value in torch.cuda.get_rng_state_all()] if torch.device(args.device).type == 'cuda' else []
    results = []
    for frame in frames:
        started = time.perf_counter()
        source = torch.from_numpy(cache.load(frame))[None]
        load_seconds = time.perf_counter() - started
        reference, first_seconds = timed_inference(network, source, args.device, cache.normalization)
        expected = output_digest(reference)
        if not bool(torch.isfinite(reference).all()) or bool((reference < 0).any()):
            raise ValueError('Timed inference produced an invalid density')
        for _ in range(args.warmups):
            warmed = inference_once(network, source, cache.normalization)
            if output_digest(warmed) != expected:
                raise ValueError('Warmup changed the actual inferred field')
        synchronize(args.device)
        if torch.device(args.device).type == 'cuda':
            torch.cuda.reset_peak_memory_stats(args.device)
        times = []
        for _ in range(args.repetitions):
            field, elapsed = timed_inference(network, source, args.device, cache.normalization)
            if output_digest(field) != expected:
                raise ValueError('Repeated timing changed the actual inferred field')
            times.append(elapsed)
        row = dict(frame=frame, source_loading_seconds=load_seconds,
            first_call_seconds=first_seconds, first_call_scope='First call for this frame; only the first frame has a cold process',
            warmups=args.warmups, repetitions=args.repetitions, seconds=times,
            median_seconds=float(np.median(times)), mean_seconds=float(np.mean(times)),
            sample_std_seconds=float(np.std(times, ddof=1)), output_array_sha256=expected,
            output_shape=list(reference.shape), output_dtype=str(reference.dtype),
            peak_cuda_bytes=torch.cuda.max_memory_allocated(args.device) if torch.device(args.device).type == 'cuda' else None)
        results.append(row)
        (args.output / 'progress.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(frame=frame, median_seconds=row['median_seconds'])), flush=True)
        storage_admit(args.output, cap=32 * 1024**2)
    assert all(torch.equal(value, network.state_dict()[name].cpu()) for name, value in original.items())
    assert all(parameter.grad is None for parameter in network.parameters())
    assert torch.equal(cpu_rng, torch.get_rng_state())
    if cuda_rng:
        assert all(torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all()))
    cache.verify()
    if sources(args.model_profile) != before or any(digest(args.training / name) != value for name, value in model['training_files'].items()):
        raise ValueError('Timed inference source or trained-model files changed')
    report.update(complete=True, passed=True, results=results, weights_gradNone_RNG_unchanged=True,
                  every_repetition_field_bit_exact=True,
                  sum_frame_median_seconds=sum(row['median_seconds'] for row in results),
                  scope='Measured complete trained-model inference without export. Not GPU-only latency, a baseline comparison, quality acceptance or a speedup/break-even claim.')


def main():
    command = argparse.ArgumentParser(description=__doc__)
    for name in ('training', 'cache', 'output'):
        command.add_argument('--' + name, type=Path, required=True)
    command.add_argument('--model-profile', choices=('default',), default='default',
                         help='Model loading profile for timed inference')
    command.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    command.add_argument('--start', type=int, default=64)
    command.add_argument('--frames', type=int, default=8)
    command.add_argument('--warmups', type=int, default=2)
    command.add_argument('--repetitions', type=int, default=5)
    command.add_argument('--allow-partial', action='store_true',
                         help='Time a selected checkpoint on its original training schedule with the default profile')
    command.add_argument('--unseen-scene', action='store_true')
    command.add_argument('--budget-seconds', type=int, default=1800)
    command.add_argument('--normalization', type=float, help='Same input density divisor as enst infer')
    command.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = command.parse_args()
    if args.allow_partial and args.model_profile != 'default':
        command.error('--allow-partial requires the default timing model profile')
    if (args.start < 0 or args.frames < 1 or args.start + args.frames > 120 or args.warmups < 1
            or args.repetitions < 3 or args.budget_seconds < 1
            or not args.output.resolve().is_relative_to(ROOT / 'outputs')):
        command.error('Valid frame range, warmups>=1, repetitions>=3, budget and fresh ignored outputs required')
    if not args.worker:
        from neural_flow_style.runtime.linux import run_job

        args.output.mkdir(parents=True, exist_ok=False)
        worker = [sys.executable, '-m', 'neural_flow_style.diagnostics.enst_runtime', *sys.argv[1:], '--worker']
        (args.output / 'command.json').write_text(json.dumps(worker, indent=2) + '\n')
        owner = run_job(worker, args.output / 'run.log', args.budget_seconds, None, 8 * GIB, ROOT, cpu_cores=8)
        (args.output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    torch.set_num_threads(8)
    report = dict(complete=False, passed=False)
    began = time.perf_counter()
    try:
        execute(args, report)
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter() - began
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps({key: report[key] for key in ('complete', 'passed', 'elapsed_seconds', 'error') if key in report}), flush=True)


if __name__ == '__main__':
    main()
