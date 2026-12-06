"""ENST full/tiled control inference with aligned halos and bounded export.

Padding to a multiple of four defines one shared inference lattice. Odd-sized
direct network calls have different interpolation ratios; they are not an exact
reference for cropped tile calls. This padding choice is explicit in reports.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.checkpoint import load_checkpoint
from neural_flow_style.optimization.enst import _field, linear_transport, modulate_density
from neural_flow_style.optimization.enst_network import ENSTNetwork
from neural_flow_style.optimization.enst_training import GIB, configure_torch, device_identity, source_identity, storage_admit


def padded_density(density):
    _field(density, 1)
    if bool((density < 0).any()) or bool((density > 1).any()):
        raise ValueError('Normalized density in [0,1] required for inference')
    padding = [(4 - size % 4) % 4 for size in reversed(density.shape[2:])]
    return F.pad(density, tuple(value for amount in padding for value in (0, amount)))


@torch.no_grad()
def infer_control(network: ENSTNetwork, density, *, tile=None, halo=50):
    """Predict CPU controls; halos cover the network's 30-cell dependency radius."""
    if not isinstance(network, ENSTNetwork):
        raise TypeError('The declared ENST encoder-decoder is required for its tiling contract')
    device = next(network.parameters()).device
    if density.dtype != next(network.parameters()).dtype:
        raise ValueError('Network and density dtype must match')
    original = density.shape[2:]
    source = padded_density(density.cpu())
    if tile is None:
        result = network(source.to(device)).cpu()
    else:
        if type(tile) is not int or tile % 4 or type(halo) is not int or halo < 32:
            raise ValueError('Multiple-of-four tile and halo >=32 required for exact control stitching')
        aligned_halo = ((halo + 3) // 4) * 4
        core = tile - 2 * aligned_halo
        if core < 4:
            raise ValueError('Tile must contain a positive aligned core after both halos')
        result = source.new_empty((1, 1 if network.mode == 'density' else 3, *source.shape[2:]))
        for start in itertools.product(*(range(0, size, core) for size in source.shape[2:])):
            stop = tuple(min(left + core, size) for left, size in zip(start, source.shape[2:]))
            lower = tuple(max(0, left - aligned_halo) for left in start)
            upper = tuple(min(size, right + aligned_halo) for size, right in zip(source.shape[2:], stop))
            window = tuple(slice(left, right) for left, right in zip(lower, upper))
            control = network(source[(slice(None), slice(None), *window)].to(device)).cpu()
            keep = tuple(slice(left - bound, right - bound) for left, right, bound in zip(start, stop, lower))
            destination = tuple(slice(left, right) for left, right in zip(start, stop))
            result[(slice(None), slice(None), *destination)] = control[(slice(None), slice(None), *keep)]
    crop = tuple(slice(0, size) for size in original)
    return result[(slice(None), slice(None), *crop)].contiguous()


def apply_control(network, density, control):
    # Stitch controls first: transport within each tile would introduce source
    # boundary artifacts, even if the predicted controls themselves agree.
    if network.mode == 'density':
        return modulate_density(density, control, minimum=network.minimum, maximum=network.maximum)
    return linear_transport(density, control)


@torch.no_grad()
def infer_density(network: ENSTNetwork, density, *, tile=None, halo=50):
    """Return CPU controls/density; keep full CUDA prediction and transport together.

    Tiled prediction retains CPU control stitching and global native transport
    for volumes that do not fit the device. Full prediction transports on the
    network device, cropping padding before the native boundary lookup.
    """
    if not isinstance(network, ENSTNetwork):
        raise TypeError('The declared ENST encoder-decoder is required for its inference contract')
    parameter = next(network.parameters())
    if density.dtype != parameter.dtype:
        raise ValueError('Network and density dtype must match')
    native = density.cpu()
    if tile is not None or parameter.device.type != 'cuda':
        control = infer_control(network, native, tile=tile, halo=halo)
        return control, apply_control(network, native, control)
    crop = (slice(None), slice(None), *(slice(0, size) for size in native.shape[2:]))
    source = padded_density(native).to(parameter.device)
    control = network(source)[crop].contiguous()
    result = apply_control(network, source[crop].contiguous(), control)
    return control.cpu(), result.cpu()


def admit_inference_cache(input_identity, training_identity, *, unseen_scene=False):
    same = input_identity == training_identity
    if not same and not unseen_scene:
        raise ValueError('Inference cache differs from the training source; explicitly select --unseen-scene')
    if same and unseen_scene:
        raise ValueError('An unseen-scene export requires an independently admitted cache')
    return 'training_scene' if same else 'unseen_scene'


def load_model(training: Path, device, *, allow_partial=False):
    training = Path(training)
    identity = json.loads((training / 'identity.json').read_text())
    if identity['base']['source'] != source_identity():
        raise ValueError('Trained-model numerical source changed; preserve it and qualify a new model')
    manifest = json.loads((training / 'checkpoint.json').read_text())
    receipt = training / manifest['current']
    state = load_checkpoint(receipt.with_suffix('.pt'), np.random.RandomState(0), identity)
    if state['next_step'] < identity['configuration']['steps'] and not allow_partial:
        raise ValueError('Training is incomplete; --allow-partial only admits a diagnostic export')
    config = identity['network']
    network = ENSTNetwork(mode=config['mode'], widths=tuple(config['widths']), minimum=config['minimum'],
                          maximum=config['maximum'], maximum_cells=config['maximum_cells'],
                          density_head=config.get('density_head', 'clamp'),
                          displacement_head=config.get('displacement_head_type', 'hard')).to(device)
    if network.configuration() != config:
        raise ValueError('Trained-model architecture/configuration mismatch')
    network.load_state_dict(state['fields']['network'])
    network.eval()
    inputs = {path.name: digest(path) for path in
              (training / 'identity.json', training / 'checkpoint.json', receipt, receipt.with_suffix('.pt'))}
    return network, {'identity': identity, 'checkpoint_receipt_sha256': digest(receipt),
                     'checkpoint_sha256': json.loads(receipt.read_text())['sha256'], 'training_steps': state['next_step'],
                     'training_complete': state['next_step'] == identity['configuration']['steps'], 'training_files': inputs}


def export(args):
    configure_torch(257)
    network, model = load_model(args.training, args.device, allow_partial=args.allow_partial)
    cache = DensityFrames(args.cache)
    relationship = admit_inference_cache(cache.identity, model['identity']['cache'], unseen_scene=args.unseen_scene)
    selected = cache.frames if args.start is None else tuple(range(args.start, args.start + args.frames))
    if not selected or set(selected) - set(cache.frames):
        raise ValueError('Requested inference frames are outside the complete source')
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'schema_version': 1, 'complete': False, 'passed': False, 'model': model,
              'source': {**source_identity(), 'optimization.enst_inference': digest(Path(__file__))},
              'execution': device_identity(args.device), 'cache': cache.identity, 'grid_xyz': list(reversed(cache.shape_zyx)),
              'frame_start': selected[0], 'frame_count': len(selected), 'saved': [], 'tile': args.tile, 'halo': args.halo,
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
            # Compressed data can be incompressible: admit the raw field plus
            # metadata before each write, never rely on historical ratios.
            additional = int(np.prod(cache.shape_zyx)) * 4 + 1024 * 1024
            storage_admit(args.output, additional=additional, cap=args.artifact_gib * GIB)
            density = torch.from_numpy(cache.load(frame))[None]
            before = time.perf_counter()
            control, inferred = infer_density(network, density, tile=args.tile, halo=args.halo)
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
                     'density_sum_source': float(density.double().sum()), 'density_sum_result': float(result.astype(np.float64).sum()),
                     'control_minimum': float(control.min()), 'control_maximum': float(control.max())}
            report['saved'].append(entry)
            print(json.dumps({'frame': frame, 'seconds': entry['inference_and_export_seconds']}), flush=True)
        cache.verify()
        if any(digest(args.training / name) != value for name, value in model['training_files'].items()):
            raise ValueError('ENST trained-model inputs changed during inference')
        if {**source_identity(), 'optimization.enst_inference': digest(Path(__file__))} != report['source']:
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
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.frames < 1 or args.artifact_gib < 1 or args.start is None and args.frames != 120:
        parser.error('Positive frame/artifact counts required; use --start for a partial source range')
    if args.worker:
        report = export(args)
        print(json.dumps({'passed': report['passed'], 'frames': len(report['saved'])}))
        return
    from neural_flow_style.diagnostics.examples import admit_owner
    from neural_flow_style.runtime.linux import run_job
    owner = args.output.parent / (args.output.name + '-owner')
    owner.mkdir(parents=True, exist_ok=False)
    command = ['/usr/bin/env', 'OMP_NUM_THREADS=8', sys.executable, '-m', 'neural_flow_style.optimization.enst_inference', *sys.argv[1:], '--worker']
    report = run_job(command, owner / 'run.log', timeout=4 * 3600, cap=None, reserve=8 * GIB, cwd=Path.cwd(), cpu_cores=8)
    (owner / 'owner.json').write_text(json.dumps(report, indent=2) + '\n')
    admit_owner(report, True)


if __name__ == '__main__':
    main()
