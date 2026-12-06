"""Streamed, single-style ENST training with bounded outputs and atomic recovery.

The first qualified runs use the shared Mantaflow smoke source, rather than the
authors' Houdini billowy scene. Full training and visual quality require their
own execution evidence; the training loop is not a reproduction certificate.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from neural_flow_style.data.enst import DensityFrames, augment_density, augmentation, sample_patch, split_frames
from neural_flow_style.features.enst import DEFAULT_LAYERS, ENSTStyleLoss, ENSTVGG19, convolution_keys
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.checkpoint import load_checkpoint, save_checkpoint
from neural_flow_style.optimization.enst_network import ENSTNetwork
from neural_flow_style.optimization.enst import linear_transport
from neural_flow_style.paths import PACKAGE_ROOT
from neural_flow_style.rendering.enst import ENSTRenderer, orbit_camera, patch_camera

MIB, GIB = 1024**2, 1024**3
SOURCE_MODULES = ('data.enst', 'features.enst', 'features.export', 'features.preprocessing',
                  'optimization.enst', 'optimization.enst_network', 'optimization.enst_training',
                  'optimization.checkpoint', 'rendering.enst', 'transport.primitives', 'paths',
                  'runtime.linux', 'validation.enst')


def source_identity():
    return {name: digest(PACKAGE_ROOT / Path(name.replace('.', '/')).with_suffix('.py')) for name in SOURCE_MODULES}


def device_identity(device):
    selected = torch.device(device)
    result = {'device': str(selected), 'torch': str(torch.__version__), 'cuda_runtime': torch.version.cuda,
              'tf32': False, 'cudnn_benchmark': False, 'cudnn_deterministic': True,
              'grid_sample_cuda_backward': 'May use nondeterministic scatter; no bitwise CUDA recovery claim'}
    if selected.type == 'cuda':
        properties = torch.cuda.get_device_properties(selected)
        result.update(name=properties.name, total_memory=properties.total_memory, uuid=str(properties.uuid))
    elif selected.type != 'cpu':
        raise ValueError('Select CPU or CUDA')
    return result


def configure_torch(seed):
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def storage_admit(directory, *, additional=0, cap=512 * MIB, reserve=2 * GIB):
    if additional < 0 or cap <= 0 or reserve < 2 * GIB:
        raise ValueError('Positive artifact allowance and at least 2 GiB disk reserve required')
    directory = Path(directory)
    used = sum(path.stat().st_size for path in directory.rglob('*') if path.is_file())
    free = shutil.disk_usage(directory).free
    if used + additional > cap or free - additional < reserve:
        raise RuntimeError('ENST storage admission failed: artifact allowance or physical disk reserve')
    return {'artifact_bytes': used, 'available_bytes': free, 'artifact_cap_bytes': cap, 'reserve_bytes': reserve}


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)
    return value


def save_training_state(output, network, optimizer, scheduler, rng, step, history, identity, *, cap=512 * MIB):
    """Publish using the existing checkpoint protocol; retain two payloads."""
    manifest_path = output / 'checkpoint.json'
    obsolete = None
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        obsolete = old.get('previous')
    fields = {'network': cpu_tree(network.state_dict()), 'optimizer': cpu_tree(optimizer.state_dict()),
              'scheduler': scheduler.state_dict(), 'torch_rng': torch.get_rng_state(),
              'cuda_rng': torch.cuda.get_rng_state_all() if next(network.parameters()).is_cuda else []}
    tensor_bytes = sum(value.numel() * value.element_size() for value in fields['network'].values())
    storage_admit(output, additional=max(8 * MIB, tensor_bytes * 5), cap=cap)
    target = save_checkpoint(output, fields, rng, 0, step, history[-64:], identity)
    if obsolete is not None:
        if Path(obsolete).name != obsolete or not obsolete.startswith('checkpoint-') or not obsolete.endswith('.json'):
            raise ValueError('Unsafe obsolete checkpoint receipt')
        receipt_path = output / obsolete
        receipt = json.loads(receipt_path.read_text())
        payload = receipt_path.with_suffix('.pt')
        if receipt['identity'] != identity or digest(payload) != receipt['sha256']:
            raise ValueError('Refuse pruning a changed checkpoint generation')
        with (output / 'retention.jsonl').open('a') as stream:
            stream.write(json.dumps({'receipt': obsolete, 'sha256': receipt['sha256'], 'bytes': payload.stat().st_size,
                                     'reason': 'Published latest and previous states retained; older successful training state'}) + '\n')
        payload.unlink()
    storage_admit(output, cap=cap)
    return target


def restore_training_state(path, network, optimizer, scheduler, rng, identity):
    state = load_checkpoint(path, rng, identity)
    fields = state['fields']
    network.load_state_dict(fields['network'])
    optimizer.load_state_dict(fields['optimizer'])
    scheduler.load_state_dict(fields['scheduler'])
    torch.set_rng_state(fields['torch_rng'])
    if fields['cuda_rng']:
        if not next(network.parameters()).is_cuda:
            raise ValueError('CUDA training checkpoint requires its original device')
        torch.cuda.set_rng_state_all(fields['cuda_rng'])
    return state['next_step'], state['history']


def read_style(path, size, device, grayscale):
    with Image.open(path) as source:
        image = source.convert('L').convert('RGB') if grayscale else source.convert('RGB')
        width, height = image.size
        resized = (max(32, round(width * size / max(width, height))), max(32, round(height * size / max(width, height))))
        image = image.resize(resized, Image.Resampling.BILINEAR)
        values = np.array(image, dtype=np.float32) / 255
    return torch.from_numpy(values).permute(2, 0, 1)[None].to(device)


def base_identity(model, style, device):
    return {'source': source_identity(), 'model_manifest_sha256': digest(model / 'model.json'),
            'model_weights_sha256': digest(model / 'features.pt'), 'style_sha256': digest(style),
            'execution': device_identity(device)}


def octave_arguments(parser):
    parser.add_argument('--octave-style-scale', choices=('fixed', 'relative'), default='fixed')
    parser.add_argument('--octave-opacity', choices=('cell', 'world'), default='cell')
    parser.add_argument('--octave-displacement-scale', choices=('fixed', 'relative'), default='fixed',
                        help='Fixed input-cell bound or preserve full-patch displacement units at coarser octaves')


def network_arguments(parser):
    parser.add_argument('--widths', type=int, nargs=2, default=(16, 32), metavar=('ENCODER', 'BOTTLENECK'),
                        help='Experimental encoder and bottleneck widths; author channel counts are unspecified')


def network_widths(args):
    widths = tuple(args.widths)
    if len(widths) != 2 or any(type(value) is not int or value < 1 for value in widths):
        raise ValueError('Two positive integer ENST channel widths required')
    return widths


def training_octaves(args):
    """Declare octave units; the historical fixed/cell/fixed defaults remain selectable."""
    policies = (args.octave_style_scale, args.octave_opacity, args.octave_displacement_scale)
    if policies[0] not in ('fixed', 'relative') or policies[1] not in ('cell', 'world') or policies[2] not in ('fixed', 'relative'):
        raise ValueError('Known training octave policies required')
    sizes = (args.patch,) if args.octaves == 1 else (args.patch // 2, args.patch)
    return [{'size': size,
             'style_size': args.style_size if policies[0] == 'fixed' else max(32, round(args.style_size * size / args.patch)),
             'absorption': .1 if policies[1] == 'cell' else .1 * args.patch / size,
             'displacement_scale': 1. if policies[2] == 'fixed' else size / args.patch}
            for size in sizes]


def octave_objectives(args, model):
    stages, objectives = training_octaves(args), {}
    for stage in stages:
        size = stage['style_size']
        if size not in objectives:
            objectives[size] = ENSTStyleLoss(model, read_style(args.style, size, args.device, args.style_grayscale), args.layers).to(args.device)
    return stages, {stage['size']: objectives[stage['style_size']] for stage in stages}


def stylize_octave(network, density, displacement_scale=1.):
    if not math.isfinite(displacement_scale) or not 0 < displacement_scale <= 1:
        raise ValueError('Finite octave displacement scale in (0,1] required')
    if network.mode != 'displacement' or displacement_scale == 1:
        return network.stylize(density)
    return linear_transport(density, network(density) * displacement_scale)


def training_density(density, transform, view_training):
    if view_training not in ('sampled', 'fixed', 'patch'):
        raise ValueError('Known training augmentation placement required')
    placement = transform if view_training == 'patch' else dict(transform, x_degrees=0., y_degrees=0.)
    return augment_density(density, placement)


def training_camera(transform, view_training):
    if view_training not in ('sampled', 'fixed', 'patch'):
        raise ValueError('Known training augmentation placement required')
    return (orbit_camera(patch_camera(), (1.,) * 3, transform['x_degrees'], transform['y_degrees'])
            if view_training == 'sampled' else patch_camera())


def phase_consistency(network, density, step, *, margin=36):
    """Control equivariance inside a dependency-safe crop; an explicit loss adaptation.

    The declared network has a 30-cell dependency radius. Margin36 protects
    both predictions from boundary/wrap effects for shifts1..3. Deterministic
    axis/shift cycling consumes no sampling RNG or additional checkpoint state.
    """
    if (type(step) is not int or step < 0 or type(margin) is not int or margin < 0
            or min(density.shape[2:]) <= 2 * margin):
        raise ValueError('Nonnegative phase step and a nonempty protected interior required')
    axis, shift = 2 + step % 3, 1 + (step // 3) % 3
    control = network(density)
    translated = torch.roll(network(torch.roll(density, shift, axis)), -shift, axis)
    core = (slice(None), slice(None), *(slice(margin, -margin or None) for _ in range(3)))
    return ((control[core] - translated[core]) / network.maximum_cells).square().mean()


def training_configuration(args):
    widths = network_widths(args)
    if (args.steps < 4 or args.patch < 32 or args.patch % 4 or args.style_size < 32 or args.octaves not in (1, 2)
            or args.checkpoint_every < 1 or not math.isfinite(args.y_rotation) or not 0 <= args.y_rotation <= 90
            or args.artifact_mib < 32 or not math.isfinite(args.normalization) or args.normalization <= 0
            or not math.isfinite(args.maximum_scale) or args.maximum_scale <= 1
            or not math.isfinite(args.maximum_cells) or args.maximum_cells <= 0
            or not args.layers or len(set(args.layers)) != len(args.layers)
            or set(args.layers) - {name for name, _, _ in convolution_keys()}
            or args.stop_after is not None and not 0 < args.stop_after <= args.steps
            or not math.isfinite(args.phase_consistency) or args.phase_consistency < 0
            or args.phase_consistency > 0 and (args.patch < 96 or args.mode != 'displacement')):
        raise ValueError('Valid steps, multiple-of-four patch, style size, octaves, cadence and rotation range required')
    return {'steps': args.steps, 'patch': args.patch, 'style_size': args.style_size, 'style_grayscale': args.style_grayscale,
            'network_widths': list(widths),
            'mode': args.mode, 'seed': args.seed, 'octaves': args.octaves, 'y_rotation_degrees': args.y_rotation,
            'density_head': args.density_head, 'maximum_density_scale': args.maximum_scale,
            'displacement_head': args.displacement_head,
            'maximum_displacement_cells': args.maximum_cells,
            'view_training': args.view_training,
            'augmentation_placement': ('Mirrors and rotations before network; fixed camera' if args.view_training == 'patch'
                                       else 'Mirrors before network; camera sampled after prediction or fixed'),
            'x_rotation_degrees': [-180, 180], 'mirrors_xyz': True, 'heldout_stride': 6,
            'layers': list(args.layers), 'initial_learning_rate': 5e-6, 'maximum_learning_rate': 1e-4,
            'scheduler': 'OneCycleLR, pct_start=.3, div_factor=20, final_div_factor=1e4', 'gradient_clip_norm': 1.,
            'loss': 'Equal average of channel-Gram MSE over selected VGG19 layers and octaves',
            'octave_convention': 'Same augmented patch at full and half resolution; one Adam update from average losses',
            'octave_objectives': training_octaves(args),
            'octave_scope': 'Explicit numerical adaptations; no author-equivalence claim',
            'phase_consistency_weight': args.phase_consistency,
            'phase_consistency_scope': 'Optional non-paper loss: normalized XYZ-control equivariance, shifts1..3, margin36, deterministic nine-step cycle',
            'renderer': 'Front perspective frustum, adaptive native pixels, 2x feature image, soft CDF 256 bins',
            'checkpoint_every': args.checkpoint_every, 'artifact_cap_bytes': args.artifact_mib * MIB,
            'density_normalization': args.normalization, 'paper_choices': 'Widths/padding/head, loss layers/scales and soft CDF unspecified by authors'}


def evaluate_patch(network, renderer, objective, density, path):
    """Keep a fixed source/result comparison, without modifying training RNG."""
    with torch.no_grad():
        source = renderer(density)
        styled, control = network.stylize(density, return_control=True)
        result = renderer(styled)
        active = control[(density > .01).expand_as(control)]
        metrics = {'source_loss': float(objective(source.expand(-1, 3, -1, -1))),
                   'result_loss': float(objective(result.expand(-1, 3, -1, -1))),
                   'density_sum_ratio': float(styled.sum() / density.sum().clamp_min(1e-12)),
                   'source_density_sum': float(density.sum()), 'result_density_sum': float(styled.sum()),
                   'active_control_minimum': float(active.min()), 'active_control_maximum': float(active.max()),
                   'active_control_std': float(active.std(unbiased=False))}
        comparison = torch.cat((source[0, 0], result[0, 0]), -1).clamp(0, 1).cpu().numpy()
        Image.fromarray(np.rint(comparison * 255).astype(np.uint8)).save(path)
    return metrics


def train(args):
    configuration = training_configuration(args)
    device = torch.device(args.device)
    configure_torch(args.seed)
    base = base_identity(args.model, args.style, device)
    certificate = json.loads(args.certificate.read_text())
    from neural_flow_style.diagnostics.examples import admit_owner
    admit_owner(json.loads((args.certificate.parent / 'owner.json').read_text()), True)
    network = ENSTNetwork(mode=args.mode, widths=network_widths(args), maximum=args.maximum_scale, density_head=args.density_head,
                          maximum_cells=args.maximum_cells, displacement_head=args.displacement_head).to(device)
    if (certificate.get('passed') is not True or certificate.get('identity') != base
            or certificate.get('maximum_patch', 0) < args.patch or certificate.get('mode') != args.mode
            or certificate.get('network_configuration') != network.configuration()
            or certificate.get('style_grayscale') != args.style_grayscale or certificate.get('style_size') != args.style_size
            or certificate.get('y_rotation') != args.y_rotation or certificate.get('layers') != list(args.layers)
            or certificate.get('view_training') != args.view_training
            or certificate.get('phase_consistency_weight') != args.phase_consistency
            or certificate.get('octave_objectives') != configuration['octave_objectives']):
        raise ValueError('Fresh ENST native certificate for these sources/model/style/device and patch size required')
    cache = DensityFrames(args.cache, normalization=args.normalization)
    train_frames, heldout_frames = split_frames(cache.frames)
    model = ENSTVGG19(args.model).to(device)
    stages, objectives = octave_objectives(args, model)
    objective = objectives[args.patch]
    optimizer = torch.optim.Adam(network.parameters(), lr=5e-6)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-4, total_steps=args.steps,
                                                   div_factor=20, final_div_factor=1e4, pct_start=.3)
    rng = np.random.RandomState(args.seed)
    identity = {'base': base, 'configuration': configuration, 'cache': cache.identity,
                'train_frames': list(train_frames), 'heldout_frames': list(heldout_frames),
                'network': network.configuration(), 'certificate_sha256': digest(args.certificate)}
    output = args.output.resolve()
    start, history = 0, []
    if args.resume:
        if not output.is_dir():
            raise ValueError('Resume requires the original run directory')
        start, history = restore_training_state(output / 'checkpoint.json', network, optimizer, scheduler, rng, identity)
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'identity.json').write_text(json.dumps(identity, indent=2) + '\n')
    sizes = tuple(stage['size'] for stage in stages)
    renderers = {stage['size']: ENSTRenderer((stage['size'],) * 3, (1.,) * 3, patch_camera(),
                                            absorption=stage['absorption'], device=device) for stage in stages}
    cap = args.artifact_mib * MIB
    storage_admit(output, cap=cap)
    run_id = time.time_ns()
    fixed, fixed_selection = sample_patch(cache, heldout_frames, args.patch, np.random.RandomState(args.seed + 1))
    fixed = fixed.to(device)
    novel_renderer = ENSTRenderer((args.patch,) * 3, (1.,) * 3,
                                 orbit_camera(patch_camera(), (1.,) * 3, 37., 15.), device=device)
    report = {'schema_version': 1, 'complete': False, 'training_complete': False, 'identity': identity,
              'start_step': start, 'next_step': start, 'cache_loads': 0, 'renderer': [item.specification for item in renderers.values()],
              'fixed_heldout_patch': fixed_selection, 'history': f'history-{run_id}.jsonl',
              'scope': 'Actual streamed 3D training, not a final-render/quality/generalization certificate'}
    began = time.perf_counter()
    maximum_step = args.steps if args.stop_after is None else args.stop_after
    zero_gradients = 0
    try:
        if start >= maximum_step:
            raise ValueError('Requested training endpoint is already reached')
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        report['heldout_before'] = evaluate_patch(network, renderers[args.patch], objective, fixed, output / 'heldout-front-latest.png')
        for step in range(start, maximum_step):
            storage_admit(output, additional=64 * 1024, cap=cap)
            patch, selection = sample_patch(cache, train_frames, args.patch, rng)
            transform = augmentation(rng, y_degrees=args.y_rotation)
            density = training_density(patch.to(device), transform, args.view_training)
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for stage in stages:
                size = stage['size']
                source = density if size == args.patch else F.interpolate(density, size=(size,) * 3, mode='trilinear', align_corners=False)
                renderer = renderers[size] if args.view_training != 'sampled' else ENSTRenderer(
                    (size,) * 3, (1.,) * 3, training_camera(transform, args.view_training),
                    absorption=stage['absorption'], device=device)
                image = renderer(stylize_octave(network, source, stage['displacement_scale']))
                loss = objectives[size](image.expand(-1, 3, -1, -1))
                if not bool(torch.isfinite(loss)):
                    raise ValueError('Nonfinite ENST training loss')
                (loss / len(sizes)).backward()
                losses.append(float(loss.detach()))
            consistency = 0.
            if args.phase_consistency:
                penalty = phase_consistency(network, density, step)
                (args.phase_consistency * penalty).backward()
                consistency = float(penalty.detach())
            norm = torch.nn.utils.clip_grad_norm_(network.parameters(), 1., error_if_nonfinite=True)
            zero_gradients = zero_gradients + 1 if float(norm) == 0 else 0
            if zero_gradients >= 64:
                raise ValueError('ENST training has 64 consecutive zero-gradient patches; preserve this run for diagnosis')
            if any(parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()) for parameter in network.parameters()):
                raise ValueError('Missing or nonfinite ENST parameter gradient')
            rate = optimizer.param_groups[0]['lr']
            optimizer.step()
            scheduler.step()
            item = {'step': step + 1, 'loss': sum(losses) / len(losses), 'octave_losses': losses,
                    'phase_consistency_loss': consistency,
                    'total_loss': sum(losses) / len(losses) + args.phase_consistency * consistency,
                    'learning_rate': rate, 'gradient_norm_before_clip': float(norm),
                    'selection': selection, 'augmentation': transform, 'elapsed_seconds': time.perf_counter() - began}
            history.append(item)
            with (output / report['history']).open('a') as stream:
                stream.write(json.dumps(item) + '\n')
            report['next_step'] = step + 1
            if (step + 1) % args.checkpoint_every == 0 or step + 1 == maximum_step:
                save_training_state(output, network, optimizer, scheduler, rng, step + 1, history, identity, cap=cap)
                with torch.no_grad():
                    preview = renderers[args.patch](network.stylize(density))[0, 0].clamp(0, 1).cpu().numpy()
                    Image.fromarray(np.rint(preview * 255).astype(np.uint8)).save(output / 'latest-patch.png')
                if base_identity(args.model, args.style, device) != base:
                    raise ValueError('ENST loaded source/model/style/device identity changed')
                evaluation = {'step': step + 1, 'front': evaluate_patch(network, renderers[args.patch], objective, fixed,
                                                                      output / 'heldout-front-latest.png'),
                              'novel_view': evaluate_patch(network, novel_renderer, objective, fixed,
                                                         output / 'heldout-novel-latest.png')}
                with (output / 'evaluation.jsonl').open('a') as stream:
                    stream.write(json.dumps(evaluation) + '\n')
                report['heldout_after'] = evaluation
                print(json.dumps({'step': step + 1, 'loss': item['loss'], 'learning_rate': rate, 'heldout': evaluation}), flush=True)
        cache.verify()
        if base_identity(args.model, args.style, device) != base:
            raise ValueError('ENST run identity changed')
        report.update(complete=True, training_complete=maximum_step == args.steps,
                      checkpoint=str(output / 'checkpoint.json'), storage=storage_admit(output, cap=cap))
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        report.update(elapsed_seconds=time.perf_counter() - began, cache_loads=cache.loads,
                      peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None)
        (output / f'execution-{run_id}.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'model', 'style', 'output', 'certificate'):
        result.add_argument('--' + name, type=Path, required=True)
    result.add_argument('--device', default='cuda')
    result.add_argument('--mode', choices=('density', 'displacement'), default='displacement')
    result.add_argument('--density-head', choices=('atan', 'clamp'), default='atan')
    result.add_argument('--displacement-head', choices=('hard', 'smooth'), default='hard',
                        help='Historical hard norm cap or experimental differentiable radial bound')
    result.add_argument('--maximum-scale', type=float, default=2.)
    result.add_argument('--maximum-cells', type=float, default=16., help='Displacement norm bound in input voxel cells')
    result.add_argument('--layers', nargs='+', choices=tuple(name for name, _, _ in convolution_keys()), default=DEFAULT_LAYERS)
    result.add_argument('--steps', type=int, default=12000)
    result.add_argument('--patch', type=int, default=128)
    result.add_argument('--style-size', type=int, default=256)
    result.add_argument('--style-grayscale', action='store_true')
    result.add_argument('--octaves', type=int, default=2)
    octave_arguments(result)
    network_arguments(result)
    result.add_argument('--y-rotation', type=float, default=20., help='Paper fire/foam limit; use 90 for other styles')
    result.add_argument('--view-training', choices=('sampled', 'fixed', 'patch'), default='sampled',
                        help='Sample camera after prediction, fix camera, or rotate patches before prediction')
    result.add_argument('--phase-consistency', type=float, default=0.,
                        help='Optional non-paper normalized control-translation loss; requires displacement and patch>=96')
    result.add_argument('--normalization', type=float, default=1.)
    result.add_argument('--seed', type=int, default=257)
    result.add_argument('--checkpoint-every', type=int, default=50)
    result.add_argument('--artifact-mib', type=int, default=512)
    result.add_argument('--resume', action='store_true')
    result.add_argument('--stop-after', type=int, help='Diagnostic endpoint; preserves the total-step OneCycle schedule')
    result.add_argument('--timeout', type=float, default=24 * 3600)
    result.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    return result


def main():
    args = parser().parse_args()
    training_configuration(args)
    if args.worker:
        group = Path('/proc/self/cgroup').read_text().split('0::', 1)[1].strip()
        if not Path(group).name.startswith('lnst-') or (Path('/sys/fs/cgroup') / group.lstrip('/') / 'memory.swap.max').read_text().strip() != '0':
            raise RuntimeError('ENST numerical worker requires the Linux no-swap owner')
        report = train(args)
        print(json.dumps({'complete': report['complete'], 'training_complete': report['training_complete'],
                          'next_step': report['next_step'], 'elapsed_seconds': report['elapsed_seconds']}))
        return
    from neural_flow_style.diagnostics.examples import admit_owner
    from neural_flow_style.runtime.linux import run_job
    owner_directory = args.output.resolve().parent / (args.output.name + '-owners')
    owner_directory.mkdir(parents=True, exist_ok=True)
    identifier = str(time.time_ns())
    command = ['/usr/bin/env', 'OMP_NUM_THREADS=8', 'OPENBLAS_NUM_THREADS=8', sys.executable, '-m',
               'neural_flow_style.optimization.enst_training', *sys.argv[1:], '--worker']
    owner = run_job(command, owner_directory / (identifier + '.log'), timeout=args.timeout,
                    cap=None, reserve=8 * GIB, cwd=Path.cwd(), cpu_cores=8)
    (owner_directory / (identifier + '.json')).write_text(json.dumps(owner, indent=2) + '\n')
    admit_owner(owner, True)


if __name__ == '__main__':
    main()
