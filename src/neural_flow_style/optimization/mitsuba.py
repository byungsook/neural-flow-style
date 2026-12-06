"""Optional single-camera TNST full optimization or Torch-result fine-tuning."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import BUNDLED_REFERENCE
from neural_flow_style.paths import source_file

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from neural_flow_style.recipes.catalog import ROOT, audit_reference, resolve_example
from neural_flow_style.transport.profiles import GEOMETRY_PRECISION_PROFILE, PROFILES


def load_config(path):
    config = json.loads(Path(path).read_text())
    if type(config.get('schema_version')) is not int or config['schema_version'] != 1:
        raise ValueError('Unknown Mitsuba optimization configuration.')
    integers = [config['batch_spp'], config['primal_spp'], config['reverse_spp'], config['evaluation_spp'],
                config['feature_film']['width'], config['feature_film']['height'],
                config['full']['updates_per_scale'], config['finetune']['updates']]
    if any(type(value) is not int or value <= 0 for value in integers):
        raise ValueError('Film, SPP and update counts must be positive integers.')
    if min(config['feature_film'].values()) < 32:
        raise ValueError('The feature film must be at least 32 pixels on each axis.')
    if any(config[name] % config['batch_spp'] for name in ('primal_spp', 'reverse_spp', 'evaluation_spp')):
        raise ValueError('Every SPP budget must be divisible by batch_spp.')
    rates = [*config['full']['learning_rates'], config['finetune']['learning_rate'],
             config['maximum_increment_cells'], config['majorant_multiplier']]
    if any(isinstance(value, bool) or not math.isfinite(value) or value <= 0 for value in rates):
        raise ValueError('Learning rates and guards must be finite and positive.')
    if config['majorant_multiplier'] <= 1:
        raise ValueError('The fixed majorant multiplier must exceed one.')
    seeds = [config['seed'], *config['evaluation_seeds']]
    if len(config['evaluation_seeds']) < 2 or len(set(config['evaluation_seeds'])) != len(config['evaluation_seeds']):
        raise ValueError('At least two distinct held-out seeds are required.')
    if any(type(value) is not int or not 0 <= value < 2**32 for value in seeds):
        raise ValueError('Seeds must be uint32 integers.')
    return config


def feature_film(shape, native_shape, config):
    width, height = (config['feature_film'][axis] for axis in ('width', 'height'))
    units = math.gcd(width, height)
    unit_width, unit_height = width // units, height // units
    count = max(math.ceil(32 / unit_width), math.ceil(32 / unit_height),
                round(units * shape[2] / native_shape[2]))
    return [count * unit_width, count * unit_height]


def validate_scene_aspect(scene, config):
    width, height = (config['feature_film'][axis] for axis in ('width', 'height'))
    for preset in scene['presets'].values():
        if preset['width'] * height != preset['height'] * width:
            raise ValueError('Set feature_film to the same aspect ratio as every final-scene preset.')


def save_checkpoint(output, potential, identity, scale, next_step, history):
    import numpy as np

    temporary = output / 'checkpoint-next.npz'
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, potential=potential.detach().cpu().numpy(),
                            metadata=json.dumps({'identity': identity, 'scale': scale,
                                                 'next_step': next_step, 'history': history}))
    os.replace(temporary, output / 'checkpoint.npz')


def load_checkpoint(path, identity, shapes, channels, steps):
    import numpy as np
    import torch

    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive['metadata']))
        field = archive['potential'].copy()
    scale, next_step = metadata['scale'], metadata['next_step']
    if (metadata['identity'] != identity or type(scale) is not int or not 0 <= scale < len(shapes)
            or type(next_step) is not int or not 1 <= next_step <= steps
            or len(metadata['history']) != scale * steps + next_step
            or field.shape != (1, channels, *shapes[scale]) or field.dtype != np.float32
            or not np.isfinite(field).all()):
        raise ValueError('Checkpoint identity, shape or step boundary mismatch.')
    return torch.from_numpy(field), metadata


def initial_potential(args, parameters, native, model, profile):
    import numpy as np
    import torch
    from neural_flow_style.features.export import digest
    from neural_flow_style.workflows.stylize import clean_trial
    from neural_flow_style.optimization.operations import channels

    if args.mode == 'full':
        return torch.zeros((1, channels(parameters), *native.shape[-3:])), None
    if args.initial_trial is None:
        raise ValueError('Fine-tuning requires a completed Torch --initial-trial.')
    report = clean_trial(args.initial_trial)
    identity = report['identity']
    if (report['example']['name'] != args.name or identity['profile'] != profile.name
            or identity['parameters'] != parameters or identity['model_manifest'] != model.manifest_sha256
            or identity['cache_manifest'] != digest(args.cache / 'manifest.json')
            or identity.get('probe') or identity.get('no_temporal')):
        raise ValueError('Torch initialization must match the recipe, cache, model and profile.')
    entry, = [entry for entry in report['evaluation'] if entry['frame'] == parameters['target_frame']]
    path = (args.initial_trial.resolve() / 'run' / entry['path']).resolve()
    if not path.is_relative_to(args.initial_trial.resolve() / 'run') or digest(path) != entry['sha256']:
        raise ValueError('Torch result path/hash mismatch.')
    with np.load(path, allow_pickle=False) as archive:
        potential = archive['potential'].copy()
        density = archive['density'].copy()
    expected = (1, channels(parameters), *native.shape[-3:])
    if potential.shape != expected or potential.dtype != np.float32 or not np.isfinite(potential).all():
        raise ValueError('Finite native float32 Torch potential required.')
    working = torch.from_numpy(potential)
    with torch.no_grad():
        reconstructed = profile.deform(native.to(args.device), working.to(args.device), parameters).cpu().numpy()
    if density.shape != reconstructed.shape or not np.array_equal(density, reconstructed):
        raise ValueError('The Torch potential does not exactly reproduce its saved density in this environment.')
    return working, {'frame_sha256': digest(path), 'report_sha256': digest(args.initial_trial / 'run/report.json'),
                     'density_reconstructed_exactly': True}


def execute(args, output):
    import importlib.metadata
    import numpy as np
    from PIL import Image
    import torch

    from neural_flow_style.validation.transport import admit_checks
    from neural_flow_style.features.export import digest
    from neural_flow_style.rendering.scene import encode_srgb, validate_config
    from neural_flow_style.optimization.torch import source_identity, style_image, validate_parameters
    from neural_flow_style.optimization.operations import channels, field_velocity, octaves
    from neural_flow_style.features.inception import TNSTInception, TNSTObjective
    from neural_flow_style.rendering.mitsuba import Renderer, image_for_network
    from neural_flow_style.transport.profiles import TorchProfile, apply_updates
    from neural_flow_style.data.cache import read_cache
    from neural_flow_style.scenes.styles import load_style

    started = time.perf_counter()
    example = resolve_example(args.name)
    parameters = example['parameters']
    if getattr(args, 'style_image', None) is not None:
        parameters.update(style_target=str(args.style_image.resolve()), style_sha256=digest(args.style_image))
    validate_parameters(parameters)
    if parameters['num_frames'] != 1:
        raise ValueError('This optional adapter supports single-frame recipes.')
    if not audit_reference(args.reference)['passed']:
        raise ValueError('Pinned public reference audit failed.')
    config = load_config(args.config)
    scene = json.loads(args.scene.read_text())
    validate_config(scene, 'preview')
    validate_scene_aspect(scene, config)
    profile = TorchProfile(args.profile)
    torch.set_num_threads(8)
    torch.manual_seed(parameters['seed'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cache, frames = read_cache(args.cache, parameters['target_frame'], 1)
    native = torch.from_numpy(frames[0]['density'])[None]
    native_shape = tuple(native.shape[-3:])
    if native_shape != tuple(example['dataset']['resolution_zyx']):
        raise ValueError('Catalog Mitsuba runs require the native 200x300x200 input.')
    model = TNSTInception(args.model, pool1=parameters['pool1']).to(args.device).eval()
    admit_checks(json.loads(args.checks.read_text()), profile.name, model.manifest_sha256, args.device)
    initial, initialization = initial_potential(args, parameters, native, model, profile)
    shapes = octaves(native_shape, parameters) if args.mode == 'full' else [native_shape]
    steps = config['full']['updates_per_scale'] if args.mode == 'full' else config['finetune']['updates']
    rates = config['full']['learning_rates'] if args.mode == 'full' else [config['finetune']['learning_rate']]
    if len(rates) != len(shapes):
        raise ValueError('Configure one learning rate for each octave.')
    sources = {**source_identity(profile.name), **{name: digest(source_file(name))
                for name in ('run_tnst_mitsuba.py', 'tnst_mitsuba_renderer.py', 'render_tnst_teaser.py', 'tnst.py')}}
    identity = {'sources': sources, 'profile': profile.name, 'parameters': parameters,
                'cache_manifest': digest(args.cache / 'manifest.json'), 'model_manifest': model.manifest_sha256,
                'scene_sha256': digest(args.scene), 'config_sha256': digest(args.config),
                'mode': args.mode, 'device': args.device, 'variant': args.variant, 'initialization': initialization,
                'style': load_style(args.reference, parameters)[1] if parameters['w_style'] else None}
    (output / 'invocation.json').write_text(json.dumps(identity, indent=2) + '\n')
    mask = profile.prepare_masks([native], parameters['g_sigma'], args.device)[0]
    majorant = float(native.max()) * config['majorant_multiplier']
    native_film = feature_film(native_shape, native_shape, config)
    native_objective = TNSTObjective(model, parameters, style_image(
        args.reference, parameters, native_shape, args.device, profile.name, native_shape)).eval()
    evaluation_renderer = Renderer(scene, native_film, native, majorant, args.variant, output, integrator='volpath')

    def evaluate(potential):
        with torch.no_grad():
            density = profile.deform(native.to(args.device), potential.to(args.device), parameters)
            losses, images = [], []
            for seed in config['evaluation_seeds']:
                radiance = evaluation_renderer.mean(density, config['evaluation_spp'], seed, config['batch_spp'])
                losses.append(float(native_objective(image_for_network(
                    torch.from_numpy(radiance).to(args.device), scene))))
                images.append(radiance)
        return losses, np.mean(images, axis=0).astype(np.float32)

    before, original_image = evaluate(initial)
    del evaluation_renderer
    potential = None
    history, provenance = [], []
    resumed = load_checkpoint(args.resume, identity, shapes, channels(parameters), steps) if args.resume else None
    if resumed:
        potential, metadata = resumed
        history = metadata['history']
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    coarse = octaves(native_shape, parameters)[0]
    for scale, shape in enumerate(shapes):
        if resumed and scale < metadata['scale']:
            continue
        source = profile.resize_volume(native, shape, args.device).to(args.device)
        stage_mask = profile.resize_volume(mask, shape, args.device)
        if not resumed or scale != metadata['scale']:
            potential = (torch.zeros((1, channels(parameters), *shape)) if potential is None and args.mode == 'full'
                         else initial.clone() if potential is None else profile.resize_volume(potential, shape, args.device))
        start = initial if args.mode == 'finetune' else torch.zeros_like(potential)
        film = feature_film(shape, native_shape, config)
        objective = TNSTObjective(model, parameters, style_image(
            args.reference, parameters, shape, args.device, profile.name, native_shape)).eval()
        renderer = Renderer(scene, film, source, majorant, args.variant, output)
        provenance.append(renderer.provenance)
        first = metadata['next_step'] if resumed and scale == metadata['scale'] else 0
        for step in range(first, steps):
            if time.perf_counter() - started > args.budget_seconds:
                raise TimeoutError('Optimization budget exhausted; checkpoint retained.')
            tick = time.perf_counter()
            derivative, loss = renderer.derivative(profile, source, potential, parameters, objective, config,
                                                    scale * steps + step)
            proposal = profile.gradient_update(derivative, rates[scale], parameters['g_sigma'], parameters['lap_n'],
                                               stage_mask if parameters['mask'] else None)
            aligned = profile.average_updates([proposal.detach().cpu()], [], parameters['window_size'], args.device)
            candidate = apply_updates([potential.cpu()], aligned, [stage_mask], parameters['mask'])[0]
            with torch.no_grad():
                velocity = field_velocity((candidate - start).to(args.device), parameters['w_field'])
                factor = velocity.new_tensor([coarse[2] - 1, coarse[1] - 1, coarse[0] - 1]).view(1, 3, 1, 1, 1) / 2
                movement = float((velocity * factor).square().sum(1).sqrt().max())
            if not torch.isfinite(candidate).all() or movement >= config['maximum_increment_cells']:
                np.savez_compressed(output / 'rejected-proposal.npz', potential=potential.cpu().numpy(),
                                    candidate=candidate.cpu().numpy())
                raise ValueError('Nonfinite or excessive displacement proposal; failure state retained.')
            potential = candidate
            row = {'scale': scale, 'step': step + 1, 'shape_zyx': list(shape), 'feature_film': film,
                   'loss': loss, 'increment_from_start_reference_cells': movement,
                   'seconds': time.perf_counter() - tick}
            history.append(row)
            (output / 'progress.json').write_text(json.dumps(history, indent=2) + '\n')
            save_checkpoint(output, potential, identity, scale, step + 1, history)
            print(json.dumps(row), flush=True)
        del renderer, source, objective
        if args.device == 'cuda':
            torch.cuda.empty_cache()
    evaluation_renderer = Renderer(scene, native_film, native, majorant, args.variant, output, integrator='volpath')
    after, styled_image = evaluate(potential)
    difference = np.subtract(after, before)
    half_width = float(1.96 * difference.std(ddof=1) / math.sqrt(len(difference)))
    improved = float(difference.mean()) < 0
    with torch.no_grad():
        density = profile.deform(native.to(args.device), potential.to(args.device), parameters).cpu().numpy()
    frame = parameters['target_frame']
    path = output / f'frame-{frame:03d}.npz'
    np.savez_compressed(path, density=density, potential=potential.cpu().numpy(),
                        original_image=original_image, stylized_image=styled_image)
    np.save(output / 'linear.npy', styled_image)
    Image.fromarray(encode_srgb(styled_image, scene['exposure_ev'])).save(output / 'preview.png')
    if source_identity(profile.name) != {name: sources[name] for name in source_identity(profile.name)}:
        raise ValueError('Core source changed during execution.')
    for name in ('run_tnst_mitsuba.py', 'tnst_mitsuba_renderer.py', 'render_tnst_teaser.py', 'tnst.py'):
        if digest(source_file(name)) != sources[name]:
            raise ValueError('Optional source changed during execution.')
    if digest(args.scene) != identity['scene_sha256'] or digest(args.config) != identity['config_sha256']:
        raise ValueError('Scene or optimization settings changed during execution.')
    if parameters['w_style'] and load_style(args.reference, parameters)[1] != identity['style']:
        raise ValueError('Style target changed during execution.')
    return {'complete': True, 'passed': improved, 'example': example, 'identity': identity,
            'adaptations': [*profile.adaptations, *(['Authored v2 procedural style texture replaces historical artwork.']
                            if (identity.get('style') or {}).get('kind') == 'procedural-v2' else [])],
            'profile': profile.name, 'mode': args.mode, 'scene': scene, 'settings': config,
            'history': history, 'renderer': 'Mitsuba', 'integrators': provenance,
            'versions': {name: importlib.metadata.version(name) for name in ('torch', 'mitsuba', 'drjit', 'numpy')},
            'evaluation': [{'frame': frame, 'path': path.name, 'sha256': digest(path),
                            'initial_loss': float(np.mean(before)), 'final_loss': float(np.mean(after)),
                            'improved': improved}],
            'heldout': {'initial': before, 'final': after, 'mean_difference': float(difference.mean()),
                        'conditional_95_interval': [float(difference.mean()) - half_width,
                                                    float(difference.mean()) + half_width],
                        'seeds': config['evaluation_seeds'], 'integrator': 'volpath',
                        'viewpoints': 1, 'film': native_film},
            'seconds': time.perf_counter() - started,
            'peak_cuda_allocated': torch.cuda.max_memory_allocated() if args.device == 'cuda' else None,
            'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None,
            'scope': 'Optional fixed-camera TNST adaptation, not paper reproduction or universal gradient qualification.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    for name in ('cache', 'model', 'checks', 'output', 'scene', 'config'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=BUNDLED_REFERENCE)
    parser.add_argument('--style-image', type=Path)
    parser.add_argument('--mode', choices=('full', 'finetune'), required=True)
    parser.add_argument('--initial-trial', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--profile', choices=PROFILES, default=GEOMETRY_PRECISION_PROFILE)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--variant', choices=('cuda_ad_rgb', 'llvm_ad_rgb'), default='cuda_ad_rgb')
    parser.add_argument('--budget-seconds', type=float, default=1800)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    if (not output.is_relative_to(ROOT / 'outputs') or output == ROOT / 'outputs'
            or not math.isfinite(args.budget_seconds) or args.budget_seconds <= 0):
        parser.error('Use a fresh outputs/ directory and positive time budget.')
    if args.device != ('cuda' if args.variant == 'cuda_ad_rgb' else 'cpu'):
        parser.error('Torch device and Mitsuba variant must match.')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if not args.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', args.budget_seconds + 300, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        if owner.get('exit_code') != 0 or not owner.get('reaped') or owner.get('cleanup_errors') or owner.get('error'):
            raise SystemExit(1)
        return
    output = output / 'run'
    output.mkdir()
    try:
        report = execute(args, output)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error),
                  'scope': 'Failed optional trial; source, progress and checkpoints preserved.'}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error', 'seconds') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
