"""Run a catalog TNST recipe in Torch; Linux owner and explicit adaptation report."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import BUNDLED_REFERENCE
from neural_flow_style.paths import source_file

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

from neural_flow_style.recipes.catalog import CATALOG, ROOT, load_catalog, resolve_example, select_sequence_frames
from neural_flow_style.transport.profiles import CORRECTED_PROFILE, CUBIC_PREPROCESSING_PROFILES, PROFILES, TorchProfile, apply_updates, profile_sources


def source_identity(profile: str = CORRECTED_PROFILE, fast: bool = False) -> dict:
    from neural_flow_style.features.export import digest

    names = ('run_tnst_example.py', 'tnst_example_ops.py', 'tnst_source_cache.py', 'tnst_example_specs.py',
             'tnst_inception.py', 'export_tnst_inception.py', 'tnst_graphdef.py', 'tnst_checkpoint.py',
             'baseline_ops.py', 'tnst_ops.py', 'baseline_features.py', 'check_tnst_transport.py')
    names += ('tnst_source_provenance.py', 'generate_tnst_source.py', 'setup_tnst_source.py')
    names += profile_sources(profile) + ('paths.py', 'resources.py', 'styles.py', 'style_assets.py')
    from neural_flow_style.validation.fast_sequence import fingerprints as fast_fingerprints

    return {**{name: digest(source_file(name)) for name in names}, 'catalog': digest(CATALOG),
            **(fast_fingerprints() if fast else {})}


def runtime_identity(device: str) -> dict:
    import torch

    return {'device': device, 'torch': str(torch.__version__)}


def validate_parameters(parameters: dict) -> None:
    required = {'field_type': 'field', 'sample_type': 'poisson', 'v_batch': 1,
                'scale': 1., 'resize_scale': 1., 'pool1': True}
    if any(parameters[name] != value for name, value in required.items()) or parameters['content_target']:
        raise ValueError('Unsupported parameters outside the branch catalog')
    if parameters['window_size'] < 1 or parameters['window_size'] % 2 != 1:
        raise ValueError('Odd positive temporal window required')
    if parameters.get('style_sha256') is not None and not parameters['w_style']:
        raise ValueError('--style-image requires a style recipe, such as fire')


def validate_resume(state: dict, identity: dict, shapes: list[tuple], steps: int, frame_count: int, field_channels: int) -> None:
    octave, next_step = state['octave'], state['next_step']
    if (state['identity'] != identity or type(octave) is not int or type(next_step) is not int
            or not 0 <= octave < len(shapes) or not 1 <= next_step <= steps
            or len(state['history']) != octave * steps + next_step or len(state['fields']) != frame_count):
        raise ValueError('Checkpoint does not describe a complete step boundary for this recipe')
    import torch

    expected = (1, field_channels, *shapes[octave])
    if any(tuple(value.shape) != expected or value.dtype != torch.float32 or not torch.isfinite(value).all()
           for value in state['fields']):
        raise ValueError('Checkpoint field shapes/dtypes/values do not match this recipe')


def style_image(reference: Path, parameters: dict, dimensions: tuple, device: str,
                profile: str = CORRECTED_PROFILE, native_dimensions: tuple | None = None):
    import numpy as np
    from PIL import Image
    import torch

    from neural_flow_style.features.export import digest
    from neural_flow_style.scenes.styles import load_style

    if not parameters['w_style']:
        return None
    image, _ = load_style(reference, parameters)
    width, height = image.size
    if profile in CUBIC_PREPROCESSING_PROFILES and native_dimensions is None:
        raise ValueError('Source cubic style cropping requires the native volume dimensions')
    crop_dimensions = native_dimensions if profile in CUBIC_PREPROCESSING_PROFILES else dimensions
    ratio = crop_dimensions[2] / crop_dimensions[1]
    crop_width, crop_height = (int(height * ratio), height) if width / height > ratio else (width, int(width / ratio))
    left, top = (width - crop_width) // 2, (height - crop_height) // 2
    image = image.crop((left, top, left + crop_width, top + crop_height))
    if profile in CUBIC_PREPROCESSING_PROFILES:
        from neural_flow_style.features.resize import resize

        values = torch.tensor(np.array(image).copy(), device=device).float()
        return resize(values, tuple(dimensions[1:])).permute(2, 0, 1)[None] / 255
    image = image.resize((dimensions[2], dimensions[1]), Image.Resampling.BILINEAR)
    return torch.tensor(np.array(image).copy(), device=device).permute(2, 0, 1)[None].float() / 255


def execute(arguments: argparse.Namespace, output: Path) -> dict:
    import numpy as np
    from PIL import Image
    import torch

    from neural_flow_style.transport.primitives import advect
    from neural_flow_style.validation.transport import admit_checks
    from neural_flow_style.features.export import digest
    from neural_flow_style.optimization.checkpoint import load_checkpoint, save_checkpoint
    from neural_flow_style.optimization.operations import POISSON_SHA256, channels, evaluation_views, load_poisson, octaves, views
    from neural_flow_style.recipes.catalog import audit_reference
    from neural_flow_style.features.inception import TNSTInception, TNSTObjective
    from neural_flow_style.data.cache import read_cache
    from neural_flow_style.scenes.styles import load_style

    started = time.perf_counter()
    profile = TorchProfile(arguments.profile)
    deform = profile.deform
    render = profile.render
    example = select_sequence_frames(resolve_example(arguments.name), getattr(arguments, 'frame_start', None),
                                     getattr(arguments, 'frame_stop', None))
    parameters = example['parameters']
    from neural_flow_style.validation.fast_sequence import validate_option

    fast = getattr(arguments, 'fast_sequence', False)
    validate_option(fast, profile.name, arguments.device, example['suite'] == 'sequence')
    if getattr(arguments, 'style_image', None) is not None:
        parameters.update(style_target=str(arguments.style_image.resolve()), style_sha256=digest(arguments.style_image))
    validate_parameters(parameters)
    audit = audit_reference(arguments.reference)
    if not audit['passed']:
        raise ValueError('Public example source audit failed')
    cache, arrays = read_cache(arguments.cache, parameters['target_frame'], parameters['num_frames'])
    dimensions = tuple(reversed(cache['grid_xyz']))
    shapes = octaves(dimensions, parameters)
    if not arguments.probe and dimensions != tuple(example['dataset']['resolution_zyx']):
        raise ValueError('Full branch runs require native200x300x200; smaller grids are probe-only')
    if arguments.probe and arguments.resume is not None:
        raise ValueError('Cost probes cannot resume or become complete runs')
    sampler = load_poisson(arguments.reference)
    random_state = np.random.RandomState(parameters['seed'])
    torch.manual_seed(parameters['seed'])
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = arguments.device
    model = TNSTInception(arguments.model, pool1=parameters['pool1']).to(device)
    checks = json.loads(arguments.checks.read_text())
    admit_checks(checks, profile.name, model.manifest_sha256, device, fast)
    identity = {'sources': source_identity(profile.name, fast), 'profile': profile.name,
                'fast_sequence': fast, 'compiler': checks.get('compiled_temporal', {}).get('compiler') if fast else None,
                'preprocessing_contract': profile.preprocessing_contract,
                'cache_manifest': digest(arguments.cache / 'manifest.json'),
                'model_manifest': model.manifest_sha256, 'parameters': parameters, **runtime_identity(device),
                'poisson_sha256': POISSON_SHA256, 'probe': arguments.probe,
                'no_temporal': arguments.no_temporal,
                'checks_sha256': digest(arguments.checks),
                'style': load_style(arguments.reference, parameters)[1] if parameters['w_style'] else None,
                'style_sha256': load_style(arguments.reference, parameters)[1]['sha256'] if parameters['w_style'] else None}
    report = {'passed': False, 'complete': False, 'example': example, 'identity': identity,
              'input_kind': cache['input_kind'], 'simulation_provenance_verified': cache['simulation_provenance_verified'],
              'input_description': cache['source_description'], 'adaptations': [*profile.adaptations,
                  *(['View adjoints accumulated before one deformation VJP; float32 accumulation order differs.',
                     'Temporal transport compiled with Torch Inductor; fused float32 rounding differs.'] if fast else []),
                  *(['Authored v2 procedural style texture replaces historical artwork.']
                    if (identity.get('style') or {}).get('kind') == 'procedural-v2' else [])],
              'profile': profile.name, 'preprocessing_contract': profile.preprocessing_contract, 'grid_xyz': cache['grid_xyz'],
              'renderer': {**profile.renderer_metadata, 'transmit': parameters['transmit'],
                           'training_sampler': 'pinned public Poisson including legacy half-range fallback view',
                           'film_hw': list(dimensions[1:]), 'display': 'max-normalized linear grayscale RGB'},
              'scope': 'individual Torch-port trial; not paper-faithful, aggregate repeat, temporal or production qualification',
              'history': []}
    (output / 'invocation.json').write_text(json.dumps(report, indent=2) + '\n')
    fields, history = [], []
    resume = load_checkpoint(arguments.resume, random_state, identity) if arguments.resume else None
    if resume is not None:
        validate_resume(resume, identity, shapes, parameters['iter'], len(arrays), channels(parameters))
        fields, history = resume['fields'], resume['history']
    original = [torch.from_numpy(array['density'])[None] for array in arrays]
    motion = [torch.from_numpy(array['velocity'])[None] for array in arrays[:-1]]
    with torch.no_grad():
        masks = profile.prepare_masks(original, parameters['g_sigma'], device)
        amounts = [float(render(source.to(device), parameters['transmit']).sum()) for source in original]
    learning_rates = np.array(amounts) / max(max(amounts), 1e-12) * parameters['lr']
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    window_size = 1 if arguments.no_temporal else parameters['window_size']
    selected_shapes = [dimensions] if arguments.probe else shapes
    for octave, shape in enumerate(selected_shapes):
        if resume is not None and octave < resume['octave']:
            continue
        sources = [profile.resize_volume(source, shape, device) for source in original]
        stage_masks = [profile.resize_volume(mask, shape, device) for mask in masks]
        stage_motion = [profile.resize_volume(velocity, shape, device) for velocity in motion]
        fields = ([profile.resize_volume(field, shape, device) for field in fields]
                  if fields else [torch.zeros(1, channels(parameters), *shape) for _ in sources])
        objective = TNSTObjective(model, parameters, style_image(arguments.reference, parameters, shape, device, profile.name, dimensions))
        first_step = resume['next_step'] if resume is not None and octave == resume['octave'] else 0
        for step in range(first_step, 1 if arguments.probe else parameters['iter']):
            tick = time.perf_counter()
            updates, losses, used_views = [], [], []
            for frame, (source, potential) in enumerate(zip(sources, fields)):
                current_views = views(parameters, random_state, sampler)
                used_views.append(current_views)
                source = source.to(device)
                potential = potential.to(device).requires_grad_()
                if fast:
                    from neural_flow_style.optimization.view_gradients import factorized_view_gradient

                    gradient, view_losses = factorized_view_gradient(
                        source, potential, parameters, current_views, profile, objective)
                else:
                    gradient = torch.zeros_like(potential)
                    view_losses = []
                    for view in current_views:
                        loss = objective(render(deform(source, potential, parameters), parameters['transmit'], view))
                        derivative, = torch.autograd.grad(loss, potential)
                        gradient += derivative / len(current_views)
                        view_losses.append(float(loss.detach()))
                        del loss, derivative
                if not torch.isfinite(gradient).all():
                    raise ValueError('Nonfinite transport/objective gradient')
                update = profile.gradient_update(gradient, learning_rates[frame], parameters['g_sigma'], parameters['lap_n'],
                                                 stage_masks[frame] if parameters['mask'] else None)
                updates.append(update.detach().cpu())
                losses.append(view_losses)
                del gradient, update, potential, source
            with torch.no_grad():
                aligned = profile.average_updates(updates, stage_motion, window_size, device, fast)
                del updates
                fields = apply_updates(fields, aligned, stage_masks, parameters['mask'])
                del aligned
            if any(not torch.isfinite(field).all() for field in fields):
                raise ValueError('Nonfinite updated potential')
            if device == 'cuda':
                torch.cuda.synchronize()
            history.append({'octave': octave, 'shape_zyx': list(shape), 'step': step, 'losses': losses,
                            'views': used_views, 'seconds': time.perf_counter() - tick})
            (output / 'progress.json').write_text(json.dumps(history, indent=2) + '\n')
            print(json.dumps({key: history[-1][key] for key in ('octave', 'shape_zyx', 'step', 'seconds')}), flush=True)
            stopped = time.perf_counter() - started > arguments.budget_seconds
            if (step + 1) % getattr(arguments, 'checkpoint_every', 5) == 0 or step + 1 == parameters['iter'] or arguments.probe or stopped:
                save_checkpoint(output, fields, random_state, octave, step + 1, history, identity,
                                compression=getattr(arguments, 'compress_checkpoints', False))
            if arguments.probe or stopped:
                report.update(probe_complete=arguments.probe, budget_stopped=stopped, history=history,
                              seconds=time.perf_counter() - started,
                              peak_cuda_allocated=torch.cuda.max_memory_allocated() if device == 'cuda' else None)
                return report
    del sources, stage_masks, stage_motion
    objective = TNSTObjective(model, parameters, style_image(arguments.reference, parameters, dimensions, device, profile.name, dimensions))
    cameras = evaluation_views(parameters)
    evaluation = []
    previews = []
    generated = []
    with torch.no_grad():
        for offset, (source, potential) in enumerate(zip(original, fields)):
            source = source.to(device)
            stylized = deform(source, potential.to(device), parameters)
            initial_loss = float(torch.stack([objective(render(source, parameters['transmit'], view)) for view in cameras]).mean())
            final_loss = float(torch.stack([objective(render(stylized, parameters['transmit'], view)) for view in cameras]).mean())
            original_image, styled_image = render(source, parameters['transmit']), render(stylized, parameters['transmit'])
            frame = parameters['target_frame'] + offset
            path = output / f'frame-{frame:03d}.npz'
            np.savez_compressed(path, density=stylized.cpu().numpy(), potential=potential.numpy(),
                                original_image=original_image.cpu().numpy(), stylized_image=styled_image.cpu().numpy())
            preview = torch.cat((original_image, styled_image), dim=-1)[0].permute(1, 2, 0).cpu().numpy()
            image = Image.fromarray(np.uint8(np.clip(preview * 255, 0, 255)))
            image.save(output / f'frame-{frame:03d}.png')
            previews.append(image)
            generated.append(stylized.cpu())
            evaluation.append({'frame': frame, 'initial_loss': initial_loss, 'final_loss': final_loss,
                               'improved': bool(np.isfinite(final_loss) and final_loss < initial_loss),
                               'path': path.name, 'sha256': digest(path)})
        if len(previews) > 1:
            previews[0].save(output / 'sequence.gif', save_all=True, append_images=previews[1:], duration=100, loop=0)
        temporal = []
        for frame, velocity in enumerate(motion):
            edit_before = generated[frame] - original[frame]
            edit_after = generated[frame + 1] - original[frame + 1]
            temporal.append(float((edit_after.to(device) - advect(edit_before.to(device), velocity.to(device))).square().mean().sqrt()))
    if source_identity(profile.name, fast) != identity['sources']:
        raise ValueError('Runner sources changed during execution')
    if parameters['w_style'] and load_style(arguments.reference, parameters)[1] != identity['style']:
        raise ValueError('Style target changed during execution')
    report.update(complete=True, passed=all(item['improved'] for item in evaluation), history=history,
                  evaluation=evaluation, evaluation_views=cameras, temporal_edit_rms=temporal,
                  seconds=time.perf_counter() - started, peak_cuda_allocated=torch.cuda.max_memory_allocated() if device == 'cuda' else None,
                  gpu=torch.cuda.get_device_name() if device == 'cuda' else None,
                  no_temporal_control=arguments.no_temporal, resumed_from=str(arguments.resume) if arguments.resume else None)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=[example['name'] for example in load_catalog()['examples']])
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--checks', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=BUNDLED_REFERENCE, help='Optional historical reference; bundled source is the default')
    parser.add_argument('--style-image', type=Path, help='Use your own image instead of the original style target')
    parser.add_argument('--frame-start', type=int)
    parser.add_argument('--frame-stop', type=int)
    parser.add_argument('--checkpoint-every', type=int, default=5)
    parser.add_argument('--compress-checkpoints', action='store_true')
    parser.add_argument('--fast-sequence', action='store_true', help='Explicit CUDA view-adjoint and compiled-temporal adaptation')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--profile', choices=PROFILES, default=CORRECTED_PROFILE)
    parser.add_argument('--budget-seconds', type=float, default=1800)
    parser.add_argument('--probe', action='store_true', help='One native-size step only; never a reproduction pass')
    parser.add_argument('--no-temporal', action='store_true', help='Explicit temporal control, not the sequence recipe')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs') or not math.isfinite(arguments.budget_seconds) or arguments.budget_seconds <= 0 or arguments.checkpoint_every < 1:
        parser.error('Use a new ignored outputs directory and a positive time budget')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        receipt = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                          output / 'run.log', timeout=arguments.budget_seconds + 300, cap=None,
                          reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(receipt, indent=2) + '\n')
        print(json.dumps(receipt, indent=2))
        if receipt.get('exit_code') != 0 or not receipt.get('reaped') or receipt.get('cleanup_errors') or receipt.get('error'):
            raise SystemExit(1)
        return
    output = output / 'run'
    output.mkdir(parents=True, exist_ok=False)
    try:
        report = execute(arguments, output)
    except Exception as error:
        report = {'passed': False, 'complete': False, 'error': repr(error),
                  'scope': 'failed trial; progress/checkpoints preserved, not completion'}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('passed', 'complete', 'error', 'probe_complete', 'seconds') if key in report}), flush=True)
    if not report.get('passed') and not report.get('probe_complete'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
