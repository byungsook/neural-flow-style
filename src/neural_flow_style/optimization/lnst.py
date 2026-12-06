"""Shared LNST particle position, density and color optimization in Torch."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as functional

from neural_flow_style.features.export import digest
from neural_flow_style.particles.cache import read_cache
from neural_flow_style.particles.reconstruction import particle_to_grid, weighted_particle_to_grid
from neural_flow_style.paths import PACKAGE_ROOT, RESOURCE_ROOT
from neural_flow_style.rendering.torch_volume import render

MODES = ('density', 'position', 'color')


def source_identity():
    names = ['particles/reconstruction.py', 'particles/cache.py', 'features/lnst.py',
             'features/inception.py', 'optimization/lnst.py', 'workflows/lnst.py',
             'rendering/torch_volume.py', 'scenes/particles.py', 'scenes/styles.py', 'validation/lnst.py',
             'particles/surface.py', 'rendering/liquid.py', 'simulation/liquid.py', 'scenes/liquid_manta.py',
             'validation/liquid.py', 'presentation/liquid.py', 'features/vgg.py', 'features/vgg_constants.py',
             'particles/attributes.py', 'particles/sampling.py', 'simulation/resimulation.py',
             'optimization/lnst_helpers.py', 'optimization/checkpoint.py', 'transport/primitives.py', 'recipes/lnst.py',
             'particles/partio.py', 'environment/styles.py', 'features/resize.py']
    return {name: digest(PACKAGE_ROOT / name) for name in names} | {
        'lnst-source-v1.json': digest(RESOURCE_ROOT / 'configs/lnst-source-v1.json'),
        'lnst-liquid-scene-v1.json': digest(RESOURCE_ROOT / 'configs/lnst-liquid-scene-v1.json'),
        'lnst-liquid-source-v1.json': digest(RESOURCE_ROOT / 'configs/lnst-liquid-source-v1.json')}


def reconstruct(frame, variable, mode, metadata, *, smoothing=3., support=4., kernel_scale=2.):
    positions = frame['positions'][None]
    options = dict(domain=tuple(metadata['domain']), resolution=tuple(metadata['resolution']),
                   radius=metadata['radius'], neighbors=metadata['neighbors'], clip=False)
    rest = metadata['rest_density']
    if mode == 'color':
        occupancy = (particle_to_grid(positions, rest_density=rest, support=support, **options) / rest).clamp(0, 1)
        rgb = particle_to_grid(positions, attributes=variable.clamp(0, 1)[None],
            particle_density=frame['density'][:, :1][None], rest_density=rest, support=support, **options).clamp(0, 1)
        return rgb, occupancy, rgb * occupancy
    if mode == 'position':
        positions = positions + variable[None]
        density = particle_to_grid(positions, rest_density=rest, support=support, **options) / rest
    elif mode == 'density':
        attributes = frame['density'] + variable.clamp(-1, 1)
        density = sum(weighted_particle_to_grid(positions, attributes[:, index:index + 1][None],
            support=support / kernel_scale ** index, **options) for index in range(attributes.shape[1]))
    else:
        raise ValueError('Unsupported LNST target')
    if smoothing:
        kernel = density.new_tensor([1, smoothing, 1])
        kernel = torch.einsum('i,j,k->ijk', kernel, kernel, kernel)
        density = functional.conv3d(density, (kernel / kernel.sum())[None, None], padding=1)
    return density.clamp_min(0)


def preview(frame, variable, mode, metadata, appearance='smoke', transmit=.01, liquid_preview='surface-color'):
    if appearance == 'liquid' and len(metadata['domain']) == 3 and mode in ('position', 'color') and (mode == 'color' or liquid_preview == 'surface-color'):
        from neural_flow_style.particles.surface import liquid_fields
        density, colors = liquid_fields(frame, variable, mode, metadata)
        density, colors = density.flip(2), colors.flip(2)
        alpha = 1 - torch.exp(-transmit * density)
        transmission = torch.exp(-transmit * (density.cumsum(2) - density))
        rgb = (colors * alpha * transmission).sum(2)
        return rgb, 1 - torch.exp(-transmit * density.sum(2)), density.flip(2)
    value = reconstruct(frame, variable, mode, metadata)
    if mode == 'color':
        return value
    if appearance == 'liquid':
        rgb = (1 - torch.exp(-transmit * value.sum(2))).expand(-1, 3, -1, -1)
    else:
        rgb = render(value, transmit)
    return rgb, rgb[:, :1], value


def execute(args, output):
    from neural_flow_style.features.vgg import load_lnst_model
    from neural_flow_style.features.lnst import particle_regularization
    from neural_flow_style.optimization.checkpoint import load_checkpoint, save_checkpoint
    from neural_flow_style.optimization.lnst_helpers import (
        cpu_state, feature_film, grid_metadata, image_target, objective, project)
    from neural_flow_style.particles.attributes import initial_attributes, interpolate_attributes, temporal_updates

    started = time.perf_counter()
    metadata, arrays = read_cache(args.cache)
    dimensions = len(metadata['domain'])
    liquid = dimensions == 3 and args.appearance == 'liquid' and args.mode in ('position', 'color')
    if (args.mode == 'color' and dimensions == 3 and not liquid) or (args.mode != 'color' and dimensions != 3):
        raise ValueError('3D color requires liquid appearance; position/density require 3D')
    if args.mode == 'density' and metadata['density_units'] != 'normalized-kernel-attribute':
        raise ValueError('Density controls require normalized multi-kernel attributes')
    if args.mode == 'color' and not liquid and metadata['density_units'] != 'physical-rest-density':
        raise ValueError('2D color needs physical particle density')
    selected_indices = list(range(len(arrays)))[args.frame_start:args.frame_stop:args.frame_stride]
    arrays = [arrays[index] for index in selected_indices]
    if not arrays or any('density' not in frame for frame in arrays):
        raise ValueError('Nonempty frame selection with source density required')
    if liquid and any('color' not in frame for frame in arrays):
        raise ValueError('Liquid source requires particle colors')
    if len({frame['density'].shape[1] for frame in arrays}) != 1:
        raise ValueError('Density kernel count must match across frames')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    model = load_lnst_model(args.model, args.network).to(device)
    frames = [{name: torch.from_numpy(value).to(device) for name, value in frame.items()} for frame in arrays]
    ids, mappings, initials = initial_attributes(frames, args.mode, args.temporal_policy, args.seed, args.noise_init)
    variables = torch.nn.ParameterList([torch.nn.Parameter(value.clone()) for value in initials])
    style, style_identity = image_target(args.style_file, args.style, args.style_tiling)
    content, content_identity = image_target(args.content_file)
    if args.mode == 'color' and style is None:
        raise ValueError('Color mode requires --style or --style-file')
    bound_names = ('mode', 'steps', 'lr', 'appearance', 'transmit', 'renderer', 'refine_steps',
        'position_limit', 'isovalue', 'spp', 'evaluation_spp', 'film_side', 'example', 'network',
        'content_layer', 'content_channel', 'content_weight', 'style_weight', 'style_layers',
        'layer_weights', 'histogram_weight', 'tv_weight', 'pressure_weight', 'density_weight',
        'style_mask', 'mask_reference', 'style_tiling', 'temporal_policy', 'window_sigma',
        'interpolation', 'density_mask_updates', 'octaves', 'octave_scale', 'grid_scale',
        'feature_side', 'liquid_preview', 'boundary_margin', 'noise_init', 'seed')
    identity = {name: getattr(args, name) for name in bound_names} | {
        'sources': source_identity(), 'cache_manifest_sha256': digest(args.cache / 'manifest.json'),
        'model_manifest_sha256': model.manifest_sha256, 'device': args.device,
        'feature_pool1': False, 'selected_indices': selected_indices,
        'cache': str(args.cache.resolve()), 'model': str(args.model.resolve()),
        'style': style_identity, 'content': content_identity, 'checks_sha256': args.checks_digest}
    renderers = {}

    def field(index, values):
        return values[0][mappings[index]] if args.temporal_policy == 'shared' else values[index]

    def evaluate(index, values, grid, film, loss_function, renderer='torch', seed=2027, spp=None):
        frame, attribute = frames[index], field(index, values)
        if renderer == 'mitsuba':
            from neural_flow_style.particles.surface import liquid_fields, surface_mesh, validate_closed
            from neural_flow_style.rendering.liquid import LiquidRenderer, scene_config, network_image
            density, colors = liquid_fields(frame, attribute, args.mode, grid)
            mesh = surface_mesh(density, colors, grid['domain'], args.isovalue)
            validate_closed(mesh)
            if index not in renderers or renderers[index].topology != mesh['topology_sha256']:
                renderers[index] = LiquidRenderer(mesh, scene_config(grid['domain']), film=(film[1], film[0]), device=args.device)
            radiance = renderers[index].render(mesh, spp=spp or args.spp, seed=seed, reverse_seed=seed + 1)
            rgb = network_image(radiance)
            mask, value = torch.ones_like(rgb[:, :1]), density
        else:
            rgb, mask, value = preview(frame, attribute, args.mode, grid, args.appearance, args.transmit, args.liquid_preview)
        rgb = functional.interpolate(rgb, size=film, mode='bilinear', align_corners=False)
        mask = functional.interpolate(mask, size=film, mode='bilinear', align_corners=False)
        display = functional.interpolate(value, size=film, mode='bilinear', align_corners=False) if args.mode == 'color' and dimensions == 2 else rgb
        loss = loss_function(rgb, mask)
        if args.pressure_weight or args.density_weight:
            scalar = reconstruct(frame, attribute, args.mode, grid, smoothing=0.) if args.pressure_weight else None
            loss = loss + particle_regularization(scalar, attribute, pressure_weight=args.pressure_weight, density_weight=args.density_weight)
        return loss, display, value

    stages = [(args.renderer, octave, args.steps) for octave in range(args.octaves)]
    if args.refine_steps:
        stages.append(('mitsuba', args.octaves - 1, args.refine_steps))
    final_grid = grid_metadata(metadata, args, args.octaves - 1)
    final_film = feature_film(final_grid, args)
    final_objective = objective(model, args, final_film, style, content, device)
    evaluated_renderer = stages[-1][0]
    with torch.no_grad():
        initial_losses = [float(evaluate(index, initials, final_grid, final_film, final_objective,
            evaluated_renderer, spp=args.evaluation_spp)[0]) for index in range(len(frames))]
    rng = np.random.RandomState(args.seed)
    optimizer = torch.optim.Adam(variables, lr=args.lr)
    start_stage, next_step, history = 0, 0, []
    if args.resume:
        state = load_checkpoint(args.resume, rng, identity)
        saved = state['fields']
        if len(saved['attributes']) != len(variables) or not torch.equal(saved['ids'], ids.cpu()):
            raise ValueError('Checkpoint particle ID/state shape mismatch')
        with torch.no_grad():
            for variable, value in zip(variables, saved['attributes']):
                if value.shape != variable.shape or not torch.isfinite(value).all():
                    raise ValueError('Invalid checkpoint particle attribute')
                variable.copy_(value.to(device))
        optimizer.load_state_dict(saved['optimizer'])
        start_stage, next_step, history = state['octave'], state['next_step'], state['history']
        if not 0 <= start_stage < len(stages) or not 0 <= next_step <= stages[start_stage][2]:
            raise ValueError('Invalid checkpoint progress')
    anchors = sorted(set(range(0, len(frames), args.interpolation)) | {len(frames) - 1})

    def checkpoint(stage, step):
        save_checkpoint(output, {'attributes': cpu_state(list(variables)), 'optimizer': cpu_state(optimizer.state_dict()),
            'ids': ids.cpu()}, rng, stage, step, history, identity,
            compression=getattr(args, 'compress_checkpoints', False))

    for stage, (renderer, octave, steps) in enumerate(stages):
        if stage < start_stage:
            continue
        grid = grid_metadata(metadata, args, octave)
        film = feature_film(grid, args)
        loss_function = objective(model, args, film, style, content, device)
        if stage and stage != start_stage:
            optimizer = torch.optim.Adam(variables, lr=args.lr)
        for step in range(next_step if stage == start_stage else 0, steps):
            previous = [value.detach().clone() for value in variables]
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for index in anchors:
                loss, _, _ = evaluate(index, variables, grid, film, loss_function, renderer, seed=777 + step * 31)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite particle objective')
                (loss / len(anchors) if args.temporal_policy == 'shared' else loss).backward()
                losses.append(float(loss.detach()))
            gradients = [value.grad for value in variables if value.grad is not None]
            norm = sum(float(g.norm()) ** 2 for g in gradients) ** .5
            if not gradients or any(not torch.isfinite(g).all() for g in gradients) or norm == 0:
                raise ValueError('Nonfinite, zero or missing particle derivative')
            optimizer.step()
            with torch.no_grad():
                if args.temporal_policy == 'per-frame':
                    updates = [variables[index] - previous[index] for index in anchors]
                    if args.mode == 'density' and args.density_mask_updates:
                        updates = [update * frames[index]['density'][:, :1] for update, index in zip(updates, anchors)]
                    updates = temporal_updates([frames[index]['ids'] for index in anchors], updates, args.window_sigma)
                    for index, update in zip(anchors, updates):
                        variables[index].copy_(previous[index] + update)
                    interpolated = interpolate_attributes([frame['ids'] for frame in frames], list(variables), anchors)
                    for index, value in enumerate(interpolated):
                        variables[index].copy_(value)
                        project(variables[index], frames[index], args)
                else:
                    if args.mode == 'color':
                        variables[0].clamp_(0, 1)
                    elif args.mode == 'position':
                        lower = torch.full_like(variables[0], -args.position_limit)
                        upper = torch.full_like(variables[0], args.position_limit)
                        for index, frame in enumerate(frames):
                            rows = mappings[index]
                            lower[rows] = torch.maximum(lower[rows], args.boundary_margin - frame['positions'])
                            upper[rows] = torch.minimum(upper[rows], 1 - args.boundary_margin - frame['positions'])
                        if (lower > upper).any():
                            raise ValueError('Particle trajectory leaves the position-control bounds')
                        variables[0].copy_(torch.maximum(torch.minimum(variables[0], upper), lower))
                    if not torch.isfinite(variables[0]).all():
                        raise ValueError('Nonfinite particle state')
            history.append(dict(stage=stage, renderer=renderer, octave=octave, step=step,
                                losses=losses, gradient_l2=norm, resolution=grid['resolution']))
            (output / 'progress.json').write_text(json.dumps(history, indent=2, allow_nan=False) + '\n')
            if (step + 1) % args.checkpoint_every == 0 or step + 1 == steps or args.stop_after == len(history):
                checkpoint(stage, step + 1)
            if args.stop_after is not None and len(history) >= args.stop_after:
                return dict(complete=False, passed=True, checkpointed=True, identity=identity,
                            checkpoint=str(output / 'checkpoint.json'), updates=len(history))
    evaluations, pictures = [], []
    with torch.no_grad():
        for index, source in enumerate(arrays):
            loss, rgb, value = evaluate(index, variables, final_grid, final_film, final_objective, evaluated_renderer, spp=args.evaluation_spp)
            _, original, _ = evaluate(index, initials, final_grid, final_film, final_objective, evaluated_renderer, spp=args.evaluation_spp)
            attribute = field(index, variables)
            path = output / f'frame-{index:03d}.npz'
            values = dict(ids=source['ids'], positions=source['positions'], optimized_attribute=attribute.cpu().numpy())
            if args.mode == 'position':
                values['positions'] = (frames[index]['positions'] + attribute).cpu().numpy()
                if 'color' in source:
                    values['color'] = source['color']
            elif args.mode == 'density':
                values['density_attribute'] = (frames[index]['density'] + attribute.clamp(-1, 1)).cpu().numpy()
            else:
                values['color'] = (attribute.clamp(0, 1) if liquid else attribute.clamp(0, 1) *
                    (frames[index]['density'][:, :1] / metadata['rest_density']).clamp(0, 1)).cpu().numpy()
            if args.mode != 'color':
                values['density'] = value.cpu().numpy()
            np.savez_compressed(path, **values)
            comparison = torch.cat((original, rgb), -1)[0].permute(1, 2, 0).cpu().numpy()
            picture = Image.fromarray(np.rint(comparison.clip(0, 1) * 255).astype(np.uint8))
            picture.save(output / f'frame-{index:03d}.png')
            pictures.append(picture)
            evaluations.append(dict(frame=index, source_index=selected_indices[index], source_frame=metadata['frames'][selected_indices[index]]['frame'],
                particles=len(source['ids']), initial_loss=initial_losses[index], final_loss=float(loss),
                improved=bool(np.isfinite(float(loss)) and float(loss) < initial_losses[index]), path=path.name, sha256=digest(path)))
    if len(pictures) > 1:
        pictures[0].save(output / 'sequence.gif', save_all=True, append_images=pictures[1:], duration=120, loop=0)
    if (identity['sources'] != source_identity() or identity['cache_manifest_sha256'] != digest(args.cache / 'manifest.json')
            or identity['model_manifest_sha256'] != digest(args.model / 'model.json')):
        raise ValueError('Source/cache/model identity changed during optimization')
    for image in (style_identity, content_identity):
        if image and image['kind'] == 'user-image' and digest(Path(image['path'])) != image['sha256']:
            raise ValueError('User image changed during optimization')
    read_cache(args.cache)
    return dict(complete=True, passed=all(row['improved'] for row in evaluations), identity=identity,
        input_kind=metadata['input_kind'], simulation_provenance_verified=metadata['simulation_provenance_verified'],
        scope='Torch LNST original-example adaptation and optional Mitsuba liquid extension; not original-runtime equivalence',
        renderer=evaluated_renderer, mitsuba=next(iter(renderers.values())).identity if renderers else None,
        particles=len(ids), particle_counts=[len(frame['ids']) for frame in frames], frames=len(frames),
        resolution=final_grid['resolution'], grid_metadata={key: final_grid[key] for key in ('domain', 'resolution', 'radius', 'neighbors', 'rest_density')},
        film=list(final_film), history=history, evaluation=evaluations, temporal_policy=args.temporal_policy,
        resumed=bool(args.resume), seconds=time.perf_counter() - started)
