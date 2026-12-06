"""Optimize carried foam coverage with a Torch proxy or actual fixed-geometry PRB."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from neural_flow_style.features.export import digest
from neural_flow_style.features.foam import WHITECAP_TRANSFORM, projected_coverage, radiance_coverage, surface_crop, whitecap_target
from neural_flow_style.features.vgg import load_lnst_model
from neural_flow_style.optimization.lnst_helpers import image_target, objective
from neural_flow_style.particles.cache import read_cache
from neural_flow_style.particles.foam import coverage_grid, fixed_surface, proxy_radiance, srgb_image, texture_grid
from neural_flow_style.validation.foam import admit_prepared, source_identity


def execute(args, output):
    before = source_identity()
    report_hash = digest(args.prepared / 'report.json')
    prepared = json.loads((args.prepared / 'report.json').read_text())
    calibration_sources = admit_prepared(prepared)
    selected = [row for row in prepared['frames'] if args.frame_start <= row['source_index']
        and (args.frame_stop is None or row['source_index'] < args.frame_stop)][::args.frame_stride]
    if not selected:
        raise ValueError('Nonempty foam frame selection required')
    if digest(args.prepared / 'ids.npz') != prepared['ids_sha256']:
        raise ValueError('Prepared stable IDs changed')
    with np.load(args.prepared / 'ids.npz', allow_pickle=False) as archive:
        ids = archive['ids']
        groups = torch.from_numpy(archive['groups']).long().to(args.device) if 'groups' in archive.files else None
    control_count = int(groups.max()) + 1 if groups is not None else len(ids)
    frames = []
    for row in selected:
        path = args.prepared / row['path']
        if path.parent.resolve() != args.prepared.resolve() or digest(path) != row['sha256']:
            raise ValueError('Foam calibration frame path/hash mismatch')
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if row.get('calibrated_films'):
            films = args.prepared / row['calibrated_films']['path']
            if films.parent.resolve() != args.prepared.resolve() or digest(films) != row['calibrated_films']['sha256']:
                raise ValueError('Selected-look physical films changed')
            with np.load(films, allow_pickle=False) as archive:
                arrays.update({key: archive[key] for key in archive.files})
        frames.append({key: torch.from_numpy(value).to(args.device) for key, value in arrays.items()})
    model = load_lnst_model(args.model, 'vgg19').to(args.device)
    style, style_identity = image_target(None, args.style)
    if args.target == 'foam-mask':
        from neural_flow_style.presentation.foam import array_digest
        style = whitecap_target(style)
        style_identity = style_identity | {'objective_target': 'derived cool whitecaps',
            'transform': WHITECAP_TRANSFORM, 'derived_rgb_sha256': array_digest(style.numpy())}
    # Reuse the existing audited VGG19 objective, with a fixed liquid pixel mask.
    from argparse import Namespace
    settings = Namespace(style_layers='conv1_1,conv2_1,conv3_1', layer_weights='.2,.4,.4', network='vgg19',
        content_layer='conv3_1', content_channel=44, content_weight=0., style_weight=1.,
        histogram_weight=0., tv_weight=0., style_mask=True, mask_reference=False, mode='color', renderer='torch')
    loss_function = objective(model, settings, (args.film_side,) * 2, style, None, args.device)
    generator = torch.Generator(device=args.device).manual_seed(7119)
    logits = torch.nn.Parameter(torch.full((control_count, 1), -2., device=args.device) +
        torch.randn((control_count, 1), generator=generator, device=args.device) * .1)
    masks = []
    for frame in frames:
        mask = torch.zeros(frame['water'].shape[:2], device=args.device)
        mask.flatten()[frame['pixels']] = 1
        masks.append(surface_crop(mask[None, None], frame, args.film_side))
    cache = Path(prepared['cache'])
    if digest(cache / 'manifest.json') != prepared['cache_manifest_sha256']:
        raise ValueError('Prepared liquid source changed')
    metadata, sources = read_cache(cache) if args.renderer == 'mitsuba' or args.refine_steps else (None, None)
    physical = {}

    def physical_renderer(index):
        if index not in physical:
            from neural_flow_style.rendering.foam import FoamRenderer
            # Keep only one potentially large native scene resident.
            physical.clear()
            source = sources[selected[index]['source_index']]
            positions = torch.from_numpy(source['positions']).to(args.device)
            density, mesh, _ = fixed_surface(positions, metadata, prepared['isovalue'])
            grid = texture_grid(torch.zeros_like(density))
            renderer = FoamRenderer(mesh, prepared['configuration'], grid, film=(prepared['film_side'],) * 2,
                                    device=args.device, differentiable=True)
            physical[index] = (positions, density, renderer)
        return physical[index]

    def evaluate(index, values, renderer, seed=2027, spp=None):
        coverage = values.sigmoid()
        per_particle = coverage[groups] if groups is not None else coverage
        if renderer == 'mitsuba':
            positions, density, native = physical_renderer(index)
            field = texture_grid(coverage_grid(positions, per_particle, metadata, density))
            radiance = native.render(field, spp=spp or args.spp, seed=seed, reverse_seed=seed + 101)
            _, alpha = projected_coverage(coverage, frames[index])
            image = radiance_coverage(radiance, frames[index]) if args.target == 'foam-mask' else srgb_image(
                radiance, prepared['configuration']['exposure_ev'])
        else:
            if args.target == 'foam-mask':
                image, alpha = projected_coverage(coverage, frames[index])
            else:
                radiance, alpha = proxy_radiance(per_particle, frames[index])
                image = srgb_image(radiance, prepared['configuration']['exposure_ev'])
        crop = surface_crop(image, frames[index], args.film_side)
        raw = loss_function(crop, masks[index])
        tv = (crop[..., 1:, :] - crop[..., :-1, :]).abs().mean() + (crop[..., :, 1:] - crop[..., :, :-1]).abs().mean()
        penalty = (5 * (alpha.mean() - args.coverage_budget).clamp_min(0).square() + args.tv_weight * tv +
            args.contrast_weight * (alpha * (1 - alpha)).mean())
        return raw, penalty, alpha.mean(), image

    final_renderer = 'mitsuba' if args.renderer == 'mitsuba' or args.refine_steps else 'torch'
    with torch.no_grad():
        initial = [float(evaluate(index, logits, final_renderer, spp=args.evaluation_spp)[0]) for index in range(len(frames))]
    scale = max(float(np.mean(initial)), 1e-8)
    stages = [(args.renderer, args.steps)] + ([('mitsuba', args.refine_steps)] if args.refine_steps else [])
    history = []
    for stage, (renderer, steps) in enumerate(stages):
        optimizer = torch.optim.Adam([logits], lr=args.lr)
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            losses, covered = [], []
            for index in range(len(frames)):
                raw, penalty, coverage, _ = evaluate(index, logits, renderer, seed=777 + step * 31)
                loss = raw / scale + penalty
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite foam coverage objective')
                (loss / len(frames)).backward()
                losses.append(float(raw.detach()))
                covered.append(float(coverage.detach()))
            if logits.grad is None or not torch.isfinite(logits.grad).all() or not float(logits.grad.norm()):
                raise ValueError('Finite nonzero foam coverage derivative required')
            gradient_norm = float(logits.grad.norm())
            optimizer.step()
            with torch.no_grad():
                logits.clamp_(-9, 9)
            history.append({'stage': stage, 'renderer': renderer, 'step': step, 'mean_raw_style_loss': float(np.mean(losses)),
                            'mean_visible_coverage': float(np.mean(covered)), 'gradient_l2': gradient_norm})
            (output / 'progress.json').write_text(json.dumps(history, indent=2) + '\n')
            if (step + 1) % 10 == 0:
                np.savez_compressed(output / 'checkpoint.npz', ids=ids, logits=logits.detach().cpu().numpy())
            print(json.dumps(history[-1]), flush=True)
    rows = []
    with torch.no_grad():
        for index, entry in enumerate(selected):
            raw, _, covered, image = evaluate(index, logits, final_renderer, spp=args.evaluation_spp)
            value = float(raw)
            rows.append({'source_index': entry['source_index'], 'initial_loss': initial[index], 'final_loss': value,
                'improved': value < initial[index], 'mean_visible_coverage': float(covered)})
            from PIL import Image
            Image.fromarray(np.rint(image[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(
                output / f"frame-{entry['source_index']:03d}.png")
    values = logits.detach().sigmoid()
    attributes = values[groups] if groups is not None else values
    np.savez_compressed(output / 'coverage.npz', ids=ids, coverage=attributes.cpu().numpy(),
        controls=values.cpu().numpy(), groups=groups.cpu().numpy() if groups is not None else np.arange(len(ids)))
    identity = {'sources': before, 'prepared': str(args.prepared.resolve()), 'prepared_report_sha256': report_hash,
        'calibration_sources': calibration_sources,
        'model': str(args.model.resolve()), 'model_manifest_sha256': model.manifest_sha256,
        'checks_sha256': args.checks_digest, 'style': style_identity,
        'controls': {key: getattr(args, key) for key in ('steps', 'lr', 'renderer', 'refine_steps', 'film_side',
            'spp', 'evaluation_spp', 'coverage_budget', 'tv_weight', 'contrast_weight', 'target', 'frame_start', 'frame_stop', 'frame_stride')}}
    if before != source_identity() or report_hash != digest(args.prepared / 'report.json'):
        raise ValueError('Foam source changed during optimization')
    return {'complete': True, 'passed': bool(np.isfinite([row['final_loss'] for row in rows]).all()
        and np.mean([row['final_loss'] for row in rows]) < np.mean(initial)),
        'identity': identity, 'coverage_sha256': digest(output / 'coverage.npz'), 'evaluation': rows,
        'frames': len(rows), 'improved_frames': sum(row['improved'] for row in rows), 'history': history,
        'renderer': final_renderer, 'primary_positions_changed': False, 'control_groups': control_count,
        'scope': 'Shared stable-ID scalar surface coverage; mean selected-frame style descent; Torch first-hit proxy or actual fixed-geometry prbvolpath; no secondary-particle dynamics'}
