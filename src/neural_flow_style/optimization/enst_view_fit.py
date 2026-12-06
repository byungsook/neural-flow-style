"""Fit one Eulerian volume using all specified ENST views or cycling groups of views."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.diagnostics.examples import admit_owner
from neural_flow_style.features.enst import DEFAULT_LAYERS, ENSTStyleLoss, ENSTVGG19, convolution_keys
from neural_flow_style.features.enst_scale import (ArtworkRepeat, LOSS_PEAK_FRACTION, loss_smoke_width, motif_target,
                                                  resized_artwork_hw)
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.enst import limit_displacement, linear_transport, modulate_density
from neural_flow_style.optimization.enst_direct import octave_objectives, proxy_image, resize_control, save_density
from neural_flow_style.optimization.enst_training import configure_torch, device_identity, read_style, storage_admit, training_octaves
from neural_flow_style.paths import PACKAGE_ROOT, RESOURCE_ROOT
from neural_flow_style.workflows.enst_loss_optics import DEFAULT_LOSS_OPTICS, fit_loss_optics, loss_optics, stage_absorption
from neural_flow_style.rendering.enst import ENSTRenderer, patch_camera, projected_resolution
from neural_flow_style.rendering.scene import validate_config, write_json
from neural_flow_style.rendering.volume_orbit import orbit_camera
from neural_flow_style.runtime.linux import GIB, run_job
from neural_flow_style.transport.operators import departure_bounds


DETERMINISTIC_WORKSPACE = ':4096:8'


def omniview_poses(count=8, elevations=(0.,)):
    """Evenly distributed 360-degree omniview camera poses (Tollec & Navarro, SIGGRAPH 2024)."""
    if type(count) is not int or count < 2:
        raise ValueError('Omniview camera count must be an integer >= 2')
    rings = tuple(float(e) for e in elevations)
    if not rings or not all(math.isfinite(e) and -89. <= e <= 89. for e in rings):
        raise ValueError('Omniview elevations must be finite angles in [-89, 89] degrees')
    step = 360. / count
    return [[round((index * step) % 360., 6), elev] for elev in rings for index in range(count)]


def octave_iterations(count, fine, coarse=None):
    """Return the optimizer budget in execution order, ending on the native grid."""
    if coarse is None:
        if type(fine) is not int or fine < 1:
            raise ValueError('Choose a positive iteration count per octave')
        return [fine] * count
    if count < 2 or type(coarse) is not int or coarse < 1 or type(fine) is not int or fine < 0:
        raise ValueError('A coarse budget requires multiple octaves, positive coarse updates and nonnegative fine updates')
    return [coarse] * (count - 1) + [fine]


def rk2_departure(control):
    """Evaluate the cell-space pullback vector at its midpoint."""
    return linear_transport(control, .5 * control)


def rk2(density, control):
    return linear_transport(density, rk2_departure(control))


def maccormack_rk2(density, control):
    departure = rk2_departure(control)
    first = linear_transport(density, departure)
    corrected = first + .5 * (density - rk2(first, -control))
    # The established donor helper takes a subtraction in normalized XYZ.
    with torch.no_grad():
        z, y, x = density.shape[2:]
        units = density.new_tensor([2/(x-1), 2/(y-1), 2/(z-1)]).view(1, 3, 1, 1, 1)
        lower, upper = departure_bounds(density, -departure * units)
        overshoot = (corrected < lower) | (corrected > upper)
    return torch.where(overshoot, first, corrected)


TRANSPORTS = {'linear': linear_transport, 'rk2': rk2, 'maccormack-rk2': maccormack_rk2}


def apply_control(args, density, control):
    if args.mode == 'density':
        return modulate_density(density, control, minimum=args.minimum_scale, maximum=args.maximum_scale)
    return TRANSPORTS[args.transport](density, control)


def project(args, control, limit):
    if args.mode == 'density':
        return control.clamp(args.minimum_scale, args.maximum_scale)
    return limit_displacement(control, limit)


def numerical_sources(motif_sizing=False, profiled=False):
    names = ('optimization.enst_view_fit', 'optimization.enst', 'optimization.enst_direct', 'optimization.enst_training',
             'transport.operators', 'transport.primitives', 'rendering.enst', 'rendering.volume_orbit', 'features.enst',
             'workflows.enst_loss_optics')
    if profiled:
        names += ('workflows.enst_scale',)
    if motif_sizing:
        names += ('features.enst_scale',)
    return {name: digest(PACKAGE_ROOT/Path(name.replace('.', '/')).with_suffix('.py')) for name in names}


def view_groups(groups, count):
    if groups is None:
        return [list(range(count))]
    if not groups or any(not group or any(type(i) is not int or not 0 <= i < count for i in group)
                         or len(group) != len(set(group)) for group in groups):
        raise ValueError(f'Each --view-group needs distinct camera indices from 0 through {count - 1}')
    return groups


def octave_cameras(shape, extent, cameras, film, training_views=None, *, absorption=.1, projected_aspect=None,
                   depth_samples=None):
    """Keep ordered camera metadata and reuse a bounded number of dense ray grids."""
    specifications = [None] * len(cameras)

    @lru_cache(maxsize=16)
    def renderer_at(index):
        if training_views is None:
            camera = cameras[index]
            raster = film if projected_aspect is None else projected_resolution(shape, extent, camera, projected_aspect)
            renderer = ENSTRenderer(shape, extent, camera, resolution_hw=raster, absorption=absorption,
                                    samples=depth_samples)
        else:
            spec = training_views[index]['renderer']
            renderer = ENSTRenderer(shape, extent, spec['camera'], resolution_hw=spec['resolution_hw'],
                                    samples=spec['depth_samples'], absorption=absorption)
            if renderer.specification != spec:
                raise ValueError('Direct renderer differs from the specified training camera')
        specifications[index] = renderer.specification
        return renderer

    return renderer_at, specifications


@torch.no_grad()
def fit_motif_scale(artwork_path, motif, source, extent, camera, film_hw, first_view, pose, ruler_chain=None, *,
                    absorption=.1, depth_samples=None):
    """Size the original artwork against the source in the actual fine loss camera."""
    spec, motif_fraction = motif
    repeat = ArtworkRepeat.parse(spec)
    motif_fraction, rendered = motif_target(motif_fraction, ruler_chain)
    with Image.open(artwork_path) as artwork:
        width, height = artwork.size
    renderer = ENSTRenderer(source.shape[-3:], extent, camera, resolution_hw=film_hw, absorption=absorption,
                            samples=depth_samples)
    plume_width = loss_smoke_width(renderer(source)[0, 0])
    if not plume_width:
        raise ValueError('The selected Direct camera has no visible source plume')
    fine_style_size = repeat.long_edge(width, height, plume_width, motif_fraction)
    if fine_style_size > 2048:
        # On a short-axis rounding plateau the largest legal image can give the
        # same nearest repeat as a larger, less distorted image chosen for training.
        wanted = plume_width * motif_fraction
        proposed = repeat.pixels(width, height, resized_artwork_hw(width, height, fine_style_size))
        capped = repeat.pixels(width, height, resized_artwork_hw(width, height, 2048))
        if abs(capped - wanted) > abs(proposed - wanted):
            raise ValueError('The requested motif fraction requires an artwork long edge above 2048 pixels')
        fine_style_size = 2048
    artwork_hw = resized_artwork_hw(width, height, fine_style_size)
    repeat_vgg = repeat.pixels(width, height, artwork_hw)
    yaw, elevation = pose
    artwork_scale = {'fit_view': first_view, 'yaw_degrees': yaw, 'elevation_degrees': elevation,
                     'fine_vgg_width': film_hw[1] * renderer.feature_scale, 'loss_smoke_width_vgg_px': plume_width,
                     'loss_peak_fraction_exclusive': LOSS_PEAK_FRACTION, 'source_artwork_hw': [height, width],
                     'artwork_hw': artwork_hw, 'source_motif_repeat_px': math.hypot(repeat.dx, repeat.dy),
                     'requested_motif_repeat_over_loss_smoke': motif_fraction,
                     'motif_repeat_vgg_px': repeat_vgg, 'motif_repeat_over_loss_smoke': repeat_vgg / plume_width}
    if rendered is not None:
        artwork_scale['rendered_motif'] = rendered
    if repeat.dy:
        artwork_scale['source_motif_offset_xy_px'] = [repeat.dx, repeat.dy]
    return fine_style_size, artwork_scale


def use_training_patch_units(stages, fine_style_size, policy, extent, camera, aspect):
    """Match the ordinary CNN's octave convention on a held-out unit cube."""
    fine = stages[-1]['grid_zyx']
    if (len(stages) != 2 or fine != [fine[0]] * 3 or fine[0] < 32 or fine[0] % 4
            or tuple(extent) != (1., 1., 1.) or camera != patch_camera() or aspect != 1.):
        raise ValueError('Training patch units require two octaves on a unit cube and the square front patch camera')
    use_cnn_octaves(stages, fine_style_size, policy, fine[0])


def use_cnn_octaves(stages, fine_style_size, policy, training_patch):
    """Keep the trained target pixel sizes and displacement radius on the native shot grids."""
    if len(stages) != 2 or type(training_patch) is not int or training_patch < 32 or training_patch % 4:
        raise ValueError('CNN octave units require two octaves and a training patch divisible by four, at least 32 cells')
    settings = SimpleNamespace(patch=training_patch, octaves=2, style_size=fine_style_size, octave_style_scale=policy,
                               octave_opacity='cell', octave_displacement_scale='fixed')
    for stage, training in zip(stages, training_octaves(settings), strict=True):
        stage['style_size'] = training['style_size']
        stage['displacement_scale'] = training['displacement_scale']


def projection_optics(absorption, octave_opacity, profile=None):
    inherited = DEFAULT_LOSS_OPTICS
    if profile is not None:
        # Check each sampled renderer before using its lens or allocating a fit.
        try:
            levels = [{'shape_zyx': [stage['size']] * 3,
                       'renderers': [view['renderer'] for view in stage['views']]} for stage in profile['octaves']]
            if not all('absorption_per_minimum_voxel_cell' in spec for stage in levels for spec in stage['renderers']):
                raise ValueError('Sampled training cameras must declare their loss absorption')
            inherited = fit_loss_optics({**profile, 'octaves': levels})
        except (AttributeError, TypeError, KeyError, IndexError) as error:
            raise ValueError('Invalid sampled training-camera loss optics') from error
    selected = loss_optics(inherited['absorption_per_fine_cell'] if absorption is None else absorption,
                           inherited['octave_opacity'] if octave_opacity is None else octave_opacity)
    if profile is not None and selected != inherited:
        raise ValueError('Requested loss optics differ from the sampled training-camera profile')
    return selected


def run(args):
    if not getattr(args, 'deterministic', False):
        return _fit(args)

    previous_workspace = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    if (torch.device(args.device).type == 'cuda' and torch.cuda.is_initialized()
            and previous_workspace != DETERMINISTIC_WORKSPACE):
        raise ValueError('Start a fresh fit-views worker to set the deterministic cuBLAS workspace before CUDA initializes')
    previous_mode = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = DETERMINISTIC_WORKSPACE
        torch.use_deterministic_algorithms(True)
        return _fit(args)
    finally:
        torch.use_deterministic_algorithms(previous_mode, warn_only=previous_warn_only)
        if previous_workspace is None:
            os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
        else:
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = previous_workspace


def _fit(args):
    budgets = octave_iterations(args.octaves, args.iterations, getattr(args, 'coarse_iterations', None))
    configure_torch(257)
    scene = json.loads(args.scene.read_text())
    quality = validate_config(scene, 'preview')
    camera_base = scene['camera']
    profile_path = getattr(args, 'training_camera_profile', None)
    profile_sha = digest(profile_path) if profile_path else None
    profile = json.loads(profile_path.read_text()) if profile_path else None
    patch_depth = getattr(args, 'patch_depth_samples', False)
    if patch_depth and (not args.training_patch_units or profile is not None):
        raise ValueError('--patch-depth-samples requires --training-patch-units and cameras supplied by yaw or view')
    views = getattr(args, 'views', None) or [(yaw, 0.) for yaw in args.yaws]
    requested_groups = getattr(args, 'view_groups', None)
    projected = getattr(args, 'loss_raster', 'front') == 'projected'
    if projected and profile is not None:
        raise ValueError('Sampled kit profiles supply their own camera rasters')
    if profile is None:
        cameras = [orbit_camera(camera_base, yaw, elevation) for yaw, elevation in views]
    else:
        if (not args.training_patch_units or args.mode != 'density' or requested_groups or getattr(args, 'views', None)
                or args.target_fraction is not None or args.motif_fraction is not None):
            raise ValueError('A sampled camera profile requires a training-patch density fit at a fixed artwork size')
        if (profile.get('recipe') not in ('spherical', 'varying-yaw') or len(profile['octaves']) != args.octaves
                or any(len(stage['views']) != 3 for stage in profile['octaves'])):
            raise ValueError('Expected one three-camera training group per octave')
        cameras = [v['renderer']['camera'] for v in profile['octaves'][-1]['views']]
    optics = projection_optics(getattr(args, 'loss_absorption', None), getattr(args, 'octave_opacity', None), profile)
    groups = view_groups(requested_groups, len(cameras))
    divisor = getattr(args, 'normalization', 1.)
    cache = DensityFrames(args.cache, normalization=divisor)
    d = cache.shape_zyx
    shapes = [tuple(round(value / 2**power) for value in d) for power in reversed(range(args.octaves))]
    if min(shapes[0]) < 2:
        raise ValueError('Every admitted octave needs at least two cells per axis')
    aspect = quality['width'] / quality['height']
    policy = getattr(args, 'octave_style_scale', 'fixed')
    fraction = getattr(args, 'target_fraction', None)
    motif = getattr(args, 'motif_fraction', None)
    fine_style_size = args.style_size
    source = torch.from_numpy(cache.load(args.frame))[None]
    artwork_scale = None
    first_view = groups[0][0]
    sizing_camera = cameras[first_view] if projected else camera_base
    if fraction is not None or motif is not None:
        fine = octave_objectives([d], scene['extent_xyz'], sizing_camera, aspect, fine_style_size, policy, 'cell')[0]
        raster = fine['proxy_resolution_hw']
        fine_width = raster[1] * fine['feature_scale']
        if motif is None:
            pixels = fraction * fine_width
            if not math.isfinite(pixels) or not 32 <= round(pixels) <= 2048:
                raise ValueError(f'Artwork size for a {fine_width}-pixel VGG width must round to 32–2048 pixels')
            fine_style_size = round(pixels)
            artwork_scale = {'requested_fraction': fraction, 'fine_vgg_width': fine_width,
                             'actual_fraction': fine_style_size / fine_width}
        else:
            fine_style_size, artwork_scale = fit_motif_scale(
                args.style, motif, source, scene['extent_xyz'], cameras[first_view], raster,
                first_view, views[first_view], getattr(args, 'ruler_chain', None),
                absorption=optics['absorption_per_fine_cell'], depth_samples=d[0] if patch_depth else None)
    stages = octave_objectives(shapes, scene['extent_xyz'], sizing_camera, aspect, fine_style_size, policy, optics['octave_opacity'])
    patch_units = getattr(args, 'training_patch_units', False)
    cnn_patch = getattr(args, 'cnn_octave_patch', None)
    if cnn_patch is not None:
        use_cnn_octaves(stages, fine_style_size, policy, cnn_patch)
    if patch_units:
        use_training_patch_units(stages, fine_style_size, policy, scene['extent_xyz'], camera_base, aspect)
    source = source.to(args.device)
    if divisor == 1:
        source_sum = float(source.double().sum())
    else:
        # Use the original float32 values for the mass receipt, before any division/rounding.
        with np.load(cache.paths[args.frame], allow_pickle=False) as archive:
            source_sum = float(archive['density'].sum(dtype=np.float64))
    feature = ENSTVGG19(args.model).to(args.device)
    layers = tuple(getattr(args, 'layers', DEFAULT_LAYERS))
    is_cuda = torch.device(args.device).type == 'cuda'
    synchronize = torch.cuda.synchronize if is_cuda else lambda: None
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    args.output.mkdir(parents=True, exist_ok=False)
    cap = args.artifact_gib * GIB
    storage_admit(args.output, additional=math.prod(d)*4*(9+len(args.cuts)), cap=cap)
    report = {'complete': False, 'passed': False, 'device': device_identity(args.device), 'cache': cache.identity,
              'frame': args.frame, 'mode': args.mode, 'transport': args.transport, 'source': cache.entries[args.frame],
              'optimization_density_units': 'normalized', 'density_units': 'source_cache',
              'density_sums': 'Native voxel sums in source-cache units. Mass fraction is result/source.',
              'scene_sha256': digest(args.scene), 'artwork_sha256': digest(args.style), 'style_size': fine_style_size,
              'octave_style_scale': policy, 'feature_sha256': digest(args.model/'features.pt'),
              'layers': list(layers), 'numerical_sources': numerical_sources(motif is not None, profile is not None),
              'camera_yaws': [yaw for yaw, _ in views], 'learning_rate': args.learning_rate, 'iterations': args.iterations,
              'maximum_cells': args.maximum_cells, 'minimum_density_scale': args.minimum_scale,
              'maximum_scale': args.maximum_scale, 'octaves': [],
              'snapshots': [], 'scope': 'Shared Eulerian control fitted through the absorption/CDF proxy. Local cell units.'}
    if getattr(args, 'deterministic', False):
        report['determinism'] = {'torch_deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                                 'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG']}
    if projected:
        report['loss_raster'] = 'projected'
        if policy == 'relative' and not patch_units and cnn_patch is None:
            report['octave_style_reference_view'] = first_view
    if optics != DEFAULT_LOSS_OPTICS:
        report['loss_optics'] = optics
    if patch_units:
        report['training_patch_units'] = True
    if patch_depth:
        report['patch_depth_samples'] = True
    if cnn_patch is not None:
        report['cnn_octave_patch'] = cnn_patch
    if artwork_scale is not None:
        report['artwork_scale'] = artwork_scale
    if profile is not None:
        # A yaw/elevation list alone cannot reproduce these lenses, rolls and depth steps.
        del report['camera_yaws']
        report['training_camera_profile_sha256'] = profile_sha
        report['training_camera_recipe'] = profile['recipe']
        report['training_camera_draw'] = profile['camera_draw']
        report['training_camera_poses'] = [v['pose'] for v in profile['octaves'][-1]['views']]
    if getattr(args, 'views', None):
        report['camera_elevation_offsets'] = [elevation for _, elevation in views]
    if getattr(args, 'omniview', None) is not None:
        report['omniview'] = {'count': int(args.omniview),
                              'elevations': [float(e) for e in args.omniview_elevations]}
    if requested_groups is not None:
        report['view_groups'] = groups
    if budgets[0] != budgets[-1]:
        report['coarse_iterations'] = budgets[0]
    control = None
    accumulated = 0.
    began = time.perf_counter()
    try:
        with (args.output/'history.jsonl').open('x') as history:
            previous_size = None
            for index, (shape, stage) in enumerate(zip(shapes, stages, strict=True)):
                style_size = stage['style_size']
                if style_size != previous_size:
                    target = read_style(args.style, style_size, args.device, True)
                    objective = ENSTStyleLoss(feature, target, layers)
                    previous_size = style_size
                density = F.interpolate(source, size=shape, mode='trilinear', align_corners=False)
                limit = args.maximum_cells * min(new/old for new, old in zip(shape, d, strict=True))
                if (patch_units or cnn_patch is not None) and args.mode == 'displacement':
                    limit = args.maximum_cells * stage['displacement_scale']
                film = stage['proxy_resolution_hw']
                training_views = None
                if profile is not None:
                    level = profile['octaves'][index]
                    if tuple(shape) != (level['size'],) * 3 or level['style_size'] != style_size:
                        raise ValueError('Direct source or target octave differs from the sampled camera profile')
                    training_views = level['views']
                # Realized rounded ZYX grids can have different shortest axes across octaves.
                extent = scene['extent_xyz']
                fine_spacing = min(length / cells for length, cells in zip(extent, reversed(d), strict=True))
                spacing = min(length / cells for length, cells in zip(extent, reversed(shape), strict=True))
                absorption = stage_absorption(optics, fine_spacing, spacing)
                renderer_at, specifications = octave_cameras(shape, extent, cameras, film, training_views,
                                                            absorption=absorption, projected_aspect=aspect if projected else None,
                                                            depth_samples=shape[0] if patch_depth else None)
                report['octaves'].append({'shape_zyx': shape, 'limit_cells': limit, 'style_size': style_size,
                                         'renderers': specifications})

                def evaluate(camera, volume):
                    return objective(proxy_image(camera, volume).expand(-1, 3, -1, -1))

                if control is not None:
                    control = resize_control(control, shape, args.mode)
                else:
                    control = torch.ones_like(density) if args.mode == 'density' else density.new_zeros((1,3,*shape))
                    torch.testing.assert_close(apply_control(args, density, control), density, rtol=0, atol=0)
                control = project(args, control.detach(), limit).requires_grad_()

                @torch.no_grad()
                def save_snapshot(step):
                    volume = apply_control(args, density, control)
                    path = args.output / f'fine-{step:03d}.npz'
                    physical = volume if divisor == 1 else volume * divisor
                    if not bool(torch.isfinite(physical).all()) or bool((physical < 0).any()):
                        raise ValueError('Export requires finite nonnegative float32 density in source-cache units')
                    result_sum = float(physical.double().sum())
                    save_density(path, physical.cpu().numpy()[0])
                    report['snapshots'].append({'fine_steps': step, 'path': path.name, 'sha256': digest(path),
                        'losses': [float(evaluate(renderer_at(i), volume)) for i in range(len(cameras))],
                        'density_sum_source': source_sum, 'density_sum_result': result_sum,
                        'mass_fraction': result_sum/source_sum if source_sum else None,
                        'cumulative_update_seconds': accumulated})
                    if requested_groups is not None:
                        report['snapshots'][-1]['view_indices'] = list(range(len(cameras)))

                if index == len(shapes)-1 and 0 in args.cuts:
                    save_snapshot(0)
                optimizer = torch.optim.Adam([control], lr=args.learning_rate, foreach=False)
                for step in range(1, budgets[index]+1):
                    synchronize()
                    start = time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    styled = apply_control(args, density, control)
                    sensitivity = torch.zeros_like(styled)
                    losses = []
                    group_index = (step - 1) % len(groups)
                    indices = groups[group_index]
                    for camera_index in indices:
                        value = evaluate(renderer_at(camera_index), styled)
                        sensitivity.add_(torch.autograd.grad(value, styled)[0]/len(indices))
                        losses.append(float(value.detach()))
                    styled.backward(sensitivity)
                    if not bool(torch.isfinite(control.grad).all()):
                        raise ValueError('Nonfinite Eulerian control gradient')
                    optimizer.step()
                    with torch.no_grad():
                        control.copy_(project(args, control, limit))
                    synchronize()
                    seconds = time.perf_counter()-start
                    accumulated += seconds
                    row = {'octave': index, 'step': step, 'losses_before_step': losses, 'seconds': seconds,
                           'cumulative_update_seconds': accumulated}
                    if requested_groups is not None:
                        row.update(view_group_index=group_index, view_indices=indices)
                    history.write(json.dumps(row, allow_nan=False)+'\n')
                    history.flush()
                    if index == len(shapes)-1 and step in args.cuts:
                        save_snapshot(step)
                    if step == budgets[index] or step%5 == 0:
                        print(json.dumps(row), flush=True)
                # Short coarse stages can finish before the camera-group cycle does.
                for i, spec in enumerate(specifications):
                    if spec is None:
                        renderer_at(i)
                renderer_at.cache_clear()
        cache.verify()
        if profile_path and digest(profile_path) != profile_sha:
            raise ValueError('Scheduled training-camera profile changed during the fit')
        if any(digest(p) != report[k] for k,p in (
                ('scene_sha256',args.scene),('artwork_sha256',args.style),
                ('feature_sha256',args.model/'features.pt'))) or numerical_sources(motif is not None, profile is not None) != report['numerical_sources']:
            raise ValueError('Eulerian run inputs changed')
        report.update(complete=True, passed=True, update_seconds=accumulated,
                      cuda_peak_bytes=torch.cuda.max_memory_allocated() if is_cuda else None)
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter()-began
        write_json(args.output/'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache','model','style','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--scene', type=Path, default=RESOURCE_ROOT/'configs/smoke-front-volume-v1.json')
    parser.add_argument('--frame', type=int, required=True)
    parser.add_argument('--normalization', type=float, default=1.,
                        help='Sequence density divisor for the loss; snapshots restore source-cache units (default: 1)')
    parser.add_argument('--mode', choices=('displacement','density'), default='displacement')
    parser.add_argument('--transport', choices=TRANSPORTS, default='linear')
    sizing = parser.add_mutually_exclusive_group()
    sizing.add_argument('--style-size', type=int, help='Fine-octave artwork long edge in VGG input pixels (default: 128).')
    sizing.add_argument('--target-fraction', type=float,
                        help='Fine artwork long edge divided by the width of the actual fine VGG input.')
    sizing.add_argument('--motif-fraction', nargs=2, metavar=('REPEAT_PX', 'FRACTION_OR_RULER'),
                        help='Set a horizontal repeat or absolute DX,DY (source pixels) as a fraction of visible smoke '
                             'width above 10%% of peak in the first fine loss image. A measure-motif report uses its median marked fraction.')
    parser.add_argument('--ruler-chain', type=int, metavar='INDEX',
                        help='Zero-based chain in a rendered motif report with multiple marked chains')
    parser.add_argument('--octave-style-scale', choices=('fixed', 'relative'), default='fixed',
                        help='Keep the artwork size fixed or scale it with the projected octave raster.')
    parser.add_argument('--loss-absorption', type=float,
                        help='Fine loss-ray coefficient per minimum cell of the normalized smoke (default: 0.1).')
    parser.add_argument('--octave-opacity', choices=('cell', 'world'),
                        help='Keep the same extinction per cell or per world length across loss octaves.')
    parser.add_argument('--layers', nargs='+', choices=tuple(name for name, _, _ in convolution_keys()),
                        default=DEFAULT_LAYERS, help='VGG19 convolution layers used for the Gram loss, in the specified order.')
    parser.add_argument('--device', choices=('cuda','cpu'), default='cuda')
    parser.add_argument('--deterministic', action='store_true',
                        help='Require deterministic PyTorch algorithms and use the :4096:8 cuBLAS workspace.')
    parser.add_argument('--loss-raster', choices=('front', 'projected'), default='front',
                        help='Use the base camera raster for all views or project each camera at its nearest plane.')
    cameras = parser.add_mutually_exclusive_group()
    cameras.add_argument('--yaws', type=float, nargs='+', default=[0.],
                         help='Yaw angles in degrees at the scene camera elevation (default: 0).')
    cameras.add_argument('--view', dest='views', nargs=2, type=float, action='append',
                         metavar=('YAW', 'ELEVATION'), help='Repeat for each yaw and elevation offset in degrees.')
    cameras.add_argument('--omniview', type=int, nargs='?', const=8, metavar='COUNT',
                         help='Omniview VNST camera ring evenly spaced around 360 degrees (default: 8 cameras, Tollec & Navarro 2024).')
    parser.add_argument('--omniview-elevations', type=float, nargs='+', default=[0.], metavar='DEG',
                        help='Elevation ring(s) in degrees for --omniview (default: 0).')
    parser.add_argument('--view-group', dest='view_groups', action='append', nargs='+', type=int, metavar='INDEX',
                        help='Repeat for each group of zero-based camera indices. Fit one group per update, '
                             'cycling from the first group at each octave. Snapshots score all cameras.')
    parser.add_argument('--octaves', type=int, choices=(1,2,3), default=2)
    cameras.add_argument('--training-camera-profile', type=Path, help=argparse.SUPPRESS)
    units = parser.add_mutually_exclusive_group()
    units.add_argument('--cnn-octave-patch', type=int, metavar='CELLS',
                       help='Apply the two training octave artwork sizes and local displacement bound to a native scene.')
    units.add_argument('--training-patch-units', action='store_true',
                        help='On a square training patch, use the CNN octave artwork sizes and fixed input-cell bound.')
    parser.add_argument('--patch-depth-samples', action='store_true',
                        help='With --training-patch-units, sample each ray once per cell along a patch side '
                             'at each octave (e.g. 64 and 128), matching the paired CNN cameras.')
    parser.add_argument('--iterations', type=int, default=20,
                        help='Updates on each octave or just the fine octave with --coarse-iterations (default: 20)')
    parser.add_argument('--coarse-iterations', type=int, help='Updates per coarser octave, including when --iterations is zero')
    parser.add_argument('--cuts', type=int, nargs='*', default=[],
                        help='Save native fields at these fine update counts. Zero captures the starting control. '
                             'The final update is always saved.')
    parser.add_argument('--learning-rate', type=float, default=2.)
    parser.add_argument('--maximum-cells', type=float, default=4.)
    parser.add_argument('--minimum-scale', type=float, default=0.)
    parser.add_argument('--maximum-scale', type=float, default=2.)
    parser.add_argument('--artifact-gib', type=float, default=.75)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.style_size is None:
        args.style_size = 128
    if not float(np.finfo(np.float32).smallest_subnormal) <= args.normalization <= float(np.finfo(np.float32).max):
        parser.error('Density normalization must be positive and within the finite float32 range')
    if len(set(args.layers)) != len(args.layers):
        parser.error('Use each VGG19 layer once')
    if args.target_fraction is not None and (not math.isfinite(args.target_fraction) or args.target_fraction <= 0):
        parser.error('Choose a finite positive --target-fraction')
    if args.ruler_chain is not None and args.motif_fraction is None:
        parser.error('--ruler-chain requires --motif-fraction with a measure-motif report')
    if args.motif_fraction is not None:
        try:
            ArtworkRepeat.parse(args.motif_fraction[0])
            motif_target(args.motif_fraction[1], args.ruler_chain)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    if args.omniview is not None:
        try:
            args.views = omniview_poses(args.omniview, args.omniview_elevations)
        except ValueError as error:
            parser.error(str(error))
    angles = [angle for view in args.views for angle in view] if args.views else args.yaws
    try:
        octave_iterations(args.octaves, args.iterations, args.coarse_iterations)
        projection_optics(args.loss_absorption, args.octave_opacity)
        view_groups(args.view_groups, len(args.views or args.yaws))
    except ValueError as error:
        parser.error(str(error))
    if (not all(map(math.isfinite, [*angles, args.learning_rate, args.maximum_cells, args.minimum_scale,
                                    args.maximum_scale, args.artifact_gib]))
            or min(args.learning_rate,args.maximum_cells,args.artifact_gib) <= 0
            or not 0 <= args.minimum_scale <= 1 <= args.maximum_scale or args.minimum_scale == args.maximum_scale
            or not 32 <= args.style_size <= 2048
            or any(not 0 <= step <= args.iterations for step in args.cuts)
            or (args.mode=='density' and args.transport!='linear')
            or (args.mode=='displacement' and args.minimum_scale != 0)):
        parser.error('Finite camera, positive budgets and compatible control settings required')
    args.cuts = sorted(set([*args.cuts,args.iterations]))
    if args.worker:
        torch.set_num_threads(8)
        torch.set_num_interop_threads(1)
        run(args)
        return
    from neural_flow_style.runtime.execution import launch_worker
    owner = args.output.with_name(args.output.name + '-owner')
    command = [sys.executable, '-m', 'neural_flow_style.optimization.enst_view_fit', *sys.argv[1:], '--worker']
    env_extra = {'CUBLAS_WORKSPACE_CONFIG': DETERMINISTIC_WORKSPACE} if args.deterministic else None
    launch_worker(command, owner, timeout=14400, cpu_cores=8, env_extra=env_extra, threads=None)


if __name__ == '__main__':
    main()
