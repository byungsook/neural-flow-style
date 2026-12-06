"""Compare grid density scaling and fixed-position LNST attributes with one objective.

This experiment shares ENST's TorchVision VGG19, projection and style target.
It retains LNST's signed additive multi-kernel controls and reconstruction.
The default fits independent frames. Time-linked fits use grid EMA and Gaussian
particle-update smoothing by ID. Final scattering rendering is a separate stage.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from neural_flow_style.data.billowy_trajectory import BillowyTrajectory
from neural_flow_style.data.cache import load_array
from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.data.provenance import verify_generation
from neural_flow_style.diagnostics.examples import admit_owner
from neural_flow_style.features.enst import DEFAULT_LAYERS, ENSTStyleLoss, ENSTVGG19, convolution_keys
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.enst import modulate_density
from neural_flow_style.optimization.enst_training import (
    GIB, configure_torch, device_identity, read_style, source_identity, storage_admit,
)
from neural_flow_style.optimization.lnst import reconstruct
from neural_flow_style.particles.cache import read_cache
from neural_flow_style.paths import PACKAGE_ROOT, RESOURCE_ROOT, ROOT
from neural_flow_style.rendering.enst import ENSTRenderer


def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def admit_pair(origin, metadata, frames, shape):
    if (not isinstance(origin, dict) or not origin.get('report_sha256') or not origin.get('owner_sha256')
            or metadata.get('simulation_provenance_verified') is not True
            or metadata.get('simulation', {}).get('eulerian') != origin
            or metadata.get('density_units') != 'normalized-kernel-attribute'
            or metadata.get('resolution') != list(shape)):
        raise ValueError('Particle and Eulerian inputs must have the same certified simulation and native grid')
    actual = [entry['frame'] for entry in metadata['frames']]
    if any(frame not in actual for frame in frames) or len(actual) != len(set(actual)):
        raise ValueError('Requested common particle frames are missing or duplicated')
    trajectory = metadata['simulation'].get('resimulated_frame_range')
    if not trajectory or trajectory[0] != 0 or max(frames) >= trajectory[1]:
        raise ValueError('Particle preparation must preserve the complete trajectory from frame0')


def octave_shapes(shape, octaves):
    divisor = math.gcd(*shape)
    if octaves not in (1, 2, 3) or min(shape) < 4:
        raise ValueError('One, two or three nondegenerate density octaves required')
    multipliers = [divisor]
    if octaves >= 2:
        multipliers.insert(0, max(2, divisor // 2))
    if octaves == 3:
        # Integer multiples of the reduced aspect ratio keep particle cells isotropic.
        minimum = math.ceil(2 / (min(shape) // divisor))
        quarter = max(minimum, divisor // 4)
        if not quarter < multipliers[0] < divisor:
            raise ValueError('Three distinct isotropic octaves require a grid below the half-resolution level')
        multipliers.insert(0, quarter)
    return [tuple(size // divisor * multiple for size in shape) for multiple in multipliers]


def particle_geometry(metadata, shape):
    result = dict(metadata)
    result['resolution'] = list(shape)
    factor = min(shape) / min(metadata['resolution'])
    result['neighbors'] = max(1, math.ceil(metadata['neighbors'] * factor))
    return result


def density_field(kind, source, frame, control, metadata, shape, smoothing, particle_control='additive'):
    if kind == 'grid':
        level = source if tuple(source.shape[2:]) == tuple(shape) else F.interpolate(
            source, size=shape, mode='trilinear', align_corners=False)
        return modulate_density(level, control, minimum=0., maximum=2.)
    if kind != 'particle':
        raise ValueError('Grid or particle density controls required')
    if particle_control == 'bounded-gain':
        # Carry the signed kernel corrections with one multiplier for each particle.
        frame = {**frame, 'density': frame['density'] * control.clamp(0., 2.)}
        control = torch.zeros_like(frame['density'])
    return reconstruct(frame, control, 'density', particle_geometry(metadata, shape),
                       smoothing=smoothing, support=4., kernel_scale=metadata['simulation']['kernel_scale'])


def initial_particle_control(frame, policy):
    density = frame['density']
    return torch.ones_like(density[:, :1]) if policy == 'bounded-gain' else torch.zeros_like(density)


def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def optimize(loss_function, control, steps, learning_rate, *, warmups=1, project=None):
    """Warm the actual path without updates, then time the declared Adam steps."""
    variable = torch.nn.Parameter(control.detach().clone())
    for _ in range(warmups):
        value = loss_function(variable)
        torch.autograd.grad(value, variable)
    optimizer = torch.optim.Adam([variable], lr=learning_rate)
    synchronize(variable.device)
    began = time.perf_counter()
    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        value = loss_function(variable)
        if not bool(torch.isfinite(value)):
            raise ValueError('Nonfinite common density objective')
        value.backward()
        if variable.grad is None or not bool(torch.isfinite(variable.grad).all()):
            raise ValueError('Missing or nonfinite common density derivative')
        optimizer.step()
        if project is not None:
            with torch.no_grad():
                project(variable)
        losses.append(float(value.detach()))
    synchronize(variable.device)
    elapsed = time.perf_counter() - began
    return variable.detach(), dict(steps=steps, learning_rate=learning_rate, warmups=warmups,
                                  optimization_seconds=elapsed, losses_before_updates=losses)


def qualify(model, style, layers, scene, smoothing, particle_control='additive'):
    """Independent Float64 differences through both actual control paths."""
    model = model.double()
    objective = ENSTStyleLoss(model, style.double(), layers).double()
    generator = torch.Generator().manual_seed(819)
    source = .1 + .6 * torch.rand((1, 1, 6, 9, 6), dtype=torch.float64, generator=generator)
    frame = dict(positions=torch.tensor([[.34, .43, .46], [.62, .57, .53], [.48, .63, .34]], dtype=torch.float64),
                 density=torch.tensor([[.5, .11], [.7, .07], [.6, .14]], dtype=torch.float64))
    metadata = dict(domain=[6., 9., 6.], resolution=[6, 9, 6], radius=.5, neighbors=1,
                    rest_density=1000., simulation=dict(kernel_scale=2.))
    renderer = ENSTRenderer((6, 9, 6), scene['extent_xyz'], scene['camera'], aspect=2 / 3,
                            resolution_hw=(24, 16), dtype=torch.float64)
    result = {}
    for kind in ('grid', 'particle'):
        base = torch.ones_like(source) if kind == 'grid' else initial_particle_control(frame, particle_control)
        shape = base.shape
        offset = .1 if kind == 'grid' or particle_control == 'bounded-gain' else .13
        control = (base + offset + .03 * torch.rand(shape, dtype=torch.float64, generator=generator)).requires_grad_()
        direction = torch.randn(shape, dtype=torch.float64, generator=generator)
        direction /= direction.norm()

        def loss(value):
            field = density_field(kind, source, frame, value, metadata, source.shape[2:], smoothing, particle_control)
            return objective(renderer(field).expand(-1, 3, -1, -1))

        gradient, = torch.autograd.grad(loss(control), control)
        if not bool(torch.isfinite(gradient).all()) or float(gradient.norm()) == 0:
            raise ValueError('Finite nonzero density-control derivative required for qualification')
        derivative = float((gradient * direction).sum())
        ladder = []
        for epsilon in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6):
            with torch.no_grad():
                difference = float((loss(control + epsilon * direction) - loss(control - epsilon * direction)) / (2 * epsilon))
            ladder.append(dict(epsilon=epsilon, autograd=derivative, finite_difference=difference,
                               absolute_error=abs(difference - derivative),
                               relative_error=abs(difference - derivative) / max(abs(derivative), abs(difference), 1e-12)))
        if not any(row['relative_error'] < 2e-4 or row['absolute_error'] < 1e-7 for row in ladder):
            raise ValueError(f'Independent {kind} density control/renderer/VGG derivative failed: {ladder}')
        result[kind] = dict(passed=True, ladder=ladder)
    return result


def save_array(path, values, name):
    pending = path.with_name('.' + path.stem + '.pending.npz')
    np.savez_compressed(pending, **{name: values})
    with np.load(pending, allow_pickle=False) as disk:
        if not np.array_equal(disk[name], values):
            raise ValueError('Comparison payload did not roundtrip exactly')
    pending.replace(path)
    return dict(path=path.name, sha256=digest(path))


def fit_independent(args, kind, density, frame, metadata, shapes, renderers, objective):
    control = None
    stages = []
    policy = getattr(args, 'particle_control', 'additive')
    for shape in shapes:
        if control is None:
            control = (torch.ones((1, 1, *shape), device=density.device) if kind == 'grid'
                       else initial_particle_control(frame, policy))
        elif kind == 'grid':
            control = F.interpolate(control, size=shape, mode='trilinear', align_corners=False)

        def loss(value, shape=shape):
            field = density_field(kind, density, frame, value, metadata, shape, args.particle_smoothing,
                                  policy)
            return objective(renderers[shape](field).expand(-1, 3, -1, -1))

        control, stage = optimize(loss, control, args.iterations,
            args.grid_learning_rate if kind == 'grid' else args.particle_learning_rate, warmups=args.warmups,
            project=(lambda value: value.clamp_(0, 2)) if kind == 'grid' or policy == 'bounded-gain' else None)
        stages.append(dict(shape_zyx=list(shape), **stage))
    return control, stages


def execute(args, report):
    configure_torch(257)
    began = time.perf_counter()
    linked = getattr(args, 'temporal_policy', 'independent') == 'linked'
    generation_kind = getattr(args, 'generation_kind', 'smoke-gun')
    particle_control = getattr(args, 'particle_control', 'additive')
    trajectory = BillowyTrajectory(args.generation) if generation_kind == 'billowy' else None
    cache = trajectory.cache if trajectory is not None else DensityFrames(args.grid_cache)
    if trajectory is not None and args.grid_cache.resolve() != cache.directory:
        raise ValueError('Use the density cache of the admitted billowy trajectory')
    metadata, arrays = read_cache(args.particle_cache)
    frames = tuple(range(args.start, args.start + args.frames))
    if not frames or set(frames) - set(cache.frames):
        raise ValueError('Requested common Eulerian frames are missing')
    origin = (trajectory.identity if trajectory is not None else
              verify_generation(args.generation, args.generation / 'raw', args.start, args.frames))
    admit_pair(origin, metadata, frames, cache.shape_zyx)
    if trajectory is None and cache.identity['origin'] != origin:
        raise ValueError('Eulerian cache belongs to a different source simulation')
    producer = json.loads((args.particle_cache.parent / 'report.json').read_text())
    admit_owner(json.loads((args.particle_cache.parent / 'owner.json').read_text()), True)
    if (producer.get('passed') is not True or producer.get('identity') != metadata['simulation']
            or producer.get('cache_manifest_sha256') != digest(args.particle_cache / 'manifest.json')):
        raise ValueError('Successful particle preparation producer for this cache required')
    if producer.get('kind') == 'lnst-owned-particle-segments-v1':
        from neural_flow_style.simulation.resimulation_chunks import verify_chain
        verify_chain(args.particle_cache.parent, producer)
    modules = ('optimization.enst_density_comparison', 'optimization.lnst', 'particles.reconstruction',
               'particles.cache', 'data.provenance', 'data.cache', 'simulation.generate', 'simulation.build',
               'recipes.catalog', 'diagnostics.examples')
    if trajectory is not None:
        modules += ('data.billowy_trajectory', 'simulation.resimulation')
    if linked:
        modules += ('optimization.enst_density_sequence', 'particles.attributes')
    source = source_identity() | {name: digest(PACKAGE_ROOT / Path(name.replace('.', '/')).with_suffix('.py'))
                                  for name in modules}
    bindings = {str(path.resolve()): digest(path) for path in (
        args.style, args.model / 'model.json', args.model / 'features.pt', args.scene,
        args.particle_cache / 'manifest.json', args.particle_cache.parent / 'report.json',
        args.particle_cache.parent / 'owner.json')}
    scene = json.loads(args.scene.read_text())
    film = scene['presets']['preview']
    aspect = film['width'] / film['height']
    shapes = octave_shapes(cache.shape_zyx, args.octaves)
    rows_by_frame = {entry['frame']: array for entry, array in zip(metadata['frames'], arrays)}
    report['input_admission_seconds'] = time.perf_counter() - began
    before = time.perf_counter()
    model = ENSTVGG19(args.model)
    style = read_style(args.style, args.style_size, 'cpu', args.style_grayscale)
    report['model_load_seconds'] = time.perf_counter() - before
    before = time.perf_counter()
    report['CPU_float64_derivatives'] = qualify(model, style, args.layers, scene, args.particle_smoothing, particle_control)
    report['qualification_seconds'] = time.perf_counter() - before
    before = time.perf_counter()
    device = torch.device(args.device)
    execution = device_identity(device)
    model = model.float().to(device)
    objective = ENSTStyleLoss(model, style.to(device), args.layers).to(device)
    renderers = {shape: ENSTRenderer(shape, scene['extent_xyz'], scene['camera'], aspect=aspect, device=device)
                 for shape in shapes}
    synchronize(device)
    report['model_target_renderer_setup_seconds'] = time.perf_counter() - before
    configuration = {name: getattr(args, name) for name in ('start', 'frames', 'iterations', 'octaves', 'style_size',
                     'style_grayscale', 'layers', 'grid_learning_rate', 'particle_learning_rate',
                     'particle_smoothing', 'warmups', 'timing_repetitions')}
    configuration.update(octave_shapes_zyx=[list(shape) for shape in shapes], temporal_rule='none for both',
                         film_aspect=aspect, renderers=[renderer.specification for renderer in renderers.values()],
                         grid_control='Multiplicative density scale clamped0..2; initialized1',
                         particle_control='Existing LNST signed multi-kernel attributes plus delta clamped-1..1; initialized0; fixed positions',
                         particle_kernel_scale=metadata['simulation']['kernel_scale'],
                         loss='Equal mean of common TorchVision VGG19 channel-Gram MSE layers, style only',
                         opacity='0.1 per minimum cell; fixed style size; 2x feature images; existing black-excluding CDF',
                         optimizer='Adam; moments reset per octave; grid scale interpolated, particle deltas retained',
                         timing_scope='Warm synchronized optimization only; validation, setup, input transfers, final evaluation and export separate')
    if trajectory is not None:
        configuration['generation_kind'] = generation_kind
    if particle_control == 'bounded-gain':
        configuration.update(
            particle_control='One multiplier in [0,2] for each particle and all its signed kernels; initialized1; fixed positions',
            optimizer='Adam; moments reset per octave; grid scale interpolated, particle gains retained')
    if linked:
        configuration.update(temporal_rule='Alternating grid gain EMA and Gaussian Adam updates by particle ID',
                             grid_ema_alpha=args.grid_ema_alpha, particle_window_sigma=args.particle_window_sigma,
                             timing_scope='Whole sequence timings include both temporal methods. Individual frame '
                                          'timings exclude the shared particle filter.')
    identity = dict(source=source, bindings=bindings, cache=cache.identity,
                    particle_manifest_sha256=bindings[str((args.particle_cache / 'manifest.json').resolve())],
                    configuration=configuration, execution=execution,
                    particle_preprocessing=dict(elapsed_seconds=producer.get('elapsed_seconds'), device=producer.get('device'),
                        resimulated_frames=producer.get('resimulated_frames', producer['frames']), saved_frames=producer['frames'],
                        scope='Observed full preparation of its stated trajectory and saved window; not isolated per-frame or kernel latency'))
    write_json(args.output / 'identity.json', identity)
    saved = {kind: [] for kind in ('grid', 'particle-source', 'particle')}
    for kind in (*saved, 'controls'):
        (args.output / kind).mkdir()
    coupled = {}
    if linked:
        from neural_flow_style.optimization.enst_density_sequence import solve

        def load_mac(frame):
            if trajectory is not None:
                return trajectory.load_mac(frame)
            path = args.generation / 'raw/v' / f'{frame:03d}.npz'
            expected = cache.entries[frame]['raw_sha256']['velocity']
            if digest(path) != expected:
                raise ValueError('Smoke-gun MAC interval differs from the certified source')
            return load_array(path, (*cache.shape_zyx, 3))[None], [.5]

        coupled, report['sequence_optimization'] = solve(args, cache, frames, rows_by_frame, metadata, shapes,
                                                         renderers, objective, load_mac)
    results = []
    for number in frames:
        original = cache.load(number)
        if trajectory is None:
            raw = load_array(args.generation / 'raw/d' / f'{number:03d}.npz', cache.shape_zyx)
            if not np.array_equal(original, raw[:, ::-1][None]):
                raise ValueError('Common grid density does not match its source simulation values')
        before = time.perf_counter()
        density = torch.from_numpy(original.copy())[None].to(device)
        if not bool((density > 0).any()):
            raise ValueError('An occupied common source frame is required')
        array = rows_by_frame[number]
        frame = {name: torch.from_numpy(value).to(device) for name, value in array.items()}
        positions_before = frame['positions'].clone()
        synchronize(device)
        upload = time.perf_counter() - before
        before = time.perf_counter()
        with torch.no_grad():
            particle_initial = initial_particle_control(frame, particle_control)
            particle_source = density_field('particle', density, frame, particle_initial, metadata,
                                            cache.shape_zyx, args.particle_smoothing, particle_control)
            source_scores = {kind: float(objective(renderers[shapes[-1]](value).expand(-1, 3, -1, -1)))
                             for kind, value in (('grid', density), ('particle', particle_source))}
            conversion_ratio = float(particle_source.double().sum() / density.double().sum())
            conversion_rmse = float(((particle_source - density).double().square().sum()
                                     / density.double().square().sum()).sqrt())
        synchronize(device)
        reference_seconds = time.perf_counter() - before
        before = time.perf_counter()
        storage_admit(args.output, additional=particle_source.numel() * particle_source.element_size() + 1024**2,
                      cap=args.artifact_mib * 1024**2)
        source_payload = save_array(args.output / 'particle-source' / f'{number:03d}.npz',
                                    particle_source.cpu().numpy()[0], 'density')
        saved['particle-source'].append(dict(frame=number, **source_payload))
        record = dict(frame=number, source_upload_seconds=upload, source_scores=source_scores,
                      source_reference_evaluation_seconds=reference_seconds,
                      source_reference_export_seconds=time.perf_counter() - before,
                      particle_source_density_over_grid=conversion_ratio, particle_source_relative_RMSE=conversion_rmse,
                      source_particle_count=len(array['ids']), repetitions=[])
        for repetition in range(args.timing_repetitions):
            order = ('grid', 'particle') if (number + repetition) % 2 == 0 else ('particle', 'grid')
            for kind in order:
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)
                if linked:
                    control, stages = coupled.pop((number, repetition, kind))
                    control = control.to(device)
                else:
                    control, stages = fit_independent(args, kind, density, frame, metadata, shapes, renderers, objective)
                before = time.perf_counter()
                with torch.no_grad():
                    result = density_field(kind, density, frame, control, metadata, shapes[-1], args.particle_smoothing,
                                           particle_control)
                    score = float(objective(renderers[shapes[-1]](result).expand(-1, 3, -1, -1)))
                    mass = float(result.double().sum() / density.double().sum())
                synchronize(device)
                evaluation_seconds = time.perf_counter() - before
                before = time.perf_counter()
                if repetition == 0:
                    field = result.cpu().numpy()[0]
                    values = control.cpu().numpy()
                    storage_admit(args.output, additional=field.nbytes + values.nbytes + 2 * 1024**2,
                                  cap=args.artifact_mib * 1024**2)
                    item = save_array(args.output / kind / f'{number:03d}.npz', field, 'density')
                    saved[kind].append(dict(frame=number, **item))
                    save_array(args.output / 'controls' / f'{kind}-{number:03d}.npz', values, 'control')
                export_seconds = time.perf_counter() - before
                record['repetitions'].append(dict(repetition=repetition, method=kind, stages=stages,
                    optimization_seconds=sum(stage['optimization_seconds'] for stage in stages),
                    final_evaluation_seconds=evaluation_seconds, first_repetition_export_seconds=export_seconds,
                    result_style=score, density_sum_over_grid_source=mass,
                    peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' and not linked else None))
                if not torch.equal(positions_before, frame['positions']):
                    raise ValueError('Fixed particle positions changed during density optimization')
        record['timing_summary'] = {}
        for kind in ('grid', 'particle'):
            values = [row['optimization_seconds'] for row in record['repetitions'] if row['method'] == kind]
            record['timing_summary'][kind] = dict(observations=len(values), seconds=values,
                median_seconds=float(np.median(values)), mean_seconds=float(np.mean(values)),
                sample_std_seconds=float(np.std(values, ddof=1)) if len(values) > 1 else None)
        results.append(record)
        (args.output / 'progress.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    cache.verify()
    for path, expected in bindings.items():
        if digest(Path(path)) != expected:
            raise ValueError('Comparison input changed during optimization')
    for name, expected in source.items():
        if digest(PACKAGE_ROOT / Path(name.replace('.', '/')).with_suffix('.py')) != expected:
            raise ValueError('Comparison numerical source changed')
    if trajectory is not None:
        trajectory.verify()
    elif origin != verify_generation(args.generation, args.generation / 'raw', args.start, args.frames):
        raise ValueError('Common simulation provenance changed')
    for kind, rows in saved.items():
        write_json(args.output / kind / 'manifest.json', dict(schema_version=1, complete=True,
            grid_xyz=list(reversed(cache.shape_zyx)), frame_start=args.start, frame_count=len(rows),
            cache=cache.identity, saved=rows, comparison_role=kind))
    report.update(complete=True, passed=True, identity=identity, results=results,
                  scope=('Executed time-linked common-objective comparison. Whole-sequence timings and shared costs are in sequence_optimization.' if linked else
                         'Executed matched density-control experiment with explicit control/reconstruction differences and no temporal smoothing. Not historical LNST TF-Slim parity, a quality-matched speedup, final scattering or full-paper acceptance.'))


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ('grid-cache', 'particle-cache', 'generation', 'model', 'style', 'output'):
        result.add_argument('--' + name, type=Path, required=True)
    result.add_argument('--generation-kind', choices=('smoke-gun', 'billowy'), default='smoke-gun')
    result.add_argument('--scene', type=Path, default=RESOURCE_ROOT / 'configs/enst-smoke-perspective-v1.json')
    result.add_argument('--start', type=int, default=64)
    result.add_argument('--frames', type=int, default=8)
    result.add_argument('--iterations', type=int, default=20)
    result.add_argument('--octaves', type=int, choices=(1, 2, 3), default=2)
    result.add_argument('--style-size', type=int, default=256)
    result.add_argument('--style-grayscale', action='store_true')
    result.add_argument('--layers', nargs='+', choices=tuple(name for name, _, _ in convolution_keys()), default=DEFAULT_LAYERS)
    result.add_argument('--grid-learning-rate', type=float, default=.2)
    result.add_argument('--particle-learning-rate', type=float, default=.1)
    result.add_argument('--particle-control', choices=('additive', 'bounded-gain'), default='additive')
    result.add_argument('--temporal-policy', choices=('independent', 'linked'), default='independent')
    result.add_argument('--grid-ema-alpha', type=float,
                        help='Linked grid EMA weight of the advected neighbor (default 0.5)')
    result.add_argument('--particle-window-sigma', type=float,
                        help='Linked Gaussian window in frames on matching particle IDs (default 3)')
    result.add_argument('--particle-smoothing', type=float, default=3.)
    result.add_argument('--warmups', type=int, default=1)
    result.add_argument('--timing-repetitions', type=int, default=3)
    result.add_argument('--artifact-mib', type=int, default=768)
    result.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    result.add_argument('--budget-seconds', type=int, default=7200)
    result.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    return result


def main():
    command = parser()
    args = command.parse_args()
    if args.temporal_policy == 'independent' and (args.grid_ema_alpha is not None or args.particle_window_sigma is not None):
        command.error('Choose --temporal-policy linked for temporal smoothing parameters')
    if args.temporal_policy == 'linked':
        args.grid_ema_alpha = .5 if args.grid_ema_alpha is None else args.grid_ema_alpha
        args.particle_window_sigma = 3. if args.particle_window_sigma is None else args.particle_window_sigma
        if not (0 <= args.grid_ema_alpha <= 1 and math.isfinite(args.particle_window_sigma) and args.particle_window_sigma >= 0):
            command.error('Grid EMA alpha in [0,1] and finite nonnegative particle sigma required')
    if (args.start < 0 or args.frames < 1 or args.start + args.frames > 120 or args.iterations < 1
            or args.style_size < 32 or args.warmups < 1 or args.timing_repetitions < 1
            or len(set(args.layers)) != len(args.layers) or args.artifact_mib < 32
            or not all(math.isfinite(value) and value > 0 for value in (
                args.grid_learning_rate, args.particle_learning_rate, args.budget_seconds))
            or not math.isfinite(args.particle_smoothing) or args.particle_smoothing < 0
            or not args.output.resolve().is_relative_to(ROOT / 'outputs')):
        command.error('Valid common frame/budget/style controls and a fresh ignored outputs directory required')
    if not args.worker:
        from neural_flow_style.runtime.linux import run_job

        args.output.mkdir(parents=True, exist_ok=False)
        worker = [sys.executable, '-m', 'neural_flow_style.optimization.enst_density_comparison', *sys.argv[1:], '--worker']
        write_json(args.output / 'command.json', worker)
        owner = run_job(worker, args.output / 'run.log', args.budget_seconds, None, 8 * GIB, ROOT, cpu_cores=8)
        write_json(args.output / 'owner.json', owner)
        admit_owner(owner, True)
        return
    torch.set_num_threads(8)
    report = dict(schema_version=1, complete=False, passed=False)
    began = time.perf_counter()
    try:
        execute(args, report)
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter() - began
        write_json(args.output / 'report.json', report)
        print(json.dumps({key: report[key] for key in ('complete', 'passed', 'elapsed_seconds', 'error') if key in report}), flush=True)


if __name__ == '__main__':
    main()
