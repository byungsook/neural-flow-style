"""LNST particle resimulation from certified native Eulerian smoke output."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from neural_flow_style.data.billowy_trajectory import BillowyTrajectory
from neural_flow_style.data.cache import center_public_velocity, load_array
from neural_flow_style.data.provenance import verify_generation
from neural_flow_style.features.export import digest
from neural_flow_style.particles.cache import write_cache
from neural_flow_style.particles.reconstruction import particle_to_grid, weighted_particle_to_grid
from neural_flow_style.particles.sampling import advect_particles, grid_to_particles
from neural_flow_style.paths import PACKAGE_ROOT


def retained_frames(frames, start, stop):
    """Filter saved frames while consuming the complete simulation trajectory."""
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop:
        raise ValueError('Nonempty nonnegative saved frame interval required')
    for number, frame in frames:
        if start <= number < stop:
            yield frame


def admit_frame_storage(output, frame, maximum_bytes):
    """Reserve space for an uncompressed frame before cache serialization."""
    output = Path(output)
    estimate = sum(value.nbytes for value in frame.values()) + 1024 ** 2
    used = sum(path.stat().st_size for path in output.rglob('*') if path.is_file())
    if ((maximum_bytes is not None and used + estimate > maximum_bytes)
            or shutil.disk_usage(output).free - estimate < 2 * 1024 ** 3):
        raise RuntimeError('Particle cache artifact allowance or 2 GiB disk reserve exceeded')


def seed_particles(density, bounds, threshold):
    shape = density.shape[2:]
    cells = torch.nonzero(density[0, 0] > threshold)
    positions = (cells.to(density.dtype) + .5) / density.new_tensor(shape)
    positions[:, 1] = 1 - positions[:, 1]
    low, high = positions.new_tensor(bounds[0]), positions.new_tensor(bounds[1])
    return positions[((positions >= low) & (positions <= high)).all(-1)]


def kernel_attributes(field, positions, geometry, kernels, scale):
    residual, reconstruction = field, torch.zeros_like(field)
    attributes = []
    for index in range(kernels):
        attribute = grid_to_particles(residual, positions)
        estimate = weighted_particle_to_grid(positions[None], attribute[None],
            support=4 / scale ** index, **geometry)
        attributes.append(attribute)
        reconstruction = reconstruction + estimate
        residual = field - reconstruction
    return torch.cat(attributes, -1), reconstruction


def advance_billowy_particles(positions, mac, dt):
    """Integrate the recorded frozen MAC field for each Mantaflow step."""
    for native, duration in zip(mac, dt, strict=True):
        velocity = torch.from_numpy(center_public_velocity(native))[None].to(positions.device)
        # Scale before the RK stages so they use this substep's actual displacement.
        positions = advect_particles(positions, velocity * float(duration), timestep=1.)
    return positions


def execute(args, output, *, initial_state=None, boundary=None):
    started = time.perf_counter()
    stop = args.frame_start + args.frames
    save_start = getattr(args, 'save_start', None)
    save_stop = getattr(args, 'save_stop', None)
    save_start = args.frame_start if save_start is None else save_start
    save_stop = stop if save_stop is None else save_stop
    artifact_mib = getattr(args, 'artifact_mib', None)
    if (not args.frame_start <= save_start < save_stop <= stop
            or artifact_mib is not None and artifact_mib < 1):
        raise ValueError('Saved frame interval must lie within the resimulated trajectory; positive artifact cap required')
    maximum_bytes = None if artifact_mib is None else artifact_mib * 1024 ** 2
    billowy = getattr(args, 'generation_kind', 'smoke-gun') == 'billowy'
    trajectory = BillowyTrajectory(args.generation) if billowy else None
    source_names = ('simulation/resimulation.py', 'particles/sampling.py', 'particles/reconstruction.py', 'particles/cache.py')
    if trajectory is not None:
        if (args.frame_start != 0) != (initial_state is not None) or stop > len(trajectory.cache.frames):
            raise ValueError('Resample the billowy trajectory from initialization through the requested interval')
        before = trajectory.identity
        shape = trajectory.cache.shape_zyx
        bounds = ((0., 0., 0.), (1., 1., 1.))
        source_names += ('data/billowy_trajectory.py', 'data/cache.py')
    else:
        if initial_state is not None or boundary is not None:
            raise ValueError('Particle continuation requires the certified billowy flow')
        raw = args.generation.resolve() / 'raw'
        before = verify_generation(args.generation, raw, args.frame_start, args.frames)
        expected_raw = json.loads((args.generation / 'report.json').read_text())['saved']
        shape = (200, 300, 200)
        bounds = ((.38, .07, .08), (.62, .23, .32))
    sources = {name: digest(PACKAGE_ROOT / name) for name in source_names}
    history = []
    geometry = dict(domain=tuple(float(n) for n in shape), resolution=shape, radius=.5, neighbors=1, clip=False)

    def generate_frames():
        positions, ids, next_id = None, None, 0
        if initial_state is not None:
            positions = torch.from_numpy(initial_state['positions']).to(args.device)
            ids = torch.from_numpy(initial_state['ids']).to(args.device)
            next_id = initial_state['next_id']
        for number in range(args.frame_start, args.frame_start + args.frames):
            if trajectory is not None:
                field = torch.from_numpy(trajectory.cache.load(number))[None].to(args.device)
                hashes = dict(density=trajectory.cache.entries[number]['sha256'])
                substeps = 0
                if number:
                    mac, dt = trajectory.load_mac(number - 1)
                    with torch.no_grad():
                        positions = advance_billowy_particles(positions, mac, dt)
                    hashes['previous_velocity'] = trajectory.cache.entries[number - 1]['velocity_sha256']
                    substeps = len(dt)
            else:
                d_path, v_path = raw / 'd' / f'{number:03d}.npz', raw / 'v' / f'{number:03d}.npz'
                hashes = dict(density=digest(d_path), velocity=digest(v_path))
                if hashes != {name: expected_raw[number][key]['sha256'] for name, key in (('density', 'd'), ('velocity', 'v'))}:
                    raise ValueError('Resimulation input differs from the certified source frame')
                density = load_array(d_path, shape)
                field = torch.from_numpy(density[:, ::-1].copy())[None, None].to(args.device)
                velocity = torch.from_numpy(center_public_velocity(load_array(v_path, (*shape, 3))))[None].to(args.device)
            if positions is None:
                positions = seed_particles(field, bounds, 0.)
                ids = torch.arange(len(positions), device=args.device, dtype=torch.int64)
                next_id = len(positions)
            if trajectory is None:
                with torch.no_grad():
                    positions = advect_particles(positions, velocity)
            delta = torch.nn.Parameter(torch.zeros_like(positions))
            optimizer = torch.optim.Adam([delta], lr=args.lr)
            losses = []
            for step in range(args.steps):
                optimizer.zero_grad(set_to_none=True)
                occupancy = particle_to_grid((positions + delta)[None], **geometry) / 1000.
                pressure = torch.where(occupancy > 0, occupancy - 1, 0.)
                loss = pressure.square().mean()
                loss.backward()
                if delta.grad is None or not torch.isfinite(delta.grad).all():
                    raise ValueError('Nonfinite particle redistribution derivative')
                optimizer.step()
                losses.append(float(loss.detach()))
            with torch.no_grad():
                positions = (positions + delta).detach()
                _, reconstructed = kernel_attributes(field, positions, geometry, args.kernels, args.kernel_scale)
                extra = seed_particles(field - reconstructed, bounds, args.threshold)
                if len(extra):
                    positions = torch.cat((positions, extra))
                    ids = torch.cat((ids, torch.arange(next_id, next_id + len(extra), device=ids.device)))
                    next_id += len(extra)
                attribute, reconstructed = kernel_attributes(field, positions, geometry, args.kernels, args.kernel_scale)
                frame = dict(positions=positions.cpu().numpy().astype(np.float32), ids=ids.cpu().numpy(),
                    density=attribute.cpu().numpy().astype(np.float32))
                if boundary is not None and number == stop - 1:
                    # The Adam and displacement are local to one frame. Only these values cross the boundary.
                    from neural_flow_style.simulation.resimulation_chunks import state_identity
                    boundary.update(state_identity(number, positions.cpu().numpy(), ids.cpu().numpy(), next_id))
                row = dict(frame=number, particles=len(ids), new_particles=len(extra), pressure_losses=losses,
                    density_mse=float((reconstructed - field).square().mean()), raw_sha256=hashes)
                if trajectory is not None:
                    row['advection_substeps'] = substeps
                history.append(row)
                (output / 'progress.json').write_text(json.dumps(history, indent=2) + '\n')
                print(json.dumps({k: row[k] for k in ('frame', 'particles', 'new_particles', 'density_mse')}), flush=True)
            if trajectory is None and (digest(d_path) != hashes['density'] or digest(v_path) != hashes['velocity']):
                raise ValueError('Native source frame changed during resimulation')
            yield number, frame
        if any(digest(PACKAGE_ROOT / name) != sha for name, sha in sources.items()):
            raise ValueError('Resimulation source changed during execution')
        if trajectory is not None:
            trajectory.verify()
        elif before != verify_generation(args.generation, raw, args.frame_start, args.frames):
            raise ValueError('Eulerian simulation provenance changed')
    def saved_frames():
        for frame in retained_frames(generate_frames(), save_start, save_stop):
            admit_frame_storage(output, frame, maximum_bytes)
            yield frame

    manifest = write_cache(output / 'cache', saved_frames(), domain=geometry['domain'], resolution=shape,
        radius=.5, neighbors=1, input_kind='simulation', density_units='normalized-kernel-attribute',
        description='Native Eulerian smoke -> historical LNST RK stages, pressure redistribution and multi-kernel sampling',
        frame_numbers=list(range(save_start, save_stop)))
    manifest.update(simulation_provenance_verified=True, simulation=dict(eulerian=before,
        steps=args.steps, lr=args.lr, kernels=args.kernels, kernel_scale=args.kernel_scale,
        threshold=args.threshold, sources=sources,
        resimulated_frame_range=[args.frame_start, stop], saved_frame_range=[save_start, save_stop],
        scope='Torch LNST resimulation adaptation; native Eulerian flow, no legacy d_low down/up filter equivalence'))
    if trajectory is not None:
        manifest['simulation']['scope'] = ('Torch LNST resampling from the full billowy MAC trajectory; '
                                           'normalized centered velocity and actual-dt RK stages')
    (output / 'cache/manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return dict(complete=True, passed=True, cache=str(output / 'cache'), frames=len(manifest['frames']),
                cache_manifest_sha256=digest(output / 'cache/manifest.json'),
                resimulated_frames=len(history), artifact_cap_bytes=maximum_bytes, disk_reserve_bytes=2 * 1024 ** 3,
                elapsed_seconds=time.perf_counter() - started, device=str(args.device), torch=str(torch.__version__),
                peak_cuda_bytes=torch.cuda.max_memory_allocated() if torch.device(args.device).type == 'cuda' else None,
                particle_counts=[row['particles'] for row in history], history=history, identity=manifest['simulation'])
