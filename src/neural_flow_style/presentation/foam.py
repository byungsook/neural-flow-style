"""Matched water/foam calibration and independent final path-traced films."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from neural_flow_style.features.export import digest
from neural_flow_style.particles.cache import read_cache
from neural_flow_style.particles.foam import coverage_grid, fixed_surface, prepare_neighbors, srgb_image, texture_grid
from neural_flow_style.particles.foam_sampling import initial_groups, surface_weights
from neural_flow_style.validation.foam import source_identity


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def framing(renderer, domain, margin=.05):
    inverse = np.asarray(renderer.scene.sensors()[0].world_transform().inverse().matrix).reshape(4, 4)
    points = np.array([[x, y, z] for x in (0., domain[2]) for y in (0., domain[1]) for z in (0., domain[0])])
    camera = (np.column_stack((points, np.ones(len(points)))) @ inverse.T)[:, :3]
    half = np.tan(np.radians(renderer.config['camera']['fov'] / 2))
    uv = .5 + camera[:, :2] / camera[:, 2:] / (2 * half)
    if not (camera[:, 2] > 0).all() or not (uv >= margin).all() or not (uv <= 1 - margin).all():
        raise ValueError('The fixed camera must frame the full liquid domain with a margin')
    return {'domain_corners_uv': uv.tolist(), 'required_margin': margin}


def prepare(args, output):
    from neural_flow_style.rendering.foam import FoamRenderer, scene_config
    before = source_identity()
    manifest_hash = digest(args.cache / 'manifest.json')
    metadata, arrays = read_cache(args.cache)
    if len(metadata['domain']) != 3 or not metadata.get('simulation_provenance_verified'):
        raise ValueError('A verified 3D liquid simulation cache is required')
    indices = list(range(len(arrays)))[args.frame_start:args.frame_stop:args.frame_stride]
    if not indices:
        raise ValueError('Nonempty calibration selection required')
    ids = arrays[indices[0]]['ids']
    control_resolution = [max(2, value // 2) for value in metadata['resolution']]
    groups, group_count = initial_groups(arrays[0]['positions'], control_resolution)
    config = scene_config(metadata['domain'])
    rows = []
    for index in indices:
        source = arrays[index]
        if not np.array_equal(source['ids'], ids):
            raise ValueError('First foam experiment requires constant stable IDs without resampling')
        positions = torch.from_numpy(source['positions']).to(args.device)
        with torch.no_grad():
            density, mesh, closed = fixed_surface(positions, metadata, args.isovalue)
            zero = texture_grid(torch.zeros_like(density))
            full = texture_grid(coverage_grid(positions, positions.new_ones((len(ids), 1)), metadata, density))
            renderer = FoamRenderer(mesh, config, zero, film=(args.film_side,) * 2, device=args.device)
            guard = framing(renderer, metadata['domain'])
            water = renderer.mean(zero, spp=args.spp, seed=2027 + index)
            foam = renderer.mean(full, spp=args.spp, seed=2027 + index)
            pixels, xyz = renderer.first_hits()
        if not len(pixels):
            raise ValueError('Liquid must be visible from the shared camera')
        hit = xyz[:, ::-1] / np.asarray(metadata['domain'])
        prepared = prepare_neighbors(source['positions'], hit, pixels, metadata['radius'])
        sampled, sampling = surface_weights(source['positions'], hit, metadata, density.cpu().numpy(),
            device=args.device, groups=groups)
        prepared.update(sampled)
        path = output / f'frame-{index:03d}.npz'
        np.savez_compressed(path, **prepared, water=water, foam=foam)
        with np.load(path, allow_pickle=False) as stored:
            for name, expected in (prepared | {'water': water, 'foam': foam}).items():
                if not np.array_equal(stored[name], expected):
                    raise ValueError('Calibration readback differs')
        preview = torch.cat((srgb_image(torch.from_numpy(water)), srgb_image(torch.from_numpy(foam))), -1)
        Image.fromarray(np.rint(preview[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(output / f'frame-{index:03d}.png')
        rows.append({'source_index': index, 'path': path.name, 'sha256': digest(path),
            'cache_frame_sha256': metadata['frames'][index]['sha256'], 'positions_sha256': array_digest(source['positions']),
            'mesh': closed, 'topology_sha256': mesh['topology_sha256'], 'framing': guard,
            'visible_surface_pixels': len(pixels), 'sampling': sampling, 'water_radiance_sha256': array_digest(water),
            'full_foam_radiance_sha256': array_digest(foam), 'renderer': renderer.identity})
        print(json.dumps({'prepared_frame': index, 'particles': len(ids), 'surface_pixels': len(pixels)}), flush=True)
    if before != source_identity() or manifest_hash != digest(args.cache / 'manifest.json'):
        raise ValueError('Foam source changed during calibration')
    np.savez_compressed(output / 'ids.npz', ids=ids, groups=groups)
    return {'complete': True, 'passed': True, 'sources': before, 'cache': str(args.cache.resolve()),
        'cache_manifest_sha256': manifest_hash, 'ids_sha256': digest(output / 'ids.npz'),
        'metadata': {key: metadata[key] for key in ('domain', 'resolution', 'radius', 'neighbors', 'rest_density')},
        'configuration': config, 'isovalue': args.isovalue, 'film_side': args.film_side, 'spp': args.spp,
        'frames': rows, 'sampling': 'exact-surface-coverage',
        'control_groups': group_count, 'initial_control_resolution': control_resolution,
        'scope': 'Actual paired transparent/full-coverage films and frozen exact SPH/smoothing/trilinear first-hit coverage; one scalar per initial cell carried by its stable IDs; proxy has no full transport derivative'}


def save_film(prefix, radiance, exposure):
    import mitsuba as mi
    mi.Bitmap(radiance).write(str(prefix.with_suffix('.exr')))
    encoded = srgb_image(torch.from_numpy(radiance), exposure)[0].permute(1, 2, 0).numpy()
    picture = Image.fromarray(np.rint(encoded * 255).astype(np.uint8))
    picture.save(prefix.with_suffix('.png'))
    if not np.array_equal(radiance, np.asarray(mi.Bitmap(str(prefix.with_suffix('.exr'))))):
        raise ValueError('Foam linear master readback mismatch')
    if not np.array_equal(np.asarray(picture), np.asarray(Image.open(prefix.with_suffix('.png')))):
        raise ValueError('Foam encoded PNG readback mismatch')
    return picture, {suffix: digest(prefix.with_suffix(suffix)) for suffix in ('.exr', '.png')}


def save_movie(path, pictures):
    atlas = Image.new('RGB', (pictures[0].width, pictures[0].height * len(pictures)))
    for index, picture in enumerate(pictures):
        atlas.paste(picture, (0, index * picture.height))
    palette = atlas.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    quantized = [picture.quantize(palette=palette, dither=Image.Dither.NONE) for picture in pictures]
    quantized[0].save(path, save_all=True, append_images=quantized[1:], duration=120, loop=0, optimize=False, disposal=2)
    with Image.open(path) as movie:
        if movie.n_frames != len(pictures) or movie.info.get('loop') != 0:
            raise ValueError('Foam GIF count/loop mismatch')
        for index, expected in enumerate(quantized):
            movie.seek(index)
            if movie.info.get('duration') != 120 or not np.array_equal(np.asarray(movie.convert('RGB')), np.asarray(expected.convert('RGB'))):
                raise ValueError('Foam GIF pixels/palette/timing mismatch')


def render(args, output):
    from neural_flow_style.rendering.foam import FoamRenderer
    before = source_identity()
    run = json.loads((args.run / 'report.json').read_text())
    if not run.get('complete') or not run.get('passed') or run['identity']['sources'] != before:
        raise ValueError('Complete current-source foam result required')
    identity = run['identity']
    prepared = Path(identity['prepared'])
    if digest(prepared / 'report.json') != identity['prepared_report_sha256']:
        raise ValueError('Foam calibration changed')
    report = json.loads((prepared / 'report.json').read_text())
    cache = Path(report['cache'])
    if digest(cache / 'manifest.json') != report['cache_manifest_sha256'] or digest(args.run / 'coverage.npz') != run['coverage_sha256']:
        raise ValueError('Foam input or coverage changed')
    metadata, arrays = read_cache(cache)
    with np.load(args.run / 'coverage.npz', allow_pickle=False) as archive:
        ids, coverage = archive['ids'], torch.from_numpy(archive['coverage']).to(args.device)
    candidates = [row for row in run['evaluation'] if args.frame_start <= row['source_index']
        and (args.frame_stop is None or row['source_index'] < args.frame_stop)]
    entries, pictures = [], []
    for row in candidates[::args.frame_stride]:
        index = row['source_index']
        source = arrays[index]
        if not np.array_equal(ids, source['ids']):
            raise ValueError('Coverage must follow source stable IDs')
        positions = torch.from_numpy(source['positions']).to(args.device)
        with torch.no_grad():
            density, mesh, closed = fixed_surface(positions, metadata, report['isovalue'])
            zero = texture_grid(torch.zeros_like(density))
            grid = texture_grid(coverage_grid(positions, coverage, metadata, density))
            renderer = FoamRenderer(mesh, report['configuration'], zero,
                film=(args.film_side,) * 2, device=args.device)
            guard = framing(renderer, metadata['domain'])
            panels, films = [], []
            for label, value in (('water', zero), ('foam', grid)):
                radiance = renderer.mean(value, spp=args.spp, seed=2027 + index)
                prefix = output / f'frame-{index:03d}-{label}'
                picture, hashes = save_film(prefix, radiance, report['configuration']['exposure_ev'])
                panels.append(picture)
                films.append({'label': label, 'files': hashes, 'coverage_grid_sha256': array_digest(value.cpu().numpy())})
        comparison = Image.new('RGB', (args.film_side * 2, args.film_side))
        comparison.paste(panels[0], (0, 0)); comparison.paste(panels[1], (args.film_side, 0))
        comparison.save(output / f'comparison-{index:03d}.png')
        pictures.append(comparison)
        entries.append({'source_index': index, 'positions_sha256': array_digest(source['positions']),
            'mesh': closed, 'topology_sha256': mesh['topology_sha256'], 'renderer': renderer.identity,
            'framing': guard, 'panels': films, 'paired_mesh_exactly_shared': True})
        print(json.dumps({'rendered_frame': index}), flush=True)
    if not pictures:
        raise ValueError('Nonempty final frame selection required')
    if len(pictures) > 1:
        save_movie(output / 'sequence.gif', pictures)
    if before != source_identity() or digest(cache / 'manifest.json') != report['cache_manifest_sha256']:
        raise ValueError('Source changed during foam rendering')
    return {'complete': True, 'passed': True, 'run_report_sha256': digest(args.run / 'report.json'),
        'sources': before, 'configuration': report['configuration'], 'film_side': args.film_side, 'spp': args.spp,
        'frames': entries, 'scope': 'Actual paired volpath water/surface-coverage films, fixed primary positions and shared geometry/camera; no spawned foam/spray/bubble dynamics'}
