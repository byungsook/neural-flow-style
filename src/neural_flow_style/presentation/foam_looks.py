"""Select a lighting look with new physical films and immutable coverage sampling."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from neural_flow_style.features.export import digest
from neural_flow_style.particles.cache import read_cache
from neural_flow_style.particles.foam import coverage_grid, fixed_surface, srgb_image, texture_grid
from neural_flow_style.paths import RESOURCE_ROOT
from neural_flow_style.presentation.foam import array_digest, framing
from neural_flow_style.validation.foam import admit_prepared, source_identity


def relight(args, output):
    from neural_flow_style.rendering.foam import FoamRenderer, scene_config
    before = source_identity()
    original_hash = digest(args.prepared / 'report.json')
    original = json.loads((args.prepared / 'report.json').read_text())
    admit_prepared(original)
    cache = Path(original['cache'])
    metadata, arrays = read_cache(cache)
    if digest(cache / 'manifest.json') != original['cache_manifest_sha256']:
        raise ValueError('Frozen source changed')
    profile = RESOURCE_ROOT / 'configs/lnst-foam-looks-v1.json'
    look = json.loads(profile.read_text())[args.look]
    config = copy.deepcopy(scene_config(metadata['domain']))
    config['environment'] = look.get('environment', config['environment'])
    config['floor'].update(look.get('floor', {}))
    for index, light in enumerate(look.get('lights', ())):
        config['lights'][index].update(light)
    if (config['camera'] != original['configuration']['camera'] or
            config['floor']['height_fraction'] != original['configuration']['floor']['height_fraction'] or
            config['water'] != original['configuration']['water'] or config['foam'] != original['configuration']['foam']):
        raise ValueError('Lighting looks must preserve camera, geometry and material controls')
    rows = []
    for row in original['frames']:
        index = row['source_index']
        path = args.prepared / row['path']
        if path.parent.resolve() != args.prepared.resolve() or digest(path) != row['sha256']:
            raise ValueError('Coverage sampling archive changed')
        with np.load(path, allow_pickle=False) as archive:
            pixels = archive['pixels']
        positions = torch.from_numpy(arrays[index]['positions']).to(args.device)
        with torch.no_grad():
            density, mesh, closed = fixed_surface(positions, metadata, original['isovalue'])
            zero = texture_grid(torch.zeros_like(density))
            full = texture_grid(coverage_grid(positions, positions.new_ones((len(positions), 1)), metadata, density))
            renderer = FoamRenderer(mesh, config, zero, film=(original['film_side'],) * 2, device=args.device)
            guard = framing(renderer, metadata['domain'])
            hits, _ = renderer.first_hits()
            if not np.array_equal(hits, pixels):
                raise ValueError('Relighting must retain the known-camera liquid pixels')
            water = renderer.mean(zero, spp=args.spp, seed=2027 + index)
            foam = renderer.mean(full, spp=args.spp, seed=2027 + index)
        films = output / f'films-{index:03d}.npz'
        np.savez_compressed(films, water=water, foam=foam)
        with np.load(films, allow_pickle=False) as archive:
            if not np.array_equal(archive['water'], water) or not np.array_equal(archive['foam'], foam):
                raise ValueError('Relit physical film readback differs')
        # Shared immutable archive is never opened for writing. Keep its original
        # hash and identity; new radiance has its own explicitly bound sidecar.
        os.link(path, output / row['path'])
        preview = torch.cat((srgb_image(torch.from_numpy(water)), srgb_image(torch.from_numpy(foam))), -1)
        Image.fromarray(np.rint(preview[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(output / f'frame-{index:03d}.png')
        rows.append(row | {'calibrated_films': {'path': films.name, 'sha256': digest(films)},
            'water_radiance_sha256': array_digest(water), 'full_foam_radiance_sha256': array_digest(foam),
            'renderer': renderer.identity, 'relit_mesh': closed, 'framing': guard})
        print(json.dumps({'relit_frame': index, 'look': args.look}), flush=True)
    ids = args.prepared / 'ids.npz'
    if digest(ids) != original['ids_sha256']:
        raise ValueError('Stable-ID coverage basis changed')
    os.link(ids, output / 'ids.npz')
    if before != source_identity() or digest(args.prepared / 'report.json') != original_hash:
        raise ValueError('Lighting sources changed during calibration')
    return original | {'sources': before, 'configuration': config, 'spp': args.spp, 'frames': rows,
        'look': args.look, 'look_profile_sha256': digest(profile), 'parent_prepared_report_sha256': original_hash,
        'scope': 'New actual paired water/full-coverage films for a selected look; original geometry/coverage-sampling archives remain immutable with separate identities; fixed motion/camera/materials'}
