"""Resample immutable physical calibration without reinterpreting its films."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from neural_flow_style.features.export import digest
from neural_flow_style.particles.cache import read_cache
from neural_flow_style.particles.foam import fixed_surface, texture_grid
from neural_flow_style.particles.foam_sampling import initial_groups, surface_weights
from neural_flow_style.validation.foam import admit_prepared, source_identity


def resample(args, output):
    from neural_flow_style.rendering.foam import FoamRenderer
    before = source_identity()
    original_hash = digest(args.prepared / 'report.json')
    report = json.loads((args.prepared / 'report.json').read_text())
    admit_prepared(report)
    cache = Path(report['cache'])
    metadata, arrays = read_cache(cache)
    if digest(cache / 'manifest.json') != report['cache_manifest_sha256']:
        raise ValueError('Physical calibration source changed')
    with np.load(args.prepared / 'ids.npz', allow_pickle=False) as archive:
        ids = archive['ids']
        if 'groups' in archive.files:
            groups = archive['groups']
        else:
            groups, _ = initial_groups(arrays[0]['positions'], [max(2, value // 2) for value in metadata['resolution']])
    rows = []
    for row in report['frames']:
        index = row['source_index']
        path = args.prepared / row['path']
        if path.parent.resolve() != args.prepared.resolve() or digest(path) != row['sha256']:
            raise ValueError('Original calibration frame changed')
        with np.load(path, allow_pickle=False) as archive:
            frozen = {key: archive[key] for key in archive.files}
        positions = torch.from_numpy(arrays[index]['positions']).to(args.device)
        with torch.no_grad():
            density, mesh, _ = fixed_surface(positions, metadata, report['isovalue'])
            renderer = FoamRenderer(mesh, report['configuration'], texture_grid(torch.zeros_like(density)),
                film=(report['film_side'],) * 2, device=args.device)
            pixels, xyz = renderer.first_hits()
        if not np.array_equal(pixels, frozen['pixels']):
            raise ValueError('The frozen calibration first-hit pixels changed')
        sampled, diagnostic = surface_weights(arrays[index]['positions'], xyz[:, ::-1] / np.asarray(metadata['domain']),
            metadata, density.detach().cpu().numpy(), device=args.device, groups=groups)
        target = output / row['path']
        np.savez_compressed(target, **frozen, **sampled)
        with np.load(target, allow_pickle=False) as archive:
            if not all(np.array_equal(value, archive[key]) for key, value in (frozen | sampled).items()):
                raise ValueError('Sampled calibration readback differs')
        rows.append(row | {'sha256': digest(target), 'sampling': diagnostic,
            'original_calibration_frame_sha256': row['sha256']})
        print(json.dumps({'resampled_frame': index, **diagnostic}), flush=True)
    if digest(args.prepared / 'ids.npz') != report['ids_sha256']:
        raise ValueError('Calibration IDs changed')
    np.savez_compressed(output / 'ids.npz', ids=ids, groups=groups)
    if source_identity() != before or digest(args.prepared / 'report.json') != original_hash:
        raise ValueError('Calibration sources changed during surface sampling')
    return report | {'sources': before, 'frames': rows, 'sampling': 'exact-surface-coverage',
        'control_groups': int(groups.max()) + 1, 'ids_sha256': digest(output / 'ids.npz'),
        'original_prepared_report_sha256': original_hash,
        'scope': 'Original hash-bound physical films retained exactly; regenerated same-camera first hits and frozen sparse exact particle-to-surface coverage sampling'}
