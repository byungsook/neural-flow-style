"""Portable LNST NPZ caches with stable IDs, explicit units and content hashes."""
from __future__ import annotations

import json
import os
from pathlib import Path
from collections.abc import Iterable

import numpy as np

from neural_flow_style.features.export import digest


def validate_frame(frame: dict, dimensions: int, density_units='physical-rest-density') -> dict:
    positions, ids = frame['positions'], frame['ids']
    if (positions.ndim != 2 or positions.shape[1] != dimensions or not len(positions)
            or positions.dtype != np.float32 or not np.isfinite(positions).all()
            or ids.shape != (len(positions),) or ids.dtype != np.int64
            or np.any(ids < 0) or len(np.unique(ids)) != len(ids)):
        raise ValueError('Nonempty finite float32 positions and unique nonnegative int64 IDs required')
    for name, value in frame.items():
        if name in ('positions', 'ids'):
            continue
        if (name not in ('density', 'color') or value.ndim != 2 or value.shape[0] != len(ids)
                or value.shape[1] < 1 or value.dtype != np.float32 or not np.isfinite(value).all()):
            raise ValueError('Supported finite per-particle density/color attributes required')
        if name == 'density' and density_units == 'physical-rest-density' and np.any(value <= 0):
            raise ValueError('Source particle densities must be positive')
        if name == 'color' and (value.shape[1] != 3 or np.any(value < 0) or np.any(value > 1)):
            raise ValueError('Source colors must be RGB in 0..1')
    order = np.argsort(ids)
    return {name: np.ascontiguousarray(value[order]) for name, value in frame.items()}


def write_cache(output: Path, frames: Iterable[dict], *, domain: tuple, resolution: tuple,
                radius: float, rest_density: float = 1000., neighbors: int = 2,
                description: str, input_kind: str = 'diagnostic', density_units: str = 'normalized-kernel-attribute',
                frame_numbers: list[int] | None = None) -> dict:
    if input_kind not in ('diagnostic', 'simulation', 'external') or not description.strip():
        raise ValueError('Nonempty frames, input description and diagnostic/simulation kind required')
    if density_units not in ('normalized-kernel-attribute', 'physical-rest-density'):
        raise ValueError('Explicit normalized kernel or physical particle density units required')
    # Reuse the operator's geometric contract without importing a simulator.
    from neural_flow_style.particles.reconstruction import _geometry
    import torch

    _geometry(torch.full((1, 1, len(domain)), .5), domain, resolution, radius, neighbors, 4., False)
    if not np.isfinite(rest_density) or rest_density <= 0:
        raise ValueError('Positive rest density required')
    output.mkdir(parents=True, exist_ok=False)
    numbers = frame_numbers
    if numbers is not None and (any(type(n) is not int or n < 0 for n in numbers)
                                or numbers != sorted(set(numbers))):
        raise ValueError('Strictly increasing nonnegative source frame numbers required')
    entries = []
    with (output / 'frame-journal.jsonl').open('x') as journal:
        for index, frame in enumerate(frames):
            if numbers is not None and index >= len(numbers):
                raise ValueError('Frame count exceeds supplied source frame numbers')
            frame = validate_frame(frame, len(domain), density_units)
            path = output / f'frame-{index:03d}.npz'
            pending = output / f'.frame-{index:03d}.pending.npz'
            np.savez_compressed(pending, **frame)
            pending.replace(path)
            entry = {'frame': index if numbers is None else numbers[index], 'path': path.name,
                     'sha256': digest(path), 'particles': len(frame['ids'])}
            entries.append(entry)
            journal.write(json.dumps(entry) + '\n')
            journal.flush()
            os.fsync(journal.fileno())
    if not entries or numbers is not None and len(entries) != len(numbers):
        raise ValueError('Nonempty frames matching source frame numbers required')
    manifest = {'schema_version': 1, 'complete': True, 'kind': 'lnst-particles',
        'axis_order': 'YX' if len(domain) == 2 else 'ZYX', 'position_units': 'normalized-domain',
        'y_axis': 'up', 'domain': list(domain), 'resolution': list(resolution),
        'radius': radius, 'rest_density': rest_density, 'neighbors': neighbors,
        'input_kind': input_kind, 'description': description, 'density_units': density_units,
        'simulation_provenance_verified': False, 'frames': entries}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return manifest


def read_cache(directory: Path) -> tuple[dict, list[dict]]:
    directory = directory.resolve()
    manifest = json.loads((directory / 'manifest.json').read_text())
    if (manifest.get('schema_version') != 1 or manifest.get('complete') is not True
            or manifest.get('kind') != 'lnst-particles' or manifest.get('position_units') != 'normalized-domain'
            or manifest.get('y_axis') != 'up' or not manifest.get('frames')):
        raise ValueError('Complete canonical LNST particle cache required')
    dimensions = len(manifest['domain'])
    if dimensions not in (2, 3) or manifest['axis_order'] != ('YX' if dimensions == 2 else 'ZYX'):
        raise ValueError('Explicit YX/ZYX particle axes required')
    if manifest.get('density_units') not in ('normalized-kernel-attribute', 'physical-rest-density'):
        raise ValueError('Explicit density units required')
    if 'raw_manifest' in manifest:
        source = manifest['raw_manifest']
        if digest(Path(source['path'])) != source['sha256']:
            raise ValueError('Particle generation provenance changed')
    for source in manifest.get('external_inputs', []):
        if digest(Path(source['path'])) != source['sha256']:
            raise ValueError('Imported Partio source changed')
    from neural_flow_style.particles.reconstruction import _geometry
    import torch
    _geometry(torch.full((1, 1, dimensions), .5), tuple(manifest['domain']), tuple(manifest['resolution']),
              manifest['radius'], manifest['neighbors'], 4., False)
    if not np.isfinite(manifest['rest_density']) or manifest['rest_density'] <= 0:
        raise ValueError('Invalid rest density')
    frames = []
    numbers = set()
    for entry in manifest['frames']:
        path = (directory / entry['path']).resolve()
        if (not path.is_relative_to(directory) or entry['frame'] in numbers or digest(path) != entry['sha256']):
            raise ValueError('Particle frame path, identity or frame number mismatch')
        numbers.add(entry['frame'])
        with np.load(path, allow_pickle=False) as archive:
            frames.append(validate_frame({name: archive[name] for name in archive.files}, dimensions, manifest['density_units']))
        if len(frames[-1]['ids']) != entry['particles']:
            raise ValueError('Particle count mismatch')
    return manifest, frames
