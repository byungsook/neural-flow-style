"""Import public d/NNN.npz and v/NNN.npz caches without executing a simulator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neural_flow_style.features.export import digest


def load_array(path: Path, shape: tuple | None = None) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if archive.files != ['x']:
            raise ValueError(f'Expected exactly the public array key x: {path}')
        array = archive['x']
    if array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError(f'Expected finite float32 data: {path}')
    if shape is not None and array.shape != shape:
        raise ValueError(f'Unexpected shape {array.shape}, expected {shape}: {path}')
    return array


def center_public_velocity(mac: np.ndarray) -> np.ndarray:
    """Public MAC centering, Y flip/sign and normalized displacement conversion.

    Input is ZYX with XYZ components at lower faces and missing upper faces zero.
    The public dt=.5 and scale=.5 factors cancel: divide by axis length, not N-1.
    This reproduces the cache reader's convention, not a physical-interval proof.
    """
    if mac.ndim != 4 or mac.shape[-1] != 3:
        raise ValueError('Expected ZYX,XYZ MAC array')
    depth, height, width = mac.shape[:3]
    components = []
    for component, axis, extent, sign in ((0, 2, width, 1), (1, 1, height, -1), (2, 0, depth, 1)):
        values = mac[..., component]
        shifted = np.zeros_like(values)
        destination = [slice(None)] * 3
        source = [slice(None)] * 3
        destination[axis], source[axis] = slice(None, -1), slice(1, None)
        shifted[tuple(destination)] = values[tuple(source)]
        centered = (values + shifted) * np.float32(.5 * sign / extent)
        components.append(centered[:, ::-1].copy())
    return np.stack(components)


def import_cache(source: Path, output: Path, start: int, frames: int, input_kind: str, description: str,
                 provenance: Path | None = None, storage: str = 'embedded') -> dict:
    if start < 0 or frames < 1 or input_kind not in ('simulation', 'external', 'analytic') or not description.strip():
        raise ValueError('Valid frame range, input kind and source description are required')
    if storage not in ('embedded', 'reference-velocity'):
        raise ValueError('Unknown cache storage policy')
    output = output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    report = {'schema_version': 1, 'complete': False, 'input_kind': input_kind,
              'source_description': description, 'simulation_provenance_verified': False,
              'source_directory': str(source.absolute()), 'saved': [], 'frame_start': start,
              'frame_count': frames, 'dt': .5, 'source_sha256': digest(Path(__file__)),
              'density_layout': 'CZYX, Y reversed from raw simulation for image convention',
              'velocity_layout': 'CZYX, XYZ normalized pullback displacement; public MAC centering and Y sign',
              'scope': 'validated cache import, not verification of source simulation or paper reproduction'}
    report['storage'] = storage
    try:
        if provenance is not None:
            from neural_flow_style.data.provenance import verify_generation

            if input_kind != 'simulation':
                raise ValueError('Only simulated input can carry source-generation provenance')
            report['source_provenance'] = verify_generation(provenance, source, start, frames)
        dimensions = None
        for frame in range(start, start + frames):
            density_path = source / 'd' / f'{frame:03d}.npz'
            density_hash = digest(density_path)
            density = load_array(density_path, dimensions)
            if density.ndim != 3 or min(density.shape) < 2 or float(density.min()) < 0:
                raise ValueError('Density must be nonnegative ZYX with all dimensions >=2')
            dimensions = density.shape
            arrays = {'density': density[:, ::-1].copy()[None]}
            hashes = {'density': density_hash}
            if frame < start + frames - 1:
                velocity_path = source / 'v' / f'{frame:03d}.npz'
                velocity_hash = digest(velocity_path)
                velocity = center_public_velocity(load_array(velocity_path, dimensions + (3,)))
                if storage == 'embedded':
                    arrays['velocity'] = velocity
                if digest(velocity_path) != velocity_hash:
                    raise ValueError('Velocity changed during import')
                hashes['velocity'] = velocity_hash
            if digest(density_path) != density_hash:
                raise ValueError('Density changed during import')
            target = output / f'frame-{frame:03d}.npz'
            np.savez_compressed(target, **arrays)
            report['saved'].append({'frame': frame, 'path': target.name, 'sha256': digest(target), 'raw_sha256': hashes})
        if provenance is not None:
            if dimensions != (200, 300, 200) or report['source_provenance'] != verify_generation(provenance, source, start, frames):
                raise ValueError('Source dimensions or generation evidence changed during import')
            report['simulation_provenance_verified'] = True
            report['scope'] = 'Verified pinned-source simulation execution and cache import; not original binary/teaser reproduction'
        report.update(complete=True, grid_xyz=list(reversed(dimensions)),
                      native_public_resolution=dimensions == (200, 300, 200))
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        (output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def read_cache(directory: Path, start: int, frames: int) -> tuple[dict, list[dict]]:
    if start < 0 or frames < 1:
        raise ValueError('A positive frame count and nonnegative start are required')
    report = json.loads((directory / 'manifest.json').read_text())
    if report.get('schema_version') != 1 or report.get('complete') is not True:
        raise ValueError('A complete imported TNST cache is required')
    provenance = report.get('source_provenance')
    if report.get('simulation_provenance_verified'):
        from neural_flow_style.data.provenance import verify_generation

        if report['input_kind'] != 'simulation' or not provenance:
            raise ValueError('Verified simulation requires a source-generation certificate')
        current = verify_generation(Path(provenance['directory']), Path(report['source_directory']),
                                    report['frame_start'], report['frame_count'])
        if current != provenance:
            raise ValueError('Source-generation certificate changed after import')
    entries = {entry['frame']: entry for entry in report['saved']}
    if len(entries) != len(report['saved']):
        raise ValueError('Duplicate cached frame')
    dimensions = tuple(reversed(report['grid_xyz']))
    arrays = []
    for frame in range(start, start + frames):
        if frame not in entries:
            raise ValueError(f'Missing required frame {frame}')
        entry = entries[frame]
        path = directory / entry['path']
        if not path.resolve().is_relative_to(directory.resolve()) or digest(path) != entry['sha256']:
            raise ValueError('Cached frame path or identity mismatch')
        with np.load(path, allow_pickle=False) as archive:
            current = {name: archive[name] for name in archive.files}
        if frame < start + frames - 1 and report.get('storage') == 'reference-velocity':
            velocity_path = Path(report['source_directory']) / 'v' / f'{frame:03d}.npz'
            expected = entry['raw_sha256']['velocity']
            if digest(velocity_path) != expected:
                raise ValueError('Referenced velocity identity mismatch')
            current['velocity'] = center_public_velocity(load_array(velocity_path, dimensions + (3,)))
            if digest(velocity_path) != expected:
                raise ValueError('Referenced velocity changed while reading')
        required = {'density': (1, *dimensions)}
        if frame < start + frames - 1:
            required['velocity'] = (3, *dimensions)
        for name, shape in required.items():
            value = current.get(name)
            if value is None or value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f'Invalid {name} in cached frame {frame}')
        if current['density'].min() < 0:
            raise ValueError('Negative cached density')
        arrays.append(current)
    return report, arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', type=int, default=70)
    parser.add_argument('--frames', type=int, default=20)
    parser.add_argument('--input-kind', choices=('simulation', 'external', 'analytic'), required=True)
    parser.add_argument('--description', required=True)
    parser.add_argument('--provenance', type=Path, help='Completed generate_tnst_source output with raw arrays and owner/build evidence')
    parser.add_argument('--storage', choices=('embedded', 'reference-velocity'), default='embedded',
                        help='Reuse hash-verified raw velocity files instead of duplicating the complete sequence')
    arguments = parser.parse_args()
    report = import_cache(arguments.source, arguments.output, arguments.start, arguments.frames,
                          arguments.input_kind, arguments.description, arguments.provenance, arguments.storage)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
