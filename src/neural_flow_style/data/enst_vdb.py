"""Import ordered OpenVDB density frames into a native ENST cache."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from neural_flow_style.paths import worker_environment
from neural_flow_style.runtime.execution import digest


def geometry(grid):
    import numpy as np
    import pyopenvdb as vdb

    if not isinstance(grid, vdb.FloatGrid) or float(grid.background) != 0.0:
        raise ValueError('A float32 scalar grid with zero background is required')
    transform = grid.transform
    linear = transform.isLinear() if callable(transform.isLinear) else transform.isLinear
    if not linear:
        raise ValueError('Linear voxel transform required')
    points = [tuple(transform.indexToWorld(point))
              for point in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))]
    basis = np.asarray(points[1:]) - np.asarray(points[0])
    pitch = float(basis[0, 0])
    if pitch <= 0 or not np.allclose(basis, np.eye(3) * pitch, rtol=0, atol=1e-12):
        raise ValueError('Positive isotropic native XYZ voxel basis required; no resampling')
    return dict(points=points, voxel_size_xyz=list(transform.voxelSize()))


def register(headers):
    import numpy as np

    reference = headers[0]['geometry']
    reference_origin = np.asarray(reference['points'][0])
    pitch = reference['voxel_size_xyz'][0]
    records = []
    for item in headers:
        origin = np.asarray(item['geometry']['points'][0])
        native_pitch = np.asarray(item['geometry']['voxel_size_xyz'])
        shift = np.rint((origin - reference_origin) / pitch).astype(np.int64)
        corners = np.asarray(list(itertools.product(*zip(item['minimum_xyz'], item['maximum_xyz'], strict=True))))
        actual = origin + corners * native_pitch
        canonical = reference_origin + (corners + shift) * pitch
        error = float(np.abs(actual - canonical).max())
        magnitude = max(1., float(np.abs(actual).max()), float(np.abs(canonical).max()))
        allowed = min(8 * float(np.spacing(np.float32(magnitude))), pitch * 1e-3)
        if error > allowed:
            raise ValueError(f'Native transform needs spatial interpolation: {error=} {allowed=}')
        records.append(dict(item, lattice_shift_xyz=shift.tolist(), maximum_corner_world_error=error,
                            maximum_corner_error_voxels=error / pitch, allowed_world_error=allowed,
                            common_minimum_xyz=(np.asarray(item['minimum_xyz']) + shift).tolist(),
                            common_maximum_xyz=(np.asarray(item['maximum_xyz']) + shift).tolist()))
    lo = np.min([row['common_minimum_xyz'] for row in records], axis=0)
    hi = np.max([row['common_maximum_xyz'] for row in records], axis=0)
    return records, lo, hi


def import_vdb(paths, output, start=0, max_frame_mib=1024, *, align_to_first=None):
    import numpy as np
    import pyopenvdb as vdb

    if start < 0 or not paths or max_frame_mib <= 0:
        raise ValueError('Choose one or more frames, a nonnegative start and a positive native frame size limit')
    if align_to_first is not None and (type(align_to_first) is not int or not 1 <= align_to_first <= len(paths)):
        raise ValueError('--align-to-first must refer to a nonempty prefix of the input frames')
    paths = [Path(path).resolve(strict=True) for path in paths]
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Choose a new cache directory: {output}')
    headers = []
    for path in paths:
        grids = [grid for grid in vdb.readAllGridMetadata(str(path)) if grid.name == 'density']
        if len(grids) != 1:
            raise ValueError(f'Expected one scalar grid named density in {path}')
        grid = grids[0]
        geom = geometry(grid)
        if not np.isfinite(geom['points']).all() or not np.isfinite(geom['voxel_size_xyz']).all():
            raise ValueError(f'Invalid VDB transform in {path}')
        lo, hi = list(grid['file_bbox_min']), list(grid['file_bbox_max'])
        empty = any(l > h for l, h in zip(lo, hi, strict=True))
        # A nominal zero index is sufficient to register an empty lattice.
        headers.append(dict(path=str(path), sha256=digest(path), geometry=geom, empty=empty,
                            minimum_xyz=[0]*3 if empty else lo, maximum_xyz=[0]*3 if empty else hi))
    records, _, _ = register(headers)
    occupied = [item for item in records if not item['empty']]
    if not occupied:
        raise ValueError('The sequence is empty and has no active voxel bounds')
    lower = np.min([item['common_minimum_xyz'] for item in occupied], axis=0)
    upper = np.max([item['common_maximum_xyz'] for item in occupied], axis=0)
    if align_to_first is not None:
        prefix = [item for item in records[:align_to_first] if not item['empty']]
        if not prefix:
            raise ValueError('The alignment prefix contains no active voxel bounds')
        first_lower = np.min([item['common_minimum_xyz'] for item in prefix], axis=0)
        first_upper = np.max([item['common_maximum_xyz'] for item in prefix], axis=0)
        first_upper = np.maximum(first_upper, first_lower + 1)
        upper = np.maximum(upper, first_upper)
        # Two stride-two encoder layers start at low X/Z but high Y in the CZYX cache.
        lower[[0, 2]] -= (lower[[0, 2]] - first_lower[[0, 2]]) % 4
        upper[1] += (first_upper[1] - upper[1]) % 4
    # The sampler needs at least two cell centers per dimension.
    shape = tuple(max(2, int(b)-int(a)+1) for a,b in zip(lower, upper, strict=True))
    native_bytes = 4 * math.prod(shape)
    if native_bytes > max_frame_mib * 1024**2:
        raise ValueError(f'The common grid {shape} requires {native_bytes} bytes for one float32 frame; '
                         'inspect the world bounds or increase --max-frame-mib')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.enst-vdb-', dir=output.parent) as tmp:
        cache = Path(tmp) / 'cache'
        cache.mkdir()
        saved = []
        largest = 0.
        for frame, item in enumerate(records, start=start):
            path = Path(item['path'])
            grid = vdb.read(str(path), 'density')
            empty = grid.activeVoxelCount() == 0
            if geometry(grid) != item['geometry'] or empty != item['empty']:
                raise ValueError(f'VDB geometry changed while reading {path}')
            values = np.zeros(shape, dtype=np.float32)
            if not empty:
                lo, hi = grid.evalActiveVoxelBoundingBox()
                if list(lo) != item['minimum_xyz'] or list(hi) != item['maximum_xyz']:
                    raise ValueError(f'VDB active bounds differ from metadata in {path}')
                ijk = tuple(int(x) for x in lower - np.asarray(item['lattice_shift_xyz']))
                grid.copyToArray(values, ijk=ijk)
            minimum, maximum = float(values.min()), float(values.max())
            if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum < 0:
                raise ValueError(f'Expected finite nonnegative smoke density in {path}')
            largest = max(largest, maximum)
            filename = f'frame-{frame:03d}.npz'
            np.savez_compressed(cache / filename, density=values[:, ::-1, :].transpose(2, 1, 0)[None])
            saved.append(dict(frame=frame, path=filename, sha256=digest(cache / filename)))
            item.update(frame=frame, maximum=maximum)
            if digest(path) != item['sha256']:
                raise ValueError(f'Source VDB changed during import: {path}')
            del values, grid
        provenance = dict(format='OpenVDB', raw_native_sources=records, density_units='raw_vdb',
                          coordinates='CZYX, X and Z increasing, Y decreasing on the common lattice',
                          reference_origin_xyz=records[0]['geometry']['points'][0],
                          voxel_pitch=records[0]['geometry']['voxel_size_xyz'][0],
                          union_minimum_xyz=lower.tolist(), union_maximum_xyz=(lower + shape - 1).tolist(),
                          reader_version=list(vdb.LIBRARY_VERSION), sequence_maximum=largest)
        if align_to_first is not None:
            provenance['cnn_grid_alignment'] = dict(first_frames=align_to_first, period_cells=4,
                                                     prefix_minimum_xyz=first_lower.tolist(),
                                                     prefix_maximum_xyz=first_upper.tolist())
        report = dict(schema_version=1, complete=True, grid_xyz=list(shape), frame_start=start,
                      frame_count=len(saved), saved=saved, source_provenance=provenance,
                      recommended_density_divisor=largest or 1.)
        (cache / 'manifest.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        # Reserve the new name exclusively, then publish every frame and
        # the manifest in one same-filesystem directory rename.
        output.mkdir()
        try:
            cache.rename(output)
        except OSError:
            output.rmdir()
            raise
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', type=Path, nargs='+', help='VDB filenames in simulation order')
    parser.add_argument('--output', required=True, type=Path, help='New ENST cache directory')
    parser.add_argument('--reader-python', type=Path, help='Python interpreter with NumPy and pyopenvdb')
    parser.add_argument('--start', type=int, default=0, help='Source frame number of the first file')
    parser.add_argument('--max-frame-mib', type=int, default=1024, help='Limit for one dense native float32 grid')
    parser.add_argument('--align-to-first', type=int, metavar='N',
                        help='When extending a shot, pad the expanded grid with air so the CNN samples '
                             'the same native cell positions as on the first N input frames.')
    args = parser.parse_args()
    try:
        if args.reader_python:
            # Some native reader launchers deliberately replace PYTHONPATH. Run
            # the module through a small bootstrap pinned to this installation.
            root = str(Path(__file__).resolve().parents[2])
            bootstrap = ('import sys; sys.path.insert(0, sys.argv.pop(1)); '
                         'from neural_flow_style.data.enst_vdb import main; main()')
            subprocess.run([str(args.reader_python.absolute()), '-B', '-c', bootstrap, root, '--output',
                            str(args.output), '--start', str(args.start), '--max-frame-mib', str(args.max_frame_mib),
                            *(['--align-to-first', str(args.align_to_first)] if args.align_to_first is not None else []),
                            '--', *map(str, args.frames)], check=True, env=worker_environment())
        else:
            print(import_vdb(args.frames, args.output, args.start, args.max_frame_mib, align_to_first=args.align_to_first))
    except ModuleNotFoundError as error:
        parser.exit(1, f'{error}; select --reader-python with NumPy and pyopenvdb installed\n')
    except subprocess.CalledProcessError as error:
        parser.exit(error.returncode, 'OpenVDB import failed in the selected reader\n')
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    main()
