"""Hash-bound density-only frame streaming and in-memory ENST augmentation."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from neural_flow_style.features.export import digest


def _stat_identity(path):
    value = path.stat()
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


class DensityFrames:
    """Hold one decoded frame; never materialize a training patch dataset."""
    def __init__(self, directory: Path, *, normalization=1.):
        self.directory = Path(directory).resolve()
        self.manifest = self.directory / 'manifest.json'
        self.manifest_sha256 = digest(self.manifest)
        report = json.loads(self.manifest.read_text())
        if (report.get('schema_version') != 1 or report.get('complete') is not True
                or not math.isfinite(normalization) or normalization <= 0):
            raise ValueError('Complete imported density cache and positive normalization required')
        self.shape_zyx = tuple(reversed(report['grid_xyz']))
        if len(self.shape_zyx) != 3 or any(type(size) is not int or size < 2 for size in self.shape_zyx):
            raise ValueError('Nondegenerate density grid required')
        entries = report['saved']
        self.entries = {entry['frame']: entry for entry in entries}
        expected = tuple(range(report['frame_start'], report['frame_start'] + report['frame_count']))
        if len(self.entries) != len(entries) or tuple(sorted(self.entries)) != expected:
            raise ValueError('Unique complete contiguous cache frame range required')
        self.frames = expected
        self.normalization = normalization
        self.paths, self.stats = {}, {}
        for frame, entry in self.entries.items():
            path = (self.directory / entry['path']).resolve()
            if not path.is_relative_to(self.directory) or not path.is_file() or digest(path) != entry['sha256']:
                raise ValueError('Density cache path or identity mismatch')
            self.paths[frame], self.stats[frame] = path, _stat_identity(path)
        self.identity = {'manifest_sha256': self.manifest_sha256, 'grid_zyx': list(self.shape_zyx),
                         'normalization': normalization,
                         'frames': [{'frame': frame, 'sha256': self.entries[frame]['sha256']} for frame in expected],
                         'origin': report.get('source_provenance'),
                         'origin_scope': 'Imported-cache identity; retained generation evidence, no fresh solver execution'}
        self.current_frame, self.current_density, self.anchors = None, None, None
        self.loads = 0

    def load(self, frame):
        if frame not in self.entries:
            raise ValueError('Frame is outside the admitted cache')
        path = self.paths[frame]
        if digest(self.manifest) != self.manifest_sha256 or _stat_identity(path) != self.stats[frame]:
            raise ValueError('Admitted density cache changed during streaming')
        if frame != self.current_frame:
            if digest(path) != self.entries[frame]['sha256']:
                raise ValueError('Admitted density frame identity mismatch')
            with np.load(path, allow_pickle=False) as archive:
                density = archive['density']
            if (density.shape != (1, *self.shape_zyx) or density.dtype != np.float32
                    or not np.isfinite(density).all() or float(density.min()) < 0
                    or float(density.max()) > self.normalization):
                raise ValueError('Finite nonnegative float32 density within declared normalization required')
            if _stat_identity(path) != self.stats[frame]:
                raise ValueError('Density changed while decoding')
            self.current_frame = frame
            self.current_density = density / np.float32(self.normalization)
            # Coarse occupied anchors avoid storing millions of particle/voxel indices.
            self.anchors = np.argwhere(self.current_density[0, ::4, ::4, ::4] > .01) * 4
            self.loads += 1
        return self.current_density

    def verify(self):
        if digest(self.manifest) != self.manifest_sha256:
            raise ValueError('Density cache manifest changed')
        for frame, path in self.paths.items():
            if _stat_identity(path) != self.stats[frame] or digest(path) != self.entries[frame]['sha256']:
                raise ValueError('Density cache changed during run')


def split_frames(frames, heldout_stride=6):
    frames = tuple(frames)
    if type(heldout_stride) is not int or heldout_stride < 2 or len(frames) < 2:
        raise ValueError('At least two frames and a held-out stride of two or greater required')
    heldout = frames[::heldout_stride]
    train = tuple(frame for frame in frames if frame not in heldout)
    return train, heldout


def sample_patch(cache: DensityFrames, frames, size, rng: np.random.RandomState):
    if type(size) is not int or size < 4 or size > min(cache.shape_zyx) or not frames:
        raise ValueError('A fitting cubic patch and nonempty frame selection required')
    for _ in range(64):
        frame = frames[rng.randint(len(frames))]
        density = cache.load(frame)
        if len(cache.anchors) == 0:
            continue
        anchor = cache.anchors[rng.randint(len(cache.anchors))]
        jitter = rng.randint(-size // 4, size // 4 + 1, size=3)
        start = np.clip(anchor - size // 2 + jitter, 0, np.array(cache.shape_zyx) - size)
        z, y, x = map(int, start)
        patch = density[:, z:z + size, y:y + size, x:x + size].copy()
        if np.count_nonzero(patch > .01) / patch.size >= .001:
            return torch.from_numpy(patch)[None], {'frame': frame, 'start_zyx': list(map(int, start)),
                                                   'size': size, 'mean_density': float(patch.mean())}
    raise ValueError('No occupied patch found; select a source with usable density')


def augmentation(rng, *, y_degrees=90.):
    if not math.isfinite(y_degrees) or not 0 <= y_degrees <= 90:
        raise ValueError('Y rotation limit must be in [0,90] degrees')
    return {'x_degrees': float(rng.uniform(-180, 180)), 'y_degrees': float(rng.uniform(-y_degrees, y_degrees)),
            'mirror_xyz': [bool(value) for value in rng.randint(0, 2, size=3)]}


def augment_patch(density, configuration):
    """Active world rotation Ry*Rx; gather through its inverse in cache XYZ."""
    if density.ndim != 5 or density.shape[:2] != (1, 1) or len(set(density.shape[2:])) != 1:
        raise ValueError('A single cubic scalar patch required')
    theta, phi = (math.radians(configuration[key]) for key in ('x_degrees', 'y_degrees'))
    if not all(math.isfinite(value) for value in (theta, phi)) or len(configuration['mirror_xyz']) != 3:
        raise ValueError('Finite X/Y angles and three mirror flags required')
    rx = density.new_tensor([[1, 0, 0], [0, math.cos(theta), -math.sin(theta)], [0, math.sin(theta), math.cos(theta)]])
    ry = density.new_tensor([[math.cos(phi), 0, math.sin(phi)], [0, 1, 0], [-math.sin(phi), 0, math.cos(phi)]])
    mirror = torch.diag(density.new_tensor([-1 if flag else 1 for flag in configuration['mirror_xyz']]))
    flip_y = torch.diag(density.new_tensor([1, -1, 1]))
    inverse = flip_y @ (ry @ rx @ mirror).T @ flip_y
    affine = torch.cat((inverse, density.new_zeros((3, 1))), 1)[None]
    coordinates = F.affine_grid(affine, density.shape, align_corners=False)
    return F.grid_sample(density, coordinates, mode='bilinear', padding_mode='zeros', align_corners=False)


def augment_density(density, configuration):
    """Preserve the normalized input range after floating-point interpolation."""
    if (not bool(torch.isfinite(density).all()) or bool((density < 0).any()) or bool((density > 1).any())):
        raise ValueError('Density must be normalized to [0,1] before augmentation')
    # Trilinear weights are a convex combination mathematically, but their
    # float32 sum can exceed one by an ulp in constant-density regions.
    return augment_patch(density, configuration).clamp(0, 1)
