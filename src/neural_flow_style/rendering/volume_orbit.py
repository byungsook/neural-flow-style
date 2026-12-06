"""Render a sequence or a single saved volume along a fixed-scale camera orbit."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from neural_flow_style.paths import RESOURCE_ROOT
from neural_flow_style.rendering import volume_sequence
from neural_flow_style.rendering.scene import validate_config, write_json
from neural_flow_style.runtime.execution import GIB, digest, launch_worker, storage_admit


def yaw_camera(camera, yaw):
    """Orbit about scene +Y while retaining framing, distance and camera roll."""
    phi = math.radians(yaw)
    cosine, sine = math.cos(phi), math.sin(phi)
    rotate = np.array([[cosine, 0., sine], [0., 1., 0.], [-sine, 0., cosine]])
    target = np.asarray(camera['target'], dtype=np.float64)
    offset = np.asarray(camera['origin'], dtype=np.float64) - target
    return dict(camera, origin=(target + rotate @ offset).tolist(),
                up=(rotate @ np.asarray(camera['up'], dtype=np.float64)).tolist())


def orbit_camera(camera, yaw, elevation=0.):
    """Yaw about world +Y, then pitch along the orbit meridian while transporting camera roll."""
    if (isinstance(elevation, bool) or not isinstance(elevation, (int, float))
            or not math.isfinite(elevation)):
        raise ValueError('Finite elevation offset in degrees required')
    pose = yaw_camera(camera, yaw)
    if elevation == 0:
        return pose

    target = np.asarray(pose['target'], dtype=np.float64)
    offset = np.asarray(pose['origin'], dtype=np.float64) - target
    up = np.asarray(pose['up'], dtype=np.float64)
    horizontal = np.array([offset[0], 0., offset[2]])
    if np.linalg.norm(horizontal) <= 1e-12 * np.linalg.norm(offset):
        # At a pole, camera up defines the otherwise ambiguous orbit meridian.
        horizontal = -np.sign(offset[1]) * np.array([up[0], 0., up[2]])
    axis = np.cross(horizontal, [0., 1., 0.])
    norm = np.linalg.norm(axis)
    if norm == 0:
        raise ValueError('Elevation requires a nondegenerate camera basis')
    axis /= norm
    angle = math.radians(elevation)
    sine, cosine = math.sin(angle), math.cos(angle)

    def pitch(vector):
        return vector * cosine + np.cross(axis, vector) * sine + axis * np.dot(axis, vector) * (1 - cosine)

    return dict(pose, origin=(target + pitch(offset)).tolist(), up=pitch(up).tolist())


# Explicit alias distinguishing this fixed-scale orbit from rendering.enst.orbit_camera,
# which additionally refits fov_x to the volume AABB.
fixed_scale_orbit_camera = orbit_camera


def render(args):
    scene = json.loads(args.scene.read_text())
    quality = validate_config(scene, args.preset)
    manifest = volume_sequence.admit_manifest(args.manifest)
    rows = manifest['records']
    if args.orbit_samples is not None:
        if len(rows) != 1:
            raise ValueError('A still orbit requires a manifest with one native frame')
        rows = rows * args.orbit_samples
    angles = np.linspace(args.yaw_start, args.yaw_end, len(rows)).tolist()
    bindings = {'manifest_sha256': digest(args.manifest), 'scene_sha256': digest(args.scene)}
    cap = args.artifact_gib * GIB
    reserve_next = math.prod(manifest['grid_zyx'])*8 + len(rows[0]['fields'])*quality['width']*quality['height']*32
    args.output.mkdir(parents=True, exist_ok=False)
    elevation = getattr(args, 'elevation', 0.)
    path_settings = {'elevation': elevation} if elevation else {}
    shots = []
    began = time.perf_counter()
    try:
        for index, (row, yaw) in enumerate(zip(rows, angles, strict=True)):
            storage_admit(args.output, additional=reserve_next, cap=cap)
            folder = args.output / f'{index:03d}'
            folder.mkdir()
            shot_scene = dict(scene, camera=orbit_camera(scene['camera'], yaw, elevation))
            write_json(folder/'scene.json', shot_scene)
            write_json(folder/'inputs.json', volume_sequence.frame_manifest(manifest, row, folder))
            film = volume_sequence.render(SimpleNamespace(scene=folder/'scene.json', manifest=folder/'inputs.json',
                output=folder/'films', preset=args.preset, density_majorant=args.density_majorant,
                artifact_gib=args.artifact_gib, variant=args.variant, spp=args.spp, batch_spp=args.batch_spp))
            shots.append({'index': index, 'native_frame': row['frame'], 'yaw': yaw, **path_settings, 'camera': shot_scene['camera'],
                          'report': f'{folder.name}/films/report.json',
                          'report_sha256': digest(folder/'films/report.json'),
                          'elapsed_seconds': film['elapsed_seconds'], 'films': film['saved'][0]['films']})
        if bindings != {'manifest_sha256': digest(args.manifest), 'scene_sha256': digest(args.scene)}:
            raise ValueError('Orbit scene or manifest changed')
        volume_sequence.admit_manifest(args.manifest)
        storage = storage_admit(args.output, cap=cap)
        write_json(args.output/'report.json', {'complete': True, 'passed': True, 'bindings': bindings,
                   **path_settings, 'shots': shots, 'elapsed_seconds': time.perf_counter()-began, 'storage': storage,
                   'scope': ('Fixed-scale camera yaw and relative elevation on saved fields. Actual ordinary Mitsuba scattering.'
                             if elevation else 'Fixed-scale camera yaw on saved fields. Actual ordinary Mitsuba scattering.')})
    except Exception as error:
        write_json(args.output/'failure.json', {'complete': False, 'bindings': bindings, 'shots': shots, 'error': repr(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--scene', type=Path, default=RESOURCE_ROOT/'configs/smoke-front-volume-v1.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--python', type=Path, required=True, help='Python from the isolated Mitsuba environment')
    for name in ('yaw-start', 'yaw-end', 'density-majorant'):
        parser.add_argument('--'+name, type=float, required=True)
    parser.add_argument('--elevation', type=float, default=0., help='Constant elevation offset from the scene camera in degrees; positive raises a level camera')
    parser.add_argument('--orbit-samples', type=int, help='Repeat one frozen native frame at this many poses')
    parser.add_argument('--preset', choices=('preview', 'production', 'highres'), default='preview')
    parser.add_argument('--spp', type=int)
    parser.add_argument('--batch-spp', type=int)
    parser.add_argument('--variant', choices=('cuda_ad_rgb', 'llvm_ad_rgb'), default='cuda_ad_rgb')
    parser.add_argument('--artifact-gib', type=float, default=2.)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (not all(map(math.isfinite, (args.yaw_start, args.yaw_end, args.elevation, args.artifact_gib, args.density_majorant)))
            or min(args.artifact_gib, args.density_majorant) <= 0
            or (args.orbit_samples is not None and args.orbit_samples < 2)):
        parser.error('Finite yaw/elevation, positive bounds and at least two poses for a still orbit required')
    if args.worker:
        render(args)
        return
    owner = args.output.with_name(args.output.name + '-owner')
    command = [str(args.python.absolute()), '-m', 'neural_flow_style.rendering.volume_orbit',
               *sys.argv[1:], '--worker']
    launch_worker(command, owner, timeout=24 * 3600, cpu_cores=8)


if __name__ == '__main__':
    main()
