"""Preview saved ENST fields in a still, a moving-smoke clip or a fixed-frame orbit."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F

from neural_flow_style.paths import RESOURCE_ROOT
from neural_flow_style.rendering.enst import camera_basis, frustum_grid, projected_resolution
from neural_flow_style.rendering.scene import digest, encode_srgb, validate_config, write_json
from neural_flow_style.rendering.volume_orbit import orbit_camera
from neural_flow_style.rendering.volume_sequence import MANIFEST_DIRECTORY, admit_manifest, load_field, relative_bindings


# The two reference planes and the output image live for one pose. Each volume
# sampling call uses at most this many trilinear points, even on a deep native grid.
BLOCK_POINTS = 262_144
MAX_FILM_PIXELS = 512 * 1024
MAX_PANEL_PIXELS = 16 * 1024 * 1024


def preview_raster(native_hw, requested_width):
    height, width = native_hw
    divisor = math.gcd(height, width)
    unit_h, unit_w = height // divisor, width // divisor
    minimum = max(math.ceil(2 / unit_h), math.ceil(2 / unit_w)) * unit_w
    width_limit = min(width, max(192, minimum)) if requested_width is None else requested_width
    if width_limit < minimum:
        raise ValueError(f'Preview width must reach {minimum} pixels for this camera aspect')
    multiple = width_limit // unit_w
    raster = (unit_h * multiple, unit_w * multiple)
    if math.prod(raster) > MAX_FILM_PIXELS:
        raise ValueError('Preview raster is too large; lower --width')
    return raster


def opacity(density, extent, camera, raster, extinction, *, block_points=BLOCK_POINTS):
    """Integrate physical density on the ENST midpoint rays in bounded slabs."""
    shape = tuple(density.shape[-3:])
    height, width = raster
    min_cell = min(length / size for length, size in zip(extent, reversed(shape), strict=True))
    _, forward, _, _ = camera_basis(camera)
    # Far-minus-near of the domain along the ENST camera's viewing axis.
    span = float(forward.abs() @ torch.tensor(extent, dtype=torch.float64))
    samples = max(2, math.ceil(span / min_cell - 1e-9))

    # Every ray is affine in depth. The stock sampler gives two points at
    # 1/4 and 3/4 of the interval, in the actual Y-reversed cell-center grid.
    anchors, half_ray_cells, _ = frustum_grid(shape, extent, camera, raster, samples=2, dtype=torch.float64)
    first, second = anchors[0]
    delta = second - first
    step_world = half_ray_cells[0, 0, 0] * (2 * min_cell / samples)
    # World-space box faces lie half a voxel outside outermost cell centers.
    xyz = torch.tensor(tuple(reversed(shape)), dtype=torch.float64)
    outer_faces = xyz / (xyz - 1)
    # Recover the inclusive box edges from the affine representation without
    # losing exact face hits to a few floating-point rounding bits.
    outer_faces += 16 * torch.finfo(torch.float64).eps
    image = torch.empty((height, width), dtype=torch.float64)
    row_stride = max(1, min(height, block_points // (width * samples)))
    for row in range(0, height, row_stride):
        stop = min(row + row_stride, height)
        depth_stride = max(1, block_points // ((stop - row) * width))
        total = torch.zeros((stop - row, width), dtype=torch.float64)
        for start in range(0, samples, depth_stride):
            end = min(start + depth_stride, samples)
            fraction = (torch.arange(start, end, dtype=torch.float64) + .5) / samples
            grid = first[row:stop] + (2 * fraction - .5)[:, None, None, None] * delta[row:stop]
            inside = (grid.abs() <= outer_faces).all(-1)
            values = F.grid_sample(density, grid.float()[None], mode='bilinear', padding_mode='border',
                                   align_corners=True)[0, 0]
            total += torch.sum(values * inside, dim=0, dtype=torch.float64)
        image[row:stop] = -torch.expm1(-extinction * total * step_world[row:stop])
    return image.numpy(), samples


def source_widths(linear):
    """Horizontal column span above each fraction of peak linear source opacity."""
    peak = float(linear.max())
    widths = {}
    for fraction in (.025, .05, .1):
        columns = np.flatnonzero(np.any(linear > fraction * peak, axis=0))
        widths[str(fraction)] = int(columns[-1] - columns[0] + 1) if columns.size else 0
    return widths


def render_panels(row, scene, shape, raster, views, *, show_frame, orbit=False):
    h, w = raster
    extent, base = scene['extent_xyz'], scene['camera']
    poses = [{'yaw': yaw, 'elevation': elevation, 'camera': orbit_camera(base, yaw, elevation), 'fields': {}}
             for yaw, elevation in views]
    labels = list(row['fields'])
    font = ImageFont.load_default(size=14)
    pose_labels = [f"yaw {p['yaw']:g}, elev {p['elevation']:g}" for p in poses]
    pad, header = 6, 30
    left = math.ceil(max(font.getlength(text) for text in pose_labels)) + 2 * pad
    if orbit:
        header = 44
        left = max(left, math.ceil(font.getlength(f'View {len(poses)}/{len(poses)}')) + 2 * pad,
                   math.ceil(font.getlength(f"Frame {row['frame']}")) + 2 * pad)
    column = max(w, math.ceil(max(font.getlength(text) for text in labels)) + 2 * pad)
    row_height = max(h, 24)
    size = (left + column * len(labels), header + row_height * (1 if orbit else len(poses)))
    if math.prod(size) > MAX_PANEL_PIXELS:
        raise ValueError('Preview panel is too large; lower --width or select fewer views')
    if show_frame:
        # Even dimensions allow 4:2:0 MP4 playback of the identical APNG panel.
        size = tuple(value + value % 2 for value in size)
    groups = [[i] for i in range(len(poses))] if orbit else [range(len(poses))]
    panels, destinations = [], []
    for index, group in enumerate(groups):
        panel = Image.new('RGB', size, '#202020')
        panels.append((panel, [poses[i] for i in group]))
        draw = ImageDraw.Draw(panel)
        if show_frame:
            draw.text((pad, 6), f"Frame {row['frame']}", font=font, fill='white')
        if orbit:
            draw.text((pad, 24), f'View {index + 1}/{len(poses)}', font=font, fill='white')
        for i, label in enumerate(labels):
            draw.text((left + i * column + column // 2, 6), label, font=font, anchor='mt', fill='white')
        for j, pose_index in enumerate(group):
            top = header + j * row_height
            draw.text((pad, top + (row_height - 16) // 2), pose_labels[pose_index], font=font, fill='white')
            destinations.append((panel, top + (row_height - h) // 2))
    extinction, ev = scene['medium']['extinction_scale'], scene['exposure_ev']
    with torch.no_grad():
        for i, (label, item) in enumerate(row['fields'].items()):
            x = left + i * column + (column - w) // 2
            volume = torch.from_numpy(load_field(item, shape))[None, None]
            for pose, (panel, y) in zip(poses, destinations, strict=True):
                linear, samples = opacity(volume, extent, pose['camera'], (h, w), extinction)
                pixels = encode_srgb(linear, ev)
                panel.paste(Image.fromarray(pixels), (x, y))
                pose['depth_samples'] = samples
                pose['fields'][label] = {'panel_box_xyxy': [x, y, x + w, y + h],
                                         'mean_linear_opacity': float(linear.mean()),
                                         'max_linear_opacity': float(linear.max())}
                if label == 'source':
                    pose['fields'][label]['widths_at_peak_fractions_px'] = source_widths(linear)
            del volume

    return panels


def render_panel(row, scene, shape, raster, views, *, show_frame):
    return render_panels(row, scene, shape, raster, views, show_frame=show_frame)[0]


def preview(manifest_path, scene_path, output, *, frame=None, views=((0., 0.),), width=None,
            clip=False, orbit=False, fps=None, ffmpeg=None):
    if output.exists():
        raise FileExistsError(output)
    if not views or any(not all(map(math.isfinite, pose)) for pose in views):
        raise ValueError('Finite yaw and elevation offsets required')
    if frame is not None and clip:
        raise ValueError('Select a single frame or the full clip')
    if orbit and (clip or len(views) < 2):
        raise ValueError('An orbit requires a single native frame and at least two ordered --view poses')
    animated = clip or orbit
    if (fps is not None or ffmpeg is not None) and not animated:
        raise ValueError('--fps and --ffmpeg require --clip or --orbit')
    fps = 8 if fps is None else fps
    if type(fps) is not int or not 1 <= fps <= 1000:
        raise ValueError('Clip frame rate must be between 1 and 1000')

    bindings = {'manifest_sha256': digest(manifest_path), 'scene_sha256': digest(scene_path)}
    manifest = admit_manifest(manifest_path)
    rows = manifest['records']
    if clip and len(rows) < 2:
        raise ValueError('Motion needs at least two frames in the film manifest. Use --frame for a still.')
    if not clip:
        if frame is None and len(rows) != 1:
            raise ValueError('Choose --frame or --clip for a multi-frame manifest')
        if frame is not None:
            rows = [row for row in rows if row['frame'] == frame]
            if not rows:
                raise ValueError('Selected frame is missing from this manifest')
    scene = json.loads(scene_path.read_text())
    quality = validate_config(scene, 'preview')
    extent, shape = scene['extent_xyz'], manifest['grid_zyx']
    native = projected_resolution(shape, extent, scene['camera'], quality['width'] / quality['height'])
    raster = preview_raster(native, width)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{output.name}.', dir=output.parent) as temporary:
        pending = Path(temporary)
        records, panels = [], []
        portable = manifest.get('path_basis') == MANIFEST_DIRECTORY
        for row in rows:
            fields = relative_bindings(row['fields'], output.resolve()) if portable else row['fields']
            for panel, poses in render_panels(row, scene, shape, raster, views, show_frame=animated, orbit=orbit):
                panels.append(panel)
                records.append({'frame': row['frame'], 'fields': fields, 'views': poses})
        report = {'complete': True, 'passed': True, 'bindings': bindings,
                  'grid_zyx': shape, 'extent_xyz': extent,
                  'cell_spacing_xyz': [length / cells for length, cells in zip(extent, reversed(shape), strict=True)],
                  'fit_native_raster_hw': list(native), 'resolution_hw': list(raster),
                  'extinction_per_world_unit': scene['medium']['extinction_scale'], 'exposure_ev': scene['exposure_ev'],
                  'renderer': 'CPU Torch absorption opacity, 1-exp(-extinction * integral of source-unit density in world space)',
                  'sampling': 'ENST camera rays, midpoint trilinear samples, cell-centered Y-reversed CZYX, vacuum outside',
                  'display': 'Shared scene exposure followed by sRGB encoding and clipping',
                  'preview': 'preview.png'}
        if portable:
            report['path_basis'] = MANIFEST_DIRECTORY
        path = pending / 'preview.png'
        if animated:
            from neural_flow_style.rendering.media import animation

            report.update(records=records, fps=fps, frames=[record['frame'] for record in records])
            if orbit:
                report['camera_motion'] = 'Ordered camera poses on one frozen native frame'
            report['movie'] = animation(panels, path, fps, ffmpeg)
        else:
            panels[0].save(path)
            report.update(records[0])
        report['preview_sha256'] = digest(path)
        if bindings != {'manifest_sha256': digest(manifest_path), 'scene_sha256': digest(scene_path)}:
            raise ValueError('Scene or film manifest changed during preview')
        if any(digest(item['path']) != item['sha256'] for row in rows for item in row['fields'].values()):
            raise ValueError('Selected native field changed during preview')
        write_json(pending / 'report.json', report)
        if output.exists():
            raise FileExistsError(output)
        pending.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True, help='Verified native fields from nfs enst film-inputs')
    parser.add_argument('--scene', type=Path, default=RESOURCE_ROOT / 'configs/smoke-front-volume-v1.json')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--frame', type=int, help='Native frame number for a still')
    selection.add_argument('--clip', action='store_true', help='Animate all consecutive manifest frames at each fixed view')
    parser.add_argument('--orbit', action='store_true', help='Animate the ordered --view poses on one frozen frame')
    parser.add_argument('--fps', type=int, help='Animation frames per second (default: 8)')
    parser.add_argument('--ffmpeg', type=Path, help='Optional FFmpeg with libx264 to also write an animation as MP4')
    parser.add_argument('--view', type=float, nargs=2, action='append', metavar=('YAW', 'ELEVATION'),
                        help='Repeat to select yaw and signed elevation offset from the scene camera, in degrees')
    parser.add_argument('--width', type=int, help='Per-field pixel width limit, rounded down to the scene aspect')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    try:
        preview(args.manifest, args.scene, args.output, frame=args.frame, views=args.view or [(0., 0.)],
                width=args.width, clip=args.clip, orbit=args.orbit, fps=args.fps, ffmpeg=args.ffmpeg)
    except (ValueError, OSError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    main()
