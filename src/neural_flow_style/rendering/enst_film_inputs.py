"""Bind a common render manifest to an ENST source and its saved results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.diagnostics.enst_frame_use import SPLIT_SCOPE, film_result_split
from neural_flow_style.features.export import digest
from neural_flow_style.rendering.enst_final import matches_cache, result_inputs
from neural_flow_style.rendering.volume_sequence import MANIFEST_DIRECTORY, relative_bindings


def fit_snapshot(path, step, cache, frames, report):
    frame = report.get('frame')
    if (report.get('complete') is not True or report.get('passed') is not True
            or type(frame) is not int or frame not in frames
            or not matches_cache(report, cache.identity, source_units=True)
            or ('source' in report and report['source'] != cache.entries[frame])):
        raise ValueError('A completed single-frame fit for this source and frame is required')
    selected = [item for item in report['snapshots'] if item['fine_steps'] == step]
    if len(selected) != 1:
        raise ValueError(f'Exactly one Eulerian fit snapshot is required at fine step {step}')
    snapshot = selected[0]
    field = (path.parent / snapshot['path']).resolve()
    if not field.is_relative_to(path.parent.resolve()) or field.suffix != '.npz' or digest(field) != snapshot['sha256']:
        raise ValueError('Eulerian fit snapshot is missing or changed')
    return {'path': field, 'sha256': snapshot['sha256']}


def fit_inputs(paths, step, cache, frames):
    if len(paths) != len(frames):
        raise ValueError('Supply one completed single-frame fit for every selected source frame')
    items, receipts = {}, {}
    settings = None
    for path in paths:
        path = Path(path).resolve()
        receipt = {'path': str(path), 'sha256': digest(path), 'fine_steps': step}
        report = json.loads(path.read_text())
        snapshot = fit_snapshot(path, step, cache, frames, report)
        frame = report['frame']
        if frame in items:
            raise ValueError(f'Duplicate Direct fit for source frame {frame}')
        if len(frames) > 1:
            # The realized octaves include artwork sizes, loss ray specifications and bounds.
            keys = ('mode', 'transport', 'artwork_sha256', 'style_size', 'octave_style_scale', 'feature_sha256',
                    'layers', 'octaves', 'scene_sha256', 'loss_optics', 'view_groups', 'camera_yaws',
                    'camera_elevation_offsets', 'training_camera_poses', 'learning_rate', 'determinism',
                    'minimum_density_scale', 'maximum_scale', 'maximum_cells', 'training_patch_units', 'cnn_octave_patch')
            current = {key: report.get(key) for key in keys}
            current['normalization'] = report['cache']['normalization']
            if not current['artwork_sha256'] or not current['octaves'] or not current['mode']:
                raise ValueError('A Direct sequence requires fits with recorded artwork, octaves and control mode')
            # Only updates through the selected snapshot can affect this field.
            if len(current['octaves']) > 1:
                current['coarse_iterations'] = report.get('coarse_iterations', report.get('iterations'))
            if settings is not None and settings != current:
                raise ValueError('Direct fits must use the same artwork, scale and fitting settings throughout the clip')
            settings = current
        items[frame] = snapshot
        receipts[str(frame)] = receipt
    producer = receipts[str(frames[0])] if len(frames) == 1 else {'by_frame': receipts}
    return items, producer


def prepare(args):
    cache = DensityFrames(args.cache)
    frames = cache.frames if args.start is None else tuple(range(args.start, args.start + args.frames))
    if not frames or set(frames) - set(cache.frames):
        raise ValueError('Select a nonempty contiguous range of source frames')
    fields = {'source': {frame: {'path': cache.paths[frame], 'sha256': cache.entries[frame]['sha256']} for frame in frames}}
    producers = {'source': {'path': str(cache.manifest), 'sha256': cache.manifest_sha256}}
    # Repeating a fit label binds independently optimized frames to the same film column.
    split_results = {}
    show_split = getattr(args, 'show_training_split', False)
    requests = {}
    for label, *arguments in args.inputs:
        if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', label) or label == 'source':
            raise ValueError('Unique lowercase film labels are required')
        requests.setdefault(label, []).append(arguments)
    for label, group in requests.items():
        if all(len(entry) == 2 for entry in group):
            steps = {int(step) for _, step in group}
            if len(steps) != 1:
                raise ValueError('Use the same fine step for each frame of a Direct fit label')
            items, producer = fit_inputs([path for path, _ in group], steps.pop(), cache, frames)
        elif len(group) == 1 and len(group[0]) == 1:
            path = Path(group[0][0]).resolve()
            producer = {'path': str(path), 'sha256': digest(path)}
            items, report = result_inputs(path, cache, source_units=True, with_manifest=True)
            if show_split:
                source_hashes = {frame: cache.entries[frame]['sha256'] for frame in frames}
                result_hashes = {frame: item['sha256'] for frame, item in items.items()}
                evidence = film_result_split(report, producer['sha256'], cache.manifest_sha256, source_hashes, result_hashes)
                if evidence is not None:
                    split_results[label] = evidence
        else:
            raise ValueError('Unique lowercase film labels are required for each result or sequence of fits')
        if set(frames) - set(items):
            raise ValueError('Result frames are missing')
        fields[label], producers[label] = items, producer
    records = [{'frame': frame, 'fields': {
        label: {'path': str(items[frame]['path']), 'sha256': items[frame]['sha256']} for label, items in fields.items()
    }} for frame in frames]
    cache.verify()
    receipts = [receipt for item in producers.values() for receipt in
                (item['by_frame'].values() if 'by_frame' in item else [item])]
    if any(digest(Path(item['path'])) != item['sha256'] for item in receipts):
        raise ValueError('A producer receipt changed during manifest preparation')
    manifest = {'complete': True, 'passed': True, 'grid_zyx': list(cache.shape_zyx),
                'frame_count': len(records), 'records': records, 'producer': producers}
    if show_split:
        manifest['training_split'] = {'scope': SPLIT_SCOPE, 'results': split_results}
    if getattr(args, 'relative_paths', False):
        base = args.output.resolve().parent
        manifest['producer'] = relative_bindings(producers, base)
        for record in records:
            record['fields'] = relative_bindings(record['fields'], base)
        manifest['path_basis'] = MANIFEST_DIRECTORY
    with args.output.open('x') as stream:
        json.dump(manifest, stream, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--relative-paths', action='store_true',
                        help='Record producer and density paths relative to this manifest for a movable shot directory.')
    parser.add_argument('--show-training-split', action='store_true',
                        help='Report each selected source frame’s recorded CNN training split and exact file matches.')
    parser.add_argument('--start', type=int)
    parser.add_argument('--frames', type=int)
    parser.add_argument('--result', dest='inputs', nargs=2, action='append', default=[], metavar=('LABEL', 'MANIFEST'))
    parser.add_argument('--fit', dest='inputs', nargs=3, action='append', metavar=('LABEL', 'REPORT', 'FINE_STEP'),
                        help='Repeat a label with one same-settings Direct report per frame to bind a fitted clip.')
    args = parser.parse_args()
    if (args.start is None) != (args.frames is None):
        parser.error('--start and --frames must be supplied together')
    prepare(args)


if __name__ == '__main__':
    main()
