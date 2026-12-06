"""Stream hash-bound native volume films through one explicit Mitsuba scene.

This accepts a renderer input manifest rather than an optimizer checkpoint.
Temporary VOL data is discarded by the existing scene adapter. Every field and
frame shares camera, medium, lighting, exposure and one density majorant.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

from neural_flow_style.paths import PACKAGE_ROOT, RESOURCE_ROOT
from neural_flow_style.runtime.execution import digest


MANIFEST_DIRECTORY = 'manifest_directory'


def relative_bindings(bindings, directory):
    result = {}
    for label, item in bindings.items():
        if 'by_frame' in item:
            result[label] = {'by_frame': relative_bindings(item['by_frame'], directory)}
        else:
            result[label] = {**item, 'path': os.path.relpath(item['path'], directory)}
    return result


def frame_manifest(manifest, row, directory=None):
    """Select one admitted frame, including its producer bindings and training evidence."""
    frame = row['frame']
    shot = dict(manifest, frame_count=1, records=[row])
    if isinstance(manifest.get('producer'), dict):
        shot['producer'] = {
            label: dict(producer, by_frame={str(frame): producer['by_frame'][str(frame)]})
            if isinstance(producer, dict) and 'by_frame' in producer else producer
            for label, producer in manifest['producer'].items()
        }
    if 'training_split' in manifest:
        split = manifest['training_split']
        shot['training_split'] = dict(split, results={
            label: dict(evidence, frames=[item for item in evidence['frames'] if item['frame'] == frame])
            for label, evidence in split['results'].items()
        })
    if directory is not None and shot.get('path_basis') == MANIFEST_DIRECTORY:
        shot['records'] = [dict(row, fields=relative_bindings(row['fields'], directory))]
        shot['producer'] = relative_bindings(shot['producer'], directory)
    return shot


def admit_receipt(directory, binding):
    if not isinstance(binding, dict) or not isinstance(binding.get('path'), str):
        raise ValueError('Expected a producer receipt path')
    receipt = (directory / binding['path']).resolve()
    if not receipt.is_file() or digest(receipt) != binding.get('sha256'):
        raise ValueError('Producer receipt missing or checksum changed')
    binding['path'] = str(receipt)
    return receipt


def admit_manifest(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    records = data.get('records', [])
    shape = data.get('grid_zyx')
    if (data.get('complete') is not True or data.get('passed') is not True
            or type(data.get('frame_count')) is not int or not records or data['frame_count'] != len(records)
            or not isinstance(shape, list) or len(shape) != 3
            or any(type(size) is not int or size < 2 for size in shape)):
        raise ValueError('Complete native volume manifest with an explicit ZYX grid required')
    frames, labels = [], None
    for row in records:
        frame, fields = row.get('frame'), row.get('fields')
        if type(frame) is not int or frame < 0 or not isinstance(fields, dict) or not fields:
            raise ValueError('Nonnegative frame and named scalar fields required')
        frames.append(frame)
        if labels is None:
            labels = tuple(fields)
        if tuple(fields) != labels:
            raise ValueError('Every frame must contain the same ordered fields')
        for label, item in fields.items():
            if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', label):
                raise ValueError('Unsafe field label')
            source = Path(item['path'])
            source = source if source.is_absolute() else path.parent / source
            if not source.is_file() or source.suffix != '.npz' or digest(source) != item.get('sha256'):
                raise ValueError('Native field missing or checksum changed')
            item['path'] = str(source.resolve())
    producers = data.get('producer', {})
    portable = data.get('path_basis') == MANIFEST_DIRECTORY
    independently_fitted = isinstance(producers, dict) and any(
        isinstance(item, dict) and 'by_frame' in item for item in producers.values())
    has_split = 'training_split' in data
    if has_split:
        from neural_flow_style.diagnostics.enst_frame_use import SPLIT_SCOPE, film_result_split
        if 'source' not in labels or not isinstance(data['training_split'], dict):
            raise ValueError('The training split requires an admitted source and producer receipts')
        source_hashes = {row['frame']: row['fields']['source']['sha256'] for row in records}
        splits = {}
    if portable or independently_fitted or has_split:
        if not isinstance(producers, dict) or set(producers) != set(labels):
            raise ValueError('Each field needs its original producer receipt')
        rows = {str(row['frame']): row for row in records}
        for label, producer in producers.items():
            if isinstance(producer, dict) and 'by_frame' in producer:
                series = producer['by_frame']
                if not isinstance(series, dict) or set(series) != rows.keys():
                    raise ValueError('Each independently fitted frame needs its own producer receipt')
                for frame, item in series.items():
                    receipt = admit_receipt(path.parent, item)
                    fit = json.loads(receipt.read_text())
                    field = rows[frame]['fields'][label]
                    if (fit.get('frame') != rows[frame]['frame'] or not any(
                            snapshot.get('fine_steps') == item.get('fine_steps') and snapshot.get('sha256') == field['sha256']
                            for snapshot in fit.get('snapshots', []))):
                        raise ValueError('Direct producer differs from the selected frame or snapshot')
            else:
                receipt = admit_receipt(path.parent, producer)
                if has_split and label != 'source' and 'fine_steps' not in producer:
                    result_hashes = {row['frame']: row['fields'][label]['sha256'] for row in records}
                    evidence = film_result_split(json.loads(receipt.read_bytes()), producer['sha256'],
                                                 producers['source']['sha256'], source_hashes, result_hashes)
                    if evidence is not None:
                        splits[label] = evidence
    if has_split and data['training_split'] != {'scope': SPLIT_SCOPE, 'results': splits}:
        raise ValueError('The film training-split evidence differs from its producer or selected frames')
    if sorted(set(frames)) != frames or frames != list(range(frames[0], frames[0] + len(frames))):
        raise ValueError('Unique consecutive ordered frames required; no missing or interpolated frames')
    return data


def load_field(item, shape):
    path = Path(item['path'])
    if digest(path) != item['sha256']:
        raise ValueError('Admitted native field changed')
    with np.load(path, allow_pickle=False) as archive:
        values = archive['density'].copy()
    while values.ndim > 3 and values.shape[0] == 1:
        values = values[0]
    if (tuple(values.shape) != tuple(shape) or values.dtype != np.float32
            or not np.isfinite(values).all() or bool((values < 0).any())):
        raise ValueError('Finite nonnegative native float32 scalar density required')
    return values


def render(args):
    import torch
    from neural_flow_style.rendering.mitsuba import Renderer, check_versions
    from neural_flow_style.rendering.scene import validate_config
    from neural_flow_style.rendering.volpath_film import render_volpath_film
    from neural_flow_style.runtime.execution import GIB, configure_torch, storage_admit

    configure_torch(257)
    data = admit_manifest(args.manifest)
    scene = json.loads(args.scene.read_text())
    scene['presets'][args.preset] = dict(scene['presets'][args.preset])
    if args.spp is not None:
        scene['presets'][args.preset]['spp'] = args.spp
    if args.batch_spp is not None:
        scene['presets'][args.preset]['batch_spp'] = args.batch_spp
    quality = validate_config(scene, args.preset)
    maximum = max(float(load_field(item, data['grid_zyx']).max())
                  for row in data['records'] for item in row['fields'].values())
    majorant = max(.1, math.ceil(maximum * 1.05 * 10) / 10) if args.density_majorant is None else args.density_majorant
    if not math.isfinite(majorant) or majorant <= maximum:
        raise ValueError('The shared density majorant must exceed every admitted field')
    sources = {name: digest(PACKAGE_ROOT / Path(name.replace('.', '/')).with_suffix('.py'))
               for name in ('rendering.volume_sequence', 'rendering.volpath_film', 'rendering.mitsuba',
                            'rendering.scene', 'runtime.execution', 'runtime.linux')}
    bindings = {'manifest_sha256': digest(args.manifest), 'scene_resource_sha256': digest(args.scene)}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'scene-config.json').write_text(json.dumps(scene, indent=2) + '\n')
    report = {'passed': False, 'complete': False, 'frames': [row['frame'] for row in data['records']],
              'grid_zyx': data['grid_zyx'], 'renderer': 'Mitsuba ordinary volpath', 'variant': args.variant,
              'versions': check_versions(), 'scene': scene, 'quality': quality, 'density_majorant': majorant,
              'hide_emitters': True, 'denoising': False, 'optimization_executed': False, 'gradients_tested': False,
              'display': 'Fixed scene exposure then sRGB; no per-frame or per-field normalization',
              'camera_policy': 'One explicit scene camera for every field and every actual frame',
              'temporary_volume_storage': True, 'bindings': bindings, 'source': sources, 'saved': [],
              'producer': data.get('producer', {}),
              'scope': 'Complete input-manifest films; optimizer/source qualification remains with original producer receipts; no author-film equivalence'}
    began = time.perf_counter()
    if data.get('path_basis') == MANIFEST_DIRECTORY:
        report['path_basis'] = MANIFEST_DIRECTORY
        report['producer'] = relative_bindings(data['producer'], args.output.resolve())
    # The geometry and majorant are fixed. Renderer.mean uploads the current density for each film.
    renderer = None
    try:
        for row in data['records']:
            frame, films = row['frame'], {}
            for label, item in row['fields'].items():
                storage_admit(args.output, additional=int(np.prod(data['grid_zyx']))*8
                              + quality['width']*quality['height']*32, cap=args.artifact_gib*GIB)
                values = load_field(item, data['grid_zyx'])
                density = torch.from_numpy(values)[None, None]
                if renderer is None:
                    renderer = Renderer(scene, (quality['width'], quality['height']), density, majorant,
                                        args.variant, args.output, integrator='volpath', hide_emitters=True)
                exr = args.output / f'{frame:03d}-{label}.exr'
                _, metadata = render_volpath_film(
                    renderer, density, spp=quality['spp'], seed=scene['seed'] + 97 * frame,
                    batch_spp=quality['batch_spp'], exr_path=exr, exposure_ev=scene['exposure_ev'],
                )
                films[label] = {'density_sha256': item['sha256'], **metadata}
            report['saved'].append({'frame': frame, 'films': films})
            (args.output/'report.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({'frame': frame, 'completed': len(report['saved']), 'total': len(data['records'])}), flush=True)
        admit_manifest(args.manifest)
        if digest(args.manifest) != bindings['manifest_sha256'] or digest(args.scene) != bindings['scene_resource_sha256']:
            raise ValueError('Sequence scene or manifest changed')
        for name, value in sources.items():
            if digest(PACKAGE_ROOT / Path(name.replace('.', '/')).with_suffix('.py')) != value:
                raise ValueError('Executed sequence renderer source changed')
        report.update(passed=True, complete=True)
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter() - began
        (args.output/'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--python', type=Path, required=True, help='Python from the isolated Mitsuba environment')
    parser.add_argument('--scene', type=Path, default=RESOURCE_ROOT/'configs/smoke-front-volume-v1.json')
    parser.add_argument('--preset', choices=('preview', 'production', 'highres'), default='preview')
    parser.add_argument('--spp', type=int)
    parser.add_argument('--batch-spp', type=int)
    parser.add_argument('--density-majorant', type=float, help='One fixed bound shared by every field/frame')
    parser.add_argument('--variant', choices=('cuda_ad_rgb', 'llvm_ad_rgb'), default='cuda_ad_rgb')
    parser.add_argument('--artifact-gib', type=float, default=2.)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not math.isfinite(args.artifact_gib) or args.artifact_gib <= 0:
        parser.error('Positive finite artifact allowance required')
    if args.worker:
        result = render(args)
        print(json.dumps({'passed': result['passed'], 'frames': len(result['frames'])}))
        return
    from neural_flow_style.runtime.execution import launch_worker
    owner = args.output.with_name(args.output.name + '-owner')
    command = [str(args.python.absolute()), '-m', 'neural_flow_style.rendering.volume_sequence',
               *sys.argv[1:], '--worker']
    launch_worker(command, owner, timeout=24 * 3600, cpu_cores=8)


if __name__ == '__main__':
    main()
