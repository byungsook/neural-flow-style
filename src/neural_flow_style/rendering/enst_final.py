"""Optional, matched Mitsuba source/result films for ENST density manifests.

Density caches and network training remain separate from offline rendering.
Only final EXR/PNG films are retained; temporary VOL data is supplied through
the existing qualified scene adapter. The whole admitted sequence is rendered
unless a diagnostic frame range is explicitly selected.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.paths import PACKAGE_ROOT, RESOURCE_ROOT
from neural_flow_style.rendering.media import gif_durations
from neural_flow_style.rendering.scene import validate_config
from neural_flow_style.rendering.volpath_film import render_volpath_film
from neural_flow_style.runtime.execution import GIB, configure_torch, digest, launch_worker, storage_admit


def matches_cache(manifest, cache_identity, *, source_units=False):
    """Match immutable source data independently of a physical export's CNN divisor."""
    bound = manifest.get('cache')
    if not isinstance(bound, dict):
        return False
    if not source_units:
        return bound == cache_identity
    divisor = bound.get('normalization')
    if type(divisor) not in (int, float) or not math.isfinite(divisor) or divisor <= 0:
        return False
    # Historical unit-divisor results are already in the cache's physical units.
    if manifest.get('density_units', 'source_cache' if divisor == 1 else None) != 'source_cache':
        return False
    return bound == {**cache_identity, 'normalization': divisor}


def result_inputs(manifest_path, cache, *, source_units=False, with_manifest=False):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get('complete') is not True or manifest.get('grid_xyz') != list(reversed(cache.shape_zyx))
            or manifest.get('frame_count') != len(manifest.get('saved', []))):
        raise ValueError('Complete ENST native density manifest required')
    if 'cache' in manifest:
        if not matches_cache(manifest, cache.identity, source_units=source_units):
            raise ValueError('ENST source/result cache identities differ')
    elif 'identity_sha256' in manifest:
        identity_path = manifest_path.parent.parent / 'identity.json'
        if (digest(identity_path) != manifest['identity_sha256']
                or not matches_cache(json.loads(identity_path.read_text()), cache.identity, source_units=source_units)):
            raise ValueError('Direct ENST source binding changed')
    else:
        raise ValueError('ENST result manifest has no source-cache binding')
    records = {}
    for item in manifest['saved']:
        frame = item['frame']
        path = (manifest_path.parent / item['path']).resolve()
        # Direct manifests live inside density/, while direct receipts use
        # output-relative density/NNN.npz. Preserve that explicit convention.
        if 'identity_sha256' in manifest:
            path = (manifest_path.parent.parent / item['path']).resolve()
        if (frame in records or frame not in cache.frames or not path.is_relative_to(manifest_path.parent)
                or digest(path) != item['sha256']):
            raise ValueError('Unsafe, duplicate or changed ENST result frame')
        records[frame] = {'path': path, 'sha256': item['sha256']}
    return (records, manifest) if with_manifest else records


def load_source(cache, frame):
    """Read the original physical density. Source archives may also contain velocity."""
    return load_result({'path': cache.paths[frame], 'sha256': cache.entries[frame]['sha256']},
                       cache.shape_zyx, allow_other_fields=True)


def load_result(record, shape, *, allow_other_fields=False):
    path = record['path']
    if digest(path) != record['sha256']:
        raise ValueError('ENST result changed during rendering')
    with np.load(path, allow_pickle=False) as archive:
        if 'density' not in archive.files or (not allow_other_fields and set(archive.files) != {'density'}):
            raise ValueError('A scalar ENST density export is required')
        values = archive['density'].copy()
    if values.shape != (1, *shape) or values.dtype != np.float32 or not np.isfinite(values).all() or float(values.min()) < 0:
        raise ValueError('Finite nonnegative native float32 ENST density required')
    return torch.from_numpy(values)[None]


def render(args):
    from neural_flow_style.rendering.mitsuba import Renderer

    configure_torch(257)
    cache = DensityFrames(args.cache)
    inputs = result_inputs(args.results, cache, source_units=True)
    scene = json.loads(args.scene.read_text())
    quality = validate_config(scene, args.preset)
    frames = tuple(sorted(inputs)) if args.start is None else tuple(range(args.start, args.start + args.frames))
    if not frames or set(frames) - set(inputs):
        raise ValueError('Requested ENST rendering frames are missing')
    if args.start is None and frames != cache.frames:
        raise ValueError('Full ENST rendering requires every source frame; select --start for a diagnostic range')
    sources = {name: digest(PACKAGE_ROOT / Path(name.replace('.', '/')).with_suffix('.py'))
               for name in ('rendering.enst_final', 'rendering.volpath_film', 'rendering.media',
                            'rendering.mitsuba', 'rendering.scene', 'data.enst', 'runtime.execution', 'runtime.linux')}
    bindings = {'scene_sha256': digest(args.scene), 'result_manifest_sha256': digest(args.results)}
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'schema_version': 1, 'complete': False, 'passed': False, 'renderer': 'Mitsuba ordinary volpath',
              'variant': args.variant, 'quality': quality, 'scene': scene, 'bindings': bindings,
              'source': sources, 'cache': cache.identity, 'frames': list(frames), 'saved': [],
              'gradients_tested': False, 'optimization_executed': False, 'denoising': False,
              'camera_policy': 'One fixed scene for source/result and every frame',
              'hide_emitters': True, 'density_majorant': args.density_majorant,
              'density_units': 'source_cache',
              'display': 'Fixed scene exposure then sRGB; no per-frame/result normalization',
              'scope': 'Offline scattering-render adaptation; no Mantra/paper-film equivalence claim'}
    began = time.perf_counter()
    movie = []
    try:
        for frame in frames:
            storage_admit(args.output, additional=int(np.prod(cache.shape_zyx)) * 8 + quality['width'] * quality['height'] * 96,
                          cap=args.artifact_gib * GIB)
            source = load_source(cache, frame)
            styled = load_result(inputs[frame], cache.shape_zyx)
            majorant = args.density_majorant
            if max(float(source.max()), float(styled.max())) >= majorant:
                raise ValueError('ENST density exceeds the declared fixed rendering majorant')
            films, entries = {}, {}
            for label, density in (('source', source), ('stylized', styled)):
                renderer = Renderer(scene, (quality['width'], quality['height']), density, majorant,
                                    args.variant, args.output, integrator='volpath', hide_emitters=True)
                path = args.output / f'{frame:03d}-{label}.exr'
                films[label], entries[label] = render_volpath_film(
                    renderer, density, spp=quality['spp'], seed=scene['seed'] + 97 * frame,
                    batch_spp=quality['batch_spp'], exr_path=path, exposure_ev=scene['exposure_ev'],
                )
                del renderer
            pair = Image.new('RGB', (quality['width'] * 2, quality['height'] + 28), (20, 20, 20))
            for index, label in enumerate(('source', 'stylized')):
                pair.paste(films[label], (index * quality['width'], 28))
                ImageDraw.Draw(pair).text((index * quality['width'] + 8, 7), f'{label} - frame {frame:03d}', fill='white')
            pair.save(args.output / f'{frame:03d}-comparison.png')
            animation = films['stylized'].resize((320, round(320 * quality['height'] / quality['width'])), Image.Resampling.LANCZOS)
            canvas = Image.new('RGB', (animation.width, animation.height + 20), (20, 20, 20))
            canvas.paste(animation)
            ImageDraw.Draw(canvas).text((8, animation.height + 3), f'ENST - frame {frame:03d}', fill='white')
            movie.append(canvas)
            report['saved'].append({'frame': frame, 'result_density_sha256': inputs[frame]['sha256'],
                                    'density_majorant': majorant, 'films': entries,
                                    'comparison_sha256': digest(args.output / f'{frame:03d}-comparison.png')})
            print(json.dumps({'frame': frame, 'completed_pairs': len(report['saved']), 'total': len(frames)}), flush=True)
        if len(movie) > 1:
            path = args.output / 'sequence.gif'
            durations = gif_durations(len(movie))
            movie[0].save(path, save_all=True, append_images=movie[1:], duration=durations, loop=0, disposal=2)
            with Image.open(path) as image:
                if image.n_frames != len(frames):
                    raise ValueError('ENST animation is missing frames')
                elapsed = 0
                for index in range(image.n_frames):
                    image.seek(index)
                    elapsed += image.info['duration']
                if elapsed != sum(durations):
                    raise ValueError('ENST animation timing changed during encoding')
            report['animation'] = {'path': path.name, 'sha256': digest(path), 'frames': len(frames),
                                   'duration_ms': sum(durations)}
        cache.verify()
        if (digest(args.scene) != bindings['scene_sha256'] or digest(args.results) != bindings['result_manifest_sha256']
                or sources != {name: digest(PACKAGE_ROOT / Path(name.replace('.', '/')).with_suffix('.py')) for name in sources}
                or any(digest(item['path']) != item['sha256'] for item in inputs.values())):
            raise ValueError('ENST final-render inputs or implementation changed')
        report.update(complete=True, passed=True, storage=storage_admit(args.output, cap=args.artifact_gib * GIB))
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter() - began
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'results', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--scene', type=Path, default=RESOURCE_ROOT / 'configs/enst-smoke-perspective-v1.json')
    parser.add_argument('--preset', choices=('preview', 'production', 'highres'), default='production')
    parser.add_argument('--variant', choices=('cuda_ad_rgb', 'llvm_ad_rgb'), default='cuda_ad_rgb')
    parser.add_argument('--artifact-gib', type=int, default=4)
    parser.add_argument('--density-majorant', type=float, default=2.1,
                        help='One fixed bound shared by source/result and the complete sequence')
    parser.add_argument('--start', type=int)
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--python', type=Path, help='Python from the separately locked Mitsuba environment')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.frames < 1 or args.artifact_gib < 1 or not np.isfinite(args.density_majorant) or args.density_majorant <= 0:
        parser.error('Positive frame/artifact counts and a finite positive density majorant required')
    if args.worker:
        render(args)
        return
    owner_dir = args.output.parent / (args.output.name + '-owner')
    executable = str(args.python.absolute()) if args.python else sys.executable
    launch_worker(
        [executable, '-m', 'neural_flow_style.rendering.enst_final', *sys.argv[1:], '--worker'],
        owner_dir, timeout=24 * 3600, cpu_cores=8,
    )


if __name__ == '__main__':
    main()
