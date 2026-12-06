"""Build native source/temporal/control review panels from a saved comparison."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import PACKAGE_ROOT

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.diagnostics.temporal import fingerprints as temporal_fingerprints, paired_configuration
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.recipes.catalog import ROOT


def validate_images(images: np.ndarray, frames: list[int]) -> None:
    if (images.ndim != 5 or images.shape[:3] != (len(frames), 3, 3) or len(frames) < 2
            or min(images.shape[-2:]) < 1 or images.dtype != np.float32 or not np.isfinite(images).all()
            or any(type(frame) is not int for frame in frames)
            or frames != list(range(frames[0], frames[0] + len(frames)))
            or float(images.min()) < 0 or float(images.max()) > 1):
        raise ValueError('Consecutive frames and normalized float32 source/temporal/control RGB images required')
    if not np.array_equal(images, np.repeat(images[:, :, :1], 3, axis=2)):
        raise ValueError('Grayscale proxy images required for lossless grayscale GIF encoding')


def make_panels(images: np.ndarray, frames: list[int]) -> list[Image.Image]:
    validate_images(images, frames)
    height, width = images.shape[-2:]
    panels = []
    for images_at_frame, frame in zip(images, frames):
        panel = Image.new('RGB', (3 * width, height + 26), '#202020')
        pixels = np.concatenate(tuple(images_at_frame), axis=2).transpose(1, 2, 0)
        panel.paste(Image.fromarray(np.uint8(pixels * 255)), (0, 26))
        draw = ImageDraw.Draw(panel)
        for index, label in enumerate(('source', 'temporal on', 'temporal off')):
            draw.text((index * width + 5, 7), f'{frame}: {label}', fill='white')
        panels.append(panel)
    return panels


def make_gallery(panels: list[Image.Image]) -> Image.Image:
    if not panels or any(panel.size != panels[0].size for panel in panels):
        raise ValueError('Matching nonempty panels required')
    width, height = panels[0].size
    columns = min(2, len(panels))
    gallery = Image.new('RGB', (columns * width, 30 + math.ceil(len(panels) / columns) * height), '#202020')
    ImageDraw.Draw(gallery).text((5, 8), 'Native front views: source | temporal on | temporal off; no contrast adjustment', fill='white')
    for index, panel in enumerate(panels):
        gallery.paste(panel, (index % columns * width, 30 + index // columns * height))
    return gallery


def verify_receipts(comparison: dict, reports_sha256: list[str], owners_sha256: list[str],
                    profile: str, cache_manifest_sha256: str) -> None:
    if (comparison.get('complete') is not True or type(comparison.get('passed')) is not bool
            or comparison.get('reports_sha256') != reports_sha256 or comparison.get('owners_sha256') != owners_sha256
            or comparison.get('profile') != profile or comparison.get('cache_manifest_sha256') != cache_manifest_sha256
            or comparison.get('source_sha256') != temporal_fingerprints()):
        raise ValueError('Completed current comparison bound to these exact ordered trials required')


def inspect(run: Path, repeat: Path, control: Path, comparison_directory: Path, output: Path) -> dict:
    paths = [path.resolve() for path in (run, repeat, control)]
    if len(set(paths)) != 3:
        raise ValueError('Three distinct trial directories required')
    hashes = {}

    def read(path):
        hashes[str(path.resolve())] = digest(path)
        return json.loads(path.read_text())

    reports = [read(path / 'run/report.json') for path in paths]
    owners = [read(path / 'owner.json') for path in paths]
    for report, owner, improvement in zip(reports, owners, (True, True, False)):
        admit(report, owner, require_improvement=improvement)
    paired_configuration(reports, owners)
    profile = reports[0]['profile']
    sources = {**source_identity(profile), **temporal_fingerprints(),
               Path(__file__).name: digest(Path(__file__).resolve())}
    comparison = read(comparison_directory / 'report.json')
    comparison_owner = read(comparison_directory / 'owner.json')
    verify_receipts(comparison, [hashes[str(path / 'run/report.json')] for path in paths],
                    [hashes[str(path / 'owner.json')] for path in paths], profile,
                    reports[0]['identity']['cache_manifest'])
    admit_owner(comparison_owner, comparison['passed'])
    frames = [entry['frame'] for entry in reports[0]['evaluation']]
    if (frames != list(range(70, 90))
            or any([entry['frame'] for entry in report['evaluation']] != frames for report in reports)
            or any(report['grid_xyz'] != [200, 300, 200] for report in reports)):
        raise ValueError('Complete native fire_seq frames70–89 required; no subsampling')
    images = []
    for index, frame in enumerate(frames):
        pair = []
        source_image = None
        for arm in (0, 2):
            entry = reports[arm]['evaluation'][index]
            arrays = load_arrays(paths[arm], reports[arm], entry)
            hashes[str(paths[arm] / 'run' / entry['path'])] = entry['sha256']
            if source_image is None:
                source_image = arrays['original_image'][0].copy()
            elif not np.array_equal(source_image, arrays['original_image'][0]):
                raise ValueError('Temporal/control source films differ')
            pair.append(arrays['stylized_image'][0].copy())
            del arrays
        repeat_entry = reports[1]['evaluation'][index]
        repeat_path = paths[1] / 'run' / repeat_entry['path']
        if digest(repeat_path) != repeat_entry['sha256']:
            raise ValueError('Independent-repeat artifact changed after comparison')
        hashes[str(repeat_path)] = repeat_entry['sha256']
        images.append(np.stack([source_image, *pair]))
        print(json.dumps({'phase': 'loaded', 'frame': frame}), flush=True)
    images = np.stack(images)
    if images.shape != (20, 3, 3, 300, 200):
        raise ValueError('Native300x200 three-panel images required')
    panels = make_panels(images, frames)
    make_gallery(panels).save(output / 'gallery.png')
    palette = np.repeat(np.arange(256, dtype=np.uint8), 3).tolist()
    gif_frames = [panel.convert('L').convert('P') for panel in panels]
    for panel in gif_frames:
        panel.putpalette(palette)
    gif_frames[0].save(output / 'comparison.gif', save_all=True, append_images=gif_frames[1:],
                       duration=100, loop=0, optimize=False, disposal=2)
    np.savez_compressed(output / 'images.npz', images=images, frames=np.asarray(frames, dtype=np.int64))
    for frame in (70, 79, 89):
        panels[frames.index(frame)].save(output / f'frame-{frame}.png')
    artifacts = {name: digest(output / name) for name in
                 ('gallery.png', 'comparison.gif', 'images.npz', 'frame-70.png', 'frame-79.png', 'frame-89.png')}
    current_sources = {**source_identity(profile), **temporal_fingerprints(),
                       Path(__file__).name: digest(Path(__file__).resolve())}
    if sources != current_sources or any(digest(Path(path)) != expected for path, expected in hashes.items()):
        raise ValueError('Review sources or evidence changed during inspection')
    return {'complete': True, 'passed': True, 'artifact_integrity_passed': True,
            'comparison_numerical_passed': comparison['passed'], 'comparison_summary': comparison['summary'],
            'trials': dict(zip(('run', 'repeat', 'control'), map(str, paths))), 'profile': profile,
            'source_sha256': sources, 'input_sha256': hashes, 'artifact_sha256': artifacts,
            'frames': frames, 'panel_order': ['source', 'temporal on', 'temporal off'],
            'image_shape': list(images.shape), 'renderer': reports[0]['renderer'],
            'new_rendering': False, 'image_resized': False, 'contrast_adjusted': False,
            'playback_frame_duration_ms': 100, 'playback_scope': 'Review speed only; not physical simulation time',
            'visual_review': 'pending', 'production_qualified': False,
            'scope': 'Read-only native review packaging, not new temporal metrics, perceptual approval or cross-method equivalence.'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'repeat', 'control', 'comparison', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs'):
        parser.error('Use a fresh ignored outputs directory')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        command = ['/usr/bin/env', 'PYTHONPATH=' + str(PACKAGE_ROOT.parent), 'CUDA_VISIBLE_DEVICES=',
                   sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker']
        (output / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
        owner = run_job(command, output / 'run.log', timeout=900, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=2)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        try:
            admit_owner(owner, True)
        except ValueError:
            raise SystemExit(1)
        return
    try:
        report = inspect(arguments.run, arguments.repeat, arguments.control, arguments.comparison, output)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
