"""Inspect all saved frames of a completed TNST sequence without rerendering."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.recipes.catalog import ROOT
from neural_flow_style.transport.profiles import CORRECTED_PROFILE


def fingerprints(profile: str = CORRECTED_PROFILE) -> dict:
    return {**source_identity(profile), **{name: digest(source_file(name)) for name in
                                  ('inspect_tnst_sequence.py', 'compare_tnst_examples.py')}}


def validate_images(images: np.ndarray, frames: list[int]) -> None:
    if (images.ndim != 5 or images.shape[:3] != (len(frames), 2, 3) or len(frames) < 2
            or min(images.shape[-2:]) < 1 or images.dtype != np.float32 or not np.isfinite(images).all()
            or any(type(frame) is not int for frame in frames)
            or frames != list(range(frames[0], frames[0] + len(frames)))
            or float(images.min()) < 0 or float(images.max()) > 1):
        raise ValueError('Consecutive frames and finite normalized float32 source/stylized RGB pairs required')


def make_panels(images: np.ndarray, frames: list[int]) -> list[Image.Image]:
    validate_images(images, frames)
    height, width = images.shape[-2:]
    panels = []
    for pair, frame in zip(images, frames):
        panel = Image.new('RGB', (2 * width, height + 26), '#202020')
        pixels = np.concatenate(tuple(pair), axis=2).transpose(1, 2, 0)
        panel.paste(Image.fromarray(np.uint8(pixels * 255)), (0, 26))
        ImageDraw.Draw(panel).text((5, 7), f'frame {frame}: source | stylized; front', fill='white')
        panels.append(panel)
    return panels


def make_gallery(images: np.ndarray, frames: list[int], title: str) -> Image.Image:
    panels = make_panels(images, frames)
    width, height = panels[0].size
    columns = min(4, len(panels))
    gallery = Image.new('RGB', (columns * width, 34 + math.ceil(len(panels) / columns) * height), '#202020')
    ImageDraw.Draw(gallery).text((5, 9), title, fill='white')
    for index, panel in enumerate(panels):
        gallery.paste(panel, (index % columns * width, 34 + index // columns * height))
    return gallery


def rms(array: np.ndarray) -> float:
    values = np.asarray(array, dtype=np.float64)
    return float(np.sqrt(np.mean(values * values)))


def image_metrics(images: np.ndarray, frames: list[int]) -> dict:
    validate_images(images, frames)
    intervals = []
    for index in range(1, len(frames)):
        intervals.append({'from_frame': frames[index - 1], 'to_frame': frames[index],
                          'source_unwarped_rms': rms(images[index, 0] - images[index - 1, 0]),
                          'stylized_unwarped_rms': rms(images[index, 1] - images[index - 1, 1])})
    return {'scope': 'Descriptive image changes with no motion compensation, control or acceptance threshold',
            'per_frame_source_stylized_rms': [rms(pair[1] - pair[0]) for pair in images],
            'intervals': intervals}


def objective_plot(evaluation: list[dict]) -> Image.Image:
    values = [entry[key] for entry in evaluation for key in ('initial_loss', 'final_loss')]
    if len(evaluation) < 2 or not all(math.isfinite(value) for value in values):
        raise ValueError('Finite per-frame initial/final objectives required')
    image = Image.new('RGB', (840, 320), '#202020')
    draw = ImageDraw.Draw(image)
    lower, upper = min(values), max(values)
    span = max(upper - lower, 1e-12)
    draw.text((10, 8), 'Fixed-nine-view objective by frame; not training-view loss or temporal quality', fill='white')
    draw.text((10, 34), 'initial', fill='#80bfff')
    draw.text((130, 34), 'final', fill='#ffba66')
    draw.text((10, 65), f'{upper:.6g}', fill='white')
    draw.text((10, 266), f'{lower:.6g}', fill='white')
    draw.line((88, 64, 88, 280, 824, 280), fill='#888888')
    for key, color in (('initial_loss', '#80bfff'), ('final_loss', '#ffba66')):
        points = [(92 + index * 724 / (len(evaluation) - 1), 276 - 208 * (entry[key] - lower) / span)
                  for index, entry in enumerate(evaluation)]
        draw.line(points, fill=color, width=2)
    for index, entry in enumerate(evaluation):
        draw.text((86 + index * 724 / (len(evaluation) - 1), 292), str(entry['frame']), fill='white')
    return image


def inspect_sequence(trial: Path, output: Path) -> dict:
    evidence = [trial / 'run/report.json', trial / 'owner.json']
    hashes = [digest(path) for path in evidence]
    report = json.loads(evidence[0].read_text())
    profile = report['profile']
    sources = fingerprints(profile)
    admit(report, json.loads(evidence[1].read_text()), require_improvement=False)
    if (report['example']['name'] != 'fire_seq' or report['identity']['sources'] != source_identity(profile)
            or report.get('input_kind') != 'simulation' or report.get('simulation_provenance_verified') is not True):
        raise ValueError('A completed current-source fire_seq trial with verified simulation provenance is required')
    frames, images, fields = [], [], []
    for entry in report['evaluation']:
        arrays = load_arrays(trial, report, entry)
        frames.append(entry['frame'])
        images.append(np.stack([arrays['original_image'][0], arrays['stylized_image'][0]]))
        fields.append({'frame': entry['frame'], 'density_sum': float(arrays['density'].sum(dtype=np.float64)),
                       'density_max': float(arrays['density'].max()),
                       'density_nonzero_fraction': float(np.count_nonzero(arrays['density']) / arrays['density'].size),
                       'potential_rms': rms(arrays['potential']),
                       'potential_abs_max': float(np.abs(arrays['potential']).max())})
        evidence.append(trial / 'run' / entry['path'])
        hashes.append(entry['sha256'])
        del arrays
    images = np.stack(images)
    panels = make_panels(images, frames)
    make_gallery(images, frames, 'fire_seq: all saved front-view pairs; no new rendering or temporal acceptance').save(output / 'gallery.png')
    panels[0].save(output / 'sequence.gif', save_all=True, append_images=panels[1:], duration=100, loop=0)
    objective_plot(report['evaluation']).save(output / 'objectives.png')
    np.savez_compressed(output / 'images.npz', images=images, frames=np.asarray(frames, dtype=np.int64))
    diagnostics = image_metrics(images, frames)
    mean_initial = float(np.mean([entry['initial_loss'] for entry in report['evaluation']]))
    mean_final = float(np.mean([entry['final_loss'] for entry in report['evaluation']]))
    if sources != fingerprints(profile) or hashes != [digest(path) for path in evidence]:
        raise ValueError('Input evidence or source changed during sequence inspection')
    artifacts = {name: digest(output / name) for name in ('gallery.png', 'sequence.gif', 'objectives.png', 'images.npz')}
    return {'complete': True, 'passed': True, 'trial': str(trial.resolve()), 'frames': frames, 'profile': profile,
            'renderer': report['renderer'], 'processing_device': 'cpu', 'new_rendering': False,
            'optimization_device': report['identity']['device'], 'source_sha256': sources,
            'input_sha256': {str(path.resolve()): sha for path, sha in zip(evidence, hashes)},
            'artifact_sha256': artifacts, 'playback_frame_duration_ms': 100,
            'playback_scope': 'Review speed only; not a physical simulation frame rate',
            'objective_improved': report['passed'], 'mean_initial_objective': mean_initial,
            'mean_final_objective': mean_final, 'no_temporal_control': report['no_temporal_control'],
            'fields': fields, 'images': diagnostics, 'visual_review': 'pending',
            'scope': 'Read-only artifact-integrity and diagnostic pass only; no new objective, temporal-control, artistic or production acceptance'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs'):
        parser.error('Use a fresh ignored outputs directory')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', timeout=900, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=2)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        try:
            admit_owner(owner, True)
        except ValueError:
            raise SystemExit(1)
        return
    try:
        report = inspect_sequence(arguments.trial, output)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
