"""Pair the published TNST gallery with admitted saved previews, without rerendering."""
from __future__ import annotations
from neural_flow_style.paths import module_name

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.recipes.catalog import ROOT, REVISION

FIGURE_SHA256 = 'a8533ff853883af1bfbbe7dd711db011b3c52a9d3e6297cdf78a529cc2722930'
PUBLISHED_ORDER = ('net', 'square', 'cloud', 'flower', 'fluffy', 'ribbon',
                   'fire', 'volcano', 'nude', 'starry', 'stroke', 'spiral')


def selected_examples(names):
    if names is None:
        return list(PUBLISHED_ORDER)
    if not names or len(names) != len(set(names)) or any(name not in PUBLISHED_ORDER for name in names):
        raise ValueError('Select unique single-frame recipes represented in the published figure')
    return list(names)


def published_tile(figure, name):
    if figure.size != (800, 900) or name not in PUBLISHED_ORDER:
        raise ValueError('The pinned800x900 figure and a published recipe are required')
    index = PUBLISHED_ORDER.index(name)
    left, top = index % 4 * 200, index // 4 * 300
    bounds = (left, top, left + 200, top + 300)
    tile = figure.crop(bounds).convert('RGBA')
    background = Image.new('RGBA', tile.size, (0, 0, 0, 255))
    return Image.alpha_composite(background, tile).convert('RGB'), bounds


def preview_image(values):
    if values.shape != (1, 3, 300, 200) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError('Finite float32 native300x200 RGB preview required')
    return Image.fromarray(np.uint8(np.clip(values[0].transpose(1, 2, 0) * 255, 0, 255)))


def render_gallery(suite, reference, names, output):
    figure_path = reference / 'asset/single.png'
    hashes = {str(path): digest(path) for path in (figure_path, reference / 'LICENSE')}
    revision = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION or hashes[str(figure_path)] != FIGURE_SHA256:
        raise ValueError('Pinned public example figure required')
    for name in ('asset/single.png', 'LICENSE'):
        expected = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD:' + name], text=True).strip()
        actual = subprocess.check_output(['git', '-C', str(reference), 'hash-object', name], text=True).strip()
        if expected != actual:
            raise ValueError('Published figure/license differs from the pinned commit')
    figure = Image.open(figure_path)
    columns = min(len(names), 2)
    gallery = Image.new('RGB', (600 * columns, 50 + 340 * ((len(names) + columns - 1) // columns)), '#202020')
    draw = ImageDraw.Draw(gallery)
    draw.text((8, 5), 'Published figure | current source | Torch result (native pixels, no rerender)', fill='white')
    draw.text((8, 24), 'Visual review only: original raw inputs, camera and runtime are not certified.', fill='#ffcc88')
    entries = []
    sources = None
    common_identity = None
    for index, name in enumerate(names):
        trial = suite / 'trials' / name / 'run'
        paths = [trial / 'run/report.json', trial / 'owner.json']
        hashes.update({str(path): digest(path) for path in paths})
        report = json.loads(paths[0].read_text())
        admit(report, json.loads(paths[1].read_text()), require_improvement=False)
        identity = report['identity']
        current = source_identity(report['profile'])
        shared = {key: identity[key] for key in ('profile', 'cache_manifest', 'model_manifest', 'preprocessing_contract')}
        if (report['example']['name'] != name or report['grid_xyz'] != [200, 300, 200]
                or report.get('simulation_provenance_verified') is not True or identity['sources'] != current
                or (sources is not None and sources != current)
                or (common_identity is not None and shared != common_identity)):
            raise ValueError('Matching current-profile native original-source completed trials required')
        sources, common_identity = current, shared
        entry, = report['evaluation']
        if entry['frame'] != 70:
            raise ValueError('Native frame70 preview required')
        arrays = load_arrays(trial, report, entry)
        hashes[str(trial / 'run' / entry['path'])] = entry['sha256']
        tile, bounds = published_tile(figure, name)
        panels = (tile, preview_image(arrays['original_image']), preview_image(arrays['stylized_image']))
        left, top = index % columns * 600, 50 + index // columns * 340
        draw.text((left + 8, top + 3), name + ' / ' + report['profile'], fill='white')
        for offset, label in enumerate(('Published', 'Source frame70', 'Torch frame70')):
            draw.text((left + 200 * offset + 8, top + 21), label, fill='#dddddd')
            gallery.paste(panels[offset], (left + 200 * offset, top + 40))
        entries.append({'name': name, 'trial': str(trial), 'figure_crop_xyxy': bounds,
                        'objective_improved': report['passed'], 'frame': 70,
                        'initial_loss': entry['initial_loss'], 'final_loss': entry['final_loss']})
        del arrays
    figure.close()
    if sources != source_identity(common_identity['profile']) or any(digest(Path(path)) != expected for path, expected in hashes.items()):
        raise ValueError('Source or input evidence changed during gallery construction')
    path = output / 'gallery.png'
    gallery.save(path)
    return {'complete': True, 'passed': True, 'entries': entries, 'selected_examples': names,
            'all_published_examples_included': set(names) == set(PUBLISHED_ORDER),
            'unselected_published_examples': [name for name in PUBLISHED_ORDER if name not in names],
            'input_sha256': hashes, 'source_sha256': sources, 'identity': common_identity,
            'helper_sha256': digest(Path(__file__)), 'gallery_sha256': digest(path),
            'visual_review': 'pending', 'paper_image_equivalence': False, 'rerendered': False,
            'figure_mapping': 'Row-major twelve-recipe correspondence inferred from published patterns and run-script order; the PNG has no labels or raw-run metadata.',
            'scope': 'Hash-verified side-by-side artifact generation only; not pixel-error, cross-method, runtime, artistic or production acceptance'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('suite', 'reference', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--examples', nargs='+')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    names = selected_examples(arguments.examples)
    if not output.is_relative_to(ROOT / 'outputs'):
        parser.error('Use a fresh ignored output directory')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', timeout=900, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    try:
        report = render_gallery(arguments.suite.resolve(), arguments.reference.resolve(), names, output)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
