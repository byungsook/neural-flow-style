"""Display-only absorption previews from saved densities; never optimize fields."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file, RESOURCE_ROOT

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from neural_flow_style.rendering.scene import ROOT, digest, load_inputs, read_density, write_json


def preview(world_density, extinction):
    if not np.isfinite(extinction) or extinction <= 0:
        raise ValueError('Positive finite display extinction required')
    front = world_density[::-1, ::-1, :]
    film = (front*np.exp(-np.cumsum(front, axis=0)*extinction)).sum(axis=0)
    if not np.isfinite(film).all() or film.max() <= 0:
        raise ValueError('Nonempty finite absorption film required')
    return film/film.max()


def export(manifest, config_path, output):
    config = json.loads(config_path.read_text())
    if config['schema_version'] != 1:
        raise ValueError('Unknown presentation schema')
    records = load_inputs(manifest)
    if any(record['label'] == 'comparison' for record in records):
        raise ValueError('The comparison label is reserved for the presentation contact sheet')
    bindings = {str(path): digest(path) for path in (manifest, config_path, Path(__file__),
                source_file('render_tnst_teaser.py'))}
    bindings.update({record['path']: record['sha256'] for record in records})
    frames, panels = [], []
    for record in records:
        extinction = config['display_extinction'].get(record['label'], config['default_extinction'])
        world = read_density(record['path'], record.get('key'), record['layout'])
        film = preview(world, extinction)
        image = Image.fromarray((np.clip(film, 0, 1)*255).astype(np.uint8))
        image.save(output/(record['label']+'.png'))
        panel = Image.new('RGB', (image.width, image.height+28), (24, 24, 24))
        panel.paste(image, (0, 28))
        ImageDraw.Draw(panel).text((6, 7), f"{record['label']} / {extinction:g}", fill='white')
        panels.append(panel)
        frames.append(dict(label=record['label'], display_extinction=extinction,
                           output_sha256=digest(output/(record['label']+'.png'))))
    sheet = Image.new('RGB', (sum(panel.width for panel in panels), max(panel.height for panel in panels)))
    offset = 0
    for panel in panels:
        sheet.paste(panel, (offset, 0))
        offset += panel.width
    sheet.save(output/'comparison.png')
    if any(digest(path) != expected for path, expected in bindings.items()):
        raise RuntimeError('Input changed during presentation export')
    return dict(complete=True, passed=True, inputs=records, input_sha256=bindings, frames=frames,
                renderer='NumPy orthographic cumulative-transmittance absorption proxy',
                display='max-normalized linear grayscale, no sRGB encoding', optimization_executed=False,
                config=config, historical_settings_verified=False, production_render=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=RESOURCE_ROOT / 'configs/tnst-presentation-v1.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if not output.is_relative_to(ROOT/'outputs') or output == ROOT/'outputs':
        parser.error('Use a fresh ignored outputs/ subdirectory')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output/'run.log', 900, None, 8*GIB, ROOT, cpu_cores=2)
        write_json(output/'owner.json', owner)
        if owner['exit_code'] != 0 or not owner['reaped'] or owner['active_after_cleanup'] or owner['cleanup_errors']:
            raise RuntimeError('Presentation export failed; preserve output and run.log')
        return
    try:
        report = export(arguments.manifest.resolve(), arguments.config.resolve(), output)
    except Exception as error:
        write_json(output/'report.json', dict(complete=False, passed=False, error=repr(error)))
        raise
    write_json(output/'report.json', report)


if __name__ == '__main__':
    main()
