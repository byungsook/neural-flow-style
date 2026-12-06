"""Prepare official hash-verified feature weights without a reference checkout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from neural_flow_style.environment.setup import MODEL_URL, fetch_archive
from neural_flow_style.features.export import ARCHIVE_SHA256, digest, export
from neural_flow_style.paths import ROOT
from neural_flow_style.resources import audit_bundle


def prepare(output: Path, archive: Path | None = None) -> dict:
    if not audit_bundle()['passed']:
        raise ValueError('Bundled source identity failed')
    output.mkdir(parents=True, exist_ok=False)
    report = {'complete': False, 'model_url': MODEL_URL, 'archive_sha256': ARCHIVE_SHA256}
    try:
        fetch_archive(output / 'inception5h.zip', archive)
        export(output / 'inception5h.zip', output / 'model')
        report.update(complete=True, model=str((output / 'model').resolve()),
                      model_manifest_sha256=digest(output / 'model/model.json'))
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        (output / 'assets.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'styles'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--archive', type=Path, help='Reuse the official archive after its hash is verified')
    parser.add_argument('--network', choices=('inception', 'vgg19'), default='inception')
    parser.add_argument('--checkpoint', type=Path, help='Official VGG19 checkpoint to reuse')
    parser.add_argument('--export-python', type=Path, default=ROOT / 'work/runtimes/feature-export/bin/python')
    args = parser.parse_args()
    from neural_flow_style.environment.styles import STYLE_ROOT, prepare as prepare_styles

    if args.command == 'styles':
        print(json.dumps(prepare_styles(args.output or STYLE_ROOT), indent=2))
        return
    args.output = args.output or ROOT / 'work/assets'
    prepare_styles()
    if args.network == 'vgg19':
        from neural_flow_style.environment.vgg import prepare as prepare_vgg
        report = prepare_vgg(args.output.resolve(), args.checkpoint, args.export_python.absolute())
    else:
        if args.checkpoint:
            parser.error('--checkpoint is only for VGG19')
        report = prepare(args.output.resolve(), args.archive)
    print(json.dumps(report, indent=2))
