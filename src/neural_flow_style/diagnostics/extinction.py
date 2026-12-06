"""Inspect documented extinction settings on saved native densities without optimization."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.data.export import compare_previews, grayscale_preview, quantize
from neural_flow_style.presentation.gallery import FIGURE_SHA256, PUBLISHED_ORDER, published_tile
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.recipes.catalog import ROOT, REVISION, audit_reference, resolve_example
from neural_flow_style.transport.profiles import CUBIC_PROFILE, SOURCE_RENDERER_PROFILES, TorchProfile

EXTINCTIONS = (0.01, 0.1, 1.0)
DIAGNOSTIC_PROFILES = (CUBIC_PROFILE, *SOURCE_RENDERER_PROFILES)


def diagnostic_profile(profile):
    if profile not in DIAGNOSTIC_PROFILES:
        raise ValueError('Explicit cubic or source-renderer diagnostic profile required')
    return TorchProfile(profile)


def validate_trial(report, name, profile):
    adapter = diagnostic_profile(profile)
    identity = report['identity']
    if (report['profile'] != profile or identity['profile'] != profile
            or identity['sources'] != source_identity(profile)
            or report['example']['name'] != name or report['grid_xyz'] != [200, 300, 200]
            or report.get('simulation_provenance_verified') is not True
            or identity['parameters']['transmit'] != .1):
        raise ValueError('Matching current-profile native original-source default-extinction trial required')
    if profile in SOURCE_RENDERER_PROFILES and any(
            report.get('renderer', {}).get(key) != value for key, value in adapter.renderer_metadata.items()):
        raise ValueError('Source-renderer trial metadata required; old renderer evidence is not transferable')


def validate_density(density):
    if (density.ndim != 5 or density.shape[:2] != (1, 1) or min(density.shape) < 1
            or density.dtype != np.float32 or not np.isfinite(density).all()
            or np.any(density < 0) or density.max() <= 0):
        raise ValueError('Finite nonnegative non-vacuum single-frame float32 NCDHW density required')


def recurrence_preview(density, extinction):
    validate_density(density)
    if not np.isfinite(extinction) or extinction <= 0:
        raise ValueError('Positive finite extinction required')
    transmission = np.ones(density.shape[-2:], dtype=np.float64)
    image = np.zeros_like(transmission)
    for plane in density[0, 0, ::-1]:
        values = plane.astype(np.float64)
        transmission *= np.exp(-values * extinction)
        image += values * transmission
    if not np.isfinite(image).all() or image.max() <= 0:
        raise ValueError('Source maximum normalization is undefined')
    return (image / image.max()).astype(np.float32)


def image_statistics(image):
    pixels = quantize(image)
    return {'float_mean': float(image.mean(dtype=np.float64)),
            'uint8_mean': float(pixels.mean(dtype=np.float64) / 255),
            'bright_fraction': float(np.mean(image >= .75)),
            'nonzero_fraction': float(np.mean(image > 0)),
            'uint8_histogram': np.bincount(pixels.ravel(), minlength=256).tolist()}


def evaluate_density(density, saved_front, profile=CUBIC_PROFILE):
    adapter = diagnostic_profile(profile)
    validate_density(density)
    quantize(saved_front)
    if saved_front.shape != density.shape[-2:]:
        raise ValueError('Matching native film shape required')
    films, repeated, references, settings = [], [], [], []
    tensor = torch.from_numpy(density)
    for extinction in EXTINCTIONS:
        with torch.no_grad():
            image = adapter.render(tensor, extinction)[0, 0].numpy()
            repeat = adapter.render(tensor, extinction)[0, 0].numpy()
        reference = recurrence_preview(density, extinction)
        agreement = compare_previews(image, reference)
        exact_repeat = np.array_equal(image, repeat)
        settings.append({'extinction': extinction, 'recurrence_agreement': agreement,
                         'repeat_exact': exact_repeat, 'statistics': image_statistics(image),
                         'passed': agreement['passed'] and exact_repeat})
        films.append(image)
        repeated.append(repeat)
        references.append(reference)
    control = compare_previews(films[1], saved_front)
    arrays = {'films': np.stack(films), 'repeat_films': np.stack(repeated),
              'recurrence_films': np.stack(references), 'saved_front': saved_front}
    return arrays, {'settings': settings, 'saved_default_agreement': control,
                    'passed': control['passed'] and all(setting['passed'] for setting in settings)}


def write_gallery(path, name, published, films):
    if published.size != (200, 300) or films.shape != (3, 300, 200):
        raise ValueError('Native300x200 panels required; no resizing')
    gallery = Image.new('RGB', (800, 350), '#222222')
    draw = ImageDraw.Draw(gallery)
    draw.text((8, 5), name + ': same saved density; documented render settings, not reoptimized', fill='white')
    panels = [published.convert('RGB')] + [Image.fromarray(quantize(film)).convert('RGB') for film in films]
    labels = ['Published / settings unknown', 'Render extinction 0.01', 'Render extinction 0.1 (saved)', 'Render extinction 1']
    for index, (label, panel) in enumerate(zip(labels, panels)):
        draw.text((index * 200 + 4, 28), label, fill='white')
        gallery.paste(panel, (index * 200, 50))
    gallery.save(path)
    return digest(path)


def fingerprint(profile=CUBIC_PROFILE):
    diagnostic_profile(profile)
    names = ('diagnose_tnst_extinction.py', 'export_tnst_result.py', 'render_tnst_reference_gallery.py',
             'compare_tnst_examples.py')
    return {**source_identity(profile), **{name: digest(source_file(name)) for name in names}}


def diagnose(suite, reference, output, profile=CUBIC_PROFILE):
    started = time.perf_counter()
    adapter = diagnostic_profile(profile)
    sources = fingerprint(profile)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if (resolve_example('net_a0.01')['parameters']['transmit'], resolve_example('net')['parameters']['transmit'],
            resolve_example('net_a1')['parameters']['transmit']) != EXTINCTIONS:
        raise ValueError('Documented extinction settings changed')
    revision = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION or not audit_reference(reference)['passed']:
        raise ValueError('Pinned public source and recipe audit required')
    hashes = {}
    for name in ('asset/single.png', 'styler.py', 'run.bat', 'LICENSE'):
        path = reference / name
        expected = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD:' + name], text=True).strip()
        actual = subprocess.check_output(['git', '-C', str(reference), 'hash-object', name], text=True).strip()
        if actual != expected:
            raise ValueError('Reference asset/source/license changed')
        hashes[str(path)] = digest(path)
    if hashes[str(reference / 'asset/single.png')] != FIGURE_SHA256:
        raise ValueError('Pinned published figure required')
    results, shared_identity = [], None
    with Image.open(reference / 'asset/single.png') as figure:
        for name in PUBLISHED_ORDER:
            trial = suite / 'trials' / name / 'run'
            report_path, owner_path = trial / 'run/report.json', trial / 'owner.json'
            hashes.update({str(path): digest(path) for path in (report_path, owner_path)})
            report = json.loads(report_path.read_text())
            admit(report, json.loads(owner_path.read_text()), require_improvement=False)
            validate_trial(report, name, profile)
            identity = report['identity']
            shared = {key: identity[key] for key in ('profile', 'cache_manifest', 'model_manifest', 'preprocessing_contract')}
            if shared_identity is not None and shared_identity != shared:
                raise ValueError('Matching profile, cache, model and preprocessing identities required')
            shared_identity = shared
            entry, = report['evaluation']
            if entry['frame'] != 70:
                raise ValueError('Completed native frame70 required')
            saved = load_arrays(trial, report, entry)
            hashes[str(trial / 'run' / entry['path'])] = entry['sha256']
            arrays, measured = evaluate_density(saved['density'], grayscale_preview(saved['stylized_image']), profile)
            tile, bounds = published_tile(figure, name)
            published = np.asarray(tile)
            if not np.array_equal(published[:, :, :1].repeat(3, axis=2), published):
                raise ValueError('Published panel is not replicated grayscale')
            arrays['published_uint8'] = published[:, :, 0].copy()
            directory = output / name
            directory.mkdir(exist_ok=False)
            archive = directory / 'films.npz'
            np.savez_compressed(archive, **arrays)
            result = {'name': name, **measured, 'figure_crop_xyxy': bounds,
                      'published_statistics': image_statistics(arrays['published_uint8'].astype(np.float32) / np.float32(255)),
                      'path': str(archive.relative_to(output)), 'sha256': digest(archive),
                      'gallery_sha256': write_gallery(directory / 'gallery.png', name, tile, arrays['films'])}
            results.append(result)
            print(json.dumps({'name': name, 'passed': result['passed'],
                              'published_uint8_mean': result['published_statistics']['uint8_mean'],
                              'rendered_uint8_means': [setting['statistics']['uint8_mean'] for setting in result['settings']]}), flush=True)
            del saved, arrays
    if fingerprint(profile) != sources or any(digest(Path(path)) != expected for path, expected in hashes.items()):
        raise ValueError('Sources or input evidence changed during diagnosis')
    return {'complete': True, 'passed': all(result['passed'] for result in results), 'results': results,
            'extinctions': list(EXTINCTIONS), 'source_sha256': sources, 'input_sha256': hashes,
            'identity': shared_identity, 'device': 'cpu', 'torch': str(torch.__version__),
            'profile': profile, 'renderer_metadata': adapter.renderer_metadata, 'render_view': None, 'dtype': 'float32',
            'seconds': time.perf_counter() - started, 'optimization_executed': False, 'contrast_adjusted': False,
            'renderer': 'Torch orthographic cumulative-transmittance grayscale proxy, normalized front view, native300x200; independent float64 plane recurrence',
            'configuration_scope': 'Extinction varied only for read-only rendering at three source-documented values; saved densities and training parameters unchanged',
            'figure_mapping': 'Unlabeled row-major panels inferred from motifs and recipe order; original figure settings are unknown',
            'scope': 'Same-density renderer-sensitivity diagnostic; no fitting, parameter selection, reoptimization, original-figure provenance, gradient, artistic or production acceptance'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('suite', 'reference', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--profile', choices=DIAGNOSTIC_PROFILES, default=CUBIC_PROFILE)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs'):
        parser.error('Use a fresh ignored output directory')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', timeout=900, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=2)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    try:
        report = diagnose(arguments.suite.resolve(), arguments.reference.resolve(), output, arguments.profile)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
