"""Export completed TNST results in the public NPZ layout and check source-formula previews."""
from __future__ import annotations
from neural_flow_style.paths import module_name, BUNDLED_REFERENCE, RESOURCE_ROOT

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.recipes.catalog import ROOT, REVISION, audit_reference

LIMITS = {'relative_l2': 2e-5, 'relative_max': 1e-4, 'quantized_max_levels': 1}


def original_layout(density):
    if (density.ndim != 5 or density.shape[:2] != (1, 1) or min(density.shape) < 1
            or density.dtype != np.float32 or not np.isfinite(density).all() or np.any(density < 0)):
        raise ValueError('Finite nonnegative single-frame float32 NCDHW density required')
    return density[0, 0, :, ::-1, :].copy()


def source_preview(exported_density, transmit):
    if (exported_density.ndim != 3 or min(exported_density.shape) < 1
            or exported_density.dtype != np.float32 or not np.isfinite(exported_density).all()
            or np.any(exported_density < 0) or not np.isfinite(transmit) or transmit <= 0):
        raise ValueError('Finite float32 public-layout density and positive extinction required')
    storage = exported_density[:, ::-1, :]
    front_to_back = storage[::-1]
    image = (front_to_back * np.exp(-np.cumsum(front_to_back, axis=0) * transmit)).sum(axis=0)
    maximum = image.max()
    if not np.isfinite(image).all() or maximum <= 0:
        raise ValueError('Public source maximum normalization is undefined for this image')
    return image / maximum


def grayscale_preview(values):
    if (values.ndim != 4 or values.shape[:2] != (1, 3) or min(values.shape) < 1
            or values.dtype != np.float32 or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values > 1)
            or not np.array_equal(values[:, 0], values[:, 1])
            or not np.array_equal(values[:, 0], values[:, 2])):
        raise ValueError('Finite normalized float32 grayscale RGB preview required')
    return values[0, 0]


def quantize(image):
    if (image.ndim != 2 or min(image.shape) < 1 or image.dtype != np.float32
            or not np.isfinite(image).all() or np.any(image < 0) or np.any(image > 1)):
        raise ValueError('Finite normalized float32 film required; no contrast adjustment')
    return (image * 255).astype(np.uint8)


def compare_previews(actual, expected):
    actual_u8, expected_u8 = quantize(actual), quantize(expected)
    if actual.shape != expected.shape:
        raise ValueError('Matching films required; no resizing or image registration')
    residual = actual.astype(np.float64) - expected.astype(np.float64)
    expected_double = expected.astype(np.float64)
    delta_u8 = np.abs(actual_u8.astype(np.int16) - expected_u8.astype(np.int16))
    metrics = {
        'relative_l2': float(np.linalg.norm(residual) / max(np.linalg.norm(expected_double), 1e-30)),
        'relative_max': float(np.max(np.abs(residual)) / max(np.max(np.abs(expected_double)), 1e-30)),
        'quantized_max_levels': int(delta_u8.max()),
        'quantized_different_pixels': int(np.count_nonzero(delta_u8)),
    }
    return {**metrics, 'passed': all(metrics[name] <= limit for name, limit in LIMITS.items())}


def write_frame(output, frame, arrays, transmit):
    exported = original_layout(arrays['density'])
    reference_image = source_preview(exported, transmit)
    saved_image = grayscale_preview(arrays['stylized_image'])
    original_image = grayscale_preview(arrays['original_image'])
    agreement = compare_previews(reference_image, saved_image)
    if not agreement['passed']:
        raise ValueError('Source-formula preview differs from saved Torch film: ' + json.dumps(agreement))
    density_path = output / f'{frame:03d}.npz'
    preview_path = output / 'r' / f'{frame:03d}.png'
    original_path = output / 'd' / f'{frame:03d}.png'
    evidence_path = output / f'preview-check-{frame:03d}.npz'
    for path in (density_path, preview_path, original_path, evidence_path):
        if path.exists():
            raise FileExistsError(path)
    np.savez_compressed(density_path, x=exported)
    with np.load(density_path, allow_pickle=False) as archive:
        roundtrip = (archive.files == ['x'] and archive['x'].dtype == np.float32
                     and np.array_equal(archive['x'], exported)
                     and np.array_equal(archive['x'][:, ::-1, :][None, None], arrays['density']))
    Image.fromarray(quantize(reference_image)).save(preview_path)
    Image.fromarray(quantize(original_image)).save(original_path)
    with Image.open(preview_path) as image:
        preview_exact = image.mode == 'L' and np.array_equal(np.asarray(image), quantize(reference_image))
    with Image.open(original_path) as image:
        original_exact = image.mode == 'L' and np.array_equal(np.asarray(image), quantize(original_image))
    np.savez_compressed(evidence_path, numpy_image=reference_image, torch_image=saved_image)
    if not roundtrip or not preview_exact or not original_exact:
        raise ValueError('Exported density or PNG readback differs from the intended arrays')
    return {'frame': frame, 'shape_zyx': list(exported.shape), 'dtype': str(exported.dtype),
            'density_roundtrip_exact': roundtrip, 'png_readback_exact': preview_exact and original_exact,
            'preview_agreement': agreement,
            'output_sha256': {str(path.relative_to(output)): digest(path)
                              for path in (density_path, preview_path, original_path, evidence_path)}}


def export_trial(trial, reference, output):
    report_path, owner_path = trial / 'run/report.json', trial / 'owner.json'
    input_hashes = {str(path): digest(path) for path in (report_path, owner_path)}
    report, owner = json.loads(report_path.read_text()), json.loads(owner_path.read_text())
    admit(report, owner, require_improvement=False)
    identity = report['identity']
    if (report.get('simulation_provenance_verified') is not True
            or identity['sources'] != source_identity(report['profile'])):
        raise ValueError('Completed current-source original-simulation trial required')
    reference_audit = audit_reference(reference)
    if not reference_audit['passed']:
        raise ValueError('Pinned source audit required for the export contract')
    if reference.resolve() == BUNDLED_REFERENCE.resolve():
        manifest_path = reference / 'manifest.json'
        bundled = json.loads(manifest_path.read_text())
        revision = bundled['source_revision']
        paths = [manifest_path, *(RESOURCE_ROOT / name for name in bundled['files_sha256'])]
        input_hashes.update({str(path): digest(path) for path in paths})
    else:
        revision = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD'], text=True).strip()
        for name in ('styler.py', 'LICENSE'):
            path = reference / name
            expected = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD:' + name], text=True).strip()
            actual = subprocess.check_output(['git', '-C', str(reference), 'hash-object', name], text=True).strip()
            if actual != expected:
                raise ValueError('Reference source/license changed')
            input_hashes[str(path)] = digest(path)
    if revision != REVISION:
        raise ValueError('Pinned reference revision required')
    for directory in ('r', 'd'):
        (output / directory).mkdir(exist_ok=False)
    frames = []
    for entry in report['evaluation']:
        arrays = load_arrays(trial, report, entry)
        input_hashes[str(trial / 'run' / entry['path'])] = entry['sha256']
        frame = write_frame(output, entry['frame'], arrays, identity['parameters']['transmit'])
        frames.append(frame)
        print(json.dumps({'frame': frame['frame'], 'density_roundtrip_exact': frame['density_roundtrip_exact'],
                          'preview_agreement': frame['preview_agreement']}), flush=True)
        del arrays
    if (source_identity(report['profile']) != identity['sources']
            or any(digest(Path(path)) != expected for path, expected in input_hashes.items())):
        raise ValueError('Source or trial inputs changed during export')
    return {'complete': True, 'passed': True, 'example': report['example']['name'],
            'trial': str(trial), 'profile': report['profile'], 'identity': identity,
            'source_objective_passed': report['passed'], 'frames': frames, 'input_sha256': input_hashes,
            'helper_sha256': digest(Path(__file__)), 'reference_revision': revision,
            'limits': LIMITS, 'numpy': np.__version__,
            'density_format': 'One float32 ZYX array named x; storage Y reversed, no density rescaling.',
            'preview_format': 'Native grayscale PNG; r/ from NumPy source formula, d/ from saved source preview.',
            'renderer': {**report['renderer'], 'implementation': 'NumPy source-formula front-view readback',
                         'camera': 'front view, no rotation', 'device': 'cpu'},
            'optimization_executed': False, 'contrast_adjusted': False, 'production_verified': False,
            'scope': 'Original-layout interoperability and same-density front-render agreement only; '
                     'not original-runtime, published-image, native-gradient, artistic or production equivalence'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trial', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--reference', type=Path, default=BUNDLED_REFERENCE)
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
        report = export_trial(arguments.trial.resolve(), arguments.reference.resolve(), output)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
