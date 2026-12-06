"""Read-only decomposition of the six public semantic objectives on native previews."""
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
from PIL import Image
import torch

from neural_flow_style.validation.public_normalize import difference
from neural_flow_style.validation.transport import admit_checks
from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.presentation.gallery import FIGURE_SHA256, preview_image, published_tile
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.recipes.catalog import ROOT, REVISION, audit_reference
from neural_flow_style.features.inception import TNSTInception, TNSTObjective, semantic_loss
from neural_flow_style.transport.profiles import CUBIC_PROFILE

NAMES = ('net', 'square', 'cloud', 'flower', 'fluffy', 'ribbon')
VARIANTS = ('source_float', 'current_float', 'current_u8', 'published_u8')
LIMITS = {'relative_l2': 2e-5, 'relative_max': 1e-4}


def numpy_components(feature, channel):
    if (feature.ndim != 4 or min(feature.shape) < 1 or type(channel) is not int
            or not 0 < channel < feature.shape[1] - 1 or not np.isfinite(feature).all()):
        raise ValueError('Finite nonempty NCHW features with two nonempty suppression groups required')
    values = feature.astype(np.float64)
    return np.array([-values[:, channel].mean(), np.abs(values[:, :channel]).mean(),
                     np.abs(values[:, channel + 1:]).mean()])


def feature_cotangent(feature, channel):
    numpy_components(feature, channel)
    result = np.empty_like(feature)
    result[:, channel] = -1 / feature[:, channel].size
    result[:, :channel] = np.sign(feature[:, :channel]) / feature[:, :channel].size
    result[:, channel + 1:] = np.sign(feature[:, channel + 1:]) / feature[:, channel + 1:].size
    return result


def uint8_tensor(image):
    values = np.asarray(image)
    if values.shape != (300, 200, 3) or values.dtype != np.uint8:
        raise ValueError('Native300x200 uint8 RGB preview required; no resizing or contrast matching')
    return np.array(values.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255)


def measured_arrays(model, parameters, values):
    if (values.shape != (1, 3, 300, 200) or values.dtype != np.float32
            or not np.isfinite(values).all() or values.min() < 0 or values.max() > 1):
        raise ValueError('Finite native float32 RGB preview in [0,1] required')
    image = torch.from_numpy(values.copy()).requires_grad_(True)
    endpoint, channel = parameters['content_layer'], parameters['content_channel']
    feature = model(image, (endpoint,))[endpoint]
    pieces = (-feature[:, channel].mean(), feature[:, :channel].abs().mean(), feature[:, channel + 1:].abs().mean())
    derivative, cotangent = torch.autograd.grad(semantic_loss(feature, channel), (image, feature), retain_graph=True)
    component_gradients = [torch.autograd.grad(piece, image, retain_graph=True)[0] for piece in pieces]
    objective = TNSTObjective(model, parameters)
    total = objective(image)
    repeated, = torch.autograd.grad(total, image)
    arrays = {'image': values, 'features': feature.detach().numpy(), 'feature_cotangent': cotangent.numpy(),
              'input_gradient': derivative.numpy(), 'repeat_gradient': repeated.numpy(),
              'component_gradients': torch.stack(component_gradients).numpy(),
              'component_losses': np.array([float(piece.detach()) for piece in pieces], dtype=np.float32),
              'objective': np.array(float(total.detach()), dtype=np.float32)}
    with torch.no_grad():
        arrays['repeat_features'] = model(image, (endpoint,))[endpoint].numpy()
    oracle_terms = numpy_components(arrays['features'], channel)
    cotangent_check = difference(arrays['feature_cotangent'], feature_cotangent(arrays['features'], channel))
    gradient_check = difference(arrays['component_gradients'].sum(axis=0, dtype=np.float64), arrays['input_gradient'])
    term_check = difference(arrays['component_losses'], oracle_terms)
    loss_error = abs(float(arrays['objective']) - float(oracle_terms.sum()))
    loss_limit = 1e-5 + 1e-6 * float(np.abs(oracle_terms).sum())
    repeats = np.array_equal(arrays['input_gradient'], arrays['repeat_gradient']) and np.array_equal(arrays['features'], arrays['repeat_features'])
    passed = repeats and loss_error <= loss_limit and all(
        metrics[key] <= limit for metrics in (cotangent_check, gradient_check, term_check) for key, limit in LIMITS.items())
    return arrays, {'passed': passed, 'terms': dict(zip(('negative_selected_mean', 'left_abs_mean', 'right_abs_mean'), oracle_terms.tolist())),
                    'objective': float(arrays['objective']), 'objective_error': loss_error, 'objective_error_limit': loss_limit,
                    'cotangent_check': cotangent_check, 'component_gradient_sum_check': gradient_check,
                    'component_loss_check': term_check, 'features_and_gradient_repeat_exact': repeats,
                    'image_mean': float(values.astype(np.float64).mean()), 'feature_shape': list(feature.shape),
                    'component_gradient_norms': [float(np.linalg.norm(value.astype(np.float64))) for value in arrays['component_gradients']]}


def fingerprints():
    names = ('diagnose_tnst_semantic_previews.py', 'render_tnst_reference_gallery.py',
             'compare_tnst_examples.py', 'check_tnst_public_normalize.py')
    return {**source_identity(CUBIC_PROFILE), **{name: digest(source_file(name)) for name in names}}


def diagnose(arguments):
    started = time.perf_counter()
    sources = fingerprints()
    figure_path = arguments.reference / 'asset/single.png'
    paths = [figure_path, arguments.reference / 'LICENSE', arguments.reference / 'styler.py',
             arguments.reference / 'run.sh', arguments.model / 'model.json', arguments.model / 'constants.npz',
             arguments.model / 'tensorflow_inception_graph.pb', arguments.checks]
    hashes = {str(path): digest(path) for path in paths}
    revision = subprocess.check_output(['git', '-C', str(arguments.reference), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION or hashes[str(figure_path)] != FIGURE_SHA256 or not audit_reference(arguments.reference)['passed']:
        raise ValueError('Pinned source recipes and unmodified published figure required')
    for name in ('styler.py', 'run.sh', 'LICENSE'):
        expected = subprocess.check_output(['git', '-C', str(arguments.reference), 'rev-parse', 'HEAD:' + name], text=True).strip()
        actual = subprocess.check_output(['git', '-C', str(arguments.reference), 'hash-object', name], text=True).strip()
        if actual != expected:
            raise ValueError('Pinned reference source changed')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model = TNSTInception(arguments.model, pool1=True)
    admit_checks(json.loads(arguments.checks.read_text()), CUBIC_PROFILE, model.manifest_sha256, 'cpu')
    figure = Image.open(figure_path)
    entries = []
    common_cache = None
    for name in NAMES:
        trial = arguments.suite / 'trials' / name / 'run'
        report_path, owner_path = trial / 'run/report.json', trial / 'owner.json'
        report = json.loads(report_path.read_text())
        admit(report, json.loads(owner_path.read_text()))
        identity, parameters = report['identity'], report['example']['parameters']
        if (report['profile'] != CUBIC_PROFILE or identity['sources'] != source_identity(CUBIC_PROFILE)
                or report['example']['name'] != name or report['grid_xyz'] != [200, 300, 200]
                or report.get('simulation_provenance_verified') is not True or parameters['pool1'] is not True
                or identity['model_manifest'] != model.manifest_sha256 or parameters['w_content'] != 1
                or parameters['w_style'] != 0 or parameters['content_target']
                or (common_cache is not None and identity['cache_manifest'] != common_cache)):
            raise ValueError('Matching native original-source semantic trial/model/recipe required')
        common_cache = identity['cache_manifest']
        entry, = report['evaluation']
        arrays = load_arrays(trial, report, entry)
        for path in (report_path, owner_path, trial / 'run' / entry['path']):
            hashes[str(path)] = digest(path)
        published, bounds = published_tile(figure, name)
        inputs = {'source_float': arrays['original_image'], 'current_float': arrays['stylized_image'],
                  'current_u8': uint8_tensor(preview_image(arrays['stylized_image'])),
                  'published_u8': uint8_tensor(published)}
        del arrays
        directory = arguments.output / name
        directory.mkdir()
        variants = []
        for variant in VARIANTS:
            values, result = measured_arrays(model, parameters, inputs[variant])
            path = directory / (variant + '.npz')
            np.savez_compressed(path, **values)
            result.update(variant=variant, path=str(path.relative_to(arguments.output)), sha256=digest(path))
            variants.append(result)
            print(json.dumps({'name': name, 'variant': variant, 'objective': result['objective'], 'passed': result['passed']}), flush=True)
        entries.append({'name': name, 'channel': parameters['content_channel'], 'endpoint': parameters['content_layer'],
                        'figure_crop_xyxy': bounds, 'trial_device': identity['device'], 'variants': variants})
    if sources != fingerprints() or any(digest(Path(path)) != expected for path, expected in hashes.items()):
        raise ValueError('Inputs or sources changed during diagnostic')
    return {'complete': True, 'passed': all(variant['passed'] for entry in entries for variant in entry['variants']),
            'entries': entries, 'limits': LIMITS, 'input_sha256': hashes, 'source_sha256': sources,
            'seconds': time.perf_counter() - started, 'device': 'cpu', 'torch': str(torch.__version__),
            'profile': CUBIC_PROFILE, 'rerendered': False, 'optimized': False, 'contrast_adjusted': False,
            'figure_mapping': 'Inferred visible motifs and recipe order; no raw figure run metadata',
            'renderer': 'Existing previews from Torch orthographic cumulative-transmittance grayscale proxy, native300x200 film; published renderer/settings not certified',
            'scope': 'Read-only image-space source-semantic loss decomposition and exact-repeat checks; not matched-input equivalence, volumetric gradients, training trajectories or visual/production acceptance'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('suite', 'reference', 'model', 'checks', 'output'):
        parser.add_argument('--' + name, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if not arguments.output.is_relative_to(ROOT / 'outputs'):
        parser.error('Use a fresh ignored outputs directory')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        arguments.output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        arguments.output / 'run.log', timeout=900, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=2)
        (arguments.output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    try:
        report = diagnose(arguments)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (arguments.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
