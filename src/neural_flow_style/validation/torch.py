"""Check TNST features/objectives using Torch alone, optionally against saved arrays."""
from __future__ import annotations
from neural_flow_style.paths import source_file

import argparse
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np

from neural_flow_style.features.export import ENDPOINTS, GRAPH_SHA256, digest
from neural_flow_style.recipes.catalog import CATALOG, resolve_example

SEMANTIC_NAMES = ('net', 'square', 'cloud', 'flower', 'fluffy', 'ribbon')
OTHER_FRAMEWORKS = ('tensorflow', 'warp', 'drjit', 'mitsuba', 'jax')


def make_inputs(include_native: bool) -> dict:
    shapes = {'random_even': (1, 64, 64, 3), 'random_rectangular': (1, 65, 49, 3),
              'constant': (1, 64, 64, 3)}
    if include_native:
        shapes['native_film'] = (1, 300, 200, 3)
    generator = np.random.default_rng(1701)
    inputs = {}
    for name, shape in shapes.items():
        inputs[name] = np.full(shape, .5, np.float32) if name == 'constant' else generator.random(shape, dtype=np.float32)
        inputs['style_' + name] = generator.random(shape, dtype=np.float32)
    return inputs


def load_saved_reference(directory: Path, model_metadata: dict) -> tuple[dict, dict, dict]:
    metadata = json.loads((directory / 'tensorflow.json').read_text())
    report = json.loads((directory / 'report.json').read_text())
    if metadata['graph_sha256'] != GRAPH_SHA256 or report['constants_sha256'] != model_metadata['constants_sha256']:
        raise ValueError('Saved reference model identity mismatch')
    if metadata['inputs_sha256'] != digest(directory / 'inputs.npz'):
        raise ValueError('Saved reference input identity mismatch')
    with np.load(directory / 'inputs.npz', allow_pickle=False) as archive:
        inputs = {name: archive[name] for name in archive.files}
    with np.load(directory / 'tensorflow.npz', allow_pickle=False) as archive:
        expected = {name: archive[name] for name in archive.files}
    identity = {name: digest(directory / name) for name in ('inputs.npz', 'tensorflow.npz', 'tensorflow.json', 'report.json')}
    return inputs, expected, {'files_sha256': identity, 'historical_reference': metadata}


def compare_arrays(actual: dict, expected: dict) -> list[dict]:
    results = []
    for name in sorted(actual.keys() | expected.keys()):
        present = name in actual and name in expected
        same_shape = present and actual[name].shape == expected[name].shape
        finite = present and bool(np.isfinite(actual[name]).all() and np.isfinite(expected[name]).all())
        relative_l2, relative_max = None, None
        if same_shape and finite:
            target = expected[name].astype(np.float64)
            error = actual[name].astype(np.float64) - target
            relative_l2 = float(np.linalg.norm(error.ravel()) / max(np.linalg.norm(target.ravel()), 1e-12))
            relative_max = float(np.abs(error).max() / max(np.abs(target).max(), 1e-12))
        results.append({'name': name, 'same_shape': same_shape, 'finite': finite,
                        'relative_l2': relative_l2, 'relative_max': relative_max,
                        'passed': bool(same_shape and finite and relative_l2 < 1e-4 and relative_max < 1e-3)})
    if not results:
        raise ValueError('Empty reference comparison')
    return results


def measure(model, inputs: dict, device: str) -> dict:
    import torch
    from neural_flow_style.features.inception import TNSTObjective

    names = [name for name in inputs if not name.startswith('style_')]
    if not names or set(inputs) != set(names) | {'style_' + name for name in names}:
        raise ValueError('Every probe requires exactly one paired style image')
    arrays = {}
    for name in names:
        for key in (name, 'style_' + name):
            array = inputs[key]
            if array.dtype != np.float32 or array.ndim != 4 or array.shape[0] != 1 or array.shape[-1] != 3:
                raise ValueError('Expected float32 NHWC RGB input with batch size one')
            if min(array.shape[1:3]) < 1 or not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
                raise ValueError('Expected nonempty finite RGB input in [0,1]')
        image = torch.tensor(inputs[name].transpose(0, 3, 1, 2), device=device, requires_grad=True)
        style = torch.tensor(inputs['style_' + name].transpose(0, 3, 1, 2), device=device)
        features = model(image)
        for endpoint, feature in features.items():
            gradient, = torch.autograd.grad(feature.square().mean(), image, retain_graph=True)
            arrays[name + '/feature:' + endpoint] = feature.detach().cpu().numpy().transpose(0, 2, 3, 1)
            arrays[name + '/gradient:' + endpoint] = gradient.detach().cpu().numpy().transpose(0, 2, 3, 1)
        del features, feature, gradient
        for recipe in (*SEMANTIC_NAMES, 'style'):
            parameters = resolve_example('fire' if recipe == 'style' else recipe)['parameters']
            objective = TNSTObjective(model, parameters, style if recipe == 'style' else None)
            loss = objective(image)
            gradient, = torch.autograd.grad(loss, image)
            arrays[name + '/loss:' + recipe] = loss.detach().cpu().numpy()
            arrays[name + '/gradient:' + recipe] = gradient.detach().cpu().numpy().transpose(0, 2, 3, 1)
        print('Torch measured ' + name, flush=True)
    return arrays


def directional_checks(model_directory: Path, device: str, output: Path) -> list[dict]:
    import torch
    from neural_flow_style.features.inception import TNSTInception, TNSTObjective

    model = TNSTInception(model_directory).to(device=device, dtype=torch.float64)
    generator = torch.Generator().manual_seed(2718)
    image = torch.rand(1, 3, 16, 17, generator=generator, dtype=torch.float64).to(device).requires_grad_(True)
    style = torch.rand(1, 3, 16, 17, generator=generator, dtype=torch.float64).to(device)
    directions = []
    for _ in range(2):
        direction = torch.randn(image.shape, generator=generator, dtype=torch.float64).to(device)
        directions.append(direction / direction.norm())
    np.savez_compressed(output / 'directional-inputs.npz', image=image.detach().cpu().numpy(),
                        style=style.cpu().numpy(), directions=torch.stack(directions).cpu().numpy())
    objectives = {endpoint: lambda value, name=endpoint: model(value, (name,))[name].square().mean()
                  for endpoint in ENDPOINTS}
    for recipe in (*SEMANTIC_NAMES, 'style'):
        parameters = resolve_example('fire' if recipe == 'style' else recipe)['parameters']
        objectives[recipe] = TNSTObjective(model, parameters, style if recipe == 'style' else None)
    results = []
    for name, objective in objectives.items():
        gradient, = torch.autograd.grad(objective(image), image)
        for index, direction in enumerate(directions):
            analytic = float((gradient * direction).sum().detach())
            for epsilon in (1e-5, 5e-6):
                with torch.no_grad():
                    numeric = float((objective(image + epsilon * direction) - objective(image - epsilon * direction)) / (2 * epsilon))
                finite = bool(np.isfinite(analytic) and np.isfinite(numeric))
                error = abs(analytic - numeric) if finite else None
                results.append({'name': name, 'direction': index, 'epsilon': epsilon,
                                'analytic': analytic if finite else None, 'numeric': numeric if finite else None,
                                'absolute_error': error, 'passed': bool(finite and error <= 1e-6 + 1e-4 * abs(numeric))})
    return results


def check(arguments: argparse.Namespace) -> dict:
    import torch
    from neural_flow_style.features.inception import TNSTInception

    output = arguments.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    other_frameworks = {name: importlib.util.find_spec(name) is not None for name in OTHER_FRAMEWORKS}
    report = {'passed': False, 'scope': 'Torch feature/objective checks only; no volume, renderer or paper reproduction qualification',
              'device': arguments.device, 'torch_version': torch.__version__, 'other_frameworks_installed': other_frameworks,
              'require_torch_only': arguments.require_torch_only, 'pool1': True,
              'thresholds': {'reference_relative_l2': 1e-4, 'reference_relative_max': 1e-3,
                             'directional_rtol': 1e-4, 'directional_atol': 1e-6},
              'source_sha256': {name: digest(source_file(name)) for name in
                                ('check_tnst_torch.py', 'tnst_inception.py', 'export_tnst_inception.py',
                                 'tnst_graphdef.py', 'tnst_example_specs.py')},
              'catalog_sha256': digest(CATALOG)}
    try:
        if arguments.require_torch_only and any(other_frameworks.values()):
            raise ValueError('Torch-only isolation check found another installed framework')
        torch.set_num_threads(8)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        model = TNSTInception(arguments.model).to(arguments.device)
        report.update(model_sha256=model.manifest_sha256, constants_sha256=model.metadata['constants_sha256'],
                      gpu=torch.cuda.get_device_name() if arguments.device == 'cuda' else None, cuda_version=torch.version.cuda)
        expected = None
        if arguments.saved_reference is not None:
            inputs, expected, identity = load_saved_reference(arguments.saved_reference, model.metadata)
            report['saved_reference'] = identity
        else:
            inputs = make_inputs(arguments.include_native)
        np.savez_compressed(output / 'inputs.npz', **inputs)
        report['inputs_sha256'] = digest(output / 'inputs.npz')
        arrays = measure(model, inputs, arguments.device)
        np.savez_compressed(output / 'torch.npz', **arrays)
        repeated = measure(model, inputs, arguments.device)
        np.savez_compressed(output / 'torch-repeat.npz', **repeated)
        report['repeat_checks'] = [{'name': name, 'passed': bool(np.isfinite(array).all() and np.array_equal(array, repeated[name]))}
                                   for name, array in arrays.items()]
        del arrays, repeated, model
        report['directional_checks'] = directional_checks(arguments.model, arguments.device, output)
        report['directional_inputs_sha256'] = digest(output / 'directional-inputs.npz')
        report['reference_comparisons'] = []
        if expected is not None:
            with np.load(output / 'torch.npz', allow_pickle=False) as archive:
                report['reference_comparisons'] = compare_arrays({name: archive[name] for name in archive.files}, expected)
        report['passed'] = all(item['passed'] for key in ('repeat_checks', 'directional_checks', 'reference_comparisons')
                               for item in report[key])
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        report['seconds'] = time.perf_counter() - started
        (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--include-native', action='store_true', help='Add a 300x200 image probe, not a 3D simulation')
    parser.add_argument('--require-torch-only', action='store_true', help='Also require other ML/render frameworks to be absent')
    parser.add_argument('--saved-reference', type=Path, help='Read a historical reference folder without running its framework')
    arguments = parser.parse_args()
    if arguments.include_native and arguments.saved_reference is not None:
        parser.error('Saved reference inputs determine the shapes; omit --include-native')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    report = check(arguments)
    print(json.dumps({key: report[key] for key in ('passed', 'seconds', 'other_frameworks_installed')}, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
