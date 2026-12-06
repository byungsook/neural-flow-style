"""Independent NumPy/SciPy oracle for the declared historical TNST cubic contract."""
from __future__ import annotations
from neural_flow_style.paths import module_name

import numpy as np
from scipy import ndimage

REFERENCE_SHA256 = {
    'skimage-0.15.0-warps.py': 'a1a2f7d8a8926892bd98a8c68d4a539f0e5b55baaac7b5ea3f96ae6ffc2314fa',
    'skimage-0.15.0-warps-cy.pyx': 'ea471b013e02dae590243195cc646ddff9c0bcf6c2ad980c051c399f0e425729',
    'skimage-0.15.0-interpolation.pxd': '267da8af39b4867fac0f708322adc7ed7525157e1ca54d5def1121344b4a12f3',
    'skimage-0.15.0-dtype.py': '9c4e07dc6af4bd00badd76ffb2e38470a6d3d4e9f0e6381a6ec901997cc879a3',
    'skimage-0.15.0-LICENSE.txt': 'c76c8b912022c4c7f7d8bf63a42b0f6a2bab02fcdad641dda025d354c3591424',
}
LIMITS = {'relative_l2': 2e-6, 'relative_max': 1e-5}


def _mirror(indices: np.ndarray, size: int) -> np.ndarray:
    if size == 1:
        return np.zeros_like(indices)
    coordinates = np.abs(indices) % (2 * (size - 1))
    return np.where(coordinates >= size, 2 * (size - 1) - coordinates, coordinates)


def _hermite(previous, left, right, following, fraction):
    squared, cubed = fraction ** 2, fraction ** 3
    return ((2 * cubed - 3 * squared + 1) * left + (cubed - 2 * squared + fraction) * (right - previous) / 2
            + (-2 * cubed + 3 * squared) * right + (cubed - squared) * (following - left) / 2)


def _image_oracle(image: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    rows = image.shape[0] / shape[0] * (np.arange(shape[0]) + .5) - .5
    columns = image.shape[1] / shape[1] * (np.arange(shape[1]) + .5) - .5
    row_floor, column_floor = np.floor(rows).astype(np.int64), np.floor(columns).astype(np.int64)
    row_fraction, column_fraction = rows - row_floor, columns - column_floor
    row_fraction = row_fraction.reshape((-1, 1) + (1,) * (image.ndim - 2))
    column_fraction = column_fraction.reshape((1, -1) + (1,) * (image.ndim - 2))
    values = []
    for row_offset in (-1, 0, 1, 2):
        row = _mirror(row_floor + row_offset, image.shape[0])
        samples = [image[row[:, None], _mirror(column_floor + offset, image.shape[1])[None, :]].astype(np.float64)
                   for offset in (-1, 0, 1, 2)]
        values.append(_hermite(*samples, column_fraction))
    return _hermite(*values, row_fraction)


def _array_oracle(field: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    sigma = np.maximum(0., (np.asarray(field.shape) / np.asarray(shape) - 1) / 2)
    filtered = ndimage.gaussian_filter(field, sigma, mode='mirror', truncate=4.)
    if field.ndim == 2 or shape[2] == field.shape[2]:
        result = _image_oracle(filtered, shape)
    else:
        axes = [original / target * (np.arange(target) + .5) - .5 for original, target in zip(field.shape, shape)]
        coordinates = np.asarray(np.meshgrid(*axes, indexing='ij'))
        result = ndimage.map_coordinates(filtered, coordinates, order=3, mode='mirror', prefilter=True)
    return np.clip(result, filtered.min(), filtered.max()).astype(np.float32)


def resize_oracle(field: np.ndarray, size: tuple[int, ...]) -> np.ndarray:
    shape = tuple(size)
    if field.ndim == 4 and len(shape) == 4:
        shape = shape[:-1]
    elif field.ndim < 4 and len(shape) == field.ndim - 1:
        shape += (field.shape[-1],)
    lower, upper = field.min(), field.max()
    scaled = lower < -1 or upper > 1
    if scaled and lower == upper:
        raise ValueError('Undefined historical constant-range normalization')
    working = (field - lower) / (upper - lower) if scaled else field
    result = (np.stack([_array_oracle(working[..., channel], shape) for channel in range(field.shape[-1])], axis=-1)
              if field.ndim == 4 else _array_oracle(working, shape))
    return result * (upper - lower) + lower if scaled else result


def check(trial, reference, resize_reference, cache, output, device: str) -> dict:
    import json
    from pathlib import Path
    import subprocess
    import time

    from PIL import Image
    import scipy
    import torch

    from neural_flow_style.validation.public_normalize import difference
    from neural_flow_style.diagnostics.examples import admit, load_arrays
    from neural_flow_style.features.export import digest
    from neural_flow_style.optimization.torch import source_identity, style_image
    from neural_flow_style.optimization.operations import STYLE_SHA256
    from neural_flow_style.recipes.catalog import REVISION, audit_reference, resolve_example
    from neural_flow_style.transport.profiles import CUBIC_PROFILE, TorchProfile
    from neural_flow_style.features.resize import CONTRACT
    from neural_flow_style.data.cache import read_cache

    started = time.perf_counter()
    sources = source_identity(CUBIC_PROFILE)
    sources['check_tnst_public_resize.py'] = digest(Path(__file__))
    files = [trial / 'run/report.json', trial / 'owner.json', cache / 'manifest.json', reference / 'util.py', reference / 'LICENSE']
    files += [resize_reference / name for name in REFERENCE_SHA256]
    files += [reference / name for name in STYLE_SHA256]
    hashes = {str(path): digest(path) for path in files}
    for name, expected in REFERENCE_SHA256.items():
        if hashes[str(resize_reference / name)] != expected:
            raise ValueError('Historical resize-contract source or license hash mismatch')
    if not audit_reference(reference)['passed']:
        raise ValueError('Pinned TNST source audit failed')
    revision = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD'], text=True).strip()
    for name in ('util.py', 'LICENSE'):
        expected = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD:' + name], text=True).strip()
        actual = subprocess.check_output(['git', '-C', str(reference), 'hash-object', name], text=True).strip()
        if revision != REVISION or expected != actual:
            raise ValueError('Reference resize wrapper or license differs from the pinned commit')
    report = json.loads((trial / 'run/report.json').read_text())
    admit(report, json.loads((trial / 'owner.json').read_text()))
    if (report['example']['name'] != 'net_str' or report.get('simulation_provenance_verified') is not True
            or report['identity']['cache_manifest'] != hashes[str(cache / 'manifest.json')]):
        raise ValueError('Completed original-source curl trial and matching cache required as probe data')
    entry, = report['evaluation']
    saved = load_arrays(trial, report, entry)
    hashes[str(trial / 'run' / entry['path'])] = entry['sha256']
    potential = saved['potential'][0].transpose(1, 2, 3, 0).copy()
    del saved
    manifest, records = read_cache(cache, 70, 2)
    if manifest.get('simulation_provenance_verified') is not True or manifest['grid_xyz'] != [200, 300, 200]:
        raise ValueError('Verified native200x300x200 simulation cache required')
    density = records[0]['density'][0].copy()
    velocity = records[0]['velocity'].transpose(1, 2, 3, 0).copy()
    del records
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    operations = TorchProfile(CUBIC_PROFILE)
    checks = []

    def evaluate(name, values, target, operation):
        before = digest_bytes(values)
        tick = time.perf_counter()
        expected = resize_oracle(values, target)
        oracle_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        with torch.no_grad():
            actual = operation().detach().cpu().numpy()
            repeated = operation().detach().cpu().numpy()
        elapsed = time.perf_counter() - tick
        if (actual.shape != expected.shape or actual.dtype != np.float32 or not np.isfinite(actual).all()
                or before != digest_bytes(values)):
            raise ValueError('Resize output shape/dtype/finiteness or input preservation failed')
        metrics = difference(actual, expected)
        exact = np.array_equal(actual, repeated)
        archive = output / (name + '.npz')
        np.savez_compressed(archive, input=values, actual=actual, reference=expected, repeat=repeated)
        result = {'name': name, 'input_shape': list(values.shape), 'output_shape': list(actual.shape),
                  'passed': exact and all(metrics[key] <= limit for key, limit in LIMITS.items()),
                  'metrics': metrics, 'exact_repeat': exact, 'torch_pair_seconds': elapsed,
                  'oracle_seconds': oracle_seconds, 'path': archive.name, 'sha256': digest(archive)}
        checks.append(result)
        print(json.dumps(result), flush=True)

    def volume_case(name, values, target):
        tensor = torch.from_numpy(values)
        native = tensor[None, None] if values.ndim == 3 else tensor.movedim(-1, 0)[None]

        def operation():
            result = operations.resize_volume(native, target, device)[0].movedim(0, -1)
            return result[..., 0] if values.ndim == 3 else result

        evaluate(name, values, target, operation)

    volume_case('density-coarse', density, (61, 92, 61))
    volume_case('density-middle', density, (111, 166, 111))
    with torch.no_grad():
        mask = operations.prepare_masks([torch.from_numpy(density)[None, None]], 1., device)[0][0, 0].numpy()
    volume_case('single-frame-mask-middle', mask, (111, 166, 111))
    volume_case('velocity-middle', velocity, (111, 166, 111))
    volume_case('curl-middle', potential, (111, 166, 111))
    coarse_potential = resize_oracle(potential, (111, 166, 111))
    volume_case('derived-curl-upsample', coarse_potential, (200, 300, 200))
    alpha = {}
    for name in ('fire', 'volcano', 'nude', 'starry', 'stroke', 'spiral'):
        parameters = resolve_example(name)['parameters']
        path = reference / parameters['style_target']
        with Image.open(path) as image:
            raw = np.asarray(image)
            if image.mode == 'RGBA':
                alpha[name] = {'min': int(raw[..., 3].min()), 'max': int(raw[..., 3].max())}
                if np.any(raw[..., 3] != 255):
                    raise ValueError('Nonopaque style masking is outside the pinned catalog contract')
            rgb = np.asarray(image.convert('RGB'), dtype=np.float32)
        height, width = rgb.shape[:2]
        crop_width, crop_height = (int(height * 2 / 3), height) if width / height > 2 / 3 else (width, int(width * 3 / 2))
        left, top = (width - crop_width) // 2, (height - crop_height) // 2
        cropped = rgb[top:top + crop_height, left:left + crop_width].copy()
        for target in ((166, 111), (300, 200)):
            def operation():
                return style_image(reference, parameters, (200, *target), device, CUBIC_PROFILE, (200, 300, 200))[0].permute(1, 2, 0) * 255

            evaluate(f'{name}-{target[0]}x{target[1]}', cropped, target, operation)
    current = source_identity(CUBIC_PROFILE)
    current['check_tnst_public_resize.py'] = digest(Path(__file__))
    if sources != current or any(digest(Path(path)) != expected for path, expected in hashes.items()):
        raise ValueError('Sources or input evidence changed during resize qualification')
    return {'complete': True, 'passed': all(entry['passed'] for entry in checks), 'checks': checks, 'limits': LIMITS,
            'profile': CUBIC_PROFILE, 'contract': CONTRACT, 'device': device, 'torch': str(torch.__version__),
            'scipy': scipy.__version__, 'source_sha256': sources, 'input_sha256': hashes, 'opaque_style_alpha': alpha,
            'input_trial_profile': report['profile'], 'seconds': time.perf_counter() - started,
            'peak_cuda_allocated': torch.cuda.max_memory_allocated() if device == 'cuda' else None,
            'scope': 'Native-input mathematical resize-contract probes and exact repeats; not historical library execution/rounding, raw-gradient or complete optimization qualification'}


def digest_bytes(values: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def main() -> None:
    import argparse
    import json
    import os
    from pathlib import Path
    import sys

    from neural_flow_style.diagnostics.examples import admit_owner
    from neural_flow_style.recipes.catalog import ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trial', 'reference', 'resize-reference', 'cache', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs'):
        parser.error('Use a fresh ignored output directory')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', timeout=1800, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    try:
        report = check(arguments.trial.resolve(), arguments.reference.resolve(), arguments.resize_reference.resolve(),
                       arguments.cache.resolve(), output, arguments.device)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
