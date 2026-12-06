"""Qualify the current Torch camera against independent storage-axis interpolation."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file

import argparse
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from neural_flow_style.validation.public_normalize import difference
from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.optimization.operations import render, rotate_public
from neural_flow_style.recipes.catalog import ROOT, REVISION, audit_reference
from neural_flow_style.data.cache import read_cache

LIMITS = {'relative_l2': 2e-5, 'relative_max': 1e-4}
VIEWS = ((0., 0.), (5., 10.), (0., 95.), (90., 0.), (88.75, -7.25))


def reference_matrix(view, dtype=np.float64):
    if len(view) != 2 or not np.isfinite(view).all():
        raise ValueError('Two finite camera angles required')
    pitch, yaw = np.asarray(view, dtype=np.float64) / 180 * np.pi
    pitch_cosine, pitch_sine = np.cos(pitch), np.sin(pitch)
    yaw_cosine, yaw_sine = np.cos(yaw), np.sin(yaw)
    return np.asarray(((yaw_cosine * pitch_cosine, -yaw_cosine * pitch_sine, -yaw_sine),
                       (pitch_sine, pitch_cosine, 0.),
                       (yaw_sine * pitch_cosine, -yaw_sine * pitch_sine, yaw_cosine)), dtype=dtype)


def reference_coordinates(shape, view, dtype=np.float64):
    if len(shape) != 3 or any(type(size) is not int or size < 1 for size in shape):
        raise ValueError('Three positive storage-axis dimensions required')
    axes = [np.linspace(-1, 1, size, dtype=dtype) for size in shape]
    grid = np.stack(np.meshgrid(*axes, indexing='ij'))
    return (reference_matrix(view, dtype) @ grid.reshape(3, -1)).reshape(grid.shape)


def stencil(shape, coordinates):
    if coordinates.ndim != 4 or coordinates.shape[0] != 3 or not np.isfinite(coordinates).all():
        raise ValueError('Finite storage-axis coordinates required')
    extent = (np.asarray(shape, dtype=coordinates.dtype) - 1).reshape(3, 1, 1, 1)
    cells = (coordinates + 1) * extent * .5
    lower = np.clip(np.floor(cells), 0, extent).astype(np.int64)
    upper = np.clip(np.floor(cells) + 1, 0, extent).astype(np.int64)
    fraction = cells - lower.astype(coordinates.dtype)
    for corner in product((0, 1), repeat=3):
        indices = [upper[axis] if high else lower[axis] for axis, high in enumerate(corner)]
        weights = [fraction[axis] if high else 1 - fraction[axis] for axis, high in enumerate(corner)]
        flat = (indices[0] * shape[1] + indices[1]) * shape[2] + indices[2]
        yield flat, weights[0] * weights[1] * weights[2]


def reference_sample(field, coordinates, cotangent=None):
    if field.ndim != 3 or not np.isfinite(field).all():
        raise ValueError('Finite scalar DHW input required')
    if cotangent is not None and (cotangent.shape != coordinates.shape[1:] or not np.isfinite(cotangent).all()):
        raise ValueError('Finite matching output cotangent required')
    values = field.reshape(-1)
    output = np.zeros(coordinates.shape[1:], dtype=coordinates.dtype)
    adjoint = np.zeros(field.size, dtype=np.float64) if cotangent is not None else None
    for indices, weights in stencil(field.shape, coordinates):
        output += values[indices] * weights
        if adjoint is not None:
            adjoint += np.bincount(indices.ravel(), weights=(weights * cotangent).ravel(), minlength=field.size)
    return output, None if adjoint is None else adjoint.reshape(field.shape)


def reference_image(rotated, transmit):
    if not np.isfinite(transmit) or transmit < 0:
        raise ValueError('Finite nonnegative extinction required')
    working = rotated[::-1]
    image = (working * np.exp(-transmit * np.cumsum(working, axis=0))).sum(axis=0)
    maximum = image.max()
    if not np.isfinite(image).all() or maximum <= 0:
        raise ValueError('Public image normalization is undefined for this field')
    return image / maximum


def measure(field, view, transmit, cotangent):
    references = reference_coordinates(field.shape, view)
    expected, adjoint = reference_sample(field.astype(np.float64), references, cotangent.astype(np.float64))
    tensor = torch.from_numpy(field)[None, None].requires_grad_(True)
    dual = torch.from_numpy(cotangent)[None, None]
    rotated = rotate_public(tensor, *view)
    gradient, = torch.autograd.grad((rotated * dual).sum(), tensor)
    actual = rotated.detach()[0, 0].numpy().copy()
    del rotated
    repeated = rotate_public(tensor, *view)
    repeated_gradient, = torch.autograd.grad((repeated * dual).sum(), tensor)
    with torch.no_grad():
        image = render(tensor, transmit, list(view))[0, 0].numpy().copy()
    arrays = {'input': field, 'cotangent': cotangent, 'rotation': actual, 'reference_rotation': expected,
              'repeat_rotation': repeated.detach()[0, 0].numpy().copy(),
              'gradient': gradient[0, 0].numpy().copy(), 'reference_gradient': adjoint,
              'repeat_gradient': repeated_gradient[0, 0].numpy().copy(),
              'image': image, 'reference_image': reference_image(expected, transmit)}
    metrics = {name: difference(arrays[name], arrays['reference_' + name]) for name in ('rotation', 'gradient', 'image')}
    exact = all(np.array_equal(arrays[name], arrays['repeat_' + name]) for name in ('rotation', 'gradient'))
    passed = exact and all(values[key] <= limit for values in metrics.values() for key, limit in LIMITS.items())
    return arrays, {'passed': passed, 'metrics': metrics, 'exact_repeats': exact}


def fingerprints(profile):
    names = ('check_tnst_camera.py', 'compare_tnst_examples.py', 'check_tnst_public_normalize.py')
    return {**source_identity(profile), **{name: digest(source_file(name)) for name in names}}


def check(curl_trial, scalar_trial, reference, cache, output):
    started = time.perf_counter()
    hashes = {str(path): digest(path) for path in (reference / 'transform.py', reference / 'styler.py',
                                                  reference / 'LICENSE', cache / 'manifest.json')}
    if not audit_reference(reference)['passed']:
        raise ValueError('Pinned source audit failed')
    revision = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD'], text=True).strip()
    for name in ('transform.py', 'styler.py', 'LICENSE'):
        committed = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD:' + name], text=True).strip()
        actual = subprocess.check_output(['git', '-C', str(reference), 'hash-object', name], text=True).strip()
        if revision != REVISION or actual != committed:
            raise ValueError('Reference camera/renderer/license differs from the pinned source')
    fields = {}
    sources = None
    profile = None
    for trial, name, label in ((curl_trial, 'net_str', 'curl'), (scalar_trial, 'fire', 'scalar')):
        report_path, owner_path = trial / 'run/report.json', trial / 'owner.json'
        hashes.update({str(path): digest(path) for path in (report_path, owner_path)})
        report = json.loads(report_path.read_text())
        admit(report, json.loads(owner_path.read_text()))
        if (report['example']['name'] != name or report['simulation_provenance_verified'] is not True
                or report['grid_xyz'] != [200, 300, 200]
                or report['identity']['cache_manifest'] != hashes[str(cache / 'manifest.json')]
                or report['identity']['sources'] != source_identity(report['profile'])
                or (profile is not None and profile != report['profile'])):
            raise ValueError('Matching native original-source completed scalar/curl trials required')
        profile = report['profile']
        current = fingerprints(profile)
        if sources is not None and sources != current:
            raise ValueError('Source identity changed')
        sources = current
        entry, = report['evaluation']
        if entry['frame'] != 70:
            raise ValueError('Native frame70 required')
        fields[label] = load_arrays(trial, report, entry)['density'][0, 0].copy()
        hashes[str(trial / 'run' / entry['path'])] = entry['sha256']
    manifest, records = read_cache(cache, 70, 1)
    if manifest.get('simulation_provenance_verified') is not True or manifest['grid_xyz'] != [200, 300, 200]:
        raise ValueError('Verified native simulation cache required')
    fields['original'] = records[0]['density'][0].copy()
    for entry in manifest['saved']:
        if entry['frame'] == 70:
            hashes[str(cache / entry['path'])] = entry['sha256']
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    cotangent = np.random.RandomState(20260928).normal(size=(200, 300, 200)).astype(np.float32)
    checks = []
    for label, field in fields.items():
        for index, view in enumerate(VIEWS):
            tick = time.perf_counter()
            arrays, result = measure(field, view, .1, cotangent)
            path = output / f'{label}-{index}.npz'
            np.savez_compressed(path, **arrays)
            result.update(field=label, view=list(view), seconds=time.perf_counter() - tick,
                          path=path.name, sha256=digest(path))
            checks.append(result)
            print(json.dumps(result), flush=True)
            del arrays
    if sources != fingerprints(profile) or any(digest(Path(path)) != expected for path, expected in hashes.items()):
        raise ValueError('Source or input evidence changed during camera checks')
    return {'complete': True, 'passed': all(entry['passed'] for entry in checks), 'checks': checks, 'limits': LIMITS,
            'profile': profile, 'source_sha256': sources, 'input_sha256': hashes, 'device': 'cpu',
            'torch': str(torch.__version__), 'numpy': str(np.__version__), 'seconds': time.perf_counter() - started,
            'renderer': 'Torch orthographic cumulative transmittance, storage-ZYX camera, extinction0.1,300x200 grayscale',
            'scope': 'Native camera values/input VJPs and rendered values against float64 mathematical source semantics; not historical float32/reduction rounding, neural-chain or production qualification',
            'adaptations': ['Current camera already uses explicit gathers, not grid_sample.',
                            'Current implementation clamps continuous cell coordinates before interpolation.',
                            'Current implementation constructs matrices in field dtype and recovers coordinates through displacement subtraction.',
                            'Current renderer clamps nonnegative values again after rotation and keeps a finite-vacuum guard.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('curl-trial', 'scalar-trial', 'reference', 'cache', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs'):
        parser.error('Use a fresh ignored output directory')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', timeout=1800, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    try:
        report = check(arguments.curl_trial.resolve(), arguments.scalar_trial.resolve(), arguments.reference.resolve(),
                       arguments.cache.resolve(), output)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
