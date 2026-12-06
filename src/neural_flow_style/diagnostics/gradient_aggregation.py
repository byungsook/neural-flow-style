"""Measure sum-versus-mean view-gradient updates on saved native Torch solutions."""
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
import torch

from neural_flow_style.validation.public_normalize import difference
from neural_flow_style.validation.transport import admit_checks
from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.optimization.operations import evaluation_views, render
from neural_flow_style.recipes.catalog import ROOT, REVISION, audit_reference
from neural_flow_style.features.inception import TNSTInception, TNSTObjective
from neural_flow_style.transport.profiles import CUBIC_PROFILE, TorchProfile
from neural_flow_style.features.normalize import downsample, public_kernel, upsample
from neural_flow_style.data.cache import read_cache

LIMITS = {'relative_l2': 2e-5, 'relative_max': 1e-4}


def accumulate(total, mean, derivative, count):
    if (type(count) is not int or count < 1 or total.shape != derivative.shape or mean.shape != derivative.shape
            or total.dtype != derivative.dtype or mean.dtype != derivative.dtype or not torch.isfinite(derivative).all()):
        raise ValueError('Matching finite gradient accumulators and positive view count required')
    total.add_(derivative)
    mean.add_(derivative / count)


def pyramid_scales(field, levels):
    if type(levels) is not int or levels < 0:
        raise ValueError('Nonnegative pyramid depth required')
    if levels == 0:
        magnitude = float(field.abs().mean())
        return [{'level': 0, 'kind': 'mean_absolute', 'magnitude': magnitude, 'floor': 1e-7,
                 'floor_active': magnitude < 1e-7}]
    kernel = public_kernel(field)
    coarse = field
    scales = []
    for level in range(levels):
        low = downsample(coarse, kernel)
        residual = coarse - upsample(low, tuple(coarse.shape[-3:]), kernel)
        magnitude = float(residual.square().mean().sqrt())
        scales.append({'level': level, 'kind': 'residual_rms', 'magnitude': magnitude,
                       'floor': 1e-10, 'floor_active': magnitude < 1e-10})
        coarse = low
    magnitude = float(coarse.square().mean().sqrt())
    scales.append({'level': levels, 'kind': 'coarse_rms', 'magnitude': magnitude,
                   'floor': 1e-10, 'floor_active': magnitude < 1e-10})
    return scales


def update_comparison(total, mean, mask, parameters):
    from neural_flow_style.features.normalize import laplacian_normalize
    from neural_flow_style.optimization.smoothing import smooth_gradient

    sigma, levels, rate = parameters['g_sigma'], parameters['lap_n'], parameters['lr']
    ascent = smooth_gradient(-total, sigma)
    descent = smooth_gradient(mean, sigma)
    public_update = laplacian_normalize(ascent, levels) * rate
    current_update = -float(rate) * laplacian_normalize(descent, levels)
    if parameters['mask']:
        public_update *= mask
        current_update *= mask
    repeated = TorchProfile(CUBIC_PROFILE).gradient_update(mean, rate, sigma, levels,
                                                         mask if parameters['mask'] else None)
    arrays = {name: value.detach().numpy() for name, value in
              (('source_sum_update', public_update), ('current_mean_update', current_update), ('repeat_update', repeated))}
    metrics = difference(arrays['current_mean_update'], arrays['source_sum_update'])
    exact = np.array_equal(arrays['current_mean_update'], arrays['repeat_update'])
    return arrays, {'update_metrics': metrics, 'current_update_exact_repeat': exact,
                    'source_pyramid': pyramid_scales(ascent, levels), 'current_pyramid': pyramid_scales(descent, levels),
                    'update_within_limits': exact and all(metrics[key] <= limit for key, limit in LIMITS.items())}


def fingerprints():
    names = ('diagnose_tnst_gradient_aggregation.py', 'check_tnst_public_normalize.py', 'compare_tnst_examples.py')
    return {**source_identity(CUBIC_PROFILE), **{name: digest(source_file(name)) for name in names}}


def diagnose(suite, reference, cache, model_directory, checks_path, output, names):
    started = time.perf_counter()
    sources = fingerprints()
    paths = (reference / 'styler.py', reference / 'util.py', reference / 'LICENSE', cache / 'manifest.json',
             model_directory / 'model.json', model_directory / 'constants.npz', model_directory / 'tensorflow_inception_graph.pb', checks_path)
    hashes = {str(path): digest(path) for path in paths}
    revision = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION or not audit_reference(reference)['passed']:
        raise ValueError('Pinned TNST reference required')
    for name in ('styler.py', 'util.py', 'LICENSE'):
        expected = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD:' + name], text=True).strip()
        actual = subprocess.check_output(['git', '-C', str(reference), 'hash-object', name], text=True).strip()
        if expected != actual:
            raise ValueError('Reference gradient/normalizer/license source changed')
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    model = TNSTInception(model_directory)
    admit_checks(json.loads(checks_path.read_text()), CUBIC_PROFILE, model.manifest_sha256, 'cpu')
    manifest, records = read_cache(cache, 70, 1)
    if manifest.get('simulation_provenance_verified') is not True or manifest['grid_xyz'] != [200, 300, 200]:
        raise ValueError('Verified original-source native cache required')
    for entry in manifest['saved']:
        if entry['frame'] == 70:
            hashes[str(cache / entry['path'])] = entry['sha256']
    density = torch.from_numpy(records[0]['density'])[None]
    operations = TorchProfile(CUBIC_PROFILE)
    results = []
    for name in names:
        trial = suite / 'trials' / name / 'run'
        report_path, owner_path = trial / 'run/report.json', trial / 'owner.json'
        hashes.update({str(path): digest(path) for path in (report_path, owner_path)})
        report = json.loads(report_path.read_text())
        admit(report, json.loads(owner_path.read_text()))
        identity = report['identity']
        parameters = report['example']['parameters']
        if (report['profile'] != CUBIC_PROFILE or identity['sources'] != source_identity(CUBIC_PROFILE)
                or identity['model_manifest'] != model.manifest_sha256 or report['grid_xyz'] != [200, 300, 200]
                or identity['cache_manifest'] != hashes[str(cache / 'manifest.json')]
                or report['simulation_provenance_verified'] is not True or report['example']['name'] != name
                or parameters['w_style'] != 0 or parameters['num_frames'] != 1 or parameters['pool1'] is not True):
            raise ValueError('Matching completed native semantic trial and current model/source/cache required')
        entry, = report['evaluation']
        if entry['frame'] != 70:
            raise ValueError('Frame70 required')
        potential = torch.from_numpy(load_arrays(trial, report, entry)['potential']).requires_grad_(True)
        hashes[str(trial / 'run' / entry['path'])] = entry['sha256']
        objective = TNSTObjective(model, parameters)
        views = evaluation_views(parameters)
        total, mean = torch.zeros_like(potential), torch.zeros_like(potential)
        directory = output / name
        directory.mkdir()
        gradients = []
        losses = []
        tick = time.perf_counter()
        for index, view in enumerate(views):
            loss = objective(render(operations.deform(density, potential, parameters), parameters['transmit'], view))
            derivative, = torch.autograd.grad(loss, potential)
            with torch.no_grad():
                accumulate(total, mean, derivative, len(views))
            path = directory / f'gradient-{index}.npy'
            np.save(path, derivative.numpy(), allow_pickle=False)
            gradients.append({'view': view, 'path': str(path.relative_to(output)), 'sha256': digest(path)})
            losses.append(float(loss.detach()))
            print(json.dumps({'example': name, 'view': index, 'loss': losses[-1]}), flush=True)
            del derivative, loss
        with torch.no_grad():
            mask, = operations.prepare_masks([density], parameters['g_sigma'], 'cpu')
            arrays, result = update_comparison(total, mean, mask, parameters)
        path = directory / 'updates.npz'
        np.savez_compressed(path, density=density.numpy(), potential=potential.detach().numpy(), mask=mask.numpy(),
                            gradient_sum=total.numpy(), gradient_mean=mean.numpy(), **arrays)
        result.update(name=name, gradients=gradients, losses=losses, path=str(path.relative_to(output)), sha256=digest(path),
                      seconds=time.perf_counter() - tick, optimization_trial_device=identity['device'])
        results.append(result)
        print(json.dumps({key: value for key, value in result.items() if key != 'gradients'}), flush=True)
        del arrays, potential, total, mean
    if sources != fingerprints() or any(digest(Path(path)) != expected for path, expected in hashes.items()):
        raise ValueError('Sources or input evidence changed during gradient diagnostic')
    return {'complete': True, 'passed': all(entry['update_within_limits'] for entry in results), 'results': results,
            'limits': LIMITS, 'source_sha256': sources, 'input_sha256': hashes, 'device': 'cpu', 'profile': CUBIC_PROFILE,
            'torch': str(torch.__version__), 'seconds': time.perf_counter() - started,
            'scope': 'Sum-versus-mean normalization sensitivity using actual native Torch loss gradients at saved final fields and fixed evaluation cameras; not historical gradients, replayed optimizer steps, visual equivalence or convergence proof',
            'renderer': 'Torch orthographic cumulative transmittance, normalized storage ZYX, native300x200 film, recipe extinction',
            'optimizer_modified': False, 'updated_potential_applied': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('suite', 'reference', 'cache', 'model', 'checks', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--examples', nargs='+', choices=('net', 'square', 'cloud'), default=['net', 'square', 'cloud'])
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs') or len(set(arguments.examples)) != len(arguments.examples):
        parser.error('Use fresh ignored output and unique examples')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', timeout=1800, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    try:
        report = diagnose(arguments.suite.resolve(), arguments.reference.resolve(), arguments.cache.resolve(),
                          arguments.model.resolve(), arguments.checks.resolve(), output, arguments.examples)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
