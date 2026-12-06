"""Read complete semantic checkpoint trajectories without running optimization."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from neural_flow_style.validation.public_normalize import difference
from neural_flow_style.validation.transport import admit_checks
from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.diagnostics.semantic_previews import NAMES, numpy_components
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity, validate_resume
from neural_flow_style.optimization.checkpoint import load_checkpoint
from neural_flow_style.optimization.operations import evaluation_views, octaves, render
from neural_flow_style.recipes.catalog import ROOT, resolve_example
from neural_flow_style.features.inception import TNSTInception, semantic_loss
from neural_flow_style.transport.profiles import CUBIC_PROFILE, TorchProfile
from neural_flow_style.data.cache import read_cache

LIMITS = {'relative_l2': 2e-5, 'relative_max': 1e-4}


def checkpoint_index(directory, identity):
    parameters = identity['parameters']
    expected = {(octave, step) for octave in range(parameters['octave_n'])
                for step in range(1, parameters['iter'] + 1) if step % 5 == 0 or step == parameters['iter']}
    records = {}
    for path in directory.glob('checkpoint-*.json'):
        receipt = json.loads(path.read_text())
        progress = (receipt.get('octave'), receipt.get('next_step'))
        if (receipt.get('identity') != identity or any(type(value) is not int for value in progress)
                or progress not in expected or progress in records):
            raise ValueError('Complete unique source-bound checkpoint schedule required')
        records[progress] = path
    if set(records) != expected:
        raise ValueError('Missing saved checkpoint states; do not interpolate missing optimization')
    manifest = json.loads((directory / 'checkpoint.json').read_text())
    if (manifest.get('format_version') != 2
            or manifest.get('current') != records[max(expected)].name
            or manifest.get('previous') != records[sorted(expected)[-2]].name):
        raise ValueError('Final manifest must identify the last two saved checkpoints')
    return [(progress, records[progress]) for progress in sorted(records)]


def verify_history(state, report, shapes):
    parameters = report['identity']['parameters']
    validate_resume(state, report['identity'], shapes, parameters['iter'], 1, 1)
    progress = state['octave'] * parameters['iter'] + state['next_step']
    if state['history'] != report['history'][:progress]:
        raise ValueError('Checkpoint history is not the exact completed-trial prefix')
    return progress


def image_statistics(images):
    if (images.ndim != 3 or images.dtype != np.float32 or min(images.shape) < 1
            or not np.isfinite(images).all() or np.any(images < 0) or np.any(images > 1)):
        raise ValueError('Finite normalized float32 view films required')
    return {'means': images.mean(axis=(1, 2), dtype=np.float64).tolist(),
            'bright_fractions': np.mean(images >= .75, axis=(1, 2)).tolist(),
            'nonzero_fractions': np.mean(images > 0, axis=(1, 2)).tolist()}


def fingerprint():
    names = ('inspect_tnst_trajectory.py', 'compare_tnst_examples.py', 'diagnose_tnst_semantic_previews.py',
             'check_tnst_public_normalize.py')
    return {**source_identity(CUBIC_PROFILE), **{name: digest(source_file(name)) for name in names}}


def evaluate_state(density, model, parameters, cameras, directory, label):
    images, terms, objectives = [], [], []
    endpoint, channel = parameters['content_layer'], parameters['content_channel']
    with torch.no_grad():
        for camera in [None, *cameras]:
            image = render(density, parameters['transmit'], camera)
            feature = model(image, (endpoint,))[endpoint]
            parts = numpy_components(feature.numpy(), channel)
            objective = float(semantic_loss(feature, channel))
            if not np.isfinite(objective) or abs(objective - parts.sum()) > 1e-5 + 1e-6 * np.abs(parts).sum():
                raise ValueError('Source semantic objective decomposition failed')
            images.append(image[0, 0].numpy().copy())
            terms.append(parts)
            objectives.append(objective)
    images = np.stack(images)
    parts = np.stack(terms)
    losses = np.asarray(objectives, dtype=np.float64)
    statistics = image_statistics(images)
    path = directory / (label + '.npz')
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, films=images, terms=parts, objectives=losses)
    return {'path': path.name, 'sha256': digest(path), 'front_objective': objectives[0],
            'fixed_view_objective_mean': float(losses[1:].mean()),
            'front_terms': parts[0].tolist(), 'fixed_view_terms_mean': parts[1:].mean(axis=0).tolist(),
            'front_mean': statistics['means'][0], 'fixed_view_mean': float(np.mean(statistics['means'][1:])),
            **statistics}, images[0]


def gallery(states, directory, name):
    selected = [state for state in states if state['kind'] != 'source']
    canvas = Image.new('RGB', (5 * 200, 3 * 350 + 40), '#202020')
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), name + ': stage entry, then saved updates 5 / 10 / 15 / 20', fill='white')
    draw.text((8, 22), 'Native stage pixels, centered; no rescaling or contrast changes.', fill='#ffcc88')
    for index, state in enumerate(selected):
        with np.load(directory / state['path'], allow_pickle=False) as archive:
            film = archive['films'][0]
        image = Image.fromarray((film * 255).astype(np.uint8))
        left, top = index % 5 * 200, index // 5 * 350 + 40
        draw.text((left + 5, top + 3), f"o{state['octave']} / {state['kind']} {state['step']}", fill='white')
        draw.text((left + 5, top + 18), f"mean {state['front_mean']:.4f}", fill='white')
        canvas.paste(image, (left + (200 - image.width) // 2, top + 40 + (300 - image.height) // 2))
    path = directory / 'trajectory.png'
    canvas.save(path)
    return digest(path)


def inspect(arguments, output):
    started = time.perf_counter()
    sources = fingerprint()
    paths = (arguments.cache / 'manifest.json', arguments.model / 'model.json',
             arguments.model / 'constants.npz', arguments.checks)
    hashes = {str(path): digest(path) for path in paths}
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    model = TNSTInception(arguments.model)
    admit_checks(json.loads(arguments.checks.read_text()), CUBIC_PROFILE, model.manifest_sha256, 'cpu')
    manifest, records = read_cache(arguments.cache, 70, 1)
    if manifest.get('simulation_provenance_verified') is not True or manifest['grid_xyz'] != [200, 300, 200]:
        raise ValueError('Verified original-source native cache required')
    for entry in manifest['saved']:
        if entry['frame'] == 70:
            hashes[str(arguments.cache / entry['path'])] = entry['sha256']
    original = torch.from_numpy(records[0]['density'])[None]
    operations = TorchProfile(CUBIC_PROFILE)
    results = []
    for name in NAMES:
        trial = arguments.suite / 'trials' / name / 'run'
        report_path, owner_path = trial / 'run/report.json', trial / 'owner.json'
        hashes.update({str(path): digest(path) for path in (report_path, owner_path, trial / 'run/checkpoint.json')})
        report = json.loads(report_path.read_text())
        admit(report, json.loads(owner_path.read_text()), require_improvement=False)
        parameters = resolve_example(name)['parameters']
        identity = report['identity']
        if (report.get('resumed_from') or report['profile'] != CUBIC_PROFILE or report['example']['name'] != name
                or report.get('simulation_provenance_verified') is not True
                or identity['parameters'] != parameters or identity['sources'] != source_identity(CUBIC_PROFILE)
                or identity['model_manifest'] != model.manifest_sha256
                or identity['cache_manifest'] != hashes[str(arguments.cache / 'manifest.json')]):
            raise ValueError('Fresh completed source-matched semantic trial required')
        shapes = octaves((200, 300, 200), parameters)
        cameras = evaluation_views(parameters)
        index = dict(checkpoint_index(trial / 'run', identity))
        directory = output / name
        directory.mkdir(exist_ok=False)
        states = []
        last_potential = None
        for octave, shape in enumerate(shapes):
            source = operations.resize_volume(original, shape, 'cpu')
            result, _ = evaluate_state(source, model, parameters, cameras, directory, f'o{octave}-source')
            states.append({**result, 'kind': 'source', 'octave': octave, 'step': 0, 'shape_zyx': list(shape),
                           'completed_updates': octave * parameters['iter'], 'checkpoint_receipt': None})
            entry_potential = (torch.zeros_like(source) if last_potential is None
                               else operations.resize_volume(last_potential, shape, 'cpu'))
            entry_density = operations.deform(source, entry_potential, parameters)
            result, _ = evaluate_state(entry_density, model, parameters, cameras, directory, f'o{octave}-entry')
            states.append({**result, 'kind': 'entry', 'octave': octave, 'step': 0, 'shape_zyx': list(shape),
                           'completed_updates': octave * parameters['iter'], 'checkpoint_receipt': None,
                           'entry_origin': 'zero potential' if octave == 0 else 'CPU upsample of preceding saved octave-end field'})
            del entry_potential, entry_density
            for step in range(5, parameters['iter'] + 1, 5):
                receipt = index[(octave, step)]
                hashes.update({str(path): digest(path) for path in (receipt, receipt.with_suffix('.pt'))})
                state = load_checkpoint(receipt, np.random.RandomState(1), identity)
                progress = verify_history(state, report, shapes)
                last_potential = state['fields'][0]
                density = operations.deform(source, last_potential, parameters)
                result, front = evaluate_state(density, model, parameters, cameras, directory, f'o{octave}-s{step:02d}')
                states.append({**result, 'kind': 'checkpoint', 'octave': octave, 'step': step,
                               'shape_zyx': list(shape), 'completed_updates': progress,
                               'checkpoint_receipt': str(receipt)})
                print(json.dumps({'name': name, 'octave': octave, 'step': step,
                                  'front_mean': result['front_mean'], 'fixed_view_objective': result['fixed_view_objective_mean']}), flush=True)
                if (octave, step) == max(index):
                    entry, = report['evaluation']
                    arrays = load_arrays(trial, report, entry)
                    hashes[str(trial / 'run' / entry['path'])] = entry['sha256']
                    exact_potential = np.array_equal(last_potential.numpy(), arrays['potential'])
                    final_checks = {'density': difference(density.numpy(), arrays['density']),
                                    'front_film': difference(front, arrays['stylized_image'][0, 0])}
                    final_passed = exact_potential and all(metrics[key] <= limit
                        for metrics in final_checks.values() for key, limit in LIMITS.items())
                    saved_objective = entry['final_loss']
                    del arrays
                del state, density
        case = {'name': name, 'states': states, 'fixed_views_phi_theta': cameras,
                'final_potential_exact': exact_potential, 'final_cpu_vs_saved_cuda': final_checks,
                'final_saved_objective': saved_objective,
                'final_objective_difference': states[-1]['fixed_view_objective_mean'] - saved_objective,
                'gallery_sha256': gallery(states, directory, name), 'passed': final_passed}
        (directory / 'case.json').write_text(json.dumps({'case': case, 'source_sha256': sources,
            'input_sha256': hashes, 'scope': 'Intermediate case evidence; require final report and clean owner for acceptance'}, indent=2) + '\n')
        results.append(case)
    if fingerprint() != sources or any(digest(Path(path)) != expected for path, expected in hashes.items()):
        raise ValueError('Source, checkpoint or trial inputs changed during inspection')
    return {'complete': True, 'passed': all(entry['passed'] for entry in results), 'results': results,
            'input_sha256': hashes, 'source_sha256': sources, 'device': 'cpu', 'torch': str(torch.__version__),
            'limits': LIMITS, 'seconds': time.perf_counter() - started,
            'optimization_executed': False, 'contrast_adjusted': False,
            'renderer': 'Torch orthographic cumulative-transmittance grayscale proxy; native stage films, recipe extinction',
            'scope': 'Saved-field trajectory inspection plus CPU final-density/film agreement; reconstructed stage entries '
                     'are not saved CUDA pre-update states. Different octaves have different objectives. '
                     'Fixed cameras are not sampled training cameras. No historical, native-gradient, artistic or production equivalence.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('suite', 'cache', 'model', 'checks', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--timeout-seconds', type=int, default=5400)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.timeout_seconds <= 0:
        parser.error('A positive finite owner timeout is required')
    for name in ('suite', 'cache', 'model', 'checks', 'output'):
        setattr(arguments, name, getattr(arguments, name).resolve())
    output = arguments.output
    if not output.is_relative_to(ROOT / 'outputs'):
        parser.error('Use a fresh ignored output directory')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', timeout=arguments.timeout_seconds, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    try:
        report = inspect(arguments, output)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
