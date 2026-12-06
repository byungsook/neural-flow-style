"""Compare complete catalog camera schedules with pinned NumPy reference functions."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file

import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from neural_flow_style.diagnostics.examples import admit
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.optimization.operations import load_poisson, views
from neural_flow_style.recipes.catalog import ROOT, REVISION, audit_reference, load_catalog, resolve_example
from neural_flow_style.transport.profiles import CUBIC_PROFILE

FUNCTIONS = ('rot_mat', 'rot_mat_poisson', 'rot_mat_uniform', 'rot_y_3d', 'rot_z_3d')


def source_sampler(text, sampler):
    tree = ast.parse(text)
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS]
    if len(selected) != len(FUNCTIONS) or {node.name for node in selected} != set(FUNCTIONS):
        raise ValueError('Exactly the five pinned pure NumPy sampling functions required')
    if any(node.decorator_list or any(isinstance(child, (ast.Import, ast.ImportFrom)) for child in ast.walk(node)) for node in selected):
        raise ValueError('Sampling functions must have no decorators or local imports')
    namespace = {'np': np, 'PoissonDisc': sampler}
    exec(compile(ast.Module(body=selected, type_ignores=[]), 'pinned-transform-sampling-functions', 'exec'), namespace)
    return namespace['rot_mat']


def same_rng(first, second):
    first_state, second_state = first.get_state(), second.get_state()
    return (first_state[0] == second_state[0] and np.array_equal(first_state[1], second_state[1])
            and first_state[2:] == second_state[2:])


def reference_views(function, parameters, random_state):
    names = ('phi0', 'phi1', 'phi_unit', 'theta0', 'theta1', 'theta_unit')
    _, sampled = function(*(parameters[name] for name in names), sample_type=parameters['sample_type'],
                          rng=random_state, nv=parameters['n_views'])
    return [[float(view['phi']), float(view['theta'])] for view in sampled]


def schedule(parameters, function, sampler):
    if not parameters['rotate'] or parameters['sample_type'] != 'poisson' or parameters['v_batch'] != 1:
        raise ValueError('Only the catalog rotated single-view-batch Poisson schedule is admitted')
    public_rng = np.random.RandomState(parameters['seed'])
    current_rng = np.random.RandomState(parameters['seed'])
    cached = reference_views(function, parameters, public_rng)
    count = parameters['iter'] * parameters['octave_n'] * parameters['num_frames']
    reference, current = [], []
    rng_checks = []
    for index in range(count):
        sampled = views(parameters, current_rng, sampler)
        reference.append(cached)
        current.append(sampled)
        rng_checks.append(same_rng(public_rng, current_rng))
        cached = reference_views(function, parameters, public_rng)
    lookahead = views(parameters, current_rng, sampler)
    first, second = np.asarray(reference, dtype=np.float64), np.asarray(current, dtype=np.float64)
    shape = (count, parameters['n_views'], 2)
    if first.shape != shape or second.shape != shape or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError('Malformed full sampling schedule')
    return {'reference': first, 'current': second, 'reference_lookahead': np.asarray(cached),
            'current_lookahead': np.asarray(lookahead)}, {
                'batches': count, 'views_per_batch': parameters['n_views'], 'exact': bool(np.array_equal(first, second)),
                'rng_after_matching_draws_exact': all(rng_checks),
                'lookahead_exact': cached == lookahead and same_rng(public_rng, current_rng),
                'ordering': 'octave, step, ascending frame, view; public caches one extra next batch'}


def check(arguments):
    started = time.perf_counter()
    source_files = {**source_identity(CUBIC_PROFILE), **{name: digest(source_file(name)) for name in
                    ('check_tnst_view_schedule.py', 'compare_tnst_examples.py')}}
    reference = arguments.reference
    inputs = {str(reference / name): digest(reference / name) for name in ('transform.py', 'styler.py', 'poisson.py', 'LICENSE')}
    revision = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION or not audit_reference(reference)['passed']:
        raise ValueError('Pinned audited reference required')
    for name in ('transform.py', 'styler.py', 'poisson.py', 'LICENSE'):
        expected = subprocess.check_output(['git', '-C', str(reference), 'rev-parse', 'HEAD:' + name], text=True).strip()
        actual = subprocess.check_output(['git', '-C', str(reference), 'hash-object', name], text=True).strip()
        if actual != expected:
            raise ValueError('Reference source changed')
    sampler = load_poisson(reference)
    function = source_sampler((reference / 'transform.py').read_text(), sampler)
    results, unobserved = [], []
    for entry in load_catalog()['examples']:
        name = entry['name']
        parameters = resolve_example(name)['parameters']
        arrays, result = schedule(parameters, function, sampler)
        histories = []
        for arm in ('run', 'repeat', 'control') if name == 'fire_seq' else ('run', 'repeat'):
            trial = arguments.suite / 'trials' / name / arm
            paths = [trial / 'run/report.json', trial / 'owner.json']
            if not all(path.exists() for path in paths):
                unobserved.append({'name': name, 'arm': arm, 'reason': 'No complete report/owner pair at inspection'})
                continue
            report = json.loads(paths[0].read_text())
            admit(report, json.loads(paths[1].read_text()), require_improvement=False)
            if report['identity']['sources'] != source_identity(CUBIC_PROFILE) or report['profile'] != CUBIC_PROFILE:
                raise ValueError('Current cubic-profile trial required')
            actual = np.asarray([batch for step in report['history'] for batch in step['views']], dtype=np.float64)
            exact = np.array_equal(actual, arrays['reference'])
            histories.append({'arm': arm, 'exact': bool(exact), 'batches': len(actual)})
            for path in paths:
                inputs[str(path)] = digest(path)
        path = arguments.output / (name + '.npz')
        np.savez_compressed(path, **arrays)
        result.update(name=name, path=path.name, sha256=digest(path), observed_histories=histories)
        result['passed'] = all(result[key] for key in ('exact', 'rng_after_matching_draws_exact', 'lookahead_exact')) and all(entry['exact'] for entry in histories)
        results.append(result)
        print(json.dumps(result), flush=True)
    current = {**source_identity(CUBIC_PROFILE), **{name: digest(source_file(name)) for name in
                ('check_tnst_view_schedule.py', 'compare_tnst_examples.py')}}
    if current != source_files or any(digest(Path(path)) != value for path, value in inputs.items()):
        raise ValueError('Source or admitted history changed during schedule comparison')
    return {'complete': True, 'passed': all(entry['passed'] for entry in results), 'results': results,
            'unobserved_trials': unobserved, 'source_sha256': source_files, 'input_sha256': inputs,
            'seconds': time.perf_counter() - started, 'numpy': str(np.__version__), 'optimizer_executed': False,
            'scope': 'Exact pure-NumPy source/port sampling schedules and available recorded histories, not original TensorFlow execution, matrix/raster gradients or completed optimization of unobserved trials'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'suite', 'output'):
        parser.add_argument('--' + name, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if not arguments.output.is_relative_to(ROOT / 'outputs'):
        parser.error('Use fresh ignored output')
    if not arguments.worker:
        from neural_flow_style.diagnostics.examples import admit_owner
        from neural_flow_style.runtime.linux import GIB, run_job

        arguments.output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        arguments.output / 'run.log', timeout=900, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=2)
        (arguments.output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    try:
        report = check(arguments)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (arguments.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
