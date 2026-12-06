"""SIGKILL a real native optimizer at publication, then verify exact seeded recovery."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from neural_flow_style.validation.transport import admit_checks
from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import execute, source_identity
from neural_flow_style.recipes.catalog import ROOT, audit_reference
from neural_flow_style.transport.profiles import CUBIC_PREPROCESSING_PROFILES, CUBIC_PROFILE, SOURCE_RENDERER_PROFILES, TorchProfile
import neural_flow_style.optimization.checkpoint as tnst_checkpoint

PHASES = ('before_swap', 'after_swap')


def write_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def numerical_history(history):
    return [{key: value for key, value in entry.items() if key != 'seconds'} for entry in history]


def fingerprints(profile=CUBIC_PROFILE):
    if profile not in CUBIC_PREPROCESSING_PROFILES:
        raise ValueError('An explicit source-cubic or source-renderer recovery profile is required')
    return {**source_identity(profile), **{name: digest(source_file(name)) for name in
            ('check_tnst_optimizer_recovery.py', 'compare_tnst_examples.py')}}


def requested_profile(arguments):
    profile = getattr(arguments, 'profile', CUBIC_PROFILE)
    if profile not in CUBIC_PREPROCESSING_PROFILES:
        raise ValueError('Unsupported recovery profile')
    return profile


def plan_profile(plan):
    profile = plan.get('profile', CUBIC_PROFILE)
    identity = plan.get('identity')
    if (profile not in CUBIC_PREPROCESSING_PROFILES
            or not isinstance(identity, dict) or identity.get('profile', CUBIC_PROFILE) != profile):
        raise ValueError('Recovery plan and checkpoint profile mismatch')
    return profile


def verify_renderer(report, profile):
    metadata = report.get('renderer')
    if profile in SOURCE_RENDERER_PROFILES and (not isinstance(metadata, dict) or any(
            metadata.get(key) != value for key, value in TorchProfile(profile).renderer_metadata.items())):
        raise ValueError('Recovery source-renderer metadata mismatch')


def choose_generations(directory, identity, total):
    steps = identity['parameters']['iter']
    candidates = []
    for path in directory.glob('checkpoint-*.json'):
        receipt = json.loads(path.read_text())
        progress = receipt['octave'] * steps + receipt['next_step']
        if (receipt['identity'] != identity or type(receipt['octave']) is not int
                or type(receipt['next_step']) is not int or receipt['octave'] < 0
                or not 0 < receipt['next_step'] <= steps or progress > total):
            raise ValueError('Checkpoint recipe or progress mismatch')
        if 0 < progress < total:
            candidates.append((progress, path))
    candidates.sort()
    if len(candidates) < 2 or len({progress for progress, _ in candidates}) != len(candidates):
        raise ValueError('Two distinct nonterminal checkpoint boundaries required')
    seed, trigger = candidates[-2:]
    return {'seed_progress': seed[0], 'seed_receipt': str(seed[1]),
            'trigger_progress': trigger[0], 'trigger_receipt': str(trigger[1]), 'total_progress': total}


def make_plan(arguments):
    profile = requested_profile(arguments)
    baseline = arguments.baseline
    report_path, owner_path = baseline / 'run/report.json', baseline / 'owner.json'
    report = json.loads(report_path.read_text())
    admit(report, json.loads(owner_path.read_text()))
    identity = report['identity']
    if (report['profile'] != profile or identity['sources'] != source_identity(profile)
            or report.get('resumed_from') or report.get('input_kind') != 'simulation'
            or report.get('simulation_provenance_verified') is not True or identity['no_temporal']
            or report['grid_xyz'] != [200, 300, 200]):
        raise ValueError('Fresh complete current-source native original-simulation baseline for the selected profile required')
    verify_renderer(report, profile)
    if (digest(arguments.cache / 'manifest.json') != identity['cache_manifest']
            or digest(arguments.model / 'model.json') != identity['model_manifest']
            or digest(arguments.checks) != identity['checks_sha256'] or not audit_reference(arguments.reference)['passed']):
        raise ValueError('Baseline cache/model/checks/reference mismatch')
    admit_checks(json.loads(arguments.checks.read_text()), profile, identity['model_manifest'], identity['device'])
    generations = choose_generations(baseline / 'run', identity, len(report['history']))
    inputs = [report_path, owner_path, arguments.cache / 'manifest.json', arguments.model / 'model.json', arguments.checks]
    for key in ('seed_receipt', 'trigger_receipt'):
        receipt_path = Path(generations[key])
        receipt = json.loads(receipt_path.read_text())
        if digest(receipt_path.with_suffix('.pt')) != receipt['sha256']:
            raise ValueError('Baseline generation checksum mismatch')
        inputs.extend([receipt_path, receipt_path.with_suffix('.pt')])
    return {'example': report['example']['name'], 'profile': profile, 'identity': identity, **generations,
            'input_sha256': {str(path): digest(path) for path in inputs}, 'source_sha256': fingerprints(profile),
            'budget_seconds': 7200 if identity['parameters']['num_frames'] > 1 else 1800,
            'phases': list(PHASES), 'seeded_from_completed_baseline': True,
            'scope': 'Actual native optimizer SIGKILL and exact seeded continuation; not a fresh-from-zero interruption, power-loss, historical or production qualification'}


def verify_inputs(plan):
    if fingerprints(plan_profile(plan)) != plan['source_sha256'] or any(digest(Path(path)) != expected for path, expected in plan['input_sha256'].items()):
        raise ValueError('Source or input evidence changed')


def seed_checkpoint(directory, plan):
    directory.mkdir(parents=True, exist_ok=False)
    receipt = Path(plan['seed_receipt'])
    for source in (receipt, receipt.with_suffix('.pt')):
        shutil.copyfile(source, directory / source.name)
    write_json(directory / 'checkpoint.json', {'format_version': 2, 'current': receipt.name, 'previous': None})


def assert_states_equal(actual, expected):
    if (actual['identity'] != expected['identity'] or numerical_history(actual['history']) != numerical_history(expected['history'])
            or len(actual['fields']) != len(expected['fields'])):
        raise ValueError('Checkpoint identity/history/frame mismatch')
    for key in ('octave', 'next_step', 'rng_name', 'rng_position', 'rng_gaussian', 'rng_cached'):
        if actual[key] != expected[key]:
            raise ValueError('Checkpoint progress/RNG mismatch: ' + key)
    for first, second in [(actual['rng_keys'], expected['rng_keys']), *zip(actual['fields'], expected['fields'])]:
        if first.shape != second.shape or first.dtype != second.dtype or not torch.equal(first, second):
            raise ValueError('Checkpoint field/RNG bytes differ')


def load_state(path, identity):
    return tnst_checkpoint.load_checkpoint(path, np.random.RandomState(1), identity)


def optimizer_child(arguments, plan, phase):
    profile = plan_profile(plan)
    if requested_profile(arguments) != profile:
        raise ValueError('Optimizer child requested a different recovery profile')
    directory = arguments.output / phase / 'crash/run'
    baseline = json.loads((arguments.baseline / 'run/report.json').read_text())
    calls = 0
    original_gradient = torch.autograd.grad
    original_save = tnst_checkpoint.save_checkpoint
    original_write = tnst_checkpoint._write_json
    expected_calls = sum(len(views) for entry in baseline['history'][plan['seed_progress']:plan['trigger_progress']]
                         for views in entry['views'])

    def gradient(*args, **kwargs):
        nonlocal calls
        result = original_gradient(*args, **kwargs)
        calls += 1
        return result

    def pause(receipt):
        ready = {'pid': os.getpid(), 'phase': phase, 'receipt': receipt, 'gradient_calls': calls,
                 'seed_progress': plan['seed_progress'], 'trigger_progress': plan['trigger_progress']}
        temporary = directory.parent / 'ready.tmp'
        write_json(temporary, ready)
        temporary.replace(directory.parent / 'ready.json')
        while True:
            signal.pause()

    def write(path, value):
        original_write(path, value)
        if phase == 'before_swap' and value.get('format_version') == 2:
            pause(value['current'])

    def save(directory, fields, rng, octave, next_step, history, identity):
        if (len(history) != plan['trigger_progress'] or calls != expected_calls or calls <= 0
                or identity != plan['identity']
                or numerical_history(history) != numerical_history(baseline['history'][:len(history)])
                or len(fields) != identity['parameters']['num_frames']
                or any(tuple(field.shape[-3:]) != (200, 300, 200) or not torch.isfinite(field).all() for field in fields)):
            raise ValueError('Optimizer did not reach the predeclared real native update boundary')
        target = original_save(directory, fields, rng, octave, next_step, history, identity)
        if phase == 'after_swap':
            pause(target.with_suffix('.json').name)
        raise ValueError('Expected optimizer pause was not reached')

    torch.autograd.grad = gradient
    tnst_checkpoint.save_checkpoint = save
    tnst_checkpoint._write_json = write
    options = SimpleNamespace(name=plan['example'], profile=profile, reference=arguments.reference,
                              cache=arguments.cache, model=arguments.model, checks=arguments.checks,
                              device=plan['identity']['device'], probe=False, no_temporal=False,
                              budget_seconds=plan['budget_seconds'], resume=directory / 'checkpoint.json')
    execute(options, directory)
    raise ValueError('Optimizer returned without being killed')


def kill_when_ready(process, ready_path, phase, timeout):
    started = time.monotonic()
    try:
        while not ready_path.exists():
            if process.poll() is not None:
                raise ValueError('Optimizer exited before publication pause')
            if time.monotonic() - started > timeout:
                raise TimeoutError('Optimizer publication pause timed out')
            time.sleep(.05)
        ready = json.loads(ready_path.read_text())
        if ready['pid'] != process.pid or ready['phase'] != phase or process.poll() is not None:
            raise ValueError('Ready receipt is not from this live optimizer child')
        process.kill()
        status = process.wait(timeout=30)
        if status != -signal.SIGKILL:
            raise ValueError('Optimizer was not terminated by SIGKILL')
        return ready, status
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=30)


def child_command(arguments, stage, phase):
    command = [sys.executable, '-m', module_name(Path(__file__).resolve()), '--profile', requested_profile(arguments)]
    for key in ('baseline', 'reference', 'cache', 'model', 'checks', 'output'):
        command.extend(['--' + key, str(getattr(arguments, key))])
    return command + ['--stage', stage, '--phase', phase]


def recovery_command(arguments, plan, published_receipt, directory):
    profile = plan_profile(plan)
    if requested_profile(arguments) != profile:
        raise ValueError('Recovery child requested a different profile')
    command = [sys.executable, '-m', module_name(source_file('run_tnst_example.py')), plan['example'], '--profile', profile,
               '--device', plan['identity']['device'], '--budget-seconds', str(plan['budget_seconds']),
               '--output', str(directory), '--resume', published_receipt, '--worker']
    for key in ('reference', 'cache', 'model', 'checks'):
        command.extend(['--' + key, str(getattr(arguments, key))])
    return command


def crash_worker(arguments, plan, phase):
    directory = arguments.output / phase / 'crash'
    seed_checkpoint(directory / 'run', plan)
    with (directory / 'optimizer.log').open('x') as stream:
        process = subprocess.Popen(child_command(arguments, 'optimizer', phase), stdout=stream, stderr=subprocess.STDOUT)
        ready, status = kill_when_ready(process, directory / 'ready.json', phase, plan['budget_seconds'])
    candidate_path = directory / 'run' / ready['receipt']
    if (candidate_path.parent != directory / 'run' or Path(ready['receipt']).name != ready['receipt']
            or not ready['receipt'].startswith('checkpoint-') or not ready['receipt'].endswith('.json')):
        raise ValueError('Invalid optimizer generation receipt')
    candidate = load_state(candidate_path, plan['identity'])
    expected = load_state(Path(plan['trigger_receipt']), plan['identity'])
    assert_states_equal(candidate, expected)
    seed = load_state(Path(plan['seed_receipt']), plan['identity'])
    if all(torch.equal(first, second) for first, second in zip(seed['fields'], candidate['fields'])):
        raise ValueError('No changed optimizer fields observed before crash')
    manifest = json.loads((directory / 'run/checkpoint.json').read_text())
    receipt = directory / 'run' / manifest['current']
    published = load_state(directory / 'run/checkpoint.json', plan['identity'])
    assert_states_equal(published, expected if phase == 'after_swap' else seed)
    if phase == 'after_swap' and manifest['previous'] != Path(plan['seed_receipt']).name:
        raise ValueError('Publication lost the seeded previous generation')
    if (directory / 'run/report.json').exists():
        raise ValueError('Killed optimizer unexpectedly has a final report')
    invocation = json.loads((directory / 'run/invocation.json').read_text())
    if invocation['identity'] != plan['identity']:
        raise ValueError('Killed optimizer invocation mismatch')
    verify_renderer(invocation, plan_profile(plan))
    progress = len(published['history'])
    verify_inputs(plan)
    return {'complete': True, 'passed': True, 'profile': plan_profile(plan), 'phase': phase, 'optimizer_pid': process.pid,
            'optimizer_exit': status, 'optimizer_reaped': True, 'ready': ready,
            'seeded_updates': plan['seed_progress'], 'actual_updates_before_kill': len(candidate['history']) - plan['seed_progress'],
            'published_progress': progress, 'remaining_updates': plan['total_progress'] - progress,
            'published_receipt': str(receipt), 'checkpoint_fields_rng_history_exact': True,
            'evidence_sha256': {str(path): digest(path) for path in
                                (candidate_path, candidate_path.with_suffix('.pt'), receipt, receipt.with_suffix('.pt'),
                                 directory / 'ready.json', directory / 'run/checkpoint.json', directory / 'run/invocation.json')},
            'scope': plan['scope']}


def compare_worker(arguments, plan, phase):
    directory = arguments.output / phase
    crash = json.loads((directory / 'crash/report.json').read_text())
    crash_owner = json.loads((directory / 'crash/owner.json').read_text())
    admit_owner(crash_owner, True)
    if (not crash['complete'] or not crash['passed'] or crash['optimizer_exit'] != -signal.SIGKILL
            or crash['optimizer_reaped'] is not True or crash['actual_updates_before_kill'] <= 0):
        raise ValueError('Actual live optimizer SIGKILL evidence required')
    if crash.get('profile', CUBIC_PROFILE) != plan_profile(plan):
        raise ValueError('Interrupted optimizer profile mismatch')
    if any(digest(Path(path)) != expected for path, expected in crash['evidence_sha256'].items()):
        raise ValueError('Interrupted optimizer evidence changed')
    locations = (arguments.baseline, directory / 'recovered')
    reports = [json.loads((path / 'run/report.json').read_text()) for path in locations]
    owners = [json.loads((path / 'owner.json').read_text()) for path in locations]
    for report, owner in zip(reports, owners):
        admit(report, owner)
        verify_renderer(report, plan_profile(plan))
    all_owners = owners + [crash_owner]
    if (len({owner['unit'] for owner in all_owners}) != 3
            or len({owner['last_properties']['InvocationID'] for owner in all_owners}) != 3):
        raise ValueError('Baseline, crash and recovery require distinct process-owner invocations')
    if (reports[0]['identity'] != plan['identity'] or reports[1]['identity'] != plan['identity']
            or reports[0]['renderer'] != reports[1]['renderer'] or reports[0].get('resumed_from')
            or reports[1]['resumed_from'] != crash['published_receipt']
            or numerical_history(reports[0]['history']) != numerical_history(reports[1]['history'])):
        raise ValueError('Recovery origin, recipe, renderer or full numerical history differs')
    differences = []
    for first_entry, second_entry in zip(reports[0]['evaluation'], reports[1]['evaluation']):
        original = load_arrays(locations[0], reports[0], first_entry)
        recovered = load_arrays(locations[1], reports[1], second_entry)
        for key, values in original.items():
            differences.append({'frame': first_entry['frame'], 'array': key,
                                'exact': bool(np.array_equal(values, recovered[key])),
                                'max_absolute': float(np.max(np.abs(values - recovered[key])))})
    verify_inputs(plan)
    return {'complete': True, 'passed': all(entry['exact'] for entry in differences), 'profile': plan_profile(plan), 'phase': phase,
            'differences': differences, 'replayed_updates': crash['remaining_updates'], 'crash': crash,
            'evidence_sha256': {str(path): digest(path) for path in
                                [directory / 'crash/report.json', directory / 'crash/owner.json',
                                 *[location / name for location in locations for name in ('run/report.json', 'owner.json')]]},
            'source_sha256': fingerprints(plan_profile(plan)), 'scope': plan['scope']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('baseline', 'reference', 'cache', 'model', 'checks', 'output'):
        parser.add_argument('--' + key, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument('--profile', choices=CUBIC_PREPROCESSING_PROFILES, default=CUBIC_PROFILE)
    parser.add_argument('--execute', action='store_true', help='Run both actual native crash/recovery phases; otherwise only save a plan')
    parser.add_argument('--stage', choices=('optimizer', 'crash', 'compare'), help=argparse.SUPPRESS)
    parser.add_argument('--phase', choices=PHASES, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if not arguments.output.is_relative_to(ROOT / 'outputs') or bool(arguments.stage) != bool(arguments.phase):
        parser.error('Use fresh ignored output and paired child stage/phase')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if arguments.stage:
        plan = json.loads((arguments.output / 'plan.json').read_text())
        if arguments.profile != plan_profile(plan):
            raise ValueError('Worker requested a different recovery profile')
        verify_inputs(plan)
        if arguments.stage == 'optimizer':
            optimizer_child(arguments, plan, arguments.phase)
            return
        destination = arguments.output / arguments.phase / ('crash/report.json' if arguments.stage == 'crash' else 'comparison.json')
        try:
            report = (crash_worker if arguments.stage == 'crash' else compare_worker)(arguments, plan, arguments.phase)
        except Exception as error:
            report = {'complete': False, 'passed': False, 'error': repr(error)}
        write_json(destination, report)
        if not report['passed']:
            raise SystemExit(1)
        return
    plan = make_plan(arguments)
    arguments.output.mkdir(parents=True, exist_ok=False)
    write_json(arguments.output / 'plan.json', plan)
    if not arguments.execute:
        print(json.dumps({'executed': False, 'plan': str(arguments.output / 'plan.json'), **{key: plan[key] for key in ('seed_progress', 'trigger_progress', 'total_progress')}}))
        return
    from neural_flow_style.runtime.linux import GIB, run_job

    report = {'complete': False, 'passed': False, 'profile': plan_profile(plan), 'phases': [],
              'source_sha256': fingerprints(plan_profile(plan)), 'scope': plan['scope']}
    try:
        for phase in PHASES:
            directory = arguments.output / phase
            (directory / 'crash').mkdir(parents=True)
            owner = run_job(child_command(arguments, 'crash', phase), directory / 'crash/run.log',
                            timeout=plan['budget_seconds'] + 300, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
            write_json(directory / 'crash/owner.json', owner)
            admit_owner(owner, True)
            crash = json.loads((directory / 'crash/report.json').read_text())
            (directory / 'recovered').mkdir()
            command = recovery_command(arguments, plan, crash['published_receipt'], directory / 'recovered')
            owner = run_job(command, directory / 'recovered/run.log', timeout=plan['budget_seconds'] + 300,
                            cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
            write_json(directory / 'recovered/owner.json', owner)
            admit_owner(owner, True)
            owner = run_job(child_command(arguments, 'compare', phase), directory / 'comparison.log', timeout=900,
                            cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=2)
            write_json(directory / 'comparison-owner.json', owner)
            admit_owner(owner, True)
            report['phases'].append(json.loads((directory / 'comparison.json').read_text()))
        verify_inputs(plan)
        report.update(complete=True, passed=True)
    except Exception as error:
        report['error'] = repr(error)
    write_json(arguments.output / 'report.json', report)
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
