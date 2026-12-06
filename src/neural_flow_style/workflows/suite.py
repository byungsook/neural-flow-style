"""Plan or execute original-catalog TNST trials, independent repeats and controls."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file, BUNDLED_REFERENCE

import argparse
import json
import math
from pathlib import Path
import signal
import sys

from neural_flow_style.diagnostics.examples import admit, admit_owner, compare, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.recipes.catalog import ROOT, load_catalog, resolve_example
from neural_flow_style.transport.profiles import CORRECTED_PROFILE, PROFILES


def selected_examples(group: str, names: list[str] | None = None) -> list[str]:
    catalog = load_catalog()['examples']
    if names is not None:
        if not names or len(names) != len(set(names)):
            raise ValueError('Select at least one unique example')
        for name in names:
            resolve_example(name)
        return list(names)
    if group not in ('all', 'active', 'single-frame', 'semantic', 'style', 'sequence', 'parameters'):
        raise ValueError('Unknown catalog group')
    return [entry['name'] for entry in catalog if group == 'all'
            or (group == 'active' and entry['suite'] != 'parameters')
            or (group == 'single-frame' and entry['suite'] != 'sequence') or entry['suite'] == group]


def suite_plan(names: list[str]) -> list[dict]:
    plan = []
    for name in names:
        sequence = resolve_example(name)['parameters']['num_frames'] > 1
        plan.append({'name': name, 'arms': ['run', 'repeat', 'control'] if sequence else ['run', 'repeat'],
                     'comparison': 'sequence-control' if sequence else 'independent-repeat'})
    return plan


def fingerprints(profile: str = CORRECTED_PROFILE) -> dict:
    names = ('run_tnst_suite.py', 'compare_tnst_examples.py', 'compare_tnst_temporal.py')
    return {**source_identity(profile), **{name: digest(source_file(name)) for name in names}}


def trial_command(arguments: argparse.Namespace, name: str, arm: str, output: Path) -> list[str]:
    sequence = resolve_example(name)['parameters']['num_frames'] > 1
    budget = arguments.sequence_budget if sequence else arguments.single_budget
    command = [sys.executable, '-m', module_name(source_file('run_tnst_example.py')), name, '--cache', str(arguments.cache),
               '--model', str(arguments.model), '--checks', str(arguments.checks), '--reference', str(arguments.reference),
               '--device', arguments.device, '--profile', arguments.profile,
               '--budget-seconds', str(budget), '--output', str(output), '--worker']
    if arm == 'control':
        if not sequence:
            raise ValueError('Only the sequence has a no-temporal control')
        command.append('--no-temporal')
    elif arm not in ('run', 'repeat'):
        raise ValueError('Unknown trial arm')
    return command


def coverage_summary(state: dict) -> list[dict]:
    coverage = []
    for item in state['plan']:
        trials = {trial['arm']: trial for trial in state['trials'] if trial['name'] == item['name']}
        completed = [arm for arm in item['arms'] if trials.get(arm, {}).get('status') == 'complete']
        missing = [arm for arm in item['arms'] if arm not in completed]
        comparison = next((entry for entry in state['comparisons'] if entry['name'] == item['name']), None)
        if comparison is not None:
            status = 'numerically_verified' if comparison['passed'] and not missing else 'failed'
        elif not trials:
            status = 'not_executed'
        elif missing:
            status = 'incomplete' if state.get('error') else 'running'
        else:
            status = 'incomplete' if state.get('error') else 'executed_comparison_pending'
        coverage.append({'name': item['name'], 'status': status, 'completed_arms': completed,
                         'missing_or_incomplete_arms': missing,
                         'comparison': comparison, 'visual_review': 'pending'})
    return coverage


def markdown_summary(state: dict) -> str:
    lines = ['# TNST suite execution evidence', '',
             f"Complete: {state['complete']}; numerical acceptance: {state['passed']}; visual review: pending.",
             '', 'Not paper-wide, original-runtime, LNST or production-renderer acceptance.', '',
             '| Example | Execution status | Completed arms | Missing or incomplete arms |',
             '| --- | --- | --- | --- |']
    for entry in state['coverage']:
        completed = ', '.join(entry['completed_arms']) or 'none'
        missing = ', '.join(entry['missing_or_incomplete_arms']) or 'none'
        lines.append(f"| {entry['name']} | {entry['status']} | {completed} | {missing} |")
    lines.extend(['', 'See suite.json for commands, individual receipts, hashes and comparison paths.',
                  'Numerically verified means completed objective/repeat/control checks, not visual approval.'])
    if state.get('error'):
        lines.extend(['', 'Execution error (preserved):', '', '```text', state['error'], '```'])
    return '\n'.join(lines) + '\n'


def save_state(output: Path, state: dict) -> None:
    state['coverage'] = coverage_summary(state)
    temporary = output / 'suite.json.tmp'
    temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + '\n')
    temporary.replace(output / 'suite.json')
    temporary = output / 'summary.md.tmp'
    temporary.write_text(markdown_summary(state))
    temporary.replace(output / 'summary.md')


def admit_comparison(result: dict, owner: dict | None = None) -> None:
    if result.get('complete') is not True or type(result.get('passed')) is not bool or result.get('error'):
        raise ValueError('Incomplete or failed comparison cannot be a completed numerical result')
    if owner is not None:
        admit_owner(owner, result['passed'])


def contact_sheet(output: Path, plan: list[dict]) -> None:
    import numpy as np
    from PIL import Image, ImageDraw

    columns = min(3, len(plan))
    sheet = Image.new('RGB', (400 * columns, 345 * math.ceil(len(plan) / columns)), '#202020')
    draw = ImageDraw.Draw(sheet)
    for index, item in enumerate(plan):
        left, top = 400 * (index % columns), 345 * (index // columns)
        directory = output / 'trials' / item['name'] / 'run'
        try:
            report = json.loads((directory / 'run/report.json').read_text())
            arrays = load_arrays(directory, report, report['evaluation'][0])
            image = np.concatenate((arrays['original_image'][0], arrays['stylized_image'][0]), axis=2).transpose(1, 2, 0)
            sheet.paste(Image.fromarray(np.uint8(np.clip(image * 255, 0, 255))), (left, top + 45))
            draw.text((left + 5, top + 22), 'frame 70 source | stylized; visual review pending', fill='white')
        except (KeyError, ValueError, OSError) as error:
            draw.text((left + 5, top + 55), 'No validated image: ' + type(error).__name__, fill='#ffbb88')
        draw.text((left + 5, top + 5), item['name'], fill='white')
    sheet.save(output / 'contact-sheet.png')


def execute(arguments: argparse.Namespace, plan: list[dict]) -> dict:
    from neural_flow_style.runtime.linux import GIB, run_job
    from neural_flow_style.data.cache import read_cache

    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    identity = fingerprints(arguments.profile)
    state = {'complete': False, 'passed': False, 'source_sha256': identity, 'plan': plan, 'trials': [], 'comparisons': [],
             'profile': arguments.profile,
             'visual_review': 'pending', 'scope': 'Catalog execution and numerical comparison; not paper/production parity'}
    save_state(output, state)
    try:
        frames = 20 if any(item['comparison'] == 'sequence-control' for item in plan) else 1
        manifest, arrays = read_cache(arguments.cache, 70, frames)
        del arrays
        if (manifest.get('simulation_provenance_verified') is not True or manifest['input_kind'] != 'simulation'
                or manifest['grid_xyz'] != [200, 300, 200]):
            raise ValueError('Suite acceptance requires verified native original-source simulation, not analytic preflight')
        state['cache_manifest_sha256'] = digest(arguments.cache / 'manifest.json')
        for item in plan:
            name = item['name']
            objective_improved = {}
            for arm in item['arms']:
                if fingerprints(arguments.profile) != identity:
                    raise ValueError('Suite/runner source changed during execution')
                directory = output / 'trials' / name / arm
                directory.mkdir(parents=True, exist_ok=False)
                command = trial_command(arguments, name, arm, directory)
                trial = {'name': name, 'arm': arm, 'directory': str(directory), 'command': command, 'status': 'running'}
                state['trials'].append(trial)
                save_state(output, state)
                budget = arguments.sequence_budget if item['comparison'] == 'sequence-control' else arguments.single_budget
                owner = run_job(command, directory / 'launch.log', timeout=budget + 300, cap=None, reserve=8 * GIB,
                                cwd=ROOT, cpu_cores=8)
                (directory / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
                report = json.loads((directory / 'run/report.json').read_text())
                admit(report, owner, require_improvement=False)
                if report['profile'] != arguments.profile:
                    raise ValueError('Trial execution profile does not match suite selection')
                for entry in report['evaluation']:
                    load_arrays(directory, report, entry)
                trial.update(status='complete', objective_improved=report['passed'], seconds=report['seconds'],
                             report_sha256=digest(directory / 'run/report.json'), owner_sha256=digest(directory / 'owner.json'))
                objective_improved[arm] = report['passed']
                save_state(output, state)
            directory = output / 'comparisons' / name
            directory.mkdir(parents=True, exist_ok=False)
            paths = {arm: output / 'trials' / name / arm for arm in item['arms']}
            owner = None
            if not all(objective_improved[arm] for arm in ('run', 'repeat')):
                result = {'complete': True, 'passed': False, 'reason': 'objective_acceptance_failed',
                          'comparison_performed': False, 'objective_improved': objective_improved}
            elif item['comparison'] == 'sequence-control':
                command = [sys.executable, '-m', module_name(source_file('compare_tnst_temporal.py')), '--run', str(paths['run']),
                           '--repeat', str(paths['repeat']), '--control', str(paths['control']), '--cache', str(arguments.cache),
                           '--output', str(directory), '--worker']
                owner = run_job(command, directory / 'launch.log', timeout=900, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
                (directory / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
                result = json.loads((directory / 'report.json').read_text())
            else:
                result = compare(paths['run'], paths['repeat'])
            admit_comparison(result, owner)
            if owner is None:
                (directory / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
            state['comparisons'].append({'name': name, 'passed': result['passed'], 'directory': str(directory),
                                         'report_sha256': digest(directory / 'report.json')})
            save_state(output, state)
        if fingerprints(arguments.profile) != identity:
            raise ValueError('Suite sources changed during execution')
        state.update(complete=True, passed=all(item['passed'] for item in state['comparisons']))
    except (Exception, KeyboardInterrupt) as error:
        state['error'] = repr(error)
    finally:
        save_state(output, state)
        contact_sheet(output, plan)
    return state


def interrupt(signum, frame) -> None:
    raise KeyboardInterrupt('Suite interrupted; active owned process is cleaned up before returning')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('all', 'active', 'single-frame', 'semantic', 'style', 'sequence', 'parameters'), default='all')
    parser.add_argument('--examples', nargs='+')
    for name in ('cache', 'model', 'checks', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=BUNDLED_REFERENCE)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--profile', choices=PROFILES, default=CORRECTED_PROFILE)
    parser.add_argument('--single-budget', type=float, default=1800)
    parser.add_argument('--sequence-budget', type=float, default=7200)
    parser.add_argument('--execute', action='store_true')
    arguments = parser.parse_args()
    if not arguments.output.resolve().is_relative_to(ROOT / 'outputs') or any(
            not math.isfinite(value) or value <= 0 for value in (arguments.single_budget, arguments.sequence_budget)):
        parser.error('Use a new ignored outputs directory and positive finite trial budgets')
    plan = suite_plan(selected_examples(arguments.group, arguments.examples))
    if not arguments.execute:
        print(json.dumps({'status': 'planned_not_executed', 'examples': plan,
                          'profile': arguments.profile,
                          'trial_count': sum(len(item['arms']) for item in plan)}, indent=2))
        return
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        state = execute(arguments, plan)
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(json.dumps({key: state[key] for key in ('complete', 'passed', 'error') if key in state}))
    if not state['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
