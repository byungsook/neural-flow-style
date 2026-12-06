"""Compare complete TNST repeats or checkpoint recovery using all result arrays."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from neural_flow_style.features.export import digest
from neural_flow_style.recipes.catalog import ROOT, resolve_example
from neural_flow_style.transport.profiles import CORRECTED_PROFILE, PROFILES


def admit_owner(owner: dict, passed: bool) -> None:
    if (owner.get('reaped') is not True or owner.get('active_after_cleanup') != 0
            or owner.get('cleanup_errors') or owner.get('stopped') or not owner.get('unit')
            or not owner.get('last_properties', {}).get('InvocationID')):
        raise ValueError('Clean, reaped independent-owner receipt required')
    if passed:
        if owner.get('exit_code') != 0 or owner.get('error'):
            raise ValueError('Successful trial requires a successful owner')
    else:
        properties = owner['last_properties']
        if (owner.get('exit_code') != 1 or owner.get('service_result') != 'exit-code'
                or properties.get('ExecMainCode') != '1' or properties.get('ExecMainStatus') != '1'
                or not str(owner.get('error', '')).startswith('Service failed: ')):
            raise ValueError('Only a fully completed negative-result exit is admissible')


def admit(report: dict, owner: dict, require_improvement: bool = True) -> None:
    if report.get('complete') is not True or report.get('probe_complete') or report.get('error'):
        raise ValueError('Incomplete, failed or probe trials cannot establish repeatability')
    if (report.get('profile') not in PROFILES
            or report['identity'].get('profile', CORRECTED_PROFILE) != report['profile']):
        raise ValueError('Unsupported or mismatched runner profile')
    example = resolve_example(report['example']['name'])
    parameters = example['parameters']
    recorded = dict(report['identity']['parameters'])
    if 'style_sha256' in recorded:
        style = report['identity'].get('style') or {}
        style_hash = recorded.pop('style_sha256')
        target = recorded.pop('style_target', None)
        if (not parameters['w_style'] or not target or not Path(target).is_absolute()
                or style.get('kind') != 'user-image' or style.get('sha256') != style_hash
                or not isinstance(style_hash, str) or len(style_hash) != 64
                or any(character not in '0123456789abcdef' for character in style_hash)):
            raise ValueError('User style override requires its recorded image identity')
        recorded['style_target'] = parameters['style_target']
    if recorded != parameters or report['grid_xyz'] != example['dataset']['resolution_xyz']:
        raise ValueError('Trial does not match native public recipe parameters')
    count = parameters['iter'] * parameters['octave_n']
    if len(report['history']) != count:
        raise ValueError('Missing optimization steps')
    for index, step in enumerate(report['history']):
        if (step['octave'], step['step']) != divmod(index, parameters['iter']):
            raise ValueError('Optimization history has reordered or missing steps')
    expected_frames = list(range(parameters['target_frame'], parameters['target_frame'] + parameters['num_frames']))
    if [entry['frame'] for entry in report['evaluation']] != expected_frames:
        raise ValueError('Required output frames are missing or reordered')
    if not all(math.isfinite(entry['initial_loss']) and math.isfinite(entry['final_loss']) for entry in report['evaluation']):
        raise ValueError('Invalid final objective acceptance')
    improved = all(entry['final_loss'] < entry['initial_loss'] for entry in report['evaluation'])
    if report.get('passed') is not improved or (require_improvement and not improved):
        raise ValueError('Trial fails its required objective acceptance')
    admit_owner(owner, improved)


def load_arrays(directory: Path, report: dict, entry: dict) -> dict:
    path = directory / 'run' / entry['path']
    if not path.resolve().is_relative_to((directory / 'run').resolve()) or digest(path) != entry['sha256']:
        raise ValueError('Result path or checksum mismatch')
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    depth, height, width = reversed(report['grid_xyz'])
    mixture = report['identity']['parameters']['w_field']
    field_channels = 1 if mixture == 1 else 3 if mixture == 0 else 4
    shapes = {'density': (1, 1, depth, height, width), 'potential': (1, field_channels, depth, height, width),
              'original_image': (1, 3, height, width), 'stylized_image': (1, 3, height, width)}
    if set(arrays) != set(shapes):
        raise ValueError('Unexpected result array keys')
    for name, shape in shapes.items():
        if arrays[name].shape != shape or arrays[name].dtype != np.float32 or not np.isfinite(arrays[name]).all():
            raise ValueError(f'Invalid full result array: {name}')
    if arrays['density'].min() < 0:
        raise ValueError('Negative saved density')
    return arrays


def interrupted_origin(first: Path, reports: list[dict], interrupted: Path) -> dict:
    stopped = json.loads((interrupted / 'run/report.json').read_text())
    owner = json.loads((interrupted / 'owner.json').read_text())
    if (stopped.get('complete') is not False or stopped.get('passed') is not False
            or stopped.get('budget_stopped') is not True or stopped.get('probe_complete') is not False
            or stopped.get('error') or stopped['identity'] != reports[0]['identity']):
        raise ValueError('A source-matched, non-probe, deliberate budget stop is required')
    if (owner.get('exit_code') != 1 or owner.get('reaped') is not True or owner.get('active_after_cleanup') != 0
            or owner.get('cleanup_errors') or owner.get('stopped') or owner.get('service_result') != 'exit-code'
            or owner.get('last_properties', {}).get('ExecMainCode') != '1'
            or owner.get('last_properties', {}).get('ExecMainStatus') != '1'
            or not str(owner.get('error', '')).startswith('Service failed: ')):
        raise ValueError('Budget-stop process did not terminate and clean up as expected')
    baseline_owner = json.loads((first / 'owner.json').read_text())
    if (owner['unit'] == baseline_owner['unit']
            or owner['last_properties']['InvocationID'] == baseline_owner['last_properties']['InvocationID']):
        raise ValueError('The interrupted trial must be distinct from the uninterrupted baseline')
    path = Path(reports[1]['resumed_from'])
    path = path if path.is_absolute() else ROOT / path
    receipt_path = path.with_suffix('.json').resolve()
    if receipt_path.parent != (interrupted / 'run').resolve() or not receipt_path.name.startswith('checkpoint-'):
        raise ValueError('Use an immutable generation from the stopped trial')
    receipt = json.loads(receipt_path.read_text())
    if receipt['identity'] != reports[0]['identity'] or digest(receipt_path.with_suffix('.pt')) != receipt['sha256']:
        raise ValueError('Stopped checkpoint identity or payload mismatch')
    parameters = reports[0]['identity']['parameters']
    octave, next_step = receipt['octave'], receipt['next_step']
    if (type(octave) is not int or type(next_step) is not int or not 0 <= octave < parameters['octave_n']
            or not 1 <= next_step <= parameters['iter']):
        raise ValueError('Invalid stopped checkpoint progress')
    inherited = octave * parameters['iter'] + next_step
    if inherited != len(stopped['history']) or not 0 < inherited < len(reports[0]['history']):
        raise ValueError('Stopped checkpoint does not cover the exact saved prefix with work remaining')
    expected_prefix = [{key: value for key, value in step.items() if key != 'seconds'}
                       for step in reports[0]['history'][:inherited]]
    stopped_prefix = [{key: value for key, value in step.items() if key != 'seconds'} for step in stopped['history']]
    if expected_prefix != stopped_prefix or reports[1]['history'][:inherited] != stopped['history']:
        raise ValueError('Stopped and recovered numerical histories differ from the uninterrupted prefix')
    return {'receipt': str(receipt_path), 'receipt_sha256': digest(receipt_path), 'payload_sha256': receipt['sha256'],
            'inherited_steps': inherited, 'replayed_steps': len(reports[0]['history']) - inherited,
            'interrupted_report_sha256': digest(interrupted / 'run/report.json'),
            'interrupted_owner_sha256': digest(interrupted / 'owner.json'),
            'interrupted_unit': owner['unit'], 'interrupted_invocation_id': owner['last_properties']['InvocationID'],
            'scope': 'deliberate step-boundary budget stop; not abrupt termination during checkpoint publication'}


def comparison_origin(first: Path, reports: list[dict], mode: str, interrupted: Path | None = None) -> dict:
    if reports[0].get('resumed_from'):
        raise ValueError('The baseline must be a fresh uninterrupted run')
    resumed_from = reports[1].get('resumed_from')
    if mode == 'interrupted-recovery':
        if interrupted is None or not resumed_from or interrupted.resolve() == first.resolve():
            raise ValueError('Interrupted recovery needs a distinct stopped trial and a resumed second run')
        return interrupted_origin(first, reports, interrupted)
    if interrupted is not None:
        raise ValueError('A stopped trial is only valid in interrupted-recovery mode')
    if mode == 'independent-repeat':
        if resumed_from:
            raise ValueError('A resumed run is recovery evidence, not an independent repeat')
        return {}
    if mode != 'checkpoint-recovery' or not resumed_from:
        raise ValueError('Checkpoint recovery requires a resumed second run')
    receipt_path = Path(resumed_from)
    if not receipt_path.is_absolute():
        receipt_path = ROOT / receipt_path
    receipt_path = receipt_path.with_suffix('.json').resolve()
    if receipt_path.parent != (first / 'run').resolve() or not receipt_path.name.startswith('checkpoint-'):
        raise ValueError('Recovery must use an immutable generation from the baseline run')
    receipt = json.loads(receipt_path.read_text())
    if receipt['identity'] != reports[0]['identity'] or digest(receipt_path.with_suffix('.pt')) != receipt['sha256']:
        raise ValueError('Recovery checkpoint identity or payload hash mismatch')
    parameters = reports[0]['identity']['parameters']
    octave, next_step = receipt['octave'], receipt['next_step']
    if (type(octave) is not int or type(next_step) is not int or not 0 <= octave < parameters['octave_n']
            or not 1 <= next_step <= parameters['iter']):
        raise ValueError('Invalid recovery checkpoint progress')
    inherited_steps = octave * parameters['iter'] + next_step
    if inherited_steps >= len(reports[0]['history']):
        raise ValueError('Recovery must execute remaining optimization steps')
    if reports[0]['history'][:inherited_steps] != reports[1]['history'][:inherited_steps]:
        raise ValueError('Recovered history does not match the baseline checkpoint prefix')
    return {'receipt': str(receipt_path), 'receipt_sha256': digest(receipt_path),
            'payload_sha256': receipt['sha256'], 'inherited_steps': inherited_steps,
            'replayed_steps': len(reports[0]['history']) - inherited_steps}


def compare(first: Path, second: Path, mode: str = 'independent-repeat', interrupted: Path | None = None) -> dict:
    if first.resolve() == second.resolve():
        raise ValueError('A run cannot be compared with itself')
    reports = [json.loads((directory / 'run/report.json').read_text()) for directory in (first, second)]
    owners = [json.loads((directory / 'owner.json').read_text()) for directory in (first, second)]
    for report, owner in zip(reports, owners):
        admit(report, owner)
    if owners[0]['unit'] == owners[1]['unit'] or owners[0]['last_properties']['InvocationID'] == owners[1]['last_properties']['InvocationID']:
        raise ValueError('Distinct process-owner invocations are required')
    if (reports[0]['profile'] != reports[1]['profile'] or reports[0]['identity'] != reports[1]['identity']
            or reports[0]['renderer'] != reports[1]['renderer']):
        raise ValueError('Recipe/source/model/cache/device/renderer mismatch')
    origin = comparison_origin(first, reports, mode, interrupted)
    if mode == 'interrupted-recovery' and (interrupted.resolve() == second.resolve()
            or origin['interrupted_unit'] == owners[1]['unit']
            or origin['interrupted_invocation_id'] == owners[1]['last_properties']['InvocationID']):
        raise ValueError('Stopped and resumed trials need distinct owned processes')
    if [step['views'] for step in reports[0]['history']] != [step['views'] for step in reports[1]['history']]:
        raise ValueError('Training views differ between repeats')
    differences = []
    for first_entry, second_entry in zip(reports[0]['evaluation'], reports[1]['evaluation']):
        first_arrays = load_arrays(first, reports[0], first_entry)
        second_arrays = load_arrays(second, reports[1], second_entry)
        for name, first_array in first_arrays.items():
            second_array = second_arrays[name]
            differences.append({'frame': first_entry['frame'], 'array': name,
                                'exact': bool(np.array_equal(first_array, second_array)),
                                'max_absolute': float(np.abs(first_array - second_array).max())})
    return {'complete': True, 'passed': all(entry['exact'] for entry in differences), 'differences': differences,
            'report_sha256': [digest(directory / 'run/report.json') for directory in (first, second)],
            'owner_sha256': [digest(directory / 'owner.json') for directory in (first, second)],
            'source_sha256': digest(Path(__file__)), 'example': reports[0]['example']['name'],
            'input_kind': reports[0]['input_kind'], 'mode': mode, 'checkpoint': origin,
            'profile': reports[0]['profile'],
            'scope': f'exact within-profile {mode} only; no source-simulation, cross-method, temporal-control or production qualification'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first', type=Path, required=True)
    parser.add_argument('--second', type=Path, required=True)
    parser.add_argument('--mode', choices=('independent-repeat', 'checkpoint-recovery', 'interrupted-recovery'), default='independent-repeat')
    parser.add_argument('--interrupted', type=Path, help='Stopped trial for interrupted-recovery mode; use its immutable generation to resume')
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=False)
    try:
        report = compare(arguments.first, arguments.second, arguments.mode, arguments.interrupted)
    except Exception as error:
        report = {'passed': False, 'error': repr(error)}
    (arguments.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
