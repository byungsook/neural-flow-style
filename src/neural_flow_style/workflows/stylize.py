"""One TNST command: Torch by default, optional Mitsuba optimization and rendering."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import BUNDLED_REFERENCE
from neural_flow_style.paths import source_file, RESOURCE_ROOT, worker_environment

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from neural_flow_style.recipes.catalog import ROOT, load_catalog, resolve_example, select_sequence_frames
from neural_flow_style.transport.profiles import GEOMETRY_PRECISION_PROFILE, PROFILES


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('name', choices=[entry['name'] for entry in load_catalog()['examples']])
    for name in ('cache', 'model', 'checks', 'output'):
        result.add_argument('--' + name, type=Path, required=True)
    result.add_argument('--reference', type=Path, default=BUNDLED_REFERENCE, help='Optional historical reference; normal v2 execution uses bundled code')
    result.add_argument('--style-image', type=Path, help='Optional user image for style recipes')
    result.add_argument('--frame-start', type=int, help='Sequence start, inclusive; native range 0–119')
    result.add_argument('--frame-stop', type=int, help='Sequence stop, exclusive; use 120 for the complete sequence')
    result.add_argument('--checkpoint-every', type=int, default=5)
    result.add_argument('--compress-checkpoints', action='store_true', help='Losslessly compress saved state for long sequences')
    result.add_argument('--fast-sequence', action='store_true', help='Optional CUDA acceleration with separately bound checks')
    result.add_argument('--optimizer', choices=('torch', 'mitsuba-full', 'mitsuba-finetune'), default='torch')
    result.add_argument('--render', choices=('none', 'mitsuba'), default='none',
                        help='Optional high-quality final rendering, independent of optimization.')
    result.add_argument('--profile', choices=PROFILES, default=GEOMETRY_PRECISION_PROFILE)
    result.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    result.add_argument('--budget-seconds', type=float, default=1800)
    result.add_argument('--initial-trial', type=Path,
                        help='Reuse a completed trial for fine-tuning or render it without re-optimizing.')
    result.add_argument('--resume', type=Path, help='Resume the Torch stage from its source-bound checkpoint.')
    result.add_argument('--mitsuba-resume', type=Path, help='Resume an optional optimization checkpoint.')
    result.add_argument('--scene', type=Path, default=RESOURCE_ROOT / 'configs/smoke-front-volume-v1.json',
                        help='Shared Mitsuba camera, lights, medium and display settings.')
    result.add_argument('--mitsuba-config', type=Path, default=RESOURCE_ROOT / 'configs/tnst-mitsuba-front-optimization-v1.json')
    result.add_argument('--mitsuba-python', type=Path,
                        default=Path(os.environ.get('TNST_MITSUBA_PYTHON',
                                                   str(ROOT / 'work/runtimes/mitsuba/bin/python'))))
    result.add_argument('--mitsuba-variant', choices=('cuda_ad_rgb', 'llvm_ad_rgb'), default='cuda_ad_rgb')
    result.add_argument('--preset', choices=('preview', 'production', 'highres'), default='production')
    result.add_argument('--render-timeout', type=float, default=2400)
    result.add_argument('--plan', action='store_true', help='Print commands without running or creating files.')
    return result


def build_plan(args):
    import math

    example = select_sequence_frames(resolve_example(args.name), args.frame_start, args.frame_stop)
    from neural_flow_style.validation.fast_sequence import validate_option

    validate_option(args.fast_sequence, args.profile, args.device, example['suite'] == 'sequence')
    if args.fast_sequence and (args.optimizer != 'torch' or args.initial_trial is not None):
        raise ValueError('--fast-sequence applies to a new Torch sequence')
    if args.checkpoint_every < 1:
        raise ValueError('Checkpoint interval must be positive')
    if args.style_image and not example['parameters']['w_style']:
        raise ValueError('--style-image requires a style recipe, such as fire')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs') or output == ROOT / 'outputs':
        raise ValueError('Choose a fresh directory inside outputs/.')
    if any(not math.isfinite(value) or value <= 0 for value in (args.budget_seconds, args.render_timeout)):
        raise ValueError('Time budgets must be finite and positive.')
    if args.initial_trial is not None and not (args.optimizer == 'mitsuba-finetune'
                                               or args.optimizer == 'torch' and args.render == 'mitsuba'):
        raise ValueError('--initial-trial requires fine-tuning or rendering an existing trial.')
    if args.resume is not None and (args.optimizer == 'mitsuba-full' or args.initial_trial is not None):
        raise ValueError('--resume applies to a new Torch stage.')
    if args.mitsuba_resume and (args.optimizer == 'torch'
                                or args.optimizer == 'mitsuba-finetune' and args.initial_trial is None):
        raise ValueError('--mitsuba-resume requires full optimization or fine-tuning with the original initial trial.')
    if args.optimizer != 'torch' and (example['suite'] == 'sequence' or example['parameters']['num_frames'] != 1):
        raise ValueError('Mitsuba optimization currently supports single frames; use Torch for sequence recipes.')
    if args.optimizer != 'torch' and args.device != ('cuda' if args.mitsuba_variant == 'cuda_ad_rgb' else 'cpu'):
        raise ValueError('The Torch device must match the selected Mitsuba variant.')
    stages = []
    trial = args.initial_trial.resolve() if args.initial_trial else output / 'torch'
    if args.initial_trial is None and args.optimizer in ('torch', 'mitsuba-finetune'):
        command = [sys.executable, '-m', module_name(source_file('run_tnst_example.py')), args.name]
        for name in ('cache', 'model', 'checks', 'reference'):
            command += ['--' + name, str(getattr(args, name).resolve())]
        command += ['--output', str(trial), '--profile', args.profile, '--device', args.device,
                    '--budget-seconds', str(args.budget_seconds), '--checkpoint-every', str(args.checkpoint_every)]
        for option in ('frame_start', 'frame_stop'):
            if getattr(args, option) is not None:
                command += ['--' + option.replace('_', '-'), str(getattr(args, option))]
        if args.fast_sequence:
            command += ['--fast-sequence']
        if args.compress_checkpoints:
            command += ['--compress-checkpoints']
        if args.style_image:
            command += ['--style-image', str(args.style_image.resolve())]
        if args.resume:
            command += ['--resume', str(args.resume.resolve())]
        stages.append({'name': 'torch', 'command': command, 'report': str(trial / 'run/report.json')})
    if args.optimizer != 'torch':
        destination = output / 'mitsuba'
        command = [str(args.mitsuba_python.absolute()), '-m', module_name(source_file('run_tnst_mitsuba.py')), args.name,
                   '--mode', 'full' if args.optimizer == 'mitsuba-full' else 'finetune']
        for name in ('cache', 'model', 'checks', 'reference'):
            command += ['--' + name, str(getattr(args, name).resolve())]
        command += ['--output', str(destination), '--profile', args.profile, '--device', args.device,
                    '--scene', str(args.scene.resolve()), '--config', str(args.mitsuba_config.resolve()),
                    '--variant', args.mitsuba_variant, '--budget-seconds', str(args.budget_seconds)]
        if args.style_image:
            command += ['--style-image', str(args.style_image.resolve())]
        if args.optimizer == 'mitsuba-finetune':
            command += ['--initial-trial', str(trial)]
        if args.mitsuba_resume:
            command += ['--resume', str(args.mitsuba_resume.resolve())]
        stages.append({'name': 'mitsuba', 'command': command, 'report': str(destination / 'run/report.json')})
        trial = destination
    if args.render == 'mitsuba':
        stages.append({'name': 'render', 'trial': str(trial), 'frames': list(range(
            example['parameters']['target_frame'],
            example['parameters']['target_frame'] + example['parameters']['num_frames']))})
    return {'optimizer': args.optimizer, 'render': args.render, 'profile': args.profile,
            'output': str(output), 'stages': stages}


def clean_trial(trial):
    trial = Path(trial)
    owner = json.loads((trial / 'owner.json').read_text())
    if (owner.get('exit_code') != 0 or not owner.get('reaped')
            or owner.get('cleanup_errors') or owner.get('error')):
        raise ValueError('The input trial must have a clean successful owner receipt.')
    report = json.loads((trial / 'run/report.json').read_text())
    if not report.get('complete') or not report.get('passed'):
        raise ValueError('The input trial must have a complete passing report.')
    return report


def validate_render_trial(report, name, scene):
    if report['example']['name'] != name:
        raise ValueError('Final rendering requires the selected recipe to match the reused trial.')
    recorded_scene = report['identity'].get('scene_sha256')
    if recorded_scene and hashlib.sha256(Path(scene).read_bytes()).hexdigest() != recorded_scene:
        raise ValueError('Use the same scene file as Mitsuba optimization for consistent final rendering.')


def manifest(trial, cache, frame, destination):
    """Bind the actual source/result pair; never infer an input from a filename alone."""
    trial = Path(trial).resolve()
    cache = Path(cache).resolve()
    report = clean_trial(trial)
    expected_cache = hashlib.sha256((cache / 'manifest.json').read_bytes()).hexdigest()
    if report['identity']['cache_manifest'] != expected_cache:
        raise ValueError('Final rendering requires the optimization trial\'s source cache.')
    entry, = [entry for entry in report['evaluation'] if entry['frame'] == frame]
    result = (trial / 'run' / entry['path']).resolve()
    if not result.is_relative_to(trial / 'run') or hashlib.sha256(result.read_bytes()).hexdigest() != entry['sha256']:
        raise ValueError('Saved result path/hash mismatch.')
    source = cache / f'frame-{frame:03d}.npz'
    from neural_flow_style.data.cache import read_cache

    read_cache(cache, frame, 1)  # Verify manifest, source hashes and simulation provenance.
    records = [{'label': label, 'path': str(path), 'key': 'density', 'layout': 'tnst',
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
               for label, path in (('source', source), ('stylized', result))]
    destination.write_text(json.dumps({'schema_version': 1, 'inputs': records, 'frame': frame,
                                      'scene_sha256': report['identity'].get('scene_sha256'),
                                      'trial_report_sha256': hashlib.sha256(
                                          (trial / 'run/report.json').read_bytes()).hexdigest()}, indent=2) + '\n')


def execute(args, plan):
    output = Path(plan['output'])
    if any(stage['name'] != 'torch' for stage in plan['stages']) and not args.mitsuba_python.is_file():
        raise ValueError('Prepare the optional Mitsuba environment; see docs/TNST.md, '
                         'or set --mitsuba-python /path/to/python.')
    output.mkdir(parents=True, exist_ok=False)
    receipt = {'complete': False, **plan, 'completed_stages': []}
    try:
        for stage in plan['stages']:
            if stage['name'] == 'render':
                validate_render_trial(clean_trial(stage['trial']), args.name, args.scene)
                for frame in stage['frames']:
                    bound = output / f'render-input-{frame:03d}.json'
                    manifest(stage['trial'], args.cache, frame, bound)
                    destination = output / f'render-{frame:03d}'
                    command = [str(args.mitsuba_python.absolute()), '-m', module_name(source_file('render_tnst_teaser.py')),
                               'render', '--manifest', str(bound), '--config', str(args.scene.resolve()),
                               '--preset', args.preset, '--variant', args.mitsuba_variant,
                               '--output', str(destination), '--timeout', str(args.render_timeout), '--cpu-cores', '8']
                    subprocess.run(command, cwd=ROOT, env=worker_environment(), check=True)
                    owner = json.loads((destination / 'owner.json').read_text())
                    report = json.loads((destination / 'report.json').read_text())
                    if not report.get('passed') or owner.get('exit_code') != 0 or not owner.get('reaped') or owner.get('cleanup_errors'):
                        raise ValueError('Final rendering did not complete cleanly.')
            else:
                subprocess.run(stage['command'], cwd=ROOT, env=worker_environment(), check=True)
                clean_trial(Path(stage['report']).parents[1])
            receipt['completed_stages'].append(stage['name'])
        receipt['complete'] = True
        return receipt
    except Exception as error:
        receipt['error'] = repr(error)
        raise
    finally:
        (output / 'pipeline.json').write_text(json.dumps(receipt, indent=2) + '\n')


def main():
    command = parser()
    args = command.parse_args()
    try:
        plan = build_plan(args)
        if args.plan:
            print(json.dumps(plan, indent=2))
        else:
            print(json.dumps(execute(args, plan), indent=2))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        command.exit(1, str(error) + '\n')


if __name__ == '__main__':
    main()
