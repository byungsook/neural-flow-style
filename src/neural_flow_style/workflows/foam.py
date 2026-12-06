"""Fixed-liquid surface foam: prepare, certify, stylize and render."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

from neural_flow_style.paths import ROOT, worker_environment


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'resample', 'relight', 'check', 'stylize', 'render'):
        command = commands.add_parser(name)
        command.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--budget-seconds', type=float, default=7200)
        command.add_argument('--mitsuba-python', type=Path, default=ROOT / 'work/runtimes/mitsuba/bin/python')
        command.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
        command.add_argument('--spp', type=int, default=256 if name in ('prepare', 'relight') else 64 if name == 'stylize' else 2048)
        command.add_argument('--film-side', type=int, default=128 if name in ('prepare', 'stylize') else 512)
        if name in ('prepare', 'stylize', 'render'):
            command.add_argument('--frame-start', type=int, default=0)
            command.add_argument('--frame-stop', type=int)
            command.add_argument('--frame-stride', type=int, default=1)
        if name in ('check', 'stylize'):
            command.add_argument('--model', type=Path, required=True)
            command.add_argument('--renderer', choices=('torch', 'mitsuba'), default='torch')
    prepare = commands.choices['prepare']
    prepare.add_argument('--cache', type=Path, required=True)
    prepare.add_argument('--isovalue', type=float, default=.350123)
    commands.choices['resample'].add_argument('--prepared', type=Path, required=True)
    commands.choices['relight'].add_argument('--prepared', type=Path, required=True)
    commands.choices['relight'].add_argument('--look', choices=('neutral', 'wave'), default='wave')
    commands.choices['check'].add_argument('--prepared', type=Path,
        help='Bind Mitsuba checks to this calibrated lighting/camera/material configuration')
    stylize = commands.choices['stylize']
    stylize.add_argument('--prepared', type=Path, required=True)
    stylize.add_argument('--checks', type=Path, required=True)
    stylize.add_argument('--style', choices=('wave',), default='wave')
    stylize.add_argument('--target', choices=('foam-mask', 'appearance'), default='foam-mask',
        help='Match extracted whitecap structure, or the original RGB artwork')
    stylize.add_argument('--steps', type=int, default=60)
    stylize.add_argument('--lr', type=float, default=.1)
    stylize.add_argument('--refine-steps', type=int, default=0)
    stylize.add_argument('--evaluation-spp', type=int, default=512)
    stylize.add_argument('--coverage-budget', type=float, default=.25)
    stylize.add_argument('--tv-weight', type=float, default=.01)
    stylize.add_argument('--contrast-weight', type=float, default=.1)
    render = commands.choices['render']
    render.add_argument('--run', type=Path, required=True)
    return result


def main():
    command = parser()
    args = command.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs') or output == ROOT / 'outputs':
        command.error('Use a fresh ignored output directory')
    if not math.isfinite(args.budget_seconds) or args.budget_seconds <= 0 or not 1 <= args.spp <= 65536:
        command.error('Positive runtime and samples 1..65536 required')
    if not 32 <= args.film_side <= 2048:
        command.error('Film side 32..2048 required')
    if args.command in ('prepare', 'stylize', 'render') and (
            args.frame_start < 0 or args.frame_stride < 1 or args.frame_stop is not None and args.frame_stop <= args.frame_start):
        command.error('Valid nonempty frame selection required')
    if args.command == 'prepare' and (not math.isfinite(args.isovalue) or args.isovalue <= 0):
        command.error('Positive finite isovalue required')
    if args.command == 'stylize':
        if (not 1 <= args.steps <= 10000 or not math.isfinite(args.lr) or args.lr <= 0
                or not 0 <= args.refine_steps <= 10000 or not 0 < args.coverage_budget <= 1
                or not math.isfinite(args.tv_weight) or args.tv_weight < 0
                or not math.isfinite(args.contrast_weight) or args.contrast_weight < 0
                or not 64 <= args.evaluation_spp <= 65536):
            command.error('Invalid coverage optimization controls')
        if args.renderer == 'mitsuba' and args.refine_steps:
            command.error('Refinement follows the Torch stage')
        from neural_flow_style.validation.foam import admit_checks
        args.checks_digest = admit_checks(args.checks, args.model, args.device,
            'mitsuba' if args.refine_steps else args.renderer, args.prepared)
    if not args.worker:
        from neural_flow_style.diagnostics.examples import admit_owner
        from neural_flow_style.runtime.linux import GIB, run_job
        output.mkdir(parents=True, exist_ok=False)
        environment = worker_environment()
        optional = args.command in ('prepare', 'resample', 'relight', 'render') or args.command in ('check', 'stylize') and (
            args.renderer == 'mitsuba' or getattr(args, 'refine_steps', 0))
        python = args.mitsuba_python.absolute() if optional else Path(sys.executable)
        if not python.is_file():
            command.error('Prepare the optional Mitsuba runtime')
        worker = ['/usr/bin/env', 'PYTHONPATH=' + environment['PYTHONPATH'], 'NFS_WORKSPACE=' + str(ROOT),
            str(python), '-m', 'neural_flow_style.workflows.foam', *sys.argv[1:], '--worker']
        owner = run_job(worker, output / 'run.log', timeout=args.budget_seconds,
            cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    import torch
    torch.set_num_threads(8)
    try:
        if args.command == 'prepare':
            from neural_flow_style.presentation.foam import prepare
            report = prepare(args, output)
        elif args.command == 'resample':
            from neural_flow_style.presentation.foam_sampling import resample
            report = resample(args, output)
        elif args.command == 'relight':
            from neural_flow_style.presentation.foam_looks import relight
            report = relight(args, output)
        elif args.command == 'check':
            from neural_flow_style.validation.foam import run_checks
            report = run_checks(args)
        elif args.command == 'stylize':
            from neural_flow_style.optimization.foam import execute
            report = execute(args, output)
        else:
            from neural_flow_style.presentation.foam import render
            report = render(args, output)
    except Exception as error:
        import traceback
        (output / 'traceback.txt').write_text(traceback.format_exc())
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
