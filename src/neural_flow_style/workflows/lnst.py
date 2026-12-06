"""LNST source audit, particle fixtures, derivative checks and stylization."""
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
    commands.add_parser('audit')
    commands.add_parser('recipes', help='Inspect historical presets and authored liquid experiments')
    convert = commands.add_parser('import', help='Convert historical Partio BGEO v5 inputs')
    convert.add_argument('--source', type=Path, required=True)
    convert.add_argument('--pattern', default='ParticleData_Fluid_{frame}.bgeo')
    convert.add_argument('--frame-start', type=int, default=1)
    convert.add_argument('--frames', type=int, required=True)
    convert.add_argument('--domain', nargs='+', type=float, required=True)
    convert.add_argument('--resolution', nargs='+', type=int, required=True)
    convert.add_argument('--radius', type=float, default=.025)
    convert.add_argument('--rest-density', type=float, default=1000.)
    convert.add_argument('--neighbors', type=int, default=1)
    convert.add_argument('--density-units', choices=('physical-rest-density', 'normalized-kernel-attribute'), default='physical-rest-density')
    convert.add_argument('--density-attribute', default='density')
    convert.add_argument('--id-attribute', default='id')
    convert.add_argument('--id-policy', choices=('require', 'row-append-only'), default='require')
    convert.add_argument('--output', type=Path, required=True)
    fixture = commands.add_parser('fixture', help='Generate diagnostic moving particles; not a fluid solver')
    fixture.add_argument('--dimension', type=int, choices=(2, 3), default=3)
    fixture.add_argument('--particles', type=int, default=1024)
    fixture.add_argument('--frames', type=int, default=3)
    fixture.add_argument('--seed', type=int, default=777)
    fixture.add_argument('--output', type=Path, required=True)
    simulate = commands.add_parser('simulate', help='Generate FLIP liquid or the historical SPH scene adaptations')
    simulate.add_argument('--scene', choices=('liquid', 'dambreak3d', 'chocolate', 'dambreak2d'), default='liquid',
                          help='Select the authored FLIP source profile or an SPH scene adaptation')
    simulate.add_argument('--build', type=Path)
    simulate.add_argument('--build-evidence', type=Path)
    simulate.add_argument('--source', type=Path)
    simulate.add_argument('--sph-python', type=Path, default=ROOT / 'work/runtimes/sph/bin/python')
    simulate.add_argument('--resolution', type=int)
    simulate.add_argument('--frames', type=int, default=20)
    simulate.add_argument('--output', type=Path, required=True)
    simulate.add_argument('--budget-seconds', type=float, default=1800)
    simulate.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    resim = commands.add_parser('resimulate', help='Advect, redistribute and sample particles from certified Eulerian smoke')
    resim.add_argument('--generation', type=Path, required=True)
    resim.add_argument('--generation-kind', choices=('smoke-gun', 'billowy'), default='smoke-gun')
    resim.add_argument('--frame-start', type=int, default=0)
    resim.add_argument('--frames', type=int, default=120)
    resim.add_argument('--save-start', type=int, help='First retained source frame; all requested frames are still resimulated')
    resim.add_argument('--save-stop', type=int, help='Exclusive last retained source frame')
    resim.add_argument('--artifact-mib', type=int, help='Output allowance in MiB; keep at least 2 GiB disk free')
    resim.add_argument('--chunk-frames', type=int, help='Seal this many billowy frames at a time and resume the same output')
    resim.add_argument('--steps', type=int, default=20)
    resim.add_argument('--lr', type=float, default=.0005)
    resim.add_argument('--kernels', type=int, default=2)
    resim.add_argument('--kernel-scale', type=float, default=2.)
    resim.add_argument('--threshold', type=float, default=.01)
    resim.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    resim.add_argument('--output', type=Path, required=True)
    resim.add_argument('--budget-seconds', type=float, default=7200)
    resim.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    check = commands.add_parser('check')
    stylize = commands.add_parser('stylize')
    render = commands.add_parser('render', help='Path-trace source/stylized 3D liquid surfaces and read back masters')
    render.add_argument('--run', type=Path, required=True)
    render.add_argument('--material', choices=('glossy', 'water'), default='glossy')
    render.add_argument('--spp', type=int, default=2048)
    render.add_argument('--film-side', type=int, default=512)
    render.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    render.add_argument('--output', type=Path, required=True)
    render.add_argument('--budget-seconds', type=float, default=3600)
    render.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    for command in (check, stylize, render):
        command.add_argument('--mitsuba-python', type=Path, default=ROOT / 'work/runtimes/mitsuba/bin/python')
    for command in (check, stylize):
        command.add_argument('--model', type=Path, required=True)
        command.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--budget-seconds', type=float, default=1800)
        command.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
        command.add_argument('--renderer', choices=('torch', 'mitsuba'), default='torch')
        command.add_argument('--network', choices=('inception', 'vgg19'), default='inception')
    stylize.add_argument('--cache', type=Path, required=True)
    stylize.add_argument('--checks', type=Path, required=True)
    stylize.add_argument('--mode', choices=('density', 'position', 'color'), default='density')
    from neural_flow_style.recipes.lnst import RECIPES
    stylize.add_argument('--example', choices=tuple(RECIPES))
    styles = stylize.add_mutually_exclusive_group()
    styles.add_argument('--style', choices=('fire', 'volcano', 'seated-nude', 'starry', 'blue_strokes', 'pattern1', 'wave'))
    styles.add_argument('--style-file', type=Path)
    stylize.add_argument('--content-file', type=Path)
    stylize.add_argument('--content-layer', default='mixed3b_3x3_bottleneck_pre_relu')
    stylize.add_argument('--content-channel', type=int, default=44)
    stylize.add_argument('--content-weight', type=float)
    stylize.add_argument('--style-weight', type=float)
    stylize.add_argument('--style-layers')
    stylize.add_argument('--layer-weights')
    stylize.add_argument('--histogram-weight', type=float, default=0.)
    stylize.add_argument('--tv-weight', type=float, default=0.)
    stylize.add_argument('--pressure-weight', type=float, default=0.)
    stylize.add_argument('--density-weight', type=float, default=0.)
    stylize.add_argument('--style-mask', action=argparse.BooleanOptionalAction, default=None)
    stylize.add_argument('--mask-reference', action='store_true')
    stylize.add_argument('--style-tiling', type=int, default=1)
    stylize.add_argument('--temporal-policy', choices=('shared', 'per-frame'), default='shared')
    stylize.add_argument('--window-sigma', type=float, default=0.)
    stylize.add_argument('--interpolation', type=int, default=1)
    stylize.add_argument('--density-mask-updates', action=argparse.BooleanOptionalAction, default=False)
    stylize.add_argument('--octaves', type=int, default=1)
    stylize.add_argument('--octave-scale', type=float, default=1.8)
    stylize.add_argument('--grid-scale', type=float, default=1.)
    stylize.add_argument('--feature-side', type=int)
    stylize.add_argument('--liquid-preview', choices=('surface-color', 'silhouette'), default='surface-color')
    stylize.add_argument('--boundary-margin', type=float, default=.04)
    stylize.add_argument('--noise-init', action='store_true')
    stylize.add_argument('--seed', type=int, default=777)
    stylize.add_argument('--resume', type=Path)
    stylize.add_argument('--checkpoint-every', type=int, default=5)
    stylize.add_argument('--compress-checkpoints', action='store_true')
    stylize.add_argument('--stop-after', type=int, help='Save a resumable partial run after this many total updates')
    stylize.add_argument('--steps', type=int, default=20)
    stylize.add_argument('--lr', type=float, default=.01)
    stylize.add_argument('--appearance', choices=('smoke', 'liquid'), default='smoke')
    stylize.add_argument('--transmit', type=float, default=.01)
    stylize.add_argument('--refine-steps', type=int, default=0, help='Mitsuba steps after the default Torch stage')
    stylize.add_argument('--position-limit', type=float, default=.05)
    stylize.add_argument('--isovalue', type=float, default=.35)
    stylize.add_argument('--spp', type=int, default=64)
    stylize.add_argument('--evaluation-spp', type=int, default=256)
    stylize.add_argument('--film-side', type=int, default=96)
    stylize.add_argument('--frame-start', type=int, default=0)
    stylize.add_argument('--frame-stop', type=int)
    stylize.add_argument('--frame-stride', type=int, default=1)
    return result


def main():
    command = parser()
    args = command.parse_args()
    if args.command == 'recipes':
        from neural_flow_style.recipes.lnst import RECIPES
        print(json.dumps(RECIPES, indent=2))
        return
    if args.command == 'audit':
        from neural_flow_style.validation.lnst import audit_source
        print(json.dumps(audit_source(), indent=2))
        return
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs') or output == ROOT / 'outputs':
        command.error('Use a fresh ignored output directory')
    if args.command == 'fixture':
        from neural_flow_style.scenes.particles import generate_fixture
        print(json.dumps(generate_fixture(output, args.dimension, args.particles, args.frames, args.seed), indent=2))
        return
    if args.command == 'import':
        if args.frame_start < 0 or args.frames < 1:
            command.error('Nonnegative start and positive frame count required')
        from neural_flow_style.particles.partio import import_cache
        output.mkdir(parents=True, exist_ok=False)
        print(json.dumps(import_cache(args, output), indent=2))
        return
    if not math.isfinite(args.budget_seconds) or args.budget_seconds <= 0:
        command.error('Positive finite runtime budget required')
    if args.command == 'stylize':
        from neural_flow_style.recipes.lnst import apply_recipe
        apply_recipe(args, {value.split('=')[0] for value in sys.argv[1:] if value.startswith('--')})
        if (not 1 <= args.steps <= 10000 or not math.isfinite(args.lr) or args.lr <= 0
                or not math.isfinite(args.transmit) or args.transmit < 0
                or not 0 <= args.refine_steps <= 10000 or args.frame_start < 0 or args.frame_stride < 1
                or args.frame_stop is not None and args.frame_stop <= args.frame_start
                or not math.isfinite(args.position_limit) or not 0 < args.position_limit < .5
                or not math.isfinite(args.isovalue) or args.isovalue <= 0):
            command.error('Positive steps/lr and nonnegative finite extinction required')
        weights = (args.content_weight, args.style_weight, args.histogram_weight, args.tv_weight,
                   args.pressure_weight, args.density_weight, args.window_sigma)
        if any(value is not None and (not math.isfinite(value) or value < 0) for value in weights):
            command.error('Nonnegative finite objective and temporal weights required')
        if (not 1 <= args.octaves <= 5 or not math.isfinite(args.octave_scale) or args.octave_scale < 1
                or not math.isfinite(args.grid_scale) or not 1 <= args.grid_scale <= 4
                or not 1 <= args.interpolation <= 20 or not 1 <= args.style_tiling <= 8
                or not 0 <= args.boundary_margin < .5 or args.checkpoint_every < 1
                or args.feature_side is not None and not 64 <= args.feature_side <= 2048
                or args.stop_after is not None and args.stop_after < 1):
            command.error('Invalid octave/grid/temporal/initialization/checkpoint controls')
        if args.temporal_policy == 'shared' and (args.window_sigma or args.interpolation > 1):
            command.error('Temporal smoothing/interpolation requires --temporal-policy per-frame')
        if args.pressure_weight and args.mode != 'position' or args.density_weight and args.mode != 'density':
            command.error('Pressure is for position controls; density preservation is for density controls')
        if (args.renderer == 'mitsuba' or args.refine_steps) and (args.appearance != 'liquid' or args.mode not in ('position', 'color')):
            command.error('Mitsuba currently supports 3D liquid position/color controls')
        if args.renderer == 'mitsuba' and args.refine_steps:
            command.error('Use --refine-steps with the default Torch stage')
        from neural_flow_style.validation.lnst import admit_checks
        certificate = admit_checks(args.checks, args.device, args.model,
                                   'mitsuba' if args.refine_steps else args.renderer, args.network)
        args.checks_digest = certificate
    if args.command == 'resimulate' and (args.frame_start < 0 or not 1 <= args.frames <= 120
            or args.frame_start + args.frames > 120
            or not args.frame_start <= (args.frame_start if args.save_start is None else args.save_start)
            < (args.frame_start + args.frames if args.save_stop is None else args.save_stop) <= args.frame_start + args.frames
            or args.artifact_mib is not None and args.artifact_mib < 1
            or not 0 <= args.steps <= 100 or not math.isfinite(args.lr) or args.lr <= 0
            or not 1 <= args.kernels <= 4 or not math.isfinite(args.kernel_scale) or args.kernel_scale < 1
            or not math.isfinite(args.threshold) or args.threshold < 0):
        command.error('Valid resimulation frame/redistribution/kernel controls required')
    if args.command == 'resimulate' and args.chunk_frames is not None:
        if args.generation_kind != 'billowy' or args.frame_start != 0 or not 1 <= args.chunk_frames <= args.frames or args.worker:
            command.error('Chunked resampling starts at billowy initialization with a positive chunk size')
        from neural_flow_style.simulation.resimulation_chunks import run
        return run(args, output)
    if args.command in ('stylize', 'render') and (not 1 <= args.spp <= 65536 or not 64 <= args.film_side <= 2048):
        command.error('Samples 1..65536 and film side 64..2048 required')
    if args.command == 'stylize' and not 64 <= args.evaluation_spp <= 65536:
        command.error('Evaluation samples 64..65536 required')
    if args.command == 'simulate':
        args.resolution = args.resolution or (64 if args.scene == 'dambreak3d' else 32 if args.scene == 'liquid' else 128)
        if not 16 <= args.resolution <= 128 or not 2 <= args.frames <= 200:
            command.error('Simulation resolution 16..128 and frames 2..200 required')
        if args.scene in ('liquid', 'dambreak3d') and any(getattr(args, name) is None for name in ('build', 'build_evidence', 'source')):
            command.error('FLIP requires --build, --build-evidence and --source')
    if not args.worker:
        from neural_flow_style.runtime.linux import GIB, run_job
        from neural_flow_style.diagnostics.examples import admit_owner

        output.mkdir(parents=True, exist_ok=False)
        environment = worker_environment()
        optional = args.command == 'render' or args.command in ('check', 'stylize') and (
            args.renderer == 'mitsuba' or getattr(args, 'refine_steps', 0))
        python = args.mitsuba_python.absolute() if optional else Path(sys.executable)
        if not python.is_file():
            command.error('Prepare nfs runtime prepare mitsuba --execute, or select --mitsuba-python /path/to/python')
        worker = ['/usr/bin/env', 'PYTHONPATH=' + environment['PYTHONPATH'], 'NFS_WORKSPACE=' + str(ROOT),
                  str(python), '-m', 'neural_flow_style.workflows.lnst', *sys.argv[1:], '--worker']
        owner = run_job(worker, output / 'run.log', timeout=args.budget_seconds, cap=None,
                        reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        try:
            admit_owner(owner, True)
        except ValueError:
            raise SystemExit(1)
        return
    if args.command != 'simulate':
        import torch
        torch.set_num_threads(8)
    try:
        if args.command == 'simulate':
            if args.scene in ('liquid', 'dambreak3d'):
                from neural_flow_style.simulation.liquid import execute
            else:
                from neural_flow_style.simulation.sph import execute
            report = execute(args, output)
        elif args.command == 'render':
            from neural_flow_style.presentation.liquid import execute
            report = execute(args, output)
        elif args.command == 'resimulate':
            from neural_flow_style.simulation.resimulation import execute
            report = execute(args, output)
        elif args.command == 'check':
            from neural_flow_style.validation.lnst import run_checks
            report = run_checks(args.device, args.model, args.renderer, args.network)
        else:
            from neural_flow_style.optimization.lnst import execute
            report = execute(args, output)
            report['identity']['checks_sha256'] = certificate
    except Exception as error:
        import traceback
        (output / 'traceback.txt').write_text(traceback.format_exc())
        report = {'complete': False, 'passed': False, 'error': repr(error),
                  'arguments': {key: str(value) if isinstance(value, Path) else value
                                for key, value in vars(args).items()}}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
