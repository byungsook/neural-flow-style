"""CLI workflow for Volumetric Neural Cellular Automata (VNCA, BMVC 2025 / arXiv:2502.09631).

Numerical imports remain strictly lazy so `--help` never imports Torch or Mitsuba.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from neural_flow_style.paths import RESOURCE_ROOT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)

    tr = sub.add_parser('train', help='Train a 3D Volumetric NCA on a single smoke frame')
    tr.add_argument('--cache', type=Path, required=True)
    tr.add_argument('--frame', type=int, default=45)
    tr.add_argument('--velocity-dir', type=Path)
    tr.add_argument('--model', type=Path, required=True, help='Directory containing SHA-256-verified VGG19 weights')
    tr.add_argument('--style', type=Path, required=True)
    tr.add_argument('--output', type=Path, required=True)
    tr.add_argument('--grid', type=int, nargs=3, default=[128, 192, 128], metavar=('D', 'H', 'W'))
    tr.add_argument('--image-hw', type=int, nargs=2, default=[256, 256], metavar=('H', 'W'))
    tr.add_argument('--depth-samples', type=int, default=128)
    tr.add_argument('--style-size', type=int, default=256)
    tr.add_argument('--max-points', type=int, default=1024)
    tr.add_argument('--channels', type=int, default=16)
    tr.add_argument('--hidden-dim', type=int, default=128)
    tr.add_argument('--density-residual-scale', type=float, default=0.6)
    tr.add_argument('--steps', type=int, default=800)
    tr.add_argument('--nca-steps', type=int, nargs=2, default=[12, 20], metavar=('MIN', 'MAX'))
    tr.add_argument('--lr', type=float, default=2e-3)
    tr.add_argument('--gamma', type=float, default=0.14)
    tr.add_argument('--gray-weight', type=float, default=0.5)
    tr.add_argument('--motion-weight', type=float, default=0.05)
    tr.add_argument('--steps-per-frame', type=int, default=8)
    tr.add_argument('--no-amp', dest='amp', action='store_false')
    tr.add_argument('--no-checkpoint-steps', dest='checkpoint_steps', action='store_false')
    tr.add_argument('--seed', type=int, default=257)
    tr.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')

    inf = sub.add_parser('infer', help='Stylize a smoke sequence in real time with a trained VNCA')
    inf.add_argument('--checkpoint', type=Path, required=True)
    inf.add_argument('--cache', type=Path, required=True)
    inf.add_argument('--velocity-dir', type=Path)
    inf.add_argument('--output', type=Path, required=True)
    inf.add_argument('--start', type=int, default=35)
    inf.add_argument('--frames', type=int, default=21)
    inf.add_argument('--grid', type=int, nargs=3, metavar=('D', 'H', 'W'))
    inf.add_argument('--warmup-steps', type=int, default=44)
    inf.add_argument('--steps-per-frame', type=int, default=8)
    inf.add_argument('--no-amp', dest='amp', action='store_false')
    inf.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')

    ren = sub.add_parser('render', help='Render a stylized VNCA density+RGB .npz volume in Mitsuba 3 volpath')
    ren.add_argument('--npz', type=Path, required=True)
    ren.add_argument('--scene', type=Path, default=RESOURCE_ROOT / 'configs/smoke-front-volume-v1.json')
    ren.add_argument('--output', type=Path, required=True)
    ren.add_argument('--python', type=Path, required=True, help='Mitsuba runtime python binary')
    ren.add_argument('--yaws', type=float, nargs='+', default=[0.0, 45.0, 90.0, 180.0])
    ren.add_argument('--elevation', type=float, default=0.0)
    ren.add_argument('--preset', default='production')
    ren.add_argument('--spp', type=int)
    ren.add_argument('--width', type=int)
    ren.add_argument('--height', type=int)
    ren.add_argument('--albedo-gain', type=float, default=0.94)
    ren.add_argument('--neutral-lights', action='store_true', default=None)
    ren.add_argument('--keep-lights', dest='neutral_lights', action='store_false')
    ren.add_argument('--orbit-lights', action='store_true')
    ren.add_argument('--no-backdrop', action='store_true')
    ren.add_argument('--exposure-ev', type=float)
    ren.add_argument('--variant', default='cuda_ad_rgb')
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.action == 'train':
        from neural_flow_style.optimization.vnca import train_vnca

        train_vnca(
            cache_dir=args.cache, frame=args.frame, vgg_dir=args.model, style_path=args.style,
            output_dir=args.output, velocity_dir=args.velocity_dir, grid_zyx=tuple(args.grid),
            image_hw=tuple(args.image_hw), depth_samples=args.depth_samples, style_size=args.style_size,
            max_points=args.max_points, channels=args.channels, hidden_dim=args.hidden_dim,
            density_residual_scale=args.density_residual_scale, steps=args.steps,
            nca_steps_range=(args.nca_steps[0], args.nca_steps[1]), lr=args.lr, gamma=args.gamma,
            gray_weight=args.gray_weight, motion_weight=args.motion_weight,
            steps_per_frame=args.steps_per_frame, checkpoint_steps=args.checkpoint_steps,
            amp=args.amp, seed=args.seed, device=args.device,
        )
    elif args.action == 'infer':
        from neural_flow_style.optimization.vnca import stylize_sequence_vnca

        frame_list = list(range(args.start, args.start + args.frames))
        stylize_sequence_vnca(
            checkpoint_path=args.checkpoint, cache_dir=args.cache, output_dir=args.output,
            frames=frame_list, velocity_dir=args.velocity_dir,
            grid_zyx=tuple(args.grid) if args.grid else None,
            warmup_steps=args.warmup_steps, steps_per_frame=args.steps_per_frame,
            amp=args.amp, device=args.device,
        )
    elif args.action == 'render':
        cmd = [
            str(args.python), '-m', 'neural_flow_style.rendering.vnca_mitsuba',
            '--npz', str(args.npz), '--scene', str(args.scene), '--output', str(args.output),
            '--elevation', str(args.elevation), '--preset', args.preset, '--variant', args.variant,
            '--albedo-gain', str(args.albedo_gain), '--yaws', *(str(y) for y in args.yaws),
        ]
        if args.spp is not None:
            cmd += ['--spp', str(args.spp)]
        if args.width is not None:
            cmd += ['--width', str(args.width)]
        if args.height is not None:
            cmd += ['--height', str(args.height)]
        if args.exposure_ev is not None:
            cmd += ['--exposure-ev', str(args.exposure_ev)]
        if args.neutral_lights is True:
            cmd.append('--neutral-lights')
        elif args.neutral_lights is False:
            cmd.append('--keep-lights')
        if args.orbit_lights:
            cmd.append('--orbit-lights')
        if args.no_backdrop:
            cmd.append('--no-backdrop')
        subprocess.run(cmd, check=True)


if __name__ == '__main__':
    sys.exit(main())
