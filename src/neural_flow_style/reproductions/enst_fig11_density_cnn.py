"""Train a multi-camera Figure 11 density ENSTNetwork (Starry, Blue, etc.) from neutral weights.

Reproduces Figure 11 style motifs (curved Starry brushstrokes, overlapping Blue dabs)
using the unmodified stock density ENSTNetwork with OneCycleLR(max_lr=4e-4) over 6,000
updates across varied occupied training crops and three simultaneous yaw cameras.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F

from neural_flow_style.data.enst import DensityFrames, augmentation, sample_patch, split_frames
from neural_flow_style.features.enst import DEFAULT_LAYERS, ENSTStyleLoss, ENSTVGG19
from neural_flow_style.optimization import enst_training as training
from neural_flow_style.optimization.enst_network import ENSTNetwork
from neural_flow_style.rendering.enst import ENSTRenderer, patch_camera
from neural_flow_style.rendering.enst_preview import opacity
from neural_flow_style.rendering.scene import encode_srgb
from neural_flow_style.rendering.volume_orbit import orbit_camera
from neural_flow_style.runtime.execution import configure_torch, digest, launch_worker
from neural_flow_style.runtime.linux import GIB

DEFAULT_ANGLES = (-20.0, 0.0, 20.0)
DEFAULT_EVAL_ANGLES = (-20.0, -10.0, 0.0, 10.0, 20.0)
DEFAULT_OCTAVES = (64, 128)
DEFAULT_MILESTONES = (1024, 2048, 4096, 6000)


class CachedFrames:
    """Keep admitted training frames and their occupied-cell anchors in memory."""

    def __init__(self, cache: DensityFrames):
        self.cache = cache
        self.shape_zyx = cache.shape_zyx
        self.frames: dict[int, tuple[torch.Tensor, np.ndarray]] = {}
        self.anchors = None

    def load(self, frame: int) -> torch.Tensor:
        if frame not in self.frames:
            density = self.cache.load(frame)
            self.frames[frame] = (density, self.cache.anchors)
        density, self.anchors = self.frames[frame]
        return density


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    for candidate in (
        Path('/usr/share/fonts/truetype/dejavu') / name,
        Path('/usr/share/fonts/dejavu') / name,
    ):
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def _write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def _render_volume(volume: torch.Tensor, scene: dict, yaw: float, hw: tuple[int, int]) -> Image.Image:
    cam = orbit_camera(scene['camera'], yaw, 0.0)
    linear, _ = opacity(volume.detach().cpu(), scene['extent_xyz'], cam, hw, scene['medium']['extinction_scale'])
    return Image.fromarray(encode_srgb(linear, scene['exposure_ev'])).convert('RGB')


@torch.inference_mode()
def evaluate_milestone(
    step: int,
    model: ENSTNetwork,
    puff_vol_gpu: torch.Tensor,
    puff_scene: dict,
    output: Path,
    label: str,
    eval_angles: tuple[float, ...] = DEFAULT_EVAL_ANGLES,
) -> dict:
    """Render a five-angle physical absorption check on an unseen smoke volume."""
    model.eval()
    puff_pred = model.stylize(puff_vol_gpu).cpu()
    puff_cpu = puff_vol_gpu.cpu()

    hw_puff = (384, 256)
    gap, top, left = 6, 38, 100
    w_p, h_p = 256, 384
    board = Image.new('RGB', (left + len(eval_angles) * (w_p + gap), top + 2 * (h_p + gap)), '#192127')
    pen = ImageDraw.Draw(board)
    hdr = _load_font(15, bold=True)
    lbl = _load_font(13)
    for i, yaw in enumerate(eval_angles):
        x = left + i * (w_p + gap)
        pen.text((x + w_p / 2, top / 2), f'{yaw:+.0f}°', anchor='mm', fill='white', font=hdr)
        for r, (name, vol) in enumerate([('Untreated\nPuff006', puff_cpu), (f'{label}\nstep {step}', puff_pred)]):
            y = top + r * (h_p + gap)
            if i == 0:
                pen.multiline_text((8, y + h_p / 2 - 14), name, fill='white', font=lbl, spacing=2)
            board.paste(_render_volume(vol, puff_scene, yaw, hw_puff), (x, y))
    board_path = output / f'puff006-5angles-step-{step:04d}.png'
    board.save(board_path)
    return {
        'step': step,
        'puff006_mass_fraction': float(puff_pred.double().sum() / puff_cpu.double().sum()),
        'puff_board_sha256': digest(board_path),
    }


def build_identity(
    *,
    base: dict,
    network_config: dict,
    cache_identity: dict,
    train_frames: tuple[int, ...],
    heldout_frames: tuple[int, ...],
    args: argparse.Namespace,
    views: dict[str, dict],
) -> dict:
    """Construct the checkpoint identity record binding recipe, data, and cameras."""
    return {
        'base': base,
        'network': network_config,
        'cache': cache_identity,
        'train_frames': list(train_frames),
        'heldout_frames': list(heldout_frames),
        'configuration': {
            'steps': args.steps,
            'max_lr': args.max_lr,
            'div_factor': args.div_factor,
            'final_div_factor': args.final_div_factor,
            'pct_start': args.pct_start,
            'style_size': args.style_size,
            'style_grayscale': True,
            'density_normalization': float(args.normalization),
            'seed': args.seed,
            'y_rotation_degrees': args.y_rotation,
            'angles': list(args.angles),
            'octaves': list(DEFAULT_OCTAVES),
            'layers': list(DEFAULT_LAYERS),
        },
        'recipe_sha256': digest(Path(__file__)),
        'views': views,
    }


def train(args: argparse.Namespace) -> dict:
    """Train or resume the stock density ENSTNetwork through args.steps updates."""
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    configure_torch(args.seed)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = args.device
    angles = tuple(float(a) for a in args.angles)
    milestones = tuple(sorted(set(args.milestones) | {args.steps}))

    cache = DensityFrames(args.cache, normalization=args.normalization)
    train_frames, heldout_frames = split_frames(cache.frames)

    net_args = dict(
        mode=args.mode,
        widths=(32, 64),
        minimum=args.minimum_scale,
        maximum=args.maximum_scale,
        maximum_cells=args.maximum_cells,
        density_head='atan',
        displacement_head=args.displacement_head,
    )
    model = ENSTNetwork(**net_args).to(device)

    style = training.read_style(args.style, args.style_size, 'cpu', True)
    base = training.base_identity(args.model, args.style, device)
    cameras = {
        (size, yaw): ENSTRenderer(
            (size,) * 3,
            (1.0,) * 3,
            orbit_camera(patch_camera(), yaw),
            resolution_hw=(size * 9 // 8,) * 2,
            absorption=0.1,
            device=device,
        )
        for size in DEFAULT_OCTAVES
        for yaw in angles
    }
    views = {f'{size}-{yaw}': cam.specification for (size, yaw), cam in cameras.items()}
    identity = build_identity(
        base=base,
        network_config=model.configuration(),
        cache_identity=cache.identity,
        train_frames=train_frames,
        heldout_frames=heldout_frames,
        args=args,
        views=views,
    )

    identity_path = output / 'identity.json'
    if identity_path.is_file():
        if json.loads(identity_path.read_text()) != json.loads(json.dumps(identity)):
            raise ValueError('Existing checkpoint identity differs from requested configuration')
    else:
        _write_json(identity_path, identity)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.max_lr / args.div_factor)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.max_lr,
        total_steps=args.steps,
        div_factor=args.div_factor,
        final_div_factor=args.final_div_factor,
        pct_start=args.pct_start,
    )
    rng = np.random.RandomState(args.seed)

    manifest = output / 'checkpoint.json'
    previous = 0
    if manifest.is_file():
        previous, _ = training.restore_training_state(manifest, model, optimizer, scheduler, rng, identity)
        print(f'Resumed {args.label} training from step {previous}/{args.steps}', flush=True)

    objective = ENSTStyleLoss(ENSTVGG19(args.model).to(device), style.to(device), DEFAULT_LAYERS)
    loaded = CachedFrames(cache)

    puff_vol = None
    puff_scene = None
    if args.puff_frame is not None and args.puff_scene is not None:
        puff_scene = json.loads(args.puff_scene.read_bytes())
        with np.load(args.puff_frame, allow_pickle=False) as archive:
            puff_vol = torch.from_numpy(archive['density'].copy())[None].to(device)

    milestones_file = output / 'milestones.json'
    milestones_log = json.loads(milestones_file.read_bytes()) if milestones_file.is_file() else {}

    t0 = time.monotonic()
    while previous < args.steps:
        end = min(args.steps, previous + args.chunk)
        rows = []
        model.train()
        for step in range(previous + 1, end + 1):
            density, selection = sample_patch(loaded, train_frames, 128, rng)
            transform = augmentation(rng, y_degrees=args.y_rotation)
            patch = training.training_density(density.to(device), transform, 'patch')

            optimizer.zero_grad(set_to_none=True)
            terms = []
            for size in DEFAULT_OCTAVES:
                vol = patch if size == 128 else F.interpolate(
                    patch, scale_factor=0.5, mode='trilinear', align_corners=False,
                )
                styled = training.stylize_octave(model, vol)
                losses = [objective(cameras[size, yaw](styled).expand(-1, 3, -1, -1)) for yaw in angles]
                (torch.stack(losses).mean() / len(DEFAULT_OCTAVES)).backward()
                terms.append([float(x.detach()) for x in losses])

            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
            if gnorm <= 0 or not np.isfinite(terms).all():
                raise ValueError(f'Nonfinite loss or zero gradient at step {step}')
            lr = optimizer.param_groups[0]['lr']
            optimizer.step()
            scheduler.step()

            rows.append({
                'step': step,
                'selection': selection,
                'augmentation': transform,
                'losses': terms,
                'grad_norm': gnorm,
                'rate': lr,
            })
            if step == 1 or step % args.chunk == 0 or step == end:
                c_mean = float(np.mean(terms[0]))
                f_mean = float(np.mean(terms[1]))
                print(
                    f'step {step:4d}/{args.steps} | lr={lr:.2e} | coarse={c_mean:.3f} | '
                    f'fine={f_mean:.3f} | gnorm={gnorm:.2f} | {time.monotonic() - t0:.1f}s',
                    flush=True,
                )

        chunk_path = output / f'updates-{previous + 1}-{end}.jsonl'
        chunk_path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        training.save_training_state(output, model, optimizer, scheduler, rng, end, rows, identity)
        _write_json(
            output / 'progress.json',
            {'step': end, 'target_steps': args.steps, 'complete': end >= args.steps},
        )
        previous = end

        if puff_vol is not None and puff_scene is not None and end in milestones and str(end) not in milestones_log:
            ms = evaluate_milestone(end, model, puff_vol, puff_scene, output, args.label)
            milestones_log[str(end)] = ms
            _write_json(milestones_file, milestones_log)
            print(f'  -> MILESTONE {end}: puff_mass={ms["puff006_mass_fraction"]:.3f}', flush=True)

    print(f'COMPLETED {args.label} training ({args.steps} updates)!', flush=True)
    return {'passed': True, 'step': previous, 'output': str(output)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True, help='Training density cache directory')
    parser.add_argument('--model', type=Path, required=True, help='VGG19 weights directory')
    parser.add_argument('--style', type=Path, required=True, help='Style image path')
    parser.add_argument('--style-size', type=int, required=True, help='Style long-edge width in pixels')
    parser.add_argument('--output', type=Path, required=True, help='Checkpoint and artifact output directory')
    parser.add_argument('--label', type=str, default='Fig11 CNN', help='Short label for logs and milestone boards')
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--max-lr', type=float, default=4e-4)
    parser.add_argument('--div-factor', type=float, default=10.0)
    parser.add_argument('--final-div-factor', type=float, default=100.0)
    parser.add_argument('--pct-start', type=float, default=0.2)
    parser.add_argument('--mode', choices=('density', 'displacement'), default='density')
    parser.add_argument('--displacement-head', choices=('hard', 'smooth'), default='smooth')
    parser.add_argument('--maximum-cells', type=float, default=4.0)
    parser.add_argument('--minimum-scale', type=float, default=0.5)
    parser.add_argument('--maximum-scale', type=float, default=2.0)
    parser.add_argument('--y-rotation', type=float, default=20.0)
    cam_group = parser.add_mutually_exclusive_group()
    cam_group.add_argument('--angles', type=float, nargs='+', default=list(DEFAULT_ANGLES))
    cam_group.add_argument('--omniview', type=int, nargs='?', const=8, metavar='COUNT',
                           help='Omniview VNST camera ring evenly spaced around 360 degrees (default: 8, Tollec & Navarro 2024)')
    parser.add_argument('--milestones', type=int, nargs='*', default=list(DEFAULT_MILESTONES))
    parser.add_argument('--chunk', type=int, default=128)
    parser.add_argument('--normalization', type=float, default=1.0,
                        help='Input density divisor matching DensityFrames and nfs enst infer (default: 1.0)')
    parser.add_argument('--seed', type=int, default=257)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--puff-frame', type=Path, default=None, help='Optional unseen .npz frame for milestone checks')
    parser.add_argument('--puff-scene', type=Path, default=None, help='Optional scene JSON for milestone checks')
    parser.add_argument('--max-resumes', type=int, default=60)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    if args.omniview is not None:
        from neural_flow_style.optimization.enst_view_fit import omniview_poses

        try:
            args.angles = [yaw for yaw, _ in omniview_poses(args.omniview)]
        except ValueError as error:
            parser.error(str(error))
    if args.worker:
        train(args)
        return

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / 'train.log'
    progress_path = output / 'progress.json'

    next_idx = 1
    while (output / f'worker-{next_idx:02d}').exists():
        next_idx += 1

    for attempt in range(next_idx, next_idx + args.max_resumes):
        if progress_path.is_file() and json.loads(progress_path.read_text()).get('complete'):
            print('Training already complete.', flush=True)
            return
        owner = output / f'worker-{attempt:02d}'
        try:
            launch_worker(
                [sys.executable, '-B', '-m', 'neural_flow_style.reproductions.enst_fig11_density_cnn',
                 *raw_argv, '--worker'],
                owner,
                timeout=3 * 3600,
                cpu_cores=4,
                reserve=8 * GIB,
            )
            if (owner / 'run.log').is_file():
                with log_path.open('a') as dst:
                    dst.write((owner / 'run.log').read_text())
            if progress_path.is_file() and json.loads(progress_path.read_text()).get('complete'):
                print(f'Completed on attempt {attempt}.', flush=True)
                return
        except (RuntimeError, ValueError) as exc:
            if (owner / 'run.log').is_file():
                with log_path.open('a') as dst:
                    dst.write((owner / 'run.log').read_text())
            owner_json = owner / 'owner.json'
            stopped = json.loads(owner_json.read_text()).get('stopped') if owner_json.is_file() else None
            if stopped == 'host_headroom_reserve' or 'Insufficient RAM/commit headroom' in str(exc):
                step = json.loads(progress_path.read_text()).get('step', 0) if progress_path.is_file() else 0
                print(f'Attempt {attempt} paused by host RAM reserve at step {step}/{args.steps}; retrying in 15s...', flush=True)
                time.sleep(15.0)
                continue
            raise RuntimeError(f'Worker failed on attempt {attempt}: {exc}') from exc
    raise RuntimeError(f'Did not finish after {args.max_resumes} attempts')


if __name__ == '__main__':
    main()
