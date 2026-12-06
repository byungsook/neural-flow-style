"""Training and real-time rollout orchestration for Volumetric NCA (BMVC 2025 / arXiv:2502.09631)."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from neural_flow_style.features.enst import ENSTVGG19
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.enst_training import configure_torch, device_identity, read_style
from neural_flow_style.optimization.vnca_losses import (
    VNCA_VGG_LAYERS,
    STROTSSAppearanceLoss,
    lucas_kanade_flow,
    moment_matching_loss,
    motion_supervision_loss,
    relaxed_emd_cosine,
)
from neural_flow_style.optimization.vnca_model import (
    VolumetricNCA,
    compute_smoke_framing,
    isotropic_laplacian_3d,
    positional_encoding_3d,
    render_vnca_volume,
    sobel_kernels_3d,
)
from neural_flow_style.paths import PACKAGE_ROOT

__all__ = [
    'VNCA_VGG_LAYERS',
    'STROTSSAppearanceLoss',
    'VolumetricNCA',
    'compute_smoke_framing',
    'isotropic_laplacian_3d',
    'load_smoke_frame',
    'lucas_kanade_flow',
    'moment_matching_loss',
    'motion_supervision_loss',
    'positional_encoding_3d',
    'relaxed_emd_cosine',
    'render_vnca_volume',
    'sobel_kernels_3d',
    'stylize_sequence_vnca',
    'train_vnca',
]


def load_smoke_frame(
    cache_dir: Path,
    frame: int,
    *,
    velocity_dir: Path | None = None,
    target_grid: tuple[int, int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Load normalized smoke density (1, 1, D, H, W) and optional velocity (1, 3, D, H, W)."""
    cache_dir = Path(cache_dir)
    candidates = [
        cache_dir / f'frame-{frame:03d}.npz',
        cache_dir / f'frame-{frame:04d}.npz',
        cache_dir / 'density' / f'{frame:03d}.npz',
        cache_dir / 'density' / f'{frame:04d}.npz',
        cache_dir / f'{frame:03d}.npz',
    ]
    npz_path = next((p for p in candidates if p.is_file()), None)
    if npz_path is None:
        raise FileNotFoundError(f'Smoke frame {frame} not found under {cache_dir}')

    with np.load(npz_path, allow_pickle=False) as archive:
        key = 'density' if 'density' in archive.files else archive.files[0]
        arr = archive[key].astype(np.float32)
    if arr.ndim == 3:
        arr = arr[None, None]
    elif arr.ndim == 4:
        arr = arr[None]
    else:
        raise ValueError(f'Expected 3D or 4D density array in {npz_path}, got shape {arr.shape}')
    density = torch.from_numpy(np.ascontiguousarray(arr))
    max_val = float(density.max())
    if max_val > 0:
        density = density / max_val

    velocity = None
    if velocity_dir is not None:
        v_path = Path(velocity_dir) / f'{frame:03d}.npz'
        if not v_path.is_file():
            raise FileNotFoundError(f'Velocity frame not found: {v_path}')
        with np.load(v_path, allow_pickle=False) as v_arch:
            key = 'x' if 'x' in v_arch.files else v_arch.files[0]
            varr = v_arch[key].astype(np.float32)
        if varr.ndim == 4 and varr.shape[-1] == 3:
            varr = varr[:, ::-1, :, :].transpose(3, 0, 1, 2)
        velocity = torch.from_numpy(np.ascontiguousarray(varr[None]))
        v_scale = float(velocity.abs().max())
        if v_scale > 0:
            velocity = velocity / v_scale

    if target_grid is not None and tuple(density.shape[-3:]) != tuple(target_grid):
        density = F.interpolate(density, size=target_grid, mode='trilinear', align_corners=False)
        if velocity is not None:
            velocity = F.interpolate(velocity, size=target_grid, mode='trilinear', align_corners=False)
    return density, velocity


def _save_preview_strip(images: list[tuple[str, torch.Tensor]], path: Path) -> None:
    pil_imgs = []
    for _, tensor in images:
        arr = (tensor[0].detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        pil_imgs.append(Image.fromarray(arr))
    w = sum(im.width for im in pil_imgs)
    h = max(im.height for im in pil_imgs)
    strip = Image.new('RGB', (w, h), (0, 0, 0))
    x = 0
    for im in pil_imgs:
        strip.paste(im, (x, 0))
        x += im.width
    strip.save(path)


def _vnca_source_digests() -> dict[str, str]:
    return {
        name: digest(PACKAGE_ROOT / 'optimization' / name)
        for name in ('vnca.py', 'vnca_model.py', 'vnca_losses.py')
    }


def train_vnca(
    *,
    cache_dir: Path,
    frame: int,
    vgg_dir: Path,
    style_path: Path,
    output_dir: Path,
    velocity_dir: Path | None = None,
    grid_zyx: tuple[int, int, int] = (128, 192, 128),
    image_hw: tuple[int, int] = (256, 256),
    depth_samples: int | None = 128,
    style_size: int = 256,
    max_points: int = 1024,
    channels: int = 16,
    hidden_dim: int = 128,
    density_residual_scale: float = 0.6,
    steps: int = 800,
    nca_steps_range: tuple[int, int] = (12, 20),
    steps_per_frame: int = 8,
    pool_size: int = 12,
    lr: float = 2e-3,
    gamma: float = 0.14,
    gray_weight: float = 0.5,
    motion_weight: float = 0.05,
    checkpoint_steps: bool = True,
    amp: bool = True,
    seed: int = 257,
    device: str = 'cuda',
) -> dict:
    """Train a Volumetric NCA on a single smoke frame for multi-view + temporal stylization."""
    configure_torch(seed)
    rng = np.random.RandomState(seed)
    torch_device = torch.device(device)
    use_amp = bool(amp and torch_device.type == 'cuda')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    density, velocity = load_smoke_frame(cache_dir, frame, velocity_dir=velocity_dir, target_grid=grid_zyx)
    density = density.to(torch_device)
    if velocity is not None:
        velocity = velocity.to(torch_device)
    center_xyz, half_extent = compute_smoke_framing(density, margin=1.18)

    style_rgb = read_style(style_path, style_size, torch_device, False)
    vgg = ENSTVGG19(vgg_dir).to(torch_device).eval()
    app_loss_fn = STROTSSAppearanceLoss(
        vgg, style_rgb, layers=VNCA_VGG_LAYERS, max_points=max_points, gray_weight=gray_weight,
    )

    use_vel = velocity is not None
    model = VolumetricNCA(
        channels=channels, hidden_dim=hidden_dim, use_velocity=use_vel,
        density_residual_scale=density_residual_scale,
    ).to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1), eta_min=lr * 0.1)

    pool = [model.seed(tuple(density.shape[-3:]), torch.device('cpu')) for _ in range(max(pool_size, 2))]

    history: list[dict] = []
    started = time.perf_counter()
    if torch_device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(torch_device)

    for step_idx in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        slot = int(rng.randint(0, len(pool)))
        if step_idx <= len(pool) or step_idx % 8 == 0:
            state_in = model.seed(tuple(density.shape[-3:]), torch_device)
        else:
            state_in = pool[slot].to(torch_device)

        n_steps = int(rng.randint(nca_steps_range[0], nca_steps_range[1] + 1))
        yaw = float(rng.uniform(-180.0, 180.0))
        elev = float(rng.uniform(-25.0, 25.0))

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            state_out = model(
                state_in, density, n_steps, velocity, stochastic=True, checkpoint_steps=checkpoint_steps,
            )
            rgb_out, dens_out, delta_d = model.decode(state_out.float(), density)
            rendered_f = render_vnca_volume(
                dens_out, rgb_out, yaw, elev, gamma=gamma, image_hw=image_hw, depth_samples=depth_samples,
                velocity=velocity if (use_vel and motion_weight > 0) else None,
                center_xyz=center_xyz, half_extent=half_extent,
            )
        app = app_loss_fn(rendered_f['rgb'].float(), rendered_f['gray'].float(), rendered_f['opacity'].float())
        loss = app['total']

        m_val = 0.0
        if use_vel and motion_weight > 0.0 and 'projected_flow' in rendered_f:
            with torch.no_grad():
                rgb_b, dens_b, _ = model.decode(state_in, density)
                rendered_b = render_vnca_volume(
                    dens_b, rgb_b, yaw, elev, gamma=gamma, image_hw=image_hw, depth_samples=depth_samples,
                    center_xyz=center_xyz, half_extent=half_extent,
                )
            pred_flow = lucas_kanade_flow(rendered_b['rgb'].float().detach(), rendered_f['rgb'].float())
            mloss = motion_supervision_loss(
                pred_flow, rendered_f['projected_flow'].float(), rendered_f['opacity'].float(),
                n_steps=n_steps, steps_per_frame=steps_per_frame,
            )
            loss = loss + motion_weight * mloss['total']
            m_val = float(mloss['total'].item())

        overflow = (state_out.float().abs() - 2.0).clamp_min(0.0).square().mean()
        loss = loss + 0.1 * overflow

        loss.backward()
        for param in model.parameters():
            if param.grad is not None:
                param.grad.data = param.grad.data / (param.grad.data.norm() + 1e-8)
        optimizer.step()
        scheduler.step()
        pool[slot] = state_out.detach().cpu()

        if step_idx == 1 or step_idx % 50 == 0 or step_idx == steps:
            row = {
                'step': step_idx,
                'loss': float(loss.item()),
                'style': float(app['style'].item()),
                'moment': float(app['moment'].item()),
                'motion': m_val,
                'delta_d_abs_mean': float(delta_d.abs().mean().item()),
                'elapsed_seconds': time.perf_counter() - started,
            }
            history.append(row)
            print(json.dumps(row), flush=True)

    ckpt_path = output_dir / 'vnca-checkpoint.pt'
    torch.save({
        'model_config': model.config(),
        'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
        'training': {
            'cache_dir': str(cache_dir),
            'frame': frame,
            'grid_zyx': list(density.shape[-3:]),
            'style_path': str(style_path),
            'style_sha256': digest(style_path),
            'style_size': style_size,
            'gamma': gamma,
            'steps': steps,
            'nca_steps_range': list(nca_steps_range),
            'steps_per_frame': steps_per_frame,
            'amp': use_amp,
            'checkpoint_steps': checkpoint_steps,
            'seed': seed,
        },
    }, ckpt_path)

    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
        preview_steps = max(32, int(nca_steps_range[1]) * 2)
        eval_state = model(
            model.seed(tuple(density.shape[-3:]), torch_device), density, preview_steps, velocity, stochastic=False,
        )
        eval_rgb, eval_dens, _ = model.decode(eval_state.float(), density)
        views = []
        preview_res = 384 if max(density.shape[-3:]) >= 128 else 256
        for yaw in (0.0, 45.0, 90.0, 180.0):
            r = render_vnca_volume(
                eval_dens, eval_rgb, yaw, 0.0, gamma=gamma, image_hw=(preview_res, preview_res),
                center_xyz=center_xyz, half_extent=half_extent,
            )
            views.append((f'{yaw:.0f}', r['rgb'].float()))
        _save_preview_strip(views, output_dir / 'multiview-preview.png')

    report = {
        'schema_version': 1,
        'complete': True,
        'passed': True,
        'device': device_identity(device),
        'model_config': model.config(),
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'model_manifest_sha256': vgg.manifest_sha256,
        'style_sha256': digest(style_path),
        'checkpoint': ckpt_path.name,
        'checkpoint_sha256': digest(ckpt_path),
        'source_sha256': _vnca_source_digests(),
        'elapsed_seconds': time.perf_counter() - started,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(torch_device) if torch_device.type == 'cuda' else None,
        'history': history,
    }
    (output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


@torch.no_grad()
def stylize_sequence_vnca(
    *,
    checkpoint_path: Path,
    cache_dir: Path,
    output_dir: Path,
    frames: list[int],
    velocity_dir: Path | None = None,
    grid_zyx: tuple[int, int, int] | None = None,
    warmup_steps: int = 44,
    steps_per_frame: int = 8,
    amp: bool = True,
    device: str = 'cuda',
) -> dict:
    """Run trained VNCA across a smoke sequence, exporting 3D density + RGB `.npz` frames."""
    torch_device = torch.device(device)
    use_amp = bool(amp and torch_device.type == 'cuda')
    payload = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = VolumetricNCA(**payload['model_config']).to(torch_device).eval()
    model.load_state_dict(payload['state_dict'])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    state = None
    saved = []
    timings = []
    for idx, frame in enumerate(frames):
        density, velocity = load_smoke_frame(cache_dir, frame, velocity_dir=velocity_dir, target_grid=grid_zyx)
        density = density.to(torch_device)
        if velocity is not None:
            velocity = velocity.to(torch_device)
        if state is None:
            state = model.seed(tuple(density.shape[-3:]), torch_device)
        n = warmup_steps if idx == 0 else steps_per_frame
        if torch_device.type == 'cuda':
            torch.cuda.synchronize(torch_device)
        t0 = time.perf_counter()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            state = model(state, density, n, velocity if model.use_velocity else None, stochastic=False)
        state = state.float()
        rgb, stylized_density, _ = model.decode(state, density)
        if torch_device.type == 'cuda':
            torch.cuda.synchronize(torch_device)
        elapsed = time.perf_counter() - t0
        timings.append(elapsed)

        dens_np = stylized_density[0, 0].cpu().numpy().astype(np.float32)
        rgb_np = rgb[0].permute(1, 2, 3, 0).cpu().numpy().astype(np.float32)
        out_path = output_dir / f'frame-{frame:03d}.npz'
        np.savez_compressed(out_path, density=dens_np, rgb=rgb_np)
        saved.append({
            'frame': frame,
            'path': out_path.name,
            'sha256': digest(out_path),
            'shape_zyx': list(dens_np.shape),
            'inference_seconds': elapsed,
            'nca_steps': n,
        })
        print(json.dumps({'frame': frame, 'nca_steps': n, 'inference_ms': round(elapsed * 1000.0, 2)}), flush=True)

    steady = timings[1:] if len(timings) > 1 else timings
    report = {
        'schema_version': 1,
        'complete': True,
        'passed': True,
        'device': device_identity(device),
        'checkpoint': str(checkpoint_path),
        'checkpoint_sha256': digest(checkpoint_path),
        'source_sha256': _vnca_source_digests(),
        'warmup_steps': warmup_steps,
        'steps_per_frame': steps_per_frame,
        'amp': use_amp,
        'steady_median_ms': float(np.median(steady) * 1000.0),
        'steady_mean_ms': float(np.mean(steady) * 1000.0),
        'frames': saved,
    }
    (output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
