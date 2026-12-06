"""3D Volumetric Neural Cellular Automata model and differentiable volume renderer.

Independent, unofficial PyTorch reproduction of the model and volume rendering
equations from:
  Dongqing Wang, Ehsan Pajouheshgar, Yitao Xu, Tong Zhang, and Sabine Süsstrunk,
  "Volumetric Temporal Texture for Smoke Stylization using Dynamic Radiance Fields"
  (EPFL, BMVC 2025; preprint arXiv:2502.09631).
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils import checkpoint as torch_checkpoint


def isotropic_laplacian_3d(device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """27-point 4th-order isotropic 3D Laplacian kernel (O'Reilly & Beck 2006).

    Face weight = 7/30, edge weight = 1/20, corner weight = 1/60, center = -32/15.
    Satisfies sum(w) = 0, exact 2nd-order derivatives, and 4th-order rotational isotropy.
    """
    kernel = torch.zeros((3, 3, 3), device=device, dtype=dtype)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                dist2 = dx * dx + dy * dy + dz * dz
                if dist2 == 0:
                    weight = -32.0 / 15.0
                elif dist2 == 1:
                    weight = 7.0 / 30.0
                elif dist2 == 2:
                    weight = 1.0 / 20.0
                else:
                    weight = 1.0 / 60.0
                kernel[dz + 1, dy + 1, dx + 1] = weight
    return kernel


def sobel_kernels_3d(device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, ...]:
    """Normalized 3x3x3 separable 3D Sobel derivative filters along (x, y, z)."""
    smooth = torch.tensor([1.0, 2.0, 1.0], device=device, dtype=dtype) / 4.0
    diff = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=dtype) / 2.0
    kx = torch.einsum('z,y,x->zyx', smooth, smooth, diff)
    ky = torch.einsum('z,y,x->zyx', smooth, diff, smooth)
    kz = torch.einsum('z,y,x->zyx', diff, smooth, smooth)
    return kx, ky, kz


def positional_encoding_3d(shape_zyx: tuple[int, int, int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized 3D grid coordinates in [-1, 1]^3 with shape (1, 3, D, H, W)."""
    d, h, w = shape_zyx
    zs = torch.linspace(-1.0, 1.0, d, device=device, dtype=dtype)
    ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
    gz, gy, gx = torch.meshgrid(zs, ys, xs, indexing='ij')
    return torch.stack((gx, gy, gz), dim=0).unsqueeze(0)


class VolumetricNCA(nn.Module):
    """3D Volumetric Neural Cellular Automaton (Wang et al. 2025, Section 3.1).

    Cell state S has C channels:
      - channels 0:3 -> RGB appearance logits decoded via sigmoid into [0, 1]
      - channel 3    -> density residual delta_d = residual_scale * tanh(s_3)
      - channels 4:C -> hidden communication channels
    """

    def __init__(
        self,
        channels: int = 16,
        hidden_dim: int = 128,
        use_velocity: bool = False,
        fire_rate: float = 0.5,
        step_size: float = 0.25,
        density_residual_scale: float = 0.5,
        state_clamp: float = 4.0,
    ) -> None:
        super().__init__()
        if channels < 4:
            raise ValueError('VNCA requires at least 4 state channels (RGB + delta_d)')
        self.channels = int(channels)
        self.hidden_dim = int(hidden_dim)
        self.use_velocity = bool(use_velocity)
        self.fire_rate = float(fire_rate)
        self.step_size = float(step_size)
        self.density_residual_scale = float(density_residual_scale)
        self.state_clamp = float(state_clamp)

        # Frozen depthwise 3D perception filters: [sobel_x, sobel_y, sobel_z, laplacian] per channel.
        kx, ky, kz = sobel_kernels_3d()
        lap = isotropic_laplacian_3d()
        filters = torch.stack((kx, ky, kz, lap), dim=0)  # (4, 3, 3, 3)
        weight = filters.repeat(self.channels, 1, 1, 1).unsqueeze(1)
        self.register_buffer('perception_weight', weight)

        prior_channels = 3 + 1 + (3 if self.use_velocity else 0)
        in_channels = 5 * self.channels + prior_channels
        self.fc1 = nn.Conv3d(in_channels, self.hidden_dim, kernel_size=1)
        self.fc2 = nn.Conv3d(self.hidden_dim, self.channels, kernel_size=1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def config(self) -> dict:
        return {
            'channels': self.channels,
            'hidden_dim': self.hidden_dim,
            'use_velocity': self.use_velocity,
            'fire_rate': self.fire_rate,
            'step_size': self.step_size,
            'density_residual_scale': self.density_residual_scale,
            'state_clamp': self.state_clamp,
        }

    def seed(self, shape_zyx: tuple[int, int, int], device: torch.device, batch: int = 1) -> torch.Tensor:
        """Zero-initialized VNCA cell state S^0 (Section 3.2)."""
        d, h, w = shape_zyx
        return torch.zeros((batch, self.channels, d, h, w), device=device, dtype=torch.float32)

    def perceive(self, state: torch.Tensor) -> torch.Tensor:
        """Compute 5C perception vector [S, d_x S, d_y S, d_z S, lap(S)] (Eq. 2)."""
        grad_lap = F.conv3d(state, self.perception_weight, padding=1, groups=self.channels)
        return torch.cat((state, grad_lap), dim=1)

    def step(
        self,
        state: torch.Tensor,
        density: torch.Tensor,
        velocity: torch.Tensor | None = None,
        *,
        pos_enc: torch.Tensor | None = None,
        stochastic: bool = True,
    ) -> torch.Tensor:
        """Advance cell state by one VNCA update step (Eqs. 1 & 3)."""
        b, _, d, h, w = state.shape
        if pos_enc is None:
            pos_enc = positional_encoding_3d((d, h, w), state.device, state.dtype)
        if pos_enc.shape[0] != b:
            pos_enc = pos_enc.expand(b, -1, -1, -1, -1)
        parts = [self.perceive(state), pos_enc, density]
        if self.use_velocity:
            if velocity is None:
                velocity = torch.zeros((b, 3, d, h, w), device=state.device, dtype=state.dtype)
            parts.append(velocity)
        delta = self.fc2(F.relu(self.fc1(torch.cat(parts, dim=1))))
        if stochastic and self.fire_rate < 1.0:
            mask = (torch.rand((b, 1, d, h, w), device=state.device, dtype=state.dtype) <= self.fire_rate).to(state.dtype)
            delta = delta * mask
        elif not stochastic and self.fire_rate < 1.0:
            delta = delta * self.fire_rate
        updated = state + self.step_size * delta
        return updated.clamp(-self.state_clamp, self.state_clamp)

    def forward(
        self,
        state: torch.Tensor,
        density: torch.Tensor,
        steps: int,
        velocity: torch.Tensor | None = None,
        *,
        stochastic: bool = True,
        checkpoint_steps: bool = False,
    ) -> torch.Tensor:
        pos_enc = positional_encoding_3d(tuple(state.shape[-3:]), state.device, state.dtype)
        current = state
        use_ckpt = bool(checkpoint_steps and torch.is_grad_enabled())
        for _ in range(int(steps)):
            if use_ckpt:
                current = torch_checkpoint.checkpoint(
                    lambda s: self.step(s, density, velocity, pos_enc=pos_enc, stochastic=stochastic),
                    current,
                    use_reentrant=False,
                )
            else:
                current = self.step(current, density, velocity, pos_enc=pos_enc, stochastic=stochastic)
        return current

    def decode(self, state: torch.Tensor, density: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode RGB albedo in [0, 1], density residual delta_d in [-s, s], and stylized density (Eq. 5)."""
        rgb = torch.sigmoid(state[:, 0:3])
        delta_d = self.density_residual_scale * torch.tanh(state[:, 3:4])
        stylized_density = torch.clamp(density * (1.0 + delta_d), min=0.0)
        return rgb, stylized_density, delta_d


def _camera_rotation_matrix(yaw_deg: float, elev_deg: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Right-handed camera basis [right, up, forward] in normalized XYZ coordinates."""
    yaw = math.radians(float(yaw_deg))
    elev = math.radians(float(elev_deg))
    cy, sy = math.cos(yaw), math.sin(yaw)
    ce, se = math.cos(elev), math.sin(elev)
    forward = torch.tensor([-sy * ce, -se, -cy * ce], device=device, dtype=dtype)
    right = torch.tensor([cy, 0.0, -sy], device=device, dtype=dtype)
    up = torch.cross(right, forward, dim=0)
    up = up / up.norm().clamp_min(1e-8)
    return torch.stack((right, up, forward), dim=1)


def compute_smoke_framing(
    density: torch.Tensor,
    threshold: float = 0.02,
    margin: float = 1.25,
) -> tuple[tuple[float, float, float], float]:
    """Compute normalized world center (x, y, z) and camera half-extent tightly framing nonzero smoke."""
    d_vol = density[0, 0]
    d, h, w = d_vol.shape
    max_dim = float(max(d, h, w))
    scale_x, scale_y, scale_z = w / max_dim, h / max_dim, d / max_dim
    nz = torch.nonzero(d_vol > threshold, as_tuple=False)
    if nz.numel() == 0:
        return (0.0, 0.0, 0.0), 1.0
    z_min, y_min, x_min = nz.min(dim=0).values.float()
    z_max, y_max, x_max = nz.max(dim=0).values.float()
    wx_lo = (2.0 * x_min / max(w - 1, 1) - 1.0) * scale_x
    wx_hi = (2.0 * x_max / max(w - 1, 1) - 1.0) * scale_x
    wy_hi = -(2.0 * y_min / max(h - 1, 1) - 1.0) * scale_y
    wy_lo = -(2.0 * y_max / max(h - 1, 1) - 1.0) * scale_y
    wz_lo = (2.0 * z_min / max(d - 1, 1) - 1.0) * scale_z
    wz_hi = (2.0 * z_max / max(d - 1, 1) - 1.0) * scale_z
    cx = float(0.5 * (wx_lo + wx_hi))
    cy = float(0.5 * (wy_lo + wy_hi))
    cz = float(0.5 * (wz_lo + wz_hi))
    radius = float(0.5 * math.sqrt(float((wx_hi - wx_lo) ** 2 + (wy_hi - wy_lo) ** 2 + (wz_hi - wz_lo) ** 2)))
    return (cx, cy, cz), max(0.25, min(1.0, radius * margin))


def render_vnca_volume(
    density: torch.Tensor,
    rgb: torch.Tensor,
    yaw_deg: float = 0.0,
    elev_deg: float = 0.0,
    *,
    gamma: float = 0.14,
    image_hw: tuple[int, int] | None = None,
    depth_samples: int | None = None,
    background_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0),
    velocity: torch.Tensor | None = None,
    center_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    half_extent: float | None = None,
) -> dict[str, torch.Tensor]:
    """Differentiable orthographic RGB + grayscale volume renderer (Eqs. 4–6).

    Inputs use ZYX layout matching the repository's `DensityFrames` convention
    where y=0 is top of image (inverted Y relative to world up).
    Returns dict with keys: `rgb` (B,3,H,W), `gray` (B,3,H,W), `opacity` (B,1,H,W),
    and optionally `projected_flow` (B,2,H,W) when `velocity` is supplied.
    """
    b, _, d, h, w = density.shape
    device, dtype = density.device, density.dtype
    out_h, out_w = (h, w) if image_hw is None else (int(image_hw[0]), int(image_hw[1]))
    n_depth = int(max(d, h, w)) if depth_samples is None else int(depth_samples)

    max_dim = float(max(d, h, w))
    scale_xyz = torch.tensor([w / max_dim, h / max_dim, d / max_dim], device=device, dtype=dtype)

    if half_extent is None:
        u_half = scale_xyz[0].item()
        v_half = scale_xyz[1].item()
        s_half = 1.2
    else:
        aspect = out_w / max(out_h, 1)
        v_half = float(half_extent)
        u_half = float(half_extent) * aspect
        s_half = float(half_extent) * 1.4

    u = torch.linspace(-u_half, u_half, out_w, device=device, dtype=dtype)
    v = torch.linspace(v_half, -v_half, out_h, device=device, dtype=dtype)
    s = torch.linspace(-s_half, s_half, n_depth, device=device, dtype=dtype)
    gs, gv, gu = torch.meshgrid(s, v, u, indexing='ij')

    rot = _camera_rotation_matrix(yaw_deg, elev_deg, device, dtype)
    cx, cy, cz = center_xyz
    world_x = cx + gu * rot[0, 0] + gv * rot[0, 1] + gs * rot[0, 2]
    world_y = cy + gu * rot[1, 0] + gv * rot[1, 1] + gs * rot[1, 2]
    world_z = cz + gu * rot[2, 0] + gv * rot[2, 1] + gs * rot[2, 2]

    gx = world_x / scale_xyz[0]
    gy = -world_y / scale_xyz[1]
    gz = world_z / scale_xyz[2]
    grid = torch.stack((gx, gy, gz), dim=-1).unsqueeze(0).expand(b, -1, -1, -1, -1)

    packed = torch.cat((density, rgb), dim=1) if velocity is None else torch.cat((density, rgb, velocity), dim=1)
    sampled = F.grid_sample(packed, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
    d_ray = sampled[:, 0:1].clamp_min(0.0)
    c_ray = sampled[:, 1:4].clamp(0.0, 1.0)

    step_cells = (2.0 * s_half) * max_dim / max(n_depth - 1, 1)
    tau_step = gamma * d_ray * step_cells
    cum_tau = torch.cumsum(tau_step, dim=2) - tau_step
    transmittance = torch.exp(-cum_tau)
    alpha = -torch.expm1(-tau_step)
    weights = alpha * transmittance

    opacity = (1.0 - torch.exp(-tau_step.sum(dim=2))).clamp(0.0, 1.0)
    bg = torch.tensor(background_rgb, device=device, dtype=dtype).view(1, 3, 1, 1)
    rgb_img = ((weights * c_ray).sum(dim=2) + (1.0 - opacity) * bg).clamp(0.0, 1.0)
    gray_img = opacity.expand(-1, 3, -1, -1)

    result = {'rgb': rgb_img, 'gray': gray_img, 'opacity': opacity}
    if velocity is not None:
        v_ray = sampled[:, 4:7]
        v_right = v_ray[:, 0:1] * rot[0, 0] + v_ray[:, 1:2] * rot[1, 0] + v_ray[:, 2:3] * rot[2, 0]
        v_down = -(v_ray[:, 0:1] * rot[0, 1] + v_ray[:, 1:2] * rot[1, 1] + v_ray[:, 2:3] * rot[2, 1])
        w_sum = weights.sum(dim=2).clamp_min(1e-5)
        flow_x = (weights * v_right).sum(dim=2) / w_sum
        flow_y = (weights * v_down).sum(dim=2) / w_sum
        result['projected_flow'] = torch.cat((flow_x, flow_y), dim=1) * (opacity > 0.05).to(dtype)
    return result
