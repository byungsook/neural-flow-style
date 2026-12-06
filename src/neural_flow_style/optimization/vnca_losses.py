"""STROTSS appearance and flow-guided motion objectives for Volumetric NCA.

Implements Eqs. 7–14 of Wang et al. (BMVC 2025 / arXiv:2502.09631) with two declared
adaptations to fit the repository's self-contained asset policy:
- Appearance features use the repository's SHA-256-verified TorchVision VGG19
  weights (`ENSTVGG19`, `conv1_1`..`conv5_1`) instead of VGG16.
- Motion supervision uses a pure-PyTorch differentiable Lucas-Kanade optical
  flow estimator rather than an external pre-trained Two-Stream flow network.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_flow_style.features.enst import ENSTVGG19

VNCA_VGG_LAYERS = ('conv1_1', 'conv2_1', 'conv3_1', 'conv4_1', 'conv5_1')


def _sample_feature_vectors(
    feat: torch.Tensor,
    max_points: int,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Flatten (1, C, H, W) feature map into (C, N) vectors, randomly subsampled to max_points."""
    _, c, h, w = feat.shape
    flat = feat[0].reshape(c, h * w)
    if mask is not None:
        m = F.interpolate(mask, size=(h, w), mode='bilinear', align_corners=False)[0, 0].reshape(-1)
        idx = torch.nonzero(m > 0.05, as_tuple=False).squeeze(-1)
        if idx.numel() >= 16:
            flat = flat[:, idx]
    n = flat.shape[1]
    if n > max_points:
        perm = torch.randperm(n, device=feat.device)[:max_points]
        flat = flat[:, perm]
    return flat


def relaxed_emd_cosine(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Bidirectional relaxed cosine earth-mover distance (Eqs. 7–9, Kolkin et al. 2019)."""
    xn = F.normalize(x, dim=0, eps=1e-6)
    yn = F.normalize(y, dim=0, eps=1e-6)
    dist = (1.0 - xn.t() @ yn).clamp_min(0.0)
    d_xy = dist.min(dim=1).values.mean()
    d_yx = dist.min(dim=0).values.mean()
    return torch.maximum(d_xy, d_yx)


def moment_matching_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """First- and second-moment feature alignment D_k(X, Y) (Eq. 10)."""
    mu_x = x.mean(dim=1)
    mu_y = y.mean(dim=1)
    xc = x - mu_x.unsqueeze(1)
    yc = y - mu_y.unsqueeze(1)
    cov_x = (xc @ xc.t()) / max(x.shape[1] - 1, 1)
    cov_y = (yc @ yc.t()) / max(y.shape[1] - 1, 1)
    return (mu_x - mu_y).abs().mean() + (cov_x - cov_y).abs().mean()


class STROTSSAppearanceLoss(nn.Module):
    """Dual RGB + grayscale relaxed-OT + moment-matching appearance loss (Eqs. 7–11)."""

    def __init__(
        self,
        vgg: ENSTVGG19,
        style_rgb: torch.Tensor,
        layers: tuple[str, ...] = VNCA_VGG_LAYERS,
        max_points: int = 1024,
        gray_weight: float = 0.5,
        moment_weight: float = 0.08,
    ) -> None:
        super().__init__()
        self.vgg = vgg
        self.layers = tuple(layers)
        self.max_points = int(max_points)
        self.gray_weight = float(gray_weight)
        self.moment_weight = float(moment_weight)
        with torch.no_grad():
            style_gray = style_rgb.mean(dim=1, keepdim=True).expand_as(style_rgb)
            rgb_feats = self.vgg(style_rgb, self.layers)
            gray_feats = self.vgg(style_gray, self.layers)
        self.target_rgb = [_sample_feature_vectors(rgb_feats[name], self.max_points).detach() for name in self.layers]
        self.target_gray = [_sample_feature_vectors(gray_feats[name], self.max_points).detach() for name in self.layers]

    def forward(
        self,
        rendered_rgb: torch.Tensor,
        rendered_gray: torch.Tensor,
        opacity_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pred_rgb = self.vgg(rendered_rgb, self.layers)
        pred_gray = self.vgg(rendered_gray, self.layers) if self.gray_weight > 0 else None
        style_loss = rendered_rgb.new_tensor(0.0)
        moment_loss = rendered_rgb.new_tensor(0.0)
        for i, name in enumerate(self.layers):
            xr = _sample_feature_vectors(pred_rgb[name], self.max_points, opacity_mask)
            yr = self.target_rgb[i]
            style_loss = style_loss + relaxed_emd_cosine(xr, yr)
            moment_loss = moment_loss + moment_matching_loss(xr, yr)
            if pred_gray is not None:
                xg = _sample_feature_vectors(pred_gray[name], self.max_points, opacity_mask)
                yg = self.target_gray[i]
                style_loss = style_loss + self.gray_weight * relaxed_emd_cosine(xg, yg)
                moment_loss = moment_loss + self.gray_weight * moment_matching_loss(xg, yg)
        total = style_loss + self.moment_weight * moment_loss
        return {'total': total, 'style': style_loss, 'moment': moment_loss}


def lucas_kanade_flow(
    img_before: torch.Tensor,
    img_after: torch.Tensor,
    window: int = 7,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Differentiable 2D Lucas-Kanade optical flow between two RGB images (B, 3, H, W) -> (B, 2, H, W)."""
    g0 = img_before.mean(dim=1, keepdim=True)
    g1 = img_after.mean(dim=1, keepdim=True)
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=g0.device,
        dtype=g0.dtype,
    ).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2)
    mid = 0.5 * (g0 + g1)
    ix = F.conv2d(mid, kx, padding=1)
    iy = F.conv2d(mid, ky, padding=1)
    it = g1 - g0

    pad = window // 2
    s_xx = F.avg_pool2d(ix * ix, window, stride=1, padding=pad) + eps
    s_yy = F.avg_pool2d(iy * iy, window, stride=1, padding=pad) + eps
    s_xy = F.avg_pool2d(ix * iy, window, stride=1, padding=pad)
    s_xt = F.avg_pool2d(ix * it, window, stride=1, padding=pad)
    s_yt = F.avg_pool2d(iy * it, window, stride=1, padding=pad)

    det = (s_xx * s_yy - s_xy * s_xy).clamp_min(eps * eps)
    u = -(s_yy * s_xt - s_xy * s_yt) / det
    v = -(s_xx * s_yt - s_xy * s_xt) / det
    return torch.cat((u, v), dim=1)


def motion_supervision_loss(
    pred_flow: torch.Tensor,
    target_flow: torch.Tensor,
    opacity_mask: torch.Tensor,
    *,
    n_steps: int,
    steps_per_frame: int,
    lambda_dir: float = 1.0,
    lambda_mag: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Flow-guided direction + magnitude motion supervision (Eqs. 12–14)."""
    t_norm = target_flow.norm(dim=1, keepdim=True)
    p_norm = pred_flow.norm(dim=1, keepdim=True)
    active = ((opacity_mask > 0.1) & (t_norm > 1e-4)).to(pred_flow.dtype)
    denom = active.sum().clamp_min(1.0)

    cos_sim = (pred_flow * target_flow).sum(dim=1, keepdim=True) / (p_norm * t_norm + 1e-6)
    loss_dir = ((1.0 - cos_sim) * active).sum() / denom

    scale = float(n_steps) / max(float(steps_per_frame), 1.0)
    loss_mag = ((p_norm - scale * t_norm).abs() * active).sum() / denom
    total = lambda_dir * loss_dir + lambda_mag * loss_mag
    return {'total': total, 'direction': loss_dir, 'magnitude': loss_mag}
