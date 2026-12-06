"""Unit tests for Volumetric NCA (VNCA) and Omniview VNST camera presets."""
from __future__ import annotations

import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from neural_flow_style.optimization.enst_view_fit import omniview_poses
from neural_flow_style.optimization.vnca_losses import (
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
from neural_flow_style.rendering.vnca_mitsuba import neutralize_lights, srgb_to_linear, write_rgb_volume
from neural_flow_style.reproductions.enst_fig11_density_cnn import build_parser as build_fig11_parser
from neural_flow_style.workflows.vnca import build_parser as build_vnca_parser


class TestOmniviewVNST(unittest.TestCase):
    def test_default_eight_omniview_cameras_span_360_degrees(self) -> None:
        poses = omniview_poses(8)
        self.assertEqual(len(poses), 8)
        self.assertEqual([p[0] for p in poses], [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0])
        self.assertTrue(all(p[1] == 0.0 for p in poses))

    def test_multi_ring_omniview_and_validation(self) -> None:
        poses = omniview_poses(4, (-20.0, 20.0))
        self.assertEqual(len(poses), 8)
        self.assertEqual([p[1] for p in poses], [-20.0] * 4 + [20.0] * 4)
        for bad in (1, 0, -4, 3.5):
            with self.assertRaises(ValueError):
                omniview_poses(bad)
        with self.assertRaises(ValueError):
            omniview_poses(4, (95.0,))

    def test_fig11_cnn_parser_accepts_omniview_preset(self) -> None:
        parser = build_fig11_parser()
        base = ['--cache', 'c', '--model', 'm', '--style', 's', '--style-size', '200', '--output', 'o']
        parsed_default = parser.parse_args([*base, '--omniview'])
        self.assertEqual(parsed_default.omniview, 8)
        parsed_custom = parser.parse_args([*base, '--omniview', '6'])
        self.assertEqual(parsed_custom.omniview, 6)


class TestVNCAOperators(unittest.TestCase):
    def test_27_point_laplacian_is_zero_sum_and_4th_order_isotropic(self) -> None:
        lap = isotropic_laplacian_3d()
        self.assertEqual(tuple(lap.shape), (3, 3, 3))
        self.assertAlmostEqual(float(lap.sum()), 0.0, places=6)
        xs = torch.tensor([-1.0, 0.0, 1.0])
        gz, gy, gx = torch.meshgrid(xs, xs, xs, indexing='ij')
        self.assertAlmostEqual(float((lap * gx * gx).sum()), 1.0, places=6)
        self.assertAlmostEqual(float((lap * gy * gy).sum()), 1.0, places=6)
        self.assertAlmostEqual(float((lap * gz * gz).sum()), 1.0, places=6)
        self.assertAlmostEqual(float((lap * gx**4).sum()), float(3.0 * (lap * gx**2 * gy**2).sum()), places=6)

    def test_sobel_kernels_differentiate_unit_ramps_exactly(self) -> None:
        kx, ky, kz = sobel_kernels_3d()
        xs = torch.tensor([-1.0, 0.0, 1.0])
        gz, gy, gx = torch.meshgrid(xs, xs, xs, indexing='ij')
        self.assertAlmostEqual(float((kx * gx).sum()), 1.0, places=6)
        self.assertAlmostEqual(float((ky * gy).sum()), 1.0, places=6)
        self.assertAlmostEqual(float((kz * gz).sum()), 1.0, places=6)
        self.assertAlmostEqual(float((kx * gy).sum()), 0.0, places=6)

    def test_vnca_zero_init_step_vacuum_preservation_and_checkpointing(self) -> None:
        torch.manual_seed(0)
        model = VolumetricNCA(channels=12, hidden_dim=32, use_velocity=True)
        density = torch.zeros((1, 1, 8, 8, 8))
        density[:, :, 2:6, 2:6, 2:6] = 0.8
        velocity = torch.randn((1, 3, 8, 8, 8)) * 0.1
        state = model.seed((8, 8, 8), torch.device('cpu'))
        next_state = model(state, density, steps=3, velocity=velocity, stochastic=False)
        self.assertTrue(torch.allclose(next_state, torch.zeros_like(next_state)))
        rgb, styl_d, delta_d = model.decode(next_state, density)
        self.assertTrue(torch.allclose(rgb, torch.full_like(rgb, 0.5)))
        self.assertTrue(torch.allclose(delta_d, torch.zeros_like(delta_d)))
        self.assertTrue(torch.allclose(styl_d, density))

        noisy = torch.randn_like(state) * 5.0
        rgb2, styl_d2, delta_d2 = model.decode(noisy, density)
        self.assertTrue(bool((delta_d2 >= -0.5).all() and (delta_d2 <= 0.5).all()))
        self.assertTrue(bool((rgb2 >= 0.0).all() and (rgb2 <= 1.0).all()))
        self.assertEqual(float(styl_d2[density == 0.0].abs().max()), 0.0)

        model.fc2.weight.data.normal_(0.0, 0.05)
        state_ckpt = torch.zeros_like(state, requires_grad=True)
        out_ckpt = model(state_ckpt, density, steps=3, velocity=velocity, stochastic=False, checkpoint_steps=True)
        out_ckpt.square().mean().backward()
        self.assertIsNotNone(model.fc1.weight.grad)
        self.assertGreater(float(model.fc1.weight.grad.abs().sum()), 0.0)

        center, half_ext = compute_smoke_framing(density)
        self.assertEqual(len(center), 3)
        self.assertGreater(half_ext, 0.2)
        self.assertLessEqual(half_ext, 1.0)

    def test_renderer_and_strotss_and_motion_gradients(self) -> None:
        torch.manual_seed(1)
        pos = positional_encoding_3d((8, 12, 8), torch.device('cpu'), torch.float32)
        self.assertEqual(tuple(pos.shape), (1, 3, 8, 12, 8))
        self.assertTrue(bool((pos >= -1.0).all() and (pos <= 1.0).all()))

        density = torch.zeros((1, 1, 8, 12, 8), requires_grad=True)
        with torch.no_grad():
            density[:, :, 2:6, 3:9, 2:6] = 0.6
        rgb = torch.full((1, 3, 8, 12, 8), 0.4, requires_grad=True)
        vel = torch.zeros((1, 3, 8, 12, 8))
        vel[:, 0] = 1.0

        out = render_vnca_volume(
            density, rgb, yaw_deg=0.0, elev_deg=0.0, gamma=0.5,
            image_hw=(24, 16), depth_samples=12, velocity=vel,
        )
        self.assertEqual(tuple(out['rgb'].shape), (1, 3, 24, 16))
        self.assertEqual(tuple(out['projected_flow'].shape), (1, 2, 24, 16))
        self.assertGreater(float(out['projected_flow'][:, 0].detach().mean()), 0.0)
        (out['rgb'].mean() + out['gray'].mean()).backward()
        self.assertIsNotNone(density.grad)
        self.assertIsNotNone(rgb.grad)
        self.assertGreater(float(rgb.grad.abs().sum()), 0.0)

        x = torch.randn(16, 32)
        y = torch.randn(16, 32) + 2.0
        self.assertAlmostEqual(float(relaxed_emd_cosine(x, x)), 0.0, places=5)
        self.assertAlmostEqual(float(moment_matching_loss(x, x)), 0.0, places=5)
        self.assertGreater(float(relaxed_emd_cosine(x, y)), 0.1)
        self.assertGreater(float(moment_matching_loss(x, y)), 0.1)

        img_a = torch.zeros((1, 3, 24, 24))
        img_b = torch.zeros((1, 3, 24, 24), requires_grad=True)
        xs = torch.linspace(-1.0, 1.0, 24)
        gy, gx = torch.meshgrid(xs, xs, indexing='ij')
        with torch.no_grad():
            img_a[0] = torch.exp(-((gx) ** 2 + gy ** 2) * 8.0)
            img_b[0] = torch.exp(-((gx - 0.1) ** 2 + gy ** 2) * 8.0)
        flow = lucas_kanade_flow(img_a, img_b)
        target = torch.zeros_like(flow)
        target[:, 0] = 1.0
        mask = torch.ones((1, 1, 24, 24))
        mloss = motion_supervision_loss(flow, target, mask, n_steps=6, steps_per_frame=6)
        self.assertTrue(math.isfinite(float(mloss['total'])))
        mloss['total'].backward()
        self.assertIsNotNone(img_b.grad)

    def test_strotss_appearance_loss_with_dict_vgg_interface(self) -> None:
        class _StubVGG(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 8, 3, padding=1)

            def forward(self, rgb: torch.Tensor, endpoints: tuple[str, ...]) -> dict[str, torch.Tensor]:
                feat = torch.relu(self.conv(rgb))
                return {name: feat for name in endpoints}

        vgg = _StubVGG()
        style = torch.rand(1, 3, 24, 24)
        loss_fn = STROTSSAppearanceLoss(vgg, style, layers=('conv1_1', 'conv2_1'), max_points=64, gray_weight=0.5)
        pred_rgb = torch.rand(1, 3, 24, 24, requires_grad=True)
        pred_gray = pred_rgb.mean(dim=1, keepdim=True).expand_as(pred_rgb)
        opacity = torch.ones(1, 1, 24, 24)
        out = loss_fn(pred_rgb, pred_gray, opacity)
        self.assertTrue(math.isfinite(float(out['total'])))
        out['total'].backward()
        self.assertIsNotNone(pred_rgb.grad)

    def test_rgb_volume_writer_srgb_conversion_and_neutral_lights(self) -> None:
        lin = srgb_to_linear(np.array([0.0, 0.5, 1.0], dtype=np.float32))
        self.assertAlmostEqual(float(lin[0]), 0.0, places=6)
        self.assertAlmostEqual(float(lin[2]), 1.0, places=6)
        self.assertLess(float(lin[1]), 0.25)
        cfg = {'environment_rgb': [0.1, 0.2, 0.3], 'lights': [{'radiance_rgb': [1.0, 10.0, 20.0]}]}
        neutral = neutralize_lights(cfg)
        self.assertEqual(len(set(neutral['lights'][0]['radiance_rgb'])), 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'albedo.vol'
            vol = np.ones((4, 6, 5, 3), dtype=np.float32) * 0.5
            write_rgb_volume(path, vol)
            raw = path.read_bytes()
            self.assertEqual(raw[:4], b'VOL\x03')
            fmt, w, h, d, ch = struct.unpack('<5i', raw[4:24])
            self.assertEqual((fmt, w, h, d, ch), (1, 5, 6, 4, 3))
            self.assertEqual(len(raw), 48 + vol.size * 4)

    def test_vnca_cli_defaults_and_lazy_import(self) -> None:
        args = build_vnca_parser().parse_args([
            'train', '--cache', 'c', '--model', 'm', '--style', 's', '--output', 'o',
        ])
        self.assertEqual(args.grid, [128, 192, 128])
        self.assertEqual(args.image_hw, [256, 256])
        self.assertTrue(args.amp)
        self.assertTrue(args.checkpoint_steps)
        # Importing workflows.vnca must stay lazy and never load torch.
        proc = subprocess.run(
            [sys.executable, '-c', 'import sys, neural_flow_style.workflows.vnca; assert "torch" not in sys.modules'],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0)


if __name__ == '__main__':
    unittest.main()
