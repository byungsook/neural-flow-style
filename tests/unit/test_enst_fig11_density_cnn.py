"""Unit tests for the packaged Figure 11 multi-camera density CNN reproduction."""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import torch

from neural_flow_style.reproductions import enst_fig11_density_cnn as fig11


class _DummyCache:
    def __init__(self) -> None:
        self.shape_zyx = (16, 16, 16)
        self.anchors = np.array([[0, 0, 0]], dtype=np.int64)
        self.calls = 0

    def load(self, frame: int) -> torch.Tensor:
        self.calls += 1
        self.anchors = np.array([[frame, frame, frame]], dtype=np.int64)
        return torch.full((1, 16, 16, 16), float(frame))


class Fig11DensityCnnTests(unittest.TestCase):
    def test_parser_defaults_match_verified_recipe(self) -> None:
        args = fig11.build_parser().parse_args([
            '--cache', '/tmp/cache',
            '--model', '/tmp/vgg',
            '--style', '/tmp/style.png',
            '--style-size', '200',
            '--output', '/tmp/out',
        ])
        self.assertEqual(args.steps, 6000)
        self.assertAlmostEqual(args.max_lr, 4e-4)
        self.assertAlmostEqual(args.div_factor, 10.0)
        self.assertAlmostEqual(args.final_div_factor, 100.0)
        self.assertAlmostEqual(args.pct_start, 0.2)
        self.assertEqual(tuple(args.angles), (-20.0, 0.0, 20.0))
        self.assertEqual(args.seed, 257)
        self.assertEqual(args.style_size, 200)
        self.assertEqual(args.mode, 'density')
        self.assertEqual(args.displacement_head, 'smooth')
        self.assertAlmostEqual(args.maximum_cells, 4.0)
        self.assertAlmostEqual(args.normalization, 1.0)

        disp_args = fig11.build_parser().parse_args([
            '--cache', '/tmp/cache',
            '--model', '/tmp/vgg',
            '--style', '/tmp/starry.jpg',
            '--style-size', '233',
            '--mode', 'displacement',
            '--displacement-head', 'smooth',
            '--maximum-cells', '4.0',
            '--normalization', '8.9765625',
            '--output', '/tmp/out-disp',
        ])
        self.assertEqual(disp_args.mode, 'displacement')
        self.assertEqual(disp_args.displacement_head, 'smooth')
        self.assertAlmostEqual(disp_args.normalization, 8.9765625)

    def test_cli_stage_is_registered_under_nfs_enst(self) -> None:
        from neural_flow_style.workflows.enst import STAGES

        self.assertEqual(STAGES['fig11-train'], 'neural_flow_style.reproductions.enst_fig11_density_cnn')

    def test_build_identity_binds_recipe_and_schedule(self) -> None:
        args = fig11.build_parser().parse_args([
            '--cache', '/tmp/cache',
            '--model', '/tmp/vgg',
            '--style', '/tmp/blue.png',
            '--style-size', '200',
            '--output', '/tmp/out',
        ])
        ident = fig11.build_identity(
            base={'device': 'cuda'},
            network_config={'mode': 'density'},
            cache_identity={'grid_zyx': [128, 128, 128]},
            train_frames=(1, 2, 3),
            heldout_frames=(0, 6),
            args=args,
            views={'128-0.0': {'yaw': 0.0}},
        )
        self.assertEqual(ident['train_frames'], [1, 2, 3])
        self.assertEqual(ident['heldout_frames'], [0, 6])
        self.assertEqual(ident['configuration']['steps'], 6000)
        self.assertEqual(ident['configuration']['style_size'], 200)
        self.assertAlmostEqual(ident['configuration']['density_normalization'], 1.0)
        self.assertEqual(len(ident['recipe_sha256']), 64)
        self.assertTrue(Path(fig11.__file__).is_file())

    def test_cached_frames_reuses_loaded_tensor_and_anchors(self) -> None:
        dummy = _DummyCache()
        cached = fig11.CachedFrames(dummy)  # type: ignore[arg-type]
        first = cached.load(4)
        self.assertEqual(dummy.calls, 1)
        self.assertEqual(int(cached.anchors[0, 0]), 4)
        second = cached.load(4)
        self.assertEqual(dummy.calls, 1)
        self.assertTrue(torch.equal(first, second))


if __name__ == '__main__':
    unittest.main()
