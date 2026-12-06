from neural_flow_style.paths import source_file
import ast
import math
from pathlib import Path
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from neural_flow_style.optimization.smoothing import gaussian_axes, reflection_indices, smooth_gradient, smooth_masks, smooth_mask_frames


class PublicSmoothingTests(unittest.TestCase):
    def test_streamed_complete_sequence_preserves_frame_and_spatial_filter_bits(self):
        generator = torch.Generator().manual_seed(821)
        for count in (1, 20, 120):
            for dtype in (torch.float32, torch.float64):
                frames = torch.randn((count, 2, 3, 4), generator=generator, dtype=dtype)
                expected = smooth_masks(frames, 1.2)
                actual = torch.cat(smooth_mask_frames(list(frames[:, None, None]), 1.2, 'cpu'))[:, 0]
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_reflection_repeats_edge_and_handles_large_offsets_and_singletons(self):
        self.assertEqual(reflection_indices(4, -3, torch.device('cpu')).tolist(), [2, 1, 0, 0])
        self.assertEqual(reflection_indices(4, 3, torch.device('cpu')).tolist(), [3, 3, 2, 1])
        self.assertEqual(reflection_indices(4, 11, torch.device('cpu')).tolist(), [3, 3, 2, 1])
        self.assertEqual(reflection_indices(1, -30, torch.device('cpu')).tolist(), [0])

    def test_explicit_boundary_impulse_matches_kernel_sum(self):
        field = torch.zeros(4, dtype=torch.float64)
        field[0] = 1
        weights = [math.exp(-0.5 * offset ** 2) for offset in range(-4, 5)]
        expected = (weights[4] + weights[3]) / sum(weights)
        self.assertAlmostEqual(float(gaussian_axes(field, 1., (0,))[0]), expected, places=14)

    def test_gradient_layout_matches_scipy_in_public_ndhwc_order(self):
        generator = np.random.default_rng(700)
        for dtype in (np.float32, np.float64):
            for shape in ((1, 1, 4, 5, 6), (1, 3, 5, 4, 7), (1, 5, 1, 2, 3)):
                field = generator.normal(size=shape).astype(dtype)
                for sigma in (0.01, 0.375, 1.2, 3.1):
                    expected = gaussian_filter(field.transpose(0, 2, 3, 4, 1), sigma).transpose(0, 4, 1, 2, 3)
                    actual = smooth_gradient(torch.from_numpy(field), sigma).numpy()
                    np.testing.assert_allclose(actual, expected, atol=2e-7 if dtype == np.float32 else 2e-15, rtol=2e-6)

    def test_masks_blur_across_frames_but_gradients_require_single_frame(self):
        frames = torch.zeros((20, 2, 3, 4), dtype=torch.float64)
        frames[10] = 1
        actual = smooth_masks(frames, 1.2)
        expected = gaussian_filter(frames.numpy(), 1.2)
        np.testing.assert_allclose(actual.numpy(), expected, atol=2e-15, rtol=2e-13)
        self.assertGreater(float(actual[9, 0, 0, 0]), 0)
        self.assertEqual(float(actual[4, 0, 0, 0]), 0)
        with self.assertRaises(ValueError):
            smooth_gradient(frames[:, None], 1.2)

    def test_channels_are_mixed_not_treated_as_independent_volumes(self):
        field = torch.zeros((1, 3, 4, 5, 6), dtype=torch.float64)
        field[:, 0] = 1
        result = smooth_gradient(field, 1.2)
        self.assertGreater(float(result[0, 1, 1, 1, 1]), 0)
        self.assertGreater(float(result[0, 2, 1, 1, 1]), 0)
        self.assertLess(float(result[0, 0, 1, 1, 1]), 1)

    def test_zero_negative_and_sub_threshold_sigma_are_identity(self):
        field = torch.arange(12, dtype=torch.float64).reshape(3, 4)
        for sigma in (-1., 0., 1e-16):
            self.assertIs(gaussian_axes(field, sigma, (0, 1)), field)
        self.assertIs(gaussian_axes(field, 1.2, ()), field)

    def test_autograd_adjoint_and_noncontiguous_input(self):
        generator = torch.Generator().manual_seed(840)
        field = torch.randn((4, 5), generator=generator, dtype=torch.float64).T.requires_grad_()
        original = field.detach().clone()
        cotangent = torch.randn(field.shape, generator=generator, dtype=torch.float64)
        result = gaussian_axes(field, 1.2, (0, 1))
        gradient, = torch.autograd.grad((result * cotangent).sum(), field)
        expected = gaussian_filter(cotangent.numpy(), 1.2)
        np.testing.assert_allclose(gradient.numpy(), expected, atol=2e-15, rtol=2e-13)
        torch.testing.assert_close(field.detach(), original, atol=0, rtol=0)

    def test_directional_derivative_including_channel_mixing(self):
        generator = torch.Generator().manual_seed(94)
        field = torch.randn((1, 3, 4, 5, 6), generator=generator, dtype=torch.float64, requires_grad=True)
        direction = torch.randn(field.shape, generator=generator, dtype=torch.float64)
        output = smooth_gradient(field, 1.2)
        gradient, = torch.autograd.grad(output.square().mean(), field)
        epsilon = 1e-5
        positive = smooth_gradient(field.detach() + epsilon * direction, 1.2).square().mean()
        negative = smooth_gradient(field.detach() - epsilon * direction, 1.2).square().mean()
        torch.testing.assert_close((gradient * direction).sum(), (positive - negative) / (2 * epsilon), atol=1e-11, rtol=1e-8)

    def test_invalid_inputs_are_rejected(self):
        field = torch.ones((1, 1, 4, 5, 6))
        for invalid in (field.to(torch.float16), field[..., :0], torch.full_like(field, float('nan'))):
            with self.assertRaises(ValueError):
                smooth_gradient(invalid, 1.2)
        for sigma in (float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                smooth_gradient(field, sigma)
        for axes in ((0, 0), (5,), (-1,), (True,)):
            with self.assertRaises(ValueError):
                gaussian_axes(field, 1.2, axes)
        with self.assertRaises(ValueError):
            smooth_masks(field, 1.2)

    def test_core_imports_no_other_numerical_framework(self):
        tree = ast.parse(source_file('tnst_public_smooth.py').read_text())
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.add((node.module or '').split('.')[0])
        self.assertLessEqual(modules, {'torch', 'math', '__future__'})


if __name__ == '__main__':
    unittest.main()
