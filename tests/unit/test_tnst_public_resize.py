import unittest
from pathlib import Path
import tempfile
from unittest import mock

import numpy as np
from scipy import ndimage
import torch
from PIL import Image

from neural_flow_style.validation.public_resize import resize_oracle
from neural_flow_style.features.resize import antialias, cubic_matrix, interpolate_cubic, resize, resize_volume


class SourceResizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(8)

    def test_oracle_covers_cubic_images_and_spline_volumes(self):
        random_state = np.random.RandomState(150)
        for original, target in (((5, 7), (9, 4)), ((9, 8, 3), (4, 5)), ((5, 7, 6), (3, 4, 2)),
                                 ((3, 4, 2), (6, 9, 5)), ((4, 5, 6), (7, 3, 6)), ((5, 7, 6, 3), (3, 4, 2))):
            values = random_state.uniform(-.7, .9, original).astype(np.float32)
            with self.subTest(original=original, target=target):
                actual = resize(torch.from_numpy(values), target).numpy()
                expected = resize_oracle(values, target)
                np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=2e-6)
                self.assertEqual(actual.dtype, np.float32)

    def test_spline_matrix_matches_independent_recursive_prefilter(self):
        generator = np.random.RandomState(920)
        for original, target in ((1, 5), (2, 7), (5, 2), (6, 11), (9, 9)):
            values = generator.normal(size=original)
            coordinates = original / target * (np.arange(target) + .5) - .5
            expected = ndimage.map_coordinates(values, [coordinates], order=3, mode='mirror', prefilter=True)
            matrix = cubic_matrix(original, target, torch.device('cpu'), spline=True)
            np.testing.assert_allclose((matrix @ torch.from_numpy(values)).numpy(), expected, atol=2e-14, rtol=2e-14)

    def test_singleton_axes_and_identity(self):
        for shape, target in (((1, 1), (4, 7)), ((1, 5, 1), (3, 2, 4)), ((2, 1, 3), (5, 4, 1))):
            values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) / 10
            np.testing.assert_allclose(resize(torch.from_numpy(values), target).numpy(), resize_oracle(values, target), atol=1e-7, rtol=2e-6)
        values = torch.rand(4, 5, 6)
        torch.testing.assert_close(resize(values, tuple(values.shape)), values, atol=1e-7, rtol=1e-6)

    def test_antialias_is_whole_sample_mirror_not_half_sample_reflection(self):
        values = np.zeros((17, 13), dtype=np.float32)
        values[0, 0] = 1
        target = (4, 5)
        sigma = (np.asarray(values.shape) / target - 1) / 2
        actual = antialias(torch.from_numpy(values), target).numpy()
        expected = ndimage.gaussian_filter(values, sigma, mode='mirror')
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=2e-6)
        self.assertGreater(np.linalg.norm(actual - ndimage.gaussian_filter(values, sigma, mode='reflect')), .01)

    def test_global_range_normalization_per_channel_clipping_and_float32(self):
        values = np.random.RandomState(45).normal(size=(5, 7, 6, 3)).astype(np.float32)
        values[..., 0] -= 6
        values[..., 1] += 15
        values[..., 2] *= 3
        before = values.copy()
        actual = resize(torch.from_numpy(values), (3, 4, 2)).numpy()
        np.testing.assert_allclose(actual, resize_oracle(values, (3, 4, 2)), atol=3e-6, rtol=2e-6)
        np.testing.assert_array_equal(values, before)
        self.assertLess(float(actual[..., 0].max()), -2)
        self.assertGreater(float(actual[..., 1].min()), 10)
        self.assertEqual(actual.dtype, np.float32)

    def test_style_range_is_restored_before_network_scaling(self):
        values = np.random.RandomState(83).uniform(30, 220, (11, 13, 3)).astype(np.float32)
        actual = resize(torch.from_numpy(values), (8, 6)).numpy()
        np.testing.assert_allclose(actual, resize_oracle(values, (8, 6)), atol=3e-5, rtol=2e-6)
        self.assertGreater(float(actual.min()), 1)

    def test_runner_crops_style_once_to_native_not_octave_aspect(self):
        from neural_flow_style.features.export import digest
        from neural_flow_style.optimization.torch import style_image
        from neural_flow_style.transport.profiles import CUBIC_PROFILE

        values = np.random.RandomState(419).randint(0, 256, (11, 17, 3)).astype(np.uint8)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.fromarray(values).save(root / 'style.png')
            parameters = {'w_style': 1., 'style_target': 'style.png'}
            with mock.patch('neural_flow_style.optimization.operations.STYLE_SHA256', {'style.png': digest(root / 'style.png')}):
                actual = style_image(root, parameters, (3, 5, 3), 'cpu', CUBIC_PROFILE, (6, 8, 6))
                cropped = values[:, 4:12].astype(np.float32)
                expected = resize_oracle(cropped, (5, 3)).transpose(2, 0, 1)[None] / 255
                np.testing.assert_allclose(actual.numpy(), expected, atol=1e-7, rtol=2e-6)
                with self.assertRaises(ValueError):
                    style_image(root, parameters, (3, 5, 3), 'cpu', CUBIC_PROFILE)

    def test_layout_adapter_matches_dhwc_and_preserves_input(self):
        field = torch.rand(1, 3, 5, 7, 6)
        before = field.clone()
        expected = resize(field[0].movedim(0, -1), (3, 4, 2, 3)).movedim(-1, 0)[None]
        torch.testing.assert_close(resize_volume(field, (3, 4, 2)), expected, rtol=0, atol=0)
        torch.testing.assert_close(field, before, rtol=0, atol=0)

    def test_interpolation_gradient_and_dense_adjoint(self):
        generator = torch.Generator().manual_seed(87)
        for shape, target in (((3, 4), (5, 6)), ((3, 4, 5), (4, 5, 6))):
            values = torch.randn(shape, generator=generator, dtype=torch.float64, requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(lambda field: interpolate_cubic(field, target), (values,)))
            output = interpolate_cubic(values, target)
            dual = torch.randn(output.shape, generator=generator, dtype=torch.float64)
            derivative, = torch.autograd.grad((output * dual).sum(), values)
            torch.testing.assert_close((values * derivative).sum(), (output * dual).sum(), atol=1e-12, rtol=1e-12)

    def test_catmull_rom_is_not_torch_bicubic_or_cubic_bspline(self):
        values = torch.zeros(7, 9, dtype=torch.float64)
        values[3, 4] = 1
        actual = interpolate_cubic(values, (13, 17))
        generic = torch.nn.functional.interpolate(values[None, None], (13, 17), mode='bicubic', align_corners=False)[0, 0]
        self.assertGreater(float((actual - generic).abs().max()), .01)
        spline = cubic_matrix(7, 13, values.device, spline=True) @ values @ cubic_matrix(9, 17, values.device, spline=True).T
        self.assertGreater(float((actual - spline).abs().max()), .01)

    def test_invalid_inputs_and_undefined_constant_normalization(self):
        for values, shape in ((torch.ones(3), (4,)), (torch.ones(2, 3), (0, 2)),
                              (torch.ones(2, 3, dtype=torch.int64), (4, 5)), (torch.full((2, 3), float('nan')), (4, 5)),
                              (torch.ones(2, 3, 4, 5), (3, 4)), (torch.full((2, 3), 2.), (4, 5))):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                resize(values, shape)
        torch.testing.assert_close(resize(torch.zeros(2, 3), (4, 5)), torch.zeros(4, 5), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
