import unittest
from unittest import mock

import numpy as np
import torch

from neural_flow_style.validation.camera import reference_coordinates, reference_matrix, reference_sample
from neural_flow_style.optimization.operations import evaluation_views
from neural_flow_style.recipes.catalog import load_catalog, resolve_example
from neural_flow_style.rendering.source_camera import rotate, rotation_matrix
from neural_flow_style.transport.source_transport import normalized_grid, sample


class PublicCameraTests(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(207)

    def test_matrix_composes_in_float64_before_the_float32_feed(self):
        for view in ((0., 0.), (5., 10.), (88.75, -7.25), (13.137, -61.419)):
            for dtype, numpy_dtype in ((torch.float32, np.float32), (torch.float64, np.float64)):
                with self.subTest(view=view, dtype=dtype):
                    matrix = rotation_matrix(*view, dtype=dtype)
                    self.assertEqual(matrix.shape, (3, 3))
                    self.assertEqual(matrix.dtype, dtype)
                    np.testing.assert_array_equal(matrix.numpy(), reference_matrix(view, numpy_dtype))

    def test_all_catalog_views_against_independent_float64_stencil(self):
        field = torch.rand((1, 1, 5, 7, 9), dtype=torch.float64, generator=self.generator)
        views = {tuple(view) for entry in load_catalog()['examples']
                 for view in evaluation_views(resolve_example(entry['name'])['parameters'])}
        self.assertGreaterEqual(len(views), 27)
        for view in sorted(views):
            with self.subTest(view=view):
                expected, _ = reference_sample(field[0, 0].numpy(), reference_coordinates((5, 7, 9), view))
                np.testing.assert_allclose(rotate(field, *view)[0, 0].numpy(), expected, atol=3e-14, rtol=3e-14)

    def test_float32_uses_direct_storage_matrix_grid_and_source_sampler(self):
        field = torch.rand((1, 1, 7, 9, 11), dtype=torch.float32, generator=self.generator)
        matrix = rotation_matrix(31.25, -47.5)
        storage = normalized_grid(field).flip(-1).reshape(-1, 3).T
        expected_coordinates = (matrix @ storage).reshape(3, 7, 9, 11).numpy()
        expected, _ = reference_sample(field[0, 0].numpy(), expected_coordinates)
        with mock.patch('neural_flow_style.rendering.source_camera.sample', wraps=sample) as sampled:
            actual = rotate(field, 31.25, -47.5)
        sampled.assert_called_once()
        coordinates = sampled.call_args.args[1]
        np.testing.assert_array_equal(coordinates[0].flip(-1).movedim(-1, 0).numpy(), expected_coordinates)
        self.assertGreater(float(coordinates.abs().max()), 1.)
        np.testing.assert_array_equal(actual[0, 0].numpy(), expected)

    def test_camera_input_adjoint_matches_independent_bincount(self):
        field = torch.randn((1, 1, 3, 4, 5), dtype=torch.float64, generator=self.generator, requires_grad=True)
        cotangent = torch.randn(field.shape, dtype=field.dtype, generator=self.generator)
        actual, = torch.autograd.grad((rotate(field, 23., -57.) * cotangent).sum(), field)
        _, expected = reference_sample(field.detach()[0, 0].numpy(),
                                       reference_coordinates((3, 4, 5), (23., -57.)), cotangent[0, 0].numpy())
        np.testing.assert_allclose(actual[0, 0].numpy(), expected, atol=3e-14, rtol=3e-14)

    def test_camera_gradcheck_and_repeat(self):
        field = torch.rand((1, 1, 2, 3, 4), dtype=torch.float64, generator=self.generator, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda density: rotate(density, 12.5, -6.75), (field,)))
        first = rotate(field, 12.5, -6.75)
        second = rotate(field, 12.5, -6.75)
        self.assertTrue(torch.equal(first, second))

    def test_no_displacement_sampler_or_grid_sample(self):
        field = torch.rand((1, 1, 3, 4, 5), dtype=torch.float64, generator=self.generator)
        with mock.patch('neural_flow_style.transport.primitives.advect', side_effect=AssertionError('Displacement path used')):
            with mock.patch('torch.nn.functional.grid_sample', side_effect=AssertionError('Grid-sample path used')):
                self.assertTrue(torch.isfinite(rotate(field, 5., 10.)).all())

    def test_multiple_signed_channels_and_singleton_axes_are_preserved(self):
        for shape in ((1, 3, 3, 4, 5), (1, 3, 1, 4, 5), (1, 3, 1, 1, 1)):
            field = torch.randn(shape, dtype=torch.float64, generator=self.generator)
            actual = rotate(field, 33., -71.)
            self.assertEqual(actual.shape, shape)
            for channel in range(3):
                expected, _ = reference_sample(field[0, channel].numpy(), reference_coordinates(shape[2:], (33., -71.)))
                np.testing.assert_allclose(actual[0, channel].numpy(), expected, atol=3e-14, rtol=3e-14)
        self.assertTrue(torch.equal(rotate(-torch.ones((1, 1, 1, 1, 1)), 0., 0.), -torch.ones((1, 1, 1, 1, 1))))

    def test_rejects_invalid_angles_and_field_contracts(self):
        for view in ((float('nan'), 0.), (0., float('inf')), (True, 0.), ('5', 10.), ([0.], 0.)):
            with self.subTest(view=view), self.assertRaises(ValueError):
                rotation_matrix(*view)
        with self.assertRaises(ValueError):
            rotation_matrix(0., 0., dtype=torch.float16)
        for field in (torch.zeros((2, 1, 3, 4, 5)), torch.zeros((1, 1, 3, 4)),
                      torch.zeros((1, 1, 3, 4, 5), dtype=torch.int64), torch.full((1, 1, 3, 4, 5), float('nan'))):
            with self.subTest(shape=field.shape, dtype=field.dtype), self.assertRaises(ValueError):
                rotate(field, 0., 0.)


if __name__ == '__main__':
    unittest.main()
