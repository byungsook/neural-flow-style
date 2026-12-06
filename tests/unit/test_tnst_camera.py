from itertools import product
import unittest
from unittest import mock

import numpy as np
from scipy import ndimage
import torch

from neural_flow_style.validation.camera import LIMITS, measure, reference_coordinates, reference_image, reference_matrix, reference_sample
from neural_flow_style.optimization.operations import evaluation_views, render, rotate_public
from neural_flow_style.recipes.catalog import load_catalog, resolve_example


class CameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_rotation_matrix_composition_in_storage_not_physical_axes(self):
        for view in ((5., 10.), (90., 0.), (0., 95.)):
            pitch, yaw = np.deg2rad(view)
            pitch_matrix = np.array([[np.cos(pitch), -np.sin(pitch), 0], [np.sin(pitch), np.cos(pitch), 0], [0, 0, 1]])
            yaw_matrix = np.array([[np.cos(yaw), 0, -np.sin(yaw)], [0, 1, 0], [np.sin(yaw), 0, np.cos(yaw)]])
            np.testing.assert_allclose(reference_matrix(view), yaw_matrix @ pitch_matrix, atol=1e-15)
        np.testing.assert_allclose(reference_matrix((90., 0.)) @ [1, 0, 0], [0, 1, 0], atol=1e-15)

    def test_all_catalog_evaluation_views_match_independent_scipy(self):
        angles = {tuple(view) for entry in load_catalog()['examples']
                  for view in evaluation_views(resolve_example(entry['name'])['parameters'])}
        field = np.random.RandomState(18).uniform(.1, 1., (5, 7, 9))
        tensor = torch.from_numpy(field)[None, None]
        extent = (np.asarray(field.shape) - 1).reshape(3, 1, 1, 1)
        self.assertGreaterEqual(len(angles), 27)
        for view in sorted(angles):
            with self.subTest(view=view):
                coordinates = reference_coordinates(field.shape, view)
                expected = ndimage.map_coordinates(field, (coordinates + 1) * extent / 2, order=1,
                                                   mode='nearest', prefilter=False)
                direct, _ = reference_sample(field, coordinates)
                np.testing.assert_allclose(direct, expected, atol=3e-14, rtol=3e-14)
                np.testing.assert_allclose(rotate_public(tensor, *view)[0, 0].numpy(), expected, atol=3e-14, rtol=3e-14)

    def test_source_border_weights_and_adjoint(self):
        field = np.random.RandomState(71).normal(size=(3, 4, 5))
        coordinates = reference_coordinates(field.shape, (34., -65.)) * 2
        dual = np.random.RandomState(72).normal(size=field.shape)
        result, adjoint = reference_sample(field, coordinates, dual)
        self.assertAlmostEqual(float((result * dual).sum()), float((field * adjoint).sum()), places=12)
        constant, _ = reference_sample(np.ones_like(field), coordinates)
        np.testing.assert_allclose(constant, 1, atol=1e-13, rtol=1e-13)

    def test_bincount_adjoint_matches_dense_interpolation_transpose(self):
        shape = (2, 3, 4)
        coordinates = reference_coordinates(shape, (13., 47.))
        columns = []
        for index in product(*(range(size) for size in shape)):
            field = np.zeros(shape)
            field[index] = 1
            columns.append(reference_sample(field, coordinates)[0].ravel())
        matrix = np.stack(columns, axis=1)
        dual = np.random.RandomState(730).normal(size=shape)
        _, adjoint = reference_sample(np.zeros(shape), coordinates, dual)
        np.testing.assert_allclose(adjoint.ravel(), matrix.T @ dual.ravel(), atol=2e-15, rtol=2e-14)

    def test_current_camera_does_not_call_grid_sample(self):
        field = torch.arange(60, dtype=torch.float64).reshape(1, 1, 3, 4, 5) / 60
        with mock.patch('torch.nn.functional.grid_sample', side_effect=AssertionError('Unexpected grid_sample')):
            self.assertTrue(torch.isfinite(rotate_public(field, 5, 10)).all())
            self.assertTrue(torch.isfinite(render(field, .1, [5, 10])).all())

    def test_camera_and_renderer_gradcheck(self):
        generator = torch.Generator().manual_seed(159)
        field = torch.rand((1, 1, 2, 3, 4), dtype=torch.float64, generator=generator).add(.1).requires_grad_(True)
        self.assertTrue(torch.autograd.gradcheck(lambda values: rotate_public(values, 12.5, -6.75), (field,)))
        self.assertTrue(torch.autograd.gradcheck(lambda values: render(values, .1, [12.5, -6.75]), (field,)))

    def test_float32_measurement_includes_independent_vjp_image_and_repeat_gates(self):
        field = np.random.RandomState(115).uniform(.1, 1., (7, 9, 11)).astype(np.float32)
        dual = np.random.RandomState(116).normal(size=field.shape).astype(np.float32)
        arrays, result = measure(field, (5., 10.), .1, dual)
        self.assertTrue(result['passed'])
        self.assertTrue(result['exact_repeats'])
        self.assertEqual(set(result['metrics']), {'rotation', 'gradient', 'image'})
        self.assertEqual(arrays['gradient'].shape, field.shape)
        self.assertEqual(LIMITS, {'relative_l2': 2e-5, 'relative_max': 1e-4})

    def test_empty_volume_guard_is_explicit_not_historical_equivalence(self):
        field = np.zeros((3, 4, 5))
        with self.assertRaisesRegex(ValueError, 'undefined'):
            reference_image(field, .1)
        self.assertEqual(torch.count_nonzero(render(torch.from_numpy(field)[None, None], .1)).item(), 0)

    def test_invalid_oracle_inputs_reject(self):
        for view in ((0.,), (float('nan'), 0.)):
            with self.assertRaises(ValueError):
                reference_matrix(view)
        with self.assertRaises(ValueError):
            reference_coordinates((2, 0, 3), (0., 0.))
        with self.assertRaises(ValueError):
            reference_sample(np.zeros((2, 3, 4)), np.zeros((2, 2, 3, 4)))
        with self.assertRaises(ValueError):
            reference_sample(np.zeros((2, 3, 4)), np.zeros((3, 2, 3, 4)), np.zeros((3, 4)))


if __name__ == '__main__':
    unittest.main()
