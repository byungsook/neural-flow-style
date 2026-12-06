import unittest
from unittest import mock

import numpy as np
import torch

from neural_flow_style.validation.camera import reference_coordinates, reference_image, reference_sample
from neural_flow_style.optimization.operations import evaluation_views
from neural_flow_style.recipes.catalog import load_catalog, resolve_example
from neural_flow_style.rendering.torch_volume import render as original_render
from neural_flow_style.transport.geometry import CONTRACT, render, rotate


class GeometryPrecisionCandidateTests(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(8307)

    def test_all_catalog_views_match_ideal_sampler_in_both_dtypes(self):
        views = {tuple(view) for entry in load_catalog()['examples']
                 for view in evaluation_views(resolve_example(entry['name'])['parameters'])}
        self.assertGreaterEqual(len(views), 27)
        for dtype, tolerance in ((torch.float32, 4e-7), (torch.float64, 3e-13)):
            field = torch.rand((1, 1, 5, 7, 9), dtype=dtype, generator=self.generator)
            for view in sorted(views):
                expected, _ = reference_sample(field[0, 0].numpy(), reference_coordinates((5, 7, 9), view))
                actual = rotate(field, *view)
                self.assertEqual(actual.dtype, dtype)
                np.testing.assert_allclose(actual[0, 0].numpy(), expected, atol=tolerance, rtol=tolerance)

    def test_signed_multichannel_singleton_and_boundary_samples(self):
        for shape in ((1, 3, 3, 4, 5), (1, 3, 1, 4, 5), (1, 3, 1, 1, 1)):
            field = torch.randn(shape, dtype=torch.float64, generator=self.generator)
            actual = rotate(field, 33., -71.)
            self.assertEqual(actual.shape, shape)
            for channel in range(3):
                expected, _ = reference_sample(field[0, channel].numpy(), reference_coordinates(shape[2:], (33., -71.)))
                np.testing.assert_allclose(actual[0, channel].numpy(), expected, atol=3e-13, rtol=3e-13)
        self.assertEqual(float(rotate(torch.tensor([[[[[-2.]]]]]), 70., 120.).item()), -2.)

    def test_adjoint_against_independent_bincount_in_both_dtypes(self):
        for dtype, tolerance in ((torch.float32, 2e-6), (torch.float64, 3e-13)):
            field = torch.randn((1, 1, 4, 5, 6), dtype=dtype, generator=self.generator, requires_grad=True)
            cotangent = torch.randn(field.shape, dtype=dtype, generator=self.generator)
            actual, = torch.autograd.grad((rotate(field, 23., -57.) * cotangent).sum(), field)
            _, expected = reference_sample(field.detach()[0, 0].numpy(), reference_coordinates((4, 5, 6), (23., -57.)),
                                           cotangent[0, 0].numpy())
            self.assertEqual(actual.dtype, dtype)
            np.testing.assert_allclose(actual[0, 0].numpy(), expected, atol=tolerance, rtol=tolerance)

    def test_renderer_against_full_ideal_chain(self):
        density = torch.randn((1, 1, 5, 7, 9), dtype=torch.float64, generator=self.generator)
        for view in ((0., 0.), (5., -10.), (0., 95.), (90., 0.), (95., 10.)):
            expected, _ = reference_sample(np.maximum(density[0, 0].numpy(), 0), reference_coordinates((5, 7, 9), view))
            for extinction in (.01, .1, 1.):
                film = render(density, extinction, view)[0, 0].numpy()
                np.testing.assert_allclose(film, reference_image(expected, extinction), atol=3e-13, rtol=3e-13)

    def test_gradcheck_and_exact_repeat(self):
        density = torch.rand((1, 1, 2, 3, 4), dtype=torch.float64, generator=self.generator, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda field: render(field, 1., (12.5, -6.75)), (density,)))
        self.assertTrue(torch.equal(render(density, 1., (12.5, -6.75)), render(density, 1., (12.5, -6.75))))

    def test_no_camera_matches_unmodified_source_renderer(self):
        density = torch.rand((1, 1, 5, 7, 9), dtype=torch.float32, generator=self.generator)
        original = density.clone()
        for extinction in (0., .01, .1, 1.):
            self.assertTrue(torch.equal(render(density, extinction), original_render(density, extinction)))
        self.assertTrue(torch.equal(density, original))
        self.assertTrue(torch.equal(render(torch.zeros_like(density), .1), torch.zeros((1, 3, 7, 9))))

    def test_precision_is_declared_and_grid_sample_not_used(self):
        self.assertFalse(CONTRACT['historical_rounding_equivalent'])
        self.assertIn('float64', CONTRACT['camera_coordinates'])
        self.assertIn('input dtype', CONTRACT['field_and_accumulation'])
        with mock.patch('torch.nn.functional.grid_sample', side_effect=AssertionError('Unexpected grid_sample')):
            actual = render(torch.ones((1, 1, 3, 4, 5)), .1, (33., -71.))
        self.assertEqual(actual.dtype, torch.float32)

    def test_invalid_inputs_rejected(self):
        valid = torch.ones((1, 1, 3, 4, 5))
        for field in (valid.repeat(2, 1, 1, 1, 1), valid.half(), valid[0], valid * float('nan')):
            with self.assertRaises(ValueError):
                rotate(field, 0., 0.)
        for angles in ((True, 0.), (float('nan'), 0.), (0., 'x')):
            with self.assertRaises(ValueError):
                rotate(valid, *angles)
        for extinction in (-1., True, float('nan')):
            with self.assertRaises(ValueError):
                render(valid, extinction)
        with self.assertRaises(ValueError):
            render(valid.repeat(1, 2, 1, 1, 1), .1)


if __name__ == '__main__':
    unittest.main()
