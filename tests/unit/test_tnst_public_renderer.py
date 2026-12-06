import unittest
from unittest import mock

import numpy as np
import torch

from neural_flow_style.validation.camera import reference_coordinates, reference_sample
from neural_flow_style.optimization.operations import evaluation_views
from neural_flow_style.recipes.catalog import load_catalog, resolve_example
from neural_flow_style.rendering.torch_volume import render


def reference_film(density, transmit, view=None):
    working = np.maximum(density, 0)
    if view is not None:
        working, _ = reference_sample(working, reference_coordinates(working.shape, view))
    depth_sum = np.zeros(working.shape[1:], dtype=np.float64)
    image = np.zeros_like(depth_sum)
    for plane in working[::-1]:
        depth_sum += plane
        image += plane * np.exp(-transmit * depth_sum)
    return image / max(float(image.max()), 1e-12)


class PublicRendererTests(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(317)

    def test_all_catalog_camera_extinction_pairs_against_independent_recurrence(self):
        density = torch.randn((1, 1, 5, 7, 9), generator=self.generator, dtype=torch.float64)
        pairs = {(tuple(view), parameters['transmit']) for entry in load_catalog()['examples']
                 for parameters in [resolve_example(entry['name'])['parameters']]
                 for view in evaluation_views(parameters)}
        self.assertGreaterEqual(len(pairs), 27)
        for view, transmit in sorted(pairs):
            with self.subTest(view=view, transmit=transmit):
                expected = reference_film(density[0, 0].numpy(), transmit, view)
                np.testing.assert_allclose(render(density, transmit, view)[0, 0].numpy(), expected,
                                           atol=3e-13, rtol=3e-13)

    def test_clamps_before_camera_without_clamping_its_output(self):
        density = torch.tensor([[[[[-2., 3.]]]]], dtype=torch.float64, requires_grad=True)
        with mock.patch('neural_flow_style.rendering.torch_volume.rotate', side_effect=lambda field, *view: field - 1.) as camera:
            image = render(density, 0., (5., 10.))
        torch.testing.assert_close(camera.call_args.args[0], density.clamp_min(0))
        torch.testing.assert_close(image[0, 0], torch.tensor([[-.5, 1.]], dtype=density.dtype))
        gradient, = torch.autograd.grad(image[0, 0, 0, 0], density)
        self.assertEqual(float(gradient[0, 0, 0, 0, 0]), 0.)

    def test_reverse_depth_includes_the_current_plane(self):
        density = torch.tensor([[[[[.2, .7]], [[.9, .1]]]]], dtype=torch.float64)
        transmit = .8
        first, last = density[0, 0, 0], density[0, 0, 1]
        expected = last * torch.exp(-transmit * last) + first * torch.exp(-transmit * (first + last))
        expected /= expected.max()
        torch.testing.assert_close(render(density, transmit)[0, 0], expected, atol=1e-14, rtol=1e-14)
        wrong_order = first * torch.exp(-transmit * first) + last * torch.exp(-transmit * (first + last))
        self.assertFalse(torch.allclose(expected, wrong_order / wrong_order.max()))

    def test_no_view_does_not_call_camera_and_zero_extinction_is_projection(self):
        density = torch.randn((1, 1, 4, 6, 5), generator=self.generator, dtype=torch.float64)
        expected = density.clamp_min(0).sum(2)
        expected /= expected.amax()
        with mock.patch('neural_flow_style.rendering.torch_volume.rotate', side_effect=AssertionError('Unexpected camera')):
            torch.testing.assert_close(render(density, 0.), expected.expand(-1, 3, -1, -1))

    def test_float32_contract_and_exact_repeat(self):
        density = torch.rand((1, 1, 4, 6, 5), generator=self.generator)
        first = render(density, .1, (5., 10.))
        self.assertEqual(first.dtype, density.dtype)
        self.assertEqual(first.device, density.device)
        self.assertEqual(first.shape, (1, 3, 6, 5))
        self.assertTrue(torch.equal(first[:, :1].expand_as(first), first))
        self.assertTrue(torch.equal(first, render(density, .1, (5., 10.))))
        self.assertEqual(float(first.amax()), 1.)

    def test_finite_vacuum_is_explicit_adaptation(self):
        for level in (0., -1.):
            density = torch.full((1, 1, 3, 4, 5), level, dtype=torch.float64, requires_grad=True)
            image = render(density, .1, (5., 10.))
            gradient, = torch.autograd.grad(image.sum(), density)
            self.assertTrue(torch.equal(image, torch.zeros_like(image)))
            self.assertTrue(torch.isfinite(gradient).all())
            if level < 0:
                self.assertTrue(torch.equal(gradient, torch.zeros_like(gradient)))
        density = torch.full((1, 1, 1, 1, 1), 1e-14, dtype=torch.float64)
        torch.testing.assert_close(render(density, 0.), torch.full((1, 3, 1, 1), .01, dtype=density.dtype))

    def test_signed_density_camera_and_normalization_gradcheck(self):
        density = (torch.rand((1, 1, 2, 3, 4), generator=self.generator, dtype=torch.float64) - .2).requires_grad_(True)
        self.assertTrue(torch.autograd.gradcheck(lambda field: render(field, .1, (12.5, -6.75)), (density,)))

    def test_normalization_vjp_includes_maximum_and_attenuation(self):
        density = torch.rand((1, 1, 4, 5, 6), generator=self.generator, dtype=torch.float64, requires_grad=True)
        cotangent = torch.randn((5, 6), generator=self.generator, dtype=torch.float64)
        transmit = .3
        gradient, = torch.autograd.grad((render(density, transmit)[0, 0] * cotangent).sum(), density)
        working = density.detach()[0, 0].numpy()[::-1]
        attenuation = np.exp(-transmit * np.cumsum(working, axis=0))
        contributions = working * attenuation
        image = contributions.sum(axis=0)
        image_gradient = cotangent.numpy() / image.max()
        maxima = image == image.max()
        image_gradient -= maxima * np.sum(cotangent.numpy() * image) / (image.max() ** 2 * maxima.sum())
        volume_gradient = (attenuation - transmit * np.cumsum(contributions[::-1], axis=0)[::-1]) * image_gradient
        np.testing.assert_allclose(gradient[0, 0].numpy(), volume_gradient[::-1], atol=3e-14, rtol=3e-14)

    def test_invalid_inputs_are_rejected(self):
        density = torch.ones((1, 1, 3, 4, 5))
        for transmit in (-1., float('nan'), float('inf'), True, np.bool_(False), '0.1', torch.tensor(.1)):
            with self.subTest(transmit=transmit), self.assertRaises(ValueError):
                render(density, transmit)
        for view in ([], [0.], [0., 0., 0.], '00', (True, 0.), (0., float('inf'))):
            with self.subTest(view=view), self.assertRaises(ValueError):
                render(density, .1, view)
        for field in (torch.ones((2, 1, 3, 4, 5)), torch.ones((1, 3, 3, 4, 5)), torch.ones((1, 3, 4, 5)),
                      density.to(torch.float16), density.to(torch.int64), torch.zeros((1, 1, 0, 4, 5)), density * float('nan')):
            with self.subTest(shape=field.shape, dtype=field.dtype), self.assertRaises(ValueError):
                render(field, .1)


if __name__ == '__main__':
    unittest.main()
