import unittest

import torch
from torch.nn import functional as functional

from neural_flow_style.features.lnst import LNSTObjective, histogram_loss, particle_regularization, total_variation
from neural_flow_style.workflows.lnst import parser


class IdentityFeatures(torch.nn.Module):
    def forward(self, image, endpoints):
        return {endpoint: image for endpoint in endpoints}


class LNSTObjectiveTests(unittest.TestCase):
    def test_gram_normalizes_style_and_output_at_their_own_resolutions(self):
        target = torch.tensor([1., .5, .25], dtype=torch.float64)[None, :, None, None].expand(1, 3, 2, 2)
        objective = LNSTObjective(IdentityFeatures(), style_rgb=target,
                                 style_endpoints=('input',), layer_weights=(1.,))
        larger = target.repeat(1, 1, 3, 4)
        self.assertAlmostEqual(float(objective(larger)), 0, places=13)
        output = torch.tensor([.1, .2, .3], dtype=torch.float64)[None, :, None, None].expand(1, 3, 3, 4)
        a = output.flatten(2) @ output.flatten(2).transpose(1, 2) / (2 * 3 * 3 * 4)
        b = target.flatten(2) @ target.flatten(2).transpose(1, 2) / (2 * 3 * 2 * 2)
        self.assertAlmostEqual(float(objective(output)), float((a - b).square().sum()), places=13)

    def test_masked_gram_matches_independent_matrix_expression_and_has_gradient(self):
        target = torch.rand(1, 3, 4, 5, dtype=torch.float64)
        image = torch.rand(1, 3, 4, 5, dtype=torch.float64, requires_grad=True)
        mask = torch.rand(1, 1, 4, 5, dtype=torch.float64)
        objective = LNSTObjective(IdentityFeatures(), style_rgb=target, mask_style=True,
                                 style_endpoints=('input',), layer_weights=(1.,))
        x = (image * mask).flatten(2)
        a = x @ x.transpose(1, 2) / (2 * mask.sum() * 3)
        y = target.flatten(2)
        b = y @ y.transpose(1, 2) / (2 * 3 * 4 * 5)
        torch.testing.assert_close(objective(image, mask), (a - b).square().sum())
        objective(image, mask).backward()
        self.assertTrue(torch.isfinite(image.grad).all())
        with self.assertRaises(ValueError):
            objective(image)

    def test_mode_and_controls_are_explicit(self):
        args = parser().parse_args(['stylize', '--cache', 'cache', '--model', 'model', '--checks', 'checks',
                                   '--output', 'outputs/a', '--mode', 'position', '--appearance', 'liquid'])
        self.assertEqual(args.mode, 'position')
        self.assertEqual(args.appearance, 'liquid')

    def test_tv_uses_pixel_units_spatial_sum_and_batch_mean(self):
        image = torch.tensor([[[[1., 2.], [4., 8.]]], [[[2., 3.], [5., 9.]]]])
        self.assertEqual(float(total_variation(image)), 14.)

    def test_pressure_and_density_losses_match_independent_formulas(self):
        field = torch.tensor([0., .5, 1., 2.], dtype=torch.float64).reshape(1, 1, 1, 1, 4)
        attribute = torch.tensor([[-.2], [.3]], dtype=torch.float64, requires_grad=True)
        expected = 2 * (0. + .25 + 0. + 1.) / 4 + 3 * (.1 ** 2 - 1000 * __import__('math').log((.2 + 1e-6) * (.3 + 1e-6)))
        value = particle_regularization(field, attribute, pressure_weight=2, density_weight=3)
        self.assertAlmostEqual(float(value.detach()), expected, places=8)
        value.backward()
        self.assertTrue(torch.isfinite(attribute.grad).all())

    def test_histogram_derivative_between_bin_changes_and_mask_exclusion(self):
        source = torch.tensor([.15, .35, .55, .75], dtype=torch.float64).reshape(1, 1, 2, 2).requires_grad_()
        reference = torch.tensor([0., .333, .666, 1.], dtype=torch.float64).reshape(1, 1, 2, 2)
        self.assertTrue(torch.autograd.gradcheck(histogram_loss, (source, reference), fast_mode=True))
        mask = torch.tensor([1., 1., 0., 0.], dtype=torch.float64).reshape(1, 1, 2, 2)
        histogram_loss(source, reference, mask).backward()
        torch.testing.assert_close(source.grad[..., 1, :], torch.zeros_like(source.grad[..., 1, :]))

    def test_custom_reference_and_combined_objective_weights(self):
        target = torch.rand(1, 3, 4, 5, dtype=torch.float64)
        image = torch.rand_like(target)
        base = LNSTObjective(IdentityFeatures(), style_rgb=target, style_endpoints=('input',), layer_weights=(1.,))
        weighted = LNSTObjective(IdentityFeatures(), style_rgb=target, content_rgb=target, semantic_endpoint='input',
            style_endpoints=('input',), layer_weights=(1.,), style_weight=2., semantic_weight=3., tv_weight=.01)
        torch.testing.assert_close(weighted(image), 2 * base(image) + 3 * (image-target).square().mean() + .01 * total_variation(image*255))


if __name__ == '__main__':
    unittest.main()
