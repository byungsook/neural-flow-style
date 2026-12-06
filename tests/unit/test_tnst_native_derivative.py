import unittest

import torch

from neural_flow_style.diagnostics.native_derivative import decomposition


class NativeDerivativeLocalizationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def stages(self, nonlinear):
        potential = torch.tensor([2.], dtype=torch.float64, requires_grad=True)
        density = potential ** (3 if nonlinear == 'transport' else 1)
        image = density ** (3 if nonlinear == 'camera_renderer' else 1)
        loss = image.pow(3).sum() if nonlinear == 'neural' else image.sum()
        potential_gradient, density_gradient, image_gradient = torch.autograd.grad(loss, (potential, density, image))
        epsilon = .1
        pairs = []
        for sign in (1, -1):
            perturbed_density = (potential.detach() + sign * epsilon) ** (3 if nonlinear == 'transport' else 1)
            perturbed_image = perturbed_density ** (3 if nonlinear == 'camera_renderer' else 1)
            perturbed_loss = float(perturbed_image.pow(3).sum() if nonlinear == 'neural' else perturbed_image.sum())
            pairs.append((perturbed_loss, perturbed_density, perturbed_image))
        plus, minus = pairs
        return decomposition(float(potential_gradient.sum()), plus[0], minus[0], plus[1], minus[1],
                             plus[2], minus[2], density_gradient, image_gradient, epsilon)

    def test_linear_chain_has_no_component_discrepancy(self):
        result = self.stages('none')
        for name in ('transport', 'camera_renderer', 'neural', 'total'):
            self.assertAlmostEqual(result[name + '_residual'], 0., places=12)

    def test_transport_nonlinearity_is_localized(self):
        result = self.stages('transport')
        self.assertAlmostEqual(result['transport_residual'], .01, places=12)
        self.assertAlmostEqual(result['camera_renderer_residual'], 0., places=12)
        self.assertAlmostEqual(result['neural_residual'], 0., places=12)

    def test_camera_renderer_nonlinearity_is_localized(self):
        result = self.stages('camera_renderer')
        self.assertAlmostEqual(result['transport_residual'], 0., places=12)
        self.assertAlmostEqual(result['camera_renderer_residual'], .01, places=12)
        self.assertAlmostEqual(result['neural_residual'], 0., places=12)

    def test_neural_nonlinearity_is_localized_without_changing_gate(self):
        result = self.stages('neural')
        self.assertAlmostEqual(result['transport_residual'], 0., places=12)
        self.assertAlmostEqual(result['camera_renderer_residual'], 0., places=12)
        self.assertAlmostEqual(result['neural_residual'], .01, places=12)
        self.assertAlmostEqual(sum(result[name + '_residual'] for name in ('transport', 'camera_renderer', 'neural')),
                               result['total_residual'], places=12)
        self.assertEqual(result['original_allowed_error'], 1e-6 + 1e-4 * abs(result['numeric']))
        self.assertGreater(abs(result['total_residual']), result['original_allowed_error'])

    def test_intermediate_gradient_capture_preserves_full_gradient(self):
        potential = torch.tensor([.2, .4, .6], dtype=torch.float64, requires_grad=True)
        density = potential.square()
        image = density.pow(3)
        loss = image.square().sum()
        potential_gradient, density_gradient, image_gradient = torch.autograd.grad(loss, (potential, density, image), retain_graph=True)
        original_gradient, = torch.autograd.grad(loss, potential)
        torch.testing.assert_close(potential_gradient, original_gradient, rtol=0, atol=0)
        torch.testing.assert_close(density_gradient, 6 * density.pow(5))
        torch.testing.assert_close(image_gradient, 2 * image)

    def test_invalid_stage_data_is_rejected(self):
        values = torch.ones(2, dtype=torch.float64)
        for change in ('shape', 'dtype', 'nonfinite', 'epsilon', 'loss'):
            with self.subTest(change=change):
                arguments = [1., 2., 1., values, values, values, values, values, values, .1]
                if change == 'shape':
                    arguments[3] = values[:1]
                elif change == 'dtype':
                    arguments[5] = values.float()
                elif change == 'nonfinite':
                    arguments[8] = values * float('nan')
                elif change == 'epsilon':
                    arguments[9] = 0.
                else:
                    arguments[1] = float('inf')
                with self.assertRaises(ValueError):
                    decomposition(*arguments)


if __name__ == '__main__':
    unittest.main()
