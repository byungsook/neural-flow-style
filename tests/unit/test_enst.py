import unittest
from unittest.mock import patch

import torch

from neural_flow_style.optimization.enst import (
    ema_step, limit_displacement, linear_transport, modulate_density, sweep_indices,
)
from neural_flow_style.optimization.enst_network import ENSTNetwork


class ENSTTests(unittest.TestCase):
    def test_smooth_density_head_preserves_bounds_and_true_gradient_beyond_old_clip_limits(self):
        source = torch.ones((1, 1, 8, 8, 8), dtype=torch.float64)
        network = ENSTNetwork(widths=(2, 3)).double()
        for value in (-1000., -4., 0., 4., 1000.):
            with torch.no_grad():
                network.head.bias.fill_(value)
            control = network(source)
            self.assertTrue(bool((control > 0).all()) and bool((control < 2).all()))
            derivative = torch.autograd.grad(control.mean(), network.head.bias)[0]
            expected = torch.tensor([2 / (torch.pi * (1 + value * value))], dtype=torch.float64)
            torch.testing.assert_close(derivative, expected, rtol=3e-13, atol=1e-15)
            self.assertGreater(float(derivative), 0)
        self.assertEqual(network.configuration()['density_head'], 'atan')

    def fixture(self):
        z, y, x = torch.meshgrid(*(torch.arange(n, dtype=torch.float64) for n in (4, 5, 6)), indexing='ij')
        field = (2 * x + 3 * y + 5 * z)[None, None]
        motion = torch.zeros((1, 3, 4, 5, 6), dtype=torch.float64)
        return field, motion

    @staticmethod
    def identity_fixture(dtype):
        field = torch.arange(420, dtype=dtype).reshape(1, 1, 6, 7, 10).remainder(31) / 31
        field[..., 1:4, 2:5, 3:7] = 0
        return field, torch.zeros((1, 3, 6, 7, 10), dtype=dtype)

    def test_zero_transport_preserves_values_and_vacuum_exactly(self):
        for dtype in (torch.float32, torch.float64):
            field, motion = self.identity_fixture(dtype)
            self.assertTrue(torch.equal(linear_transport(field, motion), field))

    def test_integer_transport_has_no_spurious_neighbor_mixing(self):
        for dtype in (torch.float32, torch.float64):
            field, motion = self.identity_fixture(dtype)
            motion[:, 0], motion[:, 1] = 1, -1
            expected = field.index_select(-1, (torch.arange(10) + 1).clamp_max(9))
            expected = expected.index_select(-2, (torch.arange(7) - 1).clamp_min(0))
            self.assertTrue(torch.equal(linear_transport(field, motion), expected))

    def test_zero_transport_source_gradient_is_exact_identity(self):
        for dtype in (torch.float32, torch.float64):
            field, motion = self.identity_fixture(dtype)
            field.requires_grad_()
            weights = (torch.arange(field.numel(), dtype=dtype).remainder(7) + 1).reshape_as(field)
            gradient, = torch.autograd.grad((linear_transport(field, motion) * weights).sum(), field)
            self.assertTrue(torch.equal(gradient, weights))

    def test_linear_mapping_sign_axes_units_and_border_against_affine_solution(self):
        field, motion = self.fixture()
        motion[:, 0] = .3
        motion[:, 1] = -.2
        motion[:, 2] = .4
        z, y, x = torch.meshgrid(*(torch.arange(n, dtype=torch.float64) for n in (4, 5, 6)), indexing='ij')
        expected = (2 * (x + .3).clamp(0, 5) + 3 * (y - .2).clamp(0, 4) + 5 * (z + .4).clamp(0, 3))[None, None]
        torch.testing.assert_close(linear_transport(field, motion), expected, atol=3e-14, rtol=0)

    def test_mapping_source_and_control_gradients_against_independent_finite_differences(self):
        torch.manual_seed(819)
        field = torch.rand((1, 1, 3, 4, 5), dtype=torch.float64, requires_grad=True)
        control = (torch.rand((1, 3, 3, 4, 5), dtype=torch.float64) * .2 + .23).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(linear_transport, (field, control), eps=1e-6,
                                                atol=2e-6, rtol=2e-5, fast_mode=True))

    def test_limit_is_vector_norm_preserves_direction_and_handles_zero(self):
        _, control = self.fixture()
        control[:, 0], control[:, 1] = 3, 4
        control[:, :, 0] = 0
        limited = limit_displacement(control, 2)
        torch.testing.assert_close(limited, control * .4, atol=0, rtol=1e-15)
        self.assertLessEqual(float(torch.linalg.vector_norm(limited, dim=1).max()), 2)
        torch.testing.assert_close(limit_displacement(control, 0), torch.zeros_like(control))

    def test_density_multiplication_preserves_vacuum_clamps_and_has_correct_derivative(self):
        field, _ = self.fixture()
        scale = torch.full_like(field, 1.2, requires_grad=True)
        result = modulate_density(field, scale, minimum=.1, maximum=1.5)
        torch.testing.assert_close(result, field * 1.2)
        torch.testing.assert_close(torch.autograd.grad(result.sum(), scale)[0], field)
        self.assertEqual(float(result[0, 0, 0, 0, 0]), 0)
        torch.testing.assert_close(modulate_density(field, scale * 10, maximum=1.5), field * 1.5)

    def test_ema_neighbor_weight_and_forward_motion_against_affine_solution(self):
        previous, motion = self.fixture()
        current = previous + 10
        motion[:, 0] = .4
        expected = current[..., 1:-1] * .7 + (previous[..., 1:-1] - .8) * .3
        actual = ema_step(current, previous, motion, alpha=.3)
        torch.testing.assert_close(actual[..., 1:-1], expected, atol=1e-14, rtol=0)

    def test_reverse_ema_uses_negated_interval_motion(self):
        previous, motion = self.fixture()
        motion[:, 0] = .4
        actual = ema_step(previous, previous, motion, alpha=1, reverse=True)
        torch.testing.assert_close(actual[..., 1:-1], previous[..., 1:-1] + .8, atol=1e-14, rtol=0)

    def test_endpoint_and_zero_alpha_do_not_alias_state(self):
        field, motion = self.fixture()
        for result in (ema_step(field, None, None, alpha=.5), ema_step(field, field + 1, motion, alpha=0)):
            torch.testing.assert_close(result, field)
            self.assertNotEqual(result.data_ptr(), field.data_ptr())

    def test_ema_uses_one_alignment_and_previously_accumulated_neighbor(self):
        field, motion = self.fixture()
        states = [field * 0, field * 0 + 2, field * 0 + 4]
        from neural_flow_style.transport.primitives import advect
        with patch('neural_flow_style.optimization.enst.advect', wraps=advect) as alignment:
            for index in sweep_indices(3, 0):
                states[index] = ema_step(states[index], states[index - 1] if index else None,
                                         motion if index else None, alpha=.5)
            self.assertEqual(alignment.call_count, 2)
        torch.testing.assert_close(states[2], torch.full_like(field, 2.5))
        self.assertEqual(list(sweep_indices(3, 1)), [2, 1, 0])
        self.assertEqual(list(sweep_indices(3, 2)), [0, 1, 2])

    def test_invalid_shapes_nonfinite_bounds_and_unpaired_endpoint_fail(self):
        field, motion = self.fixture()
        for action in (lambda: linear_transport(field, motion[..., :-1]),
                       lambda: linear_transport(field.float(), motion),
                       lambda: limit_displacement(motion + float('nan'), 2),
                       lambda: limit_displacement(motion, -1),
                       lambda: modulate_density(-field, torch.ones_like(field)),
                       lambda: modulate_density(field, torch.ones_like(field), minimum=2, maximum=1),
                       lambda: ema_step(field, None, motion, alpha=.5),
                       lambda: ema_step(field, field, motion, alpha=float('nan')),
                       lambda: sweep_indices(0, 1), lambda: sweep_indices(3, True)):
            with self.assertRaises(ValueError):
                action()

    def test_network_has_specified_kernels_strides_and_nine_convolutions(self):
        model = ENSTNetwork(widths=(2, 4))
        convolutions = [module for module in model.modules() if isinstance(module, torch.nn.Conv3d)]
        self.assertEqual(len(convolutions), 9)
        self.assertEqual([module.kernel_size for module in convolutions], [(5, 5, 5)] + [(3, 3, 3)] * 8)
        self.assertEqual([module.stride for module in convolutions], [(2, 2, 2)] * 2 + [(1, 1, 1)] * 7)

    def test_network_neutral_output_keeps_odd_rectangular_grid_and_both_modes(self):
        density = torch.rand((1, 1, 7, 9, 11))
        density[..., :2, :2, :2] = 0
        for mode, channels in (('density', 1), ('displacement', 3)):
            model = ENSTNetwork(mode=mode, widths=(2, 4))
            self.assertEqual(tuple(model(density).shape), (1, channels, 7, 9, 11))
            torch.testing.assert_close(model.stylize(density), density, atol=4e-7, rtol=1e-6)
            self.assertEqual(model.configuration()['activation'], 'LeakyReLU-0.01')

    def test_network_learns_density_with_frozen_empty_source_voxels(self):
        torch.manual_seed(822)
        density = torch.rand((1, 1, 8, 9, 10)) * .8
        density[..., 0, :, :] = 0
        model = ENSTNetwork(widths=(2, 4))
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        target = density * 1.3
        before = float((model.stylize(density) - target).square().mean().detach())
        for _ in range(3):
            optimizer.zero_grad()
            loss = (model.stylize(density) - target).square().mean()
            loss.backward()
            self.assertTrue(torch.isfinite(model.head.weight.grad).all())
            optimizer.step()
        final = model.stylize(density)
        self.assertLess(float((final - target).square().mean().detach()), before)
        torch.testing.assert_close(final[..., 0, :, :], torch.zeros_like(final[..., 0, :, :]))

    def test_neutral_displacement_head_has_finite_nonzero_gradients(self):
        torch.manual_seed(823)
        density = torch.rand((1, 1, 7, 9, 11))
        model = ENSTNetwork(mode='displacement', widths=(2, 4))
        loss = (model.stylize(density) - density.roll(1, dims=-1)).square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(model.head.weight.grad).all())
        self.assertGreater(float(model.head.weight.grad.abs().sum()), 0)

    def test_displacement_logits_use_declared_cell_units_and_euclidean_bound(self):
        model = ENSTNetwork(mode='displacement', maximum_cells=16., widths=(2, 4))
        with torch.no_grad():
            model.head.bias.copy_(torch.tensor([.03, .04, 0.]))
        density = torch.rand((1, 1, 7, 9, 11))
        control = model(density)
        expected = torch.tensor([.48, .64, 0.])[None, :, None, None, None].expand_as(control)
        torch.testing.assert_close(control, expected)
        with torch.no_grad():
            model.head.bias.copy_(torch.tensor([3., 4., 0.]))
        limited = model(density)
        expected = torch.tensor([9.6, 12.8, 0.])[None, :, None, None, None].expand_as(limited)
        torch.testing.assert_close(limited, expected)

    def test_smooth_displacement_retains_radial_gradient_beyond_the_hard_cap(self):
        model = ENSTNetwork(mode='displacement', maximum_cells=4., widths=(2, 3),
                            displacement_head='smooth').double()
        source = torch.ones((1, 1, 8, 8, 8), dtype=torch.float64)
        bias = torch.tensor([3., 4., 0.], dtype=torch.float64)
        direction = bias / 5
        with torch.no_grad():
            model.head.bias.copy_(bias)
        control = model(source)[0, :, 4, 4, 4]
        torch.testing.assert_close(control / control.norm(), direction, rtol=1e-14, atol=1e-14)
        self.assertLess(float(control.detach().norm()), 4.)
        derivative, = torch.autograd.grad(control @ direction, model.head.bias)
        radial_derivative = derivative @ direction
        epsilon = 1e-4
        with torch.no_grad():
            model.head.bias.copy_(bias + epsilon * direction)
            plus = model(source)[0, :, 4, 4, 4] @ direction
            model.head.bias.copy_(bias - epsilon * direction)
            minus = model(source)[0, :, 4, 4, 4] @ direction
            model.head.bias.copy_(bias)
        torch.testing.assert_close(radial_derivative, (plus - minus) / (2 * epsilon), rtol=2e-8, atol=1e-10)
        self.assertGreater(float(radial_derivative), 0.)
        self.assertEqual(model.configuration()['displacement_head_type'], 'smooth')

    def test_network_rejects_invalid_parameters_and_unnormalized_inputs(self):
        for parameters in ({'mode': 'arbitrary-style'}, {'widths': (0, 4)}, {'minimum': 1.5}, {'maximum_cells': 0},
                           {'displacement_head': 'unknown'}):
            with self.assertRaises(ValueError):
                ENSTNetwork(**parameters)
        with self.assertRaises(ValueError):
            ENSTNetwork(widths=(2, 4))(torch.full((1, 1, 3, 4, 5), 1.01))
