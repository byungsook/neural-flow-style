import unittest

import numpy as np
import torch

from neural_flow_style.diagnostics.gradient_aggregation import LIMITS, accumulate, pyramid_scales, update_comparison


class ViewGradientAggregationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_accumulation_preserves_source_sum_and_current_per_view_mean(self):
        values = [torch.full((1, 1, 3, 4, 5), value, dtype=torch.float64) for value in (1., -2., 4.)]
        total, mean = torch.zeros_like(values[0]), torch.zeros_like(values[0])
        for value in values:
            accumulate(total, mean, value, len(values))
        torch.testing.assert_close(total, torch.full_like(total, 3.))
        torch.testing.assert_close(mean, torch.ones_like(mean))

    def test_invalid_accumulation_rejected(self):
        values = torch.ones(2, 3)
        for derivative, count in ((values, 0), (values, True), (values.double(), 2), (values[:1], 2),
                                  (torch.full_like(values, float('nan')), 2)):
            with self.assertRaises(ValueError):
                accumulate(torch.zeros_like(values), torch.zeros_like(values), derivative, count)

    def test_scale_free_normalization_preserves_update_sign_and_mask(self):
        generator = torch.Generator().manual_seed(918)
        gradient = torch.randn((1, 1, 5, 7, 6), dtype=torch.float64, generator=generator)
        mask = torch.full_like(gradient, .25)
        parameters = {'g_sigma': 0., 'lap_n': 2, 'lr': .02, 'mask': True}
        arrays, report = update_comparison(gradient * 9, gradient, mask, parameters)
        self.assertTrue(report['update_within_limits'])
        self.assertTrue(report['current_update_exact_repeat'])
        self.assertFalse(any(entry['floor_active'] for entry in report['source_pyramid'] + report['current_pyramid']))
        self.assertLess(float((arrays['current_mean_update'] * gradient.numpy()).sum()), 0)

    def test_floor_breaks_scale_invariance_and_is_not_waived(self):
        gradient = torch.full((1, 1, 3, 4, 5), 1e-9, dtype=torch.float64)
        parameters = {'g_sigma': 0., 'lap_n': 0, 'lr': 1., 'mask': False}
        arrays, report = update_comparison(gradient * 9, gradient, torch.ones_like(gradient), parameters)
        self.assertFalse(report['update_within_limits'])
        self.assertTrue(report['source_pyramid'][0]['floor_active'])
        self.assertTrue(report['current_pyramid'][0]['floor_active'])
        np.testing.assert_allclose(arrays['source_sum_update'], arrays['current_mean_update'] * 9)

    def test_zero_gradients_remain_finite_and_exact(self):
        gradient = torch.zeros((1, 1, 5, 6, 7))
        parameters = {'g_sigma': 1., 'lap_n': 3, 'lr': .01, 'mask': True}
        arrays, report = update_comparison(gradient, gradient, torch.ones_like(gradient), parameters)
        self.assertTrue(report['update_within_limits'])
        self.assertTrue(all(entry['floor_active'] for entry in report['source_pyramid']))
        self.assertEqual(np.count_nonzero(arrays['source_sum_update']), 0)

    def test_pyramid_scales_cover_all_residuals_and_coarsest_field(self):
        scales = pyramid_scales(torch.ones(1, 1, 5, 7, 6), 3)
        self.assertEqual([entry['level'] for entry in scales], [0, 1, 2, 3])
        self.assertEqual([entry['kind'] for entry in scales], ['residual_rms'] * 3 + ['coarse_rms'])
        self.assertTrue(all(entry['magnitude'] > 0 for entry in scales))
        self.assertEqual(LIMITS, {'relative_l2': 2e-5, 'relative_max': 1e-4})
        with self.assertRaises(ValueError):
            pyramid_scales(torch.ones(1, 1, 5, 7, 6), -1)


if __name__ == '__main__':
    unittest.main()
