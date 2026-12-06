import copy
import unittest

import torch

from neural_flow_style.diagnostics.temporal import edit_transport_metrics, metric_summary, paired_configuration


class TemporalComparisonTests(unittest.TestCase):
    def test_zero_velocity_exact_edit_recurrence_and_residual(self):
        before = torch.arange(120., dtype=torch.float64).reshape(1, 1, 4, 5, 6)
        velocity = torch.zeros(1, 3, 4, 5, 6, dtype=torch.float64)
        metrics = edit_transport_metrics(before, before + 2, velocity)
        self.assertAlmostEqual(metrics['native_rms'], 2.)
        self.assertAlmostEqual(metrics['valid_domain_rms'], 2.)
        self.assertEqual(metrics['valid_fraction'], 1.)

    def test_valid_domain_excludes_border_extension(self):
        before = torch.zeros(1, 1, 3, 4, 5, dtype=torch.float64)
        after = before.clone()
        after[..., 0] = 10
        velocity = torch.zeros(1, 3, 3, 4, 5, dtype=torch.float64)
        velocity[:, 0] = .5
        metrics = edit_transport_metrics(before, after, velocity)
        self.assertGreater(metrics['native_rms'], 0.)
        self.assertEqual(metrics['valid_domain_rms'], 0.)
        self.assertAlmostEqual(metrics['valid_fraction'], .8, places=6)
        velocity.fill_(100)
        with self.assertRaises(ValueError):
            edit_transport_metrics(before, after, velocity)

    def test_both_declared_metrics_need_strict_finite_improvement(self):
        first = [{'native_rms': 1., 'valid_domain_rms': 2.}]
        second = [{'native_rms': 2., 'valid_domain_rms': 2.}]
        summary = metric_summary(first, second)
        self.assertTrue(summary['native_rms']['improved'])
        self.assertFalse(summary['valid_domain_rms']['improved'])
        for value in (float('nan'), float('inf'), -1.):
            with self.assertRaises(ValueError):
                metric_summary([{'native_rms': value, 'valid_domain_rms': 1.}], second)

    def test_paired_configuration_only_allows_temporal_toggle(self):
        report = {'example': {'name': 'fire_seq'}, 'resumed_from': None,
                  'identity': {'no_temporal': False, 'cache_manifest': 'shared'}, 'no_temporal_control': False,
                  'renderer': {'film': [300, 200]}, 'evaluation_views': [[0, 0]], 'history': [{'views': [[0, 0]]}]}
        reports = [copy.deepcopy(report) for _ in range(3)]
        reports[-1]['identity']['no_temporal'] = True
        reports[-1]['no_temporal_control'] = True
        owners = [{'unit': f'unit-{index}', 'last_properties': {'InvocationID': str(index)}} for index in range(3)]
        paired_configuration(reports, owners)
        reports[-1]['identity']['cache_manifest'] = 'different'
        with self.assertRaises(ValueError):
            paired_configuration(reports, owners)
        reports[-1]['identity']['cache_manifest'] = 'shared'
        with self.assertRaises(ValueError):
            paired_configuration(reports, [owners[0]] * 3)


if __name__ == '__main__':
    unittest.main()
