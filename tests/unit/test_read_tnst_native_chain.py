import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neural_flow_style.validation.native_chain import convergence_record, fixed_directions, measure
from neural_flow_style.features.export import digest
from neural_flow_style.diagnostics.native_chain import CASES, EPSILONS, THRESHOLDS, verify, verify_case, verify_direction, verify_header
from neural_flow_style.transport.profiles import CUBIC_PROFILE


def header():
    return {'complete': True, 'passed': True, 'device': 'cpu', 'dtype': 'float64', 'profile': CUBIC_PROFILE,
            'optimization_executed': False, 'density_cropped_or_resized': False,
            'epsilon_ladder': list(EPSILONS), 'thresholds': dict(THRESHOLDS),
            'results': [{'name': name, 'shape': [1, 3 if name == 'net_str' else 1, 200, 300, 200],
                         'seed': 9182 + index, 'views': [[view, 0] for view in range(9)],
                         'directions': [{}, {}], 'passed': True} for index, name in enumerate(CASES)]}


def direction_fixture(analytic=None, numeric=None):
    analytic = np.arange(9, dtype=np.float64) if analytic is None else np.asarray(analytic, dtype=np.float64)
    numeric = analytic if numeric is None else np.asarray(numeric, dtype=np.float64)
    perturbed = np.array([[epsilon * numeric, -epsilon * numeric] for epsilon in EPSILONS])
    views = [convergence_record(float(analytic[index]), perturbed[:, :, index].tolist()) for index in range(9)]
    mean = convergence_record(float(analytic.mean()), perturbed.mean(axis=2).tolist())
    record = {'direction': 0, 'views': views, 'mean': mean,
              'passed': mean['passed'] and all(view['passed'] for view in views)}
    values = {'analytic': analytic, 'perturbed': perturbed, 'base': np.zeros(9), 'repeated': np.zeros(9)}
    return record, values, np.array([analytic.mean()]), np.ones(1)


class NativeChainReadbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_complete_positive_and_negative_headers(self):
        report = header()
        verify_header(report)
        report['passed'] = False
        verify_header(report)

    def test_incomplete_or_different_scope_is_rejected(self):
        for key, value in (('complete', False), ('passed', 1), ('device', 'cuda'), ('dtype', 'float32'),
                           ('optimization_executed', True), ('density_cropped_or_resized', True),
                           ('profile', 'different'), ('epsilon_ladder', list(EPSILONS[:-1])),
                           ('thresholds', {'absolute': 1., 'relative': 1e-4})):
            with self.subTest(key=key):
                report = header()
                report[key] = value
                with self.assertRaises(ValueError):
                    verify_header(report)

    def test_missing_native_coverage_is_not_vacuously_accepted(self):
        for key, value in (('shape', [1, 1, 2, 3, 4]), ('seed', 0), ('views', [[0, 0]] * 8),
                           ('directions', []), ('directions', [{}])):
            with self.subTest(key=key, value=value):
                report = header()
                report['results'][0][key] = value
                with self.assertRaises(ValueError):
                    verify_header(report)
        for results in ([], header()['results'][:-1], header()['results'][::-1]):
            report = header()
            report['results'] = results
            with self.assertRaises(ValueError):
                verify_header(report)

    def test_loss_arithmetic_and_weak_signal_readback(self):
        checks = verify_direction(*direction_fixture())
        self.assertEqual(len(checks), 10)
        self.assertEqual(sum(check['weak_signal'] for check in checks), 1)
        self.assertTrue(all(check['numerical_passed'] for check in checks))
        self.assertEqual(checks[-1]['view'], 'mean')

    def test_cancelling_camera_failures_stay_negative(self):
        analytic = [1., -1.] + [0.] * 7
        arguments = direction_fixture(analytic, [-value for value in analytic])
        checks = verify_direction(*arguments)
        self.assertFalse(arguments[0]['passed'])
        self.assertTrue(checks[-1]['numerical_passed'])
        self.assertEqual(sum(not check['numerical_passed'] for check in checks), 2)
        arguments[0]['passed'] = True
        with self.assertRaisesRegex(ValueError, 'aggregate decision'):
            verify_direction(*arguments)

    def test_mean_gradient_mismatch_is_rejected(self):
        record, values, gradient, direction = direction_fixture()
        with self.assertRaisesRegex(ValueError, 'mean gradient'):
            verify_direction(record, values, gradient + 1., direction)

    def test_archive_shape_dtype_nonfinite_and_missing_values_rejected(self):
        for change in ('shape', 'dtype', 'nonfinite', 'missing', 'extra', 'missing_view'):
            with self.subTest(change=change):
                record, values, gradient, direction = direction_fixture()
                if change == 'shape':
                    values['base'] = values['base'][:-1]
                elif change == 'dtype':
                    values['analytic'] = values['analytic'].astype(np.float32)
                elif change == 'nonfinite':
                    values['perturbed'][0, 0, 0] = np.nan
                elif change == 'missing':
                    del values['repeated']
                elif change == 'extra':
                    values['unexpected'] = np.zeros(1)
                else:
                    record['views'].pop()
                with self.assertRaises(ValueError):
                    verify_direction(record, values, gradient, direction)

    def test_sample_and_signal_metadata_cannot_be_forged(self):
        for change in ('arithmetic', 'signal', 'decision', 'step'):
            with self.subTest(change=change):
                record, values, gradient, direction = direction_fixture()
                if change == 'arithmetic':
                    record['views'][0]['samples'][0]['numeric'] = 1.
                elif change == 'signal':
                    record['views'][0]['signal_above_absolute_floor'] = True
                elif change == 'decision':
                    record['views'][0]['passed'] = False
                else:
                    record['views'][0]['samples'].pop()
                with self.assertRaises(ValueError):
                    verify_direction(record, values, gradient, direction)

    def test_coarse_disagreement_does_not_redefine_finest_gate(self):
        record, values, gradient, direction = direction_fixture()
        values['perturbed'][0, 0, 0] = 1.
        record['views'][0] = convergence_record(0., values['perturbed'][:, :, 0].tolist())
        record['mean'] = convergence_record(float(values['analytic'].mean()), values['perturbed'].mean(axis=2).tolist())
        checks = verify_direction(record, values, gradient, direction)
        self.assertTrue(all(check['numerical_passed'] for check in checks))
        self.assertEqual(checks[0]['coarse_failed_steps'], 1)
        values['perturbed'][-2, 0, 0] = 1.
        with self.assertRaises(ValueError):
            verify_direction(record, values, gradient, direction)

    def test_saved_case_ingestion_and_tampered_sidecars(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            case, trial = directory / 'net', directory / 'trial'
            case.mkdir()
            (trial / 'run').mkdir(parents=True)
            potential = torch.ones((1, 1, 2, 3, 4), dtype=torch.float64)
            cameras = [[index, 0] for index in range(9)]
            measured = measure(lambda field, camera: field.sum() * camera[0], potential, cameras,
                               fixed_directions(tuple(potential.shape), 9182), case, lambda message: None)
            entry = {'name': 'net', 'shape': list(potential.shape), 'seed': 9182, 'views': cameras,
                     'trial': str(trial), **measured}
            (case / 'case.json').write_text(json.dumps(entry))
            archive_path = trial / 'run/result.npz'
            np.savez(archive_path, potential=potential.numpy().astype(np.float32))
            trial_report = {'example': {'name': 'net'}, 'profile': CUBIC_PROFILE, 'grid_xyz': [200, 300, 200],
                            'evaluation_views': cameras, 'simulation_provenance_verified': True,
                            'identity': {'sources': {'catalog': 'fixture'}, 'device': 'cuda'},
                            'evaluation': [{'frame': 70, 'path': archive_path.name,
                                            'sha256': digest(archive_path), 'final_loss': 96.}]}
            (trial / 'run/report.json').write_text(json.dumps(trial_report))
            (trial / 'owner.json').write_text('{}')
            report = {'source_sha256': {'catalog': 'fixture', 'check_tnst_native_chain.py': 'fixture',
                                       'check_tnst_transport.py': 'fixture', 'compare_tnst_examples.py': 'fixture'},
                      'input_sha256': {str(path): digest(path) for path in
                                       (trial / 'run/report.json', trial / 'owner.json', archive_path)}}
            tracked = {}

            def track(path, expected=None):
                actual = digest(path)
                if expected is not None and actual != expected:
                    raise ValueError('Evidence changed')
                tracked[str(path)] = actual

            with patch('neural_flow_style.diagnostics.native_chain.admit'):
                result = verify_case(directory, entry, report, track)
                self.assertTrue(result['integrity_passed'])
                self.assertTrue(result['numerical_passed'])
                self.assertEqual(len(result['checks']), 20)
                self.assertEqual(result['saved_trial_device'], 'cuda')
                self.assertEqual(result['objective_difference'], 0.)
                self.assertIn(str(case / 'direction-1.json'), tracked)
                for sidecar in ('case.json', 'direction-0.json'):
                    path = case / sidecar
                    original = path.read_text()
                    path.write_text('{}')
                    with self.assertRaisesRegex(ValueError, 'sidecar'):
                        verify_case(directory, entry, report, track)
                    path.write_text(original)
                altered = copy.deepcopy(entry)
                del altered['output_sha256']['losses-1.npz']
                (case / 'case.json').write_text(json.dumps(altered))
                with self.assertRaisesRegex(ValueError, 'archive seals'):
                    verify_case(directory, altered, report, track)

    def test_clean_negative_numerics_remain_distinct_from_integrity(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            report = header()
            report.update(passed=False, input_sha256={}, source_sha256={})
            report['results'][0]['passed'] = False
            owner = {'exit_code': 1, 'reaped': True, 'active_after_cleanup': 0, 'unit': 'fixture.service',
                     'service_result': 'exit-code', 'error': 'Service failed: fixture',
                     'last_properties': {'InvocationID': 'fixture', 'ExecMainCode': '1', 'ExecMainStatus': '1'}}
            (directory / 'report.json').write_text(json.dumps(report))
            (directory / 'owner.json').write_text(json.dumps(owner))
            results = [{'name': name, 'numerical_passed': name != 'net'} for name in CASES]
            with patch('neural_flow_style.diagnostics.native_chain.verify_case', side_effect=results):
                result = verify(directory)
            self.assertTrue(result['complete'])
            self.assertTrue(result['integrity_passed'])
            self.assertFalse(result['numerical_passed'])
            owner['stopped'] = 'dual_clock_timeout'
            (directory / 'owner.json').write_text(json.dumps(owner))
            with self.assertRaisesRegex(ValueError, 'owner receipt'):
                verify(directory)

    def test_full_aggregate_verdict_cannot_disagree_with_cases(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            report = header()
            report.update(input_sha256={}, source_sha256={})
            owner = {'exit_code': 0, 'reaped': True, 'active_after_cleanup': 0, 'unit': 'fixture.service',
                     'last_properties': {'InvocationID': 'fixture'}}
            (directory / 'report.json').write_text(json.dumps(report))
            (directory / 'owner.json').write_text(json.dumps(owner))
            results = [{'name': name, 'numerical_passed': name != 'net'} for name in CASES]
            with patch('neural_flow_style.diagnostics.native_chain.verify_case', side_effect=results):
                with self.assertRaisesRegex(ValueError, 'Full numerical verdict'):
                    verify(directory)


if __name__ == '__main__':
    unittest.main()
