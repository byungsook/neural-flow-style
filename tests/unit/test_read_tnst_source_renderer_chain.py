from neural_flow_style.paths import source_file
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neural_flow_style.validation.native_chain import convergence_record, fixed_directions, measure
from neural_flow_style.features.export import digest
from neural_flow_style.diagnostics.source_renderer_chain import COMPOSITION, ROOT, original_model_identity, verify, verify_case, verify_header
from tests.unit.test_read_tnst_native_chain import header as original_header
from neural_flow_style.transport.profiles import CUBIC_PROFILE


def headers():
    original = original_header()
    original.update(passed=False, source_sha256={}, input_sha256={
        '/fixture/model/model.json': 'a' * 64, '/fixture/model/constants.npz': 'b' * 64})
    for entry in original['results']:
        entry.update(trial='/fixture/' + entry['name'], base_losses=[0.] * 9, output_sha256={})
    original['results'][0]['passed'] = False
    report = copy.deepcopy(original)
    del report['profile']
    report.update(composition=COMPOSITION, deformation_profile=CUBIC_PROFILE, sources_unchanged=True,
                  execution_profile_integrated=False, profile_certificate=False, production_qualified=False,
                  original_native_numerical_passed=False, model_manifest_sha256='a' * 64)
    return report, original


def owner(name, passed=False):
    result = {'exit_code': 0 if passed else 1, 'reaped': True, 'active_after_cleanup': 0,
              'unit': name + '.service', 'last_properties': {'InvocationID': name}}
    if not passed:
        result.update(service_result='exit-code', error='Service failed: ' + name)
        result['last_properties'].update(ExecMainCode='1', ExecMainStatus='1')
    return result


class SourceRendererNativeReadbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def track(path, expected=None):
        if expected is not None and digest(path) != expected:
            raise ValueError('Evidence changed')

    def make_case(self, root, name='net'):
        directory, baseline = root / 'standalone', root / 'original'
        case = directory / name
        case.mkdir(parents=True)
        potential = torch.ones((1, 1, 2, 3, 4), dtype=torch.float64)
        cameras = [[index, 0] for index in range(9)]
        measured = measure(lambda field, camera: field.sum() * camera[0], potential, cameras,
                           fixed_directions(tuple(potential.shape), 9182), case, lambda message: None)
        entry = {'name': name, 'shape': list(potential.shape), 'seed': 9182, 'views': cameras,
                 'trial': '/fixture/' + name, **measured}
        if name == 'fire':
            np.save(case / 'style.npy', np.ones((1, 3, 4, 5), dtype=np.float64))
            entry['output_sha256']['style.npy'] = digest(case / 'style.npy')
        (case / 'case.json').write_text(json.dumps(entry))
        shutil.copytree(case, baseline / name)
        return directory, baseline, entry, copy.deepcopy(entry)

    def test_standalone_positive_or_negative_does_not_change_original(self):
        report, original = headers()
        snapshot = copy.deepcopy(original)
        verify_header(report, original)
        report['passed'] = True
        for entry in report['results']:
            entry['passed'] = True
        verify_header(report, original)
        self.assertEqual(original, snapshot)

    def test_scope_profile_promotion_and_incomplete_runs_rejected(self):
        for key, value in (('complete', False), ('passed', 1), ('device', 'cuda'), ('dtype', 'float32'),
                           ('composition', 'unknown'), ('deformation_profile', 'unknown'), ('sources_unchanged', False),
                           ('profile', CUBIC_PROFILE), ('execution_profile_integrated', True), ('profile_certificate', True),
                           ('production_qualified', True), ('optimization_executed', True), ('density_cropped_or_resized', True)):
            report, original = headers()
            report[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_header(report, original)

    def test_original_verdict_model_and_gates_cannot_be_changed(self):
        for key, value in (('original_native_numerical_passed', True), ('model_manifest_sha256', 'other'),
                           ('epsilon_ladder', [1e-5]), ('thresholds', {'absolute': 1., 'relative': 1.})):
            report, original = headers()
            report[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_header(report, original)

    def test_original_model_uses_real_schema_seals_not_a_fabricated_top_level_field(self):
        report, original = headers()
        self.assertNotIn('model_manifest_sha256', original)
        self.assertEqual(original_model_identity(original)['manifest_sha256'], report['model_manifest_sha256'])
        verify_header(report, original)

    def test_missing_ambiguous_or_unpaired_original_model_rejected(self):
        for change in ('missing', 'ambiguous', 'unpaired'):
            report, original = headers()
            if change == 'missing':
                del original['input_sha256']['/fixture/model/model.json']
            elif change == 'ambiguous':
                original['input_sha256']['/other/model.json'] = 'a' * 64
            else:
                del original['input_sha256']['/fixture/model/constants.npz']
            original['model_manifest_sha256'] = report['model_manifest_sha256']
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_header(report, original)

    def test_original_model_seals_must_be_sha256(self):
        for name in ('model.json', 'constants.npz'):
            for value in (None, True, '', 'model', 'A' * 64):
                _, original = headers()
                original['input_sha256']['/fixture/model/' + name] = value
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    original_model_identity(original)

    def test_full_case_input_order_shape_seed_and_views_required(self):
        for key, value in (('trial', '/other'), ('shape', [1, 1, 2, 3, 4]), ('seed', 1),
                           ('views', [[0, 0]] * 9), ('directions', [{}]), ('passed', 1)):
            report, original = headers()
            report['results'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_header(report, original)
        for order in ([], [0, 1], [1, 0, 2]):
            report, original = headers()
            report['results'] = [report['results'][index] for index in order]
            with self.subTest(order=order), self.assertRaises(ValueError):
                verify_header(report, original)

    def test_bounded_case_checks_inputs_losses_and_gradient_without_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            arguments = self.make_case(Path(temporary))
            result = verify_case(*arguments, self.track)
            self.assertTrue(result['integrity_passed'])
            self.assertTrue(result['numerical_passed'])
            self.assertEqual(len(result['checks']), 20)
            self.assertEqual(len(result['matched_original_inputs']), 3)

    def test_resealed_changed_original_inputs_are_rejected(self):
        for name in ('potential.npy', 'direction-0.npy', 'style.npy'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                directory, baseline, entry, original = self.make_case(Path(temporary), 'fire')
                case = directory / 'fire'
                path = case / name
                np.save(path, np.load(path, allow_pickle=False) + .01)
                entry['output_sha256'][name] = digest(path)
                (case / 'case.json').write_text(json.dumps(entry))
                with self.assertRaisesRegex(ValueError, 'differs from original native input'):
                    verify_case(directory, baseline, entry, original, self.track)

    def test_missing_arrays_changed_sidecars_and_gradient_are_rejected(self):
        for change in ('missing', 'case-sidecar', 'direction-sidecar', 'gradient'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                directory, baseline, entry, original = self.make_case(Path(temporary))
                case = directory / 'net'
                if change == 'missing':
                    del entry['output_sha256']['losses-1.npz']
                elif change == 'gradient':
                    entry['gradient_norm'] += 1.
                (case / 'case.json').write_text(json.dumps(entry))
                if change == 'case-sidecar':
                    (case / 'case.json').write_text('{}')
                if change == 'direction-sidecar':
                    (case / 'direction-0.json').write_text('{}')
                with self.assertRaises(ValueError):
                    verify_case(directory, baseline, entry, original, self.track)

    def test_negative_direction_is_valid_evidence_not_numerical_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory, baseline, entry, original = self.make_case(Path(temporary))
            case = directory / 'net'
            path = case / 'losses-0.npz'
            with np.load(path, allow_pickle=False) as archive:
                values = {name: archive[name] for name in archive.files}
            values['perturbed'][-1, 0, 0] += 1.
            np.savez_compressed(path, **values)
            record = entry['directions'][0]
            record['views'] = [convergence_record(values['analytic'][index], values['perturbed'][:, :, index].tolist())
                               for index in range(9)]
            record['mean'] = convergence_record(float(values['analytic'].mean()), values['perturbed'].mean(axis=2).tolist())
            record['passed'] = False
            entry['passed'] = False
            entry['output_sha256'][path.name] = digest(path)
            (case / 'direction-0.json').write_text(json.dumps(record))
            (case / 'case.json').write_text(json.dumps(entry))
            result = verify_case(directory, baseline, entry, original, self.track)
            self.assertTrue(result['integrity_passed'])
            self.assertFalse(result['numerical_passed'])
            self.assertTrue(result['original_numerical_passed'])

    def make_run(self, root):
        directory, baseline = root / 'standalone', root / 'original'
        directory.mkdir()
        baseline.mkdir()
        report, original = headers()
        model_directory = root / 'model'
        model_directory.mkdir()
        constants = model_directory / 'constants.npz'
        constants.write_bytes(b'fixture, not model weights')
        manifest = model_directory / 'model.json'
        manifest.write_text(json.dumps({'constants_sha256': digest(constants)}))
        original['input_sha256'] = {str(path): digest(path) for path in (manifest, constants)}
        report['input_sha256'] = dict(original['input_sha256'])
        report['model_manifest_sha256'] = digest(manifest)
        for entry in original['results']:
            case = baseline / entry['name']
            case.mkdir()
            names = ['potential.npy', 'direction-0.npy', 'direction-1.npy']
            if entry['name'] == 'fire':
                names.append('style.npy')
            for name in names:
                (case / name).write_bytes(b'fixture, not native data')
                entry['output_sha256'][name] = digest(case / name)
                report['input_sha256'][str(case / name)] = digest(case / name)
            (case / 'case.json').write_text(json.dumps(entry))
            report['input_sha256'][str(case / 'case.json')] = digest(case / 'case.json')
        (baseline / 'report.json').write_text(json.dumps(original))
        (baseline / 'owner.json').write_text(json.dumps(owner('original')))
        for path in (baseline / 'report.json', baseline / 'owner.json', source_file('tnst_public_camera.py'),
                     source_file('tnst_public_renderer.py')):
            report['input_sha256'][str(path)] = digest(path)
        (directory / 'report.json').write_text(json.dumps(report))
        (directory / 'owner.json').write_text(json.dumps(owner('standalone')))
        original_readback = {'complete': True, 'integrity_passed': True, 'numerical_passed': False, 'input_sha256': {}}
        cases = [{'name': entry['name'], 'numerical_passed': entry['passed']} for entry in report['results']]
        return directory, baseline, report, original_readback, cases

    def test_resealed_manifest_cannot_disagree_with_its_constants(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory, baseline, report, original_readback, cases = self.make_run(Path(temporary))
            original_path = baseline / 'report.json'
            original = json.loads(original_path.read_text())
            manifest = Path(original_model_identity(original)['manifest'])
            manifest.write_text(json.dumps({'constants_sha256': 'c' * 64}))
            original['input_sha256'][str(manifest)] = digest(manifest)
            original_path.write_text(json.dumps(original))
            report['model_manifest_sha256'] = digest(manifest)
            report['input_sha256'].update({str(manifest): digest(manifest), str(original_path): digest(original_path)})
            (directory / 'report.json').write_text(json.dumps(report))
            with patch('neural_flow_style.diagnostics.source_renderer_chain.verify_original', return_value=original_readback), \
                    patch('neural_flow_style.diagnostics.source_renderer_chain.verify_case', side_effect=cases), \
                    self.assertRaisesRegex(ValueError, 'constants binding disagree'):
                verify(directory, baseline)

    def test_complete_negative_readback_preserves_both_verdicts(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory, baseline, report, original_readback, cases = self.make_run(Path(temporary))
            with patch('neural_flow_style.diagnostics.source_renderer_chain.verify_original', return_value=original_readback), \
                    patch('neural_flow_style.diagnostics.source_renderer_chain.verify_case', side_effect=cases):
                result = verify(directory, baseline)
            self.assertTrue(result['complete'])
            self.assertTrue(result['passed'])
            self.assertFalse(result['numerical_passed'])
            self.assertFalse(result['original_numerical_passed'])
            self.assertFalse(result['profile_certificate'])

    def test_missing_input_binding_or_reused_owner_is_rejected(self):
        for change in ('binding', 'owner'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                directory, baseline, report, _, _ = self.make_run(Path(temporary))
                if change == 'binding':
                    del report['input_sha256'][str(baseline / 'net/direction-0.npy')]
                    (directory / 'report.json').write_text(json.dumps(report))
                else:
                    (directory / 'owner.json').write_text(json.dumps(owner('original')))
                with self.assertRaises(ValueError):
                    verify(directory, baseline)

    def test_case_aggregate_or_original_readback_mismatch_is_rejected(self):
        for change in ('aggregate', 'original'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                directory, baseline, report, original_readback, cases = self.make_run(Path(temporary))
                if change == 'aggregate':
                    for case in cases:
                        case['numerical_passed'] = True
                else:
                    original_readback['numerical_passed'] = True
                with patch('neural_flow_style.diagnostics.source_renderer_chain.verify_original', return_value=original_readback), \
                        patch('neural_flow_style.diagnostics.source_renderer_chain.verify_case', side_effect=cases), self.assertRaises(ValueError):
                    verify(directory, baseline)


if __name__ == '__main__':
    unittest.main()
