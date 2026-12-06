import ast
import copy
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from neural_flow_style.validation.native_chain import CASES, admit_trial, check, fingerprint
from neural_flow_style.diagnostics.native_chain import verify, verify_header
from neural_flow_style.optimization.torch import source_identity
from tests.unit.test_read_tnst_native_chain import header
from neural_flow_style.recipes.catalog import resolve_example
from neural_flow_style.transport.profiles import CUBIC_PROFILE, SOURCE_RENDERER_PROFILE, TorchProfile


class NativeProfileTests(unittest.TestCase):
    def trial(self, name, profile):
        example = resolve_example(name)
        parameters = example['parameters']
        steps = parameters['iter']
        return {'complete': True, 'passed': True, 'profile': profile, 'example': example,
                'grid_xyz': [200, 300, 200], 'simulation_provenance_verified': True,
                'identity': {'profile': profile, 'parameters': parameters, 'sources': source_identity(profile),
                             'model_manifest': 'fixture-model', 'cache_manifest': 'fixture-cache'},
                'history': [{'octave': index // steps, 'step': index % steps}
                            for index in range(steps * parameters['octave_n'])],
                'evaluation': [{'frame': 70, 'initial_loss': 2., 'final_loss': 1.}],
                'renderer': TorchProfile(profile).renderer_metadata,
                'scope': 'Bounded admission fixture only; no native optimization or neural chain executed'}

    def owner(self, passed=True):
        owner = {'exit_code': 0, 'reaped': True, 'active_after_cleanup': 0, 'unit': 'fixture',
                 'last_properties': {'InvocationID': 'fixture-invocation'}}
        if not passed:
            owner.update(exit_code=1, service_result='exit-code', error='Service failed: fixture')
            owner['last_properties'].update(ExecMainCode='1', ExecMainStatus='1')
        return owner

    def test_native_profile_default_and_dependency_binding(self):
        self.assertEqual(fingerprint(), fingerprint(CUBIC_PROFILE))
        self.assertNotIn('tnst_public_renderer.py', fingerprint(CUBIC_PROFILE))
        for name in ('tnst_public_camera.py', 'tnst_public_renderer.py'):
            self.assertIn(name, fingerprint(SOURCE_RENDERER_PROFILE))
        with self.assertRaises(ValueError):
            fingerprint('torch-port-corrected-transport-v1')

    def test_all_native_case_admissions_use_the_explicit_profile(self):
        for profile in (CUBIC_PROFILE, SOURCE_RENDERER_PROFILE):
            for name in CASES:
                with self.subTest(profile=profile, name=name):
                    report = self.trial(name, profile)
                    admit_trial(report, self.owner(), name, profile, 'fixture-model', 'fixture-cache')

    def test_trial_identity_scope_and_renderer_mismatches_rejected(self):
        report = self.trial('net', SOURCE_RENDERER_PROFILE)
        for change in ({'renderer': None}, {'renderer': TorchProfile(CUBIC_PROFILE).renderer_metadata},
                       {'profile': CUBIC_PROFILE}, {'grid_xyz': [48, 48, 48]},
                       {'simulation_provenance_verified': False},
                       {'identity': {**report['identity'], 'sources': source_identity(CUBIC_PROFILE)}},
                       {'identity': {**report['identity'], 'model_manifest': 'different'}},
                       {'identity': {**report['identity'], 'cache_manifest': 'different'}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                admit_trial({**report, **change}, self.owner(), 'net', SOURCE_RENDERER_PROFILE,
                            'fixture-model', 'fixture-cache')
        with self.assertRaises(ValueError):
            admit_trial(report, self.owner(), 'fire', SOURCE_RENDERER_PROFILE, 'fixture-model', 'fixture-cache')
        with self.assertRaises(ValueError):
            admit_trial(report, self.owner(), 'net', CUBIC_PROFILE, 'fixture-model', 'fixture-cache')

    def test_native_checker_binds_the_profile_renderer_without_a_legacy_import(self):
        tree = ast.parse(inspect.getsource(check))
        bindings = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == 'render' for target in node.targets)]
        self.assertEqual(len(bindings), 1)
        self.assertEqual(ast.unparse(bindings[0]), 'operations.render')
        module = ast.parse(Path(inspect.getfile(check)).read_text())
        self.assertFalse(any(isinstance(node, ast.ImportFrom) and node.module == 'tnst_example_ops'
                             and any(alias.name == 'render' for alias in node.names) for node in ast.walk(module)))

    def test_new_profile_readback_is_opt_in_and_preserves_negative_headers(self):
        report = {**header(), 'profile': SOURCE_RENDERER_PROFILE,
                  'renderer_metadata': TorchProfile(SOURCE_RENDERER_PROFILE).renderer_metadata}
        with self.assertRaises(ValueError):
            verify_header(report)
        for passed in (True, False):
            verify_header({**report, 'passed': passed}, SOURCE_RENDERER_PROFILE)
        with self.assertRaises(ValueError):
            verify_header(header(), SOURCE_RENDERER_PROFILE)

    def test_new_profile_cannot_relax_native_coverage_or_renderer_contract(self):
        report = {**header(), 'profile': SOURCE_RENDERER_PROFILE,
                  'renderer_metadata': TorchProfile(SOURCE_RENDERER_PROFILE).renderer_metadata}
        for change in ({'renderer_metadata': None}, {'renderer_metadata': TorchProfile(CUBIC_PROFILE).renderer_metadata},
                       {'dtype': 'float32'}, {'density_cropped_or_resized': True}, {'device': 'cuda'},
                       {'thresholds': {'absolute': 1., 'relative': 1.}}, {'results': report['results'][:1]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_header({**report, **change}, SOURCE_RENDERER_PROFILE)
        changed = copy.deepcopy(report)
        changed['results'][0]['shape'] = [1, 1, 8, 12, 10]
        with self.assertRaises(ValueError):
            verify_header(changed, SOURCE_RENDERER_PROFILE)

    def test_readback_propagates_requested_profile_without_relabelling_failure(self):
        report = {**header(), 'profile': SOURCE_RENDERER_PROFILE, 'passed': False,
                  'renderer_metadata': TorchProfile(SOURCE_RENDERER_PROFILE).renderer_metadata,
                  'input_sha256': {}, 'source_sha256': {}}
        report['results'][0]['passed'] = False
        results = [{'name': name, 'numerical_passed': name != 'net'} for name in CASES]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'report.json').write_text(json.dumps(report))
            (root / 'owner.json').write_text(json.dumps(self.owner(False)))
            with patch('neural_flow_style.diagnostics.native_chain.verify_case', side_effect=results):
                result = verify(root, SOURCE_RENDERER_PROFILE)
            self.assertTrue(result['integrity_passed'])
            self.assertFalse(result['numerical_passed'])
            self.assertEqual(result['profile'], SOURCE_RENDERER_PROFILE)
            with self.assertRaises(ValueError):
                verify(root)


if __name__ == '__main__':
    unittest.main()
