from neural_flow_style.paths import BUNDLED_REFERENCE
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from neural_flow_style.validation.tests import (EXCLUDED_FRAMEWORKS, framework_status, load_modules, loaded_sources,
                            reference_identity, reference_path, reference_view_generator)


class SupportedTestsLauncherTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {'schema_version': 1, 'framework': 'torch', 'modules': ['tests.unit.test_tnst_example_specs']}

    def load(self, manifest):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'manifest.json'
            path.write_text(json.dumps(manifest))
            return load_modules(path)

    def test_valid_manifest_and_declared_launcher_regressions(self):
        self.assertEqual(self.load(self.manifest), self.manifest['modules'])
        modules = load_modules()
        self.assertIn('tests.unit.test_run_tnst_tests', modules)
        self.assertIn('tests.unit.test_tnst_public_renderer', modules)
        self.assertIn('tests.unit.test_inspect_tnst_temporal_comparison', modules)
        self.assertNotIn('tests.unit.test_tnst_feature_check', modules)
        self.assertFalse(any('mitsuba' in name for name in modules))

    def test_duplicate_empty_missing_and_invalid_modules_rejected(self):
        for modules in ([], ['tests.unit.test_tnst_example_specs'] * 2, ['tests.unit.test_missing_launcher_fixture'],
                        ['os'], ['scripts.test_../../escape'], [1], 'tests.unit.test_tnst_example_specs'):
            changed = copy.deepcopy(self.manifest)
            changed['modules'] = modules
            with self.subTest(modules=modules), self.assertRaises(ValueError):
                self.load(changed)

    def test_schema_and_framework_mismatch_rejected(self):
        for key, value in (('schema_version', True), ('schema_version', 2), ('framework', 'tensorflow')):
            changed = copy.deepcopy(self.manifest)
            changed[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.load(changed)

    def test_torch_required_without_importing_other_backends(self):
        with mock.patch('neural_flow_style.validation.tests.importlib.util.find_spec', side_effect=lambda name: object() if name == 'torch' else None):
            self.assertTrue(framework_status()['torch'])
        with mock.patch('neural_flow_style.validation.tests.importlib.util.find_spec', return_value=None), self.assertRaises(ValueError):
            framework_status()

    def test_each_excluded_backend_rejected(self):
        for framework in EXCLUDED_FRAMEWORKS:
            with self.subTest(framework=framework), mock.patch('neural_flow_style.validation.tests.importlib.util.find_spec',
                    side_effect=lambda name: object() if name in ('torch', framework) else None), self.assertRaises(ValueError):
                framework_status()

    def test_source_snapshot_includes_manifest_and_launcher(self):
        sources = loaded_sources()
        self.assertIn('src/neural_flow_style/resources/configs/tnst-supported-tests-v1.json', sources)
        self.assertIn('src/neural_flow_style/validation/tests.py', sources)
        self.assertTrue(all(len(value) == 64 for value in sources.values()))

    def test_prepared_environment_reference_default(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch.dict(os.environ, {}, clear=True):
            root = Path(temporary)
            with mock.patch('neural_flow_style.validation.tests.sys.prefix', str(root / 'torch')):
                self.assertEqual(reference_path(), BUNDLED_REFERENCE.resolve())

    def test_explicit_reference_precedes_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.dict(os.environ, {'TNST_TEST_REFERENCE': str(root / 'environment')}):
                self.assertEqual(reference_path(), (root / 'environment').resolve())
                self.assertEqual(reference_path(root / 'explicit'), (root / 'explicit').resolve())

    def test_missing_or_modified_reference_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, 'pinned public Poisson sampler'):
                reference_identity(root)
            (root / 'poisson.py').write_text('not the pinned public sampler\n')
            with self.assertRaisesRegex(ValueError, 'pinned public Poisson sampler'):
                reference_identity(root)

    def test_actual_reference_sampler_and_seed_identity(self):
        import numpy as np
        from neural_flow_style.optimization.operations import POISSON_SHA256

        identity = reference_identity()
        random_state, sampler, source_hash = reference_view_generator(777)
        self.assertEqual(identity['directory'], str(reference_path()))
        self.assertEqual(identity['poisson_sha256'], POISSON_SHA256)
        self.assertEqual(source_hash, POISSON_SHA256)
        self.assertEqual(sampler.__name__, 'PoissonDisc')
        np.testing.assert_array_equal(random_state.rand(10), np.random.RandomState(777).rand(10))


if __name__ == '__main__':
    unittest.main()
