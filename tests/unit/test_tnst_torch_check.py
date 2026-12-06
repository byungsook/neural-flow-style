from neural_flow_style.paths import source_file
import ast
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from neural_flow_style.validation.torch import compare_arrays, load_saved_reference, make_inputs
from neural_flow_style.features.export import GRAPH_SHA256, digest


class TorchFeatureCheckTests(unittest.TestCase):
    def test_probes_are_repeatable_and_native_is_not_48_squared(self):
        first, second = make_inputs(True), make_inputs(True)
        self.assertEqual(first['native_film'].shape, (1, 300, 200, 3))
        self.assertEqual(len(first), 8)
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])
        self.assertNotIn('native_film', make_inputs(False))

    def test_comparison_rejects_missing_nonfinite_wrong_shape_and_large_error(self):
        expected = {'sample': np.ones(2)}
        self.assertTrue(compare_arrays(expected, expected)[0]['passed'])
        for actual in ({}, {'sample': np.ones(3)}, {'sample': np.full(2, np.nan)}, {'sample': np.zeros(2)}):
            results = compare_arrays(actual, expected)
            self.assertFalse(all(item['passed'] for item in results))
            json.dumps(results, allow_nan=False)
        with self.assertRaises(ValueError):
            compare_arrays({}, {})

    def test_saved_reference_requires_matching_model_and_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.savez(root / 'inputs.npz', image=np.zeros((1, 2, 3, 3), dtype=np.float32))
            np.savez(root / 'tensorflow.npz', sample=np.ones(2))
            (root / 'tensorflow.json').write_text(json.dumps({'graph_sha256': GRAPH_SHA256,
                                                            'inputs_sha256': digest(root / 'inputs.npz')}))
            (root / 'report.json').write_text(json.dumps({'constants_sha256': 'same-weights'}))
            _, arrays, provenance = load_saved_reference(root, {'constants_sha256': 'same-weights'})
            self.assertIn('sample', arrays)
            self.assertEqual(len(provenance['files_sha256']), 4)
            with self.assertRaises(ValueError):
                load_saved_reference(root, {'constants_sha256': 'different-weights'})
            np.savez(root / 'inputs.npz', different=np.ones(2))
            with self.assertRaises(ValueError):
                load_saved_reference(root, {'constants_sha256': 'same-weights'})

    def test_supported_path_has_no_other_framework_imports(self):
        for name in ('setup_tnst_reproduction.py', 'export_tnst_inception.py', 'tnst_graphdef.py',
                     'tnst_inception.py', 'check_tnst_torch.py', 'tnst_source_cache.py', 'tnst_example_ops.py',
                     'run_tnst_example.py', 'check_tnst_transport.py', 'compare_tnst_examples.py',
                     'compare_tnst_temporal.py', 'run_tnst_suite.py',
                     'tnst_source_provenance.py', 'generate_tnst_source.py', 'setup_tnst_source.py',
                     'tnst_example_specs.py', 'tnst_checkpoint.py', 'baseline_features.py',
                     'baseline_ops.py', 'tnst_ops.py', 'lnst_linux_job_v2.py',
                     'render_tnst_views.py', 'inspect_tnst_sequence.py', 'check_tnst_checkpoint_crash.py',
                     'tnst_public_normalize.py', 'check_tnst_public_normalize.py',
                     'tnst_public_smooth.py', 'check_tnst_public_smooth.py',
                     'tnst_public_temporal.py', 'check_tnst_public_temporal.py',
                     'tnst_public_transport.py', 'check_tnst_public_transport.py', 'tnst_profiles.py',
                     'tnst_public_resize.py', 'check_tnst_public_resize.py', 'check_tnst_camera.py',
                     'render_tnst_reference_gallery.py', 'diagnose_tnst_gradient_aggregation.py',
                     'check_tnst_optimizer_recovery.py', 'diagnose_tnst_semantic_previews.py',
                     'check_tnst_view_schedule.py', 'export_tnst_result.py', 'inspect_tnst_trajectory.py',
                     'diagnose_tnst_extinction.py', 'check_tnst_native_chain.py', 'read_tnst_native_chain.py',
                     'diagnose_tnst_native_derivative.py'):
            tree = ast.parse(source_file(name).read_text())
            imports = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.update(alias.name.split('.')[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    imports.add((node.module or '').split('.')[0])
            self.assertFalse(imports & {'tensorflow', 'warp', 'drjit', 'jax', 'mitsuba'}, name)


if __name__ == '__main__':
    unittest.main()
