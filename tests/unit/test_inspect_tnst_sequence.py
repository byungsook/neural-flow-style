from neural_flow_style.paths import source_file
import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from neural_flow_style.diagnostics.sequence import image_metrics, inspect_sequence, make_gallery, make_panels, objective_plot


class SequenceInspectionTests(unittest.TestCase):
    def setUp(self):
        self.images = np.zeros((2, 2, 3, 6, 9), dtype=np.float32)
        self.images[:, 0, 0] = 1
        self.images[:, 1, 1] = 1

    def test_source_and_stylized_panels_keep_native_resolution(self):
        panels = make_panels(self.images, [70, 71])
        self.assertEqual(len(panels), 2)
        self.assertEqual(panels[0].size, (18, 32))
        self.assertEqual(panels[0].getpixel((0, 26)), (255, 0, 0))
        self.assertEqual(panels[0].getpixel((9, 26)), (0, 255, 0))
        gallery = make_gallery(self.images, [70, 71], 'test')
        self.assertEqual(gallery.size, (36, 66))
        self.assertEqual(gallery.getpixel((18, 60)), (255, 0, 0))

    def test_invalid_or_reordered_images_are_rejected(self):
        cases = [(self.images, [71, 70]), (self.images, [70, 72]), (self.images, [70, 70]),
                 (self.images[:1], [70]), (self.images, [70.0, 71.0]), (self.images, []),
                 (self.images[:, :1], [70, 71]), (self.images[..., :0], [70, 71]),
                 (self.images.astype(np.float64), [70, 71])]
        cases.extend((np.full_like(self.images, value), [70, 71]) for value in (np.inf, np.nan, -0.1, 1.1))
        for images, frames in cases:
            with self.subTest(frames=frames, shape=images.shape), self.assertRaises(ValueError):
                make_panels(images, frames)

    def test_unwarped_metrics_are_descriptive_and_exact_for_constant_images(self):
        metrics = image_metrics(self.images, [70, 71])
        self.assertAlmostEqual(metrics['per_frame_source_stylized_rms'][0], np.sqrt(2 / 3))
        self.assertEqual(metrics['intervals'][0]['source_unwarped_rms'], 0)
        self.assertEqual(metrics['intervals'][0]['stylized_unwarped_rms'], 0)
        self.assertNotIn('passed', metrics)
        self.assertIn('no motion compensation', metrics['scope'])

    def test_objective_plot_accepts_negative_and_constant_objectives(self):
        for losses in ((-1., -2.), (1., 1.)):
            evaluation = [{'frame': frame, 'initial_loss': losses[0], 'final_loss': losses[1]} for frame in (70, 71)]
            self.assertEqual(objective_plot(evaluation).size, (840, 320))
        with self.assertRaises(ValueError):
            objective_plot([{'frame': 70, 'initial_loss': np.nan, 'final_loss': 0}])

    def test_negative_control_review_preserves_acceptance_and_rejects_evidence_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trial, output = root / 'trial', root / 'review'
            (trial / 'run').mkdir(parents=True)
            output.mkdir()
            report = {'example': {'name': 'fire_seq'}, 'profile': 'torch-port-source-operators-v1',
                      'identity': {'sources': {'test': 'source'}, 'device': 'cuda'},
                      'input_kind': 'simulation', 'simulation_provenance_verified': True, 'passed': False,
                      'no_temporal_control': True, 'renderer': {'name': 'test proxy'},
                      'evaluation': [{'frame': frame, 'path': f'{frame}.npz', 'sha256': 'same',
                                      'initial_loss': 1., 'final_loss': 2.} for frame in (70, 71)]}
            (trial / 'run/report.json').write_text(json.dumps(report))
            (trial / 'owner.json').write_text('{}')
            arrays = {'density': np.ones((1, 1, 2, 3, 2), dtype=np.float32),
                      'potential': np.zeros((1, 1, 2, 3, 2), dtype=np.float32),
                      'original_image': self.images[0, 0][None], 'stylized_image': self.images[0, 1][None]}
            with patch('neural_flow_style.diagnostics.sequence.source_identity', return_value={'test': 'source'}), \
                    patch('neural_flow_style.diagnostics.sequence.fingerprints', return_value={'test': 'source'}), \
                    patch('neural_flow_style.diagnostics.sequence.digest', return_value='same'), \
                    patch('neural_flow_style.diagnostics.sequence.admit') as admission, \
                    patch('neural_flow_style.diagnostics.sequence.load_arrays', return_value=arrays):
                result = inspect_sequence(trial, output)
                admission.assert_called_once_with(report, {}, require_improvement=False)
                self.assertTrue(result['complete'])
                self.assertEqual(result['profile'], report['profile'])
                self.assertFalse(result['objective_improved'])
                self.assertFalse(result['new_rendering'])
                self.assertEqual(result['visual_review'], 'pending')
                self.assertEqual(len(result['artifact_sha256']), 4)
                with patch('neural_flow_style.diagnostics.sequence.fingerprints', side_effect=[{'test': 'source'}, {'test': 'changed'}]):
                    with self.assertRaisesRegex(ValueError, 'changed during'):
                        inspect_sequence(trial, output)
                with patch('neural_flow_style.diagnostics.sequence.digest', side_effect=['same', 'same', 'changed', 'same', 'same', 'same']):
                    with self.assertRaisesRegex(ValueError, 'changed during'):
                        inspect_sequence(trial, output)
                for key, value in (('simulation_provenance_verified', False), ('input_kind', 'analytic')):
                    invalid = copy.deepcopy(report)
                    invalid[key] = value
                    (trial / 'run/report.json').write_text(json.dumps(invalid))
                    with self.assertRaises(ValueError):
                        inspect_sequence(trial, output)

    def test_stale_source_is_rejected_before_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'run').mkdir()
            report = {'example': {'name': 'fire_seq'}, 'profile': 'torch-port-corrected-transport-v1',
                      'identity': {'sources': {}}, 'input_kind': 'simulation',
                      'simulation_provenance_verified': True, 'evaluation': []}
            (root / 'run/report.json').write_text(json.dumps(report))
            (root / 'owner.json').write_text('{}')
            with patch('neural_flow_style.diagnostics.sequence.source_identity', return_value={'changed': 'source'}), \
                    patch('neural_flow_style.diagnostics.sequence.fingerprints', return_value={}), \
                    patch('neural_flow_style.diagnostics.sequence.admit'):
                with self.assertRaisesRegex(ValueError, 'current-source'):
                    inspect_sequence(root, root)

    def test_helper_imports_no_other_ml_framework(self):
        tree = ast.parse(source_file('inspect_tnst_sequence.py').read_text())
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add((node.module or '').split('.')[0])
        self.assertFalse(imports & {'tensorflow', 'warp', 'drjit', 'jax', 'mitsuba'})


if __name__ == '__main__':
    unittest.main()
