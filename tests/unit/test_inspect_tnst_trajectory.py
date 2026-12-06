import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from neural_flow_style.diagnostics.trajectory import checkpoint_index, image_statistics, verify_history


class TrajectoryTests(unittest.TestCase):
    def make_receipts(self, root):
        identity = {'parameters': {'iter': 20, 'octave_n': 3}}
        paths = []
        for octave in range(3):
            for step in (5, 10, 15, 20):
                path = root / f'checkpoint-{octave}-{step}.json'
                path.write_text(json.dumps({'identity': identity, 'octave': octave, 'next_step': step}))
                paths.append(path)
        (root / 'checkpoint.json').write_text(json.dumps({'format_version': 2, 'current': paths[-1].name,
                                                        'previous': paths[-2].name}))
        return identity, paths

    def test_every_stage_and_checkpoint_required_in_numerical_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            identity, paths = self.make_receipts(root)
            index = checkpoint_index(root, identity)
            self.assertEqual(len(index), 12)
            self.assertEqual([path for _, path in index], paths)
            self.assertEqual(index[-1][0], (2, 20))

    def test_missing_checkpoint_is_not_interpolated(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            identity, paths = self.make_receipts(root)
            paths[3].unlink()
            with self.assertRaises(ValueError):
                checkpoint_index(root, identity)

    def test_duplicate_checkpoint_is_not_silently_chosen(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            identity, paths = self.make_receipts(root)
            (root / 'checkpoint-duplicate.json').write_text(paths[0].read_text())
            with self.assertRaises(ValueError):
                checkpoint_index(root, identity)

    def test_wrong_identity_progress_and_manifest_rejected(self):
        for mutation in ('identity', 'progress', 'manifest'):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                identity, paths = self.make_receipts(root)
                if mutation == 'manifest':
                    (root / 'checkpoint.json').write_text(json.dumps({'format_version': 2, 'current': paths[0].name}))
                else:
                    receipt = json.loads(paths[0].read_text())
                    receipt['identity' if mutation == 'identity' else 'next_step'] = {} if mutation == 'identity' else 4
                    paths[0].write_text(json.dumps(receipt))
                with self.assertRaises(ValueError):
                    checkpoint_index(root, identity)

    def test_history_must_be_an_exact_completed_prefix(self):
        identity = {'parameters': {'iter': 20}}
        history = [{'step': step} for step in range(60)]
        report = {'identity': identity, 'history': history}
        state = {'identity': identity, 'octave': 1, 'next_step': 5, 'history': history[:25],
                 'fields': [torch.zeros((1, 1, 3, 4, 3))]}
        shapes = [(2, 3, 2), (3, 4, 3), (5, 6, 5)]
        self.assertEqual(verify_history(state, report, shapes), 25)
        state['history'] = history[1:26]
        with self.assertRaises(ValueError):
            verify_history(state, report, shapes)

    def test_checkpoint_field_shape_dtype_and_finiteness_rejected(self):
        identity = {'parameters': {'iter': 20}}
        history = [{'step': step} for step in range(60)]
        report = {'identity': identity, 'history': history}
        for field in (torch.zeros((1, 1, 2, 3, 2)), torch.zeros((1, 1, 3, 4, 3), dtype=torch.float64),
                      torch.full((1, 1, 3, 4, 3), float('nan'))):
            state = {'identity': identity, 'octave': 1, 'next_step': 5, 'history': history[:25], 'fields': [field]}
            with self.assertRaises(ValueError):
                verify_history(state, report, [(2, 3, 2), (3, 4, 3), (5, 6, 5)])

    def test_statistics_are_native_values_not_fitted_brightness(self):
        films = np.array([[[0., .25], [.75, 1.]], [[.5, .5], [.5, .5]]], dtype=np.float32)
        result = image_statistics(films)
        self.assertEqual(result['means'], [.5, .5])
        self.assertEqual(result['bright_fractions'], [.5, 0.])
        self.assertEqual(result['nonzero_fractions'], [.75, 1.])

    def test_invalid_films_rejected(self):
        valid = np.ones((2, 3, 4), dtype=np.float32)
        for value in (valid.astype(np.float64), valid[0], valid[:, :0], valid * 2, -valid,
                      np.full_like(valid, np.nan)):
            with self.assertRaises(ValueError):
                image_statistics(value)


if __name__ == '__main__':
    unittest.main()
