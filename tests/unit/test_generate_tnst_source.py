from pathlib import Path
import tempfile
import unittest

import numpy as np

from neural_flow_style.simulation.generate import successful_owner, validate_raw


class SourceGenerationTests(unittest.TestCase):
    def test_owner_requires_full_cleanup_and_independent_identity(self):
        receipt = {'exit_code': 0, 'reaped': True, 'active_after_cleanup': 0, 'unit': 'source-test',
                   'last_properties': {'InvocationID': 'independent'}}
        self.assertTrue(successful_owner(receipt))
        for changes in ({'exit_code': 1}, {'reaped': False}, {'active_after_cleanup': 1},
                        {'cleanup_errors': ['failed']}, {'last_properties': {}}, {'error': 'failed'}):
            self.assertFalse(successful_owner({**receipt, **changes}))

    def test_raw_arrays_require_exact_frames_shapes_types_and_evolution(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary)
            (raw / 'd').mkdir()
            (raw / 'v').mkdir()
            for frame in range(2):
                np.savez(raw / 'd' / f'{frame:03d}.npz', x=np.full((2, 3, 2), frame + 1, dtype=np.float32))
                np.savez(raw / 'v' / f'{frame:03d}.npz', x=np.zeros((2, 3, 2, 3), dtype=np.float32))
            evidence = validate_raw(raw, 2, (2, 3, 2))
            self.assertEqual(len(evidence), 2)
            with self.assertRaises(ValueError):
                validate_raw(raw, 3, (2, 3, 2))
            with self.assertRaises(ValueError):
                validate_raw(raw, 2)
            np.savez(raw / 'd/001.npz', x=np.ones((2, 3, 2), dtype=np.float64))
            with self.assertRaises(ValueError):
                validate_raw(raw, 2, (2, 3, 2))
            np.savez(raw / 'd/001.npz', x=np.ones((2, 3, 2), dtype=np.float32))
            with self.assertRaises(ValueError):
                validate_raw(raw, 2, (2, 3, 2))


if __name__ == '__main__':
    unittest.main()
