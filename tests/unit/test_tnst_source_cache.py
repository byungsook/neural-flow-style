import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from neural_flow_style.data.cache import center_public_velocity, import_cache, read_cache


class SourceCacheTests(unittest.TestCase):
    def test_referenced_velocity_matches_embedded_cache_and_rejects_changed_source(self):
        embedded, referenced = self.root / 'embedded', self.root / 'referenced'
        import_cache(self.source, embedded, 70, 2, 'analytic', 'fixture')
        import_cache(self.source, referenced, 70, 2, 'analytic', 'fixture', storage='reference-velocity')
        first = read_cache(embedded, 70, 2)[1]
        second = read_cache(referenced, 70, 2)[1]
        for a, b in zip(first, second):
            for name in a:
                np.testing.assert_array_equal(a[name], b[name])
        with np.load(referenced / 'frame-070.npz') as data:
            self.assertEqual(data.files, ['density'])
        (self.source / 'v/070.npz').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            read_cache(referenced, 70, 2)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'raw'
        (self.source / 'd').mkdir(parents=True)
        (self.source / 'v').mkdir()
        self.density = np.arange(120, dtype=np.float32).reshape(4, 5, 6) / 120
        for frame in (70, 71):
            np.savez(self.source / 'd' / f'{frame}.npz', x=self.density)
        self.velocity = np.ones((4, 5, 6, 3), dtype=np.float32)
        np.savez(self.source / 'v/70.npz', x=self.velocity)
        for category in ('d', 'v'):
            for path in (self.source / category).glob('*.npz'):
                path.rename(path.with_name(f'{int(path.stem):03d}.npz'))

    def test_centering_flip_component_sign_and_upper_face_zero(self):
        result = center_public_velocity(self.velocity)
        self.assertEqual(result.shape, (3, 4, 5, 6))
        np.testing.assert_allclose(result[:, 1, 2, 2], [1 / 6, -1 / 5, 1 / 4])
        self.assertAlmostEqual(float(result[0, 1, 2, -1]), 1 / 12)
        self.assertAlmostEqual(float(result[1, 1, 0, 2]), -1 / 10)
        self.assertAlmostEqual(float(result[2, -1, 2, 2]), 1 / 8)

    def test_import_roundtrip_and_single_frame_without_last_velocity(self):
        output = self.root / 'cache'
        imported = import_cache(self.source, output, 70, 2, 'analytic', 'test fixture, not a simulation')
        report, arrays = read_cache(output, 70, 2)
        self.assertTrue(imported['complete'])
        self.assertFalse(report['simulation_provenance_verified'])
        np.testing.assert_array_equal(arrays[0]['density'][0], self.density[:, ::-1])
        self.assertNotIn('velocity', arrays[-1])
        self.assertEqual(len(read_cache(output, 71, 1)[1]), 1)
        with self.assertRaises(FileExistsError):
            import_cache(self.source, output, 70, 1, 'analytic', 'fixture')

    def test_corrupt_missing_frames_and_invalid_ranges_fail(self):
        output = self.root / 'cache'
        import_cache(self.source, output, 70, 2, 'analytic', 'fixture')
        with self.assertRaises(ValueError):
            read_cache(output, 69, 2)
        with self.assertRaises(ValueError):
            read_cache(output, 70, 0)
        (output / 'frame-070.npz').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            read_cache(output, 70, 1)

    def test_partial_import_cannot_be_accepted(self):
        np.savez(self.source / 'd/071.npz', x=np.full((4, 5, 6), np.nan, dtype=np.float32))
        output = self.root / 'cache'
        with self.assertRaises(ValueError):
            import_cache(self.source, output, 70, 2, 'analytic', 'fixture')
        self.assertFalse(json.loads((output / 'manifest.json').read_text())['complete'])
        with self.assertRaises(ValueError):
            read_cache(output, 70, 1)

    def test_simulation_label_alone_does_not_certify_provenance(self):
        output = self.root / 'simulation-label'
        imported = import_cache(self.source, output, 70, 1, 'simulation', 'unverified claimed source')
        self.assertFalse(imported['simulation_provenance_verified'])
        imported['simulation_provenance_verified'] = True
        (output / 'manifest.json').write_text(json.dumps(imported))
        with self.assertRaises(ValueError):
            read_cache(output, 70, 1)

    def test_non_simulation_input_cannot_use_provenance(self):
        output = self.root / 'false-provenance'
        with self.assertRaises(ValueError):
            import_cache(self.source, output, 70, 1, 'analytic', 'fixture', self.root / 'unrelated')
        self.assertFalse(json.loads((output / 'manifest.json').read_text())['complete'])


if __name__ == '__main__':
    unittest.main()
