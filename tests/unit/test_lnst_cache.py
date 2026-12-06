import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from neural_flow_style.particles.cache import read_cache, validate_frame, write_cache
from neural_flow_style.scenes.particles import generate_fixture
from neural_flow_style.simulation.resimulation import admit_frame_storage, retained_frames


class ParticleCacheTests(unittest.TestCase):
    def test_stable_sparse_ids_survive_row_permutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cache'
            manifest = generate_fixture(path, particles=16, frames=3)
            metadata, frames = read_cache(path)
            self.assertFalse(metadata['simulation_provenance_verified'])
            self.assertEqual(manifest['input_kind'], 'diagnostic')
            self.assertEqual(frames[0]['ids'].tolist(), list(range(19, 19 + 7 * 16, 7)))
            for frame in frames[1:]:
                np.testing.assert_array_equal(frame['ids'], frames[0]['ids'])
                np.testing.assert_array_equal(frame['density'], frames[0]['density'])
                self.assertFalse(np.array_equal(frame['positions'], frames[0]['positions']))

    def test_tampered_npz_and_escaped_path_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cache'
            generate_fixture(path, particles=4, frames=1)
            target = path / 'frame-000.npz'
            target.write_bytes(target.read_bytes() + b'tampered')
            with self.assertRaises(ValueError):
                read_cache(path)
            manifest = json.loads((path / 'manifest.json').read_text())
            manifest['frames'][0]['path'] = '../escape.npz'
            (path / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                read_cache(path)

    def test_duplicate_ids_nonfinite_and_bad_attributes_are_rejected(self):
        base = {'positions': np.full((2, 2), .5, np.float32), 'ids': np.array([11, 31], np.int64)}
        for altered in [dict(base, ids=np.array([11, 11])),
                        dict(base, positions=np.full((2, 2), np.nan, np.float32)),
                        dict(base, density=np.zeros((2, 1), np.float32)),
                        dict(base, color=np.ones((2, 2), np.float32))]:
            with self.assertRaises(ValueError):
                validate_frame(altered, 2)

    def test_source_cache_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'cache'
            generate_fixture(output, particles=4, frames=1)
            with self.assertRaises(FileExistsError):
                generate_fixture(output, particles=4, frames=1)

    def test_retained_window_matches_full_trajectory_and_consumes_later_frames(self):
        visited = []

        def trajectory():
            position = .1
            for number in range(6):
                position += .01 * (number + 1)
                visited.append(number)
                yield number, {'positions': np.array([[position, .5, .5]], np.float32),
                               'ids': np.array([37], np.int64), 'density': np.array([[.7]], np.float32)}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            options = dict(domain=(1., 1., 1.), resolution=(8, 8, 8), radius=.0625, description='cache-window test')
            write_cache(root / 'full', (frame for _, frame in trajectory()), **options)
            visited.clear()
            write_cache(root / 'window', retained_frames(trajectory(), 2, 4), frame_numbers=[2, 3], **options)
            metadata, selected = read_cache(root / 'window')
            _, full = read_cache(root / 'full')
            self.assertEqual(visited, list(range(6)))
            self.assertEqual([entry['frame'] for entry in metadata['frames']], [2, 3])
            for index, frame in enumerate(selected, 2):
                for name, value in frame.items():
                    np.testing.assert_array_equal(value, full[index][name])

    def test_frame_storage_cap_rejects_before_serializing_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with self.assertRaisesRegex(RuntimeError, 'artifact allowance'):
                admit_frame_storage(output, {'density': np.ones((16, 2), np.float32)}, 1)
            self.assertEqual(list(output.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
