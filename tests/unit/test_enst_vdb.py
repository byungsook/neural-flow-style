import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.data.enst_vdb import import_vdb


class Grid:
    name = 'density'
    background = 0.

    def __init__(self, low, values, shift=0.):
        self.low = np.array(low)
        self.values = values
        self.transform = SimpleNamespace(isLinear=True, voxelSize=lambda: (1., 1., 1.),
                                         indexToWorld=lambda xyz: tuple(self.world(xyz, shift)))

    def world(self, xyz, shift):
        return np.array(xyz, dtype=float) + [shift, 0., 0.]

    def __getitem__(self, key):
        return self.evalActiveVoxelBoundingBox()[{'file_bbox_min': 0, 'file_bbox_max': 1}[key]]

    def activeVoxelCount(self):
        return self.values.size

    def evalActiveVoxelBoundingBox(self):
        return self.low.tolist(), (self.low + self.values.shape - 1).tolist()

    def copyToArray(self, array, ijk):
        start = self.low - np.asarray(ijk)
        region = tuple(slice(i, i+n) for i,n in zip(start, self.values.shape, strict=True))
        array[region] = self.values


class VdbImportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.paths = [self.root / name for name in ('A.vdb', 'B.vdb', 'empty.vdb')]
        for path in self.paths:
            path.write_bytes(path.name.encode())
        values = np.arange(1,25,dtype=np.float32).reshape(2,3,4)
        self.grids = dict(zip(map(str,self.paths), [Grid((-2,3,5), values),
                                                    Grid((-1,3,5), 2*values, shift=1.),
                                                    Grid((0,0,0), np.zeros((0,0,0), dtype=np.float32))], strict=True))
        mock = SimpleNamespace(FloatGrid=Grid, LIBRARY_VERSION=(10,0,1),
                               readAllGridMetadata=lambda path: [self.grids[path]],
                               read=lambda path, name: self.grids[path])
        self.vdb = patch.dict('sys.modules', {'pyopenvdb': mock})
        self.vdb.start()
        self.addCleanup(self.vdb.stop)
        self.output = self.root / 'imported'

    def test_union_registration_czyx_empty_frame_and_raw_units(self):
        directory = import_vdb(self.paths, self.output, start=17)
        manifest = json.loads((directory/'manifest.json').read_text())
        self.assertEqual(manifest['grid_xyz'], [4,3,4])
        self.assertEqual(manifest['recommended_density_divisor'], 48)
        loaded = DensityFrames(directory, normalization=48.)
        self.assertEqual(loaded.frames, (17,18,19))
        for frame, path in zip(loaded.frames[:2], self.paths[:2], strict=True):
            with np.load(loaded.paths[frame]) as file:
                raw = file['density']
            expected = np.zeros((1,4,3,4), dtype=np.float32)
            offset = 0 if frame == 17 else 2
            for (x,y,z), v in np.ndenumerate(self.grids[str(path)].values):
                expected[0,z,2-y,x+offset] = v
            np.testing.assert_array_equal(raw,expected)
            np.testing.assert_array_equal(loaded.load(frame), expected/48)
        self.assertFalse(loaded.load(19).any())
        loaded.verify()
        with self.assertRaises(FileExistsError):
            import_vdb(self.paths, self.output)

    def test_bad_second_frame_cannot_publish_a_partial_cache(self):
        self.grids[str(self.paths[1])].values[0,0,0] = -1
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            import_vdb(self.paths, self.output)
        self.assertFalse(self.output.exists())
        self.grids[str(self.paths[1])] = Grid((-1,3,5),np.ones((2,3,4),np.float32),shift=.5)
        with self.assertRaisesRegex(ValueError, 'interpolation'):
            import_vdb(self.paths[:2],self.output)
        with self.assertRaisesRegex(ValueError, 'empty'):
            import_vdb(self.paths[-1:],self.output)

    def test_allocation_follows_registered_world_extent(self):
        self.grids[str(self.paths[1])] = Grid((200000,0,0),np.ones((2,3,4),np.float32))
        with self.assertRaisesRegex(ValueError,'common grid'):
            import_vdb(self.paths[:2],self.output,max_frame_mib=1)
        self.assertFalse(self.output.exists())

    def test_extended_shot_preserves_cnn_grid_phase_and_raw_density(self):
        first, second = self.paths[:2]
        self.grids[str(first)] = Grid((0, 5, 0), np.full((4, 1, 4), 2., np.float32))
        self.grids[str(second)] = Grid((-2, 8, -1), np.full((6, 2, 5), 7., np.float32), shift=1.)
        short = import_vdb([first], self.root / 'short')
        full = import_vdb([first, second], self.output, align_to_first=1)
        report = json.loads((full / 'manifest.json').read_text())
        layout = report['source_provenance']
        self.assertEqual(layout['union_minimum_xyz'], [-4, 5, -4])
        self.assertEqual(layout['union_maximum_xyz'], [4, 10, 3])
        self.assertEqual(layout['cnn_grid_alignment']['prefix_maximum_xyz'], [3, 6, 3])
        self.assertEqual(report['recommended_density_divisor'], 7.)
        with np.load(short / 'frame-000.npz') as a, np.load(full / 'frame-000.npz') as b:
            np.testing.assert_array_equal(b['density'][:, 4:8, 4:6, 4:8], a['density'])
            self.assertEqual(b['density'].sum(), a['density'].sum())
        with np.load(full / 'frame-001.npz') as b:
            self.assertEqual(b['density'].sum(), 6 * 2 * 5 * 7)
        with self.assertRaisesRegex(ValueError, 'nonempty prefix'):
            import_vdb([first, second], self.root / 'invalid', align_to_first=3)
