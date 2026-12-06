import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.data import enst_cached_v1 as cached
from neural_flow_style.features.export import digest


class CachedDensityTests(unittest.TestCase):
    @staticmethod
    def cache(directory):
        entries=[]
        for frame in range(2):
            path=directory/f'{frame}.npz'
            field=np.linspace(.01+frame*.1,.6+frame*.1,8**3,dtype=np.float32).reshape(1,8,8,8)
            np.savez_compressed(path,density=field)
            entries.append(dict(frame=frame,path=path.name,sha256=digest(path)))
        (directory/'manifest.json').write_text(json.dumps(dict(schema_version=1,complete=True,
            grid_xyz=[8,8,8],frame_start=0,frame_count=2,saved=entries)))

    def test_revisit_keeps_normalization_anchors_aliases_and_original_method(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(cached,'physical_available_bytes',return_value=32*1024**3):
            directory=Path(temporary);self.cache(directory)
            original=DensityFrames(directory,normalization=2.)
            memo=cached.CachedDensityFrames(directory,normalization=2.)
            self.assertIs(memo.load.__func__.__code__,DensityFrames.load.__code__)
            first=memo.load(0)
            self.assertTrue(first.flags.writeable)
            self.assertIs(memo.load(0),first)
            for frame in (1,0,1,0):
                np.testing.assert_array_equal(original.load(frame),memo.load(frame))
                np.testing.assert_array_equal(original.anchors,memo.anchors)
            self.assertEqual(memo.loads,5)
            self.assertEqual(memo.raw_provider.statistics()['actual_NPZ_decodes'],2)
            self.assertEqual(memo.raw_provider.statistics()['memo_hits'],3)
            self.assertTrue(all(not field.flags.writeable for field in memo.raw_provider.arrays.values()))
            self.assertIs(np.load,cached.PUBLIC_NP_LOAD)
            memo.verify()

    def test_manifest_and_frame_changes_still_fail_on_memo_hits(self):
        for change in ('manifest','frame'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary, patch.object(cached,'physical_available_bytes',return_value=32*1024**3):
                directory=Path(temporary);self.cache(directory)
                memo=cached.CachedDensityFrames(directory)
                memo.load(0);memo.load(1)
                path=directory/('manifest.json' if change=='manifest' else '0.npz')
                path.write_bytes(path.read_bytes()+b' ')
                with self.assertRaisesRegex(ValueError,'changed during streaming'):
                    memo.load(0)

    def test_raw_budget_evicts_before_another_decode_and_low_memory_refuses(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(cached,'physical_available_bytes',return_value=32*1024**3):
            directory=Path(temporary);self.cache(directory)
            memo=cached.CachedDensityFrames(directory,raw_cache_bytes=8**3*4)
            memo.load(0);memo.load(1)
            stats=memo.raw_provider.statistics()
            self.assertEqual((stats['retained_frames'],stats['evictions'],stats['retained_raw_bytes']),(1,1,8**3*4))
            with patch.object(cached,'physical_available_bytes',return_value=cached.PHYSICAL_RESERVE), patch.object(cached,'PUBLIC_NP_LOAD') as decode:
                with self.assertRaises(MemoryError):
                    memo.load(0)
                decode.assert_not_called()

    def test_outside_paths_pickle_and_invalid_caps_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);self.cache(directory)
            raw=cached._RawCache([directory/'0.npz'],8**3*4,8**3*4)
            with self.assertRaises(ValueError):raw.load(directory/'1.npz',allow_pickle=False)
            with self.assertRaises(ValueError):raw.load(directory/'0.npz',allow_pickle=True)
            for cap in (True,1,cached.MAX_RAW_BYTES+1):
                with self.subTest(cap=cap), self.assertRaises(ValueError):
                    cached._RawCache([directory/'0.npz'],8**3*4,cap)
