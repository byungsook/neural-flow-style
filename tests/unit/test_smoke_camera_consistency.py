"""The agreed smoke view must cover the published galleries and full sequences."""
import json
from pathlib import Path
import unittest

from neural_flow_style.paths import RESOURCE_ROOT, ROOT


class SmokeCameraConsistencyTests(unittest.TestCase):
    def test_published_comparison_galleries_and_sequences_use_the_agreed_front(self):
        canonical = json.loads((RESOURCE_ROOT/'configs/smoke-front-volume-v1.json').read_text())
        media = Path(ROOT)/'docs/media'
        for name in ('smoke-comparison-manifest.json', 'enst-method-comparison-manifest.json',
                     'tnst-smoke-sequence-manifest.json', 'lnst-smoke-sequence-manifest.json'):
            with self.subTest(asset=name):
                data = json.loads((media/name).read_text())
                self.assertTrue(data['passed'])
                self.assertTrue(data['complete'])
                camera = data.get('camera', data.get('scene', {}).get('camera'))
                self.assertEqual(camera, canonical['camera'])
                self.assertEqual(data['quality']['width']*3, data['quality']['height']*2)
                if 'scene' in data:
                    for field in ('extent_xyz', 'medium', 'lights', 'exposure_ev'):
                        self.assertEqual(data['scene'][field], canonical[field])
                if 'sequence' in name:
                    self.assertEqual(data['frames'], 120)
                    self.assertTrue(data['readback']['all_decoded_frames_exact'])


if __name__ == '__main__':
    unittest.main()
