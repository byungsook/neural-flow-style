import copy
import unittest

import numpy as np

from neural_flow_style.diagnostics.temporal import fingerprints
from neural_flow_style.diagnostics.temporal_comparison import make_gallery, make_panels, validate_images, verify_receipts


class TemporalComparisonReviewTests(unittest.TestCase):
    def setUp(self):
        self.images = np.repeat(np.random.RandomState(24).rand(2, 3, 1, 7, 9).astype(np.float32), 3, axis=2)
        self.frames = [70, 71]
        self.comparison = {'complete': True, 'passed': True, 'reports_sha256': ['run', 'repeat', 'control'],
                           'owners_sha256': ['owner-run', 'owner-repeat', 'owner-control'], 'profile': 'profile',
                           'cache_manifest_sha256': 'cache', 'source_sha256': fingerprints()}

    def test_native_pixel_order_and_no_contrast_adjustment(self):
        panels = make_panels(self.images, self.frames)
        self.assertEqual(len(panels), 2)
        self.assertEqual(panels[0].size, (27, 33))
        for panel, images in zip(panels, self.images):
            expected = np.uint8(np.concatenate(tuple(images), axis=2).transpose(1, 2, 0) * 255)
            np.testing.assert_array_equal(np.asarray(panel)[26:], expected)

    def test_gallery_retains_every_panel(self):
        panels = make_panels(self.images, self.frames)
        gallery = np.asarray(make_gallery(panels))
        for index, panel in enumerate(panels):
            np.testing.assert_array_equal(gallery[30:, index * 27:(index + 1) * 27], np.asarray(panel))
        with self.assertRaises(ValueError):
            make_gallery([])

    def test_missing_reordered_or_nonconsecutive_frames_rejected(self):
        for frames in ([70], [71, 70], [70, 72], [70., 71.]):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                validate_images(self.images, frames)

    def test_invalid_image_layout_range_and_dtype_rejected(self):
        for images in (self.images[:, :2], self.images.astype(np.float64), self.images + 1.,
                       self.images - 1., self.images * np.nan, self.images[:, :, :, :0]):
            with self.subTest(shape=images.shape, dtype=images.dtype), self.assertRaises(ValueError):
                validate_images(images, self.frames)
        colored = self.images.copy()
        colored[0, 0, 1, 0, 0] = 1.
        with self.assertRaises(ValueError):
            validate_images(colored, self.frames)

    def verify(self, comparison):
        verify_receipts(comparison, ['run', 'repeat', 'control'], ['owner-run', 'owner-repeat', 'owner-control'],
                        'profile', 'cache')

    def test_bound_negative_comparison_is_reviewable_not_relabelled(self):
        self.verify(self.comparison)
        self.comparison['passed'] = False
        self.verify(self.comparison)
        self.assertFalse(self.comparison['passed'])

    def test_stale_or_mismatched_comparison_receipts_rejected(self):
        for key, value in (('complete', False), ('passed', 1), ('reports_sha256', ['repeat', 'run', 'control']),
                           ('owners_sha256', ['new-owner']), ('profile', 'other'),
                           ('cache_manifest_sha256', 'other'), ('source_sha256', {})):
            changed = copy.deepcopy(self.comparison)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify(changed)


if __name__ == '__main__':
    unittest.main()
