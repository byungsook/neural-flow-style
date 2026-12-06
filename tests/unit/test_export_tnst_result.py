from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from neural_flow_style.data.export import (compare_previews, grayscale_preview, original_layout,
                                quantize, source_preview, write_frame)


class OriginalLayoutTests(unittest.TestCase):
    def test_asymmetric_layout_flips_y_only_and_roundtrips_exactly(self):
        density = np.arange(24, dtype=np.float32).reshape(1, 1, 2, 3, 4)
        exported = original_layout(density)
        self.assertEqual(exported.shape, (2, 3, 4))
        self.assertEqual(exported[1, 0, 3], density[0, 0, 1, 2, 3])
        np.testing.assert_array_equal(exported[:, ::-1, :][None, None], density)
        exported[:] = 0
        self.assertEqual(density.max(), 23)

    def test_density_rejects_wrong_layout_dtype_nonfinite_and_negative(self):
        valid = np.ones((1, 1, 2, 3, 4), dtype=np.float32)
        for value in (valid[0], valid.astype(np.float64), valid.repeat(2, axis=0), -valid,
                      np.full_like(valid, np.inf), valid[:, :, :0]):
            with self.assertRaises(ValueError):
                original_layout(value)

    def test_source_formula_has_correct_camera_direction_and_inclusive_transmittance(self):
        storage = np.array([[[1., 2.], [3., 4.]], [[.5, .25], [.125, .0625]]], dtype=np.float32)
        expected = (storage[1] * np.exp(-storage[1] * .1)
                    + storage[0] * np.exp(-(storage[1] + storage[0]) * .1))
        expected /= expected.max()
        np.testing.assert_allclose(source_preview(storage[:, ::-1], .1), expected, rtol=1e-6, atol=0)

    def test_source_formula_rejects_vacuum_invalid_density_and_extinction(self):
        valid = np.ones((2, 3, 4), dtype=np.float32)
        for value, transmit in ((valid * 0, .1), (-valid, .1), (valid.astype(np.float64), .1),
                                (valid, 0), (valid, np.nan), (valid[None], .1),
                                (np.full_like(valid, np.nan), .1)):
            with self.assertRaises(ValueError):
                source_preview(value, transmit)

    def test_quantization_has_no_contrast_adjustment(self):
        image = np.array([[0, .5, 1]], dtype=np.float32)
        np.testing.assert_array_equal(quantize(image), [[0, 127, 255]])
        for value in (image.astype(np.float64), image * 2, image - .1, np.full_like(image, np.nan)):
            with self.assertRaises(ValueError):
                quantize(value)

    def test_rgb_must_be_exactly_replicated_grayscale(self):
        image = np.full((1, 3, 2, 4), .5, dtype=np.float32)
        np.testing.assert_array_equal(grayscale_preview(image), image[0, 0])
        image[0, 1, 0, 0] = .4
        for value in (image, image[:, :1], image.astype(np.float64), image * 4):
            with self.assertRaises(ValueError):
                grayscale_preview(value)

    def test_preview_comparison_reports_rejection_without_fitting_or_resizing(self):
        image = np.array([[.1, .2, 1]], dtype=np.float32)
        self.assertTrue(compare_previews(image, image)['passed'])
        self.assertFalse(compare_previews(image * .5, image)['passed'])
        with self.assertRaises(ValueError):
            compare_previews(image[:, :1], image)

    def test_frame_export_preserves_x_layout_and_source_png_and_refuses_overwrite(self):
        density = np.arange(24, dtype=np.float32).reshape(1, 1, 2, 3, 4) / 24
        image = source_preview(original_layout(density), .1)
        arrays = {'density': density, 'stylized_image': np.repeat(image[None, None], 3, axis=1),
                  'original_image': np.repeat(image[None, None], 3, axis=1)}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'r').mkdir()
            (root / 'd').mkdir()
            report = write_frame(root, 70, arrays, .1)
            self.assertTrue(report['density_roundtrip_exact'])
            self.assertTrue(report['png_readback_exact'])
            self.assertEqual(len(report['output_sha256']), 4)
            with np.load(root / '070.npz', allow_pickle=False) as archive:
                self.assertEqual(archive.files, ['x'])
                np.testing.assert_array_equal(archive['x'][:, ::-1][None, None], density)
            with Image.open(root / 'r/070.png') as preview:
                self.assertEqual(preview.mode, 'L')
                np.testing.assert_array_equal(np.asarray(preview), quantize(image))
            with self.assertRaises(FileExistsError):
                write_frame(root, 70, arrays, .1)


if __name__ == '__main__':
    unittest.main()
