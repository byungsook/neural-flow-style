import unittest

import numpy as np
from PIL import Image

from neural_flow_style.presentation.gallery import PUBLISHED_ORDER, preview_image, published_tile, selected_examples


class PublishedGalleryTests(unittest.TestCase):
    def test_selection_is_explicit_and_rejects_parameter_or_sequence_cases(self):
        self.assertEqual(selected_examples(None), list(PUBLISHED_ORDER))
        self.assertEqual(selected_examples(['fire', 'net']), ['fire', 'net'])
        for names in ([], ['net', 'net'], ['fire_seq'], ['net_str'], ['unknown']):
            with self.assertRaises(ValueError):
                selected_examples(names)

    def test_every_published_tile_has_native_bounds_and_no_resampling(self):
        figure = Image.new('RGBA', (800, 900))
        for index, name in enumerate(PUBLISHED_ORDER):
            left, top = index % 4 * 200, index // 4 * 300
            figure.paste((index + 1, 2, 3, 255), (left, top, left + 200, top + 300))
        for index, name in enumerate(PUBLISHED_ORDER):
            tile, bounds = published_tile(figure, name)
            self.assertEqual(tile.size, (200, 300))
            self.assertEqual(tile.getpixel((100, 150)), (index + 1, 2, 3))
            self.assertEqual(bounds, (index % 4 * 200, index // 4 * 300, index % 4 * 200 + 200, index // 4 * 300 + 300))

    def test_transparency_is_composited_on_black(self):
        tile, _ = published_tile(Image.new('RGBA', (800, 900), (255, 0, 0, 0)), 'net')
        self.assertEqual(tile.getpixel((0, 0)), (0, 0, 0))

    def test_invalid_figure_or_name_rejected(self):
        with self.assertRaises(ValueError):
            published_tile(Image.new('RGB', (400, 450)), 'net')
        with self.assertRaises(ValueError):
            published_tile(Image.new('RGB', (800, 900)), 'net_str')

    def test_preview_conversion_matches_runner_quantization_without_scaling(self):
        values = np.full((1, 3, 300, 200), .5, dtype=np.float32)
        image = preview_image(values)
        self.assertEqual(image.size, (200, 300))
        self.assertEqual(image.getpixel((0, 0)), (127, 127, 127))

    def test_invalid_preview_rejected(self):
        valid = np.zeros((1, 3, 300, 200), dtype=np.float32)
        for values in (valid.astype(np.float64), valid[:, :1], valid[..., :100], np.full_like(valid, np.nan)):
            with self.assertRaises(ValueError):
                preview_image(values)


if __name__ == '__main__':
    unittest.main()
