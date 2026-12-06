from neural_flow_style.paths import source_file
import ast
from pathlib import Path
import unittest

import numpy as np

from neural_flow_style.rendering.views import make_gallery


class CameraGalleryTests(unittest.TestCase):
    def test_native_pairs_remain_side_by_side_and_each_view_gets_a_cell(self):
        images = np.zeros((2, 2, 3, 6, 9), dtype=np.float32)
        images[:, 0, 0] = 1
        images[:, 1, 1] = 1
        gallery = make_gallery(images, [[0, 80], [0, 110]], 'camera review')
        self.assertEqual(gallery.size, (36, 66))
        self.assertEqual(gallery.getpixel((0, 60)), (255, 0, 0))
        self.assertEqual(gallery.getpixel((9, 60)), (0, 255, 0))
        self.assertEqual(gallery.getpixel((18, 60)), (255, 0, 0))
        self.assertEqual(gallery.getpixel((27, 60)), (0, 255, 0))

    def test_invalid_arrays_or_cameras_are_rejected(self):
        images = np.zeros((1, 2, 3, 5, 6), dtype=np.float32)
        invalid = [(images.astype(np.float64), [[0, 0]]), (images[:, :1], [[0, 0]]),
                   (images[..., :0], [[0, 0]]), (images, []), (images, [[0]]),
                   (images, [[0, float('nan')]]), (np.full_like(images, np.inf), [[0, 0]])]
        for array, cameras in invalid:
            with self.assertRaises(ValueError):
                make_gallery(array, cameras, 'invalid')

    def test_preview_tool_imports_no_other_ml_framework(self):
        tree = ast.parse(source_file('render_tnst_views.py').read_text())
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add((node.module or '').split('.')[0])
        self.assertFalse(imports & {'tensorflow', 'warp', 'drjit', 'jax', 'mitsuba'})


if __name__ == '__main__':
    unittest.main()
