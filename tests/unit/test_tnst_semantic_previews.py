import unittest

import numpy as np
from PIL import Image
import torch

from neural_flow_style.diagnostics.semantic_previews import NAMES, VARIANTS, feature_cotangent, numpy_components, uint8_tensor
from neural_flow_style.recipes.catalog import resolve_example
from neural_flow_style.features.inception import semantic_loss


class SemanticPreviewTests(unittest.TestCase):
    def test_components_use_two_separate_group_means_not_one_global_penalty(self):
        feature = np.array([-2., 4., 9., -12., 3., -6.]).reshape(1, 6, 1, 1)
        np.testing.assert_array_equal(numpy_components(feature, 2), [-9., 3., 7.])
        self.assertNotEqual(numpy_components(feature, 2).sum(), -9 + np.abs(feature[:, [0, 1, 3, 4, 5]]).mean())

    def test_formula_and_cotangent_match_public_torch_objective(self):
        values = np.random.default_rng(102).normal(size=(2, 8, 5, 7))
        values[0, 0, 0, 0] = 0.
        feature = torch.tensor(values, requires_grad=True)
        for channel in (1, 3, 6):
            loss = semantic_loss(feature, channel)
            derivative, = torch.autograd.grad(loss, feature)
            self.assertAlmostEqual(float(loss.detach()), numpy_components(values, channel).sum(), places=13)
            np.testing.assert_array_equal(derivative.numpy(), feature_cotangent(values, channel))

    def test_invalid_features_or_channel_rejected(self):
        values = np.ones((1, 5, 3, 4))
        for feature, channel in ((values, 0), (values, 4), (values, True), (values, 1.5),
                                 (values[0], 2), (values[:, :, :0], 2), (values * np.nan, 2)):
            with self.assertRaises(ValueError):
                numpy_components(feature, channel)
            with self.assertRaises(ValueError):
                feature_cotangent(feature, channel)

    def test_uint8_import_preserves_native_pixels_without_normalization(self):
        values = np.full((300, 200, 3), 127, dtype=np.uint8)
        values[0, 0] = [0, 128, 255]
        tensor = uint8_tensor(Image.fromarray(values))
        self.assertEqual(tensor.shape, (1, 3, 300, 200))
        self.assertEqual(tensor.dtype, np.float32)
        np.testing.assert_array_equal(tensor[0, :, 0, 0], np.array([0, 128, 255], dtype=np.float32) / 255)
        self.assertEqual(tensor[0, 0, 1, 1], np.float32(127) / 255)

    def test_bad_image_shapes_and_dtypes_rejected(self):
        for image in (np.zeros((300, 200)), np.zeros((300, 200, 3)),
                      np.zeros((48, 48, 3), dtype=np.uint8), np.zeros((300, 200, 4), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                uint8_tensor(image)

    def test_all_six_semantic_recipes_and_both_current_precisions_are_fixed(self):
        self.assertEqual(NAMES, ('net', 'square', 'cloud', 'flower', 'fluffy', 'ribbon'))
        self.assertEqual(VARIANTS, ('source_float', 'current_float', 'current_u8', 'published_u8'))
        for name in NAMES:
            parameters = resolve_example(name)['parameters']
            self.assertEqual(parameters['w_content'], 1)
            self.assertEqual(parameters['w_style'], 0)


if __name__ == '__main__':
    unittest.main()
