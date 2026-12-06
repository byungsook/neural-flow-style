import unittest

import numpy as np

from neural_flow_style.rendering.implicit_liquid import level_set


class ImplicitGridContractTests(unittest.TestCase):
    def test_native_cell_centers_survive_node_mapping_and_vacuum_collar(self):
        density = np.linspace(0, 1, 60, dtype=np.float32).reshape(3, 4, 5)
        domain = np.asarray([10.0, 8.0, 6.0])
        field, lower, scale = level_set(density, domain, 0.25)
        np.testing.assert_array_equal(field[1:-1, 1:-1, 1:-1], 0.25 - density)
        self.assertEqual(field.dtype, np.float32)
        self.assertTrue(np.all(field[0] == 0.25) and np.all(field[-1] == 0.25))
        for axis, count in enumerate(density.shape[::-1]):
            node_positions = lower[axis] + np.arange(1, count + 1) * scale[axis] / (count + 1)
            np.testing.assert_allclose(node_positions, (np.arange(count) + 0.5) * domain[axis] / count)

    def test_empty_invalid_and_unbounded_level_sets_are_rejected(self):
        good = np.ones((3, 4, 5), dtype=np.float32)
        for density, domain, threshold in (
            (good * 0, [1.0, 1.0, 1.0], 0.2),
            (good, [1.0, 0.0, 1.0], 0.2),
            (good, [1.0, 1.0, 1.0], 1.0),
            (good.astype(np.float64), [1.0, 1.0, 1.0], 0.2),
            (good * np.nan, [1.0, 1.0, 1.0], 0.2),
        ):
            with self.assertRaises(ValueError):
                level_set(density, domain, threshold)
