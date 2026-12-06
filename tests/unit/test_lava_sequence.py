"""ID transport must survive reordering, deletion and independent particle births."""

import unittest

import numpy as np

from neural_flow_style.optimization.lava_sequence import carry_controls


class LavaTransportTests(unittest.TestCase):
    def test_ids_override_spatial_neighbors_and_births_are_independent(self):
        previous = dict(
            ids=np.array([9, 3], dtype=np.int64),
            positions=np.array([[0.8, 0.5, 0.5], [0.2, 0.5, 0.5]], dtype=np.float32),
            palette_control=np.array([[4.0], [-4.0]], dtype=np.float32),
        )
        current = dict(
            ids=np.array([12, 3, 9, 11], dtype=np.int64),
            positions=np.array([[0.5, 0.5, 0.5], [0.8, 0.5, 0.5], [0.2, 0.5, 0.5], [0.8, 0.5, 0.5]], dtype=np.float32),
        )
        values, mask = carry_controls(previous, current, (1.0, 1.0, 1.0))
        np.testing.assert_array_equal(mask, [False, True, True, False])
        np.testing.assert_array_equal(values[mask], [[-4.0], [4.0]])
        self.assertAlmostEqual(float(values[0, 0]), 0.0, places=5)
        self.assertGreater(float(values[3, 0]), 3.99)
        values[3, 0] = 1.0
        self.assertEqual(float(values[2, 0]), 4.0)
        self.assertEqual(float(previous["palette_control"][0, 0]), 4.0)

    def test_deleted_ids_and_a_single_neighbor(self):
        previous = dict(
            ids=np.array([20], dtype=np.int64),
            positions=np.zeros((1, 3), dtype=np.float32),
            palette_control=np.array([[2.0]], dtype=np.float32),
        )
        current = dict(ids=np.array([21, 22], dtype=np.int64), positions=np.ones((2, 3), dtype=np.float32))
        values, mask = carry_controls(previous, current, (2.0, 3.0, 4.0))
        np.testing.assert_array_equal(values, [[2.0], [2.0]])
        self.assertFalse(mask.any())

    def test_ambiguous_ids_and_nonfinite_controls_fail(self):
        previous = dict(
            ids=np.array([0, 1], dtype=np.int64),
            positions=np.zeros((2, 3), dtype=np.float32),
            palette_control=np.zeros((2, 1), dtype=np.float32),
        )
        current = dict(ids=np.array([2, 2], dtype=np.int64), positions=np.zeros((2, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            carry_controls(previous, current, (1.0, 1.0, 1.0))
        current["ids"][1] = 3
        previous["palette_control"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            carry_controls(previous, current, (1.0, 1.0, 1.0))
