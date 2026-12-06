import unittest

import torch

from neural_flow_style.particles.attributes import initial_attributes, interpolate_attributes, temporal_updates


class ParticleTemporalTests(unittest.TestCase):
    def test_births_deaths_and_sparse_ids_do_not_dilute_updates(self):
        ids = [torch.tensor([7, 19]), torch.tensor([19, 51]), torch.tensor([7, 51])]
        updates = [torch.tensor([[2.], [4.]]), torch.tensor([[8.], [10.]]), torch.tensor([[6.], [14.]])]
        actual = temporal_updates(ids, updates, 1.)
        w = torch.exp(torch.tensor(-.5))
        w2 = torch.exp(torch.tensor(-2.))
        torch.testing.assert_close(actual[0][0], (torch.tensor([2.]) + w2 * 6) / (1 + w2))
        torch.testing.assert_close(actual[0][1], (torch.tensor([4.]) + w * 8) / (1 + w))
        torch.testing.assert_close(actual[1][1], (torch.tensor([10.]) + w * 14) / (1 + w))

    def test_interpolation_uses_identity_and_never_zero_fills_missing_ids(self):
        ids = [torch.tensor([7]), torch.tensor([7, 19, 51]), torch.tensor([7, 19])]
        values = [torch.tensor([[2.]]), torch.tensor([[0.], [0.], [9.]]), torch.tensor([[6.], [8.]])]
        result = interpolate_attributes(ids, values, [0, 2])
        torch.testing.assert_close(result[1], torch.tensor([[4.], [8.], [9.]]))

    def test_shared_union_initializes_later_births_from_first_observed_colors(self):
        frames = [dict(ids=torch.tensor([7]), positions=torch.full((1, 2), .5), density=torch.ones(1, 1), color=torch.full((1, 3), .2)),
                  dict(ids=torch.tensor([7, 51]), positions=torch.full((2, 2), .5), density=torch.ones(2, 1), color=torch.tensor([[.4]*3, [.8]*3]))]
        ids, rows, values = initial_attributes(frames, 'color', 'shared')
        self.assertEqual(ids.tolist(), [7, 51])
        torch.testing.assert_close(values[0], torch.tensor([[.2]*3, [.8]*3]))
        self.assertEqual(rows[1].tolist(), [0, 1])
        _, _, separate = initial_attributes(frames, 'position', 'per-frame')
        self.assertEqual([tuple(value.shape) for value in separate], [(1, 2), (2, 2)])

    def test_invalid_duplicate_identity_is_rejected(self):
        with self.assertRaises(ValueError):
            temporal_updates([torch.tensor([7, 7])], [torch.ones(2, 3)], 1.)


if __name__ == '__main__':
    unittest.main()
