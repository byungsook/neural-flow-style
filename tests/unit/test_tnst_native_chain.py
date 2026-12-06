from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from neural_flow_style.validation.native_chain import convergence_record, fixed_directions, measure
from neural_flow_style.validation.transport import EPSILONS


class NativeChainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_directions_are_reproducible_full_shape_unit_length(self):
        first = fixed_directions((1, 3, 2, 4, 5), 78)
        second = fixed_directions((1, 3, 2, 4, 5), 78)
        self.assertEqual(len(first), 2)
        for actual, expected in zip(first, second):
            self.assertEqual(actual.dtype, torch.float64)
            self.assertEqual(actual.shape, (1, 3, 2, 4, 5))
            self.assertAlmostEqual(float(actual.norm()), 1.)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertFalse(torch.equal(first[0], first[1]))
        for shape, seed in (((2, 3, 4, 5, 6), 1), ((1, 0, 4, 5, 6), 1), ((1, 1, 2, 3, 4), True)):
            with self.assertRaises(ValueError):
                fixed_directions(shape, seed)

    def test_all_steps_retained_and_finest_two_gate_unmodified(self):
        losses = [[2 * epsilon, -2 * epsilon] for epsilon in EPSILONS]
        self.assertTrue(convergence_record(2., losses)['passed'])
        losses[0] = [20., -20.]
        result = convergence_record(2., losses)
        self.assertTrue(result['passed'])
        self.assertGreater(result['samples'][0]['absolute_error'], 1.)
        losses[-2] = [20., -20.]
        self.assertFalse(convergence_record(2., losses)['passed'])

    def test_reversed_gradient_and_nonfinite_are_not_accepted(self):
        losses = [[epsilon, -epsilon] for epsilon in EPSILONS]
        self.assertFalse(convergence_record(-1., losses)['passed'])
        with self.assertRaises(ValueError):
            convergence_record(1., losses[:-1])
        with self.assertRaises(ValueError):
            convergence_record(np.nan, losses)
        losses[-1] = [np.inf, 0.]
        with self.assertRaises(ValueError):
            convergence_record(1., losses)

    def test_small_directional_signal_is_reported_not_hidden(self):
        result = convergence_record(0., [[0., 0.] for _ in EPSILONS])
        self.assertTrue(result['passed'])
        self.assertFalse(result['signal_above_absolute_floor'])
        self.assertEqual(result['analytic_absolute_signal'], 0.)

    def test_full_view_gradient_and_numerics_are_saved_independently(self):
        potential = torch.arange(24, dtype=torch.float64).reshape(1, 1, 2, 3, 4) / 24
        original = potential.clone()
        directions = fixed_directions(tuple(potential.shape), 981)
        cameras = [(index, index + 1) for index in range(9)]

        def loss(field, camera):
            return (field.square() * camera[1]).sum()

        messages = []
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            result = measure(loss, potential, cameras, directions, directory, messages.append)
            self.assertTrue(result['passed'])
            self.assertTrue(result['loss_repeat_exact'])
            np.testing.assert_allclose(np.load(directory / 'gradient_mean.npy', allow_pickle=False), potential.numpy() * 10)
            for record in result['directions']:
                self.assertEqual(len(record['views']), 9)
                with np.load(directory / f'losses-{record["direction"]}.npz', allow_pickle=False) as archive:
                    self.assertEqual(archive['perturbed'].shape, (6, 2, 9))
                    np.testing.assert_array_equal(archive['base'], archive['repeated'])
            self.assertEqual(len(messages), 9 + 2 * len(EPSILONS))
        torch.testing.assert_close(potential, original, rtol=0, atol=0)
        self.assertFalse(potential.requires_grad)

    def test_wrong_autograd_is_rejected_even_when_view_mean_cancels(self):
        class Incorrect(torch.autograd.Function):
            @staticmethod
            def forward(context, field):
                return field.clone()

            @staticmethod
            def backward(context, gradient):
                return -gradient

        potential = torch.ones((1, 1, 2, 2, 2), dtype=torch.float64)
        directions = [torch.ones_like(potential) / potential.numel() ** .5] * 2

        def loss(field, camera):
            return Incorrect.apply(field).sum() * camera[0]

        with tempfile.TemporaryDirectory() as temporary:
            result = measure(loss, potential, [(1, 0), (-1, 0)], directions, Path(temporary), lambda message: None)
            self.assertFalse(result['passed'])
            self.assertTrue(all(record['mean']['passed'] for record in result['directions']))
            self.assertFalse(any(view['passed'] for record in result['directions'] for view in record['views']))

    def test_float32_and_mismatched_directions_are_rejected(self):
        potential = torch.ones((1, 1, 2, 2, 2), dtype=torch.float64)
        directions = fixed_directions(tuple(potential.shape), 9)
        with tempfile.TemporaryDirectory() as temporary:
            for field, selected in ((potential.float(), directions), (potential, directions[:1]),
                                    (potential, [directions[0][:, :, :1]] * 2)):
                with self.assertRaises(ValueError):
                    measure(lambda field, camera: field.sum(), field, [(0, 0)], selected, Path(temporary), lambda message: None)

    def test_shared_forward_preserves_per_view_values_and_rejects_missing_cameras(self):
        potential = torch.ones((1, 1, 2, 2, 2), dtype=torch.float64)
        directions = fixed_directions(tuple(potential.shape), 99)
        cameras = [(1, 0), (2, 0)]

        def loss(field, camera):
            return field.square().sum() * camera[0]

        def shared(field, selected):
            value = field.square().sum()
            return [float(value * camera[0]) for camera in selected]

        with tempfile.TemporaryDirectory() as temporary:
            first, second, invalid = [Path(temporary) / name for name in ('first', 'second', 'invalid')]
            for directory in (first, second, invalid):
                directory.mkdir()
            separate = measure(loss, potential, cameras, directions, first, lambda message: None)
            reused = measure(loss, potential, cameras, directions, second, lambda message: None, shared)
            self.assertEqual(separate, reused)
            with self.assertRaises(ValueError):
                measure(loss, potential, cameras, directions, invalid, lambda message: None, lambda field, views: [1.])


if __name__ == '__main__':
    unittest.main()
