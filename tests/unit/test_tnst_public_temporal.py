from neural_flow_style.paths import source_file
import ast
from pathlib import Path
import unittest

import numpy as np
import torch

from neural_flow_style.transport.primitives import advect
from neural_flow_style.validation.public_temporal import snapshot_average
from neural_flow_style.optimization.temporal import interval_path, ordered_average


def zero_motion_matrix(frame_count: int, window_size: int) -> np.ndarray:
    radius = (window_size - 1) // 2
    lower = np.eye(frame_count, dtype=np.float64)
    upper = np.zeros((frame_count, frame_count), dtype=np.float64)
    for target in range(frame_count):
        start, end = max(0, target - radius), min(frame_count, target + radius + 1)
        weight = 1 / (end - start)
        lower[target, start:target] = -weight
        upper[target, target:end] = weight
    return np.linalg.solve(lower, upper)


class PublicTemporalTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for transfer equivalence')
    def test_device_resident_ordered_average_matches_host_round_trips_bitwise(self):
        from neural_flow_style.transport.profiles import TorchProfile, GEOMETRY_PRECISION_PROFILE
        from neural_flow_style.transport.source_transport import maccormack

        generator = torch.Generator().manual_seed(210)
        updates = [torch.randn((1, 1, 4, 5, 6), generator=generator) for _ in range(12)]
        velocities = [torch.randn((1, 3, 4, 5, 6), generator=generator) * .01 for _ in range(11)]
        expected = ordered_average(updates, velocities, 9, lambda value, velocity: maccormack(value.cuda(), velocity.cuda()).cpu())
        actual = TorchProfile(GEOMETRY_PRECISION_PROFILE).average_updates(updates, velocities, 9, 'cuda')
        for first, second in zip(expected, actual):
            torch.testing.assert_close(first, second, atol=0, rtol=0)

    def fields(self, values, dtype=torch.float64, shape=(2, 3, 4)):
        updates = [torch.full((1, 1, *shape), value, dtype=dtype) for value in values]
        velocities = [torch.zeros((1, 3, *shape), dtype=dtype) for _ in range(len(values) - 1)]
        return updates, velocities

    def test_known_three_frame_result_uses_replaced_previous_update(self):
        updates, velocities = self.fields([0., 2., 10.])
        result = ordered_average(updates, velocities, 3, lambda field, velocity: field)
        np.testing.assert_allclose([float(value.mean()) for value in result], [1, 13 / 3, 43 / 6], atol=1e-14)
        self.assertNotEqual(float(result[1].mean()), 4)
        self.assertNotEqual(float(result[2].mean()), 6)
        snapshot = snapshot_average(updates, velocities, 3, lambda field, velocity: field)
        np.testing.assert_allclose([float(value.mean()) for value in snapshot], [1, 4, 6], atol=1e-14)

    def test_interval_direction_and_composition_order(self):
        self.assertEqual(interval_path(0, 3, 5), ((0, 1), (1, 1), (2, 1)))
        self.assertEqual(interval_path(3, 0, 5), ((2, -1), (1, -1), (0, -1)))
        self.assertEqual(interval_path(2, 2, 5), ())
        updates, velocities = self.fields([0., 2., 10.])
        velocities[0].fill_(1)
        velocities[1].fill_(2)
        observed = []

        def transport(field, velocity):
            observed.append(float(velocity[0, 0, 0, 0, 0]))
            return field

        ordered_average(updates, velocities, 5, transport)
        self.assertEqual(observed, [-1, -2, -1, 1, -2, 1, 2, 2])

    def test_twenty_frame_window_nine_matches_triangular_linear_system(self):
        generator = np.random.default_rng(777)
        for frame_count, window in ((1, 9), (3, 3), (5, 9), (20, 9)):
            values = generator.normal(size=(frame_count, 1, 1, 2, 3, 4))
            updates = [torch.from_numpy(value) for value in values]
            velocities = [torch.zeros((1, 3, 2, 3, 4), dtype=torch.float64) for _ in range(frame_count - 1)]
            result = torch.stack(ordered_average(updates, velocities, window, lambda field, velocity: field)).numpy()
            matrix = zero_motion_matrix(frame_count, window)
            expected = np.tensordot(matrix, values, axes=1)
            np.testing.assert_allclose(result, expected, atol=4e-16, rtol=3e-13)

    def test_future_dependency_and_frame_order_are_not_symmetric_snapshot_averages(self):
        updates, velocities = self.fields([0., 0., 0., 0., 1.])
        result = ordered_average(updates, velocities, 3, lambda field, velocity: field)
        reversed_result = ordered_average(updates[::-1], velocities, 3, lambda field, velocity: field)[::-1]
        self.assertFalse(torch.equal(torch.stack(result), torch.stack(reversed_result)))
        self.assertEqual(float(result[1].sum()), 0)
        self.assertGreater(float(reversed_result[1].sum()), 0)

    def test_no_transport_and_single_frame_bypass_do_not_alias_input(self):
        updates, velocities = self.fields([1., 2., 3.])

        def forbidden(field, velocity):
            self.fail('Window one must not call transport')

        result = ordered_average(updates, velocities, 1, forbidden)
        for before, after in zip(updates, result):
            torch.testing.assert_close(before, after, atol=0, rtol=0)
            self.assertNotEqual(before.data_ptr(), after.data_ptr())
        ordered_average(updates[:1], [], 9, forbidden)

    def test_explicit_semilagrangian_composition_preserves_shapes_and_inputs(self):
        generator = torch.Generator().manual_seed(702)
        updates = [torch.randn((1, 3, 4, 5, 6), generator=generator, dtype=torch.float64) for _ in range(4)]
        velocities = [torch.randn((1, 3, 4, 5, 6), generator=generator, dtype=torch.float64) * .01 for _ in range(3)]
        saved = [value.clone() for value in updates + velocities]
        result = ordered_average(updates, velocities, 3, advect)
        repeat = ordered_average(updates, velocities, 3, advect)
        for before, after in zip(saved, updates + velocities):
            torch.testing.assert_close(before, after, atol=0, rtol=0)
        for first, second in zip(result, repeat):
            torch.testing.assert_close(first, second, atol=0, rtol=0)
            self.assertTrue(torch.isfinite(first).all())

    def test_adjoint_matches_triangular_system_with_zero_motion(self):
        generator = torch.Generator().manual_seed(322)
        updates = [torch.randn((1, 1, 2, 3, 4), generator=generator, dtype=torch.float64, requires_grad=True) for _ in range(5)]
        velocities = [torch.zeros((1, 3, 2, 3, 4), dtype=torch.float64) for _ in range(4)]
        result = torch.stack(ordered_average(updates, velocities, 5, lambda field, velocity: field))
        cotangent = torch.randn(result.shape, generator=generator, dtype=torch.float64)
        gradients = torch.stack(torch.autograd.grad((result * cotangent).sum(), updates))
        expected = np.tensordot(zero_motion_matrix(5, 5).T, cotangent.numpy(), axes=1)
        np.testing.assert_allclose(gradients.numpy(), expected, atol=5e-16, rtol=1e-13)

    def test_mutating_transport_cannot_modify_callers_updates_or_velocities(self):
        updates, velocities = self.fields([1., 2., 3.])
        saved = [value.clone() for value in updates + velocities]

        def mutate(field, velocity):
            field.add_(1)
            velocity.add_(2)
            return field

        ordered_average(updates, velocities, 3, mutate)
        for before, after in zip(saved, updates + velocities):
            torch.testing.assert_close(before, after, atol=0, rtol=0)

    def test_invalid_frames_windows_and_transport_results_are_rejected(self):
        updates, velocities = self.fields([1., 2., 3.])
        for window in (0, 2, -1, True, 1.5):
            with self.assertRaises(ValueError):
                ordered_average(updates, velocities, window, advect)
        for invalid in ([], velocities[:1], velocities + velocities[:1]):
            with self.assertRaises(ValueError):
                ordered_average(updates, invalid, 3, advect)
        for invalid in (torch.ones_like(updates[0], dtype=torch.float16), updates[0][0],
                        torch.full_like(updates[0], float('nan'))):
            with self.assertRaises(ValueError):
                ordered_average([invalid] + updates[1:], velocities, 3, advect)
        for transport in (lambda field, velocity: field[:, :, :1], lambda field, velocity: field.to(torch.float32),
                          lambda field, velocity: field * float('nan')):
            with self.assertRaises(ValueError):
                ordered_average(updates, velocities, 3, transport)
        for arguments in ((-1, 1, 3), (0, 3, 3), (0, 0, 0), (True, 0, 3)):
            with self.assertRaises(ValueError):
                interval_path(*arguments)

    def test_core_requires_no_implicit_transport_or_other_framework(self):
        tree = ast.parse(source_file('tnst_public_temporal.py').read_text())
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.add((node.module or '').split('.')[0])
        self.assertLessEqual(modules, {'torch', 'collections', '__future__'})


if __name__ == '__main__':
    unittest.main()
