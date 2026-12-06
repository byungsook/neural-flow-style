import itertools
import unittest

import numpy as np
import torch

from neural_flow_style.transport.operators import maccormack as corrected_maccormack
from neural_flow_style.transport.source_transport import maccormack, normalized_grid, normalized_index_bounds, sample, semi_lagrangian
from neural_flow_style.validation.public_transport import scipy_components


def oracle_sample(field, coordinates):
    shape = np.array(field.shape[2:])
    result = np.empty((1, field.shape[1], *coordinates.shape[1:4]), dtype=np.float64)
    for output_index in np.ndindex(*coordinates.shape[1:4]):
        normalized = coordinates[(0, *output_index)][::-1]
        position = np.clip((normalized + 1) * (shape - 1) / 2, 0, shape - 1)
        lower = np.floor(position).astype(int)
        fraction = position - lower
        interpolated = np.zeros(field.shape[1], dtype=np.float64)
        for offset in itertools.product((0, 1), repeat=3):
            source_index = np.minimum(lower + offset, shape - 1)
            coefficient = np.prod(np.where(offset, fraction, 1 - fraction))
            interpolated += field[(0, slice(None), *source_index)] * coefficient
        result[(0, slice(None), *output_index)] = interpolated
    return result


def oracle_grid(shape):
    storage_axes = np.meshgrid(*(np.linspace(-1, 1, size) for size in shape), indexing='ij')
    return np.stack(storage_axes[::-1], axis=-1)[None]


def oracle_bounds(field, velocity):
    lower = np.empty_like(field)
    upper = np.empty_like(field)
    for index in np.ndindex(*field.shape[2:]):
        region = tuple(slice(start, min(start + 2, extent)) for start, extent in zip(index, field.shape[2:]))
        values = field[(0, slice(None), *region)].reshape(field.shape[1], -1)
        lower[(0, slice(None), *index)] = values.min(axis=1)
        upper[(0, slice(None), *index)] = values.max(axis=1)
    coordinates = np.trunc(oracle_grid(field.shape[2:]) - np.moveaxis(velocity, 1, -1))
    return oracle_sample(lower, coordinates), oracle_sample(upper, coordinates)


def oracle_transport(field, velocity):
    coordinates = oracle_grid(field.shape[2:])
    displacement = np.moveaxis(velocity, 1, -1)
    forward = oracle_sample(field, coordinates - displacement)
    backward = oracle_sample(forward, coordinates + displacement)
    corrected = forward + .5 * (field - backward)
    lower, upper = oracle_bounds(field, velocity)
    fallback = (corrected < lower) | (corrected > upper)
    return np.where(fallback, forward, corrected), fallback


class PublicTransportTests(unittest.TestCase):
    def fixture(self, shape=(3, 4, 5), channels=2, dtype=torch.float64):
        generator = torch.Generator().manual_seed(918)
        field = torch.randn((1, channels, *shape), generator=generator, dtype=dtype)
        velocity = torch.rand((1, 3, *shape), generator=generator, dtype=dtype) * .25 + .03125
        return field, velocity

    def test_sampling_matches_independent_border_interpolation_on_anisotropic_fields(self):
        for shape in ((3, 4, 5), (4, 5, 6), (1, 3, 1)):
            field, velocity = self.fixture(shape)
            coordinates = torch.from_numpy(oracle_grid(shape)) - velocity.movedim(1, -1) * 8
            expected = oracle_sample(field.numpy(), coordinates.numpy())
            np.testing.assert_allclose(sample(field, coordinates).numpy(), expected, atol=4e-14, rtol=1e-13)

    def test_normalized_truncation_samples_center_instead_of_local_donor_cells(self):
        for width in (5, 6):
            field = torch.arange(width, dtype=torch.float64).reshape(1, 1, 1, 1, width).expand(1, 1, 3, 3, width)
            for coordinate in (-.9, -.01, .01, .9):
                desired = torch.full_like(normalized_grid(field), coordinate)
                velocity = (normalized_grid(field) - desired).movedim(-1, 1)
                lower, upper = normalized_index_bounds(field, velocity)
                torch.testing.assert_close(lower, torch.full_like(field, (width - 1) / 2), rtol=0, atol=0)
                torch.testing.assert_close(upper, torch.full_like(field, (width + 1) / 2), rtol=0, atol=0)

    def test_same_pooling_uses_positive_side_padding_without_zero_contamination(self):
        for sign in (-1, 1):
            field = sign * torch.arange(1, 61, dtype=torch.float64).reshape(1, 1, 3, 4, 5)
            velocity = torch.zeros((1, 3, 3, 4, 5), dtype=torch.float64)
            expected = oracle_bounds(field.numpy(), velocity.numpy())
            for actual, target in zip(normalized_index_bounds(field, velocity), expected):
                np.testing.assert_allclose(actual.numpy(), target, atol=1e-13, rtol=0)
                self.assertEqual(actual[0, 0, -1, -1, -1], field[0, 0, -1, -1, -1])

    def test_nonzero_maccormack_matches_independent_forward_backward_and_bounds(self):
        for dtype in (torch.float32, torch.float64):
            field, velocity = self.fixture(dtype=dtype)
            expected, fallback = oracle_transport(field.numpy().astype(np.float64), velocity.numpy().astype(np.float64))
            self.assertTrue(fallback.any())
            self.assertTrue((~fallback).any())
            tolerance = 3e-6 if dtype == torch.float32 else 2e-13
            np.testing.assert_allclose(maccormack(field, velocity).numpy(), expected, atol=tolerance, rtol=tolerance)

    def test_source_limiter_is_distinct_from_corrected_donor_limiter(self):
        field, velocity = self.fixture()
        expected, _ = oracle_transport(field.numpy(), velocity.numpy())
        np.testing.assert_allclose(maccormack(field, velocity).numpy(), expected, atol=2e-13, rtol=2e-13)
        self.assertGreater(float((maccormack(field, velocity) - corrected_maccormack(field, velocity)).abs().max()), .01)

    def test_native_scipy_oracle_matches_independent_scalar_stencils(self):
        for shape in ((3, 4, 5), (4, 5, 6), (1, 3, 1)):
            field, velocity = self.fixture(shape)
            expected, fallback = oracle_transport(field.numpy(), velocity.numpy())
            measured = scipy_components(field.numpy(), velocity.numpy(), oracle_grid(shape))
            np.testing.assert_allclose(measured['result'], expected, atol=2e-13, rtol=2e-13)
            np.testing.assert_array_equal(measured['fallback'], fallback)

    def test_zero_motion_and_constant_fields(self):
        field, _ = self.fixture((3, 5, 5))
        zero = torch.zeros((1, 3, 3, 5, 5), dtype=field.dtype)
        torch.testing.assert_close(maccormack(field, zero), field, atol=0, rtol=0)
        _, velocity = self.fixture((3, 5, 5))
        for constant in (-2., 0., 3.):
            values = torch.full_like(field, constant)
            torch.testing.assert_close(maccormack(values, velocity * 8), values, atol=3e-14, rtol=0)

    def test_sampler_field_adjoint_matches_independent_dense_matrix(self):
        shape = (2, 3, 2)
        field, velocity = self.fixture(shape, channels=1)
        coordinates = oracle_grid(shape) - np.moveaxis(velocity.numpy(), 1, -1)
        columns = []
        for index in range(field.numel()):
            basis = np.zeros(tuple(field.shape), dtype=np.float64)
            basis.flat[index] = 1
            columns.append(oracle_sample(basis, coordinates).ravel())
        matrix = np.stack(columns, axis=1)
        field.requires_grad_()
        cotangent = torch.linspace(-.7, 1.1, field.numel(), dtype=field.dtype).reshape_as(field)
        output = sample(field, torch.from_numpy(coordinates))
        actual, = torch.autograd.grad((output * cotangent).sum(), field)
        np.testing.assert_allclose(actual.numpy().ravel(), matrix.T @ cotangent.numpy().ravel(), atol=2e-14, rtol=1e-13)

    def test_sampler_and_selected_limiter_branches_pass_joint_gradient_check(self):
        field, velocity = self.fixture((2, 3, 3), channels=1)
        field.requires_grad_()
        velocity.requires_grad_()
        for operation in (semi_lagrangian, maccormack):
            self.assertTrue(torch.autograd.gradcheck(operation, (field, velocity), eps=1e-6,
                                                    atol=2e-6, rtol=2e-5, fast_mode=True))

    def test_unlimited_switch_repeat_and_noncontiguous_inputs_are_preserved(self):
        field, velocity = self.fixture()
        field = field.transpose(2, 3)
        velocity = velocity.transpose(2, 3)
        saved_field, saved_velocity = field.clone(), velocity.clone()
        forward = semi_lagrangian(field, velocity)
        expected = forward + .5 * (field - semi_lagrangian(forward, -velocity))
        torch.testing.assert_close(maccormack(field, velocity, limited=False), expected, atol=0, rtol=0)
        torch.testing.assert_close(maccormack(field, velocity), maccormack(field, velocity), atol=0, rtol=0)
        torch.testing.assert_close(field, saved_field, atol=0, rtol=0)
        torch.testing.assert_close(velocity, saved_velocity, atol=0, rtol=0)

    def test_malformed_nonfinite_or_mismatched_inputs_are_rejected(self):
        field, velocity = self.fixture()
        for invalid in (field[0], field.expand(2, -1, -1, -1, -1), field.long(), field[:, :0], field * torch.nan):
            with self.assertRaises(ValueError):
                maccormack(invalid, velocity)
        for invalid in (velocity[:, :2], velocity.float(), velocity * torch.inf):
            with self.assertRaises(ValueError):
                maccormack(field, invalid)
        with self.assertRaises(ValueError):
            maccormack(field, velocity, limited=1)
        with self.assertRaises(ValueError):
            sample(field, torch.zeros((1, 2, 3, 4, 2), dtype=field.dtype))


if __name__ == '__main__':
    unittest.main()
