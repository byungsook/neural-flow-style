from neural_flow_style.paths import source_file
import ast
import hashlib
import itertools
from pathlib import Path
import unittest

import numpy as np
import torch

from neural_flow_style.features.normalize import downsample, laplacian_normalize, public_kernel, same_padding, upsample
from neural_flow_style.validation.public_normalize import difference, oracle_normalize


def kernel_fixture() -> np.ndarray:
    octant = np.array([[[1, 2, 3], [2, 6, 8], [3, 8, 10]],
                      [[2, 6, 8], [6, 16, 20], [8, 20, 27]],
                      [[3, 8, 10], [8, 20, 27], [10, 27, 36]]], dtype=np.float32)
    indices = [0, 1, 2, 1, 0]
    integers = octant[np.ix_(indices, indices, indices)]
    return (integers / np.float32(1054)).astype(np.float64)


def convolution_matrix(shape: tuple) -> tuple[np.ndarray, tuple]:
    output_shape = tuple((size + 1) // 2 for size in shape)
    matrix = np.zeros((int(np.prod(output_shape)), int(np.prod(shape))), dtype=np.float64)
    coefficients = kernel_fixture()
    for output_index in np.ndindex(output_shape):
        row = np.ravel_multi_index(output_index, output_shape)
        for offset in np.ndindex((5, 5, 5)):
            position = tuple(2 * center + delta - (2 if size % 2 else 1)
                             for center, delta, size in zip(output_index, offset, shape))
            if all(0 <= coordinate < size for coordinate, size in zip(position, shape)):
                matrix[row, np.ravel_multi_index(position, shape)] = coefficients[offset]
    return matrix, output_shape


def matrix_normalize(field: np.ndarray, levels: int) -> np.ndarray:
    if levels == 0:
        return field / max(float(np.abs(field).mean()), 1e-7)
    residuals = []
    coarse = field
    for _ in range(levels):
        matrix, dimensions = convolution_matrix(coarse.shape[-3:])
        low = (coarse.reshape(field.shape[1], -1) @ matrix.T).reshape(1, field.shape[1], *dimensions)
        expanded = (low.reshape(field.shape[1], -1) @ (matrix * 5)).reshape(coarse.shape)
        residuals.append((coarse - expanded, matrix))
        coarse = low
    result = coarse / max(float(np.sqrt(np.mean(coarse ** 2))), 1e-10)
    for residual, matrix in reversed(residuals):
        result = (result.reshape(field.shape[1], -1) @ (matrix * 5)).reshape(residual.shape)
        result += residual / max(float(np.sqrt(np.mean(residual ** 2))), 1e-10)
    return result


class PublicNormalizerTests(unittest.TestCase):
    def test_kernel_matches_independent_numeric_fixture_not_binomial(self):
        field = torch.zeros((1, 3, 2, 2, 2), dtype=torch.float64)
        weights = public_kernel(field).numpy()
        np.testing.assert_array_equal(weights, np.broadcast_to(kernel_fixture(), (3, 1, 5, 5, 5)))
        integers = np.rint(kernel_fixture() * 1054).astype('<i4')
        self.assertEqual(hashlib.sha256(integers.tobytes()).hexdigest(),
                         '62e3108356337cdb986a2cd0cfbe36ba2b4b909fad0131c48bd58aeae670d443')
        for permutation in itertools.permutations(range(3)):
            np.testing.assert_array_equal(integers, integers.transpose(permutation))

    def test_same_padding_even_odd_and_singleton(self):
        self.assertEqual(same_padding((200, 300, 200)), ((1, 2), (1, 2), (1, 2)))
        self.assertEqual(same_padding((111, 166, 111)), ((2, 2), (1, 2), (2, 2)))
        self.assertEqual(same_padding((1, 2, 3)), ((2, 2), (1, 2), (2, 2)))
        for invalid in ((1, 2), (0, 2, 3), (True, 2, 3), (1., 2, 3)):
            with self.assertRaises(ValueError):
                same_padding(invalid)

    def test_down_and_up_match_explicit_convolution_matrix(self):
        generator = np.random.default_rng(409)
        for shape in ((1, 1, 1), (2, 3, 4), (4, 6, 8), (5, 7, 9), (7, 8, 9)):
            matrix, dimensions = convolution_matrix(shape)
            field = torch.from_numpy(generator.normal(size=(1, 3, *shape)))
            low = torch.from_numpy(generator.normal(size=(1, 3, *dimensions)))
            kernel = public_kernel(field)
            expected_down = (field.numpy().reshape(3, -1) @ matrix.T).reshape(1, 3, *dimensions)
            expected_up = (low.numpy().reshape(3, -1) @ (matrix * 5)).reshape(field.shape)
            np.testing.assert_allclose(downsample(field, kernel).numpy(), expected_down, atol=2e-15, rtol=2e-13)
            np.testing.assert_allclose(upsample(low, shape, kernel).numpy(), expected_up, atol=2e-15, rtol=2e-13)

    def test_transpose_is_the_adjoint_with_factor_five(self):
        generator = torch.Generator().manual_seed(919)
        for shape in ((6, 7, 8), (7, 8, 9)):
            field = torch.randn((1, 3, *shape), generator=generator, dtype=torch.float64, requires_grad=True)
            kernel = public_kernel(field)
            low = downsample(field, kernel)
            cotangent = torch.randn(low.shape, generator=generator, dtype=torch.float64)
            gradient, = torch.autograd.grad((low * cotangent).sum(), field)
            torch.testing.assert_close(upsample(cotangent, shape, kernel), gradient * 5, rtol=2e-13, atol=2e-15)

    def test_multilevel_normalization_matches_independent_matrix_oracle(self):
        generator = np.random.default_rng(502)
        for channels, shape, levels in ((1, (4, 5, 6), 0), (3, (4, 5, 6), 1),
                                        (1, (5, 6, 7), 3), (5, (3, 4, 5), 2)):
            field = generator.normal(size=(1, channels, *shape))
            expected = matrix_normalize(field, levels)
            actual = laplacian_normalize(torch.from_numpy(field), levels).numpy()
            np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-12)

    def test_full_grid_stencil_oracle_matches_matrix_oracle(self):
        generator = np.random.default_rng(66)
        for shape, channels, levels in (((4, 5, 6), 1, 3), ((5, 6, 7), 3, 2), ((1, 1, 1), 1, 2)):
            field = generator.normal(size=(1, channels, *shape))
            np.testing.assert_allclose(oracle_normalize(field, levels), matrix_normalize(field, levels),
                                       atol=2e-13, rtol=2e-12)

    def test_metrics_reject_malformed_or_nonfinite_arrays(self):
        field = np.ones((2, 3))
        self.assertEqual(difference(field, field), {'relative_l2': 0, 'relative_max': 0})
        self.assertEqual(difference(2 * field, field), {'relative_l2': 1, 'relative_max': 1})
        for invalid in (field[:1], np.full_like(field, np.nan), np.full_like(field, np.inf)):
            with self.assertRaises(ValueError):
                difference(invalid, field)

    def test_directional_derivative_and_input_immutability(self):
        generator = torch.Generator().manual_seed(220)
        field = torch.randn((1, 3, 5, 6, 7), generator=generator, dtype=torch.float64, requires_grad=True)
        saved = field.detach().clone()
        direction = torch.randn(field.shape, generator=generator, dtype=torch.float64)
        cotangent = torch.randn(field.shape, generator=generator, dtype=torch.float64)
        loss = (laplacian_normalize(field, 2) * cotangent).mean()
        gradient, = torch.autograd.grad(loss, field)
        derivative = (gradient * direction).sum()
        epsilon = 1e-5
        finite_difference = ((laplacian_normalize(field.detach() + epsilon * direction, 2)
                              - laplacian_normalize(field.detach() - epsilon * direction, 2)) * cotangent).mean() / (2 * epsilon)
        torch.testing.assert_close(derivative, finite_difference, atol=1e-10, rtol=1e-7)
        torch.testing.assert_close(field.detach(), saved, atol=0, rtol=0)

    def test_zero_forward_and_no_level_mean_abs_branch(self):
        field = torch.zeros((1, 3, 4, 5, 6))
        for levels in (0, 1, 3):
            torch.testing.assert_close(laplacian_normalize(field, levels), field, atol=0, rtol=0)
        field[0, 0, 1, 1, 1] = 2
        torch.testing.assert_close(laplacian_normalize(field, 0), field / field.abs().mean())

    def test_invalid_data_and_target_shape_are_rejected(self):
        valid = torch.zeros((1, 1, 4, 5, 6))
        invalid = [valid[0], valid.expand(2, -1, -1, -1, -1), valid.expand(1, 2, -1, -1, -1),
                   valid.to(torch.float16), valid[..., :0], torch.full_like(valid, float('nan'))]
        for field in invalid:
            with self.assertRaises(ValueError):
                laplacian_normalize(field)
        for levels in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                laplacian_normalize(valid, levels)
        with self.assertRaises(ValueError):
            upsample(valid, (10, 10, 12), public_kernel(valid))

    def test_implementation_requires_only_torch_and_stdlib(self):
        tree = ast.parse(source_file('tnst_public_normalize.py').read_text())
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.add((node.module or '').split('.')[0])
        self.assertLessEqual(modules, {'torch', '__future__'})


if __name__ == '__main__':
    unittest.main()
