import unittest

import torch

from neural_flow_style.features.inception import response_normalize, same_padding, semantic_loss


class InceptionOperatorTests(unittest.TestCase):
    def test_same_padding_even_and_odd(self):
        for height, width in ((64, 64), (65, 49), (300, 200)):
            for stride in (1, 2):
                image = torch.zeros(1, 3, height, width)
                padded = same_padding(image, (7, 7), (stride, stride))
                result = torch.nn.functional.conv2d(padded, torch.ones(1, 3, 7, 7), stride=stride)
                self.assertEqual(tuple(result.shape[-2:]), ((height + stride - 1) // stride, (width + stride - 1) // stride))

    def test_max_pool_padding_does_not_introduce_zero(self):
        image = torch.full((1, 1, 4, 4), -3.)
        padded = same_padding(image, (3, 3), (2, 2), float('-inf'))
        result = torch.nn.functional.max_pool2d(padded, 3, 2)
        self.assertTrue(torch.equal(result, torch.full_like(result, -3.)))

    def test_near_tie_can_change_pool_gradient_without_large_forward_error(self):
        peak = torch.nextafter(torch.tensor(1.), torch.tensor(2.)).item()
        first = torch.tensor([1., peak], requires_grad=True).view(1, 1, 1, 2)
        second = torch.tensor([peak, 1.], requires_grad=True).view(1, 1, 1, 2)
        first_output = torch.nn.functional.max_pool2d(first, (1, 2))
        second_output = torch.nn.functional.max_pool2d(second, (1, 2))
        torch.testing.assert_close(first_output, second_output, rtol=0, atol=0)
        first_gradient, = torch.autograd.grad(first_output.sum(), first)
        second_gradient, = torch.autograd.grad(second_output.sum(), second)
        torch.testing.assert_close(first_gradient.flatten(), torch.tensor([0., 1.]))
        torch.testing.assert_close(second_gradient.flatten(), torch.tensor([1., 0.]))

    def test_lrn_eleven_channel_window(self):
        image = torch.arange(1., 15., dtype=torch.float64).view(1, 14, 1, 1)
        actual = response_normalize(image, 5, .0001, .5, 2.)
        expected = torch.empty_like(image)
        for channel in range(14):
            window = image[:, max(0, channel - 5):min(14, channel + 6)]
            expected[:, channel] = image[:, channel] / (2 + .0001 * window.square().sum()).sqrt()
        torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)

    def test_semantic_suppression_groups_have_separate_means(self):
        feature = torch.tensor([-2., 3., 5., -7., 11.], requires_grad=True).view(1, 5, 1, 1)
        loss = semantic_loss(feature, 2)
        self.assertAlmostEqual(float(loss.detach()), -5 + 2.5 + 9)
        gradient, = torch.autograd.grad(loss, feature)
        torch.testing.assert_close(gradient.flatten(), torch.tensor([-.5, .5, -1., -.5, .5]))

    def test_semantic_channel_validation(self):
        for channel in (-1, 0, 4, 5):
            with self.assertRaises(ValueError):
                semantic_loss(torch.ones(1, 5, 2, 2), channel)

    def test_lrn_backward(self):
        generator = torch.Generator().manual_seed(12)
        image = torch.randn(1, 13, 2, 3, generator=generator, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda value: response_normalize(value, 5, .0001, .5, 2.), (image,)))


if __name__ == '__main__':
    unittest.main()
