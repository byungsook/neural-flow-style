from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from neural_flow_style.validation.transport import EPSILONS, directional_converged

from neural_flow_style.optimization.torch import runtime_identity, validate_parameters, validate_resume
from neural_flow_style.optimization.checkpoint import load_checkpoint, save_checkpoint
from neural_flow_style.optimization.operations import channels, field_velocity, octaves, render, rotate_public, views
from neural_flow_style.recipes.catalog import load_catalog, resolve_example


class FakeSampler:
    def __init__(self, random_state, **kwargs):
        self.random_state = random_state

    def sample(self):
        return self.random_state.uniform(0, 1, (10, 2))


class ExampleOperationTests(unittest.TestCase):
    def test_runtime_identity_roundtrips_with_weights_only_checkpoint_loading(self):
        identity = runtime_identity('cpu')
        self.assertIs(type(identity['torch']), str)
        with tempfile.TemporaryDirectory() as temporary:
            random_state = np.random.RandomState(777)
            fields = [torch.zeros(1, 1, 3, 4, 3)]
            history = [{'octave': 0, 'step': 0}]
            save_checkpoint(temporary, fields, random_state, 0, 1, history, identity)
            restored = load_checkpoint(Path(temporary) / 'checkpoint.json', random_state, identity)
            self.assertEqual(restored['identity'], identity)
            self.assertEqual(restored['history'], history)
            torch.testing.assert_close(restored['fields'][0], fields[0])

    def test_derivative_gate_requires_both_finest_steps_and_retains_coarse_failures(self):
        samples = [{'epsilon': epsilon, 'analytic': 1., 'numeric': 2. if index < 2 else 1.}
                   for index, epsilon in enumerate(EPSILONS)]
        self.assertTrue(directional_converged(samples))
        self.assertFalse(directional_converged(samples[:-1]))
        samples[-1]['numeric'] = 1.01
        self.assertFalse(directional_converged(samples))
        samples[-1]['numeric'] = float('nan')
        self.assertFalse(directional_converged(samples))

    def test_all_eighteen_presets_have_supported_parameters(self):
        for entry in load_catalog()['examples']:
            validate_parameters(resolve_example(entry['name'])['parameters'])

    def test_public_octave_shapes_and_curl_channels(self):
        self.assertEqual(octaves((200, 300, 200), resolve_example('net')['parameters']),
                         [(61, 92, 61), (111, 166, 111), (200, 300, 200)])
        self.assertEqual(octaves((200, 300, 200), resolve_example('fire')['parameters']),
                         [(111, 166, 111), (200, 300, 200)])
        self.assertEqual(channels(resolve_example('net_str')['parameters']), 3)

    def test_public_poisson_half_range_view_is_not_silently_corrected(self):
        for name, expected in (('net', [5., 10.]), ('net_right', [5., 15.]), ('net_top', [5., 10.])):
            parameters = resolve_example(name)['parameters']
            first = views(parameters, np.random.RandomState(777), FakeSampler)
            second = views(parameters, np.random.RandomState(777), FakeSampler)
            self.assertEqual(len(first), 9)
            self.assertEqual(first, second)
            self.assertEqual(first[-1], expected)

    def test_potential_y_flip_matches_backward_y_difference(self):
        depth, height, width = torch.meshgrid(torch.arange(8.), torch.arange(12.), torch.arange(10.), indexing='ij')
        potential = (depth.square() + height.square() + width.square())[None, None]
        velocity = field_velocity(potential, 1)
        torch.testing.assert_close(velocity[0, :, 4, 3, 2], torch.tensor([5 * 12 / 10, 5., 9 * 12 / 8]))

    def test_zero_rotation_and_transmission_image(self):
        torch.manual_seed(31)
        density = torch.rand(1, 1, 4, 6, 5, dtype=torch.float64)
        torch.testing.assert_close(rotate_public(density, 0, 0), density, rtol=1e-14, atol=1e-14)
        for transmit in (.01, .1, 1.):
            value = density.numpy()[:, :, ::-1]
            image = (value * np.exp(-np.cumsum(value, axis=2) * transmit)).sum(2)
            expected = np.repeat(image / image.max(), 3, axis=1)
            np.testing.assert_allclose(render(density, transmit).numpy(), expected, rtol=1e-14, atol=1e-14)

    def test_checkpoint_supports_three_octaves_but_rejects_wrong_boundaries(self):
        state = {'identity': {'recipe': 'net'}, 'octave': 2, 'next_step': 1, 'history': [{}] * 41,
                 'fields': [torch.zeros(1, 1, 8, 12, 8)]}
        shapes = [(3, 4, 3), (4, 6, 4), (8, 12, 8)]
        validate_resume(state, state['identity'], shapes, 20, 1, 1)
        for key, value in (('next_step', 0), ('octave', 3), ('history', []), ('fields', [torch.zeros(1, 3, 8, 12, 8)])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_resume({**state, key: value}, state['identity'], shapes, 20, 1, 1)


if __name__ == '__main__':
    unittest.main()
