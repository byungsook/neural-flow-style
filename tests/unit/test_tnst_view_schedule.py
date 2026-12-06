import unittest

import numpy as np

from neural_flow_style.validation.view_schedule import FUNCTIONS, same_rng, schedule, source_sampler
from neural_flow_style.recipes.catalog import resolve_example


class FakeSampler:
    def __init__(self, random_state, **kwargs):
        self.random_state = random_state

    def sample(self):
        return self.random_state.random_sample((10, 2))


def fake_reference(phi0, phi1, phi_unit, theta0, theta1, theta_unit, sample_type, rng, nv):
    points = FakeSampler(rng).sample()
    sampled = [{'phi': float(point[1] + phi0), 'theta': float(point[0] + theta0)} for point in points]
    sampled.append({'phi': float((phi1 - phi0) / 2), 'theta': float((theta1 - theta0) / 2)})
    return None, sampled[-nv:]


class ViewScheduleTests(unittest.TestCase):
    def test_cached_reference_and_on_demand_port_have_same_full_sequence(self):
        parameters = {**resolve_example('fire_seq')['parameters'], 'iter': 2, 'num_frames': 3, 'octave_n': 2}
        arrays, result = schedule(parameters, fake_reference, FakeSampler)
        self.assertEqual(arrays['reference'].shape, (12, 9, 2))
        self.assertTrue(result['exact'])
        self.assertTrue(result['rng_after_matching_draws_exact'])
        self.assertTrue(result['lookahead_exact'])
        self.assertFalse(np.array_equal(arrays['reference'][0], arrays['reference'][1]))

    def test_changed_frame_sampling_is_not_accepted(self):
        def shifted(*args, **kwargs):
            result = fake_reference(*args, **kwargs)
            result[1][0]['phi'] += .01
            return result

        parameters = {**resolve_example('net')['parameters'], 'iter': 1, 'octave_n': 1}
        _, result = schedule(parameters, shifted, FakeSampler)
        self.assertFalse(result['exact'])
        self.assertFalse(result['lookahead_exact'])

    def test_rng_comparison_includes_position_and_cached_gaussian(self):
        first, second = np.random.RandomState(1), np.random.RandomState(1)
        self.assertTrue(same_rng(first, second))
        first.uniform()
        self.assertFalse(same_rng(first, second))
        second.uniform()
        self.assertTrue(same_rng(first, second))
        state = list(second.get_state())
        state[-1] = .1
        second.set_state(tuple(state))
        self.assertFalse(same_rng(first, second))

    def test_non_catalog_sampling_rejected(self):
        for override in ({'rotate': False}, {'sample_type': 'uniform'}, {'v_batch': 2}):
            with self.assertRaises(ValueError):
                schedule({**resolve_example('net')['parameters'], **override}, fake_reference, FakeSampler)

    def test_only_named_functions_are_executed_not_top_level_framework_imports(self):
        source = 'raise RuntimeError("must not execute module")\nimport framework_not_installed\n'
        source += '\n'.join(f'def {name}():\n    return 7\n' for name in FUNCTIONS)
        self.assertEqual(source_sampler(source, FakeSampler)(), 7)

    def test_incomplete_duplicate_decorated_or_importing_function_set_rejected(self):
        source = '\n'.join(f'def {name}():\n    return 7\n' for name in FUNCTIONS)
        for invalid in ('', source + '\ndef rot_mat():\n    return 8\n',
                        source.replace('def rot_mat():', '@decorator\ndef rot_mat():'),
                        source.replace('return 7', 'import another_framework\n    return 7', 1)):
            with self.assertRaises(ValueError):
                source_sampler(invalid, FakeSampler)


if __name__ == '__main__':
    unittest.main()
