import copy
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from neural_flow_style.transport.primitives import gaussian_smooth, laplacian_normalize
from neural_flow_style.validation.transport import EPSILONS, admit_checks, fingerprints
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.optimization.checkpoint import load_checkpoint, save_checkpoint
from neural_flow_style.optimization.operations import deform, field_velocity
from neural_flow_style.recipes.catalog import load_catalog, resolve_example
from neural_flow_style.transport.profiles import CORRECTED_PROFILE, SOURCE_PROFILE, CUBIC_PROFILE, PROFILES, TorchProfile, apply_updates, profile_sources
from neural_flow_style.features.normalize import laplacian_normalize as source_normalize
from neural_flow_style.optimization.smoothing import smooth_gradient, smooth_masks
from neural_flow_style.transport.source_transport import maccormack, semi_lagrangian


class TorchProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(8)

    def test_selection_is_explicit_and_source_dependencies_are_fingerprinted(self):
        self.assertEqual(TorchProfile().name, CORRECTED_PROFILE)
        with self.assertRaises(ValueError):
            TorchProfile('historical-parity')
        corrected, source = source_identity(), source_identity(SOURCE_PROFILE)
        for name in profile_sources(SOURCE_PROFILE):
            self.assertIn(name, source)
            self.assertIn(name, fingerprints(SOURCE_PROFILE))
        self.assertNotIn('tnst_public_transport.py', corrected)
        self.assertIn('tnst_profiles.py', corrected)
        self.assertTrue(any('resizing' in value for value in TorchProfile(SOURCE_PROFILE).adaptations))
        self.assertTrue(any('Camera' in value for value in TorchProfile(SOURCE_PROFILE).adaptations))
        self.assertIn('tnst_public_resize.py', source_identity(CUBIC_PROFILE))
        self.assertNotIn('tnst_public_resize.py', source_identity(SOURCE_PROFILE))

    def test_deformation_dispatch_matches_explicit_scalar_and_curl_operators(self):
        generator = torch.Generator().manual_seed(821)
        density = torch.rand((1, 1, 5, 6, 7), generator=generator, dtype=torch.float64)
        for name, channels in (('net', 1), ('net_str', 3)):
            parameters = resolve_example(name)['parameters']
            potential = .03 * torch.randn((1, channels, 5, 6, 7), generator=generator, dtype=torch.float64)
            for order in (1, 2):
                parameters['adv_order'] = order
                actual = TorchProfile().deform(density, potential, parameters)
                torch.testing.assert_close(actual, deform(density, potential, parameters), rtol=0, atol=0)
                transport = maccormack if order == 2 else semi_lagrangian
                expected = transport(density, field_velocity(potential, parameters['w_field'])).clamp_min(0)
                torch.testing.assert_close(TorchProfile(SOURCE_PROFILE).deform(density, potential, parameters),
                                           expected, rtol=0, atol=0)

    def test_normalization_dispatch_preserves_layout_and_default_arithmetic(self):
        field = torch.randn((1, 3, 5, 6, 7), generator=torch.Generator().manual_seed(561))
        torch.testing.assert_close(TorchProfile().normalize_gradient(field, .6, 2),
                                   laplacian_normalize(gaussian_smooth(field, .6), 2), rtol=0, atol=0)
        torch.testing.assert_close(TorchProfile(SOURCE_PROFILE).normalize_gradient(field, .6, 2),
                                   source_normalize(smooth_gradient(field, .6), 2), rtol=0, atol=0)

    def test_source_masks_filter_all_frames_while_default_keeps_them_separate(self):
        densities = [torch.full((1, 1, 4, 5, 6), value) for value in (0., 2., 0.)]
        source = TorchProfile(SOURCE_PROFILE).prepare_masks(densities, .7, 'cpu')
        expected = smooth_masks(torch.cat(densities)[:, 0], .7)
        for index, mask in enumerate(source):
            torch.testing.assert_close(mask[0, 0], expected[index], rtol=0, atol=0)
        corrected = TorchProfile().prepare_masks(densities, .7, 'cpu')
        self.assertEqual(torch.count_nonzero(corrected[0]).item(), 0)
        self.assertGreater(source[0].min().item(), 0)
        for profile in PROFILES:
            with self.assertRaises(ValueError):
                TorchProfile(profile).prepare_masks([torch.ones(1, 3, 4, 5, 6)], .7, 'cpu')

    def test_ordered_and_snapshot_averages_differ_and_control_is_identity(self):
        updates = [torch.full((1, 1, 3, 4, 5), value, dtype=torch.float64) for value in (1., 3., 9.)]
        velocities = [torch.zeros(1, 3, 3, 4, 5, dtype=torch.float64) for _ in range(2)]
        for profile, expected in ((CORRECTED_PROFILE, (2., 13 / 3, 6.)), (SOURCE_PROFILE, (2., 14 / 3, 41 / 6)),
                                  (CUBIC_PROFILE, (2., 14 / 3, 41 / 6))):
            original = [value.clone() for value in updates]
            operations = TorchProfile(profile)
            averaged = operations.average_updates(updates, velocities, 3, 'cpu')
            control = operations.average_updates(updates, velocities, 1, 'cpu')
            for index, value in enumerate(expected):
                torch.testing.assert_close(averaged[index], torch.full_like(updates[index], value), rtol=1e-14, atol=1e-14)
                torch.testing.assert_close(control[index], updates[index], rtol=0, atol=0)
                torch.testing.assert_close(updates[index], original[index], rtol=0, atol=0)

    def test_masked_scaled_updates_precede_average_and_final_support_cleanup(self):
        masks = [torch.tensor([0., .2, 1.2]).view(1, 1, 1, 1, 3) for _ in range(2)]
        gradients = [torch.full_like(masks[0], value) for value in (1., 3.)]
        potentials = [torch.full_like(masks[0], 4.) for _ in range(2)]
        for name in PROFILES:
            operations = TorchProfile(name)
            with mock.patch.object(operations, 'normalize_gradient', side_effect=lambda field, *_: field):
                updates = [operations.gradient_update(gradient, .5, 0., 0, mask)
                           for gradient, mask in zip(gradients, masks)]
            for index, update in enumerate(updates):
                torch.testing.assert_close(update, -.5 * gradients[index] * masks[index], rtol=0, atol=0)
            aligned = [value + 2 for value in updates]
            result = apply_updates(potentials, aligned, masks, True)
            for index, field in enumerate(result):
                torch.testing.assert_close(field, (potentials[index] + aligned[index]) * masks[index].ceil(), rtol=0, atol=0)
                self.assertEqual(field.flatten()[0].item(), 0)
            unmasked = apply_updates(potentials, aligned, masks, False)
            torch.testing.assert_close(unmasked[0], potentials[0] + aligned[0], rtol=0, atol=0)

    def test_invalid_temporal_and_update_counts_are_rejected(self):
        field = torch.zeros(1, 1, 3, 4, 5)
        for profile in PROFILES:
            for updates, velocities, window in (([], [], 1), ([field], [], 2), ([field], [field], 1)):
                with self.assertRaises(ValueError):
                    TorchProfile(profile).average_updates(updates, velocities, window, 'cpu')
        with self.assertRaises(ValueError):
            apply_updates([field], [], [field], True)

    def test_cubic_volume_routing_and_native_checkpoint_noop(self):
        from neural_flow_style.features.resize import CONTRACT, resize_volume

        values = torch.rand(1, 3, 5, 7, 6)
        operations = TorchProfile(CUBIC_PROFILE)
        self.assertEqual(operations.preprocessing_contract, CONTRACT)
        torch.testing.assert_close(operations.resize_volume(values, (3, 4, 2), 'cpu'),
                                   resize_volume(values, (3, 4, 2)), rtol=0, atol=0)
        self.assertIs(operations.resize_volume(values, (5, 7, 6), 'cpu'), values)
        expected = torch.nn.functional.interpolate(values, (3, 4, 2), mode='trilinear', align_corners=True)
        for profile in (CORRECTED_PROFILE, SOURCE_PROFILE):
            torch.testing.assert_close(TorchProfile(profile).resize_volume(values, (3, 4, 2), 'cpu'), expected, rtol=0, atol=0)

    def test_certificate_rejects_other_profile_stale_source_and_wrong_device(self):
        directions = [{'name': entry['name'], 'direction': direction, 'passed': True,
                       'samples': [{'epsilon': epsilon, 'analytic': 1., 'numeric': 1.} for epsilon in EPSILONS]}
                      for entry in load_catalog()['examples'] for direction in range(2)]
        for profile in PROFILES:
            certificate = {'passed': True, 'profile': profile, 'source_sha256': fingerprints(profile),
                           'model_manifest_sha256': 'weights', 'device': 'cpu', 'checks': directions,
                           'renderer': TorchProfile(profile).renderer_metadata}
            admit_checks(certificate, profile, 'weights', 'cpu')
            for update in ({'profile': None}, {'profile': next(name for name in PROFILES if name != profile)},
                           {'source_sha256': {}}, {'device': 'cuda'}, {'checks': directions[:-1]}):
                with self.assertRaises(ValueError):
                    admit_checks({**certificate, **update}, profile, 'weights', 'cpu')

    def test_checkpoint_cannot_resume_under_different_profile(self):
        with tempfile.TemporaryDirectory() as temporary:
            identity = {'profile': CORRECTED_PROFILE, 'sources': source_identity()}
            random_state = np.random.RandomState(777)
            save_checkpoint(temporary, [torch.zeros(1, 1, 3, 4, 5)], random_state, 0, 1, [], identity)
            load_checkpoint(Path(temporary) / 'checkpoint.json', random_state, identity)
            changed = copy.deepcopy(identity)
            changed['profile'] = SOURCE_PROFILE
            with self.assertRaises(ValueError):
                load_checkpoint(Path(temporary) / 'checkpoint.json', random_state, changed)

    def test_review_and_operator_checkers_fingerprint_selected_profile(self):
        import neural_flow_style.validation.public_normalize as check_tnst_public_normalize
        import neural_flow_style.validation.public_smooth as check_tnst_public_smooth
        import neural_flow_style.validation.public_temporal as check_tnst_public_temporal
        import neural_flow_style.validation.public_transport as check_tnst_public_transport
        import neural_flow_style.diagnostics.sequence as inspect_tnst_sequence
        import neural_flow_style.workflows.suite as run_tnst_suite

        for checker in (check_tnst_public_normalize, check_tnst_public_smooth, check_tnst_public_temporal,
                        check_tnst_public_transport, inspect_tnst_sequence, run_tnst_suite):
            with self.subTest(checker=checker.__name__):
                sources = checker.fingerprints(SOURCE_PROFILE)
                for name, digest in source_identity(SOURCE_PROFILE).items():
                    self.assertEqual(sources[name], digest)


if __name__ == '__main__':
    unittest.main()
