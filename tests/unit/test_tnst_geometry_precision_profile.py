import copy
from pathlib import Path
import unittest

import torch

from neural_flow_style.validation.transport import EPSILONS, admit_checks, fingerprints
from neural_flow_style.validation.native_chain import admit_trial, fingerprint as native_fingerprint
from neural_flow_style.validation.optimizer_recovery import fingerprints as recovery_fingerprints, plan_profile, verify_renderer
from neural_flow_style.diagnostics.extinction import diagnostic_profile, validate_trial
from neural_flow_style.diagnostics.native_chain import verify_header
from neural_flow_style.optimization.torch import source_identity
from tests.unit import test_tnst_native_profiles as native_fixtures
from tests.unit import test_tnst_source_renderer_profile as renderer_fixtures
from tests.unit.test_read_tnst_native_chain import header
from neural_flow_style.recipes.catalog import load_catalog, resolve_example
from neural_flow_style.transport.geometry import CONTRACT, render
from neural_flow_style.transport.profiles import (CORRECTED_PROFILE, CUBIC_PREPROCESSING_PROFILES, CUBIC_PROFILE,
                           GEOMETRY_PRECISION_PROFILE, PROFILES, SOURCE_RENDERER_PROFILE,
                           SOURCE_RENDERER_PROFILES, TorchProfile, profile_sources)


class GeometryPrecisionProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def certificate(self, profile=GEOMETRY_PRECISION_PROFILE):
        directions = [{'name': entry['name'], 'direction': direction, 'passed': True,
                       'samples': [{'epsilon': epsilon, 'analytic': 1., 'numeric': 1.} for epsilon in EPSILONS]}
                      for entry in load_catalog()['examples'] for direction in range(2)]
        return {'passed': True, 'profile': profile, 'source_sha256': fingerprints(profile),
                'model_manifest_sha256': 'weights', 'device': 'cpu', 'checks': directions,
                'renderer': TorchProfile(profile).renderer_metadata}

    def test_new_profile_is_explicit_and_defaults_unchanged(self):
        self.assertEqual(TorchProfile().name, CORRECTED_PROFILE)
        self.assertEqual(len(PROFILES), 5)
        self.assertEqual(len(PROFILES), len(set(PROFILES)))
        self.assertIn(GEOMETRY_PRECISION_PROFILE, PROFILES)
        self.assertIn(GEOMETRY_PRECISION_PROFILE, CUBIC_PREPROCESSING_PROFILES)
        self.assertIn(GEOMETRY_PRECISION_PROFILE, SOURCE_RENDERER_PROFILES)
        self.assertEqual(native_fingerprint(), native_fingerprint(CUBIC_PROFILE))
        self.assertEqual(recovery_fingerprints(), recovery_fingerprints(CUBIC_PROFILE))

    def test_camera_implementation_bound_at_every_admission(self):
        for fingerprint in (profile_sources, source_identity, fingerprints, native_fingerprint, recovery_fingerprints):
            sources = fingerprint(GEOMETRY_PRECISION_PROFILE)
            for name in ('tnst_geometry_precision.py', 'tnst_public_camera.py', 'tnst_public_resize.py'):
                self.assertIn(name, sources)
            self.assertNotIn('tnst_public_renderer.py', sources)
        for profile in PROFILES:
            if profile != GEOMETRY_PRECISION_PROFILE:
                self.assertNotIn('tnst_geometry_precision.py', profile_sources(profile))

    def test_geometry_precision_is_part_of_renderer_identity(self):
        metadata = TorchProfile(GEOMETRY_PRECISION_PROFILE).renderer_metadata
        self.assertEqual(metadata['geometry_precision_contract'], CONTRACT)
        self.assertFalse(metadata['geometry_precision_contract']['historical_rounding_equivalent'])
        self.assertIn('float64', metadata['camera'])
        self.assertIn('input dtype', metadata['geometry_precision_contract']['field_and_accumulation'])
        self.assertEqual(metadata['normalization_floor'], 1e-12)
        self.assertTrue(any('Not historical float32' in entry for entry in TorchProfile(GEOMETRY_PRECISION_PROFILE).adaptations))
        metadata['geometry_precision_contract']['weights'] = 'changed'
        self.assertNotEqual(metadata, TorchProfile(GEOMETRY_PRECISION_PROFILE).renderer_metadata)

    def test_dispatch_matches_primitive_values_and_input_gradients(self):
        fixture = renderer_fixtures.SourceRendererProfileTests()
        fixture.assert_renderer_values_and_vjps(GEOMETRY_PRECISION_PROFILE, render)

    def test_all_recipes_keep_source_deformation_and_preprocessing(self):
        source, precision = TorchProfile(SOURCE_RENDERER_PROFILE), TorchProfile(GEOMETRY_PRECISION_PROFILE)
        generator = torch.Generator().manual_seed(1917)
        density = torch.rand((1, 1, 5, 7, 6), dtype=torch.float64, generator=generator)
        self.assertEqual(precision.preprocessing_contract, source.preprocessing_contract)
        torch.testing.assert_close(precision.resize_volume(density, (3, 4, 5), 'cpu'),
                                   source.resize_volume(density, (3, 4, 5), 'cpu'), rtol=0, atol=0)
        for entry in load_catalog()['examples']:
            parameters = resolve_example(entry['name'])['parameters']
            channels = 3 if parameters['w_field'] == 0 else 1
            potential = .01 * torch.randn((1, channels, 5, 7, 6), dtype=torch.float64, generator=generator)
            with self.subTest(example=entry['name']):
                torch.testing.assert_close(precision.deform(density, potential, parameters),
                                           source.deform(density, potential, parameters), rtol=0, atol=0)

    def test_profile_certificate_rejects_all_other_profiles(self):
        certificate = self.certificate()
        admit_checks(certificate, GEOMETRY_PRECISION_PROFILE, 'weights', 'cpu')
        for profile in PROFILES:
            if profile == GEOMETRY_PRECISION_PROFILE:
                continue
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                admit_checks(self.certificate(profile), GEOMETRY_PRECISION_PROFILE, 'weights', 'cpu')
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                admit_checks(certificate, profile, 'weights', 'cpu')

    def test_certificate_rejects_precision_metadata_and_source_tampering(self):
        certificate = self.certificate()
        changes = [dict(renderer=None), dict(renderer=TorchProfile(SOURCE_RENDERER_PROFILE).renderer_metadata),
                   dict(source_sha256={}), dict(device='cuda'), dict(model_manifest_sha256='different')]
        modified = copy.deepcopy(certificate['renderer'])
        modified['geometry_precision_contract']['camera_coordinates'] = 'float32'
        changes.append(dict(renderer=modified))
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                admit_checks({**certificate, **change}, GEOMETRY_PRECISION_PROFILE, 'weights', 'cpu')

    def test_native_trials_require_matching_precision_metadata(self):
        fixture = native_fixtures.NativeProfileTests()
        for name in ('net', 'fire', 'net_str'):
            report = fixture.trial(name, GEOMETRY_PRECISION_PROFILE)
            admit_trial(report, fixture.owner(), name, GEOMETRY_PRECISION_PROFILE, 'fixture-model', 'fixture-cache')
            for change in (None, TorchProfile(SOURCE_RENDERER_PROFILE).renderer_metadata):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    admit_trial({**report, 'renderer': change}, fixture.owner(), name,
                                GEOMETRY_PRECISION_PROFILE, 'fixture-model', 'fixture-cache')

    def test_native_reader_keeps_full_scope_and_negative_verdicts(self):
        report = {**header(), 'profile': GEOMETRY_PRECISION_PROFILE,
                  'renderer_metadata': TorchProfile(GEOMETRY_PRECISION_PROFILE).renderer_metadata}
        for passed in (True, False):
            verify_header({**report, 'passed': passed}, GEOMETRY_PRECISION_PROFILE)
        for change in ({'dtype': 'float32'}, {'device': 'cuda'}, {'results': report['results'][:1]},
                       {'renderer_metadata': TorchProfile(SOURCE_RENDERER_PROFILE).renderer_metadata}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_header({**report, **change}, GEOMETRY_PRECISION_PROFILE)
        with self.assertRaises(ValueError):
            verify_header(report)

    def test_recovery_profile_binds_checkpoint_and_renderer(self):
        plan = {'profile': GEOMETRY_PRECISION_PROFILE, 'identity': {'profile': GEOMETRY_PRECISION_PROFILE}}
        self.assertEqual(plan_profile(plan), GEOMETRY_PRECISION_PROFILE)
        with self.assertRaises(ValueError):
            plan_profile({**plan, 'identity': {'profile': SOURCE_RENDERER_PROFILE}})
        metadata = TorchProfile(GEOMETRY_PRECISION_PROFILE).renderer_metadata
        verify_renderer({'renderer': metadata}, GEOMETRY_PRECISION_PROFILE)
        for value in (None, {}, TorchProfile(SOURCE_RENDERER_PROFILE).renderer_metadata):
            with self.assertRaises(ValueError):
                verify_renderer({'renderer': value}, GEOMETRY_PRECISION_PROFILE)

    def test_same_density_diagnostic_uses_explicit_precision_profile(self):
        self.assertEqual(diagnostic_profile(GEOMETRY_PRECISION_PROFILE).name, GEOMETRY_PRECISION_PROFILE)
        fixture = native_fixtures.NativeProfileTests()
        report = fixture.trial('net', GEOMETRY_PRECISION_PROFILE)
        validate_trial(report, 'net', GEOMETRY_PRECISION_PROFILE)
        with self.assertRaises(ValueError):
            validate_trial(report, 'net', SOURCE_RENDERER_PROFILE)
        report['renderer'] = TorchProfile(SOURCE_RENDERER_PROFILE).renderer_metadata
        with self.assertRaises(ValueError):
            validate_trial(report, 'net', GEOMETRY_PRECISION_PROFILE)


if __name__ == '__main__':
    unittest.main()
