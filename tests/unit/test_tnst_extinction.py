from pathlib import Path
import copy
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from neural_flow_style.diagnostics.extinction import (EXTINCTIONS, diagnostic_profile, evaluate_density, fingerprint, image_statistics,
                                      recurrence_preview, validate_density, validate_trial, write_gallery)
from neural_flow_style.data.export import quantize
from neural_flow_style.optimization.operations import render
from neural_flow_style.recipes.catalog import resolve_example
from neural_flow_style.transport.profiles import CORRECTED_PROFILE, CUBIC_PROFILE, SOURCE_PROFILE, SOURCE_RENDERER_PROFILE, TorchProfile


class ExtinctionTests(unittest.TestCase):
    def trial(self, profile):
        return {'profile': profile, 'identity': {'profile': profile, 'sources': {'profile': profile},
                'parameters': {'transmit': .1}}, 'example': {'name': 'net'}, 'grid_xyz': [200, 300, 200],
                'simulation_provenance_verified': True, 'renderer': TorchProfile(profile).renderer_metadata}

    def test_diagnostic_rejects_unqualified_profiles(self):
        for profile in (CORRECTED_PROFILE, SOURCE_PROFILE, 'unknown'):
            with self.assertRaises(ValueError):
                diagnostic_profile(profile)

    def test_profile_admission_rejects_cross_profile_evidence(self):
        with patch('neural_flow_style.diagnostics.extinction.source_identity', side_effect=lambda profile: {'profile': profile}):
            for selected in (CUBIC_PROFILE, SOURCE_RENDERER_PROFILE):
                validate_trial(self.trial(selected), 'net', selected)
                for actual in (CUBIC_PROFILE, SOURCE_RENDERER_PROFILE):
                    if actual != selected:
                        with self.assertRaises(ValueError):
                            validate_trial(self.trial(actual), 'net', selected)
                original = self.trial(selected)
                for identity_key, value in (('profile', 'wrong'), ('sources', {'profile': 'stale'})):
                    changed = copy.deepcopy(original)
                    changed['identity'][identity_key] = value
                    with self.assertRaises(ValueError):
                        validate_trial(changed, 'net', selected)

    def test_source_renderer_metadata_is_required_not_inferred(self):
        with patch('neural_flow_style.diagnostics.extinction.source_identity', return_value={'profile': SOURCE_RENDERER_PROFILE}):
            for metadata in ({}, TorchProfile(CUBIC_PROFILE).renderer_metadata,
                             {**TorchProfile(SOURCE_RENDERER_PROFILE).renderer_metadata, 'density_clamp': 'after rotation'}):
                changed = self.trial(SOURCE_RENDERER_PROFILE)
                changed['renderer'] = metadata
                with self.assertRaises(ValueError):
                    validate_trial(changed, 'net', SOURCE_RENDERER_PROFILE)

    def test_admission_keeps_native_default_and_provenance_guards(self):
        with patch('neural_flow_style.diagnostics.extinction.source_identity', return_value={'profile': SOURCE_RENDERER_PROFILE}):
            original = self.trial(SOURCE_RENDERER_PROFILE)
            for key, value in (('grid_xyz', [48, 48, 48]), ('simulation_provenance_verified', False),
                               ('example', {'name': 'fire'})):
                changed = copy.deepcopy(original)
                changed[key] = value
                with self.assertRaises(ValueError):
                    validate_trial(changed, 'net', SOURCE_RENDERER_PROFILE)
            original['identity']['parameters']['transmit'] = .01
            with self.assertRaises(ValueError):
                validate_trial(original, 'net', SOURCE_RENDERER_PROFILE)

    def test_source_renderer_fingerprint_includes_its_camera_and_renderer(self):
        default, source = fingerprint(), fingerprint(SOURCE_RENDERER_PROFILE)
        self.assertEqual(default, fingerprint(CUBIC_PROFILE))
        self.assertIn('tnst_public_renderer.py', source)
        self.assertIn('tnst_public_camera.py', source)
        self.assertNotIn('tnst_public_renderer.py', default)

    def test_source_renderer_dispatch_and_same_density_recurrence(self):
        from neural_flow_style.rendering.torch_volume import render as source_render

        density = np.random.RandomState(31).uniform(0, .5, (1, 1, 4, 5, 6)).astype(np.float32)
        original = density.copy()
        saved = source_render(torch.from_numpy(density), .1)[0, 0].numpy()
        with patch('neural_flow_style.rendering.torch_volume.render', wraps=source_render) as selected:
            arrays, result = evaluate_density(density, saved, SOURCE_RENDERER_PROFILE)
        self.assertEqual(selected.call_count, 6)
        self.assertTrue(result['passed'])
        np.testing.assert_array_equal(arrays['films'], arrays['repeat_films'])
        np.testing.assert_array_equal(density, original)

    def test_settings_are_documented_not_fitted(self):
        self.assertEqual(EXTINCTIONS, tuple(resolve_example(name)['parameters']['transmit']
                         for name in ('net_a0.01', 'net', 'net_a1')))

    def test_recurrence_preserves_reverse_z_and_inclusive_transmission(self):
        density = np.array([[[[[1., .2], [.3, .6]], [[.4, .1], [.7, .5]]]]], dtype=np.float32)
        for extinction in EXTINCTIONS:
            front, back = density[0, 0, 1].astype(np.float64), density[0, 0, 0].astype(np.float64)
            expected = front * np.exp(-extinction * front) + back * np.exp(-extinction * (front + back))
            expected /= expected.max()
            np.testing.assert_allclose(recurrence_preview(density, extinction), expected, rtol=1e-7)

    def test_recurrence_rejects_invalid_density_and_extinction(self):
        valid = np.ones((1, 1, 2, 3, 4), dtype=np.float32)
        for value in (valid[0], valid.astype(np.float64), valid * 0, -valid,
                      np.full_like(valid, np.nan), valid.repeat(2, axis=1), valid[:, :, :0]):
            with self.assertRaises(ValueError):
                validate_density(value)
        for extinction in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                recurrence_preview(valid, extinction)

    def test_matched_default_and_independent_recurrence_pass_without_mutation(self):
        density = np.random.RandomState(31).uniform(0, .5, (1, 1, 4, 5, 6)).astype(np.float32)
        original = density.copy()
        saved = render(torch.from_numpy(density), .1)[0, 0].numpy()
        arrays, result = evaluate_density(density, saved)
        self.assertTrue(result['passed'])
        self.assertEqual([entry['extinction'] for entry in result['settings']], list(EXTINCTIONS))
        np.testing.assert_array_equal(arrays['films'], arrays['repeat_films'])
        np.testing.assert_array_equal(density, original)

    def test_wrong_saved_default_is_rejected_not_matched_by_contrast(self):
        density = np.ones((1, 1, 2, 3, 4), dtype=np.float32)
        _, result = evaluate_density(density, np.full((3, 4), .5, dtype=np.float32))
        self.assertFalse(result['passed'])
        self.assertFalse(result['saved_default_agreement']['passed'])
        with self.assertRaises(ValueError):
            evaluate_density(density, np.ones((3, 3), dtype=np.float32))

    def test_statistics_keep_source_quantization_and_count_every_pixel(self):
        image = np.array([[0, .5, 1]], dtype=np.float32)
        statistics = image_statistics(image)
        self.assertEqual(statistics['float_mean'], .5)
        self.assertEqual(statistics['uint8_mean'], (0 + 127 + 255) / (3 * 255))
        self.assertEqual(sum(statistics['uint8_histogram']), 3)
        self.assertEqual(statistics['bright_fraction'], 1 / 3)

    def test_gallery_keeps_native_pixels_and_explicit_extinction_order(self):
        films = np.stack([np.full((300, 200), value, dtype=np.float32) for value in (.1, .5, .9)])
        published = Image.new('RGB', (200, 300), (17, 17, 17))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'gallery.png'
            self.assertEqual(len(write_gallery(path, 'example', published, films)), 64)
            with Image.open(path) as image:
                self.assertEqual(image.size, (800, 350))
                np.testing.assert_array_equal(np.asarray(image.crop((0, 50, 200, 350))), np.asarray(published))
                for index, film in enumerate(films, 1):
                    actual = np.asarray(image.crop((index * 200, 50, (index + 1) * 200, 350)))
                    np.testing.assert_array_equal(actual, quantize(film)[:, :, None].repeat(3, axis=2))
            with self.assertRaises(ValueError):
                write_gallery(path, 'example', published, films[:, :100])


if __name__ == '__main__':
    unittest.main()
