import ast
import copy
import inspect
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch

from neural_flow_style.validation.transport import EPSILONS, admit_checks, fingerprints
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity, style_image
from neural_flow_style.optimization.operations import render as legacy_render
from neural_flow_style.recipes.catalog import load_catalog, resolve_example
from neural_flow_style.transport.profiles import (CORRECTED_PROFILE, CUBIC_PROFILE, PROFILES, SOURCE_PROFILE,
                           SOURCE_RENDERER_PROFILE, TorchProfile, profile_sources)
from neural_flow_style.rendering.torch_volume import render as source_render


class SourceRendererProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_explicit_selection_fingerprints_camera_without_changing_default(self):
        self.assertEqual(TorchProfile().name, CORRECTED_PROFILE)
        self.assertIn(SOURCE_RENDERER_PROFILE, PROFILES)
        for filename in ('tnst_public_camera.py', 'tnst_public_renderer.py', 'tnst_public_resize.py'):
            self.assertIn(filename, profile_sources(SOURCE_RENDERER_PROFILE))
            self.assertIn(filename, source_identity(SOURCE_RENDERER_PROFILE))
            self.assertIn(filename, fingerprints(SOURCE_RENDERER_PROFILE))
        for profile in (CORRECTED_PROFILE, SOURCE_PROFILE, CUBIC_PROFILE):
            self.assertNotIn('tnst_public_renderer.py', profile_sources(profile))

    def assert_renderer_values_and_vjps(self, profile, renderer):
        generator = torch.Generator().manual_seed(518)
        for dtype in (torch.float32, torch.float64):
            density = (.8 * torch.rand((1, 1, 5, 7, 6), generator=generator, dtype=dtype) - .1).requires_grad_()
            weights = torch.randn((1, 3, 7, 6), generator=generator, dtype=dtype)
            for camera in (None, [0., 0.], [5., -10.], [0., 90.]):
                for extinction in (.01, .1, 1.):
                    with self.subTest(profile=profile, dtype=dtype, camera=camera, extinction=extinction):
                        actual = TorchProfile(profile).render(density, extinction, camera)
                        expected = renderer(density, extinction, camera)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        actual_gradient, = torch.autograd.grad((actual * weights).sum(), density)
                        expected_gradient, = torch.autograd.grad((expected * weights).sum(), density)
                        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)

    def test_all_old_profiles_keep_exact_legacy_values_and_vjps(self):
        for profile in (CORRECTED_PROFILE, SOURCE_PROFILE, CUBIC_PROFILE):
            self.assert_renderer_values_and_vjps(profile, legacy_render)

    def test_new_profile_matches_standalone_values_and_vjps(self):
        self.assert_renderer_values_and_vjps(SOURCE_RENDERER_PROFILE, source_render)

    def test_cubic_volume_and_native_aspect_style_preprocessing_preserved(self):
        cubic, source = TorchProfile(CUBIC_PROFILE), TorchProfile(SOURCE_RENDERER_PROFILE)
        self.assertEqual(cubic.preprocessing_contract, source.preprocessing_contract)
        field = torch.rand((1, 3, 5, 7, 6), generator=torch.Generator().manual_seed(307))
        self.assertIs(source.resize_volume(field, (5, 7, 6), 'cpu'), field)
        torch.testing.assert_close(source.resize_volume(field, (3, 4, 2), 'cpu'),
                                   cubic.resize_volume(field, (3, 4, 2), 'cpu'), rtol=0, atol=0)
        values = np.random.RandomState(419).randint(0, 256, (11, 17, 3)).astype(np.uint8)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.fromarray(values).save(root / 'style.png')
            parameters = {'w_style': 1., 'style_target': 'style.png'}
            with mock.patch('neural_flow_style.optimization.operations.STYLE_SHA256', {'style.png': digest(root / 'style.png')}):
                actual = style_image(root, parameters, (3, 5, 3), 'cpu', source.name, (200, 300, 200))
                expected = style_image(root, parameters, (3, 5, 3), 'cpu', cubic.name, (200, 300, 200))
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                with self.assertRaisesRegex(ValueError, 'native volume dimensions'):
                    style_image(root, parameters, (3, 5, 3), 'cpu', source.name)

    def test_scalar_curl_and_temporal_operators_remain_cubic(self):
        cubic, source = TorchProfile(CUBIC_PROFILE), TorchProfile(SOURCE_RENDERER_PROFILE)
        generator = torch.Generator().manual_seed(936)
        density = torch.rand((1, 1, 5, 7, 6), generator=generator, dtype=torch.float64)
        for example, channels in (('net', 1), ('net_str', 3)):
            parameters = resolve_example(example)['parameters']
            potential = .01 * torch.randn((1, channels, 5, 7, 6), generator=generator, dtype=torch.float64)
            for order in (1, 2):
                parameters['adv_order'] = order
                torch.testing.assert_close(source.deform(density, potential, parameters),
                                           cubic.deform(density, potential, parameters), rtol=0, atol=0)
        updates = [torch.randn((1, 1, 5, 7, 6), generator=generator, dtype=torch.float64) for _ in range(3)]
        velocities = [.002 * torch.randn((1, 3, 5, 7, 6), generator=generator, dtype=torch.float64) for _ in range(2)]
        for actual, expected in zip(source.average_updates(updates, velocities, 3, 'cpu'),
                                    cubic.average_updates(updates, velocities, 3, 'cpu')):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(source.gradient_update(updates[0], .2, .6, 2),
                                   cubic.gradient_update(updates[0], .2, .6, 2), rtol=0, atol=0)

    def test_renderer_metadata_and_certificate_are_profile_specific(self):
        metadata = TorchProfile(SOURCE_RENDERER_PROFILE).renderer_metadata
        self.assertEqual(metadata['density_clamp'], 'before rotation; no post-rotation clamp')
        self.assertEqual(metadata['normalization_floor'], 1e-12)
        directions = [{'name': entry['name'], 'direction': direction, 'passed': True,
                       'samples': [{'epsilon': epsilon, 'analytic': 1., 'numeric': 1.} for epsilon in EPSILONS]}
                      for entry in load_catalog()['examples'] for direction in range(2)]
        certificate = {'passed': True, 'profile': SOURCE_RENDERER_PROFILE,
                       'source_sha256': fingerprints(SOURCE_RENDERER_PROFILE),
                       'model_manifest_sha256': 'weights', 'device': 'cpu', 'checks': directions, 'renderer': metadata}
        admit_checks(certificate, SOURCE_RENDERER_PROFILE, 'weights', 'cpu')
        for change in ({'renderer': None}, {'renderer': TorchProfile(CUBIC_PROFILE).renderer_metadata},
                       {'renderer': {**metadata, 'normalization_floor': 1e-6}}, {'source_sha256': {}},
                       {'profile': CUBIC_PROFILE}, {'model_manifest_sha256': 'other'}, {'device': 'cuda'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                admit_checks({**certificate, **change}, SOURCE_RENDERER_PROFILE, 'weights', 'cpu')
        for profile in (CORRECTED_PROFILE, SOURCE_PROFILE, CUBIC_PROFILE):
            legacy = copy.deepcopy(certificate)
            legacy.update(profile=profile, source_sha256=fingerprints(profile))
            del legacy['renderer']
            admit_checks(legacy, profile, 'weights', 'cpu')

    def test_runner_checker_and_auxiliary_views_bind_selected_renderer(self):
        import neural_flow_style.validation.transport as check_tnst_transport
        import neural_flow_style.rendering.views as render_tnst_views
        import neural_flow_style.optimization.torch as run_tnst_example

        for function in (run_tnst_example.execute, check_tnst_transport.check, render_tnst_views.render_views):
            tree = ast.parse(inspect.getsource(function))
            bindings = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == 'render' for target in node.targets)]
            with self.subTest(function=function.__name__):
                self.assertEqual(len(bindings), 1)
                self.assertIsInstance(bindings[0], ast.Attribute)
                self.assertEqual(bindings[0].attr, 'render')
                self.assertFalse(any(isinstance(node, ast.ImportFrom)
                                     and any(alias.name == 'render' for alias in node.names) for node in ast.walk(tree)))


if __name__ == '__main__':
    unittest.main()
