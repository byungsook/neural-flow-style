"""Packaged assets and commands must function without a historical checkout."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from neural_flow_style.features.export import digest
from neural_flow_style.environment.styles import ASSETS
from neural_flow_style.paths import BUNDLED_REFERENCE, PACKAGE_ROOT, worker_environment
from neural_flow_style.recipes.catalog import audit_reference, load_catalog, resolve_example
from neural_flow_style.resources import audit_bundle
from neural_flow_style.rendering.scene import validate_manifest_scene
from neural_flow_style.scenes.styles import load_style, procedural_style
from neural_flow_style.workflows.stylize import build_plan, parser


class SelfContainedAssetsTests(unittest.TestCase):
    def test_bundled_sources_and_all_recipes_are_auditable_without_checkout(self):
        self.assertTrue(audit_bundle()['passed'])
        self.assertTrue(audit_reference()['passed'])
        self.assertFalse((BUNDLED_REFERENCE / '.git').exists())
        self.assertEqual(len(load_catalog()['examples']), 18)

    def test_cli_recipe_audit_defaults_to_packaged_sources(self):
        result = subprocess.run([sys.executable, '-m', 'neural_flow_style', 'recipes', 'audit'],
                                text=True, capture_output=True, check=True)
        self.assertTrue(json.loads(result.stdout)['passed'])

    def test_all_style_recipes_resolve_to_pinned_original_images(self):
        for entry in load_catalog()['examples']:
            parameters = resolve_example(entry['name'])['parameters']
            if not parameters['w_style']:
                continue
            with self.subTest(recipe=entry['name']):
                asset = ASSETS[Path(parameters['style_target']).stem]
                self.assertEqual(asset['kind'], 'historical-image')
                self.assertEqual(asset['filename'], Path(parameters['style_target']).name)
                self.assertIn(asset['revision'], asset['url'])

    def test_authored_styles_are_distinct(self):
        names = ('fire', 'volcano', 'seated-nude', 'starry', 'blue_strokes', 'pattern1')
        self.assertEqual(len({procedural_style(name).tobytes() for name in names}), len(names))

    def test_user_image_is_verified_and_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'custom.png'
            Image.new('RGB', (12, 16), (20, 40, 80)).save(path)
            parameters = {**resolve_example('fire')['parameters'],
                          'style_target': str(path), 'style_sha256': digest(path)}
            image, identity = load_style(BUNDLED_REFERENCE, parameters)
            self.assertEqual(image.size, (12, 16))
            self.assertEqual(identity['kind'], 'user-image')
            Image.new('RGB', (12, 16), 'red').save(path)
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                load_style(BUNDLED_REFERENCE, parameters)

    def test_default_plan_uses_bundled_reference_and_package_worker(self):
        args = parser().parse_args(['net', '--cache', '/tmp/cache', '--model', '/tmp/model',
                                    '--checks', '/tmp/checks', '--output', 'outputs/v2-plan-test'])
        stage, = build_plan(args)['stages']
        self.assertEqual(stage['command'][1:3], ['-m', 'neural_flow_style.optimization.torch'])
        self.assertIn(str(BUNDLED_REFERENCE), stage['command'])

    def test_semantic_recipe_cannot_silently_ignore_a_user_style_image(self):
        args = parser().parse_args(['net', '--cache', '/tmp/cache', '--model', '/tmp/model',
                                    '--checks', '/tmp/checks', '--output', 'outputs/v2-plan-test',
                                    '--style-image', '/tmp/user.png'])
        with self.assertRaisesRegex(ValueError, 'requires a style recipe'):
            build_plan(args)

    def test_cli_resources_and_workspace_work_outside_checkout(self):
        with tempfile.TemporaryDirectory() as temporary:
            environment = {'PYTHONPATH': str(PACKAGE_ROOT.parent)}
            result = subprocess.run([sys.executable, '-m', 'neural_flow_style', 'info'],
                                    cwd=temporary, env=environment, text=True, capture_output=True, check=True)
            info = json.loads(result.stdout)
            self.assertTrue(info['bundle']['passed'])
            self.assertEqual(info['workspace'], str(Path(temporary).resolve()))

    def test_command_discovery_does_not_load_numerical_backends(self):
        command = ('import sys; from neural_flow_style.cli import main; main(["info"]); '
                   'assert not set(("torch", "mitsuba", "drjit", "tensorflow", "warp", "jax")) & set(sys.modules)')
        subprocess.run([sys.executable, '-c', command], check=True, capture_output=True)

    def test_chocolate_render_help_does_not_require_optional_renderer(self):
        result = subprocess.run([sys.executable, '-m', 'neural_flow_style', 'render-chocolate', '--help'],
                                text=True, capture_output=True, check=True)
        self.assertIn('--frame', result.stdout)
        self.assertIn('--spp', result.stdout)
        self.assertIn('--isovalue', result.stdout)
        self.assertIn('--surface-smoothing', result.stdout)
        self.assertIn('--representation', result.stdout)
        self.assertIn('--volume-albedo', result.stdout)
        self.assertIn('--surface-look', result.stdout)

    def test_chocolate_render_rejects_invalid_threshold_before_loading_optional_renderer(self):
        for threshold in ('nan', 'inf', '0', '-1'):
            with self.subTest(threshold=threshold):
                result = subprocess.run([sys.executable, '-m', 'neural_flow_style', 'render-chocolate',
                    '--run', '/missing', '--output', '/missing-output', '--isovalue', threshold],
                    text=True, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn('Positive finite final surface threshold required', result.stderr)

    def test_chocolate_render_rejects_invalid_display_options_before_optional_imports(self):
        options = [
            ['--surface-smoothing', 'nan', '1', '1'], ['--surface-smoothing', '0', '-1', '0'],
            ['--surface-smoothing', '0', '0', '4.1'],
            ['--representation', 'volume', '--volume-extinction-scale', '0'],
            ['--representation', 'volume', '--volume-albedo', 'inf'],
            ['--representation', 'volume', '--volume-albedo', '1.1'],
            ['--representation', 'volume', '--isovalue', '.1'],
            ['--representation', 'volume', '--surface-smoothing', '1', '1', '1'],
            ['--volume-albedo', '.5'],
            ['--representation', 'volume', '--surface-look', 'studio'],
        ]
        for option in options:
            with self.subTest(option=option):
                result = subprocess.run([sys.executable, '-m', 'neural_flow_style', 'render-chocolate',
                    '--run', '/missing', '--output', '/missing-output', *option], text=True, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn('ModuleNotFoundError', result.stderr)

    def test_worker_can_import_package_from_another_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run([sys.executable, '-m', 'neural_flow_style', 'info'],
                                    cwd=temporary, env=worker_environment(), text=True,
                                    capture_output=True, check=True)
            self.assertTrue(json.loads(result.stdout)['bundle']['passed'])

    def test_suite_plan_has_same_default_profile_as_stylize_without_reference(self):
        result = subprocess.run([sys.executable, '-m', 'neural_flow_style', 'suite',
                                 '--examples', 'net', '--cache', '/tmp/cache', '--model', '/tmp/model',
                                 '--checks', '/tmp/checks', '--output', 'outputs/suite-plan'],
                                text=True, capture_output=True, check=True)
        self.assertEqual(json.loads(result.stdout)['profile'], 'torch-port-geometry-precision-v1')

    def test_render_help_exposes_options_without_duplicate_subcommand(self):
        result = subprocess.run([sys.executable, '-m', 'neural_flow_style', 'render', '--help'],
                                text=True, capture_output=True, check=True)
        self.assertIn('--manifest', result.stdout)
        self.assertIn('--preset', result.stdout)

    def test_independent_final_render_preserves_mitsuba_optimization_scene(self):
        with tempfile.TemporaryDirectory() as temporary:
            scene = Path(temporary) / 'scene.json'
            manifest = Path(temporary) / 'manifest.json'
            scene.write_text('{"camera": "known-shot"}')
            manifest.write_text(json.dumps({'scene_sha256': digest(scene)}))
            validate_manifest_scene(manifest, scene)
            scene.write_text('{"camera": "changed-shot"}')
            with self.assertRaisesRegex(ValueError, 'same scene'):
                validate_manifest_scene(manifest, scene)
            manifest.write_text('{}')
            validate_manifest_scene(manifest, scene)


if __name__ == '__main__':
    unittest.main()
