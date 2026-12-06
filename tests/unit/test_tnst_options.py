from neural_flow_style.paths import RESOURCE_ROOT
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import neural_flow_style.workflows.stylize as tnst
from neural_flow_style.optimization.mitsuba import feature_film, load_checkpoint, load_config, save_checkpoint, validate_scene_aspect
from neural_flow_style.recipes.catalog import ROOT


class TNSTOptionsTests(unittest.TestCase):
    def arguments(self, *extra):
        return tnst.parser().parse_args([
            'net', '--cache', '/input/cache', '--model', '/input/model',
            '--checks', '/input/checks.json', '--reference', '/input/reference',
            '--output', str(ROOT / 'outputs/options-unit'), *extra])

    def test_default_has_only_torch_and_no_optional_environment_dependency(self):
        plan = tnst.build_plan(self.arguments())
        self.assertEqual(plan['optimizer'], 'torch')
        self.assertEqual([stage['name'] for stage in plan['stages']], ['torch'])
        self.assertEqual(plan['profile'], 'torch-port-geometry-precision-v1')
        script = ('import sys; import neural_flow_style.workflows.stylize; '
                  'assert "mitsuba" not in sys.modules and "drjit" not in sys.modules and "torch" not in sys.modules')
        subprocess.run([sys.executable, '-c', script], cwd=ROOT, check=True)

    def test_finetune_runs_torch_first_or_reuses_explicit_trial(self):
        plan = tnst.build_plan(self.arguments('--optimizer', 'mitsuba-finetune'))
        self.assertEqual([stage['name'] for stage in plan['stages']], ['torch', 'mitsuba'])
        plan = tnst.build_plan(self.arguments('--optimizer', 'mitsuba-finetune',
                                             '--initial-trial', '/input/finished'))
        self.assertEqual([stage['name'] for stage in plan['stages']], ['mitsuba'])
        self.assertIn('/input/finished', plan['stages'][0]['command'])

    def test_full_skips_torch_and_render_uses_last_stage_and_same_scene(self):
        plan = tnst.build_plan(self.arguments('--optimizer', 'mitsuba-full', '--render', 'mitsuba'))
        self.assertEqual([stage['name'] for stage in plan['stages']], ['mitsuba', 'render'])
        self.assertTrue(plan['stages'][-1]['trial'].endswith('/mitsuba'))
        self.assertIn(str((RESOURCE_ROOT / 'configs/smoke-front-volume-v1.json').resolve()),
                      plan['stages'][0]['command'])

    def test_default_optional_feature_aspect_matches_shared_front_scene(self):
        args = self.arguments('--optimizer', 'mitsuba-full')
        scene = json.loads(args.scene.read_text())
        config = load_config(args.mitsuba_config)
        validate_scene_aspect(scene, config)
        self.assertEqual(feature_film((200, 300, 200), (200, 300, 200), config), [200, 300])

    def test_render_existing_trial_skips_optimization(self):
        plan = tnst.build_plan(self.arguments('--render', 'mitsuba', '--initial-trial', '/input/finished'))
        self.assertEqual([stage['name'] for stage in plan['stages']], ['render'])
        self.assertEqual(plan['stages'][0]['trial'], '/input/finished')

    def test_invalid_scope_and_paths_fail_before_starting_children(self):
        for extra in (('--initial-trial', '/input/trial'), ('--output', '/tmp/tnst'),
                      ('--budget-seconds', 'nan'), ('--optimizer', 'mitsuba-full', '--device', 'cpu'),
                      ('--optimizer', 'mitsuba-full', '--resume', '/input/checkpoint')):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                tnst.build_plan(self.arguments(*extra))
        arguments = self.arguments('--optimizer', 'mitsuba-full')
        arguments.name = 'fire_seq'
        with self.assertRaisesRegex(ValueError, 'single frames'):
            tnst.build_plan(arguments)

    def test_failed_optimization_preserves_receipt_and_does_not_render(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.arguments('--render', 'mitsuba', '--mitsuba-python', sys.executable)
            plan = tnst.build_plan(args)
            plan['output'] = str(Path(temporary) / 'pipeline')
            failure = subprocess.CalledProcessError(1, ['failed-child'])
            with mock.patch('neural_flow_style.workflows.stylize.subprocess.run', side_effect=failure) as child:
                with self.assertRaises(subprocess.CalledProcessError):
                    tnst.execute(args, plan)
            self.assertEqual(child.call_count, 1)
            receipt = json.loads((Path(plan['output']) / 'pipeline.json').read_text())
            self.assertFalse(receipt['complete'])
            self.assertEqual(receipt['completed_stages'], [])
            self.assertIn('error', receipt)

    def test_unclean_and_incomplete_trials_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            trial = Path(temporary)
            (trial / 'run').mkdir()
            (trial / 'owner.json').write_text(json.dumps({'exit_code': 0, 'reaped': False}))
            (trial / 'run/report.json').write_text(json.dumps({'complete': True, 'passed': True}))
            with self.assertRaisesRegex(ValueError, 'owner'):
                tnst.clean_trial(trial)
            (trial / 'owner.json').write_text(json.dumps({'exit_code': 0, 'reaped': True, 'cleanup_errors': []}))
            (trial / 'run/report.json').write_text(json.dumps({'complete': False, 'passed': True}))
            with self.assertRaisesRegex(ValueError, 'complete'):
                tnst.clean_trial(trial)

    def test_reused_render_rejects_recipe_and_scene_mismatch_before_children(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.arguments('--render', 'mitsuba', '--initial-trial', '/input/finished',
                                  '--mitsuba-python', sys.executable)
            reports = [
                {'example': {'name': 'fire'}, 'identity': {}},
                {'example': {'name': 'net'}, 'identity': {'scene_sha256': '0' * 64}},
            ]
            for index, report in enumerate(reports):
                plan = tnst.build_plan(args)
                plan['output'] = str(Path(temporary) / str(index))
                with self.subTest(report=report), mock.patch('neural_flow_style.workflows.stylize.clean_trial', return_value=report), \
                        mock.patch('neural_flow_style.workflows.stylize.subprocess.run') as child:
                    with self.assertRaises(ValueError):
                        tnst.execute(args, plan)
                    child.assert_not_called()
                    receipt = json.loads((Path(plan['output']) / 'pipeline.json').read_text())
                    self.assertFalse(receipt['complete'])

    def test_torch_render_allows_selected_scene_and_mitsuba_render_requires_exact_scene(self):
        import hashlib

        scene = RESOURCE_ROOT / 'configs/tnst-teaser-disney-volume-v1.json'
        report = {'example': {'name': 'net'}, 'identity': {}}
        tnst.validate_render_trial(report, 'net', scene)
        report['identity']['scene_sha256'] = hashlib.sha256(scene.read_bytes()).hexdigest()
        tnst.validate_render_trial(report, 'net', scene)

    def test_config_requires_valid_spp_rates_and_seeds(self):
        config = load_config(RESOURCE_ROOT / 'configs/tnst-mitsuba-optimization-v1.json')
        for key, value in (('reverse_spp', 33), ('seed', 2**32), ('majorant_multiplier', 1),
                           ('evaluation_seeds', [1, 1])):
            changed = copy.deepcopy(config)
            changed[key] = value
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / 'config.json'
                path.write_text(json.dumps(changed))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    load_config(path)

    def test_film_matches_tested_scale_policy(self):
        config = load_config(RESOURCE_ROOT / 'configs/tnst-mitsuba-optimization-v1.json')
        for shape, film in [((61, 92, 61), [60, 75]), ((111, 166, 111), [112, 140]),
                            ((200, 300, 200), [200, 250])]:
            self.assertEqual(feature_film(shape, (200, 300, 200), config), film)

    def test_every_scale_preserves_camera_aspect_including_landscape_and_minimum(self):
        config = load_config(RESOURCE_ROOT / 'configs/tnst-mitsuba-optimization-v1.json')
        for width, height in ((200, 250), (256, 144)):
            config['feature_film'] = dict(width=width, height=height)
            for axis in (1, 3, 20, 61, 111, 199, 200):
                film = feature_film((axis, axis, axis), (200, 300, 200), config)
                self.assertEqual(film[0] * height, film[1] * width)
                self.assertGreaterEqual(min(film), 32)

    def test_scene_presets_must_match_optimization_aspect(self):
        config = load_config(RESOURCE_ROOT / 'configs/tnst-mitsuba-optimization-v1.json')
        scene = json.loads((RESOURCE_ROOT / 'configs/tnst-teaser-disney-volume-v1.json').read_text())
        validate_scene_aspect(scene, config)
        scene['presets']['highres']['width'] += 1
        with self.assertRaisesRegex(ValueError, 'aspect ratio'):
            validate_scene_aspect(scene, config)

    def test_checkpoint_exact_roundtrip_and_identity_shape_boundary_rejection(self):
        import torch

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            field = torch.arange(36, dtype=torch.float32).reshape(1, 1, 3, 4, 3)
            identity = {'model': 'fixed', 'scene': 'fixed', 'sources': 'fixed'}
            save_checkpoint(output, field, identity, 0, 1, [{'step': 1}])
            restored, metadata = load_checkpoint(output / 'checkpoint.npz', identity, [(3, 4, 3)], 1, 10)
            self.assertTrue(torch.equal(field, restored))
            self.assertEqual(metadata['next_step'], 1)
            for bad_identity, shapes, channels, steps in [
                    ({**identity, 'scene': 'changed'}, [(3, 4, 3)], 1, 10),
                    (identity, [(3, 5, 3)], 1, 10),
                    (identity, [(3, 4, 3)], 3, 10),
                    (identity, [(3, 4, 3)], 1, 0)]:
                with self.assertRaises(ValueError):
                    load_checkpoint(output / 'checkpoint.npz', bad_identity, shapes, channels, steps)


if __name__ == '__main__':
    unittest.main()
