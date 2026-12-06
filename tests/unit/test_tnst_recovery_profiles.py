import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neural_flow_style.validation.optimizer_recovery import (child_command, fingerprints, make_plan, optimizer_child,
                                           plan_profile, recovery_command, verify_inputs, verify_renderer)
from neural_flow_style.validation.transport import EPSILONS, fingerprints as chain_fingerprints
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.recipes.catalog import load_catalog, resolve_example
from neural_flow_style.transport.profiles import CUBIC_PROFILE, SOURCE_RENDERER_PROFILE, TorchProfile
import neural_flow_style.optimization.checkpoint as tnst_checkpoint


class RecoveryProfileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def arguments(self, profile):
        return SimpleNamespace(profile=profile, **{name: self.root / name for name in
                               ('baseline', 'reference', 'cache', 'model', 'checks', 'output')})

    def fixture(self, profile):
        arguments = self.arguments(profile)
        (arguments.baseline / 'run').mkdir(parents=True)
        arguments.cache.mkdir()
        arguments.model.mkdir()
        (arguments.cache / 'manifest.json').write_text('{}\n')
        (arguments.model / 'model.json').write_text('{}\n')
        directions = [{'name': entry['name'], 'direction': direction, 'passed': True,
                       'samples': [{'epsilon': epsilon, 'analytic': 1., 'numeric': 1.} for epsilon in EPSILONS]}
                      for entry in load_catalog()['examples'] for direction in range(2)]
        certificate = {'passed': True, 'profile': profile, 'source_sha256': chain_fingerprints(profile),
                       'model_manifest_sha256': digest(arguments.model / 'model.json'), 'device': 'cpu',
                       'checks': directions, 'renderer': TorchProfile(profile).renderer_metadata}
        arguments.checks.write_text(json.dumps(certificate))
        example = resolve_example('net')
        identity = {'profile': profile, 'parameters': example['parameters'], 'sources': source_identity(profile),
                    'device': 'cpu', 'model_manifest': certificate['model_manifest_sha256'],
                    'cache_manifest': digest(arguments.cache / 'manifest.json'), 'checks_sha256': digest(arguments.checks),
                    'no_temporal': False}
        report = {'passed': True, 'complete': True, 'profile': profile, 'example': example, 'identity': identity,
                  'grid_xyz': [200, 300, 200], 'input_kind': 'simulation', 'simulation_provenance_verified': True,
                  'history': [{'octave': index // 20, 'step': index % 20} for index in range(60)],
                  'evaluation': [{'frame': 70, 'initial_loss': 2., 'final_loss': 1.}],
                  'renderer': TorchProfile(profile).renderer_metadata,
                  'scope': 'Bounded plan-admission fixture; not actual model, simulation or optimizer evidence'}
        (arguments.baseline / 'run/report.json').write_text(json.dumps(report))
        owner = {'exit_code': 0, 'reaped': True, 'active_after_cleanup': 0, 'unit': 'fixture',
                 'last_properties': {'InvocationID': 'fixture-not-native-evidence'}}
        (arguments.baseline / 'owner.json').write_text(json.dumps(owner))
        for progress in (50, 55):
            tnst_checkpoint.save_checkpoint(arguments.baseline / 'run', [torch.ones(1) * progress],
                                             np.random.RandomState(25), 2, progress - 40,
                                             report['history'][:progress], identity)
        return arguments, report

    def test_profile_fingerprints_and_legacy_default(self):
        self.assertEqual(fingerprints(), fingerprints(CUBIC_PROFILE))
        self.assertNotIn('tnst_public_renderer.py', fingerprints(CUBIC_PROFILE))
        for filename in ('tnst_public_camera.py', 'tnst_public_renderer.py'):
            self.assertIn(filename, fingerprints(SOURCE_RENDERER_PROFILE))
        with self.assertRaises(ValueError):
            fingerprints('torch-port-corrected-transport-v1')

    def test_plan_profile_is_explicit_and_bound_to_checkpoint(self):
        self.assertEqual(plan_profile({'identity': {'profile': CUBIC_PROFILE}}), CUBIC_PROFILE)
        self.assertEqual(plan_profile({'profile': SOURCE_RENDERER_PROFILE,
                                       'identity': {'profile': SOURCE_RENDERER_PROFILE}}), SOURCE_RENDERER_PROFILE)
        for plan in ({}, {'profile': SOURCE_RENDERER_PROFILE, 'identity': {'profile': CUBIC_PROFILE}},
                     {'identity': {'profile': SOURCE_RENDERER_PROFILE}},
                     {'profile': 'unknown', 'identity': {'profile': 'unknown'}}):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                plan_profile(plan)

    def test_child_commands_keep_profile_and_reject_cross_profile_recovery(self):
        for profile in (CUBIC_PROFILE, SOURCE_RENDERER_PROFILE):
            arguments = self.arguments(profile)
            plan = {'profile': profile, 'identity': {'profile': profile, 'device': 'cpu'},
                    'example': 'net', 'budget_seconds': 1800}
            child = child_command(arguments, 'optimizer', 'after_swap')
            self.assertEqual(child[child.index('--profile') + 1], profile)
            command = recovery_command(arguments, plan, 'checkpoint-fixture.json', self.root / 'recovered')
            self.assertEqual(command[command.index('--profile') + 1], profile)
            self.assertEqual(command[command.index('--resume') + 1], 'checkpoint-fixture.json')
            self.assertEqual(command[command.index('--budget-seconds') + 1], '1800')
            arguments.profile = CUBIC_PROFILE if profile == SOURCE_RENDERER_PROFILE else SOURCE_RENDERER_PROFILE
            with self.assertRaises(ValueError):
                recovery_command(arguments, plan, 'checkpoint-fixture.json', self.root)

    def test_new_profile_plan_admits_only_bound_current_evidence(self):
        arguments, report = self.fixture(SOURCE_RENDERER_PROFILE)
        with patch('neural_flow_style.validation.optimizer_recovery.audit_reference', return_value={'passed': True}):
            plan = make_plan(arguments)
        self.assertEqual(plan['profile'], SOURCE_RENDERER_PROFILE)
        self.assertEqual(plan['identity'], report['identity'])
        self.assertEqual((plan['seed_progress'], plan['trigger_progress'], plan['total_progress']), (50, 55, 60))
        verify_inputs(plan)
        with self.assertRaises(ValueError):
            verify_inputs({**plan, 'profile': CUBIC_PROFILE})
        with self.assertRaises(ValueError):
            verify_inputs({**plan, 'source_sha256': fingerprints(CUBIC_PROFILE)})
        arguments.checks.write_text('changed certificate\n')
        with self.assertRaises(ValueError):
            verify_inputs(plan)

    def test_plan_rejects_wrong_profile_renderer_and_certificate(self):
        arguments, report = self.fixture(SOURCE_RENDERER_PROFILE)
        report_path = arguments.baseline / 'run/report.json'
        for change in ({'renderer': None}, {'renderer': TorchProfile(CUBIC_PROFILE).renderer_metadata},
                       {'identity': {**report['identity'], 'checks_sha256': 'wrong'}},
                       {'profile': CUBIC_PROFILE}):
            report_path.write_text(json.dumps({**report, **change}))
            with self.subTest(change=change), patch('neural_flow_style.validation.optimizer_recovery.audit_reference',
                                                   return_value={'passed': True}), self.assertRaises(ValueError):
                make_plan(arguments)
        report_path.write_text(json.dumps(report))
        arguments.profile = CUBIC_PROFILE
        with self.assertRaises(ValueError):
            make_plan(arguments)

    def test_source_renderer_contract_cannot_be_missing_or_relabelled(self):
        expected = TorchProfile(SOURCE_RENDERER_PROFILE).renderer_metadata
        verify_renderer({'renderer': {**expected, 'transmit': .1}}, SOURCE_RENDERER_PROFILE)
        verify_renderer({}, CUBIC_PROFILE)
        for metadata in (None, {}, TorchProfile(CUBIC_PROFILE).renderer_metadata,
                         {**expected, 'density_clamp': 'after rotation'}):
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                verify_renderer({'renderer': metadata}, SOURCE_RENDERER_PROFILE)

    def test_optimizer_dispatch_uses_selected_profile_before_any_native_run(self):
        arguments = self.arguments(SOURCE_RENDERER_PROFILE)
        (arguments.baseline / 'run').mkdir(parents=True)
        (arguments.baseline / 'run/report.json').write_text(json.dumps({'history': []}))
        plan = {'profile': SOURCE_RENDERER_PROFILE,
                'identity': {'profile': SOURCE_RENDERER_PROFILE, 'device': 'cpu'},
                'seed_progress': 0, 'trigger_progress': 1, 'example': 'net', 'budget_seconds': 1800}
        def stop_before_execution(options, directory):
            self.assertEqual(options.profile, SOURCE_RENDERER_PROFILE)
            self.assertEqual(options.resume, directory / 'checkpoint.json')
            raise InterruptedError('bounded dispatch only')
        with patch('neural_flow_style.validation.optimizer_recovery.execute', stop_before_execution), \
                patch.object(torch.autograd, 'grad', torch.autograd.grad), \
                patch.object(tnst_checkpoint, 'save_checkpoint', tnst_checkpoint.save_checkpoint), \
                patch.object(tnst_checkpoint, '_write_json', tnst_checkpoint._write_json):
            with self.assertRaisesRegex(InterruptedError, 'bounded dispatch only'):
                optimizer_child(arguments, plan, 'before_swap')
        wrong = copy.copy(arguments)
        wrong.profile = CUBIC_PROFILE
        with self.assertRaisesRegex(ValueError, 'different recovery profile'):
            optimizer_child(wrong, plan, 'before_swap')


if __name__ == '__main__':
    unittest.main()
