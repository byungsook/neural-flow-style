import copy
import json
from pathlib import Path
import tempfile
import unittest

from neural_flow_style.diagnostics.examples import admit, comparison_origin
from neural_flow_style.features.export import digest
from neural_flow_style.recipes.catalog import resolve_example
from neural_flow_style.transport.profiles import CORRECTED_PROFILE, SOURCE_PROFILE


class ExampleComparisonTests(unittest.TestCase):
    def setUp(self):
        example = resolve_example('net')
        self.report = {'passed': True, 'complete': True, 'example': example,
                       'profile': 'torch-port-corrected-transport-v1',
                       'identity': {'parameters': example['parameters']}, 'grid_xyz': [200, 300, 200],
                       'history': [{'octave': index // 20, 'step': index % 20} for index in range(60)],
                       'evaluation': [{'frame': 70, 'initial_loss': 2., 'final_loss': 1.}]}
        self.owner = {'exit_code': 0, 'reaped': True, 'active_after_cleanup': 0, 'unit': 'independent',
                      'last_properties': {'InvocationID': 'unique'}}

    def test_complete_trial_is_admitted(self):
        admit(self.report, self.owner)

    def test_user_style_override_preserves_recipe_and_requires_image_identity(self):
        report = copy.deepcopy(self.report)
        example = resolve_example('fire')
        report['example'] = example
        report['identity']['parameters'] = {**example['parameters'],
                                          'style_target': '/tmp/user-style.png', 'style_sha256': 'a' * 64}
        report['identity']['style'] = {'kind': 'user-image', 'sha256': 'a' * 64}
        count = example['parameters']['iter'] * example['parameters']['octave_n']
        report['history'] = [{'octave': i // example['parameters']['iter'],
                              'step': i % example['parameters']['iter']} for i in range(count)]
        admit(report, self.owner)
        for change in ({'style_sha256': 'b' * 64}, {'style_target': 'relative.png'}, {'iter': 1}):
            changed = copy.deepcopy(report)
            changed['identity']['parameters'].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                admit(changed, self.owner)

    def test_source_profile_requires_matching_explicit_identity(self):
        report = copy.deepcopy(self.report)
        report['profile'] = SOURCE_PROFILE
        with self.assertRaises(ValueError):
            admit(report, self.owner)
        report['identity']['profile'] = SOURCE_PROFILE
        admit(report, self.owner)
        report['profile'] = CORRECTED_PROFILE
        with self.assertRaises(ValueError):
            admit(report, self.owner)

    def test_completed_negative_objective_is_not_confused_with_process_failure(self):
        report = copy.deepcopy(self.report)
        report.update(passed=False)
        report['evaluation'][0]['final_loss'] = 3.
        owner = {**self.owner, 'exit_code': 1, 'service_result': 'exit-code', 'error': 'Service failed: negative objective',
                 'last_properties': {**self.owner['last_properties'], 'ExecMainCode': '1', 'ExecMainStatus': '1'}}
        admit(report, owner, require_improvement=False)
        with self.assertRaises(ValueError):
            admit(report, owner)
        for changed in ({'error': 'unrelated failure'}, {'exit_code': 0}, {'stopped': 'timeout'}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                admit(report, {**owner, **changed}, require_improvement=False)

    def test_probe_partial_and_failed_owner_are_rejected(self):
        for changed in ({'complete': False}, {'passed': False}, {'probe_complete': True}, {'history': []}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                admit({**self.report, **changed}, self.owner)
        for changed in ({'exit_code': 1}, {'reaped': False}, {'active_after_cleanup': 1}, {'cleanup_errors': ['failure']}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                admit(self.report, {**self.owner, **changed})

    def test_recipe_resolution_and_nonfinite_loss_are_rejected(self):
        bad = copy.deepcopy(self.report)
        bad['identity']['parameters']['iter'] = 1
        with self.assertRaises(ValueError):
            admit(bad, self.owner)
        bad = copy.deepcopy(self.report)
        bad['evaluation'][0]['final_loss'] = float('nan')
        with self.assertRaises(ValueError):
            admit(bad, self.owner)
        with self.assertRaises(ValueError):
            admit({**self.report, 'grid_xyz': [48, 48, 48]}, self.owner)

    def test_recovery_is_not_an_independent_repeat(self):
        resumed = {**self.report, 'resumed_from': 'checkpoint-example.json'}
        self.assertEqual(comparison_origin(Path('.'), [self.report, self.report], 'independent-repeat'), {})
        for reports, mode in (([self.report, resumed], 'independent-repeat'),
                              ([resumed, self.report], 'independent-repeat'),
                              ([self.report, self.report], 'checkpoint-recovery')):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                comparison_origin(Path('.'), reports, mode)

    def test_recovery_requires_baseline_checkpoint_and_remaining_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            first = Path(temporary)
            (first / 'run').mkdir()
            receipt_path = first / 'run/checkpoint-example.json'
            payload = receipt_path.with_suffix('.pt')
            payload.write_bytes(b'hash-checked payload')
            receipt = {'identity': self.report['identity'], 'sha256': digest(payload), 'octave': 1, 'next_step': 20}
            receipt_path.write_text(json.dumps(receipt))
            resumed = copy.deepcopy(self.report)
            resumed['resumed_from'] = str(receipt_path)
            origin = comparison_origin(first, [self.report, resumed], 'checkpoint-recovery')
            self.assertEqual((origin['inherited_steps'], origin['replayed_steps']), (40, 20))
            resumed['history'][0]['step'] = 7
            with self.assertRaises(ValueError):
                comparison_origin(first, [self.report, resumed], 'checkpoint-recovery')
            resumed['history'] = self.report['history']
            for changed in ({'octave': 2, 'next_step': 20}, {'sha256': 'incorrect'}, {'octave': -1}):
                receipt_path.write_text(json.dumps({**receipt, **changed}))
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    comparison_origin(first, [self.report, resumed], 'checkpoint-recovery')
            receipt_path.write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):
                comparison_origin(first / 'other', [self.report, resumed], 'checkpoint-recovery')

    def test_budget_stop_recovery_ignores_timing_but_not_numerical_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, interrupted = root / 'first', root / 'stopped'
            first.mkdir()
            (interrupted / 'run').mkdir(parents=True)
            (first / 'owner.json').write_text(json.dumps(self.owner))
            owner = {'exit_code': 1, 'reaped': True, 'active_after_cleanup': 0, 'unit': 'stopped',
                     'service_result': 'exit-code', 'error': 'Service failed: expected budget stop',
                     'last_properties': {'InvocationID': 'stopped-id', 'ExecMainCode': '1', 'ExecMainStatus': '1'}}
            (interrupted / 'owner.json').write_text(json.dumps(owner))
            history = [{**step, 'seconds': 123.} for step in self.report['history'][:25]]
            stopped = {'complete': False, 'passed': False, 'budget_stopped': True, 'probe_complete': False,
                       'identity': self.report['identity'], 'history': history}
            (interrupted / 'run/report.json').write_text(json.dumps(stopped))
            receipt_path = interrupted / 'run/checkpoint-stopped.json'
            payload = receipt_path.with_suffix('.pt')
            payload.write_bytes(b'checkpoint')
            receipt_path.write_text(json.dumps({'identity': self.report['identity'], 'sha256': digest(payload),
                                                'octave': 1, 'next_step': 5}))
            resumed = copy.deepcopy(self.report)
            resumed.update(resumed_from=str(receipt_path), history=history + resumed['history'][25:])
            origin = comparison_origin(first, [self.report, resumed], 'interrupted-recovery', interrupted)
            self.assertEqual((origin['inherited_steps'], origin['replayed_steps']), (25, 35))
            resumed['history'][0]['step'] = 9
            with self.assertRaises(ValueError):
                comparison_origin(first, [self.report, resumed], 'interrupted-recovery', interrupted)
            with self.assertRaises(ValueError):
                comparison_origin(first, [self.report, resumed], 'independent-repeat', interrupted)


if __name__ == '__main__':
    unittest.main()
