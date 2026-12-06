import argparse
import copy
from pathlib import Path
import unittest

from neural_flow_style.workflows.suite import admit_comparison, coverage_summary, markdown_summary, selected_examples, suite_plan, trial_command


class SuitePlanTests(unittest.TestCase):
    def test_coverage_keeps_unexecuted_incomplete_failed_and_verified_distinct(self):
        state = {'complete': False, 'passed': False, 'plan': suite_plan(['net', 'fire']),
                 'trials': [], 'comparisons': []}
        self.assertEqual([entry['status'] for entry in coverage_summary(state)], ['not_executed'] * 2)
        state['trials'] = [{'name': 'net', 'arm': 'run', 'status': 'complete'},
                           {'name': 'net', 'arm': 'repeat', 'status': 'running'}]
        self.assertEqual(coverage_summary(state)[0]['status'], 'running')
        state['error'] = 'interrupted'
        self.assertEqual(coverage_summary(state)[0]['status'], 'incomplete')
        self.assertEqual(coverage_summary(state)[0]['missing_or_incomplete_arms'], ['repeat'])
        del state['error']
        state['trials'][1]['status'] = 'complete'
        self.assertEqual(coverage_summary(state)[0]['status'], 'executed_comparison_pending')
        state['comparisons'] = [{'name': 'net', 'passed': False, 'directory': '/comparison'}]
        self.assertEqual(coverage_summary(state)[0]['status'], 'failed')
        state['comparisons'][0]['passed'] = True
        state['coverage'] = coverage_summary(state)
        self.assertEqual(state['coverage'][0]['status'], 'numerically_verified')
        self.assertEqual(state['coverage'][0]['visual_review'], 'pending')
        self.assertEqual(state['coverage'][1]['status'], 'not_executed')
        text = markdown_summary(state)
        self.assertIn('| fire | not_executed | none | run, repeat |', text)
        self.assertIn('not visual approval', text)
        state['trials'][1]['status'] = 'running'
        self.assertEqual(coverage_summary(state)[0]['status'], 'failed')

    def test_comparison_owner_must_match_the_completed_numerical_result(self):
        success = {'complete': True, 'passed': True}
        owner = {'exit_code': 0, 'reaped': True, 'active_after_cleanup': 0, 'cleanup_errors': [],
                 'error': None, 'stopped': False, 'unit': 'comparison-unit',
                 'last_properties': {'InvocationID': 'comparison-invocation'}}
        admit_comparison(success, owner)
        negative = {'complete': True, 'passed': False}
        failed_owner = copy.deepcopy(owner)
        failed_owner.update(exit_code=1, service_result='exit-code', error='Service failed: exit-code')
        failed_owner['last_properties'].update(ExecMainCode='1', ExecMainStatus='1')
        admit_comparison(negative, failed_owner)
        for result, receipt in ((success, failed_owner), (negative, owner),
                                ({'complete': False, 'passed': False}, failed_owner),
                                ({**negative, 'error': 'source changed'}, failed_owner)):
            with self.assertRaises(ValueError):
                admit_comparison(result, receipt)
        for field, value in (('stopped', True), ('error', 'timeout'), ('active_after_cleanup', 1),
                             ('cleanup_errors', ['leftover process'])):
            with self.assertRaises(ValueError):
                admit_comparison(negative, {**failed_owner, field: value})

    def test_all_and_active_groups_include_exact_required_arms(self):
        all_plan = suite_plan(selected_examples('all'))
        active = suite_plan(selected_examples('active'))
        self.assertEqual(len(all_plan), 18)
        self.assertEqual(sum(len(item['arms']) for item in all_plan), 37)
        self.assertEqual(len(active), 13)
        self.assertEqual(sum(len(item['arms']) for item in active), 27)
        self.assertEqual(len(selected_examples('single-frame')), 17)
        self.assertEqual(selected_examples('sequence'), ['fire_seq'])

    def test_selection_rejects_unknown_and_duplicate_examples(self):
        self.assertEqual(selected_examples('all', ['net', 'fire']), ['net', 'fire'])
        for names in ([], ['missing'], ['net', 'net']):
            with self.assertRaises((ValueError, KeyError)):
                selected_examples('all', names)

    def test_commands_preserve_recipe_and_only_control_disables_temporal(self):
        arguments = argparse.Namespace(cache=Path('/cache'), model=Path('/model'), checks=Path('/checks'),
                                       reference=Path('/reference'), device='cuda', single_budget=1800, sequence_budget=7200,
                                       profile='torch-port-source-operators-v1')
        original = trial_command(arguments, 'fire_seq', 'run', Path('/first'))
        control = trial_command(arguments, 'fire_seq', 'control', Path('/second'))
        self.assertNotIn('--no-temporal', original)
        self.assertIn('--no-temporal', control)
        self.assertIn('7200', control)
        self.assertEqual(original[original.index('--profile') + 1], arguments.profile)
        self.assertEqual(control[control.index('--profile') + 1], arguments.profile)
        self.assertNotIn('--resume', original)
        self.assertNotIn('--probe', original)
        with self.assertRaises(ValueError):
            trial_command(arguments, 'net', 'control', Path('/invalid'))


if __name__ == '__main__':
    unittest.main()
