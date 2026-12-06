import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from neural_flow_style.environment.setup import DEFAULT_STEP_TIMEOUT, execute, fetch_archive, setup_plan


class ReproductionSetupTests(unittest.TestCase):
    def test_plan_has_no_side_effects(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'new-environment'
            plan = setup_plan(output)
            self.assertFalse(output.exists())
            self.assertEqual(len(plan), 6)
            self.assertFalse(any(step.get('command', [None])[0] == 'git' for step in plan))

    def test_only_torch_is_installed_and_used_for_export_and_validation(self):
        plan = {step['name']: step for step in setup_plan(Path('/tmp/tnst-example'))}
        self.assertEqual(plan['torch-dependencies']['command'][:2], ['uv', 'sync'])
        self.assertIn('--locked', plan['torch-dependencies']['command'])
        self.assertFalse(any('tensorflow' in name for name in plan))
        self.assertEqual(plan['model-export']['command'][0], '/tmp/tnst-example/torch/bin/python')
        self.assertEqual(plan['torch-validation']['command'][0], '/tmp/tnst-example/torch/bin/python')
        self.assertIn('--require-torch-only', plan['torch-validation']['command'])
        self.assertNotIn('requirements-lnst-linux.txt', str(plan))

    def test_invalid_archive_is_preserved_not_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'invalid.zip'
            source.write_bytes(b'not the official model')
            destination = root / 'model.zip'
            with self.assertRaises(ValueError):
                fetch_archive(destination, source)
            self.assertFalse(destination.exists())
            self.assertTrue(destination.with_suffix('.part').exists())

    def test_explicit_standalone_uv_is_used(self):
        plan = setup_plan(Path('/tmp/tnst-example'), '/standalone/bin/uv')
        for step in plan[:2]:
            self.assertEqual(step['command'][0], '/standalone/bin/uv')

    def test_plan_records_default_and_explicit_stage_deadlines(self):
        for timeout in (DEFAULT_STEP_TIMEOUT, 7200):
            plan = setup_plan(Path('/tmp/tnst-timeout'), step_timeout=timeout)
            commands = [step for step in plan if 'command' in step]
            self.assertEqual(len(commands), 4)
            self.assertTrue(all(step['timeout_seconds'] == timeout for step in commands))
        default = setup_plan(Path('/tmp/tnst-timeout'))
        self.assertEqual(default[1]['timeout_seconds'], 1200)

    def test_invalid_stage_deadline_rejected_without_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'invalid'
            for timeout in (0, -1, True, 1.5, float('inf'), float('nan'), '7200'):
                with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                    execute(output, step_timeout=timeout)
                self.assertFalse(output.exists())

    def test_actual_subprocess_receives_deadline_and_failure_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'failure'
            with patch('neural_flow_style.environment.setup.platform.system', return_value='Linux'), \
                    patch('neural_flow_style.environment.setup.platform.machine', return_value='x86_64'), \
                    patch('neural_flow_style.environment.setup.shutil.which', return_value='/fake/uv'), \
                    patch('neural_flow_style.environment.setup.subprocess.run',
                          side_effect=subprocess.TimeoutExpired('fake-uv', 7)) as run:
                with self.assertRaises(subprocess.TimeoutExpired):
                    execute(output, uv_executable='/fake/uv', step_timeout=7)
            self.assertEqual(run.call_args.kwargs['timeout'], 7)
            self.assertTrue((output / 'torch-venv.log').is_file())
            report = json.loads((output / 'setup-report.json').read_text())
            self.assertFalse(report['complete'])
            self.assertEqual(report['step_timeout_seconds'], 7)
            self.assertEqual(report['steps'], [])
            self.assertIn('TimeoutExpired', report['error'])


if __name__ == '__main__':
    unittest.main()
