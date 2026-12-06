from neural_flow_style.paths import source_file
import ast
from pathlib import Path
import signal
import tempfile
import unittest

from neural_flow_style.validation.checkpoint_crash import CASES, PHASES, ROOT, check_phase, verify_recovery


class CheckpointCrashTests(unittest.TestCase):
    def test_actual_sigkill_at_each_publication_boundary_retains_expected_generation(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'outputs') as temporary:
            for phase in PHASES:
                with self.subTest(phase=phase):
                    directory = Path(temporary) / phase
                    report = check_phase(directory, phase, 'tiny', 60)
                    self.assertTrue(report['passed'])
                    self.assertTrue(report['writer_reaped'])
                    self.assertEqual(report['writer_exit'], -signal.SIGKILL)
                    self.assertEqual(report['published_step'], 2 if phase == 'after_swap' else 1)
                    self.assertEqual(report['frames'], 2)
                    self.assertEqual(verify_recovery(directory, phase, 'tiny')['manifest_sha256'], report['manifest_sha256'])

    def test_native_cases_do_not_substitute_a_smaller_grid(self):
        self.assertEqual(CASES['native-single'], (1, (1, 1, 200, 300, 200)))
        self.assertEqual(CASES['native-sequence'], (20, (1, 1, 200, 300, 200)))

    def test_crash_probe_imports_no_other_ml_framework(self):
        tree = ast.parse(source_file('check_tnst_checkpoint_crash.py').read_text())
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add((node.module or '').split('.')[0])
        self.assertFalse(imports & {'tensorflow', 'warp', 'drjit', 'jax', 'mitsuba'})


if __name__ == '__main__':
    unittest.main()
