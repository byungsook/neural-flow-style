from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from neural_flow_style.simulation.build import MANTA_REVISION, build_plan, verify_source


class SourceSetupTests(unittest.TestCase):
    def test_plan_does_not_execute_or_install_other_frameworks(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'new'
            plan = build_plan(output, Path('/reference/manta'), '/bin/uv', 8)
            self.assertFalse(output.exists())
            self.assertEqual([step['name'] for step in plan], ['python', 'dependencies', 'configure', 'compile'])
            self.assertEqual(plan[0]['command'][:4], ['/bin/uv', 'venv', '--python', '3.10.19'])
            self.assertIn('-DNUMPY=ON', plan[2]['command'])
            self.assertIn('-DDOUBLEPRECISION=OFF', plan[2]['command'])
            self.assertIn('-DGUI=OFF', plan[2]['command'])
            self.assertNotIn('-r', plan[1]['command'])
            self.assertNotIn('tensorflow', str(plan))
            self.assertNotIn('requirements-tnst-torch-linux.txt', str(plan))

    def test_wrong_or_dirty_source_is_rejected_before_reference_execution(self):
        for results in (['wrong'], [MANTA_REVISION, ' M source/grid.cpp']):
            with self.subTest(results=results), patch('neural_flow_style.simulation.build.subprocess.check_output', side_effect=results):
                with self.assertRaises(ValueError):
                    verify_source(Path('/source'), Path('/reference'))


if __name__ == '__main__':
    unittest.main()
