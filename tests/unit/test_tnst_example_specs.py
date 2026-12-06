import copy
import json
from pathlib import Path
import tempfile
import unittest

from neural_flow_style.recipes.catalog import audit_reference, load_catalog, resolve_example, source_recipes


class ExampleSpecsTests(unittest.TestCase):
    def test_all_branch_recipes(self):
        catalog = load_catalog()
        counts = {suite: sum(example['suite'] == suite for example in catalog['examples'])
                  for suite in ('semantic', 'style', 'sequence', 'parameters')}
        self.assertEqual(counts, {'semantic': 6, 'style': 6, 'sequence': 1, 'parameters': 5})

    def test_semantic_settings(self):
        for name, channel in (('net', 44), ('square', 65), ('cloud', 6), ('flower', 16), ('fluffy', 60), ('ribbon', 38)):
            parameters = resolve_example(name)['parameters']
            self.assertEqual(parameters['content_channel'], channel)
            self.assertTrue(parameters['content_layer'].endswith('_pre_relu'))
            self.assertEqual((parameters['w_content'], parameters['w_style'], parameters['octave_n']), (1, 0, 3))

    def test_sequence_and_optional_controls(self):
        parameters = resolve_example('fire_seq')['parameters']
        self.assertEqual((parameters['target_frame'], parameters['num_frames'], parameters['window_size']), (70, 20, 9))
        self.assertEqual(resolve_example('net_str')['parameters']['w_field'], 0)
        self.assertEqual(resolve_example('net_top')['parameters']['phi0'], 85)
        self.assertEqual(resolve_example('net_right')['parameters']['theta1'], 110)

    def test_resolution_and_no_execution_claim(self):
        example = resolve_example('fire')
        self.assertEqual(example['dataset']['resolution_zyx'], [200, 300, 200])
        self.assertEqual(example['status'], 'specified_not_executed')
        self.assertEqual(example['parameters']['style_target'], 'data/image/fire.png')

    def test_unknown_and_mutation_isolation(self):
        with self.assertRaises(ValueError):
            resolve_example('unknown')
        catalog = load_catalog()
        original = copy.deepcopy(catalog)
        resolved = resolve_example('net', catalog)
        resolved['dataset']['resolution_xyz'][0] = 1
        self.assertEqual(catalog, original)

    def test_source_recipe_syntax(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'run.bat'
            path.write_text('python styler.py --tag fire --w_style=1\nREM python styler.py --tag net --content_channel 44\n')
            self.assertEqual(source_recipes(path, False), {'fire': {'w_style': '1'}})
            self.assertEqual(source_recipes(path, True)['net']['content_channel'], '44')

    def test_invalid_catalog(self):
        for mutation in ('duplicate', 'override', 'suite', 'revision'):
            catalog = load_catalog()
            if mutation == 'duplicate':
                catalog['examples'].append(catalog['examples'][0])
            elif mutation == 'override':
                catalog['examples'][0]['overrides']['unknown'] = 1
            elif mutation == 'suite':
                catalog['examples'][0]['suite'] = 'unknown'
            else:
                catalog['reference_revision'] = 'untrusted'
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / 'bad.json'
                path.write_text(json.dumps(catalog))
                with self.assertRaises(ValueError):
                    load_catalog(path)

    def test_missing_reference_is_not_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.assertFalse(audit_reference(Path(temporary))['passed'])


if __name__ == '__main__':
    unittest.main()
