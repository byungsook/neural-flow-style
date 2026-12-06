import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch

from neural_flow_style.environment import styles
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.lnst_helpers import image_target, objective
from neural_flow_style.paths import BUNDLED_REFERENCE
from neural_flow_style.recipes.catalog import resolve_example, select_sequence_frames
from neural_flow_style.scenes.styles import load_style
from neural_flow_style.workflows.lnst import parser as lnst_parser
from neural_flow_style.workflows.stylize import parser, build_plan


class OriginalTargetTests(unittest.TestCase):
    def test_verified_provisioning_is_shared_by_both_methods_and_rejects_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / 'fixture.png'
            Image.fromarray(np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)).save(fixture)
            asset = dict(filename='fire.png', sha256=digest(fixture), kind='historical-image',
                         url='https://example.test/pinned/fire.png', revision='test')
            with mock.patch.object(styles, 'STYLE_ROOT', root / 'assets'), mock.patch.object(styles, 'ASSETS', {'fire': asset}), \
                    mock.patch.object(styles.urllib.request, 'urlopen', return_value=io.BytesIO(fixture.read_bytes())) as request:
                styles.prepare(root / 'assets')
                styles.prepare(root / 'assets')
                request.assert_called_once()
                image, tnst_identity = load_style(BUNDLED_REFERENCE, resolve_example('fire')['parameters'])
                tensor, lnst_identity = image_target(None, 'fire')
                self.assertEqual(tnst_identity, lnst_identity)
                np.testing.assert_array_equal(np.asarray(image), np.asarray(Image.open(fixture)))
                torch.testing.assert_close(tensor[0].permute(1, 2, 0), torch.tensor(np.asarray(image).copy()).float() / 255)
                (root / 'assets/files/fire.png').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                    load_style(BUNDLED_REFERENCE, resolve_example('fire')['parameters'])

    def test_missing_original_does_not_become_a_procedural_target(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(styles, 'STYLE_ROOT', Path(tmp)):
            with self.assertRaisesRegex(ValueError, 'nfs assets styles'):
                image_target(None, 'fire')

    def test_style_is_center_cropped_instead_of_stretched(self):
        args = lnst_parser().parse_args(['stylize', '--cache', 'c', '--model', 'm', '--checks', 'x', '--output', 'o'])
        style = torch.ones(1, 3, 20, 100)
        style[..., 40:60] = .25
        with mock.patch('neural_flow_style.optimization.lnst_helpers.LNSTObjective') as constructor:
            objective(None, args, (20, 20), style, None, 'cpu')
            cropped = constructor.call_args.kwargs['style_rgb']
        torch.testing.assert_close(cropped, torch.full((1, 3, 20, 20), .25), atol=0, rtol=0)

    def test_full_frame_range_reaches_worker_and_render_plan_without_mutating_catalog(self):
        args = parser().parse_args(['fire_seq', '--cache', 'c', '--model', 'm', '--checks', 'x',
            '--output', 'outputs/full-plan', '--frame-start', '0', '--frame-stop', '120', '--render', 'mitsuba'])
        stages = build_plan(args)['stages']
        command = stages[0]['command']
        self.assertEqual(command[command.index('--frame-start') + 1], '0')
        self.assertEqual(command[command.index('--frame-stop') + 1], '120')
        self.assertEqual(stages[-1]['frames'], list(range(120)))
        self.assertEqual(resolve_example('fire_seq')['parameters']['num_frames'], 20)
        for start, stop in ((-1, 20), (20, 20), (0, 121)):
            with self.assertRaises(ValueError):
                select_sequence_frames(resolve_example('fire_seq'), start, stop)
        with self.assertRaises(ValueError):
            select_sequence_frames(resolve_example('fire'), 0, 120)
        args = parser().parse_args(['fire_seq', '--cache', 'c', '--model', 'm', '--checks', 'x',
            '--output', 'outputs/full-plan', '--frame-start', '70', '--frame-stop', '71', '--optimizer', 'mitsuba-full'])
        with self.assertRaisesRegex(ValueError, 'use Torch for sequence'):
            build_plan(args)
