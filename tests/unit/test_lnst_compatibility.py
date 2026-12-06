import argparse
import gzip
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from neural_flow_style.features.export import digest
from neural_flow_style.optimization.lnst import execute
from neural_flow_style.particles.cache import read_cache, write_cache
from neural_flow_style.particles.partio import import_cache, read_bgeo
from neural_flow_style.recipes.lnst import apply_recipe
from neural_flow_style.scenes.lnst_sph import scene
from neural_flow_style.workflows.lnst import parser


class ToyFeatures(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.manifest_sha256 = digest(model / 'model.json')
    def forward(self, image, endpoints):
        return {name: image for name in endpoints}


class LNSTCompatibilityTests(unittest.TestCase):
    def test_classic_binary_import_preserves_axes_density_ids_and_external_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # BGEO v5: homogeneous positions followed by integer IDs and density.
            header = b'BgeoV' + struct.pack('>9i', 5, 2, 0, 0, 0, 2, 0, 0, 0)
            descriptors = b'\x00\x02id' + struct.pack('>HIi', 1, 1, 0)
            descriptors += b'\x00\x07density' + struct.pack('>HIf', 1, 0, 1000.)
            body = struct.pack('>4fif4fif', 1., 2., 3., 1., 51, 900., 4., 5., 6., 1., 7, 1100.)
            path = root / 'source-000.bgeo'
            with gzip.open(path, 'wb') as stream:
                stream.write(header + descriptors + body)
            data = read_bgeo(path)
            np.testing.assert_array_equal(data['id'][:, 0], [51, 7])
            args = argparse.Namespace(source=root, pattern='source-{frame:03d}.bgeo', domain=[10., 10., 10.],
                resolution=[10, 10, 10], radius=.25, rest_density=1000., neighbors=1, density_units='physical-rest-density',
                frame_start=0, frames=1, density_attribute='density', id_attribute='id', id_policy='require')
            output = root / 'imported'
            import_cache(args, output)
            metadata, frames = read_cache(output / 'cache')
            self.assertEqual(metadata['input_kind'], 'external')
            self.assertFalse(metadata['simulation_provenance_verified'])
            np.testing.assert_array_equal(frames[0]['ids'], [7, 51])
            np.testing.assert_allclose(frames[0]['positions'], [[.6, .5, .4], [.3, .2, .1]])
            np.testing.assert_array_equal(frames[0]['density'][:, 0], [1100., 900.])
            path.write_bytes(b'tampered')
            with self.assertRaises(ValueError):
                read_cache(output / 'cache')

    def test_signed_multikernel_attributes_roundtrip_without_physical_density_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame = dict(positions=np.full((2, 3), .5, np.float32), ids=np.array([51, 7], np.int64),
                         density=np.array([[.7, -.2], [0., .3]], np.float32))
            output = Path(tmp) / 'cache'
            write_cache(output, [frame], domain=(1.,)*3, resolution=(16,)*3, radius=.025, description='signed residuals')
            _, arrays = read_cache(output)
            np.testing.assert_array_equal(arrays[0]['density'], frame['density'][::-1])

    def test_streaming_cache_preserves_complete_frames_when_source_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'cache'
            frame = dict(positions=np.full((2, 3), .5, np.float32), ids=np.array([51, 7], np.int64))
            def stream():
                yield frame
                # The first frame is durable before the next source step runs.
                self.assertTrue((output / 'frame-000.npz').is_file())
                journal = json.loads((output / 'frame-journal.jsonl').read_text())
                self.assertEqual(journal['sha256'], digest(output / journal['path']))
                raise OSError('source interrupted')
            with self.assertRaisesRegex(OSError, 'source interrupted'):
                write_cache(output, stream(), domain=(1.,)*3, resolution=(16,)*3,
                            radius=.025, description='interrupted stream')
            self.assertFalse((output / 'manifest.json').exists())
            self.assertFalse(list(output.glob('*.pending.npz')))

    def test_native_scene_parameters_and_recipes_preserve_original_choices(self):
        chocolate, metadata = scene('chocolate', Path('/sim/data'), 128, 120)
        self.assertEqual(metadata['domain'], [12.8]*3)
        self.assertEqual(metadata['resolution'], [200]*3)
        material = chocolate['Materials'][0]
        viscosity = material['Weiler et al. 2018']
        # Compare dynamic physical coefficients, not incompatible JSON values.
        self.assertEqual(viscosity['viscosity'] * material['density0'], 5000.)
        self.assertEqual(viscosity['viscosityBoundary'] * material['density0'], 5000.)
        self.assertEqual(metadata['viscosity_conversion']['modern_kinematic_viscosity'], 5.)
        self.assertEqual(chocolate['Configuration']['cflMaxTimeStepSize'], .0005)
        self.assertEqual((viscosity['viscoMaxError'], viscosity['viscoMaxIter']), (.0001, 200))
        self.assertEqual(metadata['solver_accuracy']['viscosity_relative_tolerance'], .0001)
        dambreak, metadata = scene('dambreak2d', Path('/sim/data'), 128, 200)
        self.assertEqual(metadata['domain'], [12.8, 25.6])
        self.assertTrue(dambreak['Configuration']['sim2D'])
        self.assertEqual(dambreak['Configuration']['cflMaxTimeStepSize'], .0025)
        self.assertEqual(dambreak['Materials'][0]['Standard viscosity']['viscosity'], .01)
        args = parser().parse_args(['stylize', '--example', 'dambreak2d', '--steps', '7', '--cache', 'a', '--model', 'm', '--checks', 'c', '--output', 'o'])
        apply_recipe(args, {'--steps'})
        self.assertEqual((args.steps, args.network, args.tv_weight, args.temporal_policy), (7, 'vgg19', .01, 'per-frame'))

    def test_per_frame_births_checkpoint_resume_matches_uninterrupted_cpu_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'model'; model.mkdir(); (model / 'model.json').write_text('{}')
            frames = [dict(positions=np.array([[.35, .4], [.6, .7]], np.float32), ids=np.array([7, 19], np.int64), density=np.full((2, 1), 1000., np.float32)),
                      dict(positions=np.array([[.4, .45], [.65, .75], [.5, .5]], np.float32), ids=np.array([7, 19, 51], np.int64), density=np.full((3, 1), 1000., np.float32))]
            cache = root / 'cache'
            target = root / 'style.png'
            from PIL import Image
            Image.fromarray(np.random.default_rng(9).integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(target)
            write_cache(cache, frames, domain=(1., 1.), resolution=(16, 16), radius=.04, neighbors=2,
                        density_units='physical-rest-density', description='ragged identity test')
            args = parser().parse_args(['stylize', '--cache', str(cache), '--model', str(model), '--checks', 'certificate',
                '--mode', 'color', '--style-file', str(target), '--style-layers', 'input', '--layer-weights', '1',
                '--temporal-policy', 'per-frame', '--window-sigma', '1', '--steps', '4', '--device', 'cpu', '--output', str(root/'unused')])
            args.checks_digest = 'test-certificate'
            full, partial, resumed = (root / name for name in ('full', 'partial', 'resumed'))
            for path in (full, partial, resumed): path.mkdir()
            with mock.patch('neural_flow_style.features.vgg.load_lnst_model', return_value=ToyFeatures(model)):
                reference = execute(args, full)
                args.stop_after = 2
                interrupted = execute(args, partial)
                self.assertFalse(interrupted['complete'])
                self.assertTrue(interrupted['checkpointed'])
                args.stop_after = None; args.resume = partial / 'checkpoint.json'
                recovered = execute(args, resumed)
                self.assertEqual(reference['history'], recovered['history'])
                for index in range(2):
                    with np.load(full/f'frame-{index:03d}.npz') as a, np.load(resumed/f'frame-{index:03d}.npz') as b:
                        for key in a.files: np.testing.assert_array_equal(a[key], b[key])
                args.lr *= 2
                with self.assertRaises(ValueError):
                    execute(args, root / 'bad')


if __name__ == '__main__':
    unittest.main()
