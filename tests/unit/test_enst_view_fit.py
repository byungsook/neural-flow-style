"""ENST view selection and higher-order transport regressions."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from weakref import ref

import numpy as np
from PIL import Image
import torch

from neural_flow_style.features.enst import DEFAULT_LAYERS
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.enst_training import read_style
from neural_flow_style.paths import RESOURCE_ROOT
from neural_flow_style.rendering.enst import ENSTRenderer, patch_camera
from neural_flow_style.rendering.volume_orbit import orbit_camera

from neural_flow_style.optimization.enst_view_fit import maccormack_rk2, main, octave_cameras, rk2, run


def write_cache(directory, density):
    directory.mkdir()
    path = directory / 'frame.npz'
    np.savez_compressed(path, density=density)
    (directory / 'manifest.json').write_text(json.dumps({
        'schema_version': 1, 'complete': True, 'grid_xyz': list(reversed(density.shape[1:])), 'frame_start': 0,
        'frame_count': 1, 'saved': [{'frame': 0, 'path': path.name, 'sha256': digest(path)}]
    }))


class TestENSTViewFitCameras(unittest.TestCase):
    def test_large_camera_bank_releases_ray_grids_and_replays_evicted_views(self):
        cameras = [orbit_camera(patch_camera(), yaw, 15) for yaw in range(0, 360, 10)]
        get_camera, specs = octave_cameras((8, 8, 8), (1., 1., 1.), cameras, (12, 12))
        first = ref(get_camera(0))
        expected_grid = first().grid.clone()
        for index in range(len(cameras)):
            self.assertEqual(get_camera(index).specification['camera'], cameras[index])
        self.assertIsNone(first())
        self.assertEqual([s['camera'] for s in specs], cameras)
        self.assertTrue(torch.equal(get_camera(0).grid, expected_grid))

    def test_sampled_profile_inherits_its_real_optics_and_rejects_inconsistent_declarations(self):
        from neural_flow_style.optimization.enst_view_fit import projection_optics

        def level(n, gamma):
            camera = ENSTRenderer((n,) * 3, (1.,) * 3, patch_camera(), resolution_hw=(12, 12), absorption=gamma)
            return {'size': n, 'views': [{'renderer': dict(camera.specification)} for _ in range(3)]}

        optics = {'absorption_per_fine_cell': .03, 'octave_opacity': 'world'}
        profile = {'octaves': [level(16, .06), level(32, .03)]}
        self.assertEqual(projection_optics(None, None, profile), optics)
        profile['loss_optics'] = optics
        self.assertEqual(projection_optics(.03, None, profile), optics)
        self.assertEqual(projection_optics(None, 'world', profile), optics)
        for gamma, policy in ((.1, None), (None, 'cell')):
            with self.assertRaisesRegex(ValueError, 'differ from the sampled'):
                projection_optics(gamma, policy, profile)
        profile['loss_optics'] = {'absorption_per_fine_cell': .03, 'octave_opacity': 'cell'}
        with self.assertRaisesRegex(ValueError, 'disagree'):
            projection_optics(None, None, profile)
        del profile['loss_optics']
        profile['octaves'][0]['views'][1]['renderer']['absorption_per_minimum_voxel_cell'] = .03
        with self.assertRaisesRegex(ValueError, 'disagree'):
            projection_optics(None, None, profile)
        profile['octaves'][0]['views'][1]['renderer'].pop('absorption_per_minimum_voxel_cell')
        with self.assertRaisesRegex(ValueError, 'must declare'):
            projection_optics(None, None, profile)
        self.assertEqual(projection_optics(None, None),
                         {'absorption_per_fine_cell': .1, 'octave_opacity': 'cell'})

    def test_rejects_invalid_choices_before_starting_a_fit(self):
        with tempfile.TemporaryDirectory() as path:
            out = Path(path) / 'fit'
            common = ['nfs enst fit-views', '--cache', path, '--model', path, '--style', path,
                      '--frame', '0', '--output', str(out)]
            for flags in (['--yaws', '0', '--view', '45', '35'], ['--view', '0', 'nan'],
                          ['--view-group'], ['--view-group', '-1'], ['--view-group', '1'],
                          ['--view-group', '0', '0'], ['--view-group', '0.5'],
                          ['--view', '0', '0', '--view-group', '0', '--view-group', '1'],
                          ['--view', 'inf', '35'], ['--view', '45'], ['--normalization', '0'],
                          ['--normalization', 'nan'], ['--normalization', '1e100'], ['--normalization', '1e-100'],
                          ['--layers'], ['--layers', 'conv9_1'], ['--layers', 'conv1_1', 'conv1_1'],
                          ['--octave-style-scale', 'unknown'], ['--target-fraction', 'nan'],
                          ['--cuts', '-1'], ['--iterations', '2', '--cuts', '3'],
                          ['--iterations', '0'], ['--coarse-iterations', '0'],
                          ['--octaves', '1', '--coarse-iterations', '1'],
                          ['--target-fraction', '0'], ['--target-fraction', '.5', '--style-size', '128'],
                          ['--motif-fraction', '1', 'nan'], ['--motif-fraction', '0', '.5'],
                          ['--motif-fraction', '1', '0'], ['--motif-fraction', 'inf', '.2'],
                          ['--motif-fraction', '3', '.3', '--target-fraction', '.5'],
                          ['--motif-fraction', '3', '.3', '--style-size', '32']):
                with self.subTest(flags=flags), patch('sys.argv', common + flags), redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit) as stopped:
                        main()
                    self.assertEqual(stopped.exception.code, 2)
                    self.assertFalse(out.exists())
                    self.assertFalse(out.with_name('fit-owner').exists())

    def test_direct_artwork_maximum_accepts_an_equally_accurate_short_axis_repeat(self):
        from neural_flow_style.features.enst_scale import loss_smoke_width
        from neural_flow_style.optimization.enst_view_fit import fit_motif_scale

        source = torch.full((1, 1, 8, 8, 8), .5)
        extent, camera, raster = [1., 1., 1.], patch_camera(), (10, 10)
        renderer = ENSTRenderer(source.shape[-3:], extent, camera, resolution_hw=raster)
        width = loss_smoke_width(renderer(source)[0, 0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'panorama.png'
            Image.new('L', (5000, 500)).save(path)
            def size(pitch):
                return fit_motif_scale(path, ('0,100', pitch / width), source, extent, camera, raster, 0, (0, 0))
            edge, scale = size(41.)
            self.assertEqual(edge, 2048)
            self.assertEqual(scale['artwork_hw'], [205, 2048])
            self.assertEqual(scale['motif_repeat_vgg_px'], 41.)
            with self.assertRaisesRegex(ValueError, '2048'):
                size(42.)

    def test_projected_native_relative_targets_follow_the_first_fitted_camera_at_both_readback_views(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_cache(root / 'cache', np.ones((1, 32, 32, 32), dtype=np.float32) * .01)
            (root / 'features.pt').write_bytes(b'test features')
            style = root / 'art.png'
            Image.new('L', (48, 48), 128).save(style)
            scene = json.loads((RESOURCE_ROOT / 'configs/smoke-front-volume-v1.json').read_text())
            scene['extent_xyz'], scene['camera'] = [1., 1., 1.], patch_camera()
            scene['presets']['preview']['height'] = scene['presets']['preview']['width']
            path = root / 'scene.json'
            path.write_text(json.dumps(scene))
            args = ['fit-views', '--worker', '--cache', str(root / 'cache'), '--model', str(root), '--frame', '0',
                    '--scene', str(path), '--style', str(style), '--mode', 'density', '--device', 'cpu',
                    '--view', '0', '0', '--view', '45', '0', '--octave-style-scale', 'relative', '--iterations', '1',
                    '--loss-raster', 'projected', '--style-size', '157']
            module = 'neural_flow_style.optimization.enst_view_fit'
            def simple_loss(features, target, layers):
                return lambda image: (image - target.mean()).square().mean()
            with patch(module + '.ENSTVGG19', return_value=torch.nn.Identity()), \
                    patch(module + '.ENSTStyleLoss', side_effect=simple_loss), patch('torch.set_num_threads'), \
                    patch('torch.set_num_interop_threads'), redirect_stdout(StringIO()):
                for first, expected in [(1, 80), (0, 78)]:
                    with self.subTest(first=first):
                        output = root / f'fit-{first}'
                        group = ['--view-group', str(first), str(1-first)]
                        with patch('sys.argv', args + group + ['--output', str(output)]):
                            main()
                        report_path = output / 'report.json'
                        report = json.loads(report_path.read_text())
                        self.assertEqual(report['octave_style_reference_view'], first)
                        self.assertEqual([o['style_size'] for o in report['octaves']], [expected, 157])

    def test_motif_fraction_replays_first_fitted_fine_camera_and_explicit_size(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            density = np.zeros((1, 12, 16, 12), dtype=np.float32)
            density[:, 1:11, 2:14, 4:7] = np.linspace(.25, 5., 10)[:, None, None]
            write_cache(root / 'cache', density)
            (root / 'features.pt').write_bytes(b'test features')
            style = root / 'portrait.png'
            Image.fromarray(np.arange(90 * 45, dtype=np.uint8).reshape(90, 45)).save(style)
            args = ['fit-views', '--cache', str(root / 'cache'), '--model', str(root), '--style', str(style),
                    '--worker', '--device', 'cpu', '--frame', '0', '--mode', 'density', '--iterations', '1',
                    '--normalization', '5', '--octave-style-scale', 'relative', '--learning-rate', '.01',
                    '--view', '0', '0', '--view', '90', '12', '--view-group', '1', '--view-group', '0']
            module = 'neural_flow_style.optimization.enst_view_fit'

            def fit(directory, flags):
                out = root / directory
                with patch('sys.argv', args + ['--output', str(out)] + flags):
                    main()
                return json.loads((out / 'report.json').read_text())

            def loss(_features, target, _layers):
                return lambda image: (image - target.mean()).square().mean()

            with patch(module + '.ENSTVGG19', return_value=torch.nn.Identity()), \
                    patch(module + '.ENSTStyleLoss', side_effect=loss), patch('torch.set_num_threads'), \
                    patch('torch.set_num_interop_threads'), redirect_stdout(StringIO()):
                explicit = fit('explicit', ['--style-size', '96'])
                self.assertNotIn('artwork_scale', explicit)
                spec = explicit['octaves'][-1]['renderers'][1]
                renderer = ENSTRenderer(density.shape[-3:], spec['extent_xyz'], spec['camera'],
                                        resolution_hw=spec['resolution_hw'])
                image = renderer(torch.from_numpy(density)[None] / 5.)[0, 0].numpy()
                occupied = np.where((image > .1 * image.max()).any(axis=0))[0]
                expected_width = int(occupied[-1] - occupied[0] + 1)
                optical = fit('optical', ['--motif-fraction', '15', str(16 / expected_width),
                                          '--loss-absorption', '.8', '--octave-opacity', 'world'])
                self.assertEqual(optical['loss_optics'], {'absorption_per_fine_cell': .8, 'octave_opacity': 'world'})
                self.assertEqual([[camera['absorption_per_minimum_voxel_cell'] for camera in stage['renderers']]
                                  for stage in optical['octaves']], [[1.6, 1.6], [.8, .8]])
                self.assertNotEqual(optical['snapshots'][-1]['losses'], explicit['snapshots'][-1]['losses'])
                fraction = 16 / expected_width  # 15 source pixels in the 45px-wide original become 16 of 48.
                actual = fit('motif', ['--motif-fraction', '15', str(fraction)])
                rec = actual['artwork_scale']
                self.assertTrue(actual['complete'] and actual['passed'])
                self.assertEqual(actual['style_size'], 96)
                self.assertEqual(rec['fit_view'], 1)
                self.assertEqual([rec['yaw_degrees'], rec['elevation_degrees']], [90., 12.])
                self.assertEqual(rec['source_artwork_hw'], [90, 45])
                self.assertEqual(rec['artwork_hw'], [96, 48])
                self.assertEqual(rec['fine_vgg_width'], image.shape[1])
                self.assertEqual(rec['loss_smoke_width_vgg_px'], expected_width)
                self.assertEqual(rec['loss_peak_fraction_exclusive'], .1)
                self.assertEqual(rec['motif_repeat_vgg_px'], 16)
                self.assertEqual(rec['motif_repeat_over_loss_smoke'], fraction)
                self.assertEqual(rec['requested_motif_repeat_over_loss_smoke'], fraction)
                self.assertEqual(actual['octaves'], explicit['octaves'])
                self.assertEqual([s['sha256'] for s in actual['snapshots']], [s['sha256'] for s in explicit['snapshots']])
                self.assertEqual(actual['snapshots'][0]['losses'], explicit['snapshots'][0]['losses'])
                for name, repeat, fract, error in [
                    ('short', 15., 9 / expected_width, '32-pixel'),
                    ('large', 15., 400 / expected_width, '2048'),
                    ('out-of-art', 46., fraction, 'within the source artwork width'),
                ]:
                    with self.subTest(case=name), self.assertRaisesRegex(ValueError, error):
                        fit(name, ['--motif-fraction', str(repeat), str(fract)])
                    self.assertFalse((root / name).exists())

                # A panorama's height may hit the independent 32px floor even with an attainable width.
                Image.new('L', (64, 8), 126).save(style)
                wide = fit('landscape', ['--motif-fraction', '16', str(16 / expected_width)])
                self.assertEqual(wide['artwork_scale']['artwork_hw'], [32, 64])
                # The 64×8 panorama's 32px height floor stretches the vertical offset.
                wanted = (12**2 + 8**2)**.5
                angled = fit('angled', ['--motif-fraction', '12,2', str(wanted / expected_width)])
                self.assertEqual(angled['style_size'], 64)
                self.assertEqual(angled['artwork_scale']['source_motif_offset_xy_px'], [12., 2.])
                self.assertAlmostEqual(angled['artwork_scale']['motif_repeat_vgg_px'], wanted)
                self.assertEqual([s['sha256'] for s in angled['snapshots']], [s['sha256'] for s in wide['snapshots']])
                write_cache(root / 'empty', np.zeros_like(density))
                args[args.index('--cache') + 1] = str(root / 'empty')
                with self.assertRaisesRegex(ValueError, 'no visible source plume'):
                    fit('blank', ['--motif-fraction', '16', '.5'])
                self.assertFalse((root / 'blank').exists())

    def test_groups_restart_each_octave_and_snapshot_scores_cover_the_entire_bank(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_cache(root / 'cache', np.random.default_rng(12).uniform(0, 1, (1, 8, 12, 8)).astype(np.float32))
            (root / 'features.pt').write_bytes(b'unit-test features')
            style = root / 'style.bin'
            style.write_bytes(b'unit-test image')
            module = 'neural_flow_style.optimization.enst_view_fit'
            argv = ['fit-views', '--cache', str(root / 'cache'), '--model', str(root), '--style', str(style),
                    '--worker', '--device', 'cpu', '--frame', '0', '--mode', 'density', '--iterations', '3',
                    '--octaves', '2', '--cuts', '1', '2', '--learning-rate', '.05',
                    '--view', '0', '0', '--view', '30', '25', '--view', '-40', '0']
            groups = [[2, 0], [1]]
            with patch(module + '.ENSTVGG19', return_value=torch.nn.Identity()), \
                    patch(module + '.read_style', return_value=torch.tensor(.4)), \
                    patch(module + '.ENSTStyleLoss', return_value=lambda image: (image - .4).square().mean()), \
                    patch('torch.set_num_threads'), patch('torch.set_num_interop_threads'), redirect_stdout(StringIO()):
                fits = {}
                for name, flags in [('legacy', []), ('all', ['--view-group', '0', '1', '2']),
                                    ('cycle', ['--view-group', '2', '0', '--view-group', '1']),
                                    ('zero', ['--view-group', '2', '0', '--view-group', '1', '--cuts', '0', '1', '2']),
                                    ('short', ['--view-group', '2', '0', '--view-group', '1', '--coarse-iterations', '3',
                                               '--iterations', '1', '--cuts', '0']),
                                    ('coarse', ['--view-group', '2', '0', '--view-group', '1', '--coarse-iterations', '3',
                                                '--iterations', '0', '--cuts', '0']),
                                    ('single', ['--octaves', '1', '--cuts', '0'])]:
                    output = root / name
                    with patch('sys.argv', argv + flags + ['--output', str(output)]):
                        main()
                    fits[name] = (json.loads((output / 'report.json').read_text()),
                                  [json.loads(row) for row in (output / 'history.jsonl').read_text().splitlines()])
            legacy, legacy_history = fits['legacy']
            full, full_history = fits['all']
            self.assertNotIn('view_groups', legacy)
            self.assertNotIn('view_indices', legacy_history[0])
            self.assertEqual([row['losses_before_step'] for row in legacy_history],
                             [row['losses_before_step'] for row in full_history])
            self.assertEqual([shot['sha256'] for shot in legacy['snapshots']], [shot['sha256'] for shot in full['snapshots']])
            cycle, history = fits['cycle']
            zero, zero_history = fits['zero']
            self.assertEqual([shot['fine_steps'] for shot in zero['snapshots']], [0, 1, 2, 3])
            self.assertEqual([row['losses_before_step'] for row in zero_history],
                             [row['losses_before_step'] for row in history])
            self.assertEqual([shot['sha256'] for shot in zero['snapshots'][1:]],
                             [shot['sha256'] for shot in cycle['snapshots']])
            for name, final in [('coarse', 0), ('short', 1)]:
                report, rows = fits[name]
                self.assertEqual((report['coarse_iterations'], report['iterations']), (3, final))
                self.assertEqual(len(rows), 3 + final)
                self.assertEqual([r['losses_before_step'] for r in rows],
                                 [r['losses_before_step'] for r in history[:len(rows)]])
                self.assertEqual([(r['sha256'], r['losses']) for r in report['snapshots']],
                                 [(r['sha256'], r['losses']) for r in zero['snapshots'][:final+1]])
            first = zero['snapshots'][0]
            self.assertEqual(first['losses'][2], history[3]['losses_before_step'][0])
            self.assertEqual(first['losses'][0], history[3]['losses_before_step'][1])
            self.assertEqual(first['view_indices'], [0, 1, 2])
            self.assertEqual(first['cumulative_update_seconds'], zero_history[2]['cumulative_update_seconds'])
            original = np.load(root/'cache'/zero['source']['path'])['density']
            self.assertFalse(np.array_equal(original, np.load(root/'zero'/first['path'])['density']))
            neutral = fits['single'][0]['snapshots'][0]
            self.assertEqual(neutral['cumulative_update_seconds'], 0.)
            np.testing.assert_array_equal(np.load(root/'single'/neutral['path'])['density'], original)
            self.assertEqual(cycle['view_groups'], groups)
            self.assertEqual([row['view_group_index'] for row in history], [0, 1, 0, 0, 1, 0])
            self.assertEqual([row['view_indices'] for row in history], [groups[k] for k in [0, 1, 0, 0, 1, 0]])
            self.assertEqual(history[0]['losses_before_step'], [legacy_history[0]['losses_before_step'][k] for k in groups[0]])
            self.assertNotEqual(cycle['snapshots'][-1]['sha256'], full['snapshots'][-1]['sha256'])
            for shot in cycle['snapshots']:
                self.assertEqual(shot['view_indices'], [0, 1, 2])
                self.assertEqual(len(shot['losses']), 3)
            # The next step evaluates exactly the preceding fine snapshot at its selected cameras.
            for shot, next_update in zip(cycle['snapshots'][:2], history[-2:], strict=True):
                self.assertEqual(next_update['losses_before_step'], [shot['losses'][k] for k in next_update['view_indices']])


class TestENSTViewFitDeterminism(unittest.TestCase):
    def test_managed_command_sets_workspace_before_python_starts(self):
        module = 'neural_flow_style.optimization.enst_view_fit'
        with tempfile.TemporaryDirectory() as directory:
            for strict in (False, True):
                output = Path(directory) / str(strict)
                flags = ['--cache', directory, '--style', directory, '--model', directory,
                         '--frame', '0', '--output', str(output)] + (['--deterministic'] if strict else [])
                with patch('sys.argv', ['fit-views', *flags]), \
                        patch('neural_flow_style.runtime.linux.run_job', return_value={}) as owner, \
                        patch('neural_flow_style.diagnostics.examples.admit_owner'):
                    main()
                command = owner.call_args.args[0]
                self.assertEqual(command[0], '/usr/bin/env')
                python_at = command.index(sys.executable)
                env_entries = command[1:python_at]
                self.assertTrue(any(entry.startswith('PYTHONPATH=') for entry in env_entries))
                self.assertTrue(any(entry.startswith('NFS_WORKSPACE=') for entry in env_entries))
                if strict:
                    self.assertIn('CUBLAS_WORKSPACE_CONFIG=:4096:8', env_entries)
                else:
                    self.assertFalse(any(entry.startswith('CUBLAS_WORKSPACE_CONFIG=') for entry in env_entries))
                self.assertEqual(command[python_at:], [sys.executable, '-m', module, *flags, '--worker'])

    def test_worker_records_strict_mode_and_restores_prior_settings_on_success_and_error(self):
        module = 'neural_flow_style.optimization.enst_view_fit'
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled(),
                        warn_only=torch.is_deterministic_algorithms_warn_only_enabled())
        torch.use_deterministic_algorithms(True, warn_only=True)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':16:8'}):
            root = Path(directory)
            write_cache(root / 'cache', np.full((1, 8, 8, 8), .5, np.float32))
            (root / 'features.pt').write_bytes(b'feature fixture')
            (root / 'style.png').write_bytes(b'style fixture')
            flags = ['fit-views', '--cache', str(root / 'cache'), '--model', directory, '--style', str(root / 'style.png'),
                     '--worker', '--device', 'cpu', '--frame', '0', '--mode', 'density', '--octaves', '1',
                     '--iterations', '1', '--deterministic']

            def loss(*_):
                self.assertTrue(torch.are_deterministic_algorithms_enabled())
                self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
                self.assertEqual(os.environ['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')
                return lambda image: (image - .4).square().mean()

            with patch(module + '.ENSTVGG19', return_value=torch.nn.Identity()), \
                    patch(module + '.ENSTStyleLoss', side_effect=loss), \
                    patch(module + '.read_style', return_value=torch.tensor(.4)), \
                    patch('torch.set_num_threads'), patch('torch.set_num_interop_threads'), redirect_stdout(StringIO()):
                with patch('sys.argv', flags + ['--output', str(root / 'fit')]):
                    main()
                self.assertTrue(torch.are_deterministic_algorithms_enabled())
                self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
                self.assertEqual(os.environ['CUBLAS_WORKSPACE_CONFIG'], ':16:8')
                report = json.loads((root / 'fit/report.json').read_text())
                self.assertEqual(report['determinism'], {
                    'torch_deterministic_algorithms': True, 'cublas_workspace_config': ':4096:8'})
                del os.environ['CUBLAS_WORKSPACE_CONFIG']
                torch.use_deterministic_algorithms(False, warn_only=True)
                with patch('sys.argv', flags + ['--output', str(root / 'fit')]), self.assertRaises(FileExistsError):
                    main()
                self.assertFalse(torch.are_deterministic_algorithms_enabled())
                self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
                self.assertNotIn('CUBLAS_WORKSPACE_CONFIG', os.environ)

    def test_initialized_cuda_requires_workspace_before_use(self):
        args = SimpleNamespace(device='cuda', deterministic=True)
        with patch('torch.cuda.is_initialized', return_value=True), \
                patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':16:8'}):
            with self.assertRaisesRegex(ValueError, 'before CUDA initializes'):
                run(args)
            self.assertEqual(os.environ['CUBLAS_WORKSPACE_CONFIG'], ':16:8')


class TestENSTViewFitLayers(unittest.TestCase):
    def test_custom_layer_order_reaches_the_style_target_and_each_camera(self):
        observed = []

        class Features(torch.nn.Module):
            def forward(self, rgb, endpoints):
                observed.append(tuple(endpoints))
                values = {'conv4_2': rgb.square(), 'conv1_2': rgb}
                return {layer: values[layer] for layer in endpoints}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_cache(root / 'cache', np.random.default_rng(18).uniform(0, 1, (1, 8, 12, 8)).astype(np.float32))
            (root / 'features.pt').write_bytes(b'feature dependency fixture')
            style = root / 'style.png'
            Image.new('L', (32, 32), 100).save(style)
            layers = ['conv4_2', 'conv1_2']
            argv = ['fit-views', '--cache', str(root / 'cache'), '--model', str(root), '--style', str(style),
                    '--worker', '--device', 'cpu', '--frame', '0', '--mode', 'density',
                    '--octaves', '2', '--iterations', '1', '--learning-rate', '.04',
                    '--view', '0', '0', '--view', '45', '30', '--layers', *layers]
            module = 'neural_flow_style.optimization.enst_view_fit'
            for policy, sizing in [('fixed', []), ('relative', ['--style-size', '128']),
                                   ('relative', ['--target-fraction', '6.125'])]:
                output = root / (policy + '-' + '-'.join(sizing))
                flags = ['--octave-style-scale', policy, *sizing]
                observed.clear()
                with self.subTest(policy=policy), patch('sys.argv', argv + ['--output', str(output)] + flags), \
                        patch('torch.set_num_threads'), patch('torch.set_num_interop_threads'), \
                        patch(module + '.ENSTVGG19', return_value=Features()), \
                        patch(module + '.read_style', wraps=read_style) as load_style, redirect_stdout(StringIO()):
                    main()
                report = json.loads((output / 'report.json').read_text())
                self.assertTrue(report['passed'])
                self.assertEqual(report['layers'], layers)
                self.assertEqual(report['octave_style_scale'], policy)
                coarse, fine = [max(level['renderers'][0]['resolution_hw']) for level in report['octaves']]
                target = 128
                if '--target-fraction' in sizing:
                    renderer = report['octaves'][-1]['renderers'][0]
                    height, width = renderer['resolution_hw']
                    self.assertNotEqual(height, width)
                    vgg_width = width * renderer['feature_scale']
                    target = round(6.125 * vgg_width)
                    self.assertEqual(report['artwork_scale'], {'requested_fraction': 6.125,
                                     'fine_vgg_width': vgg_width, 'actual_fraction': target / vgg_width})
                self.assertEqual(report['style_size'], target)
                sizes = [target if policy == 'fixed' else max(32, round(target * coarse / fine)), target]
                self.assertLess(coarse, fine)
                self.assertEqual([level['style_size'] for level in report['octaves']], sizes)
                self.assertEqual([call.args[1] for call in load_style.call_args_list], list(dict.fromkeys(sizes)))
                # Each view is evaluated on both octaves and at the saved fine snapshot.
                self.assertEqual(observed, [tuple(layers)] * (6 + len(set(sizes))))


class TestENSTViewFitDensityUnits(unittest.TestCase):
    def test_rescaling_cache_preserves_losses_and_restores_each_saved_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'vgg'
            model.mkdir()
            (model / 'features.pt').write_bytes(b'unit-test feature fixture')
            style = root / 'style.bin'
            style.write_bytes(b'unit-test style fixture')
            source = np.random.default_rng(18).uniform(0, 1, (1, 8, 12, 8)).astype(np.float32)
            for divisor in (1, 4):
                write_cache(root / f'cache-{divisor}', source * divisor)

            # Exercise the real ray renderer, bounds, optimizer, saving and loss
            # readback. Only the pretrained feature dependency is substituted.
            module = 'neural_flow_style.optimization.enst_view_fit'
            with patch(module + '.ENSTVGG19', return_value=torch.nn.Identity()), \
                    patch(module + '.read_style', return_value=torch.tensor(.4)), \
                    patch(module + '.ENSTStyleLoss', return_value=lambda x: (x - .4).square().mean()), \
                    redirect_stdout(StringIO()):
                for mode, views, yaws in [('density', [(25., 0.), (25., 35.)], [0.]),
                                          ('displacement', None, [25.])]:
                    outputs = []
                    histories = []
                    for divisor in (1, 4):
                        output = root / f'{mode}-{divisor}'
                        args = SimpleNamespace(scene=RESOURCE_ROOT / 'configs/smoke-front-volume-v1.json',
                            views=views, yaws=yaws, cache=root / f'cache-{divisor}', frame=0, mode=mode,
                            device='cpu', octaves=2, model=model, style=style, style_size=32,
                            output=output, artifact_gib=.75, cuts=[1, 2], iterations=2, transport='linear',
                            minimum_scale=0., maximum_scale=2., learning_rate=.04, maximum_cells=2.)
                        # Historical programmatic callers may lack the normalization attribute.
                        if divisor != 1:
                            args.normalization = divisor
                        run(args)
                        report = json.loads((output / 'report.json').read_text())
                        self.assertTrue(report['complete'] and report['passed'])
                        self.assertNotIn('determinism', report)
                        self.assertEqual(report['cache']['normalization'], divisor)
                        self.assertEqual(report['layers'], list(DEFAULT_LAYERS))
                        self.assertEqual(report['density_units'], 'source_cache')
                        self.assertEqual(report['optimization_density_units'], 'normalized')
                        histories.append([json.loads(i)['losses_before_step']
                                          for i in (output / 'history.jsonl').read_text().splitlines()])
                        snapshots = []
                        for shot in report['snapshots']:
                            with np.load(output / shot['path']) as archive:
                                values = archive['density']
                            self.assertEqual(shot['density_sum_source'], (source * divisor).sum(dtype=np.float64))
                            self.assertEqual(shot['density_sum_result'], values.sum(dtype=np.float64))
                            self.assertEqual(shot['mass_fraction'], shot['density_sum_result'] / shot['density_sum_source'])
                            self.assertEqual(shot['sha256'], digest(output / shot['path']))
                            snapshots.append((shot['losses'], values, shot['mass_fraction']))
                        outputs.append(snapshots)
                    self.assertEqual(histories[0], histories[1])
                    self.assertEqual(len(outputs[0]), 2)
                    for baseline, scaled in zip(*outputs, strict=True):
                        self.assertTrue(np.any(baseline[1] != source))
                        self.assertEqual(baseline[0], scaled[0])
                        self.assertEqual(baseline[2], scaled[2])
                        np.testing.assert_array_equal(scaled[1], 4 * baseline[1])


class TestENSTViewFitTransport(unittest.TestCase):
    def test_rk2_uses_the_velocity_at_the_departure_midpoint(self):
        x = torch.arange(12, dtype=torch.float64).view(1, 1, 1, 1, -1).expand(1, 1, 3, 4, 12)
        control_x = .08 * x + .23
        control = torch.cat((control_x, torch.zeros_like(x), torch.zeros_like(x)), dim=1)
        expected = x + control_x + .04 * control_x
        torch.testing.assert_close(rk2(x, control)[..., 1:-2], expected[..., 1:-2], rtol=1e-13, atol=1e-13)

    def test_maccormack_preserves_a_constant_and_limits_the_departure(self):
        shape = (1, 1, 4, 5, 6)
        constant = torch.full(shape, .72, dtype=torch.float64)
        generator = torch.Generator().manual_seed(257)
        control = torch.randn((1, 3, *shape[2:]), generator=generator, dtype=torch.float64) * .4
        torch.testing.assert_close(maccormack_rk2(constant, control), constant, rtol=1e-13, atol=1e-13)
        edge = torch.zeros(shape, dtype=torch.float64)
        edge[..., 2:4] = 1.
        gradient_source = control.requires_grad_()
        result = maccormack_rk2(edge, gradient_source)
        self.assertGreaterEqual(result.min().item(), -1e-13)
        self.assertLessEqual(result.max().item(), 1.+1e-13)
        self.assertTrue(torch.isfinite(torch.autograd.grad(result.sum(), gradient_source)[0]).all().item())


if __name__ == '__main__':
    unittest.main()
