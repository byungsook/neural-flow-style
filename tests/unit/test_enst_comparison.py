import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from neural_flow_style.diagnostics.enst import admit_comparison, density_residual, verify_input_bindings
from neural_flow_style.optimization.enst_density_comparison import admit_pair, density_field, octave_shapes, optimize, particle_geometry


class ENSTComparisonTests(unittest.TestCase):
    def test_linked_mac_transport_uses_duration_axis_orientation_and_sweep_direction(self):
        from neural_flow_style.optimization.enst_density_sequence import interval_maps

        shape = (8, 12, 8)
        mac = np.zeros((2, *shape, 3), dtype=np.float32)
        mac[0, ..., 0] = 5
        mac[1, ..., 1] = 10 / 3
        a = torch.zeros(1, 1, *shape)
        a[0, 0, 3, 6, 2] = 1
        for size, expected in [(shape, [(5, 3), (7, 1)]),
                               ((4, 6, 4), [(2, 2), (4, 0)])]:
            # The coarse shape uses a doubled macro displacement, one coarse cell.
            speed = mac if size == shape else 2 * mac
            source = a if size == shape else torch.zeros(1, 1, *size)
            if size != shape:
                source[0, 0, 1, 3, 1] = 1
            for mapping, (y, x) in zip(interval_maps(speed, [.2, .3], size, 'cpu'), expected):
                field = F.grid_sample(source, mapping, padding_mode='border', align_corners=False)
                z = 3 if size == shape else 1
                self.assertAlmostEqual(float(field[0, 0, z, y, x]), 1., places=5)


    def test_serialized_input_bindings_read_back_real_files(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'reference.txt'
            path.write_bytes(b'original style target')
            bindings = json.loads(json.dumps({str(path): hashlib.sha256(path.read_bytes()).hexdigest()}))
            verify_input_bindings(bindings)

    def test_changed_admitted_input_is_refused(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'reference.txt'
            path.write_bytes(b'original style target')
            bindings = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()}
            path.write_bytes(b'replaced target')
            with self.assertRaisesRegex(ValueError, 'admitted input changed'):
                verify_input_bindings(bindings)

    def test_density_comparison_refuses_other_sources_missing_frames_and_restarted_particles(self):
        origin = dict(report_sha256='source-report', owner_sha256='source-owner')
        metadata = dict(simulation_provenance_verified=True, density_units='normalized-kernel-attribute',
                        resolution=[8, 12, 8], frames=[dict(frame=2), dict(frame=3)],
                        simulation=dict(eulerian=origin, resimulated_frame_range=[0, 4]))
        admit_pair(origin, metadata, (2, 3), (8, 12, 8))
        for changed in ('origin', 'grid', 'frame', 'restart'):
            value = copy.deepcopy(metadata)
            if changed == 'origin':value['simulation']['eulerian']['report_sha256'] = 'other'
            elif changed == 'grid':value['resolution'] = [16, 24, 16]
            elif changed == 'frame':value['frames'] = [dict(frame=2)]
            else:value['simulation']['resimulated_frame_range'] = [2, 4]
            with self.assertRaises(ValueError):admit_pair(origin, value, (2, 3), (8, 12, 8))

    def test_actual_grid_optimization_preserves_vacuum_and_the_control_bounds(self):
        source = torch.full((1, 1, 4, 4, 4), .4, dtype=torch.float64)
        source[..., :2] = 0

        def loss(value):
            field = density_field('grid', source, None, value, None, (4, 4, 4), 0.)
            return (field - 3 * source).square().mean()

        initial = torch.ones_like(source)
        control, _ = optimize(loss, initial, 16, .2, project=lambda value: value.clamp_(0, 2))
        result = density_field('grid', source, None, control, None, (4, 4, 4), 0.)
        self.assertTrue(torch.equal(result[source == 0], torch.zeros_like(result[source == 0])))
        self.assertGreaterEqual(float(control.min()), 0.)
        self.assertLessEqual(float(control.max()), 2.)
        self.assertLess(float(loss(control)), float(loss(initial)))

    def test_actual_particle_optimization_keeps_positions_and_changes_only_attributes(self):
        positions = torch.tensor([[.31, .42, .47], [.63, .57, .54]], dtype=torch.float64)
        frame = dict(positions=positions.clone(), density=torch.tensor([[.4, .1], [.6, .08]], dtype=torch.float64))
        metadata = dict(domain=[8., 8., 8.], resolution=[8, 8, 8], radius=.5, neighbors=1,
                        rest_density=1000., simulation=dict(kernel_scale=2.))
        initial = torch.zeros_like(frame['density'])

        def field(value):return density_field('particle', None, frame, value, metadata, (8, 8, 8), 0.)

        target = field(torch.full_like(initial, .2))
        def loss(value):return (field(value) - target).square().mean()
        control, _ = optimize(loss, initial, 20, .05)
        self.assertTrue(torch.equal(frame['positions'], positions))
        self.assertTrue(bool(torch.isfinite(control).all()))
        self.assertFalse(torch.equal(control, initial))
        self.assertLess(float(loss(control)), float(loss(initial)))

    def test_particle_gain_preserves_neutral_signed_kernels_and_bounds(self):
        positions = torch.tensor([[.31, .42, .47], [.63, .57, .54]], dtype=torch.float64)
        attributes = torch.tensor([[.4, -.1], [.6, .08]], dtype=torch.float64)
        frame = dict(positions=positions, density=attributes)
        metadata = dict(domain=[8., 8., 8.], resolution=[8, 8, 8], radius=.5, neighbors=1,
                        rest_density=1000., simulation=dict(kernel_scale=2.))
        initial = torch.ones_like(attributes[:, :1]).requires_grad_()
        baseline = density_field('particle', None, frame, torch.zeros_like(attributes), metadata, (8, 8, 8), 3.)

        def field(gain):
            return density_field('particle', None, frame, gain, metadata, (8, 8, 8), 3., 'bounded-gain')

        neutral = field(initial)
        torch.testing.assert_close(neutral, baseline, atol=0, rtol=0)
        torch.testing.assert_close(field(torch.full_like(initial, -1)), torch.zeros_like(neutral))
        torch.testing.assert_close(field(torch.full_like(initial, 5)), 2 * baseline)
        derivative, = torch.autograd.grad(neutral.square().sum(), initial)
        self.assertTrue(bool((derivative.abs() > 0).all()))

    def test_common_octaves_preserve_isotropic_particle_domain_and_kernel_radius(self):
        shapes = octave_shapes((200, 300, 200), 2)
        self.assertEqual(shapes, [(100, 150, 100), (200, 300, 200)])
        metadata = dict(resolution=[200, 300, 200], domain=[200., 300., 200.], radius=.5, neighbors=1)
        coarse = particle_geometry(metadata, shapes[0])
        self.assertEqual(coarse['resolution'], [100, 150, 100])
        self.assertEqual(coarse['domain'], metadata['domain'])
        self.assertEqual(coarse['radius'], .5)
        self.assertEqual(metadata['resolution'], [200, 300, 200])
        self.assertEqual(octave_shapes((64, 96, 64), 3), [(16, 24, 16), (32, 48, 32), (64, 96, 64)])
        self.assertEqual(octave_shapes((175, 250, 175), 3), [(42, 60, 42), (84, 120, 84), (175, 250, 175)])
        self.assertEqual(octave_shapes((8, 12, 8), 3), [(2, 3, 2), (4, 6, 4), (8, 12, 8)])
        with self.assertRaisesRegex(ValueError, 'Three distinct isotropic'):
            octave_shapes((4, 4, 4), 3)

    @staticmethod
    def identities():
        cache = {'manifest_sha256': 'density-cache', 'normalization': 1.}
        evaluation = {'style_sha256': 'fire', 'model_sha256': 'feature-manifest',
                      'weights_sha256': 'official-weights', 'scene_sha256': 'perspective',
                      'layers': ['conv1_1'], 'style_size': 256, 'style_grayscale': False}
        settings = {name: evaluation[name] for name in ('layers', 'style_size', 'style_grayscale')}
        direct = {name: evaluation[name] for name in ('style_sha256', 'model_sha256', 'weights_sha256', 'scene_sha256')}
        direct.update(cache=cache, configuration=settings)
        network = {'complete': True, 'passed': True, 'cache': cache,
                   'model': {'training_complete': True, 'identity': {
                       'base': {'style_sha256': 'fire', 'model_manifest_sha256': 'feature-manifest',
                                'model_weights_sha256': 'official-weights'}, 'configuration': settings}}}
        return direct, network, cache, evaluation

    def test_common_complete_results_are_admitted(self):
        admit_comparison(*self.identities())

    def test_different_predictor_divisor_requires_native_units_and_identical_raw_source(self):
        direct, network, cache, evaluator = self.identities()
        cache.update(frames=[{'frame': 0, 'sha256': 'field'}], origin={'simulation': 'puff'})
        network['cache'] = dict(cache, normalization=2.)
        for ambiguous in (None, 'normalized'):
            with self.subTest(units=ambiguous):
                if ambiguous is not None:
                    network['density_units'] = ambiguous
                with self.assertRaisesRegex(ValueError, 'same evaluated source'):
                    admit_comparison(direct, network, cache, evaluator)
        network['density_units'] = 'source_cache'
        admit_comparison(direct, network, cache, evaluator)
        for edits in ({'origin': {'simulation': 'jet'}}, {'frames': [{'frame': 0, 'sha256': 'other'}]},
                      {'manifest_sha256': 'other'}, {'normalization': 0}):
            with self.subTest(edits=edits), self.assertRaisesRegex(ValueError, 'same evaluated source'):
                admit_comparison(direct, dict(network, cache=dict(network['cache'], **edits)), cache, evaluator)
        with self.assertRaisesRegex(ValueError, 'same evaluated source'):
            admit_comparison(dict(direct, cache=dict(cache, normalization=2.)), network, cache, evaluator)

    def test_related_names_do_not_admit_different_source_style_or_feature_weights(self):
        for changed in ('cache', 'style', 'weights'):
            direct, network, cache, evaluation = self.identities()
            if changed == 'cache':
                network['cache'] = dict(cache, manifest_sha256='other-density')
            else:
                key = 'style_sha256' if changed == 'style' else 'model_weights_sha256'
                network['model']['identity']['base'][key] = 'other-input'
            with self.assertRaises(ValueError):admit_comparison(direct, network, cache, evaluation)

    def test_partial_training_and_mismatched_rendering_or_target_processing_are_refused(self):
        for changed in ('partial', 'scene', 'layers', 'color', 'size'):
            direct, network, cache, evaluation = self.identities()
            network = copy.deepcopy(network)
            if changed == 'partial':network['model']['training_complete'] = False
            elif changed == 'scene':direct['scene_sha256'] = 'different-camera'
            else:
                key = {'layers': 'layers', 'color': 'style_grayscale', 'size': 'style_size'}[changed]
                network['model']['identity']['configuration'][key] = {'layers': ['conv2_1'],
                                                                     'color': True, 'size': 128}[changed]
            with self.assertRaises(ValueError):admit_comparison(direct, network, cache, evaluation)

    def test_actual_next_density_matches_positive_x_forward_motion(self):
        # Independent integer shift, including exterior vacuum. A wrong pullback
        # sign moves the old blob left and cannot pass this oracle.
        previous = torch.zeros((1, 1, 4, 5, 8), dtype=torch.float64)
        previous[0, 0, 1:3, 1:4, 2:4] = .7
        actual = torch.zeros_like(previous)
        actual[..., 1:] = previous[..., :-1]
        motion = torch.zeros((1, 3, 4, 5, 8), dtype=torch.float64)
        motion[:, 0] = 1.
        residual = density_residual(actual, previous, motion)
        self.assertLess(residual['all_space_mse'], 1e-28)
        self.assertLess(residual['occupied_union_mse'], 1e-28)
        self.assertEqual(residual['occupied_cells'], 12)

    def test_vacuum_and_known_amplitude_error_have_finite_independent_statistics(self):
        previous = torch.zeros((1, 1, 4, 5, 8), dtype=torch.float64)
        motion = torch.zeros((1, 3, 4, 5, 8), dtype=torch.float64)
        self.assertEqual(density_residual(previous, previous, motion)['occupied_union_mse'], 0.)
        actual = previous.clone()
        actual[..., 2] = .5
        residual = density_residual(actual, previous, motion)
        self.assertAlmostEqual(residual['all_space_mse'], .25 / 8)
        self.assertAlmostEqual(residual['all_space_mae'], .5 / 8)
        self.assertAlmostEqual(residual['occupied_union_mse'], .25)
        self.assertEqual(residual['occupied_cells'], 20)
