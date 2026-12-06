from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from neural_flow_style.data.enst import DensityFrames, augment_density, augment_patch, augmentation, sample_patch, split_frames
from neural_flow_style.features.enst import convolution_keys, gram, normalize_rgb
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.enst_network import ENSTNetwork
from neural_flow_style.optimization.enst_training import (
    GIB, restore_training_state, save_training_state, storage_admit,
    parser as training_parser, training_octaves, stylize_octave,
    training_camera, training_configuration, training_density, phase_consistency,
)
from neural_flow_style.rendering.enst import ENSTRenderer, camera_basis, contrast_cdf, frustum_grid, orbit_camera, patch_camera, projected_resolution


class ENSTRenderingTests(unittest.TestCase):
    def test_orbit_keeps_target_distance_and_frames_all_corners_at_native_aspect(self):
        camera = orbit_camera(patch_camera(), (1.,) * 3, 47., -13., aspect=2 / 3)
        origin, forward, right, up = camera_basis(camera)
        target = torch.tensor(camera['target'], dtype=torch.float64)
        self.assertAlmostEqual(float((origin - target).norm()), 2.75, places=13)
        tangent = np.tan(np.radians(camera['fov_x']) / 2)
        for x in (0., 1.):
            for y in (0., 1.):
                for z in (0., 1.):
                    relative = torch.tensor([x, y, z], dtype=torch.float64) - origin
                    depth = float(relative @ forward)
                    self.assertLess(abs(float(relative @ right)) / depth, tangent)
                    self.assertLess(abs(float(relative @ up)) / depth, tangent * 3 / 2)
        height, width = projected_resolution((128,) * 3, (1.,) * 3, camera, 2 / 3)
        self.assertEqual(height * 2, width * 3)
        unchanged = orbit_camera(patch_camera(), (1.,) * 3, 0., 0.)
        self.assertAlmostEqual(unchanged['fov_x'], patch_camera()['fov_x'], places=13)

    @staticmethod
    def camera():
        return {'projection': 'orthographic', 'origin': [3., 2.5, 10.], 'target': [3., 2.5, 0.],
                'up': [0., 1., 0.], 'half_width': 3.}

    def test_frustum_orthographic_cell_centers_axes_y_layout_and_depth_order(self):
        z, y, x = torch.meshgrid(*(torch.arange(n, dtype=torch.float64) for n in (4, 5, 6)), indexing='ij')
        field = (2 * x + 3 * y + 5 * z)[None, None]
        grid, lengths, mask = frustum_grid((4, 5, 6), (6., 5., 4.), self.camera(), (5, 6), 4, dtype=torch.float64)
        sampled = F.grid_sample(field, grid, mode='bilinear', align_corners=True, padding_mode='border')
        torch.testing.assert_close(sampled, field.flip(2), rtol=0, atol=4e-14)
        torch.testing.assert_close(lengths, torch.ones_like(lengths), rtol=0, atol=0)
        self.assertTrue(bool(mask.all()))

    def test_absorption_against_independent_ray_sum_and_max_normalization(self):
        density = torch.arange(1, 121, dtype=torch.float64).reshape(1, 1, 4, 5, 6) / 120
        renderer = ENSTRenderer((4, 5, 6), (6., 5., 4.), self.camera(), resolution_hw=(5, 6),
                                samples=4, absorption=.37, feature_scale=1, contrast=False, dtype=torch.float64)
        expected = torch.zeros((5, 6), dtype=torch.float64)
        for y in range(5):
            for x in range(6):
                ray = [float(density[0, 0, z, y, x]) for z in range(3, -1, -1)]
                expected[y, x] = sum(value * np.exp(-.37 * sum(ray[index:])) for index, value in enumerate(ray))
        expected /= expected.max()
        torch.testing.assert_close(renderer(density)[0, 0], expected, rtol=2e-14, atol=2e-14)

    def test_perspective_ray_geometry_independent_of_density_values(self):
        camera = {'projection': 'perspective', 'origin': [.5, .5, 3.], 'target': [.5, .5, 0.],
                  'up': [0., 1., 0.], 'fov_x': 60.}
        grid, _, _ = frustum_grid((5, 5, 5), (1., 1., 1.), camera, (4, 4), 4, dtype=torch.float64)
        # First slice is at axial distance 2.125; first pixel is (-.75,+.75).
        distance, tangent = 2.125, np.tan(np.pi / 6)
        expected_world = np.array([.5 - .75 * tangent * distance, .5 + .75 * tangent * distance, 3 - distance])
        cache_cell = expected_world * 5 - .5
        cache_cell[1] = 4 - cache_cell[1]
        expected = torch.from_numpy(cache_cell / 2 - 1)
        torch.testing.assert_close(grid[0, 0, 0, 0], expected, rtol=0, atol=3e-15)

    def test_closest_plane_resolution_changes_with_camera_distance(self):
        camera = {'projection': 'perspective', 'origin': [.5, .75, 3.25], 'target': [.5, .75, .5],
                  'up': [0., 1., 0.], 'fov_x': float(np.degrees(2 * np.arctan(.56 / 2.25)))}
        self.assertEqual(projected_resolution((200, 300, 200), (1., 1.5, 1.), camera, 2 / 3), (336, 224))
        closer = dict(camera, origin=[.5, .75, 2.125])
        self.assertEqual(projected_resolution((200, 300, 200), (1., 1.5, 1.), closer, 2 / 3), (168, 112))

    def test_soft_histogram_known_cdf_excludes_black_and_keeps_batches_separate(self):
        image = torch.tensor([[[[0., .25, .75, 1.]]]], dtype=torch.float64)
        expected = torch.tensor([[[[0., 1 / 12, .5625, 1.]]]], dtype=torch.float64)
        torch.testing.assert_close(contrast_cdf(image, 3), expected, rtol=0, atol=2e-16)
        both = torch.cat((image, torch.zeros_like(image)))
        torch.testing.assert_close(contrast_cdf(both, 3), torch.cat((expected, torch.zeros_like(expected))), atol=2e-16, rtol=0)

    def test_soft_cdf_derivative_by_independent_finite_differences(self):
        image = torch.tensor([[[[0., .173, .417, .743, .927]]]], dtype=torch.float64, requires_grad=True)
        # Background membership is held fixed; probe only foreground pixels.
        foreground = image[..., 1:].detach().requires_grad_()
        function = lambda values: contrast_cdf(torch.cat((torch.zeros_like(values[..., :1]), values), -1), 17)
        self.assertTrue(torch.autograd.gradcheck(function, (foreground,), eps=1e-6, atol=1e-7, rtol=2e-6))

    def test_perspective_contrast_density_gradient_by_finite_differences(self):
        torch.manual_seed(5)
        density = (.2 + .6 * torch.rand((1, 1, 4, 5, 6), dtype=torch.float64)).requires_grad_()
        camera = {'projection': 'perspective', 'origin': [3., 2.5, 10.], 'target': [3., 2.5, 0.],
                  'up': [0., 1., 0.], 'fov_x': 50.}
        renderer = ENSTRenderer((4, 5, 6), (6., 5., 4.), camera, resolution_hw=(5, 7),
                                feature_scale=2, bins=13, dtype=torch.float64)
        self.assertTrue(torch.autograd.gradcheck(renderer, (density,), eps=1e-6, atol=2e-6, rtol=2e-5, fast_mode=True))

    def test_vacuum_renderer_keeps_values_and_gradients_finite(self):
        density = torch.zeros((1, 1, 4, 5, 6), dtype=torch.float64, requires_grad=True)
        renderer = ENSTRenderer((4, 5, 6), (6., 5., 4.), self.camera(), resolution_hw=(5, 6), dtype=torch.float64)
        image = renderer(density)
        self.assertEqual(float(image.detach().sum()), 0)
        self.assertTrue(bool(torch.isfinite(torch.autograd.grad(image.sum(), density)[0]).all()))


class ENSTFeatureTests(unittest.TestCase):
    def test_pytorch_rgb_standardization_and_derivative(self):
        mean = torch.tensor([.485, .456, .406], dtype=torch.float64)[None, :, None, None]
        rgb = mean.clone().requires_grad_()
        torch.testing.assert_close(normalize_rgb(rgb), torch.zeros_like(rgb), rtol=0, atol=0)
        derivative = torch.autograd.grad(normalize_rgb(rgb).sum(), rgb)[0]
        torch.testing.assert_close(derivative, 1 / torch.tensor([.229, .224, .225], dtype=torch.float64)[None, :, None, None])

    def test_gram_second_moment_and_spatial_permutation_invariance(self):
        features = torch.tensor([[[[1., 2., 3.]], [[4., 5., 6.]]]], dtype=torch.float64, requires_grad=True)
        expected = torch.tensor([[[14., 32.], [32., 77.]]], dtype=torch.float64) / 3
        torch.testing.assert_close(gram(features), expected, atol=0, rtol=0)
        torch.testing.assert_close(gram(features.flip(-1)), expected, atol=0, rtol=0)
        expected_gradient = torch.tensor([[[[10., 14., 18.]], [[10., 14., 18.]]]], dtype=torch.float64) / 3
        torch.testing.assert_close(torch.autograd.grad(gram(features).sum(), features)[0], expected_gradient)

    def test_official_feature_indices_have_sixteen_convolutions_and_five_pool_gaps(self):
        keys = list(convolution_keys())
        self.assertEqual([int(key.split('.')[1]) for _, key, _ in keys],
                         [0, 2, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 28, 30, 32, 34])
        self.assertEqual(keys[0], ('conv1_1', 'features.0', (64, 3, 3, 3)))
        self.assertEqual(keys[-1], ('conv5_4', 'features.34', (512, 512, 3, 3)))


class ENSTStreamingTests(unittest.TestCase):
    @staticmethod
    def cache(directory):
        saved = []
        for frame in range(4):
            path = directory / f'{frame:03d}.npz'
            array = np.full((1, 12, 12, 12), .1 * (frame + 1), dtype=np.float32)
            np.savez_compressed(path, density=array)
            saved.append({'frame': frame, 'path': path.name, 'sha256': digest(path)})
        (directory / 'manifest.json').write_text(json.dumps({'schema_version': 1, 'complete': True, 'grid_xyz': [12] * 3,
                                                           'frame_start': 0, 'frame_count': 4, 'saved': saved}))
        return DensityFrames(directory)

    def test_streaming_holds_one_frame_and_creates_no_patch_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            cache = self.cache(directory)
            before = set(directory.iterdir())
            first = cache.load(2)
            self.assertIs(cache.load(2), first)
            self.assertEqual(cache.loads, 1)
            rng = np.random.RandomState(41)
            for _ in range(8):
                sample, selected = sample_patch(cache, (0, 1, 2), 8, rng)
                self.assertEqual(tuple(sample.shape), (1, 1, 8, 8, 8))
                self.assertAlmostEqual(float(sample.mean()), .1 * (selected['frame'] + 1), places=6)
            self.assertEqual(set(directory.iterdir()), before)
            cache.verify()

    def test_changed_cached_frame_is_rejected_even_if_already_in_memory(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = self.cache(Path(temporary))
            cache.load(2)
            np.savez_compressed(cache.paths[2], density=np.zeros((1, 12, 12, 12), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, 'changed'):
                cache.load(2)
            with self.assertRaisesRegex(ValueError, 'changed'):
                cache.verify()

    def test_heldout_frames_are_disjoint_complete_and_never_sampled_for_training(self):
        train, heldout = split_frames(tuple(range(120)))
        self.assertEqual((len(train), len(heldout)), (100, 20))
        self.assertEqual(set(train) & set(heldout), set())
        self.assertEqual(set(train) | set(heldout), set(range(120)))

    def test_augmentation_world_rotation_and_mirror_have_independent_affine_solution(self):
        axis = torch.arange(9, dtype=torch.float64) / 4.5 - 8 / 9
        z, y, x = torch.meshgrid(axis, axis, axis, indexing='ij')
        density = (2 * x + 3 * y + 5 * z)[None, None]
        identity = {'x_degrees': 0., 'y_degrees': 0., 'mirror_xyz': [False] * 3}
        for configuration, expected in ((identity, density),
                (dict(identity, mirror_xyz=[True, False, False]), (-2 * x + 3 * y + 5 * z)[None, None]),
                (dict(identity, y_degrees=90.), (-2 * z + 3 * y + 5 * x)[None, None]),
                (dict(identity, x_degrees=90.), (2 * x - 3 * z + 5 * y)[None, None])):
            torch.testing.assert_close(augment_patch(density, configuration), expected, atol=2e-14, rtol=0)

    def test_seeded_augmentation_has_paper_rotation_limits(self):
        first, second = np.random.RandomState(25), np.random.RandomState(25)
        for _ in range(40):
            configuration = augmentation(first, y_degrees=20)
            self.assertEqual(configuration, augmentation(second, y_degrees=20))
            self.assertLessEqual(abs(configuration['x_degrees']), 180)
            self.assertLessEqual(abs(configuration['y_degrees']), 20)

    def test_density_augmentation_enforces_convex_range_without_admitting_invalid_input(self):
        density = torch.ones((1, 1, 32, 32, 32))
        configuration = {'x_degrees': 103.12105664717878, 'y_degrees': -14.837948997837496,
                         'mirror_xyz': [True, False, True]}
        result = augment_density(density, configuration)
        self.assertTrue(bool((result >= 0).all()) and bool((result <= 1).all()))
        self.assertEqual(float(result[0, 0, 16, 16, 16]), 1)
        with self.assertRaisesRegex(ValueError, 'before augmentation'):
            augment_density(density * 1.01, configuration)


class ENSTOctaveTrainingTests(unittest.TestCase):
    @staticmethod
    def arguments(*extra):
        return training_parser().parse_args(['--cache', 'cache', '--model', 'model', '--style', 'style',
                                             '--output', 'output', '--certificate', 'certificate', *extra])

    def test_legacy_octaves_and_relative_physical_units(self):
        legacy = training_octaves(self.arguments('--style-size', '224'))
        self.assertEqual([s['style_size'] for s in legacy], [224, 224])
        self.assertEqual([s['absorption'] for s in legacy], [.1, .1])
        self.assertEqual([s['displacement_scale'] for s in legacy], [1., 1.])
        stages = training_octaves(self.arguments('--style-size', '224', '--octave-style-scale', 'relative',
                                  '--octave-opacity', 'world', '--octave-displacement-scale', 'relative'))
        for stage in stages:
            self.assertEqual(stage['style_size'] / stage['size'], 224 / 128)
            self.assertAlmostEqual(stage['absorption'] * stage['size'], 12.8)
            self.assertEqual(stage['displacement_scale'] / stage['size'], 1 / 128)
        self.assertEqual(stages[-1], legacy[-1])

    def test_coarse_control_uses_declared_offsets_and_correct_parameter_gradient(self):
        network = ENSTNetwork(mode='displacement', widths=(2, 3), maximum_cells=4.)
        with torch.no_grad():
            network.head.bias[0] = .25  # One X cell before octave conversion.
        source = (.1 + .01 * torch.arange(8)).view(1, 1, 1, 1, 8).expand(1, 1, 8, 8, 8).clone()
        result = stylize_octave(network, source, .5)
        torch.testing.assert_close(result[..., :-1], source[..., :-1] + .005, atol=3e-8, rtol=0)
        derivative, = torch.autograd.grad(result[..., :-1].mean(), network.head.bias)
        self.assertAlmostEqual(float(derivative[0]), .02, places=6)
        torch.testing.assert_close(stylize_octave(network, source), network.stylize(source), rtol=0, atol=0)

    def test_patch_rotation_matches_affine_solution_and_keeps_the_training_camera_fixed(self):
        axis = torch.arange(9, dtype=torch.float64) / 4.5 - 8 / 9
        z, y, x = torch.meshgrid(axis, axis, axis, indexing='ij')
        density = (.5 + .1 * x + .15 * y + .2 * z)[None, None]
        transform = {'x_degrees': 0., 'y_degrees': 90., 'mirror_xyz': [False] * 3}
        expected = (.5 - .1 * z + .15 * y + .2 * x)[None, None]
        torch.testing.assert_close(training_density(density, transform, 'patch'), expected, rtol=0, atol=2e-15)
        for placement in ('sampled', 'fixed'):
            torch.testing.assert_close(training_density(density, transform, placement), density, rtol=0, atol=2e-15)
        self.assertEqual(training_camera(transform, 'patch'), patch_camera())
        self.assertEqual(training_camera(transform, 'fixed'), patch_camera())
        self.assertNotEqual(training_camera(transform, 'sampled')['origin'], patch_camera()['origin'])

    def test_training_identity_records_architecture_and_augmentation_choices(self):
        defaults = training_configuration(self.arguments())
        self.assertEqual(defaults['network_widths'], [16, 32])
        self.assertEqual(defaults['displacement_head'], 'hard')
        self.assertEqual(defaults['view_training'], 'sampled')
        selected = training_configuration(self.arguments('--widths', '32', '64', '--displacement-head', 'smooth',
                                             '--view-training', 'patch', '--phase-consistency', '.1'))
        self.assertEqual(selected['network_widths'], [32, 64])
        self.assertEqual(selected['displacement_head'], 'smooth')
        self.assertEqual(selected['view_training'], 'patch')
        self.assertEqual(selected['phase_consistency_weight'], .1)
        for extra in (('--widths', '0', '64'), ('--phase-consistency', '.1', '--patch', '64'),
                      ('--phase-consistency', '.1', '--mode', 'density')):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                training_configuration(self.arguments(*extra))

    def test_phase_consistency_cycle_and_gradient_match_an_independent_anchored_field(self):
        class AnchoredField(torch.nn.Module):
            maximum_cells = 4.

            def __init__(self):
                super().__init__()
                self.amplitude = torch.nn.Parameter(torch.tensor(.2, dtype=torch.float64))

            def forward(self, source):
                z, y, x = torch.meshgrid(*(torch.arange(n, dtype=source.dtype) for n in source.shape[2:]), indexing='ij')
                return source.expand(-1, 3, -1, -1, -1) + self.amplitude * (2 * x + 3 * y + 5 * z)[None, None]

        network = AnchoredField()
        density = torch.rand((1, 1, 12, 13, 14), dtype=torch.float64)
        random_state = torch.get_rng_state()
        for step in range(9):
            coefficient = (5., 3., 2.)[step % 3]
            shift = 1 + step // 3
            factor = (coefficient * shift / 4.) ** 2
            penalty = phase_consistency(network, density, step, margin=3)
            self.assertAlmostEqual(float(penalty.detach()), .2 ** 2 * factor, places=14)
            gradient, = torch.autograd.grad(penalty, network.amplitude)
            self.assertAlmostEqual(float(gradient), 2 * .2 * factor, places=13)
        torch.testing.assert_close(torch.get_rng_state(), random_state, rtol=0, atol=0)


class ENSTRecoveryTests(unittest.TestCase):
    def test_resume_preserves_adam_onecycle_numpy_and_torch_rng_exactly_on_cpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory, identity = Path(temporary), {'source': 'test-fixture', 'device': 'cpu'}
            torch.manual_seed(117)
            network = ENSTNetwork(widths=(2, 3))
            optimizer = torch.optim.Adam(network.parameters(), lr=5e-6)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-4, total_steps=8, div_factor=20)
            rng = np.random.RandomState(88)

            def update(net, opt, sched, random):
                source = torch.rand((1, 1, 8, 8, 8)) * random.uniform(.4, .9)
                opt.zero_grad(set_to_none=True)
                loss = (net.stylize(source) - source * .4).square().mean()
                loss.backward()
                opt.step()
                sched.step()
                return float(loss.detach())

            for _ in range(3):
                update(network, optimizer, scheduler, rng)
            save_training_state(directory, network, optimizer, scheduler, rng, 3, [], identity)
            expected_losses = [update(network, optimizer, scheduler, rng) for _ in range(5)]
            expected_rng = (rng.rand(), torch.rand(1))
            recovered = ENSTNetwork(widths=(2, 3))
            recovered_optimizer = torch.optim.Adam(recovered.parameters(), lr=5e-6)
            recovered_scheduler = torch.optim.lr_scheduler.OneCycleLR(recovered_optimizer, max_lr=1e-4, total_steps=8, div_factor=20)
            recovered_rng = np.random.RandomState(0)
            start, _ = restore_training_state(directory / 'checkpoint.json', recovered, recovered_optimizer,
                                              recovered_scheduler, recovered_rng, identity)
            self.assertEqual(start, 3)
            actual_losses = [update(recovered, recovered_optimizer, recovered_scheduler, recovered_rng) for _ in range(5)]
            self.assertEqual(actual_losses, expected_losses)
            for key, value in recovered.state_dict().items():
                torch.testing.assert_close(value, network.state_dict()[key], rtol=0, atol=0)
            self.assertEqual(recovered_scheduler.state_dict(), scheduler.state_dict())
            self.assertEqual(recovered_rng.rand(), expected_rng[0])
            torch.testing.assert_close(torch.rand(1), expected_rng[1], rtol=0, atol=0)

    def test_retention_keeps_current_and_previous_payloads_and_hash_ledger(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            network = ENSTNetwork(widths=(2, 3))
            optimizer = torch.optim.Adam(network.parameters())
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-4, total_steps=8)
            rng, identity = np.random.RandomState(1), {'source': 'test'}
            for step in range(4):
                save_training_state(directory, network, optimizer, scheduler, rng, step, [], identity)
            self.assertEqual(len(list(directory.glob('checkpoint-*.pt'))), 2)
            manifest = json.loads((directory / 'checkpoint.json').read_text())
            for name in (manifest['current'], manifest['previous']):
                receipt = json.loads((directory / name).read_text())
                self.assertEqual(digest((directory / name).with_suffix('.pt')), receipt['sha256'])
            self.assertEqual(len((directory / 'retention.jsonl').read_text().splitlines()), 2)
            with self.assertRaisesRegex(ValueError, 'identity'):
                restore_training_state(directory / 'checkpoint.json', network, optimizer, scheduler, rng, {'source': 'changed'})

    def test_disk_reserve_and_artifact_cap_are_enforced_before_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'existing').write_bytes(b'12345678')
            with patch('neural_flow_style.optimization.enst_training.shutil.disk_usage', return_value=type('Disk', (), {'free': 2 * GIB + 10})):
                with self.assertRaisesRegex(RuntimeError, 'storage admission'):
                    storage_admit(directory, additional=11)
            with self.assertRaisesRegex(RuntimeError, 'storage admission'):
                storage_admit(directory, additional=3, cap=10)
            self.assertEqual(list(directory.iterdir()), [directory / 'existing'])
