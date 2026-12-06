import unittest

import torch

from neural_flow_style.features.foam import projected_coverage, radiance_coverage, surface_crop, whitecap_target
from neural_flow_style.particles.foam import coverage_grid, fixed_surface, occupancy, proxy_radiance


class FoamTests(unittest.TestCase):
    def test_known_camera_proxy_preserves_other_pixels_and_has_weighted_derivative(self):
        coverage = torch.tensor([[.2], [.7]], dtype=torch.float64, requires_grad=True)
        water = torch.full((2, 2, 3), .1, dtype=torch.float64)
        foam = torch.full((2, 2, 3), .9, dtype=torch.float64)
        prepared = {'water': water, 'foam': foam, 'pixels': torch.tensor([1, 3]),
            'neighbors': torch.tensor([[0, 1], [1, 0]]),
            'weights': torch.tensor([[.75, .25], [.5, .5]], dtype=torch.float64)}
        image, alpha = proxy_radiance(coverage, prepared)
        torch.testing.assert_close(image.reshape(-1, 3)[[0, 2]], water.reshape(-1, 3)[[0, 2]])
        torch.testing.assert_close(alpha, torch.tensor([.325, .45], dtype=torch.float64))
        gradient, = torch.autograd.grad(image.sum(), coverage)
        torch.testing.assert_close(gradient, torch.tensor([[3.], [1.8]], dtype=torch.float64))
        torch.testing.assert_close(water, torch.full_like(water, .1))

    def test_smoothed_coverage_preserves_constants_and_matches_finite_difference(self):
        axis = torch.arange(4, dtype=torch.float64) / 16 + .35
        positions = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
        metadata = {'domain': [1.] * 3, 'resolution': [16] * 3, 'radius': 1 / 32,
                    'neighbors': 3, 'rest_density': 1000.}
        density = occupancy(positions, metadata)
        coverage = torch.full((len(positions), 1), .4, dtype=torch.float64, requires_grad=True)
        value = coverage_grid(positions, coverage, metadata, density)
        inside = density > .350123
        torch.testing.assert_close(value[inside], torch.full_like(value[inside], .4))
        actual, = torch.autograd.grad(value[inside].square().mean(), coverage)
        direction = torch.linspace(-1, 1, len(coverage), dtype=torch.float64)[:, None] + .5
        epsilon = 1e-5
        pair = [coverage_grid(positions, coverage.detach() + sign * epsilon * direction,
            metadata, density)[inside].square().mean() for sign in (-1, 1)]
        torch.testing.assert_close((actual * direction).sum(), (pair[1] - pair[0]) / (2 * epsilon))

    def test_fixed_liquid_rejects_geometry_controls(self):
        positions = torch.full((8, 3), .5, requires_grad=True)
        with self.assertRaisesRegex(ValueError, 'positions fixed'):
            fixed_surface(positions, {})

    def test_whitecaps_exclude_warm_sky_and_dark_water(self):
        rgb = torch.tensor([[[[.95, .08, .9]], [[.85, .2, .93]], [[.65, .3, .95]]]])
        mask = whitecap_target(rgb)
        torch.testing.assert_close(mask[0, :, 0, :2], torch.zeros(3, 2))
        torch.testing.assert_close(mask[0, :, 0, 2], torch.ones(3))
        torch.testing.assert_close(rgb[0, :, 0, 0], torch.tensor([.95, .85, .65]))

    def test_physical_contrast_has_the_actual_radiance_derivative(self):
        water = torch.full((3, 3, 3), .1, dtype=torch.float64)
        foam = torch.full((3, 3, 3), .9, dtype=torch.float64)
        prepared = {'water': water, 'foam': foam, 'pixels': torch.tensor([4]),
                    'neighbors': torch.tensor([[0]]), 'weights': torch.ones(1, 1)}
        radiance = torch.full_like(water, .3, requires_grad=True)
        image = radiance_coverage(radiance, prepared)
        torch.testing.assert_close(image[0, :, 1, 1], torch.full((3,), .25, dtype=torch.float64))
        gradient, = torch.autograd.grad(image.sum(), radiance)
        expected = torch.zeros_like(radiance)
        expected[1, 1] = 1.25
        torch.testing.assert_close(gradient, expected)
        torch.testing.assert_close(prepared['water'], torch.full_like(water, .1))

    def test_surface_features_keep_a_differentiable_fixed_camera_projection(self):
        coverage = torch.tensor([[.2], [.8]], requires_grad=True)
        prepared = {'water': torch.zeros(12, 12, 3), 'pixels': torch.tensor([65, 66]),
            'neighbors': torch.tensor([[0], [1]]), 'weights': torch.ones(2, 1)}
        image, alpha = projected_coverage(coverage, prepared)
        crop = surface_crop(image, prepared, 20)
        self.assertEqual(tuple(crop.shape), (1, 3, 20, 20))
        torch.testing.assert_close(alpha, coverage[:, 0])
        gradient, = torch.autograd.grad(crop.sum(), coverage)
        self.assertTrue(bool((gradient > 0).all()))

    def test_frozen_calibration_admission_binds_only_physical_sources(self):
        from neural_flow_style.validation.foam import admit_prepared, source_identity
        sources = source_identity()
        report = {'complete': True, 'passed': True, 'sources': sources | {'optimization/foam.py': 'old-objective'}}
        admitted = admit_prepared(report)
        self.assertEqual(admitted['rendering/foam.py'], sources['rendering/foam.py'])
        with self.assertRaisesRegex(ValueError, 'physical/reconstruction'):
            admit_prepared(report | {'sources': report['sources'] | {'rendering/foam.py': 'changed-renderer'}})

    def test_sparse_surface_sampling_matches_the_actual_smoothed_grid_and_derivative(self):
        import numpy as np
        from neural_flow_style.particles.foam_sampling import initial_groups, surface_weights
        axis = torch.arange(4, dtype=torch.float64) / 16 + .35
        positions = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
        metadata = {'domain': [1.] * 3, 'resolution': [16] * 3, 'radius': 1 / 32,
                    'neighbors': 3, 'rest_density': 1000.}
        density = occupancy(positions, metadata)
        hit = np.array([[.39, .46, .43], [.46, .39, .41], [.48, .49, .47]])
        mapping, diagnostic = surface_weights(positions.numpy(), hit, metadata, density.numpy())
        self.assertLess(diagnostic['maximum_partition_error'], 2e-4)
        prepared = {key: torch.from_numpy(value) for key, value in mapping.items()} | {
            'water': torch.zeros(1, 3, 3), 'pixels': torch.arange(3)}
        coverage = torch.linspace(.1, .9, len(positions), dtype=torch.float64)[:, None].requires_grad_(True)
        _, sampled = projected_coverage(coverage, prepared)
        grid = coverage_grid(positions, coverage, metadata, density)
        coordinates = torch.from_numpy(hit[:, ::-1].copy()) * 2 - 1
        coordinates[:, 1] *= -1
        actual = torch.nn.functional.grid_sample(grid, coordinates.reshape(1, 1, 1, 3, 3),
            align_corners=False, mode='bilinear').flatten()
        torch.testing.assert_close(sampled, actual, rtol=2e-6, atol=2e-7)
        left, = torch.autograd.grad(sampled.square().sum(), coverage, retain_graph=True)
        right, = torch.autograd.grad(actual.square().sum(), coverage)
        torch.testing.assert_close(left, right, rtol=2e-6, atol=2e-7)

        groups, count = initial_groups(positions.numpy(), [4] * 3)
        compact, _ = surface_weights(positions.numpy(), hit, metadata, density.numpy(), groups=groups)
        self.assertLess(len(compact['surface_weights']), len(mapping['surface_weights']))
        prepared.update({key: torch.from_numpy(value) for key, value in compact.items()})
        controls = torch.linspace(.15, .85, count, dtype=torch.float64)[:, None].requires_grad_(True)
        _, sampled = projected_coverage(controls, prepared)
        grid = coverage_grid(positions, controls[torch.from_numpy(groups).long()], metadata, density)
        actual = torch.nn.functional.grid_sample(grid, coordinates.reshape(1, 1, 1, 3, 3),
            align_corners=False, mode='bilinear').flatten()
        torch.testing.assert_close(sampled, actual, rtol=2e-6, atol=2e-7)
        left, = torch.autograd.grad(sampled.square().sum(), controls, retain_graph=True)
        right, = torch.autograd.grad(actual.square().sum(), controls)
        torch.testing.assert_close(left, right, rtol=2e-6, atol=2e-7)

    def test_mitsuba_certificate_rejects_a_different_lighting_configuration(self):
        import json
        from pathlib import Path
        import tempfile
        from neural_flow_style.features.export import digest
        from neural_flow_style.validation.foam import admit_checks, configuration_digest, source_identity
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / 'model'
            model.mkdir()
            (model / 'model.json').write_text('{}')
            prepared = root / 'prepared'
            prepared.mkdir()
            scene = {'lights': [12., 6.], 'camera': 'fixed'}
            (prepared / 'report.json').write_text(json.dumps({'configuration': scene}))
            checks = root / 'checks.json'
            checks.write_text(json.dumps({'complete': True, 'passed': True, 'sources': source_identity(),
                'device': 'cpu', 'model_manifest_sha256': digest(model / 'model.json'),
                'renderer': 'mitsuba', 'mitsuba': {'passed': True}, 'configuration_sha256': configuration_digest(scene)}))
            self.assertEqual(admit_checks(checks, model, 'cpu', 'mitsuba', prepared), digest(checks))
            (prepared / 'report.json').write_text(json.dumps({'configuration': scene | {'lights': [6., 3.]}}))
            with self.assertRaisesRegex(ValueError, 'physical lighting'):
                admit_checks(checks, model, 'cpu', 'mitsuba', prepared)


if __name__ == '__main__':
    unittest.main()
