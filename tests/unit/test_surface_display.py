"""Exterior display closure preserves physical coordinates and optimizer guards."""
import json
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from neural_flow_style.particles.surface import surface_mesh, validate_closed
from neural_flow_style.presentation.surface_display import display_surface, smooth_density
from neural_flow_style.presentation.volume_display import volume_configuration
from neural_flow_style.paths import RESOURCE_ROOT


class DisplaySurfaceTests(unittest.TestCase):
    def setUp(self):
        self.density = torch.zeros(1, 1, 8, 10, 12, dtype=torch.float64)
        self.density[:, :, 2:6, :4, 3:8] = 1.
        self.domain = (.8, 2., 3.6)
        self.color = (.28, .095, .035)

    def test_boundary_closure_keeps_cell_centers_in_physical_world_coordinates(self):
        mesh = display_surface(self.density, self.domain, self.color, .5)
        torch.testing.assert_close(mesh['vertices'].amin(0), torch.tensor([.9, 1.2, .2], dtype=torch.float64))
        torch.testing.assert_close(mesh['vertices'].amax(0), torch.tensor([2.4, 2., .6], dtype=torch.float64))
        self.assertTrue(validate_closed(mesh)['closed'])
        self.assertEqual(mesh['display_boundary']['padding_cells'], 1)

    def test_source_values_and_uniform_material_are_preserved(self):
        before = self.density.clone()
        mesh = display_surface(self.density, self.domain, self.color, .5)
        torch.testing.assert_close(self.density, before, rtol=0, atol=0)
        color = torch.tensor(self.color, dtype=torch.float64)
        torch.testing.assert_close(mesh['color'], color.expand_as(mesh['color']))
        torch.testing.assert_close(mesh['color_grid'], color.expand(2, 2, 2, 3))

    def test_optimizer_still_rejects_the_boundary_field(self):
        rgb = self.density.new_tensor(self.color)[None, :, None, None, None].expand(1, 3, 8, 10, 12)
        with self.assertRaisesRegex(ValueError, 'grid boundary'):
            surface_mesh(self.density, rgb, self.domain, .5)

    def test_display_closure_rejects_an_autograd_input(self):
        with self.assertRaisesRegex(ValueError, 'Detached'):
            display_surface(self.density.requires_grad_(True), self.domain, self.color, .5)

    def test_float32_rounded_threshold_can_render_without_changing_field_or_threshold(self):
        density = torch.zeros(1, 1, 8, 10, 12, dtype=torch.float32)
        density[:, :, 2:6, 3:7, 3:8] = 1.
        density[0, 0, 4, 5, 5] = .075
        before = density.clone()
        rgb = density.new_tensor(self.color)[None, :, None, None, None].expand(1, 3, 8, 10, 12)
        with self.assertRaisesRegex(ValueError, 'coincides with a grid node'):
            surface_mesh(density, rgb, self.domain, .075)
        mesh = display_surface(density, self.domain, self.color, .075)
        self.assertTrue(validate_closed(mesh)['closed'])
        self.assertTrue(mesh['display_boundary']['node_precision_fallback'])
        self.assertEqual(mesh['display_boundary']['isovalue'], .075)
        self.assertEqual(mesh['vertices'].dtype, density.dtype)
        torch.testing.assert_close(density, before, rtol=0, atol=0)

    def test_true_node_coincidence_remains_rejected_by_display(self):
        density = self.density.float()
        density[0, 0, 3, 2, 5] = .5
        with self.assertRaisesRegex(ValueError, 'coincides with a grid node'):
            display_surface(density, self.domain, self.color, .5)

    def test_anisotropic_filter_matches_independent_gaussian_reference_at_boundaries(self):
        before = self.density.clone()
        sigma = (2.5, .75, 1.)
        filtered, radii = smooth_density(self.density, sigma)
        reference = gaussian_filter(self.density[0, 0].numpy(), sigma, mode='nearest', truncate=3.)
        np.testing.assert_allclose(filtered[0, 0].numpy(), reference, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(self.density, before, rtol=0, atol=0)
        self.assertEqual(radii, [8, 2, 3])

    def test_filtered_mesh_stays_closed_with_physical_filter_units_and_unchanged_input(self):
        before = self.density.clone()
        sigma = (1., .5, .75)
        mesh = display_surface(self.density, self.domain, self.color, .35, sigma)
        self.assertTrue(validate_closed(mesh)['closed'])
        filtering = mesh['display_boundary']['density_filter']
        np.testing.assert_allclose(filtering['sigma_zyx_world'], [.1, .1, .225])
        self.assertEqual(filtering['sigma_zyx_voxels'], list(sigma))
        torch.testing.assert_close(self.density, before, rtol=0, atol=0)

    def test_invalid_smoothing_is_rejected(self):
        for sigma in ((1.,), (-1., 0., 0.), (float('nan'), 0., 0.), (0., float('inf'), 0.), (4.1, 0., 0.)):
            with self.subTest(sigma=sigma), self.assertRaisesRegex(ValueError, 'smoothing sigmas'):
                display_surface(self.density, self.domain, self.color, .5, sigma)

    def test_volume_configuration_keeps_physical_camera_and_light_positions(self):
        config = json.loads((RESOURCE_ROOT / 'configs/lnst-chocolate-display-v1.json').read_text())
        config['domain_zyx'] = list(self.domain)
        converted = volume_configuration(config, (160, 120), 12.5, .9)
        np.testing.assert_allclose(converted['camera']['target'], [1.8, 1., .4])
        np.testing.assert_allclose(converted['camera']['origin'], [1.8, 2.44, 10.12])
        np.testing.assert_allclose(converted['lights'][0]['origin'], [-.72, 11.8, 2.56])
        self.assertEqual(converted['presets']['display']['width'], 160)
        self.assertEqual(converted['camera']['fov_x'], config['camera']['fov'])
        self.assertEqual(converted['medium']['extinction_scale'], 12.5)

    def test_volume_configuration_rejects_invalid_optical_parameters(self):
        for extinction, albedo in ((0., .9), (float('nan'), .9), (1., -1.), (1., float('inf'))):
            with self.subTest(extinction=extinction, albedo=albedo), self.assertRaisesRegex(ValueError, 'extinction scale'):
                volume_configuration({}, (16, 16), extinction, albedo)


if __name__ == '__main__':
    unittest.main()
