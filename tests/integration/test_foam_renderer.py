"""Optional actual CUDA surface-coverage texture and matched-film checks."""
import unittest

import mitsuba as mi
import numpy as np
import torch

from neural_flow_style.features.foam import projected_coverage
from neural_flow_style.particles.foam import coverage_grid, fixed_surface, texture_grid
from neural_flow_style.particles.foam_sampling import initial_groups, surface_weights
from neural_flow_style.presentation.foam import framing
from neural_flow_style.rendering.foam import FoamRenderer, scene_config


class FoamRendererTests(unittest.TestCase):
    def setUp(self):
        self.metadata = {'domain': [1.] * 3, 'resolution': [24] * 3,
            'radius': 1 / 48, 'neighbors': 3, 'rest_density': 1000.}
        axis = torch.arange(8, device='cuda', dtype=torch.float32) / 24 + .347
        self.positions = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
        self.density, self.mesh, _ = fixed_surface(self.positions, self.metadata)
        self.config = scene_config(self.metadata['domain'])

    def test_sparse_carried_coverage_matches_actual_world_space_volume_at_first_hits(self):
        renderer = FoamRenderer(self.mesh, self.config, texture_grid(torch.zeros_like(self.density)), film=(96, 96))
        pixels, xyz = renderer.first_hits()
        self.assertGreater(len(pixels), 0)
        groups, count = initial_groups(self.positions.cpu().numpy(), [12] * 3)
        mapping, diagnostic = surface_weights(self.positions.cpu().numpy(), xyz[:, ::-1].copy(), self.metadata,
            self.density.cpu().numpy(), device='cuda', groups=groups)
        self.assertLess(diagnostic['maximum_partition_error'], 2e-4)
        controls = torch.from_numpy(np.random.default_rng(773).uniform(.15, .85, (count, 1)).astype(np.float32)).cuda()
        prepared = {key: torch.from_numpy(value).cuda() for key, value in mapping.items()} | {
            'water': torch.zeros(96, 96, 3, device='cuda'), 'pixels': torch.from_numpy(pixels).cuda()}
        _, sampled = projected_coverage(controls, prepared)
        grid = texture_grid(coverage_grid(self.positions, controls[torch.from_numpy(groups).long().cuda()],
            self.metadata, self.density))
        volume = mi.load_dict({'type': 'gridvolume', 'data': mi.TensorXf(grid.cpu().numpy()),
            'filter_type': 'trilinear', 'accel': False,
            'to_world': mi.ScalarTransform4f().scale([1., 1., 1.])})
        interaction = mi.Interaction3f()
        interaction.p = mi.Point3f(mi.Float(xyz[:, 0]), mi.Float(xyz[:, 1]), mi.Float(xyz[:, 2]))
        np.testing.assert_allclose(sampled.cpu().numpy(), np.asarray(volume.eval_1(interaction)), rtol=2e-5, atol=2e-6)

    def test_real_water_and_full_coverage_share_geometry_and_camera(self):
        original = self.mesh['vertices'].clone()
        zero = texture_grid(torch.zeros_like(self.density))
        full = texture_grid(coverage_grid(self.positions, self.positions.new_ones((len(self.positions), 1)),
            self.metadata, self.density))
        renderer = FoamRenderer(self.mesh, self.config, zero, film=(48, 48))
        framing(renderer, self.metadata['domain'])
        water, foam = renderer.mean(zero, spp=128), renderer.mean(full, spp=128)
        self.assertTrue(np.isfinite(water).all() and np.isfinite(foam).all())
        self.assertGreater(float(np.abs(water - foam).sum()), 1e-3)
        self.assertEqual(renderer.identity['integrator'], 'volpath')
        self.assertEqual(list(renderer.parameters.keys()), [renderer.key])
        torch.testing.assert_close(self.mesh['vertices'], original, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
