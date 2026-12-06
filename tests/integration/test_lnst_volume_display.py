"""Optional actual CUDA volume display; no liquid meshing or derivative claim."""
import json
from itertools import product
import tempfile
import unittest

import mitsuba as mi
import numpy as np
import torch

from neural_flow_style.paths import RESOURCE_ROOT
from neural_flow_style.presentation.volume_display import VolumeDisplay


class VolumeDisplayTests(unittest.TestCase):
    def configuration(self, domain):
        config = json.loads((RESOURCE_ROOT / 'configs/lnst-chocolate-volume-v1.json').read_text())
        config['domain_zyx'] = list(domain)
        config['show_simulation_obstacle'] = False
        return config

    def test_absorption_only_volume_matches_beer_lambert_without_liquid_meshing(self):
        density = torch.ones(1, 1, 12, 12, 12, device='cuda')
        config = self.configuration((1., 1., 1.))
        config.update(environment=.5, lights=[], floor_height_fraction=-10.)
        config['camera'].update(offset=[0., 0., 3.], fov=1.)
        with tempfile.TemporaryDirectory() as temporary:
            renderer = VolumeDisplay(density, config, (16, 16), 'cuda', temporary, .4, 0.)
            actual = renderer.mean(4096, 901)
        expected = .5 * np.exp(-.4)
        self.assertAlmostEqual(float(actual.mean()), expected, delta=.01)
        self.assertFalse(renderer.identity['liquid_meshing_executed'])
        self.assertFalse(renderer.identity['density_filter_executed'])
        self.assertFalse(renderer.identity['gradients_qualified'])

    def test_loaded_grid_and_physical_domain_preserve_unequal_cell_centers(self):
        domain = (.8, 2., 3.6)
        z, y, x = torch.meshgrid(*[(torch.arange(size, device='cuda') + .5) / size
                                   for size in (8, 10, 12)], indexing='ij')
        density = (x + 2 * y + 3 * z)[None, None]
        before = density.clone()
        with tempfile.TemporaryDirectory() as temporary:
            renderer = VolumeDisplay(density, self.configuration(domain), (32, 32), 'cuda', temporary, 1., 0.)
            parameters = mi.traverse(renderer.scene)
            key, = [name for name in parameters.keys() if name.endswith('sigma_t.data')]
            grid = np.array(parameters[key])[..., 0]
            np.testing.assert_array_equal(grid[1:-1, 1:-1, 1:-1], density[0, 0].flip(1).cpu().numpy())
            self.assertTrue(np.all(grid[0] == 0) and np.all(grid[-1] == 0))
            medium, = [shape.interior_medium() for shape in renderer.scene.shapes() if shape.interior_medium() is not None]
            reference = mi.MediumInteraction3f()
            reference.p = mi.Point3f(1.08, .8, .4)
            _, _, extinction = medium.get_scattering_coefficients(reference)
            np.testing.assert_allclose(np.array(extinction).reshape(3), [3., 3., 3.], atol=1e-5)
        torch.testing.assert_close(density, before, rtol=0, atol=0)

    def test_sparse_container_preserves_grid_coordinates_and_integrated_optical_thickness(self):
        density = torch.zeros(1, 1, 12, 12, 12, device='cuda')
        density[:, :, 5:7, 3:9, 2:10] = 1.
        config = self.configuration((1., 1., 1.))
        config.update(environment=.5, lights=[], floor_height_fraction=-10.)
        config['camera'].update(offset=[0., 0., 3.], fov=1.)
        with tempfile.TemporaryDirectory() as temporary:
            renderer = VolumeDisplay(density, config, (16, 16), 'cuda', temporary, .4, 0.)
            shape, = [s for s in renderer.scene.shapes() if s.interior_medium() is not None]
            np.testing.assert_allclose(np.asarray(shape.bbox().min), [1/12, 2/12, 4/12], atol=1e-6)
            np.testing.assert_allclose(np.asarray(shape.bbox().max), [11/12, 10/12, 8/12], atol=1e-6)
            actual = renderer.mean(4096, 904)
        self.assertAlmostEqual(float(actual.mean()), .5 * np.exp(-.4 * 2/12), delta=.003)

    def test_actual_sensor_frames_vacuum_collar_and_context_uses_physical_transform(self):
        density = torch.ones(1, 1, 200, 200, 200, device='cuda')
        config = self.configuration((1., 1., 1.))
        with tempfile.TemporaryDirectory() as temporary:
            from pathlib import Path

            geometry = Path(temporary) / 'tetrahedron.obj'
            geometry.write_text('v -.1 -.1 -.1\nv .1 -.1 .1\nv -.1 .1 .1\nv .1 .1 -.1\n'
                                'f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n')
            config['context_objects'] = [dict(geometry_file=str(geometry), translation=[.5, 0., .5],
                scale=[1., 2., 3.], rotation_axis=[0, 1, 0], rotation_angle=np.pi / 2,
                reflectance_rgb=[.32, .36, .4])]
            renderer = VolumeDisplay(density, config, (32, 32), 'cuda', temporary, 1., .9)
            shapes = {shape.id(): shape for shape in renderer.scene.shapes()}
            np.testing.assert_allclose(np.asarray(shapes['context0'].bbox().min), [.2, -.2, .4], atol=1e-6)
            np.testing.assert_allclose(np.asarray(shapes['context0'].bbox().max), [.8, .2, .6], atol=1e-6)
            self.assertAlmostEqual(float(shapes['floor'].bbox().min.y), 0., places=6)
            for corner in product(*zip(*renderer.identity['bounds_xyz'])):
                reference = mi.Interaction3f()
                reference.p = mi.Point3f(*corner)
                direction, _ = renderer.scene.sensors()[0].sample_direction(reference, mi.Point2f(.5))
                uv = np.array(direction.uv).reshape(2) / 32
                self.assertTrue(np.all(uv >= .05) and np.all(uv <= .95))
            self.assertTrue(np.isfinite(renderer.mean(128, 903)).all())


if __name__ == '__main__':
    unittest.main()
