"""Optional actual CUDA liquid texture/render checks in the Mitsuba runtime."""
import unittest
from itertools import product
from pathlib import Path
import tempfile

import mitsuba as mi
import numpy as np
import torch

from neural_flow_style.particles.surface import surface_mesh
from neural_flow_style.rendering.liquid import LiquidRenderer, scene_config


class LiquidRendererTests(unittest.TestCase):
    def setUp(self):
        z, y, x = torch.meshgrid(*(torch.linspace(.025, .975, 20, device='cuda') for _ in range(3)), indexing='ij')
        density = (1.1 - ((x - .47).square() + (y - .51).square() + (z - .53).square()) * 12)[None, None]
        self.color = torch.stack((x, y, z))[None]
        self.density = density

    def test_color_texture_uses_xyz_physical_scale_and_y_up(self):
        mi.set_variant('cuda_ad_rgb')
        mesh = surface_mesh(self.density, self.color, (2., 3., 4.))
        volume = mi.load_dict({'type': 'gridvolume', 'data': mi.TensorXf(mesh['color_grid'].cpu().numpy()),
            'filter_type': 'trilinear', 'to_world': mi.ScalarTransform4f().scale([4., 3., 2.])})
        interaction = mi.Interaction3f()
        interaction.p = mi.Point3f(1.2, 1.2, 1.0)
        np.testing.assert_allclose(np.array(volume.eval(interaction)).reshape(3), [.3, .6, .5], rtol=1e-5, atol=1e-6)

    def test_actual_color_bridge_and_topology_guard(self):
        color = self.color.clone().requires_grad_(True)
        mesh = surface_mesh(self.density, color, (1., 1., 1.))
        renderer = LiquidRenderer(mesh, scene_config((1., 1., 1.)), film=(32, 32))
        image = renderer.render(mesh, 32, 197, 198)
        derivative, = torch.autograd.grad(image.mean(), color)
        self.assertTrue(torch.isfinite(image).all())
        self.assertTrue(torch.isfinite(derivative).all())
        self.assertGreater(float(derivative.norm()), 0)
        self.assertIn('base_color.volume.data', renderer.color_key)
        with self.assertRaisesRegex(ValueError, 'Topology'):
            renderer.render(mesh | {'topology_sha256': 'different'})

    def test_water_final_material_renders_finite_radiance(self):
        mesh = surface_mesh(self.density, self.color, (1., 1., 1.))
        renderer = LiquidRenderer(mesh, scene_config((1., 1., 1.), 'water'), film=(32, 32), differentiable=False)
        self.assertEqual(renderer.identity['integrator']['type'], 'volpath')
        self.assertTrue(np.isfinite(renderer.mean(mesh, 64)).all())

    def test_container_corners_fit_actual_sensor_with_margin(self):
        for domain in ((1., 1., 1.), (2., 3., 4.)):
            mesh = surface_mesh(self.density, self.color, domain)
            for film in ((96, 96), (160, 120), (96, 128)):
                with self.subTest(domain=domain, film=film):
                    renderer = LiquidRenderer(mesh, scene_config(domain), film=film)
                    sensor = renderer.scene.sensors()[0]
                    for corner in product(*((0., extent) for extent in domain[::-1])):
                        reference = mi.Interaction3f()
                        reference.p = mi.Point3f(*corner)
                        direction, _ = sensor.sample_direction(reference, mi.Point2f(.5, .5))
                        uv = np.asarray(direction.uv).reshape(2) / film
                        self.assertTrue(np.all(uv >= .05) and np.all(uv <= .95), (corner, uv))
                        self.assertGreater(float(direction.pdf[0]), 0)

    def test_static_context_and_floor_follow_physical_scene_coordinates(self):
        with tempfile.TemporaryDirectory() as temporary:
            geometry = Path(temporary) / 'tetrahedron.obj'
            geometry.write_text('v -.1 -.1 -.1\nv .1 -.1 .1\nv -.1 .1 .1\nv .1 .1 -.1\n'
                                'f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n')
            config = scene_config((1., 1., 1.))
            config['floor_height_fraction'] = 0.
            config['context_objects'] = [dict(geometry_file=str(geometry), translation=[.5, 0., .5],
                scale=[1., 2., 3.], rotation_axis=[0, 1, 0], rotation_angle=np.pi / 2,
                reflectance_rgb=[.32, .36, .4])]
            mesh = surface_mesh(self.density, self.color, (1., 1., 1.))
            renderer = LiquidRenderer(mesh, config, film=(32, 32), differentiable=False)
            shapes = {shape.id(): shape for shape in renderer.scene.shapes()}
            np.testing.assert_allclose(np.asarray(shapes['context0'].bbox().min), [.2, -.2, .4], atol=1e-6)
            np.testing.assert_allclose(np.asarray(shapes['context0'].bbox().max), [.8, .2, .6], atol=1e-6)
            self.assertAlmostEqual(float(shapes['floor'].bbox().min.y), 0., places=6)
            self.assertTrue(np.isfinite(renderer.mean(mesh, 64)).all())


if __name__ == '__main__':
    unittest.main()
