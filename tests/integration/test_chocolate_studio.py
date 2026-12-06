"""Actual optional Mitsuba tests for the final studio scene, not its gradients."""
import copy
from pathlib import Path
import tempfile
import unittest

import mitsuba as mi
import numpy as np
import torch

from neural_flow_style.particles.surface import surface_mesh
from neural_flow_style.presentation.chocolate_studio import (
    attach_studio, environment_pixels, studio_configuration,
)
from neural_flow_style.rendering.liquid import LiquidRenderer, scene_config


class ChocolateStudioTests(unittest.TestCase):
    def setUp(self):
        coordinates = torch.linspace(.025, .975, 20, device='cuda')
        z, y, x = torch.meshgrid(coordinates, coordinates, coordinates, indexing='ij')
        density = (1.1 - ((x-.47).square() + (y-.51).square() + (z-.53).square())*12)[None, None]
        self.domain = (2., 3., 4.)
        self.mesh = surface_mesh(density, density.new_tensor([.28, .095, .035])[None, :, None, None, None]
                                 .expand(1, 3, 20, 20, 20), self.domain)
        self.config = scene_config(self.domain)
        self.config['camera'] = dict(offset=[0., .4, 2.7], target_fraction=[.5]*3, fov=32.)
        self.config['floor_height_fraction'] = 0.
        self.spec = studio_configuration()
        self.config['glossy']['roughness'] = self.spec['roughness']

    def test_actual_backdrop_replaces_floor_without_changing_camera_liquid_or_obstacle(self):
        with tempfile.TemporaryDirectory() as temporary:
            geometry = Path(temporary) / 'obstacle.obj'
            geometry.write_text('v -.1 -.1 -.1\nv .1 -.1 .1\nv -.1 .1 .1\nv .1 .1 -.1\n'
                                'f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n')
            self.config['context_objects'] = [dict(geometry_file=str(geometry), translation=[2., 0., 1.],
                scale=[1., 2., 3.], rotation_axis=[0, 1, 0], rotation_angle=np.pi/2,
                reflectance_rgb=[.32, .36, .4])]
            renderer = LiquidRenderer(self.mesh, self.config, film=(32, 32), differentiable=False)
            camera = np.array(renderer.scene.sensors()[0].world_transform().matrix).copy()
            vertices = np.array(renderer.parameters['liquid.vertex_positions']).copy()
            normals = np.array(renderer.parameters['liquid.vertex_normals']).copy()
            config = copy.deepcopy(renderer.config)
            attach_studio(renderer, self.spec)
            self.assertEqual(renderer.config, config)
            np.testing.assert_array_equal(np.array(renderer.scene.sensors()[0].world_transform().matrix), camera)
            np.testing.assert_array_equal(np.array(renderer.parameters['liquid.vertex_positions']), vertices)
            np.testing.assert_array_equal(np.array(renderer.parameters['liquid.vertex_normals']), normals)
            shapes = {shape.id(): shape for shape in renderer.scene.shapes()}
            self.assertNotIn('floor', shapes)
            self.assertEqual(len(shapes), 3 + len(self.spec.get('area_lights', ())))
            np.testing.assert_allclose(np.array(shapes['context0'].bbox().min), [1.7, -.2, .9], atol=1e-6)
            np.testing.assert_allclose(np.array(shapes['context0'].bbox().max), [2.3, .2, 1.1], atol=1e-6)
            self.assertEqual(sum(shape.emitter() is not None for shape in shapes.values()),
                             len(self.spec.get('area_lights', ())))
            self.assertEqual(len(renderer.scene.emitters()), 1 + len(self.spec.get('area_lights', ())))
            hit = renderer.scene.ray_intersect(mi.Ray3f([10., 5., 1.], [0., -1., 0.]))
            self.assertTrue(bool(hit.is_valid()[0]))
            np.testing.assert_allclose(np.array(hit.p).reshape(3), [10., 0., 1.], atol=1e-5)
            np.testing.assert_allclose(np.array(hit.n).reshape(3), [0., 1., 0.], atol=1e-6)
            np.testing.assert_allclose(np.array(hit.bsdf().eval_diffuse_reflectance(hit)).reshape(3),
                                       self.spec['floor_reflectance_rgb'], atol=1e-6)
            image = renderer.mean(self.mesh, spp=64, seed=1201)
            self.assertTrue(np.isfinite(image).all())
            self.assertGreater(float(image.max()), 0.)

    def test_loaded_environment_uses_linear_radiance_and_world_direction(self):
        renderer = attach_studio(LiquidRenderer(self.mesh, self.config, film=(32, 32),
                                               differentiable=False), self.spec)
        env = renderer.scene.environment()
        loaded = np.array(mi.traverse(env)['data'])
        np.testing.assert_allclose(loaded[:, 1:-1], environment_pixels(self.spec['environment']),
                                   rtol=1e-6, atol=1e-6)
        direction = np.asarray(self.spec['environment']['softboxes'][0]['direction_xyz'], dtype=float)
        direction /= np.linalg.norm(direction)
        radiance = []
        for sign in (1, -1):
            interaction = mi.SurfaceInteraction3f()
            interaction.wi = mi.Vector3f(*(-sign*direction).tolist())
            radiance.append(np.array(env.eval(interaction)).reshape(3))
        self.assertTrue(np.all(radiance[0] > 10.))
        self.assertTrue(np.all(radiance[1] < .02))

    def test_actual_yellow_panel_is_on_right_and_outside_film(self):
        renderer = attach_studio(LiquidRenderer(self.mesh, self.config, film=(32, 32),
                                               differentiable=False), self.spec)
        panel = next(shape for shape in renderer.scene.shapes() if shape.id() == 'studio_light0')
        parameters = mi.traverse(panel)
        light = self.spec['area_lights'][0]
        center = np.asarray(self.domain[::-1]) * np.asarray(self.config['camera']['target_fraction'])
        position = center + max(self.domain) * np.asarray(light['offset_xyz'])
        actual = np.array(parameters['to_world'] @ mi.Point3f(0., 0., 0.)).reshape(3)
        np.testing.assert_allclose(actual, position, atol=1e-6)
        self.assertGreater(actual[0], center[0])
        visibility = renderer.identity['studio']['area_light_visibility'][0]
        self.assertTrue(visibility['outside_film'])
        uv = np.asarray(visibility['uv_corners'])
        self.assertTrue(np.any(np.all(uv < 0, axis=0)) or np.any(np.all(uv > 1, axis=0)))
        np.testing.assert_allclose(np.array(mi.traverse(panel.emitter())['radiance.value']).reshape(3),
                                   light['radiance_rgb'], atol=1e-6)

    def test_studio_refuses_a_differentiable_integrator_before_mutating_scene(self):
        renderer = LiquidRenderer(self.mesh, self.config, film=(32, 32), differentiable=True)
        scene = renderer.scene
        with self.assertRaisesRegex(ValueError, 'final-only opaque path'):
            attach_studio(renderer, self.spec)
        self.assertIs(renderer.scene, scene)


if __name__ == '__main__':
    unittest.main()
