"""Actual Mitsuba sensor checks for the fixed LNST smoke optimization view."""
import json
from itertools import product
import unittest
import xml.etree.ElementTree as ET

import mitsuba as mi
import numpy as np

from neural_flow_style.paths import RESOURCE_ROOT
from neural_flow_style.rendering.scene import scene_xml


class SmokeCameraTests(unittest.TestCase):
    def setUp(self):
        mi.set_variant('scalar_rgb')
        self.config = json.loads((RESOURCE_ROOT / 'configs/lnst-smoke-front-volume-v1.json').read_text())

    def sensor(self, preset):
        tree = ET.fromstring(scene_xml(self.config, preset, 1.))
        for child in list(tree):
            if child.tag != 'sensor':
                tree.remove(child)
        return mi.load_string(ET.tostring(tree, encoding='unicode')).sensors()[0]

    def test_actual_rays_match_torch_axes_and_frame_the_full_volume(self):
        sensor = self.sensor('production')
        for u, v in ((0., 0.), (.25, .25), (.5, .5), (.75, .75), (1., 1.)):
            ray, _ = sensor.sample_ray(0., .5, mi.Point2f(u, v), mi.Point2f(.5))
            np.testing.assert_allclose(np.array(ray.d), [0., 0., -1.], atol=1e-6)
            np.testing.assert_allclose(np.array(ray.o)[:2],
                                       [.5 + (u - .5) * 1.12, .75 + (.5 - v) * 1.68], atol=1e-6)
        for x, y, z in product((0., 1.), (0., 1.5), (0., 1.)):
            u, v = (x - .5) / 1.12 + .5, .5 - (y - .75) / 1.68
            self.assertTrue(.05 <= u <= .95 and .05 <= v <= .95)
            ray, _ = sensor.sample_ray(0., .5, mi.Point2f(u, v), mi.Point2f(.5))
            hit = np.array(ray.o) + np.array(ray.d) * (float(ray.o.z) - z)
            np.testing.assert_allclose(hit, [x, y, z], atol=1e-6)

    def test_quality_presets_preserve_native_aspect_and_world_space_rays(self):
        rays = []
        for preset in ('preview', 'production', 'highres'):
            sensor = self.sensor(preset)
            size = np.array(sensor.film().size())
            self.assertEqual(int(size[1]) * 2, int(size[0]) * 3)
            ray, _ = sensor.sample_ray(0., .5, mi.Point2f(.18, .73), mi.Point2f(.5))
            rays.append(np.concatenate((np.array(ray.o), np.array(ray.d))))
        for ray in rays[1:]:
            np.testing.assert_array_equal(ray, rays[0])


if __name__ == '__main__':
    unittest.main()
