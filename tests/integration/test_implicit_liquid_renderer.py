"""Actual optional Mitsuba mesh-free color and geometry checks."""

import copy
import importlib.util
import unittest

import numpy as np
import torch

from neural_flow_style.rendering.implicit_liquid import ImplicitLiquidRenderer


@unittest.skipUnless(importlib.util.find_spec("mitsuba"), "Optional Mitsuba runtime required")
class ImplicitRendererTests(unittest.TestCase):
    def test_torch_samples_match_actual_mitsuba_volume_for_noncubic_grid(self):
        import mitsuba as mi
        from neural_flow_style.optimization.lava import sampled_rgb

        mi.set_variant("cuda_ad_rgb")
        generator = torch.Generator().manual_seed(2027)
        domain = (5.0, 3.0, 7.0)
        colors = torch.rand((1, 3, 8, 10, 12), generator=generator)
        xyz = torch.rand((257, 3), generator=generator) * torch.tensor(domain[::-1])
        xyz = torch.cat((xyz, torch.tensor([[0.0, 0.0, 0.0], [7.0, 3.0, 5.0], [-0.01, 1.0, 1.0], [1.0, 3.01, 1.0]])))
        volume = mi.load_dict(
            dict(
                type="gridvolume",
                data=mi.TensorXf(colors[0].permute(1, 2, 3, 0).flip(1).contiguous().numpy()),
                filter_type="trilinear",
                accel=False,
                to_world=mi.ScalarTransform4f().scale(list(domain[::-1])),
            )
        )
        interaction = mi.Interaction3f()
        interaction.p = mi.Point3f(xyz.T.numpy())
        actual = np.asarray(volume.eval_3(interaction)).T
        expected = sampled_rgb(colors, xyz, domain).numpy()
        np.testing.assert_allclose(expected, actual, atol=2e-6, rtol=2e-6)

    def test_color_changes_actual_film_without_changing_grid_or_surface_hits(self):
        import mitsuba as mi

        z, y, x = torch.meshgrid(*[torch.linspace(0, 1, 24)] * 3, indexing="ij")
        density = (1 - ((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2).sqrt() * 2).clamp_min(0)[None, None]
        first = torch.full((1, 3, 24, 24, 24), 0.05)
        second = first.clone()
        second[:, 0] = 0.9
        config = dict(
            domain_zyx=[1.0, 1.0, 1.0],
            camera=dict(offset=[0.0, 0.4, 2.7], target_fraction=[0.5] * 3, fov=32.0),
            max_depth=6,
            environment=0.1,
            glossy=dict(roughness=0.24),
            floor_rgb=[0.025, 0.03, 0.04],
            lights=[dict(offset=[-0.9, 1.8, 2.3], size=[0.5, 0.7], radiance=24.0)],
        )
        results, hits, fields = [], [], []
        for color in (first, second):
            renderer = ImplicitLiquidRenderer(density, color, copy.deepcopy(config), (64, 64), "cuda", 0.35)
            ray, _ = renderer.scene.sensors()[0].sample_ray(0.0, 0.5, mi.Point2f(0.5, 0.5), mi.Point2f(0.5))
            hit = renderer.scene.ray_intersect(ray)
            self.assertTrue(bool(np.asarray(hit.is_valid()).all()))
            hits.append(np.asarray(hit.p))
            fields.append(renderer.identity["density_sha256"])
            results.append(renderer.mean(64, 2339))
            self.assertFalse(renderer.identity["liquid_meshing_executed"])
        np.testing.assert_array_equal(hits[0], hits[1])
        self.assertEqual(fields[0], fields[1])
        self.assertTrue(all(np.isfinite(image).all() for image in results))
        self.assertGreater(np.linalg.norm(results[0] - results[1]), 1.0)
