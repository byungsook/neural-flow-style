"""Optional real-render tests; run only in requirements-tnst-mitsuba.txt's environment."""
from __future__ import annotations
from neural_flow_style.paths import RESOURCE_ROOT

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mitsuba as mi
import numpy as np
import torch

from neural_flow_style.rendering.scene import ROOT, encode_srgb, scene_xml, write_backdrop, write_volume
from neural_flow_style.rendering.mitsuba import Renderer, check_versions, image_for_network


class OptionalRendererTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((RESOURCE_ROOT / 'configs/tnst-teaser-disney-volume-v1.json').read_text())
        self.density = torch.linspace(0.01, 0.9, 5 * 7 * 6).reshape(1, 1, 5, 7, 6).cuda()
        self.temporary = tempfile.TemporaryDirectory()
        self.output = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def test_forward_adapter_matches_standalone_final_scene(self):
        renderer = Renderer(self.config, [32, 40], self.density, 1.25,
                            'cuda_ad_rgb', self.output, integrator='volpath')
        configuration = json.loads(json.dumps(self.config))
        configuration['presets']['optimization'] = dict(width=32, height=40, spp=64, batch_spp=32)
        write_volume(self.output / 'density.vol', self.density[0, 0].flip(1).cpu().numpy())
        write_backdrop(self.output / 'backdrop.ply', configuration['backdrop'])
        path = self.output / 'standalone.xml'
        path.write_text(scene_xml(configuration, 'optimization', 1.25))
        standalone = mi.load_file(str(path), optimize=False)
        expected = np.array(mi.render(standalone, spp=32, seed=314159))
        actual = renderer.mean(self.density, 32, 314159, 32)
        np.testing.assert_array_equal(actual, expected)

    def test_patched_cuda_bridge_propagates_density_cotangent(self):
        renderer = Renderer(self.config, [32, 40], self.density, 1.25,
                            'cuda_ad_rgb', self.output)
        leaf = self.density.detach().requires_grad_(True)
        radiance = renderer.wrapped(renderer.grid(leaf), 32, 12345, 54321)
        derivative, = torch.autograd.grad(radiance.square().mean(), leaf)
        self.assertTrue(torch.isfinite(radiance).all())
        self.assertTrue(torch.isfinite(derivative).all())
        self.assertGreater(float(derivative.abs().max()), 0)
        self.assertEqual(derivative.shape, leaf.shape)
        self.assertEqual(renderer.provenance['integrator'], 'tnst_prbvolpath_nee_reintersect')
        self.assertTrue((self.output / 'integrator/MITSUBA-LICENSE.txt').is_file())

    def test_display_transform_matches_final_png_before_quantization(self):
        radiance = torch.tensor([0, .0031308, .18, 1, 2], device='cuda').view(1, 5, 1).repeat(1, 1, 3)
        network = image_for_network(radiance, self.config)[0].permute(1, 2, 0)
        expected = encode_srgb(radiance.cpu().numpy(), self.config['exposure_ev'])
        np.testing.assert_array_equal((network.cpu().numpy() * 255).round().astype(np.uint8), expected)

    def test_density_and_version_mismatches_rejected(self):
        renderer = Renderer(self.config, [32, 40], self.density, 1.25,
                            'cuda_ad_rgb', self.output, integrator='volpath')
        for density in (-self.density, self.density * float('nan'), self.density * 3):
            with self.assertRaises(ValueError):
                renderer.grid(density)
        with patch('neural_flow_style.rendering.mitsuba.importlib.metadata.version', return_value='0.0.0'):
            with self.assertRaises(ValueError):
                check_versions()


if __name__ == '__main__':
    unittest.main()
