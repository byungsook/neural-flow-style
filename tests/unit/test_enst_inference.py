from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.diagnostics.enst_runtime import inference_once
from neural_flow_style.features.export import digest
from neural_flow_style.optimization import enst_export
from neural_flow_style.optimization.enst_inference import admit_inference_cache, apply_control, infer_control, infer_density, load_model, padded_density
from neural_flow_style.optimization.enst_network import ENSTNetwork
from neural_flow_style.optimization.enst_training import save_training_state, source_identity


class ENSTInferenceTests(unittest.TestCase):
    def test_field_inference_crops_padding_before_native_transport(self):
        network = ENSTNetwork(mode='displacement', widths=(2, 3), maximum_cells=4.)
        with torch.no_grad():
            network.head.bias[0] = .25
        source = torch.ones((1, 1, 5, 7, 9))
        control, field = infer_density(network, source)
        self.assertTrue(torch.equal(control[:, :1], torch.ones_like(source)))
        self.assertTrue(torch.equal(field, source))
        self.assertEqual(field.device.type, 'cpu')
        self.assertFalse(field.requires_grad)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for full-device inference parity')
    def test_full_CUDA_density_matches_existing_CPU_transport_and_odd_native_boundaries(self):
        torch.manual_seed(927)
        source = torch.rand((1, 1, 13, 17, 97))
        for mode in ('density', 'displacement'):
            with self.subTest(mode=mode):
                network = self.nonneutral(mode).cuda()
                expected_control = infer_control(network, source)
                expected = apply_control(network, source, expected_control)
                control, field = infer_density(network, source)
                self.assertTrue(torch.equal(control, expected_control))
                self.assertTrue(torch.equal(field, expected))
        network = ENSTNetwork(mode='displacement', widths=(2, 3), maximum_cells=4.).cuda()
        with torch.no_grad():
            network.head.bias[0] = .25
        ones = torch.ones((1, 1, 5, 7, 9))
        _, field = infer_density(network, ones)
        self.assertTrue(torch.equal(field, ones))

    def test_timed_inference_includes_nonzero_native_transport_and_returns_cpu_density(self):
        network = ENSTNetwork(mode='displacement', widths=(2, 3), maximum_cells=1.)
        with torch.no_grad():
            network.head.bias[0] = .5
        source = torch.linspace(0, 1, 8).reshape(1, 1, 1, 1, 8).expand(1, 1, 4, 4, 8).clone()
        before = source.clone()
        expected = source.clone()
        expected[..., :-1] = (source[..., :-1] + source[..., 1:]) / 2
        actual = inference_once(network, source)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(source, before))
        self.assertEqual(actual.device.type, 'cpu')
        self.assertFalse(actual.requires_grad)
        self.assertTrue(all(parameter.grad is None for parameter in network.parameters()))

    def test_timed_density_inference_includes_modulation_with_odd_size_padding(self):
        network = ENSTNetwork(mode='density', widths=(2, 3), density_head='clamp')
        with torch.no_grad():
            network.head.bias.fill_(.25)
        source = torch.full((1, 1, 5, 7, 9), .4)
        source[..., :2] = 0
        actual = inference_once(network, source)
        self.assertEqual(actual.shape, source.shape)
        self.assertTrue(torch.equal(actual, 1.25 * source))
        self.assertTrue(torch.equal(actual[source == 0], torch.zeros_like(actual[source == 0])))

    def test_strict_model_load_restores_smooth_head_and_custom_widths_without_relabeling_partial_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            network = ENSTNetwork(mode='displacement', widths=(2, 3), maximum_cells=4., displacement_head='smooth')
            with torch.no_grad():
                network.head.bias.fill_(.2)
            identity = {'base': {'source': source_identity()}, 'network': network.configuration(), 'configuration': {'steps': 4}}
            (directory / 'identity.json').write_text(json.dumps(identity))
            optimizer = torch.optim.Adam(network.parameters(), lr=5e-6)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-4, total_steps=4)
            rng = np.random.RandomState(31)
            source = torch.rand((1, 1, 8, 8, 8))
            for step in range(1, 5):
                optimizer.zero_grad()
                network(source).square().mean().backward()
                optimizer.step()
                scheduler.step()
                if step in (1, 4):
                    save_training_state(directory, network, optimizer, scheduler, rng, step, [], identity)
                    if step == 1:
                        with self.assertRaisesRegex(ValueError, 'incomplete'):
                            load_model(directory, 'cpu')
                    loaded, metadata = load_model(directory, 'cpu', allow_partial=step < 4)
                    self.assertEqual(metadata['training_complete'], step == 4)
                    self.assertEqual(metadata['training_steps'], step)
                    self.assertEqual(loaded.configuration(), network.configuration())
                    for name, value in network.state_dict().items():
                        torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)

    def test_nonunit_checkpoint_divisor_reaches_native_export_and_timing(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = np.linspace(0., 1.75, 8**3, dtype=np.float32).reshape(1, 8, 8, 8)
            np.savez(directory / 'field.npz', density=source)
            manifest = dict(schema_version=1, complete=True, grid_xyz=[8]*3,
                            frame_start=0, frame_count=1,
                            saved=[dict(frame=0, path='field.npz', sha256=digest(directory / 'field.npz'))])
            (directory / 'manifest.json').write_text(json.dumps(manifest))
            for mode in ('density', 'displacement'):
                with self.subTest(mode=mode):
                    model = directory / mode
                    model.mkdir()
                    net = self.nonneutral(mode)
                    cache = DensityFrames(directory, normalization=2.)
                    configuration = dict(steps=1)
                    if mode == 'density':
                        configuration['density_normalization'] = 2.
                    identity = dict(base=dict(source=source_identity()), network=net.configuration(),
                                    configuration=configuration, cache=cache.identity)
                    (model / 'identity.json').write_text(json.dumps(identity))
                    opt = torch.optim.Adam(net.parameters())
                    schedule = torch.optim.lr_scheduler.StepLR(opt, 1)
                    save_training_state(model, net, opt, schedule, np.random.RandomState(0), 1, [], identity)
                    normalized = torch.from_numpy(source)[None] / 2.
                    with torch.no_grad():
                        expected = apply_control(net, torch.from_numpy(source)[None], net(normalized))
                    for tile in (None, 80):
                        args = Namespace(training=model, cache=directory, device='cpu', allow_partial=False,
                                         unseen_scene=False, start=0, frames=1, artifact_gib=1,
                                         tile=tile, halo=32, normalization=None, output=directory / f'{mode}-{tile}')
                        report = enst_export.export(args)
                        self.assertEqual(report['source_relationship'], 'training_scene')
                        self.assertEqual(report['saved'][0]['density_sum_source'], source.sum(dtype=np.float64))
                        with np.load(args.output / '000.npz') as data:
                            torch.testing.assert_close(torch.from_numpy(data['density']), expected[0])
                    torch.testing.assert_close(inference_once(net, normalized, 2.), expected)
            # Represent the same physical smoke with different density units.
            other = directory / 'other-units'
            other.mkdir()
            np.savez(other / 'field.npz', density=2*source)
            manifest['saved'][0]['sha256'] = digest(other / 'field.npz')
            (other / 'manifest.json').write_text(json.dumps(manifest))
            args.cache, args.output = other, directory / 'converted'
            args.normalization, args.unseen_scene = 4., True
            report = enst_export.export(args)
            self.assertEqual(report['source_relationship'], 'unseen_scene')
            with np.load(args.output / '000.npz') as data:
                torch.testing.assert_close(torch.from_numpy(data['density']), 2*expected[0])
            with self.assertRaisesRegex(ValueError, 'training cache'):
                enst_export.inference_cache(directory, dict(identity=identity), normalization=4., unseen_scene=True)
            identity['configuration']['density_normalization'] = 1.
            with self.assertRaisesRegex(ValueError, 'disagree'):
                enst_export.inference_cache(directory, dict(identity=identity))

    def test_new_scene_requires_explicit_admission_and_preserves_training_identity(self):
        training = {'manifest_sha256': 'training', 'grid_zyx': [200, 300, 200]}
        unseen = {'manifest_sha256': 'obstacle', 'grid_zyx': [128, 192, 128]}
        with self.assertRaisesRegex(ValueError, 'unseen-scene'):
            admit_inference_cache(unseen, training)
        self.assertEqual(admit_inference_cache(unseen, training, unseen_scene=True), 'unseen_scene')
        self.assertEqual(training['manifest_sha256'], 'training')

    def test_training_cache_cannot_be_reported_as_unseen(self):
        training = {'manifest_sha256': 'training'}
        self.assertEqual(admit_inference_cache(dict(training), training), 'training_scene')
        with self.assertRaisesRegex(ValueError, 'independently admitted'):
            admit_inference_cache(dict(training), training, unseen_scene=True)

    @staticmethod
    def nonneutral(mode):
        torch.manual_seed(52)
        network = ENSTNetwork(mode=mode, widths=(2, 3), maximum_cells=10)
        with torch.no_grad():
            for convolution in (*network.encoder, *network.middle, *network.decoder, network.head):
                convolution.weight.normal_(0., .17)
                convolution.bias.uniform_(-.15, .15)
            network.head.weight.normal_(0., .4)
        return network

    def test_tiles_match_nonconstant_full_controls_at_boundaries_and_translated_interior(self):
        torch.manual_seed(841)
        density = torch.rand((1, 1, 12, 16, 96))
        for mode in ('density', 'displacement'):
            with self.subTest(mode=mode):
                network = self.nonneutral(mode)
                whole = infer_control(network, density)
                tiled = infer_control(network, density, tile=80, halo=32)
                self.assertGreater(float(whole.std()), 1e-3)
                torch.testing.assert_close(tiled, whole, rtol=3e-6, atol=2e-6)
                torch.testing.assert_close(apply_control(network, density, tiled),
                                           apply_control(network, density, whole), rtol=1e-5, atol=1e-5)

    def test_odd_global_sizes_share_explicit_padding_lattice_then_crop(self):
        density = torch.rand((1, 1, 13, 17, 97))
        network = self.nonneutral('density')
        padded = padded_density(density)
        self.assertEqual(tuple(padded.shape), (1, 1, 16, 20, 100))
        self.assertEqual(float(padded[:, :, 13:].sum()), 0)
        reference = network(padded)[:, :, :13, :17, :97].detach()
        whole = infer_control(network, density)
        tiled = infer_control(network, density, tile=80, halo=32)
        torch.testing.assert_close(whole, reference, rtol=0, atol=0)
        torch.testing.assert_close(tiled, whole, rtol=3e-6, atol=2e-6)

    def test_paper_halo_is_rounded_up_for_stride_phase_and_small_or_misaligned_tiles_fail(self):
        density = torch.rand((1, 1, 8, 12, 20))
        network = self.nonneutral('density')
        torch.testing.assert_close(infer_control(network, density, tile=128, halo=50), infer_control(network, density))
        for tile, halo in ((128, 31), (127, 50), (64, 32), (104, 50)):
            with self.subTest(tile=tile, halo=halo), self.assertRaises(ValueError):
                infer_control(network, density, tile=tile, halo=halo)

    def test_transport_uses_global_source_after_stitching_and_preserves_vacuum_for_scaling(self):
        network = ENSTNetwork(mode='displacement')
        source = torch.zeros((1, 1, 4, 4, 16), dtype=torch.float64)
        source[..., 8] = 1
        control = torch.zeros((1, 3, 4, 4, 16), dtype=torch.float64)
        control[:, 0] = 1
        styled = apply_control(network, source, control)
        expected = torch.zeros_like(source)
        expected[..., 7] = 1
        torch.testing.assert_close(styled, expected, atol=2e-14, rtol=0)
        scaling = ENSTNetwork()
        scale = torch.full_like(source, 1.7)
        result = apply_control(scaling, source, scale)
        self.assertTrue(bool((result[source == 0] == 0).all()))
        torch.testing.assert_close(result, source * 1.7)
