import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neural_flow_style.optimization.checkpoint import load_checkpoint, save_checkpoint
from neural_flow_style.optimization.enst_direct import PackedRAMStates, next_position, octave_objectives, pack_state, publish_tree, ram_admission, read_tree, resize_control, save_density, unpack_state
from neural_flow_style.rendering.enst import ENSTRenderer


class ENSTDirectTests(unittest.TestCase):
    def test_packed_ram_restores_persistent_adam_and_alternating_neighbor_controls_exactly(self):
        shape = (3, 4, 5)
        with patch('neural_flow_style.runtime.linux.host_memory', return_value={'available_ram': 64 * 1024**3}):
            packed = PackedRAMStates(shape, 2, 'displacement')
            plain = {}
            for iteration in range(4):
                order = (0, 1) if iteration % 2 == 0 else (1, 0)
                for index, slot in enumerate(order):
                    for states in (plain, packed):
                        saved = states.get(slot)
                        control = (torch.full((1, 3, *shape), .5 + slot) if saved is None else saved['control'].clone()).requires_grad_()
                        optimizer = torch.optim.Adam([control], lr=.2)
                        if saved is not None:
                            optimizer.load_state_dict(saved['optimizer'])
                        if index > 0:
                            neighbor = states[order[index - 1]]['control'] if states is plain else states.control(order[index - 1])
                            with torch.no_grad():
                                control.mul_(.9).add_(neighbor, alpha=.1)
                        control.square().sum().backward()
                        optimizer.step()
                        states[slot] = unpack_state(pack_state({'control': control, 'optimizer': optimizer.state_dict()})) if states is plain else {'control': control, 'optimizer': optimizer.state_dict()}
                    self.assertEqual(packed[slot]['control'].numpy().tobytes(), plain[slot]['control'].numpy().tobytes())
            peak = packed.summary()['peak_packed_tensor_bytes']
            self.assertGreater(peak, 0)
            for slot in order:
                del packed[slot]
            self.assertEqual(packed.summary()['resident_packed_tensor_bytes'], 0)
            self.assertEqual(packed.summary()['resident_frames'], 0)
            self.assertEqual(packed.summary()['peak_packed_tensor_bytes'], peak)

    def test_packed_ram_rechecks_physical_headroom_and_refuses_before_replacing_state(self):
        shape = (200, 300, 200)
        required = 12 * 1024**3 + 2 * 3 * 200 * 300 * 200 * 3 * 4
        with patch('neural_flow_style.runtime.linux.host_memory', return_value={'available_ram': required}) as memory:
            states = PackedRAMStates(shape, 120, 'displacement')
            self.assertEqual(states.summary()['raw_sequence_control_and_adam_bytes'], 51_840_000_000)
            self.assertEqual(states.summary()['reserve_bytes'], 8 * 1024**3)
            states[0] = {'control': torch.tensor([1., -0.])}
            before = states.summary()['resident_packed_tensor_bytes']
            memory.return_value = {'available_ram': required - 1}
            for operation in (lambda: states[0], lambda: states.control(0), lambda: states.__setitem__(0, {'control': torch.tensor([2.])})):
                with self.assertRaisesRegex(RuntimeError, 'physical host reserve'):
                    operation()
            self.assertEqual(states.summary()['resident_packed_tensor_bytes'], before)
            memory.return_value = {'available_ram': required}
            self.assertEqual(states[0]['control'].numpy().tobytes(), torch.tensor([1., -0.]).numpy().tobytes())

    def test_ram_native_state_admission_counts_control_two_moments_staging_and_host_reserve(self):
        gib = 1024**3
        required = 200 * 300 * 200 * 120 * 3 * 4 * 3
        with self.assertRaisesRegex(RuntimeError, 'RAM'):
            ram_admission((200, 300, 200), 120, 'displacement', required + 10 * gib - 1)
        admitted = ram_admission((200, 300, 200), 120, 'displacement', required + 10 * gib)
        self.assertEqual(admitted['state_bytes'], required)
        self.assertEqual(admitted['reserve_bytes'], 8 * gib)
    def test_lossless_codec_keeps_every_float_bit_and_real_adam_state(self):
        torch.manual_seed(17)
        control = torch.randn((1, 3, 3, 4, 5), requires_grad=True)
        optimizer = torch.optim.Adam([control], lr=2.)
        control.square().sum().backward()
        optimizer.step()
        fields = {'control': control, 'optimizer': optimizer.state_dict(),
                  'edge_cases': torch.tensor([0., -0., float('inf'), float('-inf'), float('nan')])}
        decoded = unpack_state(pack_state(fields))
        for name in ('control', 'edge_cases'):
            self.assertEqual(decoded[name].numpy().tobytes(), fields[name].detach().numpy().tobytes())
        for key, value in fields['optimizer']['state'][0].items():
            self.assertEqual(decoded['optimizer']['state'][0][key].numpy().tobytes(), value.numpy().tobytes())
        self.assertEqual(decoded['optimizer']['param_groups'], fields['optimizer']['param_groups'])

    def test_checkpoint_roundtrip_preserves_lossless_encoded_tensor_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            rng, token = np.random.RandomState(17), {'case': 'lossless'}
            source = torch.randn((1, 3, 4, 5, 6))
            path = save_checkpoint(directory, pack_state({'control': source}), rng, 0, 1, [], token)
            recovered = unpack_state(load_checkpoint(path, rng, token)['fields'])['control']
            torch.testing.assert_close(recovered, source, atol=0, rtol=0)

    def test_export_resume_reuses_verified_partial_density_and_rejects_changed_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / '070.npz'
            values = np.arange(120, dtype=np.float32).reshape(1, 4, 5, 6)
            save_density(path, values)
            unchanged = path.stat()
            save_density(path, values)
            self.assertEqual(path.stat().st_mtime_ns, unchanged.st_mtime_ns)
            np.savez_compressed(path, density=values + 1)
            with self.assertRaisesRegex(ValueError, 'changed'):
                save_density(path, values)

    def test_global_checkpoint_trees_keep_all_current_previous_frames_and_retire_only_obsolete_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / 'state').mkdir()
            token, rng = {'identity_sha256': 'unit-fixture'}, np.random.RandomState(17)
            tree = publish_tree(output, [None, None], {'updates': 0}, token)
            names = []
            for update, slot in enumerate((0, 1, 0, 1), 1):
                payload = save_checkpoint(output / 'state', {'frame': slot, 'control': torch.full((1, 1, 3, 4, 5), float(update))},
                                          rng, 0, update, [], token, compression=True)
                name = payload.with_suffix('.json').name
                names.append(name)
                frames = list(tree['frames'])
                frames[slot] = name
                tree = publish_tree(output, frames, {'updates': update}, token)
            manifest = json.loads((output / 'sequence.json').read_text())
            current, previous = (read_tree(output, manifest[name]) for name in ('current', 'previous'))
            self.assertEqual(current['frames'], [names[2], names[3]])
            self.assertEqual(previous['frames'], [names[2], names[1]])
            self.assertEqual(len(list((output / 'state').glob('checkpoint-*.pt'))), 3)
            self.assertFalse((output / 'state' / names[0]).with_suffix('.pt').exists())
            for snapshot in (current, previous):
                for slot, name in enumerate(snapshot['frames']):
                    state = load_checkpoint((output / 'state' / name).with_suffix('.pt'), rng, token)
                    self.assertEqual(state['fields']['frame'], slot)
            self.assertEqual(len((output / 'retention.jsonl').read_text().splitlines()), 1)

    def test_changed_sequence_tree_is_rejected_before_control_load(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            publish_tree(output, [None], {'updates': 0}, {'identity_sha256': 'unit'})
            entry = json.loads((output / 'sequence.json').read_text())['current']
            path = output / entry['path']
            path.write_text(path.read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'changed'):
                read_tree(output, entry)

    def test_octave_control_transfer_keeps_density_scale_and_rescales_xyz_physical_cell_offsets(self):
        control = torch.ones((1, 3, 4, 5, 6), dtype=torch.float64)
        result = resize_control(control, (8, 15, 24), 'displacement')
        expected = torch.tensor([4., 3., 2.], dtype=torch.float64)[None, :, None, None, None].expand_as(result)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        scale = resize_control(control[:, :1] * 1.3, (8, 15, 24), 'density')
        torch.testing.assert_close(scale, torch.full_like(scale, 1.3), rtol=0, atol=3e-16)

    def test_relative_targets_preserve_ratio_and_finest_settings(self):
        camera = {'projection': 'orthographic', 'origin': [.5, .75, 3.25],
                  'target': [.5, .75, .5], 'up': [0., 1., 0.], 'half_width': .56}
        shapes = [(50, 75, 50), (100, 150, 100), (200, 300, 200)]
        stages = octave_objectives(shapes, [1., 1.5, 1.], camera, 2 / 3, 512, 'relative', 'world')
        self.assertEqual([stage['style_size'] for stage in stages], [128, 256, 512])
        self.assertEqual([stage['proxy_resolution_hw'] for stage in stages], [[84, 56], [168, 112], [336, 224]])
        for stage in stages:
            self.assertAlmostEqual(stage['style_size'] / (2 * max(stage['proxy_resolution_hw'])), 512 / 672)
            self.assertAlmostEqual(stage['effective_absorption_per_world_unit'], 20.)
        legacy = octave_objectives(shapes, [1., 1.5, 1.], camera, 2 / 3, 512, 'fixed', 'cell')
        self.assertEqual([stage['style_size'] for stage in legacy], [512, 512, 512])
        self.assertEqual([stage['effective_absorption_per_world_unit'] for stage in legacy], [5., 10., 20.])
        self.assertEqual(stages[-1], legacy[-1])

    def test_world_opacity_matches_independent_discrete_slab_formula(self):
        import math

        camera = {'projection': 'orthographic', 'origin': [.5, .75, 3.25],
                  'target': [.5, .75, .5], 'up': [0., 1., 0.], 'half_width': .56}
        shapes = [(8, 12, 8), (16, 24, 16), (32, 48, 32)]
        stages = octave_objectives(shapes, [1., 1.5, 1.], camera, 2 / 3, 256, 'relative', 'world')
        for shape, stage in zip(shapes, stages):
            density = torch.full((1, 1, *shape), .03)
            density[..., shape[-1] // 2:] = .15
            absorption = stage['absorption_per_minimum_voxel_cell']
            renderer = ENSTRenderer(shape, [1., 1.5, 1.], camera, aspect=2 / 3,
                                    resolution_hw=(24, 16), feature_scale=1, contrast=False, absorption=absorption)
            image = renderer(density)
            observed = float(image[0, 0, 12, 4] / image[0, 0, 12, 12])
            integral = lambda rho: rho * (-math.expm1(-absorption * rho * shape[0])) / math.expm1(absorption * rho)
            self.assertAlmostEqual(observed, integral(.03) / integral(.15), places=6)
            self.assertAlmostEqual(stage['effective_absorption_per_world_unit'], 3.2)

    def test_checkpoint_position_advances_through_each_frame_sweep_and_octave(self):
        self.assertEqual(next_position(0, 0, 0, 3, 2, 2, 1), {'octave': 0, 'iteration': 0, 'index': 1, 'updates': 1})
        self.assertEqual(next_position(0, 0, 2, 3, 2, 2, 3), {'octave': 0, 'iteration': 1, 'index': 0, 'updates': 3})
        self.assertEqual(next_position(0, 1, 2, 3, 2, 2, 6), {'octave': 1, 'iteration': 0, 'index': 0, 'updates': 6, 'finished': False})
        self.assertTrue(next_position(1, 1, 2, 3, 2, 2, 12)['finished'])
