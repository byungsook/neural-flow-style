import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from neural_flow_style.data.billowy_trajectory import BillowyTrajectory
from neural_flow_style.features.export import digest
from neural_flow_style.reproductions.enst_billowy_native_samples import sample_spans, verify_timeline


class BillowySampleTests(unittest.TestCase):
    def test_paper_grid_preserves_original_source_code_outside_the_geometry(self):
        from neural_flow_style.reproductions import enst_billowy_paper_grid as paper

        staged = paper.programs()
        original_scene = (paper.RESOURCE / paper.SCENE).read_bytes()
        self.assertEqual(staged[paper.SCENE].replace(b'ny=250;', b'ny=nx*3//2;'), original_scene)
        self.assertEqual(paper.SHAPE, (175, 250, 175))
        original_observer = Path(paper.native.__file__).read_bytes()
        restored = staged[paper.OBSERVER].replace(b'args.resolution, 250, args.resolution',
                                                  b'args.resolution, args.resolution * 3 // 2, args.resolution')
        restored = restored.replace(b'choices=(175,), default=175', b'choices=(8, 64), default=64')
        restored = restored.replace(b"str(Path(__file__).with_name('enst_large_puff_scene_v2.py'))",
                                    b"str(RESOURCE / 'enst_large_puff_scene_v2.py')")
        self.assertEqual(restored, original_observer)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name, data in staged.items():
                (directory / name).write_bytes(data)
            self.assertEqual(paper.numerical_sources(directory), paper.numerical_sources())
            with (directory / paper.SCENE).open('ab') as stream:
                stream.write(b'\n')
            with self.assertRaisesRegex(ValueError, 'changed during capture'):
                paper.numerical_sources(directory)

    def test_preserves_all_real_substeps_and_rejects_shifted_timestamps(self):
        steps = [.125] * 4
        history = {'complete': True, 'passed': True, 'burn_steps': 1, 'saved_frames': 1,
                   'history': [{'simulation_step': i, 'substeps': [{'dt': v} for v in steps]}
                               for i in range(2)]}
        capture = {'observed_dt': [steps, [.125], [.125, .125], [.125]],
                   'samples': [{'macro': macro, 'first_substep': start, 'stop_substep': stop, 'time': t}
                               for macro, start, stop, t in (
                                   (0, 0, 4, 0.), (1, 0, 1, .5), (1, 1, 3, .625), (1, 3, 4, .875))]}
        self.assertEqual(verify_timeline(capture, history, 1, 3), [.5, .125, .25, .125])
        capture['samples'][2]['time'] = 2 / 3
        with self.assertRaisesRegex(ValueError, 'actual solver interval'):
            verify_timeline(capture, history, 1, 3)
        with self.assertRaisesRegex(ValueError, 'half-unit macro'):
            sample_spans([.1, .2], 3)

    def test_velocity_packet_must_match_the_duration_of_this_frame(self):
        with TemporaryDirectory() as tmp:
            packet = Path(tmp) / '000.npz'
            np.savez(packet, mac=np.zeros((2, 8, 12, 8, 3), dtype='f4'), dt=np.array([.125, .125]))
            obj = BillowyTrajectory.__new__(BillowyTrajectory)
            obj.velocity_paths = {0: packet}
            obj.timesteps = [[.125, .125]]
            obj.read_velocities = set()
            obj.cache = type('Cache', (), {'shape_zyx': (8, 12, 8),
                                          'entries': {0: {'velocity_sha256': digest(packet)}}})()
            obj.interval_durations = [.25]
            _, dt = obj.load_mac(0)
            np.testing.assert_array_equal(dt, [.125, .125])
            obj.interval_durations = [.5]
            with self.assertRaisesRegex(ValueError, 'Invalid billowy MAC'):
                obj.load_mac(0)


class ParticleSegmentTests(unittest.TestCase):
    def test_predecessor_requires_exact_live_state_and_birth_cursor(self):
        from unittest.mock import patch
        from neural_flow_style.simulation import resimulation_chunks as chunks

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'cache').mkdir()
            chunks.publish(root / 'plan.json', {})
            chunks.publish(chunks.accepted(root, 0), {})
            ids = np.arange(3, dtype=np.int64)
            positions = np.arange(9, dtype=np.float32).reshape(3, 3) / 10
            boundary = chunks.state_identity(2, positions, ids, 3)
            archive = root / 'cache' / 'frame-002.npz'
            np.savez(archive, positions=positions, ids=ids)
            manifest = {'simulation': {'eulerian': {}}, 'frames': [
                {'frame': 2, 'path': archive.name, 'sha256': digest(archive)}]}
            report = {'boundary': boundary, 'plan_sha256': digest(root / 'plan.json')}
            config = {'chunk_frames': 3, 'origin': {}}
            with patch.object(chunks, 'segment', return_value=(root, report, manifest)):
                state, _ = chunks.load_boundary(root, 3, config)
                np.testing.assert_array_equal(state['positions'], positions)
                self.assertEqual(state['next_id'], 3)
                boundary['next_id'] += 1
                with self.assertRaisesRegex(ValueError, 'birth IDs'):
                    chunks.load_boundary(root, 3, config)
                boundary['next_id'] -= 1
                positions[0, 0] = .2
                np.savez(archive, positions=positions, ids=ids)
                manifest['frames'][-1]['sha256'] = digest(archive)
                with self.assertRaisesRegex(ValueError, 'live solver boundary'):
                    chunks.load_boundary(root, 3, config)

    def test_uninterrupted_and_restored_pressure_solve_match_on_cpu(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from neural_flow_style.simulation import resimulation, resimulation_chunks as chunks
        from neural_flow_style.particles.cache import read_cache

        shape = (4, 6, 4)
        field = np.zeros((1, *shape), np.float32)
        field[:, 1:3, 2:5, 1:3] = 1.
        velocity = np.full((1, *shape, 3), .01, dtype=np.float32)
        source = SimpleNamespace(
            identity={'fixture': True}, verify=lambda: None,
            cache=SimpleNamespace(shape_zyx=shape, frames=tuple(range(4)), load=lambda _: field,
                                  entries=[dict(sha256=str(i), velocity_sha256=str(-i)) for i in range(4)]),
            load_mac=lambda _: (velocity, [.125]))
        controls = dict(generation=Path('.'), generation_kind='billowy', steps=2, lr=.0005, kernels=2,
                        threshold=.01, kernel_scale=2., device='cpu', artifact_mib=16)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with TemporaryDirectory() as tmp, patch.object(resimulation, 'BillowyTrajectory', return_value=source):
            root = Path(tmp)
            for name in ('all', 'first', 'second'):
                (root / name).mkdir()
            def run(name, start, frames, state=None, boundary=None):
                args = SimpleNamespace(frame_start=start, frames=frames, **controls)
                return resimulation.execute(args, root / name, initial_state=state, boundary=boundary)

            whole = run('all', 0, 4)
            boundary = {}
            first = run('first', 0, 2, boundary=boundary)
            _, prefix = read_cache(root / 'first/cache')
            last = prefix[-1]
            self.assertEqual(boundary, chunks.state_identity(1, last['positions'], last['ids'], len(last['ids'])))
            second = run('second', 2, 2, state={**last, 'next_id': boundary['next_id']})
            self.assertEqual(whole['history'], first['history'] + second['history'])
            whole_cache, _ = read_cache(root / 'all/cache')
            first_cache, _ = read_cache(root / 'first/cache')
            second_cache, _ = read_cache(root / 'second/cache')
            self.assertEqual([r['sha256'] for r in whole_cache['frames']],
                             [r['sha256'] for r in first_cache['frames'] + second_cache['frames']])
