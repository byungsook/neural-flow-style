"""Unit tests for shared runtime/worker helpers, status discovery, media and split test suites."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from PIL import Image

from neural_flow_style.paths import ROOT
from neural_flow_style.rendering.media import animation, gif_durations
from neural_flow_style.rendering.volume_orbit import fixed_scale_orbit_camera, orbit_camera
from neural_flow_style.runtime.execution import (
    GIB,
    MIB,
    admit_output_dir,
    digest,
    launch_worker,
    storage_admit,
)
from neural_flow_style.runtime.status import status
from neural_flow_style.validation.tests import load_modules


class RuntimeExecutionTests(unittest.TestCase):
    def test_streaming_digest_matches_feature_export(self):
        from neural_flow_style.features.export import digest as export_digest
        from neural_flow_style.rendering.scene import digest as scene_digest

        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'blob.bin'
            target.write_bytes(b'neural-flow-style-shared-digest' * 128)
            expected = export_digest(target)
            self.assertEqual(digest(target), expected)
            self.assertEqual(scene_digest(target), expected)

    def test_storage_admit_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'payload.bin').write_bytes(b'x' * 16)
            receipt = storage_admit(root, additional=4, cap=64)
            self.assertEqual(receipt['artifact_bytes'], 16)
            with self.assertRaises(RuntimeError):
                storage_admit(root, additional=64, cap=64)
            with self.assertRaises(ValueError):
                storage_admit(root, reserve=GIB)
            self.assertEqual(MIB * 1024, GIB)

    def test_admit_output_dir_enforces_workspace_outputs(self):
        valid = ROOT / 'outputs' / 'unit-check-example'
        self.assertEqual(admit_output_dir(valid), valid.resolve())
        with self.assertRaises(ValueError):
            admit_output_dir(ROOT / 'outputs')
        with self.assertRaises(ValueError):
            admit_output_dir(ROOT / 'src')

    def test_launch_worker_sets_workspace_root_and_pythonpath(self):
        fake_receipt = {
            'unit': 'test.service',
            'exit_code': 0,
            'reaped': True,
            'active_after_cleanup': 0,
            'cleanup_errors': [],
            'last_properties': {'InvocationID': 'test-invocation'},
        }
        with tempfile.TemporaryDirectory() as folder:
            owner = Path(folder) / 'job-owner'
            with mock.patch('neural_flow_style.runtime.linux.run_job', return_value=fake_receipt) as mocked:
                result = launch_worker(
                    ['/usr/bin/python3', '-m', 'example.worker'],
                    owner,
                    timeout=60,
                    cpu_cores=4,
                    env_extra={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
                )
            self.assertEqual(result, fake_receipt)
            self.assertEqual(json.loads((owner / 'owner.json').read_text()), fake_receipt)
            command, log_path = mocked.call_args.args[:2]
            kwargs = mocked.call_args.kwargs
            self.assertEqual(command[0], '/usr/bin/env')
            self.assertTrue(any(item.startswith('PYTHONPATH=') for item in command))
            self.assertIn(f'NFS_WORKSPACE={ROOT}', command)
            self.assertIn('OMP_NUM_THREADS=8', command)
            self.assertIn('CUBLAS_WORKSPACE_CONFIG=:4096:8', command)
            self.assertEqual(log_path, owner / 'run.log')
            self.assertEqual(kwargs['cwd'], ROOT)
            self.assertEqual(kwargs['cpu_cores'], 4)

    def test_status_discovers_nested_and_sibling_owner_receipts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = root / 'run'
            run.mkdir()
            (run / 'owner.json').write_text(json.dumps({'exit_code': 0}))
            sibling = root / 'run-owner'
            sibling.mkdir()
            (sibling / 'owner.json').write_text(json.dumps({'exit_code': 0}))
            siblings = root / 'run-owners'
            siblings.mkdir()
            (siblings / '1234.json').write_text(json.dumps({'exit_code': 0}))

            found = status(run)
            paths = {Path(entry['path']) for entry in found['owners']}
            self.assertEqual(paths, {run / 'owner.json', sibling / 'owner.json', siblings / '1234.json'})

    def test_shared_media_and_fixed_scale_orbit_alias(self):
        self.assertIs(fixed_scale_orbit_camera, orbit_camera)
        self.assertEqual(sum(gif_durations(120)), 4000)
        with tempfile.TemporaryDirectory() as folder:
            frames = [Image.new('RGB', (4, 4), (i * 20, 10, 30)) for i in range(3)]
            target = Path(folder) / 'clip.png'
            hashes = animation(frames, target, 10, None)
            self.assertEqual(hashes, {'clip.png': digest(target)})

    def test_split_test_manifests_are_disjoint_and_complete(self):
        supported = load_modules(suite='supported')
        enst = load_modules(suite='enst')
        combined = load_modules(suite='all')
        self.assertTrue(supported)
        self.assertTrue(enst)
        self.assertFalse(set(supported) & set(enst))
        self.assertEqual(combined, [*supported, *enst])
        self.assertFalse(any(name.startswith('tests.unit.test_enst') for name in supported))
        self.assertTrue(all(name.startswith('tests.unit.test_enst') for name in enst))
        self.assertIn('tests.unit.test_enst_fig11_density_cnn', enst)
        self.assertIn('tests.unit.test_enst_inference', enst)
