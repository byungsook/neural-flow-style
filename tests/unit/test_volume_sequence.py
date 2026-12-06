import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest

import numpy as np
from PIL import Image

from neural_flow_style.diagnostics.enst_frame_use import SPLIT_SCOPE, film_result_split
from neural_flow_style.features.export import digest
from neural_flow_style.paths import RESOURCE_ROOT
from neural_flow_style.rendering.volume_orbit import orbit_camera, render as render_orbit, yaw_camera
from neural_flow_style.rendering.volume_sequence import admit_manifest, frame_manifest, load_field


class VolumeSequenceTests(unittest.TestCase):
    def fixture(self, directory):
        path = Path(directory)/'density.npz'
        np.savez_compressed(path, density=np.arange(24, dtype=np.float32).reshape(1, 1, 2, 3, 4))
        manifest = Path(directory)/'inputs.json'
        item = {'path': path.name, 'sha256': digest(path)}
        data = {'passed': True, 'complete': True, 'frame_count': 2, 'grid_zyx': [2, 3, 4],
                'records': [{'frame': index, 'fields': {'source': dict(item)}} for index in (70, 71)]}
        manifest.write_text(json.dumps(data))
        return manifest, data, path

    def test_native_density_orientation_and_values_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, _, _ = self.fixture(directory)
            admitted = admit_manifest(manifest)
            values = load_field(admitted['records'][0]['fields']['source'], admitted['grid_zyx'])
            self.assertTrue(np.array_equal(values, np.arange(24, dtype=np.float32).reshape(2, 3, 4)))

    def test_orbit_frame_keeps_only_its_training_split_and_independent_direct_receipt(self):
        def receipt(folder, name, data):
            path = folder / name
            path.write_text(json.dumps(data))
            return {'path': str(path), 'sha256': digest(path)}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, data, field = self.fixture(root)
            hashes = {row['frame']: digest(field) for row in data['records']}
            inventory = [dict(frame=n, sha256=sha) for n, sha in hashes.items()]
            source = receipt(root, 'cache.json', inventory)
            cache = dict(manifest_sha256=source['sha256'], frames=inventory)
            model = dict(checkpoint_sha256='checkpoint', identity=dict(cache=cache, train_frames=[70], heldout_frames=[71]))
            report = dict(passed=True, cache=cache, saved=inventory, model=model)
            cnn = receipt(root, 'cnn.json', report)
            fits = {}
            for row in data['records']:
                frame = row['frame']
                row['fields'].update(cnn=dict(row['fields']['source']), direct=dict(row['fields']['source']))
                fit = dict(frame=frame, snapshots=[dict(fine_steps=20, sha256=hashes[frame])])
                fits[str(frame)] = dict(receipt(root, f'fit-{frame}.json', fit), fine_steps=20)
            split = film_result_split(report, cnn['sha256'], source['sha256'], hashes, hashes)
            data.update(path_basis='manifest_directory', producer=dict(source=source, cnn=cnn, direct=dict(by_frame=fits)),
                        training_split=dict(scope=SPLIT_SCOPE, results=dict(cnn=split)))
            manifest.write_text(json.dumps(data))
            parent = admit_manifest(manifest)
            shot_file = root / 'shot' / 'inputs.json'
            shot_file.parent.mkdir()
            for row, use in zip(parent['records'], ('training_frame', 'heldout_frame'), strict=True):
                shot = frame_manifest(parent, row, shot_file.parent)
                shot_file.write_text(json.dumps(shot))
                self.assertEqual(admit_manifest(shot_file), frame_manifest(parent, row))
                self.assertFalse(Path(shot['records'][0]['fields']['source']['path']).is_absolute())
                self.assertFalse(Path(shot['producer']['cnn']['path']).is_absolute())
                self.assertEqual(set(shot['producer']['direct']['by_frame']), {str(row['frame'])})
                detail, = shot['training_split']['results']['cnn']['frames']
                self.assertEqual((detail['frame'], detail['evaluation_frame_use']), (row['frame'], use))

            shot['training_split']['results']['cnn']['frames'] = split['frames']
            shot_file.write_text(json.dumps(shot))
            with self.assertRaisesRegex(ValueError, 'training-split evidence'):
                admit_manifest(shot_file)
            shot = frame_manifest(parent, parent['records'][1])
            shot['producer']['direct']['by_frame']['71'] = fits['70']
            shot_file.write_text(json.dumps(shot))
            with self.assertRaisesRegex(ValueError, 'selected frame or snapshot'):
                admit_manifest(shot_file)
            self.assertEqual(frame_manifest(dict(producer={'legacy': None}), {'frame': 0})['producer'], {'legacy': None})

    def test_missing_duplicate_partial_and_inconsistent_field_frames_are_refused(self):
        for change in ('gap', 'duplicate', 'partial', 'fields'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                manifest, data, _ = self.fixture(directory)
                if change == 'gap':data['records'][1]['frame'] = 72
                elif change == 'duplicate':data['records'][1]['frame'] = 70
                elif change == 'partial':data['complete'] = False
                else:data['records'][1]['fields'] = {'different': data['records'][1]['fields']['source']}
                manifest.write_text(json.dumps(data))
                with self.assertRaises(ValueError):admit_manifest(manifest)

    def test_changed_payload_is_refused_before_rendering_and_again_after_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, _, path = self.fixture(directory)
            admitted = admit_manifest(manifest)
            np.savez_compressed(path, density=np.zeros((2, 3, 4), dtype=np.float32))
            with self.assertRaises(ValueError):admit_manifest(manifest)
            with self.assertRaises(ValueError):load_field(admitted['records'][0]['fields']['source'], [2, 3, 4])

    def test_negative_nonfinite_and_wrong_native_layout_are_refused(self):
        for values in (np.full((2, 3, 4), -1, np.float32), np.full((2, 3, 4), np.nan, np.float32),
                       np.zeros((2, 3, 4), np.float64), np.zeros((2, 4, 3), np.float32)):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'bad.npz'
                np.savez_compressed(path, density=values)
                with self.assertRaises(ValueError):load_field({'path': str(path), 'sha256': digest(path)}, [2, 3, 4])

    def test_elevation_offset_transports_distance_inclination_and_roll_after_world_yaw(self):
        target = np.array([.5, .75, 1.])
        direction = np.array([0., .5, np.sqrt(3)/2])
        up = np.array([.5, .75, -np.sqrt(3)/4])
        camera = dict(projection='orthographic', origin=(target+3*direction).tolist(), target=target.tolist(),
                      up=up.tolist(), half_width=.56)
        self.assertEqual(orbit_camera(camera, 90., 0.), yaw_camera(camera, 90.))
        tilted = orbit_camera(camera, 90., 25.)
        expected = np.array([np.cos(np.radians(55)), np.sin(np.radians(55)), 0.])
        np.testing.assert_allclose(np.array(tilted['origin'])-target, 3*expected, atol=1e-12)
        np.testing.assert_allclose(tilted['up'], [-np.sqrt(.75)*expected[1], np.sqrt(.75)*expected[0], -.5], atol=1e-12)
        self.assertEqual(tilted['half_width'], camera['half_width'])
        pole = dict(camera, origin=(target+[0,3,0]).tolist(), up=[0., 0., -1.])
        from_pole = orbit_camera(pole, 0, -20)
        np.testing.assert_allclose(np.array(from_pole['origin'])-target,
                                   3*np.array([0., np.cos(np.radians(20)), np.sin(np.radians(20))]), atol=1e-12)
        with self.assertRaises(ValueError):
            orbit_camera(camera, 1., float('nan'))

    def test_elevated_and_historical_orbit_films_bind_to_the_same_original_scene_and_fields(self):
        def film(args):
            shot = json.loads(args.scene.read_text())
            manifest = admit_manifest(args.manifest)
            frame = manifest['records'][0]
            args.output.mkdir()
            png, exr = args.output/'field.png', args.output/'field.exr'
            Image.new('RGB', (256, 384), (12, 15, 18)).save(png)
            exr.write_bytes(b'fixture linear film')
            payload = dict(png=png.name, png_sha256=digest(png), exr=exr.name, exr_sha256=digest(exr),
                           density_sha256=frame['fields']['source']['sha256'])
            report = dict(complete=True, passed=True, renderer='test', variant='cpu', scene=shot, elapsed_seconds=0.,
                          bindings=dict(manifest_sha256=digest(args.manifest), scene_resource_sha256=digest(args.scene)),
                          quality=dict(width=256,height=384), saved=[dict(frame=frame['frame'], films=dict(source=payload))])
            (args.output/'report.json').write_text(json.dumps(report))
            return report

        with tempfile.TemporaryDirectory() as folder, patch('neural_flow_style.rendering.volume_sequence.render', film):
            base = Path(folder)
            manifest, _, _ = self.fixture(base)
            scene_file = RESOURCE_ROOT/'configs/enst-dark-matter-orbit-v1.json'
            scene = json.loads(scene_file.read_text())
            for elevation in (0., -35.):
                output = base/f'orbit{elevation}'
                args = SimpleNamespace(manifest=manifest, scene=scene_file, output=output, preset='preview', spp=4,
                                       batch_spp=2, density_majorant=25., variant='llvm_ad_rgb', artifact_gib=1.,
                                       orbit_samples=None, yaw_start=21., yaw_end=90.)
                if elevation:
                    args.elevation = elevation
                render_orbit(args)
                path = output/'report.json'
                report = json.loads(path.read_text())
                self.assertEqual(len(report['shots']), 2)
                for i, yaw in enumerate((21., 90.)):
                    shot = report['shots'][i]
                    self.assertEqual(shot['camera'], orbit_camera(scene['camera'], yaw, elevation))
                    self.assertEqual(json.loads((output/f'{i:03d}'/'scene.json').read_text()), dict(scene,camera=shot['camera']))
                    self.assertEqual('elevation' in shot, bool(elevation))
                self.assertEqual('elevation' in report, bool(elevation))


if __name__ == '__main__':
    unittest.main()
