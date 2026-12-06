import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from neural_flow_style.paths import RESOURCE_ROOT
from neural_flow_style.rendering.enst import frustum_grid
from neural_flow_style.rendering.enst_preview import opacity, preview, preview_raster, source_widths
from neural_flow_style.rendering.scene import digest, encode_srgb
from neural_flow_style.rendering.volume_orbit import orbit_camera
from neural_flow_style.rendering.volume_sequence import load_field
from neural_flow_style.workflows.enst import STAGES


def reference_opacity(volume, extent, camera, raster, extinction):
    grid, lengths, mask = frustum_grid(volume.shape[-3:], extent, camera, raster)
    sampled = F.grid_sample(volume, grid, mode='bilinear', align_corners=True, padding_mode='border')
    spacing = min(length / size for length, size in zip(extent, reversed(volume.shape[-3:]), strict=True))
    depth = (sampled * mask * lengths).double().sum(2) * spacing
    return -torch.expm1(-extinction * depth)[0, 0].numpy(), grid.shape[1]


class PreviewViewsTests(unittest.TestCase):
    def test_chunked_opacity_matches_full_enst_frustum_in_world_units(self):
        extent, shape, raster = [1., 1.5, .8], (10, 12, 17), (12, 8)
        rng = torch.Generator().manual_seed(13)
        volume = torch.rand((1, 1, *shape), generator=rng)
        for name in ('smoke-front-volume-v1', 'enst-smoke-perspective-v1'):
            scene = json.loads((RESOURCE_ROOT / 'configs' / f'{name}.json').read_text())
            for yaw, elevation in ((0, 0), (35, 25), (-40, -35), (0, 90)):
                with self.subTest(camera=name, yaw=yaw, elevation=elevation):
                    camera = orbit_camera(scene['camera'], yaw, elevation)
                    expected, samples = reference_opacity(volume, extent, camera, raster, 4.)
                    # Force both the image rows and the depth dimension to split.
                    actual, count = opacity(volume, extent, camera, raster, 4., block_points=19)
                    self.assertEqual(count, samples)
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-7)

    def test_two_depth_slabs_preserve_box_boundaries_and_vacuum(self):
        extent = [1., 1., 1.]
        camera = dict(projection='orthographic', origin=[.5, .5, 3.], target=[.5, .5, .5],
                      up=[0., 1., 0.], half_width=.75)
        # With nine columns, rays lie on both faces and in the exterior vacuum.
        volume = torch.full((1, 1, 16, 16, 16), 2.)
        for width in (4, 9):
            result, count = opacity(volume, extent, camera, (width, width), 3., block_points=2*width)
            x = .5 + (2 * (np.arange(width) + .5) / width - 1) * .75
            inside = (x >= 0.) & (x <= 1.)
            expected = inside[:, None] * inside[None, :] * (1 - np.exp(-6.))
            self.assertEqual(count, 16)
            np.testing.assert_allclose(result, expected, atol=2e-9, rtol=0)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        shape = (8, 12, 8)
        scene = json.loads((RESOURCE_ROOT / 'configs/smoke-front-volume-v1.json').read_text())
        scene['exposure_ev'] = -2.
        self.scene = self.root / 'scene.json'
        self.scene.write_text(json.dumps(scene))
        density = np.zeros(shape, np.float32)
        density[1:5, 3:9, 2:7] = 2.
        fields = {}
        for label, data in [('source', density), ('cnn', density * .25)]:
            path = self.root / f'{label}.npz'
            np.savez(path, density=data[None])
            fields[label] = {'path': path.name, 'sha256': digest(path)}
        self.manifest = self.root / 'films.json'
        self.manifest.write_text(json.dumps({
            'complete': True, 'passed': True, 'frame_count': 2, 'grid_zyx': shape,
            'records': [{'frame': frame, 'fields': fields} for frame in (6, 7)]
        }))

    def test_same_scene_and_native_fields_at_each_ordered_pose(self):
        self.assertEqual(STAGES['preview-views'], 'neural_flow_style.rendering.enst_preview')
        output = self.root / 'out'
        views = [(25., 0.), (25., 35.)]
        report = preview(self.manifest, self.scene, output, frame=7, views=views, width=24)
        self.assertEqual(report, json.loads((output / 'report.json').read_text()))
        self.assertEqual(report['resolution_hw'], [36, 24])
        self.assertEqual(report['frame'], 7)
        self.assertEqual(report['preview_sha256'], digest(output / 'preview.png'))
        self.assertEqual(report['bindings'], {'manifest_sha256': digest(self.manifest), 'scene_sha256': digest(self.scene)})
        self.assertEqual(report['cell_spacing_xyz'], [.125, .125, .125])
        self.assertEqual(list(report['fields']), ['source', 'cnn'])
        scene = json.loads(self.scene.read_text())
        with Image.open(output / 'preview.png') as panel:
            for pose, (yaw, elevation) in zip(report['views'], views, strict=True):
                camera = orbit_camera(scene['camera'], yaw, elevation)
                self.assertEqual(pose['camera'], camera)
                for label, item in report['fields'].items():
                    self.assertEqual(item['sha256'], digest(item['path']))
                    with np.load(item['path']) as archive:
                        volume = torch.from_numpy(archive['density'])[None]
                    linear, count = reference_opacity(volume, scene['extent_xyz'], camera, (36, 24), 7.)
                    self.assertEqual(pose['depth_samples'], count)
                    box = pose['fields'][label]['panel_box_xyxy']
                    actual = np.asarray(panel.crop(box).convert('L'))
                    np.testing.assert_array_equal(actual, encode_srgb(linear, -2.))
                self.assertLess(pose['fields']['cnn']['mean_linear_opacity'], pose['fields']['source']['mean_linear_opacity'])
        with self.assertRaises(FileExistsError):
            preview(self.manifest, self.scene, output, frame=7)

    def test_fails_cleanly_for_stale_fields_bad_poses_and_ambiguous_frame(self):
        output = self.root / 'out'
        for kwargs, error in [({}, 'Choose --frame'), ({'frame': 1}, 'missing'), ({'frame': 6, 'views': [(2, np.nan)]}, 'Finite')]:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, error):
                preview(self.manifest, self.scene, output, **kwargs)
            self.assertFalse(output.exists())
        with patch('neural_flow_style.rendering.enst_preview.write_json', side_effect=OSError('write failed')):
            with self.assertRaisesRegex(OSError, 'write failed'):
                preview(self.manifest, self.scene, output, frame=7)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob('.out.*')), [])
        (self.root / 'cnn.npz').write_bytes(b'other field')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            preview(self.manifest, self.scene, output, frame=6)
        self.assertFalse(output.exists())

    def test_clip_replays_every_native_field_at_the_same_cameras_and_exposure(self):
        # Give the second frame different smoke, retaining the same field order.
        data = json.loads(self.manifest.read_text())
        for label, item in data['records'][-1]['fields'].items():
            with np.load(self.root / item['path']) as archive:
                shifted = np.roll(archive['density'], 2, axis=-1)
            path = self.root / f'{label}-second.npz'
            np.savez(path, density=shifted)
            item.update(path=path.name, sha256=digest(path))
        self.manifest.write_text(json.dumps(data))
        views = [(0., 0.), (90., 35.)]
        output = self.root / 'clip'
        clip = preview(self.manifest, self.scene, output, clip=True, views=views, width=24, fps=12)
        self.assertEqual(clip['frames'], [6, 7])
        self.assertEqual(clip['movie']['preview.png'], digest(output / 'preview.png'))
        with Image.open(output / 'preview.png') as movie:
            self.assertEqual(movie.n_frames, 2)
            for index, record in enumerate(clip['records']):
                movie.seek(index)
                self.assertEqual(movie.info['duration'], (83, 84)[index])
                folder = self.root / str(record['frame'])
                single = preview(self.manifest, self.scene, folder, frame=record['frame'], views=views, width=24)
                self.assertEqual(record['views'], single['views'])
                self.assertEqual(record['fields'], single['fields'])
                with Image.open(folder / 'preview.png') as reference:
                    for pose in record['views']:
                        for info in pose['fields'].values():
                            box = info['panel_box_xyxy']
                            np.testing.assert_array_equal(np.asarray(movie.crop(box)), np.asarray(reference.crop(box)))

    def test_clip_requires_a_sequence_and_publishes_only_if_encoding_finishes(self):
        output = self.root / 'clip'
        for kwargs in ({'frame': 6, 'clip': True}, {'frame': 6, 'fps': 5}, {'clip': True, 'fps': 0}):
            with self.assertRaises(ValueError):
                preview(self.manifest, self.scene, output, **kwargs)
        with patch('neural_flow_style.rendering.media.animation', side_effect=OSError('encode')):
            with self.assertRaisesRegex(OSError, 'encode'):
                preview(self.manifest, self.scene, output, clip=True, width=24)
        data = json.loads(self.manifest.read_text())
        data.update(frame_count=1, records=data['records'][:1])
        self.manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'two frames'):
            preview(self.manifest, self.scene, output, clip=True)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob('.clip.*')), [])

    def test_orbit_reuses_one_frame_and_matches_each_view_in_the_still(self):
        views = [(0., 0.), (45., 15.), (45., 15.), (-90., -35.)]
        still_path, movie_path = self.root / 'still', self.root / 'orbit'
        still = preview(self.manifest, self.scene, still_path, frame=7, views=views, width=24)
        with patch('neural_flow_style.rendering.enst_preview.load_field', wraps=load_field) as load:
            movie = preview(self.manifest, self.scene, movie_path, frame=7, views=views, width=24, orbit=True, fps=12)
        self.assertEqual(load.call_count, len(still['fields']))
        self.assertEqual(movie['frames'], [7] * len(views))
        with Image.open(movie_path / 'preview.png') as sequence, Image.open(still_path / 'preview.png') as sheet:
            for i, (record, original) in enumerate(zip(movie['records'], still['views'], strict=True)):
                sequence.seek(i)
                self.assertEqual(record['fields'], still['fields'])
                pose, = record['views']
                self.assertEqual(pose['camera'], original['camera'])
                for label, field in pose['fields'].items():
                    np.testing.assert_array_equal(np.asarray(sequence.crop(field['panel_box_xyxy'])),
                                                  np.asarray(sheet.crop(original['fields'][label]['panel_box_xyxy'])))
        for extra in ({}, {'clip': True, 'views': views}, {'views': views}):
            with self.assertRaises(ValueError):
                preview(self.manifest, self.scene, self.root / 'invalid', orbit=True, **extra)

    def test_source_widths_at_peak_fractions(self):
        linear = np.array([[.05, .1, 1., .025, .08]])
        self.assertEqual(source_widths(linear), {'0.025': 5, '0.05': 4, '0.1': 1})
        self.assertEqual(source_widths(linear.repeat(2, axis=1))['0.05'], 8)

    def test_native_defaults_and_aspect_preserving_limits(self):
        self.assertEqual(preview_raster((216, 144), None), (216, 144))
        self.assertEqual(preview_raster((576, 384), None), (288, 192))
        self.assertEqual(preview_raster((108, 72), 35), (51, 34))
        with self.assertRaisesRegex(ValueError, 'too large'):
            preview_raster((108, 72), 1000000)
        with self.assertRaisesRegex(ValueError, 'must reach'):
            preview_raster((108, 72), 1)


if __name__ == '__main__':
    unittest.main()
