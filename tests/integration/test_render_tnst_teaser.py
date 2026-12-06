from neural_flow_style.paths import RESOURCE_ROOT
from copy import deepcopy
import json
from pathlib import Path
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from neural_flow_style.rendering.scene import (ROOT, digest, encode_srgb, load_inputs, prepare_manifest,
                                read_density, scene_xml, validate_config, write_backdrop, write_volume, volume_storage_bound)


class TeaserTests(unittest.TestCase):
    def test_native_vacuum_blocks_are_sparse_with_identical_volume_payload(self):
        density = np.zeros((64, 64, 64), dtype=np.float32)
        density[20:40, 20:40, 20:40] = np.arange(8000, dtype=np.float32).reshape(20, 20, 20)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'density.vol'
            write_volume(path, density)
            data = path.read_bytes()
            self.assertEqual(len(data), 48 + density.nbytes)
            self.assertEqual(data[48:], density.astype('<f4').tobytes())
            self.assertLess(path.stat().st_blocks * 512, path.stat().st_size // 2)
            self.assertLessEqual(path.stat().st_blocks * 512, volume_storage_bound(density))

    def setUp(self):
        self.config = json.loads((RESOURCE_ROOT / 'configs/tnst-teaser-production-v1.json').read_text())

    def test_layout_converts_internal_y_to_world_once(self):
        values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'density.npz'
            np.savez(path, density=values[None, None], x=values[:, ::-1])
            internal = read_density(path, 'density', 'tnst')
            public = read_density(path, 'x', 'public')
            np.testing.assert_array_equal(internal, public)
            np.testing.assert_array_equal(internal, values[:, ::-1])

    def test_invalid_density_is_rejected_without_clamping(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'density.npy'
            valid = np.ones((2, 3, 4), dtype=np.float32)
            for values in (-valid, valid*0, valid.astype(np.float64), valid*np.inf, valid[None].repeat(2, 0)):
                np.save(path, values)
                with self.assertRaises(ValueError):
                    read_density(path, None, 'world')
            np.save(path, valid)
            with self.assertRaises(ValueError):
                read_density(path, None, 'guess')
            with self.assertRaises(ValueError):
                read_density(path, 'density', 'world')

    def test_volume_header_and_xyz_dimensions_and_payload(self):
        values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'density.vol'
            write_volume(path, values)
            binary = path.read_bytes()
            self.assertEqual(binary[:4], b'VOL\x03')
            self.assertEqual(struct.unpack('<5i6f', binary[4:48]), (1, 4, 3, 2, 1, 0, 0, 0, 1, 1, 1))
            np.testing.assert_array_equal(np.frombuffer(binary[48:], '<f4').reshape(2, 3, 4), values)
            with self.assertRaises(FileExistsError):
                write_volume(path, values)

    def test_xml_has_portable_volume_fixed_camera_and_physics(self):
        preview = ET.fromstring(scene_xml(self.config, 'preview', 2.0))
        production = ET.fromstring(scene_xml(self.config, 'production', 2.0))
        self.assertEqual(preview.find('integrator').attrib['type'], 'volpath')
        self.assertEqual(preview.find('.//volume/string[@name="filename"]').attrib['value'], 'density.vol')
        for path in ('sensor/transform', 'shape/medium', 'shape/transform'):
            self.assertEqual(ET.tostring(preview.find(path)), ET.tostring(production.find(path)))
        self.assertEqual(production.find('.//film/integer[@name="width"]').attrib['value'], '600')
        self.assertEqual(production.find('.//sampler/integer').attrib['value'], '2048')
        self.assertEqual(len(preview.findall('shape/emitter')), 2)

    def test_config_rejects_invalid_values(self):
        for mutate in (
            lambda config: config['medium'].update(hg=1),
            lambda config: config['medium'].update(extinction_scale=float('nan')),
            lambda config: config.update(exposure_ev=float('inf')),
            lambda config: config['camera'].update(target=config['camera']['origin']),
            lambda config: config['presets']['preview'].update(spp=7),
            lambda config: config.update(seed=-1),
            lambda config: config['integrator'].update(type='prbvolpath'),
            lambda config: config['lights'][0].update(radiance_rgb=[-1, 0, 0]),
        ):
            config = deepcopy(self.config)
            mutate(config)
            with self.assertRaises(ValueError):
                validate_config(config, 'preview')

    def test_orthographic_camera_rejects_invalid_projection_or_extent(self):
        original = json.loads((RESOURCE_ROOT / 'configs/lnst-smoke-front-volume-v1.json').read_text())
        for change in (dict(projection='unknown'), dict(half_width=0),
                       dict(half_width=-1), dict(half_width=float('nan')),
                       dict(half_width=float('inf'))):
            config = deepcopy(original)
            config['camera'].update(change)
            with self.assertRaises(ValueError):
                validate_config(config, 'preview')

    def test_studio_scene_preserves_shared_camera_medium_and_backdrop(self):
        config = json.loads((RESOURCE_ROOT / 'configs/tnst-teaser-studio-v2.json').read_text())
        preview = ET.fromstring(scene_xml(config, 'preview', 2.0))
        production = ET.fromstring(scene_xml(config, 'production', 2.0))
        for path in ('sensor/transform', 'shape/medium', 'shape/transform', 'shape[@type="ply"]'):
            self.assertEqual(ET.tostring(preview.find(path)), ET.tostring(production.find(path)))
        self.assertEqual(preview.find('shape[@type="ply"]/string').attrib['value'], 'backdrop.ply')
        self.assertEqual(preview.find('shape[@type="ply"]/bsdf').attrib['type'], 'roughplastic')
        self.assertEqual(len(preview.findall('shape/emitter')), 3)
        self.assertIsNone(ET.fromstring(scene_xml(self.config, 'preview', 2.0)).find('shape[@type="ply"]'))

    def test_backdrop_has_smooth_normals_and_correct_winding(self):
        config = json.loads((RESOURCE_ROOT / 'configs/tnst-teaser-studio-v2.json').read_text())['backdrop']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'backdrop.ply'
            write_backdrop(path, config)
            lines = path.read_text().split('end_header\n')[1].splitlines()
            vertex_count = 2*(config['segments']+3)
            vertices = np.array([[float(value) for value in line.split()] for line in lines[:vertex_count]])
            faces = np.array([[int(value) for value in line.split()[1:]] for line in lines[vertex_count:]])
            self.assertEqual(len(faces), 2*(config['segments']+2))
            np.testing.assert_allclose(np.linalg.norm(vertices[:, 3:], axis=1), 1.0, atol=1e-8)
            self.assertAlmostEqual(vertices[:, 1].min(), config['floor_y'])
            for face in faces:
                triangle = vertices[face]
                normal = np.cross(triangle[1, :3]-triangle[0, :3], triangle[2, :3]-triangle[0, :3])
                self.assertGreater(float(np.dot(normal, triangle[:, 3:].mean(axis=0))), 0)
            with self.assertRaises(FileExistsError):
                write_backdrop(path, config)

    def test_studio_rejects_invalid_backdrop_before_rendering(self):
        original = json.loads((RESOURCE_ROOT / 'configs/tnst-teaser-studio-v2.json').read_text())
        for change in (dict(radius=0), dict(segments=3), dict(segments=True), dict(floor_y=.1),
                       dict(wall_height=1), dict(front_z=-3), dict(half_width=float('nan')),
                       dict(reflectance_rgb=[1.1, 0, 0]), dict(roughness=0)):
            config = deepcopy(original)
            config['backdrop'].update(change)
            with self.assertRaises(ValueError):
                validate_config(config, 'preview')

    def test_disney_teaser_keeps_camera_lighting_and_physics_fixed(self):
        config = json.loads((RESOURCE_ROOT / 'configs/tnst-teaser-disney-volume-v1.json').read_text())
        preview = ET.fromstring(scene_xml(config, 'preview', 2.0))
        production = ET.fromstring(scene_xml(config, 'production', 2.0))
        for path in ('sensor/transform', 'shape/medium', 'shape/transform',
                     'shape[@type="ply"]', 'emitter'):
            self.assertEqual(ET.tostring(preview.find(path)), ET.tostring(production.find(path)))
        self.assertEqual([ET.tostring(shape) for shape in preview.findall('shape[@id]')],
                         [ET.tostring(shape) for shape in production.findall('shape[@id]')])
        self.assertEqual(preview.find('.//volume/float[@name="max_value"]').attrib['value'], '2.0')
        self.assertEqual(config['reference']['figure'], 1)
        self.assertIn('adaptation', config['reference']['scope'])
        self.assertEqual(config['extent_xyz'], self.config['extent_xyz'])

    def test_disney_teaser_uses_colored_lights_not_colored_density(self):
        config = json.loads((RESOURCE_ROOT / 'configs/tnst-teaser-disney-volume-v1.json').read_text())
        lights = {light['name']: light['radiance_rgb'] for light in config['lights']}
        self.assertGreater(lights['cyan_key'][2], lights['cyan_key'][0])
        self.assertGreater(lights['rose_rim'][0], lights['rose_rim'][1])
        self.assertIsInstance(config['medium']['albedo'], (int, float))
        self.assertEqual(config['integrator']['type'], 'volpath')
        for preset in config['presets']:
            validate_config(config, preset)

    def test_highres_changes_only_film_and_sample_settings(self):
        config = json.loads((RESOURCE_ROOT / 'configs/tnst-teaser-disney-volume-v1.json').read_text())
        production = ET.fromstring(scene_xml(config, 'production', 2.0))
        highres = ET.fromstring(scene_xml(config, 'highres', 2.0))
        self.assertEqual(highres.find('.//film/integer[@name="width"]').attrib['value'], '1280')
        self.assertEqual(highres.find('.//film/integer[@name="height"]').attrib['value'], '1600')
        self.assertEqual(highres.find('.//sampler/integer').attrib['value'], '4096')
        for scene in (production, highres):
            for path in ('.//film/integer[@name="width"]', './/film/integer[@name="height"]',
                         './/sampler/integer'):
                scene.find(path).set('value', 'same')
        self.assertEqual(ET.tostring(production), ET.tostring(highres))
        with self.assertRaises(ValueError):
            validate_config(self.config, 'highres')

    def test_srgb_preserves_shared_exposure_not_per_image_normalization(self):
        values = np.array([0, .0031308, .18, 1, 2], dtype=np.float32)
        np.testing.assert_array_equal(encode_srgb(values, 0), [0, 10, 118, 255, 255])
        self.assertLess(int(encode_srgb(values, -1)[2]), 118)
        with self.assertRaises(ValueError):
            encode_srgb(-values, 0)

    def test_manifest_hashes_paths_labels_and_shapes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root/'density.npy', np.ones((2, 3, 4), dtype=np.float32))
            record = dict(label='net', path='density.npy', layout='world', sha256=digest(root/'density.npy'))
            manifest = root/'manifest.json'
            manifest.write_text(json.dumps(dict(schema_version=1, inputs=[record])))
            loaded = load_inputs(manifest)
            self.assertEqual(loaded[0]['shape_zyx'], [2, 3, 4])
            for inputs in ([record, record], [{**record, 'label': '../bad'}], [{**record, 'sha256': '0'*64}]):
                manifest.write_text(json.dumps(dict(schema_version=1, inputs=inputs)))
                with self.assertRaises(ValueError):
                    load_inputs(manifest)

    def test_prepare_binds_completed_trial_and_refuses_stale_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root/'trial/run'
            run.mkdir(parents=True)
            np.savez(run/'frame-070.npz', density=np.ones((1, 1, 2, 3, 4), dtype=np.float32))
            np.savez(root/'source.npz', density=np.ones((1, 2, 3, 4), dtype=np.float32))
            report = dict(complete=True, passed=True, profile='explicit-test', example={'name': 'net'},
                          evaluation=[dict(frame=70, path='frame-070.npz', sha256=digest(run/'frame-070.npz'))])
            (run/'report.json').write_text(json.dumps(report))
            prepare_manifest(root/'trial', root/'source.npz', 70, root/'manifest.json')
            self.assertEqual([record['label'] for record in load_inputs(root/'manifest.json')], ['source', 'net'])
            with self.assertRaises(FileExistsError):
                prepare_manifest(root/'trial', root/'source.npz', 70, root/'manifest.json')
            report['evaluation'][0]['sha256'] = '0'*64
            (run/'report.json').write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                prepare_manifest(root/'trial', root/'source.npz', 70, root/'invalid.json')

    def test_presentation_uses_reviewed_mapping_and_explicit_proxy_formula(self):
        from neural_flow_style.presentation.render import preview

        config = json.loads((RESOURCE_ROOT / 'configs/tnst-presentation-v1.json').read_text())
        self.assertEqual(set(config['display_extinction']), {'square', 'cloud', 'flower', 'fluffy', 'ribbon'})
        self.assertTrue(all(value == .01 for value in config['display_extinction'].values()))
        self.assertEqual(config['default_extinction'], .1)
        world = np.arange(24, dtype=np.float32).reshape(2, 3, 4)/24
        front = world[::-1, ::-1]
        expected = (front*np.exp(-np.cumsum(front, axis=0)*.01)).sum(axis=0)
        np.testing.assert_array_equal(preview(world, .01), expected/expected.max())
        with self.assertRaises(ValueError):
            preview(world, 0)

    def test_presentation_export_is_display_only_and_preserves_inputs(self):
        from neural_flow_style.presentation.render import export

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'density.npy'
            density = np.arange(24, dtype=np.float32).reshape(2, 3, 4)/24
            np.save(path, density)
            original_hash = digest(path)
            manifest = root/'manifest.json'
            records = [dict(label=label, path=str(path), layout='world', sha256=original_hash)
                       for label in ('net', 'flower')]
            manifest.write_text(json.dumps(dict(schema_version=1, inputs=records)))
            output = root/'output'
            output.mkdir()
            report = export(manifest, RESOURCE_ROOT / 'configs/tnst-presentation-v1.json', output)
            self.assertTrue(report['passed'])
            self.assertFalse(report['optimization_executed'])
            self.assertEqual([frame['display_extinction'] for frame in report['frames']], [.1, .01])
            self.assertEqual(digest(path), original_hash)

    def test_presentation_rejects_contact_sheet_label_before_writing_images(self):
        from neural_flow_style.presentation.render import export

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'density.npy'
            np.save(path, np.ones((2, 3, 4), dtype=np.float32))
            manifest = root/'manifest.json'
            records = [dict(label=label, path=str(path), layout='world', sha256=digest(path))
                       for label in ('net', 'comparison')]
            manifest.write_text(json.dumps(dict(schema_version=1, inputs=records)))
            output = root/'output'
            output.mkdir()
            with self.assertRaisesRegex(ValueError, 'reserved'):
                export(manifest, RESOURCE_ROOT / 'configs/tnst-presentation-v1.json', output)
            self.assertEqual(list(output.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
