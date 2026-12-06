import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.enst_mitsuba import configuration
from neural_flow_style.rendering.enst_film_inputs import prepare
from neural_flow_style.rendering.enst_final import gif_durations, load_result, load_source, result_inputs
from neural_flow_style.rendering.volume_sequence import admit_manifest, load_field


class ENSTFinalInputsTests(unittest.TestCase):
    def test_real_gif_encoder_preserves_120_frames_and_four_seconds(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'sequence.gif'
            frames = [Image.new('RGB', (2, 2), (index, 40, 90)) for index in range(120)]
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=gif_durations(120), loop=0)
            with Image.open(path) as image:
                self.assertEqual(image.n_frames, 120)
                elapsed = 0
                for index in range(image.n_frames):
                    image.seek(index)
                    elapsed += image.info['duration']
                    self.assertEqual(image.convert('RGB').getpixel((0, 0)), (index, 40, 90))
                self.assertEqual(elapsed, 4000)

    def test_quantized_animation_boundaries_stay_within_half_a_centisecond(self):
        elapsed = 0
        for index, duration in enumerate(gif_durations(200), 1):
            self.assertIn(duration, (30, 40))
            elapsed += duration
            self.assertLessEqual(abs(elapsed - index * 1000 / 30), 5)
        for count in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):gif_durations(count)

    @staticmethod
    def inputs(root, *, source_value=.1, extras=None):
        cache_dir, result_dir = root / 'source', root / 'result'
        cache_dir.mkdir(); result_dir.mkdir()
        rows = []
        for frame in range(4):
            path = cache_dir / f'{frame:03d}.npz'
            np.savez_compressed(path, density=np.full((1, 4, 5, 6), source_value, np.float32), **(extras or {}))
            rows.append({'frame': frame, 'path': path.name, 'sha256': digest(path)})
        (cache_dir / 'manifest.json').write_text(json.dumps({'schema_version': 1, 'complete': True, 'grid_xyz': [6, 5, 4],
                                                          'frame_start': 0, 'frame_count': 4, 'saved': rows}))
        cache = DensityFrames(cache_dir)
        path = result_dir / '000.npz'
        np.savez_compressed(path, density=np.full((1, 4, 5, 6), .2, np.float32))
        manifest = {'complete': True, 'grid_xyz': [6, 5, 4], 'frame_count': 1, 'cache': cache.identity,
                    'saved': [{'frame': 0, 'path': path.name, 'sha256': digest(path)}]}
        return cache, result_dir / 'manifest.json', manifest

    def test_native_result_binding_and_input_readback(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache, path, manifest = self.inputs(Path(temporary))
            path.write_text(json.dumps(manifest))
            records = result_inputs(path, cache)
            density = load_result(records[0], cache.shape_zyx)
            self.assertEqual(tuple(density.shape), (1, 1, 4, 5, 6))
            self.assertTrue(np.array_equal(density.numpy(), np.full((1, 1, 4, 5, 6), .2, np.float32)))

    def test_physical_films_keep_raw_values_and_admit_different_predictor_divisors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache, path, manifest = self.inputs(root, source_value=2.5, extras={'velocity': np.zeros(3)})
            manifest['cache'] = {**cache.identity, 'normalization': 4.0}
            manifest['density_units'] = 'source_cache'
            path.write_text(json.dumps(manifest))
            output = root / 'films.json'
            prepare(SimpleNamespace(cache=cache.directory, start=0, frames=1,
                                    inputs=[('prediction', str(path))], output=output))
            films = json.loads(output.read_text())['records'][0]['fields']
            self.assertEqual(Path(films['source']['path']), cache.paths[0])
            self.assertEqual(films['source']['sha256'], cache.entries[0]['sha256'])
            self.assertEqual(films['prediction']['sha256'], manifest['saved'][0]['sha256'])
            bound_cache = DensityFrames(cache.directory, normalization=4.0)
            self.assertEqual(float(bound_cache.load(0).max()), .625)
            self.assertEqual(float(load_source(bound_cache, 0).max()), 2.5)
            with self.assertRaisesRegex(ValueError, 'identities differ'):
                result_inputs(path, cache)

    def test_relative_films_survive_moving_the_whole_shot_and_reject_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shot = root / 'original'
            shot.mkdir()
            cache, path, manifest = self.inputs(shot)
            path.write_text(json.dumps(manifest))
            output = shot / 'manifests' / 'films.json'
            output.parent.mkdir()
            prepare(SimpleNamespace(cache=cache.directory, start=0, frames=1,
                                    inputs=[('cnn', path)], output=output, relative_paths=True))
            recorded = json.loads(output.read_text())
            self.assertEqual(recorded['path_basis'], 'manifest_directory')
            for key, directory in [('source', 'source'), ('cnn', 'result')]:
                self.assertEqual(recorded['producer'][key]['path'], f'../{directory}/manifest.json')
                self.assertEqual(recorded['records'][0]['fields'][key]['path'], f'../{directory}/000.npz')

            relocated = root / 'renamed shot'
            shot.rename(relocated)
            films = relocated / 'manifests' / 'films.json'
            admitted = admit_manifest(films)
            for label, directory, value in [('source', 'source', .1), ('cnn', 'result', .2)]:
                self.assertEqual(Path(admitted['producer'][label]['path']), relocated / directory / 'manifest.json')
                field = admitted['records'][0]['fields'][label]
                self.assertEqual(Path(field['path']), relocated / directory / '000.npz')
                np.testing.assert_array_equal(load_field(field, admitted['grid_zyx']),
                                              np.full((4, 5, 6), value, np.float32))

            # Even an intact copy at the original location must not hide a change to the moved shot.
            shutil.copytree(relocated, shot)
            for relative, message in [('result/manifest.json', 'Producer receipt'), ('source/000.npz', 'Native field')]:
                artifact = relocated / relative
                before = artifact.read_bytes()
                artifact.write_bytes(before + b'changed')
                with self.assertRaisesRegex(ValueError, message):
                    admit_manifest(films)
                artifact.write_bytes(before)

    def test_optional_film_split_binds_selected_sources_and_reports_all_byte_matches(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache, path, report = self.inputs(root)
            # Give the middle two frames distinct contents and request only those.
            source = json.loads(cache.manifest.read_text())
            field = cache.paths[2]
            np.savez_compressed(field, density=np.full((1, 4, 5, 6), .3, np.float32))
            source['saved'][2]['sha256'] = digest(field)
            cache.manifest.write_text(json.dumps(source))
            cache = DensityFrames(cache.directory)
            h1, h2 = (cache.entries[i]['sha256'] for i in (1, 2))
            report.update(cache=cache.identity, frame_count=2, saved=[
                dict(report['saved'][0], frame=i) for i in (1, 2)])
            split = dict(cache=cache.identity, train_frames=[0, 1], heldout_frames=[2, 3])
            foreign = dict(cache={'manifest_sha256': 'older-cache', 'frames': [
                dict(frame=12, sha256=h1), dict(frame=14, sha256=h1), dict(frame=21, sha256='other')]},
                           train_frames=[12, 21], heldout_frames=[14])
            bindings = []
            for label, identity in [('native', split), ('foreign', foreign), ('legacy', {})]:
                producer = path.with_name(label + '.json')
                producer.write_text(json.dumps(dict(report, model=dict(identity=identity, checkpoint_sha256=label))))
                bindings.append((label, producer))
            args = SimpleNamespace(cache=cache.directory, start=1, frames=2, inputs=bindings,
                                   output=root / 'old.json', relative_paths=True)
            prepare(args)
            original = json.loads(args.output.read_text())
            self.assertNotIn('training_split', original)
            args.output, args.show_training_split = root / 'annotated.json', True
            prepare(args)
            annotated = json.loads(args.output.read_text())
            split_report = annotated.pop('training_split')
            self.assertEqual(annotated, original)
            self.assertEqual(admit_manifest(args.output)['training_split'], split_report)
            models = split_report['results']
            native, foreign, legacy = (models[name] for name in ('native', 'foreign', 'legacy'))
            self.assertEqual(native['export_sha256'], annotated['producer']['native']['sha256'])
            self.assertEqual(native['checkpoint_sha256'], 'native')
            self.assertEqual(native['cache_relationship'], 'same_training_cache')
            self.assertEqual([r['frame'] for r in native['frames']], [1, 2])
            self.assertEqual([r['evaluation_frame_use'] for r in native['frames']], ['training_frame', 'heldout_frame'])
            self.assertEqual(native['frames'][0]['exact_source_file_matches'], {'training': [0, 1], 'heldout': [3]})
            self.assertEqual(foreign['cache_relationship'], 'different_cache')
            self.assertEqual(foreign['frames'][0]['exact_source_file_matches'], {'training': [12], 'heldout': [14]})
            self.assertEqual(foreign['frames'][0]['evaluation_frame_use'], 'matches_training_frame')
            self.assertEqual(foreign['frames'][1]['evaluation_frame_use'], 'different_cache')
            self.assertEqual(foreign['frames'][1]['source_file_sha256'], h2)
            self.assertEqual(legacy['cache_relationship'], 'unknown')
            self.assertEqual(legacy['frames'][0]['evaluation_frame_use'], 'unknown')
            self.assertEqual(legacy['frames'][0]['exact_source_file_matches'], {'training': None, 'heldout': None})

            # Absolute and portable consumers authenticate the optional evidence against the export.
            invalid = json.loads(args.output.read_text())
            invalid['training_split']['results']['native']['frames'][1]['evaluation_frame_use'] = 'training_frame'
            for basis in ('portable', 'absolute'):
                if basis == 'absolute':
                    invalid.pop('path_basis')
                args.output.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(ValueError, 'training-split evidence'):
                    admit_manifest(args.output)

            # A report with the same training manifest hash cannot change an admitted frame's file hash.
            native_path = bindings[0][1]
            bad = json.loads(native_path.read_text())
            bad['model']['identity']['cache']['frames'][1]['sha256'] = 'changed'
            native_path.write_text(json.dumps(bad))
            args.output = root / 'changed.json'
            with self.assertRaisesRegex(ValueError, 'differs from its frame'):
                prepare(args)
            self.assertFalse(args.output.exists())

    def test_recorded_single_frame_crop_classifies_parent_separately_from_exact_file_matches(self):
        from neural_flow_style.diagnostics.enst_frame_use import frame_split_evidence

        identity = dict(cache=dict(manifest_sha256='parent', frames=[dict(frame=4, sha256='parent-file'),
                                                                     dict(frame=8, sha256='same-bytes')]),
                        train_frames=[8], heldout_frames=[4])
        report = dict(model=dict(checkpoint_sha256='weights', identity=identity))
        crop = dict(manifest_sha256='crop', frames=[dict(frame=0, sha256='same-bytes')])
        provenance = dict(cache_manifest_sha256='parent', frame_sha256='parent-file', selection=dict(frame=4))
        for cache, producer in [(dict(crop, origin=provenance), report),
                                (crop, dict(report, heldout_patch=dict(parent_manifest_sha256='parent',
                                                                      source_frame_sha256='parent-file',
                                                                      selection=dict(frame=4))))]:
            result = frame_split_evidence(producer, cache, {0: 'same-bytes'})
            self.assertEqual(result['cache_relationship'], 'recorded_crop_parent')
            row, = result['frames']
            self.assertEqual((row['evaluation_frame_use'], row['related_training_cache_frame']), ('heldout_frame', 4))
            self.assertEqual(row['exact_source_file_matches'], {'training': [8], 'heldout': []})
        partial = dict(report, model=dict(checkpoint_sha256='weights', identity=dict(identity, cache={
            'manifest_sha256': 'parent', 'frames': [dict(frame=8, sha256='same-bytes')]})))
        evidence = frame_split_evidence(partial, crop, {0: 'same-bytes'})
        self.assertEqual(evidence['exact_file_inventory_complete'], {'training': True, 'heldout': False})
        self.assertEqual(evidence['frames'][0]['exact_source_file_matches'], {'training': [8], 'heldout': None})
        with self.assertRaisesRegex(ValueError, 'crop parent file'):
            frame_split_evidence(report, dict(crop, origin={**provenance, 'frame_sha256': 'wrong'}), {0: 'crop-file'})
        # One cached selection cannot establish split membership for every file in a larger shot.
        multiple = dict(crop, frames=[dict(frame=i, sha256='crop-file') for i in (0, 1)], origin=provenance)
        row, = frame_split_evidence(report, multiple, {1: 'crop-file'})['frames']
        self.assertEqual((row['evaluation_frame_use'], row['related_training_cache_frame']), ('unknown', None))

    def test_independent_fits_bind_one_artwork_and_one_report_per_frame(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'shot'
            root.mkdir()
            cache, path, _ = self.inputs(root)
            paths = [path.with_name(f'fit-{frame}.json') for frame in (0, 1)]
            inputs = [('direct', paths[1], '2'), ('direct', paths[0], '2')]
            args = SimpleNamespace(cache=cache.directory, start=0, frames=2,
                                   inputs=inputs, output=root / 'film.json', relative_paths=True)
            for frame, fit_path in enumerate(paths):
                target = path.parent / f'direct-{frame}.npz'
                np.savez_compressed(target, density=np.full((1, 4, 5, 6), .2 + frame, np.float32))
                report = {'frame': frame, 'cache': cache.identity, 'source': cache.entries[frame],
                          'complete': True, 'passed': True, 'mode': 'density', 'artwork_sha256': 'a' * 64,
                          'octaves': [{'style_size': 210}, {'style_size': 210}], 'style_size': 210,
                          'iterations': 20 if frame == 0 else 2,
                          'snapshots': [{'fine_steps': 2, 'path': target.name, 'sha256': digest(target)}]}
                if frame == 1:
                    report['coarse_iterations'] = 20
                fit_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'every selected'):
                prepare(SimpleNamespace(**{**vars(args), 'inputs': inputs[:1]}))
            with self.assertRaisesRegex(ValueError, 'Duplicate Direct'):
                prepare(SimpleNamespace(**{**vars(args), 'inputs': [inputs[0], inputs[0]]}))
            with self.assertRaisesRegex(ValueError, 'same fine step'):
                prepare(SimpleNamespace(**{**vars(args), 'inputs': [inputs[0], ('direct', paths[0], '1')]}))
            with self.assertRaisesRegex(ValueError, 'Unique lowercase'):
                prepare(SimpleNamespace(**{**vars(args), 'inputs': [inputs[0], ('direct', path)]}))

            original = paths[1].read_bytes()
            paths[1].write_text(json.dumps({**json.loads(original), 'style_size': 105}))
            with self.assertRaisesRegex(ValueError, 'same artwork, scale'):
                prepare(args)
            paths[1].write_text(json.dumps({**json.loads(original), 'coarse_iterations': 19}))
            with self.assertRaisesRegex(ValueError, 'same artwork, scale'):
                prepare(args)
            paths[1].write_text(json.dumps({**json.loads(original), 'determinism': {
                'torch_deterministic_algorithms': True, 'cublas_workspace_config': ':4096:8'}}))
            with self.assertRaisesRegex(ValueError, 'same artwork, scale'):
                prepare(args)
            paths[1].write_bytes(original)
            prepare(args)
            output = Path(temporary) / 'moved'
            root.rename(output)
            manifest = output / 'film.json'
            raw = json.loads(manifest.read_text())
            admitted = admit_manifest(manifest)
            for frame, row in enumerate(admitted['records']):
                self.assertEqual(row['frame'], frame)
                np.testing.assert_array_equal(load_field(row['fields']['direct'], admitted['grid_zyx']),
                                              np.full((4, 5, 6), .2 + frame, np.float32))
                self.assertEqual(admitted['producer']['direct']['by_frame'][str(frame)]['path'],
                                 str(output / 'result' / f'fit-{frame}.json'))
            per_frame = raw['producer']['direct']['by_frame']
            per_frame['0'], per_frame['1'] = per_frame['1'], per_frame['0']
            manifest.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, 'differs from the selected frame'):
                admit_manifest(manifest)
            del per_frame['1']
            manifest.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, 'own producer receipt'):
                admit_manifest(manifest)

    def test_fit_manifests_require_shared_source_identity_and_original_density_units(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache, path, native_result = self.inputs(root, source_value=.75)
            result_field = native_result['saved'][0]
            base = {'complete': True, 'passed': True, 'frame': 0, 'source': cache.entries[0],
                    'cache': cache.identity,
                    'snapshots': [{'fine_steps': 2, 'path': result_field['path'], 'sha256': result_field['sha256']}]}
            # Both snapshots refer to the same immutable native cache and frame.
            # A nonunit producer must explicitly declare that it restored the units.
            for name, receipt in [('historical-unit', base), ('physical', {
                    **base, 'cache': {**cache.identity, 'normalization': 4.}, 'density_units': 'source_cache'})]:
                with self.subTest(name=name):
                    out = root / f'{name}.json'
                    path.write_text(json.dumps(receipt))
                    prepare(SimpleNamespace(cache=cache.directory, start=0, frames=1, output=out,
                                            inputs=[('direct', path, '2')]))
                    joined = json.loads(out.read_text())
                    self.assertEqual(joined['producer']['direct']['sha256'], digest(path))
                    fields = joined['records'][0]['fields']
                    self.assertEqual(fields['direct']['sha256'], result_field['sha256'])
                    self.assertEqual(fields['source']['sha256'], cache.entries[0]['sha256'])

            for name, receipt in [
                ('historical-nonunit-unknown', {**base, 'cache': {**cache.identity, 'normalization': 4.}}),
                ('normalized-snapshot', {**base, 'cache': {**cache.identity, 'normalization': 4.},
                                         'density_units': 'normalized'}),
                ('wrong-units-even-at-one', {**base, 'density_units': 'unknown'}),
                ('wrong-source', {**base, 'density_units': 'source_cache',
                                  'cache': {**cache.identity, 'manifest_sha256': '0' * 64}}),
                ('wrong-frame-entry', {**base, 'source': cache.entries[1]}),
                ('invalid-divisor', {**base, 'density_units': 'source_cache',
                                     'cache': {**cache.identity, 'normalization': -1.}})
            ]:
                with self.subTest(name=name):
                    out = root / f'{name}.json'
                    path.write_text(json.dumps(receipt))
                    with self.assertRaisesRegex(ValueError, 'single-frame fit'):
                        prepare(SimpleNamespace(cache=cache.directory, start=0, frames=1, output=out,
                                                inputs=[('direct', path, '2')]))
                    self.assertFalse(out.exists())

    def test_physical_binding_rejects_unknown_units_or_changed_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache, path, manifest = self.inputs(Path(temporary))
            manifest['cache'] = {**cache.identity, 'normalization': 4}
            for declaration in (None, 'normalized'):
                if declaration is not None:
                    manifest['density_units'] = declaration
                path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'identities differ'):
                    result_inputs(path, cache, source_units=True)
            manifest['density_units'] = 'source_cache'
            manifest['cache']['manifest_sha256'] = '0' * 64
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'identities differ'):
                result_inputs(path, cache, source_units=True)

    def test_changed_payload_unknown_source_and_escaping_path_are_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache, path, manifest = self.inputs(Path(temporary))
            manifest['saved'][0]['path'] = '../source/000.npz'
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'Unsafe'):result_inputs(path, cache)
            manifest['saved'][0]['path'] = '000.npz'
            manifest['saved'][0]['sha256'] = '0' * 64
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'changed'):result_inputs(path, cache)
            del manifest['cache']
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'source-cache'):result_inputs(path, cache)

    def test_result_fields_require_native_float32_scalar_layout_and_finite_nonnegative_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / '000.npz'
            for values in (np.zeros((4, 5, 6), np.float32), np.zeros((1, 4, 5, 6), np.float64),
                           np.full((1, 4, 5, 6), -.1, np.float32), np.full((1, 4, 5, 6), np.nan, np.float32)):
                np.savez_compressed(path, density=values)
                with self.assertRaisesRegex(ValueError, 'native float32'):
                    load_result({'path': path, 'sha256': digest(path)}, (4, 5, 6))

    def test_actual_mitsuba_spp_budgets_cannot_silently_truncate_and_fine_requires_initialization(self):
        args = SimpleNamespace(frame=70, updates=2, film=(64, 96), batch_spp=256, primal_spp=512,
                               reverse_spp=512, evaluation_spp=4096, gate_spp=8192, maximum_scale=2.,
                               learning_rate=.01, style_size=256, artifact_gib=2, mode='full', initial_density=None,
                               style_grayscale=False, variant='cuda_ad_rgb')
        self.assertEqual(configuration(args)['primal_spp'], 512)
        args.primal_spp = 513
        with self.assertRaises(ValueError):configuration(args)
        args.primal_spp, args.mode = 512, 'fine'
        with self.assertRaises(ValueError):configuration(args)
