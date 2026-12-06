from neural_flow_style.paths import source_file
import copy
import json
from pathlib import Path
import tempfile
import unittest

from neural_flow_style.features.export import digest
from neural_flow_style.simulation.build import BINDING_PATCH_SHA256, MANTA_REVISION
from neural_flow_style.recipes.catalog import ROOT, load_catalog
from neural_flow_style.data.provenance import verify_generation, verify_receipts


class SourceProvenanceTests(unittest.TestCase):
    def setUp(self):
        reference = {'revision': MANTA_REVISION, 'compatibility': 'numpy-initialization-return-v1',
                     'patch_sha256': BINDING_PATCH_SHA256,
                     'generator_sha256': load_catalog()['source_sha256']['scene/smoke_gun.py']}
        self.report = {'schema_version': 1, 'complete': True, 'passed': True, 'probe_complete': False,
                       'input_kind': 'simulation', 'frames': 120, 'grid_xyz': [200, 300, 200],
                       'saved': [{'frame': frame} for frame in range(120)],
                       'identity': {'reference': reference, 'binary_sha256': 'binary'}}
        self.build = {'complete': True, 'reference': reference, 'binary_sha256': 'binary',
                      'runtime': {'other_frameworks': {'tensorflow': False}}}
        self.owner = {'exit_code': 0, 'reaped': True, 'active_after_cleanup': 0, 'unit': 'source-test',
                      'last_properties': {'InvocationID': 'independent'}}

    def test_full_run_receipts_are_admitted(self):
        verify_receipts(self.report, self.owner, self.build)

    def test_probe_incomplete_non_native_or_failed_runs_are_rejected(self):
        for changes in ({'complete': False}, {'probe_complete': True}, {'passed': False}, {'frames': 3},
                        {'grid_xyz': [48, 48, 48]}, {'saved': []}, {'input_kind': 'analytic'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify_receipts({**self.report, **changes}, self.owner, self.build)
        with self.assertRaises(ValueError):
            verify_receipts(self.report, {**self.owner, 'exit_code': 1}, self.build)

    def test_unapproved_patch_or_build_identity_is_rejected(self):
        changed = copy.deepcopy(self.report)
        changed['identity']['reference']['patch_sha256'] = 'unapproved'
        with self.assertRaises(ValueError):
            verify_receipts(changed, self.owner, self.build)
        for changes in ({'complete': False}, {'binary_sha256': 'different'},
                        {'runtime': {'other_frameworks': {'tensorflow': True}}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify_receipts(self.report, self.owner, {**self.build, **changes})

    def test_generation_certificate_binds_build_receipts_and_selected_raw_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / 'raw'
            (source / 'd').mkdir(parents=True)
            (source / 'v').mkdir()
            for frame in (70, 71):
                for field in ('d', 'v'):
                    path = source / field / f'{frame:03d}.npz'
                    path.write_bytes(f'array-{field}-{frame}'.encode())
                    self.report['saved'][frame][field] = {'sha256': digest(path)}
            build_path, build_owner = directory / 'build.json', directory / 'build-owner.json'
            self.build['binary'] = '/reference/manta'
            build_path.write_text(json.dumps(self.build))
            build_owner.write_text(json.dumps(self.owner))
            self.report['identity'].update(build_report=str(build_path), build_report_sha256=digest(build_path),
                                           build_owner=str(build_owner), build_owner_sha256=digest(build_owner))
            self.report['command'] = ['/reference/manta', '/reference/scene/smoke_gun.py', '--data_dir', str(source), '--num_frames', '120']
            self.report['source_sha256'] = {'generator_wrapper': digest(source_file('generate_tnst_source.py')),
                                            'source_setup': digest(source_file('setup_tnst_source.py'))}
            report_path, owner_path = directory / 'report.json', directory / 'owner.json'
            report_path.write_text(json.dumps(self.report))
            owner_path.write_text(json.dumps(self.owner))
            result = verify_generation(directory, source, 70, 2)
            self.assertEqual(result['report_sha256'], digest(report_path))
            with self.assertRaises(ValueError):
                verify_generation(directory, directory / 'unrelated', 70, 2)
            (source / 'v/070.npz').write_bytes(b'changed raw velocity')
            with self.assertRaises(ValueError):
                verify_generation(directory, source, 70, 2)
            (source / 'v/070.npz').write_bytes(b'array-v-70')
            self.report['command'].extend(['--strength', '0'])
            report_path.write_text(json.dumps(self.report))
            with self.assertRaises(ValueError):
                verify_generation(directory, source, 70, 2)
            build_owner.write_text(json.dumps({**self.owner, 'reaped': False}))
            with self.assertRaises(ValueError):
                verify_generation(directory, source, 70, 2)


if __name__ == '__main__':
    unittest.main()
