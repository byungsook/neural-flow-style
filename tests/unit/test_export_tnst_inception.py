from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from neural_flow_style.features.export import digest, export


class FeatureExportTests(unittest.TestCase):
    def test_archive_identity_is_checked_before_output_is_created(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / 'bad.zip'
            archive.write_bytes(b'not official')
            with self.assertRaisesRegex(ValueError, 'archive hash mismatch'):
                export(archive, root / 'model')
            self.assertFalse((root / 'model').exists())

    def test_inner_graph_identity_is_also_checked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / 'bad-graph.zip'
            with zipfile.ZipFile(archive, 'w') as bundle:
                bundle.writestr('tensorflow_inception_graph.pb', b'not the pinned graph')
            with patch('neural_flow_style.features.export.ARCHIVE_SHA256', digest(archive)):
                with self.assertRaisesRegex(ValueError, 'GraphDef hash mismatch'):
                    export(archive, root / 'model')
            self.assertFalse((root / 'model').exists())


if __name__ == '__main__':
    unittest.main()
