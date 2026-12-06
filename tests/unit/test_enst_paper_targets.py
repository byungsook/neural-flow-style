from pathlib import Path
import hashlib
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from neural_flow_style.reproductions import enst_paper_targets as paper


class FigureArtworkTests(unittest.TestCase):
    def test_preserves_the_original_jpeg_and_checks_both_figure_occurrences(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            encoded_path = root / 'page9-008.jpg'
            Image.new('RGB', (12, 10), 'orange').save(encoded_path, quality=91)
            encoded = encoded_path.read_bytes()
            with Image.open(encoded_path) as image:
                decoded = hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
            spec = ((12, 10), hashlib.sha256(encoded).hexdigest(), decoded)
            output = root / 'targets'
            output.mkdir()
            with patch.object(paper, 'FIGURE_11_JPEGS', {'starry': spec}), patch.object(paper.subprocess, 'run'):
                with self.assertRaisesRegex(ValueError, 'same starry JPEG'):
                    paper.extract_figure_11_jpegs(root / 'local.pdf', root, output, ['starry'])
                (root / 'page9-020.jpg').write_bytes(encoded)
                records = paper.extract_figure_11_jpegs(root / 'local.pdf', root, output, ['starry'])
            self.assertEqual((output / records['starry']['path']).read_bytes(), encoded)
            self.assertEqual(records['starry']['decoded_rgb_sha256'], decoded)

    def test_blue_strokes_requires_both_published_rgb_images(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = root / 'input.pdf'
            pdf.write_bytes(b'fixture')
            image = Image.new('RGB', (4, 3), '#2288cc')
            expected = hashlib.sha256(image.tobytes()).hexdigest()
            spec = ('blue-strokes', 9, image.size, None, expected, 2, 'Figure 11 fixture')
            first_only = True

            def extract(args, **kwargs):
                self.assertIn('-j', args)
                prefix = Path(args[-1])
                image.save(prefix.with_name('page9-002.ppm'))
                if not first_only:
                    image.save(prefix.with_name('page9-014.ppm'))

            with (
                patch.object(paper, 'TARGETS', (spec,)),
                patch.object(paper.subprocess, 'run', side_effect=extract),
                patch.object(paper.shutil, 'which', return_value='/bin/pdfimages'),
                patch.object(paper.shutil, 'disk_usage', return_value=SimpleNamespace(free=5 << 30)),
            ):
                with self.assertRaisesRegex(ValueError, '2 matching'):
                    paper.provision(pdf, root / 'first-only', ['blue-strokes'])
                first_only = False
                paper.provision(pdf, root / 'both', ['blue-strokes'])
            with Image.open(root / 'both' / 'blue-strokes.png') as saved:
                self.assertEqual(saved.tobytes(), image.tobytes())
            self.assertNotIn('blue-strokes', paper.DEFAULT_TARGETS)
