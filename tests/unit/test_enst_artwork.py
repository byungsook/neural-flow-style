import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from neural_flow_style.rendering.scene import digest
from neural_flow_style.workflows.enst_artwork import prepare_artwork, verified_tiled_artwork


class PrepareArtworkTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_equivalent_hidden_rgb_and_palette_share_native_opaque_result(self):
        matte = '#123456'
        colors = [(23, 45, 67), (212, 101, 5), (145, 210, 19)]
        indices = [0, 1, 2, 1, 2, 0] * 2
        alpha = [0, 128, 255]
        indexed = Image.new('P', (6, 2))
        indexed.putpalette([v for c in colors for v in c])
        indexed.putdata(indices)
        indexed.save(self.root / 'palette.png', transparency=bytes(alpha))
        for name, hidden in [('black', (0, 0, 0)), ('white', (255, 255, 255))]:
            rgba = Image.new('RGBA', indexed.size)
            rgba.putdata([(*(colors[i] if i else hidden), alpha[i]) for i in indices])
            rgba.save(self.root / f'{name}.png')
        expected = [(18, 52, 86), (115, 77, 45), colors[2]]
        originals, prepared = set(), set()
        for name in ('black', 'white', 'palette'):
            source = self.root / f'{name}.png'
            original_digest = digest(source)
            file = prepare_artwork(source, self.root / name, matte)
            receipt = json.loads((file.parent / 'preparation.json').read_text())
            self.assertEqual(receipt['source_sha256'], digest(source))
            self.assertEqual(receipt['source_sha256'], original_digest)
            self.assertEqual(receipt['artwork_sha256'], digest(file))
            self.assertEqual(receipt['size_wh'], [6, 2])
            self.assertEqual(receipt['matte_rgb'], [18, 52, 86])
            self.assertTrue(receipt['composited'])
            with Image.open(file) as image:
                self.assertEqual(image.size, indexed.size)
                self.assertEqual(image.mode, 'RGB')
                self.assertEqual(list(image.get_flattened_data()), [expected[i] for i in indices])
            originals.add(original_digest)
            prepared.add(receipt['artwork_sha256'])
        self.assertEqual(len(originals), 3)
        self.assertEqual(len(prepared), 1)

    def test_moved_upright_matted_preparations_bind_without_the_original_source(self):
        source = self.root / 'artist.png'
        im = Image.new('RGBA', (19, 13), (80, 130, 15, 100))
        im.putpixel((3, 7), (177, 45, 81, 255))
        orientation = im.getexif()
        orientation[274] = 6
        im.save(source, exif=orientation)
        master_sha = digest(source)
        single = prepare_artwork(source, self.root / 'matte', 'white')
        tiled = prepare_artwork(source, self.root / 'tiles', 'white', tile=3)
        receipt = tiled.parent / 'preparation.json'
        with self.assertRaisesRegex(ValueError, 'upright'):
            verified_tiled_artwork(source, receipt)
        source.unlink()
        single.parent.rename(self.root / 'moved-single')
        receipt.parent.rename(self.root / 'moved-tiled')
        single = self.root / 'moved-single' / single.name
        receipt = self.root / 'moved-tiled' / receipt.name
        grid, info = verified_tiled_artwork(single, receipt)
        self.assertEqual(info['original_source_sha256'], master_sha)
        self.assertEqual(info['single_source_wh'], [13, 19])
        self.assertEqual(info['tiled_source_wh'], [39, 57])
        self.assertEqual(info['tiled_artwork_sha256'], digest(grid))
        self.assertEqual(info['single_preparation_sha256'], digest(single.parent / 'preparation.json'))
        recipe = json.loads(receipt.read_text())
        recipe['source_sha256'] = 'f' * 64
        receipt.write_text(json.dumps(recipe))
        with self.assertRaisesRegex(ValueError, 'same original'):
            verified_tiled_artwork(single, receipt)

    def test_every_tile_and_its_prepared_payload_must_match_the_bound_single_image(self):
        source = self.root / 'artist.png'
        im = Image.new('RGB', (15, 8), 'red')
        im.putpixel((2, 1), (23, 42, 65))
        im.save(source)
        single = prepare_artwork(source, self.root / 'whole', 'black')
        tiled = prepare_artwork(source, self.root / 'quad', 'black', tile=2)
        receipt = tiled.parent / 'preparation.json'
        grid, info = verified_tiled_artwork(single, receipt)
        self.assertEqual(grid, tiled)
        self.assertEqual(info['single_artwork_sha256'], digest(source))
        self.assertNotIn('single_preparation_sha256', info)
        with self.assertRaisesRegex(ValueError, 'two copies'):
            verified_tiled_artwork(single, single.parent / 'preparation.json')
        with Image.open(tiled) as img:
            changed = img.copy()
        changed.putpixel((29, 15), (2, 45, 255))
        changed.save(tiled)
        with self.assertRaisesRegex(ValueError, 'match its preparation'):
            verified_tiled_artwork(single, receipt)
        recipe = json.loads(receipt.read_text())
        recipe['artwork_sha256'] = digest(tiled)
        receipt.write_text(json.dumps(recipe))
        with self.assertRaisesRegex(ValueError, 'decoded tile'):
            verified_tiled_artwork(single, receipt)
        recipe['artwork'] = '../whole/' + single.name
        receipt.write_text(json.dumps(recipe))
        with self.assertRaisesRegex(ValueError, 'inside its preparation directory'):
            verified_tiled_artwork(single, receipt)

    def test_opaque_sources_keep_original_encoded_bytes(self):
        for mode, name in [('RGB', 'art.jpg'), ('P', 'indexed.png'), ('RGBA', 'opaque.png')]:
            with self.subTest(mode=mode):
                source = self.root / name
                Image.new(mode, (11, 7), (19, 37, 51, 255) if mode == 'RGBA' else 3).save(source)
                result = prepare_artwork(source, self.root / mode, 'white')
                self.assertEqual(result.suffix, source.suffix)
                self.assertEqual(result.read_bytes(), source.read_bytes())
                receipt = json.loads((result.parent / 'preparation.json').read_text())
                self.assertFalse(receipt['composited'])
                self.assertEqual(receipt['size_wh'], [11, 7])

    def test_exif_oriented_artwork_bakes_display_pixels_once(self):
        image = Image.new('L', (3, 2))
        image.putdata(range(6))
        upright_pixels = {
            1: [0, 1, 2, 3, 4, 5], 2: [2, 1, 0, 5, 4, 3], 3: [5, 4, 3, 2, 1, 0],
            4: [3, 4, 5, 0, 1, 2], 5: [0, 3, 1, 4, 2, 5], 6: [3, 0, 4, 1, 5, 2],
            7: [5, 2, 4, 1, 3, 0], 8: [2, 5, 1, 4, 0, 3],
        }
        for orientation, pixels in upright_pixels.items():
            for ext in ('png', 'tiff'):
                with self.subTest(orientation=orientation, format=ext):
                    exif = Image.Exif()
                    exif[274] = orientation
                    source = self.root / f'source-{orientation}.{ext}'
                    image.save(source, exif=exif)
                    result = prepare_artwork(source, self.root / f'{ext}-{orientation}', 'black')
                    receipt = json.loads((result.parent / 'preparation.json').read_text())
                    with Image.open(result) as prepared:
                        self.assertEqual(prepared.size, (2, 3) if orientation >= 5 else (3, 2))
                        self.assertEqual(list(prepared.convert('L').get_flattened_data()), pixels)
                        self.assertEqual(prepared.getexif().get(274, 1), 1)
                    if orientation == 1:
                        self.assertEqual(source.read_bytes(), result.read_bytes())
                    else:
                        self.assertEqual(receipt['source_exif_orientation'], orientation)

    def test_tiled_transparent_artwork_uses_display_axes_and_matte(self):
        source = self.root / 'portrait.png'
        image = Image.new('RGBA', (2, 1))
        image.putdata([(45, 87, 16, 255), (99, 11, 45, 0)])
        exif = Image.Exif()
        exif[274] = 6
        image.save(source, exif=exif)
        result = prepare_artwork(source, self.root / 'tiles', 'white', tile=2)
        receipt = json.loads((result.parent / 'preparation.json').read_text())
        self.assertEqual((receipt['source_size_wh'], receipt['size_wh']), ([1, 2], [2, 4]))
        with Image.open(result) as prepared:
            self.assertEqual(list(prepared.get_flattened_data()),
                             ([(45, 87, 16)] * 2 + [(255, 255, 255)] * 2) * 2)

    def test_tiled_target_preserves_each_source_pixel_and_its_matte_between_copies(self):
        source = self.root / 'tile.png'
        image = Image.new('RGBA', (3, 2))
        image.putdata([(21, 40, 60, 255), (1, 3, 5, 0), (120, 130, 240, 128)] * 2)
        image.putpixel((2, 1), (7, 9, 11, 255))
        image.save(source)
        single = prepare_artwork(source, self.root / 'single', '#ff8000')
        tiled = prepare_artwork(source, self.root / 'tiled', '#ff8000', tile=3)
        receipt = json.loads((tiled.parent / 'preparation.json').read_text())
        self.assertEqual(receipt['copies_per_axis'], 3)
        self.assertEqual(receipt['source_size_wh'], [3, 2])
        self.assertEqual(receipt['size_wh'], [9, 6])
        self.assertEqual(receipt['artwork_sha256'], digest(tiled))
        with Image.open(single) as original, Image.open(tiled) as mosaic:
            self.assertEqual(mosaic.mode, 'RGB')
            for y in range(0, 6, 2):
                for x in range(0, 9, 3):
                    self.assertEqual(mosaic.crop((x, y, x + 3, y + 2)).tobytes(), original.tobytes())
        for count in (0, -2, 100000):
            with self.assertRaises(ValueError):
                prepare_artwork(source, self.root / 'invalid', 'black', tile=count)
        self.assertFalse((self.root / 'invalid').exists())

    def test_transparency_key_uses_matte_and_errors_preserve_existing_output(self):
        source = self.root / 'key.png'
        image = Image.new('RGB', (7, 3), 'white')
        image.putpixel((4, 1), (12, 15, 18))
        image.save(source, transparency=(255, 255, 255))
        output = self.root / 'prepared'
        for invalid in ('unknown-matte', '#ffffff80'):
            with self.assertRaises(ValueError):
                prepare_artwork(source, output, invalid)
            self.assertFalse(output.exists())
        result = prepare_artwork(source, output, 'black')
        with Image.open(result) as artwork:
            self.assertEqual(artwork.getpixel((4, 1)), (12, 15, 18))
            self.assertEqual(artwork.getpixel((0, 0)), (0, 0, 0))
        before = digest(result)
        with self.assertRaises(FileExistsError):
            prepare_artwork(source, output, 'white')
        self.assertEqual(digest(result), before)
