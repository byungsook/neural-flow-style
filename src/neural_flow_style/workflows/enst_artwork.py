"""Prepare upright artwork, a transparency matte and optional tiling for the ENST loss."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from PIL import ExifTags, Image, ImageChops, ImageColor, ImageOps

from neural_flow_style.rendering.scene import digest


def prepare_artwork(source: Path, output: Path, matte: str, *, tile: int = 1) -> Path:
    if type(tile) is not int or tile < 1:
        raise ValueError('Choose a positive number of artwork copies per axis')
    rgb = ImageColor.getrgb(matte)
    if len(rgb) != 3:
        raise ValueError('Choose an opaque RGB matte, such as black, white or #808080')
    source = source.resolve(strict=True)
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f'Choose a fresh output directory: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    original_hash = digest(source)
    with TemporaryDirectory(dir=output.parent, prefix='.enst-artwork-') as staging:
        product = Path(staging) / 'prepared'
        product.mkdir()
        # Decode from the stream so Pillow also applies oriented TIFF geometry to raw grayscale strips.
        with source.open('rb') as stream, Image.open(stream) as image:
            # TIFF can apply its orientation during decoding. Read the original tag first.
            orientation = image.getexif().get(ExifTags.Base.Orientation, 1)
            reorient = orientation in range(2, 9)
            if reorient:
                ImageOps.exif_transpose(image, in_place=True)
            else:
                image.load()
            width, height = image.size
            size = (width * tile, height * tile)
            if tile > 1 and Image.MAX_IMAGE_PIXELS is not None and size[0] * size[1] > 2 * Image.MAX_IMAGE_PIXELS:
                raise ValueError('The tiled image exceeds the pixel limit for reading the resulting artwork')
            rgba = image.convert('RGBA') if image.has_transparency_data else None
            composite = rgba is not None and rgba.getchannel('A').getextrema()[0] < 255
            copy_original = tile == 1 and not composite and not reorient
            if copy_original:
                filename = 'artwork' + (source.suffix or '.' + image.format.lower())
                shutil.copyfile(source, product / filename)
            else:
                filename = 'artwork.png'
                if composite:
                    background = Image.new('RGBA', image.size, (*rgb, 255))
                    artwork = Image.alpha_composite(background, rgba).convert('RGB')
                else:
                    artwork = image.convert('RGB')
                if tile > 1:
                    canvas = Image.new('RGB', size)
                    for y in range(0, size[1], height):
                        for x in range(0, size[0], width):
                            canvas.paste(artwork, (x, y))
                    artwork = canvas
                artwork.save(product / filename)
        prepared_hash = digest(product / filename)
        if digest(source) != original_hash or (copy_original and prepared_hash != original_hash):
            raise ValueError('Source artwork changed during preparation')
        receipt = {'source': str(source), 'source_sha256': original_hash, 'artwork': filename,
                   'artwork_sha256': prepared_hash, 'size_wh': size, 'matte_rgb': list(rgb),
                   'composited': composite}
        if tile > 1:
            receipt.update(copies_per_axis=tile, source_size_wh=[width, height])
        if reorient:
            receipt['source_exif_orientation'] = orientation
        (product / 'preparation.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        product.rename(output)
    return output / filename


def verified_tiled_artwork(single, receipt_path):
    """Authenticate a prepare-artwork tile against the first target after orientation and matting."""
    receipt_path = Path(receipt_path).resolve(strict=True)
    payload = receipt_path.read_bytes()
    recipe = json.loads(payload)
    if not isinstance(recipe, dict):
        raise ValueError('Choose the preparation.json emitted by prepare-artwork')
    count = recipe.get('copies_per_axis')
    if type(count) is not int or count < 2:
        raise ValueError('Use a prepare-artwork receipt with at least two copies per axis for --tiled-target')
    name = recipe.get('artwork')
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError('The tiled artwork file must be inside its preparation directory')
    tiled = (receipt_path.parent / name).resolve(strict=True)
    if tiled.parent != receipt_path.parent:
        raise ValueError('The tiled artwork file must be inside its preparation directory')
    single_hash = digest(single)
    tiled_hash = digest(tiled)
    if tiled_hash != recipe['artwork_sha256'] or tiled_hash == single_hash:
        raise ValueError('The tiled artwork must match its preparation receipt and differ from the single image')
    source_hash = recipe.get('source_sha256')
    matte = recipe.get('matte_rgb')
    if (not isinstance(source_hash, str) or len(source_hash) != 64 or any(c not in '0123456789abcdef' for c in source_hash)
            or type(recipe.get('composited')) is not bool or not isinstance(matte, list) or len(matte) != 3
            or any(type(c) is not int or not 0 <= c <= 255 for c in matte)):
        raise ValueError('Expected the original artwork digest and RGB matte from prepare-artwork')
    metadata = {'original_source_sha256': source_hash, 'single_artwork_sha256': single_hash,
                'tiled_artwork_sha256': tiled_hash, 'tiled_preparation_sha256': hashlib.sha256(payload).hexdigest(), 'copies_per_axis': count}
    if single_hash != source_hash:
        # A matted or reoriented single image has different bytes from the artist's original.
        # Both private products and receipts can move; the original source path is never opened.
        single_receipt = Path(single).parent / 'preparation.json'
        if not single_receipt.is_file():
            raise ValueError('Provide the prepared single artwork with its adjacent preparation.json to bind the original source')
        single_payload = single_receipt.read_bytes()
        first = json.loads(single_payload)
        if (not isinstance(first, dict) or first.get('copies_per_axis', 1) != 1 or first['artwork'] != Path(single).name
                or first['artwork_sha256'] != single_hash or first['source_sha256'] != source_hash
                or first['size_wh'] != recipe['source_size_wh'] or first['composited'] != recipe['composited']
                or first.get('source_exif_orientation') != recipe.get('source_exif_orientation')
                or first['composited'] and first['matte_rgb'] != recipe['matte_rgb']):
            raise ValueError('The single and tiled preparations must identify the same original artwork, orientation and matte')
        metadata['single_preparation_sha256'] = hashlib.sha256(single_payload).hexdigest()
    elif recipe['composited'] or 'source_exif_orientation' in recipe:
        raise ValueError('Use the upright, matted single artwork from prepare-artwork as --style')
    with Path(single).open('rb') as stream, Image.open(stream) as original, Image.open(tiled) as grid:
        if (original.getexif().get(ExifTags.Base.Orientation, 1) in range(2, 9)
                or original.has_transparency_data and original.convert('RGBA').getchannel('A').getextrema()[0] < 255):
            raise ValueError('Use the upright, matted single artwork from prepare-artwork as --style')
        w, h = original.size
        if (recipe['source_size_wh'] != [w, h] or recipe['size_wh'] != [w * count, h * count]
                or grid.size != (w * count, h * count) or grid.mode != 'RGB' or grid.format != 'PNG'):
            raise ValueError('The tiled preparation dimensions or image encoding differ from the single artwork')
        canonical = original.convert('RGB')
        for y in range(0, grid.height, h):
            for x in range(0, grid.width, w):
                if ImageChops.difference(canonical, grid.crop((x, y, x + w, y + h))).getbbox() is not None:
                    raise ValueError('A decoded tile differs from the canonical single artwork')
    metadata['single_source_wh'] = [w, h]
    metadata['tiled_source_wh'] = [w * count, h * count]
    return tiled, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--style', type=Path, required=True, help='Original artwork')
    parser.add_argument('--matte', default='black', help='Background for transparent pixels, e.g. black, white or #808080')
    parser.add_argument('--tile', type=int, default=1, metavar='N',
                        help='Repeat N copies on each axis at their original pixel size (default: 1)')
    parser.add_argument('--output', type=Path, required=True,
                        help='New directory for the image and its preparation receipt. Prints the prepared image path.')
    args = parser.parse_args()
    try:
        print(prepare_artwork(args.style, args.output, args.matte, tile=args.tile))
    except (ValueError, OSError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    main()
