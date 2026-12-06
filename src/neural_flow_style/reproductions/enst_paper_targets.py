"""Extract ENST reference artworks from a locally provided paper PDF."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

from neural_flow_style.features.export import digest
from neural_flow_style.rendering.scene import write_json
from neural_flow_style.reproductions.enst_paper_fire_target_v1 import PAPER_URL


# Each record pins the decoded RGB pixels and the PDF page where they are used.
TARGETS = (
    ('fig2-inset', 3, (1280, 720), (767, 547, 909, 689),
     '99892c1666b2c317163b3bb7e7f912731fccde602511845c7196a3fc5b150788',
     1, 'The displayed square inset is baked into the first Figure 2 panel.'),
    ('fig3-cloud', 4, (2536, 2528), None,
     '8d78a53a24cc5a90208db3a5a2e0da407f320c666a3e8ee46a7f824cabd6a780',
     1, 'Embedded grayscale reference shown in Figure 3.'),
    ('dark-matter', 5, (512, 512), None,
     'ec472e4882f46de328ca2ce04f22c203d7d17f035dfed2d0c718c49bf5f69070',
     1, 'Embedded dark web artwork in Figure 4, used locally for the dark-matter studies.'),
    ('blue-strokes', 9, (400, 300), None,
     '6ad611a6f76ad592ab2105f91cfbf330c4d5f1174167c9f6c12e1b6e50925bad',
     2, 'Original RGB artwork shared by the first panels of Figures 10 and 11.'),
)


# The Starry and Foam training plans bind the encoded JPEG, including its metadata.
FIGURE_11_JPEGS = {
    'starry': ((1860, 1860), '483778e6a95d9650c0172b27b59c64f5c8b97fe24dd0fe7dcbbac6482607fb6c',
               'ffc2045abfa785e35684dbb0d67f3ed8d45c068109c91fc069fcf7780776f96b'),
    'foam': ((2272, 2292), '875752373cee99d8a9b15febcf33771787b6485e98ad5a8e5bd27cf7775631a3',
             '1a0ce7babaff3f8063920001ce1c0fed3e6943c57452b41ffc8a380d419639a9'),
}
DEFAULT_TARGETS = ('fig2-inset', 'fig3-cloud', 'dark-matter')
ARTWORK_NAMES = tuple(entry[0] for entry in TARGETS) + tuple(FIGURE_11_JPEGS)


def extract_figure_11_jpegs(pdf, temporary, output, names):
    prefix = Path(temporary)/'page9'
    subprocess.run(['pdfimages', '-f', '9', '-l', '9', '-j', str(pdf), str(prefix)],
                   capture_output=True, timeout=180, check=True)
    records = {}
    files = sorted(prefix.parent.glob('page9-*.jpg'))
    hashes = {path: digest(path) for path in files}
    for name in names:
        shape, encoded, decoded = FIGURE_11_JPEGS[name]
        matches = [path for path in files if hashes[path] == encoded]
        if len(matches) != 2:
            raise ValueError(f'Expected the same {name} JPEG in Figures 10 and 11')
        destination = output/(name+'.jpg')
        shutil.copyfile(matches[0], destination)
        with Image.open(destination) as saved:
            if saved.size != shape or hashlib.sha256(saved.convert('RGB').tobytes()).hexdigest() != decoded:
                raise ValueError(f'RGB readback changed for {name}')
        if digest(destination) != encoded:
            raise ValueError(f'Encoded JPEG readback changed for {name}')
        records[name] = dict(path=destination.name, sha256=encoded, decoded_rgb_sha256=decoded,
                             pixels=list(shape), page=9, crop_xyxy=None,
                             scope='Original JPEG artwork shared by Figures 10 and 11.')
    return records


def provision(pdf, output, names=DEFAULT_TARGETS):
    if not names or set(names).difference(ARTWORK_NAMES):
        raise ValueError('Choose a known paper artwork')
    if shutil.which('pdfimages') is None:
        raise RuntimeError('Poppler pdfimages is required')
    output.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(output).free < 2*1024**3 + 128*1024**2:
        raise RuntimeError('Insufficient free space for extracting paper illustrations')
    papersha = digest(pdf)
    records = {}
    with TemporaryDirectory(dir=output) as temporary:
        for name, page, shape, crop, expected, count, scope in TARGETS:
            if name not in names:
                continue
            prefix = Path(temporary)/f'page{page}'
            # Keep the large JPEG artworks on page 9 compressed when reading its lossless RGB image.
            option, suffix = ('-j', 'ppm') if name == 'blue-strokes' else ('-png', 'png')
            subprocess.run(['pdfimages', '-f', str(page), '-l', str(page), option, str(pdf), str(prefix)],
                           capture_output=True, timeout=180, check=True)
            matches = []
            for path in sorted(prefix.parent.glob(f'{prefix.name}-*.{suffix}')):
                with Image.open(path) as source:
                    if source.size != shape or source.mode not in ('L','RGB'):
                        continue
                    rgb = (source if crop is None else source.crop(crop)).convert('RGB')
                if hashlib.sha256(rgb.tobytes()).hexdigest() == expected:
                    matches.append(rgb)
            if len(matches) != count:
                raise ValueError(f'Expected {count} matching embedded artworks for {name}')
            path = output/(name+'.png')
            matches[0].save(path)
            with Image.open(path) as readback:
                if hashlib.sha256(readback.convert('RGB').tobytes()).hexdigest() != expected:
                    raise ValueError(f'RGB readback changed for {name}')
            records[name] = {'path': path.name, 'sha256': digest(path), 'decoded_rgb_sha256': expected,
                             'pixels': list(matches[0].size), 'page': page, 'crop_xyxy': crop, 'scope': scope}
        jpeg_names = [name for name in FIGURE_11_JPEGS if name in names]
        if jpeg_names:
            records.update(extract_figure_11_jpegs(pdf, temporary, output, jpeg_names))
    if digest(pdf) != papersha:
        raise ValueError('PDF changed during extraction')
    write_json(output/'report.json', {'complete': True, 'passed': True, 'publication': PAPER_URL,
                                      'pdf_sha256': papersha, 'targets': records})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--target', choices=ARTWORK_NAMES, nargs='+', default=DEFAULT_TARGETS,
                        help='Artworks to extract. Defaults to the Figure 2 inset, Figure 3 cloud and Dark Matter.')
    args = parser.parse_args()
    provision(args.pdf.resolve(), args.output.resolve(), args.target)


if __name__ == '__main__':
    main()
