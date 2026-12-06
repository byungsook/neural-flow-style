"""Provision pinned style targets outside the package; never substitute silently."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import urllib.request

from PIL import Image

from neural_flow_style.features.export import digest
from neural_flow_style.paths import ROOT

STYLE_ROOT = ROOT / 'work/style-assets'
REVISION = 'b07735e8c51fb92918969143cdf94f86ae374626'
_ORIGINALS = {
    'fire.png': '650e27b5cc84ed87b7b946d22fe1cb49ce021b510dff4ccf994f7af13f5fca29',
    'volcano.png': '72f2bba37f14d806b536d5c3c3f8bc464d368bcfc72fbd930b615a5599138626',
    'seated-nude.jpg': 'f398757cfb5346842c3bc309ca65d03381b38b1f5f8d7c60abe68a804a405cf1',
    'starry.jpg': 'bd7efa364a0bc3ffcd10abb27d4aaffe97cda3bc4e40011a971202c7febe04c4',
    'blue_strokes.jpg': '4f19cf514fef7e2dce5d357b9a65414de12c03ed4c219fe4a41d653d3b9b509a',
    'pattern1.png': '5651124468a1113b2366af8c4b9d029570f4344ce4c093f1798de8d7a4f1686d',
}
ASSETS = {Path(filename).stem: dict(filename=filename, sha256=sha,
    url=f'https://raw.githubusercontent.com/byungsook/neural-flow-style/{REVISION}/data/image/{filename}',
    kind='historical-image', revision=REVISION) for filename, sha in _ORIGINALS.items()}
ASSETS['wave'] = dict(filename='wave.jpg',
    sha256='b76ccf0710b8e4b32e778a45e5398a0cf4777994523116f994a0430f4ee6a841',
    url='https://images.metmuseum.org/CRDImages/as/web-large/DP130155.jpg',
    provenance='https://www.metmuseum.org/art/collection/search/45434',
    kind='public-domain-reproduction',
    scope='Same Great Wave artwork visible in the original dam-break reference; '
          'original wave.jpeg is absent from the pinned repository, so file equivalence is unverified')


def prepare(output: Path = STYLE_ROOT) -> dict:
    """Reuse verified files, download missing files, and preserve rejected partials."""
    output = output.resolve()
    (output / 'files').mkdir(parents=True, exist_ok=True)
    rows = []
    for name, asset in ASSETS.items():
        path = output / 'files' / asset['filename']
        if not path.exists():
            partial = path.with_suffix(path.suffix + '.part')
            with urllib.request.urlopen(asset['url'], timeout=120) as source, partial.open('xb') as target:
                shutil.copyfileobj(source, target, 1024**2)
            if digest(partial) != asset['sha256']:
                raise ValueError(f'Style image identity mismatch: {name}; partial download preserved')
            partial.rename(path)
        if digest(path) != asset['sha256']:
            raise ValueError(f'Style image identity mismatch: {name}')
        rows.append(dict(name=name, **asset))
    report = dict(complete=True, assets=rows,
        scope='Provisioned numerical targets; source artwork is not redistributed in the package')
    (output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def load_original_style(name: str) -> tuple[Image.Image, dict]:
    asset = ASSETS[name]
    path = STYLE_ROOT / 'files' / asset['filename']
    if not path.is_file():
        raise ValueError('Prepare the original style targets with: nfs assets styles')
    if digest(path) != asset['sha256']:
        raise ValueError(f'Style image identity mismatch: {name}')
    with Image.open(path) as image:
        result = image.convert('RGB').copy()
    if digest(path) != asset['sha256']:
        raise ValueError(f'Style image changed while decoding: {name}')
    return result, dict(name=name, **asset)
