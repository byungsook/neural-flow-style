"""Shared original targets and explicitly requested authored texture utilities."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from neural_flow_style.paths import BUNDLED_REFERENCE


def procedural_style(name: str, size: int = 256) -> Image.Image:
    y, x = np.mgrid[0:size, 0:size].astype(np.float64) / size
    phase = {'fire': 0., 'volcano': .6, 'seated-nude': 1.2,
             'starry': 1.8, 'blue_strokes': 2.4, 'pattern1': 3.}[name]
    waves = .5 + .25 * np.sin(36 * x + 7 * np.sin(12 * y) + phase) + .25 * np.cos(24 * y - 9 * x + phase)
    if name in ('fire', 'volcano'):
        pixels = np.stack((.3 + .7 * waves, .08 + .6 * waves ** 2, .03 + .12 * waves), axis=-1)
    elif name in ('blue_strokes', 'starry'):
        pixels = np.stack((.08 + .25 * waves, .15 + .5 * waves, .3 + .65 * waves), axis=-1)
    else:
        pixels = np.stack((.2 + .7 * waves, .12 + .55 * np.roll(waves, 17, axis=0),
                           .2 + .6 * np.roll(waves, 23, axis=1)), axis=-1)
    return Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8))


def load_style(reference: Path, parameters: dict) -> tuple[Image.Image, dict]:
    from neural_flow_style.features.export import digest
    from neural_flow_style.optimization.operations import STYLE_SHA256

    target = parameters['style_target']
    path = reference / target
    custom = parameters.get('style_sha256')
    if custom is not None or reference.resolve() != BUNDLED_REFERENCE.resolve():
        expected = custom if custom is not None else STYLE_SHA256.get(target)
        if expected is None or digest(path) != expected:
            raise ValueError('Style image identity mismatch')
        with Image.open(path) as image:
            result = image.convert('RGB').copy()
        return result, {'kind': 'user-image' if custom else 'historical-image', 'sha256': expected}
    from neural_flow_style.environment.styles import load_original_style

    return load_original_style(Path(target).stem)
