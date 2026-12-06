"""Shared Mitsuba ordinary-volpath half-sample rendering and exact EXR/PNG readback."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from neural_flow_style.rendering.scene import encode_srgb
from neural_flow_style.runtime.execution import digest


def render_volpath_film(
    renderer,
    density,
    *,
    spp: int,
    seed: int,
    batch_spp: int,
    exr_path: Path,
    exposure_ev: float,
) -> tuple[Image.Image, dict]:
    """Render two independent sample halves, verify EXR/PNG roundtrips, and return metadata."""
    import mitsuba as mi

    halves = [
        renderer.mean(density, spp // 2, seed + offset, batch_spp)
        for offset in (0, 1000003)
    ]
    linear = ((halves[0].astype(np.float64) + halves[1]) / 2).astype(np.float32)
    mi.Bitmap(linear).write(str(exr_path))
    if not np.array_equal(np.asarray(mi.Bitmap(str(exr_path))), linear):
        raise ValueError('Linear EXR film did not roundtrip exactly')
    pixels = encode_srgb(linear, exposure_ev)
    png_path = exr_path.with_suffix('.png')
    Image.fromarray(pixels).save(png_path)
    with Image.open(png_path) as image:
        if not np.array_equal(np.asarray(image), pixels):
            raise ValueError('Fixed-exposure display PNG did not roundtrip exactly')
    metadata = {
        'exr': exr_path.name,
        'exr_sha256': digest(exr_path),
        'png': png_path.name,
        'png_sha256': digest(png_path),
        'linear_mean': float(linear.mean()),
        'sample_half_rms': float(np.sqrt(np.mean((halves[0].astype(np.float64) - halves[1])**2))),
    }
    return Image.fromarray(pixels), metadata
