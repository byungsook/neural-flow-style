"""Shared verified animation encoders (GIF, APNG and optional MP4)."""
from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from neural_flow_style.runtime.execution import digest


def gif_durations(frame_count: int) -> list[int]:
    if type(frame_count) is not int or frame_count < 1:
        raise ValueError('A positive animation frame count is required')
    # GIF stores centiseconds: rounded 33 ms durations become 30 ms. Quantize
    # cumulative boundaries instead, preserving 120 frames in four seconds.
    boundaries = [round(index * 100 / 30) * 10 for index in range(frame_count + 1)]
    return [right - left for left, right in zip(boundaries, boundaries[1:])]


def animation(images: list[Image.Image], path: Path, fps: int, ffmpeg: Path | None) -> dict[str, str]:
    times = [round((i + 1) * 1000 / fps) - round(i * 1000 / fps) for i in range(len(images))]
    images[0].save(path, save_all=True, append_images=images[1:], duration=times, loop=0, disposal=0, blend=0)
    with Image.open(path) as image:
        if image.n_frames != len(images):
            raise ValueError('APNG lost actual frames')
        for idx, expected in enumerate(images):
            image.seek(idx)
            if image.info['duration'] != times[idx] or not np.array_equal(np.asarray(image.convert('RGB')), np.asarray(expected)):
                raise ValueError(f'APNG pixels or cadence changed at index {idx}')
    result = {path.name: digest(path)}
    if ffmpeg:
        movie = path.with_suffix('.mp4')
        command = [str(ffmpeg), '-hide_banner', '-loglevel', 'error', '-nostdin', '-ignore_loop', '1',
                   '-r', str(fps), '-i', str(path), '-frames:v', str(len(images)), '-an', '-c:v', 'libx264',
                   '-threads', '2', '-pix_fmt', 'yuv420p', '-crf', '13', '-movflags', '+faststart', str(movie)]
        subprocess.run(command, check=True)
        hashes = subprocess.check_output([str(ffmpeg), '-hide_banner', '-loglevel', 'error', '-i', str(movie),
                                          '-map', '0:v:0', '-f', 'framemd5', '-'])
        if sum(not line.startswith(b'#') for line in hashes.splitlines()) != len(images):
            raise ValueError('MP4 decoder did not return every original frame')
        result[movie.name] = digest(movie)
    return result
