"""Capture native Mantaflow density and MAC samples on the 175 × 250 × 175 Figure 4 grid."""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

from neural_flow_style.features.export import digest
from neural_flow_style.paths import ROOT
from neural_flow_style.reproductions import enst_billowy_native_samples as native
from neural_flow_style.reproductions.enst_billowy_trajectory import RESOURCE


KIND = 'enst-billowy-paper-grid-v1'
MODULE = 'neural_flow_style.reproductions.enst_billowy_paper_grid'
SHAPE = (175, 250, 175)
SCENE = 'enst_large_puff_scene_v2.py'
OBSERVER = Path(native.__file__).name


def programs():
    """Specialize only grid dimensions and the staged scene path of the archived programs."""
    scene = (RESOURCE / SCENE).read_bytes()
    observer = Path(native.__file__).read_bytes()
    # Published 64-cell trajectories authenticate both entire programs by file hash.
    # Keep those programs immutable. Every new run carries its inspectable geometry variants.
    if (hashlib.sha256(scene).hexdigest() != '52659dc87eaeff7cee9dce26ec122411398a736f8b7019fc4b24dbed30226aee'
            or hashlib.sha256(observer).hexdigest() != 'b9c2bd491366c3b9ea6152d502ba6f54d94b9cbe46293f2b16faa51e20a56de1'):
        raise ValueError('The versioned billowy scene or observer differs from the paper-grid source')
    scene = scene.replace(b'ny=nx*3//2;', b'ny=250;')
    observer = observer.replace(b'args.resolution * 3 // 2', b'250')
    observer = observer.replace(b'choices=(8, 64), default=64', b'choices=(175,), default=175')
    observer = observer.replace(b"str(RESOURCE / 'enst_large_puff_scene_v2.py')",
                                b"str(Path(__file__).with_name('enst_large_puff_scene_v2.py'))")
    files = {SCENE: scene, OBSERVER: observer}
    for name in ('enst_large_puff_fields_v1.py', 'enst_puff_initial_fields_v1.py', 'enst_puff_source_LICENSE.MIT.txt'):
        files[name] = (RESOURCE / name).read_bytes()
    return files


def numerical_sources(directory=None):
    files = programs()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    if directory is not None and any(digest(directory / name) != value for name, value in hashes.items()):
        raise ValueError('The staged paper-grid programs changed during capture')
    return {**hashes, 'paper_grid_adapter': digest(Path(__file__)), 'source_observer': digest(Path(native.__file__)),
            'source_scene': digest(RESOURCE / SCENE)}


def main():
    # The original CLI owns resource admission, fresh outputs, worker supervision and all numerical checks.
    # Its Mantaflow child loads the staged observer directly in the simulator's separate Python runtime.
    paths = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    paths.add_argument('--output', type=Path)
    paths.add_argument('--worker', action='store_true')
    args, _ = paths.parse_known_args()
    with TemporaryDirectory(prefix='enst-figure4-grid-') as temp:
        directory = Path(temp)
        if args.worker:
            if args.output is None or not args.output.resolve().is_relative_to(ROOT / 'outputs') or not args.output.is_dir():
                paths.error('The supervised worker requires a workspace output directory')
            directory = args.output.resolve() / 'programs'
            directory.mkdir()
        for name, data in programs().items():
            (directory / name).write_bytes(data)
        spec = importlib.util.spec_from_file_location('enst_figure4_grid_observer', directory / OBSERVER)
        observer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(observer)
        observer.KIND = KIND
        observer.MODULE = MODULE
        observer.numerical_sources = partial(numerical_sources, directory)
        observer.main()


if __name__ == '__main__':
    main()
