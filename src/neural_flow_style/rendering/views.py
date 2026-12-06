"""Render camera-labelled previews from completed, source-verified TNST trials."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file

import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from neural_flow_style.diagnostics.examples import admit, admit_owner, load_arrays
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.recipes.catalog import ROOT


def make_gallery(images: np.ndarray, cameras: list[list[float]], title: str) -> Image.Image:
    if (images.ndim != 5 or images.shape[:3] != (len(cameras), 2, 3) or not cameras
            or min(images.shape[-2:]) < 1 or images.dtype != np.float32 or not np.isfinite(images).all()
            or any(len(view) != 2 or not all(math.isfinite(angle) for angle in view) for view in cameras)):
        raise ValueError('Finite float32 view/pair/RGB images and matching camera angles are required')
    height, width = images.shape[-2:]
    columns = min(3, len(cameras))
    gallery = Image.new('RGB', (2 * width * columns, 35 + (height + 25) * math.ceil(len(cameras) / columns)), '#202020')
    draw = ImageDraw.Draw(gallery)
    draw.text((5, 8), title, fill='white')
    for index, (pair, camera) in enumerate(zip(images, cameras)):
        left, top = 2 * width * (index % columns), 35 + (height + 25) * (index // columns)
        paired = np.concatenate(tuple(pair), axis=2).transpose(1, 2, 0)
        gallery.paste(Image.fromarray(np.uint8(np.clip(paired * 255, 0, 255))), (left, top + 25))
        draw.text((left + 5, top + 5), f'phi={camera[0]:g}, theta={camera[1]:g}; source | stylized', fill='white')
    return gallery


def render_views(trial: Path, cache: Path, output: Path, frame: int, device: str) -> dict:
    import torch

    from neural_flow_style.optimization.operations import evaluation_views
    from neural_flow_style.transport.profiles import TorchProfile
    from neural_flow_style.data.cache import read_cache

    report_path, owner_path = trial / 'run/report.json', trial / 'owner.json'
    evidence_paths = (report_path, owner_path, cache / 'manifest.json')
    hashes = [digest(path) for path in evidence_paths]
    report = json.loads(report_path.read_text())
    profile = report['profile']
    render = TorchProfile(profile).render
    sources = {**source_identity(profile), 'render_tnst_views.py': digest(Path(__file__)),
               'compare_tnst_examples.py': digest(source_file('compare_tnst_examples.py'))}
    admit(report, json.loads(owner_path.read_text()), require_improvement=False)
    if (report['identity']['sources'] != source_identity(profile) or report['identity']['cache_manifest'] != hashes[2]
            or report.get('input_kind') != 'simulation' or report.get('simulation_provenance_verified') is not True):
        raise ValueError('Current-source trial and matching verified simulation cache are required')
    entries = [entry for entry in report['evaluation'] if entry['frame'] == frame]
    if len(entries) != 1:
        raise ValueError('Select one completed frame from the trial')
    cameras = evaluation_views(report['identity']['parameters'])
    if report['evaluation_views'] != cameras:
        raise ValueError('Recorded evaluation cameras disagree with the recipe')
    arrays = load_arrays(trial, report, entries[0])
    evidence_paths += (trial / 'run' / entries[0]['path'],)
    hashes.append(entries[0]['sha256'])
    manifest, original = read_cache(cache, frame, 1)
    if manifest.get('simulation_provenance_verified') is not True:
        raise ValueError('Unverified source cache')
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    source = torch.from_numpy(original[0]['density'])[None].to(device)
    stylized = torch.from_numpy(arrays['density']).to(device)
    rendered = []
    with torch.no_grad():
        for camera in cameras:
            pair = torch.stack([render(density, report['renderer']['transmit'], camera)[0] for density in (source, stylized)])
            if not torch.isfinite(pair).all():
                raise ValueError('Nonfinite auxiliary rendered image')
            rendered.append(pair.cpu().numpy())
    images = np.stack(rendered)
    archive = output / 'views.npz'
    np.savez_compressed(archive, images=images, cameras=np.asarray(cameras, dtype=np.float64))
    make_gallery(images, cameras, f"{report['example']['name']}; frame {frame}; {device}; auxiliary camera audit").save(output / 'gallery.png')
    current_sources = {**source_identity(profile), 'render_tnst_views.py': digest(Path(__file__)),
                       'compare_tnst_examples.py': digest(source_file('compare_tnst_examples.py'))}
    if sources != current_sources or hashes != [digest(path) for path in evidence_paths]:
        raise ValueError('Source or input evidence changed during auxiliary rendering')
    return {'complete': True, 'passed': True, 'example': report['example']['name'], 'frame': frame, 'profile': profile,
            'trial': str(trial.resolve()), 'cameras': cameras, 'renderer': report['renderer'],
            'device': device, 'torch': str(torch.__version__), 'optimization_device': report['identity']['device'],
            'objective_improved': report['passed'], 'input_sha256': dict(zip(('trial', 'owner', 'cache', 'frame'), hashes)),
            'source_sha256': sources, 'views_sha256': digest(archive), 'gallery_sha256': digest(output / 'gallery.png'),
            'visual_review': 'pending', 'scope': 'Read-only evaluation-camera previews; no new optimization, gradients, objective/temporal acceptance or production qualification'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trial', 'cache', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--frame', type=int, default=70)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs'):
        parser.error('Use a fresh ignored outputs directory')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', timeout=900, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        try:
            admit_owner(owner, True)
        except ValueError:
            raise SystemExit(1)
        return
    try:
        report = render_views(arguments.trial, arguments.cache, output, arguments.frame, arguments.device)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
