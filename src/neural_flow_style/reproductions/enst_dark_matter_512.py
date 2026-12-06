"""Train the four-camera, 512px Dark Matter reproduction from neutral weights."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional

from neural_flow_style.data.enst import DensityFrames, augmentation, sample_patch, split_frames
from neural_flow_style.diagnostics.examples import admit_owner
from neural_flow_style.features.enst import DEFAULT_LAYERS, ENSTStyleLoss, ENSTVGG19
from neural_flow_style.features.export import digest
from neural_flow_style.optimization import enst_training as training
from neural_flow_style.optimization.enst_network import ENSTNetwork
from neural_flow_style.rendering.enst import ENSTRenderer, patch_camera
from neural_flow_style.rendering.volume_orbit import orbit_camera
from neural_flow_style.runtime.linux import GIB, run_job


def require_owner():
    group = Path('/proc/self/cgroup').read_text().split('0::', 1)[1].strip()
    cgroup = Path('/sys/fs/cgroup') / group.lstrip('/')
    if not Path(group).name.startswith('lnst-') or (cgroup / 'memory.swap.max').read_text().strip() != '0':
        raise RuntimeError('An owned eight-core job with no job swap is required')

ANGLES = (0, 30, 60, 90)
OCTAVES = (64, 128)
SEED = 257
STEPS = 12_000
DEVICE = 'cuda'
WEIGHTS_SHA256 = 'cbdb539a00dc18f6913ac555d487cd310a2ad84f084252a8738e22ff07a341b8'
ART_SHA256 = 'ec472e4882f46de328ca2ce04f22c203d7d17f035dfed2d0c718c49bf5f69070'
INIT_SHA256 = '644b7d357f4f9256c44b1353320ad22b1e7e271ed54266dd36f8a405a9fbd1d2'


class TrainingFrames:
    """Keep admitted training frames and their occupied-cell anchors in memory."""

    def __init__(self, cache):
        self.cache = cache
        self.shape_zyx = cache.shape_zyx
        self.frames = {}
        self.anchors = None

    def load(self, frame):
        if frame not in self.frames:
            density = self.cache.load(frame)
            self.frames[frame] = density, self.cache.anchors
        density, self.anchors = self.frames[frame]
        return density


def write(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def neutral_network():
    common = dict(widths=(32, 64), maximum_cells=4, density_head='atan')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        density = ENSTNetwork(mode='density', minimum=.5, **common)
        torch.random.default_generator.manual_seed(SEED)
        displacement = ENSTNetwork(mode='displacement', **common)
    # The original comparison shared the same seeded backbone across the two
    # output parameterizations. Their different head widths advance the RNG differently.
    hidden = density.state_dict()
    displacement.load_state_dict({k: v if k.startswith('head.') else hidden[k]
                                  for k, v in displacement.state_dict().items()})
    digestor = hashlib.sha256()
    for name, value in displacement.state_dict().items():
        digestor.update(name.encode())
        digestor.update(value.contiguous().numpy().tobytes())
    if digestor.hexdigest() != INIT_SHA256:
        raise ValueError('Unexpected seeded network initialization')
    return displacement


def update(network, optimizer, scheduler, patch, objective, cameras):
    optimizer.zero_grad(set_to_none=True)
    terms = []
    for size in OCTAVES:
        density = patch if size == 128 else functional.interpolate(
            patch, scale_factor=.5, mode='trilinear', align_corners=False)
        styled = training.stylize_octave(network, density)
        losses = [objective(cameras[size, angle](styled).expand(-1, 3, -1, -1)) for angle in ANGLES]
        (torch.stack(losses).mean() / len(OCTAVES)).backward()
        terms.append([float(loss.detach()) for loss in losses])
    norm = float(torch.nn.utils.clip_grad_norm_(network.parameters(), 1., error_if_nonfinite=True))
    if norm <= 0 or not np.isfinite(terms).all():
        raise ValueError('Nonfinite style loss or zero training gradient')
    rate = optimizer.param_groups[0]['lr']
    optimizer.step()
    scheduler.step()
    return {'losses': terms, 'grad_norm': norm, 'rate': rate}


def train(args):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    training.configure_torch(SEED)
    cache = DensityFrames(args.cache)
    if cache.frames != tuple(range(12)) or cache.shape_zyx != (306, 342, 421):
        raise ValueError('Use the documented 12-frame SmokePlume/8 density cache')
    frames, heldout = split_frames(cache.frames)
    model = neutral_network().to(DEVICE)
    base = training.base_identity(args.model, args.style, DEVICE)
    style = training.read_style(args.style, 512, 'cpu', True)
    pixels = (style[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    if base['model_weights_sha256'] != WEIGHTS_SHA256 or hashlib.sha256(pixels.tobytes()).hexdigest() != ART_SHA256:
        raise ValueError('Use the pinned VGG19 weights and 512px Dark Matter artwork')
    cameras = {(size, yaw): ENSTRenderer((size,) * 3, (1.,) * 3, orbit_camera(patch_camera(), yaw),
               resolution_hw=(size * 9 // 8,) * 2, absorption=.1, device=DEVICE)
               for size in OCTAVES for yaw in ANGLES}
    identity = {'base': base, 'network': model.configuration(), 'cache': cache.identity,
                'train_frames': list(frames), 'heldout_frames': list(heldout),
                'configuration': {'steps': STEPS, 'style_size': 512, 'style_grayscale': True,
                                  'seed': SEED, 'y_rotation_degrees': 90, 'angles': list(ANGLES),
                                  'octaves': list(OCTAVES), 'layers': list(DEFAULT_LAYERS)},
                'recipe_sha256': digest(Path(__file__)), 'initial_network_sha256': INIT_SHA256,
                'views': {f'{size}-{yaw}': cam.specification for (size, yaw), cam in cameras.items()}}
    out = args.output
    manifest = out / 'checkpoint.json'
    previous = 0
    identity_path = out / 'identity.json'
    if identity_path.is_file():
        if json.loads(identity_path.read_text()) != json.loads(json.dumps(identity)):
            raise ValueError('Training inputs or recipe changed. Use a fresh output directory.')
    else:
        write(identity_path, identity)

    optimizer = torch.optim.Adam(model.parameters(), lr=5e-6)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-4, total_steps=STEPS, div_factor=20, final_div_factor=1e4, pct_start=.3)
    rng = np.random.RandomState(SEED)
    if manifest.is_file():
        previous, _ = training.restore_training_state(manifest, model, optimizer, scheduler, rng, identity)
    if previous > args.stop_after:
        raise ValueError('Requested training endpoint precedes the saved state')
    objective = ENSTStyleLoss(ENSTVGG19(args.model).to(DEVICE), style.to(DEVICE), DEFAULT_LAYERS)
    loaded = TrainingFrames(cache)
    began = time.monotonic()
    while previous < args.stop_after:
        end = min(args.stop_after, previous + 256)
        journal = out / f'updates-{previous + 1}-{end}.jsonl'
        partial = journal.with_suffix('.partial')
        for path in (journal, partial):
            if path.exists():
                path.rename(out / f'interrupted-{previous + 1}-{time.time_ns()}.jsonl')
        rows = []
        with partial.open('w') as stream:
            for step in range(previous + 1, end + 1):
                density, selection = sample_patch(loaded, frames, 128, rng)
                transform = augmentation(rng, y_degrees=90.)
                patch = training.training_density(density.to(DEVICE), transform, 'patch')
                row = dict(step=step, selection=selection, augmentation=transform,
                           **update(model, optimizer, scheduler, patch, objective, cameras))
                rows.append(row)
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                if step % 32 == 0:
                    stream.flush()
                    write(out / 'progress.json', dict(step=step, elapsed_seconds=time.monotonic()-began))
        partial.replace(journal)
        training.save_training_state(out, model, optimizer, scheduler, rng, end, rows, identity)
        print(f'{end}/{STEPS} updates saved', flush=True)
        previous = end
    cache.verify()
    write(out / 'report.json', {'complete': previous == STEPS, 'updates': previous, 'elapsed_seconds': time.monotonic()-began,
                               'checkpoint_manifest_sha256': digest(manifest), 'identity_sha256': digest(identity_path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'model', 'style', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--stop-after', type=int, default=STEPS, help='Save a resumable state on the unchanged 12k schedule.')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.stop_after <= STEPS:
        parser.error('Choose a training update between 1 and 12000')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        require_owner()
        with (args.output / '.training.lock').open('a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(args)
    else:
        attempt = time.time_ns()
        command = [sys.executable, '-m', __spec__.name, *sys.argv[1:], '--worker']
        owners = args.output.with_name(args.output.name + '-owners')
        report = run_job(command, owners/f'{attempt}.log', timeout=9000, cap=None, reserve=8 * GIB,
                         cwd=Path.cwd(), cpu_cores=4)
        write(owners/f'{attempt}.json', report)
        admit_owner(report, True)


if __name__ == '__main__':
    main()
