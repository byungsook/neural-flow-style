"""Optional ENST known-camera optimization using actual Mitsuba density VJPs.

`check` qualifies the native density/style derivative. `full` starts from source
density; `fine` starts from an immutable exported ENST density. These camera-
specific adaptations use scattering RGB images and the shared final scene.
They are separate from the paper's absorption/CDF training objective.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.features.enst import DEFAULT_LAYERS, ENSTStyleLoss, ENSTVGG19
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.checkpoint import save_checkpoint
from neural_flow_style.optimization.enst import modulate_density
from neural_flow_style.optimization.enst_training import GIB, configure_torch, cpu_tree, device_identity, read_style, source_identity, storage_admit
from neural_flow_style.paths import PACKAGE_ROOT, RESOURCE_ROOT
from neural_flow_style.rendering.scene import validate_config


class DensityProfile:
    @staticmethod
    def deform(source, control, parameters):
        return modulate_density(source, control, minimum=0., maximum=parameters['maximum_scale'])


def configuration(args):
    budgets = (args.primal_spp, args.reverse_spp, args.evaluation_spp, args.gate_spp)
    if (args.frame < 0 or args.updates < 1 or min(args.film) < 32 or args.batch_spp < 1
            or any(value < args.batch_spp or value % args.batch_spp for value in budgets)
            or not math.isfinite(args.maximum_scale) or args.maximum_scale <= 1
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or args.style_size < 32
            or args.artifact_gib < 1 or args.mode == 'fine' and args.initial_density is None):
        raise ValueError('Valid film/SPP budgets, bounds, learning rate and fine initialization required')
    return {'frame': args.frame, 'film': list(args.film), 'batch_spp': args.batch_spp,
            'primal_spp': args.primal_spp, 'reverse_spp': args.reverse_spp,
            'evaluation_spp': args.evaluation_spp, 'gate_spp': args.gate_spp,
            'maximum_scale': args.maximum_scale, 'style_size': args.style_size, 'style_grayscale': args.style_grayscale,
            'layers': list(DEFAULT_LAYERS), 'variant': args.variant, 'hide_emitters': True,
            'image_objective': 'Actual scattering RGB, fixed scene exposure/sRGB, official VGG19 Gram; no absorption/CDF proxy'}


def bindings(args, cache):
    extra = ('optimization.enst_mitsuba', 'rendering.mitsuba', 'rendering.scene')
    return {'source': {**source_identity(), **{name: digest(PACKAGE_ROOT / Path(name.replace('.', '/')).with_suffix('.py')) for name in extra}},
            'cache': cache.identity, 'model_manifest_sha256': digest(args.model / 'model.json'),
            'model_weights_sha256': digest(args.model / 'features.pt'), 'style_sha256': digest(args.style),
            'scene_sha256': digest(args.scene), 'execution': device_identity(args.device), 'configuration': configuration(args)}


def execute(args):
    from neural_flow_style.rendering.mitsuba import Renderer, image_for_network

    configure_torch(257)
    cache = DensityFrames(args.cache)
    if args.frame not in cache.frames:
        raise ValueError('Required native source frame is missing')
    identity = bindings(args, cache)
    scene = json.loads(args.scene.read_text())
    validate_config(scene, 'production')
    if any(quality['width'] * args.film[1] != quality['height'] * args.film[0] for quality in scene['presets'].values()):
        raise ValueError('Mitsuba optimization and final-render film aspects must match')
    original = torch.from_numpy(cache.load(args.frame))[None].to(args.device)
    source = original
    initial = None
    if args.mode == 'fine':
        with np.load(args.initial_density, allow_pickle=False) as archive:
            if set(archive.files) != {'density'}:
                raise ValueError('Fine initialization requires an ENST scalar density export')
            values = archive['density'].copy()
        if (values.shape != tuple(original.shape[1:]) or values.dtype != np.float32
                or not np.isfinite(values).all() or float(values.min()) < 0):
            raise ValueError('Finite native float32 fine initialization required')
        source = torch.from_numpy(values)[None].to(args.device)
        initial = {'path': str(args.initial_density.resolve()), 'sha256': digest(args.initial_density)}
    if float(source.max()) == 0:
        raise ValueError('Mitsuba derivative check requires nonempty source density')
    args.output.mkdir(parents=True, exist_ok=False)
    model = ENSTVGG19(args.model).to(args.device)
    objective = ENSTStyleLoss(model, read_style(args.style, args.style_size, args.device, args.style_grayscale))
    majorant = float(source.max()) * args.maximum_scale * 1.05
    renderer = Renderer(scene, args.film, source, majorant, args.variant, args.output, hide_emitters=True)
    physical = {'primal_spp': args.primal_spp, 'reverse_spp': args.reverse_spp,
                'batch_spp': args.batch_spp, 'seed': 257}
    report = {'schema_version': 1, 'passed': False, 'complete': False, 'mode': args.mode, 'identity': identity,
              'initialization': initial, 'integrator': renderer.provenance, 'density_majorant': majorant,
              'control': 'Bounded density multiplier; geometry of the admitted initialization stays fixed',
              'scope': 'Actual native Mitsuba scattering density VJP and RGB style objective; known-camera adaptation'}
    run_identity = {'gate_profile': identity, 'mode': args.mode, 'initialization': initial,
                    'updates': args.updates, 'learning_rate': args.learning_rate}
    report['run_identity'] = run_identity
    began = time.perf_counter()

    def loss(scale, spp, seed):
        with torch.no_grad():
            image = renderer.mean(source * scale, spp, seed, args.batch_spp)
            return float(objective(image_for_network(torch.from_numpy(image).to(args.device), scene)))

    try:
        if args.mode == 'check':
            scale = 1.1
            control = torch.full_like(source, scale)
            derivative, value = renderer.derivative(DensityProfile, source, control, {'maximum_scale': args.maximum_scale},
                                                      objective, dict(physical, primal_spp=args.gate_spp, reverse_spp=args.gate_spp), 0)
            actual = float(derivative.double().sum())
            ladder = []
            for epsilon in (.05, .025, .0125):
                samples = []
                for seed in (9317, 18271):
                    samples.append((loss(scale + epsilon, args.gate_spp, seed) - loss(scale - epsilon, args.gate_spp, seed)) / (2 * epsilon))
                finite_difference = float(np.mean(samples))
                ladder.append({'epsilon': epsilon, 'samples': samples, 'finite_difference': finite_difference,
                               'relative_error': abs(finite_difference - actual) / max(abs(finite_difference), abs(actual), 1e-12)})
            if not any(math.isclose(item['finite_difference'], actual, rel_tol=.05, abs_tol=1e-5) for item in ladder):
                raise ValueError('Native actual Mitsuba density/style finite-difference gate failed')
            report['derivative'] = {'directional_autograd': actual, 'ladder': ladder, 'loss': value,
                                    'scope': 'Native global density-scale direction, two paired-seed finite-difference streams; Monte Carlo tolerance .05'}
        else:
            if args.checks is None:
                raise ValueError('Actual Mitsuba optimization requires --checks from the current native check')
            certificate = json.loads(args.checks.read_text())
            from neural_flow_style.diagnostics.examples import admit_owner
            owner_path = args.checks.parent.parent / (args.checks.parent.name + '-owner') / 'owner.json'
            admit_owner(json.loads(owner_path.read_text()), True)
            if certificate.get('passed') is not True or certificate.get('identity') != identity or certificate.get('mode') != 'check':
                raise ValueError('Mitsuba source/cache/artwork/scene/device/profile certificate changed')
            report['checks_sha256'] = digest(args.checks)
            control = torch.ones_like(source, requires_grad=True)
            optimizer = torch.optim.Adam([control], lr=args.learning_rate)
            rng = np.random.RandomState(257)
            parameters = {'maximum_scale': args.maximum_scale}
            report['before'] = loss(1., args.evaluation_spp, 817271)
            report['history'] = []
            state_dir = args.output / 'state'
            state_dir.mkdir()
            for step in range(args.updates):
                storage_admit(args.output, additional=source.numel() * 4 * 4 + 8 * 1024**2, cap=args.artifact_gib * GIB)
                derivative, value = renderer.derivative(DensityProfile, source, control, parameters, objective, physical, step)
                optimizer.zero_grad(set_to_none=True)
                control.grad = derivative
                optimizer.step()
                with torch.no_grad():control.clamp_(0., args.maximum_scale)
                item = {'step': step + 1, 'loss': value, 'gradient_norm': float(derivative.norm())}
                report['history'].append(item)
                prior = json.loads((state_dir / 'checkpoint.json').read_text()).get('previous') if (state_dir / 'checkpoint.json').exists() else None
                save_checkpoint(state_dir, {'control': cpu_tree(control), 'optimizer': cpu_tree(optimizer.state_dict())},
                                rng, 0, step + 1, report['history'][-32:], run_identity, compression=True)
                if prior:
                    receipt = state_dir / prior
                    metadata = json.loads(receipt.read_text())
                    payload = receipt.with_suffix('.pt')
                    if metadata['identity'] != run_identity or digest(payload) != metadata['sha256']:
                        raise ValueError('Changed optional checkpoint cannot be retired')
                    with (state_dir / 'retention.jsonl').open('a') as stream:
                        stream.write(json.dumps({'receipt': prior, 'sha256': metadata['sha256'], 'reason': 'Latest and previous actual Mitsuba states retained'}) + '\n')
                    payload.unlink()
                print(json.dumps(item), flush=True)
            with torch.no_grad():
                density = DensityProfile.deform(source, control, parameters)
                image = renderer.mean(density, args.evaluation_spp, 817271, args.batch_spp)
                report['after'] = float(objective(image_for_network(torch.from_numpy(image).to(args.device), scene)))
                values = density.cpu().numpy()[0]
            path = args.output / f'{args.frame:03d}.npz'
            np.savez_compressed(path, density=values)
            with np.load(path, allow_pickle=False) as archive:
                if not np.array_equal(archive['density'], values):raise ValueError('Mitsuba density export did not roundtrip exactly')
            report['saved'] = [{'frame': args.frame, 'path': path.name, 'sha256': digest(path)}]
            report.update(grid_xyz=list(reversed(cache.shape_zyx)), frame_count=1, cache=cache.identity)
        cache.verify()
        if bindings(args, cache) != identity or initial and digest(args.initial_density) != initial['sha256']:
            raise ValueError('Mitsuba ENST numerical source, inputs or profile changed')
        report.update(passed=True, complete=True, storage=storage_admit(args.output, cap=args.artifact_gib * GIB))
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter() - began
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'model', 'style', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--scene', type=Path, default=RESOURCE_ROOT / 'configs/enst-smoke-perspective-v1.json')
    parser.add_argument('--mode', choices=('check', 'full', 'fine'), default='check')
    parser.add_argument('--checks', type=Path)
    parser.add_argument('--initial-density', type=Path)
    parser.add_argument('--frame', type=int, default=70)
    parser.add_argument('--film', nargs=2, type=int, default=(64, 96), metavar=('WIDTH', 'HEIGHT'))
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--variant', choices=('cuda_ad_rgb', 'llvm_ad_rgb'), default='cuda_ad_rgb')
    parser.add_argument('--maximum-scale', type=float, default=2.)
    parser.add_argument('--updates', type=int, default=20)
    parser.add_argument('--learning-rate', type=float, default=.01)
    parser.add_argument('--style-size', type=int, default=256)
    parser.add_argument('--style-grayscale', action='store_true')
    for name, default in (('batch-spp', 256), ('primal-spp', 512), ('reverse-spp', 512), ('evaluation-spp', 4096), ('gate-spp', 8192)):
        parser.add_argument('--' + name, type=int, default=default)
    parser.add_argument('--artifact-gib', type=int, default=2)
    parser.add_argument('--python', type=Path, help='Python from the separately locked Mitsuba environment')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    configuration(args)
    if (args.variant == 'cuda_ad_rgb') != (args.device == 'cuda'):
        parser.error('Mitsuba variant and Torch device must match')
    if args.worker:
        execute(args)
        return
    from neural_flow_style.runtime.execution import launch_worker
    owner_dir = args.output.parent / (args.output.name + '-owner')
    executable = str(args.python.absolute()) if args.python else sys.executable
    launch_worker(
        [executable, '-m', 'neural_flow_style.optimization.enst_mitsuba', *sys.argv[1:], '--worker'],
        owner_dir, timeout=24 * 3600, cpu_cores=8,
    )


if __name__ == '__main__':
    main()
