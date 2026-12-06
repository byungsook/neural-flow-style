"""Mitsuba surface or volume display of a saved chocolate stylization frame."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from neural_flow_style.paths import PACKAGE_ROOT, RESOURCE_ROOT, ROOT


def execute(args, output):
    import numpy as np
    from PIL import Image
    import torch

    from neural_flow_style.features.export import digest
    from neural_flow_style.optimization.lnst import reconstruct
    from neural_flow_style.particles.cache import read_cache
    from neural_flow_style.presentation.surface_display import display_surface
    from neural_flow_style.rendering.liquid import LiquidRenderer, network_image

    report_path = args.run / 'report.json'
    report_hash = digest(report_path)
    report = json.loads(report_path.read_text())
    identity = report['identity']
    if (report.get('complete') is not True or report.get('passed') is not True
            or identity['example'] != 'chocolate' or identity['appearance'] != 'liquid'
            or identity['mode'] != 'position' or identity['liquid_preview'] != 'silhouette'):
        raise ValueError('Complete passing chocolate position/silhouette result required')
    # Rendering archived fields is independent of checkpoint admission. Source
    # reconstruction must still use the exact operators bound by that export.
    reconstruction_sources = ('optimization/lnst.py', 'particles/reconstruction.py',
                              'particles/cache.py', 'transport/primitives.py')
    for name in reconstruction_sources:
        if identity['sources'][name] != digest(PACKAGE_ROOT / name):
            raise ValueError('Source reconstruction operator differs from saved result: ' + name)
    matches = [entry for entry in report['evaluation'] if entry['source_index'] == args.frame]
    if len(matches) != 1:
        raise ValueError('Select exactly one saved source frame')
    entry = matches[0]
    result_path = (args.run / entry['path']).resolve()
    if not result_path.is_relative_to(args.run.resolve()) or digest(result_path) != entry['sha256']:
        raise ValueError('Saved chocolate result path/hash mismatch')
    cache = Path(identity['cache'])
    manifest_path = cache / 'manifest.json'
    if digest(manifest_path) != identity['cache_manifest_sha256']:
        raise ValueError('Chocolate source cache changed')
    metadata, frames = read_cache(cache)
    metadata.update(report['grid_metadata'])
    if len(metadata['domain']) != 3 or metadata['input_kind'] != 'simulation':
        raise ValueError('Three-dimensional simulated chocolate required')
    source = frames[args.frame]
    with np.load(result_path, allow_pickle=False) as archive:
        result = {key: archive[key] for key in archive.files}
    if not np.array_equal(source['ids'], result['ids']):
        raise ValueError('Chocolate particle ID correspondence changed')
    if not np.array_equal(result['positions'], source['positions'] + result['optimized_attribute']):
        raise ValueError('Saved particle position controls do not match the exported positions')
    config_path = RESOURCE_ROOT / ('configs/lnst-chocolate-display-v1.json' if args.representation == 'surface'
                                   else 'configs/lnst-chocolate-volume-v1.json')
    config = json.loads(config_path.read_text())
    studio = None
    if args.surface_look == 'studio':
        from neural_flow_style.presentation.chocolate_studio import STUDIO_PROFILE, studio_configuration

        studio = studio_configuration()
        config['glossy']['roughness'] = studio['roughness']
    surface_isovalue, smoothing = None, None
    if args.representation == 'surface':
        surface_isovalue = config['surface']['isovalue'] if args.isovalue is None else args.isovalue
        smoothing = config['surface']['smoothing_sigma_zyx_voxels'] if args.surface_smoothing is None else args.surface_smoothing
        config['surface'].update(isovalue=surface_isovalue, smoothing_sigma_zyx_voxels=list(smoothing))
    else:
        if args.volume_extinction_scale is not None:
            config['volume']['extinction_scale'] = args.volume_extinction_scale
        if args.volume_albedo is not None:
            config['volume']['albedo'] = args.volume_albedo
    config.update(domain_zyx=metadata['domain'], material='glossy' if args.representation == 'surface' else 'density_volume')
    bindings = {str(path): digest(path) for path in (
        report_path, manifest_path, result_path, config_path, Path(__file__).resolve(),
        PACKAGE_ROOT / 'presentation/surface_display.py', PACKAGE_ROOT / 'particles/surface.py',
        PACKAGE_ROOT / 'rendering/liquid.py', *(PACKAGE_ROOT / n for n in reconstruction_sources))}
    if args.representation == 'volume':
        bindings.update({str(PACKAGE_ROOT / name): digest(PACKAGE_ROOT / name) for name in
                         ('presentation/volume_display.py', 'rendering/scene.py', 'rendering/mitsuba.py')})
    if studio is not None:
        bindings.update({str(path): digest(path) for path in (
            STUDIO_PROFILE, PACKAGE_ROOT / 'presentation/chocolate_studio.py')})
    if config.get('show_simulation_obstacle'):
        scene_path = Path(metadata['raw_manifest']['path']).with_name('scene.json')
        if digest(scene_path) != metadata['simulation']['scene_sha256']:
            raise ValueError('Chocolate simulation scene changed')
        source_scene = json.loads(scene_path.read_text())
        obstacles = [body for body in source_scene['RigidBodies'] if not body['isWall']]
        if len(obstacles) != 1 or obstacles[0]['isDynamic']:
            raise ValueError('One static chocolate obstacle required')
        body = obstacles[0]
        geometry = Path(body['geometryFile']).resolve()
        geometry_hash = digest(geometry)
        if metadata['simulation']['geometry'].get(str(geometry)) != geometry_hash:
            raise ValueError('Chocolate obstacle geometry changed')
        bindings.update({str(scene_path): digest(scene_path), str(geometry): geometry_hash})
        config['context_objects'] = [dict(geometry_file=str(geometry), geometry_sha256=geometry_hash,
            translation=body['translation'], rotation_axis=body['rotationAxis'],
            rotation_angle=body['rotationAngle'], scale=body['scale'], reflectance_rgb=config['obstacle_rgb'])]
    colors = config['base_color_rgb']
    if not np.allclose(source['color'], colors, atol=1e-7) or not np.array_equal(source['color'], result['color']):
        raise ValueError('Display material requires the uniform source chocolate RGB')
    torch.set_num_threads(8)
    source_tensors = {key: torch.from_numpy(value).to(args.device) for key, value in source.items()}
    with torch.no_grad():
        source_density = reconstruct(source_tensors, torch.zeros_like(source_tensors['positions']), 'position', metadata)
        result_density = torch.from_numpy(result['density']).to(args.device)
        result_tensors = dict(source_tensors, positions=torch.from_numpy(result['positions']).to(args.device))
        reconstructed = reconstruct(result_tensors, torch.zeros_like(result_tensors['positions']), 'position', metadata)
        relative = float((reconstructed - result_density).norm() / result_density.norm())
        # Repeated native float32 CUDA scatter/convolution evaluations differ
        # by several ppm. This is a geometry consistency check, not checkpoint
        # or gradient admission. Render the exact saved field, never this repeat.
        if not np.isfinite(relative) or relative > 1e-4:
            raise ValueError('Rendered density differs from saved particle reconstruction')
        proxy = [1 - torch.exp(-identity['transmit'] * value.sum(2)) for value in (source_density, result_density)]
        proxy_pixels = [np.rint(value[0, 0].cpu().numpy().clip(0, 1) * 255).astype(np.uint8) for value in proxy]
        saved_preview_path = result_path.with_suffix('.png')
        saved_preview = np.array(Image.open(saved_preview_path))
        expected_proxy = np.stack([np.concatenate(proxy_pixels, axis=1)] * 3, axis=-1)
        if np.abs(saved_preview.astype(np.int16) - expected_proxy.astype(np.int16)).max() > 1:
            raise ValueError('Display comparison does not use the original Torch preview frame')
        bindings[str(saved_preview_path)] = digest(saved_preview_path)
        panels = []
        for label, density in (('source', source_density), ('stylized', result_density)):
            mesh = None
            if args.representation == 'surface':
                mesh = display_surface(density, metadata['domain'], colors, surface_isovalue, smoothing)
                renderer = LiquidRenderer(mesh, config, film=(args.film_side, args.film_side),
                                          device=args.device, differentiable=False)
                if studio is not None:
                    from neural_flow_style.presentation.chocolate_studio import attach_studio

                    renderer = attach_studio(renderer, studio)
            else:
                from neural_flow_style.presentation.volume_display import VolumeDisplay

                renderer = VolumeDisplay(density, config, (args.film_side, args.film_side), args.device, output,
                                         config['volume']['extinction_scale'], config['volume']['albedo'])
            # Use the actual sensor to check all corners, including the exterior collar.
            import mitsuba as mi
            from itertools import product
            cell = [extent / size for extent, size in zip(metadata['domain'][::-1], density.shape[2:][::-1])]
            for corner in product(*[(-spacing, extent + spacing) for spacing, extent in zip(cell, metadata['domain'][::-1])]):
                interaction = mi.Interaction3f()
                interaction.p = mi.Point3f(*corner)
                direction, _ = renderer.scene.sensors()[0].sample_direction(interaction, mi.Point2f(.5))
                uv = np.array(direction.uv).reshape(2) / args.film_side
                if not (np.all(uv >= .05) and np.all(uv <= .95)):
                    raise ValueError('Chocolate camera does not frame the full padded domain')
            radiance = (renderer.mean(mesh, spp=args.spp, seed=2027 + args.frame) if mesh is not None
                        else renderer.mean(spp=args.spp, seed=2027 + args.frame))
            prefix = output / label
            np.save(prefix.with_suffix('.npy'), radiance, allow_pickle=False)
            mi.Bitmap(radiance).write(str(prefix.with_suffix('.exr')))
            encoded = network_image(torch.from_numpy(radiance), config['exposure_ev'])[0].permute(1, 2, 0).numpy()
            png = Image.fromarray(np.rint(encoded * 255).astype(np.uint8))
            png.save(prefix.with_suffix('.png'))
            suffixes = ['.npy', '.exr', '.png']
            if mesh is not None:
                np.savez_compressed(prefix.with_suffix('.npz'), vertices=mesh['vertices'].cpu().numpy(),
                    faces=mesh['faces'].cpu().numpy(), normals=mesh['normals'].cpu().numpy(), color=mesh['color'].cpu().numpy())
                suffixes.append('.npz')
            if not np.array_equal(radiance, np.array(mi.Bitmap(str(prefix.with_suffix('.exr'))))):
                raise ValueError('Chocolate EXR/NPY mismatch')
            if not np.array_equal(np.array(png), np.array(Image.open(prefix.with_suffix('.png')))):
                raise ValueError('Chocolate PNG readback mismatch')
            panels.append(dict(label=label, renderer=renderer.identity,
                boundary=mesh['display_boundary'] if mesh is not None else None,
                topology_sha256=mesh['topology_sha256'] if mesh is not None else None,
                bounds_xyz=([mesh['vertices'].amin(0).tolist(), mesh['vertices'].amax(0).tolist()]
                            if mesh is not None else renderer.identity['bounds_xyz']),
                files={suffix: digest(prefix.with_suffix(suffix)) for suffix in suffixes}))
            print(json.dumps({'panel': label, 'representation': args.representation}), flush=True)
    if any(digest(Path(path)) != expected for path, expected in bindings.items()):
        raise ValueError('Chocolate inputs or render source changed during execution')
    return dict(complete=True, passed=True, source_index=args.frame, numerical_report_sha256=report_hash,
        numerical_identity=identity, input_sha256=bindings, source_cache_frame_sha256=metadata['frames'][args.frame]['sha256'],
        result_sha256=entry['sha256'], reconstruction_relative_l2=relative,
        configuration=config, panels=panels, film_side=args.film_side, spp=args.spp,
        surface_isovalue=surface_isovalue,
        surface_smoothing_sigma_zyx_voxels=list(smoothing) if smoothing is not None else None,
        representation=args.representation, liquid_meshing_executed=args.representation == 'surface',
        surface_look=args.surface_look, studio_configuration=studio,
        density_filter_executed=smoothing is not None and any(smoothing),
        optimization_executed=False, gradients_qualified=False,
        scope=('Actual Mitsuba path rendering of display-filtered copies of frozen source/optimized fields; final-only surface closure'
               if args.representation == 'surface' else
               'Actual Mitsuba volpath display of exact frozen source/optimized densities with an exterior vacuum collar; no liquid meshing or density filtering'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--frame', type=int, default=79, help='Saved zero-based source frame index')
    parser.add_argument('--film-side', type=int, default=512)
    parser.add_argument('--spp', type=int, default=4096)
    parser.add_argument('--representation', choices=('surface', 'volume'), default='surface',
                        help='Glossy meshed surface or translucent density volume without liquid meshing')
    parser.add_argument('--surface-look', choices=('baseline', 'studio'), default='baseline',
                        help='Baseline display or final-only studio backdrop, softboxes and lower roughness')
    parser.add_argument('--isovalue', type=float, help='Final surface threshold; default is the chocolate display preset (0.075)')
    parser.add_argument('--surface-smoothing', type=float, nargs=3, metavar=('Z', 'Y', 'X'),
                        help='Final-only Gaussian sigmas in 0..4 voxel units; default 2.5 1 1; use 0 0 0 for unfiltered meshing')
    parser.add_argument('--volume-extinction-scale', type=float,
                        help='Positive physical extinction multiplier for volume display; default 12.5')
    parser.add_argument('--volume-albedo', type=float, help='Volume scattering fraction in 0..1; default 0.9; zero gives absorption only')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--timeout', type=float, default=1800)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    import math
    if args.isovalue is not None and (not math.isfinite(args.isovalue) or args.isovalue <= 0):
        parser.error('Positive finite final surface threshold required')
    if args.surface_smoothing is not None and any(not math.isfinite(v) or not 0 <= v <= 4 for v in args.surface_smoothing):
        parser.error('Three finite surface smoothing sigmas in 0..4 voxel units required')
    if args.volume_extinction_scale is not None and (not math.isfinite(args.volume_extinction_scale) or args.volume_extinction_scale <= 0):
        parser.error('Positive finite volume extinction scale required')
    if args.volume_albedo is not None and (not math.isfinite(args.volume_albedo) or not 0 <= args.volume_albedo <= 1):
        parser.error('Finite volume albedo in 0..1 required')
    if args.representation == 'volume' and (args.isovalue is not None or args.surface_smoothing is not None):
        parser.error('Surface threshold/smoothing options require --representation surface')
    if args.representation == 'volume' and args.surface_look != 'baseline':
        parser.error('Studio surface look requires --representation surface')
    if args.representation == 'surface' and (args.volume_extinction_scale is not None or args.volume_albedo is not None):
        parser.error('Volume optical options require --representation volume')
    if args.frame < 0 or args.film_side < 16 or args.spp < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('Nonnegative frame and positive film, samples and timeout required')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs') or output == ROOT / 'outputs':
        parser.error('Use a fresh ignored outputs subdirectory')
    if not args.worker:
        from neural_flow_style.runtime.linux import GIB, run_job
        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', 'neural_flow_style.presentation.chocolate', *sys.argv[1:], '--worker'],
                        output / 'run.log', args.timeout, None, 8 * GIB, ROOT, cpu_cores=8)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        if owner['exit_code'] != 0 or not owner['reaped'] or owner['active_after_cleanup'] or owner['cleanup_errors']:
            raise RuntimeError('Chocolate render failed; preserve owner, log and diagnostic')
        return
    try:
        report = execute(args, output)
    except Exception as error:
        (output / 'report.json').write_text(json.dumps(dict(complete=False, passed=False, error=repr(error)), indent=2) + '\n')
        raise
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
