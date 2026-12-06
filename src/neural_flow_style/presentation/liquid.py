"""Independent final surface rendering of a hashed LNST particle result."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from neural_flow_style.features.export import digest
from neural_flow_style.optimization.lnst import source_identity
from neural_flow_style.particles.cache import read_cache
from neural_flow_style.particles.surface import liquid_fields, surface_mesh, validate_closed


def execute(args, output):
    from neural_flow_style.rendering.liquid import LiquidRenderer, scene_config, network_image

    report = json.loads((args.run / 'report.json').read_text())
    if report.get('complete') is not True or report.get('passed') is not True:
        raise ValueError('Complete passing particle run required for final rendering')
    identity = report['identity']
    if identity['sources'] != source_identity() or identity['appearance'] != 'liquid' or identity['mode'] not in ('position', 'color'):
        raise ValueError('Current 3D liquid position/color result required')
    cache = Path(identity['cache'])
    if digest(cache / 'manifest.json') != identity['cache_manifest_sha256']:
        raise ValueError('Particle source manifest changed')
    metadata, frames = read_cache(cache)
    metadata.update(report.get('grid_metadata', {}))
    configuration = scene_config(metadata['domain'], args.material)
    if args.material == 'glossy' and report.get('mitsuba') and report['mitsuba']['configuration'] != configuration:
        raise ValueError('Optimization/final liquid scene configuration mismatch')
    entries, pictures = [], []
    for entry in report['evaluation']:
        path = (args.run / entry['path']).resolve()
        if not path.is_relative_to(args.run.resolve()) or digest(path) != entry['sha256']:
            raise ValueError('Particle result path/hash mismatch')
        with np.load(path, allow_pickle=False) as archive:
            result = {key: archive[key] for key in archive.files}
        source = frames[entry['source_index']]
        if not np.array_equal(source['ids'], result['ids']):
            raise ValueError('Result particle IDs differ from source')
        meshes, panels = [], []
        for label, values in (('source', source), ('stylized', source | {key: result[key] for key in ('positions', 'color')})):
            frame = {key: torch.from_numpy(value).to(args.device) for key, value in values.items()}
            density, colors = liquid_fields(frame, frame['color'], 'color', metadata)
            mesh = surface_mesh(density, colors, metadata['domain'], identity['isovalue'])
            closed = validate_closed(mesh)
            renderer = LiquidRenderer(mesh, configuration, film=(args.film_side, args.film_side),
                                     device=args.device, differentiable=False)
            radiance = renderer.mean(mesh, spp=args.spp, seed=2027 + entry['source_index'])
            prefix = output / (f"frame-{entry['source_index']:03d}-{label}")
            np.save(prefix.with_suffix('.npy'), radiance, allow_pickle=False)
            # EXR is the linear-radiance master; PNG is a fixed sRGB conversion.
            import mitsuba as mi
            mi.Bitmap(radiance).write(str(prefix.with_suffix('.exr')))
            encoded = network_image(torch.from_numpy(radiance), configuration['exposure_ev'])[0].permute(1, 2, 0).numpy()
            png = Image.fromarray(np.rint(encoded * 255).astype(np.uint8))
            png.save(prefix.with_suffix('.png'))
            np.savez_compressed(prefix.with_suffix('.npz'), vertices=mesh['vertices'].detach().cpu().numpy(),
                faces=mesh['faces'].cpu().numpy(), color=mesh['color'].detach().cpu().numpy())
            # Independent file readback of radiance and transfer-function output.
            from_exr = np.array(mi.Bitmap(str(prefix.with_suffix('.exr'))))
            if not np.array_equal(radiance, np.load(prefix.with_suffix('.npy'), allow_pickle=False)) or not np.array_equal(radiance, from_exr):
                raise ValueError('Liquid EXR/NPY radiance readback mismatch')
            if not np.array_equal(np.array(png), np.array(Image.open(prefix.with_suffix('.png')))):
                raise ValueError('Liquid PNG readback mismatch')
            panels.append(png)
            meshes.append({'label': label, 'mesh': closed, 'topology_sha256': mesh['topology_sha256'],
                'renderer': renderer.identity, 'files': {suffix: digest(prefix.with_suffix(suffix)) for suffix in ('.npy', '.exr', '.png', '.npz')}})
        comparison = Image.new('RGB', (args.film_side * 2, args.film_side))
        for index, panel in enumerate(panels):
            comparison.paste(panel, (index * args.film_side, 0))
        comparison.save(output / f"comparison-{entry['source_index']:03d}.png")
        pictures.append(comparison)
        entries.append({'source_index': entry['source_index'], 'panels': meshes})
    if len(pictures) > 1:
        palette_source = Image.new('RGB', (pictures[0].width, sum(picture.height for picture in pictures)))
        for index, picture in enumerate(pictures):
            palette_source.paste(picture, (0, index * picture.height))
        palette = palette_source.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        quantized = [picture.quantize(palette=palette, dither=Image.Dither.NONE) for picture in pictures]
        gif = output / 'sequence.gif'
        quantized[0].save(gif, save_all=True, append_images=quantized[1:], duration=120,
                          loop=0, optimize=False, disposal=2)
        with Image.open(gif) as movie:
            if movie.n_frames != len(pictures) or movie.info.get('loop') != 0:
                raise ValueError('Liquid GIF frame count/loop mismatch')
            for index, expected in enumerate(quantized):
                movie.seek(index)
                if movie.info.get('duration') != 120 or not np.array_equal(np.array(movie.convert('RGB')), np.array(expected.convert('RGB'))):
                    raise ValueError('Liquid GIF palette/timing readback mismatch')
    if digest(cache / 'manifest.json') != identity['cache_manifest_sha256'] or source_identity() != identity['sources']:
        raise ValueError('Source changed during final rendering')
    return {'complete': True, 'passed': True, 'run_report_sha256': digest(args.run / 'report.json'),
        'configuration': configuration, 'frames': entries, 'spp': args.spp, 'film_side': args.film_side,
        'scope': 'Closed liquid surface path tracing and lossless master/PNG readback; material water is a final-render variant'}
