"""Production Mitsuba 3 `volpath` renderer for heterogeneous RGB + density VNCA volumes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from neural_flow_style.rendering.scene import (
    digest,
    encode_srgb,
    look_at,
    property_node,
    triple,
    validate_config,
    write_backdrop,
    write_volume,
)
from neural_flow_style.rendering.volume_orbit import orbit_camera


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB values in [0, 1] to linear RGB for physically based scattering."""
    x = np.clip(np.asarray(srgb, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def write_rgb_volume(path: Path, rgb_zyxc: np.ndarray) -> None:
    """Write a 3-channel float32 Mitsuba VOL v3 heterogeneous albedo grid."""
    if rgb_zyxc.ndim != 4 or rgb_zyxc.shape[-1] != 3:
        raise ValueError(f'Expected (D, H, W, 3) RGB volume, got {rgb_zyxc.shape}')
    depth, height, width, channels = rgb_zyxc.shape
    with Path(path).open('wb') as stream:
        stream.write(b'VOL\x03')
        stream.write(struct.pack('<5i6f', 1, width, height, depth, channels, 0, 0, 0, 1, 1, 1))
        payload = np.ascontiguousarray(rgb_zyxc, dtype='<f4').tobytes(order='C')
        stream.write(payload)


def neutralize_lights(config: dict) -> dict:
    """Convert colored studio lights to neutral white key/rim/fill lights on a deep dark studio background."""
    cfg = json.loads(json.dumps(config))
    cfg['environment_rgb'] = [0.003, 0.003, 0.004]
    for light in cfg['lights']:
        r, g, b = light['radiance_rgb']
        lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) * 2.2
        light['radiance_rgb'] = [round(lum, 4)] * 3
    return cfg


def colored_volume_xml(config: dict, preset: str, majorant: float, *, has_albedo_volume: bool = True) -> str:
    """Build a Mitsuba 3 `volpath` XML scene matching `rendering/scene.py` with optional RGB albedo grid."""
    quality = validate_config(config, preset)
    scene = ET.Element('scene', version='3.0.0')
    integrator = ET.SubElement(scene, 'integrator', type='volpath')
    for name in ('max_depth', 'rr_depth'):
        property_node(integrator, 'integer', name, config['integrator'][name])

    camera = config['camera']
    projection = camera.get('projection', 'perspective')
    sensor = ET.SubElement(scene, 'sensor', type=projection)
    if 'near_clip' in camera:
        for name in ('near_clip', 'far_clip'):
            property_node(sensor, 'float', name, camera[name])
    transform = look_at(sensor, camera)
    if projection == 'orthographic':
        transform.insert(0, ET.Element('scale', x=str(camera['half_width']), y=str(camera['half_width']), z='1'))
    else:
        property_node(sensor, 'float', 'fov', camera['fov_x'])
        property_node(sensor, 'string', 'fov_axis', 'x')
    sampler = ET.SubElement(sensor, 'sampler', type='independent')
    property_node(sampler, 'integer', 'sample_count', quality['spp'])
    film = ET.SubElement(sensor, 'film', type='hdrfilm')
    for name in ('width', 'height'):
        property_node(film, 'integer', name, quality[name])
    property_node(film, 'string', 'pixel_format', 'rgb')
    property_node(film, 'string', 'component_format', 'float32')
    ET.SubElement(film, 'rfilter', type='box')

    smoke = ET.SubElement(scene, 'shape', type='cube')
    extent = np.asarray(config['extent_xyz'])
    transform = ET.SubElement(smoke, 'transform', name='to_world')
    ET.SubElement(transform, 'scale', x=str(extent[0] / 2), y=str(extent[1] / 2), z=str(extent[2] / 2))
    ET.SubElement(transform, 'translate', x=str(extent[0] / 2), y=str(extent[1] / 2), z=str(extent[2] / 2))
    ET.SubElement(smoke, 'bsdf', type='null')
    medium = ET.SubElement(smoke, 'medium', type='heterogeneous', name='interior')
    property_node(medium, 'float', 'scale', config['medium']['extinction_scale'])
    phase = ET.SubElement(medium, 'phase', type='hg')
    property_node(phase, 'float', 'g', config['medium']['hg'])

    sigma_t = ET.SubElement(medium, 'volume', type='gridvolume', name='sigma_t')
    property_node(sigma_t, 'string', 'filename', 'density.vol')
    property_node(sigma_t, 'string', 'filter_type', 'trilinear')
    property_node(sigma_t, 'string', 'wrap_mode', 'clamp')
    property_node(sigma_t, 'boolean', 'raw', 'true')
    property_node(sigma_t, 'boolean', 'accel', 'false')
    property_node(sigma_t, 'float', 'max_value', majorant)
    vt = ET.SubElement(sigma_t, 'transform', name='to_world')
    ET.SubElement(vt, 'scale', x=str(extent[0]), y=str(extent[1]), z=str(extent[2]))

    if has_albedo_volume:
        albedo = ET.SubElement(medium, 'volume', type='gridvolume', name='albedo')
        property_node(albedo, 'string', 'filename', 'albedo.vol')
        property_node(albedo, 'string', 'filter_type', 'trilinear')
        property_node(albedo, 'string', 'wrap_mode', 'clamp')
        property_node(albedo, 'boolean', 'raw', 'true')
        property_node(albedo, 'boolean', 'accel', 'false')
        at = ET.SubElement(albedo, 'transform', name='to_world')
        ET.SubElement(at, 'scale', x=str(extent[0]), y=str(extent[1]), z=str(extent[2]))
    else:
        albedo_val = config['medium']['albedo']
        if isinstance(albedo_val, (list, tuple)):
            property_node(medium, 'rgb', 'albedo', triple(albedo_val))
        else:
            property_node(medium, 'rgb', 'albedo', albedo_val)

    if 'backdrop' in config:
        backdrop = config['backdrop']
        sweep = ET.SubElement(scene, 'shape', type='ply')
        property_node(sweep, 'string', 'filename', 'backdrop.ply')
        material = ET.SubElement(sweep, 'bsdf', type='roughplastic')
        property_node(material, 'string', 'distribution', 'ggx')
        property_node(material, 'float', 'alpha', backdrop['roughness'])
        property_node(material, 'rgb', 'diffuse_reflectance', triple(backdrop['reflectance_rgb']))

    environment = ET.SubElement(scene, 'emitter', type='constant')
    property_node(environment, 'rgb', 'radiance', triple(config['environment_rgb']))
    for light in config['lights']:
        rectangle = ET.SubElement(scene, 'shape', type='rectangle', id=light['name'])
        transform = ET.SubElement(rectangle, 'transform', name='to_world')
        ET.SubElement(transform, 'scale', x=str(light['half_size'][0]), y=str(light['half_size'][1]), z='1')
        ET.SubElement(transform, 'lookat', origin=triple(light['origin']), target=triple(light['target']), up='0, 1, 0')
        emitter = ET.SubElement(rectangle, 'emitter', type='area')
        property_node(emitter, 'rgb', 'radiance', triple(light['radiance_rgb']))

    ET.indent(scene)
    return ET.tostring(scene, encoding='unicode') + '\n'


def render_vnca_npz(
    npz_path: Path,
    scene_config_path: Path,
    output_dir: Path,
    *,
    yaws: list[float] = [0.0],
    elevation: float = 0.0,
    preset: str = 'preview',
    spp: int | None = None,
    width: int | None = None,
    height: int | None = None,
    albedo_gain: float = 0.94,
    neutral_lights: bool | None = None,
    exposure_ev: float | None = None,
    no_backdrop: bool = False,
    orbit_lights: bool = False,
    variant: str = 'cuda_ad_rgb',
) -> dict:
    """Render one `.npz` (containing `density` and optional `rgb`) in Mitsuba 3 `volpath`."""
    import mitsuba as mi

    mi.set_variant(variant)
    base_config = json.loads(Path(scene_config_path).read_text())
    if spp is not None:
        base_config['presets'][preset]['spp'] = int(spp)
        base_config['presets'][preset]['batch_spp'] = min(int(spp), base_config['presets'][preset]['batch_spp'])
    if width is not None:
        base_config['presets'][preset]['width'] = int(width)
    if height is not None:
        base_config['presets'][preset]['height'] = int(height)
    if exposure_ev is not None:
        base_config['exposure_ev'] = float(exposure_ev)
    if no_backdrop and 'backdrop' in base_config:
        del base_config['backdrop']

    with np.load(npz_path, allow_pickle=False) as archive:
        density = archive['density'].astype(np.float32)
        if density.ndim == 4:
            density = density[0]
        # Flip Y from top-down cache convention to Mitsuba bottom-up world Y.
        density = np.ascontiguousarray(density[:, ::-1, :])
        rgb = None
        if 'rgb' in archive.files:
            rgb_srgb = archive['rgb'].astype(np.float32)[:, ::-1, :, :]
            rgb = np.ascontiguousarray(np.clip(srgb_to_linear(rgb_srgb) * albedo_gain, 0.02, 0.96))

    if neutral_lights is None:
        neutral_lights = rgb is not None
    if neutral_lights:
        base_config = neutralize_lights(base_config)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vol_path = output_dir / 'density.vol'
    if vol_path.exists():
        vol_path.unlink()
    write_volume(vol_path, density)
    if rgb is not None:
        write_rgb_volume(output_dir / 'albedo.vol', rgb)
    if 'backdrop' in base_config:
        backdrop_path = output_dir / 'backdrop.ply'
        if backdrop_path.exists():
            backdrop_path.unlink()
        write_backdrop(backdrop_path, base_config['backdrop'])

    majorant = max(float(density.max()) * 1.05, 1e-3)
    quality = validate_config(base_config, preset)
    batches = max(1, quality['spp'] // quality['batch_spp'])
    rendered = []
    for idx, yaw in enumerate(yaws):
        cfg = json.loads(json.dumps(base_config))
        cfg['camera'] = orbit_camera(base_config['camera'], float(yaw), float(elevation))
        if orbit_lights:
            pivot = base_config['camera']['target']
            for light in cfg['lights']:
                rot_orig = orbit_camera({'origin': light['origin'], 'target': pivot, 'up': [0.0, 1.0, 0.0]},
                                        float(yaw), 0.0)['origin']
                rot_targ = orbit_camera({'origin': light['target'], 'target': pivot, 'up': [0.0, 1.0, 0.0]},
                                        float(yaw), 0.0)['origin']
                light['origin'] = rot_orig
                light['target'] = rot_targ
        xml_path = output_dir / f'scene-{idx:02d}.xml'
        xml_path.write_text(colored_volume_xml(cfg, preset, majorant, has_albedo_volume=(rgb is not None)))
        scene = mi.load_file(str(xml_path), optimize=False)
        t0 = time.monotonic()
        acc = np.zeros((quality['height'], quality['width'], 3), dtype=np.float64)
        for b_idx in range(batches):
            acc += np.array(mi.render(scene, spp=quality['batch_spp'], seed=cfg['seed'] + 31 * b_idx)) / batches
        linear = acc.astype(np.float32)
        png_path = output_dir / f'yaw-{int(round(yaw)):+04d}.png'
        Image.fromarray(encode_srgb(linear, cfg['exposure_ev'])).save(png_path)
        rendered.append({'yaw': float(yaw), 'elevation': float(elevation), 'png': png_path.name,
                         'sha256': digest(png_path), 'seconds': time.monotonic() - t0})
        print(json.dumps(rendered[-1]), flush=True)

    report = {'schema_version': 1, 'complete': True, 'passed': True, 'npz': str(npz_path),
              'npz_sha256': digest(npz_path), 'scene_sha256': digest(scene_config_path),
              'has_rgb_albedo': rgb is not None, 'neutral_lights': bool(neutral_lights),
              'orbit_lights': bool(orbit_lights), 'variant': variant, 'preset': preset,
              'quality': quality, 'views': rendered}
    (output_dir / 'render-report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--npz', type=Path, required=True)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--yaws', type=float, nargs='+', default=[0.0])
    parser.add_argument('--elevation', type=float, default=0.0)
    parser.add_argument('--preset', default='preview')
    parser.add_argument('--spp', type=int)
    parser.add_argument('--width', type=int)
    parser.add_argument('--height', type=int)
    parser.add_argument('--albedo-gain', type=float, default=0.94)
    parser.add_argument('--neutral-lights', action='store_true', default=None)
    parser.add_argument('--keep-lights', dest='neutral_lights', action='store_false')
    parser.add_argument('--exposure-ev', type=float)
    parser.add_argument('--no-backdrop', action='store_true')
    parser.add_argument('--orbit-lights', action='store_true')
    parser.add_argument('--variant', default='cuda_ad_rgb')
    args = parser.parse_args()
    render_vnca_npz(
        args.npz, args.scene, args.output, yaws=args.yaws, elevation=args.elevation,
        preset=args.preset, spp=args.spp, width=args.width, height=args.height,
        albedo_gain=args.albedo_gain, neutral_lights=args.neutral_lights,
        exposure_ev=args.exposure_ev, no_backdrop=args.no_backdrop,
        orbit_lights=args.orbit_lights, variant=args.variant,
    )


if __name__ == '__main__':
    main()
