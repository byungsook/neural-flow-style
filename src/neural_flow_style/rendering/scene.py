"""Offline Mitsuba teaser rendering; no neural model, optimization or AD bridge."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import RESOURCE_ROOT

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

from neural_flow_style.paths import ROOT
from neural_flow_style.runtime.execution import digest
LAYOUTS = ('tnst', 'public', 'world')


def write_json(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def read_density(path, key, layout):
    if layout not in LAYOUTS:
        raise ValueError('Explicit tnst/public/world layout required')
    if Path(path).suffix.lower() == '.npz':
        if not key:
            raise ValueError('NPZ requires an explicit array key')
        with np.load(path, allow_pickle=False) as archive:
            array = archive[key]
    elif Path(path).suffix.lower() == '.npy' and key is None:
        array = np.load(path, allow_pickle=False)
    else:
        raise ValueError('Use NPY without a key or NPZ with an explicit key')
    while array.ndim > 3 and array.shape[0] == 1:
        array = array[0]
    if (array.ndim != 3 or min(array.shape) < 2 or array.dtype != np.float32
            or not np.isfinite(array).all() or np.any(array < 0) or array.max() <= 0):
        raise ValueError('Nonempty finite nonnegative float32 ZYX density required')
    if layout == 'tnst':
        array = array[:, ::-1, :]
    return np.ascontiguousarray(array)


def validate_config(config, preset):
    if config['schema_version'] != 1 or preset not in config['presets']:
        raise ValueError('Unknown scene schema or quality preset')
    if config['integrator']['type'] != 'volpath':
        raise ValueError('Render-only volpath integrator required')
    vectors = [config['extent_xyz'], config['environment_rgb']]
    camera = config['camera']
    vectors += [camera['origin'], camera['target'], camera['up']]
    for light in config['lights']:
        vectors += [light['origin'], light['target'], light['radiance_rgb']]
        if len(light['half_size']) != 2 or not all(np.isfinite(value) and value > 0 for value in light['half_size']):
            raise ValueError('Positive area-light half sizes required')
    if any(len(vector) != 3 or not np.isfinite(vector).all() for vector in vectors):
        raise ValueError('Finite XYZ/RGB triples required')
    projection = camera.get('projection', 'perspective')
    if projection not in ('perspective', 'orthographic'):
        raise ValueError('Perspective or orthographic camera required')
    camera_scale = camera['fov_x'] if projection == 'perspective' else camera['half_width']
    if (min(config['extent_xyz']) <= 0 or not np.isfinite(camera_scale)
            or (not 0 < camera_scale < 180 if projection == 'perspective' else camera_scale <= 0)):
        raise ValueError('Positive extent and valid camera field of view or half width required')
    if 'near_clip' in camera or 'far_clip' in camera:
        near, far = camera.get('near_clip'), camera.get('far_clip')
        if (any(type(v) not in (float, int) or not np.isfinite(v) for v in (near, far))
                or not 0 < near < far):
            raise ValueError('Camera clipping requires finite near and far distances with 0 < near < far')
    for view in [camera, *config['lights']]:
        forward = np.subtract(view['target'], view['origin'])
        if np.linalg.norm(np.cross(forward, view.get('up', [0, 1, 0]))) < 1e-10:
            raise ValueError('Nondegenerate look-at basis required')
    medium = config['medium']
    scalars = [medium['extinction_scale'], medium['albedo'], medium['hg'], config['exposure_ev'], camera_scale]
    if (not np.isfinite(scalars).all() or medium['extinction_scale'] <= 0
            or not 0 <= medium['albedo'] <= 1 or not -1 < medium['hg'] < 1):
        raise ValueError('Invalid medium or exposure')
    if min(config['environment_rgb']) < 0 or any(min(light['radiance_rgb']) < 0 for light in config['lights']):
        raise ValueError('Negative radiance is not allowed')
    if 'backdrop' in config:
        backdrop = config['backdrop']
        dimensions = [backdrop[name] for name in ('floor_y', 'half_width', 'front_z', 'bend_z', 'radius', 'wall_height')]
        if (not np.isfinite(dimensions).all() or backdrop['half_width'] <= 0
                or backdrop['radius'] <= 0 or backdrop['front_z'] <= backdrop['bend_z']
                or backdrop['wall_height'] <= backdrop['radius'] or backdrop['floor_y'] > 0):
            raise ValueError('Invalid studio backdrop dimensions or floor above volume')
        if type(backdrop['segments']) is not int or not 8 <= backdrop['segments'] <= 256:
            raise ValueError('Backdrop requires 8 to 256 bend segments')
        reflectance = backdrop['reflectance_rgb']
        if (len(reflectance) != 3 or not np.isfinite(reflectance).all()
                or min(reflectance) < 0 or max(reflectance) > 1
                or not np.isfinite(backdrop['roughness']) or not 0 < backdrop['roughness'] <= 1):
            raise ValueError('Invalid backdrop reflectance or roughness')
    quality = config['presets'][preset]
    if any(type(quality[name]) is not int or quality[name] <= 0 for name in ('width', 'height', 'spp', 'batch_spp')):
        raise ValueError('Positive integer film and sample settings required')
    batches = quality['spp'] // quality['batch_spp']
    if quality['spp'] % quality['batch_spp'] or batches < 2 or batches % 2:
        raise ValueError('SPP must split into two equal disjoint sets of batches')
    if type(config['seed']) is not int or not 0 <= config['seed'] < 2**32 - 31 * batches:
        raise ValueError('Seed sequence outside uint32 range')
    for name in ('max_depth', 'rr_depth'):
        if type(config['integrator'][name]) is not int or config['integrator'][name] <= 0:
            raise ValueError('Positive integer depth settings required')
    return quality


def prepare_manifest(trial, source, frame, output):
    trial = Path(trial).resolve()
    report_path = trial / 'run/report.json'
    report = json.loads(report_path.read_text())
    if not report.get('complete') or not report.get('passed'):
        raise ValueError('Completed passing TNST trial required')
    entries = [entry for entry in report['evaluation'] if entry['frame'] == frame]
    if len(entries) != 1:
        raise ValueError('Requested frame must occur exactly once')
    entry = entries[0]
    path = (trial / 'run' / entry['path']).resolve()
    if not path.is_relative_to(trial / 'run') or digest(path) != entry['sha256']:
        raise ValueError('Saved TNST frame hash/path mismatch')
    records = [dict(label='source', path=str(Path(source).resolve()), key='density', layout='tnst'),
               dict(label=report['example']['name'], path=str(path), key='density', layout='tnst')]
    shapes = []
    for record in records:
        record['sha256'] = digest(record['path'])
        shapes.append(read_density(record['path'], record['key'], record['layout']).shape)
    if shapes[0] != shapes[1]:
        raise ValueError('Source and result must have identical grid shapes')
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(schema_version=1, inputs=records, frame=frame,
                           profile=report['profile'], trial_report_sha256=digest(report_path),
                           scene_sha256=report.get('identity', {}).get('scene_sha256'),
                           scope='Offline display only; source pairing is supplied by the caller'))


def validate_manifest_scene(manifest_path, config_path):
    expected = json.loads(Path(manifest_path).read_text()).get('scene_sha256')
    if expected and digest(config_path) != expected:
        raise ValueError('Final rendering requires the same scene as Mitsuba optimization')


def load_inputs(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest['schema_version'] != 1 or not manifest['inputs']:
        raise ValueError('A nonempty version1 input manifest is required')
    records, labels, shape = [], set(), None
    for record in manifest['inputs']:
        label = record['label']
        if not re.fullmatch('[a-z][a-z0-9-]{0,47}', label) or label in labels:
            raise ValueError('Unique safe lowercase labels required')
        labels.add(label)
        path = (manifest_path.parent / record['path']).resolve()
        if digest(path) != record['sha256']:
            raise ValueError('Input SHA256 mismatch: ' + str(path))
        density = read_density(path, record.get('key'), record['layout'])
        if shape is not None and shape != density.shape:
            raise ValueError('Matched renders require identical density grid shapes')
        shape = density.shape
        records.append({**record, 'path': str(path), 'shape_zyx': list(shape),
                        'maximum_density': float(density.max()), 'volume_storage_bound': volume_storage_bound(density)})
    return records


def volume_storage_bound(density):
    """Conservative allocated-byte bound for the sparse VOL writer, including its header."""
    data = np.ascontiguousarray(density, dtype='<f4').view(np.uint8).ravel()
    end = len(data) // 4096 * 4096
    blocks = int(np.count_nonzero(data[:end].reshape(-1, 4096).any(axis=1))) + int(data[end:].any())
    return min((len(data) + 48 + 4095) // 4096 * 4096, (2 * blocks + 1) * 4096)


def write_volume(path, density):
    depth, height, width = density.shape
    with Path(path).open('xb') as stream:
        stream.write(b'VOL\x03')
        stream.write(struct.pack('<5i6f', 1, width, height, depth, 1, 0, 0, 0, 1, 1, 1))
        payload = memoryview(density.astype('<f4', copy=False).ravel(order='C')).cast('B')
        # Keep native vacuum regions sparse while preserving the exact VOL bytes.
        for offset in range(0, len(payload), 4096):
            block = payload[offset:offset + 4096]
            if not any(block):
                stream.seek(len(block), 1)
            else:
                stream.write(block)
        stream.truncate()


def write_backdrop(path, backdrop):
    floor = backdrop['floor_y']
    radius = backdrop['radius']
    bend = backdrop['bend_z']
    profile = [(floor, backdrop['front_z'], 1.0, 0.0), (floor, bend, 1.0, 0.0)]
    for angle in np.linspace(0, np.pi/2, backdrop['segments']+1)[1:]:
        profile.append((floor+radius*(1-np.cos(angle)), bend-radius*np.sin(angle),
                        np.cos(angle), np.sin(angle)))
    profile.append((floor+backdrop['wall_height'], bend-radius, 0.0, 1.0))
    vertices = [(side*backdrop['half_width'], height, depth, 0.0, normal_y, normal_z)
                for height, depth, normal_y, normal_z in profile for side in (-1, 1)]
    faces = [(2*index, 2*index+1, 2*index+2) for index in range(len(profile)-1)]
    faces += [(2*index+1, 2*index+3, 2*index+2) for index in range(len(profile)-1)]
    with Path(path).open('x', encoding='ascii') as stream:
        stream.write('ply\nformat ascii 1.0\nelement vertex '+str(len(vertices))+'\n')
        for name in ('x', 'y', 'z', 'nx', 'ny', 'nz'):
            stream.write('property float '+name+'\n')
        stream.write('element face '+str(len(faces))+'\nproperty list uchar int vertex_indices\nend_header\n')
        for vertex in vertices:
            stream.write(' '.join(format(value, '.9g') for value in vertex)+'\n')
        for face in faces:
            stream.write('3 '+' '.join(str(value) for value in face)+'\n')


def property_node(parent, tag, name, value):
    return ET.SubElement(parent, tag, name=name, value=str(value))


def triple(vector):
    return ', '.join(str(float(value)) for value in vector)


def look_at(parent, view):
    transform = ET.SubElement(parent, 'transform', name='to_world')
    ET.SubElement(transform, 'lookat', origin=triple(view['origin']), target=triple(view['target']),
                  up=triple(view.get('up', [0, 1, 0])))
    return transform


def scene_xml(config, preset, majorant):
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
        # Mitsuba's orthographic plane spans [-1, 1] horizontally; film aspect
        # determines its vertical extent. Scale locally before the look-at.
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
    ET.SubElement(transform, 'scale', x=str(extent[0]/2), y=str(extent[1]/2), z=str(extent[2]/2))
    ET.SubElement(transform, 'translate', x=str(extent[0]/2), y=str(extent[1]/2), z=str(extent[2]/2))
    ET.SubElement(smoke, 'bsdf', type='null')
    medium = ET.SubElement(smoke, 'medium', type='heterogeneous', name='interior')
    property_node(medium, 'float', 'scale', config['medium']['extinction_scale'])
    property_node(medium, 'rgb', 'albedo', config['medium']['albedo'])
    phase = ET.SubElement(medium, 'phase', type='hg')
    property_node(phase, 'float', 'g', config['medium']['hg'])
    volume = ET.SubElement(medium, 'volume', type='gridvolume', name='sigma_t')
    property_node(volume, 'string', 'filename', 'density.vol')
    property_node(volume, 'string', 'filter_type', 'trilinear')
    property_node(volume, 'string', 'wrap_mode', 'clamp')
    property_node(volume, 'boolean', 'raw', 'true')
    property_node(volume, 'boolean', 'accel', 'false')
    property_node(volume, 'float', 'max_value', majorant)
    transform = ET.SubElement(volume, 'transform', name='to_world')
    ET.SubElement(transform, 'scale', x=str(extent[0]), y=str(extent[1]), z=str(extent[2]))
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


def encode_srgb(linear, exposure_ev):
    if not np.isfinite(linear).all() or np.any(linear < 0):
        raise ValueError('Finite nonnegative linear radiance required')
    exposed = linear * 2.0**exposure_ev
    encoded = np.where(exposed <= .0031308, exposed * 12.92, 1.055 * exposed**(1/2.4) - .055)
    return np.rint(np.clip(encoded, 0, 1) * 255).astype(np.uint8)


def render_inputs(arguments):
    import drjit as dr
    import mitsuba as mi

    mi.set_variant(arguments.variant)
    dr.set_thread_count(arguments.cpu_cores)
    manifest_path, config_path = arguments.manifest.resolve(), arguments.config.resolve()
    validate_manifest_scene(manifest_path, config_path)
    bindings = {str(path): digest(path) for path in (manifest_path, config_path, Path(__file__))}
    config = json.loads(config_path.read_text())
    quality = validate_config(config, arguments.preset)
    records = load_inputs(manifest_path)
    bindings.update({record['path']: record['sha256'] for record in records})
    output = arguments.output.resolve()
    majorant = max(record['maximum_density'] for record in records) * 1.05
    needed = sum(record['volume_storage_bound'] for record in records) + len(records)*quality['width']*quality['height']*40
    if shutil.disk_usage(output).free < needed + 256 * 1024**2:
        raise RuntimeError('Insufficient disk for volume/film outputs and 256 MiB reserve')
    write_json(output/'scene-config.json', config)
    write_json(output/'input-manifest.json', {'schema_version': 1, 'inputs': records})
    results, panels = [], []
    for record in records:
        destination = output/record['label']
        destination.mkdir()
        density = read_density(record['path'], record.get('key'), record['layout'])
        write_volume(destination/'density.vol', density)
        if 'backdrop' in config:
            write_backdrop(destination/'backdrop.ply', config['backdrop'])
        (destination/'scene.xml').write_text(scene_xml(config, arguments.preset, majorant))
        scene = mi.load_file(str(destination/'scene.xml'), optimize=False)
        batches = quality['spp']//quality['batch_spp']
        halves = np.zeros((2, quality['height'], quality['width'], 3), dtype=np.float64)
        start = time.monotonic()
        for index in range(batches):
            image = np.array(mi.render(scene, spp=quality['batch_spp'], seed=config['seed']+31*index))
            if image.shape != halves.shape[1:] or not np.isfinite(image).all() or np.any(image < 0):
                raise ValueError('Invalid Mitsuba output film')
            halves[index//(batches//2)] += image/(batches//2)
            if index % 32 == 0 or index == batches-1:
                print(json.dumps({'label': record['label'], 'batch': index+1, 'batches': batches}), flush=True)
        linear = halves.mean(axis=0).astype(np.float32)
        np.save(destination/'linear.npy', linear)
        np.save(destination/'sample-halves.npy', halves.astype(np.float32))
        mi.Bitmap(linear).write(str(destination/'linear.exr'))
        preview = encode_srgb(linear, config['exposure_ev'])
        Image.fromarray(preview).save(destination/'preview.png')
        panel = Image.new('RGB', (quality['width'], quality['height']+28), (24, 24, 24))
        panel.paste(Image.fromarray(preview), (0, 28))
        ImageDraw.Draw(panel).text((8, 7), record['label'], fill='white')
        panels.append(panel)
        results.append(dict(label=record['label'], shape_zyx=record['shape_zyx'],
                            seconds=time.monotonic()-start, linear_mean=float(linear.mean()),
                            sample_half_rms=float(np.sqrt(np.mean((halves[0]-halves[1])**2))),
                            output_sha256={path.name: digest(path) for path in sorted(destination.iterdir())}))
    sheet = Image.new('RGB', (quality['width']*len(panels), quality['height']+28))
    for index, panel in enumerate(panels):
        sheet.paste(panel, (index*quality['width'], 0))
    sheet.save(output/'comparison.png')
    if any(digest(path) != expected for path, expected in bindings.items()):
        raise RuntimeError('Inputs or render source changed during execution')
    return dict(complete=True, passed=True, renderer='Mitsuba', variant=mi.variant(),
                versions={name: importlib.metadata.version(name) for name in ('mitsuba', 'drjit', 'numpy', 'pillow')},
                preset=arguments.preset, quality=quality, scene=config, shared_density_majorant=majorant,
                input_sha256=bindings, results=results, comparison_sha256=digest(output/'comparison.png'),
                optimization_executed=False, gradients_tested=False, denoising=False,
                display='fixed exposure EV then linear sRGB encoding and clip; no normalization',
                camera_policy='fixed scene camera shared by every density; no per-result fitting',
                production_quality_approved=False,
                scope='Offline scattering final render, not the TNST training proxy or paper-image reproduction')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare', help='Bind a completed trial and caller-selected source cache')
    for name in ('trial', 'source', 'output'):
        prepare.add_argument('--'+name, type=Path, required=True)
    prepare.add_argument('--frame', type=int, default=70)
    render = commands.add_parser('render', help='Render hash-bound densities in a shared production scene')
    render.add_argument('--manifest', type=Path, required=True)
    render.add_argument('--config', type=Path, default=RESOURCE_ROOT / 'configs/smoke-front-volume-v1.json')
    render.add_argument('--output', type=Path, required=True)
    render.add_argument('--preset', choices=('preview', 'production', 'highres'), default='preview')
    render.add_argument('--variant', choices=('cuda_ad_rgb', 'llvm_ad_rgb', 'scalar_rgb'), default='llvm_ad_rgb')
    render.add_argument('--timeout', type=float, default=1800)
    render.add_argument('--cpu-cores', type=int, default=2)
    render.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.command == 'prepare':
        prepare_manifest(arguments.trial, arguments.source, arguments.frame, arguments.output)
        return
    output = arguments.output.resolve()
    if not output.is_relative_to(ROOT/'outputs') or output == ROOT/'outputs':
        parser.error('Use a fresh ignored outputs/ subdirectory')
    if not arguments.worker:
        from neural_flow_style.runtime.linux import GIB, run_job

        if not np.isfinite(arguments.timeout) or arguments.timeout <= 0:
            parser.error('--timeout must be finite and positive')
        if not 1 <= arguments.cpu_cores <= (os.cpu_count() or 1):
            parser.error('--cpu-cores must fit this machine')
        validate_config(json.loads(arguments.config.read_text()), arguments.preset)
        load_inputs(arguments.manifest)
        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output/'run.log', arguments.timeout, None, 8*GIB, ROOT, cpu_cores=arguments.cpu_cores)
        write_json(output/'owner.json', owner)
        if owner['exit_code'] != 0 or not owner['reaped'] or owner['active_after_cleanup'] or owner['cleanup_errors']:
            if not (output/'report.json').exists():
                write_json(output/'report.json', dict(complete=False, passed=False,
                           error='Worker terminated before report publication; see owner.json and run.log'))
            raise RuntimeError('Render failed; preserve output, owner and run.log')
        return
    try:
        report = render_inputs(arguments)
    except Exception as error:
        write_json(output/'report.json', dict(complete=False, passed=False, error=repr(error)))
        raise
    write_json(output/'report.json', report)


if __name__ == '__main__':
    main()
