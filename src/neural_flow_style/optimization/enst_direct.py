"""Streamed direct ENST displacement/density optimization and alternating EMA.

Adam persists within each frame/octave. Octave transfer resizes controls and
resets moments, an explicit choice not specified by the authors. Frame states
are compressed immutable checkpoint nodes; sequence publication retains the
current and previous complete recovery trees, without duplicating every frame.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid
import zlib

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from neural_flow_style.data.cache import center_public_velocity, load_array
from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.features.enst import DEFAULT_LAYERS, ENSTStyleLoss, ENSTVGG19, convolution_keys
from neural_flow_style.features.export import digest
from neural_flow_style.optimization.checkpoint import load_checkpoint, save_checkpoint
from neural_flow_style.optimization.enst import ema_step, limit_displacement, linear_transport, modulate_density, sweep_indices
from neural_flow_style.optimization.enst_training import (
    GIB, configure_torch, cpu_tree, device_identity, read_style, source_identity, storage_admit,
)
from neural_flow_style.paths import PACKAGE_ROOT, RESOURCE_ROOT
from neural_flow_style.rendering.enst import ENSTRenderer, projected_resolution


def write_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def pack_state(value):
    """Lossless byte-plane compression; no reduced-precision Adam moments."""
    if isinstance(value, torch.Tensor):
        if value.dtype != torch.float32:
            raise ValueError('Direct controls and Adam tensors must be float32')
        tensor = value.detach().cpu().contiguous()
        planes = tensor.numpy().reshape(-1).view(np.uint8).reshape(-1, 4).T.copy()
        return {'codec': 'float32-byteplanes-zlib-v1', 'shape': list(tensor.shape),
                'data': zlib.compress(planes.tobytes(), level=6)}
    if isinstance(value, dict):
        return {key: pack_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(pack_state(item) for item in value)
    return value


def unpack_state(value):
    if isinstance(value, dict) and value.get('codec') == 'float32-byteplanes-zlib-v1':
        shape = value['shape']
        if any(type(size) is not int or size < 0 for size in shape):
            raise ValueError('Invalid lossless tensor shape')
        raw = zlib.decompress(value['data'])
        if len(raw) != math.prod(shape) * 4:
            raise ValueError('Lossless tensor byte count mismatch')
        array = np.frombuffer(raw, dtype=np.uint8).reshape(4, -1).T.copy().reshape(-1).view(np.float32).reshape(shape)
        return torch.from_numpy(array)
    if isinstance(value, dict):
        return {key: unpack_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(unpack_state(item) for item in value)
    return value


def frame_state(output, name, rng, token):
    return unpack_state(load_checkpoint(output / 'state' / safe_receipt(name).replace('.json', '.pt'), rng, token)['fields'])


def save_density(path, values):
    """Resume verified exports; incomplete writes never replace a public file."""
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != {'density'} or not np.array_equal(archive['density'], values):
                raise ValueError('Existing direct density export changed')
    else:
        temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
        with temporary.open('xb') as stream:
            np.savez_compressed(stream, density=values)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive['density'], values):
            raise ValueError('Direct density export did not roundtrip exactly')


def save_preview(path, pixels):
    if path.exists():
        with Image.open(path) as image:
            if not np.array_equal(np.asarray(image), pixels):
                raise ValueError('Existing direct preview changed')
    else:
        temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
        with temporary.open('xb') as stream:
            Image.fromarray(pixels).save(stream, format='PNG')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)


def ram_admission(shape, frames, mode, available):
    # Control and two float32 Adam moments, plus a staging allowance. The owner
    # continues monitoring the physical reserve throughout the numerical job.
    forecast = math.prod(shape) * frames * (3 if mode == 'displacement' else 1) * 4 * 3
    scratch, reserve = 2 * GIB, 8 * GIB
    if available < forecast + scratch + reserve:
        raise RuntimeError('Insufficient RAM for final-octave controls/Adam and physical host reserve')
    return {'state_bytes': forecast, 'scratch_bytes': scratch, 'reserve_bytes': reserve, 'available_bytes': available}


def packed_state_bytes(value):
    if isinstance(value, dict):
        if value.get('codec') == 'float32-byteplanes-zlib-v1':
            return len(value['data'])
        return sum(packed_state_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(packed_state_bytes(item) for item in value)
    return 0


class PackedRAMStates:
    """Lossless native states with physical admission on every load/store.

    Resident compressed bytes are already included in MemAvailable. Admission
    makes no compression-ratio assumption: two full frame states plus codec and
    renderer staging must fit above the unchanged host reserve. The Linux owner
    independently monitors that reserve while each operation runs.
    """
    def __init__(self, shape, frames, mode):
        self.values = {}
        self.tensor_bytes = math.prod(shape) * (3 if mode == 'displacement' else 1) * 4
        self.raw_sequence_bytes = self.tensor_bytes * 3 * frames
        self.staging_bytes = 4 * GIB + 2 * 3 * self.tensor_bytes
        self.reserve_bytes = 8 * GIB
        self.storage_bytes = 0
        self.peak_storage_bytes = 0
        self.minimum_available_bytes = None
        self.admissions = 0
        self.admit()

    def admit(self):
        from neural_flow_style.runtime.linux import host_memory
        available = host_memory()['available_ram']
        self.minimum_available_bytes = min(available, self.minimum_available_bytes or available)
        if available < self.reserve_bytes + self.staging_bytes:
            raise RuntimeError('Insufficient RAM for lossless packed native-state staging and physical host reserve')
        self.admissions += 1

    def __getitem__(self, slot):
        self.admit()
        return unpack_state(self.values[slot])

    def get(self, slot):
        return self[slot] if slot in self.values else None

    def control(self, slot):
        self.admit()
        return unpack_state(self.values[slot]['control'])

    def __setitem__(self, slot, fields):
        self.admit()
        packed = pack_state(fields)
        size = packed_state_bytes(packed)
        # Count the temporary new payload while the old one is still resident.
        self.peak_storage_bytes = max(self.peak_storage_bytes, self.storage_bytes + size)
        self.storage_bytes += size - packed_state_bytes(self.values.get(slot))
        self.values[slot] = packed
        self.admit()

    def __delitem__(self, slot):
        self.storage_bytes -= packed_state_bytes(self.values.pop(slot))

    def summary(self):
        return {'codec': 'float32-byteplanes-zlib-v1', 'raw_sequence_control_and_adam_bytes': self.raw_sequence_bytes,
                'resident_packed_tensor_bytes': self.storage_bytes, 'peak_packed_tensor_bytes': self.peak_storage_bytes,
                'staging_bytes': self.staging_bytes, 'reserve_bytes': self.reserve_bytes,
                'minimum_available_bytes': self.minimum_available_bytes, 'admissions': self.admissions,
                'resident_frames': len(self.values), 'compression_ratio_assumed_for_admission': None}


def proxy_image(renderer, density):
    # CPU fixed-ray accumulation avoids CUDA scatter-driven trajectory changes
    # in high-step-size free-field Adam. Control transport and VGG stay on the
    # requested device; these copies remain in the actual autograd graph.
    return renderer(density.cpu()).to(density.device)


def safe_receipt(name):
    if not isinstance(name, str) or Path(name).name != name or not name.startswith('checkpoint-') or not name.endswith('.json'):
        raise ValueError('Unsafe direct-frame checkpoint receipt')
    return name


def read_tree(output, entry):
    if Path(entry['path']).name != entry['path'] or not entry['path'].startswith('sequence-'):
        raise ValueError('Unsafe sequence checkpoint path')
    path = output / entry['path']
    if digest(path) != entry['sha256']:
        raise ValueError('Sequence checkpoint tree changed')
    return json.loads(path.read_text())


def publish_tree(output, frames, position, token):
    """Publish the full frame-reference tree before retiring obsolete payloads."""
    manifest = output / 'sequence.json'
    prior = json.loads(manifest.read_text()) if manifest.exists() else None
    current = read_tree(output, prior['current']) if prior else None
    previous = read_tree(output, prior['previous']) if prior and prior['previous'] else None
    tree = {'identity': token, 'frames': list(frames), 'position': position}
    target = output / f'sequence-{uuid.uuid4().hex}.json'
    write_json(target, tree)
    temporary = output / f'sequence-manifest-{uuid.uuid4().hex}.tmp'
    write_json(temporary, {'schema_version': 1, 'current': {'path': target.name, 'sha256': digest(target)},
                           'previous': prior['current'] if prior else None})
    os.replace(temporary, manifest)
    descriptor = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    if previous:
        keep = {name for name in frames if name} | {name for name in current['frames'] if name}
        checkpoint = json.loads((output / 'state/checkpoint.json').read_text())
        keep |= {name for name in (checkpoint['current'], checkpoint['previous']) if name}
        retired = {name for name in previous['frames'] if name} - keep
        for name in sorted(retired):
            receipt = output / 'state' / safe_receipt(name)
            data = json.loads(receipt.read_text())
            payload = receipt.with_suffix('.pt')
            if data['identity'] != token or digest(payload) != data['sha256']:
                raise ValueError('Changed direct checkpoint cannot be retired')
            with (output / 'retention.jsonl').open('a') as stream:
                stream.write(json.dumps({'receipt': name, 'sha256': data['sha256'], 'bytes': payload.stat().st_size,
                                         'reason': 'Current and previous complete sequence recovery trees retained'}) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            payload.unlink()
    return tree


def resize_control(control, shape, mode):
    old = control.shape[2:]
    result = F.interpolate(control, size=shape, mode='trilinear', align_corners=False)
    if mode == 'displacement':
        # Cells measure physical voxel offsets, so transfer uses N_new/N_old.
        result = result * result.new_tensor([new / previous for new, previous in zip(reversed(shape), reversed(old))])[None, :, None, None, None]
    return result


def octave_objectives(shapes, extent_xyz, camera, aspect, style_size, style_scale, opacity):
    """Explicit style/image and opacity units for each coarse-to-fine grid.

    The default retains the historical fixed style target and per-cell
    absorption. Relative style sizing and fixed world opacity are experimental
    alternatives; both agree with the default's finest-grid target/settings.
    """
    if style_scale not in ('fixed', 'relative') or opacity not in ('cell', 'world'):
        raise ValueError('Known octave style-scale and opacity policies required')
    finest = shapes[-1]
    finest_image = projected_resolution(finest, extent_xyz, camera, aspect)
    finest_spacing = min(size / cells for size, cells in zip(extent_xyz, reversed(finest)))
    stages = []
    for shape in shapes:
        image = projected_resolution(shape, extent_xyz, camera, aspect)
        spacing = min(size / cells for size, cells in zip(extent_xyz, reversed(shape)))
        scale = max(image) / max(finest_image)
        target_size = style_size if style_scale == 'fixed' else max(32, round(style_size * scale))
        absorption = .1 if opacity == 'cell' else .1 * spacing / finest_spacing
        stages.append({'grid_zyx': list(shape), 'style_size': target_size,
                       'proxy_resolution_hw': list(image), 'feature_scale': 2,
                       'absorption_per_minimum_voxel_cell': absorption,
                       'effective_absorption_per_world_unit': absorption / spacing})
    return stages


class MotionFrames:
    def __init__(self, cache, selected):
        metadata = json.loads(cache.manifest.read_text())
        self.paths, self.hashes = {}, {}
        for frame in selected[:-1]:
            path = Path(metadata['source_directory']) / 'v' / f'{frame:03d}.npz'
            expected = cache.entries[frame]['raw_sha256']['velocity']
            if digest(path) != expected:
                raise ValueError('Source interval motion identity mismatch')
            self.paths[frame], self.hashes[frame] = path, expected
        self.cache, self.current, self.value = cache, None, None

    def load(self, frame, shape, device):
        path = self.paths[frame]
        if digest(path) != self.hashes[frame]:
            raise ValueError('Source interval motion changed')
        if self.current != frame:
            raw = load_array(path, self.cache.shape_zyx + (3,))
            normalized = torch.from_numpy(center_public_velocity(raw))[None]
            native_xyz = tuple(reversed(self.cache.shape_zyx))
            self.value = normalized * normalized.new_tensor([(size - 1) / 2 for size in native_xyz])[None, :, None, None, None]
            self.current = frame
        return resize_control(self.value.to(device), shape, 'displacement')

    def verify(self):
        if any(digest(self.paths[frame]) != expected for frame, expected in self.hashes.items()):
            raise ValueError('Source interval motion changed during optimization')


def next_position(octave, iteration, index, frames, iterations, octaves, updates):
    if index + 1 < frames:
        return {'octave': octave, 'iteration': iteration, 'index': index + 1, 'updates': updates}
    if iteration + 1 < iterations:
        return {'octave': octave, 'iteration': iteration + 1, 'index': 0, 'updates': updates}
    return {'octave': octave + 1, 'iteration': 0, 'index': 0, 'updates': updates, 'finished': octave + 1 == octaves}


def optimize(args):
    configure_torch(257)
    native_state = getattr(args, 'native_state', 'disk')
    cache = DensityFrames(args.cache)
    selected = cache.frames[:args.frames] if args.start is None else tuple(range(args.start, args.start + args.frames))
    if len(selected) != args.frames or set(selected) - set(cache.frames):
        raise ValueError('Required source frames missing')
    configuration = json.loads(args.scene.read_text())
    quality = configuration['presets']['production']
    aspect = quality['width'] / quality['height']
    model = ENSTVGG19(args.model).to(args.device)
    objective = ENSTStyleLoss(model, read_style(args.style, args.style_size, args.device, args.style_grayscale), tuple(args.layers))
    motion = MotionFrames(cache, selected) if len(selected) > 1 and args.alpha > 0 else None
    rate = args.learning_rate if args.learning_rate is not None else (2. if args.mode == 'displacement' else .2)
    shapes = [tuple(max(2, round(size / 2**power)) for size in cache.shape_zyx) for power in reversed(range(args.octaves))]
    style_scale = getattr(args, 'octave_style_scale', 'fixed')
    opacity = getattr(args, 'octave_opacity', 'cell')
    stage_objectives = octave_objectives(shapes, configuration['extent_xyz'], configuration['camera'],
                                        aspect, args.style_size, style_scale, opacity)
    identity = {'source': {**source_identity(), 'optimization.enst_direct': digest(Path(__file__)),
                            'data.cache': digest(PACKAGE_ROOT / 'data/cache.py')},
                'cache': cache.identity, 'motion': {str(frame): value for frame, value in motion.hashes.items()} if motion else {},
                'model_sha256': digest(args.model / 'model.json'),
                'weights_sha256': digest(args.model / 'features.pt'), 'style_sha256': digest(args.style),
                'scene_sha256': digest(args.scene), 'execution': device_identity(args.device),
                'configuration': {'mode': args.mode, 'frames': list(selected), 'octaves_zyx': [list(shape) for shape in shapes],
                                  'iterations': args.iterations, 'alpha': args.alpha, 'learning_rate': rate,
                                  'maximum_cells_native': args.maximum_cells, 'minimum_scale': args.minimum_scale,
                                  'maximum_scale': args.maximum_scale, 'layers': args.layers, 'style_size': args.style_size,
                                  'style_grayscale': args.style_grayscale,
                                  'octave_optimizer': 'Persistent per-frame Adam within octave; reset moments on grid transfer',
                                  'state_codec': 'Lossless float32 byte planes and zlib; final nodes omit no-longer-needed Adam state',
                                  'native_state': native_state,
                                  'octave_style_scale': style_scale,
                                  'octave_opacity': opacity,
                                  'octave_objectives': stage_objectives,
                                  'proxy_execution': 'CPU ray accumulation/CDF; control transport and VGG on selected device',
                                  'motion': 'Imported normalized interval converted to native cells; reverse uses negated forward interval'}}
    output = args.output
    if args.resume:
        if json.loads((output / 'identity.json').read_text()) != identity:
            raise ValueError('Direct optimization source/input/profile changed')
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'state').mkdir()
        write_json(output / 'identity.json', identity)
    token = {'method': 'enst-direct-v1', 'identity_sha256': digest(output / 'identity.json')}
    if args.resume:
        tree = read_tree(output, json.loads((output / 'sequence.json').read_text())['current'])
        if tree['identity'] != token:
            raise ValueError('Sequence identity mismatch')
    else:
        tree = publish_tree(output, [None] * len(selected), {'octave': 0, 'iteration': 0, 'index': 0, 'updates': 0}, token)
    rng = np.random.RandomState(257)
    cap = args.artifact_gib * GIB
    report = {'schema_version': 1, 'complete': False, 'optimization_complete': False, 'identity': identity, 'saved': [],
              'scope': 'Actual Eulerian direct optimization with paper-style proxy; no Mitsuba derivative or final-render claim'}
    report['native_state_recovery'] = ('Disk frame states' if native_state == 'disk' else
                                     'Native controls/Adam in RAM; disk restart begins at the last complete coarse octave')
    began = time.perf_counter()
    history = []
    memory_fields = {}
    objective_style_size = args.style_size
    try:
        if torch.device(args.device).type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        while tree['position']['octave'] < args.octaves:
            position = tree['position']
            octave, iteration, offset = (position[key] for key in ('octave', 'iteration', 'index'))
            shape = shapes[octave]
            stage = stage_objectives[octave]
            if stage['style_size'] != objective_style_size:
                objective = ENSTStyleLoss(model, read_style(args.style, stage['style_size'], args.device,
                                                           args.style_grayscale), tuple(args.layers))
                objective_style_size = stage['style_size']
            ram = native_state in ('ram', 'packed-ram') and octave + 1 == args.octaves
            if ram and 'ram_admission' not in report:
                if native_state == 'packed-ram':
                    memory_fields = PackedRAMStates(shape, len(selected), args.mode)
                    report['ram_admission'] = memory_fields.summary()
                else:
                    from neural_flow_style.runtime.linux import host_memory
                    report['ram_admission'] = ram_admission(shape, len(selected), args.mode, host_memory()['available_ram'])
            renderer = ENSTRenderer(shape, configuration['extent_xyz'], configuration['camera'], aspect=aspect,
                                    absorption=stage['absorption_per_minimum_voxel_cell'])
            limit = args.maximum_cells * min(new / old for new, old in zip(shape, cache.shape_zyx))
            order = list(sweep_indices(len(selected), iteration))
            for index in range(offset, len(order)):
                if isinstance(memory_fields, PackedRAMStates):
                    memory_fields.admit()
                slot = order[index]
                frame = selected[slot]
                source = F.interpolate(torch.from_numpy(cache.load(frame))[None].to(args.device), size=shape,
                                       mode='trilinear', align_corners=False)
                name = tree['frames'][slot]
                stored = memory_fields.get(slot) if ram else None
                if stored is None:
                    stored = frame_state(output, name, rng, token) if name else None
                if stored is None:
                    control = source.new_full((1, 3 if args.mode == 'displacement' else 1, *shape), 0. if args.mode == 'displacement' else 1.)
                else:
                    if stored['frame'] != frame:
                        raise ValueError('Frame checkpoint index mismatch')
                    control = resize_control(stored['control'].to(args.device), shape, args.mode)
                control = control.detach().requires_grad_()
                optimizer = torch.optim.Adam([control], lr=rate)
                if stored and stored['octave'] == octave:
                    optimizer.load_state_dict(stored['optimizer'])
                previous_slot = order[index - 1] if index > 0 else None
                with torch.no_grad():
                    if previous_slot is not None and motion:
                        neighbor_name = safe_receipt(tree['frames'][previous_slot])
                        if isinstance(memory_fields, PackedRAMStates):
                            neighbor = memory_fields.control(previous_slot).to(args.device)
                        else:
                            neighbor_state = memory_fields[previous_slot] if ram else frame_state(output, neighbor_name, rng, token)
                            neighbor = neighbor_state['control'].to(args.device)
                        interval = selected[min(slot, previous_slot)]
                        control.copy_(ema_step(control, neighbor, motion.load(interval, shape, args.device), alpha=args.alpha,
                                               reverse=bool(iteration % 2)))
                    control.copy_(limit_displacement(control, limit) if args.mode == 'displacement'
                                  else control.clamp(args.minimum_scale, args.maximum_scale))
                optimizer.zero_grad(set_to_none=True)
                styled = linear_transport(source, control) if args.mode == 'displacement' else modulate_density(source, control, minimum=args.minimum_scale, maximum=args.maximum_scale)
                loss = objective(proxy_image(renderer, styled).expand(-1, 3, -1, -1))
                loss.backward()
                if not bool(torch.isfinite(loss)) or control.grad is None or not bool(torch.isfinite(control.grad).all()):
                    raise ValueError('Nonfinite direct ENST objective/gradient')
                optimizer.step()
                with torch.no_grad():
                    control.copy_(limit_displacement(control, limit) if args.mode == 'displacement'
                                  else control.clamp(args.minimum_scale, args.maximum_scale))
                updates = position['updates'] + 1
                item = {'updates': updates, 'frame': frame, 'octave': octave, 'iteration': iteration, 'loss': float(loss.detach())}
                history.append(item)
                final_update = octave + 1 == args.octaves and iteration + 1 == args.iterations
                fields = {'frame': frame, 'octave': octave, 'control': control,
                          'optimizer': None if final_update else optimizer.state_dict()}
                frames = list(tree['frames'])
                position = next_position(octave, iteration, index, len(selected), args.iterations, args.octaves, updates)
                if ram:
                    memory_fields[slot] = fields if isinstance(memory_fields, PackedRAMStates) else cpu_tree(fields)
                    tree = dict(tree, position=position)
                else:
                    storage_admit(output, additional=control.numel() * 4 * 4 + 8 * 1024**2, cap=cap)
                    payload = save_checkpoint(output / 'state', pack_state(fields), rng, octave, updates, history[-32:], token)
                    frames[slot] = payload.with_suffix('.json').name
                    tree = publish_tree(output, frames, position, token)
                with (output / 'history.jsonl').open('a') as stream:
                    stream.write(json.dumps(item) + '\n')
                storage_admit(output, cap=cap)
            print(json.dumps({'octave': octave, 'iteration': iteration, 'updates': tree['position']['updates'],
                              'last_loss': history[-1]['loss']}), flush=True)
            if (digest(args.model / 'model.json') != identity['model_sha256']
                    or digest(args.model / 'features.pt') != identity['weights_sha256']
                    or digest(args.style) != identity['style_sha256'] or digest(args.scene) != identity['scene_sha256']):
                raise ValueError('Direct model/style/scene changed during optimization')
            if args.stop_after is not None and tree['position']['updates'] >= args.stop_after:
                break
        report['position'] = tree['position']
        if tree['position']['octave'] == args.octaves:
            destination = output / 'density'
            destination.mkdir(exist_ok=args.resume)
            renderer = ENSTRenderer(cache.shape_zyx, configuration['extent_xyz'], configuration['camera'], aspect=aspect)
            for slot, frame in enumerate(selected):
                stored = memory_fields[slot] if native_state != 'disk' else frame_state(output, tree['frames'][slot], rng, token)
                source = torch.from_numpy(cache.load(frame))[None].to(args.device)
                control = stored['control'].to(args.device)
                with torch.no_grad():
                    result = linear_transport(source, control) if args.mode == 'displacement' else modulate_density(source, control, minimum=args.minimum_scale, maximum=args.maximum_scale)
                    image, before = proxy_image(renderer, result), proxy_image(renderer, source)
                    final_loss = float(objective(image.expand(-1, 3, -1, -1)))
                    source_loss = float(objective(before.expand(-1, 3, -1, -1)))
                    comparison = torch.cat((before[0, 0], image[0, 0]), -1).clamp(0, 1).cpu().numpy()
                    save_preview(destination / f'{frame:03d}.png', np.rint(comparison * 255).astype(np.uint8))
                storage_admit(output, additional=result.numel() * 4 + 1024**2, cap=cap)
                path = destination / f'{frame:03d}.npz'
                values = result.detach().cpu().numpy()[0]
                save_density(path, values)
                report['saved'].append({'frame': frame, 'path': str(path.relative_to(output)), 'sha256': digest(path),
                                        'preview_sha256': digest(destination / f'{frame:03d}.png'),
                                        'control_receipt': tree['frames'][slot] if native_state == 'disk' else None,
                                        'control_sha256': hashlib.sha256(memoryview(stored['control'].numpy())).hexdigest(),
                                        'source_loss': source_loss, 'result_loss': final_loss})
                if native_state != 'disk':
                    del memory_fields[slot]
            manifest = {'schema_version': 1, 'complete': True, 'identity_sha256': token['identity_sha256'],
                        'grid_xyz': list(reversed(cache.shape_zyx)), 'frame_count': len(selected), 'saved': report['saved']}
            path = destination / 'manifest.json'
            if path.exists():
                if json.loads(path.read_text()) != manifest:
                    raise ValueError('Existing completed direct export manifest changed')
            else:
                write_json(path, manifest)
            report['optimization_complete'] = True
        cache.verify()
        if motion:
            motion.verify()
        if {**source_identity(), 'optimization.enst_direct': digest(Path(__file__)),
            'data.cache': digest(PACKAGE_ROOT / 'data/cache.py')} != identity['source']:
            raise ValueError('Direct optimization source changed')
        if (digest(args.model / 'model.json') != identity['model_sha256']
                or digest(args.model / 'features.pt') != identity['weights_sha256']
                or digest(args.style) != identity['style_sha256'] or digest(args.scene) != identity['scene_sha256']
                or device_identity(args.device) != identity['execution']):
            raise ValueError('Direct model/style/scene/device changed')
        report.update(complete=True, storage=storage_admit(output, cap=cap))
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        if isinstance(memory_fields, PackedRAMStates):
            report['packed_ram'] = memory_fields.summary()
        report.update(elapsed_seconds=time.perf_counter() - began,
                      peak_cuda_bytes=torch.cuda.max_memory_allocated() if torch.device(args.device).type == 'cuda' else None)
        (output / f'execution-{time.time_ns()}.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'model', 'style', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--scene', type=Path, default=RESOURCE_ROOT / 'configs/enst-smoke-perspective-v1.json')
    parser.add_argument('--mode', choices=('displacement', 'density'), default='displacement')
    parser.add_argument('--start', type=int)
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--octaves', type=int, default=3)
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--alpha', type=float, default=.5)
    parser.add_argument('--maximum-cells', type=float, default=16.)
    parser.add_argument('--minimum-scale', type=float, default=0.)
    parser.add_argument('--maximum-scale', type=float, default=2.)
    parser.add_argument('--layers', nargs='+', choices=tuple(name for name, _, _ in convolution_keys()), default=list(DEFAULT_LAYERS))
    parser.add_argument('--style-size', type=int, default=256)
    parser.add_argument('--style-grayscale', action='store_true')
    parser.add_argument('--octave-style-scale', choices=('fixed', 'relative'), default='fixed',
                        help='Fixed reference pixels or resize per octave relative to the finest feature image')
    parser.add_argument('--octave-opacity', choices=('cell', 'world'), default='cell',
                        help='Historical absorption per voxel cell or constant world opacity across octaves')
    parser.add_argument('--artifact-gib', type=int, default=6)
    parser.add_argument('--native-state', choices=('disk', 'ram', 'packed-ram'), default='disk',
                        help='RAM or lossless packed RAM saves disk; native restart replays the last complete coarse checkpoint')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int, help='Stop after a completed sweep once this many updates are reached')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.frames < 1 or args.octaves < 1 or args.iterations < 1 or args.artifact_gib < 1 or not 0 <= args.alpha <= 1
            or not all(math.isfinite(value) for value in (args.alpha, args.minimum_scale, args.maximum_scale, args.maximum_cells))
            or not 0 <= args.minimum_scale <= 1 <= args.maximum_scale or args.minimum_scale == args.maximum_scale
            or args.maximum_cells <= 0 or args.style_size < 32 or len(set(args.layers)) != len(args.layers)
            or args.native_state != 'disk' and (args.octaves < 2 or args.resume and (args.output / 'density').exists())
            or args.learning_rate is not None and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0)
            or args.stop_after is not None and args.stop_after < 1):
        parser.error('Valid finite controls, grids and counts required')
    if args.worker:
        report = optimize(args)
        print(json.dumps({'complete': report['complete'], 'optimization_complete': report['optimization_complete']}))
        return
    from neural_flow_style.runtime.execution import launch_worker
    owner_directory = args.output.parent / (args.output.name + '-owners')
    identifier = str(time.time_ns())
    command = [sys.executable, '-m', 'neural_flow_style.optimization.enst_direct', *sys.argv[1:], '--worker']
    launch_worker(command, owner_directory, log_name=identifier + '.log',
                  owner_name=identifier + '.json', timeout=24 * 3600, cpu_cores=8, exist_ok=True)


if __name__ == '__main__':
    main()
