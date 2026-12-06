"""Read historical Partio BGEO v5 point caches without a native Partio dependency.

Format adaptation from Disney Partio's documented reader. Retained notice:
resources/licenses/partio-BSD.txt. Modern binary JSON formats are not supported.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import struct

import numpy as np

from neural_flow_style.features.export import digest
from neural_flow_style.particles.cache import write_cache


def read_bgeo(path: Path) -> dict:
    def read(stream, count):
        value = stream.read(count)
        if len(value) != count:
            raise ValueError('Truncated BGEO particle cache')
        return value
    with path.open('rb') as probe:
        compressed = probe.read(2) == b'\x1f\x8b'
    with (gzip.open(path, 'rb') if compressed else path.open('rb')) as stream:
        if read(stream, 5) != b'BgeoV':
            raise ValueError('Classic Partio BGEO v5 required')
        version, count, primitives, point_groups, primitive_groups, attributes, vertex_attributes, primitive_attributes, detail = struct.unpack('>9i', read(stream, 36))
        if version != 5 or not 1 <= count <= 10000000 or min(primitives, point_groups, primitive_groups, attributes, vertex_attributes, primitive_attributes, detail) < 0:
            raise ValueError('Invalid BGEO header')
        if point_groups or primitive_groups or attributes > 256:
            raise ValueError('Particle BGEO caches with no groups and <=256 attributes required')
        columns = [('position', 0, 3, 5)]
        stride, names = 4, {'position'}
        for _ in range(attributes):
            length, = struct.unpack('>H', read(stream, 2))
            name = read(stream, length).decode('utf-8')
            arity, kind = struct.unpack('>HI', read(stream, 6))
            if name in names or not 1 <= arity <= 64 or kind not in (0, 1, 4, 5):
                raise ValueError('Unsupported/duplicate BGEO point attribute')
            names.add(name)
            if kind == 4:
                strings, = struct.unpack('>i', read(stream, 4))
                if not 0 <= strings <= 1000000:
                    raise ValueError('Invalid indexed-string attribute')
                for _ in range(strings):
                    n, = struct.unpack('>H', read(stream, 2))
                    read(stream, n)
            else:
                read(stream, 4 * arity)  # defaults
            columns.append((name, stride, arity, kind))
            stride += arity
        words = np.frombuffer(read(stream, count * stride * 4), dtype='>i4').reshape(count, stride)
        result = {}
        for name, offset, arity, kind in columns:
            if kind == 4:
                continue
            column = words[:, offset:offset + arity]
            result[name] = column.astype(np.int64) if kind == 1 else column.view('>f4').astype(np.float32)
        return result


def import_cache(args, output):
    frames, entries, previous_count = [], [], 0
    dimensions = len(args.domain)
    if dimensions not in (2, 3):
        raise ValueError('Specify physical --domain and --resolution in YX/ZYX order')
    for number in range(args.frame_start, args.frame_start + args.frames):
        path = (args.source / args.pattern.format(frame=number)).resolve()
        if not path.is_relative_to(args.source.resolve()):
            raise ValueError('Particle input path escapes source directory')
        before = digest(path)
        source = read_bgeo(path)
        xyz = source['position']
        positions = xyz[:, [1, 0]] if dimensions == 2 else xyz[:, [2, 1, 0]]
        positions = positions / np.asarray(args.domain, dtype=np.float32)
        if args.id_attribute in source:
            raw_ids = source[args.id_attribute]
            if raw_ids.dtype != np.int64 or raw_ids.shape != (len(positions), 1):
                raise ValueError('Integer scalar ID attribute required')
            ids = raw_ids[:, 0]
        elif args.id_policy == 'row-append-only':
            if len(positions) < previous_count:
                raise ValueError('Append-only row IDs require nondecreasing counts')
            ids = np.arange(len(positions), dtype=np.int64)
        else:
            raise ValueError('Persistent IDs missing; use --id-policy row-append-only only for unsorted append-only historical caches')
        density = source.get(args.density_attribute)
        if density is None:
            if args.density_units != 'physical-rest-density':
                raise ValueError('Multi-kernel density attribute is missing')
            density = np.full((len(ids), 1), args.rest_density, np.float32)
        frame = dict(positions=positions.astype(np.float32), ids=ids, density=density)
        if 'Cd' in source:
            frame['color'] = source['Cd']
        if dimensions == 3 and 'color' not in frame:
            frame['color'] = np.tile(np.array([.28, .095, .035], np.float32), (len(ids), 1))
        frames.append(frame)
        previous_count = len(ids)
        if before != digest(path):
            raise ValueError('Partio input changed during import')
        entries.append(dict(frame=number, path=str(path), sha256=before,
            id_policy='explicit-attribute' if args.id_attribute in source else 'asserted-row-append-only'))
    manifest = write_cache(output / 'cache', frames, domain=tuple(args.domain), resolution=tuple(args.resolution),
        radius=args.radius, rest_density=args.rest_density, neighbors=args.neighbors,
        density_units=args.density_units, input_kind='external', description='Imported historical Partio BGEO v5 cache',
        frame_numbers=list(range(args.frame_start, args.frame_start + args.frames)))
    manifest['external_inputs'] = entries
    (output / 'cache/manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return dict(complete=True, passed=True, cache=str(output / 'cache'), frames=len(frames),
        scope='Verified particle import and attribute axes; simulation provenance remains unverified')
