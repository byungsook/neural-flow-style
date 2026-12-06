"""Bounded raw NPZ memoization under the original density-loader method.

First-party MIT-licensed density-loader wrapper. Only the method's isolated
np.load dependency changes. Original file, normalization, occupancy-anchor and
logical-load checks still execute. This is an optional numerical component, not
an accepted training or runtime profile.
"""
from collections import OrderedDict
import math
from pathlib import Path
from types import FunctionType, MethodType

import numpy as np

from neural_flow_style.data.enst import DensityFrames

MAX_RAW_BYTES = 3 * 1024**3 // 2
PHYSICAL_RESERVE = 8 * 1024**3
PUBLIC_LOAD = DensityFrames.load
PUBLIC_NP_LOAD = np.load


def physical_available_bytes():
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                    if line.startswith('MemAvailable:'))) * 1024


def required_available_bytes(frame_bytes):
    # Cover raw materialization/NPZ staging and the original normalized copy.
    return PHYSICAL_RESERVE + 3 * frame_bytes


def admit_memory(available, frame_bytes):
    if available < required_available_bytes(frame_bytes):
        raise MemoryError('Decoded provider would breach the fixed physical-memory reserve')


class _Archive:
    def __init__(self, density):
        self.density = density

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        return False

    def __getitem__(self, key):
        if key != 'density':
            raise KeyError(key)
        return self.density


class _RawCache:
    def __init__(self, paths, frame_bytes, maximum):
        if type(maximum) is not int or frame_bytes <= 0 or not frame_bytes <= maximum <= MAX_RAW_BYTES:
            raise ValueError('Raw cache must fit one frame and stay within the fixed1.5GiB cap')
        self.paths = frozenset(Path(p).resolve() for p in paths)
        self.frame_bytes, self.maximum = frame_bytes, maximum
        self.arrays = OrderedDict()
        self.bytes = self.decodes = self.hits = self.evictions = 0

    def load(self, path, *, allow_pickle):
        path = Path(path).resolve()
        if path not in self.paths or allow_pickle is not False:
            raise ValueError('Only the existing admitted density NPZ read is supported')
        admit_memory(physical_available_bytes(), self.frame_bytes)
        if path in self.arrays:
            self.hits += 1
            self.arrays.move_to_end(path)
            return _Archive(self.arrays[path])
        # Evict BEFORE decoding to bound the retained raw arrays plus one decode.
        while self.bytes + self.frame_bytes > self.maximum:
            _, value = self.arrays.popitem(last=False)
            self.bytes -= value.nbytes
            self.evictions += 1
        with PUBLIC_NP_LOAD(path, allow_pickle=False) as archive:
            density = archive['density']
        self.decodes += 1
        if density.nbytes != self.frame_bytes:
            raise ValueError('Density archive exceeds the manifest-derived raw frame bound')
        density.flags.writeable = False
        self.arrays[path] = density
        self.bytes += density.nbytes
        assert self.bytes <= self.maximum
        return _Archive(density)

    def statistics(self):
        return dict(actual_NPZ_decodes=self.decodes, memo_hits=self.hits, evictions=self.evictions,
                    retained_raw_bytes=self.bytes, retained_frames=len(self.arrays),
                    cap_bytes=self.maximum)


class _NumPyDependency:
    def __init__(self, cache):
        self.load = cache.load

    def __getattr__(self, name):
        return getattr(np, name)


class CachedDensityFrames(DensityFrames):
    def __init__(self, directory, *, normalization=1., raw_cache_bytes=MAX_RAW_BYTES):
        super().__init__(directory, normalization=normalization)
        frame_bytes = math.prod(self.shape_zyx) * np.dtype(np.float32).itemsize
        self.raw_provider = _RawCache(self.paths.values(), frame_bytes, raw_cache_bytes)
        dependency = _NumPyDependency(self.raw_provider)
        namespace = dict(PUBLIC_LOAD.__globals__)
        namespace['np'] = dependency
        method = FunctionType(PUBLIC_LOAD.__code__, namespace, PUBLIC_LOAD.__name__,
                              PUBLIC_LOAD.__defaults__, PUBLIC_LOAD.__closure__)
        method.__kwdefaults__ = PUBLIC_LOAD.__kwdefaults__
        self.load = MethodType(method, self)
        assert self.load.__func__.__code__ is PUBLIC_LOAD.__code__
        differences = {key for key in namespace if namespace[key] is not PUBLIC_LOAD.__globals__[key]}
        assert differences == {'np'}
        assert DensityFrames.load is PUBLIC_LOAD and np.load is PUBLIC_NP_LOAD


def binding_record(cache):
    assert cache.load.__func__.__code__ is PUBLIC_LOAD.__code__
    assert DensityFrames.load is PUBLIC_LOAD and np.load is PUBLIC_NP_LOAD
    return dict(exact_public_load_code_object=True, only_isolated_dependency='np.load',
                public_numpy_and_DensityFrames_globals_unchanged=True,
                public_normalization_anchor_guard_and_logical_load_math_unchanged=True,
                raw_statistics=cache.raw_provider.statistics())
