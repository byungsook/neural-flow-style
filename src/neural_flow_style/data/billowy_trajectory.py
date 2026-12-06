"""Read the certified ENST billowy density and native MAC trajectory."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neural_flow_style.data.enst import DensityFrames
from neural_flow_style.diagnostics.examples import admit_owner
from neural_flow_style.features.export import digest


class BillowyTrajectory:
    def __init__(self, directory: Path):
        from neural_flow_style.reproductions import enst_billowy_native_samples as native, enst_billowy_paper_grid as paper
        from neural_flow_style.reproductions.enst_billowy_trajectory import KIND, sources

        self.directory = Path(directory).resolve()
        report_path, owner_path = (self.directory / name for name in ('report.json', 'owner.json'))
        self.bindings = {p: digest(p) for p in (report_path, owner_path)}
        report = json.loads(report_path.read_text())
        admit_owner(json.loads(owner_path.read_text()), True)
        self.cache = DensityFrames(self.directory / 'cache')
        origin = self.cache.identity['origin']
        expected_kind = report.get('kind')
        sampled = expected_kind in (native.KIND, paper.KIND)
        if expected_kind == paper.KIND:
            if self.cache.shape_zyx != paper.SHAPE:
                raise ValueError('The Figure 4 paper-grid trajectory must be 175 × 250 × 175')
            expected_sources = paper.numerical_sources(self.directory / 'programs')
            if (not isinstance(origin, dict) or origin.get('scene_sha256') != expected_sources[paper.SCENE]
                    or origin.get('observer_sha256') != expected_sources[paper.OBSERVER]):
                raise ValueError('The Figure 4 paper-grid scene or observer differs from its manifest')
        elif expected_kind == native.KIND:
            expected_sources = native.numerical_sources()
        elif expected_kind == KIND:
            expected_sources = sources()
        else:
            raise ValueError('Unrecognized billowy trajectory')
        if (report.get('complete') is not True or report.get('passed') is not True
                or report.get('sources') != expected_sources or not isinstance(origin, dict) or origin.get('kind') != expected_kind
                or report.get('origin') != origin or report.get('manifest_sha256') != self.cache.manifest_sha256
                or report.get('grid_zyx') != list(self.cache.shape_zyx)
                or self.cache.frames != tuple(range(report['total_frames']))
                or report['total_frames'] != report['burn'] + report['review_frames']):
            raise ValueError('A complete and source-bound billowy trajectory is required')
        for name, key in (('capture.json', 'capture_sha256'), ('legacy/simulation.json', 'simulation_sha256')):
            path = self.directory / name
            expected = origin[key]
            if digest(path) != expected:
                raise ValueError('Billowy observer evidence changed')
            self.bindings[path] = expected
        capture = json.loads((self.directory / 'capture.json').read_text())
        self.timesteps = capture['observed_dt']
        if sampled:
            legacy = json.loads((self.directory / 'legacy/simulation.json').read_text())
            if (report.get('review_macros') != legacy['saved_frames']
                    or report['review_frames'] != report['samples_per_macro'] * report['review_macros']):
                raise ValueError('Native sample count differs from the original simulation span')
            self.interval_durations = native.verify_timeline(capture, legacy, report['burn'], report['samples_per_macro'])
        else:
            self.interval_durations = [.5] * len(self.timesteps)
        if len(self.timesteps) != len(self.cache.frames):
            raise ValueError('Billowy macro and solver timestep counts differ')
        self.velocity_paths = {}
        self.read_velocities = set()
        for frame, entry in self.cache.entries.items():
            relative = f'velocity/{frame:03d}.npz'
            if sampled and any(entry.get(k) != v for k, v in capture['samples'][frame].items()):
                raise ValueError('Manifest time differs from the observed native sample')
            if (entry.get('velocity') != relative or entry.get('substeps') != len(self.timesteps[frame])
                    or not entry.get('velocity_sha256')):
                raise ValueError('Billowy manifest lacks a complete advection interval')
            path = (self.cache.directory / relative).resolve()
            if not path.is_relative_to(self.cache.directory) or not path.is_file():
                raise ValueError('Billowy MAC packet path is outside the cache or missing')
            self.velocity_paths[frame] = path
        if report['total_substeps'] != sum(len(steps) for steps in self.timesteps):
            raise ValueError('Billowy evidence does not cover every solver substep')
        self.identity = {**origin, 'cache_manifest_sha256': self.cache.manifest_sha256,
                         'report_sha256': self.bindings[report_path], 'owner_sha256': self.bindings[owner_path]}
        self.verify()

    def load_mac(self, frame):
        path = self.velocity_paths[frame]
        expected = self.cache.entries[frame]['velocity_sha256']
        if digest(path) != expected:
            raise ValueError(f'Billowy MAC packet changed at macro {frame}')
        with np.load(path, allow_pickle=False) as packet:
            dt, mac = packet['dt'], packet['mac']
        if (not np.array_equal(dt, self.timesteps[frame]) or dt.dtype != np.float64
                or not np.isfinite(dt).all() or not (dt > 0).all() or abs(float(dt.sum()) - self.interval_durations[frame]) > 1e-6
                or mac.dtype != np.float32 or mac.shape != (len(dt), *self.cache.shape_zyx, 3)
                or not np.isfinite(mac).all() or digest(path) != expected):
            raise ValueError(f'Invalid billowy MAC or timestep packet at macro {frame}')
        self.read_velocities.add(frame)
        return mac, dt

    def verify(self):
        self.cache.verify()
        if any(digest(path) != sha for path, sha in self.bindings.items()):
            raise ValueError('Billowy source evidence changed during use')
        if any(digest(self.velocity_paths[n]) != self.cache.entries[n]['velocity_sha256']
               for n in self.read_velocities):
            raise ValueError('Consumed billowy velocity changed during use')
