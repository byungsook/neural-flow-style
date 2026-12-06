"""Actual refractive water/white-surface-coverage rendering on fixed geometry."""
from __future__ import annotations

import importlib.metadata
import json

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

from neural_flow_style.features.export import digest
from neural_flow_style.paths import RESOURCE_ROOT


def scene_config(domain):
    config = json.loads((RESOURCE_ROOT / 'configs/lnst-foam-scene-v1.json').read_text())
    config['domain_zyx'] = list(domain)
    return config


class FoamRenderer:
    def __init__(self, mesh, configuration, grid, film=(128, 128), device='cuda', differentiable=False):
        versions = {name: importlib.metadata.version(name) for name in ('mitsuba', 'drjit')}
        if versions != {'mitsuba': '3.9.0', 'drjit': '1.4.0'}:
            raise ValueError('Use the locked Mitsuba 3.9 / Dr.Jit 1.4 runtime')
        if any(mesh[key].requires_grad for key in ('vertices', 'normals')):
            raise ValueError('Foam renderer does not admit moving-geometry derivatives')
        mi.set_variant('cuda_ad_rgb' if device == 'cuda' else 'llvm_ad_rgb')
        dr.set_thread_count(8)
        self.config, self.film = configuration, film
        transform = mi.ScalarTransform4f
        domain = np.asarray(configuration['domain_zyx'][::-1])
        extent = max(domain)
        center = domain * np.asarray(configuration['camera']['target_fraction'])
        camera = configuration['camera']
        water = configuration['water']
        absorption = water['absorption']
        scale = max(1., max(absorption))
        properties = mi.Properties()
        properties['bsdf'] = mi.load_dict({'type': 'blendbsdf',
            'weight': {'type': 'volume', 'volume': {'type': 'gridvolume',
                'data': mi.TensorXf(grid.detach().cpu().numpy()), 'filter_type': 'trilinear',
                'accel': configuration['foam']['texture_accel'],
                'to_world': transform().scale(domain.tolist())}},
            'bsdf_0': {'type': 'roughdielectric', 'distribution': 'ggx', 'alpha': water['roughness'],
                       'int_ior': water['ior'], 'ext_ior': 1.},
            'bsdf_1': {'type': 'roughplastic', 'distribution': 'ggx', 'alpha': configuration['foam']['roughness'],
                'diffuse_reflectance': {'type': 'rgb', 'value': configuration['foam']['reflectance_rgb']}}})
        properties['interior'] = mi.load_dict({'type': 'homogeneous',
            'sigma_t': {'type': 'rgb', 'value': [value / scale for value in absorption]},
            'scale': scale, 'albedo': 0.})
        self.liquid = mi.Mesh('liquid', len(mesh['vertices']), len(mesh['faces']), properties, has_vertex_normals=True)
        parameters = mi.traverse(self.liquid)
        parameters['vertex_positions'] = mi.Float(mesh['vertices'].detach().cpu().numpy().reshape(-1))
        parameters['vertex_normals'] = mi.Float(mesh['normals'].detach().cpu().numpy().reshape(-1))
        parameters['faces'] = mi.UInt(mesh['faces'].cpu().numpy().reshape(-1))
        parameters.update()
        integrator = 'prbvolpath' if differentiable else 'volpath'
        floor = configuration['floor']
        description = {'type': 'scene', 'integrator': {'type': integrator, 'max_depth': configuration['max_depth']},
            'sensor': {'type': 'perspective', 'fov': camera['fov'], 'fov_axis': 'x',
                'to_world': transform().look_at(origin=(center + np.asarray(camera['offset']) * extent).tolist(),
                    target=center.tolist(), up=[0, 1, 0]),
                'film': {'type': 'hdrfilm', 'width': film[0], 'height': film[1], 'sample_border': True,
                         'rfilter': {'type': 'gaussian'}}, 'sampler': {'type': 'independent', 'sample_count': 64}},
            'liquid': self.liquid, 'environment': {'type': 'constant', 'radiance': configuration['environment']},
            'floor': {'type': 'rectangle',
                'to_world': transform().translate([center[0], floor['height_fraction'] * domain[1], center[2]])
                    .rotate([1, 0, 0], -90).scale([extent * 2] * 3),
                'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'checkerboard',
                    'color0': {'type': 'rgb', 'value': floor['color0']},
                    'color1': {'type': 'rgb', 'value': floor['color1']},
                    'to_uv': mi.ScalarTransform3f().scale([floor['tiles']] * 2)}}}}
        for index, light in enumerate(configuration['lights']):
            description[f'light{index}'] = {'type': 'rectangle',
                'to_world': transform().look_at(origin=(center + np.asarray(light['offset']) * extent).tolist(),
                    target=center.tolist(), up=[0, 0, 1]).scale([light['size'][0] * extent, light['size'][1] * extent, 1.]),
                'emitter': {'type': 'area', 'radiance': light['radiance']}}
        self.scene = mi.load_dict(description)
        self.parameters = mi.traverse(self.scene)
        self.key = next(key for key in self.parameters.keys() if key.endswith('weight.volume.data'))
        self.parameters.keep([self.key])
        self.identity = {'versions': versions, 'variant': mi.variant(), 'integrator': integrator,
            'configuration': configuration, 'film': list(film), 'geometry_fixed': True,
            'parameter': self.key, 'template_sha256': digest(RESOURCE_ROOT / 'configs/lnst-foam-scene-v1.json')}

        @dr.wrap(source='torch', target='drjit')
        def wrapped(value, spp, seed, reverse_seed):
            self.parameters[self.key] = value
            self.parameters.update()
            return mi.render(self.scene, self.parameters, spp=spp, spp_grad=spp, seed=seed, seed_grad=reverse_seed)
        self.wrapped = wrapped

    def render(self, grid, spp=64, seed=777, reverse_seed=778):
        if not torch.isfinite(grid).all() or bool((grid < 0).any()) or bool((grid > 1).any()):
            raise ValueError('Finite 0–1 coverage texture required')
        value = self.wrapped(grid.contiguous(), spp, seed, reverse_seed)
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite water/foam radiance')
        return value

    def mean(self, grid, spp=2048, seed=2027, batch_spp=128):
        total = None
        for start in range(0, spp, batch_spp):
            samples = min(batch_spp, spp - start)
            with torch.no_grad():
                value = self.render(grid, samples, (seed + start * 31) % 2**32).detach().cpu().numpy()
            total = value.astype(np.float64) * samples if total is None else total + value * samples
        return (total / spp).astype(np.float32)

    def first_hits(self):
        width, height = self.film
        y, x = np.mgrid[:height, :width]
        ray, _ = self.scene.sensors()[0].sample_ray(0., .5,
            mi.Point2f(mi.Float(((x.ravel() + .5) / width).astype(np.float32)),
                       mi.Float(((y.ravel() + .5) / height).astype(np.float32))), mi.Point2f(.5))
        hit = self.scene.ray_intersect(ray)
        active = np.asarray(hit.is_valid() & (hit.shape == self.liquid))
        pixels = np.flatnonzero(active)
        xyz = np.asarray(hit.p).T[active]
        return pixels, xyz
