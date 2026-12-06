"""Optional Mitsuba surface path tracing and geometry/material VJPs for LNST."""
from __future__ import annotations

import importlib.metadata
import json
import math

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

from neural_flow_style.features.export import digest
from neural_flow_style.paths import RESOURCE_ROOT


def scene_config(domain, material='glossy'):
    config = json.loads((RESOURCE_ROOT / 'configs/lnst-liquid-scene-v1.json').read_text())
    if len(domain) != 3 or any(x <= 0 or not np.isfinite(x) for x in domain) or material not in ('glossy', 'water'):
        raise ValueError('Positive ZYX domain and glossy/water liquid material required')
    config['domain_zyx'] = list(domain)
    config['material'] = material
    return config


class LiquidRenderer:
    def __init__(self, mesh, configuration, film=(96, 96), device='cuda', differentiable=True):
        versions = {name: importlib.metadata.version(name) for name in ('mitsuba', 'drjit')}
        if versions != {'mitsuba': '3.9.0', 'drjit': '1.4.0'}:
            raise ValueError('Liquid rendering requires the locked Mitsuba 3.9/Dr.Jit 1.4 environment')
        mi.set_variant('cuda_ad_rgb' if device == 'cuda' else 'llvm_ad_rgb')
        dr.set_thread_count(8)
        self.config, self.topology = configuration, mesh['topology_sha256']
        self.device = device
        self.film = film
        transform = mi.ScalarTransform4f
        domain = np.array(configuration['domain_zyx'][::-1])
        extent = max(domain)
        center = domain * np.array(configuration['camera']['target_fraction'])
        camera = configuration['camera']
        sensor = {'type': 'perspective', 'fov': camera['fov'], 'fov_axis': 'x',
            'to_world': transform().look_at(origin=(center + np.array(camera['offset']) * extent).tolist(),
                target=center.tolist(), up=[0, 1, 0]),
            'film': {'type': 'hdrfilm', 'width': film[0], 'height': film[1], 'sample_border': True,
                     'rfilter': {'type': 'gaussian'}},
            'sampler': {'type': 'independent', 'sample_count': 64}}
        material = configuration['material']
        properties = mi.Properties()
        if material == 'glossy':
            properties['bsdf'] = mi.load_dict({'type': 'principled',
                'base_color': {'type': 'volume', 'volume': {'type': 'gridvolume',
                    'data': mi.TensorXf(mesh['color_grid'].detach().cpu().numpy()),
                    'to_world': transform().scale(domain.tolist()), 'filter_type': 'trilinear'}},
                'roughness': configuration['glossy']['roughness'], 'metallic': 0.,
                'spec_trans': 0.})
        else:
            properties['bsdf'] = mi.load_dict({'type': 'roughdielectric', 'distribution': 'ggx',
                'alpha': configuration['water']['roughness'], 'int_ior': 1.333, 'ext_ior': 1.})
            absorption = configuration['water']['absorption']
            absorption_scale = max(1., max(absorption))
            properties['interior'] = mi.load_dict({'type': 'homogeneous', 'sigma_t':
                {'type': 'rgb', 'value': [value / absorption_scale for value in absorption]},
                'scale': absorption_scale, 'albedo': 0.})
        shape = mi.Mesh('liquid', len(mesh['vertices']), len(mesh['faces']), properties, has_vertex_normals=True)
        shape.add_attribute('vertex_color', 3, mesh['color'].detach().cpu().numpy().reshape(-1))
        parameters = mi.traverse(shape)
        parameters['vertex_positions'] = mi.Float(mesh['vertices'].detach().cpu().numpy().reshape(-1))
        parameters['vertex_normals'] = mi.Float(mesh['normals'].detach().cpu().numpy().reshape(-1))
        parameters['faces'] = mi.UInt(mesh['faces'].cpu().numpy().reshape(-1))
        parameters.update()
        integrator = {'type': 'prb_projective', 'max_depth': configuration['max_depth'], 'guiding': 'none'} if differentiable else {
            'type': 'volpath' if material == 'water' else 'path', 'max_depth': configuration['max_depth']}
        description = {'type': 'scene', 'integrator': integrator, 'sensor': sensor, 'liquid': shape,
            'environment': {'type': 'constant', 'radiance': configuration['environment']},
            'floor': {'type': 'rectangle', 'to_world': transform().translate([center[0], configuration.get('floor_height_fraction', .06) * domain[1], center[2]])
                      .rotate([1, 0, 0], -90).scale([extent * 2, extent * 2, extent * 2]),
                      'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': [.32, .36, .4]}}}}
        for index, body in enumerate(configuration.get('context_objects', ())):
            description[f'context{index}'] = {'type': 'obj', 'filename': body['geometry_file'],
                'to_world': transform().translate(body['translation']).rotate(body['rotation_axis'],
                    math.degrees(body['rotation_angle'])).scale(body['scale']),
                'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': body['reflectance_rgb']}}}
        for index, light in enumerate(configuration['lights']):
            description[f'light{index}'] = {'type': 'rectangle',
                'to_world': transform().look_at(origin=(center + np.array(light['offset']) * extent).tolist(),
                    target=center.tolist(), up=[0, 0, 1]).scale([light['size'][0] * extent, light['size'][1] * extent, 1.]),
                'emitter': {'type': 'area', 'radiance': light['radiance']}}
        self.scene = mi.load_dict(description)
        self.parameters = mi.traverse(self.scene)
        self.color_key = next((key for key in self.parameters.keys() if key.endswith('base_color.volume.data')), None)
        if material == 'glossy' and self.color_key is None:
            raise ValueError('Liquid 3D color texture parameter is missing')
        self.parameters.keep(['liquid.vertex_positions', 'liquid.vertex_normals'] + ([self.color_key] if self.color_key else []))
        self.identity = {'versions': versions, 'variant': mi.variant(), 'integrator': integrator,
            'configuration': configuration, 'film': list(film),
            'color_texture': 'Trilinear ZYX RGB grid, Y up, physical XYZ domain transform',
            'mesh_precision': 'Float64 interpolation/normals; float32 Mitsuba geometry',
            'template_sha256': digest(RESOURCE_ROOT / 'configs/lnst-liquid-scene-v1.json'),
            'topology_derivative': 'Local edge-interpolation derivative; detached sign classification; remesh per evaluation'}

        @dr.wrap(source='torch', target='drjit')
        def wrapped(vertices, normals, color_grid, spp, seed, reverse_seed):
            self.parameters['liquid.vertex_positions'] = vertices.array
            self.parameters['liquid.vertex_normals'] = normals.array
            if self.color_key:
                self.parameters[self.color_key] = color_grid
            self.parameters.update()
            return mi.render(self.scene, self.parameters, spp=spp, spp_grad=spp, seed=seed, seed_grad=reverse_seed)
        self.wrapped = wrapped

    def render(self, mesh, spp=64, seed=777, reverse_seed=778):
        if mesh['topology_sha256'] != self.topology:
            raise ValueError('Topology changed; rebuild the liquid renderer before evaluating')
        radiance = self.wrapped(mesh['vertices'].contiguous(), mesh['normals'].contiguous(),
            mesh['color_grid'].contiguous(), spp, seed, reverse_seed)
        if not torch.isfinite(radiance).all():
            raise ValueError('Nonfinite liquid radiance')
        return radiance

    def mean(self, mesh, spp=2048, seed=9101, batch_spp=128):
        if spp < 1 or batch_spp < 1:
            raise ValueError('Positive sample counts required')
        total = None
        for start in range(0, spp, batch_spp):
            samples = min(batch_spp, spp - start)
            with torch.no_grad():
                value = self.render(mesh, samples, (seed + start * 31) % 2**32).detach().cpu().numpy()
            total = value.astype(np.float64) * samples if total is None else total + value * samples
        return (total / spp).astype(np.float32)


def network_image(radiance, exposure_ev=0.):
    linear = radiance.clamp_min(0) * 2 ** exposure_ev
    encoded = torch.where(linear <= .0031308, linear * 12.92,
        1.055 * linear.clamp_min(.0031308).pow(1 / 2.4) - .055)
    return encoded.clamp(0, 1).permute(2, 0, 1)[None]
