"""Optional Mitsuba image/VJP adapter sharing the final-render scene exporter."""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

from neural_flow_style.rendering.scene import digest, scene_xml, write_backdrop, write_volume

VERSIONS = {'mitsuba': '3.9.0', 'drjit': '1.4.0'}
INTEGRATOR_SHA256 = 'f95ad70340c6128cc51f7cbafbff359e791aec4b0d43c949de512260d6486b42'
PATCHED_INTEGRATOR = 'tnst_prbvolpath_nee_reintersect'


def check_versions():
    actual = {name: importlib.metadata.version(name) for name in VERSIONS}
    if actual != VERSIONS:
        raise ValueError('This optimization adapter requires requirements-tnst-mitsuba.txt; got ' + str(actual))
    return actual


def install_cuda_integrator(output):
    """Apply the qualified loop-state repair to an exact installed source, never the package."""
    module = inspect.getmodule(type(mi.load_dict({'type': 'prbvolpath'})))
    source_path = Path(module.__file__)
    if digest(source_path) != INTEGRATOR_SHA256:
        raise ValueError('Installed PRB source differs from the qualified Mitsuba 3.9.0 source.')
    source = source_path.read_text()
    changes = [
        ('            si.t[active_medium] = dr.detach(si.t - mei.t)\n',
         '            needs_intersection |= active_medium\n'),
        ('mi.register_integrator("prbvolpath", lambda props: PRBVolpathIntegrator(props))',
         f'mi.register_integrator("{PATCHED_INTEGRATOR}", lambda props: PRBVolpathIntegrator(props))'),
    ]
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError('Qualified PRB patch context mismatch.')
        source = source.replace(old, new)
    distribution = importlib.metadata.distribution('mitsuba')
    license_path = distribution.locate_file('mitsuba-3.9.0.dist-info/licenses/LICENSE')
    license_text = Path(license_path).read_text()
    # Retain the complete upstream notice in the generated, ignored derivative.
    source = '\n'.join('# ' + line for line in license_text.splitlines()) + '\n' + source
    source_hash = hashlib.sha256(source.encode()).hexdigest()
    directory = Path(output) / 'integrator'
    directory.mkdir(exist_ok=True)
    path = directory / (PATCHED_INTEGRATOR + '.py')
    if not path.exists():
        path.write_text(source)
        (directory / 'MITSUBA-LICENSE.txt').write_text(license_text)
    name = 'mitsuba.python.ad.integrators.' + PATCHED_INTEGRATOR + '_' + mi.variant()
    if name not in sys.modules:
        specification = importlib.util.spec_from_file_location(name, path)
        loaded = importlib.util.module_from_spec(specification)
        sys.modules[name] = loaded
        specification.loader.exec_module(loaded)
    return {'integrator': PATCHED_INTEGRATOR, 'installed_source_sha256': INTEGRATOR_SHA256,
            'generated_source_sha256': source_hash, 'upstream_license_sha256': digest(license_path),
            'upstream': 'https://github.com/mitsuba-renderer/mitsuba3/tree/v3.9.0'}


def image_for_network(radiance, scene):
    exposed = radiance.clamp_min(0) * 2.0 ** scene['exposure_ev']
    encoded = torch.where(exposed <= .0031308, 12.92 * exposed,
                          1.055 * exposed.clamp_min(.0031308).pow(1 / 2.4) - .055)
    return encoded.clamp(0, 1).permute(2, 0, 1)[None]


def sample_seed(base, step, batch, stream):
    payload = json.dumps([base, step, batch, stream], separators=(',', ':')).encode()
    return int.from_bytes(hashlib.blake2s(payload, digest_size=4).digest(), 'little')


class Renderer:
    def __init__(self, scene, film, density, majorant, variant, output, integrator='prbvolpath', *, hide_emitters=None):
        if hide_emitters is not None and type(hide_emitters) is not bool:
            raise ValueError('Camera emitter visibility must be an explicit boolean')
        check_versions()
        mi.set_variant(variant)
        dr.set_thread_count(8)
        dr.set_flag(dr.JitFlag.Debug, False)
        self.scene_config = scene
        self.device = 'cuda' if variant == 'cuda_ad_rgb' else 'cpu'
        self.majorant = majorant
        self.provenance = {'integrator': integrator}
        if integrator == 'prbvolpath' and variant == 'cuda_ad_rgb':
            self.provenance = install_cuda_integrator(output)
            integrator = PATCHED_INTEGRATOR
        configuration = json.loads(json.dumps(scene))
        configuration['presets']['optimization'] = {
            'width': film[0], 'height': film[1], 'spp': 64, 'batch_spp': 32}
        xml = ET.fromstring(scene_xml(configuration, 'optimization', majorant))
        xml.find('integrator').set('type', integrator)
        if hide_emitters is not None:
            ET.SubElement(xml.find('integrator'), 'boolean', name='hide_emitters', value=str(hide_emitters).lower())
            self.provenance['hide_emitters'] = hide_emitters
        # Use the actual final-render XML builder, including geometry and camera.
        with tempfile.TemporaryDirectory(prefix='tnst-scene-', dir=output) as temporary:
            folder = Path(temporary)
            write_volume(folder / 'density.vol', self.grid(density).detach().cpu().numpy()[..., 0])
            if 'backdrop' in configuration:
                write_backdrop(folder / 'backdrop.ply', configuration['backdrop'])
            (folder / 'scene.xml').write_text(ET.tostring(xml, encoding='unicode'))
            self.scene = mi.load_file(str(folder / 'scene.xml'), optimize=False)
        self.parameters = mi.traverse(self.scene)
        self.key, = [name for name in self.parameters.keys() if name.endswith('sigma_t.data')]
        self.parameters.keep([self.key])

        @dr.wrap(source='torch', target='drjit')
        def wrapped(grid, spp, seed, reverse_seed):
            self.parameters[self.key] = grid
            self.parameters.update()
            return mi.render(self.scene, self.parameters, spp=spp, spp_grad=spp,
                             seed=seed, seed_grad=reverse_seed)

        self.wrapped = wrapped

    def grid(self, density):
        if density.ndim != 5 or density.shape[:2] != (1, 1):
            raise ValueError('A single NCDHW scalar density is required.')
        if not torch.isfinite(density).all() or density.min() < 0 or density.max() >= self.majorant:
            raise ValueError('Density must be finite, nonnegative and below the fixed majorant.')
        return density[0, 0].flip(1).contiguous()[..., None]

    def mean(self, density, spp, seed, batch_spp):
        grid = self.grid(density).detach().cpu().numpy()
        self.parameters[self.key] = mi.TensorXf(grid)
        self.parameters.update()
        total = None
        batches = spp // batch_spp
        for batch in range(batches):
            image = np.array(mi.render(self.scene, spp=batch_spp, seed=(seed + 31 * batch) % 2**32))
            if not np.isfinite(image).all() or np.any(image < 0):
                raise ValueError('Nonfinite or negative Mitsuba radiance.')
            total = image.astype(np.float64) / batches if total is None else total + image / batches
        return total.astype(np.float32)

    def derivative(self, profile, source, potential, parameters, objective, config, step):
        with torch.no_grad():
            density = profile.deform(source, potential.to(self.device), parameters)
        radiance = self.mean(density, config['primal_spp'], sample_seed(config['seed'], step, 0, 'primal'),
                             config['batch_spp'])
        leaf_image = torch.from_numpy(radiance).to(self.device).requires_grad_(True)
        loss = objective(image_for_network(leaf_image, self.scene_config))
        cotangent, = torch.autograd.grad(loss, leaf_image)
        accumulated = torch.zeros_like(density)
        batches = config['reverse_spp'] // config['batch_spp']
        for batch in range(batches):
            leaf = density.detach().requires_grad_(True)
            rendered = self.wrapped(self.grid(leaf), config['batch_spp'],
                                    sample_seed(config['seed'], step, batch, 'reverse-primal'),
                                    sample_seed(config['seed'], step, batch, 'reverse-adjoint'))
            contribution, = torch.autograd.grad(rendered, leaf, cotangent)
            accumulated += contribution / batches
        working = potential.detach().to(self.device).requires_grad_(True)
        deformed = profile.deform(source, working, parameters)
        derivative, = torch.autograd.grad(deformed, working, accumulated)
        if not torch.isfinite(derivative).all() or derivative.abs().max() == 0:
            raise ValueError('Nonfinite or zero control gradient.')
        return derivative, float(loss.detach())
