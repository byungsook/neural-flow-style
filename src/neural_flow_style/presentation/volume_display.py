"""Final-only Mitsuba density display using the existing volume scene exporter."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from neural_flow_style.rendering.scene import property_node, scene_xml, triple, write_volume


def volume_configuration(configuration, film, extinction_scale, albedo):
    """Use the surface display's physical camera, area lights and environment."""
    if not math.isfinite(extinction_scale) or extinction_scale <= 0 or not math.isfinite(albedo) or not 0 <= albedo <= 1:
        raise ValueError('Positive finite extinction scale and albedo in 0..1 required')
    domain = np.array(configuration['domain_zyx'][::-1])
    extent = max(domain)
    center = domain * np.array(configuration['camera']['target_fraction'])
    return dict(schema_version=1, extent_xyz=domain.tolist(), seed=2027,
        camera=dict(origin=(center + np.array(configuration['camera']['offset']) * extent).tolist(),
                    target=center.tolist(), up=[0, 1, 0], fov_x=configuration['camera']['fov']),
        environment_rgb=[configuration['environment']] * 3, exposure_ev=configuration['exposure_ev'],
        integrator=dict(type='volpath', max_depth=configuration['max_depth'], rr_depth=5),
        medium=dict(extinction_scale=extinction_scale, albedo=albedo, hg=0.),
        presets={'display': dict(width=film[0], height=film[1], spp=64, batch_spp=32)},
        lights=[dict(name=f'light{index}', origin=(center + np.array(light['offset']) * extent).tolist(),
                     target=center.tolist(), half_size=(np.array(light['size']) * extent).tolist(),
                     radiance_rgb=[light['radiance']] * 3) for index, light in enumerate(configuration['lights'])])


class VolumeDisplay:
    """Detached density as a participating medium, with no liquid isosurface.

    The cube is a null boundary for the volume's domain, not a meshed liquid.
    This display uses ordinary volpath and makes no derivative qualification.
    """
    def __init__(self, density, configuration, film, device, output, extinction_scale, albedo):
        import drjit as dr
        import mitsuba as mi
        import torch
        from neural_flow_style.rendering.mitsuba import check_versions

        versions = check_versions()
        if (density.requires_grad or density.ndim != 5 or density.shape[:2] != (1, 1)
                or density.dtype != torch.float32):
            raise ValueError('Detached float32 scalar NCDHW density required')
        original = np.ascontiguousarray(density[0, 0].flip(1).cpu().numpy())
        grid = np.pad(original, 1, mode='constant')
        if not np.isfinite(grid).all() or grid.min() < 0 or grid.max() <= 0:
            raise ValueError('Finite nonnegative nonempty density required')
        mi.set_variant('cuda_ad_rgb' if device == 'cuda' else 'llvm_ad_rgb')
        dr.set_thread_count(8)
        converted = volume_configuration(configuration, film, extinction_scale, albedo)
        majorant = float(grid.max()) * 1.05
        description = ET.fromstring(scene_xml(converted, 'display', majorant))
        domain = np.array(configuration['domain_zyx'][::-1])
        cell = domain / np.array(original.shape[::-1])
        expanded = domain + 2 * cell
        occupied = np.argwhere(grid > 0)
        lower = (occupied.min(0)[::-1] - 2) * cell
        upper = (occupied.max(0)[::-1] + 1) * cell
        extent = max(domain)
        center = domain * np.array(configuration['camera']['target_fraction'])
        # An exterior vacuum collar avoids coincident null-boundary/floor hits.
        # The expanded transform keeps all original cell centers exact.
        boundary = description.find("shape[@type='cube']/transform")
        # The null container encloses every nonzero trilinear sample's support,
        # with a half-cell of exterior vacuum. Grid/world mapping stays intact.
        # Avoid tracing a domain-sized cube of vacuum around a thin liquid sheet.
        boundary.find('scale').attrib.update(dict(zip(('x', 'y', 'z'), map(str, (upper - lower) / 2))))
        boundary.find('translate').attrib.update(dict(zip(('x', 'y', 'z'), map(str, (upper + lower) / 2))))
        transform = description.find("shape[@type='cube']/medium/volume/transform")
        transform.find('scale').attrib.update(dict(zip(('x', 'y', 'z'), map(str, expanded))))
        ET.SubElement(transform, 'translate', **dict(zip(('x', 'y', 'z'), map(str, -cell))))
        # Match the surface renderer's light-plane orientation as well as its positions.
        for light in description.findall("shape[@type='rectangle']"):
            light.find('transform/lookat').set('up', '0, 0, 1')
        floor = ET.SubElement(description, 'shape', type='rectangle', id='floor')
        transform = ET.SubElement(floor, 'transform', name='to_world')
        ET.SubElement(transform, 'scale', x=str(extent * 2), y=str(extent * 2), z=str(extent * 2))
        ET.SubElement(transform, 'rotate', x='1', angle='-90')
        ET.SubElement(transform, 'translate', x=str(center[0]),
                      y=str(configuration.get('floor_height_fraction', .06) * domain[1]), z=str(center[2]))
        material = ET.SubElement(floor, 'bsdf', type='diffuse')
        property_node(material, 'rgb', 'reflectance', '.32, .36, .4')
        for index, body in enumerate(configuration.get('context_objects', ())):
            shape = ET.SubElement(description, 'shape', type='obj', id=f'context{index}')
            property_node(shape, 'string', 'filename', body['geometry_file'])
            transform = ET.SubElement(shape, 'transform', name='to_world')
            ET.SubElement(transform, 'scale', **dict(zip(('x', 'y', 'z'), map(str, body['scale']))))
            ET.SubElement(transform, 'rotate', **dict(zip(('x', 'y', 'z'), map(str, body['rotation_axis']))),
                          angle=str(math.degrees(body['rotation_angle'])))
            ET.SubElement(transform, 'translate', **dict(zip(('x', 'y', 'z'), map(str, body['translation']))))
            material = ET.SubElement(shape, 'bsdf', type='diffuse')
            property_node(material, 'rgb', 'reflectance', triple(body['reflectance_rgb']))
        with tempfile.TemporaryDirectory(prefix='volume-display-', dir=output) as temporary:
            folder = Path(temporary)
            write_volume(folder / 'density.vol', grid)
            (folder / 'scene.xml').write_text(ET.tostring(description, encoding='unicode'))
            self.scene = mi.load_file(str(folder / 'scene.xml'), optimize=False)
        parameters = mi.traverse(self.scene)
        key, = [name for name in parameters.keys() if name.endswith('sigma_t.data')]
        if not np.array_equal(np.array(parameters[key])[..., 0], grid):
            raise ValueError('Loaded Mitsuba grid differs from the saved density')
        self.identity = dict(versions=versions, variant=mi.variant(), integrator=dict(type='volpath'),
            configuration=configuration, volume_configuration=converted, film=list(film),
            density_grid_sha256=hashlib.sha256(grid.tobytes()).hexdigest(), shape_zyx=list(grid.shape),
            original_density_grid_sha256=hashlib.sha256(original.tobytes()).hexdigest(),
            original_shape_zyx=list(original.shape), padding_vacuum_cells=1,
            bounds_xyz=[lower.tolist(), upper.tolist()],
            domain_bounds_xyz=[(-cell).tolist(), (domain + cell).tolist()],
            null_boundary_scope='Nonzero trilinear density support plus half-cell vacuum; exact full density grid transform preserved',
            maximum_density=float(grid.max()), majorant=majorant,
            orientation='Exact ZYX samples flipped in Y for physical Y up; exterior vacuum collar preserves original cell centers',
            liquid_meshing_executed=False, density_filter_executed=False, gradients_qualified=False)

    def mean(self, spp, seed, batch_spp=128):
        import mitsuba as mi

        total = None
        for start in range(0, spp, batch_spp):
            samples = min(batch_spp, spp - start)
            value = np.array(mi.render(self.scene, spp=samples, seed=(seed + start * 31) % 2**32))
            if not np.isfinite(value).all() or np.any(value < 0):
                raise ValueError('Nonfinite or negative volume radiance')
            total = value.astype(np.float64) * samples if total is None else total + value * samples
        return (total / spp).astype(np.float32)
