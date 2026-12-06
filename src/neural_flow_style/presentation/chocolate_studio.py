"""Final-only physical chocolate backdrop and procedural softbox environment."""
from __future__ import annotations

import copy
import hashlib
import json
import math

import numpy as np

from neural_flow_style.paths import RESOURCE_ROOT

STUDIO_PROFILE = RESOURCE_ROOT / 'configs/lnst-chocolate-studio-v2.json'


def studio_configuration():
    return json.loads(STUDIO_PROFILE.read_text())


def environment_pixels(specification):
    """Linear radiance at lat-long pixel centers in Mitsuba's Y-up convention."""
    height, width = specification['resolution_hw']
    v, u = np.meshgrid((np.arange(height) + .5) / height,
                       (np.arange(width) + .5) / width, indexing='ij')
    theta, phi = v * np.pi, u * (2 * np.pi)
    directions = np.stack([np.sin(phi) * np.sin(theta), np.cos(theta),
                           -np.cos(phi) * np.sin(theta)], axis=-1)
    pixels = np.full((height, width, 3), specification['fill'], dtype=np.float64)
    for light in specification['softboxes']:
        normal = np.asarray(light['direction_xyz'], dtype=np.float64)
        normal /= np.linalg.norm(normal)
        horizontal = np.cross([0., 1., 0.], normal)
        horizontal /= np.linalg.norm(horizontal)
        vertical = np.cross(normal, horizontal)
        facing = directions @ normal
        ax = np.arctan2(directions @ horizontal, facing)
        ay = np.arctan2(directions @ vertical, facing)
        sx, sy = np.deg2rad(light['half_angle_degrees_xy'])
        weight = np.exp(-((ax / sx) ** 4 + (ay / sy) ** 4)) * (facing > 0)
        pixels += weight[..., None] * np.asarray(light['radiance_rgb'])
    return pixels.astype(np.float32)


def attach_studio(renderer, specification):
    """Replace the floor/lights; keep liquid, obstacle transforms and camera."""
    import mitsuba as mi

    if (renderer.identity['integrator']['type'] != 'path'
            or renderer.config['material'] != 'glossy'):
        raise ValueError('Chocolate studio requires final-only opaque path rendering')
    domain = np.asarray(renderer.config['domain_zyx'][::-1], dtype=np.float64)
    extent = float(domain.max())
    center = domain * np.asarray(renderer.config['camera']['target_fraction'])
    floor = renderer.config['floor_height_fraction'] * domain[1]
    radius = specification['curve_radius_fraction'] * extent
    start_z = specification['curve_start_z_fraction'] * extent
    profile = [(floor, specification['front_z_fraction'] * extent, 1., 0.),
               (floor, start_z, 1., 0.)]
    for i in range(1, 65):
        angle = math.pi * i / 128
        profile.append((floor + radius * (1 - math.cos(angle)),
                        start_z - radius * math.sin(angle), math.cos(angle), math.sin(angle)))
    profile.append((floor + specification['wall_height_fraction'] * extent,
                    start_z - radius, 0., 1.))
    halfwidth = specification['half_width_fraction'] * extent
    vertices = np.array([[center[0] + dx, y, z] for y, z, _, _ in profile
                         for dx in (-halfwidth, halfwidth)], dtype=np.float32)
    normals = np.array([[0., ny, nz] for _, _, ny, nz in profile for _ in range(2)], dtype=np.float32)
    faces = np.array([[2*i, 2*i+1, 2*i+3] if triangle == 0 else [2*i, 2*i+3, 2*i+2]
                      for i in range(len(profile)-1) for triangle in (0, 1)], dtype=np.uint32)
    floor_rgb = np.asarray(specification['floor_reflectance_rgb'])
    wall_rgb = np.asarray(specification['wall_reflectance_rgb'])
    colors = np.array([(1-nz)*floor_rgb + nz*wall_rgb for _, _, _, nz in profile
                       for _ in range(2)], dtype=np.float32)
    properties = mi.Properties()
    properties['bsdf'] = mi.load_dict({'type': 'diffuse',
        'reflectance': {'type': 'mesh_attribute', 'name': 'vertex_color'}})
    backdrop = mi.Mesh('studio_backdrop', len(vertices), len(faces), properties, has_vertex_normals=True)
    backdrop.add_attribute('vertex_color', 3, colors.reshape(-1))
    parameters = mi.traverse(backdrop)
    parameters['vertex_positions'] = mi.Float(vertices.reshape(-1))
    parameters['vertex_normals'] = mi.Float(normals.reshape(-1))
    parameters['faces'] = mi.UInt(faces.reshape(-1))
    parameters.update()
    pixels = environment_pixels(specification['environment'])
    environment = mi.load_dict({'type': 'envmap', 'bitmap': mi.Bitmap(pixels)})
    loaded = np.array(mi.traverse(environment)['data'])
    if not np.allclose(loaded[:, 1:-1], pixels, rtol=1e-6, atol=1e-6):
        raise ValueError('Loaded studio environment differs from its linear radiance map')
    old = renderer.scene
    liquid = [shape for shape in old.shapes() if shape.id() == 'liquid']
    if len(liquid) != 1:
        raise ValueError('One independent liquid mesh required for final studio display')
    description = {'type': 'scene', 'sensor': old.sensors()[0], 'integrator': old.integrator(),
                   'liquid': liquid[0], 'backdrop': backdrop, 'environment': environment}
    # The parser can combine identical diffuse materials and hide the floor in
    # a merged obstacle mesh. Copying that shape would retain a coplanar floor.
    # Reload the exact simulator geometry/transforms and disable parser merging.
    transform = mi.ScalarTransform4f
    for index, body in enumerate(renderer.config.get('context_objects', ())):
        description[f'context{index}'] = {'type': 'obj', 'filename': body['geometry_file'],
            'to_world': transform().translate(body['translation']).rotate(body['rotation_axis'],
                math.degrees(body['rotation_angle'])).scale(body['scale']),
            'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': body['reflectance_rgb']}}}
    panels = []
    sensor = old.sensors()[0]
    for index, light in enumerate(specification.get('area_lights', ())):
        position = center + extent * np.asarray(light['offset_xyz'])
        target = domain * np.asarray(light['target_fraction_xyz'])
        to_world = transform().look_at(origin=position.tolist(), target=target.tolist(), up=[0., 1., 0.])
        to_world = to_world.scale([extent * light['half_size_fraction'][0],
                                  extent * light['half_size_fraction'][1], 1.])
        uv, camera_corners = [], []
        for x in (-1., 1.):
            for y in (-1., 1.):
                interaction = mi.Interaction3f()
                interaction.p = mi.Point3f(to_world @ mi.ScalarPoint3f(x, y, 0.))
                direction, _ = sensor.sample_direction(interaction, mi.Point2f(.5))
                uv.append(np.array(direction.uv).reshape(2) / np.asarray(renderer.film))
                camera_corners.append(np.array(sensor.world_transform().inverse() @ interaction.p).reshape(3))
        uv, camera_corners = np.asarray(uv), np.asarray(camera_corners)
        outside = (np.all(camera_corners[:, 2] <= 0) or np.any(np.all(uv < 0, axis=0))
                   or np.any(np.all(uv > 1, axis=0)))
        if not outside:
            raise ValueError('A complete studio light panel must lie outside the camera film')
        description[f'studio_light{index}'] = {'type': 'rectangle', 'to_world': to_world,
            'bsdf': {'type': 'diffuse', 'reflectance': 0.},
            'emitter': {'type': 'area', 'radiance': {'type': 'rgb', 'value': light['radiance_rgb']}}}
        panels.append(dict(position_xyz=position.tolist(), target_xyz=target.tolist(),
                           uv_corners=uv.tolist(), outside_film=True))
    renderer.scene = mi.load_dict(description, optimize=False)
    renderer.parameters = mi.traverse(renderer.scene)
    renderer.color_key = next(key for key in renderer.parameters.keys() if key.endswith('base_color.volume.data'))
    renderer.parameters.keep(['liquid.vertex_positions', 'liquid.vertex_normals', renderer.color_key])
    renderer.identity = copy.deepcopy(renderer.identity)
    renderer.identity['studio'] = dict(profile=copy.deepcopy(specification),
        environment_pixels_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
        floor_height=float(floor), curve_start_z=float(start_z), wall_z=float(start_z-radius),
        backdrop_vertices=len(vertices), backdrop_triangles=len(faces),
        area_light_visibility=panels,
        scope='Physical painted diffuse cyclorama, procedural environment and finite softboxes; no background compositing; final only')
    return renderer
