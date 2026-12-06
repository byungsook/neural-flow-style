"""Closed, piecewise differentiable liquid surfaces on a regular tetrahedral grid.

Topology is selected from detached signs, then edge interpolation remains in the
Torch graph. This is a local derivative between topology changes, not a
derivative of triangle creation/deletion. Each new field is remeshed.
"""
from __future__ import annotations

import hashlib
import math

import torch


def liquid_fields(frame, variable, mode, metadata):
    from neural_flow_style.particles.reconstruction import particle_to_grid, weighted_particle_to_grid

    if len(metadata['domain']) != 3 or mode not in ('position', 'color'):
        raise ValueError('3D liquid supports position and color controls')
    positions = frame['positions'] + variable if mode == 'position' else frame['positions']
    colors = variable.clamp(0, 1) if mode == 'color' else frame['color']
    options = dict(domain=tuple(metadata['domain']), resolution=tuple(metadata['resolution']),
                   radius=metadata['radius'], neighbors=metadata['neighbors'], support=4., clip=False)
    density = particle_to_grid(positions[None], rest_density=metadata['rest_density'], **options)
    density = density / metadata['rest_density']
    kernel = density.new_tensor([1., 3., 1.])
    kernel = torch.einsum('i,j,k->ijk', kernel, kernel, kernel)
    density = torch.nn.functional.conv3d(density, (kernel / kernel.sum())[None, None], padding=1)
    rgb = weighted_particle_to_grid(positions[None], colors[None], **options)
    return density, rgb


def surface_mesh(density, color, domain, isovalue=.45):
    """Return XYZ vertices, outward faces, RGB and smooth normals from NCDHW.

    Values live at cell centers. The six tetrahedra share the same cube diagonal
    everywhere. Shared crossing edges are welded to avoid cracks.
    """
    if (density.ndim != 5 or density.shape[:2] != (1, 1) or min(density.shape[2:]) < 3
            or color.shape != (1, 3, *density.shape[2:]) or len(domain) != 3
            or density.dtype not in (torch.float32, torch.float64) or color.dtype != density.dtype
            or color.device != density.device or not torch.isfinite(density).all()
            or not torch.isfinite(color).all() or not math.isfinite(isovalue) or isovalue <= 0
            or any(not math.isfinite(x) or x <= 0 for x in domain)):
        raise ValueError('Finite scalar/RGB 3D fields, positive domain and isovalue required')
    field = density[0, 0].flip(1)
    rgb = color[0].flip(2).movedim(0, -1).reshape(-1, 3)
    shifted = field.detach() - isovalue
    if any(bool((face >= 0).any()) for face in
           (shifted[0], shifted[-1], shifted[:, 0], shifted[:, -1], shifted[:, :, 0], shifted[:, :, -1])):
        raise ValueError('Liquid touches the grid boundary; a closed interior surface is required')
    if bool((shifted.abs() < 1e-9).any()):
        raise ValueError('Isosurface coincides with a grid node; choose a different isovalue')
    depth, height, width = field.shape
    z, y, x = torch.meshgrid(*(torch.arange(size, device=field.device) for size in field.shape), indexing='ij')
    nodes = torch.stack(((x + .5) * domain[2] / width, (y + .5) * domain[1] / height,
                         (z + .5) * domain[0] / depth), -1).to(field.dtype).reshape(-1, 3)
    base = (z[:-1, :-1, :-1] * height * width + y[:-1, :-1, :-1] * width + x[:-1, :-1, :-1]).reshape(-1)
    offsets = torch.tensor([0, 1, width, width + 1, height * width, height * width + 1,
                            height * width + width, height * width + width + 1], device=field.device)
    cubes = base[:, None] + offsets
    division = torch.tensor([[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7],
                             [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]], device=field.device)
    tetrahedra = cubes[:, division].reshape(-1, 4)
    signs = shifted.reshape(-1)[tetrahedra] > 0
    cases = (signs.to(torch.int64) * signs.new_tensor([1, 2, 4, 8], dtype=torch.int64)).sum(-1)
    edge_groups, triangle_groups, outward_groups = [], [], []
    offset = 0
    for case in range(1, 15):
        selected = tetrahedra[cases == case]
        if not len(selected):
            continue
        inside = [index for index in range(4) if case & (1 << index)]
        outside = [index for index in range(4) if not case & (1 << index)]
        if len(inside) == 1:
            pairs = [(inside[0], index) for index in outside]
            local_faces = [[0, 1, 2]]
        elif len(outside) == 1:
            pairs = [(index, outside[0]) for index in inside]
            local_faces = [[0, 1, 2]]
        else:
            pairs = [(inside[0], outside[0]), (inside[0], outside[1]),
                     (inside[1], outside[0]), (inside[1], outside[1])]
            local_faces = [[0, 1, 3], [0, 3, 2]]
        edges = selected[:, torch.tensor(pairs, device=field.device)].reshape(-1, 2)
        local = torch.tensor(local_faces, device=field.device)
        triangles = (torch.arange(len(selected), device=field.device)[:, None, None] * len(pairs) + local)
        outward = nodes[selected[:, outside]].mean(1) - nodes[selected[:, inside]].mean(1)
        edge_groups.append(edges)
        triangle_groups.append(triangles.reshape(-1, 3) + offset)
        outward_groups.append(outward[:, None].expand(-1, len(local), -1).reshape(-1, 3))
        offset += len(edges)
    if not edge_groups:
        raise ValueError('No liquid surface at this isovalue')
    edges, inverse = torch.unique(torch.cat(edge_groups).sort(-1).values, dim=0, return_inverse=True)
    faces = inverse[torch.cat(triangle_groups)]
    # Resolve small triangles and their normals in float64 before conversion to
    # the renderer's float32 geometry. Signs and source SPH values are unchanged.
    samples = field.reshape(-1)[edges].to(torch.float64)
    fraction = (isovalue - samples[:, 0]) / (samples[:, 1] - samples[:, 0])
    nodes = nodes.to(torch.float64)
    vertices = nodes[edges[:, 0]] + fraction[:, None] * (nodes[edges[:, 1]] - nodes[edges[:, 0]])
    colors = rgb[edges[:, 0]] + fraction[:, None] * (rgb[edges[:, 1]] - rgb[edges[:, 0]])
    # Winding depends on tetrahedron signs, not tiny interpolated triangle areas.
    # Mid-edge polygons have the same winding and remain well conditioned even
    # when a crossing approaches a grid node at float32 precision.
    with torch.no_grad():
        midpoint = (nodes[edges[:, 0]] + nodes[edges[:, 1]]) * .5
        points = midpoint[faces]
        cross = torch.linalg.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        reverse = (cross * torch.cat(outward_groups)).sum(-1) < 0
        faces[reverse] = faces[reverse][:, [0, 2, 1]]
    # Area-weighted mesh normals agree with the rendered geometry. Field-gradient
    # normals can reverse relative to a triangle around a saddle and produce
    # invalid shading frames. Float64 also avoids cancellation on small faces.
    points = vertices[faces]
    face_normals = torch.linalg.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals = vertices.new_zeros(vertices.shape).index_add(0, faces.reshape(-1),
        face_normals[:, None].expand(-1, 3, -1).reshape(-1, 3))
    length = normals.norm(dim=-1, keepdim=True)
    if bool((length == 0).any()) or not torch.isfinite(length).all():
        raise ValueError('Degenerate liquid vertex normals')
    normals = normals / length
    topology = hashlib.sha256(edges.cpu().numpy().tobytes() + faces.cpu().numpy().tobytes()).hexdigest()
    return {'vertices': vertices.to(field.dtype), 'faces': faces, 'color': colors.to(field.dtype), 'normals': normals.to(field.dtype),
            'color_grid': color[0].flip(2).movedim(0, -1).contiguous(),
            'topology_sha256': topology, 'minimum_node_margin': float(shifted.abs().min())}


def validate_closed(mesh):
    """Every welded edge has exactly two oppositely oriented face incidences."""
    faces = mesh['faces']
    edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    welded, inverse, counts = torch.unique(edges.sort(-1).values, dim=0, return_inverse=True, return_counts=True)
    orientation = torch.where(edges[:, 0] < edges[:, 1], 1, -1)
    balances = torch.zeros(len(welded), dtype=orientation.dtype, device=faces.device).index_add(0, inverse, orientation)
    if not bool((counts == 2).all()) or bool((balances != 0).any()):
        raise ValueError('Surface has open, nonmanifold or inconsistently oriented edges')
    return {'closed': True, 'vertices': len(mesh['vertices']), 'faces': len(faces), 'edges': len(welded)}
