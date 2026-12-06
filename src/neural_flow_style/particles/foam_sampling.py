"""Frozen sparse particle-to-texture sampling at a known liquid surface."""
from __future__ import annotations

import itertools

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
import torch

from neural_flow_style.particles.reconstruction import kernel_weight


def initial_groups(positions, resolution):
    """One carried scalar per initial simulation cell, shared by its stable IDs."""
    cells = np.floor(np.asarray(positions) * np.asarray(resolution)).astype(np.int64)
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    return inverse.astype(np.int32), len(unique)


def surface_weights(positions, hit_zyx, metadata, density, device='cpu', groups=None):
    """Factor SPH accumulation, identical smoothing and trilinear texture lookup.

    The scalar field is linear in particle coverage when geometry/occupancy are
    frozen. Its sparse rows retain every contributing ID, without truncating
    the neighborhood or differentiating path transport.
    """
    resolution = np.asarray(metadata['resolution'], dtype=np.int64)
    domain = np.asarray(metadata['domain'], dtype=np.float64)
    cells = domain / resolution
    if not np.allclose(cells, cells[0], rtol=1e-6):
        raise ValueError('Isotropic source cells required')
    hits = np.asarray(hit_zyx, dtype=np.float64)
    locations = hits * resolution - .5
    base = np.floor(locations).astype(np.int64)
    fraction = locations - base
    offsets = np.asarray(list(itertools.product((0, 1), repeat=3)))
    corners = base[:, None] + offsets
    if (corners < 0).any() or (corners >= resolution).any():
        raise ValueError('Closed interior liquid texture samples required')
    unique_corners, inverse = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
    trilinear = np.prod(np.where(offsets[None] == 1, fraction[:, None], 1 - fraction[:, None]), -1)
    # Occupancy is stored Y down; texture/cell coordinates here are Y up.
    occupancy = np.asarray(density)[0, 0, :, ::-1, :]
    corner_density = occupancy[tuple(unique_corners.T)]
    # coverage_grid leaves the numerator unnormalized in near-vacuum cells.
    denominator = np.where(corner_density > 1e-8, corner_density, 1.)
    lookup = sparse.csr_matrix((trilinear.ravel() / denominator[inverse],
        (np.repeat(np.arange(len(hits)), 8), inverse)), shape=(len(hits), len(unique_corners)))
    smoothing_offsets = np.asarray(list(itertools.product((-1, 0, 1), repeat=3)))
    nodes = unique_corners[:, None] + smoothing_offsets
    valid = ((nodes >= 0) & (nodes < resolution)).all(-1)
    unique_nodes, node_inverse = np.unique(nodes[valid], axis=0, return_inverse=True)
    kernel = np.prod(np.asarray([1., 3., 1.])[smoothing_offsets + 1], -1) / 125
    smooth = sparse.csr_matrix((np.broadcast_to(kernel, valid.shape)[valid],
        (np.broadcast_to(np.arange(len(unique_corners))[:, None], valid.shape)[valid], node_inverse)),
        shape=(len(unique_corners), len(unique_nodes)))
    physical = np.asarray(positions, dtype=np.float64) * domain
    centers = (unique_nodes + .5) * cells
    radius = metadata['radius'] * 4
    if radius / cells[0] > metadata['neighbors']:
        raise ValueError('SPH support must fit the configured grid neighborhood')
    neighborhoods = cKDTree(physical).query_ball_point(centers, radius, workers=8)
    counts = np.asarray([len(group) for group in neighborhoods])
    rows = np.repeat(np.arange(len(neighborhoods)), counts)
    columns = np.concatenate([np.asarray(group, dtype=np.int64) for group in neighborhoods])
    # Match the production particle dtype/device for compact-kernel arithmetic.
    # Float64 re-evaluation of tiny tail values otherwise differs appreciably
    # after dividing by the original float32 occupancy near vacuum corners.
    points = torch.from_numpy(np.asarray(positions)).to(device)
    tensor_domain = points.new_tensor(domain)
    tensor_centers = (torch.from_numpy(unique_nodes).to(device=device, dtype=points.dtype) + .5) * cells[0]
    delta = points[torch.from_numpy(columns).to(device)] * tensor_domain - tensor_centers[torch.from_numpy(rows).to(device)]
    q = torch.linalg.vector_norm(delta, dim=-1) / radius
    weight = kernel_weight(q, radius, 3) * (.8 * (2 * metadata['radius'])**3)
    weight = weight.cpu().numpy().astype(np.float64)
    control_columns = columns if groups is None else groups[columns]
    count = len(positions) if groups is None else int(groups.max()) + 1
    contribution = sparse.csr_matrix((weight, (rows, control_columns)), shape=(len(unique_nodes), count))
    matrix = (lookup @ smooth @ contribution).tocsr()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    sums = np.asarray(matrix.sum(1)).ravel()
    partitions = np.where(corner_density > 1e-8, 1., corner_density)
    expected_partition = (trilinear * partitions[inverse].reshape(-1, 8)).sum(1)
    error = float(np.abs(sums - expected_partition).max())
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any() or error > 2e-4:
        raise ValueError(f'Surface coverage partition differs from reconstructed occupancy: {error}')
    return {'surface_rows': np.repeat(np.arange(len(hits), dtype=np.int32), np.diff(matrix.indptr)),
        'surface_neighbors': matrix.indices.astype(np.int32), 'surface_weights': matrix.data.astype(np.float32)}, {
        'samples': len(hits), 'contributions': matrix.nnz, 'maximum_partition_error': error,
        'scope': 'All contributing particles, identical SPH/smoothing/occupancy and trilinear first-hit texture lookup; fixed geometry; no transport derivative'}
