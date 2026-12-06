"""Independent PyTorch operations for bounded paper-aligned TNST/LNST runs.

Tensors use [1,C,Z,Y,X], particle positions use cell coordinates [Z,Y,X].
These operations are not a port of the unqualified production Warp renderer.
"""
import math

import torch
import torch.nn.functional as F


def grid(size, *, device, dtype):
    axes = [torch.linspace(-1, 1, n, device=device, dtype=dtype) for n in size]
    z, y, x = torch.meshgrid(*axes, indexing="ij")
    return torch.stack((x, y, z), -1)[None]


def advect(field, velocity):
    """First-order SL, velocity [1,3,Z,Y,X] in normalized [-1,1] XYZ units.

    Border extension and align_corners=True are explicit modern conventions.
    """
    coordinates = grid(field.shape[-3:], device=field.device, dtype=field.dtype)
    xyz = coordinates - velocity.movedim(1, -1)
    zsize, ysize, xsize = field.shape[-3:]
    scale = field.new_tensor([xsize-1, ysize-1, zsize-1])
    cell = ((xyz+1)*scale/2).clamp_min(0)
    cell = torch.minimum(cell, scale)
    lower = cell.floor().long()
    fraction = cell-lower
    flat = field.flatten(2)
    result = torch.zeros_like(field)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                offset = lower.new_tensor([dx, dy, dz])
                index = torch.minimum(lower+offset, scale.long())
                index = (index[..., 2]*ysize+index[..., 1])*xsize+index[..., 0]
                sampled = flat.gather(2, index.flatten(1)[:, None].expand(-1, field.shape[1], -1)).reshape_as(field)
                weight = torch.ones_like(fraction[..., 0])
                for axis, high in enumerate((dx, dy, dz)):
                    weight = weight*(fraction[..., axis] if high else 1-fraction[..., axis])
                result = result + sampled*weight[:, None]
    return result


def difference(field, axis):
    d = torch.diff(field, dim=axis)
    return torch.cat((d, d.select(axis, d.shape[axis]-1).unsqueeze(axis)), dim=axis)


def potential_velocity(potential, mixture=1.0):
    """Scalar gradient / vector curl blend; forward differences, replicated last.

    Scalar potential is channel 0; vector potential XYZ occupies channels 1:4
    when mixture is not one. Derivatives commute away from boundary padding.
    Scale follows the reference's height-scaled potential and per-axis division.
    """
    scalar = potential[:, :1]
    grad = torch.cat([difference(scalar, a) for a in (-1, -2, -3)], 1)
    if mixture != 1:
        a = potential[:, 1:4]
        if a.shape[1] != 3:
            raise ValueError("curl requires three vector-potential channels")
        ax, ay, az = a.split(1, dim=1)
        curl = torch.cat((difference(az, -2)-difference(ay, -3),
                          difference(ax, -3)-difference(az, -1),
                          difference(ay, -1)-difference(ax, -2)), 1)
        grad = mixture*grad + (1-mixture)*curl
    z, y, x = potential.shape[-3:]
    scale = potential.new_tensor([y/x, 1, y/z]).view(1, 3, 1, 1, 1)
    return grad*scale


def render_volume(density, transmit=0.1, image_size=64):
    """Paper/reference orthographic emission-absorption surrogate, max normalized.

    Reverse Z integration, inclusive optical depth, grayscale RGB. Safe vacuum
    denominator is the sole zero-density guard (historical reference divides by 0).
    """
    d = density.clamp_min(0).flip(2)
    image = (d * torch.exp(-d.cumsum(2)*transmit)).sum(2)
    image = image / image.amax().clamp_min(1e-12)
    image = F.interpolate(image, (image_size, image_size), mode="bilinear", align_corners=False)
    return image.expand(-1, 3, -1, -1)


def gaussian_smooth(field, sigma):
    if sigma <= 0:
        return field
    radius = math.ceil(3*sigma)
    t = torch.arange(-radius, radius+1, device=field.device, dtype=field.dtype)
    w = torch.exp(-0.5*(t/sigma)**2)
    w /= w.sum()
    c = field.shape[1]
    for axis in range(3):
        shape = [1, 1, 1]
        shape[axis] = len(w)
        kernel = w.reshape(1, 1, *shape).expand(c, 1, *shape)
        pad = [0]*6
        pad[2*(2-axis):2*(2-axis)+2] = [radius, radius]
        field = F.conv3d(F.pad(field, pad, mode="replicate"), kernel, groups=c)
    return field


def laplacian_normalize(field, levels=3):
    """Pyramid gradient normalization; binomial 5-tap, reference 3D factor 5.

    Modern boundary convention: symmetric two-cell zero padding, including for
    odd dimensions; not claimed bitwise equal to TensorFlow SAME transpose.
    """
    if levels == 0:
        return field / field.abs().mean().clamp_min(1e-7)
    v = field.new_tensor([1, 4, 6, 4, 1])
    k = torch.einsum("i,j,k->ijk", v, v, v)
    k = (k/k.sum()).view(1, 1, 5, 5, 5).expand(field.shape[1], 1, -1, -1, -1)

    def up(low, shape):
        outpad = tuple(n - (2*m-1) for n, m in zip(shape, low.shape[-3:]))
        return F.conv_transpose3d(low, k*5, stride=2, padding=2,
                                  output_padding=outpad, groups=field.shape[1])

    high = []
    for _ in range(levels):
        low = F.conv3d(field, k, stride=2, padding=2, groups=field.shape[1])
        high.append(field-up(low, field.shape[-3:]))
        field = low
    field = field/field.square().mean().sqrt().clamp_min(1e-10)
    for h in reversed(high):
        field = up(field, h.shape[-3:]) + h/h.square().mean().sqrt().clamp_min(1e-10)
    return field


def transport_window(updates, velocities, radius):
    """Snapshot-based TNST temporal gradient transport, not in-place frame order."""
    result = []
    for t in range(len(updates)):
        aligned = []
        for s in range(max(0, t-radius), min(len(updates), t+radius+1)):
            g = updates[s]
            if s < t:
                for j in range(s, t):
                    g = advect(g, velocities[j])
            elif s > t:
                for j in reversed(range(t, s)):
                    g = advect(g, -velocities[j])
            aligned.append(g)
        result.append(torch.stack(aligned).mean(0))
    return result


def cubic_weights(positions, size, support_radius):
    """Reference radial cubic SPH kernel over the configured 27-cell stencil.

    Boundary neighbor indices are filtered explicitly rather than relying on
    backend-dependent out-of-range scatter behavior. Positions are ZYX cells.
    """
    base = positions.floor().long()
    offsets = torch.cartesian_prod(*[torch.arange(-1, 2, device=positions.device)]*3)
    indices = base[:, None] + offsets[None]
    delta = positions[:, None] - (indices.to(positions.dtype)+0.5)
    q = torch.linalg.vector_norm(delta, dim=-1)/support_radius
    kernel = torch.where(q <= 0.5, 6*(q**3-q**2)+1, 2*(1-q)**3)
    kernel = torch.where(q <= 1, kernel, torch.zeros_like(kernel))
    kernel = kernel * (8/math.pi/support_radius**3)
    valid = ((indices >= 0) & (indices < size)).all(-1)
    valid &= ((positions >= 0) & (positions < size)).all(-1)[:, None]
    flat = ((indices[..., 0]*size+indices[..., 1])*size+indices[..., 2]).clamp(0, size**3-1)
    return flat, kernel*valid


def weighted_splat(values, indices, weights, size):
    numerator = values.new_zeros(size**3).scatter_add(0, indices.flatten(), (values[:, None]*weights).flatten())
    denominator = values.new_zeros(size**3).scatter_add(0, indices.flatten(), weights.flatten())
    out = torch.where(denominator > 1e-6, numerator/denominator.clamp_min(1e-6), numerator)
    return out.reshape(1, 1, size, size, size)


def particle_density(positions, attributes, size):
    fields = []
    for k in range(attributes.shape[1]):
        indices, weights = cubic_weights(positions, size, 2/(2**k))
        fields.append(weighted_splat(attributes[:, k], indices, weights, size))
    return torch.stack(fields).sum(0)


def smooth_particle_density(density):
    v = density.new_tensor([1, 3, 1])
    kernel = torch.einsum("i,j,k->ijk", v, v, v)
    return F.conv3d(density, (kernel/kernel.sum())[None, None], padding=1)


def align_particle_updates(ids, updates, sigma):
    """Gaussian temporal update filtering by ID, renormalized for births/deaths.

    This avoids historical contiguous-ID/padded-array assumptions. Missing IDs do
    not dilute an existing particle's update. Duplicate IDs fail rather than merge.
    """
    if any(torch.unique(i).numel() != i.numel() for i in ids):
        raise ValueError("particle IDs must be unique within each frame")
    if sigma <= 0:
        return [u.clone() for u in updates]
    result = []
    for t, target_ids in enumerate(ids):
        accum = torch.zeros_like(updates[t])
        denom = updates[t].new_zeros(len(target_ids), 1)
        for s, source_ids in enumerate(ids):
            if abs(t-s) > math.ceil(3*sigma):
                continue
            sorted_ids, order = source_ids.sort()
            where = torch.searchsorted(sorted_ids, target_ids)
            where = where.clamp_max(max(len(sorted_ids)-1, 0))
            if len(sorted_ids) == 0:
                continue
            mask = sorted_ids[where] == target_ids
            w = math.exp(-0.5*((t-s)/sigma)**2)
            accum[mask] += updates[s][order[where[mask]]]*w
            denom[mask] += w
        result.append(accum/denom.clamp_min(1e-12))
    return result
