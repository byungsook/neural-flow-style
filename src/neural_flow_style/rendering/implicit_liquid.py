"""Mitsuba intersection and reflected color on a fixed liquid density level set."""

from __future__ import annotations

import hashlib
import math

import numpy as np


def level_set(density_zyx, domain_xyz, isovalue):
    """Cell-centered density becomes nodes with an exterior vacuum collar.

    Mitsuba solves the trilinear polynomial within each intersected cell. This
    field is an implicit density level set, not an exact signed distance field.
    No distance transform, triangle extraction or display filtering is applied.
    """
    density = np.asarray(density_zyx)
    domain = np.asarray(domain_xyz, dtype=np.float64)
    if (
        density.ndim != 3
        or min(density.shape) < 2
        or density.dtype != np.float32
        or not np.isfinite(density).all()
        or density.min() < 0
        or domain.shape != (3,)
        or not np.isfinite(domain).all()
        or np.any(domain <= 0)
        or not math.isfinite(isovalue)
        or not 0 < isovalue < density.max()
    ):
        raise ValueError("Finite nonnegative float32 density, positive domain and interior threshold required")
    cell = domain / np.asarray(density.shape[::-1])
    field = np.ascontiguousarray(isovalue - np.pad(density, 1))
    return field, -cell / 2, domain + cell


class ImplicitLiquidRenderer:
    """Spatial RGB on a fixed implicit surface, with optional PRB color gradients.

    The SDF plugin cannot be an area emitter in Mitsuba 3.9. This renderer
    transfers reflected color, with no emission or thermal simulation.
    """

    def __init__(
        self, density, colors, configuration, film=(512, 512), device="cuda", isovalue=0.075, differentiable=False
    ):
        import drjit as dr
        import mitsuba as mi
        from neural_flow_style.rendering.mitsuba import check_versions

        versions = check_versions()
        mi.set_variant("cuda_ad_rgb" if device == "cuda" else "llvm_ad_rgb")
        dr.set_thread_count(8)
        self.config, self.film = configuration, film
        original = np.ascontiguousarray(density[0, 0].detach().flip(1).cpu().numpy())
        rgb = np.ascontiguousarray(colors[0].detach().permute(1, 2, 3, 0).flip(1).cpu().numpy())
        if (
            density.requires_grad
            or colors.requires_grad
            or rgb.shape != (*original.shape, 3)
            or rgb.dtype != np.float32
            or not np.isfinite(rgb).all()
            or np.any(rgb < 0)
            or np.any(rgb > 1)
        ):
            raise ValueError("Detached matching finite density and RGB grids in 0..1 required")
        domain = np.asarray(configuration["domain_zyx"][::-1], dtype=np.float64)
        field, lower, scale = level_set(original, domain, isovalue)
        transform = mi.ScalarTransform4f
        extent = float(max(domain))
        center = domain * np.asarray(configuration["camera"]["target_fraction"])
        camera = configuration["camera"]
        sensor = {
            "type": "perspective",
            "fov": camera["fov"],
            "fov_axis": "x",
            "to_world": transform().look_at(
                origin=(center + np.asarray(camera["offset"]) * extent).tolist(),
                target=center.tolist(),
                up=[0.0, 1.0, 0.0],
            ),
            "film": {"type": "hdrfilm", "width": film[0], "height": film[1], "rfilter": {"type": "box"}},
            "sampler": {"type": "independent"},
        }
        shape = {
            "type": "sdfgrid",
            "grid": mi.TensorXf(field[..., None]),
            "normals": "smooth",
            "to_world": transform().translate(lower.tolist()).scale(scale.tolist()),
            "bsdf": {
                "type": "principled",
                "base_color": {
                    "type": "volume",
                    "volume": {
                        "type": "gridvolume",
                        "data": mi.TensorXf(rgb),
                        "filter_type": "trilinear",
                        "accel": False,
                        "to_world": transform().scale(domain.tolist()),
                    },
                },
                "roughness": configuration["glossy"]["roughness"],
                "metallic": 0.0,
                "spec_trans": 0.0,
            },
        }
        integrator = {"type": "path", "max_depth": configuration["max_depth"]}
        description = {
            "type": "scene",
            "sensor": sensor,
            "integrator": integrator,
            "liquid": shape,
            "environment": {"type": "constant", "radiance": configuration["environment"]},
            "floor": {
                "type": "rectangle",
                "to_world": transform()
                .translate([center[0], 0.0, center[2]])
                .rotate([1.0, 0.0, 0.0], -90.0)
                .scale([extent * 2] * 3),
                "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": configuration["floor_rgb"]}},
            },
        }
        for index, light in enumerate(configuration["lights"]):
            description[f"light{index}"] = {
                "type": "rectangle",
                "to_world": transform()
                .look_at(
                    origin=(center + np.asarray(light["offset"]) * extent).tolist(),
                    target=center.tolist(),
                    up=[0.0, 1.0, 0.0],
                )
                .scale([extent * v for v in light["size"]] + [1.0]),
                "emitter": {"type": "area", "radiance": light["radiance"]},
            }
        for index, body in enumerate(configuration.get("context_objects", ())):
            description[f"context{index}"] = {
                "type": "obj",
                "filename": body["geometry_file"],
                "to_world": transform()
                .translate(body["translation"])
                .rotate(body["rotation_axis"], math.degrees(body["rotation_angle"]))
                .scale(body["scale"]),
                "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": body["reflectance_rgb"]}},
            }
        self.scene = mi.load_dict(description, optimize=False)
        parameters = mi.traverse(self.scene)
        (self.color_key,) = [key for key in parameters.keys() if key.endswith("base_color.volume.data")]
        (grid_key,) = [key for key in parameters.keys() if key.endswith("liquid.grid")]
        if not np.array_equal(np.asarray(parameters[grid_key])[..., 0], field):
            raise ValueError("Loaded implicit liquid differs from the fixed density field")
        if not np.array_equal(np.asarray(parameters[self.color_key]), rgb):
            raise ValueError("Loaded material differs from reconstructed particle RGB")
        self.parameters = parameters
        # Reading validation tensors queues update candidates. Consume those
        # before keeping only the material parameter, or stale geometry keys
        # remain in Mitsuba's update-candidate cache.
        self.parameters.update()
        self.parameters.keep([self.color_key])
        if differentiable:
            adjoint = mi.load_dict({"type": "prb", "max_depth": configuration["max_depth"]})

            @dr.wrap(source="torch", target="drjit")
            def wrapped(grid, spp, seed, reverse_seed):
                self.parameters[self.color_key] = grid
                self.parameters.update()
                return mi.render(
                    self.scene, self.parameters, spp=spp, seed=seed, seed_grad=reverse_seed, integrator=adjoint
                )

            self.wrapped = wrapped
        self.identity = dict(
            versions=versions,
            variant=mi.variant(),
            integrator=integrator,
            film=list(film),
            configuration=configuration,
            isovalue=isovalue,
            density_sha256=hashlib.sha256(original.tobytes()).hexdigest(),
            color_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
            grid_shape=list(field.shape),
            node_bounds_xyz=[lower.tolist(), (lower + scale).tolist()],
            liquid_meshing_executed=False,
            display_filter_executed=False,
            emission=False,
            gradients_qualified=False,
            scope="Fixed cell-centered density with one exterior vacuum node; built-in sdfgrid trilinear level-set intersections and spatial reflected RGB. Context meshes are retained; no liquid triangles, extra smoothing, distance transform or emission.",
        )

    def render(self, colors, spp=64, seed=2027, reverse_seed=2028):
        if not hasattr(self, "wrapped"):
            raise ValueError("Select differentiable material rendering explicitly")
        return self.wrapped(colors[0].permute(1, 2, 3, 0).flip(1).contiguous(), spp, seed, reverse_seed)

    def first_hits(self):
        import mitsuba as mi

        width, height = self.film
        y, x = np.mgrid[:height, :width]
        ray, _ = self.scene.sensors()[0].sample_ray(
            0.0,
            0.5,
            mi.Point2f(
                mi.Float(((x.ravel() + 0.5) / width).astype(np.float32)),
                mi.Float(((y.ravel() + 0.5) / height).astype(np.float32)),
            ),
            mi.Point2f(0.5),
        )
        hit = self.scene.ray_intersect(ray)
        (liquid,) = [shape for shape in self.scene.shapes() if shape.id() == "liquid"]
        active = np.asarray(hit.is_valid() & (hit.shape == liquid))
        return np.flatnonzero(active), np.asarray(hit.p).T[active]

    def mean(self, spp=2048, seed=2027, batch_spp=128):
        import mitsuba as mi

        if spp < 1 or batch_spp < 1:
            raise ValueError("Positive sample counts required")
        total = None
        for start in range(0, spp, batch_spp):
            samples = min(batch_spp, spp - start)
            value = np.asarray(mi.render(self.scene, spp=samples, seed=(seed + 31 * start) % 2**32))
            if not np.isfinite(value).all() or np.any(value < 0):
                raise ValueError("Invalid implicit-liquid path radiance")
            total = value.astype(np.float64) * samples if total is None else total + value * samples
        return (total / spp).astype(np.float32)
