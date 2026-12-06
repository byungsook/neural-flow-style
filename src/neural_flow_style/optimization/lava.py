"""Fixed-motion particle palette controls in the calibrated final camera."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as functional

from neural_flow_style.features.export import digest
from neural_flow_style.features.lnst import LNSTObjective
from neural_flow_style.features.vgg import load_lnst_model
from neural_flow_style.particles.reconstruction import weighted_particle_to_grid
from neural_flow_style.particles.foam import srgb_image
from neural_flow_style.paths import PACKAGE_ROOT, RESOURCE_ROOT


def network_image(radiance, exposure_ev=0.0):
    return srgb_image(radiance * 2**exposure_ev)


def palette(paint):
    """One appearance coordinate per particle, not a physical temperature."""
    q = paint.sigmoid()
    return torch.cat((0.008 + 0.94 * q, 0.009 + 0.38 * q**3, 0.011 + 0.018 * q**6), -1)


def color_field(positions, paint, metadata):
    options = dict(
        domain=tuple(metadata["domain"]),
        resolution=tuple(metadata["resolution"]),
        radius=metadata["radius"],
        neighbors=metadata["neighbors"],
        support=4.0,
        clip=False,
    )
    return weighted_particle_to_grid(positions[None], palette(paint)[None], **options)


def sampled_rgb(colors, xyz, domain):
    normalized = xyz / xyz.new_tensor(domain[::-1])
    coordinates = normalized.clone()
    coordinates[:, 1] = 1 - coordinates[:, 1]
    samples = functional.grid_sample(
        colors, (coordinates * 2 - 1)[None, None, None], mode="bilinear", padding_mode="border", align_corners=False
    )[0, :, 0, 0].T
    # gridvolume defaults to clamp wrapping, including points on the vacuum
    # collar outside the physical domain. Match that boundary behavior.
    return samples


def execute(args, output, *, cached=None, model=None, carried=None, temporal_weight=0.0):
    import math
    from neural_flow_style.particles.cache import read_cache
    from neural_flow_style.particles.surface import liquid_fields
    from neural_flow_style.presentation.foam import framing
    from neural_flow_style.rendering.implicit_liquid import ImplicitLiquidRenderer

    # TF32 rounding after nondeterministic scatter accumulation produced
    # visible jumps in the compact density stencil's low bits. Keep the
    # native reconstruction and feature arithmetic in float32 throughout.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    before = {
        str(path): digest(path)
        for path in (
            Path(__file__),
            PACKAGE_ROOT / "rendering/implicit_liquid.py",
            PACKAGE_ROOT / "particles/reconstruction.py",
            PACKAGE_ROOT / "particles/surface.py",
            PACKAGE_ROOT / "particles/cache.py",
            PACKAGE_ROOT / "particles/foam.py",
            PACKAGE_ROOT / "presentation/foam.py",
            PACKAGE_ROOT / "transport/primitives.py",
            PACKAGE_ROOT / "rendering/mitsuba.py",
            PACKAGE_ROOT / "workflows/lava.py",
            PACKAGE_ROOT / "optimization/lava_sequence.py",
            PACKAGE_ROOT / "features/lnst.py",
            PACKAGE_ROOT / "features/vgg.py",
            PACKAGE_ROOT / "features/vgg_constants.py",
            RESOURCE_ROOT / "configs/lnst-chocolate-lava-v1.json",
            RESOURCE_ROOT / "styles/lava-v1.json",
            args.cache / "manifest.json",
            args.model / "model.json",
            args.model / "weights.npz",
            args.style_file,
        )
    }
    metadata, arrays = read_cache(args.cache) if cached is None else cached
    if (
        not metadata.get("simulation_provenance_verified")
        or metadata.get("simulation", {}).get("scene") != "chocolate"
        or len(metadata["domain"]) != 3
    ):
        raise ValueError("Verified native chocolate source required")
    if args.frame >= len(arrays):
        raise ValueError("Requested frame is absent from the verified source cache")
    source = arrays[args.frame]
    positions = torch.from_numpy(source["positions"]).to(args.device)
    tensors = {key: torch.from_numpy(value).to(args.device) for key, value in source.items()}
    with torch.no_grad():
        density, original = liquid_fields(tensors, tensors["color"], "color", metadata)
    config = json.loads((RESOURCE_ROOT / "configs/lnst-chocolate-lava-v1.json").read_text())
    config["domain_zyx"] = metadata["domain"]
    scene_path = Path(metadata["raw_manifest"]["path"]).with_name("scene.json")
    if digest(scene_path) != metadata["simulation"]["scene_sha256"]:
        raise ValueError("Chocolate simulation context changed")
    (body,) = [body for body in json.loads(scene_path.read_text())["RigidBodies"] if not body["isWall"]]
    geometry = Path(body["geometryFile"]).resolve()
    if digest(geometry) != metadata["simulation"]["geometry"][str(geometry)] or body["isDynamic"]:
        raise ValueError("Fixed obstacle changed")
    before.update({str(p): digest(p) for p in (scene_path, geometry)})
    config["context_objects"] = [
        dict(
            geometry_file=str(geometry),
            geometry_sha256=digest(geometry),
            translation=body["translation"],
            rotation_axis=body["rotationAxis"],
            rotation_angle=body["rotationAngle"],
            scale=body["scale"],
            reflectance_rgb=config["obstacle_rgb"],
        )
    ]
    renderer = ImplicitLiquidRenderer(
        density, original, config, (args.film_side,) * 2, args.device, config["isovalue"], differentiable=True
    )
    guard = framing(renderer, metadata["domain"])
    pixels, xyz = renderer.first_hits()
    if not len(pixels):
        raise ValueError("The fixed chocolate must be visible")
    xyz = torch.from_numpy(xyz).to(args.device)
    pixel_tensor = torch.from_numpy(pixels).to(args.device)
    films = []
    for value in (0.0, 1.0):
        with torch.no_grad():
            radiance = renderer.render(
                torch.full_like(original, value), spp=args.calibration_spp, seed=2027, reverse_seed=2028
            ).detach()
        films.append(radiance)
    black, white = films
    np.savez_compressed(
        output / "calibration.npz",
        black=black.cpu().numpy(),
        white=white.cpu().numpy(),
        pixels=pixels,
        xyz=xyz.cpu().numpy(),
    )
    h, w = args.film_side, args.film_side
    yy, xx = pixels // w, pixels % w
    bounds = (
        max(0, int(xx.min()) - 4),
        max(0, int(yy.min()) - 4),
        min(w, int(xx.max()) + 5),
        min(h, int(yy.max()) + 5),
    )
    mask = positions.new_zeros((1, 1, h, w))
    mask.flatten()[pixel_tensor] = 1
    left, top, right, bottom = bounds
    mask = mask[..., top:bottom, left:right]

    def crop(image):
        return image[..., top:bottom, left:right]

    with Image.open(args.style_file) as image:
        rgb = np.array(image.convert("RGB")).copy().astype(np.float32) / 255
    style = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(args.device)
    style = functional.interpolate(style, size=mask.shape[-2:], mode="bilinear", align_corners=False)
    model = load_lnst_model(args.model, "vgg19").to(args.device) if model is None else model
    objective = LNSTObjective(
        model,
        style_rgb=style,
        style_endpoints=("conv1_1", "conv2_1", "conv3_1", "conv4_1"),
        layer_weights=(0.05, 0.15, 0.3, 0.5),
        mask_style=True,
        semantic_weight=0.0,
        style_weight=1.0,
    ).to(args.device)
    generator = torch.Generator(device=args.device).manual_seed(2027)
    neutral = (
        positions.new_full((len(positions), 1), -3.0)
        + torch.randn((len(positions), 1), generator=generator, device=args.device) * 0.1
    )
    initial, temporal_mask = neutral, None
    if carried is not None:
        initial = torch.from_numpy(carried[0]).to(args.device)
        temporal_mask = torch.from_numpy(carried[1]).to(args.device)
        if initial.shape != neutral.shape or initial.dtype != neutral.dtype or not torch.isfinite(initial).all():
            raise ValueError("Finite matching float32 carried palette controls required")
        if temporal_mask.shape != (len(positions),) or temporal_mask.dtype != torch.bool:
            raise ValueError("Matching carried-ID temporal mask required")
    if not math.isfinite(temporal_weight) or temporal_weight < 0:
        raise ValueError("Finite nonnegative temporal weight required")
    paint = torch.nn.Parameter(initial.clone())

    def evaluate(values, backend, seed=2027, spp=None):
        colors = color_field(positions, values, metadata)
        if backend == "mitsuba":
            radiance = renderer.render(colors, spp=spp or args.spp, seed=seed, reverse_seed=seed + 1)
        else:
            color = sampled_rgb(colors, xyz, metadata["domain"])
            flat = colors.new_zeros((h * w, 3)).index_copy(0, pixel_tensor, color).reshape(h, w, 3)
            radiance = black + (white - black) * flat
        image = crop(network_image(radiance, config["exposure_ev"]))
        raw = objective(image, mask)
        variation = (image[..., 1:, :] - image[..., :-1, :]).abs().mean() + (
            image[..., :, 1:] - image[..., :, :-1]
        ).abs().mean()
        return raw, variation

    # Native frozen-camera Torch derivative through normalized particle RGB.
    check = torch.full_like(paint, -1.0, requires_grad=True)
    colors = color_field(positions, check, metadata)
    scalar = sampled_rgb(colors, xyz, metadata["domain"]).mean()
    (gradient,) = torch.autograd.grad(scalar, check)
    epsilon = 0.02
    with torch.no_grad():
        plus = sampled_rgb(color_field(positions, check + epsilon, metadata), xyz, metadata["domain"]).mean()
        minus = sampled_rgb(color_field(positions, check - epsilon, metadata), xyz, metadata["domain"]).mean()
    ad = float(gradient.sum())
    fd = float((plus - minus) / (2 * epsilon))
    relative = abs(ad - fd) / max(abs(ad), abs(fd), 1e-9)
    if not math.isfinite(relative) or relative > 0.005:
        raise ValueError("Native particle/camera/color Torch finite difference failed")
    target_derivative = None
    if args.renderer == "mitsuba" or args.refine_steps:
        # The frozen shape needs a material derivative, not a visibility
        # derivative. Check the actual PRB path through the native particle
        # interpolation before enabling either target-renderer stage.
        check = torch.full_like(paint, -1.0, requires_grad=True)
        check_spp = max(512, args.spp)
        scalar = renderer.render(color_field(positions, check, metadata), spp=check_spp).mean()
        (gradient,) = torch.autograd.grad(scalar, check)
        with torch.no_grad():
            plus = renderer.render(color_field(positions, check + epsilon, metadata), spp=check_spp).mean()
            minus = renderer.render(color_field(positions, check - epsilon, metadata), spp=check_spp).mean()
        target_ad, target_fd = float(gradient.sum()), float((plus - minus) / (2 * epsilon))
        target_relative = abs(target_ad - target_fd) / max(abs(target_ad), abs(target_fd), 1e-9)
        target_derivative = dict(
            ad=target_ad,
            fd=target_fd,
            epsilon=epsilon,
            relative=target_relative,
            tolerance=0.05,
            spp=check_spp,
            integrator="prb",
            passed=True,
            scope="Native frozen-shape uniform palette direction and mean radiance; not geometry or arbitrary-direction qualification",
        )
        if not math.isfinite(target_relative) or target_relative > 0.05 or target_ad <= 0 or target_fd <= 0:
            target_derivative["passed"] = False
            (output / "mitsuba-derivative-failure.json").write_text(json.dumps(target_derivative, indent=2) + "\n")
            raise ValueError("Native PRB particle/color finite difference failed")
    stages = [(args.renderer, args.steps)] + ([("mitsuba", args.refine_steps)] if args.refine_steps else [])
    evaluation_renderer = stages[-1][0]
    with torch.no_grad():
        initial_train_raw = float(evaluate(paint, args.renderer)[0])
        warm_raw = float(evaluate(paint, evaluation_renderer)[0])
        initial_raw = float(evaluate(neutral, evaluation_renderer)[0]) if carried is not None else warm_raw
    normalization = max(initial_train_raw, 1.0)
    history = []
    for backend, steps in stages:
        optimizer = torch.optim.Adam([paint], lr=args.lr if backend == "torch" else min(args.lr, 0.05))
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            raw, tv = evaluate(paint, backend, seed=2027 + step * 31)
            loss = raw / normalization + 0.05 * tv
            if temporal_mask is not None and temporal_mask.any() and temporal_weight:
                loss = (
                    loss
                    + temporal_weight
                    * (palette(paint[temporal_mask]) - palette(initial[temporal_mask])).square().mean()
                )
            loss.backward()
            if (
                not torch.isfinite(loss)
                or paint.grad is None
                or not torch.isfinite(paint.grad).all()
                or paint.grad.norm() == 0
            ):
                raise ValueError("Invalid palette control loss or gradient")
            optimizer.step()
            with torch.no_grad():
                paint.clamp_(-10, 10)
            history.append(dict(renderer=backend, step=step, raw_loss=float(raw.detach()), loss=float(loss.detach())))
            if step % 20 == 0:
                print(json.dumps(history[-1]), flush=True)
    with torch.no_grad():
        final_raw = float(evaluate(paint, stages[-1][0])[0])
        colors = color_field(positions, paint, metadata)
        attributes = palette(paint).cpu().numpy()
    np.savez_compressed(
        output / "particles.npz",
        ids=source["ids"],
        positions=source["positions"],
        color=attributes,
        palette_control=paint.detach().cpu().numpy(),
        initial_palette_control=initial.cpu().numpy(),
        carried_ids_mask=temporal_mask.cpu().numpy()
        if temporal_mask is not None
        else np.zeros(len(positions), dtype=bool),
    )
    with np.load(output / "particles.npz", allow_pickle=False) as saved:
        if not (
            np.array_equal(saved["ids"], source["ids"])
            and np.array_equal(saved["positions"], source["positions"])
            and np.array_equal(saved["color"], attributes)
            and np.array_equal(saved["palette_control"], paint.detach().cpu().numpy())
        ):
            raise ValueError("Saved particle controls or source identity differ")
    # Bind the actual native render inputs. A fresh CUDA scatter can differ in
    # low float32 bits; it cannot replace the exact grids used by this run.
    fields = dict(density=density.cpu().numpy(), source_rgb=original.cpu().numpy(), lava_rgb=colors.cpu().numpy())
    np.savez_compressed(output / "fields.npz", **fields)
    with np.load(output / "fields.npz", allow_pickle=False) as saved:
        if any(not np.array_equal(saved[key], value) for key, value in fields.items()):
            raise ValueError("Saved native render fields differ")
    panels = []
    for label, field in (("source", original), ("lava", colors)):
        final = ImplicitLiquidRenderer(density, field, config, (args.final_side,) * 2, args.device, config["isovalue"])
        radiance = final.mean(args.final_spp, 2027 + args.frame)
        import mitsuba as mi

        exr, png = output / f"{label}.exr", output / f"{label}.png"
        mi.Bitmap(radiance).write(str(exr))
        if not np.array_equal(radiance, np.asarray(mi.Bitmap(str(exr)))):
            raise ValueError("Final linear master differs")
        image = Image.fromarray(
            np.rint(
                network_image(torch.from_numpy(radiance), config["exposure_ev"])[0].permute(1, 2, 0).numpy() * 255
            ).astype(np.uint8)
        )
        image.save(png)
        with Image.open(png) as saved:
            if not np.array_equal(np.asarray(saved), np.asarray(image)):
                raise ValueError("Final PNG differs from the selected display conversion")
        panels.append(dict(label=label, renderer=final.identity, exr_sha256=digest(exr), png_sha256=digest(png)))
    if any(digest(Path(p)) != sha for p, sha in before.items()):
        raise ValueError("Sources or inputs changed during optimization")
    return dict(
        complete=True,
        passed=final_raw < initial_raw,
        source_index=args.frame,
        particles=len(positions),
        input_sha256=before,
        metadata=metadata,
        precision=dict(dtype="float32", cudnn_allow_tf32=False, matmul_allow_tf32=False, cudnn_benchmark=False),
        configuration=config,
        framing=guard,
        feature_crop_xyxy=list(bounds),
        renderer=args.renderer,
        refine_steps=args.refine_steps,
        steps=args.steps,
        initial_loss=initial_raw,
        warm_start_loss=warm_raw,
        evaluation_renderer=evaluation_renderer,
        temporal_weight=temporal_weight,
        final_loss=final_raw,
        history=history,
        style_sha256=digest(args.style_file),
        controls="One warm palette coordinate per particle; no groups; no physical temperature",
        source_positions_unchanged=True,
        particle_file_sha256=digest(output / "particles.npz"),
        native_fields_sha256=digest(output / "fields.npz"),
        density_sha256=hashlib.sha256(density.cpu().numpy().tobytes()).hexdigest(),
        torch_derivative=dict(ad=ad, fd=fd, epsilon=epsilon, relative=relative, passed=True),
        mitsuba_derivative=target_derivative,
        calibration_sha256=digest(output / "calibration.npz"),
        panels=panels,
        final_side=args.final_side,
        final_spp=args.final_spp,
        scope="Single native source frame, fixed geometry and known final camera. Torch uses calibrated black/white path films and exact normalized particle RGB sampling, not a target-renderer derivative. Selectable Mitsuba stages use actual PRB color transport; no geometry derivative, liquid meshing, thermal emission, full-sequence or production claim.",
    )
