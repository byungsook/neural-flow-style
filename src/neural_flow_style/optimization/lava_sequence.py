"""Per-frame chocolate appearance optimization with stable particle-ID transport."""

from __future__ import annotations

from copy import copy
import gc
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from neural_flow_style.features.export import digest


def carry_controls(previous, current, domain):
    """Keep surviving controls exactly; initialize births from nearby old particles.

    Each new particle receives an independent parameter. Spatial interpolation
    initializes that parameter; it does not tie particles into shared groups.
    The mask selects surviving IDs for the temporal color penalty.
    """
    for frame in (previous, current):
        ids, positions = frame["ids"], frame["positions"]
        if (
            ids.dtype != np.int64
            or ids.shape != (len(positions),)
            or not len(ids)
            or len(np.unique(ids)) != len(ids)
            or (ids < 0).any()
            or positions.dtype != np.float32
            or positions.shape != (len(ids), 3)
            or not np.isfinite(positions).all()
        ):
            raise ValueError("Finite 3D positions and unique nonnegative int64 particle IDs required")
    control = previous["palette_control"]
    if (
        control.dtype != np.float32
        or control.shape != (len(previous["ids"]), 1)
        or not np.isfinite(control).all()
        or (np.abs(control) > 10).any()
    ):
        raise ValueError("Finite bounded float32 palette controls required")
    scale = np.asarray(domain, dtype=np.float64)
    if scale.shape != (3,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Positive finite physical ZYX domain required")
    order = np.argsort(previous["ids"])
    old_ids = previous["ids"][order]
    matches = np.searchsorted(old_ids, current["ids"])
    in_bounds = matches < len(old_ids)
    shared = np.zeros(len(matches), dtype=bool)
    shared[in_bounds] = old_ids[matches[in_bounds]] == current["ids"][in_bounds]
    values = np.empty((len(matches), 1), dtype=np.float32)
    values[shared] = control[order[matches[shared]]]
    if (~shared).any():
        tree = cKDTree(previous["positions"].astype(np.float64) * scale)
        distance, indices = tree.query(current["positions"][~shared].astype(np.float64) * scale, k=min(4, len(old_ids)))
        distance = distance.reshape((int((~shared).sum()), -1))
        indices = indices.reshape(distance.shape)
        weight = 1 / np.maximum(distance, 1e-6)
        weight /= weight.sum(axis=1, keepdims=True)
        values[~shared, 0] = (control[indices, 0] * weight).sum(axis=1)
    return values, shared


def execute(args, output):
    from neural_flow_style.features.vgg import load_lnst_model
    from neural_flow_style.optimization.lava import execute as optimize_frame
    from neural_flow_style.particles.cache import read_cache
    from neural_flow_style.presentation.foam import save_movie

    bindings = {
        str(path): digest(path)
        for path in (
            Path(__file__),
            args.cache / "manifest.json",
            args.model / "model.json",
            args.model / "weights.npz",
            args.style_file,
        )
    }
    cached = read_cache(args.cache)
    metadata, arrays = cached
    stop = len(arrays) if args.frame_stop is None else args.frame_stop
    if not 0 <= args.frame_start < stop <= len(arrays):
        raise ValueError("A nonempty contiguous range within the source cache is required")
    indices = list(range(args.frame_start, stop))
    model = load_lnst_model(args.model, "vgg19").to(args.device)
    frames, previous, configuration = [], None, None
    with (output / "frame-journal.jsonl").open("x") as journal:
        for index in indices:
            frame_args = copy(args)
            frame_args.frame = index
            destination = output / f"frame-{index:03d}"
            destination.mkdir()
            carried = None if previous is None else carry_controls(previous, arrays[index], metadata["domain"])
            report = optimize_frame(
                frame_args,
                destination,
                cached=cached,
                model=model,
                carried=carried,
                temporal_weight=args.temporal_weight,
            )
            report["source_frame"] = metadata["frames"][index]["frame"]
            (destination / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            if not report["complete"] or not report["passed"]:
                raise ValueError(f"Frame {index} did not improve its neutral-palette style baseline")
            if configuration is None:
                configuration = report["configuration"]
            if report["configuration"] != configuration:
                raise ValueError("The camera, lighting and material configuration must remain fixed")
            with np.load(destination / "particles.npz", allow_pickle=False) as saved:
                current = {key: saved[key].copy() for key in ("ids", "positions", "palette_control")}
                shared = saved["carried_ids_mask"]
                initial = saved["initial_palette_control"]
                if carried is not None and (
                    not np.array_equal(initial, carried[0]) or not np.array_equal(shared, carried[1])
                ):
                    raise ValueError("Saved carried controls or particle-ID penalty mask differ")
            row = dict(
                source_index=index,
                source_frame=report["source_frame"],
                particles=report["particles"],
                carried_particles=int(shared.sum()),
                new_particles=int((~shared).sum()),
                initial_loss=report["initial_loss"],
                warm_start_loss=report["warm_start_loss"],
                final_loss=report["final_loss"],
                report_sha256=digest(destination / "report.json"),
                particle_sha256=report["particle_file_sha256"],
                fields_sha256=report["native_fields_sha256"],
                panels=report["panels"],
                torch_derivative=report["torch_derivative"],
                mitsuba_derivative=report["mitsuba_derivative"],
            )
            journal.write(json.dumps(row, allow_nan=False) + "\n")
            journal.flush()
            frames.append(row)
            pending = output / ".progress.pending.json"
            pending.write_text(
                json.dumps(dict(completed=len(frames), expected=len(indices), frames=frames), indent=2) + "\n"
            )
            pending.replace(output / "progress.json")
            print(
                json.dumps(
                    dict(
                        frame=index,
                        completed=len(frames),
                        expected=len(indices),
                        carried_particles=row["carried_particles"],
                        final_loss=row["final_loss"],
                    )
                ),
                flush=True,
            )
            previous = current
            gc.collect()
    # Hash/read back every actual source and result film before encoding. No
    # interpolated frames or repeated one-frame textures enter these movies.
    pictures = {"source": [], "lava": [], "comparison": []}
    display_side = min(320, args.final_side)
    for row in frames:
        destination = output / f"frame-{row['source_index']:03d}"
        if digest(destination / "report.json") != row["report_sha256"]:
            raise ValueError("Per-frame numerical evidence changed")
        pair = Image.new("RGB", (2 * display_side, display_side))
        for offset, panel in enumerate(row["panels"]):
            label = panel["label"]
            path = destination / f"{label}.png"
            if digest(path) != panel["png_sha256"] or digest(destination / f"{label}.exr") != panel["exr_sha256"]:
                raise ValueError("Per-frame final films changed")
            with Image.open(path) as image:
                picture = image.convert("RGB").resize((display_side, display_side), Image.Resampling.LANCZOS)
            pictures[label].append(picture)
            pair.paste(picture, (offset * display_side, 0))
        pictures["comparison"].append(pair)
    movies = []
    for label, images in pictures.items():
        path = output / f"{label}.gif"
        save_movie(path, images)
        movies.append(
            dict(
                label=label,
                file=path.name,
                sha256=digest(path),
                frames=len(images),
                duration_ms=120,
                loop=0,
                size=list(images[0].size),
            )
        )
    if any(digest(Path(path)) != sha for path, sha in bindings.items()):
        raise ValueError("Source, model or style changed during the sequence")
    # Revalidate every source particle file and generation receipt at the end.
    final_metadata, _ = read_cache(args.cache)
    if final_metadata != metadata:
        raise ValueError("Source cache identity changed during the sequence")
    return dict(
        complete=True,
        passed=True,
        full_source_sequence=indices == list(range(len(arrays))),
        source_frames=len(arrays),
        selected_indices=indices,
        source_frame_numbers=[row["source_frame"] for row in frames],
        cache=str(args.cache.resolve()),
        cache_manifest_sha256=digest(args.cache / "manifest.json"),
        input_sha256=bindings,
        configuration=configuration,
        frames=frames,
        movies=movies,
        renderer=args.renderer,
        refine_steps=args.refine_steps,
        steps_per_frame=args.steps,
        temporal_weight=args.temporal_weight,
        final_side=args.final_side,
        final_spp=args.final_spp,
        source_positions_unchanged=True,
        initialization="Exact stable-ID carry; independent births initialized by four nearest previous physical positions",
        temporal_penalty="RGB change on surviving particle IDs; no shared groups or geometry control",
        scope="Every selected native source frame is independently optimized and rendered in the same final camera. "
        "Torch uses the calibrated color proxy; selectable Mitsuba stages differentiate PRB material transport. "
        "Final films use the ordinary Mitsuba path integrator on the fixed density level set. "
        "Appearance adaptation, not thermal lava dynamics or a paper reproduction.",
    )
