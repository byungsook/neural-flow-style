# Validation and tested scope

Validation binds exact source hashes, simulation caches, pinned feature models,
numerical profiles, and execution devices. Bulk optimizer checkpoints, linear
EXR masters, and temporary runs remain outside Git under `outputs/`; curated
gallery provenance is recorded in [`docs/media/README.md`](media/README.md).

## Standard verification commands

```bash
uv sync --locked
uv run --locked --group dev ruff check src tests
uv run --locked nfs test --execute --output outputs/core-tests
uv run --locked nfs check --profile torch-port-geometry-precision-v1 \
  --device cuda --model work/assets/model --output outputs/transport-checks
uv build --out-dir work/dist
```

To run the full unit test suite directly:

```bash
source .venv/bin/activate
PYTHONPATH=src python -m unittest discover -s tests/unit
```

## Current verified baseline (v2)

- **Unit test suite** (`tests/unit`, covering TNST, LNST, ENST/Omniview VNST, and VNCA):
  **627 / 627 tests passed** on NVIDIA L40 CUDA host.
- **Static checks**: `ruff check src tests` passes cleanly.
- **Gallery & camera consistency**:
  - `tests/unit/test_smoke_camera_consistency.py` verifies that all published
    TNST, LNST, and ENST smoke comparison manifests share the canonical
    `smoke-front-volume-v1.json` front orthographic camera, 2:3 aspect ratio,
    lighting, medium, and `-0.3 EV` exposure.
  - `README.md` embeds exclusively tracked assets under `docs/media/` with
    zero broken links and zero references to gitignored `outputs/`.

## Verified scope by method

| Method | Tested & verified | Explicit scope boundaries |
| --- | --- | --- |
| **TNST** | 17 single-frame recipes + 120-frame `fire_seq` on native `200×300×200` grids; gradient, curl, and mixed potentials; donor-cell MacCormack; Torch + optional Mitsuba `mitsuba-full` / `mitsuba-finetune`; `640×960 / 2,048 spp` Mitsuba `volpath` gallery | Fixed 18 catalog recipes on native `200×300×200`; no historical TensorFlow bitwise equivalence claimed; see [ORIGINAL_VS_V2.md](ORIGINAL_VS_V2.md) |
| **LNST** | 12 smoke recipes + 120-frame smoke sequence (`759,136` stable-ID particles); 120-frame chocolate position + Mitsuba studio; 200-frame 2D dam-break color; Inception-v1 & VGG19; checkpoint recovery; 3D Wave foam and chocolate-to-lava adaptations | Modern SPH/FLIP solver and Torch adaptations; LNST CUDA resume differs by ~1% attribute relative L2 due to non-deterministic scatter |
| **ENST & Omniview VNST** | Exact voxel-coordinate trilinear transport, bounded density modulation, alternating EMA, perspective/orthographic absorption + float64 soft CDF, 8-camera `--omniview` ring (`nfs enst fit-views`, `nfs enst fig11-train`), 9-conv 3D CNN (`density` and `displacement` modes), exact halo-tiled inference (`tile=256, halo=50`), checkpoint-bound `--normalization`; verified Figure 4, Figures 6 & 8 Dark Matter, all 4 Figure 11 styles, and Omniview 4-view comparison in Mitsuba `volpath` | Local Mantaflow / imported VDB smoke caches and Mitsuba `volpath` substitute for unavailable Houdini/Mantra author assets; `optimization/enst_inference.py` stays hash-pinned for Fire12k provenance |
| **VNCA** | 27-point 4th-order isotropic 3D Laplacian & 3D Sobel perception, `VolumetricNCA` zero-init/vacuum preservation/per-step gradient checkpointing, differentiable orthographic RGB+gray volume renderer, dual RGB/gray STROTSS + differentiable Lucas-Kanade motion loss, lazy `nfs vnca` CLI, native `128×192×128` training/rollout (`162 ms/frame`) + `200×300×200` zero-shot Bunny transfer (`3.99 s`) rendered in `640×960 / 256 spp` Mitsuba `volpath` (`density.vol` + `albedo.vol`) | Independent unofficial reproduction using pinned `ENSTVGG19` (instead of VGG16) and differentiable Lucas-Kanade flow (instead of an external pretrained Two-Stream network); see [VNCA.md](VNCA.md) |
