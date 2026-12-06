# Roadmap and current status

`neural-flow-style` v2 unifies PyTorch + Mitsuba 3 implementations of **TNST**
(SIGGRAPH Asia 2019), **LNST** (SIGGRAPH 2020), **ENST** (SIGGRAPH Asia
2022), **Omniview VNST** (SIGGRAPH 2024 Talks), and **VNCA** (BMVC 2025 /
arXiv:2502.09631).

## Completed milestones

- **TNST**: Native `200×300×200` grid transport (gradient, curl, and mixed
  potentials; donor-cell MacCormack; temporal windowing; Poisson-disc multi-view
  sampling), all 17 still recipes + 120-frame `fire_seq`, optional Mitsuba
  differentiable optimization, and production Mitsuba `volpath` gallery.
- **LNST**: 2D/3D SPH particle reconstruction, stable-ID tracking with
  births/deaths and Gaussian temporal updates, Inception-v1 & VGG19 backbones,
  all 12 smoke recipes + 120-frame smoke sequence, 120-frame chocolate position
  + Mitsuba studio, 200-frame 2D dam-break color, plus 3D Great Wave foam and
  chocolate-to-lava appearance adaptations.
- **ENST + Omniview VNST**: Direct bounded displacement/density optimization
  with alternating EMA, perspective/orthographic absorption +
  background-excluding soft CDF, 9-conv 3D encoder-decoder (`ENSTNetwork`),
  exact halo-tiled inference, unified `nfs enst fig11-train` and `nfs enst infer`
  CLIs with checkpoint-bound `--normalization`, optional 360° `--omniview`
  camera-ring training preset, and production Mitsuba `volpath` reproductions of:
  - **Figure 4** (90-frame Grid vs. LNST particle density comparison)
  - **Figures 6 & 8** (Dark Matter `512px` Houdini → `Jet106` transfer)
  - **Figure 11** (Blue Wide-Dens `18.6 ms`, Fire625 `90.2 ms` / `472.4×`,
    Starry Disp `23.4 ms`, Foam210 / 1050)
  - **Omniview VNST** (4-view `0°..180°` full-orbit comparison)
- **VNCA**: Independent PyTorch reproduction with 27-point 4th-order isotropic
  3D Laplacian + 3D Sobel perception, gradient-checkpointed `VolumetricNCA`
  (`101,184` params), dual RGB + grayscale STROTSS + Lucas-Kanade velocity
  loss, native `128×192×128` training & rollout (`162 ms/frame`), zero-shot
  `200×300×200` Bunny transfer, Mitsuba 3 heterogeneous `VOL\x03` rendering,
  and lazy `nfs vnca train|infer|render` CLI.
- **Repository hygiene & gallery**: Unified zero-broken-link `README.md` first
  gallery page, symmetric `docs/media/{tnst,lnst,enst,vnca}-gallery/` layout,
  one unified guide per paper under `docs/`, clean `ruff check src tests`, and
  **627 / 627** passing unit tests.

## Open future work (optional parity & extensions)

See [ORIGINAL_VS_V2.md](ORIGINAL_VS_V2.md) for the complete compatibility
table. Remaining optional items if needed later:

1. **TNST custom CLI parameters & objectives**: Support arbitrary user grid
   resolutions beyond `200×300×200`, custom CLI recipe knobs, image-content /
   channel-zero / top-k targets, and direct density/velocity field modes.
2. **LNST 3D multi-view sampling & independent histogram layers**: Add
   configurable multi-view camera sampling for 3D particle smoke/liquids,
   decouple histogram layers from style layers, and add optional `d_low` filter.
3. **ENST large-volume tiled showcase**: Render a large (`512³+`) tiled-inference
   (`--tile 256 --halo 50`) showcase sequence using the already-verified tiled
   inference path.
