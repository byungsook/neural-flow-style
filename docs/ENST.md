# ENST: Efficient Neural Style Transfer for Volumetric Simulations

Independent, unofficial PyTorch and Mitsuba 3 reproduction of Aurand et al.,
*Efficient Neural Style Transfer for Volumetric Simulations* (ACM TOG /
SIGGRAPH Asia 2022, Disney Research Studios), implemented directly from the
paper (the authors have not released official code or Houdini rigs). Covers
both direct per-frame volumetric optimization and single-style feed-forward 3D
CNN stylization.

See [reproducing from a clean checkout](#reproducing-from-a-clean-checkout)
below for end-to-end training, inference, and Mitsuba rendering commands, and
[PERFORMANCE.md](PERFORMANCE.md) for NVIDIA L40 timing benchmarks.

## Method overview

### Controls and operators (`optimization/enst.py`)

- **Linear displacement transport** (`linear_transport`, Eq. 2): trilinear
  pullback evaluated directly in voxel coordinates so zero displacement and
  integer translations preserve voxel values and vacuum support exactly.
- **Displacement bound** (`limit_displacement`): Euclidean norm cap in voxel
  cells (`maximum_cells`), preserving displacement direction inside each voxel.
- **Bounded multiplicative density scaling** (`modulate_density`, Eq. 5):
  `density * scaling.clamp(minimum, maximum)`, keeping empty source voxels zero.
- **Alternating temporal EMA** (`sweep_indices`, `ema_step`, Algorithm 1 &
  Eq. 4): alternates forward and reverse frame sweeps with advection-aligned
  neighbor blending for direct sequence optimization.

### Differentiable rendering and style loss (`rendering/enst.py`, `features/enst.py`)

- **Frustum absorption renderer** (`ENSTRenderer`): perspective or orthographic
  camera ray-marching with exact cell-center alignment and border clamping.
- **Background-excluding contrast equalization** (`contrast_cdf`, Eq. 7):
  differentiable 256-bin soft-histogram CDF applied to nonzero foreground pixels
  in float64 arithmetic before passing grayscale renders to VGG19.
- **VGG19 Gram objective** (`ENSTVGG19`, `ENSTStyleLoss`): pinned official
  TorchVision `IMAGENET1K_V1` weights (`conv1_1` through `conv5_1`, MSE over
  spatial-mean channel Gram matrices). Resizing the reference artwork before
  Gram extraction directly controls the stylized 3D feature scale.

### 3D encoder-decoder network (`optimization/enst_network.py`)

- Follows Figure 9 of the paper: density-only `[0, 1]` input, 9 3D convolutions
  (2 strided encoder layers, 4 middle layers, 2 decoder layers with trilinear
  upsampling, and 1 zero-initialized neutral output head), `LeakyReLU(0.01)`
  activations, and widths `(32, 64)`.
- Supports two control modes:
  - `mode='density'` (`density_head='atan'` or `'clamp'`): smooth bounded scalar
    multiplier over `[minimum, maximum]` (e.g. `[0.5, 2.0]` for Foam, `[0.1, 3.0]`
    for wide-contrast Blue Strokes).
  - `mode='displacement'` (`displacement_head='smooth'` or `'hard'`): smooth
    radial bound `maximum_cells * logits / hypot(1, ||logits||_2)` avoiding
    zero radial gradients outside the ball.
- **Tiled inference** (`optimization/enst_inference.py`, `optimization/enst_export.py`):
  exact control stitching for large volumes (`tile=256`, `halo=50`, exceeding
  the 30-cell receptive-field radius) before global native transport/modulation.

## Verified paper reproductions

All flagship gallery visuals in [`docs/media/enst-gallery/`](media/enst-gallery/)
are self-rendered in Mitsuba 3.9.0 / DrJit 1.4.0 (`cuda_ad_rgb`, ordinary
`volpath`, `640×960 / 2,048 spp`, zero third-party PDF crops) and bound by
[`docs/media/enst-gallery-manifest.json`](media/enst-gallery-manifest.json).

### Figure 11: four learned styles

Evaluated zero-shot on unseen `Puff006` (`128×192×128`) at `0°` and `+15°` in
production Mitsuba scattering:

| Style | Mode & bounds | Training setup | L40 inference | Key result |
| --- | --- | --- | ---: | --- |
| **Blue Strokes** | Density `atan`, `[0.1, 3.0]` | 3 cameras `(-20°, 0°, +20°)`, Houdini `SmokePlume/8`, `200px`, 6,000 steps | **18.6 ms/frame** | Lowest 5-angle `G200` (`2.082` vs untreated `2.516`, `Direct-20` `2.252`); holds discrete interior dabs at `+15°` where `Direct-20` streaks |
| **Fire625** | Displacement `smooth`, 4 cells | Rotating-input `625px` Fire artwork, Industrial Chimney | **90.2 ms/frame** | **472.4×** faster than matched per-frame Direct (`42.608 s/frame`); verified 120-frame Mantaflow jet |
| **Starry Night** | Displacement `smooth`, 4 cells | 3 cameras `(-20°, 0°, +20°)`, Houdini `SmokePlume/8`, `233px`, 6,000 steps | **23.4 ms/frame** | Isotropic 3D displacement (`z/y/x = 32.2/32.9/35.0%`); 5-angle `G233 = 6.602` beats `Direct-8` (`6.678`) overall and at every off-axis angle |
| **Foam210 / 1050** | Density `atan`, `[0.5, 2.0]` | Independent `210px` and `1050px` targets | **~20–46 ms/frame** | Distinct cellular cavities with clean fine-vs-broad artist scale control |

### Figures 6 & 8: Dark Matter cross-scene transfer

- Trained on varied Houdini billowy plume patches (`512px` Dark Matter target,
  12,000 steps, multi-angle `0°/30°/60°/90°` camera bank, calibrated global
  peak divisor `8.9765625`).
- Transfers filamentary tendrils zero-shot to unseen Mantaflow `Jet106` and
  Bunny scenes in production Mitsuba scattering (`docs/media/enst-gallery/dark-matter-jet106.png`).

### Figure 4: Grid vs. LNST particle density optimization

- Matched 90-frame `64×96×64` billowy comparison (`docs/media/enst-gallery/figure4-grid-vs-particle.gif`):
  direct ENST grid optimization ran in **2 min 0 s**, versus **7 min 52 s** for
  LNST particle density optimization plus **4 min 26 s** for separate particle
  resampling.

### Omniview multi-camera VNST (SIGGRAPH 2024 Talks)

Tollec & Navarro (*Making Magic with 3D Volume Style Transfer*, Walt Disney
Animation Studios, SIGGRAPH 2024 Talks) deploy ENST in production with an
**8-camera omniview ring** around the volume (`0°..315°` in `45°` increments)
so a single stylized volume holds coherent 3D texture across all perspectives
and can be reused across shots without per-camera re-optimization.

![Single-camera VNST vs 8-camera Omniview VNST across 0, +45, +90, and +180 degrees in Mitsuba 3 volpath](media/enst-gallery/omniview-vnst-comparison.png)

Both `nfs enst fit-views` (`optimization/enst_view_fit.py`) and
`nfs enst fig11-train` (`reproductions/enst_fig11_density_cnn.py`) accept
`--omniview [COUNT]` (default `8`, with optional `--omniview-elevations` on
`fit-views`). On `128×192×128` smoke (`starry.jpg`, RK2 displacement, 25+25
updates on L40), single-camera optimization (`19.8 s`) blurs out at novel
angles (`+45°`, `+90°`), whereas 8-camera Omniview (`214.6 s`) preserves crisp
3D swirls around the full 360° orbit.

## CLI summary (`nfs enst`)

| Command | Purpose |
| --- | --- |
| `nfs enst weights` | Provision and SHA-256-verify TorchVision VGG19 convolution weights |
| `nfs enst train` | Standard single-style 3D ENST CNN training (`optimization/enst_training.py`) |
| `nfs enst fig11-train` | Unified multi-camera Figure 11 CNN trainer (`density` and `displacement` modes, `--normalization`) |
| `nfs enst dark-matter-train` | Four-camera 512px Dark Matter CNN trainer (`reproductions/enst_dark_matter_512.py`) |
| `nfs enst optimize` / `nfs enst fit-views` | Direct per-frame / multi-view volumetric displacement or density optimization |
| `nfs enst infer` | Public checkpoint-bound density export (`optimization/enst_export.py`) with `--tile`, `--halo`, and `--normalization` |
| `nfs enst time-inference` | Synchronized L40 warm-inference timing without file export |
| `nfs enst render` / `nfs render-orbit` | Production Mitsuba `volpath` scattering renders |

## Scope and declared adaptations

- **Simulations & final renderer**: Local smoke scenes use Mantaflow and
  publicly imported VDB plumes (e.g. Industrial Chimney, `SmokePlume/8`) with
  Mitsuba 3.9 `volpath` scattering instead of the authors' unavailable Houdini
  files and Mantra rigs.
- **Unspecified author choices**: Network widths `(32, 64)`, zero padding,
  neutral head initialization, smooth `atan`/radial output heads, and the
  256-bin float64 soft CDF are declared implementation choices.
- **Checkpoint divisor handling**: Public inference (`nfs enst infer`,
  `optimization/enst_export.py`) binds the checkpoint's training density
  divisor automatically and supports `--normalization` for unseen caches in
  different units.
- **Single-style scope**: Each CNN is trained for one target artwork and scale;
  arbitrary-style conditioning is outside the paper's architecture.

## Reproducing from a clean checkout

### 1. Environment and weights

Run from the repository root on Linux x86_64 with `uv` and an NVIDIA GPU:

```bash
uv sync --locked --no-editable
source .venv/bin/activate
nfs enst --help

RUN=$(realpath -m ./outputs/reproduce-enst)
mkdir -p "$RUN"
nfs enst weights --output "$RUN/vgg19"
```

Prepare the isolated Mitsuba 3 runtime once for production `volpath` renders:

```bash
nfs runtime prepare mitsuba --output "$RUN/mitsuba" --execute
```

### 2. Figure 11: Blue Wide-Dens & Starry Displacement CNNs

Use the unified multi-camera Figure 11 trainer (`nfs enst fig11-train`), which
trains the stock 9-convolution `ENSTNetwork` across 3 simultaneous yaw cameras
`(-20°, 0°, +20°)` and `64³ + 128³` octaves with `OneCycleLR(max_lr=4e-4)` over
6,000 updates.

Blue Strokes (wide density `[0.1, 3.0]`, `18.6 ms/frame`):

```bash
nfs enst fig11-train \
  --cache "$SMOKE_PLUME8_CACHE" \
  --model "$RUN/vgg19" \
  --style "$BLUE_STROKES_IMAGE" \
  --style-size 200 \
  --mode density \
  --minimum-scale 0.1 \
  --maximum-scale 3.0 \
  --steps 6000 \
  --max-lr 4e-4 \
  --angles -20 0 20 \
  --label "Blue Wide-Dens CNN" \
  --output "$RUN/blue-wide-dens"
```

Starry Night (smooth displacement, `4.0` cells, `23.4 ms/frame`):

```bash
nfs enst fig11-train \
  --cache "$SMOKE_PLUME8_CACHE" \
  --model "$RUN/vgg19" \
  --style "$STARRY_IMAGE" \
  --style-size 233 \
  --mode displacement \
  --displacement-head smooth \
  --maximum-cells 4.0 \
  --steps 6000 \
  --max-lr 4e-4 \
  --angles -20 0 20 \
  --label "Starry Disp CNN" \
  --output "$RUN/starry-disp"
```

Pass `--normalization <divisor>` when training on a raw unnormalized cache so
the density divisor is recorded in `identity.json` and honored automatically by
`nfs enst infer`.

### 3. Figure 11: Fire625 & Foam scale control

Use `nfs enst fig11-train` (or `nfs enst train` for single-camera training) with
the Fire (`--style-size 625`) or Foam (`--style-size 210` for fine cavities,
`--style-size 1050` for broad cavities) artworks:

```bash
nfs enst fig11-train \
  --cache "$CHIMNEY_CACHE" \
  --model "$RUN/vgg19" \
  --style "$FIRE625_IMAGE" \
  --style-size 625 \
  --mode displacement \
  --displacement-head smooth \
  --maximum-cells 4.0 \
  --steps 6000 \
  --angles -20 0 20 \
  --label "Fire625 CNN" \
  --output "$RUN/fire625-model"
```

### 4. Inference, timing, and production Mitsuba rendering

Export stylized density volumes (`nfs enst infer` uses
`optimization/enst_export.py`, reads the checkpoint's bound density divisor,
and supports exact halo-tiled inference `--tile 256 --halo 50`):

```bash
nfs enst infer \
  --training "$RUN/fire625-model" \
  --allow-partial \
  --cache "$JET_CACHE" \
  --unseen-scene \
  --start 0 --frames 120 \
  --device cuda \
  --output "$RUN/fire625-jet/density"
```

Synchronized L40 timing (without file export):

```bash
nfs enst time-inference \
  --training "$RUN/fire625-model" \
  --allow-partial \
  --cache "$PUFF_CACHE" \
  --normalization 1 \
  --unseen-scene \
  --start 6 --frames 2 \
  --device cuda \
  --warmups 2 --repetitions 7 \
  --output "$RUN/fire625-timing"
```

Production Mitsuba `volpath` scattering renders (`640×960 / 2,048 spp`):

```bash
scene=$(python -c 'from neural_flow_style.paths import RESOURCE_ROOT; print(RESOURCE_ROOT / "configs/smoke-front-volume-v1.json")')

nfs enst film-inputs \
  --cache "$JET_CACHE" --start 72 --frames 1 \
  --result fire625 "$RUN/fire625-jet/density/manifest.json" \
  --output "$RUN/frame-72.json"

nfs render-orbit \
  --manifest "$RUN/frame-72.json" \
  --scene "$scene" \
  --yaw-start 0 --yaw-end 15 --orbit-samples 2 \
  --preset production --spp 2048 --batch-spp 16 \
  --density-majorant 1.1 \
  --variant cuda_ad_rgb \
  --python "$RUN/mitsuba/bin/python" \
  --output "$RUN/studio-72"
```

### 5. Direct optimization, Figure 4, and Dark Matter

- **Multi-view direct fit / Omniview VNST (`nfs enst fit-views`)**:
  ```bash
  # 3-view narrow bank (Figure 11 direct baseline)
  nfs enst fit-views --deterministic --device cuda \
    --cache "$PUFF_CACHE" --frame 6 --scene "$PERSPECTIVE_SCENE" \
    --model "$RUN/vgg19" --style "$FIRE625_IMAGE" --style-size 625 \
    --mode displacement --transport rk2 --maximum-cells 4 \
    --octaves 2 --coarse-iterations 20 --iterations 9 \
    --view -7.5 0 --view 0 0 --view 7.5 0 \
    --output "$RUN/puff006-fire625-direct"

  # 8-camera Omniview VNST ring (0..315 deg, Tollec & Navarro 2024)
  nfs enst fit-views --device cuda \
    --cache "$SMOKE_CACHE" --frame 45 --scene "$SCENE" \
    --model "$RUN/vgg19" --style "$STARRY_IMAGE" --style-size 200 \
    --mode displacement --transport rk2 --maximum-cells 4 \
    --octaves 2 --coarse-iterations 25 --iterations 25 \
    --omniview 8 --output "$RUN/omniview-8cam"
  ```
- **Figure 4 matched Grid vs. LNST Particle density comparison**:
  `nfs enst density-compare --help`
- **Dark Matter (Figures 6 & 8)**:
  Prepare the calibrated `SmokePlume/8` cache (global peak divisor
  `8.9765625`), train with the `0°/30°/60°/90°` multi-angle camera bank and
  `512px` Dark Matter artwork for 12,000 updates (`nfs enst dark-matter-train
  --help`), then export and render on unseen `Jet106` or Bunny caches via
  `nfs enst infer --unseen-scene` and `nfs render-orbit`.
