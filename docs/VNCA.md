# VNCA: Volumetric Neural Cellular Automata for Smoke Stylization

Independent, unofficial PyTorch and Mitsuba 3 reproduction of Wang et al.,
*Volumetric Temporal Texture for Smoke Stylization using Dynamic Radiance
Fields* (EPFL, [BMVC 2025](https://bmvc2025.bmva.org/proceedings/18/);
preprint *Volumetric Temporal Texture Synthesis for Smoke Stylization using
Neural Cellular Automata*, [arXiv:2502.09631](https://arxiv.org/abs/2502.09631)),
implemented directly from the paper (no official public code release).

Unlike per-frame transport optimizers (TNST / ENST Direct) or density-only
feed-forward CNNs (ENST CNN), **VNCA** trains a compact 3D Neural Cellular
Automaton on a **single smoke frame** and rolls out **both 3D RGB appearance
and density residuals** across unseen frames and unseen 3D smoke geometries.

![High-resolution native 128x192x128 VNCA Starry Night showcase and 200x300x200 zero-shot Bunny transfer in Mitsuba 3 volpath](media/vnca-gallery/vnca-starry-hires128.png)

## Method overview

### 3D NCA model and operators (`optimization/vnca_model.py`)

- **27-point 4th-order isotropic 3D Laplacian** (`isotropic_laplacian_3d`,
  O'Reilly & Beck 2006): face weight `7/30`, edge `1/20`, corner `1/60`,
  center `-32/15`, paired with separable 3D Sobel derivatives
  (`sobel_kernels_3d`) for `5C` frozen depthwise perception channels
  `[S, d_x S, d_y S, d_z S, lap(S)]`.
- **Cell state & update rule** (`VolumetricNCA`): `C` channels (`16` default:
  `0:3` RGB albedo via `sigmoid`, `3` density residual
  $\Delta d = s \tanh(s_3)$, `4:C` hidden communication channels), conditioned
  on 3D positional encoding, source density prior, and optional 3D velocity
  prior. A zero-initialized 2-layer `1×1×1` `Conv3d` MLP applies Bernoulli
  asynchronous updates (`fire_rate=0.5`, `step_size=0.25`) while preserving
  exact vacuum support ($d_{\text{stylized}} = \max(0, d (1 + \Delta d))$).
- **Memory-efficient native-grid training**: per-step gradient checkpointing
  (`checkpoint_steps=True`) and CUDA `bfloat16` autocast (`amp=True`) keep peak
  VRAM at **11.8 GiB** on an NVIDIA L40 at full native `128×192×128` (`3.15M`
  voxels, `12–20` unrolled steps).
- **Differentiable RGB + grayscale volume renderer** (`render_vnca_volume`):
  orthographic front-to-back Beer-Lambert compositing with automatic smoke
  bounding-box framing (`compute_smoke_framing`) and opacity-weighted 2D
  projected velocity for motion supervision.

### Appearance and motion objectives (`optimization/vnca_losses.py`)

- **Dual RGB + grayscale STROTSS loss** (`STROTSSAppearanceLoss`, Eqs. 7–11):
  bidirectional relaxed cosine earth-mover distance (`relaxed_emd_cosine`) plus
  first- and second-moment alignment (`moment_matching_loss`) over randomly
  subsampled (`torch.randperm`) multi-scale VGG features inside the occupied
  smoke mask.
- **Flow-guided motion supervision** (`lucas_kanade_flow`,
  `motion_supervision_loss`, Eqs. 12–14): aligns optical flow between pre- and
  post-step renders with the camera-projected 3D simulation velocity in both
  direction and step-scaled magnitude.

### Production Mitsuba 3 `volpath` renderer (`rendering/vnca_mitsuba.py`)

Exports both `density.vol` (1-channel scalar extinction) and `albedo.vol`
(3-channel float32 `VOL\x03` linear RGB heterogeneous albedo) and renders under
ordinary Mitsuba 3.9 `volpath` (`cuda_ad_rgb`) using the repository's shared
camera and orbit geometry (`rendering/scene.py`, `rendering/volume_orbit.py`),
with optional `--neutral-lights` and `--orbit-lights` for accurate color
reproduction across 360° viewpoints.

## Scope and declared adaptations

- **Feature backbone**: Appearance supervision uses the repository's
  SHA-256-verified TorchVision VGG19 weights (`ENSTVGG19`, `conv1_1`–`conv5_1`)
  instead of VGG16.
- **Optical flow estimator**: Motion supervision uses a pure-PyTorch
  differentiable Lucas-Kanade optical flow layer instead of an external
  pre-trained Two-Stream network.
- **Production rendering**: Final renders use physically based Mitsuba 3.9
  `volpath` with heterogeneous 3D `albedo.vol` + `density.vol` grids under
  neutral studio area lighting rather than an interactive OpenGL raymarcher.

## Verified L40 measurements (`starry.jpg`)

Recorded on an **NVIDIA L40 (48 GiB)** with PyTorch `2.8.0+cu128` (`bfloat16`
autocast + per-step gradient checkpointing) and Mitsuba 3.9.0 / DrJit 1.4.0
(`cuda_ad_rgb`, `640×960 / 256 spp`):

| Stage | Grid resolution | Voxels | Measured time | Notes |
| --- | --- | ---: | ---: | --- |
| Single-frame training (`800` steps) | `128×192×128` | 3.15M | **17 min 22 s** (`1,041.8 s`) | `11.8 GiB` peak VRAM, `256²` training views, velocity prior |
| Unseen temporal rollout (`8` steps/frame) | `128×192×128` | 3.15M | **162 ms / frame** (~6.2 FPS) | Unseen frames `36..55` (`44`-step warmup on frame `35`: `1.24 s`) |
| Zero-shot Bunny smoke transfer | `200×300×200` | 12.0M | **3.99 s** (`48` warmup steps) | Unseen Bunny smoke frame `60`, zero retraining |

## CLI summary (`nfs vnca`)

| Command | Purpose |
| --- | --- |
| `nfs vnca train` | Train a 3D Volumetric NCA on a single smoke frame with replay pool, random 360° views, and optional velocity supervision |
| `nfs vnca infer` | Roll out a trained VNCA across an unseen sequence or unseen 3D geometry, exporting `density` + `rgb` `.npz` volumes |
| `nfs vnca render` | Render a `density` + `rgb` `.npz` volume in Mitsuba 3 `volpath` with heterogeneous `albedo.vol` |

## Reproducing from a clean checkout

```bash
uv sync --locked --no-editable
source .venv/bin/activate

# 1. Train native 128x192x128 VNCA on a single smoke frame (frame 45)
nfs vnca train \
  --cache outputs/smoke-training-diagnostic-v1/cache \
  --velocity-dir outputs/smoke-training-diagnostic-v1/raw/v \
  --frame 45 \
  --model work/enst-vgg19-training-v1 \
  --style work/styles-v1/files/starry.jpg \
  --grid 128 192 128 --image-hw 256 256 --depth-samples 128 \
  --style-size 256 --max-points 1024 \
  --channels 16 --hidden-dim 128 --density-residual-scale 0.6 \
  --steps 800 --nca-steps 12 20 --gamma 0.14 --motion-weight 0.05 \
  --output outputs/vnca-starry/train

# 2. Roll out across unseen frames at native 128x192x128 (~162 ms/frame on L40)
nfs vnca infer \
  --checkpoint outputs/vnca-starry/train/vnca-checkpoint.pt \
  --cache outputs/smoke-training-diagnostic-v1/cache \
  --velocity-dir outputs/smoke-training-diagnostic-v1/raw/v \
  --start 35 --frames 21 --warmup-steps 44 --steps-per-frame 8 \
  --grid 128 192 128 --output outputs/vnca-starry/rollout

# 3. Zero-shot transfer onto an unseen 200x300x200 Bunny smoke frame
nfs vnca infer \
  --checkpoint outputs/vnca-starry/train/vnca-checkpoint.pt \
  --cache outputs/enst-paper-bunny-native120-v1/cache \
  --start 60 --frames 1 --warmup-steps 48 \
  --grid 200 300 200 --output outputs/vnca-starry/bunny-200

# 4. Production Mitsuba 3 volpath render (640x960, 256 spp)
nfs vnca render \
  --npz outputs/vnca-starry/rollout/frame-045.npz \
  --python work/runtimes/mitsuba-training-v1/bin/python \
  --yaws 0 45 90 180 --width 640 --height 960 --spp 256 \
  --neutral-lights --orbit-lights --no-backdrop --exposure-ev -0.1 \
  --output outputs/vnca-starry/renders
```
