# TNST: Transport-Based Neural Style Transfer for Smoke Simulations

PyTorch and Mitsuba 3 implementation of Kim et al., *Transport-Based Neural
Style Transfer for Smoke Simulations* (ACM TOG / SIGGRAPH Asia 2019), covering
the 18-recipe catalog, bundled Mantaflow smoke generation, Torch execution
profiles, optional Mitsuba differentiable optimization, final volume scattering,
and original-layout result export.

## Quick start

Run from a fresh checkout on Linux x86_64 with standalone `uv`, user-systemd,
and cgroup v2. Numerical jobs retain an 8 GiB physical host reserve and disable
job swap.

### 1. Environment and feature weights

```bash
uv sync --locked
uv run --locked nfs info
uv run --locked nfs recipes audit
uv run --locked nfs assets prepare
uv run --locked nfs test --execute --output outputs/core-tests
```

The root project pins Python 3.11.16 and PyTorch `2.8.0+cu128`. `nfs assets
prepare` downloads official Inception5h data, verifies its SHA-256, and exports
the weights without TensorFlow. Require `work/assets/assets.json` to report
`complete: true`.

### 2. Generate and import the smoke scene

V2 includes the MIT-licensed `smoke_gun` generator and pins Mantaflow to
`15eaf4aa72da62e174df6c01f85ccd66fde20acc` in an isolated Python 3.10.19 build
environment (with the audited two-line NumPy `_import_array()` binding fix,
diff SHA-256 `5c31ebd404266779666d0e1640bf821af89e875c8c6f98ce1550b2eb6f83bad2`).
Default generation produces 120 native `200×300×200` frames (~80 minutes at 8
CPU cores; reserve at least 25 GiB).

```bash
uv run --locked nfs scene build --execute
uv run --locked nfs scene generate --output outputs/smoke
uv run --locked nfs cache import \
  --source outputs/smoke/raw --output outputs/smoke-cache \
  --start 0 --frames 120 --storage reference-velocity --input-kind simulation \
  --description 'Bundled smoke_gun, pinned Mantaflow and audited binding fix' \
  --provenance outputs/smoke
```

Use `--probe` for a 3-frame diagnostic check. If `uv` is installed via a sandbox
launcher such as Snap, pass its standalone binary via `scene build --uv PATH`.

### 3. Certify and stylize

```bash
uv run --locked nfs check --profile torch-port-geometry-precision-v1 \
  --device cuda --model work/assets/model --output outputs/transport-checks
INPUTS=(--cache outputs/smoke-cache --model work/assets/model \
        --checks outputs/transport-checks/report.json)
uv run --locked nfs stylize net "${INPUTS[@]}" --output outputs/net
```

CPU runs require `--device cpu` and a CPU-specific certificate. Complete
catalog runs require native `200×300×200` input.

## Recipes and features (18-recipe catalog)

`nfs recipes list` displays all 18 recipes (`nfs recipes show NAME` prints full
parameters). The [README gallery](../README.md#all-single-frame-recipes) shows
all 17 single-frame recipes rendered under one shared Mitsuba rig.

### Semantic structure

![Source, net and flower semantic selections](media/tnst-semantic.png)

| Recipe | Feature channel | Notes |
| --- | ---: | --- |
| `net` | 44 | Scalar gradient potential (`w_field=1`) |
| `square` | 65 | Original command channel (paper Fig. 12 labels 66) |
| `cloud` | 6 | Semantic Inception channel |
| `flower` | 16 | Semantic Inception channel |
| `fluffy` | 60 | Semantic Inception channel |
| `ribbon` | 38 | Semantic Inception channel |

```bash
uv run --locked nfs stylize flower "${INPUTS[@]}" --output outputs/flower
```

### Image styles

| Fire reference | TNST result |
| --- | --- |
| <img src="https://raw.githubusercontent.com/byungsook/neural-flow-style/b07735e8c51fb92918969143cdf94f86ae374626/data/image/fire.png" alt="Original fire reference image" width="320"> | ![TNST result using the original fire reference](media/tnst-fire.png) |

The six image-style recipes are `fire`, `volcano`, `nude`, `starry`, `stroke`,
and `spiral`, using the six hash-verified original style images provisioned by
`nfs assets styles`. Override with `--style-image PATH` (RGB; alpha discarded;
see [PROVENANCE.md](PROVENANCE.md)).

```bash
uv run --locked nfs stylize fire "${INPUTS[@]}" \
  --style-image /path/to/style.png --output outputs/fire
```

### Flow representation and proxy controls

![Source, gradient potential and curl potential results](media/tnst-flow.png)

| Recipe | Change from `net` |
| --- | --- |
| `net_str` | Divergence-free curl potential (`w_field=0`) |
| `net_a0.01` | Torch proxy extinction `transmit=0.01` |
| `net_a1` | Torch proxy extinction `transmit=1` |
| `net_right` | Sampled view yaw range `80–110°` |
| `net_top` | Sampled view pitch range `85–95°` |

```bash
uv run --locked nfs stylize net_str "${INPUTS[@]}" --output outputs/net-curl
```

### Temporal stylization (`fire_seq`)

![Full 120-frame source and stylized sequence](media/tnst-sequence.gif)

`fire_seq` jointly optimizes a sequence with temporal window 9 using source
velocities. The preserved catalog range is frames `70–89`; pass `--frame-start 0
--frame-stop 120` for all 120 frames. Optional `--fast-sequence` accumulates
sampled-view adjoints before one deformation backward pass and compiles temporal
transport with Torch Inductor (requires its own `--fast-sequence` check):

```bash
uv run --locked nfs check --profile torch-port-geometry-precision-v1 \
  --device cuda --fast-sequence --model work/assets/model \
  --output outputs/fast-transport-checks
uv run --locked nfs stylize fire_seq \
  --cache outputs/smoke-cache --model work/assets/model \
  --checks outputs/fast-transport-checks/report.json --fast-sequence \
  --frame-start 0 --frame-stop 120 --checkpoint-every 20 --compress-checkpoints \
  --budget-seconds 43200 --output outputs/fire-sequence
```

## Torch execution profiles and recovery

`nfs stylize` defaults to `torch-port-geometry-precision-v1` (select the same
profile for certificates, execution, comparisons, and recovery):

| Profile | Behavior |
| --- | --- |
| `torch-port-geometry-precision-v1` | Default v2 adaptation: source-cubic preprocessing, source operators, pre-rotation clipping, float64 camera geometry |
| `torch-port-corrected-transport-v1` | Corrected donor-cell MacCormack limiter, replicated Gaussian, symmetric Laplacian pyramid, snapshot temporal averaging |
| `torch-port-source-operators-v1` | Public normalized-coordinate limiter/sampler and ascending in-place temporal averaging (experimental) |
| `torch-port-source-cubic015-v1` | Source operators with explicit `skimage 0.15.0` cubic/antialias/style-crop contract |
| `torch-port-source-renderer-v1` | Source-cubic behavior plus direct source camera sampling and pre-rotation density clipping |

Resume an interrupted Torch run into a fresh output directory with `--resume
/path/to/checkpoint.pt` (checkpoints bind profile, recipe, model, cache, source,
and device).

## Mitsuba optimization and final rendering

![Source, Torch, Mitsuba fine-tuning and Mitsuba full optimization](media/tnst-single.png)

| Selection | Behavior |
| --- | --- |
| `--optimizer torch` (default) | Torch catalog optimization and absorption previews |
| `--optimizer mitsuba-finetune` | Run Torch first (or reuse `--initial-trial`), then refine native potential for the scene camera |
| `--optimizer mitsuba-full` | Start from zero potential and optimize with Mitsuba at every density scale |
| `--render mitsuba` | Render the selected result in the shared Mitsuba `volpath` scene |

Prepare the isolated Mitsuba 3.9.0 / DrJit 1.4.0 runtime once (`nfs runtime
prepare render --execute` builds a render-only runtime):

```bash
uv run --locked nfs runtime prepare mitsuba --execute

# Fine-tune or run full Mitsuba optimization + final render
uv run --locked nfs stylize net "${INPUTS[@]}" --optimizer mitsuba-finetune \
  --render mitsuba --output outputs/net-refined
uv run --locked nfs stylize net "${INPUTS[@]}" --optimizer mitsuba-full \
  --render mitsuba --output outputs/net-full

# Render an existing Torch trial without rerunning optimization
uv run --locked nfs stylize net "${INPUTS[@]}" --initial-trial outputs/net/torch \
  --render mitsuba --preset highres --output outputs/net-final
```

### Scene, camera, and quality presets

- Default scene: `src/neural_flow_style/resources/configs/smoke-front-volume-v1.json`
  (front orthographic, 2:3 aspect, `-0.3 EV`, shared with the LNST smoke
  gallery). The older oblique `tnst-teaser-disney-volume-v1.json` remains
  selectable (pair with `tnst-mitsuba-optimization-v1.json` for 4:5 aspect).
- Default optimization config:
  `src/neural_flow_style/resources/configs/tnst-mitsuba-front-optimization-v1.json`
  (20 updates/scale for full mode, 10 native updates for refinement; feature
  film scales `60×90 → 112×168 → 200×300`).
- Mitsuba quality presets (`--preset`): `preview` (`256×384`, 256 spp),
  `production` (`640×960`, 2,048 spp), `highres` (`1280×1920`, 4,096 spp).
- Final rendering uses ordinary `volpath` (no denoising or adaptive exposure)
  and exports linear EXR, linear NPY, PNG, and portable XML/VOL assets. Pass
  `--mitsuba-variant llvm_ad_rgb --device cpu` for CPU execution, or
  `--mitsuba-resume PATH` to resume from `mitsuba/run/checkpoint.npz`.
- Optional Mitsuba integration tests:
  ```bash
  PYTHONPATH=src work/runtimes/mitsuba/bin/python -m unittest \
    tests.integration.test_tnst_mitsuba_renderer tests.integration.test_render_tnst_teaser
  ```

### Standalone scene renderer

```bash
PYTHONPATH=src work/runtimes/render/bin/python -m neural_flow_style.rendering.scene prepare \
  --trial outputs/net/torch --source outputs/smoke-cache/frame-070.npz \
  --output work/net-render-inputs.json
PYTHONPATH=src work/runtimes/render/bin/python -m neural_flow_style.rendering.scene render \
  --manifest work/net-render-inputs.json \
  --config src/neural_flow_style/resources/configs/smoke-front-volume-v1.json \
  --variant cuda_ad_rgb --preset highres --cpu-cores 8 --timeout 2400 \
  --output outputs/net-highres
```

## Original-layout result export

Convert a completed, source-verified native Torch trial into the original
public TNST branch output layout (`070.npz` with float32 `x` in ZYX Y-reversed
convention, `r/070.png`, `d/070.png`, `report.json`, and `owner.json`):

```bash
uv run --locked nfs export --trial outputs/net/torch --output outputs/net-original-layout
```

The exporter verifies all input/output hashes, exact `x[:, ::-1]` roundtrip,
and NumPy vs. Torch front-preview agreement (`relative L2 <= 2e-5`,
`relative max <= 1e-4`). See [VALIDATION.md](VALIDATION.md) and
[ORIGINAL_VS_V2.md](ORIGINAL_VS_V2.md) for tested scope.
