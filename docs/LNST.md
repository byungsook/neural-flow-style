# LNST: particle-based fluid stylization

LNST is the particle-based workflow in Neural Flow Style, a Torch adaptation of
[Lagrangian Neural Style Transfer for Fluids](https://cgl.ethz.ch/publications/papers/paperKim20a.php)
(Kim, Azevedo, Gross and Solenthaler, SIGGRAPH 2020). It carries optimized
attributes by stable particle ID: position offsets, density-kernel residuals or
RGB colors. The original TensorFlow runtime has not been reproduced.

For fixed-position particle density versus Eulerian density scaling with one
shared ENST objective, see the [Figure 4 grid-vs-particle comparison](ENST.md#figure-4-grid-vs-lnst-particle-density-optimization).
It records particle resampling separately and preserves both source controls.

The original smoke, chocolate and 2D dam-break recipe families are included.
The **3D colored-liquid surface workflow is an appearance adaptation**. It couples the
particle representation to Mitsuba surface path tracing, rather than judging
liquid appearance with an opacity projection. Torch stays the default optimizer;
Mitsuba full optimization, refinement and final rendering are selectable.

For fixed-motion color transfer on the chocolate source, see the
[mesh-free lava experiment](#lava-appearance-on-the-chocolate-source) below. Its individual palette controls start
from source positions, independently of the original ring-position recipe.

## Prepare inputs

Install with `uv sync --locked` and prepare the Inception model with
`uv run --locked nfs assets prepare`. Provision the pinned Mantaflow executable
using the [TNST smoke simulation guide](TNST.md#2-generate-and-import-the-smoke-scene). It is reused for liquid
generation; no checkout of the original neural-flow-style repository is needed.

```bash
uv run --locked nfs lnst simulate \
  --build work/simulation --build-evidence outputs/simulation-build \
  --source work/simulation/source --resolution 32 --frames 48 \
  --output outputs/liquid-source

uv run --locked nfs lnst check --model work/assets/model \
  --device cuda --output outputs/particle-checks
```

The authored 3D FLIP scenes use two particles per cell per axis, no
resampling, a 0.97 FLIP blend and a closed box. It exports normalized ZYX
positions with Y up, sparse stable IDs, physical rest-density labels and RGB.
The surface reconstruction grid has twice the simulation resolution. `--scene
liquid` retains the small brown column used by the brush-stroke demos;
`--scene dambreak3d` releases a taller, wider blue column. Both are new liquid
scenes, not original SPlisHSPlasH experiment reproductions.

`nfs lnst fixture` generates small 2D/3D moving particle inputs for diagnostics.
These are authored trajectories rather than fluid simulations. Caches contain
NPZ frames and a JSON manifest with geometry, units, IDs and per-frame hashes.
Rows are canonicalized by stable ID. Births and deaths are supported: shared
attributes initialize each ID when it first appears; per-frame attributes and
temporal updates align by ID and renormalize over available neighbors.

## Torch first

```bash
uv run --locked nfs lnst stylize \
  --cache outputs/liquid-source/cache --model work/assets/model \
  --checks outputs/particle-checks/report.json --appearance liquid \
  --mode color --style blue_strokes --steps 20 --lr 0.02 --transmit 0.1 \
  --frame-start 0 --frame-stop 48 --checkpoint-every 20 --compress-checkpoints \
  --output outputs/liquid-color-torch
```

Choose `--mode position` for normalized per-particle offsets. With no style image,
the objective encourages Inception channel 44. A style selects normalized Gram
matching. Semantic/content-image, style, histogram, TV, pressure and density
weights can also be combined explicitly. Position changes are bounded by `--position-limit` and the
interior domain. Colors are constrained to RGB 0–1. The default `--temporal-policy shared`
optimizes one attribute per ID across selected frames. `--temporal-policy
per-frame` uses separate frame attributes, with optional `--window-sigma` Gaussian
update smoothing and `--interpolation` between optimized anchors.

The Torch liquid preview is a colored absorption projection. Its gradients do
not account for specular reflection, refraction, shadows or a surface camera.
Use Mitsuba optimization when those effects should drive the loss.

## Select Mitsuba

```bash
uv run --locked nfs runtime prepare mitsuba --execute
uv run --locked nfs lnst check --renderer mitsuba \
  --model work/assets/model --device cuda --output outputs/liquid-checks

# Full Mitsuba optimization of carried particle colors
uv run --locked nfs lnst stylize \
  --cache outputs/liquid-source/cache --model work/assets/model \
  --checks outputs/liquid-checks/report.json --appearance liquid \
  --mode color --style blue_strokes --renderer mitsuba --steps 20 --lr 0.02 \
  --frame-start 0 --frame-stop 48 --checkpoint-every 20 --compress-checkpoints \
  --output outputs/liquid-color-mitsuba

# Torch followed by Mitsuba refinement of positions
uv run --locked nfs lnst stylize \
  --cache outputs/liquid-source/cache --model work/assets/model \
  --checks outputs/liquid-checks/report.json --appearance liquid \
  --mode position --steps 20 --refine-steps 10 --lr 0.0005 \
  --frame-start 0 --frame-stop 48 --checkpoint-every 20 --compress-checkpoints \
  --output outputs/liquid-position-fine

uv run --locked nfs lnst render --run outputs/liquid-color-mitsuba \
  --film-side 512 --spp 2048 --output outputs/liquid-color-render
```

`--mitsuba-python` selects an existing optional runtime. `--spp`,
`--evaluation-spp` and `--film-side` control optimization sampling/film;
the render command has its own film and sample controls. Each evaluation remeshes
the particle field at `--isovalue` (default 0.35). Source and result use the same
known camera, lights, exposure and material. Optimization uses `prb_projective`;
final glossy renders use ordinary `path`. Images enter the feature model after
the fixed sRGB transfer function. Sampling changes do not move the camera.

The default glossy principled material samples a 3D texture of reconstructed
particle RGB and produces reflected highlights. This avoids ill-conditioned
vertex-attribute interpolation on thin triangles. `nfs lnst render --material
water` selects rough dielectric water with fixed interior absorption and
`volpath`. This is a final-render material variant; its derivatives are not
qualified by the glossy checks. Clear-liquid tint/absorption optimization is a
separate next step.

## Surface and validation contract

SPH reconstructs an occupancy field and a kernel-weighted RGB field. A small
normalized 3D convolution smooths occupancy for surfacing. A regular
tetrahedral grid extracts the isosurface and welds shared crossing edges. Vertex
positions, the RGB texture and area-weighted smooth normals remain differentiable.
Edge interpolation and normal construction use float64 before renderer conversion.
Mitsuba's visibility-aware projective integrator supplies the image derivative
back through those quantities to the particles. Ordinary PRB alone would miss
visibility derivatives for moving geometry.

The sign classification that creates/removes triangles is detached. The
derivative is local between topology changes; the next evaluation remeshes.
It does not differentiate topology events. Open boundary surfaces and
nonmanifold or inconsistently oriented meshes are rejected.

`lnst check` tests full Torch particle/feature derivatives in float64. Its
Mitsuba option also compares position/color VJPs against independently sampled
path-traced finite differences, reporting sampling uncertainty. Certificates
bind source, model and device. Stylization evaluates every selected frame with
a separate fixed seed and reports actual descent. Simulation, checks,
optimization and rendering run in owned Linux cgroups with no job swap.
Final rendering reads back linear EXR/NPY masters and PNG pixels. The liquid
camera is set back to frame the full container with a margin; optimization and
final rendering use the same camera.
Sequence GIFs use one palette and validate decoded frame pixels and timing.

## 3D dam break with the Great Wave

The surface-foam experiment keeps the complete liquid motion fixed and optimizes
white coverage over transparent water. It uses the same Great Wave file as the
2D dam break. The default objective extracts cool, light regions from that artwork
to match whitecap structure; `--target appearance` selects the original RGB
feature objective. This is an authored extension, not a paper reproduction.

One scalar coverage control belongs to each occupied cell in the initial exported
simulation frame. Its stable particle IDs carry that value through the sequence.
Normalized SPH reconstruction and trilinear surface lookup turn those values into
a spatial water/white-surface material mixture. Positions, geometry, water
absorption, roughness, camera and lights stay fixed. This models surface appearance;
it does not emit separate spray, bubble or foam particles or simulate whitewater.

Prepare the standalone FLIP source and official VGG19 assets, then calibrate the
known camera and certify the current source/model:

```bash
uv run --locked nfs lnst simulate --scene dambreak3d \
  --build work/simulation --build-evidence outputs/simulation-build \
  --source work/simulation/source --resolution 64 --frames 120 \
  --output outputs/dambreak3d-source --budget-seconds 14400

uv run --locked nfs assets prepare --network vgg19 --output work/vgg-assets
uv run --locked nfs runtime prepare mitsuba --execute

uv run --locked nfs foam prepare --cache outputs/dambreak3d-source/cache \
  --film-side 128 --spp 256 --output outputs/foam-calibration \
  --budget-seconds 14400

uv run --locked nfs foam relight --prepared outputs/foam-calibration \
  --look wave --spp 256 --output outputs/foam-wave --budget-seconds 14400

uv run --locked nfs foam check --model work/vgg-assets/model \
  --renderer mitsuba --prepared outputs/foam-wave --output outputs/foam-checks

uv run --locked nfs foam stylize --prepared outputs/foam-wave \
  --model work/vgg-assets/model --checks outputs/foam-checks/report.json \
  --steps 120 --lr .15 --output outputs/foam-torch --budget-seconds 14400

uv run --locked nfs foam render --run outputs/foam-torch \
  --film-side 512 --spp 2048 --output outputs/foam-movie \
  --budget-seconds 14400
```

The selectable `wave` look uses a blue checker floor, broader white lights and
a darker environment to separate foam from transparent water. `neutral` retains
the original gray setup. Relighting writes new physical calibration films while
keeping the original coverage-sampling archives immutable; optimization and final
rendering share the chosen look.

No frame limit means the entire prepared sequence. The authored source is a tall
column in a closed box: 64³ simulation, 128³ surface reconstruction and 120 frames.
Its constant stable IDs allow one shared coverage field to move with the liquid.
The legacy `--scene liquid` retains the separate small brown-column scene.

Torch is the default optimizer. The coverage proxy samples the same fixed SPH coverage
field at actual camera first hits, and VGG19 evaluates a crop of the visible
liquid. That crop only affects the objective; final films retain the full scene.
The whitecap transform, initial coverage, soft coverage budget, TV and contrast
regularization are recorded with the original artwork hash. The proxy derivative
is distinct from a path-tracer derivative.

For full Mitsuba optimization add `--renderer mitsuba` to `foam stylize`.
For Torch followed by Mitsuba refinement add `--refine-steps N`. Both require
`foam check --renderer mitsuba --prepared outputs/foam-wave`. They use actual `prbvolpath` derivatives through
the scalar 3D material texture, with fixed geometry and the same physical rig.
The whitecap objective estimates coverage contrast from actual radiance relative
to the frozen water/full-coverage calibration films. `--film-side` selects feature
resolution; the physical optimization film uses the calibration resolution.
`--spp` and `--evaluation-spp` select optimization/evaluation sampling.
Final paired films use ordinary `volpath`, with lossless linear EXR and PNG
readbacks. These options qualify surface appearance, not liquid shape derivatives
or caustic optimization. Intermediate coverage checkpoints are diagnostic; this
experimental workflow has no continuation command yet.

The complete 120-frame Torch run improves every saved frame evaluation. Its
real-rendered sequence uses 512² / 2,048 SPP per water/foam panel; representative
frame-5 and frame-12 masters use 1024² / 4,096 SPP. The gallery applies one fixed
crop around the full container, shared by all frames and both panels. Compare
the [transparent water and surface coverage](media/lnst-dambreak3d-foam-comparison.png).
The full/fine Mitsuba options have separate native frame-30 execution and descent
checks; a full Mitsuba-optimized sequence is not yet qualified. See
[validation](VALIDATION.md) for measured losses and derivative scope.

The separate `dambreak3d-color` and `dambreak3d-position` LNST presets remain
available as glossy baseline experiments. They use the same Wave/VGG19 target
and select carried RGB or bounded position offsets respectively. Their Torch
absorption projection differs from the glossy final view. Use `nfs lnst stylize
--example ...` with a fresh `lnst check` certificate; Mitsuba full/fine selection
uses that workflow's `--renderer mitsuba` or `--refine-steps N`.

## Original example families

The package includes the twelve `smokegun-*` semantic/style presets,
`chocolate` position stylization and `dambreak2d` color stylization.
`uv run --locked nfs lnst recipes` prints their full settings. The gallery labels
`nude`, `stroke` and `spiral` use CLI presets `smokegun-seated-nude`,
`smokegun-blue_strokes` and `smokegun-pattern1`, respectively. They use the
original method's scene and objective choices with explicit Torch and modern
solver adaptations. Both methods use the same six original style targets,
provisioned by `nfs assets styles` outside the package. A user image can replace
a style with `--style-file PATH`. Dam break uses the same Great Wave artwork
via a museum reproduction because the original wave file is missing; see
[provenance](PROVENANCE.md).

### Generate particle smoke

Use the complete smoke generator in the [TNST guide](TNST.md#quick-start),
then resimulate its certified Eulerian output:

```bash
uv run --locked nfs lnst resimulate --generation outputs/smoke \
  --frames 120 --output outputs/particle-smoke --budget-seconds 14400
uv run --locked nfs lnst stylize --example smokegun-net \
  --cache outputs/particle-smoke/cache --model work/assets/model \
  --checks outputs/particle-checks/report.json --frame-start 70 --frame-stop 71 \
  --output outputs/particle-net
uv run --locked nfs lnst stylize --example smokegun-fire \
  --cache outputs/particle-smoke/cache --model work/assets/model \
  --checks outputs/particle-checks/report.json --frame-start 0 --frame-stop 120 \
  --checkpoint-every 20 --compress-checkpoints --budget-seconds 14400 \
  --output outputs/particle-fire-sequence
```

Resimulation transports stable IDs with the historical Runge–Kutta stage
coefficients, redistributes positions with SPH pressure, seeds source particles
from the remaining density and samples signed multi-kernel attributes. It uses
native 200×300×200 Eulerian data. The legacy `d_low` down/up velocity filter is
not reproduced. Each frame is saved with a hash journal before the next step;
a failed stream keeps completed frames but does not produce a complete manifest.

For a bounded comparison window, resimulate from frame0 and retain only the
needed frames. Saving a subset still performs all advection, redistribution
and source-seeding steps; it does not restart particles at the window boundary.
For example, this retains source frames64–71 after resimulating0–71:

```bash
uv run --locked nfs lnst resimulate --generation outputs/smoke \
  --frames 72 --save-start 64 --save-stop 72 --artifact-mib 768 \
  --output outputs/particle-smoke-window --budget-seconds 14400
```

The manifest separates the resimulated and saved intervals. Cache export checks
the selected artifact allowance and keeps2GiB disk free before each frame.
Measure this preprocessing separately from particle-density optimization.

The smoke presets optimize through a fixed front orthographic Torch absorption
projection. For final rendering of an existing hash-bound density manifest, use
the volume exporter with
`--config src/neural_flow_style/resources/configs/smoke-front-volume-v1.json`.
This preset preserves the optimization view direction and native 2:3 aspect,
with a fixed margin around the whole domain. The README still gallery,
full smoke sequence and method comparison all use this same front camera.
`nfs render-sequence` streams complete native-field manifests through this
preset with temporary volume storage; see [the ENST guide](ENST.md#4-inference-timing-and-production-mitsuba-rendering).
The corrected 120-frame sequence regenerates the retired particle cache and
controls from the same Eulerian simulation; it is not a bitwise replay of those
historical particle payloads. Mitsuba's scattering
and colored illumination differ from the Torch objective. See the
[TNST Mitsuba renderer](TNST.md#mitsuba-optimization-and-final-rendering) and [media settings](media/README.md).

### Chocolate and 2D dam break

SPlisHSPlasH and VGG preparation use their own locked environments:

```bash
uv run --locked nfs runtime prepare sph --execute
uv run --locked nfs lnst simulate --scene chocolate --frames 120 \
  --output outputs/chocolate-source --budget-seconds 7200
uv run --locked nfs lnst simulate --scene dambreak2d --frames 200 \
  --output outputs/dambreak-source --budget-seconds 7200

uv run --locked nfs runtime prepare feature-export --execute
uv run --locked nfs assets prepare --network vgg19 --output work/vgg-assets \
  --export-python work/runtimes/feature-export/bin/python
uv run --locked nfs lnst check --network vgg19 --model work/vgg-assets/model \
  --device cuda --output outputs/vgg-particle-checks

uv run --locked nfs lnst stylize --example chocolate \
  --cache outputs/chocolate-source/cache --model work/assets/model \
  --checks outputs/particle-checks/report.json --frame-start 0 --frame-stop 120 \
  --interpolation 1 --checkpoint-every 20 --compress-checkpoints \
  --output outputs/chocolate-style --budget-seconds 14400
uv run --locked nfs lnst stylize --example dambreak2d \
  --cache outputs/dambreak-source/cache --model work/vgg-assets/model \
  --checks outputs/vgg-particle-checks/report.json --network vgg19 \
  --frame-start 0 --frame-stop 200 --feature-side 512 \
  --checkpoint-every 100 --compress-checkpoints \
  --output outputs/dambreak-style --budget-seconds 14400
```

The modern solver is pinned to SPlisHSPlasH 2.16.1, with DFSPH and scene-specific
viscosity. Chocolate uses kinematic viscosity 5, preserving the original dynamic
coefficient 5,000 at rest density 1,000. Generation checks the running solver's
loaded coefficients, boundary initialization, particle containment and exported
physical density. Chocolate caps time steps at 0.0005 seconds and uses relative
viscosity tolerance 0.0001; generation verifies the loaded solve settings and
records actual steps and iteration counts. Missing emitter meshes are bundled under their MIT license.
This is a scene adaptation, not equivalence to the original binary. SPH frame
zero is the first exported frame: indices 69 and 149 correspond to historical
frame labels 70 and 150. The 2D recipe uses VGG19 average pooling, three scales,
a 512×1024 reconstruction grid and noise-initialized RGB attributes.
Chocolate's qualified objective is the Torch silhouette. Its inlet and wall
contacts can reach the reconstruction boundary. A separate final exporter closes them with one exterior
vacuum cell, preserving the original grid samples and their world coordinates:

```bash
PYTHONPATH=src work/runtimes/mitsuba/bin/python -m neural_flow_style render-chocolate \
  --run outputs/chocolate-style --frame 79 --film-side 512 --spp 4096 \
  --output outputs/chocolate-surface
```

This renders the same saved source/result frame with one known camera, a glossy
brown material and ordinary Mitsuba `path`, including the simulation obstacle
and a floor at the physical domain base. The surface preset uses threshold
0.075 and Gaussian smoothing of a display copy: 2.5 voxels through the sheet's
depth, one voxel in Y and X. This reduces small surface irregularities while
keeping the rings open. Select them with `--isovalue` and
`--surface-smoothing Z Y X`; `--isovalue 0.02 --surface-smoothing 0 0 0`
reproduces the previous unfiltered setting.
If a decimal threshold rounds to a float32 grid sample, final display retries
classification in float64 with the exact same samples and threshold. True node
coincidences remain rejected. This does not change the optimizer's surface guard.

Select `--surface-look studio` for a physical curved backdrop, a white overhead
softbox and a finite yellow softbox from the right. The finite light localizes
the warm illumination and sits outside the camera film. This final-display preset uses roughness 0.055,
the same liquid RGB, camera and exact simulator obstacle, and a floor at the same
height. It replaces the baseline floor and lights rather than compositing a
background. Source and stylized panels use the same preset:

```bash
PYTHONPATH=src work/runtimes/mitsuba/bin/python -m neural_flow_style render-chocolate \
  --run outputs/chocolate-style --frame 79 --surface-look studio \
  --film-side 512 --spp 4096 --output outputs/chocolate-studio
```

The look keeps the default surface extraction. A separate
`--isovalue 0.15 --surface-smoothing 0.8 0.5 0.5` trial reduces display expansion
around the curved ridge, but exposes more small ripples and breaks. Its broad
fold remains in the source geometry; these controls do not establish a match to
the paper. `--surface-look baseline`
retains the earlier display. The studio option requires surface mode and has no
qualified optimization gradients.

For a diagnostic view of the density pattern, use translucent volume rendering
without liquid meshing:

```bash
PYTHONPATH=src work/runtimes/mitsuba/bin/python -m neural_flow_style render-chocolate \
  --run outputs/chocolate-style --frame 79 --representation volume \
  --film-side 1024 --spp 4096 --output outputs/chocolate-volume
```

The volume preset uses ordinary Mitsuba `volpath`, the same camera and physical
context, and lighting selected for the translucent medium. Adjust opacity with
`--volume-extinction-scale` (default 12.5) and scattering with `--volume-albedo`
(default 0.9). It uses the exact saved density without smoothing or an isovalue.
An exterior vacuum collar preserves original cell centers and avoids a volume
boundary coinciding with the floor. This depicts a scattering participating
medium with a mist-like appearance. A liquid interface is needed for surface
reflection and refraction.

Both options preserve the saved particle controls, density and optimization
identity. Source reconstruction is checked against the archived particle
positions. The README compares the studio surface with the Torch silhouette
at frame 79 using the regenerated source/result pair. It also shows
the full 120-frame Torch projection and an actual Mitsuba studio animation.
Numerical readback limits are recorded in [validation](VALIDATION.md).
Mitsuba full/fine optimization remains qualified on the authored FLIP scene;
the chocolate inlet closure is a rendering adaptation without qualified gradients.

Use [Figure 13 of the LNST paper](https://arxiv.org/pdf/2005.00803#page=8)
and [the author's video](https://www.youtube.com/watch?v=WPmUsIVf3-4) as the
chocolate reference. The figure shows a glossy, perforated thin sheet. The paper's
optimization uses an opacity projection (Equation 11), which is also the Torch
chocolate objective here; that objective does not include final surface reflections.

The earlier horizontal breaks existed in the source particles before meshing;
changing lights could not repair them. The current complete sequence uses the
tighter source solve below. Its frame-79 rendered result has one connected mesh.
The opacity objective does not enforce 3D connectivity, and this single-frame
mesh check is not a guarantee for arbitrary inputs. The ridge shape and darker
reflection contrast of the reference remain visual differences. The right-yellow
and overhead-white light placement is inferred from the figure; its actual rig
is not documented there.
The figure's frame index
is unspecified, so this visual comparison does not establish original-runtime or
image equivalence. The translucent diagnostic is separate from that liquid target.

### Chocolate source accuracy audit

Full four-second modern SPH controls sampled all 120 output times. Raising fluid
and boundary viscosity together did not reliably remove the horizontal breaks.
Keeping both at 5, limiting the time step to 0.0005 seconds and tightening the
Weiler solve tolerance from 0.05 to 0.0001 produced a continuous falling sheet in
the inspected source projections and a cleaner arch in the matched surface films.
The latter used identical meshing, camera, material, lights and exposure.

The table measures empty raw-particle height intervals in the middle of the
sheet (world Y from 4 to 11). Counts cover output indices 39–119: 81 samples from
about 1.33 to 4 seconds. These are source-spacing measurements, not surface
connected-component counts or a proof of numerical convergence.

| Fluid and boundary viscosity | Maximum step (s) | Relative viscosity tolerance | Largest height gap | Samples with a gap > 0.15 |
| --- | --- | --- | --- | --- |
| 5, previous source | 0.0025 | 0.05 | 1.3464 | 76 / 81 |
| 10 | 0.0025 | 0.05 | 0.9422 | 46 / 81 |
| 25 | 0.0025 | 0.05 | 0.9668 | 36 / 81 |
| 5, smaller steps | 0.0005 | 0.05 | 0.4854 | 16 / 81 |
| 5, tighter solve | 0.0025 | 0.0001 | 0.6707 | 44 / 81 |
| 5, both changes, now default | 0.0005 | 0.0001 | 0.0573 | 0 / 81 |

The combined trial reached at most 10 viscosity iterations, below its 200-iteration
limit, and kept all particles within the configured containment tolerance.
Six snapshots per control were reconstructed at 200³ with the original Torch
opacity projection. Matched frame-79 source surface films and frozen-mesh lighting
controls used Mitsuba 3.9 / Dr.Jit 1.4, CUDA `path`, 512² and 1,024 SPP.

The physical viscosity conversion remains valid, but boundary friction also changed
between the [historical Weiler implementation](https://github.com/InteractiveComputerGraphics/SPlisHSPlasH/blob/ee26ef34e504191125997fc343aa2b05743c8891/SPlisHSPlasH/Viscosity/Viscosity_Weiler2018.cpp)
and the [current implementation](https://github.com/InteractiveComputerGraphics/SPlisHSPlasH/blob/6bff55a6eaf14083d34650f22a268ce156b62b54/SPlisHSPlasH/Viscosity/Viscosity_Weiler2018.cpp):
the tangential boundary-sample distance was position-dependent and is now half the
kernel support radius. This source difference does not establish its contribution
to the observed flow without a historical-runtime comparison.

The combined accuracy settings are now the chocolate default. A fresh canonical
run saves all 120 frames, verifies all raw/cache arrays, takes 8,001 solver steps
and reaches at most 10 viscosity iterations without hitting the 200-iteration
cap. The largest measured height interval across populated samples is 0.05943;
none exceeds 0.15. The complete original-ring position recipe was rerun on that
cache: 20 steps at each of two scales, temporal sigma nine, every frame optimized.
All 120 saved loss evaluations improve. Paired actual Mitsuba studio films use
1024² / 4,096 SPP for the still and 256² / 2,048 SPP for all 120 animation frames.
Source and stylized panels share the same camera, material, lights and exposure.
Original-binary and paper-image equivalence remain unverified.

### Import and recover

`nfs lnst import` reads classic Partio BGEO v5, including gzip-compressed files.
Supply `--domain`, `--resolution`, `--radius` and explicit density units. Particle
IDs are required by default; `--id-policy row-append-only` is an explicit user
assertion for legacy files without IDs. Imports record source hashes and remain
external inputs. Modern binary JSON BGEO is unsupported.

`--style-file` and `--content-file` accept user images and bind their file hashes.
RGBA is premultiplied before feature extraction; it is not the original separate
feature-alpha masking path. `--style-mask` uses output occupancy, while
`--mask-reference` also masks the reference. Histogram matching uses detached
CDF targets at the selected style endpoints; bin-boundary derivatives are not
claimed. Content-image matching and channel-zero activation objectives are
supported; classification/top-k matching is not.

Stylization saves atomic, hashed checkpoints containing controls, optimizer
state and stable-ID mappings. Resume with `--resume outputs/RUN/checkpoint.json`
into a fresh output directory, using the same inputs, model, certificate and
optimization settings. Exact whole-run CUDA reproducibility is not guaranteed. `--stop-after N` saves a deliberately partial run for
recovery; it cannot be final-rendered. See [validation](VALIDATION.md) for the
measured recovery and native workflow scope.

## Lava appearance on the chocolate source

`nfs lava` optimizes the appearance of an original-motion chocolate frame or
the complete source sequence with `--sequence`. It starts from the verified
source simulation, before ring-pattern position stylization. Particle IDs,
positions, density, obstacle, camera and lighting stay fixed. This is an
authored appearance experiment, separate from the paper's chocolate position
recipe.

Each particle has one independent scalar that selects a dark-to-orange RGB
palette. The scalar is an appearance control, not a simulated temperature.
There are no particle groups or spawned secondary particles. Normalized SPH
interpolation produces a spatial 3D color field attached to those particles.
VGG19 feature statistics match the bundled, newly generated
[lava reference](../src/neural_flow_style/resources/styles/lava-v1.png).
Its [manifest](../src/neural_flow_style/resources/styles/lava-v1.json) records
the generating prompt and asset hashes. The linked stock photograph was not
copied into the repository.

For a sequence, every selected frame gets its own optimization and final
source/result films. Surviving particle IDs keep their previous controls;
new particles receive independent controls initialized from four nearby
previous particles in physical space. A temporal RGB penalty applies to
surviving IDs. This initialization does not merge parameters into groups.
Source motion is unchanged, and each source/lava pair shares the exact density
and positions. The camera and rig stay fixed throughout the sequence.

### Rendering without liquid meshing

Mitsuba's built-in `sdfgrid` intersects the trilinear density level set directly.
The native 200³ SPH density retains the existing LNST compact 3³ reconstruction
stencil, then uses threshold 0.075 and one exterior vacuum node. There is no
triangle extraction, distance transform or extra Gaussian display filtering.
The field is a density level set, rather than an exact signed-distance field.
The simulator's obstacle mesh and floor remain scene context.

The known chocolate camera fits the complete domain with a five percent margin.
Optimization and final rendering share its view, material and light rig. The
dark-floor rig uses white softboxes and principled roughness 0.24.

Torch is the default optimizer. Actual Mitsuba black/white calibration films
and surface-hit positions define its fixed-camera color proxy. Its derivative
passes through native particle interpolation and texture sampling; it remains
distinct from a target-renderer derivative. Optional full optimization or
refinement uses the installed Mitsuba `prb` integrator for color transport.
Both stages keep geometry fixed and check a native uniform palette direction
against finite differences before enabling target-renderer optimization.
Final films use ordinary Mitsuba `path`. Native reconstruction and feature
arithmetic use float32 with TF32 disabled.

This transfers reflected color. It does not produce emissive lava, indirect
glow or heat dynamics. Mitsuba 3.9's `sdfgrid` cannot carry an area emitter.

### Lava commands

Prepare the optional renderer, simulator and official VGG19 weights:

```bash
uv run --locked nfs runtime prepare mitsuba --execute
uv run --locked nfs runtime prepare sph --execute
uv run --locked nfs runtime prepare feature-export --execute
uv run --locked nfs assets prepare --network vgg19 --output work/vgg-assets \
  --export-python work/runtimes/feature-export/bin/python
uv run --locked nfs lnst simulate --scene chocolate --frames 120 \
  --output outputs/chocolate-source --budget-seconds 7200
```

Run the full sequence with the default Torch optimizer:

```bash
uv run --locked nfs lava --cache outputs/chocolate-source/cache \
  --model work/vgg-assets/model --sequence --output outputs/chocolate-lava
```

The published sequence uses 120 Torch steps and 10 Mitsuba refinement steps
per frame, 256² optimization/calibration films, 256 optimization SPP and
1,024 calibration SPP, followed by 512² / 2,048-SPP final films:

```bash
uv run --locked nfs lava --cache outputs/chocolate-source/cache \
  --model work/vgg-assets/model --sequence --steps 120 --refine-steps 10 \
  --spp 256 --final-side 512 --final-spp 2048 \
  --output outputs/chocolate-lava-refined --budget-seconds 14400
```

Select full Mitsuba optimization with `--renderer mitsuba`, or append
`--refine-steps 20` to refine the Torch result. Each trial requires a fresh
output directory. Without `--sequence`, `--frame` defaults to saved source
index 79. `--style-file` selects another reference. `--steps`, `--lr`,
`--film-side`, `--spp`, `--calibration-spp`, `--final-side` and `--final-spp`
expose the relevant optimization and sampling settings. Mitsuba stays in its
isolated runtime; camera calibration and final films require it even for Torch
optimization. `--sequence` selects every frame in the cache by default.
`--frame-start` and `--frame-stop` select a contiguous diagnostic range, with
no frame skipping; the report distinguishes that range from a full source
sequence. `--temporal-weight` defaults to 0.25 and controls the RGB continuity
penalty.

Outputs include source/result EXR and PNG films, particle palette controls,
calibration data, source and input hashes, derivative checks, optimizer history
and the Linux ownership receipt. Sequence outputs contain a directory per
frame, an append-only frame journal, progress, aggregate evidence and actual
source, lava and paired GIFs. There is no frame interpolation. The final style
loss and neutral-palette baseline use the same evaluation renderer; the carried
warm-start loss is recorded separately. Checkpoint recovery is not supported.
See [validation](VALIDATION.md) and the [media guide](media/README.md) for the
actual published settings and tested scope.
