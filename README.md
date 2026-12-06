# Neural Flow Style

Neural style transfer for simulated fluids, uniting PyTorch and Mitsuba 3
implementations of **TNST**, **LNST**, **ENST** (including **Omniview VNST**),
and **VNCA** in one repository. It includes simulation scene generation,
stylization recipes, feed-forward volumetric networks, 3D neural cellular
automata, and production physically based volume/surface rendering.

| Method | Representation and controls | Paper and guide |
| --- | --- | --- |
| **TNST** | Transport grid-based smoke through a divergence/curl flow potential | [Transport-Based Neural Style Transfer for Smoke Simulations](https://cgl.ethz.ch/publications/papers/paperKim19c.php), SIGGRAPH Asia 2019 · [Guide](docs/TNST.md) |
| **LNST** | Optimize positions, density, or colors carried by fluid particles | [Lagrangian Neural Style Transfer for Fluids](https://cgl.ethz.ch/publications/papers/paperKim20a.php), SIGGRAPH 2020 · [Guide](docs/LNST.md) |
| **ENST** | Direct volumetric optimization (incl. 8-camera **Omniview VNST**) and feed-forward 3D CNN stylization | [Efficient Neural Style Transfer for Volumetric Simulations](https://studios.disneyresearch.com/2022/11/30/efficient-neural-style-transfer-for-volumetric-simulations/), SIGGRAPH Asia 2022 · [Omniview VNST](https://doi.org/10.1145/3641233.3664340), SIGGRAPH 2024 Talks · [Guide](docs/ENST.md) |
| **VNCA** | Single-frame 3D Neural Cellular Automaton synthesizing 3D RGB + density residuals in real time | [Volumetric Temporal Texture for Smoke Stylization using Dynamic Radiance Fields](https://bmvc2025.bmva.org/proceedings/18/), BMVC 2025 ([arXiv:2502.09631](https://arxiv.org/abs/2502.09631)) · [Guide](docs/VNCA.md) |

Torch is the default optimization backend. Mitsuba 3 (`volpath` / projective
surface rendering) provides production final renders and optional differentiable
optimization/refinement where supported. External solvers, feature weights, and
historical style targets are provisioned with pinned SHA-256 hashes. See the
[compatibility audit](docs/ORIGINAL_VS_V2.md) for differences from the original
TensorFlow branches and the [validation guide](docs/VALIDATION.md) for tested
scope.

---

## TNST: transport-based smoke stylization

### Semantic structure

![Source, net and flower semantic selections](docs/media/tnst-semantic.png)

Encourage structures selected by a neural feature channel. Source, `net`, and
`flower` share the same final Mitsuba render scene.

### Image styles

| Fire reference | TNST result |
| --- | --- |
| <img src="https://raw.githubusercontent.com/byungsook/neural-flow-style/b07735e8c51fb92918969143cdf94f86ae374626/data/image/fire.png" alt="Original fire reference image" width="320"> | ![TNST result using the original fire reference](docs/media/tnst-fire.png) |

Match a style image's feature statistics. Both TNST and LNST use the exact
[original fire target](https://github.com/byungsook/neural-flow-style/blob/b07735e8c51fb92918969143cdf94f86ae374626/data/image/fire.png);
scene lighting provides the final smoke colors.

### Flow representation

![Source, gradient potential and curl potential results](docs/media/tnst-flow.png)

Transport density using a gradient potential (`net`) or divergence-free curl
potential (`net_str`) while keeping the semantic target and final scene fixed.

### Temporal stylization

![Full 120-frame source and temporally stylized smoke sequence](docs/media/tnst-sequence.gif)

This `fire_seq` example optimizes all 120 frames with temporal window 9. Source
is left; stylized result is right. Both use the agreed front orthographic camera
and native 2:3 aspect, matching the LNST smoke sequence and still galleries.
[Camera and frame readback](docs/media/tnst-smoke-sequence-manifest.json).

### Optimizer and final rendering

Choose Torch, Mitsuba full optimization, or Torch followed by Mitsuba
fine-tuning. Final rendering is a separate option, and Mitsuba optimization and
final rendering share the same selected scene and camera.
[The TNST guide](docs/TNST.md) covers all 18 recipes, Torch profiles, scene
generation, and Mitsuba rendering; the
[complete still galleries](#all-single-frame-recipes) at the end show every TNST
recipe and every original LNST smoke preset. [Media provenance](docs/media/README.md).

---

## LNST: Lagrangian smoke, chocolate and liquids

![Full 120-frame particle-smoke sequence: source and density stylization](docs/media/lnst-smoke-sequence.gif)

Particle smoke carries density controls by stable ID, including newly seeded
particles. This `smokegun-fire` sequence optimizes all 120 frames with the
original fire target and ID-aligned Gaussian temporal updates under the same
front orthographic Mitsuba rig as TNST.

### Chocolate: particle positions

![Full 120-frame chocolate sequence: source and Torch position stylization](docs/media/lnst-chocolate-sequence.gif)

Chocolate uses the original ring target and a Torch silhouette objective. The
simulation converts the historical viscosity into the modern solver's units with
tighter time-step and viscosity-solve tolerances to reduce sheet breakup.

![Chocolate frame 79: Torch silhouette and Mitsuba studio surface; source above, stylized below, ring details at the bottom](docs/media/lnst-chocolate-render-comparison.png)

The glossy Mitsuba surface uses a finite yellow light from the right and a white
overhead softbox, sharing the full-scene camera, material, obstacle, and floor.
Compare with [the paper's Figure 13](https://arxiv.org/pdf/2005.00803#page=8) and
[the author's video](https://www.youtube.com/watch?v=WPmUsIVf3-4).

![Full 120-frame Mitsuba chocolate animation: source and stylized result](docs/media/lnst-chocolate-studio-sequence.gif)

All 120 actual source/result pairs rendered in the same Mitsuba studio.
[Source accuracy and rendering options](docs/LNST.md#chocolate-source-accuracy-audit).

### 2D dam break: particle colors

| Wave reference | 2D dam break · all 200 frames |
| --- | --- |
| <img src="docs/media/wave-reference.png" alt="The Great Wave style reference" width="200"> | ![Full 200-frame 2D dam-break sequence: source and Torch color stylization](docs/media/lnst-dambreak2d-sequence.gif) |

The color recipe uses VGG19 and the Great Wave artwork across all 200 frames of
a package-generated SPlisHSPlasH simulation; motion stays fixed while only
particle colors change. [Commands and scope](docs/LNST.md).

### Chocolate source: lava appearance (adaptation)

| Lava reference | Source chocolate → lava · all 120 frames |
| --- | --- |
| <img src="src/neural_flow_style/resources/styles/lava-v1.png" alt="Generated lava style reference" width="200"> | ![Full 120-frame chocolate sequence: fixed source motion and lava appearance](docs/media/lnst-chocolate-lava-sequence.gif) |

An LNST appearance adaptation optimizing an independent dark-to-orange palette
control per particle while keeping source chocolate motion fixed (120 Torch + 10
Mitsuba refinement steps per frame, direct `sdfgrid` intersection).
[Frame-79 comparison](docs/media/lnst-chocolate-lava-comparison.png) ·
[Commands and tested scope](docs/LNST.md#lava-appearance-on-the-chocolate-source).

### 3D dam break: Great Wave foam coverage (adaptation)

![Great Wave surface coverage on transparent water](docs/media/lnst-dambreak3d-foam.png)

| Wave reference | 3D dam break · all 120 frames |
| --- | --- |
| <img src="docs/media/wave-reference.png" alt="The same Great Wave reference used for the 2D dam break" width="200"> | ![Full 120-frame 3D dam break: transparent water and learned surface foam](docs/media/lnst-dambreak3d-foam-sequence.gif) |

Optimizes whitecap surface coverage on transparent water across all 120 frames
from a 64³ FLIP source reconstructed on a 128³ surface, rendered in Mitsuba
`volpath`. [Commands and scope](docs/LNST.md#3d-dam-break-with-the-great-wave).

---

## ENST: real-time volumetric stylization

> **Independent paper reproduction (unofficial):** Unlike TNST and LNST (whose
> original author implementations live on this repository's `tnst` and `lnst`
> branches), ENST ([Aurand et al., SIGGRAPH Asia 2022](https://studios.disneyresearch.com/2022/11/30/efficient-neural-style-transfer-for-volumetric-simulations/),
> Disney Research Studios) has no official public code release. This PyTorch +
> Mitsuba 3 implementation is an independent reproduction from the paper—not
> official author code—using local Mantaflow and public OpenVDB smoke scenes.

ENST replaces per-frame iterative optimization with a 9-convolution 3D
encoder-decoder (`ENSTNetwork`) trained for a target artwork and pattern scale.
At inference it processes a 3D smoke grid in **19–90 ms/frame** on an NVIDIA
L40—producing one 3D volume that renders consistently across novel viewpoints
and unseen fluid simulations.

### Figure 11: four learned styles in production Mitsuba scattering

![ENST Figure 11 four-style Mitsuba volpath gallery on unseen Puff006 at 0 and +15 degrees](docs/media/enst-gallery/fig11-hero-gallery.png)

All five columns render the same unseen `Puff006` volume in Mitsuba 3.9 `volpath`
at `640×960 / 2,048 spp` from both `0°` (front) and `+15°` (orbit), matching the
shared front-volume lighting rig:

| Style | Control mode | Training recipe | L40 inference | Highlight |
| --- | --- | --- | ---: | --- |
| **Blue Strokes** | Density (`0.1–3.0`, `atan`) | 3-camera Houdini `SmokePlume/8`, `200px` | **18.6 ms/frame** | Reproduces bold discrete dabs across the dense core; beats single-view Direct off-axis |
| **Fire625** | Displacement (`smooth`, 4 cells) | Rotating-input `625px` Fire artwork | **90.2 ms/frame** | **472.4×** faster than matched per-frame Direct (`42.6 s/frame`); verified 120-frame jet |
| **Starry Night** | Displacement (`smooth`, 4 cells) | 3-camera Houdini `SmokePlume/8`, `233px` | **23.4 ms/frame** | Isotropic 3D swirls (`z/y/x = 32/33/35%`); beats `Direct-8` at every off-axis angle |
| **Foam210 / 1050** | Density (`0.5–2.0`, `atan`) | Independent `210px` & `1050px` targets | **~20 ms/frame** | Crisp cellular foam cavities with clean artist scale control |

### Multi-view 3D consistency vs. per-frame Direct optimization

![Multi-view Mitsuba comparison: Blue Wide-Dens CNN vs Blue Direct-20 and Starry Disp CNN vs Starry Direct-8 at 0 and +15 degrees](docs/media/enst-gallery/fig11-multiview-vs-direct.png)

Per-frame single-view Direct optimization (`Blue Direct-20`) achieves high
contrast at `0°` by carving depth-aligned tunnels that shatter into horizontal
streaks when the camera orbits to `+15°`. Multi-camera 3D CNN training
(`Blue Wide-Dens CNN` and `Starry Disp CNN`) learns isotropic 3D volumetric
structure that stays sharp across viewpoints while executing orders of magnitude
faster.

### Artist scale control & reproducibility

![Fine Foam 210px vs Broad Foam 1050px production Mitsuba comparison on moving puff](docs/media/enst-gallery/foam-scale-control.png)

![Fire 256px vs Fire 625px vs Independent Fire 625px matched Mitsuba studio on Jet72](docs/media/enst-gallery/fire625-scale-transfer.png)

Resizing the reference artwork before Gram extraction controls the learned 3D
feature scale directly—from fine bubbles (`210px`) to broad cavities (`1050px`)
on Foam, and from tight curls (`256px`) to bold sweeping flames (`625px`) on
Fire—and reproduces consistently across independent training runs.

### Cross-scene transfer: Dark Matter (Figures 6 & 8)

![Dark Matter 512px CNN transferred zero-shot to unseen Jet106 in Mitsuba volpath](docs/media/enst-gallery/dark-matter-jet106.png)

Trained on varied Houdini billowy plume patches (`512px` Dark Matter target,
12,000 steps), the feed-forward CNN transfers fine filamentary tendrils zero-shot
to the unseen Mantaflow `Jet106` simulation in production Mitsuba scattering.

### Grid vs. particle density optimization (Figure 4)

![90-frame billowy comparison of ENST grid density fit vs LNST particle density fit](docs/media/enst-gallery/figure4-grid-vs-particle.gif)

Matched 90-frame `64×96×64` billowy comparison: direct ENST grid optimization
completed in **2 min 0 s**, compared with **7 min 52 s** for LNST particle
density optimization plus **4 min 26 s** of separate particle resampling.

### Omniview multi-camera VNST (SIGGRAPH 2024 Talks)

![Single-camera VNST vs 8-camera Omniview VNST across 0, +45, +90, and +180 degrees in Mitsuba 3 volpath](docs/media/enst-gallery/omniview-vnst-comparison.png)

Adding an 8-camera omniview ring (`--omniview 8`, `0°..315°`, Tollec & Navarro,
SIGGRAPH 2024 Talks) to ENST direct optimization (`nfs enst fit-views`) and
3D CNN training (`nfs enst fig11-train`) replaces view-dependent single-camera
extrusions with 360°-consistent 3D structure reusable across arbitrary camera
angles. [ENST guide & reproduction](docs/ENST.md) ·
[Media manifest](docs/media/enst-gallery-manifest.json).

---

## VNCA: volumetric neural cellular automata

> **Independent paper reproduction (unofficial):** VNCA
> ([Wang et al., EPFL, BMVC 2025](https://bmvc2025.bmva.org/proceedings/18/);
> preprint [arXiv:2502.09631](https://arxiv.org/abs/2502.09631))
> has no official public code release. This PyTorch + Mitsuba 3 implementation
> is an independent reproduction from the paper—not official author code—using
> the repository's pinned `ENSTVGG19` backbone and differentiable Lucas-Kanade
> optical flow supervision.

![High-resolution native 128x192x128 VNCA Starry Night showcase and 200x300x200 zero-shot Bunny transfer in Mitsuba 3 volpath](docs/media/vnca-gallery/vnca-starry-hires128.png)

VNCA trains a compact 3D Neural Cellular Automaton (27-point 4th-order isotropic
Laplacian + 3D Sobel perception, zero-initialized `1×1×1` MLP, per-step
gradient checkpointing and `bfloat16` autocast) on a **single smoke frame** and
synthesizes **both 3D RGB appearance and density residuals** via local 3D
updates—rendered here in production Mitsuba 3.9 `volpath` (`640×960 / 256 spp`)
using heterogeneous `density.vol` and `albedo.vol` grids. Trained once on
`128×192×128` frame 45 (`17 min 22 s`, `11.8 GiB` VRAM on L40), it rolls out
unseen `128×192×128` frames in **`162 ms/frame`** (~6.2 FPS) and transfers
zero-shot onto an unseen `200×300×200` (`12M`-voxel) Bunny smoke simulation in
**`3.99 s`** without retraining. [VNCA guide & reproduction](docs/VNCA.md) ·
[Media manifest](docs/media/vnca-gallery-manifest.json).

---

## Performance summary

Recorded timings on an **NVIDIA L40** (Torch 2.8.0+cu128; optimizer/inference
time excluding simulation and final Mitsuba rendering):

| Method & example | Frames | Configuration | Elapsed / per-frame time |
| --- | ---: | --- | ---: |
| **TNST** `fire_seq` | 120 | 2 octaves × 20 updates, 9 views, temporal window 9 | 2 h 19 min (~69.5 s/frame) |
| **LNST** `smokegun-fire` | 120 | 1 octave × 20 updates, particle density (excl. resampling) | 15 min 19 s (~7.7 s/frame) |
| **ENST Direct** (Fire625) | 1 | Per-frame multi-octave direct displacement fit (`Puff006`) | 42.608 s/frame |
| **ENST CNN** (Fire625) | 1 | Feed-forward 3D CNN (`Puff006`, **472.4×** vs Direct) | **90.2 ms/frame** |
| **ENST CNN** (Starry Disp) | 1 | Feed-forward smooth displacement CNN (`Puff006`, `128³`) | **23.4 ms/frame** |
| **ENST CNN** (Blue Wide-Dens) | 1 | Feed-forward wide-density CNN (`Puff006`, `128³`) | **18.6 ms/frame** |
| **Omniview VNST** (8-cam Direct) | 1 | 8-camera `0°..315°` RK2 displacement (`128×192×128`, 25+25 steps) | 214.6 s/frame |
| **VNCA** (Starry Night, native) | 20 | Single-frame trained 3D NCA rollout (`128×192×128`, 8 steps/frame) | **162 ms/frame** |

Objectives, resolutions, and budgets differ across papers; these measurements
document actual local L40 runtime rather than an identical-objective ranking.
[Detailed timings, memory, and evidence](docs/PERFORMANCE.md).

---

## Quick start

The qualified environment is Linux x86_64 with `uv`, user-systemd, and cgroup
v2; CUDA workflows require an NVIDIA GPU/driver. Dependencies are pinned in
`pyproject.toml`, `uv.lock`, and `.python-version`.

```bash
uv sync --locked
uv run --locked nfs info
uv run --locked nfs assets prepare
uv run --locked nfs test --execute --output outputs/core-tests
```

### TNST (grid smoke)

```bash
INPUTS=(--cache outputs/smoke-cache --model work/assets/model \
        --checks outputs/transport-checks/report.json)
uv run --locked nfs stylize net "${INPUTS[@]}" --output outputs/net

# Optional Mitsuba differentiable fine-tuning / full optimization + final render
uv run --locked nfs runtime prepare mitsuba --execute
uv run --locked nfs stylize net "${INPUTS[@]}" \
  --optimizer mitsuba-finetune --render mitsuba --output outputs/net-fine
```

### LNST (particle smoke, chocolate, liquids)

```bash
uv run --locked nfs lnst recipes
uv run --locked nfs lnst run smokegun-fire \
  --cache outputs/lnst-smoke-cache --model work/assets/model \
  --output outputs/lnst-fire
```

### ENST & Omniview VNST (direct optimization & feed-forward 3D CNN)

```bash
uv run --locked nfs enst weights --output work/assets/enst-vgg19
uv run --locked nfs enst fig11-train --help
uv run --locked nfs enst fit-views --omniview 8 --help
uv run --locked nfs enst infer --help
```

### VNCA (3D Neural Cellular Automata)

```bash
uv run --locked nfs vnca train --help
uv run --locked nfs vnca infer --help
uv run --locked nfs vnca render --help
```

See the [TNST guide](docs/TNST.md), [LNST guide](docs/LNST.md),
[ENST guide](docs/ENST.md), and [VNCA guide](docs/VNCA.md) for full end-to-end
commands and asset preparation.

---

## Scope and guides

- **TNST**: 17 still recipes + 120-frame sequence on native `200×300×200` grids,
  Torch and optional Mitsuba differentiable optimization, production Mitsuba
  rendering.
- **LNST**: 12 smoke recipe families, 120-frame chocolate position stylization,
  200-frame 2D dam-break color stylization, particle resimulation, Inception and
  VGG19 features, classic Partio `.bgeo` import, plus 3D Great Wave foam and
  chocolate-to-lava appearance adaptations.
- **ENST & Omniview VNST**: Direct bounded displacement/density optimization
  with alternating EMA and 8-camera `--omniview` multi-perspective rings,
  differentiable perspective/orthographic absorption + background-excluding
  soft-CDF equalization, 9-conv 3D encoder-decoder CNN training & exact
  halo-tiled inference, and verified reproductions of Figures 4, 6/8, and 11.
- **VNCA**: Single-frame 3D Neural Cellular Automata with 27-point 4th-order
  isotropic Laplacian + 3D Sobel perception, dual RGB + grayscale STROTSS loss,
  differentiable Lucas-Kanade velocity supervision, native `128×192×128`
  checkpointed `bfloat16` training & rollout, `200×300×200` zero-shot geometry
  transfer, and heterogeneous `albedo.vol` + `density.vol` Mitsuba 3 `volpath`
  rendering.

Guides and documentation:

- **Paper guides**: [TNST](docs/TNST.md) · [LNST (incl. Lava)](docs/LNST.md) · [ENST (incl. Omniview VNST)](docs/ENST.md) · [VNCA](docs/VNCA.md)
- **Project**: [Compatibility audit (original vs v2)](docs/ORIGINAL_VS_V2.md) · [Validation & tested scope](docs/VALIDATION.md) · [Performance](docs/PERFORMANCE.md) · [Architecture & Python API](docs/ARCHITECTURE.md) · [Source & asset provenance](docs/PROVENANCE.md) · [Contributing](CONTRIBUTING.md)

---

## Papers and credits

Please cite the paper(s) corresponding to the method(s) you use (see
[CITATION.cff](CITATION.cff)):

- **TNST**: Byungsoo Kim, Vinicius C. Azevedo, Markus Gross, and Barbara Solenthaler, [Transport-Based Neural Style Transfer for Smoke Simulations](https://cgl.ethz.ch/publications/papers/paperKim19c.php), ACM Transactions on Graphics 38(6), SIGGRAPH Asia 2019. [DOI](https://doi.org/10.1145/3355089.3356560).
- **LNST**: Byungsoo Kim, Vinicius C. Azevedo, Markus Gross, and Barbara Solenthaler, [Lagrangian Neural Style Transfer for Fluids](https://cgl.ethz.ch/publications/papers/paperKim20a.php), ACM Transactions on Graphics 39(4), SIGGRAPH 2020.
- **ENST**: Joshua Aurand, Raphael Ortiz, Silvia Nauer, and Vinicius C. Azevedo, [Efficient Neural Style Transfer for Volumetric Simulations](https://studios.disneyresearch.com/2022/11/30/efficient-neural-style-transfer-for-volumetric-simulations/), ACM Transactions on Graphics 41(6), SIGGRAPH Asia 2022. [DOI](https://doi.org/10.1145/3550454.3555517). *(Independent unofficial reproduction from the paper; not affiliated with or released by the authors or Disney Research Studios.)*
- **Omniview VNST**: Marie Tollec and Mike Navarro, [Making Magic with 3D Volume Style Transfer](https://doi.org/10.1145/3641233.3664340), ACM SIGGRAPH 2024 Talks, Walt Disney Animation Studios. *(8-camera omniview preset built atop the ENST reproduction; independent unofficial implementation.)*
- **VNCA**: Dongqing Wang, Ehsan Pajouheshgar, Yitao Xu, Tong Zhang, and Sabine Süsstrunk, [Volumetric Temporal Texture for Smoke Stylization using Dynamic Radiance Fields](https://bmvc2025.bmva.org/proceedings/18/), BMVC 2025 (preprint *Volumetric Temporal Texture Synthesis for Smoke Stylization using Neural Cellular Automata*, [arXiv:2502.09631](https://arxiv.org/abs/2502.09631)). *(Independent unofficial reproduction from the paper; not affiliated with or released by the authors.)*

The historical TensorFlow implementations live on the original
[TNST](https://github.com/byungsook/neural-flow-style/tree/tnst) and
[LNST](https://github.com/byungsook/neural-flow-style/tree/lnst) branches.
The six shared style targets match the original files; the missing historical
`wave.jpeg` uses the [Met's public-domain reproduction](https://www.metmuseum.org/art/collection/search/45434)
of the same Great Wave artwork. [Asset provenance](docs/PROVENANCE.md).

---

## All single-frame recipes

Each image shows the optimized result rendered in Mitsuba `volpath`
(`640×960 / 2,048 spp`, shared front orthographic camera, lighting, material,
and exposure) on **frame 70 of the same smoke simulation**. Image-style
references sit in a separate margin below the result; semantic recipes identify
their feature channel. [Settings and provenance](docs/media/README.md).

### TNST: 17 recipes

| | | |
| --- | --- | --- |
| **net** · Channel 44<br>![TNST net: stylized result](docs/media/tnst-gallery/net-reference.png) | **square** · Channel 65<br>![TNST square: stylized result](docs/media/tnst-gallery/square-reference.png) | **cloud** · Channel 6<br>![TNST cloud: stylized result](docs/media/tnst-gallery/cloud-reference.png) |
| **flower** · Channel 16<br>![TNST flower: stylized result](docs/media/tnst-gallery/flower-reference.png) | **fluffy** · Channel 60<br>![TNST fluffy: stylized result](docs/media/tnst-gallery/fluffy-reference.png) | **ribbon** · Channel 38<br>![TNST ribbon: stylized result](docs/media/tnst-gallery/ribbon-reference.png) |
| **fire** · Original fire target<br>![TNST fire: stylized result](docs/media/tnst-gallery/fire-reference.png) | **volcano** · Original volcano target<br>![TNST volcano: stylized result](docs/media/tnst-gallery/volcano-reference.png) | **nude** · Original seated-nude target<br>![TNST nude: stylized result](docs/media/tnst-gallery/nude-reference.png) |
| **starry** · Original starry target<br>![TNST starry: stylized result](docs/media/tnst-gallery/starry-reference.png) | **stroke** · Original brush-stroke target<br>![TNST stroke: stylized result](docs/media/tnst-gallery/stroke-reference.png) | **spiral** · Original ring target<br>![TNST spiral: stylized result](docs/media/tnst-gallery/spiral-reference.png) |
| **net_a0.01** · Proxy extinction 0.01<br>![TNST net_a0.01: stylized result](docs/media/tnst-gallery/net-a0-01-reference.png) | **net_a1** · Proxy extinction 1<br>![TNST net_a1: stylized result](docs/media/tnst-gallery/net-a1-reference.png) | **net_str** · Curl potential<br>![TNST net_str: stylized result](docs/media/tnst-gallery/net-str-reference.png) |
| **net_right** · Right-side optimization views<br>![TNST net_right: stylized result](docs/media/tnst-gallery/net-right-reference.png) | **net_top** · Top optimization views<br>![TNST net_top: stylized result](docs/media/tnst-gallery/net-top-reference.png) |  |

The parameter presets change the Torch optimization proxy; final lighting and
camera stay fixed. `fire_seq` is the separate 120-frame sequence GIF above.

### LNST: 12 smoke recipes

These stills share the TNST gallery's straight-on orthographic camera and
original 2:3 aspect. Mitsuba supplies the final scattering and colored lighting.

| | | |
| --- | --- | --- |
| **net** · Channel 44<br>![LNST net: stylized result](docs/media/lnst-gallery/net-reference.png) | **square** · Channel 65<br>![LNST square: stylized result](docs/media/lnst-gallery/square-reference.png) | **cloud** · Channel 6<br>![LNST cloud: stylized result](docs/media/lnst-gallery/cloud-reference.png) |
| **flower** · Channel 16<br>![LNST flower: stylized result](docs/media/lnst-gallery/flower-reference.png) | **fluffy** · Channel 60<br>![LNST fluffy: stylized result](docs/media/lnst-gallery/fluffy-reference.png) | **ribbon** · Channel 38<br>![LNST ribbon: stylized result](docs/media/lnst-gallery/ribbon-reference.png) |
| **fire** · Original fire target<br>![LNST fire: stylized result](docs/media/lnst-gallery/fire-reference.png) | **volcano** · Original volcano target<br>![LNST volcano: stylized result](docs/media/lnst-gallery/volcano-reference.png) | **nude** · Original seated-nude target<br>![LNST nude: stylized result](docs/media/lnst-gallery/nude-reference.png) |
| **starry** · Original starry target<br>![LNST starry: stylized result](docs/media/lnst-gallery/starry-reference.png) | **stroke** · Original brush-stroke target<br>![LNST stroke: stylized result](docs/media/lnst-gallery/stroke-reference.png) | **spiral** · Original ring target<br>![LNST spiral: stylized result](docs/media/lnst-gallery/spiral-reference.png) |

These are the original twelve smoke recipe families using native particle
resimulation and Torch density controls. Chocolate, 2D dam break, 3D Wave foam,
and lava appearance are separate LNST scene examples in the [LNST guide](docs/LNST.md).
