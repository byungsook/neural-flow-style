# Architecture

The installed package is neural_flow_style, under src/. The nfs entry point
dispatches lazily so inspecting commands does not load Torch or Mitsuba. Worker
processes execute qualified modules with python -m. No flat-script import path
or compatibility shim is needed.

| Module | Responsibility |
| --- | --- |
| scenes | Authored styles/FLIP scene; bundled smoke generator and historical SPH scene adaptations |
| simulation | Provision Mantaflow; certify smoke/FLIP/SPH scenes and stream particle resimulation |
| data | Volume cache IO, source provenance and result export |
| particles | Stable-ID NPZ/Partio caches, ID-aligned temporal updates, cubic sampling, SPH and liquid surfaces |
| recipes | Resolve 18 TNST recipes and 16 LNST smoke, SPH and authored FLIP presets |
| features | Decode/export Inception5h and official VGG19 convolution weights; Torch networks and objectives |
| transport | Primitive sampling/advection and explicit numerical profiles |
| optimization | Torch and optional Mitsuba optimization, temporal updates and checkpoints |
| rendering | Shared Mitsuba scene export, renderer VJP, Torch previews and final rendering |
| workflows | Stage selection, full/fine/render orchestration and recipe suites |
| runtime | Linux cgroup process ownership and current run status |
| validation | Supported regression launcher and numerical certificates |
| diagnostics / presentation | Evidence readers, numerical diagnosis and review galleries |
| reproductions | Versioned experimental profiles with explicit data/objective choices and CPU-first numerical qualification |

Bundled resources contain recipes, renderer scenes, licensed source generator and
sampler, source notices and optional-runtime uv projects/locks. Paths come from
neural_flow_style.paths. User outputs resolve against the current workspace
(or NFS_WORKSPACE), never against installed site-packages. Resource lookup works
from an installed wheel outside a source checkout.

```text
bundled smoke generator → pinned C++ simulator → raw density/MAC velocity
  → validated cache → Torch features + transport/control optimization
  → optimized density → selected final Mitsuba scene
```

The default Torch renderer is an orthographic cumulative-transmittance proxy.
`nfs render-sequence` streams hash-bound scalar fields through the optional
Mitsuba adapter. One explicit scene and global density majorant cover every
field/frame, with temporary VOL storage and exact film readback. Its default
scene is the agreed front orthographic smoke camera; original optimizer
qualification stays with the producer, independently of renderer admission.
Optional full/fine optimization uses actual Mitsuba derivatives with PyTorch
features, losses and control fields. Final renders use ordinary volpath. Both
Mitsuba routes share camera, aspect ratio, medium, orientation and scene identity.

LNST uses a separate particle workflow. SPH fields feed either a Torch projection
or a closed tetrahedral liquid isosurface. The surface path uses Mitsuba
`prb_projective` for geometry/color derivatives and ordinary `path` for final
glossy rendering. Area-weighted normals, a 3D RGB texture and edge interpolation stay in the Torch
graph; topology classification is detached and remeshed each evaluation.
Particle attributes are carried by stable ID, including births and deaths. Shared
and per-frame controls, temporal smoothing/interpolation and atomic optimizer
recovery are separate from simulation. Optional SPH and TensorFlow weight export
have independent uv projects and locks; neither enters the root environment. See [LNST](LNST.md) for its input,
renderer and qualification contracts.

The fixed-motion surface-foam workflow is separate from moving-mesh LNST.
It carries scalar coverage with stable IDs, grouped by the initial simulation
cell, and calibrates a sparse SPH/smoothing/trilinear lookup at actual camera
first hits. Torch optimizes that coverage proxy; optional `prbvolpath` differentiates
the refractive-water/white-surface mixture. Ordinary `volpath` renders both source
and learned coverage on exactly the same geometry and rig. No separate secondary
particles or whitewater dynamics are generated.

Chocolate's separate final-display command accepts a tuned surface or direct
density volume. Its display-only smoothing/closure stays outside the optimizer's
surface contract. The volume option reuses the volume scene exporter with the
same physical camera and simulator context; it has no liquid meshing or qualified
optimization gradients.

The source-chocolate lava workflow carries one independent warm-palette
coordinate per particle. It reconstructs normalized SPH RGB while keeping the
native density fixed. A built-in Mitsuba `sdfgrid` intersects that density level
set without extracting a liquid mesh. A calibrated known-camera Torch proxy
is the default; optional `prb` optimizes actual reflected color, and ordinary
`path` produces final films with the same rig. This is a fixed-motion appearance
adaptation with no thermal emission. The full-sequence worker reuses the model,
optimizes every frame and carries independent controls by stable ID, with
spatial initialization for births and a temporal color penalty for survivors.
See [the lava section of the LNST guide](LNST.md#lava-appearance-on-the-chocolate-source).

Experimental ENST follow-up operators live in `optimization.enst`, with its
single-style encoder-decoder in `optimization.enst_network`. They reuse Torch
trilinear sampling and keep their direct displacement/density controls separate
from TNST potentials and LNST particle attributes. `rendering.enst` supplies
the perspective absorption proxy, `features.enst` the official PyTorch VGG19
stack, and `data.enst` the density-only patch stream and augmentation.
`optimization.enst_training` reuses atomic checkpoints with a bounded retention
policy. `optimization.enst_inference` stitches aligned controls before global
transport; `optimization.enst_direct` carries per-frame Adam state and alternating
EMA across octaves. Optional `optimization.enst_mitsuba` uses actual known-camera
density derivatives, while `rendering.enst_final` renders matched source/result
films. `simulation.enst` generates an independent obstacle jet using the existing
licensed generator. `diagnostics.enst` checks complete direct/network input
identities and compares native fields under a common style objective, optionally
with original-motion residuals. Experimental `nfs enst` stages stay separate from the
supported TNST/LNST catalog; [ENST](ENST.md) records their current gates.

The optional `reproductions.enst_density_gain_v1` consumes already exported,
hash-bound fields and applies one fixed density gain on CPU. It changes no
network weights or camera settings, preserves zero-density support and records
the new manifest separately. It changes the original scalar bound, so its
renderer needs an adequate common density majorant. This inference adaptation
is distinct from training and from adding source density back to a result.

Volumetric Neural Cellular Automata (**VNCA**) follow the same domain split:
`optimization.vnca_model` holds the 27-point 4th-order isotropic Laplacian,
3D Sobel perception filters, `VolumetricNCA` (with per-step gradient
checkpointing), and differentiable orthographic RGB + grayscale volume renderer;
`optimization.vnca_losses` provides the dual RGB/grayscale STROTSS relaxed-OT
and moment-matching objective (`ENSTVGG19` backbone) plus differentiable
Lucas-Kanade velocity supervision; `optimization.vnca` orchestrates single-frame
`bfloat16` training and real-time sequence rollout; `rendering.vnca_mitsuba`
exports heterogeneous `density.vol` + `albedo.vol` (`VOL\x03`) grids for
production Mitsuba 3 `volpath`; and `workflows.vnca` exposes strictly lazy
`nfs vnca train|infer|render` commands. Omniview VNST (`--omniview [COUNT]`)
reuses `optimization.enst_view_fit.omniview_poses` across both `nfs enst fit-views`
and `nfs enst fig11-train`. See [VNCA](VNCA.md) and [ENST](ENST.md).

## Python API

Use the same domain functions as the CLI, for example:

```python
from neural_flow_style.recipes.catalog import resolve_example
from neural_flow_style.data.cache import read_cache
from neural_flow_style.transport.profiles import TorchProfile

recipe = resolve_example("net")
profile = TorchProfile("torch-port-geometry-precision-v1")
```

The current CLI resolves a fixed recipe catalog; this API example does not
provide a general custom-recipe runner. See [the compatibility audit](ORIGINAL_VS_V2.md)
for original features that are not implemented in v2.

Optimization requires matching validation certificates and successful input
runs. The CLI handles ownership, stage receipts and failure preservation.
Numerical source changes require fresh certificates and checkpoints.
