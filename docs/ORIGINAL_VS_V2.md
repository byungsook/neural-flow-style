# Compatibility audit: original repository and v2

Audited on 2026-10-02 against the original
[TNST branch at b07735e8](https://github.com/byungsook/neural-flow-style/tree/b07735e8c51fb92918969143cdf94f86ae374626)
and [LNST branch at 7c7ac504](https://github.com/byungsook/neural-flow-style/tree/7c7ac504474621685577ea43b8b805f22809ef3a).
The comparison uses pinned source and current v2 commands, resources and measured
reports. The original TensorFlow environments were not executed during this audit.

**This package is not a feature-complete replacement for the original repository.**
It includes the TNST smoke recipes and original LNST example families through
Torch and modern solver adaptations, with a new
3D liquid surface-rendering experiment. Historical runtime equivalence and several specialized control paths remain
outside the supported scope. The six shared style images are now provisioned
from the original files with hashes; the missing wave file uses a museum
reproduction of the same artwork.

## Functional gaps

| Area | Original capability | Current v2 | Practical gap |
| --- | --- | --- | --- |
| LNST | Particle stylization in 2D/3D, liquid/color workflows, smoke particle resimulation; Inception/VGG19 and Partio/SPlisHSPlash inputs | Torch SPH; stable-ID NPZ/classic BGEO inputs; position/density/color controls; Inception/VGG19; smoke resimulation, SPH scenes, auxiliary objectives and recovery; optional Mitsuba liquid surfaces | Modern solver and Torch adaptations require new commands; no original TensorFlow/binary equivalence, legacy d_low filter or configurable LNST view sampler |
| TNST configuration | Command-line controls for frame range, scale, viewpoints, objectives, iterations, learning rates and field settings | 18 fixed recipes plus a style-image override and execution/renderer options | No supported custom recipe configuration; editing bundled resources changes their identity |
| User volume sizes | Original runner reads NPZ volume shapes and exposes scaling controls | Full catalog optimization requires native 200×300×200 data; imports can hold other shapes for diagnostics | Arbitrary-resolution artist simulations cannot use the complete CLI workflow |
| TNST content objectives | Semantic, image-content and classification/top-k targets | Selected semantic channels and image-style Gram objectives | TNST image-content, top-k and channel-zero paths remain absent |
| LNST content/objective controls | Semantic/content image, Gram, histogram, TV, pressure and density losses | Content-image and channel-zero objectives; combined loss weights, occupancy/reference masks and detached histogram CDF targets | No classification/top-k path; histogram currently uses style endpoints rather than independent historical histogram layers |
| Field representation | Potential fields and code paths for direct density/velocity optimization | Potential-field catalog recipes, including divergence/curl mixtures | Direct density/velocity modes are not exposed or implemented by the catalog runner |
| RGBA style input | Alpha is resized and applied to target feature maps before Gram matching | TNST RGB conversion; LNST premultiplied RGBA and output/reference occupancy masks | Historical separate feature-alpha masking is not reproduced |
| Scenes and style assets | TNST smoke generator; LNST smoke/chocolate/dambreak scenes; historical artwork | Bundled smoke generator; original SPH scene parameter adaptations, authored FLIP; shared provisioned original style files; TNST/LNST user images | Solver/material and resimulation adaptations; source artwork is provisioned outside the package, and the missing wave file uses the same museum artwork |
| Platforms | Original READMEs report Windows support; TNST also reports Ubuntu 16.04 | Linux x86_64, uv, user-systemd/cgroup v2; qualified CUDA host is L40 | Windows/macOS and other hardware are not qualified |

The original control paths are visible in
[styler.py](https://github.com/byungsook/neural-flow-style/blob/b07735e8c51fb92918969143cdf94f86ae374626/styler.py).
V2 restrictions are explicit in the
[common command](../src/neural_flow_style/workflows/stylize.py),
[catalog runner](../src/neural_flow_style/optimization/torch.py),
[feature objectives](../src/neural_flow_style/features/inception.py) and
[style loader](../src/neural_flow_style/scenes/styles.py).
LNST's inputs and workflow definitions remain in its
[config](https://github.com/byungsook/neural-flow-style/blob/7c7ac504474621685577ea43b8b805f22809ef3a/config.py)
and [original README](https://github.com/byungsook/neural-flow-style/blob/7c7ac504474621685577ea43b8b805f22809ef3a/README.md).
These are source-level capability findings, not claims that each historical path
has been verified on a current machine.

## What v2 retains and adds

The catalog retains the original TNST recipe/default definitions, potential-based
transport, semantic/image-style objectives, multiscale optimization and a Torch
sequence recipe. The licensed smoke generator and Poisson sampler are bundled;
normal setup and generation require no original-repository checkout. Mantaflow
and official feature data are separately provisioned and verified.

V2 adds an installable domain package, uv dependency locks, a common CLI, source
and data provenance, validation certificates, checkpoint recovery and process
ownership. Optional Mitsuba full optimization, fine-tuning and scattering
rendering are additions; they were not part of the original TNST command.
Known-camera Mitsuba optimization uses one view. Torch retains the original
recipe view sampling, and its absorption proxy differs from a scattering render.

The [LNST workflow](LNST.md) extends this structure with particle reconstruction
and shared or per-frame stable-ID attributes, including births/deaths and
ID-aligned temporal smoothing/interpolation. Its new 3D liquid path extracts a differentiable
surface and uses Mitsuba's projective integrator for position/color derivatives.
This is separate from the original paper's renderer and does not imply original
TensorFlow or SPlisHSPlasH equivalence. VGG19 convolution endpoints have an
independent TensorFlow 2 oracle. LNST recovery binds controls, optimizer state,
IDs, source, model, inputs and certificate; a partial run cannot be final-rendered.

## Numerical and verification gaps

| Topic | Current evidence | Remaining limitation |
| --- | --- | --- |
| Numerical equivalence | Operator tests and explicit profiles; default uses float64 camera geometry with field arithmetic in its input dtype | No bitwise equivalence to the original TensorFlow runtime or paper images |
| Catalog coverage | 627 passing unit tests across TNST, LNST, ENST, Omniview VNST, and VNCA (`OK` on L40 CUDA host; CUDA-only tests skipped on CPU-only), 36 CUDA directions spanning 18 TNST recipes, all 17 TNST still runs, all 12 LNST smoke presets, verified ENST Figures 4, 6/8, and 11 + Omniview VNST reproductions, and native `128×192×128` VNCA training/inference | Bounded derivative checks and native optimization are distinct; original TensorFlow runtime/image equivalence is unverified |
| Native execution | Full smoke/SPH generation, single-frame catalog runs and TNST/LNST smoke, chocolate and 2D sequences; see validation | The complete still galleries record all 17 TNST and 12 LNST smoke runs separately; measured settings differ from the historical runtime |
| Recovery | TNST installed-wheel continuation and LNST CPU/VGG19 continuation match exactly | LNST CUDA resume differs by 1.03% attribute relative L2; an uninterrupted repeat differs by 0.93%. TNST Mitsuba continuation differs by 5.24% density relative L2 |
| Optional rendering | 4 TNST, 5 liquid, 4 volume and 4 chocolate-studio CUDA renderer tests; camera-framing checks, scattering galleries, FLIP masters and a full 120-frame chocolate studio animation with independent readback | Chocolate has selectable display-only smoothing/closure or direct translucent density rendering; its optimization boundary handling, clear-liquid derivatives, universal gradient accuracy and artistic acceptance are unqualified |
| Performance | Local L40 timings are recorded | No matched benchmark against the original GTX 1080 runtime |

[Validation](VALIDATION.md) contains the exact renderer, configuration and measured
scope. [The roadmap](PLAN.md) prioritizes the remaining compatibility work.
The original [TNST](https://github.com/byungsook/neural-flow-style/tree/tnst) and
[LNST](https://github.com/byungsook/neural-flow-style/tree/lnst) implementations
remain the references for their respective papers and legacy workflows.
