# Source and asset provenance

The ENST follow-up is an independent first-party implementation from
[Aurand et al. (2022)](https://doi.org/10.1145/3550454.3555517), reusing the
package's Torch sampling operations, extended with an optional multi-view
`--omniview` camera-ring preset inspired by **Omniview VNST**
([Tollec & Navarro, SIGGRAPH 2024 Talks](https://doi.org/10.1145/3641233.3664340)).
Its [implementation notes](ENST.md) record paper components and unspecified
choices. No author implementation, trained model, third-party source or paper
PDF is bundled.
Its provisioned feature dependency is the official TorchVision VGG19
ImageNet-1K V1 checkpoint, checked against its full SHA256 and extracted locally.
The [upstream model](https://github.com/pytorch/vision/blob/v0.23.0/torchvision/models/vgg.py)
and [license](https://github.com/pytorch/vision/blob/v0.23.0/LICENSE) were reviewed;
weights and upstream source are not redistributed. The feature/renderer/training
modules are first-party implementations, with unspecified choices documented.

The **VNCA** module is an independent first-party PyTorch reproduction of
[Wang et al. (BMVC 2025)](https://bmvc2025.bmva.org/proceedings/18/)
([arXiv:2502.09631](https://arxiv.org/abs/2502.09631)), reusing the same
pinned VGG19 backbone for dual RGB + grayscale STROTSS supervision and
Mitsuba 3 `volpath` for final heterogeneous-volume rendering. Its
[implementation notes](VNCA.md) document the 27-point 4th-order isotropic
Laplacian (O'Reilly & Beck, 2006), 3D Sobel perception, and architectural
choices. No author implementation or pretrained weights are bundled.

The historical TNST source is pinned to
[b07735e8c51fb92918969143cdf94f86ae374626](https://github.com/byungsook/neural-flow-style/tree/b07735e8c51fb92918969143cdf94f86ae374626).
Its MIT license and 2019 Byungsoo Kim notice are retained. Torch implementations,
modern numerical profiles and renderer integrations are explicit adaptations.

The smoke_gun.py generator is bundled byte-for-byte from that revision.
The adapted Poisson sampler is also bundled with both the neural-flow-style
notice and the upstream [Christian Hill MIT notice](https://github.com/scipython/scipython-maths/blob/bc4bd5e7f307ccdf0d7e5aef63f925b9c20d3076/LICENSE).
Complete notices live in package resources/licenses/. A packaged manifest binds
the generator, sampler, recipe catalog and notices by SHA256.
The historical recipe/default audit established all 18 recipes before bundling;
normal execution verifies packaged identities rather than cloning historical
framework source. Those identities do not constitute runtime reproduction.

LNST operators and objectives are adapted from the public
[7c7ac504 revision](https://github.com/byungsook/neural-flow-style/tree/7c7ac504474621685577ea43b8b805f22809ef3a).
The complete 2020 ETH Zurich/Byungsoo Kim MIT notice and the 2018 Eldar
Insafutdinov MIT notice from the particle operators are retained. The packaged
`lnst-source-v1.json` records upstream file identities and adaptation choices.
The FLIP liquid scene and tetrahedral surfacing are authored additions. No
unreleased source, solver binary or model data is bundled. Historical artwork
is provisioned separately; curated reference margins are described below.
Original TensorFlow execution is not part of this qualification.

The classic BGEO reader follows the public Disney/Walt Disney Animation Studios
[Partio format implementation](https://github.com/wdas/partio/blob/main/src/lib/io/BGEO.cpp);
its BSD notice is retained. External file import does not certify simulation.
SPlisHSPlasH 2.16.1 is provisioned as a separately locked dependency. Two small
[MIT-licensed emitter meshes](https://github.com/InteractiveComputerGraphics/SPlisHSPlasH/tree/2.16.1/data/emitter_boundary)
are bundled with their hashes and notice to supply resources omitted by the
wheel. They are redirected before the solver initializes boundaries; the
installed runtime is not modified. The scene schema and viscosity implementation
are adaptations, not original-binary equivalence.

Official TF-Slim VGG19 convolution data is exported by an isolated, pinned
TensorFlow reader and used by Torch with average pooling and LNST RGB means.
Checkpoint/archive hashes are checked; the classifier and model weights remain
outside the package. This does not install TensorFlow in the default runtime or
reproduce historical TensorFlow 1 execution.

Mantaflow is provisioned at its public pinned revision, with an audited
binding-only compatibility fix. The solver is not vendored. Build/generation
receipts bind compiler, binary, source, dependencies and raw simulation arrays.

Chocolate converts the original dynamic viscosity of 5,000 to a kinematic
coefficient of 5 at rest density 1,000, for both fluid and boundary terms.
The older [Weiler implementation](https://github.com/InteractiveComputerGraphics/SPlisHSPlasH/blob/ee26ef34e504191125997fc343aa2b05743c8891/SPlisHSPlasH/Viscosity/Viscosity_Weiler2018.cpp)
uses the dynamic coefficient directly; the
[pinned modern implementation](https://github.com/InteractiveComputerGraphics/SPlisHSPlasH/blob/6bff55a6eaf14083d34650f22a268ce156b62b54/SPlisHSPlasH/Viscosity/Viscosity_Weiler2018.cpp)
multiplies its kinematic parameter by rest density. Copying 5,000 into the modern
parameter made those viscosity terms 1,000 times stronger. Generation now
verifies the coefficients loaded by the running solver. The original simulator
binary remains unverified.

Official Inception5h model data is downloaded, hash-verified and decoded without
a TensorFlow installation. Weights are not committed or included in wheels.
Default TNST and LNST style recipes provision the exact six shared images from
`tnst/data/image` at the pinned original revision: fire, volcano, seated-nude,
starry, blue_strokes and pattern1. Their SHA256 hashes also match the original
LNST branch. `nfs assets styles` fetches them into ignored `work/style-assets`;
`nfs assets prepare` also prepares those targets. Missing or modified assets
raise an error; there is no procedural fallback. Full historical training images
are not bundled in Git or distributions. Requested small reference thumbnails
appear in a separate margin below the curated README results, with their original URLs,
hashes and exact composition recorded in
[the reference-margin manifest](media/style-insets-manifest.json). Artwork retains its own
rights; the code license is not an artwork license.
User images remain selectable and retain their content hashes.

The original LNST sequence command references `wave.jpeg`, which is absent from
both pinned branches. The blue/white artwork visible in its
[dam-break reference](https://github.com/byungsook/neural-flow-style/blob/lnst/asset/dambreak2d_seq.png)
is Hokusai’s Great Wave. The `dambreak2d` default provisions the
[Met’s public-domain reproduction](https://www.metmuseum.org/art/collection/search/45434)
with a separate URL and hash. Its curated thumbnail is shown beside both
the 2D and 3D dam-break sequences; [the reference manifest](media/wave-reference-manifest.json)
binds that same optimization asset and the museum public-domain metadata.
This matches the artwork, not an unavailable
original file. Chocolate uses the original `pattern1.png` ring pattern.
The authored procedural-texture helper remains an explicit utility.

The source-chocolate lava trial uses a new reference generated with the built-in
image-generation tool. The selected 512² PNG is bundled as a package resource;
its [manifest](../src/neural_flow_style/resources/styles/lava-v1.json) records
the prompt, original-generation hash and selected-asset hash. It is an authored
addition, not a paper reference or a copy of the linked stock photograph.

The optional renderer uses Mitsuba 3.9.0 / Dr.Jit 1.4.0. A pinned CUDA PRB repair
is generated under ignored outputs from the installed integrator with SHA256
f95ad70340c6128cc51f7cbafbff359e791aec4b0d43c949de512260d6486b42.
The generated derivative retains the complete installed
[Mitsuba license](https://github.com/mitsuba-renderer/mitsuba3/blob/v3.9.0/LICENSE);
the installed package is not modified. Other dependencies retain their
distribution licenses.
LNST liquid uses the unmodified installed `prb_projective` integrator; the TNST
volume-specific PRB repair is not used for the liquid surface.
Fixed-density lava color optimization uses the unmodified installed `prb`
integrator and built-in `sdfgrid`/`gridvolume` plugins. No renderer source is
vendored for that experiment.

Curated README illustrations are generated from the v2 workflow. Their inputs,
render settings and display conversion are recorded in [the media guide](media/README.md).
Full numerical results, environments, weights and caches remain outside Git.
