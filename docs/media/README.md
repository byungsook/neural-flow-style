# README media

`docs/media/` stores only the curated final figures, full animations, and
provenance manifests embedded in [`README.md`](../../README.md) across all
methods (**TNST**, **LNST**, **ENST / Omniview VNST**, and **VNCA**). Bulk
simulations, optimizer states, linear EXR masters, and intermediate diagnostics
remain outside Git under ignored `outputs/`.

## Directory layout

| Location | Contents | Provenance manifest |
| --- | --- | --- |
| `tnst-gallery/` | All 17 single-frame TNST recipes (`640×960 / 2,048 spp`, front orthographic Mitsuba `volpath`) | [`tnst-gallery-manifest.json`](tnst-gallery-manifest.json) · [`style-insets-manifest.json`](style-insets-manifest.json) |
| `lnst-gallery/` | All 12 single-frame LNST smoke recipes (`640×960 / 2,048 spp`, matched camera/lighting with TNST) | [`lnst-gallery-manifest.json`](lnst-gallery-manifest.json) · [`smoke-comparison-manifest.json`](smoke-comparison-manifest.json) |
| `enst-gallery/` | Curated self-rendered production Mitsuba `volpath` ENST & Omniview VNST showcase plates and Figure 4 animation | [`enst-gallery-manifest.json`](enst-gallery-manifest.json) · [`enst-method-comparison-manifest.json`](enst-method-comparison-manifest.json) · [`vnca-gallery-manifest.json`](vnca-gallery-manifest.json) |
| `vnca-gallery/` | Final native `128×192×128` + `200×300×200` heterogeneous RGB + density VNCA Mitsuba `volpath` showcase (`640×960 / 256 spp`) | [`vnca-gallery-manifest.json`](vnca-gallery-manifest.json) |
| Top-level featured assets | Featured TNST/LNST comparison stills, full 120-/200-frame animations, and the shared Great Wave thumbnail | [`manifest.json`](manifest.json) · [`tnst-smoke-sequence-manifest.json`](tnst-smoke-sequence-manifest.json) · [`lnst-smoke-sequence-manifest.json`](lnst-smoke-sequence-manifest.json) · [`lnst-native-examples-manifest.json`](lnst-native-examples-manifest.json) |

## TNST & LNST shared smoke galleries

Both complete still galleries render **frame 70 of the same native
`200×300×200` Eulerian simulation** under `smoke-front-volume-v1.json` (front
orthographic, 2:3 aspect, `-0.3 EV` exposure, Mitsuba 3.9.0 / DrJit 1.4.0
`cuda_ad_rgb`, ordinary `volpath`, `640×960 / 2,048 spp`). LNST converts the
shared Eulerian flow into 759,136 stable-ID particles (`frame-70` density MSE
`0.0003122`) rather than running a different simulation. Each gallery tile is
resized with Lanczos to `320×480` with a separate `96px` bottom margin
(`320×576` total) showing the exact reference thumbnail or channel label without
covering smoke pixels.

The introductory TNST feature figures (`tnst-semantic.png`, `tnst-fire.png`,
`tnst-flow.png`) derive from these same front masters.

## Complete sequences (TNST & LNST)

| Asset | Frames | Summary |
| --- | ---: | --- |
| `tnst-sequence.gif` | 120 | Original fire, 2 octaves × 20 updates, temporal window 9 (`256×384 / 2,048 spp`) |
| `lnst-smoke-sequence.gif` | 120 | Original fire, 20 density steps, ID-aligned Gaussian temporal updates (`sigma=3`, matched camera with TNST) |
| `lnst-chocolate-sequence.gif` | 120 | Original ring, 20 position steps × 2 scales (`sigma=9`), Torch silhouette preview |
| `lnst-chocolate-studio-sequence.gif` | 120 | Paired Mitsuba studio surface films (`256² / 2,048 spp`) |
| `lnst-dambreak2d-sequence.gif` | 200 | Great Wave, VGG19 particle color, 100 steps × 3 scales (`512×1024`) |
| `lnst-chocolate-lava-sequence.gif` | 120 | Fixed chocolate motion, 120 Torch + 10 Mitsuba `prb` steps/frame (`512² / 2,048 spp` `sdfgrid`) |
| `lnst-dambreak3d-foam-sequence.gif` | 120 | Great Wave whitecap coverage on 64³ FLIP / 128³ water surface (`512² / 2,048 spp` `volpath`) |

The missing historical `wave.jpeg` is replaced by the Met's public-domain
reproduction of the same Hokusai artwork ([`wave-reference.png`](wave-reference.png),
[`wave-reference-manifest.json`](wave-reference-manifest.json)).

## ENST curated gallery (`enst-gallery/`)

All six assets in `docs/media/enst-gallery/` are 100% self-rendered Mitsuba 3.9
/ DrJit 1.4 `volpath` outputs bound with SHA-256 hashes in
[`enst-gallery-manifest.json`](enst-gallery-manifest.json):

| Asset | Content and renderer |
| --- | --- |
| `enst-gallery/fig11-hero-gallery.png` | Figure 11 four-style hero plate on unseen `Puff006` at `0°` and `+15°` (`640×960 / 2,048 spp`): Untreated, Blue Wide-Dens CNN, Fire625 CNN, Starry Disp CNN, Foam210 CNN |
| `enst-gallery/fig11-multiview-vs-direct.png` | Multi-view comparison on unseen `Puff006` at `0°` and `+15°` (`640×960 / 2,048 spp`): Blue Wide-Dens CNN vs Blue Direct-20 and Starry Disp CNN vs Starry Direct-8 |
| `enst-gallery/foam-scale-control.png` | Artist scale control on moving puff (`frame 009`, `-11°`, `2,048 spp`): Source, Fine Foam (`210px`), Broad Foam (`1050px`) with detail insets |
| `enst-gallery/fire625-scale-transfer.png` | Matched Mitsuba studio on `Jet72`: Source, Fire `256px`, Fire `625px`, Independent Fire `625px` |
| `enst-gallery/dark-matter-jet106.png` | Dark Matter (`512px varied12k`) zero-shot transfer on unseen `Jet106` (`640×960`) with neck detail zoom |
| `enst-gallery/figure4-grid-vs-particle.gif` | 30-frame (stride 3 over frames `008–097`) 4-column Mitsuba studio animation comparing ENST grid density fit vs LNST particle density fit |
| `enst-gallery/omniview-vnst-comparison.png` | 4-view (`0°/+45°/+90°/+180°`) Mitsuba `volpath` comparison (`384×576 / 128 spp`): Source vs Single-Camera VNST (`19.8 s`) vs 8-Camera Omniview VNST (`214.6 s`) |

## VNCA curated gallery (`vnca-gallery/`)

Bound with SHA-256 provenance in [`vnca-gallery-manifest.json`](vnca-gallery-manifest.json):

| Asset | Content and renderer |
| --- | --- |
| `vnca-gallery/vnca-starry-hires128.png` | Production Mitsuba `volpath` (`640×960 / 256 spp`, heterogeneous `density.vol` + `albedo.vol`): native `128×192×128` 4-view orbit, unseen temporal rollout (`162 ms/frame`), and zero-shot `200×300×200` (`12M`-voxel) Bunny smoke transfer (`3.99 s`) |
