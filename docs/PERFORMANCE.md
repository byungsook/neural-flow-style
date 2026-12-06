# Performance summary

All timings below were recorded on an **NVIDIA L40 (48 GiB)** with PyTorch
`2.8.0+cu128` (TF32 disabled, deterministic cuDNN) and Mitsuba 3.9.0 / DrJit
1.4.0 (`cuda_ad_rgb`).

Objectives, grid resolutions, and update budgets differ across papers; these
measurements record actual local runtime on each method's qualified recipe
rather than an identical-objective ranking.

## Smoke stylization across methods

| Method & example | Grid / particles | Frames | Configuration | Measured time |
| --- | --- | ---: | --- | ---: |
| **TNST** `fire_seq` | `200×300×200` grid | 120 | 2 octaves × 20 updates, 9 views, temporal window 9 | 2 h 19 min (~69.5 s/frame) |
| **LNST** `smokegun-fire` | 759k stable-ID particles | 120 | 1 octave × 20 updates, particle density (excl. resampling) | 15 min 19 s (~7.7 s/frame) |
| **ENST Direct** (Fire625) | `128×192×128` (`Puff006`) | 1 | 2 octaves (`20` coarse + `9` fine), 3 cameras, RK2 | 42.608 s/frame (median of 3) |
| **ENST CNN** (Fire625) | `128×192×128` (`Puff006`) | 1 | Warm feed-forward displacement CNN (**472.4×** vs Direct) | **90.2 ms/frame** (median of 7) |
| **ENST CNN** (Starry Disp) | `128×192×128` (`Puff006`) | 1 | Warm feed-forward smooth displacement CNN (`4.0` cells) | **23.4 ms/frame** |
| **ENST CNN** (Blue Wide-Dens) | `128×192×128` (`Puff006`) | 1 | Warm feed-forward wide-density CNN (`0.1–3.0`) | **18.6 ms/frame** |
| **ENST CNN** (Foam210) | `128×192×128` (`Puff006`) | 1 | Warm feed-forward density CNN (`0.5–2.0`) | **45.8 ms/frame** (median of 7) |
| **Omniview VNST** (8-cam Direct) | `128×192×128` (frame 45) | 1 | 8-camera `0°..315°` RK2 displacement (`25` coarse + `25` fine, `starry.jpg`) | 214.6 s/frame (vs 19.8 s 1-cam) |
| **VNCA** (Starry Night, native) | `128×192×128` (3.15M vox) | 20 | Single-frame `bf16` NCA rollout (`8` steps/frame, unseen frames `36..55`) | **162 ms/frame** (~6.2 FPS) |
| **VNCA** (Bunny zero-shot) | `200×300×200` (12.0M vox) | 1 | Zero-shot `bf16` transfer (`48` warmup steps, unseen Bunny frame 60) | **3.99 s** |

## Figure 4: matched Grid vs. LNST Particle density fit

90-frame `64×96×64` billowy smoke trajectory under matched density objectives:

| Stage | Elapsed time |
| --- | ---: |
| **ENST Grid density optimization** (90 frames) | **2 min 0 s** |
| **LNST Particle density optimization** (90 frames) | **7 min 52 s** |
| **LNST Particle resampling** (separate prerequisite) | **4 min 26 s** |

## ENST end-to-end training & rendering costs (Fire625 on L40)

| Stage | Measured time | Notes |
| --- | ---: | --- |
| Numerical qualification | 18.1 s | Installed trainer, native patch and camera bank |
| CNN training (4,224 updates on 12k schedule) | 52 min 31 s | Industrial Chimney source, `625px` Fire artwork |
| 120-frame native jet export (L40) | 3 min 6 s | Includes disk reads, inference, SHA-256 hashing, NPZ compression |
| Single production Mitsuba still (`640×960 / 2,048 spp`) | 33.1 s | Ordinary `volpath`, `cuda_ad_rgb`, including renderer startup |

## Measuring ENST inference locally

Use `nfs enst time-inference` for synchronized warm-inference timings (excludes
disk I/O and compression; starts with decoded density in CPU memory and ends
with predicted controls and stylized density back on CPU):

```bash
nfs enst time-inference \
  --training "$MODEL_DIR" \
  --cache "$PUFF_CACHE" \
  --normalization 1 \
  --unseen-scene \
  --start 6 --frames 2 \
  --device cuda --warmups 2 --repetitions 7 \
  --output outputs/enst-timing
```
