# Wave 2 Mobile NTC Production Landing — Quantitative Evaluation & Dimensity 9400 (`mt6991`) Benchmark

> **Executive Engineering Verdict (2026 Mobile Hardware Reality Check — Do NOT Replace 8-Channel PBR ASTC Yet)**
>
> Based on end-to-end real-device measurements on MediaTek Dimensity 9400 (`mt6991`, Mali-G925 MC12 + NPU 890), **we explicitly DO NOT recommend deploying NTC-Transcode to replace native hardware ASTC for standard 8-channel PBR game textures on current mobile hardware**:
> - **Only real win**: Distribution size (`7.17 MiB` Medium vs `12.00 MiB` ASTC 8×8 / `21.51 MiB` ASTC 6×6, `-40% / -67%`, further narrowed once APK/patch `.astc` assets are Zstd/LZMA compressed).
> - **Net regressions across all other dimensions**:
>   1. **Resident VRAM**: `32.00 MiB` (`ETC2 + EAC` 16 bpp) is **`2.67×` larger** than ASTC 8×8 (`12.00 MiB`) and **`1.49×` larger** than ASTC 6×6 (`21.50 MiB`), because mobile lacks a fast online ASTC encoder and current mobile GPUs lack hardware fragment matrix acceleration (`Vulkan Cooperative Vectors`) needed for zero-cache `NTC-Inline` (`5.14 ms @ 0.50x` with Fast-32).
>   2. **Visual quality & unseen generalization**: On-device `NTC-Transcode Med` (`37.59 dB`) suffers `-1.83 dB` from secondary lossy ETC2 re-compression (vs `39.42 dB` Streaming), only edges ASTC 8×8 (`37.26 dB`) by `+0.33 dB`, trails ASTC 6×6 (`39.96 dB`) by `-2.37 dB`, and drops `-1.5 to -2.0 dB` on out-of-distribution unseen materials under a single shared NPU graph.
>   3. **Loading latency & production cost**: `~525–600 ms` match-to-match load (`~997 ms` first cold boot including NNAPI compile) vs `25–31 ms` for native `noCompress`+mmap ASTC (`20×–40×` slower), plus `~27 s/mat` GPU encoding and cross-SoC NPU maintenance.
> - **When Mobile NTC becomes genuinely viable**: (a) Once next-gen mobile GPUs expose **Vulkan Cooperative Vectors** so zero-cache `NTC-Inline` runs in `< 1.5 ms` at native res (`disk == VRAM`, eliminating transcode & cache bloat), OR (b) for **high-dimensional multi-channel assets (16–64+ channels)** such as dynamic TOD Lightmaps / multi-state material stacks / radiance fields where block-compression size scales linearly with channel count.

- **Date**: 2026-12-28
- **Target Use Case**: Honor-of-Kings-style MOBA production deployment (offline multi-tier asset encoding -> single static NPU decoder -> loading-screen heterogeneous NPU+GPU ETC2/EAC transcode -> zero-residual HW-compressed runtime cache).
- **Test Platforms**:
  - **Mobile Handset**: MediaTek Dimensity 9400 (`mt6991`), Arm Mali-G925-Immortalis MC12 (Vulkan 1.3, native ASTC + ETC2/EAC + FP16), MediaTek NPU 890 (`mtk-neuron_shim`, FP16 NHWC, `AHardwareBuffer` Zero-Copy), `2322×1080` native landscape (`2400×1080` screencap), `show_ui=0`, `view=final`, fixed camera `cam=-1.1,1.35,-0.1,3.0,0.0,6.0`.
  - **Desktop / Training Workstation**: NVIDIA GeForce RTX 4080 SUPER (Vulkan 1.3 + ONNX Runtime DirectML + PyTorch CUDA).
- **APK Packaging (`noCompress`)**: Added `aaptOptions { noCompress 'mntc', 'mnrw', 'onnx', 'mnastc', 'spv' }` + `AAsset_getBuffer` mmap read in `FileSystem.cpp` (with checked `AAsset_getLength >= 0` & short-read loop fallback). Release APK size = `170.00 MiB` (`178,262,336` bytes, includes all 3 NTC tiers + ASTC 4×4/6×6/8×8 + Raw PNG baselines for lab A/B verification).

---

## 1. Offline 12-Material Quality & Bitrate Scaling Matrix (`assets/ntc_lab/manifest.json`)

Wave 2 rebalanced channel loss weights (`WAVE2_W_CH = [4.5, 4.5, 4.5, 1.55, 1.55, 2.8, 3.8, 2.8]`, >2.2× ORM boost) + 20% edge-importance sampling, trained ONE unified 64-wide shared decoder (`ntc_shared_decoder.mnrw` 43.1 KiB / `ntc_shared_decoder_tile256.onnx` 44.0 KiB) plus distilled Fast-32 inline weights (`9.6 KiB`) across all 3 tiers.

| Format / Tier | Latent Grid & Quant | 12-Mat Disk | Equiv. bpp (w/ mips) | Albedo PSNR | Normal Ang Err | ORM PSNR (Combined) | AO PSNR | Roughness PSNR | Metallic PSNR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ASTC 4×4** (Reference) | HW Block | `48.01 MiB` | `32.00` | `48.10 dB` | `0.929°` | `45.26 dB` | — | — | — |
| **ASTC 6×6** (Mobile HQ) | HW Block | `21.51 MiB` | `14.34` | `41.06 dB` | `2.149°` | `38.53 dB` | `40.71 dB` | `36.64 dB` | `73.35 dB` |
| **ASTC 8×8** (Mobile Std) | HW Block | `12.00 MiB` | `8.00` | `37.08 dB` | `2.831°` | `35.65 dB` | `38.26 dB` | `33.64 dB` | `70.50 dB` |
| **ASTC 10×10** (Low bpp) | HW Block | `7.82 MiB` | `5.21` | `34.87 dB` | `3.235°` | `33.88 dB` | `36.97 dB` | `31.86 dB` | `67.32 dB` |
| **NTC High (Mip0 1024px)** | `512/256/128` INT8 | `14.29 MiB` | `9.53` | **`37.20 dB`** | `2.913°` | `35.18 dB` | `35.99 dB` | **`34.15 dB`** | `48.12 dB` |
| **NTC Medium (Mip0 1024px)** | `512/256/128` INT4 | **`7.17 MiB`** | **`4.78`** | **`36.72 dB`** | **`2.983°`** | **`34.85 dB`** | `35.86 dB` | **`33.74 dB`** | `47.82 dB` |
| **NTC Low (Mip0 1024px)** | `256/128/64` INT8 | **`3.61 MiB`** | **`2.40`** | `32.11 dB` | `4.306°` | `31.04 dB` | `33.15 dB` | `29.91 dB` | `47.40 dB` |
| **NTC Medium Mip1 (512px)** | `512/256/128` INT4 | `7.17 MiB` | `4.78` | **`41.00 dB`** | **`1.696°`** | **`38.28 dB`** | `38.46 dB` | `37.59 dB` | `51.80 dB` |
| **NTC High Mip1 (512px)** | `512/256/128` INT8 | `14.29 MiB` | `9.53` | **`41.64 dB`** | **`1.637°`** | **`38.76 dB`** | `38.68 dB` | `38.20 dB` | `52.27 dB` |
| **NTC Low Mip2 (256px)** | `256/128/64` INT8 | `3.61 MiB` | `2.40` | **`41.53 dB`** | **`1.490°`** | **`38.61 dB`** | `38.89 dB` | `37.86 dB` | `52.83 dB` |
| **NTC-Fast32 Med (Mip0)** | `512/256/128` INT4 | `7.14 MiB` | `4.76` | `33.76 dB` | `3.665°` | `32.01 dB` | `33.17 dB` | `30.95 dB` | `40.38 dB` |

### Key Offline Findings
1. **Wave 2 ORM Quality Jump**: `NTC Medium` (`4.78 bpp`) ORM rose **`+1.60 dB`** over Wave 1 (`33.25 -> 34.85 dB`), beating `ASTC 10×10` across **all 3 channels** (`+1.85 dB` Albedo, `-0.252°` Normal, `+0.97 dB` ORM) at `-8.3%` smaller disk size, and **outperforming `ASTC 8×8` on Roughness** (`33.74 vs 33.64 dB`) at **`-40.3%` smaller disk size** (trade-off: Albedo `-1.01 dB` vs Wave 1 `37.73 -> 36.72 dB` due to rebalanced ORM weights).
2. **Spatial Latent Resolution vs Bit-Depth Scaling Law**:
   - Upgrading `512/256/128` from `INT4 -> INT8` (`4.78 -> 9.53 bpp`, 2× disk) only yielded `+0.48 dB` Albedo / `+0.33 dB` ORM.
   - Whenever the finest latent grid matches output resolution **1:1** (`512->512` on Med/High Mip1; `256->256` on Low Mip2), quality jumps straight to **`41.0–41.6 dB` Albedo / `38.3–38.8 dB` ORM** (matching/beating ASTC 6×6!).
   - **Production conclusion**: INT4 quantization is extraordinarily efficient (~0.48 dB penalty at 50% size). For a true Hero-Skin HQ tier exceeding `40 dB` at `1024px`, scale **spatial grid resolution (`1024/512/256` INT4)** or MLP width rather than upgrading `512×512` to INT8.

---

## 2. Zero-Leakage Unseen-Material Generalization (`wave2_unseen_generalization.json`)

Strictly held out 4 diverse materials (`02_rusty_metal`, `06_weathered_planks`, `08_marble_mosaic`, `09_floral_jacquard`). Trained a fresh shared 64-wide decoder from scratch on **only the other 8 materials**, froze the decoder weights, and encoded each held-out material independently (`~27.2 s/mat` on RTX 4080 SUPER).

| Comparison on Identical 4 Held-Out Materials | Equiv. bpp | Albedo PSNR | Normal Ang Err | ORM PSNR | Gap vs Seen (Alb / ORM) |
|---|---:|---:|---:|---:|---|
| **ASTC 6×6** (4-mat avg) | `14.34` | `39.37 dB` | `2.287°` | `37.98 dB` | — |
| **ASTC 8×8** (4-mat avg) | `8.00` | `35.56 dB` | `2.929°` | `35.23 dB` | — |
| **ASTC 10×10** (4-mat avg) | `5.21` | `33.49 dB` | `3.292°` | `33.54 dB` | — |
| Seen NTC High (`512` INT8) | `9.50` | `35.93 dB` | `3.071°` | `34.09 dB` | Baseline |
| **Unseen NTC High (Frozen 8-mat Dec)** | `9.50` | **`33.94 dB`** | `3.425°` | `32.58 dB` | `-1.99 dB / -1.51 dB` |
| Seen NTC Medium (`512` INT4) | `4.75` | `35.40 dB` | `3.133°` | `33.90 dB` | Baseline |
| **Unseen NTC Medium (Frozen 8-mat Dec)** | `4.75` | **`33.61 dB`** | `3.482°` | `32.43 dB` | **`-1.79 dB / -1.47 dB`** |
| Seen NTC Low (`256` INT8) | `2.38` | `31.02 dB` | `4.428°` | `30.95 dB` | Baseline |
| **Unseen NTC Low (Frozen 8-mat Dec)** | `2.38` | **`30.30 dB`** | `4.607°` | `30.23 dB` | `-0.72 dB / -0.72 dB` |

- **Per-Material Root Cause of Generalization Gap**: On `02_rusty_metal`, `06_weathered_planks`, and `08_marble_mosaic`, Unseen Medium achieved solid Metallic (`42.4–47.3 dB`) and ORM (`33.3–34.9 dB`). The single outlier was `09_floral_jacquard` (Metallic `25.18 dB`, ORM `27.52 dB`) because it was the **only** metallic-embroidery fabric in the 12-material set and was absent from the 8-material training split.
- **Production Takeaway**: Even trained on just 8 textures, Unseen Medium (`4.75 bpp`) still edges out `ASTC 10×10` (`5.21 bpp`) on Albedo (`33.61 vs 33.49 dB`). However, closing the `~1.5–2.0 dB` unseen gap for live-service hero skins requires pre-training the shared studio decoder once on a broad **200–1,000+ material studio PBR corpus** spanning all shader archetypes (skin, hair, silk/embroidery, painted metal, foliage, stone).

---

## 3. Dimensity 9400 (`mt6991`) Real-Device Wave 2 Matrix (`2322×1080`, `tex_budget=1`)

All modes measured with fresh cold process restarts (`am start -S`), `tex_budget=1` (zero Raw preload, zero post-bake residual latents in Transcode), `noCompress` + `AAsset_getBuffer` mmap, **strict full-accounting cold init** (`TotalInit = BaseInit [.mntc I/O + SSBO upload] + Active Compute Shader Compile + NNAPI NPU 890 Graph Compile & AHB Bind`), and 15-step balanced heterogeneous NPU+GPU strip overlap.

| Mode / Tier (Real Dimensity 9400) | Disk | Resident VRAM | `BaseInit` (I/O+Upload) | `NpuInit` (NNAPI+AHB) | **Full Cold `TotalInit`** | **Pre-Bake / Load Wall** | **End-to-End Cold (`Init+Bake`)** | Steady FPS | Steady GBuffer | Screencap PSNR vs Raw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Raw RGBA8** (Reference) | `192.00 MiB` | `192.00 MiB` | `0.0 ms` | `0.0 ms` | `0.0 ms` | `856.6 ms` | `856.6 ms` | `119.2` | `1.98 ms` | `∞` |
| **HW ASTC 6×6** (`noCompress`+mmap) | `21.50 MiB` | `21.50 MiB` | `0.0 ms` | `0.0 ms` | `0.0 ms` | **`31.3 ms`** | **`31.3 ms`** | `120.4` | `1.20 ms` | **`39.96 dB`** |
| **HW ASTC 8×8** (`noCompress`+mmap) | `12.00 MiB` | `12.00 MiB` | `0.0 ms` | `0.0 ms` | `0.0 ms` | **`25.2 ms`** | **`25.2 ms`** | `120.3` | `1.48 ms` | **`37.26 dB`** |
| **NTC-Transcode NPU High (Mip0)** | `14.29 MiB` | **`32.00 MiB`** | `31.0 ms` | `243.5 ms` | **`454.2 ms`** | `652.9 ms` *(546.8 cool)* | `1,107.1 ms` | `119.5` | `1.26 ms` | **`37.90 dB`** |
| **NTC-Transcode NPU Med (Mip0, 3-run)** | **`7.17 MiB`** | **`32.00 MiB`** | **`19.3 ms`** | **`240.6 ms`** | **`414.9 ms`** *(411–416)* | **`581.2 ms` med** *(540.2 / 581.2 / 667.1)* | **`997.3 ms` med** *(950.8–1,082.0)* | `120.4` | `1.22 ms` | **`37.59 dB`** |
| **NTC-Transcode NPU Low (Mip0)** | **`3.61 MiB`** | **`32.00 MiB`** | `6.9 ms` | `240.5 ms` | **`427.5 ms`** | `590.3 ms` *(544.7 cool)* | `1,017.8 ms` | `119.9` | `1.21 ms` | `33.94 dB` |
| **NTC-Transcode NPU Mixed MOBA (Mip0)** | **`8.36 MiB`** | **`32.00 MiB`** | `23.3 ms` | `241.5 ms` | **`419.1 ms`** | **`501.2 ms`** *(npu 405.6 / ovlGpu 414.6)* | **`920.3 ms`** | `120.1` | `1.22 ms` | `34.37 dB`* |
| **NTC-Transcode NPU Med (Mip1 512px)** | **`7.17 MiB`** | **`8.00 MiB`** | `17.3 ms` | `242.2 ms` | **`410.7 ms`** | **`186.1 ms`** *(176.7 cool, `-29%` vs W1)* | **`596.9 ms`** | `120.2` | `1.96 ms` | `34.65 dB` |
| **NTC-Transcode Mali GPU Med (Mip0)** | `7.17 MiB` | `32.00 MiB` | `18.1 ms` | `0.0 ms` | `900.2 ms` | `869.0 ms` *(dec 698.9 + mip + enc)* | `1,769.2 ms` | `121.0` | `1.26 ms` | **`37.59 dB`** |
| **NTC-Transcode Mali GPU High (Mip0)** | `14.29 MiB` | `32.00 MiB` | `~31 ms` | `0.0 ms` | `885.7 ms` | `863.4 ms` | `1,749.1 ms` | `120.1` | `1.27 ms` | **`37.90 dB`** |
| **NTC-Streaming NPU Med (Mip0)** | `7.17 MiB` | `177.18 MiB` | `19.6 ms` | `235.4 ms` | **`307.0 ms`** | `399.4 ms` | `706.4 ms` | `114.3` | `2.71 ms` | `39.42 dB` |
| **NTC-Inline Fast32 Med (0.50x)** | `7.14 MiB` | **`7.18 MiB`** | **`9.4 ms`** | `0.0 ms` | **`9.4 ms`** | `N/A` | **`9.4 ms`** | `120.4` | `5.14 ms` | — |
| **Sponza GI NPU 890 Sanity (0.50x)** | — | — | — | — | — | — | — | `120.3` | `0.82 ms` | — |

*\*Note on Mixed MOBA Screencap PSNR: The fixed close-up camera frames slot `08_marble_mosaic`, which MOBA Mixed-Tier intentionally assigns to `Low` (`256px`), directly confirming per-material tier mixing within one unified NPU 890 batch. Cross-backend bit fidelity on real Dimensity 9400: NPU vs GPU `Medium = 55.52 dB`, `High = 55.77 dB`, `Transcode vs Streaming = 41.73 dB`.*

### Honest End-to-End Cold Launch vs Match-to-Match Loading Summary (Dimensity 9400)
1. **First-Ever Cold App Launch (`TotalInit + Pre-Bake`, zero shader/NPU cache)**:
   - **`NTC-Transcode NPU Med (Mip0)`**: **`997.3 ms` median** (`950.8–1,082.0 ms`: `19.3 ms` `.mntc` mmap I/O + `~155 ms` pack/unpack/ETC2 shader compile + `240.6 ms` NNAPI NPU 890 graph compile + `581.2 ms` bake) — **`1.77×` faster end-to-end than Mali GPU (`1,769.2 ms`)**, and ~`350 ms` faster than Wave 1 (~`1,350–1,600 ms` total cold boot including unbilled NNAPI init).
   - **`NTC-Transcode NPU Mixed MOBA (Mip0)`**: **`920.3 ms`** (`419.1 ms` full cold init + `501.2 ms` bake at `97.8%` NPU/GPU load balance: `npu=405.6 ms`, `ovlGpu=414.6 ms`!).
   - **`NTC-Transcode NPU Med (Mip1 512px)`**: **`596.9 ms`** (`410.7 ms` full cold init + `186.1 ms` bake; bake alone **`-29%` to `-33%`** faster than Wave 1 `263.0 ms`).
   - **`NTC-Inline Fast32`**: **`9.4 ms`** cold init (**`115×` faster** than Wave 1 `1,082.5 ms` by skipping all unused compute shaders + `noCompress`/mmap!).
   - **`HW ASTC 6×6 / 8×8`**: **`31.3 ms / 25.2 ms`** (**`4.6× / 3.4×` faster** than Wave 1 `144.6 / 86.6 ms` via `noCompress` + `AAsset_getBuffer` mmap!).
2. **Steady Match-to-Match Loading (Shaders & Static 44 KiB NPU Graph Kept Resident / Cached Across Matches)**:
   - In a real MOBA game, the one-time `~155 ms` compute shader compile + `~241 ms` NNAPI static graph compile runs once at game startup/login (or loads from persistent cache). Per-match loading only pays `BaseInit + Pre-Bake`:
   - **12× 1024px (`32 MiB` HW ETC2/EAC)**: **`~525–600 ms`** (`19–23 ms` mmap I/O + `501–581 ms` overlapped NPU+GPU bake ≈ **`44–50 ms/mat`**).
   - **12× 512px (`8 MiB` HW ETC2/EAC)**: **`~203 ms`** (`17.3 ms` mmap I/O + `186.1 ms` overlapped bake ≈ **`17 ms/mat`**).
3. **Honest DVFS / Concurrency Observation**: Under back-to-back runs on Dimensity 9400, Mali-G925 DVFS shifts `overlappedGpu` between `414.6 ms` (boosted -> `501.2 ms` wall on Mixed / `540.2 ms` on Med `r3`) and `607–611 ms` (lower clock -> `653–667 ms` wall). On Desktop DirectML (`RTX 4080 SUPER`), `99.5%` of GPU transcode (`276 ms`) is hidden behind DirectML (`416 ms`, `tail = 0.3 ms`).
