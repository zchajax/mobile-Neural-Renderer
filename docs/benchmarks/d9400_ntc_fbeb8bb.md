# Dimensity 9400 (`mt6991`) Mobile NTC Real-Device Baseline (`fbeb8bb`)

- **Date**: 2026-12-25
- **Commit Baseline**: `fbeb8bb` (`feat(ntc): add Fast-32 inline distillation and Transcode/Inline regression gates`)
- **Device**: MediaTek Dimensity 9400 engineering handset (`mt6991`)
  - **GPU**: Arm Mali-G925-Immortalis MC12 (Vulkan 1.3, native ASTC LDR + ETC2/EAC + FP16 `f16vec4`)
  - **NPU**: MediaTek NPU 890 via Android NNAPI (`mtk-neuron_shim`, FP16 NHWC, `AHardwareBuffer` Zero-Copy)
- **Scene & Viewport**: `TextureCompressionLab_12xPBR` (`12× 1024×1024` CC0 PBR materials), `2322×1080` native landscape, fixed close-up inspection camera `cam=-1.1,1.35,-0.1,3.0,0.0,6.0`, `show_ui=0`, `view=final`.
- **Important Caveats (Pre-Wave-1 Baseline)**:
  - Each row below is a **single short run** (~5–8 s warm steady state), NOT a 5-run cold-start median or 10-minute sustained thermal/power trace (planned for Stage 3).
  - Pre-Wave-1 builds still preloaded the `192 MiB` Raw A/B reference array even when Split/Loupe was off; the VRAM column below records the **active mode payload / cache** (Wave 1 `--tex-budget` / `tex_budget=1` eliminates that `192 MiB` reference overhead and releases post-bake latents).

## Measured Core Matrix (11 Rows Summarizing 14-Case Run, `2322×1080`)

| Mode / Configuration | Scale | Distribution Disk | Active Cache / Latents VRAM | Pre-Decode / Load Wall Time | Steady GBuffer | Steady FPS | Screencap PSNR vs Raw | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **HW ASTC 6×6** (Native) | `1.00x` | `21.50 MiB` | `21.50 MiB` | `144.6 ms` | `~1.09 ms` (cool) | `120.5` | **`39.96 dB`** | Hardware mobile reference |
| **HW ASTC 8×8** (Native) | `1.00x` | `12.00 MiB` | `12.00 MiB` | `86.6 ms` | `~1.12 ms` | `120.5` | **`37.26 dB`** | Near-low-bitrate HW baseline |
| **NTC-Streaming** (NPU 890 AHB, Mip0) | `1.00x` | `7.17 MiB` | `160.00 MiB` | `385.6 ms` (`348.6 ms` NPU) | `2.48 ms` | `114.1` | **`39.82 dB`** | High VRAM bandwidth hurts GBuffer |
| **NTC-Transcode** (NPU 890 → ETC2/EAC, Mip0) | `1.00x` | `7.17 MiB` | **`32.00 MiB`** | `608.4 ms` (`388.4 + 219.8`) | **`1.21 ms`** | **`120.5`** | **`37.96 dB`** | **+0.70 dB over ASTC 8×8** at −40% disk; `56.11 dB` NPU vs GPU parity; `41.46 dB` vs Streaming |
| **NTC-Transcode** (NPU 890 → ETC2/EAC, Mip1) | `1.00x` | `7.17 MiB` | **`8.00 MiB`** | `263.0 ms` (`120.1 + 142.0`) | **`1.15 ms`** | **`120.6`** | `34.74 dB` | Mid/Low-end tier (`512px`) |
| **NTC-Transcode** (Mali GPU FP16 Batched, Mip0) | `1.00x` | `7.17 MiB` | **`32.00 MiB`** | `822.2 ms` | `1.24 ms` | `120.1` | **`37.96 dB`** | No-NPU fallback, single-submit batch |
| **NTC-Transcode** (Mali GPU FP16 Batched, Mip1) | `1.00x` | `7.17 MiB` | **`8.00 MiB`** | `256.8 ms` | `1.20 ms` | `120.3` | `34.74 dB` | No-NPU fallback (`512px`) |
| **NTC-Inline 64-wide** (FP16 `f16vec4`) | `1.00x` | `7.17 MiB` | `7.17 MiB` (0 cache) | N/A | `264.21 ms` | `4.0` | `30.91 dB` (`box3` `38.11`) | `10,752 MACs/px` — non-viable fullscreen mobile |
| **NTC-Inline 64-wide** (FP16 `f16vec4`) | `0.50x` | `7.17 MiB` | `7.17 MiB` (0 cache) | N/A | `84.28 ms` | `11.1` | — | FP32 was `105.54 ms`; FP16 vs FP32 = `67.11 dB` |
| **NTC-Inline Fast 32-wide** (FP16 `f16vec4`) | `1.00x` | `7.14 MiB` | `7.14 MiB` (0 cache) | N/A | `42.22 ms` | `18.9` | `29.64 dB` (`box3` `35.96`) | `2,304 MACs/px` (`6.26×` faster than 64w, still too heavy for 60 FPS fullscreen) |
| **NTC-Inline Fast 32-wide** (FP16 `f16vec4`) | `0.50x` | `7.14 MiB` | `7.14 MiB` (0 cache) | N/A | `5.93 → 9.76 ms` | `119.6 → 72.3` | — | Noticeable thermal throttle under sustained load |

## Reproduction Command (Post-Wave-1 Budget Mode)

```powershell
$adb = Join-Path $env:LOCALAPPDATA 'Android\Sdk\platform-tools\adb.exe'
& $adb logcat -c
& $adb shell am start -S -n com.mnr.renderer/android.app.NativeActivity `
  --es scene texlab --es tex_mode ntc_transcode --es ntc_backend npu --es ntc_mip 0 `
  --es tex_budget 1 --es scale 1.0 --es show_ui 0 --es view final `
  --es cam "-1.1,1.35,-0.1,3.0,0.0,6.0"
```
