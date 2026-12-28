# Architecture, NPU Offload Framework & UE5 RDG/NNE Porting Guide

## 1. Frame Pipeline Overview (Current Baseline)

```text
RenderTargets (Shared Blackboard)
  ├── Mobile Shadow Map:       ShadowMap (D16_UNORM, 512/1024/2048)
  ├── Scaled Internal Res (e.g. 540p @ 0.5x, or 1080p @ 1.0x in TexLab):
  │     SceneColor (RGBA16F, Color+Storage) | IndirectGI (RGBA16F, GI or TexLab Compare Snapshot)
  │     Albedo+Met (RGBA8) | Normal+Rough (RGBA16F) | MotionVectors+UV2 (RGBA16F: xy=MV, zw=UV2)
  │     Reversed-Z Depth (D32F) | AoRaw / AoBuffer / AoHistory (R8_UNORM)
  ├── Quarter-Res Post:        BloomPing / BloomPong (RGBA16F)
  └── Full Display Res:
        NeuralHistory[0..1] (RGBA16F ping-pong) | NeuralOutput (RGBA16F) | Swapchain / Headless (RGBA8)

Execution Graph (RenderGraph):
  [1] ShadowMapPass         -> Mobile D16_UNORM directional shadow depth (rotated hardware PCF)
  [2] GBufferPbrPass        -> MRT G-Buffer + Direct Linear HDR Color + Motion Vectors + UV2
                               (In TexLab NTC-Inline mode: Set 1 INT4 SSBO + FP16/FP32 64w or Fast32 MLP)
  [3] GtaoPass              -> Mobile Horizon-Based GTAO (Full-Res or 1/4-cost Half-Res + LDS Bilateral)
  [4] NeuralGiPass          -> Inherits NeuralFeaturePass (Dedicated NPU / External RT / GPU Fallback):
                                 1.   Pack (gridExtent <= 320w/224w/160w): UV2 Lightmap (FP16/INT8) or
                                      3D Tri-Plane Probe (3x64² FP16) + Pos/Norm/Trig + 8ch Sun/Sky TOD -> 32ch
                                 2.   Infer: 3-slot AsyncPipelined OR SyncZeroFrame (NNAPI/QNN/CoreML/DML/GPU)
                                 3.0  GridToTex (gridExtent): NCHW/NHWC SSBO -> 3x L2-resident 2D RGBA16F
                                      + calibrated Sun & Sky R/B todTrust + discrete lightingVersion guard
                                 3.1  Resolve (capped <= 960x540): 2x2 L2 coplanar bilateral + 4x4 LDS infill queue
                                 3.2  Infill (vkCmdDispatchIndirect, <= 960x540): sparse coplanar FP16/FP32 MLP
                                 3.3  UpsampleApply (renderExtent): depth/normal 4-tap apply * AO * diffuse albedo
  [5] IblPass               -> Mobile Split-Sum Specular IBL + Box Reflection Probe + Specular Occlusion
  [6] TranslucentPass       -> Back-to-front sorted Forward glass over GI+IBL opaque SceneColor
  [7] NeuralUpscalePass     -> Optional opt-in NSS (--mode upscale) / NeuralMaterialMlpPass (--mode mlp) / TaaPass
  [8] BloomPass             -> Quarter-res Karis prefilter + 5-tap separable H/V blur
  [9] CompositePass         -> Fullscreen triangle (ACES/Neutral/Reinhard + sRGB + Split + Loupe + Debug) + ImGui
```

## 2. Pluggable NPU Runtime, Strict Execution Evidence & Fallback (`src/neural/`)

All accelerator orchestration is isolated behind three interfaces:

1. **`INeuralRuntime` + `NeuralRuntimeManager`**:
   - Discovery priority chain: **Qualcomm QNN HTP (`MNR_ENABLE_QNN`)** → **MediaTek NeuroPilot (`MNR_ENABLE_NEUROPILOT`)** → **Apple CoreML ANE (`MNR_ENABLE_COREML`)** → **Android NNAPI Hardware NPU (`AndroidNnapiRuntime`, AHB Zero-Copy)** → **Desktop ONNX Runtime DirectML (`MNR_ENABLE_DIRECTML`)** → **ONNX Runtime CPU** → **`VulkanComputeFallback`**.
   - **Strict Hardware vs External Classification (`SYS-01`)**: `IsDedicatedHardwareNpuKind()` is true ONLY for `QualcommQnnHtp`, `MediaTekNeuroPilot`, `AppleCoreMlAne`, and `AndroidNnapiNpu` — Desktop DirectML and ONNX CPU are classified as `IsExternalNeuralRuntimeKind()` and never labeled as physical hardware NPUs.
   - Every activation, downgrade, or runtime fallback emits a machine-readable `MNR_EXEC_TRACE` line (and writes `executionEvidence` into `benchmark_summary.json`) recording requested backend, actual backend, hardware NPU flag, FP16 flag, zero-copy status, fallback count, and fallback reason.
2. **`NeuralJobScheduler`**:
   - Dedicated background worker thread with High/Low priority queues (GI submits High; NTC tile batches submit Low). Non-preemptive; GI uses 3-slot lock-free ping-pong (`AsyncPipelined`) or `SyncZeroFrame` (`NeedsHostSync()`).
   - Discrete lighting jumps (timeline drag, preset switch, `--tod-jump`, model reload) bump per-pass `lightingVersion`, causing stale async slots to be rejected cleanly via current-frame GPU compute while preserving slot ownership and `WaitJob` safety.
3. **`NeuralFeaturePass : public IRenderPass`**:
   - Encapsulates tensor slot allocation (AHardwareBuffer / IOSurface zero-copy with `VK_QUEUE_FAMILY_FOREIGN_EXT` ownership transfers, or VMA host-mapped fallback), 3-slot async scheduling, version checking, and fallback telemetry.

## 3. Unified Mobile NTC Architecture (`src/neural/NtcDecoder.*`)

A single unified `.mntc` distribution payload (`7.17 MiB / 4.78 bpp` for 12× 1K PBR materials: `G0 512²×4` + `G1 256²×2` + `G2 128²×4` INT4 pyramids + `43 KiB` shared `32→64→64→64→8` decoder) powers three distinct runtime execution paths:

| Mode | Pre-Decode Stage | Steady VRAM (12× 1K Mip0) | Steady Shading Cost | Target Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **`NTC-Streaming`** | NPU 256² tile double-buffer or GPU FP16/FP32 | `160 MiB` raw cache (`40 MiB` Mip1) | HW trilinear (baseline) | Quality reference & desktop preview |
| **`NTC-Transcode`** | 1-layer scratch decode + online GPU `ETC2/EAC` (mobile) or `BC1/BC5` (PC) block encode | **`32 MiB` HW cache** (`8 MiB` Mip1; **`0 MiB` residual latents in `--tex-budget`**) | HW compressed trilinear (**fastest**) | **Production mobile landing** (MOBA loading bake / hero skins) |
| **`NTC-Inline`** | **None (N/A)** — direct INT4 SSBO read in fragment shader | **`7.17 MiB` active latents+weights** (`0 MiB` decoded cache) | 64w (`10,752 MACs/px`) or Fast32 (`2,304 MACs/px`, `4.67×` fewer MACs) | Research / future Cooperative Vector hardware |

- **Production Budget Mode (`--tex-budget` / `tex_budget=1`)**: Prevents preloading the `192 MiB` Raw A/B reference array unless Split / Loupe / ErrorHeatmap is active (lazy-loading on demand and freeing immediately on exit), and frees `.mntc` / weight SSBOs + NPU runtime after `NTC-Transcode` finishes baking so resident VRAM matches true production footprint.
- **Stage Timing (`NTC-02`)**: Batched single-submit GPU `TranscodeAllMaterials()` uses transient Vulkan `VK_QUERY_TYPE_TIMESTAMP` pools to report true GPU Decode, MipGen, and Block-Encode+Copy durations separately from CPU wall-clock time (falling back to `"N/A (fused batch)"` if timestamps are unsupported).

## 4. Mobile TBDR & Cross-Vendor Constraints Built In

- **Push Constants ≤ 128 bytes** across every pass (Qualcomm Adreno Vulkan 1.1 limit).
- **Fragment Sampler Floor ≤ 16** (`9` legacy + `1` shadow + `3` active PBR arrays + `3` reference PBR arrays; NTC-Inline uses Set 1 SSBOs with 0 extra samplers).
- **Resolution-Decoupled GI**: Grid capped at `≤ 320w / 224w / 160w` and bilateral resolve + 4×4 LDS coplanar infill capped at `≤ 960×540`, keeping diffuse GI cost flat as render scale increases.
- **ImGui merged into `CompositePass`** single RenderPass to avoid extra TBDR load/store traffic.
- **No non-uniform descriptor indexing** in baseline shaders (Adreno 6xx+, Mali-G76+, Apple MoltenVK).

## 5. Mapping Experiments from MNR to Unreal Engine 5

| MNR Concept | UE5 Equivalent | Notes |
| :--- | :--- | :--- |
| `IRenderPass` | `RDG_EVENT_SCOPE` + `GraphBuilder.AddPass(...)` | Explicit SRV/UAV barriers and per-pass GPU timestamps |
| `INeuralRuntime` + `NeuralFeaturePass` | **UE5 NNE (`UNNEModelData` / `IModelInstanceGPU` / `IModelInstanceNPU`)** | 1:1 architectural match for migrating NPU prototypes |
| `RenderTargets` | `FSceneTextures` (`SceneColor`, `GBufferA/B/C`, `SceneVelocity`, `SceneDepthZ`) | Matches UE **Reversed-Z** and unjittered screen-space velocity |
| `NtcDecoder` (`NTC-Transcode`) | Custom `IStreamingManager` / `FRDGBuilder` loading-screen compute transcode | Decodes `.mntc` during match load into native `PF_ETC2_RGB` / `PF_ASTC` |
| `Camera::Halton` | `FViewInfo::TemporalJitterPixels` | 16-sample Halton(2,3) sequence matches UE TSR convention |
