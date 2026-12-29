# MNR Architecture & UE5 Porting Guide

## 1. Cross-Platform RHI & Single-Source HLSL Pipeline

All rendering passes depend strictly on `src/rhi/Rhi.h` (`IRhiDevice`, `ICommandList`, `RhiTypes.h`) and never call Vulkan or Metal APIs directly. Non-core responsibilities are isolated into focused sub-interfaces: `IRhiUploadUtils`, `IRhiInterop`, `IRhiUiBackend`, and `IRhiProfiler`.

- **Symmetrical Modular Backends**:
  - `src/rhi/vulkan/` (`Device`, `CommandList`, `Resources`, `Pipeline`, `Presentation`): Vulkan 1.1 core + optional FP16/INT8/AHB extensions; `TextureSlot::state` is the single source of truth for all image layout transitions, and `BufferSlot::ownedByExternalRuntime` encapsulates foreign-queue ownership.
  - `src/rhi/metal/` (`Device`, `CommandList`, `Resources`, `Pipeline`, `Presentation`): iOS 15+ native Metal 2.4 Tier-2 Argument Buffers, `IOSurface` zero-copy interop, Release `.metallib` precompilation with `.metal` dev fallback, zero MoltenVK.
- **Resource Lifetime**: Both backends share `ResourcePool<SlotT, HandleT>` (`src/rhi/RhiResourcePool.h`) with generational handles `(gen:32 | index+1:32)` and free-list reuse; Metal bind groups hold non-owning handles resolved at encode time.
- **Shader Toolchain (`cmake/Shaders.cmake`)**:
  ```text
  shaders_hlsl/*.hlsl --[DXC]--> SPIR-V 1.1 (.spv) --[SPIRV-Cross]--> MSL 2.4 (.metal -> iOS .metallib)
                                       │
                        python/validate_shaders.py (build-time gate)
                          • SPIR-V capability whitelist (forbids Int16/Float64/Int64)
                          • Khronos spirv-val (--target-env vulkan1.1)
                          • Reflection manifest (UBO/SSBO sizes + member offsets, storage formats)
                          • Push Constants <= 128 B & descriptor/array collision checks
                          • HLSL [numthreads] <-> C++ CreateComputePipeline workgroup match
                          • MSL [[buffer(29)]] & spvDescriptorSetBuffer [[id(N)]] ABI check
  ```

---

## 2. Frame Pipeline (`RenderGraph`)

```text
RenderTargets (Shared Blackboard)
  ├── ShadowMap (D16_UNORM)
  ├── Internal Render Res: SceneColor, IndirectGI, ReferenceColor (TexLab), Normal+Rough, Motion+UV2 (RGBA16F)
  │                        Albedo+Met (RGBA8), Reversed-Z Depth (D32F), AO (R8_UNORM)
  ├── Quarter-Res Post:    BloomPing / BloomPong (RGBA16F)
  └── Display Res:         NeuralHistory[0..1], NeuralOutput (RGBA16F), Swapchain (RGBA8/BGRA8)

Pass Order (Standard GPU passes implement `IRenderPass`; NPU/host-sync passes opt into `IHostSyncPass`):
  [1] ShadowMapPass      -> Directional D16 PCF shadow map (shared by Main & TexCompareRef views)
  [2] TexCompareRefPass  -> Optional TexLab raw-reference view (`allowHistoryWrite=false` -> `referenceColor`)
  [3] GBufferPbrPass     -> MRT G-Buffer + Direct HDR + Motion Vectors + UV2 (or NTC-Inline Set 1)
  [4] GtaoPass           -> Mobile GTAO (full-res or half-res + LDS bilateral denoise; respects `allowHistoryWrite`)
  [5] NeuralGiPass       -> `IHostSyncPass`: Pack (<=320w) -> NPU/GPU Infer -> GridToTex -> Resolve (<=960x540)
                            -> Sparse Indirect 4x4 Infill -> UpsampleApply * AO * Albedo
  [6] IblPass            -> Split-Sum Specular IBL + Box Reflection Probe
  [7] TranslucentPass    -> Sorted forward translucency (read-only depth, StoreOp::Store)
  [8] Upscale / Post     -> Optional NeuralUpscalePass (--mode upscale), NeuralMaterialMlpPass, or TaaPass
  [9] BloomPass          -> Quarter-res Karis prefilter + separable H/V blur
  [10] CompositePass     -> Tonemap + sRGB + Split/Loupe/Debug + ImGui (single TBDR render pass)
```

---

## 3. Heterogeneous Neural Offload (`src/neural/`)

1. **`INeuralRuntime` + `NeuralRuntimeManager`**:
   - Discovery priority: `QualcommQnnHtp` -> `MediaTekNeuroPilot` -> `AppleCoreMlAne` -> `AndroidNnapiNpu` -> `OnnxRuntimeDirectML` -> `OnnxRuntimeCpu` -> GPU Compute Fallback.
   - **Orthogonal Telemetry**: Every `MNR_EXEC_TRACE` log and `benchmark_summary.json` separates `graphicsBackend` (`Vulkan`/`Metal`), `executor` (`gpu_compute`/`nnapi`/`qnn`/`coreml`/`directml`/`onnx_cpu`), and `actualHardware` (`NPU`/`GPU`/`CPU`/`Unknown` — CoreML `MLComputeUnitsAll` and DirectML never claim confirmed NPU).
2. **`NeuralJobScheduler` & `NeuralFeaturePass`**:
   - Background High/Low-priority worker queue supporting 3-slot `AsyncPipelined` overlap and `SyncZeroFrame` (`FlushAndRestartCommandList` + `AbortFrame` recovery).
   - Discrete TOD / scene jumps bump `lightingVersion` to reject stale async outputs cleanly.

---

## 4. Unified Mobile NTC Paths (`src/neural/NtcDecoder.*`)

A single `.mntc` pyramid + shared MLP (`7.17 MiB / 4.78 bpp` Medium tier for 12x 1K PBR sets) drives three runtime modes:

| Mode | Pre-Decode | Resident VRAM (12x 1K Mip0) | Shading Cost | Target Use |
| :--- | :--- | :--- | :--- | :--- |
| **`NTC-Streaming`** | NPU 256² tiles or GPU FP16/FP32 | `160 MiB` (`40 MiB` Mip1) | HW trilinear | Reference & desktop preview |
| **`NTC-Transcode`** | 1-layer scratch + online `ETC2/EAC` or `BC1/BC5` | **`32 MiB`** (`0 MiB` latents in `--tex-budget`) | HW compressed (fastest) | **Mobile production** (loading bake) |
| **`NTC-Inline`** | None | **`7.17 MiB`** (`0 MiB` cache) | `64w` or `Fast32` (`4.67x` fewer MACs) | Zero-cache / future CoopVec research |

---

## 5. Mobile Guardrails & UE5 Mapping

- **Guardrails**: Push Constants `<= 128 B`, fragment samplers `<= 16`, no non-uniform descriptor indexing, ImGui merged into `CompositePass`, resolution-decoupled GI (`<= 320w` grid, `<= 960x540` resolve/infill).

| MNR | Unreal Engine 5 Equivalent |
| :--- | :--- |
| `IRhiDevice` / `ICommandList` | `FRHICommandList` / Vulkan & Metal RHI |
| `IRenderPass` / `RenderGraph` | `FRDGBuilder::AddPass` + `RDG_EVENT_SCOPE` |
| `INeuralRuntime` + `NeuralFeaturePass` | UE5 NNE (`IModelInstanceGPU` / `IModelInstanceNPU`) |
| `RenderTargets` | `FSceneTextures` (Reversed-Z + unjittered velocity) |
| `NtcDecoder` (`NTC-Transcode`) | Loading-screen compute transcode into `PF_ETC2_RGB` / `PF_ASTC` |
