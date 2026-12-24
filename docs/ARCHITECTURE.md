# Architecture, NPU Offload Framework & UE5 RDG/NNE Porting Guide

## 1. Frame Pipeline Overview (Zero-Intrusion NPU Sidecar Design)

```text
RenderTargets (Shared Blackboard)
  ├── Mobile Shadow Map:       ShadowMap (D16_UNORM, 512/1024/2048)
  ├── Scaled Internal Res (e.g. 540p @ 0.5x):
  │     SceneColor (RGBA16F, Storage+Color) | IndirectGI (RGBA16F)
  │     Albedo+Met (RGBA8) | Normal+Rough (RGBA16F) | MotionVectors (RG16F) | Reversed-Z Depth (D32F)
  ├── Quarter-Res Post:        BloomPing / BloomPong (RGBA16F)
  └── Full Display Res (e.g. 1080p):
        NeuralHistory[0..1] (RGBA16F ping-pong) | NeuralOutput (RGBA16F) | Swapchain / Headless (RGBA8)

Execution Graph (RenderGraph):
  [1] ShadowMapPass         -> Mobile D16_UNORM directional shadow depth (5-tap rotated hardware PCF)
  [2] GBufferPbrPass        -> MRT G-Buffer + Direct Linear HDR Color (ambient decoupled) + Motion Vectors
  [3] NeuralGiPass          -> Inherits NeuralFeaturePass (NPU-first + automatic Vulkan Compute fallback):
                                 Pack (WorldPos + Normal + sin/cos + 3x64x64 FP16 PRT Tri-Plane + 8ch TOD Sun/Sky -> NCHW 32ch)
                                 -> NPU/ONNX (3-slot Async Pipelined OR 0-frame Sync) OR GPU Fallback MLP
                                 -> 3x3 Coplanar 3D Bilateral Upsample + Disocclusion/TOD-Jump Infill -> SceneColor
  [4] TranslucentPass       -> Back-to-front sorted Forward glass over GI-lit opaque SceneColor
  [5] NeuralUpscalePass     -> (When mode == TemporalUpscale) Sub-pixel distance-weighted NSS MLP
      OR NeuralMaterialMlpPass / TaaPass (Mobile YCoCg + Karis TAA)
  [6] BloomPass             -> Quarter-res Karis prefilter + 5-tap separable H/V blur
  [7] CompositePass         -> Fullscreen triangle (ACES/Neutral/Reinhard + sRGB + A/B split + Loupe + GI view) + ImGui
```

## 2. Pluggable NPU Runtime & Fallback Architecture (`src/neural/`)

To keep the core Vulkan rendering graph clean and make future NPU features (Denoiser, Super-Sampling, Relighting, Style Transfer) trivial to add, all accelerator logic is isolated behind three interfaces:

1. **`INeuralRuntime` + `NeuralRuntimeManager`**:
   - Auto-discovery priority chain: **Qualcomm QNN HTP (`MNR_ENABLE_QNN`)** / **MediaTek NeuroPilot (`MNR_ENABLE_NEUROPILOT`)** / **Apple CoreML ANE (`MNR_ENABLE_COREML`)** → **Desktop ONNX Runtime DirectML (`MNR_ENABLE_DIRECTML`)** → **ONNX Runtime CPU** → **`VulkanComputeFallback`** (always available!).
   - If a device lacks an NPU, fails model load, or hits a runtime op error, it logs the exact reason and falls back seamlessly to Vulkan Compute running lockstep `.mnrw` weights from the same PyTorch training run.
2. **`NeuralJobScheduler`**:
   - Dedicated background worker thread running 3-slot lock-free ping-pong jobs (`AsyncPipelined`) so GPU rendering and NPU inference execute truly in parallel with **zero `VkCommandBuffer` splits** and **zero pipeline bubbles**.
   - Also supports `SyncZeroFrame` (deterministic 0-frame host sync) via `RenderGraph`'s generic `NeedsHostSync()` hook for headless verification and A/B accuracy inspection.
3. **`NeuralFeaturePass : public IRenderPass`** (Reusable Feature Template):
   - Any new NPU effect only subclasses `NeuralFeaturePass` and implements `RecordGpuPack`, `RecordGpuFallbackInfer`, and `RecordGpuApply` — all tensor slot management, async scheduling, reprojection view-projection tracking, fallback switching, and UI telemetry are inherited automatically.

## 3. Mobile TBDR & Cross-Vendor Constraints Built In

- **Push Constants <= 128 bytes** across every pass (Qualcomm Adreno Vulkan 1.1 hardware limit).
- **Zero HashGrid Gather on NPU (Hybrid GPU PRT Tri-Plane + NPU 32-ch Conv1x1)**: 3 compact `64×64 RGBA16F` Tri-Plane local spatial PRT feature textures (`96 KB` total, hardware bilinear filtered in mobile GPU texture cache) are sampled in `gi_pack.comp` alongside `pos + normal + sin/cos(πp) + 8ch dynamic TOD sun/sky`, keeping the NPU graph strictly 32-channel aligned pure `Conv2d(1x1) + ReLU + Add` (`42.8 KB`, native FP16/INT8 acceleration on HTP/APU/ANE/DirectML with continuous 15-hour TOD relighting).
- **Resolution-capped GI grid (`<= 320px` wide) + Joint Bilateral Upsample**: Keeps NPU/GPU GI cost constant (~0.2–1.5 ms) from 720p mobile up to 4K desktop while preserving sharp geometric silhouettes.
- **ImGui merged into `CompositePass`** single RenderPass to avoid an extra mobile TBDR tile load/store round-trip.
- **No non-uniform descriptor indexing** in baseline shaders, ensuring 100% compatibility on Adreno 6xx+, Mali-G76+, and iOS MoltenVK.

## 4. Mapping Experiments from MNR to Unreal Engine 5

| MNR Concept | UE5 Equivalent | Notes |
| :--- | :--- | :--- |
| `IRenderPass` | `RDG_EVENT_SCOPE` + `GraphBuilder.AddPass(...)` | Pure compute/graphics passes with explicit SRV/UAV bindings |
| `INeuralRuntime` + `NeuralFeaturePass` | **UE5 NNE (`UNNEModelData` / `IModelInstanceGPU` / `IModelInstanceNPU`)** | Direct 1:1 architectural match for migrating NPU prototypes to UE Mobile |
| `RenderTargets` | `FSceneTextures` (`SceneColor`, `GBufferA/B/C`, `SceneVelocity`, `SceneDepthZ`) | Matches UE **Reversed-Z** and unjittered screen-space velocity |
| `Camera::Halton` | `FViewInfo::TemporalJitterPixels` | 16-sample Halton(2,3) sequence matches UE TSR convention |
| `NeuralModelPackage (.onnx + .mnrw)` | `UNNEModelData` + `FRDGBuffer` GPU Fallback | Single PyTorch script exports lockstep NPU & GPU fallback artifacts |
