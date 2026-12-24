# Architecture & UE5 RDG Porting Guide

## 1. Frame Pipeline Overview

```text
RenderTargets (Shared Blackboard)
  ├── Scaled Internal Res (e.g. 540p @ 0.5x):
  │     SceneColor (RGBA16F) | Albedo+Met (RGBA8) | Normal+Rough (RGBA16F) | MotionVectors (RG16F) | Reversed-Z Depth (D32F)
  └── Full Display Res (e.g. 1080p):
        NeuralHistory[0..1] (RGBA16F ping-pong) | NeuralOutput (RGBA16F) | Swapchain / Headless (RGBA8)

Execution Graph (RenderGraph):
  [1] GBufferPbrPass        -> Writes MRT G-Buffer + Linear HDR Color + exact unjittered Motion Vectors
  [2] NeuralUpscalePass     -> (When mode == TemporalUpscale) 8x8 Compute Tiny Residual MLP + History Warp
      OR
      NeuralMaterialMlpPass -> (When mode == InlineMaterialMlp) 8x8 Compute 3-layer inline MLP per pixel
  [3] CompositePass         -> Fullscreen triangle (ACES + sRGB + A/B split + G-Buffer/Error debug) + ImGui overlay
```

## 2. Mobile TBDR & Cross-Vendor Constraints Built In

- **Push Constants <= 128 bytes** across every pass (Qualcomm Adreno Vulkan 1.1 hardware limit).
- **Per-object transform/material SSBO** (`ObjectSSBO`) instead of large push constants or per-draw UBO updates.
- **Zero extra fullscreen copy**: `NeuralUpscalePass` ping-pongs directly between `neuralHistory[0]` and `neuralHistory[1]`, and `CompositePass` binds pre-allocated descriptor sets without copying to a separate staging texture.
- **ImGui merged into `CompositePass`** single RenderPass to avoid an extra mobile TBDR tile load/store round-trip.
- **No non-uniform descriptor indexing** in baseline shaders, ensuring 100% compatibility on older Adreno 6xx, Mali-G76+, and iOS MoltenVK.

## 3. Mapping Experiments from MNR to Unreal Engine 5

| MNR Concept | UE5 Equivalent | Notes |
| :--- | :--- | :--- |
| `IRenderPass` | `RDG_EVENT_SCOPE` + `GraphBuilder.AddPass(...)` | Keep shaders pure HLSL/GLSL compute with explicit SRV/UAV bindings |
| `RenderTargets` | `FSceneTextures` (`SceneColor`, `GBufferA/B/C`, `SceneVelocity`, `SceneDepthZ`) | MNR already uses **Reversed-Z** and unjittered screen-space velocity |
| `Camera::Halton` | `FViewInfo::TemporalJitterPixels` | 16-sample Halton(2,3) sequence matches UE TSR convention |
| `NeuralWeightBank (.mnrw)` | `FRDGBuffer` (`StructuredBuffer<float>` / `half`) or `UNNEModelData` | Keep tiny MLPs <= 4 KB to stay resident in mobile GPU L1 cache |
| `NeuralBackendKind` | UE NNE / Arm NGDK UE Plugin / Metal 4 Shader ML | Prototype algorithm in Compute FP32/FP16 first, then swap backend |

## 4. Roadmap for Advanced Mobile Neural Extensions

1. **FP16 Compute Path (`VK_KHR_shader_float16_int8` + `VK_KHR_16bit_storage`)**: Auto-probed in `VulkanContext::GetCaps()`, add `#extension GL_EXT_shader_explicit_arithmetic_types_float16` shader variants to benchmark 2x ALU throughput on Adreno / Mali / Apple.
2. **Arm Neural Graphics (`VK_ARM_tensors` + `VK_ARM_data_graph`)**: Enable `VK_LAYER_ARM_NG` on Windows desktop to prototype VGF graph models (NSS / NFRU / custom TOSA graphs) before deploying to Mali G2-Ultra / Immortalis devices.
3. **Cooperative Vectors (`VK_NV_cooperative_vector` / `VK_KHR_cooperative_vector`)**: Replace manual inner loops in `neural_tonemap_mlp.comp` with cooperative vector matrix-vector ops for NTC / Neural Material / NRC.
