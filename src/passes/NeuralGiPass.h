#pragma once

#include "passes/NeuralFeaturePass.h"

#include <array>

namespace mnr {

// NPU-Accelerated Mobile Neural Global Illumination Pass (with automatic Vulkan Compute Fallback).
// Inherits NeuralFeaturePass so all 3-slot async NPU scheduling, SyncZeroFrame debugging,
// ONNX Runtime / QNN / NeuroPilot / CoreML selection, and GPU fallback are cleanly encapsulated.
class NeuralGiPass final : public NeuralFeaturePass {
public:
    static constexpr uint32_t kInputChannels = 32;  // 24 spatial/Tri-Plane + 8 dynamic TOD sun/sky channels (NPU 32-ch aligned!)
    static constexpr uint32_t kOutputChannels = 3;
    static constexpr uint32_t kTriPlaneRes = 64;
    static constexpr uint32_t kSinglePlaneFloats = kTriPlaneRes * kTriPlaneRes * 4; // 16,384 floats
    static constexpr uint32_t kTriPlaneFloats = 3 * kSinglePlaneFloats;             // 49,152 floats (96 KB FP16)
    static constexpr uint32_t kWeightFloats = 10627;                                // 32->64->64->64->3 Residual Conv1x1 MLP (~41.5 KB)
    static constexpr uint32_t kTotalMnrwFloats = kTriPlaneFloats + kWeightFloats;   // 59,779 floats

    const char* GetName() const override { return "NeuralGiPass (NPU/Fallback GI)"; }
    glm::vec4 GetDebugColor() const override { return {0.95f, 0.68f, 0.15f, 1.0f}; }

    bool IsEnabled(const FrameContext& fc) const override;
    static bool SceneHasGiModel(ScenePreset preset);

protected:
    void OnFeatureInitialize(VulkanContext& ctx, const RenderTargets& targets) override;
    void OnFeatureResize(VulkanContext& ctx, const RenderTargets& targets) override;
    void OnFeatureDestroy(VulkanContext& ctx) override;
    void OnFeatureModelReloaded(VulkanContext& ctx, const NeuralModelPackage& pkg) override;
    void OnTensorSlotsAllocated(VulkanContext& ctx,
                                const std::array<NeuralTensorBuffer, kSlotCount>& inSlots,
                                const std::array<NeuralTensorBuffer, kSlotCount>& outSlots) override;

    VkExtent2D ComputeGridExtent(const RenderTargets& targets) const override;
    uint32_t GetInputChannels() const override { return kInputChannels; }
    uint32_t GetOutputChannels() const override { return kOutputChannels; }
    NeuralModelPackage BuildModelPackage(const FrameContext* fc) const override;
    NeuralBackendKind GetRequestedBackend(const FrameContext& fc) const override;
    NeuralExecMode GetRequestedExecMode(const FrameContext& fc) const override;

    void RecordGpuPack(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& inputTensor, VkExtent2D gridExtent) override;
    void RecordGpuFallbackInfer(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& inputTensor,
                                const NeuralTensorBuffer& outputTensor, VkExtent2D gridExtent) override;
    void RecordGpuApply(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& outputTensor,
                        VkExtent2D gridExtent, const glm::mat4& tensorViewProj) override;

private:
    struct GiParamsUbo {
        glm::mat4 invViewProj;
        glm::mat4 reprojViewProj;
        glm::vec4 sceneCenter;        // xyz = AABB center, w = giIntensity
        glm::vec4 sceneInvHalfExtent; // xyz = 1 / AABB halfExtent, w = isAsync
        glm::vec4 gridAndRenderSize;  // xy = giGrid, zw = renderExtent
        glm::vec4 todSunDirSkyR;      // xyz = sunDir, w = skyRadiance.r
        glm::vec4 todSunRadSkyB;      // xyz = sunRadiance / 3.5, w = skyRadiance.b
    };

    void RecreateInfillQueueBuffer(VulkanContext& ctx, VkExtent2D renderExtent);
    void UpdateStaticDescriptors(VulkanContext& ctx, const RenderTargets& targets);
    void UploadFallbackBootstrapWeights(VulkanContext& ctx, ScenePreset preset);
    void GetSceneBounds(ScenePreset preset, glm::vec3& outCenter, glm::vec3& outHalfExtent) const;

    // 4 lightweight compute stages:
    //   Pack -> (NPU or Fallback MLP FP32/FP16) -> Lean Bilateral Apply -> Sparse Indirect Infill MLP (FP32/FP16)
    VkDescriptorSetLayout mPackDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout mFallbackDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout mApplyDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout mInfillDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool mDescPool = VK_NULL_HANDLE;

    std::array<VkDescriptorSet, kSlotCount> mPackSets{};
    std::array<VkDescriptorSet, kSlotCount> mFallbackSets{};
    std::array<VkDescriptorSet, kSlotCount> mApplySets{};
    std::array<VkDescriptorSet, kSlotCount> mInfillSets{};

    VkPipelineLayout mPackPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout mFallbackPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout mApplyPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout mInfillPipeLayout = VK_NULL_HANDLE;

    VkPipeline mPackPipeline = VK_NULL_HANDLE;
    VkPipeline mFallbackPipeline = VK_NULL_HANDLE;
    VkPipeline mFallbackPipelineFp16 = VK_NULL_HANDLE;
    VkPipeline mApplyPipeline = VK_NULL_HANDLE;
    VkPipeline mInfillPipeline = VK_NULL_HANDLE;
    VkPipeline mInfillPipelineFp16 = VK_NULL_HANDLE;

    std::array<GpuBuffer, kSlotCount> mParamsUbos{};
    std::array<GpuBuffer, kSlotCount> mApplyUbos{}; // Separate UBO so Apply & Pack never overwrite each other in same cmd!
    GpuBuffer mFallbackWeightsBuf;
    GpuBuffer mInfillQueueBuf;            // [16B VkDispatchIndirectCommand+count | packed uint32 pixels[]]
    std::array<GpuImage, 3> mTriPlanes{}; // XY, XZ, YZ 64x64 RGBA16F local spatial feature planes
    ScenePreset mActiveScenePreset = ScenePreset::CornellBox_GI;
};

} // namespace mnr
