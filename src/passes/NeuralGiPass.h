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
    static constexpr uint32_t kWeightFloats = 10627;                                // 32->64->64->64->3 Residual Conv1x1 MLP (~41.5 KB FP32)
    static constexpr uint32_t kWeightVec4Count = (kWeightFloats + 3u) / 4u;         // 2657 vec4s = 21.2 KB packed FP16 (fits 32KB mobile L1!)
    static constexpr uint32_t kTotalMnrwFloats = kTriPlaneFloats + kWeightFloats;   // 59,779 floats

    const char* GetName() const override { return "NeuralGiPass (NPU/Fallback GI)"; }
    glm::vec4 GetDebugColor() const override { return {0.95f, 0.68f, 0.15f, 1.0f}; }

    bool IsEnabled(const FrameContext& fc) const override;
    static bool SceneHasGiModel(ScenePreset preset);
    bool HasUv2Lightmap() const { return mHasUv2Lightmap; }
    uint32_t GetLightmapRes() const { return mLightmapRes; }
    bool IsUsingInt8Lightmap() const { return mUseInt8Lightmap; }
    float GetLightmapVramKb() const {
        if (!mHasUv2Lightmap) return 0.0f;
        const uint32_t bytesPerTexel = mUseInt8Lightmap ? 4u : 8u;
        return static_cast<float>(3u * mLightmapRes * mLightmapRes * bytesPerTexel) / 1024.0f;
    }
    void SetGridScaleMode(int mode) { mGridScaleMode = (mode < 0) ? 0 : (mode > 2 ? 2 : mode); }
    int GetGridScaleMode() const { return mGridScaleMode; }
    void SetUseInt8Lightmap(VulkanContext& ctx, bool useInt8);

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
        glm::vec4 uv2Params;          // x = hasUv2Lightmap (1.0/0.0), y = lmRes, zw = unused
        glm::vec4 lmScale[3];         // Per-channel dequantization scale (1.0 for FP16, range for INT8 RGBA8_UNORM)
        glm::vec4 lmBias[3];          // Per-channel dequantization bias  (0.0 for FP16, min   for INT8 RGBA8_UNORM)
    };

    void RecreateInfillQueueBuffer(VulkanContext& ctx, VkExtent2D renderExtent);
    void RecreateLightmapPlanes(VulkanContext& ctx, uint32_t res, bool useInt8, bool clearToZero = true);
    void UploadCachedLightmapPlanes(VulkanContext& ctx, uint32_t res);
    void UploadMlpWeightsBoth(VulkanContext& ctx, const std::vector<float>& flatWeights);
    void UpdateLightmapDescriptors(VulkanContext& ctx);
    void UpdateStaticDescriptors(VulkanContext& ctx, const RenderTargets& targets);
    void UploadFallbackBootstrapWeights(VulkanContext& ctx, ScenePreset preset);
    void GetSceneBounds(ScenePreset preset, glm::vec3& outCenter, glm::vec3& outHalfExtent) const;
    GiParamsUbo BuildGiParamsUbo(const FrameContext& fc, VkExtent2D gridExtent, const glm::mat4& reprojVp) const;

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
    GpuBuffer mFallbackWeightsBuf;     // FP32 weights (42.5 KB) for FP32 fallback/infill
    GpuBuffer mFallbackWeightsFp16Buf; // Packed FP16 uvec2 weights (21.2 KB -> 100% mobile 32KB L1 cache resident!)
    std::array<GpuBuffer, kSlotCount> mInfillQueueBufs{}; // Per-slot indirect queues (zero cross-frame WAR/WAW race!)
    std::array<GpuImage, 3> mTriPlanes{}; // XY, XZ, YZ 64x64 RGBA16F 3D Volumetric Probe fallback
    std::array<GpuImage, 3> mLightmapPlanes{}; // 3x RxR RGBA16F or RGBA8_UNORM UV2 Lightmap Neural PRT
    std::array<std::vector<float>, 3> mCachedLmFloats{}; // Kept for instant runtime FP16 <-> INT8 toggle
    std::array<glm::vec4, 3> mLmScale{glm::vec4(1.0f), glm::vec4(1.0f), glm::vec4(1.0f)};
    std::array<glm::vec4, 3> mLmBias{glm::vec4(0.0f), glm::vec4(0.0f), glm::vec4(0.0f)};
    VkSampler mLinearSampler = VK_NULL_HANDLE;
    uint32_t mLightmapRes = 0;
    bool mLightmapIsInt8Format = false;
    bool mUseInt8Lightmap = false;
    int mGridScaleMode = 0;
    bool mHasUv2Lightmap = false;
    ScenePreset mActiveScenePreset = ScenePreset::CornellBox_GI;
};

} // namespace mnr
