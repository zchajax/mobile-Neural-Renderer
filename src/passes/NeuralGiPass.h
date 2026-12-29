#pragma once

#include "passes/NeuralFeaturePass.h"

#include <array>

namespace mnr {

// NPU-Accelerated Mobile Neural Global Illumination Pass (with automatic GPU Compute Fallback).
// 100% backend-agnostic over rhi::IRhiDevice / ICommandList!
class NeuralGiPass final : public NeuralFeaturePass {
public:
    static constexpr uint32_t kInputChannels = 32;  // 24 spatial/Tri-Plane + 8 dynamic TOD sun/sky channels
    static constexpr uint32_t kOutputChannels = 3;
    static constexpr uint32_t kTriPlaneRes = 64;
    static constexpr uint32_t kSinglePlaneFloats = kTriPlaneRes * kTriPlaneRes * 4;
    static constexpr uint32_t kTriPlaneFloats = 3 * kSinglePlaneFloats;
    static constexpr uint32_t kWeightFloats = 10627;
    static constexpr uint32_t kWeightVec4Count = (kWeightFloats + 3u) / 4u;
    static constexpr uint32_t kTotalMnrwFloats = kTriPlaneFloats + kWeightFloats;

    const char* GetName() const override { return "NeuralGiPass (NPU/Fallback GI)"; }
    glm::vec4 GetDebugColor() const override { return {0.95f, 0.68f, 0.15f, 1.0f}; }

    bool IsEnabled(const FrameContext& fc) const override;
    void Setup(RenderGraphBuilder& b, const FrameContext& fc) override;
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
    void SetUseInt8Lightmap(rhi::IRhiDevice& device, bool useInt8);

protected:
    bool OnFeatureInitialize(rhi::IRhiDevice& device, const RenderTargets& targets) override;
    void OnFeatureResize(rhi::IRhiDevice& device, const RenderTargets& targets) override;
    void OnFeatureDestroy(rhi::IRhiDevice& device) override;
    void OnFeaturePreFrame(FrameContext& fc) override;
    uint64_t GetCurrentLightingVersion(const FrameContext& fc) const override { return mLightingVersion; }
    void OnFeatureModelReloaded(rhi::IRhiDevice& device, const NeuralModelPackage& pkg) override;
    void OnTensorSlotsAllocated(rhi::IRhiDevice& device,
                                const std::array<NeuralTensorBuffer, kSlotCount>& inSlots,
                                const std::array<NeuralTensorBuffer, kSlotCount>& outSlots) override;

    rhi::Extent2D ComputeGridExtent(const RenderTargets& targets) const override;
    uint32_t GetInputChannels() const override { return kInputChannels; }
    uint32_t GetOutputChannels() const override { return kOutputChannels; }
    NeuralModelPackage BuildModelPackage(const FrameContext* fc) const override;
    NeuralBackendKind GetRequestedBackend(const FrameContext& fc) const override;
    NeuralExecMode GetRequestedExecMode(const FrameContext& fc) const override;

    void RecordGpuPack(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& inputTensor, rhi::Extent2D gridExtent) override;
    void RecordGpuFallbackInfer(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& inputTensor,
                                const NeuralTensorBuffer& outputTensor, rhi::Extent2D gridExtent) override;
    void RecordGpuApply(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& outputTensor,
                        rhi::Extent2D gridExtent, const glm::mat4& tensorViewProj) override;

private:
    struct GiParamsUbo {
        glm::mat4 invViewProj;
        glm::mat4 reprojViewProj;
        glm::vec4 sceneCenter;        // xyz = AABB center, w = giIntensity
        glm::vec4 sceneInvHalfExtent; // xyz = 1 / AABB halfExtent, w = isAsync
        glm::vec4 gridAndRenderSize;  // xy = giGrid, zw = renderExtent
        glm::vec4 todSunDirSkyR;      // xyz = sunDir, w = skyRadiance.r
        glm::vec4 todSunRadSkyB;      // xyz = sunRadiance / 3.5, w = skyRadiance.b
        glm::vec4 uv2Params;          // x = hasUv2Lightmap (1.0/0.0), y = lmRes, z = inTensorFmt, w = outTensorFmt
        glm::vec4 lmScale[3];
        glm::vec4 lmBias[3];
        glm::vec4 resolveSizeAndInv;  // xy = resolveExtent (capped <= 960x540), zw = 1 / resolveExtent
    };

    rhi::Extent2D ComputeResolveExtent(rhi::Extent2D renderExtent) const;
    void RecreateGridTextures(rhi::IRhiDevice& device, rhi::Extent2D gridExtent);
    void RecreateResolveTargets(rhi::IRhiDevice& device, rhi::Extent2D renderExtent);
    void RecreateInfillQueueBuffer(rhi::IRhiDevice& device, rhi::Extent2D resolveExtent);
    void RecreateLightmapPlanes(rhi::IRhiDevice& device, uint32_t res, bool useInt8, bool clearToZero = true);
    void UploadCachedLightmapPlanes(rhi::IRhiDevice& device, uint32_t res);
    void UploadMlpWeightsBoth(rhi::IRhiDevice& device, const std::vector<float>& flatWeights);
    void UpdateLightmapDescriptors(rhi::IRhiDevice& device);
    void UpdateStaticDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets);
    void UploadFallbackBootstrapWeights(rhi::IRhiDevice& device, ScenePreset preset);
    void GetSceneBounds(ScenePreset preset, glm::vec3& outCenter, glm::vec3& outHalfExtent) const;
    GiParamsUbo BuildGiParamsUbo(const FrameContext& fc, rhi::Extent2D gridExtent, const glm::mat4& reprojVp) const;

    rhi::BindGroupLayoutHandle mPackLayout;
    rhi::BindGroupLayoutHandle mFallbackLayout;
    rhi::BindGroupLayoutHandle mGridToTexLayout;
    rhi::BindGroupLayoutHandle mApplyLayout;
    rhi::BindGroupLayoutHandle mInfillLayout;
    rhi::BindGroupLayoutHandle mUpsampleLayout;

    std::array<rhi::BindGroupHandle, kSlotCount> mPackGroups{};
    std::array<rhi::BindGroupHandle, kSlotCount> mFallbackGroups{};
    std::array<rhi::BindGroupHandle, kSlotCount> mFallbackGroupsFp16{};
    std::array<rhi::BindGroupHandle, kSlotCount> mGridToTexGroups{};
    std::array<rhi::BindGroupHandle, kSlotCount> mApplyGroups{};
    std::array<rhi::BindGroupHandle, kSlotCount> mInfillGroups{};
    std::array<rhi::BindGroupHandle, kSlotCount> mInfillGroupsFp16{};
    rhi::BindGroupHandle mUpsampleGroups[kMaxFramesInFlight][kSlotCount]{};
    rhi::TextureHandle mBoundIndirectGi[kMaxFramesInFlight][kSlotCount]{};

    rhi::PipelineHandle mPackPipeline;
    rhi::PipelineHandle mFallbackPipeline;
    rhi::PipelineHandle mFallbackPipelineFp16;
    rhi::PipelineHandle mGridToTexPipeline;
    rhi::PipelineHandle mApplyPipeline;
    rhi::PipelineHandle mInfillPipeline;
    rhi::PipelineHandle mInfillPipelineFp16;
    rhi::PipelineHandle mUpsamplePipeline;

    std::array<rhi::BufferHandle, kSlotCount> mParamsUbos{};
    std::array<rhi::BufferHandle, kSlotCount> mApplyUbos{};
    rhi::BufferHandle mFallbackWeightsBuf;
    rhi::BufferHandle mFallbackWeightsFp16Buf;
    std::array<rhi::BufferHandle, kSlotCount> mInfillQueueBufs{};
    uint64_t mInfillQueueMaxItems = 0;

    rhi::TextureHandle mGridTexRgb;
    rhi::TextureHandle mGridTexPos;
    rhi::TextureHandle mGridTexNorm;

    rhi::Extent2D mResolveExtent{64, 36};
    rhi::TextureHandle mResolveGi;
    rhi::TextureHandle mResolveNorm;

    std::array<rhi::TextureHandle, 3> mTriPlanes{};
    std::array<rhi::TextureHandle, 3> mLightmapPlanes{};
    std::array<std::vector<float>, 3> mCachedLmFloats{};
    std::array<glm::vec4, 3> mLmScale{glm::vec4(1.0f), glm::vec4(1.0f), glm::vec4(1.0f)};
    std::array<glm::vec4, 3> mLmBias{glm::vec4(0.0f), glm::vec4(0.0f), glm::vec4(0.0f)};
    rhi::SamplerHandle mLinearSampler;
    uint32_t mLightmapRes = 0;
    bool mLightmapIsInt8Format = false;
    bool mUseInt8Lightmap = false;
    int mGridScaleMode = 0;
    uint32_t mInTensorFormatCode = 0;
    uint32_t mOutTensorFormatCode = 0;
    bool mHasUv2Lightmap = false;
    ScenePreset mActiveScenePreset = ScenePreset::CornellBox_GI;
    uint64_t mLightingVersion = 1;
    bool mHasPrevLightingState = false;
    ScenePreset mPrevLightingScene = ScenePreset::CornellBox_GI;
    bool mPrevLightingTodEnabled = false;
    float mPrevLightingTodHour = 10.2f;
};

} // namespace mnr
