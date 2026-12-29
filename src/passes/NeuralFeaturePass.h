#pragma once

#include "neural/INeuralRuntime.h"
#include "neural/NeuralBackend.h"
#include "render_graph/RenderPass.h"

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <string>

namespace mnr {

// Reusable base IRenderPass for ANY NPU-accelerated + GPU-fallback rendering feature
// (Neural GI, Neural Denoiser, Neural Upscaler, Neural Relighting, Style Transfer, etc.).
// 100% backend-agnostic over rhi::IRhiDevice / ICommandList!
class NeuralFeaturePass : public IRenderPass, public IHostSyncPass {
public:
    static constexpr uint32_t kSlotCount = 3;

    IHostSyncPass* GetHostSyncInterface() override { return this; }

    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnPreFrame(FrameContext& fc) override;
    bool NeedsHostSync(const FrameContext& fc) const override;
    void RecordPreHostSync(FrameContext& fc) override;
    void ExecuteHostSync(FrameContext& fc) override;
    void RecordPostHostSync(FrameContext& fc) override;
    void OnHostSyncFlushFailed(FrameContext& fc, bool preBatchGpuCompleted) override;
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

    // Reload model package / re-evaluate NPU vs GPU Fallback (called on scene/backend switch)
    void ReloadRuntime(rhi::IRhiDevice& device, const NeuralRuntimeManager* runtimeMgr,
                       NeuralJobScheduler* scheduler, NeuralBackendKind preference);

    NeuralFeatureStats GetFeatureStats() const;

protected:
    // Subclass lifecycle & contract hooks
    virtual bool OnFeatureInitialize(rhi::IRhiDevice& device, const RenderTargets& targets) = 0;
    virtual void OnFeatureResize(rhi::IRhiDevice& device, const RenderTargets& targets) = 0;
    virtual void OnFeatureDestroy(rhi::IRhiDevice& device) = 0;
    virtual void OnFeaturePreFrame(FrameContext& fc) { (void)fc; }
    virtual uint64_t GetCurrentLightingVersion(const FrameContext& fc) const { (void)fc; return 0; }
    virtual void OnFeatureModelReloaded(rhi::IRhiDevice& device, const NeuralModelPackage& pkg) { (void)device; (void)pkg; }
    virtual void OnTensorSlotsAllocated(rhi::IRhiDevice& device,
                                        const std::array<NeuralTensorBuffer, kSlotCount>& inSlots,
                                        const std::array<NeuralTensorBuffer, kSlotCount>& outSlots) = 0;

    virtual rhi::Extent2D ComputeGridExtent(const RenderTargets& targets) const = 0;
    virtual uint32_t GetInputChannels() const = 0;
    virtual uint32_t GetOutputChannels() const = 0;
    virtual NeuralModelPackage BuildModelPackage(const FrameContext* fc) const = 0;
    virtual NeuralBackendKind GetRequestedBackend(const FrameContext& fc) const = 0;
    virtual NeuralExecMode GetRequestedExecMode(const FrameContext& fc) const = 0;

    virtual void RecordGpuPack(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& inputTensor, rhi::Extent2D gridExtent) = 0;
    virtual void RecordGpuFallbackInfer(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& inputTensor,
                                        const NeuralTensorBuffer& outputTensor, rhi::Extent2D gridExtent) = 0;
    virtual void RecordGpuApply(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& outputTensor,
                                rhi::Extent2D gridExtent, const glm::mat4& tensorViewProj) = 0;

    // Helper for subclasses needing to invalidate async history on scene switch
    void ResetAsyncPipeline(NeuralJobScheduler* scheduler, rhi::IRhiDevice* device = nullptr);

    rhi::Extent2D mGridExtent{64, 36};
    NeuralFeatureStats mStats;

private:
    bool AllocateTensorSlots(rhi::IRhiDevice& device, rhi::Extent2D gridExtent,
                             const NeuralTensorSpec& inSpec, const NeuralTensorSpec& outSpec);
    void DestroyTensorSlots(rhi::IRhiDevice& device);
    NeuralBufferView MakeBufferView(const NeuralTensorBuffer& slot, uint32_t slotIdx) const;
    void TryBindZeroCopySlots(rhi::IRhiDevice& device);
    void FlushTensorForGpu(rhi::IRhiDevice& device, const NeuralTensorBuffer& slot) const;
    void InvalidateTensorForCpu(rhi::IRhiDevice& device, const NeuralTensorBuffer& slot) const;
    void ApplyRuntimePackage(rhi::IRhiDevice& device, const NeuralRuntimeManager* runtimeMgr,
                             NeuralJobScheduler* scheduler, const NeuralModelPackage& pkg,
                             NeuralBackendKind preference, const FrameContext* fc = nullptr);
    void EnsureRuntimeMatchesRequest(FrameContext& fc);

    std::array<NeuralTensorBuffer, kSlotCount> mInputSlots;
    std::array<NeuralTensorBuffer, kSlotCount> mOutputSlots;
    std::array<uint64_t, kSlotCount> mSlotJobTokens{0, 0, 0};
    std::array<std::atomic<bool>, kSlotCount> mSlotHasOutput{};
    std::array<glm::mat4, kSlotCount> mSlotViewProj{glm::mat4(1.0f), glm::mat4(1.0f), glm::mat4(1.0f)};
    std::array<uint64_t, kSlotCount> mSlotLightingVersion{0, 0, 0};

    NeuralTensorSpec mAllocatedInSpec{};
    NeuralTensorSpec mAllocatedOutSpec{};
    bool mSupportsForeignQueue = false;
    bool mZeroCopySlotsBound = false;
    bool mZeroCopyAllocFailed = false;

    std::unique_ptr<INeuralRuntime> mRuntime;
    std::string mLoadedFeatureId;
    rhi::Extent2D mLoadedGridExtent{0, 0};
    NeuralBackendKind mAppliedPreference = NeuralBackendKind::Auto;
    NeuralExecMode mLastExecMode = NeuralExecMode::AsyncPipelined;
    bool mWasEnabledLastFrame = false;
    bool mRuntimeInitialized = false;

    // Atomic worker-thread telemetry & error handoff (race-free on ARM weak memory models)
    std::atomic<float> mAtomicLastInferMs{0.0f};
    std::atomic<float> mAtomicAvgInferMs{0.0f};
    std::atomic<bool> mAsyncRuntimeError{false};
    mutable std::mutex mAsyncErrMutex;
    std::string mAsyncErrorText;

    uint64_t mPassFrameCounter = 0;
    uint64_t mCurrentLightingVersion = 0;
    uint32_t mStaleVersionRejects = 0;
    uint32_t mCurrentGpuSlot = 0;
    bool mUseGpuFallbackThisFrame = true;
    bool mPreHostSyncInOwned = false;
    bool mPreHostSyncOutOwned = false;
    void LogExecutionTrace(const char* eventTag) const;
};

} // namespace mnr
