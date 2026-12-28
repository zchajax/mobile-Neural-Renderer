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
//
// Subclasses only implement:
//   1. ComputeGridExtent()       - desired inference grid resolution (e.g., quarter-res)
//   2. GetInputChannelCount() / GetOutputChannelCount()
//   3. GetDesiredBackend() / GetDesiredExecMode() / GetModelPackage()
//   4. RecordGpuPack()           - pack G-Buffer/scene into NCHW input tensor
//   5. RecordGpuFallbackInfer()  - Vulkan Compute fallback when no NPU is active
//   6. RecordGpuApply()          - bilateral upsample / reproject / composite output tensor
//
// All tensor allocation, 3-slot async NPU ping-pong scheduling, host sync mode,
// automatic fallback on failure, and live telemetry are handled here with zero boilerplate!
class NeuralFeaturePass : public IRenderPass {
public:
    static constexpr uint32_t kSlotCount = 3;

    void Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void OnPreFrame(FrameContext& fc) override;
    bool NeedsHostSync(const FrameContext& fc) const override;
    void RecordPreHostSync(FrameContext& fc) override;
    void ExecuteHostSync(FrameContext& fc) override;
    void RecordPostHostSync(FrameContext& fc) override;
    void Execute(FrameContext& fc) override;
    void Destroy(VulkanContext& ctx) override;

    // Reload model package / re-evaluate NPU vs GPU Fallback (called on scene/backend switch)
    void ReloadRuntime(VulkanContext& ctx, const NeuralRuntimeManager* runtimeMgr,
                       NeuralJobScheduler* scheduler, NeuralBackendKind preference);

    NeuralFeatureStats GetFeatureStats() const;

protected:
    // Subclass lifecycle & contract hooks
    virtual void OnFeatureInitialize(VulkanContext& ctx, const RenderTargets& targets) = 0;
    virtual void OnFeatureResize(VulkanContext& ctx, const RenderTargets& targets) = 0;
    virtual void OnFeatureDestroy(VulkanContext& ctx) = 0;
    virtual void OnFeaturePreFrame(FrameContext& fc) { (void)fc; }
    virtual uint64_t GetCurrentLightingVersion(const FrameContext& fc) const { (void)fc; return 0; }
    virtual void OnFeatureModelReloaded(VulkanContext& ctx, const NeuralModelPackage& pkg) { (void)ctx; (void)pkg; }
    virtual void OnTensorSlotsAllocated(VulkanContext& ctx,
                                        const std::array<NeuralTensorBuffer, kSlotCount>& inSlots,
                                        const std::array<NeuralTensorBuffer, kSlotCount>& outSlots) = 0;

    virtual VkExtent2D ComputeGridExtent(const RenderTargets& targets) const = 0;
    virtual uint32_t GetInputChannels() const = 0;
    virtual uint32_t GetOutputChannels() const = 0;
    virtual NeuralModelPackage BuildModelPackage(const FrameContext* fc) const = 0;
    virtual NeuralBackendKind GetRequestedBackend(const FrameContext& fc) const = 0;
    virtual NeuralExecMode GetRequestedExecMode(const FrameContext& fc) const = 0;

    virtual void RecordGpuPack(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& inputTensor, VkExtent2D gridExtent) = 0;
    virtual void RecordGpuFallbackInfer(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& inputTensor,
                                        const NeuralTensorBuffer& outputTensor, VkExtent2D gridExtent) = 0;
    virtual void RecordGpuApply(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& outputTensor,
                                VkExtent2D gridExtent, const glm::mat4& tensorViewProj) = 0;

    // Helper for subclasses needing to invalidate async history on scene switch
    void ResetAsyncPipeline(NeuralJobScheduler* scheduler, VulkanContext* ctx = nullptr);

    VkExtent2D mGridExtent{64, 36};
    NeuralFeatureStats mStats;

private:
    void AllocateTensorSlots(VulkanContext& ctx, VkExtent2D gridExtent,
                             const NeuralTensorSpec& inSpec, const NeuralTensorSpec& outSpec);
    void DestroyTensorSlots(VulkanContext& ctx);
    NeuralBufferView MakeBufferView(const NeuralTensorBuffer& slot, uint32_t slotIdx) const;
    void TryBindZeroCopySlots(VulkanContext& ctx);
    void FlushTensorForGpu(VulkanContext& ctx, const NeuralTensorBuffer& slot) const;
    void InvalidateTensorForCpu(VulkanContext& ctx, const NeuralTensorBuffer& slot) const;
    void ApplyRuntimePackage(VulkanContext& ctx, const NeuralRuntimeManager* runtimeMgr,
                             NeuralJobScheduler* scheduler, const NeuralModelPackage& pkg,
                             NeuralBackendKind preference, const FrameContext* fc = nullptr);
    void EnsureRuntimeMatchesRequest(FrameContext& fc);
    void InsertComputeBufferBarrier(VkCommandBuffer cmd, VkBuffer buf, VkDeviceSize size,
                                    VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                                    VkPipelineStageFlags dstStage, VkAccessFlags dstAccess);
    void ReleaseBufferToExternal(VkCommandBuffer cmd, const NeuralTensorBuffer& slot,
                                 bool& releasedFlag, VkAccessFlags srcWriteAccess);
    void AcquireBufferFromExternal(VkCommandBuffer cmd, const NeuralTensorBuffer& slot,
                                   bool& releasedFlag, VkAccessFlags dstAccess);

    std::array<NeuralTensorBuffer, kSlotCount> mInputSlots;
    std::array<NeuralTensorBuffer, kSlotCount> mOutputSlots;
    std::array<uint64_t, kSlotCount> mSlotJobTokens{0, 0, 0};
    std::array<std::atomic<bool>, kSlotCount> mSlotHasOutput{};
    std::array<glm::mat4, kSlotCount> mSlotViewProj{glm::mat4(1.0f), glm::mat4(1.0f), glm::mat4(1.0f)};
    std::array<uint64_t, kSlotCount> mSlotLightingVersion{0, 0, 0};
    std::array<bool, kSlotCount> mInReleasedToForeign{false, false, false};
    std::array<bool, kSlotCount> mOutReleasedToForeign{false, false, false};

    NeuralTensorSpec mAllocatedInSpec{};
    NeuralTensorSpec mAllocatedOutSpec{};
    bool mSupportsForeignQueue = false;
    uint32_t mGraphicsQueueFamily = 0;
    bool mZeroCopySlotsBound = false;
    bool mZeroCopyAllocFailed = false;

    std::unique_ptr<INeuralRuntime> mRuntime;
    std::string mLoadedFeatureId;
    VkExtent2D mLoadedGridExtent{0, 0};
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
    void LogExecutionTrace(const char* eventTag) const;
};

} // namespace mnr
