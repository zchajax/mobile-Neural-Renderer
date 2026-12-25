#include "passes/NeuralFeaturePass.h"
#include "core/Log.h"
#include "neural/NeuralJobScheduler.h"
#include "scene/Camera.h"

#include <algorithm>
#include <cstring>

namespace mnr {

void NeuralFeaturePass::Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    mStats.featureName = GetName();
    mGridExtent = ComputeGridExtent(targets);
    AllocateTensorSlots(ctx, mGridExtent);
    OnFeatureInitialize(ctx, targets);
    OnTensorSlotsAllocated(ctx, mInputSlots, mOutputSlots);
}

void NeuralFeaturePass::OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    VkExtent2D nextGrid = ComputeGridExtent(targets);
    bool reallocated = false;
    if (nextGrid.width != mGridExtent.width || nextGrid.height != mGridExtent.height) {
        mGridExtent = nextGrid;
        AllocateTensorSlots(ctx, mGridExtent);
        reallocated = true;
    }
    mPassFrameCounter = 0;
    for (auto& f : mSlotHasOutput) f.store(false, std::memory_order_release);
    mSlotJobTokens.fill(0);
    OnFeatureResize(ctx, targets);
    if (reallocated) {
        OnTensorSlotsAllocated(ctx, mInputSlots, mOutputSlots);
    }
}

void NeuralFeaturePass::Destroy(VulkanContext& ctx) {
    if (mRuntime) {
        mRuntime->Unload();
        mRuntime.reset();
    }
    OnFeatureDestroy(ctx);
    DestroyTensorSlots(ctx);
    mRuntimeInitialized = false;
}

void NeuralFeaturePass::AllocateTensorSlots(VulkanContext& ctx, VkExtent2D gridExtent) {
    DestroyTensorSlots(ctx);

    const uint32_t inCh = GetInputChannels();
    const uint32_t outCh = GetOutputChannels();

    NeuralTensorDesc inDesc{};
    inDesc.name = "input";
    inDesc.shape = {1, static_cast<int64_t>(inCh), static_cast<int64_t>(gridExtent.height), static_cast<int64_t>(gridExtent.width)};
    inDesc.dtype = NeuralDType::Float32;

    NeuralTensorDesc outDesc{};
    outDesc.name = "output";
    outDesc.shape = {1, static_cast<int64_t>(outCh), static_cast<int64_t>(gridExtent.height), static_cast<int64_t>(gridExtent.width)};
    outDesc.dtype = NeuralDType::Float32;

    const VkDeviceSize inBytes = std::max<VkDeviceSize>(inDesc.ByteSize(), 64);
    const VkDeviceSize outBytes = std::max<VkDeviceSize>(outDesc.ByteSize(), 64);

    for (uint32_t i = 0; i < kSlotCount; ++i) {
        mInputSlots[i].desc = inDesc;
        mInputSlots[i].gpuBuffer = rhi::CreateBuffer(
            ctx, inBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_GPU_TO_CPU, true, "NeuralTensorIn");

        mOutputSlots[i].desc = outDesc;
        mOutputSlots[i].gpuBuffer = rhi::CreateBuffer(
            ctx, outBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VMA_MEMORY_USAGE_CPU_TO_GPU, true, "NeuralTensorOut");

        if (mOutputSlots[i].gpuBuffer.mapped) {
            std::memset(mOutputSlots[i].gpuBuffer.mapped, 0, static_cast<size_t>(outBytes));
            vmaFlushAllocation(ctx.GetAllocator(), mOutputSlots[i].gpuBuffer.allocation, 0, outBytes);
        }
        mSlotJobTokens[i] = 0;
        mSlotHasOutput[i].store(false, std::memory_order_release);
    }

    mStats.gridWidth = gridExtent.width;
    mStats.gridHeight = gridExtent.height;
}

void NeuralFeaturePass::DestroyTensorSlots(VulkanContext& ctx) {
    for (uint32_t i = 0; i < kSlotCount; ++i) {
        rhi::DestroyBuffer(ctx, mInputSlots[i].gpuBuffer);
        rhi::DestroyBuffer(ctx, mOutputSlots[i].gpuBuffer);
        mSlotJobTokens[i] = 0;
        mSlotHasOutput[i].store(false, std::memory_order_release);
    }
}

void NeuralFeaturePass::ResetAsyncPipeline(NeuralJobScheduler* scheduler) {
    if (scheduler) {
        scheduler->FlushAll();
    }
    mPassFrameCounter = 0;
    mSlotJobTokens.fill(0);
    for (auto& f : mSlotHasOutput) f.store(false, std::memory_order_release);
}

NeuralFeatureStats NeuralFeaturePass::GetFeatureStats() const {
    NeuralFeatureStats s = mStats;
    s.lastInferMs = mAtomicLastInferMs.load(std::memory_order_relaxed);
    s.avgInferMs = mAtomicAvgInferMs.load(std::memory_order_relaxed);
    if (mRuntime) {
        s.activeDeviceDetail = mRuntime->GetActiveDeviceDetail();
    }
    return s;
}

void NeuralFeaturePass::ApplyRuntimePackage(VulkanContext& ctx,
                                            const NeuralRuntimeManager* runtimeMgr,
                                            NeuralJobScheduler* scheduler,
                                            const NeuralModelPackage& pkg,
                                            NeuralBackendKind preference) {
    ResetAsyncPipeline(scheduler);
    if (mRuntime) {
        mRuntime->Unload();
        mRuntime.reset();
    }
    mAsyncRuntimeError.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(mAsyncErrMutex);
        mAsyncErrorText.clear();
    }
    mAtomicLastInferMs.store(0.0f, std::memory_order_relaxed);
    mAtomicAvgInferMs.store(0.0f, std::memory_order_relaxed);

    mLoadedFeatureId = pkg.featureId;
    mLoadedGridExtent = mGridExtent;
    mAppliedPreference = preference;
    mStats.requestedBackend = preference;
    mStats.modelSource = !pkg.onnxPath.empty() ? pkg.onnxPath : pkg.mnrwPath;

    OnFeatureModelReloaded(ctx, pkg);

    std::string fallbackReason;
    if (runtimeMgr) {
        mRuntime = runtimeMgr->CreateRuntimeForPackage(pkg, preference, fallbackReason);
    } else {
        fallbackReason = "No NeuralRuntimeManager attached -> GPU Fallback";
    }

    if (mRuntime && mRuntime->IsModelLoaded()) {
        mStats.activeBackend = mRuntime->GetKind();
        mStats.usingNpuPath = true;
        mStats.activeDeviceDetail = mRuntime->GetActiveDeviceDetail();
        mStats.fallbackReason.clear();
    } else {
        mRuntime.reset();
        mStats.activeBackend = NeuralBackendKind::VulkanComputeFallback;
        mStats.usingNpuPath = false;
        mStats.activeDeviceDetail.clear();
        mStats.fallbackReason = fallbackReason;
    }
    mRuntimeInitialized = true;
}

void NeuralFeaturePass::ReloadRuntime(VulkanContext& ctx,
                                      const NeuralRuntimeManager* runtimeMgr,
                                      NeuralJobScheduler* scheduler,
                                      NeuralBackendKind preference) {
    ApplyRuntimePackage(ctx, runtimeMgr, scheduler, BuildModelPackage(nullptr), preference);
}

void NeuralFeaturePass::EnsureRuntimeMatchesRequest(FrameContext& fc) {
    NeuralModelPackage pkg = BuildModelPackage(&fc);
    NeuralBackendKind desiredPref = GetRequestedBackend(fc);

    const bool gridChanged = (mGridExtent.width != mLoadedGridExtent.width) ||
                             (mGridExtent.height != mLoadedGridExtent.height);
    bool needReload = !mRuntimeInitialized ||
                      (pkg.featureId != mLoadedFeatureId) ||
                      (desiredPref != mAppliedPreference) ||
                      (gridChanged && mRuntime && !mRuntime->SupportsDynamicShapes());

    if (mAsyncRuntimeError.exchange(false, std::memory_order_acq_rel)) {
        std::string errCopy;
        {
            std::lock_guard<std::mutex> lock(mAsyncErrMutex);
            errCopy = mAsyncErrorText;
        }
        MNR_LOG_WARN("Async NPU runtime error in '%s' (%s) -> auto-falling back to Vulkan Compute!",
                     GetName(), errCopy.c_str());
        ResetAsyncPipeline(fc.neuralScheduler);
        if (mRuntime) {
            mRuntime->Unload();
            mRuntime.reset();
        }
        mStats.activeBackend = NeuralBackendKind::VulkanComputeFallback;
        mStats.usingNpuPath = false;
        mStats.activeDeviceDetail.clear();
        mStats.fallbackReason = "Runtime error -> GPU Fallback: " + errCopy;
        return;
    }

    if (needReload) {
        ApplyRuntimePackage(*fc.ctx, fc.neuralRuntime, fc.neuralScheduler, pkg, desiredPref);
    }
}

void NeuralFeaturePass::InsertComputeBufferBarrier(VkCommandBuffer cmd, VkBuffer buf, VkDeviceSize size,
                                                   VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                                                   VkPipelineStageFlags dstStage, VkAccessFlags dstAccess) {
    VkBufferMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = buf;
    b.offset = 0;
    b.size = size;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 1, &b, 0, nullptr);
}

void NeuralFeaturePass::OnPreFrame(FrameContext& fc) {
    if (!IsEnabled(fc)) {
        if (mWasEnabledLastFrame) {
            ResetAsyncPipeline(fc.neuralScheduler);
            mWasEnabledLastFrame = false;
        }
        return;
    }

    EnsureRuntimeMatchesRequest(fc);
    NeuralExecMode mode = GetRequestedExecMode(fc);
    if (!mWasEnabledLastFrame || mode != mLastExecMode) {
        ResetAsyncPipeline(fc.neuralScheduler);
        mLastExecMode = mode;
        mWasEnabledLastFrame = true;
    }
    mStats.execMode = mode;

    if (!mRuntime || !mRuntime->IsModelLoaded()) {
        mUseGpuFallbackThisFrame = true;
        mCurrentGpuSlot = fc.frameIndex % kSlotCount;
        return;
    }

    mUseGpuFallbackThisFrame = false;

    if (mode == NeuralExecMode::SyncZeroFrame) {
        if (fc.neuralScheduler) fc.neuralScheduler->FlushAll();
        mCurrentGpuSlot = 0;
        return;
    }

    // AsyncPipelined (3-slot lock-free GPU <-> NPU overlap):
    // At this moment vkWaitForFences(fence[fi]) has ALREADY completed -> GPU frame (N-2) finished packing in[(N-2)%3].
    const uint32_t gpuSlot = static_cast<uint32_t>(mPassFrameCounter % kSlotCount);
    mCurrentGpuSlot = gpuSlot;

    // 1. Ensure NPU has finished reading in[gpuSlot] and writing out[gpuSlot] before GPU touches gpuSlot.
    if (mSlotJobTokens[gpuSlot] != 0 && fc.neuralScheduler) {
        fc.neuralScheduler->WaitJob(mSlotJobTokens[gpuSlot]);
        mSlotJobTokens[gpuSlot] = 0;
    }
    if (mSlotHasOutput[gpuSlot].load(std::memory_order_acquire)) {
        vmaFlushAllocation(fc.ctx->GetAllocator(), mOutputSlots[gpuSlot].gpuBuffer.allocation,
                           0, mOutputSlots[gpuSlot].gpuBuffer.size);
    }

    // 2. Kick async NPU inference on npuSlot = (N-2)%3 (which GPU guaranteed finished packing 2 frames ago!)
    if (mPassFrameCounter >= 2 && fc.neuralScheduler) {
        const uint32_t npuSlot = static_cast<uint32_t>((mPassFrameCounter - 2) % kSlotCount);
        if (mSlotJobTokens[npuSlot] != 0) {
            fc.neuralScheduler->WaitJob(mSlotJobTokens[npuSlot]);
            mSlotJobTokens[npuSlot] = 0;
        }
        vmaInvalidateAllocation(fc.ctx->GetAllocator(), mInputSlots[npuSlot].gpuBuffer.allocation,
                                0, mInputSlots[npuSlot].gpuBuffer.size);

        const float* inPtr = mInputSlots[npuSlot].HostPtr();
        float* outPtr = mOutputSlots[npuSlot].HostPtr();
        const NeuralTensorDesc inDesc = mInputSlots[npuSlot].desc;
        const NeuralTensorDesc outDesc = mOutputSlots[npuSlot].desc;
        INeuralRuntime* rt = mRuntime.get();

        mSlotJobTokens[npuSlot] = fc.neuralScheduler->Submit([this, rt, inPtr, outPtr, inDesc, outDesc, npuSlot]() {
            std::string err;
            float ms = rt->InferSync(inPtr, inDesc, outPtr, outDesc, err);
            if (ms < 0.0f) {
                {
                    std::lock_guard<std::mutex> lock(mAsyncErrMutex);
                    mAsyncErrorText = err;
                }
                mAsyncRuntimeError.store(true, std::memory_order_release);
            } else {
                mAtomicLastInferMs.store(ms, std::memory_order_relaxed);
                float prevAvg = mAtomicAvgInferMs.load(std::memory_order_relaxed);
                float nextAvg = (prevAvg <= 0.0001f) ? ms : (prevAvg * 0.9f + ms * 0.1f);
                mAtomicAvgInferMs.store(nextAvg, std::memory_order_relaxed);
                mSlotHasOutput[npuSlot].store(true, std::memory_order_release);
            }
        });
    }
}

bool NeuralFeaturePass::NeedsHostSync(const FrameContext& fc) const {
    if (!IsEnabled(fc)) return false;
    if (mUseGpuFallbackThisFrame || !mRuntime || !mRuntime->IsModelLoaded()) return false;
    return GetRequestedExecMode(fc) == NeuralExecMode::SyncZeroFrame;
}

void NeuralFeaturePass::RecordPreHostSync(FrameContext& fc) {
    const uint32_t s = mCurrentGpuSlot;
    RecordGpuPack(fc, s, mInputSlots[s], mGridExtent);
    InsertComputeBufferBarrier(fc.cmd, mInputSlots[s].gpuBuffer.handle, mInputSlots[s].gpuBuffer.size,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
    mSlotViewProj[s] = fc.camera ? fc.camera->GetViewProjJittered() : glm::mat4(1.0f);
}

void NeuralFeaturePass::ExecuteHostSync(FrameContext& fc) {
    const uint32_t s = mCurrentGpuSlot;
    vmaInvalidateAllocation(fc.ctx->GetAllocator(), mInputSlots[s].gpuBuffer.allocation,
                            0, mInputSlots[s].gpuBuffer.size);
    std::string err;
    float ms = mRuntime->InferSync(mInputSlots[s].HostPtr(), mInputSlots[s].desc,
                                   mOutputSlots[s].HostPtr(), mOutputSlots[s].desc, err);
    if (ms < 0.0f) {
        MNR_LOG_WARN("Sync NPU infer failed in '%s' (%s) -> unloading runtime & falling back to GPU Compute", GetName(), err.c_str());
        if (mRuntime) {
            mRuntime->Unload();
            mRuntime.reset();
        }
        mUseGpuFallbackThisFrame = true;
        mStats.activeBackend = NeuralBackendKind::VulkanComputeFallback;
        mStats.usingNpuPath = false;
        mStats.activeDeviceDetail.clear();
        mStats.fallbackReason = err;
    } else {
        mAtomicLastInferMs.store(ms, std::memory_order_relaxed);
        float prevAvg = mAtomicAvgInferMs.load(std::memory_order_relaxed);
        float nextAvg = (prevAvg <= 0.0001f) ? ms : (prevAvg * 0.9f + ms * 0.1f);
        mAtomicAvgInferMs.store(nextAvg, std::memory_order_relaxed);
        vmaFlushAllocation(fc.ctx->GetAllocator(), mOutputSlots[s].gpuBuffer.allocation,
                           0, mOutputSlots[s].gpuBuffer.size);
        mSlotHasOutput[s].store(true, std::memory_order_release);
    }
}

void NeuralFeaturePass::RecordPostHostSync(FrameContext& fc) {
    const uint32_t s = mCurrentGpuSlot;
    if (mUseGpuFallbackThisFrame) {
        RecordGpuFallbackInfer(fc, s, mInputSlots[s], mOutputSlots[s], mGridExtent);
        InsertComputeBufferBarrier(fc.cmd, mOutputSlots[s].gpuBuffer.handle, mOutputSlots[s].gpuBuffer.size,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    } else {
        InsertComputeBufferBarrier(fc.cmd, mOutputSlots[s].gpuBuffer.handle, mOutputSlots[s].gpuBuffer.size,
                                   VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
    RecordGpuApply(fc, s, mOutputSlots[s], mGridExtent, mSlotViewProj[s]);
    ++mPassFrameCounter;
}

void NeuralFeaturePass::Execute(FrameContext& fc) {
    if (!IsEnabled(fc)) return;

    const uint32_t s = mCurrentGpuSlot;
    const glm::mat4 currVp = fc.camera ? fc.camera->GetViewProjJittered() : glm::mat4(1.0f);

    if (mUseGpuFallbackThisFrame || !mSlotHasOutput[s].load(std::memory_order_acquire)) {
        // Pure GPU Compute fallback path (also cleanly warms up the first 3 frames of AsyncPipelined mode!)
        RecordGpuPack(fc, s, mInputSlots[s], mGridExtent);
        InsertComputeBufferBarrier(fc.cmd, mInputSlots[s].gpuBuffer.handle, mInputSlots[s].gpuBuffer.size,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT);

        RecordGpuFallbackInfer(fc, s, mInputSlots[s], mOutputSlots[s], mGridExtent);
        InsertComputeBufferBarrier(fc.cmd, mOutputSlots[s].gpuBuffer.handle, mOutputSlots[s].gpuBuffer.size,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

        mSlotViewProj[s] = currVp;
        RecordGpuApply(fc, s, mOutputSlots[s], mGridExtent, currVp);
    } else {
        // Zero-bubble AsyncPipelined NPU steady state:
        // 1. Apply freshly completed NPU output from mOutputSlots[s] FIRST while mInputSlots[s] still holds
        //    its exact matching 3D tap positions & normals (enables exact 3D disocclusion rejection!).
        // 2. Pack current frame's G-Buffer (Depth + Normal, untouched by Apply) into mInputSlots[s] for NPU!
        const glm::mat4 tensorVp = mSlotViewProj[s];
        InsertComputeBufferBarrier(fc.cmd, mOutputSlots[s].gpuBuffer.handle, mOutputSlots[s].gpuBuffer.size,
                                   VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        RecordGpuApply(fc, s, mOutputSlots[s], mGridExtent, tensorVp);

        InsertComputeBufferBarrier(fc.cmd, mInputSlots[s].gpuBuffer.handle, mInputSlots[s].gpuBuffer.size,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        RecordGpuPack(fc, s, mInputSlots[s], mGridExtent);
        InsertComputeBufferBarrier(fc.cmd, mInputSlots[s].gpuBuffer.handle, mInputSlots[s].gpuBuffer.size,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        mSlotViewProj[s] = currVp;
    }

    ++mPassFrameCounter;
}

} // namespace mnr
