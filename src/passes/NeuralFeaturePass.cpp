#include "passes/NeuralFeaturePass.h"
#include "core/Log.h"
#include "neural/NeuralJobScheduler.h"
#include "scene/Camera.h"

#include <algorithm>
#include <cstring>

namespace mnr {

namespace {

std::string SanitizeTraceValue(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '"') out.push_back('\'');
        else if (c < 0x20u) out.push_back(' ');
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

std::string DescribeTensorDtypeLayout(const NeuralTensorDesc& desc) {
    const char* dtypeStr = (desc.dtype == NeuralDType::Float16) ? "FP16"
                         : (desc.dtype == NeuralDType::Int8)    ? "INT8"
                                                                : "FP32";
    const char* layoutStr = (desc.layout == NeuralTensorLayout::NHWC) ? "NHWC" : "NCHW";
    return std::string(dtypeStr) + "_" + layoutStr;
}

std::string DescribeTensorPath(const NeuralTensorBuffer& inSlot, bool boundZeroCopy) {
    const char* dtypeStr = (inSlot.desc.dtype == NeuralDType::Float16) ? "FP16"
                         : (inSlot.desc.dtype == NeuralDType::Int8)    ? "INT8"
                                                                       : "FP32";
    const char* layoutStr = (inSlot.desc.layout == NeuralTensorLayout::NHWC) ? "NHWC" : "NCHW";
    if (inSlot.isZeroCopyHandle && boundZeroCopy) {
#if defined(MNR_PLATFORM_ANDROID)
        return std::string("AHardwareBuffer Zero-Copy (") + dtypeStr + " " + layoutStr + ")";
#elif defined(MNR_PLATFORM_IOS)
        return std::string("IOSurface Zero-Copy (") + dtypeStr + " " + layoutStr + ")";
#else
        return std::string("External Zero-Copy (") + dtypeStr + " " + layoutStr + ")";
#endif
    }
    if (boundZeroCopy) {
#if defined(MNR_PLATFORM_IOS)
        return std::string("Unified MTLBuffer Zero-Copy (") + dtypeStr + " " + layoutStr + ")";
#else
        return std::string("Zero-Copy Direct (") + dtypeStr + " " + layoutStr + ")";
#endif
    }
    return std::string("Host Staging (") + dtypeStr + " " + layoutStr + ")";
}

} // namespace

void NeuralFeaturePass::Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    mStats.featureName = GetName();
    mSupportsForeignQueue = ctx.GetCaps().supportsExternalMemoryForeign;
    mGraphicsQueueFamily = ctx.GetGraphicsQueueFamily();
    mGridExtent = ComputeGridExtent(targets);
    AllocateTensorSlots(ctx, mGridExtent, NeuralTensorSpec{}, NeuralTensorSpec{});
    OnFeatureInitialize(ctx, targets);
    OnTensorSlotsAllocated(ctx, mInputSlots, mOutputSlots);
}

void NeuralFeaturePass::OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    VkExtent2D nextGrid = ComputeGridExtent(targets);
    bool reallocated = false;
    if (nextGrid.width != mGridExtent.width || nextGrid.height != mGridExtent.height) {
        mGridExtent = nextGrid;
        AllocateTensorSlots(ctx, mGridExtent, mAllocatedInSpec, mAllocatedOutSpec);
        reallocated = true;
    }
    mPassFrameCounter = 0;
    for (auto& f : mSlotHasOutput) f.store(false, std::memory_order_release);
    mSlotJobTokens.fill(0);
    mSlotLightingVersion.fill(0);
    OnFeatureResize(ctx, targets);
    if (reallocated) {
        OnTensorSlotsAllocated(ctx, mInputSlots, mOutputSlots);
        if (mRuntime && mRuntime->IsModelLoaded() && mRuntime->SupportsDynamicShapes() &&
            mRuntime->SupportsZeroCopyHandles()) {
            TryBindZeroCopySlots(ctx);
        }
    }
}

void NeuralFeaturePass::Destroy(VulkanContext& ctx) {
    if (mRuntime) {
        mRuntime->UnbindZeroCopySlots();
        mRuntime->Unload();
        mRuntime.reset();
    }
    mZeroCopySlotsBound = false;
    OnFeatureDestroy(ctx);
    DestroyTensorSlots(ctx);
    mRuntimeInitialized = false;
}

NeuralBufferView NeuralFeaturePass::MakeBufferView(const NeuralTensorBuffer& slot, uint32_t slotIdx) const {
    NeuralBufferView v{};
    v.hostPtr = slot.RawHostPtr();
    v.nativeHandle = slot.nativeSharedHandle;
    v.byteSize = slot.desc.ByteSize();
    v.slotIndex = slotIdx;
    v.desc = slot.desc;
    return v;
}

void NeuralFeaturePass::FlushTensorForGpu(VulkanContext& ctx, const NeuralTensorBuffer& slot) const {
    if (!slot.gpuBuffer.IsExternalMemory() && slot.gpuBuffer.allocation != VK_NULL_HANDLE) {
        vmaFlushAllocation(ctx.GetAllocator(), slot.gpuBuffer.allocation, 0, slot.gpuBuffer.size);
    }
}

void NeuralFeaturePass::InvalidateTensorForCpu(VulkanContext& ctx, const NeuralTensorBuffer& slot) const {
    if (!slot.gpuBuffer.IsExternalMemory() && slot.gpuBuffer.allocation != VK_NULL_HANDLE) {
        vmaInvalidateAllocation(ctx.GetAllocator(), slot.gpuBuffer.allocation, 0, slot.gpuBuffer.size);
    }
}

void NeuralFeaturePass::AllocateTensorSlots(VulkanContext& ctx, VkExtent2D gridExtent,
                                            const NeuralTensorSpec& inSpec, const NeuralTensorSpec& outSpec) {
    if (mRuntime && mZeroCopySlotsBound) {
        mRuntime->UnbindZeroCopySlots();
        mZeroCopySlotsBound = false;
    }
    DestroyTensorSlots(ctx);

    const uint32_t inCh = GetInputChannels();
    const uint32_t outCh = GetOutputChannels();

    NeuralTensorDesc inDesc{};
    inDesc.name = "input";
    inDesc.shape = {1, static_cast<int64_t>(inCh), static_cast<int64_t>(gridExtent.height), static_cast<int64_t>(gridExtent.width)};
    inDesc.dtype = inSpec.dtype;
    inDesc.layout = inSpec.layout;

    NeuralTensorDesc outDesc{};
    outDesc.name = "output";
    outDesc.shape = {1, static_cast<int64_t>(outCh), static_cast<int64_t>(gridExtent.height), static_cast<int64_t>(gridExtent.width)};
    outDesc.dtype = outSpec.dtype;
    outDesc.layout = outSpec.layout;

    const VkDeviceSize inBytes = std::max<VkDeviceSize>(inDesc.ByteSize(), 64);
    const VkDeviceSize outBytes = std::max<VkDeviceSize>(outDesc.ByteSize(), 64);

    bool allocatedZeroCopy = false;
    const bool wantsFp16 = (inSpec.dtype == NeuralDType::Float16 || outSpec.dtype == NeuralDType::Float16);
    const bool unsupportedFp32Nhwc =
        (inSpec.dtype == NeuralDType::Float32 && inSpec.layout == NeuralTensorLayout::NHWC) ||
        (outSpec.dtype == NeuralDType::Float32 && outSpec.layout == NeuralTensorLayout::NHWC);
    const bool oddFp16Width = wantsFp16 && ((gridExtent.width & 1u) != 0u);
    if (oddFp16Width) {
        MNR_LOG_WARN("Odd grid width (%u) unsupported for FP16 pair-packed GI shaders -> using FP32 NCHW",
                     gridExtent.width);
    }

    if (inSpec.prefersZeroCopyHandle && outSpec.prefersZeroCopyHandle &&
        !mZeroCopyAllocFailed && !unsupportedFp32Nhwc && !oddFp16Width) {
        bool allOk = true;
        for (uint32_t i = 0; i < kSlotCount; ++i) {
            mInputSlots[i].desc = inDesc;
            mOutputSlots[i].desc = outDesc;
#if defined(MNR_PLATFORM_ANDROID)
            bool okIn = rhi::CreateExternalAhbBuffer(
                ctx, inBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                mInputSlots[i].gpuBuffer, &mInputSlots[i].nativeSharedHandle, "NeuralTensorInAHB");
            bool okOut = okIn && rhi::CreateExternalAhbBuffer(
                ctx, outBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                mOutputSlots[i].gpuBuffer, &mOutputSlots[i].nativeSharedHandle, "NeuralTensorOutAHB");
#elif defined(MNR_PLATFORM_IOS)
            bool okIn = rhi::CreateExternalIosSurfaceBuffer(
                ctx, inBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                mInputSlots[i].gpuBuffer, &mInputSlots[i].nativeSharedHandle, "NeuralTensorInIOSurface");
            bool okOut = okIn && rhi::CreateExternalIosSurfaceBuffer(
                ctx, outBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                mOutputSlots[i].gpuBuffer, &mOutputSlots[i].nativeSharedHandle, "NeuralTensorOutIOSurface");
#else
            bool okIn = false;
            bool okOut = false;
#endif
            if (!okIn || !okOut) {
                allOk = false;
                break;
            }
            mInputSlots[i].isZeroCopyHandle = true;
            mOutputSlots[i].isZeroCopyHandle = true;
        }

        if (allOk) {
            allocatedZeroCopy = true;
            // Zero-initialize BOTH input and output slots on GPU (prevents uninitialized ION/gralloc
            // garbage from triggering NaN/Inf failures during bind-time NPU smoke probes!)
            ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
                for (uint32_t i = 0; i < kSlotCount; ++i) {
                    vkCmdFillBuffer(cmd, mInputSlots[i].gpuBuffer.handle, 0, VK_WHOLE_SIZE, 0u);
                    vkCmdFillBuffer(cmd, mOutputSlots[i].gpuBuffer.handle, 0, VK_WHOLE_SIZE, 0u);
                }
            });
            MNR_LOG_INFO("Allocated %u zero-copy shared neural tensor slots (%ux%u, in=%.1f KB, out=%.1f KB)",
                         kSlotCount, gridExtent.width, gridExtent.height,
                         inBytes / 1024.0, outBytes / 1024.0);
        } else {
            DestroyTensorSlots(ctx);
            mZeroCopyAllocFailed = true;
            MNR_LOG_WARN("Zero-copy external tensor allocation unavailable on this driver -> falling back to VMA host-mapped slots");
        }
    }

    if (!allocatedZeroCopy) {
        // Keep VMA fallback slots in canonical FP32 NCHW on non-iOS platforms (or when odd/FP32-NHWC).
#if !defined(MNR_PLATFORM_IOS)
        if (inSpec.prefersZeroCopyHandle || outSpec.prefersZeroCopyHandle || unsupportedFp32Nhwc || oddFp16Width) {
            inDesc.dtype = NeuralDType::Float32;
            inDesc.layout = NeuralTensorLayout::NCHW;
            outDesc.dtype = NeuralDType::Float32;
            outDesc.layout = NeuralTensorLayout::NCHW;
        }
#else
        if (unsupportedFp32Nhwc || oddFp16Width) {
            inDesc.dtype = NeuralDType::Float32;
            inDesc.layout = NeuralTensorLayout::NCHW;
            outDesc.dtype = NeuralDType::Float32;
            outDesc.layout = NeuralTensorLayout::NCHW;
        }
#endif
        const VkDeviceSize vmaInBytes = std::max<VkDeviceSize>(inDesc.ByteSize(), 64);
        const VkDeviceSize vmaOutBytes = std::max<VkDeviceSize>(outDesc.ByteSize(), 64);

        for (uint32_t i = 0; i < kSlotCount; ++i) {
            mInputSlots[i].desc = inDesc;
            mInputSlots[i].isZeroCopyHandle = false;
            mInputSlots[i].nativeSharedHandle = nullptr;
            mInputSlots[i].gpuBuffer = rhi::CreateBuffer(
                ctx, vmaInBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_GPU_TO_CPU, true, "NeuralTensorIn");

            mOutputSlots[i].desc = outDesc;
            mOutputSlots[i].isZeroCopyHandle = false;
            mOutputSlots[i].nativeSharedHandle = nullptr;
            mOutputSlots[i].gpuBuffer = rhi::CreateBuffer(
                ctx, vmaOutBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VMA_MEMORY_USAGE_CPU_TO_GPU, true, "NeuralTensorOut");

            if (mOutputSlots[i].gpuBuffer.mapped) {
                std::memset(mOutputSlots[i].gpuBuffer.mapped, 0, static_cast<size_t>(vmaOutBytes));
                FlushTensorForGpu(ctx, mOutputSlots[i]);
            }
        }
    }

    for (uint32_t i = 0; i < kSlotCount; ++i) {
        mSlotJobTokens[i] = 0;
        mSlotHasOutput[i].store(false, std::memory_order_release);
        mSlotLightingVersion[i] = 0;
        mInReleasedToForeign[i] = false;
        mOutReleasedToForeign[i] = false;
    }

    mAllocatedInSpec = {inDesc.dtype, inDesc.layout, allocatedZeroCopy};
    mAllocatedOutSpec = {outDesc.dtype, outDesc.layout, allocatedZeroCopy};
    mStats.gridWidth = gridExtent.width;
    mStats.gridHeight = gridExtent.height;
    mStats.usingZeroCopy = false;
    mStats.tensorDtypeLayout = DescribeTensorDtypeLayout(mInputSlots[0].desc);
    mStats.tensorMemoryPath = DescribeTensorPath(mInputSlots[0], false);
}

void NeuralFeaturePass::DestroyTensorSlots(VulkanContext& ctx) {
    for (uint32_t i = 0; i < kSlotCount; ++i) {
        // Destroy VkBuffer & VkDeviceMemory BEFORE releasing external native handle (required for IOSurface host import)
        rhi::DestroyBuffer(ctx, mInputSlots[i].gpuBuffer);
        rhi::DestroyBuffer(ctx, mOutputSlots[i].gpuBuffer);
#if defined(MNR_PLATFORM_ANDROID)
        rhi::ReleaseExternalAhbHandle(mInputSlots[i].nativeSharedHandle);
        rhi::ReleaseExternalAhbHandle(mOutputSlots[i].nativeSharedHandle);
#elif defined(MNR_PLATFORM_IOS)
        rhi::ReleaseExternalIosSurfaceHandle(mInputSlots[i].nativeSharedHandle);
        rhi::ReleaseExternalIosSurfaceHandle(mOutputSlots[i].nativeSharedHandle);
#else
        mInputSlots[i].nativeSharedHandle = nullptr;
        mOutputSlots[i].nativeSharedHandle = nullptr;
#endif
        mInputSlots[i].isZeroCopyHandle = false;
        mOutputSlots[i].isZeroCopyHandle = false;
        mSlotJobTokens[i] = 0;
        mSlotHasOutput[i].store(false, std::memory_order_release);
        mInReleasedToForeign[i] = false;
        mOutReleasedToForeign[i] = false;
    }
}

void NeuralFeaturePass::TryBindZeroCopySlots(VulkanContext& ctx) {
    mZeroCopySlotsBound = false;
    if (!mRuntime || !mRuntime->IsModelLoaded() || !mRuntime->SupportsZeroCopyHandles()) {
        mStats.usingZeroCopy = false;
        mStats.tensorMemoryPath = DescribeTensorPath(mInputSlots[0], false);
        return;
    }

    std::vector<NeuralBufferView> inViews(kSlotCount);
    std::vector<NeuralBufferView> outViews(kSlotCount);
    for (uint32_t i = 0; i < kSlotCount; ++i) {
        inViews[i] = MakeBufferView(mInputSlots[i], i);
        outViews[i] = MakeBufferView(mOutputSlots[i], i);
    }

    // Release slot 0 to FOREIGN_EXT before BindZeroCopySlots runs its bind-time NPU smoke probe
    // so the GPU zero-fill writes are flushed to external DRAM and queue ownership matches Vulkan spec!
    if (mSupportsForeignQueue && mInputSlots[0].gpuBuffer.usesForeignQueue &&
        (!mInReleasedToForeign[0] || !mOutReleasedToForeign[0])) {
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            auto releaseInit = [&](const NeuralTensorBuffer& slot, bool& flag) {
                if (flag) return;
                VkBufferMemoryBarrier b{};
                b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                b.dstAccessMask = 0;
                b.srcQueueFamilyIndex = mGraphicsQueueFamily;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
                b.buffer = slot.gpuBuffer.handle;
                b.offset = 0;
                b.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(cmd,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                     0, 0, nullptr, 1, &b, 0, nullptr);
                flag = true;
            };
            releaseInit(mInputSlots[0], mInReleasedToForeign[0]);
            releaseInit(mOutputSlots[0], mOutReleasedToForeign[0]);
        });
    }

    std::string bindErr;
    if (mRuntime->BindZeroCopySlots(inViews, outViews, bindErr)) {
        mZeroCopySlotsBound = true;
        mStats.usingZeroCopy = true;
        mStats.tensorMemoryPath = DescribeTensorPath(mInputSlots[0], true);
        mStats.activeDeviceDetail = mRuntime->GetActiveDeviceDetail();
        return;
    }

    // Zero-copy binding rejected by NPU driver -> gracefully downgrade tensor slots to host FP32 NCHW
    MNR_LOG_WARN("Zero-copy NPU bind rejected (%s) -> reverting to host-mapped FP32 NCHW slots", bindErr.c_str());
    const NeuralTensorSpec fallbackSpec{};
    if (mAllocatedInSpec != fallbackSpec || mAllocatedOutSpec != fallbackSpec) {
        ctx.WaitIdle();
        AllocateTensorSlots(ctx, mGridExtent, fallbackSpec, fallbackSpec);
        OnTensorSlotsAllocated(ctx, mInputSlots, mOutputSlots);
    }
    mStats.usingZeroCopy = false;
    mStats.tensorMemoryPath = DescribeTensorPath(mInputSlots[0], false);
    mStats.activeDeviceDetail = mRuntime->GetActiveDeviceDetail();
}

void NeuralFeaturePass::ResetAsyncPipeline(NeuralJobScheduler* scheduler, VulkanContext* ctx) {
    if (scheduler) {
        scheduler->FlushAll();
    }
    if (ctx) {
        ctx->WaitIdle();
    }
    mPassFrameCounter = 0;
    mSlotJobTokens.fill(0);
    mSlotLightingVersion.fill(0);
    for (auto& f : mSlotHasOutput) f.store(false, std::memory_order_release);
}

void NeuralFeaturePass::LogExecutionTrace(const char* eventTag) const {
    const char* execModeStr = (mStats.execMode == NeuralExecMode::AsyncPipelined) ? "async" : "sync";
    const std::string devStr = SanitizeTraceValue(!mStats.activeDeviceDetail.empty()
                                                      ? mStats.activeDeviceDetail
                                                      : std::string(NeuralBackendName(mStats.activeBackend)));
    const std::string modelStr = SanitizeTraceValue(mStats.modelSource);
    const std::string fbStr = SanitizeTraceValue(mStats.fallbackReason);
    MNR_LOG_INFO("MNR_EXEC_TRACE feature=gi event=%s requested=%s actual=%s is_hw_npu=%d is_ext_rt=%d fp16=%d zero_copy=%d dtype_layout=%s exec_mode=%s grid=%ux%u fell_back=%d fallback_count=%u tod_version=%llu stale_rejects=%u device=\"%s\" model=\"%s\" fallback_reason=\"%s\"",
                 eventTag,
                 NeuralBackendId(mStats.requestedBackend),
                 NeuralBackendId(mStats.activeBackend),
                 mStats.usingHardwareNpu ? 1 : 0,
                 mStats.usingExternalRuntime ? 1 : 0,
                 mStats.usingFp16Compute ? 1 : 0,
                 mStats.usingZeroCopy ? 1 : 0,
                 mStats.tensorDtypeLayout.c_str(),
                 execModeStr,
                 mStats.gridWidth, mStats.gridHeight,
                 mStats.fellBackFromRequest ? 1 : 0,
                 mStats.fallbackCount,
                 static_cast<unsigned long long>(mStats.lightingVersion),
                 mStats.staleVersionRejects,
                 devStr.c_str(),
                 modelStr.c_str(),
                 fbStr.c_str());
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
                                            NeuralBackendKind preference,
                                            const FrameContext* fc) {
    ResetAsyncPipeline(scheduler, &ctx);
    if (mRuntime) {
        mRuntime->UnbindZeroCopySlots();
        mRuntime->Unload();
        mRuntime.reset();
    }
    mZeroCopySlotsBound = false;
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

    NeuralTensorSpec desiredIn{};
    NeuralTensorSpec desiredOut{};
    if (mRuntime && mRuntime->IsModelLoaded()) {
        desiredIn = mRuntime->GetPreferredInputSpec();
        desiredOut = mRuntime->GetPreferredOutputSpec();
        if (mZeroCopyAllocFailed && desiredIn.prefersZeroCopyHandle) {
#if !defined(MNR_PLATFORM_IOS)
            desiredIn = NeuralTensorSpec{};
            desiredOut = NeuralTensorSpec{};
#else
            desiredIn.prefersZeroCopyHandle = false;
            desiredOut.prefersZeroCopyHandle = false;
#endif
        }
    }

    if (desiredIn != mAllocatedInSpec || desiredOut != mAllocatedOutSpec) {
        ctx.WaitIdle();
        AllocateTensorSlots(ctx, mGridExtent, desiredIn, desiredOut);
        OnTensorSlotsAllocated(ctx, mInputSlots, mOutputSlots);
    }

    if (mRuntime && mRuntime->IsModelLoaded()) {
        mStats.activeBackend = mRuntime->GetKind();
        mStats.usingExternalRuntime = true;
        mStats.usingHardwareNpu = IsDedicatedHardwareNpuKind(mStats.activeBackend);
        mStats.fellBackFromRequest =
            (preference != NeuralBackendKind::Auto && mStats.activeBackend != preference);
        if (mStats.fellBackFromRequest) {
            ++mStats.fallbackCount;
        }
        mStats.fallbackReason = fallbackReason;
        TryBindZeroCopySlots(ctx);
        mStats.tensorDtypeLayout = DescribeTensorDtypeLayout(mInputSlots[0].desc);
        mStats.activeDeviceDetail = mRuntime->GetActiveDeviceDetail();
    } else {
        mRuntime.reset();
        mStats.activeBackend = NeuralBackendKind::VulkanComputeFallback;
        mStats.usingExternalRuntime = false;
        mStats.usingHardwareNpu = false;
        mStats.usingZeroCopy = false;
        mStats.fellBackFromRequest =
            (preference != NeuralBackendKind::Auto && preference != NeuralBackendKind::VulkanComputeFallback);
        if (mStats.fellBackFromRequest) {
            ++mStats.fallbackCount;
        }
        mStats.activeDeviceDetail = ctx.GetCaps().deviceName;
        mStats.tensorDtypeLayout = DescribeTensorDtypeLayout(mInputSlots[0].desc);
        mStats.tensorMemoryPath = DescribeTensorPath(mInputSlots[0], false);
        mStats.fallbackReason = fallbackReason;
    }
    mRuntimeInitialized = true;
    if (fc) {
        mCurrentLightingVersion = GetCurrentLightingVersion(*fc);
        mStats.lightingVersion = mCurrentLightingVersion;
        mStats.execMode = GetRequestedExecMode(*fc);
    } else {
        mStats.lightingVersion = mCurrentLightingVersion;
    }
    LogExecutionTrace("runtime_init");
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
        ResetAsyncPipeline(fc.neuralScheduler, fc.ctx);
        if (mRuntime) {
            mRuntime->UnbindZeroCopySlots();
            mRuntime->Unload();
            mRuntime.reset();
        }
        mZeroCopySlotsBound = false;
        mStats.activeBackend = NeuralBackendKind::VulkanComputeFallback;
        mStats.usingExternalRuntime = false;
        mStats.usingHardwareNpu = false;
        mStats.usingZeroCopy = false;
        mStats.fellBackFromRequest = true;
        ++mStats.fallbackCount;
        mStats.activeDeviceDetail = fc.ctx ? fc.ctx->GetCaps().deviceName : std::string();
        mStats.tensorDtypeLayout = DescribeTensorDtypeLayout(mInputSlots[0].desc);
        mStats.tensorMemoryPath = DescribeTensorPath(mInputSlots[0], false);
        mStats.fallbackReason = "Runtime error -> GPU Fallback: " + errCopy;
        LogExecutionTrace("async_runtime_fallback");
        return;
    }

    if (needReload) {
        ApplyRuntimePackage(*fc.ctx, fc.neuralRuntime, fc.neuralScheduler, pkg, desiredPref, &fc);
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

void NeuralFeaturePass::ReleaseBufferToExternal(VkCommandBuffer cmd, const NeuralTensorBuffer& slot,
                                                bool& releasedFlag, VkAccessFlags srcWriteAccess) {
    if (mSupportsForeignQueue && slot.gpuBuffer.usesForeignQueue) {
        if (releasedFlag) return;
        VkBufferMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        b.srcAccessMask = srcWriteAccess;
        b.dstAccessMask = 0;
        b.srcQueueFamilyIndex = mGraphicsQueueFamily;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        b.buffer = slot.gpuBuffer.handle;
        b.offset = 0;
        b.size = slot.gpuBuffer.size;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 1, &b, 0, nullptr);
        releasedFlag = true;
    } else if (srcWriteAccess != 0) {
        InsertComputeBufferBarrier(cmd, slot.gpuBuffer.handle, slot.gpuBuffer.size,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, srcWriteAccess,
                                   VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    }
}

void NeuralFeaturePass::AcquireBufferFromExternal(VkCommandBuffer cmd, const NeuralTensorBuffer& slot,
                                                  bool& releasedFlag, VkAccessFlags dstAccess) {
    if (mSupportsForeignQueue && slot.gpuBuffer.usesForeignQueue) {
        if (!releasedFlag) return;
        VkBufferMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        b.srcAccessMask = 0;
        b.dstAccessMask = dstAccess;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        b.dstQueueFamilyIndex = mGraphicsQueueFamily;
        b.buffer = slot.gpuBuffer.handle;
        b.offset = 0;
        b.size = slot.gpuBuffer.size;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 1, &b, 0, nullptr);
        releasedFlag = false;
    } else {
        InsertComputeBufferBarrier(cmd, slot.gpuBuffer.handle, slot.gpuBuffer.size,
                                   VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dstAccess);
    }
}

void NeuralFeaturePass::OnPreFrame(FrameContext& fc) {
    if (!IsEnabled(fc)) {
        if (mWasEnabledLastFrame) {
            ResetAsyncPipeline(fc.neuralScheduler, fc.ctx);
            mWasEnabledLastFrame = false;
        }
        return;
    }

    OnFeaturePreFrame(fc);
    EnsureRuntimeMatchesRequest(fc);
    mCurrentLightingVersion = GetCurrentLightingVersion(fc);
    mStats.lightingVersion = mCurrentLightingVersion;
    NeuralExecMode mode = GetRequestedExecMode(fc);
    if (!mWasEnabledLastFrame || mode != mLastExecMode) {
        ResetAsyncPipeline(fc.neuralScheduler, fc.ctx);
        mLastExecMode = mode;
        mWasEnabledLastFrame = true;
        mStats.execMode = mode;
        LogExecutionTrace("exec_mode_active");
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
        // Rotate across kSlotCount (>= kMaxFramesInFlight) so consecutive in-flight frames never collide on UBO/SSBOs!
        mCurrentGpuSlot = fc.frameIndex % kSlotCount;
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
        FlushTensorForGpu(*fc.ctx, mOutputSlots[gpuSlot]);
    }

    // 2. Kick async NPU inference on npuSlot = (N-2)%3 (which GPU guaranteed finished packing 2 frames ago!)
    if (mPassFrameCounter >= 2 && fc.neuralScheduler) {
        const uint32_t npuSlot = static_cast<uint32_t>((mPassFrameCounter - 2) % kSlotCount);
        if (mSlotJobTokens[npuSlot] != 0) {
            fc.neuralScheduler->WaitJob(mSlotJobTokens[npuSlot]);
            mSlotJobTokens[npuSlot] = 0;
        }
        // Skip wasting NPU work on stale lighting-version input after a discrete TOD/preset jump.
        if (mSlotLightingVersion[npuSlot] != mCurrentLightingVersion) {
            mSlotHasOutput[npuSlot].store(false, std::memory_order_release);
        } else {
            InvalidateTensorForCpu(*fc.ctx, mInputSlots[npuSlot]);

            const NeuralBufferView inView = MakeBufferView(mInputSlots[npuSlot], npuSlot);
            NeuralBufferView outView = MakeBufferView(mOutputSlots[npuSlot], npuSlot);
            INeuralRuntime* rt = mRuntime.get();

            mSlotJobTokens[npuSlot] = fc.neuralScheduler->Submit([this, rt, inView, outView, npuSlot]() mutable {
                std::string err;
                float ms = rt->InferBuffersSync(inView, outView, err);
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
}

bool NeuralFeaturePass::NeedsHostSync(const FrameContext& fc) const {
    if (!IsEnabled(fc)) return false;
    if (mUseGpuFallbackThisFrame || !mRuntime || !mRuntime->IsModelLoaded()) return false;
    return GetRequestedExecMode(fc) == NeuralExecMode::SyncZeroFrame;
}

void NeuralFeaturePass::RecordPreHostSync(FrameContext& fc) {
    const uint32_t s = mCurrentGpuSlot;
    AcquireBufferFromExternal(fc.cmd, mInputSlots[s], mInReleasedToForeign[s], VK_ACCESS_SHADER_WRITE_BIT);
    RecordGpuPack(fc, s, mInputSlots[s], mGridExtent);
    ReleaseBufferToExternal(fc.cmd, mInputSlots[s], mInReleasedToForeign[s], VK_ACCESS_SHADER_WRITE_BIT);
    ReleaseBufferToExternal(fc.cmd, mOutputSlots[s], mOutReleasedToForeign[s], 0);
    mSlotViewProj[s] = fc.camera ? fc.camera->GetViewProjJittered() : glm::mat4(1.0f);
    mSlotLightingVersion[s] = mCurrentLightingVersion;
}

void NeuralFeaturePass::ExecuteHostSync(FrameContext& fc) {
    const uint32_t s = mCurrentGpuSlot;
    InvalidateTensorForCpu(*fc.ctx, mInputSlots[s]);
    const NeuralBufferView inView = MakeBufferView(mInputSlots[s], s);
    NeuralBufferView outView = MakeBufferView(mOutputSlots[s], s);
    std::string err;
    float ms = mRuntime->InferBuffersSync(inView, outView, err);
    if (ms < 0.0f) {
        MNR_LOG_WARN("Sync NPU infer failed in '%s' (%s) -> unloading runtime & falling back to GPU Compute", GetName(), err.c_str());
        if (mRuntime) {
            mRuntime->UnbindZeroCopySlots();
            mRuntime->Unload();
            mRuntime.reset();
        }
        mZeroCopySlotsBound = false;
        mUseGpuFallbackThisFrame = true;
        mStats.activeBackend = NeuralBackendKind::VulkanComputeFallback;
        mStats.usingExternalRuntime = false;
        mStats.usingHardwareNpu = false;
        mStats.usingZeroCopy = false;
        mStats.fellBackFromRequest = true;
        ++mStats.fallbackCount;
        mStats.activeDeviceDetail = fc.ctx ? fc.ctx->GetCaps().deviceName : std::string();
        mStats.tensorDtypeLayout = DescribeTensorDtypeLayout(mInputSlots[0].desc);
        mStats.tensorMemoryPath = DescribeTensorPath(mInputSlots[0], false);
        mStats.fallbackReason = err;
        LogExecutionTrace("sync_runtime_fallback");
    } else {
        mAtomicLastInferMs.store(ms, std::memory_order_relaxed);
        float prevAvg = mAtomicAvgInferMs.load(std::memory_order_relaxed);
        float nextAvg = (prevAvg <= 0.0001f) ? ms : (prevAvg * 0.9f + ms * 0.1f);
        mAtomicAvgInferMs.store(nextAvg, std::memory_order_relaxed);
        FlushTensorForGpu(*fc.ctx, mOutputSlots[s]);
        mSlotHasOutput[s].store(true, std::memory_order_release);
    }
}

void NeuralFeaturePass::RecordPostHostSync(FrameContext& fc) {
    const uint32_t s = mCurrentGpuSlot;
    if (mUseGpuFallbackThisFrame) {
        AcquireBufferFromExternal(fc.cmd, mInputSlots[s], mInReleasedToForeign[s], VK_ACCESS_SHADER_READ_BIT);
        AcquireBufferFromExternal(fc.cmd, mOutputSlots[s], mOutReleasedToForeign[s], VK_ACCESS_SHADER_WRITE_BIT);
        RecordGpuFallbackInfer(fc, s, mInputSlots[s], mOutputSlots[s], mGridExtent);
        InsertComputeBufferBarrier(fc.cmd, mOutputSlots[s].gpuBuffer.handle, mOutputSlots[s].gpuBuffer.size,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    } else {
        AcquireBufferFromExternal(fc.cmd, mInputSlots[s], mInReleasedToForeign[s], VK_ACCESS_SHADER_READ_BIT);
        AcquireBufferFromExternal(fc.cmd, mOutputSlots[s], mOutReleasedToForeign[s], VK_ACCESS_SHADER_READ_BIT);
    }
    RecordGpuApply(fc, s, mOutputSlots[s], mGridExtent, mSlotViewProj[s]);
    ++mPassFrameCounter;
}

void NeuralFeaturePass::Execute(FrameContext& fc) {
    if (!IsEnabled(fc)) return;

    const uint32_t s = mCurrentGpuSlot;
    const glm::mat4 currVp = fc.camera ? fc.camera->GetViewProjJittered() : glm::mat4(1.0f);
    const bool slotReady = mSlotHasOutput[s].load(std::memory_order_acquire);
    const bool versionFresh = (mSlotLightingVersion[s] == mCurrentLightingVersion);
    if (!mUseGpuFallbackThisFrame && slotReady && !versionFresh) {
        ++mStaleVersionRejects;
        mStats.staleVersionRejects = mStaleVersionRejects;
    }

    if (mUseGpuFallbackThisFrame || !slotReady || !versionFresh) {
        // Pure GPU Compute fallback path — also cleanly warms up the first 3 frames of AsyncPipelined mode
        // AND serves zero-ghosting current-frame transitions whenever a discrete TOD/preset jump invalidates
        // older async slots (while preserving full slot ownership & WaitJob invariants!).
        AcquireBufferFromExternal(fc.cmd, mInputSlots[s], mInReleasedToForeign[s], VK_ACCESS_SHADER_WRITE_BIT);
        AcquireBufferFromExternal(fc.cmd, mOutputSlots[s], mOutReleasedToForeign[s], VK_ACCESS_SHADER_WRITE_BIT);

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
        mSlotLightingVersion[s] = mCurrentLightingVersion;
        mSlotHasOutput[s].store(false, std::memory_order_release);
        RecordGpuApply(fc, s, mOutputSlots[s], mGridExtent, currVp);

        // If warming up or recovering AsyncPipelined NPU, release both slots to FOREIGN so NPU reads flushed GPU writes cleanly!
        if (!mUseGpuFallbackThisFrame) {
            ReleaseBufferToExternal(fc.cmd, mInputSlots[s], mInReleasedToForeign[s], VK_ACCESS_SHADER_WRITE_BIT);
            ReleaseBufferToExternal(fc.cmd, mOutputSlots[s], mOutReleasedToForeign[s], VK_ACCESS_SHADER_WRITE_BIT);
        }
    } else {
        // Zero-bubble AsyncPipelined NPU steady state:
        // 1. Acquire NPU-written output & prior input from FOREIGN (invalidates GPU L2), then Apply!
        // 2. Pack current frame's G-Buffer into mInputSlots[s] and release both slots back to FOREIGN for NPU!
        const glm::mat4 tensorVp = mSlotViewProj[s];
        AcquireBufferFromExternal(fc.cmd, mInputSlots[s], mInReleasedToForeign[s], VK_ACCESS_SHADER_READ_BIT);
        AcquireBufferFromExternal(fc.cmd, mOutputSlots[s], mOutReleasedToForeign[s], VK_ACCESS_SHADER_READ_BIT);
        RecordGpuApply(fc, s, mOutputSlots[s], mGridExtent, tensorVp);

        InsertComputeBufferBarrier(fc.cmd, mInputSlots[s].gpuBuffer.handle, mInputSlots[s].gpuBuffer.size,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        RecordGpuPack(fc, s, mInputSlots[s], mGridExtent);

        ReleaseBufferToExternal(fc.cmd, mInputSlots[s], mInReleasedToForeign[s], VK_ACCESS_SHADER_WRITE_BIT);
        ReleaseBufferToExternal(fc.cmd, mOutputSlots[s], mOutReleasedToForeign[s], 0);
        mSlotViewProj[s] = currVp;
        mSlotLightingVersion[s] = mCurrentLightingVersion;
    }

    ++mPassFrameCounter;
}

} // namespace mnr
