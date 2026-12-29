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

bool NeuralFeaturePass::Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    mStats.featureName = GetName();
    mStats.graphicsBackend = device.GetBackend();
    mSupportsForeignQueue = device.GetCaps().supportsExternalMemoryForeign;
    mGridExtent = ComputeGridExtent(targets);
    if (!AllocateTensorSlots(device, mGridExtent, NeuralTensorSpec{}, NeuralTensorSpec{})) {
        MNR_LOG_ERROR("NeuralFeaturePass(%s): failed to allocate initial tensor slots", GetName());
        return false;
    }
    if (!OnFeatureInitialize(device, targets)) {
        DestroyTensorSlots(device);
        return false;
    }
    OnTensorSlotsAllocated(device, mInputSlots, mOutputSlots);
    return true;
}

void NeuralFeaturePass::OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    rhi::Extent2D nextGrid = ComputeGridExtent(targets);
    bool reallocated = false;
    if (nextGrid.width != mGridExtent.width || nextGrid.height != mGridExtent.height) {
        mGridExtent = nextGrid;
        if (!AllocateTensorSlots(device, mGridExtent, mAllocatedInSpec, mAllocatedOutSpec)) {
            MNR_LOG_ERROR("NeuralFeaturePass(%s): failed to reallocate tensor slots on resize", GetName());
            if (mRuntime) {
                mRuntime->UnbindZeroCopySlots();
                mRuntime->Unload();
                mRuntime.reset();
            }
            mZeroCopySlotsBound = false;
        } else {
            reallocated = true;
        }
    }
    mPassFrameCounter = 0;
    for (auto& f : mSlotHasOutput) f.store(false, std::memory_order_release);
    mSlotJobTokens.fill(0);
    mSlotLightingVersion.fill(0);
    OnFeatureResize(device, targets);
    if (reallocated) {
        OnTensorSlotsAllocated(device, mInputSlots, mOutputSlots);
        if (mRuntime && mRuntime->IsModelLoaded() && mRuntime->SupportsDynamicShapes() &&
            mRuntime->SupportsZeroCopyHandles()) {
            TryBindZeroCopySlots(device);
        }
    }
}

void NeuralFeaturePass::Destroy(rhi::IRhiDevice& device) {
    if (mRuntime) {
        mRuntime->UnbindZeroCopySlots();
        mRuntime->Unload();
        mRuntime.reset();
    }
    mZeroCopySlotsBound = false;
    OnFeatureDestroy(device);
    DestroyTensorSlots(device);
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

void NeuralFeaturePass::FlushTensorForGpu(rhi::IRhiDevice& device, const NeuralTensorBuffer& slot) const {
    if (!slot.isZeroCopyHandle && slot.gpuBuffer.IsValid()) {
        device.FlushMappedBuffer(slot.gpuBuffer, 0, slot.byteSize);
    }
}

void NeuralFeaturePass::InvalidateTensorForCpu(rhi::IRhiDevice& device, const NeuralTensorBuffer& slot) const {
    if (!slot.isZeroCopyHandle && slot.gpuBuffer.IsValid()) {
        device.InvalidateMappedBuffer(slot.gpuBuffer, 0, slot.byteSize);
    }
}

bool NeuralFeaturePass::AllocateTensorSlots(rhi::IRhiDevice& device, rhi::Extent2D gridExtent,
                                            const NeuralTensorSpec& inSpec, const NeuralTensorSpec& outSpec) {
    if (mRuntime && mZeroCopySlotsBound) {
        mRuntime->UnbindZeroCopySlots();
        mZeroCopySlotsBound = false;
    }
    DestroyTensorSlots(device);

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

    const uint64_t inBytes = std::max<uint64_t>(inDesc.ByteSize(), 64);
    const uint64_t outBytes = std::max<uint64_t>(outDesc.ByteSize(), 64);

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

            rhi::ExternalSharedBufferInfo inExt{};
            rhi::ExternalSharedBufferInfo outExt{};
            bool okIn = device.GetInterop().CreateExternalSharedBuffer(
                inBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst,
                inExt, "NeuralTensorInShared");
            bool okOut = okIn && device.GetInterop().CreateExternalSharedBuffer(
                outBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferSrc | rhi::BufferUsage::TransferDst,
                outExt, "NeuralTensorOutShared");
            if (!okIn || !okOut) {
                if (okIn) device.GetInterop().DestroyExternalSharedBuffer(inExt);
                allOk = false;
                break;
            }
            mInputSlots[i].gpuBuffer = inExt.buffer;
            mInputSlots[i].mappedPtr = inExt.mappedPtr;
            mInputSlots[i].byteSize = inExt.size;
            mInputSlots[i].nativeSharedHandle = inExt.nativeHandle;
            mInputSlots[i].usesForeignQueue = inExt.usesForeignQueue;
            mInputSlots[i].isZeroCopyHandle = true;

            mOutputSlots[i].gpuBuffer = outExt.buffer;
            mOutputSlots[i].mappedPtr = outExt.mappedPtr;
            mOutputSlots[i].byteSize = outExt.size;
            mOutputSlots[i].nativeSharedHandle = outExt.nativeHandle;
            mOutputSlots[i].usesForeignQueue = outExt.usesForeignQueue;
            mOutputSlots[i].isZeroCopyHandle = true;
        }

        if (allOk) {
            const bool clearedOk = device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
                for (uint32_t i = 0; i < kSlotCount; ++i) {
                    cmd.FillBuffer(mInputSlots[i].gpuBuffer, 0, 0, 0u);
                    cmd.FillBuffer(mOutputSlots[i].gpuBuffer, 0, 0, 0u);
                }
            });
            if (clearedOk) {
                allocatedZeroCopy = true;
                MNR_LOG_INFO("Allocated %u zero-copy shared neural tensor slots (%ux%u, in=%.1f KB, out=%.1f KB)",
                             kSlotCount, gridExtent.width, gridExtent.height,
                             inBytes / 1024.0, outBytes / 1024.0);
            } else {
                DestroyTensorSlots(device);
                mZeroCopyAllocFailed = true;
                MNR_LOG_WARN("Zero-copy external tensor zero-fill submit failed -> falling back to host-mapped slots");
            }
        } else {
            DestroyTensorSlots(device);
            mZeroCopyAllocFailed = true;
            MNR_LOG_WARN("Zero-copy external tensor allocation unavailable on this driver -> falling back to host-mapped slots");
        }
    }

    if (!allocatedZeroCopy) {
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
        const uint64_t vmaInBytes = std::max<uint64_t>(inDesc.ByteSize(), 64);
        const uint64_t vmaOutBytes = std::max<uint64_t>(outDesc.ByteSize(), 64);

        for (uint32_t i = 0; i < kSlotCount; ++i) {
            mInputSlots[i].desc = inDesc;
            mInputSlots[i].isZeroCopyHandle = false;
            mInputSlots[i].usesForeignQueue = false;
            mInputSlots[i].nativeSharedHandle = nullptr;
            mInputSlots[i].gpuBuffer = device.CreateBuffer({
                vmaInBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst,
                rhi::MemoryUsage::GpuToCpu, true, "NeuralTensorIn"
            });
            mInputSlots[i].mappedPtr = device.GetBufferMappedPtr(mInputSlots[i].gpuBuffer);
            mInputSlots[i].byteSize = device.GetBufferSize(mInputSlots[i].gpuBuffer);

            mOutputSlots[i].desc = outDesc;
            mOutputSlots[i].isZeroCopyHandle = false;
            mOutputSlots[i].usesForeignQueue = false;
            mOutputSlots[i].nativeSharedHandle = nullptr;
            mOutputSlots[i].gpuBuffer = device.CreateBuffer({
                vmaOutBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferSrc,
                rhi::MemoryUsage::CpuToGpu, true, "NeuralTensorOut"
            });
            mOutputSlots[i].mappedPtr = device.GetBufferMappedPtr(mOutputSlots[i].gpuBuffer);
            mOutputSlots[i].byteSize = device.GetBufferSize(mOutputSlots[i].gpuBuffer);

            if (!mInputSlots[i].gpuBuffer.IsValid() || !mInputSlots[i].mappedPtr ||
                !mOutputSlots[i].gpuBuffer.IsValid() || !mOutputSlots[i].mappedPtr) {
                MNR_LOG_ERROR("NeuralFeaturePass(%s): host-mapped tensor slot %u allocation failed", GetName(), i);
                DestroyTensorSlots(device);
                return false;
            }

            std::memset(mOutputSlots[i].mappedPtr, 0, static_cast<size_t>(vmaOutBytes));
            FlushTensorForGpu(device, mOutputSlots[i]);
        }
    }

    for (uint32_t i = 0; i < kSlotCount; ++i) {
        mSlotJobTokens[i] = 0;
        mSlotHasOutput[i].store(false, std::memory_order_release);
        mSlotLightingVersion[i] = 0;
    }

    mAllocatedInSpec = {inDesc.dtype, inDesc.layout, allocatedZeroCopy};
    mAllocatedOutSpec = {outDesc.dtype, outDesc.layout, allocatedZeroCopy};
    mStats.gridWidth = gridExtent.width;
    mStats.gridHeight = gridExtent.height;
    mStats.usingZeroCopy = false;
    mStats.tensorDtypeLayout = DescribeTensorDtypeLayout(mInputSlots[0].desc);
    mStats.tensorMemoryPath = DescribeTensorPath(mInputSlots[0], false);
    return true;
}

void NeuralFeaturePass::DestroyTensorSlots(rhi::IRhiDevice& device) {
    auto releaseSlot = [&](NeuralTensorBuffer& slot) {
        if (slot.isZeroCopyHandle) {
            rhi::ExternalSharedBufferInfo info{};
            info.buffer = slot.gpuBuffer;
            info.nativeHandle = slot.nativeSharedHandle;
            info.mappedPtr = slot.mappedPtr;
            info.size = slot.byteSize;
            info.usesForeignQueue = slot.usesForeignQueue;
            device.GetInterop().DestroyExternalSharedBuffer(info);
        } else if (slot.gpuBuffer.IsValid()) {
            device.DestroyBuffer(slot.gpuBuffer);
        }
        slot.gpuBuffer = {};
        slot.mappedPtr = nullptr;
        slot.byteSize = 0;
        slot.nativeSharedHandle = nullptr;
        slot.isZeroCopyHandle = false;
        slot.usesForeignQueue = false;
    };
    for (uint32_t i = 0; i < kSlotCount; ++i) {
        releaseSlot(mInputSlots[i]);
        releaseSlot(mOutputSlots[i]);
        mSlotJobTokens[i] = 0;
        mSlotHasOutput[i].store(false, std::memory_order_release);
    }
}

void NeuralFeaturePass::TryBindZeroCopySlots(rhi::IRhiDevice& device) {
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

    // Release slot 0 to external runtime before BindZeroCopySlots runs its bind-time NPU smoke probe
    bool foreignReleaseOk = true;
    if (mSupportsForeignQueue && mInputSlots[0].usesForeignQueue) {
        foreignReleaseOk = device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
            cmd.TransitionBufferForExternalRuntime(mInputSlots[0].gpuBuffer, true);
            cmd.TransitionBufferForExternalRuntime(mOutputSlots[0].gpuBuffer, true);
        });
    }

    std::string bindErr;
    if (foreignReleaseOk && mRuntime->BindZeroCopySlots(inViews, outViews, bindErr)) {
        mZeroCopySlotsBound = true;
        mStats.usingZeroCopy = true;
        mStats.tensorMemoryPath = DescribeTensorPath(mInputSlots[0], true);
        mStats.activeDeviceDetail = mRuntime->GetActiveDeviceDetail();
        return;
    }
    if (!foreignReleaseOk) {
        bindErr = "Foreign queue release GPU submit failed";
    }

    // Zero-copy binding rejected by NPU driver -> gracefully downgrade tensor slots to host FP32 NCHW
    MNR_LOG_WARN("Zero-copy NPU bind rejected (%s) -> reverting to host-mapped FP32 NCHW slots", bindErr.c_str());
    const NeuralTensorSpec fallbackSpec{};
    if (mAllocatedInSpec != fallbackSpec || mAllocatedOutSpec != fallbackSpec) {
        device.WaitIdle();
        if (AllocateTensorSlots(device, mGridExtent, fallbackSpec, fallbackSpec)) {
            OnTensorSlotsAllocated(device, mInputSlots, mOutputSlots);
        }
    }
    mStats.usingZeroCopy = false;
    mStats.tensorMemoryPath = DescribeTensorPath(mInputSlots[0], false);
    mStats.activeDeviceDetail = mRuntime->GetActiveDeviceDetail();
}

void NeuralFeaturePass::ResetAsyncPipeline(NeuralJobScheduler* scheduler, rhi::IRhiDevice* device) {
    if (scheduler) {
        scheduler->FlushAll();
    }
    if (device) {
        device->WaitIdle();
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
                                                      : std::string(NeuralBackendNameForGraphics(mStats.activeBackend, mStats.graphicsBackend)));
    const std::string modelStr = SanitizeTraceValue(mStats.modelSource);
    const std::string fbStr = SanitizeTraceValue(mStats.fallbackReason);
    MNR_LOG_INFO("MNR_EXEC_TRACE feature=gi event=%s gfx_backend=%s requested=%s actual=%s executor=%s actual_hw=%s is_hw_npu=%d is_ext_rt=%d fp16=%d zero_copy=%d dtype_layout=%s exec_mode=%s grid=%ux%u fell_back=%d fallback_count=%u tod_version=%llu stale_rejects=%u device=\"%s\" model=\"%s\" fallback_reason=\"%s\"",
                 eventTag,
                 rhi::BackendTypeName(mStats.graphicsBackend),
                 NeuralBackendId(mStats.requestedBackend),
                 NeuralBackendIdForGraphics(mStats.activeBackend, mStats.graphicsBackend),
                 NeuralExecutorId(mStats.executor),
                 NeuralActualHardwareName(mStats.actualHardware),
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

void NeuralFeaturePass::ApplyRuntimePackage(rhi::IRhiDevice& device,
                                            const NeuralRuntimeManager* runtimeMgr,
                                            NeuralJobScheduler* scheduler,
                                            const NeuralModelPackage& pkg,
                                            NeuralBackendKind preference,
                                            const FrameContext* fc) {
    ResetAsyncPipeline(scheduler, &device);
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

    OnFeatureModelReloaded(device, pkg);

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
        device.WaitIdle();
        if (AllocateTensorSlots(device, mGridExtent, desiredIn, desiredOut)) {
            OnTensorSlotsAllocated(device, mInputSlots, mOutputSlots);
        } else {
            MNR_LOG_ERROR("NeuralFeaturePass(%s): tensor slot reallocation failed -> reverting to GPU fallback", GetName());
            if (mRuntime) {
                mRuntime->UnbindZeroCopySlots();
                mRuntime->Unload();
                mRuntime.reset();
            }
            fallbackReason = "Tensor slot reallocation failed -> GPU Fallback";
        }
    }

    mStats.graphicsBackend = device.GetBackend();
    if (mRuntime && mRuntime->IsModelLoaded()) {
        mStats.activeBackend = mRuntime->GetKind();
        mStats.executor = BackendKindToExecutor(mStats.activeBackend);
        mStats.actualHardware = mRuntime->GetActualHardware();
        mStats.usingExternalRuntime = true;
        mStats.usingHardwareNpu = (mStats.actualHardware == NeuralActualHardware::Npu);
        mStats.fellBackFromRequest =
            (preference != NeuralBackendKind::Auto && mStats.activeBackend != preference);
        if (mStats.fellBackFromRequest) {
            ++mStats.fallbackCount;
        }
        mStats.fallbackReason = fallbackReason;
        TryBindZeroCopySlots(device);
        mStats.tensorDtypeLayout = DescribeTensorDtypeLayout(mInputSlots[0].desc);
        mStats.activeDeviceDetail = mRuntime->GetActiveDeviceDetail();
    } else {
        mRuntime.reset();
        mStats.activeBackend = NeuralBackendKind::VulkanComputeFallback;
        mStats.executor = NeuralExecutorKind::GpuCompute;
        mStats.actualHardware = NeuralActualHardware::Gpu;
        mStats.usingExternalRuntime = false;
        mStats.usingHardwareNpu = false;
        mStats.usingZeroCopy = false;
        mStats.fellBackFromRequest =
            (preference != NeuralBackendKind::Auto && preference != NeuralBackendKind::VulkanComputeFallback);
        if (mStats.fellBackFromRequest) {
            ++mStats.fallbackCount;
        }
        mStats.activeDeviceDetail = device.GetCaps().deviceName;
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

void NeuralFeaturePass::ReloadRuntime(rhi::IRhiDevice& device,
                                      const NeuralRuntimeManager* runtimeMgr,
                                      NeuralJobScheduler* scheduler,
                                      NeuralBackendKind preference) {
    ApplyRuntimePackage(device, runtimeMgr, scheduler, BuildModelPackage(nullptr), preference);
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
        MNR_LOG_WARN("Async NPU runtime error in '%s' (%s) -> auto-falling back to GPU Compute!",
                     GetName(), errCopy.c_str());
        ResetAsyncPipeline(fc.neuralScheduler, fc.device);
        if (mRuntime) {
            mRuntime->UnbindZeroCopySlots();
            mRuntime->Unload();
            mRuntime.reset();
        }
        mZeroCopySlotsBound = false;
        if (fc.device) mStats.graphicsBackend = fc.device->GetBackend();
        mStats.activeBackend = NeuralBackendKind::VulkanComputeFallback;
        mStats.executor = NeuralExecutorKind::GpuCompute;
        mStats.actualHardware = NeuralActualHardware::Gpu;
        mStats.usingExternalRuntime = false;
        mStats.usingHardwareNpu = false;
        mStats.usingZeroCopy = false;
        mStats.fellBackFromRequest = true;
        ++mStats.fallbackCount;
        mStats.activeDeviceDetail = fc.device ? fc.device->GetCaps().deviceName : std::string();
        mStats.tensorDtypeLayout = DescribeTensorDtypeLayout(mInputSlots[0].desc);
        mStats.tensorMemoryPath = DescribeTensorPath(mInputSlots[0], false);
        mStats.fallbackReason = "Runtime error -> GPU Fallback: " + errCopy;
        LogExecutionTrace("async_runtime_fallback");
        return;
    }

    if (needReload) {
        ApplyRuntimePackage(*fc.device, fc.neuralRuntime, fc.neuralScheduler, pkg, desiredPref, &fc);
    }
}

void NeuralFeaturePass::OnPreFrame(FrameContext& fc) {
    if (!IsEnabled(fc)) {
        if (mWasEnabledLastFrame) {
            ResetAsyncPipeline(fc.neuralScheduler, fc.device);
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
        ResetAsyncPipeline(fc.neuralScheduler, fc.device);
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
        mCurrentGpuSlot = fc.frameIndex % kSlotCount;
        return;
    }

    // AsyncPipelined (3-slot lock-free GPU <-> NPU overlap)
    const uint32_t gpuSlot = static_cast<uint32_t>(mPassFrameCounter % kSlotCount);
    mCurrentGpuSlot = gpuSlot;

    if (mSlotJobTokens[gpuSlot] != 0 && fc.neuralScheduler) {
        fc.neuralScheduler->WaitJob(mSlotJobTokens[gpuSlot]);
        mSlotJobTokens[gpuSlot] = 0;
    }
    if (mSlotHasOutput[gpuSlot].load(std::memory_order_acquire)) {
        FlushTensorForGpu(*fc.device, mOutputSlots[gpuSlot]);
    }

    if (mPassFrameCounter >= 2 && fc.neuralScheduler) {
        const uint32_t npuSlot = static_cast<uint32_t>((mPassFrameCounter - 2) % kSlotCount);
        if (mSlotJobTokens[npuSlot] != 0) {
            fc.neuralScheduler->WaitJob(mSlotJobTokens[npuSlot]);
            mSlotJobTokens[npuSlot] = 0;
        }
        if (mSlotLightingVersion[npuSlot] != mCurrentLightingVersion) {
            mSlotHasOutput[npuSlot].store(false, std::memory_order_release);
        } else {
            InvalidateTensorForCpu(*fc.device, mInputSlots[npuSlot]);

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
    if (fc.device) {
        mPreHostSyncInOwned = fc.device->GetInterop().IsBufferOwnedByExternalRuntime(mInputSlots[s].gpuBuffer);
        mPreHostSyncOutOwned = fc.device->GetInterop().IsBufferOwnedByExternalRuntime(mOutputSlots[s].gpuBuffer);
    } else {
        mPreHostSyncInOwned = false;
        mPreHostSyncOutOwned = false;
    }
    fc.cmd->TransitionBufferForGpu(mInputSlots[s].gpuBuffer, false);
    RecordGpuPack(fc, s, mInputSlots[s], mGridExtent);
    fc.cmd->TransitionBufferForExternalRuntime(mInputSlots[s].gpuBuffer, true);
    fc.cmd->TransitionBufferForExternalRuntime(mOutputSlots[s].gpuBuffer, false);
    mSlotViewProj[s] = fc.camera ? fc.camera->GetViewProjJittered() : glm::mat4(1.0f);
    mSlotLightingVersion[s] = mCurrentLightingVersion;
}

void NeuralFeaturePass::ExecuteHostSync(FrameContext& fc) {
    const uint32_t s = mCurrentGpuSlot;
    InvalidateTensorForCpu(*fc.device, mInputSlots[s]);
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
        if (fc.device) mStats.graphicsBackend = fc.device->GetBackend();
        mStats.activeBackend = NeuralBackendKind::VulkanComputeFallback;
        mStats.executor = NeuralExecutorKind::GpuCompute;
        mStats.actualHardware = NeuralActualHardware::Gpu;
        mStats.usingExternalRuntime = false;
        mStats.usingHardwareNpu = false;
        mStats.usingZeroCopy = false;
        mStats.fellBackFromRequest = true;
        ++mStats.fallbackCount;
        mStats.activeDeviceDetail = fc.device ? fc.device->GetCaps().deviceName : std::string();
        mStats.tensorDtypeLayout = DescribeTensorDtypeLayout(mInputSlots[0].desc);
        mStats.tensorMemoryPath = DescribeTensorPath(mInputSlots[0], false);
        mStats.fallbackReason = err;
        LogExecutionTrace("sync_runtime_fallback");
    } else {
        mAtomicLastInferMs.store(ms, std::memory_order_relaxed);
        float prevAvg = mAtomicAvgInferMs.load(std::memory_order_relaxed);
        float nextAvg = (prevAvg <= 0.0001f) ? ms : (prevAvg * 0.9f + ms * 0.1f);
        mAtomicAvgInferMs.store(nextAvg, std::memory_order_relaxed);
        FlushTensorForGpu(*fc.device, mOutputSlots[s]);
        mSlotHasOutput[s].store(true, std::memory_order_release);
    }
}

void NeuralFeaturePass::OnHostSyncFlushFailed(FrameContext& fc, bool preBatchGpuCompleted) {
    MNR_LOG_ERROR("NeuralFeaturePass(%s): pre-host-sync GPU flush failed (preBatchCompleted=%d) -> skipping host inference",
                  GetName(), preBatchGpuCompleted ? 1 : 0);
    mUseGpuFallbackThisFrame = true;
    mSlotHasOutput[mCurrentGpuSlot].store(false, std::memory_order_release);
    // Only roll back external-runtime ownership if the GPU never completed the recorded release barriers.
    // If the pre-sync GPU batch already completed (e.g. command buffer restart failed afterward), the recorded
    // TransitionBufferForExternalRuntime barriers DID execute on GPU and the current ownership state is accurate.
    if (!preBatchGpuCompleted && fc.device) {
        fc.device->GetInterop().SetBufferExternalOwnership(mInputSlots[mCurrentGpuSlot].gpuBuffer, mPreHostSyncInOwned);
        fc.device->GetInterop().SetBufferExternalOwnership(mOutputSlots[mCurrentGpuSlot].gpuBuffer, mPreHostSyncOutOwned);
    }
}

void NeuralFeaturePass::RecordPostHostSync(FrameContext& fc) {
    const uint32_t s = mCurrentGpuSlot;
    if (mUseGpuFallbackThisFrame) {
        fc.cmd->TransitionBufferForGpu(mInputSlots[s].gpuBuffer, false);
        fc.cmd->TransitionBufferForGpu(mOutputSlots[s].gpuBuffer, false);
        RecordGpuFallbackInfer(fc, s, mInputSlots[s], mOutputSlots[s], mGridExtent);
        fc.cmd->BufferBarrier(mOutputSlots[s].gpuBuffer, rhi::BufferBarrierKind::ComputeWriteToComputeRead);
    } else {
        fc.cmd->TransitionBufferForGpu(mInputSlots[s].gpuBuffer, false);
        fc.cmd->TransitionBufferForGpu(mOutputSlots[s].gpuBuffer, true);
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
        fc.cmd->TransitionBufferForGpu(mInputSlots[s].gpuBuffer, false);
        fc.cmd->TransitionBufferForGpu(mOutputSlots[s].gpuBuffer, false);

        RecordGpuPack(fc, s, mInputSlots[s], mGridExtent);
        fc.cmd->BufferBarrier(mInputSlots[s].gpuBuffer, rhi::BufferBarrierKind::ComputeWriteToComputeRead);

        RecordGpuFallbackInfer(fc, s, mInputSlots[s], mOutputSlots[s], mGridExtent);
        fc.cmd->BufferBarrier(mOutputSlots[s].gpuBuffer, rhi::BufferBarrierKind::ComputeWriteToComputeRead);

        mSlotViewProj[s] = currVp;
        mSlotLightingVersion[s] = mCurrentLightingVersion;
        mSlotHasOutput[s].store(false, std::memory_order_release);
        RecordGpuApply(fc, s, mOutputSlots[s], mGridExtent, currVp);

        if (!mUseGpuFallbackThisFrame) {
            fc.cmd->TransitionBufferForExternalRuntime(mInputSlots[s].gpuBuffer, true);
            fc.cmd->TransitionBufferForExternalRuntime(mOutputSlots[s].gpuBuffer, true);
        }
    } else {
        const glm::mat4 tensorVp = mSlotViewProj[s];
        fc.cmd->TransitionBufferForGpu(mInputSlots[s].gpuBuffer, false);
        fc.cmd->TransitionBufferForGpu(mOutputSlots[s].gpuBuffer, true);
        RecordGpuApply(fc, s, mOutputSlots[s], mGridExtent, tensorVp);

        fc.cmd->BufferBarrier(mInputSlots[s].gpuBuffer, rhi::BufferBarrierKind::ComputeWriteToComputeRead);
        RecordGpuPack(fc, s, mInputSlots[s], mGridExtent);

        fc.cmd->TransitionBufferForExternalRuntime(mInputSlots[s].gpuBuffer, true);
        fc.cmd->TransitionBufferForExternalRuntime(mOutputSlots[s].gpuBuffer, false);
        mSlotViewProj[s] = currVp;
        mSlotLightingVersion[s] = mCurrentLightingVersion;
    }

    ++mPassFrameCounter;
}

} // namespace mnr
