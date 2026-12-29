#include "neural/NeuralExecutor.h"
#include "core/Log.h"
#include "core/TelemetrySink.h"
#include "neural/NeuralJobScheduler.h"

#include <algorithm>
#include <cstring>

namespace mnr {

NeuralExecutor::~NeuralExecutor() {
    WaitInFlightJobs();
    if (mRuntime) {
        if (mZeroCopyBound) {
            mRuntime->UnbindZeroCopySlots();
            mZeroCopyBound = false;
        }
        mRuntime->Unload();
        mRuntime.reset();
    }
}

void NeuralExecutor::WaitInFlightJobs() {
    std::unique_lock<std::mutex> lk(mInFlightMutex);
    mInFlightCv.wait(lk, [this]() { return mInFlightJobs == 0u; });
}

bool NeuralExecutor::LoadPackage(const NeuralRuntimeManager& runtimeMgr,
                                 const NeuralModelPackage& pkg,
                                 NeuralBackendKind preference,
                                 std::string& outFallbackReason,
                                 rhi::IRhiDevice* device) {
    WaitInFlightJobs();
    outFallbackReason.clear();
    if (mRuntime) {
        if (mZeroCopyBound) {
            mRuntime->UnbindZeroCopySlots();
            mZeroCopyBound = false;
        }
        mRuntime->Unload();
        mRuntime.reset();
    }
    mZeroCopyAllocFailed = false;

    mFeatureId = pkg.featureId.empty() ? "neural_feature" : pkg.featureId;
    mRuntime = runtimeMgr.CreateRuntimeForPackage(pkg, preference, outFallbackReason);

    {
        std::lock_guard<std::mutex> lk(mStatsMutex);
        mStats.featureName = mFeatureId;
        if (device) {
            mStats.graphicsBackend = device->GetBackend();
        }
        mStats.requestedBackend = preference;
        mStats.modelSource = !pkg.onnxPath.empty() ? pkg.onnxPath : pkg.mnrwPath;
        mStats.usingZeroCopy = false;
        mStats.lastInferMs = 0.0f;
        mStats.avgInferMs = 0.0f;
        if (mRuntime && mRuntime->IsModelLoaded()) {
            mStats.activeBackend = mRuntime->GetKind();
            mStats.executor = mRuntime->GetExecutorKind();
            mStats.actualHardware = mRuntime->GetActualHardware();
            mStats.usingExternalRuntime = IsExternalNeuralRuntimeKind(mStats.activeBackend);
            mStats.usingHardwareNpu = (mStats.actualHardware == NeuralActualHardware::Npu);
            mStats.activeDeviceDetail = mRuntime->GetActiveDeviceDetail();
            mStats.fellBackFromRequest = (preference != NeuralBackendKind::Auto && preference != mStats.activeBackend);
            if (mStats.fellBackFromRequest) {
                ++mStats.fallbackCount;
            }
            mStats.fallbackReason = outFallbackReason;
        } else {
            mStats.activeBackend = NeuralBackendKind::VulkanComputeFallback;
            mStats.executor = NeuralExecutorKind::GpuCompute;
            mStats.actualHardware = NeuralActualHardware::Gpu;
            mStats.usingExternalRuntime = false;
            mStats.usingHardwareNpu = false;
            mStats.activeDeviceDetail = "GPU Fallback";
            mStats.fellBackFromRequest =
                (preference != NeuralBackendKind::Auto && preference != NeuralBackendKind::VulkanComputeFallback);
            if (mStats.fellBackFromRequest) {
                ++mStats.fallbackCount;
            }
            mStats.fallbackReason = outFallbackReason;
        }
    }

    if (mRuntime && mRuntime->IsModelLoaded() && mSlotCount > 0) {
        TryBindZeroCopySlots(device);
    }
    return HasExternalRuntime();
}

bool NeuralExecutor::AllocateSlots(rhi::IRhiDevice& device, const SlotConfig& cfg) {
    DestroySlots(device);
    if (cfg.slotCount == 0 || cfg.slotCount > kMaxSlots) {
        MNR_LOG_ERROR("NeuralExecutor::AllocateSlots: invalid slotCount=%u", cfg.slotCount);
        return false;
    }
    if (!cfg.inputDesc.HasValidShape() || !cfg.outputDesc.HasValidShape() ||
        cfg.inputDesc.ByteSize() == 0u || cfg.outputDesc.ByteSize() == 0u) {
        MNR_LOG_ERROR("NeuralExecutor::AllocateSlots: invalid or overflowing input/output tensor shape");
        return false;
    }

    mLastSlotConfig = cfg;
    mHasSlotConfig = true;
    mFeatureId = cfg.featureId.empty() ? mFeatureId : cfg.featureId;
    mSlotCount = cfg.slotCount;

    NeuralTensorDesc inDesc = cfg.inputDesc;
    NeuralTensorDesc outDesc = cfg.outputDesc;
    bool wantsZeroCopy = false;
    if (mRuntime && mRuntime->IsModelLoaded() && mRuntime->SupportsZeroCopyHandles() && !mZeroCopyAllocFailed) {
        const auto prefIn = mRuntime->GetPreferredInputSpec();
        const auto prefOut = mRuntime->GetPreferredOutputSpec();
        if (prefIn.prefersZeroCopyHandle && prefOut.prefersZeroCopyHandle) {
            inDesc.dtype = prefIn.dtype;
            inDesc.layout = prefIn.layout;
            outDesc.dtype = prefOut.dtype;
            outDesc.layout = prefOut.layout;
            if (inDesc.ByteSize() > 0u && outDesc.ByteSize() > 0u) {
                wantsZeroCopy = true;
            } else {
                inDesc = cfg.inputDesc;
                outDesc = cfg.outputDesc;
            }
        }
    }

    const uint64_t rawInBytes = inDesc.ByteSize();
    const uint64_t rawOutBytes = outDesc.ByteSize();
    if (rawInBytes == 0ull || rawOutBytes == 0ull) {
        mSlotCount = 0;
        MNR_LOG_ERROR("NeuralExecutor::AllocateSlots: zero or overflowing tensor byte size");
        return false;
    }
    const uint64_t inBytes = std::max<uint64_t>(rawInBytes, 64ull);
    const uint64_t outBytes = std::max<uint64_t>(rawOutBytes, 64ull);
    bool allocatedZeroCopy = false;

    if (wantsZeroCopy) {
        bool allOk = true;
        for (uint32_t i = 0; i < mSlotCount; ++i) {
            mInputSlots[i].desc = inDesc;
            mOutputSlots[i].desc = outDesc;
            rhi::ExternalSharedBufferInfo inExt{};
            rhi::ExternalSharedBufferInfo outExt{};
            const bool okIn = device.GetInterop().CreateExternalSharedBuffer(
                inBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst, inExt, "NeuralExecInShared");
            const bool okOut = okIn && device.GetInterop().CreateExternalSharedBuffer(
                outBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferSrc | rhi::BufferUsage::TransferDst,
                outExt, "NeuralExecOutShared");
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
            allocatedZeroCopy = true;
        } else {
            DestroySlots(device);
            mSlotCount = cfg.slotCount;
            mZeroCopyAllocFailed = true;
            inDesc = cfg.inputDesc;
            outDesc = cfg.outputDesc;
        }
    }

    if (!allocatedZeroCopy) {
        const uint64_t rawHostInBytes = inDesc.ByteSize();
        const uint64_t rawHostOutBytes = outDesc.ByteSize();
        if (rawHostInBytes == 0ull || rawHostOutBytes == 0ull) {
            mSlotCount = 0;
            MNR_LOG_ERROR("NeuralExecutor::AllocateSlots: zero or overflowing host tensor byte size");
            return false;
        }
        const uint64_t hostInBytes = std::max<uint64_t>(rawHostInBytes, 64ull);
        const uint64_t hostOutBytes = std::max<uint64_t>(rawHostOutBytes, 64ull);
        for (uint32_t i = 0; i < mSlotCount; ++i) {
            mInputSlots[i] = {};
            mInputSlots[i].desc = inDesc;
            mInputSlots[i].gpuBuffer = device.CreateBuffer({
                hostInBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst,
                rhi::MemoryUsage::GpuToCpu, true, "NeuralExecInHost"
            });
            mInputSlots[i].mappedPtr = device.GetBufferMappedPtr(mInputSlots[i].gpuBuffer);
            mInputSlots[i].byteSize = hostInBytes;

            mOutputSlots[i] = {};
            mOutputSlots[i].desc = outDesc;
            mOutputSlots[i].gpuBuffer = device.CreateBuffer({
                hostOutBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferSrc | rhi::BufferUsage::TransferDst,
                rhi::MemoryUsage::CpuToGpu, true, "NeuralExecOutHost"
            });
            mOutputSlots[i].mappedPtr = device.GetBufferMappedPtr(mOutputSlots[i].gpuBuffer);
            mOutputSlots[i].byteSize = hostOutBytes;

            if (!mInputSlots[i].IsValid() || !mOutputSlots[i].IsValid() ||
                !mInputSlots[i].mappedPtr || !mOutputSlots[i].mappedPtr) {
                DestroySlots(device);
                return false;
            }
            std::memset(mOutputSlots[i].mappedPtr, 0, static_cast<size_t>(hostOutBytes));
            device.FlushMappedBuffer(mOutputSlots[i].gpuBuffer, 0, hostOutBytes);
        }
    }

    for (uint32_t i = 0; i < mSlotCount; ++i) {
        mSlotHasOutput[i].store(false, std::memory_order_release);
        mSlotJobTokens[i] = 0;
        mSlotVersion[i] = 0;
    }

    {
        std::lock_guard<std::mutex> lk(mStatsMutex);
        mStats.graphicsBackend = device.GetBackend();
        mStats.usingZeroCopy = false;
    }

    if (mRuntime && mRuntime->IsModelLoaded()) {
        TryBindZeroCopySlots(&device);
    }
    return true;
}

void NeuralExecutor::DestroySlots(rhi::IRhiDevice& device) {
    WaitInFlightJobs();
    if (mRuntime && mZeroCopyBound) {
        mRuntime->UnbindZeroCopySlots();
        mZeroCopyBound = false;
    }
    for (uint32_t i = 0; i < kMaxSlots; ++i) {
        auto destroySlot = [&](NeuralTensorBuffer& s) {
            if (!s.gpuBuffer.IsValid()) return;
            if (s.isZeroCopyHandle) {
                rhi::ExternalSharedBufferInfo info{};
                info.buffer = s.gpuBuffer;
                info.nativeHandle = s.nativeSharedHandle;
                info.mappedPtr = s.mappedPtr;
                info.size = s.byteSize;
                info.usesForeignQueue = s.usesForeignQueue;
                device.GetInterop().DestroyExternalSharedBuffer(info);
            } else {
                device.DestroyBuffer(s.gpuBuffer);
            }
            s = {};
        };
        destroySlot(mInputSlots[i]);
        destroySlot(mOutputSlots[i]);
        mSlotHasOutput[i].store(false, std::memory_order_release);
        mSlotJobTokens[i] = 0;
        mSlotVersion[i] = 0;
    }
    mSlotCount = 0;
    {
        std::lock_guard<std::mutex> lk(mStatsMutex);
        mStats.usingZeroCopy = false;
    }
}

NeuralBufferView NeuralExecutor::MakeBufferView(const NeuralTensorBuffer& slot, uint32_t slotIdx) const {
    return {slot.RawHostPtr(), slot.nativeSharedHandle, slot.desc.ByteSize(), slotIdx, slot.desc};
}

void NeuralExecutor::TryBindZeroCopySlots(rhi::IRhiDevice* device) {
    mZeroCopyBound = false;
    if (!mRuntime || !mRuntime->IsModelLoaded() || !mRuntime->SupportsZeroCopyHandles() || mSlotCount == 0) {
        std::lock_guard<std::mutex> lk(mStatsMutex);
        mStats.usingZeroCopy = false;
        return;
    }
    bool allZeroCopy = true;
    for (uint32_t i = 0; i < mSlotCount; ++i) {
        if (!mInputSlots[i].isZeroCopyHandle || !mOutputSlots[i].isZeroCopyHandle) {
            allZeroCopy = false;
            break;
        }
    }
    if (!allZeroCopy) {
        std::lock_guard<std::mutex> lk(mStatsMutex);
        mStats.usingZeroCopy = false;
        return;
    }

    std::vector<NeuralBufferView> ins, outs;
    ins.reserve(mSlotCount);
    outs.reserve(mSlotCount);
    for (uint32_t i = 0; i < mSlotCount; ++i) {
        ins.push_back(MakeBufferView(mInputSlots[i], i));
        outs.push_back(MakeBufferView(mOutputSlots[i], i));
    }

    // Release slot 0 to external runtime before BindZeroCopySlots runs its bind-time NPU probe
    bool foreignReleaseOk = true;
    if (device && mInputSlots[0].usesForeignQueue) {
        foreignReleaseOk = device->ImmediateSubmit([&](rhi::ICommandList& cmd) {
            cmd.TransitionBufferForExternalRuntime(mInputSlots[0].gpuBuffer, true);
            cmd.TransitionBufferForExternalRuntime(mOutputSlots[0].gpuBuffer, true);
        });
    }

    std::string err;
    if (foreignReleaseOk && mRuntime->BindZeroCopySlots(ins, outs, err)) {
        mZeroCopyBound = true;
        std::lock_guard<std::mutex> lk(mStatsMutex);
        mStats.usingZeroCopy = true;
        mStats.activeDeviceDetail = mRuntime->GetActiveDeviceDetail();
        return;
    }
    if (!foreignReleaseOk) {
        err = "Foreign queue release GPU submit failed";
    }

    MNR_LOG_WARN("NeuralExecutor(%s): zero-copy NPU bind rejected (%s) -> reverting to host-mapped FP32 NCHW slots",
                 mFeatureId.c_str(), err.c_str());
    mZeroCopyBound = false;
    mZeroCopyAllocFailed = true;
    {
        std::lock_guard<std::mutex> lk(mStatsMutex);
        mStats.usingZeroCopy = false;
        mStats.activeDeviceDetail = mRuntime->GetActiveDeviceDetail();
    }

    if (device && mHasSlotConfig) {
        SlotConfig fallbackCfg = mLastSlotConfig;
        fallbackCfg.inputDesc.dtype = NeuralDType::Float32;
        fallbackCfg.inputDesc.layout = NeuralTensorLayout::NCHW;
        fallbackCfg.outputDesc.dtype = NeuralDType::Float32;
        fallbackCfg.outputDesc.layout = NeuralTensorLayout::NCHW;
        device->WaitIdle();
        if (!AllocateSlots(*device, fallbackCfg)) {
            MNR_LOG_ERROR("NeuralExecutor(%s): host-mapped fallback slot reallocation failed", mFeatureId.c_str());
        }
    }
}

void NeuralExecutor::RecordInferTimeMs(float ms) {
    if (ms < 0.0f) return;
    std::lock_guard<std::mutex> lk(mStatsMutex);
    mStats.lastInferMs = ms;
    mStats.avgInferMs = (mStats.avgInferMs <= 0.0f) ? ms : (0.9f * mStats.avgInferMs + 0.1f * ms);
}

float NeuralExecutor::RunNamedSync(const std::vector<NamedTensorView>& inputs,
                                   std::vector<NamedTensorView>& outputs,
                                   std::string& outError) {
    if (!HasExternalRuntime()) {
        outError = "NeuralExecutor has no loaded external runtime";
        return -1.0f;
    }
    const float ms = mRuntime->InferNamedSync(inputs, outputs, outError);
    if (ms >= 0.0f) {
        RecordInferTimeMs(ms);
    }
    return ms;
}

float NeuralExecutor::RunSlotSync(rhi::IRhiDevice& device, uint32_t slotIdx, std::string& outError) {
    if (!HasExternalRuntime()) {
        outError = "NeuralExecutor has no loaded external runtime";
        return -1.0f;
    }
    if (slotIdx >= mSlotCount || !mInputSlots[slotIdx].IsValid() || !mOutputSlots[slotIdx].IsValid()) {
        outError = "NeuralExecutor::RunSlotSync: invalid slot index";
        return -1.0f;
    }
    if (!mInputSlots[slotIdx].isZeroCopyHandle) {
        device.InvalidateMappedBuffer(mInputSlots[slotIdx].gpuBuffer, 0, mInputSlots[slotIdx].byteSize);
    }
    NeuralBufferView inV = MakeBufferView(mInputSlots[slotIdx], slotIdx);
    NeuralBufferView outV = MakeBufferView(mOutputSlots[slotIdx], slotIdx);
    const float ms = mRuntime->InferBuffersSync(inV, outV, outError);
    if (ms >= 0.0f) {
        if (!mOutputSlots[slotIdx].isZeroCopyHandle) {
            device.FlushMappedBuffer(mOutputSlots[slotIdx].gpuBuffer, 0, mOutputSlots[slotIdx].byteSize);
        }
        mSlotHasOutput[slotIdx].store(true, std::memory_order_release);
        RecordInferTimeMs(ms);
    }
    return ms;
}

bool NeuralExecutor::SubmitSlotAsync(rhi::IRhiDevice& device,
                                     NeuralJobScheduler& scheduler,
                                     uint32_t slotIdx,
                                     uint64_t versionTag) {
    if (!HasExternalRuntime() || slotIdx >= mSlotCount || !scheduler.IsRunning()) return false;
    if (!mInputSlots[slotIdx].IsValid() || !mOutputSlots[slotIdx].IsValid()) return false;

    if (mSlotJobTokens[slotIdx] != 0) {
        scheduler.WaitJob(mSlotJobTokens[slotIdx]);
        mSlotJobTokens[slotIdx] = 0;
    }
    mSlotHasOutput[slotIdx].store(false, std::memory_order_release);
    mSlotVersion[slotIdx] = versionTag;

    if (!mInputSlots[slotIdx].isZeroCopyHandle) {
        device.InvalidateMappedBuffer(mInputSlots[slotIdx].gpuBuffer, 0, mInputSlots[slotIdx].byteSize);
    }

    const NeuralBufferView inV = MakeBufferView(mInputSlots[slotIdx], slotIdx);
    NeuralBufferView outV = MakeBufferView(mOutputSlots[slotIdx], slotIdx);
    const bool outZeroCopy = mOutputSlots[slotIdx].isZeroCopyHandle;
    const rhi::BufferHandle outBuf = mOutputSlots[slotIdx].gpuBuffer;
    const uint64_t outBytes = mOutputSlots[slotIdx].byteSize;
    rhi::IRhiDevice* devPtr = &device;

    {
        std::lock_guard<std::mutex> lk(mInFlightMutex);
        ++mInFlightJobs;
    }
    // Copyable RAII guard ensures mInFlightJobs is decremented & notified even if the queue drops the lambda
    auto inFlightGuard = std::shared_ptr<void>(nullptr, [this](void*) {
        std::lock_guard<std::mutex> lk(mInFlightMutex);
        if (mInFlightJobs > 0u) --mInFlightJobs;
        if (mInFlightJobs == 0u) mInFlightCv.notify_all();
    });

    mSlotJobTokens[slotIdx] = scheduler.Submit(
        [this, devPtr, slotIdx, inV, outV, outZeroCopy, outBuf, outBytes,
         guard = std::move(inFlightGuard)]() mutable {
            (void)guard;
            std::string err;
            const float ms = mRuntime ? mRuntime->InferBuffersSync(inV, outV, err) : -1.0f;
            if (ms >= 0.0f) {
                if (!outZeroCopy) {
                    devPtr->FlushMappedBuffer(outBuf, 0, outBytes);
                }
                mSlotHasOutput[slotIdx].store(true, std::memory_order_release);
                RecordInferTimeMs(ms);
            } else {
                MNR_LOG_WARN("NeuralExecutor(%s) async infer failed on slot %u: %s",
                             mFeatureId.c_str(), slotIdx, err.c_str());
            }
        });
    return mSlotJobTokens[slotIdx] != 0 || mSlotHasOutput[slotIdx].load(std::memory_order_acquire);
}

bool NeuralExecutor::WaitSlot(NeuralJobScheduler& scheduler, uint32_t slotIdx) {
    if (slotIdx >= mSlotCount) return false;
    if (mSlotJobTokens[slotIdx] != 0) {
        scheduler.WaitJob(mSlotJobTokens[slotIdx]);
        mSlotJobTokens[slotIdx] = 0;
    }
    return mSlotHasOutput[slotIdx].load(std::memory_order_acquire);
}

void NeuralExecutor::ResetPendingJobs(NeuralJobScheduler* scheduler) {
    for (uint32_t i = 0; i < kMaxSlots; ++i) {
        if (scheduler && mSlotJobTokens[i] != 0) {
            scheduler->WaitJob(mSlotJobTokens[i]);
        }
        mSlotJobTokens[i] = 0;
    }
    WaitInFlightJobs();
    for (uint32_t i = 0; i < kMaxSlots; ++i) {
        mSlotHasOutput[i].store(false, std::memory_order_release);
        mSlotVersion[i] = 0;
    }
}

void NeuralExecutor::Destroy(rhi::IRhiDevice& device, NeuralJobScheduler* scheduler) {
    ResetPendingJobs(scheduler);
    DestroySlots(device);
    if (mRuntime) {
        mRuntime->Unload();
        mRuntime.reset();
    }
    mZeroCopyBound = false;
    mHasSlotConfig = false;
}

uint64_t NeuralExecutor::GetResidentTensorBytes() const {
    uint64_t total = 0;
    for (uint32_t i = 0; i < mSlotCount; ++i) {
        if (mInputSlots[i].IsValid()) total += mInputSlots[i].byteSize;
        if (mOutputSlots[i].IsValid()) total += mOutputSlots[i].byteSize;
    }
    return total;
}

NeuralFeatureStats NeuralExecutor::GetStats() const {
    std::lock_guard<std::mutex> lk(mStatsMutex);
    return mStats;
}

void NeuralExecutor::ReportTelemetry(TelemetrySink& sink) const {
    const auto st = GetStats();
    const uint64_t bytes = GetResidentTensorBytes();
    if (bytes > 0) {
        sink.RecordMemory(mFeatureId, "tensor_slots", bytes);
    }
    sink.RecordTag(mFeatureId, "backend", NeuralBackendId(st.activeBackend));
    if (st.avgInferMs > 0.0f) {
        sink.RecordMetric(mFeatureId, "avg_infer_ms", st.avgInferMs, "ms");
    }
}

} // namespace mnr
