#pragma once

#include "neural/INeuralRuntime.h"
#include "neural/NeuralBackend.h"
#include "rhi/Rhi.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace mnr {

class NeuralJobScheduler;
class TelemetrySink;

// Composable cross-accelerator neural execution engine.
// Any research module (Neural Denoiser, Dynamic GI N3, NRC, Tile Decoder, etc.) can own a
// NeuralExecutor member without inheriting NeuralFeaturePass or duplicating AHB/IOSurface/async boilerplate.
class NeuralExecutor {
public:
    static constexpr uint32_t kMaxSlots = 3;

    struct SlotConfig {
        std::string featureId = "neural_feature";
        uint32_t slotCount = kMaxSlots;
        NeuralTensorDesc inputDesc;
        NeuralTensorDesc outputDesc;
    };

    NeuralExecutor() = default;
    ~NeuralExecutor();
    NeuralExecutor(const NeuralExecutor&) = delete;
    NeuralExecutor& operator=(const NeuralExecutor&) = delete;

    // Load or reload an INeuralRuntime from a NeuralModelPackage (falls back cleanly to GPU mode on failure).
    // Pass device when slots are already allocated so zero-copy pre-binding can run & downgrade cleanly if rejected.
    bool LoadPackage(const NeuralRuntimeManager& runtimeMgr,
                     const NeuralModelPackage& pkg,
                     NeuralBackendKind preference,
                     std::string& outFallbackReason,
                     rhi::IRhiDevice* device = nullptr);

    // Allocate multi-slot cross-accelerator GPU/AHB/IOSurface tensor buffers matching the active runtime's preferred spec
    bool AllocateSlots(rhi::IRhiDevice& device, const SlotConfig& cfg);
    void DestroySlots(rhi::IRhiDevice& device);

    // Direct multi-tensor arbitrary-rank synchronous inference (INeuralRuntime v2)
    float RunNamedSync(const std::vector<NamedTensorView>& inputs,
                       std::vector<NamedTensorView>& outputs,
                       std::string& outError);

    // Single-tensor slot synchronous / asynchronous execution
    float RunSlotSync(rhi::IRhiDevice& device, uint32_t slotIdx, std::string& outError);
    bool SubmitSlotAsync(rhi::IRhiDevice& device,
                         NeuralJobScheduler& scheduler,
                         uint32_t slotIdx,
                         uint64_t versionTag = 0);
    bool WaitSlot(NeuralJobScheduler& scheduler, uint32_t slotIdx);
    void ResetPendingJobs(NeuralJobScheduler* scheduler);
    void WaitInFlightJobs();

    void Destroy(rhi::IRhiDevice& device, NeuralJobScheduler* scheduler = nullptr);

    bool HasExternalRuntime() const { return mRuntime && mRuntime->IsModelLoaded(); }
    INeuralRuntime* GetRuntime() const { return mRuntime.get(); }
    uint32_t GetSlotCount() const { return mSlotCount; }
    const NeuralTensorBuffer& GetInputSlot(uint32_t idx) const { return mInputSlots[idx]; }
    const NeuralTensorBuffer& GetOutputSlot(uint32_t idx) const { return mOutputSlots[idx]; }
    bool HasSlotOutput(uint32_t idx) const {
        return idx < mSlotCount && mSlotHasOutput[idx].load(std::memory_order_acquire);
    }
    uint64_t GetSlotVersion(uint32_t idx) const { return idx < mSlotCount ? mSlotVersion[idx] : 0ull; }
    uint64_t GetResidentTensorBytes() const;

    NeuralFeatureStats GetStats() const;
    void ReportTelemetry(TelemetrySink& sink) const;

private:
    NeuralBufferView MakeBufferView(const NeuralTensorBuffer& slot, uint32_t slotIdx) const;
    void TryBindZeroCopySlots(rhi::IRhiDevice* device);
    void RecordInferTimeMs(float ms);

    std::unique_ptr<INeuralRuntime> mRuntime;
    std::string mFeatureId = "neural_feature";
    SlotConfig mLastSlotConfig{};
    bool mHasSlotConfig = false;
    uint32_t mSlotCount = 0;
    std::array<NeuralTensorBuffer, kMaxSlots> mInputSlots{};
    std::array<NeuralTensorBuffer, kMaxSlots> mOutputSlots{};
    std::array<uint64_t, kMaxSlots> mSlotJobTokens{};
    std::array<std::atomic<bool>, kMaxSlots> mSlotHasOutput{};
    std::array<uint64_t, kMaxSlots> mSlotVersion{};
    bool mZeroCopyBound = false;
    bool mZeroCopyAllocFailed = false;
    mutable std::mutex mInFlightMutex;
    std::condition_variable mInFlightCv;
    uint32_t mInFlightJobs = 0;
    mutable std::mutex mStatsMutex;
    NeuralFeatureStats mStats{};
};

} // namespace mnr
