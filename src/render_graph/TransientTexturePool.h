#pragma once

#include "core/Types.h"
#include "rhi/Rhi.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mnr {

// Exact compatibility key for pooling transient & persistent textures (no lossy hash-only matching)
struct TexturePoolKey {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mipLevels = 1;
    uint32_t arrayLayers = 1;
    rhi::TextureType type = rhi::TextureType::Tex2D;
    rhi::Format format = rhi::Format::Undefined;
    rhi::TextureUsage usage = rhi::TextureUsage::None;

    static TexturePoolKey FromDesc(const rhi::TextureDesc& d) {
        const uint32_t layers = (d.type == rhi::TextureType::TexCube) ? 6u : d.arrayLayers;
        return {d.width, d.height, d.mipLevels, layers, d.type, d.format, d.usage};
    }

    bool operator==(const TexturePoolKey& o) const {
        return width == o.width && height == o.height &&
               mipLevels == o.mipLevels && arrayLayers == o.arrayLayers &&
               type == o.type && format == o.format && usage == o.usage;
    }
    bool operator!=(const TexturePoolKey& o) const { return !(*this == o); }
};

struct TransientPoolStats {
    uint32_t logicalTransientCount = 0;
    uint32_t physicalTransientCount = 0;
    uint32_t activePersistentCount = 0;
    uint32_t cachedIdleCount = 0;
    uint64_t logicalTransientBytes = 0;
    uint64_t activeTransientBytes = 0;
    uint64_t activePersistentBytes = 0;
    uint64_t totalResidentBytes = 0;
    uint64_t aliasedSavedBytes = 0;
};

// Pure CPU-testable interval planning request for verifying lifetime aliasing without a GPU device
struct TransientIntervalRequest {
    TexturePoolKey key{};
    uint32_t firstPass = 0;
    uint32_t lastPass = 0;
};

// Lifetime-aware transient & named-persistent texture pool:
// - Allocates 0 bytes for disabled passes
// - Reuses identical-desc physical textures across strictly non-overlapping pass intervals [firstPass, lastPass]
// - Auto-evicts unused textures after (kMaxFramesInFlight + 1) idle frames with zero GPU WaitIdle() stalls
// - Defers destruction of mid-frame resized persistent textures by (kMaxFramesInFlight + 1) frames
class TransientTexturePool {
public:
    static constexpr uint32_t kEvictAfterUnusedFrames = kMaxFramesInFlight + 1;

    static uint64_t EstimateTextureBytes(const rhi::TextureDesc& desc);
    // Pure greedy interval-graph coloring planner: assigns each request a physical slot index [0..numPhysical-1]
    static uint32_t PlanTransientIntervals(const std::vector<TransientIntervalRequest>& requests,
                                           std::vector<uint32_t>& outSlotIndices);

    void BeginFrame(uint64_t frameNumber);

    rhi::TextureHandle AcquireTransient(rhi::IRhiDevice& device,
                                        const rhi::TextureDesc& desc,
                                        uint32_t firstPass,
                                        uint32_t lastPass);

    rhi::TextureHandle AcquirePersistent(rhi::IRhiDevice& device,
                                         const std::string& name,
                                         const rhi::TextureDesc& desc,
                                         bool forceReset,
                                         bool& outNeedsClear);

    void EndFrame(rhi::IRhiDevice& device);

    // Must be called ONLY after device.WaitIdle() (e.g., on resize or shutdown)
    void PurgeAll(rhi::IRhiDevice& device);

    const TransientPoolStats& GetStats() const { return mStats; }

private:
    struct TransientSlot {
        TexturePoolKey key{};
        rhi::TextureHandle handle;
        uint64_t bytes = 0;
        std::vector<std::pair<uint32_t, uint32_t>> usedIntervals;
        bool usedThisFrame = false;
        uint32_t unusedFrames = 0;
    };

    struct PersistentSlot {
        TexturePoolKey key{};
        rhi::TextureHandle handle;
        uint64_t bytes = 0;
        bool usedThisFrame = false;
        uint32_t unusedFrames = 0;
    };

    struct RetiredTexture {
        rhi::TextureHandle handle;
        uint64_t bytes = 0;
        uint32_t framesLeft = kEvictAfterUnusedFrames;
    };

    static bool IsValidDesc(const rhi::TextureDesc& desc);
    static bool IntervalsOverlap(uint32_t aFirst, uint32_t aLast, uint32_t bFirst, uint32_t bLast);

    std::vector<TransientSlot> mTransientSlots;
    std::unordered_map<std::string, PersistentSlot> mPersistentSlots;
    std::vector<RetiredTexture> mRetired;
    TransientPoolStats mStats{};
    uint64_t mFrameNumber = 0;
};

} // namespace mnr
