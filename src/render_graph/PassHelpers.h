#pragma once

#include "core/Types.h"
#include "render_graph/FrameUniformArena.h"
#include "render_graph/RenderPass.h"
#include "rhi/Rhi.h"

#include <cstdint>
#include <vector>

namespace mnr {

// Exact structural cache key for BindGroup caching (never relies on lossy hash-only matching)
struct BindGroupCacheKey {
    struct EntryKey {
        uint32_t binding = 0;
        uint32_t arrayElement = 0;
        rhi::BindingType type = rhi::BindingType::UniformBuffer;
        uint64_t bufferId = 0;
        uint64_t bufferOffset = 0;
        uint64_t bufferRange = 0;
        uint64_t textureId = 0;
        uint64_t textureViewId = 0;
        rhi::ResourceState textureState = rhi::ResourceState::ShaderRead;
        uint64_t samplerId = 0;

        bool operator==(const EntryKey& o) const {
            return binding == o.binding && arrayElement == o.arrayElement && type == o.type &&
                   bufferId == o.bufferId && bufferOffset == o.bufferOffset && bufferRange == o.bufferRange &&
                   textureId == o.textureId && textureViewId == o.textureViewId &&
                   textureState == o.textureState && samplerId == o.samplerId;
        }
        bool operator!=(const EntryKey& o) const { return !(*this == o); }
    };

    uint64_t layoutId = 0;
    uint64_t hash = 0;
    std::vector<EntryKey> entries;

    static BindGroupCacheKey Build(rhi::BindGroupLayoutHandle layout,
                                   const std::vector<rhi::BindGroupEntry>& rawEntries);

    bool operator==(const BindGroupCacheKey& o) const {
        return layoutId == o.layoutId && hash == o.hash && entries == o.entries;
    }
};

struct BindGroupCacheStats {
    uint32_t liveGroups = 0;
    uint32_t frameHits = 0;
    uint32_t frameReuses = 0;
    uint32_t frameCreates = 0;
};

// Per-frame-slot BindGroup cache:
// - Strictly partitions descriptors by frameIndex [0..kMaxFramesInFlight-1] -> zero in-flight descriptor races
// - Steady-state exact hit -> 0 vkUpdateDescriptorSets / 0 MTLArgumentEncoder writes
// - On UBO offset or transient texture change -> recycles an unused-this-frame BindGroup with the same layout
//   (0 vkAllocateDescriptorSets churn!)
// - Auto-evicts BindGroups unused for kEvictAfterUnusedFrames cycles of that frame slot
class TransientBindGroupCache {
public:
    static constexpr uint32_t kEvictAfterUnusedFrames = 60;

    void BeginFrame(uint32_t frameIndex);

    rhi::BindGroupHandle Acquire(rhi::IRhiDevice& device,
                                 uint32_t frameIndex,
                                 rhi::BindGroupLayoutHandle layout,
                                 const std::vector<rhi::BindGroupEntry>& entries);

    void EndFrame(rhi::IRhiDevice& device, uint32_t frameIndex);

    // Must be called ONLY after device.WaitIdle() (e.g., on resize or shutdown)
    void PurgeAll(rhi::IRhiDevice& device);

    const BindGroupCacheStats& GetStats() const { return mStats; }

private:
    struct CachedEntry {
        BindGroupCacheKey key;
        rhi::BindGroupHandle group;
        bool usedThisFrame = false;
        uint32_t unusedFrames = 0;
    };

    std::vector<CachedEntry> mSlots[kMaxFramesInFlight];
    BindGroupCacheStats mStats{};
};

// Inline FrameUniformArena::Push(const FrameContext&, const T&) now that FrameContext is complete
template <typename T>
inline UniformSlice FrameUniformArena::Push(const FrameContext& fc, const T& value) {
    if (!fc.device) return {};
    return Push(*fc.device, fc.frameIndex, value);
}

namespace PassHelpers {

// One-line compute dispatch using TransientBindGroupCache (zero manual BindGroup/OnResize boilerplate)
bool DispatchCompute(FrameContext& fc,
                     rhi::PipelineHandle pipeline,
                     rhi::BindGroupLayoutHandle layout,
                     const std::vector<rhi::BindGroupEntry>& entries,
                     uint32_t groupsX,
                     uint32_t groupsY,
                     uint32_t groupsZ = 1u,
                     const void* pushData = nullptr,
                     uint32_t pushSize = 0u);

template <typename PushT>
inline bool DispatchCompute(FrameContext& fc,
                            rhi::PipelineHandle pipeline,
                            rhi::BindGroupLayoutHandle layout,
                            const std::vector<rhi::BindGroupEntry>& entries,
                            uint32_t groupsX,
                            uint32_t groupsY,
                            uint32_t groupsZ,
                            const PushT& pushConst) {
    static_assert(std::is_trivially_copyable_v<PushT>, "PushConstant must be trivially copyable");
    static_assert(sizeof(PushT) <= 128, "PushConstant exceeds 128 B mobile Vulkan/Metal limit");
    return DispatchCompute(fc, pipeline, layout, entries, groupsX, groupsY, groupsZ, &pushConst,
                           static_cast<uint32_t>(sizeof(PushT)));
}

inline uint32_t DivUp(uint32_t n, uint32_t d) {
    return (d == 0u) ? 0u : ((n + d - 1u) / d);
}

} // namespace PassHelpers

} // namespace mnr
