#include "render_graph/PassHelpers.h"
#include "core/Log.h"

#include <algorithm>

namespace mnr {

namespace {

inline uint64_t MixHash64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
    return h;
}

} // namespace

BindGroupCacheKey BindGroupCacheKey::Build(rhi::BindGroupLayoutHandle layout,
                                           const std::vector<rhi::BindGroupEntry>& rawEntries) {
    BindGroupCacheKey key{};
    key.layoutId = layout.id;
    key.entries.reserve(rawEntries.size());
    for (const auto& e : rawEntries) {
        key.entries.push_back({
            e.binding,
            e.arrayElement,
            e.type,
            e.buffer.id,
            e.bufferOffset,
            e.bufferRange,
            e.texture.id,
            e.textureView.id,
            e.textureState,
            e.sampler.id,
        });
    }
    std::sort(key.entries.begin(), key.entries.end(),
              [](const EntryKey& a, const EntryKey& b) {
                  if (a.binding != b.binding) return a.binding < b.binding;
                  return a.arrayElement < b.arrayElement;
              });

    uint64_t h = MixHash64(0xcbf29ce484222325ull, key.layoutId);
    for (const auto& e : key.entries) {
        h = MixHash64(h, (static_cast<uint64_t>(e.binding) << 32u) | e.arrayElement);
        h = MixHash64(h, static_cast<uint64_t>(e.type));
        h = MixHash64(h, e.bufferId);
        h = MixHash64(h, e.bufferOffset);
        h = MixHash64(h, e.bufferRange);
        h = MixHash64(h, e.textureId);
        h = MixHash64(h, e.textureViewId);
        h = MixHash64(h, static_cast<uint64_t>(e.textureState));
        h = MixHash64(h, e.samplerId);
    }
    key.hash = h;
    return key;
}

void TransientBindGroupCache::BeginFrame(uint32_t frameIndex) {
    if (frameIndex >= kMaxFramesInFlight) return;
    for (auto& e : mSlots[frameIndex]) {
        e.usedThisFrame = false;
    }
    mStats.frameHits = 0;
    mStats.frameReuses = 0;
    mStats.frameCreates = 0;
}

rhi::BindGroupHandle TransientBindGroupCache::Acquire(rhi::IRhiDevice& device,
                                                      uint32_t frameIndex,
                                                      rhi::BindGroupLayoutHandle layout,
                                                      const std::vector<rhi::BindGroupEntry>& entries) {
    if (frameIndex >= kMaxFramesInFlight || !layout.IsValid()) return {};

    const BindGroupCacheKey key = BindGroupCacheKey::Build(layout, entries);
    auto& slot = mSlots[frameIndex];

    // 1. Exact cache hit -> 0 descriptor updates, 0 allocations!
    for (auto& cached : slot) {
        if (cached.group.IsValid() && cached.key == key) {
            cached.usedThisFrame = true;
            cached.unusedFrames = 0;
            ++mStats.frameHits;
            return cached.group;
        }
    }

    // 2. Recycle an unused-this-frame BindGroup with identical layout in this frame slot
    //    (previous submission on frameIndex already completed on GPU -> 100% race-free, 0 pool churn!)
    for (auto& cached : slot) {
        if (!cached.usedThisFrame && cached.group.IsValid() && cached.key.layoutId == key.layoutId) {
            device.UpdateBindGroup(cached.group, entries);
            cached.key = key;
            cached.usedThisFrame = true;
            cached.unusedFrames = 0;
            ++mStats.frameReuses;
            return cached.group;
        }
    }

    // 3. Allocate a new BindGroup for this frame slot
    rhi::BindGroupHandle group = device.CreateBindGroup({layout, entries, "CachedPassBG"});
    if (!group.IsValid()) {
        MNR_LOG_ERROR("TransientBindGroupCache::Acquire: CreateBindGroup failed for layout %llu",
                      static_cast<unsigned long long>(layout.id));
        return {};
    }
    slot.push_back({key, group, true, 0u});
    ++mStats.frameCreates;
    return group;
}

void TransientBindGroupCache::EndFrame(rhi::IRhiDevice& device, uint32_t frameIndex) {
    if (frameIndex >= kMaxFramesInFlight) return;
    auto& slot = mSlots[frameIndex];
    for (auto it = slot.begin(); it != slot.end();) {
        if (!it->usedThisFrame) {
            ++it->unusedFrames;
            if (it->unusedFrames >= kEvictAfterUnusedFrames) {
                device.DestroyBindGroup(it->group);
                it = slot.erase(it);
                continue;
            }
        }
        ++it;
    }

    uint32_t total = 0;
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        total += static_cast<uint32_t>(mSlots[fi].size());
    }
    mStats.liveGroups = total;
}

void TransientBindGroupCache::PurgeAll(rhi::IRhiDevice& device) {
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        for (auto& e : mSlots[fi]) {
            device.DestroyBindGroup(e.group);
        }
        mSlots[fi].clear();
    }
    mStats = {};
}

namespace PassHelpers {

bool DispatchCompute(FrameContext& fc,
                     rhi::PipelineHandle pipeline,
                     rhi::BindGroupLayoutHandle layout,
                     const std::vector<rhi::BindGroupEntry>& entries,
                     uint32_t groupsX,
                     uint32_t groupsY,
                     uint32_t groupsZ,
                     const void* pushData,
                     uint32_t pushSize) {
    if (!fc.device || !fc.cmd || !fc.bindGroupCache || fc.frameIndex >= kMaxFramesInFlight) {
        fc.Fail("PassHelpers::DispatchCompute: invalid frame context");
        return false;
    }
    if (!pipeline.IsValid() || !layout.IsValid()) {
        fc.Fail("PassHelpers::DispatchCompute: invalid pipeline or bind group layout");
        return false;
    }
    if (groupsX == 0u || groupsY == 0u || groupsZ == 0u) {
        fc.Fail("PassHelpers::DispatchCompute: zero dispatch group count");
        return false;
    }
    if (pushSize > 128u || (pushSize > 0u && !pushData)) {
        fc.Fail("PassHelpers::DispatchCompute: invalid push constant range");
        return false;
    }

    const rhi::BindGroupHandle bg = fc.bindGroupCache->Acquire(*fc.device, fc.frameIndex, layout, entries);
    if (!bg.IsValid()) {
        fc.Fail("PassHelpers::DispatchCompute: failed to acquire cached bind group");
        return false;
    }

    fc.cmd->BindComputePipeline(pipeline);
    fc.cmd->BindGroup(0, bg);
    if (pushSize > 0u && pushData) {
        fc.cmd->PushConstants(rhi::ShaderStage::Compute, 0u, pushSize, pushData);
    }
    fc.cmd->Dispatch(groupsX, groupsY, groupsZ);
    return true;
}

} // namespace PassHelpers

} // namespace mnr
