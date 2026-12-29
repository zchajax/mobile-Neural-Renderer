#include "render_graph/TransientTexturePool.h"
#include "core/Log.h"

#include <algorithm>

namespace mnr {

namespace {

uint32_t FormatBytesPerTexel(rhi::Format fmt) {
    switch (fmt) {
        case rhi::Format::R8_Unorm:
            return 1;
        case rhi::Format::R8G8_Unorm:
        case rhi::Format::R16_Float:
        case rhi::Format::D16_Unorm:
            return 2;
        case rhi::Format::R8G8B8A8_Unorm:
        case rhi::Format::R8G8B8A8_Srgb:
        case rhi::Format::B8G8R8A8_Unorm:
        case rhi::Format::B8G8R8A8_Srgb:
        case rhi::Format::R16G16_Float:
        case rhi::Format::R32_Uint:
        case rhi::Format::R32_Float:
        case rhi::Format::D32_Float:
            return 4;
        case rhi::Format::R16G16B16A16_Float:
        case rhi::Format::R32G32_Float:
            return 8;
        case rhi::Format::R32G32B32_Float:
            return 12;
        case rhi::Format::R32G32B32A32_Float:
            return 16;
        default:
            return 4;
    }
}

} // namespace

bool TransientTexturePool::IsValidDesc(const rhi::TextureDesc& desc) {
    return desc.width > 0 && desc.height > 0 &&
           desc.mipLevels > 0 && desc.arrayLayers > 0 &&
           desc.format != rhi::Format::Undefined &&
           desc.usage != rhi::TextureUsage::None;
}

bool TransientTexturePool::IntervalsOverlap(uint32_t aFirst, uint32_t aLast, uint32_t bFirst, uint32_t bLast) {
    return !(aLast < bFirst || bLast < aFirst);
}

uint64_t TransientTexturePool::EstimateTextureBytes(const rhi::TextureDesc& desc) {
    if (!IsValidDesc(desc)) return 0;
    const uint32_t layers = (desc.type == rhi::TextureType::TexCube) ? 6u : desc.arrayLayers;
    uint32_t blockW = 1, blockH = 1, bytesPerBlock = 0;
    const bool compressed = rhi::IsCompressedFormat(desc.format) &&
                            rhi::GetFormatBlockMetrics(desc.format, blockW, blockH, bytesPerBlock);
    const uint64_t bpp = compressed ? 0ull : FormatBytesPerTexel(desc.format);
    uint64_t perLayer = 0;
    uint32_t w = desc.width;
    uint32_t h = desc.height;
    for (uint32_t m = 0; m < desc.mipLevels; ++m) {
        if (compressed) {
            const uint64_t bx = (static_cast<uint64_t>(w) + blockW - 1ull) / blockW;
            const uint64_t by = (static_cast<uint64_t>(h) + blockH - 1ull) / blockH;
            perLayer += bx * by * static_cast<uint64_t>(bytesPerBlock);
        } else {
            perLayer += static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * bpp;
        }
        w = std::max(1u, w >> 1u);
        h = std::max(1u, h >> 1u);
    }
    return perLayer * static_cast<uint64_t>(layers);
}

uint32_t TransientTexturePool::PlanTransientIntervals(const std::vector<TransientIntervalRequest>& requests,
                                                      std::vector<uint32_t>& outSlotIndices) {
    outSlotIndices.assign(requests.size(), 0u);
    struct VirtualSlot {
        TexturePoolKey key;
        std::vector<std::pair<uint32_t, uint32_t>> intervals;
    };
    std::vector<VirtualSlot> slots;
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto& req = requests[i];
        const uint32_t f = std::min(req.firstPass, req.lastPass);
        const uint32_t l = std::max(req.firstPass, req.lastPass);
        int found = -1;
        for (size_t s = 0; s < slots.size(); ++s) {
            if (slots[s].key != req.key) continue;
            bool overlaps = false;
            for (const auto& iv : slots[s].intervals) {
                if (IntervalsOverlap(f, l, iv.first, iv.second)) {
                    overlaps = true;
                    break;
                }
            }
            if (!overlaps) {
                found = static_cast<int>(s);
                break;
            }
        }
        if (found >= 0) {
            slots[static_cast<size_t>(found)].intervals.emplace_back(f, l);
            outSlotIndices[i] = static_cast<uint32_t>(found);
        } else {
            outSlotIndices[i] = static_cast<uint32_t>(slots.size());
            slots.push_back({req.key, {{f, l}}});
        }
    }
    return static_cast<uint32_t>(slots.size());
}

void TransientTexturePool::BeginFrame(uint64_t frameNumber) {
    mFrameNumber = frameNumber;
    for (auto& slot : mTransientSlots) {
        slot.usedIntervals.clear();
        slot.usedThisFrame = false;
    }
    for (auto& kv : mPersistentSlots) {
        kv.second.usedThisFrame = false;
    }
    mStats = {};
}

rhi::TextureHandle TransientTexturePool::AcquireTransient(rhi::IRhiDevice& device,
                                                          const rhi::TextureDesc& desc,
                                                          uint32_t firstPass,
                                                          uint32_t lastPass) {
    if (!IsValidDesc(desc)) {
        MNR_LOG_ERROR("TransientTexturePool::AcquireTransient: invalid TextureDesc (%ux%u, fmt=%u)",
                      desc.width, desc.height, static_cast<unsigned>(desc.format));
        return {};
    }
    if (firstPass > lastPass) std::swap(firstPass, lastPass);

    const TexturePoolKey key = TexturePoolKey::FromDesc(desc);
    const uint64_t bytes = EstimateTextureBytes(desc);

    for (auto& slot : mTransientSlots) {
        if (slot.key != key || !slot.handle.IsValid()) continue;
        bool overlaps = false;
        for (const auto& iv : slot.usedIntervals) {
            if (IntervalsOverlap(firstPass, lastPass, iv.first, iv.second)) {
                overlaps = true;
                break;
            }
        }
        if (!overlaps) {
            slot.usedIntervals.emplace_back(firstPass, lastPass);
            slot.usedThisFrame = true;
            slot.unusedFrames = 0;
            ++mStats.logicalTransientCount;
            mStats.logicalTransientBytes += bytes;
            return slot.handle;
        }
    }

    rhi::TextureHandle h = device.CreateTexture(desc);
    if (!h.IsValid()) {
        MNR_LOG_ERROR("TransientTexturePool::AcquireTransient: CreateTexture failed for '%s' (%ux%u)",
                      desc.debugName ? desc.debugName : "unnamed", desc.width, desc.height);
        return {};
    }

    TransientSlot slot{};
    slot.key = key;
    slot.handle = h;
    slot.bytes = bytes;
    slot.usedIntervals.emplace_back(firstPass, lastPass);
    slot.usedThisFrame = true;
    slot.unusedFrames = 0;
    mTransientSlots.push_back(std::move(slot));

    ++mStats.logicalTransientCount;
    mStats.logicalTransientBytes += bytes;
    return h;
}

rhi::TextureHandle TransientTexturePool::AcquirePersistent(rhi::IRhiDevice& device,
                                                           const std::string& name,
                                                           const rhi::TextureDesc& desc,
                                                           bool forceReset,
                                                           bool& outNeedsClear) {
    outNeedsClear = false;
    if (name.empty() || !IsValidDesc(desc)) {
        MNR_LOG_ERROR("TransientTexturePool::AcquirePersistent: invalid name or TextureDesc for '%s'",
                      name.c_str());
        return {};
    }

    const TexturePoolKey key = TexturePoolKey::FromDesc(desc);
    const uint64_t bytes = EstimateTextureBytes(desc);

    auto it = mPersistentSlots.find(name);
    if (it != mPersistentSlots.end()) {
        if (it->second.key == key && it->second.handle.IsValid()) {
            it->second.usedThisFrame = true;
            it->second.unusedFrames = 0;
            outNeedsClear = forceReset;
            return it->second.handle;
        }
        // Descriptor changed mid-frame: retire old texture safely after kEvictAfterUnusedFrames
        if (it->second.handle.IsValid()) {
            mRetired.push_back({it->second.handle, it->second.bytes, kEvictAfterUnusedFrames});
            it->second.handle = {};
        }
    }

    rhi::TextureHandle h = device.CreateTexture(desc);
    if (!h.IsValid()) {
        if (it != mPersistentSlots.end()) {
            mPersistentSlots.erase(it);
        }
        MNR_LOG_ERROR("TransientTexturePool::AcquirePersistent: CreateTexture failed for '%s' (%ux%u)",
                      name.c_str(), desc.width, desc.height);
        return {};
    }

    PersistentSlot slot{};
    slot.key = key;
    slot.handle = h;
    slot.bytes = bytes;
    slot.usedThisFrame = true;
    slot.unusedFrames = 0;
    mPersistentSlots[name] = slot;
    outNeedsClear = true;
    return h;
}

void TransientTexturePool::EndFrame(rhi::IRhiDevice& device) {
    // 1. Reclaim retired textures whose in-flight frames have completed
    for (auto it = mRetired.begin(); it != mRetired.end();) {
        if (it->framesLeft > 0) --it->framesLeft;
        if (it->framesLeft == 0) {
            device.DestroyTexture(it->handle);
            it = mRetired.erase(it);
        } else {
            ++it;
        }
    }

    // 2. Evict idle transient slots after kEvictAfterUnusedFrames consecutive unused frames
    for (auto it = mTransientSlots.begin(); it != mTransientSlots.end();) {
        if (!it->usedThisFrame) {
            ++it->unusedFrames;
            if (it->unusedFrames >= kEvictAfterUnusedFrames) {
                device.DestroyTexture(it->handle);
                it = mTransientSlots.erase(it);
                continue;
            }
        }
        ++it;
    }

    // 3. Evict idle persistent slots after kEvictAfterUnusedFrames consecutive unused frames
    for (auto it = mPersistentSlots.begin(); it != mPersistentSlots.end();) {
        if (!it->second.usedThisFrame) {
            ++it->second.unusedFrames;
            if (it->second.unusedFrames >= kEvictAfterUnusedFrames) {
                device.DestroyTexture(it->second.handle);
                it = mPersistentSlots.erase(it);
                continue;
            }
        }
        ++it;
    }

    // 4. Recompute accurate resident & aliasing savings statistics
    mStats.physicalTransientCount = 0;
    mStats.activePersistentCount = 0;
    mStats.cachedIdleCount = 0;
    mStats.activeTransientBytes = 0;
    mStats.activePersistentBytes = 0;
    mStats.totalResidentBytes = 0;

    for (const auto& s : mTransientSlots) {
        mStats.totalResidentBytes += s.bytes;
        if (s.usedThisFrame) {
            ++mStats.physicalTransientCount;
            mStats.activeTransientBytes += s.bytes;
        } else {
            ++mStats.cachedIdleCount;
        }
    }
    for (const auto& kv : mPersistentSlots) {
        mStats.totalResidentBytes += kv.second.bytes;
        if (kv.second.usedThisFrame) {
            ++mStats.activePersistentCount;
            mStats.activePersistentBytes += kv.second.bytes;
        } else {
            ++mStats.cachedIdleCount;
        }
    }
    for (const auto& r : mRetired) {
        mStats.totalResidentBytes += r.bytes;
    }
    mStats.aliasedSavedBytes = (mStats.logicalTransientBytes > mStats.activeTransientBytes)
                                   ? (mStats.logicalTransientBytes - mStats.activeTransientBytes)
                                   : 0ull;
}

void TransientTexturePool::PurgeAll(rhi::IRhiDevice& device) {
    for (auto& s : mTransientSlots) {
        device.DestroyTexture(s.handle);
    }
    mTransientSlots.clear();
    for (auto& kv : mPersistentSlots) {
        device.DestroyTexture(kv.second.handle);
    }
    mPersistentSlots.clear();
    for (auto& r : mRetired) {
        device.DestroyTexture(r.handle);
    }
    mRetired.clear();
    mStats = {};
}

} // namespace mnr
