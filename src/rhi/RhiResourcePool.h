#pragma once

#include "rhi/RhiTypes.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mnr::rhi {

// ============================================================================
// Generational Handle Resource Pool shared by VulkanRhi and MetalRhi
// Packs (generation:32 | index+1:32) into Handle::id so:
//   1. Freed slots are reused via a free-list (zero unbounded vector growth)
//   2. Stale / double-freed handles are rejected safely via generation check
//   3. Live object counts & debug names are tracked uniformly across backends
// ============================================================================
template <typename SlotT, typename HandleT>
class ResourcePool {
public:
    HandleT Allocate(SlotT&& slot, const char* debugName = nullptr) {
        uint32_t idx = 0;
        if (!mFreeList.empty()) {
            idx = mFreeList.back();
            mFreeList.pop_back();
            auto& e = mEntries[idx];
            e.value = std::move(slot);
            e.alive = true;
#if !defined(NDEBUG)
            e.debugName = debugName ? debugName : "";
#else
            (void)debugName;
#endif
        } else {
            idx = static_cast<uint32_t>(mEntries.size());
            Entry e{};
            e.value = std::move(slot);
            e.generation = 1u;
            e.alive = true;
#if !defined(NDEBUG)
            e.debugName = debugName ? debugName : "";
#else
            (void)debugName;
#endif
            mEntries.push_back(std::move(e));
        }
        ++mLiveCount;
        return PackHandle(idx, mEntries[idx].generation);
    }

    SlotT* Get(HandleT h) {
        uint32_t idx = 0, gen = 0;
        if (!UnpackHandle(h, idx, gen)) return nullptr;
        auto& e = mEntries[idx];
        return (e.alive && e.generation == gen) ? &e.value : nullptr;
    }

    const SlotT* Get(HandleT h) const {
        uint32_t idx = 0, gen = 0;
        if (!UnpackHandle(h, idx, gen)) return nullptr;
        const auto& e = mEntries[idx];
        return (e.alive && e.generation == gen) ? &e.value : nullptr;
    }

    bool Release(HandleT h) {
        uint32_t idx = 0, gen = 0;
        if (!UnpackHandle(h, idx, gen)) return false;
        auto& e = mEntries[idx];
        if (!e.alive || e.generation != gen) return false;
        e.alive = false;
        e.value = SlotT{}; // Immediately drops ARC/strong refs on Metal
#if !defined(NDEBUG)
        e.debugName.clear();
#endif
        if (++e.generation == 0u) e.generation = 1u;
        mFreeList.push_back(idx);
        if (mLiveCount > 0) --mLiveCount;
        return true;
    }

    template <typename Fn>
    void ForEachLive(Fn&& fn) {
        for (auto& e : mEntries) {
            if (e.alive) fn(e.value);
        }
    }

    void Clear() {
        mEntries.clear();
        mFreeList.clear();
        mLiveCount = 0;
    }

    size_t LiveCount() const { return mLiveCount; }
    size_t Capacity() const { return mEntries.size(); }

private:
    struct Entry {
        SlotT value{};
        uint32_t generation = 1u;
        bool alive = false;
#if !defined(NDEBUG)
        std::string debugName;
#endif
    };

    static HandleT PackHandle(uint32_t index, uint32_t generation) {
        const uint64_t packed = (static_cast<uint64_t>(generation) << 32u) |
                                static_cast<uint64_t>(index + 1u);
        return HandleT{packed};
    }

    bool UnpackHandle(HandleT h, uint32_t& outIndex, uint32_t& outGen) const {
        if (!h.IsValid()) return false;
        const uint32_t idxPlus1 = static_cast<uint32_t>(h.id & 0xFFFFFFFFull);
        const uint32_t gen = static_cast<uint32_t>(h.id >> 32u);
        if (idxPlus1 == 0u || gen == 0u) return false;
        const uint32_t idx = idxPlus1 - 1u;
        if (idx >= mEntries.size()) return false;
        outIndex = idx;
        outGen = gen;
        return true;
    }

    std::vector<Entry> mEntries;
    std::vector<uint32_t> mFreeList;
    size_t mLiveCount = 0;
};

} // namespace mnr::rhi
