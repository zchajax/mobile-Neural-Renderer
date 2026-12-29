#include "render_graph/FrameUniformArena.h"
#include "core/Log.h"

#include <algorithm>
#include <cstring>

namespace mnr {

uint64_t FrameUniformArena::AlignUp(uint64_t value, uint64_t alignment) {
    if (alignment <= 1ull) return value;
    const uint64_t rem = value % alignment;
    if (rem == 0ull) return value;
    const uint64_t add = alignment - rem;
    if (value > UINT64_MAX - add) return UINT64_MAX;
    return value + add;
}

bool FrameUniformArena::Initialize(rhi::IRhiDevice& device, uint64_t bytesPerFrame) {
    Destroy(device);
    const uint64_t hwAlign = std::max<uint64_t>(1ull, device.GetCaps().minUniformBufferOffsetAlignment);
    // 256 B minimum satisfies both Vulkan mobile/desktop UBO offset rules and Metal Apple Silicon/macOS alignment
    mAlignment = std::max<uint64_t>(256ull, hwAlign);
    const uint64_t requested = std::max<uint64_t>(bytesPerFrame, mAlignment);
    mCapacity = AlignUp(requested, mAlignment);
    if (mCapacity == UINT64_MAX) {
        MNR_LOG_ERROR("FrameUniformArena::Initialize: capacity overflow");
        mCapacity = 0;
        return false;
    }

    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        mBuffers[fi] = device.CreateBuffer({
            mCapacity,
            rhi::BufferUsage::Uniform,
            rhi::MemoryUsage::CpuToGpu,
            true,
            fi == 0 ? "FrameUniformArena_0" : "FrameUniformArena_1"
        });
        mMapped[fi] = mBuffers[fi].IsValid() ? static_cast<uint8_t*>(device.GetBufferMappedPtr(mBuffers[fi])) : nullptr;
        if (!mBuffers[fi].IsValid() || !mMapped[fi]) {
            MNR_LOG_ERROR("FrameUniformArena::Initialize: failed to allocate persistently mapped UBO ring slot %u (%llu B)",
                          fi, static_cast<unsigned long long>(mCapacity));
            Destroy(device);
            return false;
        }
        mCursors[fi] = 0;
        mOverflowLogged[fi] = false;
    }
    mPeakBytes = 0;
    return true;
}

void FrameUniformArena::BeginFrame(uint32_t frameIndex) {
    if (frameIndex >= kMaxFramesInFlight) return;
    mCursors[frameIndex] = 0;
    mOverflowLogged[frameIndex] = false;
}

UniformSlice FrameUniformArena::PushBytes(rhi::IRhiDevice& device, uint32_t frameIndex,
                                          const void* data, uint64_t byteSize) {
    if (frameIndex >= kMaxFramesInFlight || !data || byteSize == 0 || !mMapped[frameIndex] || !mBuffers[frameIndex].IsValid()) {
        return {};
    }
    const uint64_t alignedOff = AlignUp(mCursors[frameIndex], mAlignment);
    if (alignedOff == UINT64_MAX || byteSize > mCapacity || alignedOff > mCapacity - byteSize) {
        if (!mOverflowLogged[frameIndex]) {
            MNR_LOG_ERROR("FrameUniformArena: overflow on frame slot %u (cursor=%llu, req=%llu, cap=%llu)",
                          frameIndex, static_cast<unsigned long long>(mCursors[frameIndex]),
                          static_cast<unsigned long long>(byteSize),
                          static_cast<unsigned long long>(mCapacity));
            mOverflowLogged[frameIndex] = true;
        }
        return {};
    }

    std::memcpy(mMapped[frameIndex] + alignedOff, data, static_cast<size_t>(byteSize));
    // Flush immediately so mid-frame IHostSyncPass GPU flushes always observe coherent UBO writes
    device.FlushMappedBuffer(mBuffers[frameIndex], alignedOff, byteSize);
    mCursors[frameIndex] = alignedOff + byteSize;
    mPeakBytes = std::max(mPeakBytes, mCursors[frameIndex]);
    return {mBuffers[frameIndex], alignedOff, byteSize};
}

void FrameUniformArena::Destroy(rhi::IRhiDevice& device) {
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        device.DestroyBuffer(mBuffers[fi]);
        mMapped[fi] = nullptr;
        mCursors[fi] = 0;
        mOverflowLogged[fi] = false;
    }
    mCapacity = 0;
    mPeakBytes = 0;
}

} // namespace mnr
