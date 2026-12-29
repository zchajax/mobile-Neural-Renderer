#pragma once

#include "core/Types.h"
#include "rhi/Rhi.h"

#include <cstdint>
#include <type_traits>

namespace mnr {

struct FrameContext;

struct UniformSlice {
    rhi::BufferHandle buffer;
    uint64_t offset = 0;
    uint64_t size = 0;

    bool IsValid() const { return buffer.IsValid() && size > 0; }
    rhi::BindGroupEntry AsBinding(uint32_t binding) const {
        return rhi::BindGroupEntry::Uniform(binding, buffer, size, offset);
    }
};

// Per-frame persistently mapped linear UBO bump allocator (Diligent/The-Forge style).
// Eliminates per-pass mUbos[kMaxFramesInFlight][kViewSlots] boilerplate while preserving
// Vulkan minUniformBufferOffsetAlignment & Metal 256-byte setBuffer:offset: alignment.
class FrameUniformArena {
public:
    static constexpr uint64_t kDefaultBytesPerFrame = 256ull * 1024ull;

    // Pure alignment helper (unit-testable without a GPU device)
    static uint64_t AlignUp(uint64_t value, uint64_t alignment);

    bool Initialize(rhi::IRhiDevice& device, uint64_t bytesPerFrame = kDefaultBytesPerFrame);
    void BeginFrame(uint32_t frameIndex);

    UniformSlice PushBytes(rhi::IRhiDevice& device, uint32_t frameIndex, const void* data, uint64_t byteSize);

    template <typename T>
    UniformSlice Push(rhi::IRhiDevice& device, uint32_t frameIndex, const T& value) {
        static_assert(std::is_trivially_copyable_v<T>, "FrameUniformArena::Push requires trivially copyable UBO");
        return PushBytes(device, frameIndex, &value, sizeof(T));
    }

    template <typename T>
    UniformSlice Push(const FrameContext& fc, const T& value);

    void Destroy(rhi::IRhiDevice& device);

    uint64_t GetCapacityPerFrame() const { return mCapacity; }
    uint64_t GetAlignment() const { return mAlignment; }
    uint64_t GetUsedBytes(uint32_t frameIndex) const {
        return (frameIndex < kMaxFramesInFlight) ? mCursors[frameIndex] : 0ull;
    }
    uint64_t GetPeakBytes() const { return mPeakBytes; }
    uint64_t GetTotalAllocatedBytes() const { return mCapacity * kMaxFramesInFlight; }

private:
    rhi::BufferHandle mBuffers[kMaxFramesInFlight]{};
    uint8_t* mMapped[kMaxFramesInFlight]{};
    uint64_t mCursors[kMaxFramesInFlight]{};
    bool mOverflowLogged[kMaxFramesInFlight]{};
    uint64_t mCapacity = 0;
    uint64_t mAlignment = 256;
    uint64_t mPeakBytes = 0;
};

} // namespace mnr
