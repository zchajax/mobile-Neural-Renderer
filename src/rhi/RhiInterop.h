#pragma once

#include "rhi/RhiTypes.h"

#include <cstdint>

namespace mnr::rhi {

// ============================================================================
// Cross-Accelerator External Memory & Ownership Interop
// (Android AHardwareBuffer <-> Vulkan, Apple IOSurface <-> Metal/CoreML)
// Ownership state is tracked inside the backend buffer resource, never leaked
// as caller-maintained boolean flags.
// ============================================================================
class IRhiInterop {
public:
    virtual ~IRhiInterop() = default;

    virtual bool CreateExternalSharedBuffer(uint64_t byteSize, BufferUsage usage,
                                            ExternalSharedBufferInfo& outInfo,
                                            const char* debugName = nullptr) = 0;
    virtual void DestroyExternalSharedBuffer(ExternalSharedBufferInfo& info) = 0;

    // Query / restore internal GPU vs external-runtime ownership tracking (e.g. rollback on pre-submit flush failure)
    virtual bool IsBufferOwnedByExternalRuntime(BufferHandle buf) const = 0;
    virtual void SetBufferExternalOwnership(BufferHandle buf, bool ownedByExternal) = 0;
};

} // namespace mnr::rhi
