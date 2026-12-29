#pragma once

#include "rhi/RhiTypes.h"

#include <cstdint>

namespace mnr::rhi {

class ICommandList;

// ============================================================================
// Platform UI Backend Integration (ImGui_ImplVulkan / ImGui_ImplMetal)
// ============================================================================
class IRhiUiBackend {
public:
    virtual ~IRhiUiBackend() = default;

    virtual bool Init(Format outputFormat, uint32_t imageCount, void* nativeWindowHandle) = 0;
    virtual void BeginFrame() = 0;
    virtual void Render(ICommandList& cmd) = 0;
    virtual void Shutdown() = 0;
};

} // namespace mnr::rhi
