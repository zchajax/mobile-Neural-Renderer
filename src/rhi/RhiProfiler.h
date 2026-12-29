#pragma once

#include <string>
#include <vector>

namespace mnr::rhi {

struct ScopeTiming {
    std::string name;
    float gpuMs = 0.0f;
    float avgGpuMs = 0.0f;
};

// ============================================================================
// Unified Backend-Agnostic GPU Profiler Readback Interface
// (Vulkan timestamp query pools / Metal MTLCounterSampleBuffer + GPUStartTime)
// ============================================================================
class IRhiProfiler {
public:
    virtual ~IRhiProfiler() = default;

    virtual const std::vector<ScopeTiming>& GetLastTimings() const = 0;
    virtual float GetTotalGpuMs() const = 0;
    virtual float GetLastFrameGpuMs() const = 0;
    virtual float GetLastFrameGpuSpanMs() const = 0;
    virtual uint64_t GetLastResolvedFrameNumber() const = 0;
    virtual bool HasResolvedFrame() const = 0;
};

} // namespace mnr::rhi
