#pragma once

#include "rhi/VulkanContext.h"
#include <array>
#include <string>
#include <unordered_map>
#include <vector>

namespace mnr {

class GpuProfiler {
public:
    static constexpr uint32_t kMaxScopes = 32;

    void Initialize(VulkanContext& ctx);
    void Destroy(VulkanContext& ctx);

    void BeginFrame(VkCommandBuffer cmd, uint32_t frameIndex);
    uint32_t BeginScope(VkCommandBuffer cmd, uint32_t frameIndex, const std::string& name);
    void EndScope(VkCommandBuffer cmd, uint32_t frameIndex, uint32_t scopeId);

    // Call after waiting on frame fence for frameIndex
    void Resolve(VulkanContext& ctx, uint32_t frameIndex);

    const std::vector<PassTiming>& GetTimings() const { return mLastTimings; }
    float GetTotalGpuMs() const { return mTotalGpuMs; }
    float GetLastFrameGpuMs() const { return mLastFrameGpuMs; }

private:
    struct FrameData {
        VkQueryPool queryPool = VK_NULL_HANDLE;
        std::vector<std::string> scopeNames;
        uint32_t nextQuery = 0;
        bool hasRecorded = false;
    };

    bool mSupported = false;
    float mTimestampPeriodNs = 1.0f;
    std::array<FrameData, kMaxFramesInFlight> mFrames;
    std::vector<PassTiming> mLastTimings;
    std::unordered_map<std::string, float> mEmaMs;
    float mTotalGpuMs = 0.0f;
    float mLastFrameGpuMs = 0.0f;
};

} // namespace mnr
