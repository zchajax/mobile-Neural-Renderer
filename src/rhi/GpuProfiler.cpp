#include "rhi/GpuProfiler.h"

namespace mnr {

void GpuProfiler::Initialize(VulkanContext& ctx) {
    mSupported = ctx.GetCaps().supportsTimestampQueries;
    mTimestampPeriodNs = ctx.GetCaps().timestampPeriodNs;
    if (!mSupported) return;

    VkQueryPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = kMaxScopes * 2;

    for (auto& f : mFrames) {
        MNR_VK_CHECK(vkCreateQueryPool(ctx.GetDevice(), &ci, nullptr, &f.queryPool));
        f.scopeNames.clear();
        f.nextQuery = 0;
        f.hasRecorded = false;
    }
}

void GpuProfiler::Destroy(VulkanContext& ctx) {
    for (auto& f : mFrames) {
        if (f.queryPool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(ctx.GetDevice(), f.queryPool, nullptr);
            f.queryPool = VK_NULL_HANDLE;
        }
    }
}

void GpuProfiler::BeginFrame(VkCommandBuffer cmd, uint32_t frameIndex) {
    if (!mSupported) return;
    auto& f = mFrames[frameIndex % kMaxFramesInFlight];
    vkCmdResetQueryPool(cmd, f.queryPool, 0, kMaxScopes * 2);
    f.scopeNames.clear();
    f.nextQuery = 0;
    f.hasRecorded = true;
}

uint32_t GpuProfiler::BeginScope(VkCommandBuffer cmd, uint32_t frameIndex, const std::string& name) {
    if (!mSupported) return UINT32_MAX;
    auto& f = mFrames[frameIndex % kMaxFramesInFlight];
    if (f.nextQuery + 2 > kMaxScopes * 2) return UINT32_MAX;

    uint32_t scopeId = f.nextQuery;
    f.scopeNames.push_back(name);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, f.queryPool, scopeId);
    f.nextQuery += 2;
    return scopeId;
}

void GpuProfiler::EndScope(VkCommandBuffer cmd, uint32_t frameIndex, uint32_t scopeId) {
    if (!mSupported || scopeId == UINT32_MAX) return;
    auto& f = mFrames[frameIndex % kMaxFramesInFlight];
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, f.queryPool, scopeId + 1);
}

void GpuProfiler::Resolve(VulkanContext& ctx, uint32_t frameIndex) {
    if (!mSupported) return;
    auto& f = mFrames[frameIndex % kMaxFramesInFlight];
    if (!f.hasRecorded || f.nextQuery == 0) return;

    std::vector<uint64_t> timestamps(f.nextQuery, 0);
    VkResult res = vkGetQueryPoolResults(
        ctx.GetDevice(), f.queryPool, 0, f.nextQuery,
        timestamps.size() * sizeof(uint64_t), timestamps.data(),
        sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);

    if (res != VK_SUCCESS) return;

    mLastTimings.clear();
    mTotalGpuMs = 0.0f;
    mLastFrameGpuMs = 0.0f;

    for (size_t i = 0; i < f.scopeNames.size(); ++i) {
        uint64_t t0 = timestamps[i * 2];
        uint64_t t1 = timestamps[i * 2 + 1];
        float ms = (t1 >= t0) ? static_cast<float>(t1 - t0) * mTimestampPeriodNs * 1e-6f : 0.0f;

        auto it = mEmaMs.find(f.scopeNames[i]);
        float avg = (it == mEmaMs.end()) ? ms : (it->second * 0.9f + ms * 0.1f);
        mEmaMs[f.scopeNames[i]] = avg;

        mLastTimings.push_back({f.scopeNames[i], ms, avg});
        mLastFrameGpuMs += ms;
        mTotalGpuMs += avg;
    }
}

} // namespace mnr
