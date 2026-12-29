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
        f.scopeNested.clear();
        f.nextQuery = 0;
        f.activeDepth = 0;
        f.frameNumber = 0;
        f.hasRecorded = false;
    }
    mLastTimings.clear();
    mEmaMs.clear();
    mTotalGpuMs = 0.0f;
    mLastFrameGpuMs = 0.0f;
    mLastFrameGpuSpanMs = 0.0f;
    mLastResolvedFrameNumber = 0;
    mHasResolvedFrame = false;
}

void GpuProfiler::Destroy(VulkanContext& ctx) {
    for (auto& f : mFrames) {
        if (f.queryPool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(ctx.GetDevice(), f.queryPool, nullptr);
            f.queryPool = VK_NULL_HANDLE;
        }
        f.scopeNames.clear();
        f.scopeNested.clear();
        f.nextQuery = 0;
        f.activeDepth = 0;
        f.hasRecorded = false;
    }
    mHasResolvedFrame = false;
}

void GpuProfiler::BeginFrame(VkCommandBuffer cmd, uint32_t frameIndex, uint64_t frameNumber) {
    if (!mSupported) return;
    auto& f = mFrames[frameIndex % kMaxFramesInFlight];
    vkCmdResetQueryPool(cmd, f.queryPool, 0, kMaxScopes * 2);
    f.scopeNames.clear();
    f.scopeNested.clear();
    f.nextQuery = 0;
    f.activeDepth = 0;
    f.frameNumber = frameNumber;
    f.hasRecorded = true;
}

void GpuProfiler::DiscardFrame(uint32_t frameIndex) {
    auto& f = mFrames[frameIndex % kMaxFramesInFlight];
    f.scopeNames.clear();
    f.scopeNested.clear();
    f.nextQuery = 0;
    f.activeDepth = 0;
    f.hasRecorded = false;
}

uint32_t GpuProfiler::BeginScope(VkCommandBuffer cmd, uint32_t frameIndex, const std::string& name) {
    if (!mSupported) return UINT32_MAX;
    auto& f = mFrames[frameIndex % kMaxFramesInFlight];
    if (f.nextQuery + 2 > kMaxScopes * 2) return UINT32_MAX;

    uint32_t scopeId = f.nextQuery;
    f.scopeNames.push_back(name);
    f.scopeNested.push_back(f.activeDepth > 0 ? 1u : 0u);
    ++f.activeDepth;
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, f.queryPool, scopeId);
    f.nextQuery += 2;
    return scopeId;
}

void GpuProfiler::EndScope(VkCommandBuffer cmd, uint32_t frameIndex, uint32_t scopeId) {
    if (!mSupported || scopeId == UINT32_MAX) return;
    auto& f = mFrames[frameIndex % kMaxFramesInFlight];
    if (f.activeDepth > 0) --f.activeDepth;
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
    mLastFrameGpuSpanMs = 0.0f;

    uint64_t minStart = UINT64_MAX;
    uint64_t maxEnd = 0;
    bool anyValid = false;

    for (size_t i = 0; i < f.scopeNames.size(); ++i) {
        uint64_t t0 = timestamps[i * 2];
        uint64_t t1 = timestamps[i * 2 + 1];
        float ms = (t1 >= t0) ? static_cast<float>(t1 - t0) * mTimestampPeriodNs * 1e-6f : 0.0f;
        if (t1 >= t0) {
            if (t0 < minStart) minStart = t0;
            if (t1 > maxEnd) maxEnd = t1;
            anyValid = true;
        }

        auto it = mEmaMs.find(f.scopeNames[i]);
        float avg = (it == mEmaMs.end()) ? ms : (it->second * 0.9f + ms * 0.1f);
        mEmaMs[f.scopeNames[i]] = avg;

        mLastTimings.push_back({f.scopeNames[i], ms, avg});
        // Sum only top-level (non-nested) scopes so detail sub-scopes never double-count total GPU time.
        if (i >= f.scopeNested.size() || f.scopeNested[i] == 0u) {
            mLastFrameGpuMs += ms;
            mTotalGpuMs += avg;
        }
    }

    if (anyValid && maxEnd >= minStart) {
        mLastFrameGpuSpanMs = static_cast<float>(maxEnd - minStart) * mTimestampPeriodNs * 1e-6f;
    }
    mLastResolvedFrameNumber = f.frameNumber;
    mHasResolvedFrame = true;
}

} // namespace mnr
