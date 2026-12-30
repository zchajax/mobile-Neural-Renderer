#pragma once

#include "rhi/RhiProfiler.h"
#include "rhi/RhiTypes.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace mnr {

// Lightweight unified telemetry & memory ledger shared across core engine and research modules.
class TelemetrySink {
public:
    struct MetricEntry {
        std::string group;
        std::string key;
        double value = 0.0;
        std::string unit;
    };

    struct TagEntry {
        std::string group;
        std::string key;
        std::string value;
    };

    struct MemoryEntry {
        std::string owner;
        std::string category; // e.g. "resident", "transient", "cache", "weights"
        uint64_t bytes = 0;
    };

    void ResetFrame();

    void RecordMetric(const std::string& group, const std::string& key, double value, const std::string& unit = {});
    void RecordTag(const std::string& group, const std::string& key, const std::string& value);
    void RecordMemory(const std::string& owner, const std::string& category, uint64_t bytes);

    uint64_t GetTotalMemoryBytes() const;
    uint64_t GetOwnerMemoryBytes(const std::string& owner) const;

    const std::vector<MetricEntry>& GetMetrics() const { return mMetrics; }
    const std::vector<TagEntry>& GetTags() const { return mTags; }
    const std::vector<MemoryEntry>& GetMemoryEntries() const { return mMemory; }

    // Format structured key=value summary for logs (optionally filtered by group)
    std::string FormatSummary(const std::string& groupFilter = {}) const;

private:
    std::vector<MetricEntry> mMetrics;
    std::vector<TagEntry> mTags;
    std::vector<MemoryEntry> mMemory;
};

// Reusable per-frame CSV performance recorder (owns sample buffering, atomic write, and fail-closed error state).
// Preserves the original M6-B 18-column prefix and appends M8 LabGiSolver per-stage columns.
class FramePerfRecorder {
public:
    struct Config {
        std::string csvPath;
        uint32_t maxFrames = 0; // 0 = flush on Shutdown / explicit Flush()
        std::string modeName = "off";
        bool detail = false;
    };

    struct Sample {
        uint64_t frame = 0;
        float cpuMs = 0.0f;
        uint64_t gpuSampleFrame = 0;
        uint8_t gpuValid = 0;
        float gpuSpanMs = 0.0f;
        float gpuTopSumMs = 0.0f;
        float labDirectMs = 0.0f;
        float labTransportMs = 0.0f;
        std::array<float, 10> stageMs{};
        float labGiMs = 0.0f;
        std::array<float, 8> giStageMs{}; // gnn_node..gnn_resolve, reconstruct, composite
    };

    void Reset(const Config& cfg);
    void SetMetadata(rhi::Extent2D renderExtent, rhi::Extent2D displayExtent, uint64_t bufferBytes);
    void RecordFrame(uint64_t frameNumber,
                     float cpuMs,
                     const rhi::IRhiProfiler& profiler,
                     rhi::Extent2D renderExtent,
                     rhi::Extent2D displayExtent,
                     uint64_t bufferBytes);
    bool Flush();

    bool IsEnabled() const { return !mConfig.csvPath.empty(); }
    bool IsFlushed() const { return mFlushed; }
    bool IsFinished() const { return mConfig.maxFrames > 0 && mFlushed; }
    bool HasWriteError() const { return mWriteFailed; }
    size_t SampleCount() const { return mSamples.size(); }

private:
    Config mConfig;
    rhi::Extent2D mLastRenderExtent{0, 0};
    rhi::Extent2D mLastDisplayExtent{0, 0};
    uint64_t mLastBufferBytes = 0;
    bool mFlushed = false;
    bool mWriteFailed = false;
    std::vector<Sample> mSamples;
};

} // namespace mnr
