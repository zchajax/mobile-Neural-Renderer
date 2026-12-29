#include "core/TelemetrySink.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace mnr {

void TelemetrySink::ResetFrame() {
    mMetrics.clear();
    mTags.clear();
    mMemory.clear();
}

void TelemetrySink::RecordMetric(const std::string& group,
                                 const std::string& key,
                                 double value,
                                 const std::string& unit) {
    if (!std::isfinite(value)) value = 0.0;
    mMetrics.push_back({group, key, value, unit});
}

void TelemetrySink::RecordTag(const std::string& group, const std::string& key, const std::string& value) {
    mTags.push_back({group, key, value});
}

void TelemetrySink::RecordMemory(const std::string& owner, const std::string& category, uint64_t bytes) {
    mMemory.push_back({owner, category, bytes});
}

uint64_t TelemetrySink::GetTotalMemoryBytes() const {
    uint64_t sum = 0;
    for (const auto& m : mMemory) sum += m.bytes;
    return sum;
}

uint64_t TelemetrySink::GetOwnerMemoryBytes(const std::string& owner) const {
    uint64_t sum = 0;
    for (const auto& m : mMemory) {
        if (m.owner == owner) sum += m.bytes;
    }
    return sum;
}

std::string TelemetrySink::FormatSummary(const std::string& groupFilter) const {
    std::ostringstream oss;
    bool first = true;
    auto sep = [&]() {
        if (!first) oss << " ";
        first = false;
    };
    for (const auto& t : mTags) {
        if (!groupFilter.empty() && t.group != groupFilter) continue;
        sep();
        oss << t.key << "=" << t.value;
    }
    char numBuf[64];
    for (const auto& m : mMetrics) {
        if (!groupFilter.empty() && m.group != groupFilter) continue;
        sep();
        std::snprintf(numBuf, sizeof(numBuf), "%.3f", m.value);
        oss << m.key << "=" << numBuf << m.unit;
    }
    return oss.str();
}

void FramePerfRecorder::Reset(const Config& cfg) {
    mConfig = cfg;
    mLastRenderExtent = {0, 0};
    mLastDisplayExtent = {0, 0};
    mLastBufferBytes = 0;
    mFlushed = false;
    mWriteFailed = false;
    mSamples.clear();
    if (!mConfig.csvPath.empty()) {
        mSamples.reserve(std::min<size_t>(std::max<size_t>(mConfig.maxFrames, 1024u), 200000u));
    }
}

void FramePerfRecorder::SetMetadata(rhi::Extent2D renderExtent,
                                    rhi::Extent2D displayExtent,
                                    uint64_t bufferBytes) {
    mLastRenderExtent = renderExtent;
    mLastDisplayExtent = displayExtent;
    mLastBufferBytes = bufferBytes;
}

void FramePerfRecorder::RecordFrame(uint64_t frameNumber,
                                    float cpuMs,
                                    const rhi::IRhiProfiler& profiler,
                                    rhi::Extent2D renderExtent,
                                    rhi::Extent2D displayExtent,
                                    uint64_t bufferBytes) {
    if (mConfig.csvPath.empty() || mFlushed) return;

    mLastRenderExtent = renderExtent;
    mLastDisplayExtent = displayExtent;
    mLastBufferBytes = bufferBytes;

    Sample s{};
    s.frame = frameNumber;
    s.cpuMs = cpuMs;
    s.gpuValid = profiler.HasResolvedFrame() ? 1u : 0u;
    s.gpuSampleFrame = profiler.GetLastResolvedFrameNumber();
    s.gpuSpanMs = profiler.GetLastFrameGpuSpanMs();
    s.gpuTopSumMs = profiler.GetLastFrameGpuMs();

    static constexpr const char* kStageNames[10] = {
        "LabTransport/Grid", "LabTransport/Rsm", "LabTransport/Flux",
        "LabTransport/Vpl", "LabTransport/Cluster", "LabTransport/Features",
        "LabTransport/Edges", "LabTransport/P1", "LabTransport/P2", "LabTransport/Resolve"
    };
    for (const auto& pt : profiler.GetLastTimings()) {
        if (pt.name == "LabDirectPass (Calibrated D + ID)") {
            s.labDirectMs = pt.gpuMs;
        } else if (pt.name == "LabTransport") {
            s.labTransportMs = pt.gpuMs;
        } else {
            for (int si = 0; si < 10; ++si) {
                if (pt.name == kStageNames[si]) {
                    s.stageMs[si] = pt.gpuMs;
                    break;
                }
            }
        }
    }

    mSamples.push_back(s);
    if (mConfig.maxFrames > 0 && mSamples.size() >= mConfig.maxFrames) {
        Flush();
    }
}

bool FramePerfRecorder::Flush() {
    if (mConfig.csvPath.empty()) return true;
    if (mFlushed) return !mWriteFailed;

    std::string out;
    out.reserve(mSamples.size() * 140 + 512);
    char hdr[512];
    std::snprintf(hdr, sizeof(hdr),
                  "# mode=%s detail=%d res=%ux%u->%ux%u bufferBytes=%llu\n"
                  "frame,cpu_ms,gpu_valid,gpu_sample_frame,gpu_span_ms,gpu_top_sum_ms,lab_direct_ms,lab_transport_ms,"
                  "grid_ms,rsm_ms,flux_ms,vpl_ms,cluster_ms,features_ms,edges_ms,p1_ms,p2_ms,resolve_ms\n",
                  mConfig.modeName.c_str(), mConfig.detail ? 1 : 0,
                  mLastRenderExtent.width, mLastRenderExtent.height,
                  mLastDisplayExtent.width, mLastDisplayExtent.height,
                  static_cast<unsigned long long>(mLastBufferBytes));
    out += hdr;

    char row[512];
    for (const auto& s : mSamples) {
        std::snprintf(row, sizeof(row),
                      "%llu,%.4f,%u,%llu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                      static_cast<unsigned long long>(s.frame), s.cpuMs, static_cast<unsigned>(s.gpuValid),
                      static_cast<unsigned long long>(s.gpuSampleFrame),
                      s.gpuSpanMs, s.gpuTopSumMs, s.labDirectMs, s.labTransportMs,
                      s.stageMs[0], s.stageMs[1], s.stageMs[2], s.stageMs[3], s.stageMs[4],
                      s.stageMs[5], s.stageMs[6], s.stageMs[7], s.stageMs[8], s.stageMs[9]);
        out += row;
    }

    const bool ok = FileSystem::WriteTextAtomic(mConfig.csvPath, out);
    mFlushed = true;
    if (!ok) {
        mWriteFailed = true;
        MNR_LOG_ERROR("MNR_LAB_PERF_CSV failed to write %s", mConfig.csvPath.c_str());
    } else {
        MNR_LOG_INFO("MNR_LAB_PERF_CSV wrote %zu samples (mode=%s, bytes=%llu) -> %s",
                     mSamples.size(), mConfig.modeName.c_str(),
                     static_cast<unsigned long long>(mLastBufferBytes), mConfig.csvPath.c_str());
    }
    return ok;
}

} // namespace mnr
