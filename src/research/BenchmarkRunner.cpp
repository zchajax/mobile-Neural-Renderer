#include "research/BenchmarkRunner.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#include <sstream>

namespace mnr {

void BenchmarkRunner::Begin(uint32_t totalFrames, const std::string& outputDir) {
    mActive = true;
    mFinished = false;
    mTotalFrames = totalFrames > 0 ? totalFrames : 120;
    mCurrentFrame = 0;
    mOutputDir = outputDir;
    mSamples.clear();
    mSamples.reserve(mTotalFrames);
    FileSystem::EnsureDirectory(mOutputDir);
    MNR_LOG_INFO("Benchmark started: %u frames -> %s", mTotalFrames, mOutputDir.c_str());
}

void BenchmarkRunner::RecordFrame(float cpuMs, float gpuTotalMs, const std::vector<PassTiming>& passes) {
    if (!mActive) return;
    mSamples.push_back({mCurrentFrame, cpuMs, gpuTotalMs, passes});
    ++mCurrentFrame;
    if (mCurrentFrame >= mTotalFrames) {
        mActive = false;
        mFinished = true;
    }
}

void BenchmarkRunner::WriteReport(const VulkanContext& ctx, const RenderSettings& settings,
                                  VkExtent2D renderExtent, VkExtent2D displayExtent) {
    // 1. Hardware capabilities JSON
    FileSystem::WriteText(FileSystem::JoinPath(mOutputDir, "hardware_caps.json"), ctx.GetCaps().ToJson());

    // 2. Per-frame CSV
    std::ostringstream csv;
    csv << "frame,cpu_ms,gpu_total_ms";
    if (!mSamples.empty()) {
        // Find first sample with resolved GPU timings
        for (const auto& s : mSamples) {
            if (!s.passes.empty()) {
                for (const auto& p : s.passes) csv << "," << p.name;
                break;
            }
        }
    }
    csv << "\n";

    double sumCpu = 0.0, sumGpu = 0.0;
    int validGpu = 0;
    for (const auto& s : mSamples) {
        csv << s.frameIdx << "," << s.cpuMs << "," << s.gpuTotalMs;
        for (const auto& p : s.passes) csv << "," << p.gpuMs;
        csv << "\n";
        sumCpu += s.cpuMs;
        if (s.gpuTotalMs > 0.0f) {
            sumGpu += s.gpuTotalMs;
            ++validGpu;
        }
    }
    FileSystem::WriteText(FileSystem::JoinPath(mOutputDir, "benchmark_frames.csv"), csv.str());

    double avgCpu = mSamples.empty() ? 0.0 : sumCpu / static_cast<double>(mSamples.size());
    double avgGpu = validGpu > 0 ? sumGpu / static_cast<double>(validGpu) : 0.0;

    std::ostringstream summary;
    summary << "{\n"
            << "  \"device\": \"" << ctx.GetCaps().deviceName << "\",\n"
            << "  \"vendor\": \"" << ctx.GetCaps().vendorName << "\",\n"
            << "  \"frames\": " << mSamples.size() << ",\n"
            << "  \"renderExtent\": [" << renderExtent.width << ", " << renderExtent.height << "],\n"
            << "  \"displayExtent\": [" << displayExtent.width << ", " << displayExtent.height << "],\n"
            << "  \"renderScale\": " << settings.renderScale << ",\n"
            << "  \"neuralMode\": " << static_cast<int>(settings.neuralMode) << ",\n"
            << "  \"avgCpuMs\": " << avgCpu << ",\n"
            << "  \"avgGpuMs\": " << avgGpu << "\n"
            << "}\n";
    FileSystem::WriteText(FileSystem::JoinPath(mOutputDir, "benchmark_summary.json"), summary.str());

    MNR_LOG_INFO("Benchmark complete: avg CPU=%.3f ms, avg GPU=%.3f ms -> %s",
                 avgCpu, avgGpu, mOutputDir.c_str());
}

} // namespace mnr
