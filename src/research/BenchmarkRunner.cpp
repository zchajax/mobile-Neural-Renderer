#include "research/BenchmarkRunner.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#include <algorithm>
#include <sstream>

namespace mnr {

void BenchmarkRunner::Begin(uint32_t totalFrames, const std::string& outputDir, uint32_t warmupFrames) {
    mActive = true;
    mFinished = false;
    mTotalFrames = totalFrames > 0 ? totalFrames : 120;
    // Keep at least half the run as measured frames for short CLI benchmarks
    mWarmupFrames = std::min(warmupFrames, mTotalFrames / 4);
    mCurrentFrame = 0;
    mOutputDir = outputDir;
    mSamples.clear();
    mSamples.reserve(mTotalFrames);
    FileSystem::EnsureDirectory(mOutputDir);
    MNR_LOG_INFO("Benchmark started: %u frames (%u warmup) -> %s",
                 mTotalFrames, mWarmupFrames, mOutputDir.c_str());
}

void BenchmarkRunner::RecordFrame(float cpuMs, float gpuTotalMs, float npuInferMs,
                                  const std::vector<PassTiming>& passes) {
    if (!mActive) return;
    const bool isWarmup = mCurrentFrame < mWarmupFrames;
    mSamples.push_back({mCurrentFrame, isWarmup, cpuMs, gpuTotalMs, npuInferMs, passes});
    ++mCurrentFrame;
    if (mCurrentFrame >= mTotalFrames) {
        mActive = false;
        mFinished = true;
    }
}

namespace {
std::string EscapeJson(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (static_cast<unsigned char>(c) < 0x20) out.push_back(' ');
        else out.push_back(c);
    }
    return out;
}
} // namespace

void BenchmarkRunner::WriteReport(const rhi::IRhiDevice& device, const RenderSettings& settings,
                                  rhi::Extent2D renderExtent, rhi::Extent2D displayExtent,
                                  const BenchmarkExecutionEvidence& evidence) {
    // 1. Hardware capabilities JSON
    FileSystem::WriteText(FileSystem::JoinPath(mOutputDir, "hardware_caps.json"), device.GetCaps().ToJson());

    // 2. Per-frame CSV (includes warmup flag, real CPU ms, exact per-frame GPU total ms, and NPU infer ms)
    std::ostringstream csv;
    csv << "frame,warmup,cpu_ms,gpu_total_ms,npu_infer_ms";
    if (!mSamples.empty()) {
        for (const auto& s : mSamples) {
            if (!s.passes.empty()) {
                for (const auto& p : s.passes) csv << "," << p.name;
                break;
            }
        }
    }
    csv << "\n";

    double sumCpu = 0.0, sumGpu = 0.0, sumNpu = 0.0;
    int measuredCount = 0;
    int validGpu = 0;
    int validNpu = 0;
    std::vector<float> gpuSamples;
    gpuSamples.reserve(mSamples.size());

    for (const auto& s : mSamples) {
        csv << s.frameIdx << "," << (s.isWarmup ? 1 : 0) << ","
            << s.cpuMs << "," << s.gpuTotalMs << "," << s.npuInferMs;
        for (const auto& p : s.passes) csv << "," << p.gpuMs;
        csv << "\n";

        if (!s.isWarmup) {
            sumCpu += s.cpuMs;
            ++measuredCount;
            if (s.gpuTotalMs > 0.0f) {
                sumGpu += s.gpuTotalMs;
                gpuSamples.push_back(s.gpuTotalMs);
                ++validGpu;
            }
            if (s.npuInferMs > 0.0f) {
                sumNpu += s.npuInferMs;
                ++validNpu;
            }
        }
    }
    FileSystem::WriteText(FileSystem::JoinPath(mOutputDir, "benchmark_frames.csv"), csv.str());

    const double avgCpu = measuredCount > 0 ? sumCpu / static_cast<double>(measuredCount) : 0.0;
    const double avgGpu = validGpu > 0 ? sumGpu / static_cast<double>(validGpu) : 0.0;
    const double avgNpu = validNpu > 0 ? sumNpu / static_cast<double>(validNpu) : 0.0;

    float p95Gpu = 0.0f;
    if (!gpuSamples.empty()) {
        std::sort(gpuSamples.begin(), gpuSamples.end());
        size_t idx = std::min(gpuSamples.size() - 1, static_cast<size_t>(gpuSamples.size() * 0.95));
        p95Gpu = gpuSamples[idx];
    }

    const double toMiB = 1.0 / (1024.0 * 1024.0);
    std::ostringstream summary;
    summary << "{\n"
            << "  \"graphicsBackend\": \"" << rhi::BackendTypeName(device.GetBackend()) << "\",\n"
            << "  \"device\": \"" << EscapeJson(device.GetCaps().deviceName) << "\",\n"
            << "  \"vendor\": \"" << EscapeJson(device.GetCaps().vendorName) << "\",\n"
            << "  \"scene\": \"" << EscapeJson(evidence.sceneName) << "\",\n"
            << "  \"frames\": " << mSamples.size() << ",\n"
            << "  \"warmupFrames\": " << mWarmupFrames << ",\n"
            << "  \"measuredFrames\": " << measuredCount << ",\n"
            << "  \"renderExtent\": [" << renderExtent.width << ", " << renderExtent.height << "],\n"
            << "  \"displayExtent\": [" << displayExtent.width << ", " << displayExtent.height << "],\n"
            << "  \"renderScale\": " << settings.renderScale << ",\n"
            << "  \"neuralMode\": " << static_cast<int>(settings.neuralMode) << ",\n"
            << "  \"giMode\": " << static_cast<int>(settings.giMode) << ",\n"
            << "  \"avgCpuMs\": " << avgCpu << ",\n"
            << "  \"avgGpuMs\": " << avgGpu << ",\n"
            << "  \"p95GpuMs\": " << p95Gpu << ",\n"
            << "  \"avgNpuInferMs\": " << avgNpu << ",\n"
            << "  \"executionEvidence\": {\n"
            << "    \"gi\": {\n"
            << "      \"active\": " << (evidence.giActive ? "true" : "false") << ",\n"
            << "      \"graphicsBackend\": \"" << rhi::BackendTypeName(device.GetBackend()) << "\",\n"
            << "      \"executor\": \"" << NeuralExecutorName(evidence.giStats.executor) << "\",\n"
            << "      \"actualHardware\": \"" << NeuralActualHardwareName(evidence.giStats.actualHardware) << "\",\n"
            << "      \"requestedBackend\": \"" << NeuralBackendId(evidence.giStats.requestedBackend) << "\",\n"
            << "      \"actualBackend\": \"" << NeuralBackendIdForGraphics(evidence.giStats.activeBackend, device.GetBackend()) << "\",\n"
            << "      \"isHardwareNpu\": " << (evidence.giStats.usingHardwareNpu ? "true" : "false") << ",\n"
            << "      \"isExternalRuntime\": " << (evidence.giStats.usingExternalRuntime ? "true" : "false") << ",\n"
            << "      \"fp16Compute\": " << (evidence.giStats.usingFp16Compute ? "true" : "false") << ",\n"
            << "      \"zeroCopy\": " << (evidence.giStats.usingZeroCopy ? "true" : "false") << ",\n"
            << "      \"fellBack\": " << (evidence.giStats.fellBackFromRequest ? "true" : "false") << ",\n"
            << "      \"fallbackCount\": " << evidence.giStats.fallbackCount << ",\n"
            << "      \"lightingVersion\": " << evidence.giStats.lightingVersion << ",\n"
            << "      \"staleVersionRejects\": " << evidence.giStats.staleVersionRejects << ",\n"
            << "      \"deviceDetail\": \"" << EscapeJson(evidence.giStats.activeDeviceDetail) << "\",\n"
            << "      \"fallbackReason\": \"" << EscapeJson(evidence.giStats.fallbackReason) << "\"\n"
            << "    },\n"
            << "    \"texLab\": {\n"
            << "      \"active\": " << (evidence.texLabActive ? "true" : "false") << ",\n"
            << "      \"mode\": " << static_cast<int>(evidence.texMode) << ",\n"
            << "      \"budgetMode\": " << (evidence.texMem.budgetModeActive ? "true" : "false") << ",\n"
            << "      \"rawReferenceResident\": " << (evidence.texMem.rawReferenceResident ? "true" : "false") << ",\n"
            << "      \"loadedMaterials\": " << evidence.texMem.loadedMaterialCount << ",\n"
            << "      \"expectedMaterials\": " << evidence.texMem.expectedMaterialCount << ",\n"
            << "      \"distributionDiskMiB\": " << (evidence.texMem.distributionDiskBytes * toMiB) << ",\n"
            << "      \"activeLatentsMiB\": " << (evidence.texMem.activeLatentWeightsBytes * toMiB) << ",\n"
            << "      \"decodedCacheMiB\": " << (evidence.texMem.decodedCacheVramBytes * toMiB) << ",\n"
            << "      \"residentNpuSlotsMiB\": " << (evidence.texMem.residentNpuSlotsBytes * toMiB) << ",\n"
            << "      \"referenceRawMiB\": " << (evidence.texMem.referenceRawVramBytes * toMiB) << ",\n"
            << "      \"totalResidentTexLabMiB\": " << (evidence.texMem.totalResidentTexLabVramBytes * toMiB) << ",\n"
            << "      \"transientPeakMiB\": " << (evidence.texMem.transientPeakVramBytes * toMiB) << ",\n"
            << "      \"ntcBackend\": \"" << EscapeJson(evidence.ntcStats.activeBackendName) << "\",\n"
            << "      \"ntcExecutor\": \"" << NeuralExecutorName(evidence.ntcStats.executor) << "\",\n"
            << "      \"ntcActualHardware\": \"" << NeuralActualHardwareName(evidence.ntcStats.actualHardware) << "\",\n"
            << "      \"ntcBitrateTier\": \"" << NtcBitrateTierId(evidence.ntcStats.bitrateTier) << "\",\n"
            << "      \"ntcHardwareNpu\": " << (evidence.ntcStats.usingHardwareNpu ? "true" : "false") << ",\n"
            << "      \"ntcFast32\": " << (evidence.ntcStats.usingFast32 ? "true" : "false") << ",\n"
            << "      \"ntcFellBack\": " << (evidence.ntcStats.fellBackFromRequest ? "true" : "false") << ",\n"
            << "      \"npuGpuOverlapped\": " << (evidence.ntcStats.npuGpuOverlapped ? "true" : "false") << ",\n"
            << "      \"postBakeLatentsReleased\": " << (evidence.ntcStats.postBakeLatentsReleased ? "true" : "false") << ",\n"
            << "      \"assetInitMs\": " << evidence.ntcStats.assetInitMs << ",\n"
            << "      \"preDecodeWallMs\": " << evidence.ntcStats.totalDecodeMs << ",\n"
            << "      \"hasStageBreakdown\": " << (evidence.ntcStats.hasStageBreakdown ? "true" : "false") << ",\n"
            << "      \"stageTimingFromGpuTimestamps\": " << (evidence.ntcStats.stageTimingFromGpuTimestamps ? "true" : "false") << ",\n"
            << "      \"stageDecodeMs\": " << evidence.ntcStats.decodeOnlyMs << ",\n"
            << "      \"stageMipGenMs\": " << evidence.ntcStats.mipGenOnlyMs << ",\n"
            << "      \"stageTranscodeMs\": " << evidence.ntcStats.transcodeOnlyMs << ",\n"
            << "      \"overlappedGpuWorkMs\": " << evidence.ntcStats.overlappedGpuWorkMs << "\n"
            << "    }\n"
            << "  }\n"
            << "}\n";
    FileSystem::WriteText(FileSystem::JoinPath(mOutputDir, "benchmark_summary.json"), summary.str());

    MNR_LOG_INFO("Benchmark complete (%d measured / %u warmup): avg CPU=%.3f ms, avg GPU=%.3f ms (P95=%.3f ms), avg NPU=%.3f ms -> %s",
                 measuredCount, mWarmupFrames, avgCpu, avgGpu, p95Gpu, avgNpu, mOutputDir.c_str());
}

} // namespace mnr
