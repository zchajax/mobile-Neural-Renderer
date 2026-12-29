#pragma once

#include "core/Types.h"
#include "neural/NeuralBackend.h"
#include "neural/NtcDecoder.h"
#include "rhi/Rhi.h"
#include "scene/Scene.h"
#include <string>
#include <vector>

namespace mnr {

struct BenchmarkExecutionEvidence {
    std::string sceneName;
    bool giActive = false;
    NeuralFeatureStats giStats;
    bool texLabActive = false;
    TextureCompressionMode texMode = TextureCompressionMode::Uncompressed;
    NtcDecodeStats ntcStats;
    Scene::TexLabMemoryBreakdown texMem;
};

struct BenchmarkSample {
    uint32_t frameIdx = 0;
    bool isWarmup = false;
    float cpuMs = 0.0f;
    float gpuTotalMs = 0.0f;
    float npuInferMs = 0.0f;
    std::vector<PassTiming> passes;
};

class BenchmarkRunner {
public:
    void Begin(uint32_t totalFrames, const std::string& outputDir, uint32_t warmupFrames = 6);
    bool IsActive() const { return mActive; }
    bool IsFinished() const { return mFinished; }

    uint32_t GetCurrentFrame() const { return mCurrentFrame; }
    uint32_t GetTotalFrames() const { return mTotalFrames; }

    void RecordFrame(float cpuMs, float gpuTotalMs, float npuInferMs, const std::vector<PassTiming>& passes);
    void WriteReport(const rhi::IRhiDevice& device, const RenderSettings& settings,
                     rhi::Extent2D renderExtent, rhi::Extent2D displayExtent,
                     const BenchmarkExecutionEvidence& evidence = {});

private:
    bool mActive = false;
    bool mFinished = false;
    uint32_t mTotalFrames = 0;
    uint32_t mWarmupFrames = 0;
    uint32_t mCurrentFrame = 0;
    std::string mOutputDir;
    std::vector<BenchmarkSample> mSamples;
};

} // namespace mnr
