#pragma once

#include "core/Types.h"
#include "rhi/Rhi.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace mnr {

// Binary format ".mnrw" shared with python/mnr_format.py:
// Header (16 bytes): magic "MNRW", version=1, numTensors, flags
// Table (44 bytes * numTensors): char name[32], uint32 dtype (0=FP32), uint32 count, uint32 floatOffset
// Payload: float32[totalFloats]

struct MnrwHeader {
    char magic[4];
    uint32_t version;
    uint32_t numTensors;
    uint32_t flags;
};

struct MnrwTensorDesc {
    char name[32];
    uint32_t dtype;
    uint32_t count;
    uint32_t floatOffset;
};

// Fixed compact network sizes (fit in mobile GPU L1/constant cache)
// Upscaler MLP: 12 -> 16 -> 4 => 12*16 + 16 + 16*4 + 4 = 276 floats
// Inline Material/Post MLP: 12 -> 16 -> 16 -> 3 => 12*16 + 16 + 16*16 + 16 + 16*3 + 3 = 531 floats
constexpr uint32_t kUpscalerWeightFloats = 276;
constexpr uint32_t kInlineMlpWeightFloats = 531;

class NeuralWeightBank {
public:
    void Initialize(rhi::IRhiDevice& device);
    void Destroy(rhi::IRhiDevice& device);

    // Load trained weights exported from Python/PyTorch (.mnrw)
    bool LoadUpscalerWeights(rhi::IRhiDevice& device, const std::string& path);
    bool LoadInlineMlpWeights(rhi::IRhiDevice& device, const std::string& path);

    // Hot-reload last loaded paths (or re-apply bootstrap weights if no file set)
    void Reload(rhi::IRhiDevice& device);

    rhi::BufferHandle GetUpscalerBuffer() const { return mUpscalerBuffer; }
    rhi::BufferHandle GetInlineMlpBuffer() const { return mInlineMlpBuffer; }

    const std::string& GetUpscalerSource() const { return mUpscalerSource; }
    const std::string& GetInlineMlpSource() const { return mInlineMlpSource; }

    // Reusable static .mnrw binary float loaders for any NeuralFeaturePass
    static bool LoadRawMnrwFloats(const std::string& path, uint32_t expectedFloats, std::vector<float>& outFloats);
    static bool LoadNamedMnrwTensors(const std::string& path,
                                     std::unordered_map<std::string, std::vector<float>>& outTensors);

private:
    bool LoadMnrwFloats(const std::string& path, uint32_t expectedFloats, std::vector<float>& outFloats);
    std::vector<float> BuildDefaultUpscalerWeights() const;
    std::vector<float> BuildDefaultInlineMlpWeights() const;

    rhi::BufferHandle mUpscalerBuffer;
    rhi::BufferHandle mInlineMlpBuffer;
    std::string mUpscalerPath;
    std::string mInlineMlpPath;
    std::string mUpscalerSource = "Built-in Analytic Bootstrap";
    std::string mInlineMlpSource = "Built-in Analytic Bootstrap";
};

} // namespace mnr
