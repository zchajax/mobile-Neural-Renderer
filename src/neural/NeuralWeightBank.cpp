#include "neural/NeuralWeightBank.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#include <cmath>
#include <cstring>

namespace mnr {

void NeuralWeightBank::Initialize(rhi::IRhiDevice& device) {
    auto upW = BuildDefaultUpscalerWeights();
    auto mlpW = BuildDefaultInlineMlpWeights();

    rhi::BufferDesc upDesc{};
    upDesc.size = upW.size() * sizeof(float);
    upDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst;
    upDesc.memory = rhi::MemoryUsage::CpuToGpu;
    upDesc.persistentlyMapped = true;
    upDesc.debugName = "NeuralUpscalerWeights";
    mUpscalerBuffer = device.CreateBuffer(upDesc);
    device.UpdateBuffer(mUpscalerBuffer, upW.data(), upW.size() * sizeof(float));

    rhi::BufferDesc mlpDesc{};
    mlpDesc.size = mlpW.size() * sizeof(float);
    mlpDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst;
    mlpDesc.memory = rhi::MemoryUsage::CpuToGpu;
    mlpDesc.persistentlyMapped = true;
    mlpDesc.debugName = "NeuralInlineMlpWeights";
    mInlineMlpBuffer = device.CreateBuffer(mlpDesc);
    device.UpdateBuffer(mInlineMlpBuffer, mlpW.data(), mlpW.size() * sizeof(float));

    // Automatically pick up default trained weights if present in assets/weights/
    if (LoadUpscalerWeights(device, "assets/weights/upscaler.mnrw")) {
        MNR_LOG_INFO("Loaded custom upscaler weights from assets/weights/upscaler.mnrw");
    } else if (LoadUpscalerWeights(device, "assets/weights/default_upscaler.mnrw")) {
        MNR_LOG_INFO("Loaded default upscaler weights from assets/weights/default_upscaler.mnrw");
    }
    if (LoadInlineMlpWeights(device, "assets/weights/inline_mlp.mnrw")) {
        MNR_LOG_INFO("Loaded custom inline MLP weights from assets/weights/inline_mlp.mnrw");
    }
}

void NeuralWeightBank::Destroy(rhi::IRhiDevice& device) {
    device.DestroyBuffer(mUpscalerBuffer);
    device.DestroyBuffer(mInlineMlpBuffer);
}

bool NeuralWeightBank::LoadRawMnrwFloats(const std::string& path, uint32_t expectedFloats, std::vector<float>& outFloats) {
    std::vector<uint8_t> bytes;
    if (!FileSystem::ReadBinary(path, bytes)) return false;
    if (bytes.size() < sizeof(MnrwHeader)) {
        MNR_LOG_WARN("Invalid .mnrw file (too small): %s", path.c_str());
        return false;
    }

    MnrwHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(MnrwHeader));
    if (std::memcmp(hdr.magic, "MNRW", 4) != 0 || hdr.version != 1) {
        MNR_LOG_WARN("Invalid .mnrw header/version in %s", path.c_str());
        return false;
    }

    const uint64_t availAfterHdr = static_cast<uint64_t>(bytes.size() - sizeof(MnrwHeader));
    if (static_cast<uint64_t>(hdr.numTensors) > availAfterHdr / sizeof(MnrwTensorDesc)) {
        MNR_LOG_WARN("Corrupt .mnrw tensor count (%u) in %s", hdr.numTensors, path.c_str());
        return false;
    }
    const uint64_t tableBytes = static_cast<uint64_t>(hdr.numTensors) * sizeof(MnrwTensorDesc);
    const uint64_t payloadOffset = sizeof(MnrwHeader) + tableBytes;
    const uint64_t neededBytes = static_cast<uint64_t>(expectedFloats) * sizeof(float);
    for (uint32_t i = 0; i < hdr.numTensors; ++i) {
        MnrwTensorDesc desc{};
        std::memcpy(&desc, bytes.data() + sizeof(MnrwHeader) + static_cast<size_t>(i) * sizeof(MnrwTensorDesc),
                    sizeof(MnrwTensorDesc));
        if (desc.dtype != 0) {
            MNR_LOG_WARN("Unsupported quantized dtype=%u in raw float .mnrw loader: %s", desc.dtype, path.c_str());
            return false;
        }
    }
    if (static_cast<uint64_t>(bytes.size()) - payloadOffset < neededBytes) {
        MNR_LOG_WARN(".mnrw payload too small in %s (need %u floats)", path.c_str(), expectedFloats);
        return false;
    }

    outFloats.resize(expectedFloats);
    std::memcpy(outFloats.data(), bytes.data() + static_cast<size_t>(payloadOffset), static_cast<size_t>(neededBytes));
    return true;
}

bool NeuralWeightBank::LoadNamedMnrwTensors(const std::string& path,
                                            std::unordered_map<std::string, std::vector<float>>& outTensors) {
    outTensors.clear();
    std::vector<uint8_t> bytes;
    if (!FileSystem::ReadBinary(path, bytes)) return false;
    if (bytes.size() < sizeof(MnrwHeader)) {
        MNR_LOG_WARN("Invalid .mnrw file (too small): %s", path.c_str());
        return false;
    }

    MnrwHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(MnrwHeader));
    if (std::memcmp(hdr.magic, "MNRW", 4) != 0 || hdr.version != 1) {
        MNR_LOG_WARN("Invalid .mnrw header/version in %s", path.c_str());
        return false;
    }

    const uint64_t availAfterHdr = static_cast<uint64_t>(bytes.size() - sizeof(MnrwHeader));
    if (static_cast<uint64_t>(hdr.numTensors) > availAfterHdr / sizeof(MnrwTensorDesc)) {
        MNR_LOG_WARN("Truncated .mnrw tensor table (%u tensors) in %s", hdr.numTensors, path.c_str());
        return false;
    }
    const uint64_t tableBytes = static_cast<uint64_t>(hdr.numTensors) * sizeof(MnrwTensorDesc);
    const uint64_t payloadOffset = sizeof(MnrwHeader) + tableBytes;

    const uint64_t payloadBytesAvail = static_cast<uint64_t>(bytes.size()) - payloadOffset;
    const uint64_t totalPayloadFloats = payloadBytesAvail / sizeof(float);
    for (uint32_t i = 0; i < hdr.numTensors; ++i) {
        MnrwTensorDesc desc{};
        std::memcpy(&desc, bytes.data() + sizeof(MnrwHeader) + static_cast<size_t>(i) * sizeof(MnrwTensorDesc),
                    sizeof(MnrwTensorDesc));
        char nameBuf[33]{};
        std::memcpy(nameBuf, desc.name, 32);

        if (desc.dtype == 0) {
            // Standard FP32 payload (floatOffset in float32 elements)
            const uint64_t off64 = static_cast<uint64_t>(desc.floatOffset);
            const uint64_t cnt64 = static_cast<uint64_t>(desc.count);
            if (off64 > totalPayloadFloats || cnt64 > totalPayloadFloats - off64) {
                MNR_LOG_WARN("Out-of-bounds FP32 tensor '%s' in %s", nameBuf, path.c_str());
                return false;
            }
            std::vector<float> vals(static_cast<size_t>(cnt64));
            std::memcpy(vals.data(),
                        bytes.data() + static_cast<size_t>(payloadOffset + off64 * sizeof(float)),
                        static_cast<size_t>(cnt64 * sizeof(float)));
            outTensors.emplace(std::string(nameBuf), std::move(vals));
        } else if (desc.dtype == 2) {
            // Compact per-4-channel quantized UINT8 payload (4x smaller on disk!):
            // Layout at byte offset (floatOffset * 4): float min[4], float range[4], uint8_t q[count]
            const uint64_t byteOff = static_cast<uint64_t>(desc.floatOffset) * sizeof(float);
            const uint64_t cnt64 = static_cast<uint64_t>(desc.count);
            const uint64_t needBytes = 8u * sizeof(float) + cnt64;
            if (byteOff > payloadBytesAvail || needBytes > payloadBytesAvail - byteOff) {
                MNR_LOG_WARN("Out-of-bounds UINT8 tensor '%s' in %s", nameBuf, path.c_str());
                return false;
            }
            const uint8_t* ptr = bytes.data() + static_cast<size_t>(payloadOffset + byteOff);
            float cMin[4]{}, cRange[4]{};
            std::memcpy(cMin, ptr, 4 * sizeof(float));
            std::memcpy(cRange, ptr + 4 * sizeof(float), 4 * sizeof(float));
            for (int c = 0; c < 4; ++c) {
                if (!std::isfinite(cMin[c]) || !std::isfinite(cRange[c]) || cRange[c] < 0.0f) {
                    MNR_LOG_WARN("Corrupt quantization header in UINT8 tensor '%s' of %s", nameBuf, path.c_str());
                    return false;
                }
            }
            const uint8_t* qPtr = ptr + 8 * sizeof(float);
            std::vector<float> vals(static_cast<size_t>(cnt64));
            for (uint64_t k = 0; k < cnt64; ++k) {
                const uint32_t ch = static_cast<uint32_t>(k & 3u);
                vals[static_cast<size_t>(k)] = cMin[ch] + (static_cast<float>(qPtr[k]) * (1.0f / 255.0f)) * cRange[ch];
            }
            outTensors.emplace(std::string(nameBuf), std::move(vals));
        } else {
            MNR_LOG_WARN("Unknown .mnrw tensor dtype=%u for '%s' in %s", desc.dtype, nameBuf, path.c_str());
            return false;
        }
    }
    return !outTensors.empty();
}

bool NeuralWeightBank::LoadMnrwFloats(const std::string& path, uint32_t expectedFloats, std::vector<float>& outFloats) {
    return LoadRawMnrwFloats(path, expectedFloats, outFloats);
}

bool NeuralWeightBank::LoadUpscalerWeights(rhi::IRhiDevice& device, const std::string& path) {
    std::vector<float> floats;
    if (!LoadMnrwFloats(path, kUpscalerWeightFloats, floats)) return false;

    mUpscalerPath = path;
    mUpscalerSource = path;
    device.UpdateBuffer(mUpscalerBuffer, floats.data(), floats.size() * sizeof(float));
    MNR_LOG_INFO("Uploaded %u floats to NeuralUpscalerWeights from %s", kUpscalerWeightFloats, path.c_str());
    return true;
}

bool NeuralWeightBank::LoadInlineMlpWeights(rhi::IRhiDevice& device, const std::string& path) {
    std::vector<float> floats;
    if (!LoadMnrwFloats(path, kInlineMlpWeightFloats, floats)) return false;

    mInlineMlpPath = path;
    mInlineMlpSource = path;
    device.UpdateBuffer(mInlineMlpBuffer, floats.data(), floats.size() * sizeof(float));
    MNR_LOG_INFO("Uploaded %u floats to NeuralInlineMlpWeights from %s", kInlineMlpWeightFloats, path.c_str());
    return true;
}

void NeuralWeightBank::Reload(rhi::IRhiDevice& device) {
    if (!mUpscalerPath.empty()) {
        LoadUpscalerWeights(device, mUpscalerPath);
    } else if (!LoadUpscalerWeights(device, "assets/weights/upscaler.mnrw") &&
               !LoadUpscalerWeights(device, "assets/weights/default_upscaler.mnrw")) {
        auto w = BuildDefaultUpscalerWeights();
        device.UpdateBuffer(mUpscalerBuffer, w.data(), w.size() * sizeof(float));
        mUpscalerSource = "Built-in Analytic Bootstrap";
    }

    if (!mInlineMlpPath.empty()) {
        LoadInlineMlpWeights(device, mInlineMlpPath);
    } else if (!LoadInlineMlpWeights(device, "assets/weights/inline_mlp.mnrw")) {
        auto w = BuildDefaultInlineMlpWeights();
        device.UpdateBuffer(mInlineMlpBuffer, w.data(), w.size() * sizeof(float));
        mInlineMlpSource = "Built-in Analytic Bootstrap";
    }
}

std::vector<float> NeuralWeightBank::BuildDefaultUpscalerWeights() const {
    // Layout: W1[16 * 12] (row-major: out h, in i), b1[16], W2[4 * 16], b2[4]
    // Analytic bootstrap: encodes positive/negative high-frequency detail sharpening (paired ReLUs)
    // + motion/variance-aware adaptive temporal alpha!
    std::vector<float> w(kUpscalerWeightFloats, 0.0f);
    const uint32_t offW1 = 0;
    const uint32_t offB1 = 16 * 12;          // 192
    const uint32_t offW2 = offB1 + 16;       // 208
    const uint32_t offB2 = offW2 + 4 * 16;   // 272

    auto setW1 = [&](int h, int i, float v) { w[offW1 + h * 12 + i] = v; };
    auto setW2 = [&](int o, int h, float v) { w[offW2 + o * 16 + h] = v; };
    auto setB2 = [&](int o, float v) { w[offB2 + o] = v; };
    (void)offB1;

    // Hidden units 0..2: positive temporally-stabilized detail (inputs 6,7,8)
    // Hidden units 3..5: negative temporally-stabilized detail (symmetric edge sharpening)
    for (int c = 0; c < 3; ++c) {
        setW1(c, 6 + c, 1.0f);
        setW2(c, c, 0.24f);

        setW1(3 + c, 6 + c, -1.0f);
        setW2(c, 3 + c, -0.20f);
    }

    // Hidden unit 9: motion magnitude (input 10) -> boosts responsiveness (reduces history weight)
    setW1(9, 10, 1.0f);
    setW2(3, 9, -2.6f);

    // Hidden unit 10: moving edge disocclusion cue (input 11) -> prevents ghosting on moving boundaries
    setW1(10, 11, 1.0f);
    setW2(3, 10, -2.2f);

    // Output 3 bias: high static convergence (~2.5 -> sigmoid(2.5) ~= 0.924)
    setB2(3, 2.50f);
    return w;
}

std::vector<float> NeuralWeightBank::BuildDefaultInlineMlpWeights() const {
    // 3-Layer Inline MLP: 12 -> 16 (ReLU) -> 16 (ReLU) -> 3 (Residual HDR bounce/material enhancement)
    // Input features: [logColor(0..2), albedo(3..5), normal(6..8), roughness(9), metallic(10), depth(11)]
    std::vector<float> w(kInlineMlpWeightFloats, 0.0f);
    const uint32_t offW1 = 0;                 // 16 * 12 = 192
    const uint32_t offB1 = 192;               // 16
    const uint32_t offW2 = 208;               // 16 * 16 = 256
    const uint32_t offB2 = 464;               // 16
    const uint32_t offW3 = 480;               // 3 * 16 = 48
    const uint32_t offB3 = 528;               // 3

    auto setW1 = [&](int h, int i, float v) { w[offW1 + h * 12 + i] = v; };
    auto setB1 = [&](int h, float v) { w[offB1 + h] = v; };
    auto setW2 = [&](int h2, int h1, float v) { w[offW2 + h2 * 16 + h1] = v; };
    auto setW3 = [&](int o, int h2, float v) { w[offW3 + o * 16 + h2] = v; };

    // Layer 1: extract neural indirect GI proxy (Cornell red/green bounce from normal.x + sky bounce from normal.y)
    // h0: facing left (-X red wall) -> warm red bounce
    setW1(0, 6, -0.9f); setW1(0, 11, 0.4f); setB1(0, 0.05f);
    // h1: facing right (+X green wall) -> cool green bounce
    setW1(1, 6, 0.9f);  setW1(1, 11, 0.4f); setB1(1, 0.05f);
    // h2: facing up (+Y sky) -> soft cool skylight lift
    setW1(2, 7, 0.8f);  setW1(2, 9, 0.35f);
    // h3: smooth metallic specular sheen cue
    setW1(3, 10, 0.85f); setW1(3, 9, -0.6f); setB1(3, 0.1f);
    // h4..h6: albedo-modulated diffuse indirect response
    for (int c = 0; c < 3; ++c) {
        setW1(4 + c, 3 + c, 0.7f);
        setW1(4 + c, 9, 0.25f);
    }

    // Layer 2: pass-through + cross-channel mixing
    for (int i = 0; i < 7; ++i) setW2(i, i, 1.0f);
    setW2(7, 0, 0.5f); setW2(7, 4, 0.5f);
    setW2(8, 1, 0.5f); setW2(8, 5, 0.5f);

    // Layer 3: synthesize subtle RGB neural GI & sheen residual
    // Red bounce from h0/h7
    setW3(0, 0, 0.18f); setW3(1, 0, 0.04f); setW3(2, 0, 0.03f);
    // Green bounce from h1/h8
    setW3(0, 1, 0.03f); setW3(1, 1, 0.15f); setW3(2, 1, 0.07f);
    // Sky fill from h2
    setW3(0, 2, 0.05f); setW3(1, 2, 0.08f); setW3(2, 2, 0.14f);
    // Metallic micro-contrast from h3
    setW3(0, 3, 0.10f); setW3(1, 3, 0.11f); setW3(2, 3, 0.13f);
    // Subtle diffuse albedo lift from h4..h6
    setW3(0, 4, 0.06f); setW3(1, 5, 0.06f); setW3(2, 6, 0.06f);

    (void)offB2;
    (void)offB3;
    return w;
}

} // namespace mnr
