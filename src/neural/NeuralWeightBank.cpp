#include "neural/NeuralWeightBank.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#include <cstring>

namespace mnr {

void NeuralWeightBank::Initialize(VulkanContext& ctx) {
    auto upW = BuildDefaultUpscalerWeights();
    auto mlpW = BuildDefaultInlineMlpWeights();

    mUpscalerBuffer = rhi::CreateBuffer(
        ctx, upW.size() * sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU, true, "NeuralUpscalerWeights");
    rhi::UpdateBuffer(ctx, mUpscalerBuffer, upW.data(), upW.size() * sizeof(float));

    mInlineMlpBuffer = rhi::CreateBuffer(
        ctx, mlpW.size() * sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU, true, "NeuralInlineMlpWeights");
    rhi::UpdateBuffer(ctx, mInlineMlpBuffer, mlpW.data(), mlpW.size() * sizeof(float));

    // Automatically pick up default trained weights if present in assets/weights/
    if (LoadUpscalerWeights(ctx, "assets/weights/upscaler.mnrw")) {
        MNR_LOG_INFO("Loaded custom upscaler weights from assets/weights/upscaler.mnrw");
    }
    if (LoadInlineMlpWeights(ctx, "assets/weights/inline_mlp.mnrw")) {
        MNR_LOG_INFO("Loaded custom inline MLP weights from assets/weights/inline_mlp.mnrw");
    }
}

void NeuralWeightBank::Destroy(VulkanContext& ctx) {
    rhi::DestroyBuffer(ctx, mUpscalerBuffer);
    rhi::DestroyBuffer(ctx, mInlineMlpBuffer);
}

bool NeuralWeightBank::LoadMnrwFloats(const std::string& path, uint32_t expectedFloats, std::vector<float>& outFloats) {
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

    size_t tableBytes = static_cast<size_t>(hdr.numTensors) * sizeof(MnrwTensorDesc);
    size_t payloadOffset = sizeof(MnrwHeader) + tableBytes;
    if (bytes.size() < payloadOffset + expectedFloats * sizeof(float)) {
        MNR_LOG_WARN(".mnrw payload too small in %s (need %u floats)", path.c_str(), expectedFloats);
        return false;
    }

    outFloats.resize(expectedFloats);
    std::memcpy(outFloats.data(), bytes.data() + payloadOffset, expectedFloats * sizeof(float));
    return true;
}

bool NeuralWeightBank::LoadUpscalerWeights(VulkanContext& ctx, const std::string& path) {
    std::vector<float> floats;
    if (!LoadMnrwFloats(path, kUpscalerWeightFloats, floats)) return false;

    mUpscalerPath = path;
    mUpscalerSource = path;
    rhi::UpdateBuffer(ctx, mUpscalerBuffer, floats.data(), floats.size() * sizeof(float));
    MNR_LOG_INFO("Uploaded %u floats to NeuralUpscalerWeights from %s", kUpscalerWeightFloats, path.c_str());
    return true;
}

bool NeuralWeightBank::LoadInlineMlpWeights(VulkanContext& ctx, const std::string& path) {
    std::vector<float> floats;
    if (!LoadMnrwFloats(path, kInlineMlpWeightFloats, floats)) return false;

    mInlineMlpPath = path;
    mInlineMlpSource = path;
    rhi::UpdateBuffer(ctx, mInlineMlpBuffer, floats.data(), floats.size() * sizeof(float));
    MNR_LOG_INFO("Uploaded %u floats to NeuralInlineMlpWeights from %s", kInlineMlpWeightFloats, path.c_str());
    return true;
}

void NeuralWeightBank::Reload(VulkanContext& ctx) {
    if (!mUpscalerPath.empty()) {
        LoadUpscalerWeights(ctx, mUpscalerPath);
    } else if (!LoadUpscalerWeights(ctx, "assets/weights/upscaler.mnrw")) {
        auto w = BuildDefaultUpscalerWeights();
        rhi::UpdateBuffer(ctx, mUpscalerBuffer, w.data(), w.size() * sizeof(float));
        mUpscalerSource = "Built-in Analytic Bootstrap";
    }

    if (!mInlineMlpPath.empty()) {
        LoadInlineMlpWeights(ctx, mInlineMlpPath);
    } else if (!LoadInlineMlpWeights(ctx, "assets/weights/inline_mlp.mnrw")) {
        auto w = BuildDefaultInlineMlpWeights();
        rhi::UpdateBuffer(ctx, mInlineMlpBuffer, w.data(), w.size() * sizeof(float));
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
    auto setB1 = [&](int h, float v) { w[offB1 + h] = v; };
    auto setW2 = [&](int o, int h, float v) { w[offW2 + o * 16 + h] = v; };
    auto setB2 = [&](int o, float v) { w[offB2 + o] = v; };

    // Hidden units 0..2: positive local detail (inputs 6,7,8 = currLog - localMeanLog)
    // Hidden units 3..5: negative local detail (for symmetric edge sharpening via ReLU)
    for (int c = 0; c < 3; ++c) {
        setW1(c, 6 + c, 1.0f);
        setW2(c, c, 0.38f);

        setW1(3 + c, 6 + c, -1.0f);
        setW2(c, 3 + c, -0.32f);

        // Hidden units 6..8: history-vs-current innovation correction
        setW1(6 + c, c, 0.6f);
        setW1(6 + c, 3 + c, -0.6f);
        setW2(c, 6 + c, 0.12f);
    }

    // Hidden unit 9: motion magnitude (input 10) -> boosts responsiveness (reduces history weight)
    setW1(9, 10, 1.0f);
    setW2(3, 9, -2.4f);

    // Hidden unit 10: depth/normal edge discontinuity (input 11) -> reduces history ghosting on disocclusions
    setW1(10, 11, 1.0f);
    setW2(3, 10, -2.0f);

    // Hidden unit 11: high local variance (input 9) -> keeps fine edges crisp
    setW1(11, 9, 1.0f);
    setB1(11, -0.05f);
    setW2(3, 11, -0.6f);

    // Output 3 bias: default temporal alpha logit (~1.8 -> sigmoid(1.8) ~= 0.86 history blend on static pixels)
    setB2(3, 1.85f);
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
