#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "research/DatasetDumper.h"
#include "core/FileSystem.h"
#include "core/Log.h"
#include "rhi/VulkanResources.h"
#include "scene/Camera.h"

#include <stb_image_write.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <vector>

namespace mnr {

namespace {

float HalfToFloat(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t fBits = 0;

    if (exp == 0) {
        if (mant == 0) {
            fBits = sign;
        } else {
            // Subnormal
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            fBits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        fBits = sign | 0x7F800000u | (mant << 13);
    } else {
        fBits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &fBits, sizeof(float));
    return out;
}

glm::vec3 AcesTonemapCpu(glm::vec3 x) {
    x = glm::max(x, glm::vec3(0.0f));
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    return glm::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

uint8_t LinearToSrgbByte(float v) {
    v = std::clamp(v, 0.0f, 1.0f);
    float s = (v <= 0.0031308f) ? (v * 12.92f) : (1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::clamp(s * 255.0f + 0.5f, 0.0f, 255.0f));
}

bool WritePfm(const std::string& path, uint32_t w, uint32_t h, int channels, const float* data) {
    std::ostringstream hdr;
    hdr << (channels == 3 ? "PF\n" : "Pf\n") << w << " " << h << "\n-1.0\n";
    std::string hdrStr = hdr.str();

    std::vector<uint8_t> out(hdrStr.size() + static_cast<size_t>(w) * h * channels * sizeof(float));
    std::memcpy(out.data(), hdrStr.data(), hdrStr.size());

    // PFM stores rows bottom-to-top
    float* dst = reinterpret_cast<float*>(out.data() + hdrStr.size());
    size_t rowFloats = static_cast<size_t>(w) * channels;
    for (uint32_t y = 0; y < h; ++y) {
        const float* srcRow = data + static_cast<size_t>(h - 1 - y) * rowFloats;
        std::memcpy(dst + static_cast<size_t>(y) * rowFloats, srcRow, rowFloats * sizeof(float));
    }
    return FileSystem::WriteBinary(path, out.data(), out.size());
}

void DecodeRGBA16FToFloatRGB(const std::vector<uint8_t>& raw, uint32_t w, uint32_t h,
                             std::vector<float>& outRgb, std::vector<uint8_t>& outSrgbPng, float exposure) {
    const uint16_t* halfs = reinterpret_cast<const uint16_t*>(raw.data());
    size_t n = static_cast<size_t>(w) * h;
    outRgb.resize(n * 3);
    outSrgbPng.resize(n * 3);
    for (size_t i = 0; i < n; ++i) {
        float r = HalfToFloat(halfs[i * 4 + 0]);
        float g = HalfToFloat(halfs[i * 4 + 1]);
        float b = HalfToFloat(halfs[i * 4 + 2]);
        outRgb[i * 3 + 0] = r;
        outRgb[i * 3 + 1] = g;
        outRgb[i * 3 + 2] = b;

        glm::vec3 tm = AcesTonemapCpu(glm::vec3(r, g, b) * exposure);
        outSrgbPng[i * 3 + 0] = LinearToSrgbByte(tm.r);
        outSrgbPng[i * 3 + 1] = LinearToSrgbByte(tm.g);
        outSrgbPng[i * 3 + 2] = LinearToSrgbByte(tm.b);
    }
}

} // namespace

bool DatasetDumper::DumpFrameBundle(VulkanContext& ctx, RenderTargets& targets,
                                    const Camera& camera, const RenderSettings& settings,
                                    uint64_t frameNumber, const std::string& outputDir) {
    ctx.WaitIdle();
    char frameFolder[64];
    std::snprintf(frameFolder, sizeof(frameFolder), "frame_%06llu", static_cast<unsigned long long>(frameNumber));
    std::string dir = FileSystem::JoinPath(outputDir, frameFolder);
    FileSystem::EnsureDirectory(dir);

    const uint32_t rw = targets.renderExtent.width;
    const uint32_t rh = targets.renderExtent.height;

    // 1. Low-res linear HDR SceneColor (.pfm + preview .png)
    std::vector<uint8_t> raw;
    if (rhi::ReadbackImageRaw(ctx, targets.sceneColor, 8, raw)) {
        std::vector<float> rgb;
        std::vector<uint8_t> png;
        DecodeRGBA16FToFloatRGB(raw, rw, rh, rgb, png, settings.exposure);
        WritePfm(FileSystem::JoinPath(dir, "color_lowres.pfm"), rw, rh, 3, rgb.data());
        stbi_write_png(FileSystem::JoinPath(dir, "color_lowres.png").c_str(), rw, rh, 3, png.data(), rw * 3);
    }

    // 2. Albedo + Metallic (.png RGBA)
    if (rhi::ReadbackImageRaw(ctx, targets.albedo, 4, raw)) {
        stbi_write_png(FileSystem::JoinPath(dir, "albedo.png").c_str(), rw, rh, 4, raw.data(), rw * 4);
    }

    // 3. World Normal + Roughness (.pfm + preview .png)
    if (rhi::ReadbackImageRaw(ctx, targets.normalRoughness, 8, raw)) {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(raw.data());
        std::vector<float> nrmRgb(static_cast<size_t>(rw) * rh * 3);
        std::vector<uint8_t> nrmPng(static_cast<size_t>(rw) * rh * 3);
        for (size_t i = 0; i < static_cast<size_t>(rw) * rh; ++i) {
            float nx = HalfToFloat(h[i * 4 + 0]);
            float ny = HalfToFloat(h[i * 4 + 1]);
            float nz = HalfToFloat(h[i * 4 + 2]);
            nrmRgb[i * 3 + 0] = nx;
            nrmRgb[i * 3 + 1] = ny;
            nrmRgb[i * 3 + 2] = nz;
            nrmPng[i * 3 + 0] = static_cast<uint8_t>(std::clamp((nx * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            nrmPng[i * 3 + 1] = static_cast<uint8_t>(std::clamp((ny * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            nrmPng[i * 3 + 2] = static_cast<uint8_t>(std::clamp((nz * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
        }
        WritePfm(FileSystem::JoinPath(dir, "normal.pfm"), rw, rh, 3, nrmRgb.data());
        stbi_write_png(FileSystem::JoinPath(dir, "normal.png").c_str(), rw, rh, 3, nrmPng.data(), rw * 3);
    }

    // 4. Motion Vectors (.pfm RGB with z=0; motionVectors RT packs xy=motion, zw=Lightmap UV2 in RGBA16F)
    if (rhi::ReadbackImageRaw(ctx, targets.motionVectors, 8, raw)) {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(raw.data());
        std::vector<float> mvRgb(static_cast<size_t>(rw) * rh * 3, 0.0f);
        for (size_t i = 0; i < static_cast<size_t>(rw) * rh; ++i) {
            mvRgb[i * 3 + 0] = HalfToFloat(h[i * 4 + 0]);
            mvRgb[i * 3 + 1] = HalfToFloat(h[i * 4 + 1]);
        }
        WritePfm(FileSystem::JoinPath(dir, "motion.pfm"), rw, rh, 3, mvRgb.data());
    }

    // 5. Reversed-Z Depth (.pfm grayscale)
    if (rhi::ReadbackImageRaw(ctx, targets.depth, 4, raw)) {
        const float* d = reinterpret_cast<const float*>(raw.data());
        WritePfm(FileSystem::JoinPath(dir, "depth.pfm"), rw, rh, 1, d);
    }

    // 6. Full-res Resolved / Neural Output (.pfm + .png)
    const bool usesTemporalHistory = (settings.neuralMode == NeuralMode::TemporalUpscale) || settings.enableTaa;
    GpuImage& neuralSrc = usesTemporalHistory
                              ? targets.neuralHistory[1 - targets.historyIndex] // Most recently written
                              : (settings.neuralMode == NeuralMode::InlineMaterialMlp
                                     ? targets.neuralOutput
                                     : targets.sceneColor);
    if (neuralSrc.IsValid() && neuralSrc.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
        const uint32_t dw = neuralSrc.extent.width;
        const uint32_t dh = neuralSrc.extent.height;
        if (rhi::ReadbackImageRaw(ctx, neuralSrc, 8, raw)) {
            std::vector<float> rgb;
            std::vector<uint8_t> png;
            DecodeRGBA16FToFloatRGB(raw, dw, dh, rgb, png, settings.exposure);
            WritePfm(FileSystem::JoinPath(dir, "neural_output.pfm"), dw, dh, 3, rgb.data());
            stbi_write_png(FileSystem::JoinPath(dir, "neural_output.png").c_str(), dw, dh, 3, png.data(), dw * 3);
        }
    }

    // 7. Frame metadata JSON (camera, jitter, render scale)
    std::ostringstream meta;
    const auto& pos = camera.GetPosition();
    const auto& jPx = camera.GetJitterPixels();
    meta << "{\n"
         << "  \"frameNumber\": " << frameNumber << ",\n"
         << "  \"renderWidth\": " << rw << ",\n"
         << "  \"renderHeight\": " << rh << ",\n"
         << "  \"displayWidth\": " << targets.displayExtent.width << ",\n"
         << "  \"displayHeight\": " << targets.displayExtent.height << ",\n"
         << "  \"renderScale\": " << settings.renderScale << ",\n"
         << "  \"neuralMode\": " << static_cast<int>(settings.neuralMode) << ",\n"
         << "  \"jitterPixels\": [" << jPx.x << ", " << jPx.y << "],\n"
         << "  \"cameraPosition\": [" << pos.x << ", " << pos.y << ", " << pos.z << "],\n"
         << "  \"reversedZ\": true\n"
         << "}\n";
    FileSystem::WriteText(FileSystem::JoinPath(dir, "meta.json"), meta.str());

    MNR_LOG_INFO("Dumped G-Buffer + Neural dataset bundle to %s", dir.c_str());
    return true;
}

bool DatasetDumper::SaveScreenshotPng(VulkanContext& ctx, RenderTargets& targets,
                                      const RenderSettings& settings, const std::string& pngPath) {
    ctx.WaitIdle();
    size_t slash = pngPath.find_last_of("/\\");
    if (slash != std::string::npos) {
        FileSystem::EnsureDirectory(pngPath.substr(0, slash));
    }

    // Headless mode already rendered exact Composite output (including SplitCompare / DebugView!) to headlessColor
    if (ctx.IsHeadless() && targets.headlessColor.IsValid()) {
        std::vector<uint8_t> rgba;
        if (rhi::ReadbackImageRaw(ctx, targets.headlessColor, 4, rgba)) {
            int ok = stbi_write_png(pngPath.c_str(),
                                    static_cast<int>(targets.headlessColor.extent.width),
                                    static_cast<int>(targets.headlessColor.extent.height),
                                    4, rgba.data(),
                                    static_cast<int>(targets.headlessColor.extent.width * 4));
            if (ok) {
                MNR_LOG_INFO("Saved headless composite screenshot: %s", pngPath.c_str());
                return true;
            }
        }
        return false;
    }

    // Windowed mode: read back active HDR output and apply ACES + sRGB
    const bool usesTemporalHistory = (settings.neuralMode == NeuralMode::TemporalUpscale) || settings.enableTaa;
    GpuImage& src = usesTemporalHistory
                        ? targets.neuralHistory[1 - targets.historyIndex]
                        : (settings.neuralMode == NeuralMode::InlineMaterialMlp
                               ? targets.neuralOutput
                               : targets.sceneColor);

    std::vector<uint8_t> raw;
    if (!rhi::ReadbackImageRaw(ctx, src, 8, raw)) return false;

    std::vector<float> rgb;
    std::vector<uint8_t> png;
    DecodeRGBA16FToFloatRGB(raw, src.extent.width, src.extent.height, rgb, png, settings.exposure);
    int ok = stbi_write_png(pngPath.c_str(), static_cast<int>(src.extent.width),
                            static_cast<int>(src.extent.height), 3, png.data(),
                            static_cast<int>(src.extent.width * 3));
    if (ok) {
        MNR_LOG_INFO("Saved screenshot: %s", pngPath.c_str());
        return true;
    }
    return false;
}

} // namespace mnr
