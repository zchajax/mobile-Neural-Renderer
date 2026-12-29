#define CGLTF_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#include "scene/Scene.h"
#include "scene/SceneFactory.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#include <cgltf.h>
#include <stb_image.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>

namespace mnr {

namespace {

constexpr float kPi = 3.14159265359f;

void MakeBox(std::vector<Vertex>& v, std::vector<uint32_t>& idx, float sx = 1.0f, float sy = 1.0f, float sz = 1.0f,
             float uvScale = 1.0f, const LightmapChartRect* faceUv2 = nullptr, bool flipV = false) {
    const glm::vec3 normals[6] = {
        { 0, 0, 1}, { 0, 0,-1}, { 1, 0, 0},
        {-1, 0, 0}, { 0, 1, 0}, { 0,-1, 0}
    };
    const glm::vec3 tangents[6] = {
        { 1, 0, 0}, {-1, 0, 0}, { 0, 0,-1},
        { 0, 0, 1}, { 1, 0, 0}, { 1, 0, 0}
    };
    const glm::vec3 bitangents[6] = {
        { 0, 1, 0}, { 0, 1, 0}, { 0, 1, 0},
        { 0, 1, 0}, { 0, 0,-1}, { 0, 0, 1}
    };
    const glm::vec3 half(sx * 0.5f, sy * 0.5f, sz * 0.5f);

    for (int f = 0; f < 6; ++f) {
        uint32_t base = static_cast<uint32_t>(v.size());
        glm::vec3 n = normals[f];
        glm::vec3 t = tangents[f];
        glm::vec3 b = bitangents[f];
        // OpenGL tangent-space +G points toward decreasing V (top of image):
        // when flipV==true, top (+b) is v=0 so +G aligns with +b; when flipV==false, +G aligns with -b.
        const glm::vec3 glBitangent = flipV ? b : -b;
        const float tanSign = (glm::dot(glm::cross(n, t), glBitangent) < 0.0f) ? -1.0f : 1.0f;
        const glm::vec4 tangent4(t, tanSign);
        const bool hasChart = (faceUv2 != nullptr && faceUv2[f].IsValid());
        const glm::vec2 corners[4] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
        for (int c = 0; c < 4; ++c) {
            glm::vec3 p = (n + t * corners[c].x + b * corners[c].y) * half;
            glm::vec2 localUv = corners[c] * 0.5f + 0.5f;
            glm::vec2 uv(localUv.x * uvScale, (flipV ? (1.0f - localUv.y) : localUv.y) * uvScale);
            glm::vec2 uv2 = hasChart
                                ? glm::vec2(faceUv2[f].u0 + localUv.x * (faceUv2[f].u1 - faceUv2[f].u0),
                                            faceUv2[f].v0 + localUv.y * (faceUv2[f].v1 - faceUv2[f].v0))
                                : glm::vec2(-1.0f, -1.0f);
            v.push_back({p, n, uv, glm::vec4(1.0f), uv2, tangent4});
        }
        idx.insert(idx.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
}

void MakeSphere(std::vector<Vertex>& v, std::vector<uint32_t>& idx, float radius = 0.5f, int rings = 28, int sectors = 40,
                const LightmapChartRect* chartUv2 = nullptr, float uvScaleU = 1.0f, float uvScaleV = 1.0f) {
    const bool hasChart = (chartUv2 != nullptr && chartUv2->IsValid());
    for (int r = 0; r <= rings; ++r) {
        float lv = static_cast<float>(r) / static_cast<float>(rings);
        float phi = kPi * lv;
        float y = std::cos(phi);
        float sinPhi = std::sin(phi);
        for (int s = 0; s <= sectors; ++s) {
            float lu = static_cast<float>(s) / static_cast<float>(sectors);
            float theta = 2.0f * kPi * lu;
            glm::vec3 n(sinPhi * std::cos(theta), y, sinPhi * std::sin(theta));
            // dP/dtheta = (-sin(theta), 0, cos(theta)); v=0 at north pole (+Y), so OpenGL +G (-dP/dv) = -cross(N, T)
            glm::vec3 t(-std::sin(theta), 0.0f, std::cos(theta));
            glm::vec4 tangent4(t, -1.0f);
            glm::vec2 uv(lu * uvScaleU, lv * uvScaleV);
            glm::vec2 uv2 = hasChart
                                ? glm::vec2(chartUv2->u0 + lu * (chartUv2->u1 - chartUv2->u0),
                                            chartUv2->v0 + lv * (chartUv2->v1 - chartUv2->v0))
                                : glm::vec2(-1.0f, -1.0f);
            v.push_back({n * radius, n, uv, glm::vec4(1.0f), uv2, tangent4});
        }
    }
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < sectors; ++s) {
            uint32_t i0 = static_cast<uint32_t>(r * (sectors + 1) + s);
            uint32_t i1 = i0 + 1;
            uint32_t i2 = static_cast<uint32_t>((r + 1) * (sectors + 1) + s);
            uint32_t i3 = i2 + 1;
            // Outward CCW winding: (i1 - i0) x (i2 - i0) points along outward normal
            idx.insert(idx.end(), {i0, i1, i2, i1, i3, i2});
        }
    }
}

void MakeTorus(std::vector<Vertex>& v, std::vector<uint32_t>& idx, float R = 0.88f, float r = 0.27f, int majorSeg = 56, int minorSeg = 28) {
    for (int i = 0; i <= majorSeg; ++i) {
        float u = 2.0f * kPi * static_cast<float>(i) / majorSeg;
        float cu = std::cos(u), su = std::sin(u);
        glm::vec3 t(-su, 0.0f, cu);
        for (int j = 0; j <= minorSeg; ++j) {
            float w = 2.0f * kPi * static_cast<float>(j) / minorSeg;
            float cw = std::cos(w), sw = std::sin(w);
            glm::vec3 center(R * cu, 0.0f, R * su);
            glm::vec3 n = glm::normalize(glm::vec3(cw * cu, sw, cw * su));
            glm::vec3 p = center + n * r;
            glm::vec2 uv(static_cast<float>(i) / majorSeg * 4.0f, static_cast<float>(j) / minorSeg * 2.0f);
            v.push_back({p, n, uv, glm::vec4(1.0f), glm::vec2(-1.0f, -1.0f), glm::vec4(t, 1.0f)});
        }
    }
    for (int i = 0; i < majorSeg; ++i) {
        for (int j = 0; j < minorSeg; ++j) {
            uint32_t i0 = static_cast<uint32_t>(i * (minorSeg + 1) + j);
            uint32_t i1 = i0 + 1;
            uint32_t i2 = static_cast<uint32_t>((i + 1) * (minorSeg + 1) + j);
            uint32_t i3 = i2 + 1;
            idx.insert(idx.end(), {i0, i1, i2, i1, i3, i2});
        }
    }
}

void MakeCylinder(std::vector<Vertex>& v, std::vector<uint32_t>& idx, float radius = 0.4f, float height = 1.0f, int segs = 28,
                  const LightmapChartRect* chartUv2 = nullptr) {
    const bool hasChart = (chartUv2 != nullptr && chartUv2->IsValid());
    float halfH = height * 0.5f;
    for (int i = 0; i <= segs; ++i) {
        float lu = static_cast<float>(i) / static_cast<float>(segs);
        float a = 2.0f * kPi * lu;
        float ca = std::cos(a), sa = std::sin(a);
        glm::vec3 n(ca, 0.0f, sa);
        glm::vec4 tangent4(-sa, 0.0f, ca, 1.0f);
        float u = lu * 2.0f;
        glm::vec2 uv2Bot = hasChart
                               ? glm::vec2(chartUv2->u0 + lu * (chartUv2->u1 - chartUv2->u0), chartUv2->v0)
                               : glm::vec2(-1.0f, -1.0f);
        glm::vec2 uv2Top = hasChart
                               ? glm::vec2(chartUv2->u0 + lu * (chartUv2->u1 - chartUv2->u0), chartUv2->v1)
                               : glm::vec2(-1.0f, -1.0f);
        v.push_back({{ca * radius, -halfH, sa * radius}, n, {u, 0.0f}, glm::vec4(1.0f), uv2Bot, tangent4});
        v.push_back({{ca * radius,  halfH, sa * radius}, n, {u, 2.0f}, glm::vec4(1.0f), uv2Top, tangent4});
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t b = static_cast<uint32_t>(i * 2);
        // Outward CCW winding: (b+1 - b) x (b+2 - b) = (+Y) x (+Z) = (+X) outward normal
        idx.insert(idx.end(), {b, b + 1, b + 2, b + 1, b + 3, b + 2});
    }
}

bool ParseMnAstcContainer(const std::vector<uint8_t>& blob,
                          std::vector<rhi::MipLevelUpload>& outMips,
                          uint32_t& outW, uint32_t& outH,
                          uint32_t& outBW, uint32_t& outBH,
                          bool& outSrgb) {
    outMips.clear();
    if (blob.size() < 28 || std::memcmp(blob.data(), "MNA1", 4) != 0) return false;
    uint32_t hdr[6]{};
    std::memcpy(hdr, blob.data() + 4, sizeof(hdr));
    outW = hdr[0];
    outH = hdr[1];
    outBW = hdr[2];
    outBH = hdr[3];
    outSrgb = (hdr[4] != 0);
    const uint32_t mipLevels = hdr[5];
    if (outW == 0 || outH == 0 || mipLevels == 0 || mipLevels > 16) return false;

    size_t pos = 28;
    outMips.reserve(mipLevels);
    for (uint32_t m = 0; m < mipLevels; ++m) {
        if (pos + 12 > blob.size()) return false;
        uint32_t mhdr[3]{};
        std::memcpy(mhdr, blob.data() + pos, 12);
        pos += 12;
        if (pos + mhdr[2] > blob.size()) return false;
        outMips.push_back({mhdr[0], mhdr[1], blob.data() + pos, static_cast<size_t>(mhdr[2])});
        pos += mhdr[2];
    }
    return true;
}

bool DecodePngResizedRGBA8(const std::vector<uint8_t>& fileBytes, uint32_t targetRes, std::vector<uint8_t>& outRgba) {
    int w = 0, h = 0, comp = 0;
    stbi_uc* px = stbi_load_from_memory(fileBytes.data(), static_cast<int>(fileBytes.size()), &w, &h, &comp, 4);
    if (!px || w <= 0 || h <= 0) {
        if (px) stbi_image_free(px);
        return false;
    }
    outRgba.resize(static_cast<size_t>(targetRes) * targetRes * 4);
    if (static_cast<uint32_t>(w) == targetRes && static_cast<uint32_t>(h) == targetRes) {
        std::memcpy(outRgba.data(), px, outRgba.size());
    } else {
        for (uint32_t y = 0; y < targetRes; ++y) {
            uint32_t sy = std::min<uint32_t>(static_cast<uint32_t>(h - 1), (y * static_cast<uint32_t>(h)) / targetRes);
            for (uint32_t x = 0; x < targetRes; ++x) {
                uint32_t sx = std::min<uint32_t>(static_cast<uint32_t>(w - 1), (x * static_cast<uint32_t>(w)) / targetRes);
                std::memcpy(&outRgba[(static_cast<size_t>(y) * targetRes + x) * 4],
                            &px[(static_cast<size_t>(sy) * w + sx) * 4], 4);
            }
        }
    }
    stbi_image_free(px);
    return true;
}

std::string ExtractJsonStringField(const std::string& block, const char* key) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t p = block.find(pat);
    if (p == std::string::npos) return {};
    p = block.find(':', p + pat.size());
    if (p == std::string::npos) return {};
    p = block.find('"', p + 1);
    if (p == std::string::npos) return {};
    size_t e = block.find('"', p + 1);
    if (e == std::string::npos) return {};
    return block.substr(p + 1, e - p - 1);
}

float ExtractJsonFloatField(const std::string& block, const char* key, float fallback = 0.0f) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t p = block.find(pat);
    if (p == std::string::npos) return fallback;
    p = block.find(':', p + pat.size());
    if (p == std::string::npos) return fallback;
    return static_cast<float>(std::atof(block.c_str() + p + 1));
}

void BuildFallbackPbrLayer(uint32_t idx, uint32_t res,
                           std::vector<uint8_t>& alb,
                           std::vector<uint8_t>& nor,
                           std::vector<uint8_t>& orm) {
    alb.resize(static_cast<size_t>(res) * res * 4);
    nor.resize(static_cast<size_t>(res) * res * 4);
    orm.resize(static_cast<size_t>(res) * res * 4);
    const float hue = static_cast<float>(idx) * 0.53f;
    const float r0 = 0.45f + 0.35f * std::sin(hue);
    const float g0 = 0.45f + 0.35f * std::sin(hue + 2.1f);
    const float b0 = 0.45f + 0.35f * std::sin(hue + 4.2f);
    for (uint32_t y = 0; y < res; ++y) {
        for (uint32_t x = 0; x < res; ++x) {
            const size_t o = (static_cast<size_t>(y) * res + x) * 4;
            bool chk = (((x / 32) + (y / 32)) & 1) != 0;
            float m = chk ? 0.92f : 0.62f;
            alb[o + 0] = static_cast<uint8_t>(std::clamp(r0 * m, 0.0f, 1.0f) * 255.0f);
            alb[o + 1] = static_cast<uint8_t>(std::clamp(g0 * m, 0.0f, 1.0f) * 255.0f);
            alb[o + 2] = static_cast<uint8_t>(std::clamp(b0 * m, 0.0f, 1.0f) * 255.0f);
            alb[o + 3] = 255;
            nor[o + 0] = 128; nor[o + 1] = 128; nor[o + 2] = 255; nor[o + 3] = 255;
            orm[o + 0] = 255; orm[o + 1] = chk ? 110 : 170; orm[o + 2] = (idx < 3) ? 230 : 0; orm[o + 3] = 255;
        }
    }
}

} // namespace

void Scene::CreateDefaultTextures(rhi::IRhiDevice& ctx) {
    // Tex 0: 4x4 pure white
    std::vector<uint8_t> white(4 * 4 * 4, 255);
    mTextures.push_back(ctx.GetUploadUtils().CreateTexture2DFromRGBA8(white.data(), 4, 4, true, "Tex_White"));

    const uint32_t sz = 512;

    // Tex 1: 512x512 crisp high-frequency checkerboard + micro-grid
    std::vector<uint8_t> checker(sz * sz * 4);
    for (uint32_t y = 0; y < sz; ++y) {
        for (uint32_t x = 0; x < sz; ++x) {
            bool tile = ((x / 64) + (y / 64)) % 2 == 0;
            bool fineLine = (x % 64 < 2) || (y % 64 < 2);
            bool subGrid = ((x % 16) == 0) || ((y % 16) == 0);
            uint8_t c = tile ? 220 : 48;
            if (subGrid) c = tile ? 185 : 80;
            if (fineLine) c = 245;
            size_t o = (static_cast<size_t>(y) * sz + x) * 4;
            checker[o + 0] = c; checker[o + 1] = c; checker[o + 2] = c; checker[o + 3] = 255;
        }
    }
    mTextures.push_back(ctx.GetUploadUtils().CreateTexture2DFromRGBA8(checker.data(), sz, sz, true, "Tex_CheckerGrid"));

    // Tex 2: 512x512 high-contrast colored diagonal stripes
    std::vector<uint8_t> stripes(sz * sz * 4);
    for (uint32_t y = 0; y < sz; ++y) {
        for (uint32_t x = 0; x < sz; ++x) {
            int d = static_cast<int>(x + y) % 32;
            uint8_t r = (d < 8) ? 235 : ((d < 16) ? 40 : 215);
            uint8_t g = (d < 8) ? 92  : ((d < 16) ? 168 : 220);
            uint8_t b = (d < 8) ? 52  : ((d < 16) ? 235 : 225);
            size_t o = (static_cast<size_t>(y) * sz + x) * 4;
            stripes[o + 0] = r; stripes[o + 1] = g; stripes[o + 2] = b; stripes[o + 3] = 255;
        }
    }
    mTextures.push_back(ctx.GetUploadUtils().CreateTexture2DFromRGBA8(stripes.data(), sz, sz, true, "Tex_DiagonalStripes"));

    // Tex 3: 512x512 Classic Optical Resolution Target (36-spoke Siemens Star + Concentric Frequency Rings + Line Pairs)
    std::vector<uint8_t> siemens(sz * sz * 4);
    for (uint32_t y = 0; y < sz; ++y) {
        for (uint32_t x = 0; x < sz; ++x) {
            float nx = (static_cast<float>(x) + 0.5f) / sz * 2.0f - 1.0f;
            float ny = (static_cast<float>(y) + 0.5f) / sz * 2.0f - 1.0f;
            float r = std::sqrt(nx * nx + ny * ny);
            float ang = std::atan2(ny, nx);

            uint8_t c = 232;
            if (r < 0.72f) {
                // 36-spoke Siemens Star (frequency climbs continuously toward center -> ideal NSS resolution test!)
                float s = std::sin(36.0f * ang);
                c = (s >= 0.0f) ? 242 : 24;
                if (r < 0.03f) c = 220;
            } else if (r < 0.84f) {
                // High-frequency concentric rings
                float ring = std::sin(r * 190.0f);
                c = (ring >= 0.0f) ? 238 : 30;
            } else {
                // Corner fine vertical/horizontal resolution bars
                bool horiz = (std::abs(nx) < std::abs(ny));
                uint32_t coord = horiz ? y : x;
                uint32_t period = ((x < sz / 2) ^ (y < sz / 2)) ? 6u : 10u;
                c = ((coord % period) < (period / 2)) ? 235 : 32;
            }
            // Crisp dark border frame
            if (x < 6 || x >= sz - 6 || y < 6 || y >= sz - 6) c = 45;

            size_t o = (static_cast<size_t>(y) * sz + x) * 4;
            siemens[o + 0] = c; siemens[o + 1] = c; siemens[o + 2] = c; siemens[o + 3] = 255;
        }
    }
    mTextures.push_back(ctx.GetUploadUtils().CreateTexture2DFromRGBA8(siemens.data(), sz, sz, true, "Tex_SiemensStar"));

    // Tex 4: 512x512 Sponza warm limestone ashlar masonry blocks
    std::vector<uint8_t> stone(sz * sz * 4);
    for (uint32_t y = 0; y < sz; ++y) {
        uint32_t row = y / 64;
        uint32_t xOff = (row % 2) * 64;
        for (uint32_t x = 0; x < sz; ++x) {
            uint32_t bx = (x + xOff) % 128;
            uint32_t by = y % 64;
            uint32_t col = (x + xOff) / 128;
            bool mortar = (bx < 4 || by < 4);
            // Deterministic subtle per-block & grain variation
            uint32_t hash = ((row * 73856093u) ^ (col * 19349663u)) & 0xFFu;
            uint32_t grain = (((x * 13u) ^ (y * 29u) ^ (x * y)) & 0x1Fu);
            float tone = mortar ? 0.56f : (0.78f + (static_cast<float>(hash) / 255.0f - 0.5f) * 0.14f + (static_cast<float>(grain) / 31.0f - 0.5f) * 0.05f);
            size_t o = (static_cast<size_t>(y) * sz + x) * 4;
            stone[o + 0] = static_cast<uint8_t>(std::clamp(tone * 235.0f, 0.0f, 255.0f));
            stone[o + 1] = static_cast<uint8_t>(std::clamp(tone * 218.0f, 0.0f, 255.0f));
            stone[o + 2] = static_cast<uint8_t>(std::clamp(tone * 192.0f, 0.0f, 255.0f));
            stone[o + 3] = 255;
        }
    }
    mTextures.push_back(ctx.GetUploadUtils().CreateTexture2DFromRGBA8(stone.data(), sz, sz, true, "Tex_StoneBrick"));

    // Tex 5: 512x512 Sponza medieval woven fabric banner with gold trim & diamond motif
    std::vector<uint8_t> fabric(sz * sz * 4);
    for (uint32_t y = 0; y < sz; ++y) {
        for (uint32_t x = 0; x < sz; ++x) {
            bool weave = ((x / 2 + y / 2) % 2) == 0;
            bool border = (x < 36 || x >= sz - 36 || y < 28 || y >= sz - 28);
            bool innerLine = (x >= 44 && x < 52) || (x >= sz - 52 && x < sz - 44);
            int dx = std::abs(static_cast<int>(x % 128) - 64);
            int dy = std::abs(static_cast<int>(y % 128) - 64);
            bool emblem = (std::abs((dx + dy) - 42) < 5) || (dx + dy < 14);

            float r = weave ? 0.88f : 0.78f;
            float g = weave ? 0.86f : 0.76f;
            float b = weave ? 0.85f : 0.74f;
            if (border || innerLine || emblem) {
                r = 0.96f; g = 0.84f; b = 0.42f; // Gold damask motif
            }
            size_t o = (static_cast<size_t>(y) * sz + x) * 4;
            fabric[o + 0] = static_cast<uint8_t>(r * 255.0f);
            fabric[o + 1] = static_cast<uint8_t>(g * 255.0f);
            fabric[o + 2] = static_cast<uint8_t>(b * 255.0f);
            fabric[o + 3] = 255;
        }
    }
    mTextures.push_back(ctx.GetUploadUtils().CreateTexture2DFromRGBA8(fabric.data(), sz, sz, true, "Tex_WovenBanner"));
    CreateDummyPbrArraySet(ctx);
}

void Scene::CreateDummyPbrArraySet(rhi::IRhiDevice& ctx) {
    if (mDummyPbrSet.valid) return;
    std::vector<uint8_t> white(4 * 4 * 4, 255);
    std::vector<uint8_t> flatNor(4 * 4 * 4, 255);
    std::vector<uint8_t> defOrm(4 * 4 * 4, 255);
    for (size_t i = 0; i < 16; ++i) {
        flatNor[i * 4 + 0] = 128; flatNor[i * 4 + 1] = 128; flatNor[i * 4 + 2] = 255; flatNor[i * 4 + 3] = 255;
        defOrm[i * 4 + 0] = 255; defOrm[i * 4 + 1] = 128; defOrm[i * 4 + 2] = 0; defOrm[i * 4 + 3] = 255;
    }
    mDummyPbrSet.albedoArray = ctx.GetUploadUtils().CreateTexture2DArrayFromRGBA8({white.data()}, 4, 4, true, "PbrDummyAlbedo");
    mDummyPbrSet.normalArray = ctx.GetUploadUtils().CreateTexture2DArrayFromRGBA8({flatNor.data()}, 4, 4, false, "PbrDummyNormal");
    mDummyPbrSet.ormArray = ctx.GetUploadUtils().CreateTexture2DArrayFromRGBA8({defOrm.data()}, 4, 4, false, "PbrDummyOrm");
    mDummyPbrSet.layerCount = 1;
    mDummyPbrSet.resolution = 4;
    mDummyPbrSet.valid = true;
}

void Scene::DestroyPbrArraySet(rhi::IRhiDevice& ctx, PbrTextureArraySet& set) {
    ctx.DestroyTexture(set.albedoArray);
    ctx.DestroyTexture(set.normalArray);
    ctx.DestroyTexture(set.ormArray);
    set = PbrTextureArraySet{};
}

const Scene::PbrTextureArraySet& Scene::GetActivePbrArraySet() const {
    if ((mActiveTexMode == TextureCompressionMode::NtcStreaming ||
         mActiveTexMode == TextureCompressionMode::NtcTranscode ||
         mActiveTexMode == TextureCompressionMode::NtcInline) && mNtcViewSet.valid) {
        return mNtcViewSet;
    }
    const int idx = static_cast<int>(mActiveTexMode);
    if (idx >= 0 && idx < 4 && mPbrModeSets[idx].valid) {
        return mPbrModeSets[idx];
    }
    if (mPbrModeSets[0].valid) return mPbrModeSets[0];
    return mDummyPbrSet;
}

const Scene::PbrTextureArraySet& Scene::GetReferencePbrArraySet() const {
    if (mPbrModeSets[0].valid) return mPbrModeSets[0];
    return mDummyPbrSet;
}

void Scene::LoadPbrLabManifest() {
    mPbrLabMaterials.clear();
    // Default 12-material manifest metadata (always populated even if manifest.json is missing)
    const struct DefaultEntry {
        const char* slot;
        const char* name;
        const char* cat;
        const char* prov;
        const char* aid;
    } kDefaults[kPbrLabMaterialCount] = {
        {"00_metal_plate",      "Brushed Metal Plate",     "Metal",   "polyhaven", "metal_plate_02"},
        {"01_corrugated_iron",  "Corrugated Iron",         "Metal",   "polyhaven", "corrugated_iron"},
        {"02_rusty_metal",      "Rusty Pitted Steel",      "Metal",   "polyhaven", "rusty_metal_02"},
        {"03_molded_plastic",   "Scratched Molded Plastic","Plastic", "ambientcg", "Plastic018B"},
        {"04_anti_skid_rubber", "Anti-Skid PVC/Rubber",    "Plastic", "polyhaven", "dashed_anti_skid_tiles"},
        {"05_walnut_wood",      "American Walnut Grain",   "Wood",    "polyhaven", "american_walnut_veneer"},
        {"06_weathered_planks", "Weathered Wood Planks",   "Wood",    "polyhaven", "weathered_brown_planks"},
        {"07_red_brick",        "Weathered Red Brick",     "Stone",   "polyhaven", "red_brick_03"},
        {"08_marble_mosaic",    "Marble Mosaic Tiles",     "Ceramic", "polyhaven", "marble_mosaic_tiles"},
        {"09_floral_jacquard",  "Floral Jacquard Weave",   "Fabric",  "polyhaven", "floral_jacquard"},
        {"10_herringbone_wool", "Herringbone Wool",        "Fabric",  "polyhaven", "poly_wool_herringbone"},
        {"11_brown_leather",    "Pebbled Brown Leather",   "Leather", "polyhaven", "brown_leather"},
    };
    for (const auto& d : kDefaults) {
        PbrMaterialMeta meta{};
        meta.slot = d.slot;
        meta.displayName = d.name;
        meta.category = d.cat;
        meta.provider = d.prov;
        meta.assetId = d.aid;
        mPbrLabMaterials.push_back(meta);
    }

    std::vector<uint8_t> raw;
    if (!FileSystem::ReadBinary("assets/ntc_lab/manifest.json", raw) || raw.empty()) {
        MNR_LOG_WARN("assets/ntc_lab/manifest.json not found; using default 12-material metadata.");
        return;
    }
    const std::string text(reinterpret_cast<const char*>(raw.data()), raw.size());
    const size_t matsPos = text.find("\"materials\"");
    if (matsPos == std::string::npos) return;

    for (auto& meta : mPbrLabMaterials) {
        const std::string slotNeedle = "\"slot\": \"" + meta.slot + "\"";
        size_t sp = text.find(slotNeedle, matsPos);
        if (sp == std::string::npos) continue;
        size_t nextSp = text.find("\"slot\":", sp + slotNeedle.size());
        const std::string block = (nextSp == std::string::npos)
                                      ? text.substr(sp)
                                      : text.substr(sp, nextSp - sp);
        auto dn = ExtractJsonStringField(block, "display_name");
        if (!dn.empty()) meta.displayName = dn;
        auto cat = ExtractJsonStringField(block, "category");
        if (!cat.empty()) meta.category = cat;

        auto parseMetricsBlock = [&](const char* key, PbrCompressionMetrics& dst) -> bool {
            size_t kp = block.find(std::string("\"") + key + "\"");
            if (kp == std::string::npos) return false;
            size_t ob = block.find('{', kp);
            size_t cb = block.find('}', ob);
            if (ob == std::string::npos || cb == std::string::npos) return false;
            std::string sub = block.substr(ob, cb - ob + 1);
            dst.compressedBytes = static_cast<uint32_t>(std::max(0.0f, ExtractJsonFloatField(sub, "bytes")));
            dst.bppWithMips = ExtractJsonFloatField(sub, "bpp_total_with_mips");
            dst.albedoPsnrDb = ExtractJsonFloatField(sub, "albedo_psnr_db");
            dst.normalPsnrDb = ExtractJsonFloatField(sub, "normal_psnr_db");
            dst.normalAngErrDeg = ExtractJsonFloatField(sub, "normal_ang_err_deg");
            dst.ormPsnrDb = ExtractJsonFloatField(sub, "orm_psnr_db");
            return dst.albedoPsnrDb > 0.0f || dst.ormPsnrDb > 0.0f;
        };
        parseMetricsBlock("astc4x4", meta.astc4x4);
        parseMetricsBlock("astc6x6", meta.astc6x6);
        parseMetricsBlock("astc8x8", meta.astc8x8);
        meta.hasAstc10x10 = parseMetricsBlock("astc10x10", meta.astc10x10);
        const bool hasLegacyNtc = parseMetricsBlock("ntc", meta.ntc);
        meta.hasNtc64Mip[0] = parseMetricsBlock("ntc64_mip0", meta.ntc64[0]);
        meta.hasNtc64Mip[1] = parseMetricsBlock("ntc64_mip1", meta.ntc64[1]);
        meta.hasNtc64Mip[2] = parseMetricsBlock("ntc64_mip2", meta.ntc64[2]);
        meta.hasNtcFast32Mip[0] = parseMetricsBlock("ntc_fast32_mip0", meta.ntcFast32[0]);
        meta.hasNtcFast32Mip[1] = parseMetricsBlock("ntc_fast32_mip1", meta.ntcFast32[1]);
        meta.hasNtcFast32Mip[2] = parseMetricsBlock("ntc_fast32_mip2", meta.ntcFast32[2]);
        if (!meta.hasNtc64Mip[0] && hasLegacyNtc) {
            meta.ntc64[0] = meta.ntc;
            meta.hasNtc64Mip[0] = true;
        }
        const char* tierNames[3] = {"medium", "high", "low"};
        for (int ti = 0; ti < 3; ++ti) {
            for (int lvl = 0; lvl < 3; ++lvl) {
                char k64[48], k32[48];
                std::snprintf(k64, sizeof(k64), "ntc_%s_mip%d", tierNames[ti], lvl);
                std::snprintf(k32, sizeof(k32), "ntc_%s_fast32_mip%d", tierNames[ti], lvl);
                meta.hasNtcTier64[ti][lvl] = parseMetricsBlock(k64, meta.ntcTier64[ti][lvl]);
                meta.hasNtcTierFast32[ti][lvl] = parseMetricsBlock(k32, meta.ntcTierFast32[ti][lvl]);
            }
        }
        for (int lvl = 0; lvl < 3; ++lvl) {
            if (!meta.hasNtcTier64[0][lvl] && meta.hasNtc64Mip[lvl]) {
                meta.ntcTier64[0][lvl] = meta.ntc64[lvl];
                meta.hasNtcTier64[0][lvl] = true;
            }
            if (!meta.hasNtcTierFast32[0][lvl] && meta.hasNtcFast32Mip[lvl]) {
                meta.ntcTierFast32[0][lvl] = meta.ntcFast32[lvl];
                meta.hasNtcTierFast32[0][lvl] = true;
            }
        }
        {
            size_t kp = block.find("\"ntc\"");
            if (kp != std::string::npos) {
                size_t ob = block.find('{', kp);
                size_t cb = block.find('}', ob);
                if (ob != std::string::npos && cb != std::string::npos) {
                    const std::string sub = block.substr(ob, cb - ob + 1);
                    meta.ntcMip1AlbedoPsnrDb = ExtractJsonFloatField(sub, "mip1_albedo_psnr_db");
                    meta.ntcMip1NormalAngErrDeg = ExtractJsonFloatField(sub, "mip1_normal_ang_err_deg");
                }
            }
        }
    }
}

bool Scene::EnsurePbrModeLoaded(rhi::IRhiDevice& ctx, TextureCompressionMode mode) {
    int slotIdx = static_cast<int>(mode);
    if (slotIdx < 0 || slotIdx > 3) slotIdx = 0; // Phases 3-4 NTC modes fall back cleanly to Uncompressed until enabled
    if (mPbrModeSets[slotIdx].valid) return true;
    if (mPbrLabMaterials.empty()) return false;

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t layerCount = static_cast<uint32_t>(mPbrLabMaterials.size());
    const uint32_t targetRes = 1024;
    const bool isAstc = (slotIdx >= 1 && slotIdx <= 3);
    const char* modeFolder = (slotIdx == 0) ? "source"
                             : ((slotIdx == 1) ? "astc4x4"
                                : ((slotIdx == 2) ? "astc6x6" : "astc8x8"));
    const uint32_t blockDim = (slotIdx == 1) ? 4 : ((slotIdx == 2) ? 6 : 8);

    PbrTextureArraySet& dst = mPbrModeSets[slotIdx];
    DestroyPbrArraySet(ctx, dst);

    // Path 1: Native Mobile Hardware ASTC (.mnastc mipmapped blocks -> rhi::Format::ASTC_*)
    if (isAstc && ctx.GetCaps().supportsAstcLdr) {
        std::vector<std::vector<uint8_t>> albFiles(layerCount), norFiles(layerCount), ormFiles(layerCount);
        std::vector<std::vector<rhi::MipLevelUpload>> albMips(layerCount), norMips(layerCount), ormMips(layerCount);
        uint32_t w = 0, h = 0, bw = 0, bh = 0;
        bool srgbFlag = false;
        bool allLoaded = true;
        size_t totalCompressedBytes = 0;

        for (uint32_t i = 0; i < layerCount; ++i) {
            const std::string base = std::string("assets/ntc_lab/") + modeFolder + "/" + mPbrLabMaterials[i].slot;
            if (!FileSystem::ReadBinary(base + "/albedo.mnastc", albFiles[i]) ||
                !FileSystem::ReadBinary(base + "/normal.mnastc", norFiles[i]) ||
                !FileSystem::ReadBinary(base + "/orm.mnastc", ormFiles[i])) {
                allLoaded = false;
                break;
            }
            uint32_t mw = 0, mh = 0, mbw = 0, mbh = 0;
            if (!ParseMnAstcContainer(albFiles[i], albMips[i], mw, mh, mbw, mbh, srgbFlag) ||
                !ParseMnAstcContainer(norFiles[i], norMips[i], mw, mh, mbw, mbh, srgbFlag) ||
                !ParseMnAstcContainer(ormFiles[i], ormMips[i], mw, mh, mbw, mbh, srgbFlag)) {
                allLoaded = false;
                break;
            }
            if (i == 0) { w = mw; h = mh; bw = mbw; bh = mbh; }
            for (const auto& m : albMips[i]) totalCompressedBytes += m.byteSize;
            for (const auto& m : norMips[i]) totalCompressedBytes += m.byteSize;
            for (const auto& m : ormMips[i]) totalCompressedBytes += m.byteSize;
        }

        if (allLoaded && w > 0 && h > 0 && bw == blockDim && bh == blockDim) {
            const rhi::Format srgbFmt = (bw == 4) ? rhi::Format::ASTC_4x4_Srgb
                                      : ((bw == 6) ? rhi::Format::ASTC_6x6_Srgb : rhi::Format::ASTC_8x8_Srgb);
            const rhi::Format linFmt  = (bw == 4) ? rhi::Format::ASTC_4x4_Unorm
                                      : ((bw == 6) ? rhi::Format::ASTC_6x6_Unorm : rhi::Format::ASTC_8x8_Unorm);
            dst.albedoArray = ctx.GetUploadUtils().CreateTexture2DArrayCompressed(albMips, w, h, srgbFmt, "TexLab_ASTC_Albedo");
            dst.normalArray = ctx.GetUploadUtils().CreateTexture2DArrayCompressed(norMips, w, h, linFmt, "TexLab_ASTC_Normal");
            dst.ormArray = ctx.GetUploadUtils().CreateTexture2DArrayCompressed(ormMips, w, h, linFmt, "TexLab_ASTC_ORM");
            if (dst.albedoArray.IsValid() && dst.normalArray.IsValid() && dst.ormArray.IsValid()) {
                dst.layerCount = layerCount;
                dst.loadedFileCount = layerCount;
                dst.resolution = w;
                dst.diskBytes = totalCompressedBytes;
                dst.vramBytes = totalCompressedBytes;
                dst.nativeHardwareCompressed = true;
                dst.valid = true;
                dst.loadTimeMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
                MNR_LOG_INFO("TextureLab loaded %u native HW ASTC %ux%u PBR materials (%.2f MB VRAM) in %.1f ms",
                             layerCount, bw, bh, static_cast<double>(dst.vramBytes) / (1024.0 * 1024.0), dst.loadTimeMs);
                return true;
            }
            DestroyPbrArraySet(ctx, dst);
        }
    }

    // Path 2: Uncompressed source PNGs OR Desktop bit-exact Arm-decoded ASTC preview PNGs
    const std::string folder = isAstc ? (std::string(modeFolder) + "_decoded") : std::string("source");
    std::vector<std::vector<uint8_t>> albLayers(layerCount), norLayers(layerCount), ormLayers(layerCount);
    std::vector<const uint8_t*> albPtrs(layerCount), norPtrs(layerCount), ormPtrs(layerCount);
    uint32_t loadedCount = 0;
    size_t logicalDiskBytes = 0;

    for (uint32_t i = 0; i < layerCount; ++i) {
        const std::string base = "assets/ntc_lab/" + folder + "/" + mPbrLabMaterials[i].slot;
        std::vector<uint8_t> fAlb, fNor, fOrm;
        bool ok = FileSystem::ReadBinary(base + "/albedo.png", fAlb) &&
                  FileSystem::ReadBinary(base + "/normal.png", fNor) &&
                  FileSystem::ReadBinary(base + "/orm.png", fOrm) &&
                  DecodePngResizedRGBA8(fAlb, targetRes, albLayers[i]) &&
                  DecodePngResizedRGBA8(fNor, targetRes, norLayers[i]) &&
                  DecodePngResizedRGBA8(fOrm, targetRes, ormLayers[i]);
        if (ok) {
            ++loadedCount;
        } else {
            BuildFallbackPbrLayer(i, targetRes, albLayers[i], norLayers[i], ormLayers[i]);
        }
        albPtrs[i] = albLayers[i].data();
        norPtrs[i] = norLayers[i].data();
        ormPtrs[i] = ormLayers[i].data();

        if (slotIdx == 1 && mPbrLabMaterials[i].astc4x4.compressedBytes > 0) {
            logicalDiskBytes += mPbrLabMaterials[i].astc4x4.compressedBytes;
        } else if (slotIdx == 2 && mPbrLabMaterials[i].astc6x6.compressedBytes > 0) {
            logicalDiskBytes += mPbrLabMaterials[i].astc6x6.compressedBytes;
        } else if (slotIdx == 3 && mPbrLabMaterials[i].astc8x8.compressedBytes > 0) {
            logicalDiskBytes += mPbrLabMaterials[i].astc8x8.compressedBytes;
        } else {
            logicalDiskBytes += static_cast<size_t>(targetRes) * targetRes * 4 * 3 * 4 / 3;
        }
    }

    dst.albedoArray = ctx.GetUploadUtils().CreateTexture2DArrayFromRGBA8(albPtrs, targetRes, targetRes, true, "TexLab_RGBA_Albedo");
    dst.normalArray = ctx.GetUploadUtils().CreateTexture2DArrayFromRGBA8(norPtrs, targetRes, targetRes, false, "TexLab_RGBA_Normal");
    dst.ormArray = ctx.GetUploadUtils().CreateTexture2DArrayFromRGBA8(ormPtrs, targetRes, targetRes, false, "TexLab_RGBA_ORM");
    dst.layerCount = layerCount;
    dst.loadedFileCount = loadedCount;
    dst.resolution = targetRes;
    dst.diskBytes = logicalDiskBytes;
    dst.vramBytes = static_cast<size_t>(targetRes) * targetRes * 4 * 3 * layerCount * 4 / 3;
    dst.nativeHardwareCompressed = false;
    dst.valid = dst.albedoArray.IsValid() && dst.normalArray.IsValid() && dst.ormArray.IsValid();
    dst.loadTimeMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();

    MNR_LOG_INFO("TextureLab loaded %u/%u %s 1K PBR materials (disk %.2f MB, GPU %.2f MB) in %.1f ms",
                 loadedCount, layerCount, folder.c_str(),
                 static_cast<double>(dst.diskBytes) / (1024.0 * 1024.0),
                 static_cast<double>(dst.vramBytes) / (1024.0 * 1024.0), dst.loadTimeMs);
    return dst.valid;
}

bool Scene::EnsureReferencePbrLoaded(rhi::IRhiDevice& ctx) {
    if (mPreset != ScenePreset::TextureCompressionLab || mPbrLabMaterials.empty()) return false;
    if (mPbrModeSets[0].valid) return false;
    const bool ok = EnsurePbrModeLoaded(ctx, TextureCompressionMode::Uncompressed);
    if (ok) LogTexLabExecutionTrace();
    return ok;
}

bool Scene::ReleaseReferencePbrIfUnused(rhi::IRhiDevice& ctx) {
    if (mActiveTexMode == TextureCompressionMode::Uncompressed) return false;
    if (!mPbrModeSets[0].valid) return false;
    DestroyPbrArraySet(ctx, mPbrModeSets[0]);
    MNR_LOG_INFO("TextureLab Budget Mode: released unused 192.00 MiB Raw reference PBR arrays.");
    LogTexLabExecutionTrace();
    return true;
}

Scene::TexLabMemoryBreakdown Scene::GetTexLabMemoryBreakdown() const {
    TexLabMemoryBreakdown b{};
    b.budgetModeActive = mTexBudgetMode;
    b.expectedMaterialCount = static_cast<uint32_t>(mPbrLabMaterials.size());
    b.rawReferenceResident = mPbrModeSets[0].valid;
    b.residentNpuSlotsBytes = mNtcDecoder.GetResidentNpuSlotBytes();
    if (mPbrModeSets[0].valid) {
        b.referenceRawVramBytes = mPbrModeSets[0].vramBytes;
    }

    const bool isAnyNtc = (mActiveTexMode == TextureCompressionMode::NtcStreaming ||
                           mActiveTexMode == TextureCompressionMode::NtcTranscode ||
                           mActiveTexMode == TextureCompressionMode::NtcInline);
    if (isAnyNtc && mNtcDecoder.GetStats().valid) {
        const auto& st = mNtcDecoder.GetStats();
        b.distributionDiskBytes = st.diskBytes;
        b.activeLatentWeightsBytes = mNtcDecoder.GetActiveLatentWeightsBytes();
        b.decodedCacheVramBytes = mNtcDecoder.GetResidentCacheVramBytes();
        b.transientPeakVramBytes = st.transientPeakVramBytes;
        b.loadedMaterialCount = st.materialCount;
        for (int i = 1; i < 4; ++i) {
            if (mPbrModeSets[i].valid) b.otherCachedModesVramBytes += mPbrModeSets[i].vramBytes;
        }
        b.totalResidentTexLabVramBytes = b.activeLatentWeightsBytes + b.decodedCacheVramBytes +
                                         b.residentNpuSlotsBytes + b.referenceRawVramBytes +
                                         b.otherCachedModesVramBytes;
    } else {
        const int rawIdx = static_cast<int>(mActiveTexMode);
        const int activeIdx = (rawIdx >= 0 && rawIdx < 4) ? rawIdx : 0;
        const auto& activeSet = mPbrModeSets[activeIdx];
        b.distributionDiskBytes = activeSet.valid ? activeSet.diskBytes : 0u;
        b.activeLatentWeightsBytes = mNtcDecoder.GetActiveLatentWeightsBytes();
        b.decodedCacheVramBytes = (activeIdx != 0 && activeSet.valid) ? activeSet.vramBytes : 0u;
        b.loadedMaterialCount = activeSet.valid ? activeSet.loadedFileCount : 0u;
        for (int i = 1; i < 4; ++i) {
            if (i != activeIdx && mPbrModeSets[i].valid) {
                b.otherCachedModesVramBytes += mPbrModeSets[i].vramBytes;
            }
        }
        b.totalResidentTexLabVramBytes = b.activeLatentWeightsBytes + b.decodedCacheVramBytes +
                                         b.residentNpuSlotsBytes + b.referenceRawVramBytes +
                                         b.otherCachedModesVramBytes;
    }
    return b;
}

void Scene::LogTexLabExecutionTrace() const {
    if (mPreset != ScenePreset::TextureCompressionLab) return;
    auto sanitize = [](const std::string& s) {
        std::string out;
        out.reserve(s.size());
        for (unsigned char c : s) {
            if (c == '"') out.push_back('\'');
            else if (c < 0x20u) out.push_back(' ');
            else out.push_back(static_cast<char>(c));
        }
        return out;
    };
    const char* modeId = "raw";
    switch (mActiveTexMode) {
        case TextureCompressionMode::Uncompressed: modeId = "raw"; break;
        case TextureCompressionMode::Astc4x4:      modeId = "astc4x4"; break;
        case TextureCompressionMode::Astc6x6:      modeId = "astc6x6"; break;
        case TextureCompressionMode::Astc8x8:      modeId = "astc8x8"; break;
        case TextureCompressionMode::NtcStreaming: modeId = "ntc_streaming"; break;
        case TextureCompressionMode::NtcTranscode: modeId = "ntc_transcode"; break;
        case TextureCompressionMode::NtcInline:    modeId = "ntc_inline"; break;
    }
    const auto mem = GetTexLabMemoryBreakdown();
    const auto& ntc = mNtcDecoder.GetStats();
    const bool isAnyNtc = (mActiveTexMode == TextureCompressionMode::NtcStreaming ||
                           mActiveTexMode == TextureCompressionMode::NtcTranscode ||
                           mActiveTexMode == TextureCompressionMode::NtcInline);
    const char* reqBeStr = "none";
    if (isAnyNtc) {
        if (mActiveTexMode == TextureCompressionMode::NtcInline) {
            reqBeStr = mLastNtcInlineFast32 ? "inline_fast32" : "inline_64w";
        } else {
            const char* kNames[4] = {"auto", "gpu_fp16", "npu", "gpu_fp32"};
            reqBeStr = kNames[std::clamp(ntc.requestedBackendPref, 0, 3)];
        }
    }
    const std::string actualBe = sanitize(isAnyNtc
                                              ? ntc.activeBackendName
                                              : (GetActivePbrArraySet().nativeHardwareCompressed ? "Native_HW_ASTC" : "RGBA8_Preview_Or_Raw"));
    const std::string fbReasonClean = isAnyNtc ? sanitize(ntc.fallbackReason) : std::string();
    const uint32_t res = isAnyNtc ? ntc.decodedRes : GetActivePbrArraySet().resolution;
    const uint32_t mip = isAnyNtc ? ntc.targetMip : 0u;
    const char* tierId = isAnyNtc ? NtcBitrateTierId(ntc.bitrateTier) : "none";
    const char* gfxBeStr = isAnyNtc ? rhi::BackendTypeName(ntc.graphicsBackend) : "unknown";
    const char* execStr = isAnyNtc ? NeuralExecutorId(ntc.executor) : "none";
    const char* actHwStr = isAnyNtc ? NeuralActualHardwareName(ntc.actualHardware) : "GPU";
    MNR_LOG_INFO("MNR_EXEC_TRACE feature=ntc mode=%s tier=%s gfx_backend=%s executor=%s actual_hw=%s requested_backend=%s actual_backend=\"%s\" is_hw_npu=%d is_ext_rt=%d fp16=%d fast32=%d zero_copy=%d overlapped=%d mip=%u res=%u fell_back=%d loaded_mats=%u/%u budget_mode=%d raw_ref_resident=%d post_bake_released=%d has_stage_breakdown=%d has_stage_ts=%d disk_mib=%.2f active_latents_mib=%.2f cache_vram_mib=%.2f npu_slots_mib=%.2f ref_raw_mib=%.2f total_texlab_mib=%.2f peak_tmp_mib=%.2f asset_init_ms=%.2f wall_ms=%.2f dec_ms=%.2f mip_ms=%.2f enc_ms=%.2f gpu_overlap_ms=%.2f fallback_reason=\"%s\"",
                 modeId,
                 tierId,
                 gfxBeStr,
                 execStr,
                 actHwStr,
                 reqBeStr,
                 actualBe.c_str(),
                 (isAnyNtc && ntc.usingHardwareNpu) ? 1 : 0,
                 (isAnyNtc && ntc.usingNpu) ? 1 : 0,
                 (isAnyNtc && ntc.usingFp16Compute) ? 1 : 0,
                 (isAnyNtc && ntc.usingFast32) ? 1 : 0,
                 (isAnyNtc && ntc.usingZeroCopy) ? 1 : 0,
                 (isAnyNtc && ntc.npuGpuOverlapped) ? 1 : 0,
                 mip, res,
                 (isAnyNtc && ntc.fellBackFromRequest) ? 1 : 0,
                 mem.loadedMaterialCount, mem.expectedMaterialCount,
                 mem.budgetModeActive ? 1 : 0,
                 mem.rawReferenceResident ? 1 : 0,
                 (isAnyNtc && ntc.postBakeLatentsReleased) ? 1 : 0,
                 (isAnyNtc && ntc.hasStageBreakdown) ? 1 : 0,
                 (isAnyNtc && ntc.stageTimingFromGpuTimestamps) ? 1 : 0,
                 static_cast<double>(mem.distributionDiskBytes) / (1024.0 * 1024.0),
                 static_cast<double>(mem.activeLatentWeightsBytes) / (1024.0 * 1024.0),
                 static_cast<double>(mem.decodedCacheVramBytes) / (1024.0 * 1024.0),
                 static_cast<double>(mem.residentNpuSlotsBytes) / (1024.0 * 1024.0),
                 static_cast<double>(mem.referenceRawVramBytes) / (1024.0 * 1024.0),
                 static_cast<double>(mem.totalResidentTexLabVramBytes) / (1024.0 * 1024.0),
                 static_cast<double>(mem.transientPeakVramBytes) / (1024.0 * 1024.0),
                 isAnyNtc ? ntc.assetInitMs : 0.0f,
                 isAnyNtc ? ntc.totalDecodeMs : GetActivePbrArraySet().loadTimeMs,
                 isAnyNtc ? ntc.decodeOnlyMs : -1.0f,
                 isAnyNtc ? ntc.mipGenOnlyMs : -1.0f,
                 isAnyNtc ? ntc.transcodeOnlyMs : -1.0f,
                 isAnyNtc ? ntc.overlappedGpuWorkMs : -1.0f,
                 fbReasonClean.c_str());
}

bool Scene::SwitchPbrCompressionMode(rhi::IRhiDevice& ctx,
                                     TextureCompressionMode mode,
                                     const NeuralRuntimeManager* runtimeMgr,
                                     NeuralJobScheduler* scheduler,
                                     int ntcBackendPref,
                                     int ntcTargetMip,
                                     bool allowFp16Compute,
                                     bool forceNtcRedecode,
                                     bool ntcInlineFast32,
                                     bool budgetMode,
                                     bool keepRawReference,
                                     NtcBitrateTier ntcTier) {
    if (mPreset != ScenePreset::TextureCompressionLab || mPbrLabMaterials.empty()) {
        mActiveTexMode = mode;
        return false;
    }

    mTexBudgetMode = budgetMode;
    auto freeUnusedAstcSets = [&](int keepSlot) {
        for (int i = 1; i < 4; ++i) {
            if (i != keepSlot && mPbrModeSets[i].valid) {
                DestroyPbrArraySet(ctx, mPbrModeSets[i]);
            }
        }
    };
    auto applyRawRefPolicy = [&](TextureCompressionMode activeMode) {
        if (activeMode == TextureCompressionMode::Uncompressed) return;
        if (budgetMode && !keepRawReference) {
            if (mPbrModeSets[0].valid) {
                DestroyPbrArraySet(ctx, mPbrModeSets[0]);
            }
        } else if (!budgetMode || keepRawReference) {
            EnsurePbrModeLoaded(ctx, TextureCompressionMode::Uncompressed);
        }
    };

    const bool isAnyNtc = (mode == TextureCompressionMode::NtcStreaming ||
                           mode == TextureCompressionMode::NtcTranscode ||
                           mode == TextureCompressionMode::NtcInline);
    if (isAnyNtc) {
        freeUnusedAstcSets(-1);
        auto ensureDecoderLatents = [&]() -> bool {
            if (mNtcDecoder.IsInitialized() && mNtcDecoder.HasLatentsResident() &&
                mNtcDecoder.GetBitrateTier() == ntcTier) {
                return true;
            }
            // Clear non-owning view BEFORE Initialize() destroys prior transcoded/decoded caches
            mNtcViewSet = PbrTextureArraySet{};
            std::vector<std::string> slots;
            slots.reserve(mPbrLabMaterials.size());
            for (const auto& m : mPbrLabMaterials) slots.push_back(m.slot);
            if (!mNtcDecoder.Initialize(ctx, slots, ntcTier)) {
                MNR_LOG_WARN("NtcDecoder unavailable for tier=%s (missing .mntc assets); staying on Uncompressed.",
                             NtcBitrateTierId(ntcTier));
                if (EnsurePbrModeLoaded(ctx, TextureCompressionMode::Uncompressed)) {
                    mActiveTexMode = TextureCompressionMode::Uncompressed;
                }
                return false;
            }
            return true;
        };
        const int clampedMip = std::clamp(ntcTargetMip, 0, 2);

        if (mode == TextureCompressionMode::NtcStreaming) {
            const bool needDecode = forceNtcRedecode || !mNtcDecoder.HasDecodedCache() ||
                                    (mLastNtcDecodedMode != mode) ||
                                    (mLastNtcBitrateTier != ntcTier) ||
                                    (mLastNtcBackendPref != ntcBackendPref) ||
                                    (mLastNtcTargetMip != clampedMip) ||
                                    (mLastNtcAllowFp16 != allowFp16Compute);
            if (needDecode) {
                if (!ensureDecoderLatents()) return false;
                if (!mNtcDecoder.DecodeAllMaterials(ctx, runtimeMgr, scheduler, ntcBackendPref, clampedMip, allowFp16Compute)) {
                    MNR_LOG_WARN("NTC-Streaming decode failed; falling back to Uncompressed.");
                    mNtcViewSet = PbrTextureArraySet{};
                    if (EnsurePbrModeLoaded(ctx, TextureCompressionMode::Uncompressed)) {
                        mActiveTexMode = TextureCompressionMode::Uncompressed;
                    }
                    return false;
                }
                mLastNtcBackendPref = ntcBackendPref;
                mLastNtcTargetMip = clampedMip;
                mLastNtcBitrateTier = ntcTier;
                mLastNtcAllowFp16 = allowFp16Compute;
                mLastNtcDecodedMode = mode;
            }
            applyRawRefPolicy(mode);
            const auto& st = mNtcDecoder.GetStats();
            mNtcViewSet.albedoArray = mNtcDecoder.GetAlbedoArray();
            mNtcViewSet.normalArray = mNtcDecoder.GetNormalArray();
            mNtcViewSet.ormArray = mNtcDecoder.GetOrmArray();
            mNtcViewSet.layerCount = st.materialCount;
            mNtcViewSet.loadedFileCount = st.materialCount;
            mNtcViewSet.resolution = st.decodedRes;
            mNtcViewSet.diskBytes = st.diskBytes;
            mNtcViewSet.vramBytes = st.cacheVramBytes;
            mNtcViewSet.loadTimeMs = st.totalDecodeMs;
            mNtcViewSet.nativeHardwareCompressed = false;
            mNtcViewSet.valid = mNtcDecoder.HasDecodedCache();
            mActiveTexMode = mode;
            LogTexLabExecutionTrace();
            return mNtcViewSet.valid;
        }

        if (mode == TextureCompressionMode::NtcTranscode) {
            const bool needTranscode = forceNtcRedecode || !mNtcDecoder.HasTranscodedCache() ||
                                       (mLastNtcDecodedMode != mode) ||
                                       (mLastNtcBitrateTier != ntcTier) ||
                                       (mLastNtcBackendPref != ntcBackendPref) ||
                                       (mLastNtcTargetMip != clampedMip) ||
                                       (mLastNtcAllowFp16 != allowFp16Compute);
            if (needTranscode) {
                if (!ensureDecoderLatents()) return false;
                if (!mNtcDecoder.TranscodeAllMaterials(ctx, runtimeMgr, scheduler, ntcBackendPref, clampedMip, allowFp16Compute)) {
                    MNR_LOG_WARN("NTC-Transcode failed; falling back to Uncompressed.");
                    mNtcViewSet = PbrTextureArraySet{};
                    if (EnsurePbrModeLoaded(ctx, TextureCompressionMode::Uncompressed)) {
                        mActiveTexMode = TextureCompressionMode::Uncompressed;
                    }
                    return false;
                }
                mLastNtcBackendPref = ntcBackendPref;
                mLastNtcTargetMip = clampedMip;
                mLastNtcBitrateTier = ntcTier;
                mLastNtcAllowFp16 = allowFp16Compute;
                mLastNtcDecodedMode = mode;
            }
            if (budgetMode && mNtcDecoder.HasLatentsResident()) {
                mNtcDecoder.ReleasePostBakeTransientResources(ctx);
            }
            applyRawRefPolicy(mode);
            const auto& st = mNtcDecoder.GetStats();
            mNtcViewSet.albedoArray = mNtcDecoder.GetAlbedoArray();
            mNtcViewSet.normalArray = mNtcDecoder.GetNormalArray();
            mNtcViewSet.ormArray = mNtcDecoder.GetOrmArray();
            mNtcViewSet.layerCount = st.materialCount;
            mNtcViewSet.loadedFileCount = st.materialCount;
            mNtcViewSet.resolution = st.decodedRes;
            mNtcViewSet.diskBytes = st.diskBytes;
            mNtcViewSet.vramBytes = st.cacheVramBytes;
            mNtcViewSet.loadTimeMs = st.totalDecodeMs;
            mNtcViewSet.nativeHardwareCompressed = true;
            mNtcViewSet.valid = mNtcDecoder.HasTranscodedCache();
            mActiveTexMode = mode;
            LogTexLabExecutionTrace();
            return mNtcViewSet.valid;
        }

        // Mode 3: Zero-Cache NTC-Inline (~7.17 MiB active latents+weights, no decoded texture cache, no pre-decode pass)
        const bool needInline = forceNtcRedecode || (mLastNtcDecodedMode != mode) ||
                                (mLastNtcBitrateTier != ntcTier) ||
                                (mLastNtcInlineFast32 != ntcInlineFast32) ||
                                (mLastNtcAllowFp16 != allowFp16Compute) ||
                                !mNtcDecoder.HasLatentsResident() ||
                                !mNtcDecoder.GetStats().isInlineZeroCache;
        if (needInline) {
            if (!ensureDecoderLatents()) return false;
            if (!mNtcDecoder.ActivateInlineMode(ctx, ntcInlineFast32, allowFp16Compute)) {
                mNtcViewSet = PbrTextureArraySet{};
                if (EnsurePbrModeLoaded(ctx, TextureCompressionMode::Uncompressed)) {
                    mActiveTexMode = TextureCompressionMode::Uncompressed;
                }
                return false;
            }
            mLastNtcInlineFast32 = ntcInlineFast32;
            mLastNtcBitrateTier = ntcTier;
            mLastNtcAllowFp16 = allowFp16Compute;
            mLastNtcDecodedMode = mode;
        }
        applyRawRefPolicy(mode);
        const auto& st = mNtcDecoder.GetStats();
        mNtcViewSet.albedoArray = mDummyPbrSet.albedoArray;
        mNtcViewSet.normalArray = mDummyPbrSet.normalArray;
        mNtcViewSet.ormArray = mDummyPbrSet.ormArray;
        mNtcViewSet.layerCount = st.materialCount;
        mNtcViewSet.loadedFileCount = st.materialCount;
        mNtcViewSet.resolution = st.decodedRes;
        mNtcViewSet.diskBytes = st.diskBytes;
        mNtcViewSet.vramBytes = st.activeLatentWeightsBytes;
        mNtcViewSet.loadTimeMs = st.assetInitMs;
        mNtcViewSet.nativeHardwareCompressed = false;
        mNtcViewSet.valid = true;
        mActiveTexMode = mode;
        LogTexLabExecutionTrace();
        return true;
    }

    // Switching to Raw or ASTC: release NTC decoded caches (and full decoder in Budget Mode) + unused ASTC slots
    mNtcViewSet = PbrTextureArraySet{};
    if (budgetMode) {
        mNtcDecoder.Destroy(ctx);
        mLastNtcDecodedMode = TextureCompressionMode::Uncompressed;
    } else if (mNtcDecoder.IsInitialized()) {
        mNtcDecoder.ReleaseDecodedCaches(ctx);
        mLastNtcDecodedMode = TextureCompressionMode::Uncompressed;
    }
    const int targetSlot = std::clamp(static_cast<int>(mode), 0, 3);
    freeUnusedAstcSets(targetSlot);
    if (!EnsurePbrModeLoaded(ctx, mode)) {
        return false;
    }
    applyRawRefPolicy(mode);
    mActiveTexMode = mode;
    LogTexLabExecutionTrace();
    return true;
}

bool Scene::ReloadNtcAssets(rhi::IRhiDevice& ctx,
                            const NeuralRuntimeManager* runtimeMgr,
                            NeuralJobScheduler* scheduler,
                            int ntcBackendPref,
                            int ntcTargetMip,
                            bool allowFp16Compute,
                            bool ntcInlineFast32,
                            bool budgetMode,
                            bool keepRawReference,
                            NtcBitrateTier ntcTier) {
    if (mPreset != ScenePreset::TextureCompressionLab || mPbrLabMaterials.empty()) {
        return false;
    }
    const TextureCompressionMode prevMode = mActiveTexMode;
    const bool wasNtc = (prevMode == TextureCompressionMode::NtcStreaming ||
                         prevMode == TextureCompressionMode::NtcTranscode ||
                         prevMode == TextureCompressionMode::NtcInline);
    mNtcViewSet = PbrTextureArraySet{};
    mNtcDecoder.Destroy(ctx);
    mLastNtcBackendPref = -1;
    mLastNtcTargetMip = -1;
    mLastNtcBitrateTier = NtcBitrateTier::Medium;
    mLastNtcAllowFp16 = true;
    mLastNtcInlineFast32 = false;
    mTexBudgetMode = budgetMode;
    mLastNtcDecodedMode = TextureCompressionMode::Uncompressed;
    LoadPbrLabManifest();
    if (!wasNtc) return true;
    return SwitchPbrCompressionMode(ctx, prevMode,
                                    runtimeMgr, scheduler, ntcBackendPref, ntcTargetMip,
                                    allowFp16Compute, true, ntcInlineFast32,
                                    budgetMode, keepRawReference, ntcTier);
}

uint32_t Scene::UploadMesh(rhi::IRhiDevice& ctx, const std::vector<Vertex>& verts, const std::vector<uint32_t>& indices) {
    GpuMesh mesh{};
    mesh.indexCount = static_cast<uint32_t>(indices.size());
    mesh.vertexBuffer = ctx.CreateBufferWithData(
        verts.data(), verts.size() * sizeof(Vertex), rhi::BufferUsage::Vertex, "MeshVB");
    mesh.indexBuffer = ctx.CreateBufferWithData(
        indices.data(), indices.size() * sizeof(uint32_t), rhi::BufferUsage::Index, "MeshIB");
    mMeshes.push_back(mesh);
    return static_cast<uint32_t>(mMeshes.size() - 1);
}

void Scene::LoadPreset(rhi::IRhiDevice& ctx, ScenePreset preset,
                       bool texBudgetMode,
                       TextureCompressionMode initialTexMode,
                       bool needTexCompareRef) {
    mPreset = preset;
    switch (preset) {
        case ScenePreset::SubPixelStress_NSS:
            BuildSubPixelStressScene(ctx);
            break;
        case ScenePreset::CornellBox_GI:
            BuildCornellBoxScene(ctx);
            break;
        case ScenePreset::SponzaAtrium_MultiLight:
            BuildSponzaAtriumScene(ctx);
            break;
        case ScenePreset::MaterialGallery_NTC:
            BuildMaterialGalleryScene(ctx);
            break;
        case ScenePreset::TextureCompressionLab: {
            const bool preloadRaw = !texBudgetMode ||
                                    (initialTexMode == TextureCompressionMode::Uncompressed) ||
                                    needTexCompareRef;
            BuildTextureCompressionLabScene(ctx, texBudgetMode, preloadRaw);
            break;
        }
        case ScenePreset::DynamicGiLab:
            BuildDynamicGiLabScene(ctx);
            break;
        case ScenePreset::CustomGltf:
        default:
            mPreset = ScenePreset::SubPixelStress_NSS;
            BuildSubPixelStressScene(ctx);
            break;
    }
}

void Scene::BuildSubPixelStressScene(rhi::IRhiDevice& ctx) {
    Destroy(ctx);
    mSceneName = "SubPixelStress_NSS";
    mLightingProfile = 0.0f;
    CreateDefaultTextures(ctx);

    std::vector<Vertex> v;
    std::vector<uint32_t> idx;
    MakeBox(v, idx, 16.0f, 0.2f, 16.0f, 8.0f);
    uint32_t floorMesh = UploadMesh(ctx, v, idx);

    v.clear(); idx.clear();
    MakeBox(v, idx, 1.0f, 1.0f, 1.0f, 1.0f);
    uint32_t boxMesh = UploadMesh(ctx, v, idx);

    v.clear(); idx.clear();
    MakeSphere(v, idx, 0.48f, 28, 40);
    uint32_t sphereMesh = UploadMesh(ctx, v, idx);

    v.clear(); idx.clear();
    MakeTorus(v, idx, 0.88f, 0.26f, 56, 28);
    uint32_t torusMesh = UploadMesh(ctx, v, idx);

    // 1. Grazing high-frequency checkerboard floor
    {
        SceneObject o{};
        o.meshIndex = floorMesh;
        o.basePos = {0.0f, -0.1f, 0.0f};
        o.material = {{0.92f, 0.93f, 0.95f, 1.0f}, 0.35f, 0.05f, 0.0f, 1};
        mObjects.push_back(o);
    }

    // 2. Back wall + giant centered Optical Siemens Star Resolution Target (gold standard NSS test!)
    {
        SceneObject backWall{};
        backWall.meshIndex = boxMesh;
        backWall.basePos = {0.0f, 2.7f, -5.0f};
        backWall.scale = {11.6f, 5.6f, 0.25f};
        backWall.material = {{0.82f, 0.84f, 0.88f, 1.0f}, 0.78f, 0.0f, 0.0f, 1};
        mObjects.push_back(backWall);

        SceneObject siemensBoard{};
        siemensBoard.meshIndex = boxMesh;
        siemensBoard.basePos = {0.0f, 2.65f, -4.82f};
        siemensBoard.scale = {3.8f, 3.8f, 0.08f};
        siemensBoard.material = {{1.0f, 1.0f, 1.0f, 1.0f}, 0.65f, 0.0f, 0.0f, 3}; // Tex_SiemensStar
        mObjects.push_back(siemensBoard);

        // Two flanking high-frequency stripe resolution boards
        for (int side : {-1, 1}) {
            SceneObject panel{};
            panel.meshIndex = boxMesh;
            panel.basePos = {side * 3.85f, 2.45f, -4.82f};
            panel.scale = {2.4f, 3.2f, 0.08f};
            panel.material = {{0.95f, 0.95f, 0.95f, 1.0f}, 0.55f, 0.0f, 0.0f, 2}; // Tex_DiagonalStripes
            mObjects.push_back(panel);
        }

        SceneObject leftWall{};
        leftWall.meshIndex = boxMesh;
        leftWall.basePos = {-5.7f, 2.7f, -0.8f};
        leftWall.scale = {0.25f, 5.6f, 8.6f};
        leftWall.material = {{0.82f, 0.22f, 0.18f, 1.0f}, 0.78f, 0.0f, 0.0f, 0};
        mObjects.push_back(leftWall);

        SceneObject rightWall{};
        rightWall.meshIndex = boxMesh;
        rightWall.basePos = {5.7f, 2.7f, -0.8f};
        rightWall.scale = {0.25f, 5.6f, 8.6f};
        rightWall.material = {{0.16f, 0.70f, 0.36f, 1.0f}, 0.78f, 0.0f, 0.0f, 0};
        mObjects.push_back(rightWall);
    }

    // 3. Dense sub-pixel vertical & diagonal wire fence bars (extreme sub-pixel AA / NSS reconstruction test)
    for (int i = 0; i < 13; ++i) {
        SceneObject bar{};
        bar.meshIndex = boxMesh;
        bar.basePos = {-4.2f + i * 0.7f, 1.9f, -3.2f};
        bar.scale = {0.045f, 3.8f, 0.045f};
        bar.material = {{0.94f, 0.88f, 0.70f, 1.0f}, 0.22f, 0.88f, 0.0f, 0};
        mObjects.push_back(bar);
    }
    for (int i = 0; i < 5; ++i) {
        SceneObject wire{};
        wire.meshIndex = boxMesh;
        wire.basePos = {0.0f, 0.75f + i * 0.65f, -3.15f};
        wire.scale = {8.6f, 0.035f, 0.035f};
        wire.material = {{0.90f, 0.92f, 0.96f, 1.0f}, 0.20f, 0.90f, 0.0f, 0};
        mObjects.push_back(wire);
    }

    // 4. Hero rotating striped metallic Torus & striped pedestal
    {
        SceneObject hero{};
        hero.meshIndex = torusMesh;
        hero.basePos = {0.0f, 1.65f, 0.3f};
        hero.material = {{0.98f, 0.84f, 0.48f, 1.0f}, 0.20f, 0.85f, 0.0f, 2};
        hero.animated = true;
        hero.spinSpeed = 0.8f;
        mObjects.push_back(hero);

        SceneObject ped{};
        ped.meshIndex = boxMesh;
        ped.basePos = {0.0f, 0.3f, 0.3f};
        ped.scale = {1.5f, 0.6f, 1.5f};
        ped.material = {{0.90f, 0.90f, 0.92f, 1.0f}, 0.40f, 0.15f, 0.0f, 2};
        mObjects.push_back(ped);
    }

    // 5. Foreground PBR spheres + orbiting disocclusion test spheres
    for (int i = 0; i < 5; ++i) {
        float t = static_cast<float>(i) / 4.0f;
        SceneObject s{};
        s.meshIndex = sphereMesh;
        s.basePos = {-2.8f + i * 1.4f, 0.52f, 2.2f};
        s.material = {{0.92f - 0.45f * t, 0.48f + 0.32f * t, 0.92f, 1.0f}, 0.12f + 0.76f * t, (i % 2 == 0) ? 0.92f : 0.05f, 0.0f, 0};
        mObjects.push_back(s);
    }

    for (int i = 0; i < 2; ++i) {
        SceneObject orb{};
        orb.meshIndex = sphereMesh;
        orb.basePos = {0.0f, 1.6f + 0.45f * i, 0.2f};
        orb.scale = glm::vec3(0.58f);
        orb.material = (i == 0)
                           ? PbrMaterial{{0.15f, 0.82f, 0.98f, 1.0f}, 0.18f, 0.2f, 0.25f, 0}
                           : PbrMaterial{{0.98f, 0.34f, 0.64f, 1.0f}, 0.22f, 0.7f, 0.20f, 2};
        orb.animated = true;
        orb.orbitRadius = 2.35f + 0.4f * i;
        orb.orbitSpeed = (i == 0) ? 1.05f : -0.80f;
        orb.orbitPhase = i * kPi;
        orb.spinSpeed = 1.3f;
        mObjects.push_back(orb);
    }

    // 6. Translucent tinted glass barrier in front of thin grates (classic TAA / NSS translucency test!)
    {
        SceneObject glass{};
        glass.meshIndex = boxMesh;
        glass.basePos = {-2.15f, 1.55f, -1.6f};
        glass.scale = {2.1f, 2.7f, 0.05f};
        glass.rotationEulerDeg = {0.0f, 12.0f, 0.0f};
        glass.material = {{0.28f, 0.78f, 0.96f, 0.28f}, 0.08f, 0.0f, 0.05f, 0};
        mObjects.push_back(glass);
    }

    mCameraTarget = {0.0f, 1.75f, -0.8f};
    mCameraDistance = 7.4f;
    mCameraYawDeg = 14.0f;
    mCameraPitchDeg = 12.0f;
    mElapsedTime = 0.0f;
    UpdateTransforms(false);
    for (auto& o : mObjects) o.prevModel = o.model;
    MNR_LOG_INFO("Loaded scene preset: %s (%zu objects)", mSceneName.c_str(), mObjects.size());
}

void Scene::BuildCornellBoxScene(rhi::IRhiDevice& ctx) {
    Destroy(ctx);
    mSceneName = "CornellBox_GI";
    mLightingProfile = 1.0f; // Indoor GI profile (ceiling area light + deep corners for NRC/GI research)
    CreateDefaultTextures(ctx);

    std::vector<Vertex> v;
    std::vector<uint32_t> idx;
    MakeSphere(v, idx, 0.5f, 32, 48);
    uint32_t dynSphereMesh = UploadMesh(ctx, v, idx);

    const float S = 5.4f; // Classic 5.4m Cornell Box interior
    const float H = 5.2f;
    const float T = 0.2f;

    const PbrMaterial matteWhite{{0.84f, 0.83f, 0.80f, 1.0f}, 0.90f, 0.0f, 0.0f, 0};
    const PbrMaterial matteRed  {{0.78f, 0.14f, 0.12f, 1.0f}, 0.90f, 0.0f, 0.0f, 0};
    const PbrMaterial matteGreen{{0.14f, 0.65f, 0.22f, 1.0f}, 0.90f, 0.0f, 0.0f, 0};
    const PbrMaterial areaLight {{1.00f, 0.95f, 0.86f, 1.0f}, 0.50f, 0.0f, 4.5f, 0};
    const PbrMaterial chromeMat {{0.95f, 0.96f, 0.98f, 1.0f}, 0.07f, 0.98f, 0.0f, 0};

    // 1. Register all static GI geometry & pack non-overlapping Lightmap UV2 Atlas (128x128)
    struct StaticBoxDef {
        glm::vec3 pos, scl, rotDeg;
        PbrMaterial mat;
        glm::vec3 giAlbedo, giEmissive;
        bool isEmitter;
        bool vis[6];
    };
    const StaticBoxDef staticBoxes[] = {
        {{0.0f, -T * 0.5f, 0.0f},     {S + T * 2, T, S + T}, {0, 0, 0},     matteWhite, {0.84f, 0.83f, 0.80f}, {0,0,0}, false, {false, false, false, false, true,  false}}, // Floor (+Y)
        {{0.0f, H + T * 0.5f, 0.0f},  {S + T * 2, T, S + T}, {0, 0, 0},     matteWhite, {0.84f, 0.83f, 0.80f}, {0,0,0}, false, {false, false, false, false, false, true }}, // Ceiling (-Y)
        {{0.0f, H * 0.5f, -S * 0.5f}, {S + T * 2, H, T},     {0, 0, 0},     matteWhite, {0.84f, 0.83f, 0.80f}, {0,0,0}, false, {true,  false, false, false, false, false}}, // Back (+Z)
        {{-S * 0.5f, H * 0.5f, 0.0f}, {T, H, S},             {0, 0, 0},     matteRed,   {0.78f, 0.14f, 0.12f}, {0,0,0}, false, {false, false, true,  false, false, false}}, // Left Red (+X)
        {{ S * 0.5f, H * 0.5f, 0.0f}, {T, H, S},             {0, 0, 0},     matteGreen, {0.14f, 0.65f, 0.22f}, {0,0,0}, false, {false, false, false, true,  false, false}}, // Right Green (-X)
        {{0.0f, H - 0.04f, -0.1f},    {1.7f, 0.08f, 1.5f},   {0, 0, 0},     areaLight,  {1.00f, 0.95f, 0.86f}, {22.0f, 20.8f, 18.6f}, true, {false, false, false, false, false, true }}, // Ceiling Light (-Y)
        {{-0.95f, 1.65f, -0.85f},     {1.55f, 3.30f, 1.55f}, {0,  19.0f, 0},matteWhite, {0.84f, 0.83f, 0.80f}, {0,0,0}, false, {true,  true,  true,  true,  true,  false}}, // Tall Block
        {{ 0.95f, 0.82f,  0.65f},     {1.55f, 1.64f, 1.55f}, {0, -21.0f, 0},matteWhite, {0.84f, 0.83f, 0.80f}, {0,0,0}, false, {true,  true,  true,  true,  true,  false}}, // Short Block
    };

    mGiPrimitives.clear();
    for (const auto& b : staticBoxes) {
        GiPrimitiveLayout gp{};
        gp.kind = GiPrimitiveLayout::Kind::Obb;
        gp.center = b.pos;
        gp.scale = b.scl;
        gp.yawDeg = b.rotDeg.y;
        gp.albedo = b.giAlbedo;
        gp.emissive = b.giEmissive;
        gp.isEmitter = b.isEmitter;
        for (int f = 0; f < 6; ++f) gp.visibleFaces[f] = b.vis[f];
        mGiPrimitives.push_back(gp);
    }
    // Opaque metallic sphere on Short Block
    {
        GiPrimitiveLayout gp{};
        gp.kind = GiPrimitiveLayout::Kind::Sphere;
        gp.center = {0.95f, 1.64f + 0.58f, 0.65f};
        gp.radius = 0.58f;
        gp.albedo = {0.75f, 0.76f, 0.78f};
        mGiPrimitives.push_back(gp);
    }

    mLightmapAtlasRes = 128;
    float tpm = LightmapAtlasPacker::Pack(mGiPrimitives, mLightmapAtlasRes, 2);

    // 2. Upload UV2-baked static meshes
    uint32_t primIdx = 0;
    for (const auto& b : staticBoxes) {
        v.clear(); idx.clear();
        MakeBox(v, idx, 1.0f, 1.0f, 1.0f, 1.0f, mGiPrimitives[primIdx++].charts);
        SceneObject o{};
        o.meshIndex = UploadMesh(ctx, v, idx);
        o.basePos = b.pos;
        o.scale = b.scl;
        o.rotationEulerDeg = b.rotDeg;
        o.material = b.mat;
        mObjects.push_back(o);
    }
    // Chrome mirror sphere on Short Block (UV2-baked!)
    {
        v.clear(); idx.clear();
        MakeSphere(v, idx, 0.5f, 32, 48, &mGiPrimitives[primIdx++].charts[0]);
        SceneObject mirror{};
        mirror.meshIndex = UploadMesh(ctx, v, idx);
        mirror.basePos = {0.95f, 1.64f + 0.58f, 0.65f};
        mirror.scale = glm::vec3(1.16f);
        mirror.material = chromeMat;
        mObjects.push_back(mirror);
    }

    // Translucent glass sphere on floor (Forward TranslucentPass, no opaque GI bake!)
    {
        SceneObject glassSphere{};
        glassSphere.meshIndex = dynSphereMesh;
        glassSphere.basePos = {-1.25f, 0.60f, 1.25f};
        glassSphere.scale = glm::vec3(1.2f);
        glassSphere.material = {{0.76f, 0.94f, 1.0f, 0.28f}, 0.06f, 0.0f, 0.0f, 0};
        mObjects.push_back(glassSphere);
    }

    // Dynamic floating GI probe orb (uv2 = (-1,-1) -> automatic 3D Volumetric Probe fallback!)
    {
        SceneObject orb{};
        orb.meshIndex = dynSphereMesh;
        orb.basePos = {0.0f, 3.4f, 0.0f};
        orb.scale = glm::vec3(0.32f);
        orb.material = {{1.0f, 0.88f, 0.62f, 1.0f}, 0.25f, 0.1f, 2.2f, 0};
        orb.animated = true;
        orb.orbitRadius = 1.25f;
        orb.orbitSpeed = 0.75f;
        mObjects.push_back(orb);
    }

    mCameraTarget = {0.0f, 2.45f, -0.2f};
    mCameraDistance = 7.4f;
    mCameraYawDeg = 0.0f;
    mCameraPitchDeg = 2.0f;
    mElapsedTime = 0.0f;
    UpdateTransforms(false);
    for (auto& o : mObjects) o.prevModel = o.model;
    MNR_LOG_INFO("Loaded scene preset: %s (%zu objects, UV2 Lightmap Atlas %ux%u @ %.1f texels/m)",
                 mSceneName.c_str(), mObjects.size(), mLightmapAtlasRes, mLightmapAtlasRes, tpm);
}

void Scene::BuildSponzaAtriumScene(rhi::IRhiDevice& ctx) {
    Destroy(ctx);
    mSceneName = "SponzaAtrium_MultiLight";
    mLightingProfile = 2.0f; // Atrium directional sun + warm corridor bounce
    CreateDefaultTextures(ctx);

    std::vector<Vertex> v;
    std::vector<uint32_t> idx;
    MakeBox(v, idx, 1.0f, 1.0f, 1.0f, 1.0f);
    uint32_t dynBoxMesh = UploadMesh(ctx, v, idx);

    v.clear(); idx.clear();
    MakeSphere(v, idx, 0.32f, 24, 32);
    uint32_t dynSphereMesh = UploadMesh(ctx, v, idx);

    v.clear(); idx.clear();
    MakeTorus(v, idx, 0.72f, 0.18f, 44, 20);
    uint32_t torusMesh = UploadMesh(ctx, v, idx);

    const PbrMaterial limestone{{0.94f, 0.90f, 0.84f, 1.0f}, 0.76f, 0.0f, 0.0f, 4}; // Tex_StoneBrick
    const PbrMaterial darkStone{{0.72f, 0.68f, 0.62f, 1.0f}, 0.82f, 0.0f, 0.0f, 4};
    const PbrMaterial trimStone{{0.98f, 0.95f, 0.88f, 1.0f}, 0.62f, 0.0f, 0.0f, 0};
    const PbrMaterial bannerRed{{0.82f, 0.18f, 0.16f, 1.0f}, 0.82f, 0.0f, 0.0f, 5}; // Tex_WovenBanner
    const PbrMaterial bannerBlue{{0.18f, 0.34f, 0.76f, 1.0f}, 0.82f, 0.0f, 0.0f, 5};
    const PbrMaterial bannerGreen{{0.18f, 0.56f, 0.32f, 1.0f}, 0.82f, 0.0f, 0.0f, 5};
    const PbrMaterial siemensMat{{1.0f, 1.0f, 1.0f, 1.0f}, 0.60f, 0.0f, 0.0f, 3};   // Tex_SiemensStar
    const PbrMaterial lanternMat{{1.0f, 0.82f, 0.42f, 1.0f}, 0.20f, 0.1f, 3.8f, 0};

    const glm::vec3 albLimestone{0.86f, 0.80f, 0.71f};
    const glm::vec3 albDarkStone{0.64f, 0.59f, 0.52f};
    const glm::vec3 albTrimStone{0.94f, 0.90f, 0.83f};
    const glm::vec3 albBannerRed{0.82f, 0.22f, 0.18f};
    const glm::vec3 albBannerBlue{0.20f, 0.36f, 0.76f};
    const glm::vec3 albBannerGreen{0.20f, 0.58f, 0.34f};
    const glm::vec3 albSiemens{0.58f, 0.58f, 0.58f};

    struct StaticPartDef {
        GiPrimitiveLayout::Kind kind;
        glm::vec3 pos;
        glm::vec3 meshDims; // Geometry baked dimensions
        glm::vec3 objScale; // SceneObject scale
        float uvScale;
        float cylR, cylH;
        PbrMaterial mat;
        glm::vec3 giAlbedo;
        bool vis[6];
    };
    std::vector<StaticPartDef> staticParts;
    staticParts.reserve(100);

    auto addStaticBox = [&](glm::vec3 pos, glm::vec3 scl, PbrMaterial mat, glm::vec3 giAlb,
                            std::initializer_list<bool> visList = {true, true, true, true, true, true},
                            glm::vec3 bakedDims = {1.0f, 1.0f, 1.0f}, float uvScale = 1.0f) {
        StaticPartDef d{};
        d.kind = GiPrimitiveLayout::Kind::Obb;
        d.pos = pos;
        d.meshDims = bakedDims;
        d.objScale = scl;
        d.uvScale = uvScale;
        d.mat = mat;
        d.giAlbedo = giAlb;
        int i = 0;
        for (bool b : visList) { if (i < 6) d.vis[i++] = b; }
        staticParts.push_back(d);
    };
    auto addStaticCyl = [&](glm::vec3 pos, glm::vec3 scl, float baseR, float baseH, PbrMaterial mat, glm::vec3 giAlb) {
        StaticPartDef d{};
        d.kind = GiPrimitiveLayout::Kind::Cylinder;
        d.pos = pos;
        d.objScale = scl;
        d.cylR = baseR;
        d.cylH = baseH;
        d.mat = mat;
        d.giAlbedo = giAlb;
        for (int i = 0; i < 6; ++i) d.vis[i] = (i == 0);
        staticParts.push_back(d);
    };

    // Courtyard stone floor (+Y only)
    addStaticBox({0.0f, -0.125f, 0.0f}, {1.0f, 1.0f, 1.0f}, limestone, albLimestone,
                 {false, false, false, false, true, false}, {18.0f, 0.25f, 11.0f}, 6.0f);

    // Outer enclosure walls split cleanly at 2nd-floor gallery slab (slab spans y in [3.49, 3.91])
    // and colonnade lines (z = ±3.05): 100% watertight & physically isolates 1F sunlit bounce from 2F shaded corridors!
    // East wall (-X inner face): Center Nave (unbroken) + 4 Corridor End Panels (N/S x 1F/2F)
    addStaticBox({ 9.0f, 4.20f,  0.00f}, {0.5f, 8.40f, 6.10f}, limestone, albLimestone, {false, false, false, true, false, false});
    addStaticBox({ 9.0f, 1.75f, -4.325f},{0.5f, 3.50f, 2.55f}, limestone, albLimestone, {false, false, false, true, false, false});
    addStaticBox({ 9.0f, 6.15f, -4.325f},{0.5f, 4.50f, 2.55f}, limestone, albLimestone, {false, false, false, true, false, false});
    addStaticBox({ 9.0f, 1.75f,  4.325f},{0.5f, 3.50f, 2.55f}, limestone, albLimestone, {false, false, false, true, false, false});
    addStaticBox({ 9.0f, 6.15f,  4.325f},{0.5f, 4.50f, 2.55f}, limestone, albLimestone, {false, false, false, true, false, false});

    // West wall (+X inner face): Center Nave (unbroken) + 4 Corridor End Panels (N/S x 1F/2F)
    addStaticBox({-9.0f, 4.20f,  0.00f}, {0.5f, 8.40f, 6.10f}, limestone, albLimestone, {false, false, true, false, false, false});
    addStaticBox({-9.0f, 1.75f, -4.325f},{0.5f, 3.50f, 2.55f}, limestone, albLimestone, {false, false, true, false, false, false});
    addStaticBox({-9.0f, 6.15f, -4.325f},{0.5f, 4.50f, 2.55f}, limestone, albLimestone, {false, false, true, false, false, false});
    addStaticBox({-9.0f, 1.75f,  4.325f},{0.5f, 3.50f, 2.55f}, limestone, albLimestone, {false, false, true, false, false, false});
    addStaticBox({-9.0f, 6.15f,  4.325f},{0.5f, 4.50f, 2.55f}, limestone, albLimestone, {false, false, true, false, false, false});

    // North & South aisle back walls split cleanly at gallery slab (1F: 0..3.50, 2F: 3.90..8.40)
    addStaticBox({ 0.0f, 1.75f, -5.5f}, {18.2f, 3.50f, 0.4f}, darkStone, albDarkStone, {true,  false, false, false, false, false}); // North 1F (+Z)
    addStaticBox({ 0.0f, 6.15f, -5.5f}, {18.2f, 4.50f, 0.4f}, darkStone, albDarkStone, {true,  false, false, false, false, false}); // North 2F (+Z)
    addStaticBox({ 0.0f, 1.75f,  5.5f}, {18.2f, 3.50f, 0.4f}, darkStone, albDarkStone, {false, true,  false, false, false, false}); // South 1F (-Z)
    addStaticBox({ 0.0f, 6.15f,  5.5f}, {18.2f, 4.50f, 0.4f}, darkStone, albDarkStone, {false, true,  false, false, false, false}); // South 2F (-Z)

    // Two-story colonnade bays on North (z=-3.1) and South (z=+3.1)
    for (int side : {-1, 1}) {
        float colZ = side * 3.1f;
        float aisleZ = side * 4.3f;

        // Second floor gallery slab, parapet railing, roof overhang
        addStaticBox({0.0f, 3.7f, aisleZ}, {17.6f, 0.42f, 2.5f}, limestone, albLimestone, {true, true, false, false, true, true});
        addStaticBox({0.0f, 4.35f, colZ},  {17.4f, 0.90f, 0.28f}, trimStone, albTrimStone, {true, true, false, false, true, false});
        addStaticBox({0.0f, 7.65f, aisleZ},{17.8f, 0.55f, 2.8f}, darkStone, albDarkStone, {true, true, false, false, false, true});

        // 6 ground columns + 6 upper columns + capitals + arch lintels + banners
        for (int i = 0; i < 6; ++i) {
            float x = -6.5f + i * 2.6f;
            addStaticBox({x, 0.22f, colZ}, {0.88f, 0.44f, 0.88f}, trimStone, albTrimStone, {true, true, true, true, true, false});
            addStaticCyl({x, 1.95f, colZ}, {1.0f, 1.0f, 1.0f}, 0.34f, 3.4f, limestone, albLimestone);
            addStaticBox({x, 3.55f, colZ}, {0.92f, 0.30f, 0.92f}, trimStone, albTrimStone, {true, true, true, true, true, true});

            addStaticCyl({x, 5.85f, colZ}, {0.85f, 0.92f, 0.85f}, 0.34f, 3.4f, limestone, albLimestone);
            addStaticBox({x, 7.35f, colZ}, {0.86f, 0.28f, 0.86f}, trimStone, albTrimStone, {true, true, true, true, true, true});

            if (i < 5) {
                float bx = x + 1.3f;
                const PbrMaterial& bMat = (i % 3 == 0) ? bannerRed : ((i % 3 == 1) ? bannerBlue : bannerGreen);
                const glm::vec3& bAlb = (i % 3 == 0) ? albBannerRed : ((i % 3 == 1) ? albBannerBlue : albBannerGreen);
                addStaticBox({bx, 2.45f, side * 2.88f}, {1.15f, 3.05f, 0.05f}, bMat, bAlb, {true, true, false, false, false, false});
                addStaticBox({bx, 3.45f, colZ}, {1.75f, 0.45f, 0.45f}, trimStone, albTrimStone, {true, true, false, false, true, true});
            }
        }
    }

    // End-wall Siemens Star resolution shrine + Pedestal on East wall
    addStaticBox({8.62f, 3.2f, 0.0f}, {0.16f, 3.4f, 3.4f}, siemensMat, albSiemens, {true, true, false, true, true, true});
    addStaticBox({6.8f,  0.45f, 0.0f}, {1.8f, 0.9f, 1.8f}, trimStone, albTrimStone, {true, true, true, true, true, false});

    // 4 Corridor lantern pedestals (static UV2!)
    for (int i = 0; i < 4; ++i) {
        float lx = -4.0f + i * 2.8f;
        float lz = (i % 2 == 0) ? -2.4f : 2.4f;
        addStaticBox({lx, 0.65f, lz}, {0.42f, 1.3f, 0.42f}, darkStone, albDarkStone, {true, true, true, true, true, false});
    }

    // Pack all static Sponza charts into a clean non-overlapping 256x256 UV2 Lightmap Atlas!
    mGiPrimitives.clear();
    mGiPrimitives.reserve(staticParts.size() + 4);
    for (const auto& d : staticParts) {
        GiPrimitiveLayout gp{};
        gp.kind = d.kind;
        gp.center = d.pos;
        gp.albedo = d.giAlbedo;
        if (d.kind == GiPrimitiveLayout::Kind::Obb) {
            gp.scale = d.meshDims * d.objScale;
            for (int f = 0; f < 6; ++f) gp.visibleFaces[f] = d.vis[f];
        } else {
            gp.radius = d.cylR * d.objScale.x;
            gp.height = d.cylH * d.objScale.y;
            gp.visibleFaces[0] = true;
            for (int f = 1; f < 6; ++f) gp.visibleFaces[f] = false;
        }
        mGiPrimitives.push_back(gp);
    }

    mLightmapAtlasRes = 256;
    float tpm = LightmapAtlasPacker::Pack(mGiPrimitives, mLightmapAtlasRes, 2);

    // Append 4 emissive lantern spheres to mGiPrimitives AFTER packing (emitters only, no UV2 needed)
    for (int i = 0; i < 4; ++i) {
        float lx = -4.0f + i * 2.8f;
        float lz = (i % 2 == 0) ? -2.4f : 2.4f;
        GiPrimitiveLayout lp{};
        lp.kind = GiPrimitiveLayout::Kind::Sphere;
        lp.center = {lx, 1.55f, lz};
        lp.radius = 0.21f;
        lp.albedo = {1.0f, 0.82f, 0.42f};
        lp.emissive = {2.6f, 1.4f, 0.55f};
        lp.isEmitter = true;
        for (int f = 0; f < 6; ++f) lp.visibleFaces[f] = false;
        mGiPrimitives.push_back(lp);
    }

    // Upload UV2-baked static meshes
    for (size_t i = 0; i < staticParts.size(); ++i) {
        const auto& d = staticParts[i];
        v.clear(); idx.clear();
        if (d.kind == GiPrimitiveLayout::Kind::Obb) {
            MakeBox(v, idx, d.meshDims.x, d.meshDims.y, d.meshDims.z, d.uvScale, mGiPrimitives[i].charts);
        } else {
            MakeCylinder(v, idx, d.cylR, d.cylH, 24, &mGiPrimitives[i].charts[0]);
        }
        SceneObject o{};
        o.meshIndex = UploadMesh(ctx, v, idx);
        o.basePos = d.pos;
        o.scale = d.objScale;
        o.material = d.mat;
        mObjects.push_back(o);
    }

    auto addDynPart = [&](uint32_t mesh, glm::vec3 pos, glm::vec3 scl, PbrMaterial mat) {
        SceneObject o{};
        o.meshIndex = mesh;
        o.basePos = pos;
        o.scale = scl;
        o.material = mat;
        mObjects.push_back(o);
    };

    // 4 Emissive corridor lantern bulbs
    for (int i = 0; i < 4; ++i) {
        float lx = -4.0f + i * 2.8f;
        float lz = (i % 2 == 0) ? -2.4f : 2.4f;
        addDynPart(dynSphereMesh, {lx, 1.55f, lz}, {0.65f, 0.65f, 0.65f}, lanternMat);
    }

    // Central animated gilded chandelier/astrolabe (dynamic -> automatic 3D Volumetric Probe fallback!)
    {
        SceneObject astrolabe{};
        astrolabe.meshIndex = torusMesh;
        astrolabe.basePos = {1.5f, 2.2f, 0.0f};
        astrolabe.material = {{0.96f, 0.78f, 0.36f, 1.0f}, 0.18f, 0.92f, 0.0f, 0};
        astrolabe.animated = true;
        astrolabe.spinSpeed = 0.75f;
        mObjects.push_back(astrolabe);
    }

    // Translucent stained-glass arch partitions across two nave bays
    addDynPart(dynBoxMesh, { 4.2f, 2.0f, -1.75f}, {0.06f, 3.2f, 2.2f}, {{0.95f, 0.58f, 0.22f, 0.30f}, 0.10f, 0.0f, 0.12f, 0});
    addDynPart(dynBoxMesh, { 4.2f, 2.0f,  1.75f}, {0.06f, 3.2f, 2.2f}, {{0.24f, 0.72f, 0.96f, 0.30f}, 0.10f, 0.0f, 0.12f, 0});

    // Gliding motion-vector lantern orb down the nave (dynamic -> 3D Volumetric Probe fallback!)
    {
        SceneObject orb{};
        orb.meshIndex = dynSphereMesh;
        orb.basePos = {0.0f, 1.75f, 0.0f};
        orb.scale = glm::vec3(0.85f);
        orb.material = {{0.25f, 0.85f, 1.0f, 1.0f}, 0.15f, 0.2f, 1.8f, 0};
        orb.animated = true;
        orb.orbitRadius = 2.6f;
        orb.orbitSpeed = 0.9f;
        mObjects.push_back(orb);
    }

    mCameraTarget = {2.2f, 2.35f, 0.0f};
    mCameraDistance = 8.4f;
    mCameraYawDeg = -84.0f; // Looking straight down the Sponza colonnade nave toward +X!
    mCameraPitchDeg = 6.0f;
    mElapsedTime = 0.0f;
    UpdateTransforms(false);
    for (auto& o : mObjects) o.prevModel = o.model;
    MNR_LOG_INFO("Loaded scene preset: %s (%zu objects, UV2 Lightmap Atlas %ux%u @ %.1f texels/m)",
                 mSceneName.c_str(), mObjects.size(), mLightmapAtlasRes, mLightmapAtlasRes, tpm);
}

void Scene::BuildMaterialGalleryScene(rhi::IRhiDevice& ctx) {
    Destroy(ctx);
    mSceneName = "MaterialGallery_NTC";
    mLightingProfile = 0.0f;
    CreateDefaultTextures(ctx);

    std::vector<Vertex> v;
    std::vector<uint32_t> idx;
    MakeBox(v, idx, 18.0f, 0.2f, 14.0f, 7.0f);
    uint32_t floorMesh = UploadMesh(ctx, v, idx);

    v.clear(); idx.clear();
    MakeBox(v, idx, 1.0f, 1.0f, 1.0f, 1.0f);
    uint32_t boxMesh = UploadMesh(ctx, v, idx);

    v.clear(); idx.clear();
    MakeSphere(v, idx, 0.44f, 32, 48);
    uint32_t sphereMesh = UploadMesh(ctx, v, idx);

    v.clear(); idx.clear();
    MakeTorus(v, idx, 0.65f, 0.22f, 48, 24);
    uint32_t torusMesh = UploadMesh(ctx, v, idx);

    // Studio floor
    {
        SceneObject fl{};
        fl.meshIndex = floorMesh;
        fl.basePos = {0.0f, -0.1f, 0.0f};
        fl.material = {{0.76f, 0.78f, 0.82f, 1.0f}, 0.45f, 0.05f, 0.0f, 1};
        mObjects.push_back(fl);
    }

    // 5x5 Roughness (X) x Metallic (Y) Classic PBR Calibration Matrix (ShaderBall/Substance benchmark!)
    for (int row = 0; row < 5; ++row) {
        float metallic = static_cast<float>(row) / 4.0f;
        for (int col = 0; col < 5; ++col) {
            float roughness = 0.06f + 0.90f * (static_cast<float>(col) / 4.0f);
            SceneObject s{};
            s.meshIndex = sphereMesh;
            s.basePos = {-2.6f + col * 1.3f, 0.65f + row * 1.15f, 0.6f};
            s.material = {{0.92f, 0.72f, 0.42f, 1.0f}, roughness, metallic, 0.0f, 0};
            mObjects.push_back(s);
        }
    }

    // 5 High-Frequency Texture Swatch Panels behind the sphere grid (NTC Neural Texture Compression benchmark!)
    const uint32_t swatchTextures[5] = {1, 2, 3, 4, 5};
    const glm::vec4 swatchTints[5] = {
        {1.0f, 1.0f, 1.0f, 1.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
        {1.0f, 0.96f, 0.90f, 1.0f},
        {0.86f, 0.24f, 0.22f, 1.0f}
    };
    for (int i = 0; i < 5; ++i) {
        SceneObject swatch{};
        swatch.meshIndex = boxMesh;
        swatch.basePos = {-5.4f + i * 2.7f, 2.6f, -3.2f};
        swatch.scale = {2.35f, 3.6f, 0.18f};
        swatch.material = {swatchTints[i], 0.45f, 0.05f, 0.0f, swatchTextures[i]};
        mObjects.push_back(swatch);
    }

    // Two rotating textured hero toruses on left/right pedestals
    for (int side : {-1, 1}) {
        SceneObject t{};
        t.meshIndex = torusMesh;
        t.basePos = {side * 4.6f, 1.55f, 1.4f};
        t.material = (side < 0)
                         ? PbrMaterial{{0.95f, 0.95f, 0.98f, 1.0f}, 0.16f, 0.95f, 0.0f, 2}
                         : PbrMaterial{{0.95f, 0.92f, 0.88f, 1.0f}, 0.48f, 0.10f, 0.0f, 5};
        t.animated = true;
        t.spinSpeed = side * 0.65f;
        mObjects.push_back(t);
    }

    // Three translucent glass material showcase panes (Clear, Frosted Cyan, Warm Amber)
    const glm::vec4 glassCols[3] = {
        {0.85f, 0.94f, 1.00f, 0.22f},
        {0.25f, 0.82f, 0.96f, 0.36f},
        {0.98f, 0.62f, 0.24f, 0.42f}
    };
    const float glassRough[3] = {0.05f, 0.22f, 0.12f};
    for (int i = 0; i < 3; ++i) {
        SceneObject g{};
        g.meshIndex = boxMesh;
        g.basePos = {-2.4f + i * 2.4f, 1.25f, 2.45f};
        g.scale = {1.5f, 1.9f, 0.05f};
        g.material = {glassCols[i], glassRough[i], 0.0f, 0.04f, 0};
        mObjects.push_back(g);
    }

    mCameraTarget = {0.0f, 2.7f, 0.0f};
    mCameraDistance = 9.2f;
    mCameraYawDeg = 8.0f;
    mCameraPitchDeg = 8.0f;
    mElapsedTime = 0.0f;
    UpdateTransforms(false);
    for (auto& o : mObjects) o.prevModel = o.model;
    MNR_LOG_INFO("Loaded scene preset: %s (%zu objects)", mSceneName.c_str(), mObjects.size());
}

void Scene::BuildDynamicGiLabScene(rhi::IRhiDevice& ctx) {
    Destroy(ctx);
    mPreset = ScenePreset::DynamicGiLab;
    mSceneName = "DynamicGI_Lab";
    mLightingProfile = 4.0f; // Dedicated DynamicGI_Lab calibrated branch (zero legacy lighting)
    CreateDefaultTextures(ctx); // Slot 0 = pure white 4x4 texture + dummy PBR descriptor arrays

    // Upload ONE unit box [-0.5, +0.5]^3 (fullSize = 1,1,1); all Lab boxes scale via model = T*Ry*S
    std::vector<Vertex> v;
    std::vector<uint32_t> idx;
    MakeBox(v, idx, 1.0f, 1.0f, 1.0f, 1.0f, nullptr, false);
    UploadMesh(ctx, v, idx);

    // Populate initial state for room_v1 door frame 0 so scene is immediately valid
    const LabDefinition def = BuildLabDefinition("room_v1", 0);
    const LabState initState = EvalLabState(def, "door", 0);
    ApplyDynamicGiLabState(initState);

    // Default C0 camera: eye=(6,1.8,0) -> target=(1,0.75,0)
    mCameraTarget = {1.0f, 0.75f, 0.0f};
    mCameraDistance = 5.10906058f;
    mCameraYawDeg = 90.0f;
    mCameraPitchDeg = 11.85977912f;
    mElapsedTime = 0.0f;
    MNR_LOG_INFO("Loaded scene preset: %s (%zu objects, layout=%s)",
                 mSceneName.c_str(), mObjects.size(), initState.layoutVersion.c_str());
}

void Scene::ApplyDynamicGiLabState(const LabState& now) {
    if (mPreset != ScenePreset::DynamicGiLab || mMeshes.empty()) return;
    mObjects.clear();
    mObjects.reserve(now.objects.size());
    for (const auto& lo : now.objects) {
        if (!lo.enabled) continue;
        SceneObject o{};
        o.meshIndex = 0;
        o.stableId = lo.stableId;
        o.material.baseColor = glm::vec4(
            static_cast<float>(lo.linearAlbedo.r),
            static_cast<float>(lo.linearAlbedo.g),
            static_cast<float>(lo.linearAlbedo.b),
            1.0f);
        o.material.roughness = 1.0f;
        o.material.metallic = 0.0f;
        o.material.emissive = 0.0f;
        o.material.textureIndex = 0; // Slot 0 = pure white
        o.material.pbrArrayIndex = -1;
        o.material.normalStrength = 0.0f;
        o.model = lo.model;
        o.prevModel = lo.prevModel;
        o.animated = false;
        o.basePos = glm::vec3(lo.center);
        o.scale = glm::vec3(lo.fullSize);
        o.rotationEulerDeg = {0.0f, static_cast<float>(lo.yawDeg), 0.0f};
        mObjects.push_back(o);
    }
    mElapsedTime = static_cast<float>(now.timeSec);
}

void Scene::BuildTextureCompressionLabScene(rhi::IRhiDevice& ctx, bool texBudgetMode, bool preloadRawReference) {
    Destroy(ctx);
    mPreset = ScenePreset::TextureCompressionLab;
    mTexBudgetMode = texBudgetMode;
    mSceneName = "TextureCompressionLab_12xPBR";
    mLightingProfile = 3.0f; // 100% static calibrated 3-point studio lighting (zero light drift during A/B inspection!)
    CreateDefaultTextures(ctx);
    LoadPbrLabManifest();

    // Only preload the 192 MiB Raw ground-truth reference array in Lab A/B Mode (or when Raw / Split / Heatmap is active).
    // In Production Budget Mode (--tex-budget), Raw is NOT created at startup -> zero residual VRAM!
    if (preloadRawReference) {
        EnsurePbrModeLoaded(ctx, TextureCompressionMode::Uncompressed);
    }
    mActiveTexMode = TextureCompressionMode::Uncompressed;

    std::vector<Vertex> v;
    std::vector<uint32_t> idx;

    // Neutral calibration studio floor
    MakeBox(v, idx, 22.0f, 0.2f, 16.0f, 8.0f, nullptr, true);
    uint32_t floorMesh = UploadMesh(ctx, v, idx);

    // Upright PBR Swatch Panel & Plinth box with right-side-up V (flipV=true) and exact OpenGL TBN tangents
    v.clear(); idx.clear();
    MakeBox(v, idx, 1.0f, 1.0f, 1.0f, 1.0f, nullptr, true);
    uint32_t boxUprightMesh = UploadMesh(ctx, v, idx);

    // Grazing-angle pedestal box with 1.5x tiled UVs to stress anisotropic & mipmap transitions
    v.clear(); idx.clear();
    MakeBox(v, idx, 1.0f, 1.0f, 1.0f, 1.5f, nullptr, true);
    uint32_t plinthTiledMesh = UploadMesh(ctx, v, idx);

    // High-tesselation PBR inspection sphere (2x1 UV aspect so equirectangular stretch stays balanced!)
    v.clear(); idx.clear();
    MakeSphere(v, idx, 0.42f, 36, 56, nullptr, 2.0f, 1.0f);
    uint32_t sphereMesh = UploadMesh(ctx, v, idx);

    // Neutral dark calibration studio floor & dark matte rear backdrop
    {
        SceneObject fl{};
        fl.meshIndex = floorMesh;
        fl.basePos = {0.0f, -0.1f, -1.2f};
        fl.material = {{0.14f, 0.15f, 0.18f, 1.0f}, 0.78f, 0.04f, 0.0f, 0, -1, 1.0f};
        mObjects.push_back(fl);

        SceneObject back{};
        back.meshIndex = boxUprightMesh;
        back.basePos = {0.0f, 3.0f, -6.2f};
        back.scale = {20.0f, 6.2f, 0.2f};
        back.material = {{0.10f, 0.11f, 0.13f, 1.0f}, 0.90f, 0.0f, 0.0f, 0, -1, 1.0f};
        mObjects.push_back(back);
    }

    // 12 Multi-Material Look-Dev Stations in a 2-row x 6-column Studio Gallery (all 12 simultaneously visible!)
    // Row 0 (Back elevated tier, z = -3.8): materials 0..5 (3 Metals, 2 Plastics, 1 Walnut Wood)
    // Row 1 (Front hero tier,   z = -0.2): materials 6..11 (Planks, Red Brick, Marble Mosaic, Jacquard, Wool, Leather)
    const uint32_t matCount = static_cast<uint32_t>(mPbrLabMaterials.size());
    for (uint32_t i = 0; i < matCount; ++i) {
        const int row = static_cast<int>(i / 6);
        const int col = static_cast<int>(i % 6);
        const float x = (-2.5f + static_cast<float>(col)) * 2.25f;
        const float z = (row == 0) ? -3.65f : 0.15f;
        const float baseY = (row == 0) ? 1.55f : 0.0f;

        PbrMaterial mat{};
        mat.baseColor = {1.0f, 1.0f, 1.0f, 1.0f};
        mat.roughness = 0.5f;
        mat.metallic = 0.0f;
        mat.emissive = 0.0f;
        mat.textureIndex = 0;
        mat.pbrArrayIndex = static_cast<int32_t>(i);
        mat.normalStrength = 1.0f;

        // 1. Large Flat Swatch Wall Panel (1.85m x 1.85m) — exposes ASTC block artifacts & fine weave/grain
        SceneObject panel{};
        panel.meshIndex = boxUprightMesh;
        panel.basePos = {x, baseY + 1.55f, z - 0.55f};
        panel.scale = {1.85f, 1.85f, 0.14f};
        panel.material = mat;
        mObjects.push_back(panel);

        // 2. Material Pedestal Plinth (grazing-angle top surface stresses mipmaps & specular normal quality)
        SceneObject plinth{};
        plinth.meshIndex = plinthTiledMesh;
        plinth.basePos = {x, baseY + 0.28f, z + 0.35f};
        plinth.scale = {1.25f, 0.56f, 1.05f};
        plinth.material = mat;
        mObjects.push_back(plinth);

        // 3. Static Curved Hero Sphere (rock-steady for exact pixel-peeping of Normal/Roughness specular response)
        SceneObject sph{};
        sph.meshIndex = sphereMesh;
        sph.basePos = {x, baseY + 1.00f, z + 0.42f};
        sph.material = mat;
        sph.animated = false;
        sph.spinSpeed = 0.0f;
        mObjects.push_back(sph);

        // Support stage riser beneath back row so it sits physically grounded on the studio floor
        if (row == 0) {
            SceneObject riser{};
            riser.meshIndex = boxUprightMesh;
            riser.basePos = {x, 0.775f, z - 0.05f};
            riser.scale = {2.12f, 1.55f, 1.95f};
            riser.material = {{0.16f, 0.17f, 0.19f, 1.0f}, 0.80f, 0.05f, 0.0f, 0, -1, 1.0f};
            mObjects.push_back(riser);
        }
    }

    mCameraTarget = {0.0f, 1.95f, -1.6f};
    mCameraDistance = 10.8f;
    mCameraYawDeg = 0.0f;
    mCameraPitchDeg = 14.0f;
    mElapsedTime = 0.0f;
    UpdateTransforms(false);
    for (auto& o : mObjects) o.prevModel = o.model;
    MNR_LOG_INFO("Loaded scene preset: %s (%zu objects, %u high-detail CC0 PBR materials)",
                 mSceneName.c_str(), mObjects.size(), matCount);
}

bool Scene::LoadGltf(rhi::IRhiDevice& ctx, const std::string& gltfPath) {
    std::vector<uint8_t> raw;
    if (!FileSystem::ReadBinary(gltfPath, raw) || raw.empty()) {
        MNR_LOG_ERROR("Cannot read glTF file: %s", gltfPath.c_str());
        return false;
    }

    cgltf_options options{};
    cgltf_data* data = nullptr;
    cgltf_result res = cgltf_parse(&options, raw.data(), raw.size(), &data);
    if (res != cgltf_result_success) {
        MNR_LOG_ERROR("cgltf_parse failed (%d) for %s", static_cast<int>(res), gltfPath.c_str());
        return false;
    }

    res = cgltf_load_buffers(&options, data, gltfPath.c_str());
    if (res != cgltf_result_success) {
        MNR_LOG_ERROR("cgltf_load_buffers failed (%d) for %s", static_cast<int>(res), gltfPath.c_str());
        cgltf_free(data);
        return false;
    }

    Destroy(ctx);
    mPreset = ScenePreset::CustomGltf;
    mSceneName = gltfPath;
    mLightingProfile = 0.0f;
    // Keep slot 0 white texture so custom glTF keeps up to (kMaxTextures - 1) custom texture slots
    std::vector<uint8_t> white(4 * 4 * 4, 255);
    mTextures.push_back(ctx.GetUploadUtils().CreateTexture2DFromRGBA8(white.data(), 4, 4, true, "Tex_White"));
    CreateDummyPbrArraySet(ctx);

    std::vector<uint32_t> imgToTexIndex(data->images_count, 0);
    std::string baseDir = gltfPath;
    size_t slash = baseDir.find_last_of("/\\");
    baseDir = (slash != std::string::npos) ? baseDir.substr(0, slash) : ".";

    for (size_t i = 0; i < data->images_count && mTextures.size() < kMaxTextures; ++i) {
        const cgltf_image& img = data->images[i];
        int w = 0, h = 0, comp = 0;
        stbi_uc* pixels = nullptr;
        if (img.buffer_view && img.buffer_view->buffer->data) {
            const uint8_t* ptr = static_cast<const uint8_t*>(img.buffer_view->buffer->data) + img.buffer_view->offset;
            pixels = stbi_load_from_memory(ptr, static_cast<int>(img.buffer_view->size), &w, &h, &comp, 4);
        } else if (img.uri) {
            std::string texPath = FileSystem::JoinPath(baseDir, img.uri);
            std::vector<uint8_t> texBytes;
            if (FileSystem::ReadBinary(texPath, texBytes)) {
                pixels = stbi_load_from_memory(texBytes.data(), static_cast<int>(texBytes.size()), &w, &h, &comp, 4);
            }
        }
        if (pixels && w > 0 && h > 0) {
            imgToTexIndex[i] = static_cast<uint32_t>(mTextures.size());
            mTextures.push_back(ctx.GetUploadUtils().CreateTexture2DFromRGBA8(pixels, static_cast<uint32_t>(w), static_cast<uint32_t>(h), true, "Tex_glTF"));
            stbi_image_free(pixels);
        }
    }

    glm::vec3 minB(std::numeric_limits<float>::max());
    glm::vec3 maxB(std::numeric_limits<float>::lowest());

    for (size_t n = 0; n < data->nodes_count; ++n) {
        const cgltf_node& node = data->nodes[n];
        if (!node.mesh) continue;

        float worldMatRaw[16];
        cgltf_node_transform_world(&node, worldMatRaw);
        glm::mat4 nodeWorld = glm::make_mat4(worldMatRaw);

        for (size_t p = 0; p < node.mesh->primitives_count; ++p) {
            const cgltf_primitive& prim = node.mesh->primitives[p];
            if (prim.type != cgltf_primitive_type_triangles) continue;

            const cgltf_accessor* posAcc = nullptr;
            const cgltf_accessor* normAcc = nullptr;
            const cgltf_accessor* uvAcc = nullptr;
            const cgltf_accessor* uv2Acc = nullptr;
            for (size_t a = 0; a < prim.attributes_count; ++a) {
                if (prim.attributes[a].type == cgltf_attribute_type_position) posAcc = prim.attributes[a].data;
                else if (prim.attributes[a].type == cgltf_attribute_type_normal) normAcc = prim.attributes[a].data;
                else if (prim.attributes[a].type == cgltf_attribute_type_texcoord && prim.attributes[a].index == 0) uvAcc = prim.attributes[a].data;
                else if (prim.attributes[a].type == cgltf_attribute_type_texcoord && prim.attributes[a].index == 1) uv2Acc = prim.attributes[a].data;
            }
            if (!posAcc) continue;

            std::vector<Vertex> verts(posAcc->count);
            for (size_t k = 0; k < posAcc->count; ++k) {
                float pos[3] = {0, 0, 0};
                cgltf_accessor_read_float(posAcc, k, pos, 3);
                verts[k].pos = {pos[0], pos[1], pos[2]};
                glm::vec3 wp = glm::vec3(nodeWorld * glm::vec4(verts[k].pos, 1.0f));
                minB = glm::min(minB, wp);
                maxB = glm::max(maxB, wp);

                if (normAcc) {
                    float nrm[3] = {0, 1, 0};
                    cgltf_accessor_read_float(normAcc, k, nrm, 3);
                    glm::vec3 nv(nrm[0], nrm[1], nrm[2]);
                    float lenSq = glm::dot(nv, nv);
                    verts[k].normal = (lenSq > 1e-12f) ? (nv * glm::inversesqrt(lenSq)) : glm::vec3(0.0f, 1.0f, 0.0f);
                } else {
                    verts[k].normal = {0.0f, 1.0f, 0.0f};
                }
                if (uvAcc) {
                    float uv[2] = {0, 0};
                    cgltf_accessor_read_float(uvAcc, k, uv, 2);
                    verts[k].uv = {uv[0], uv[1]};
                }
                if (uv2Acc) {
                    float uv2[2] = {-1.0f, -1.0f};
                    cgltf_accessor_read_float(uv2Acc, k, uv2, 2);
                    verts[k].uv2 = {uv2[0], uv2[1]};
                } else {
                    verts[k].uv2 = {-1.0f, -1.0f};
                }
                verts[k].color = glm::vec4(1.0f);
            }

            std::vector<uint32_t> indices;
            if (prim.indices) {
                indices.resize(prim.indices->count);
                for (size_t k = 0; k < prim.indices->count; ++k) {
                    indices[k] = static_cast<uint32_t>(cgltf_accessor_read_index(prim.indices, k));
                }
            } else {
                indices.resize(verts.size());
                for (size_t k = 0; k < verts.size(); ++k) indices[k] = static_cast<uint32_t>(k);
            }

            uint32_t meshIdx = UploadMesh(ctx, verts, indices);
            SceneObject obj{};
            obj.meshIndex = meshIdx;
            obj.model = nodeWorld;
            obj.prevModel = nodeWorld;
            obj.animated = false;

            if (prim.material && prim.material->has_pbr_metallic_roughness) {
                const auto& pbr = prim.material->pbr_metallic_roughness;
                obj.material.baseColor = {pbr.base_color_factor[0], pbr.base_color_factor[1],
                                          pbr.base_color_factor[2], pbr.base_color_factor[3]};
                obj.material.metallic = pbr.metallic_factor;
                obj.material.roughness = std::clamp(pbr.roughness_factor, 0.04f, 1.0f);
                if (pbr.base_color_texture.texture && pbr.base_color_texture.texture->image) {
                    size_t imgIdx = static_cast<size_t>(pbr.base_color_texture.texture->image - data->images);
                    if (imgIdx < imgToTexIndex.size()) {
                        obj.material.textureIndex = imgToTexIndex[imgIdx];
                    }
                }
            }
            mObjects.push_back(obj);
        }
    }

    cgltf_free(data);

    if (mObjects.empty()) {
        MNR_LOG_WARN("glTF scene contained no triangle primitives, falling back to SubPixelStress.");
        LoadPreset(ctx, ScenePreset::SubPixelStress_NSS);
        return false;
    }

    glm::vec3 center = 0.5f * (minB + maxB);
    float radius = glm::length(maxB - minB) * 0.5f;
    mCameraTarget = center;
    mCameraDistance = std::max(1.5f, radius * 2.2f);
    mCameraYawDeg = 22.0f;
    mCameraPitchDeg = 16.0f;
    MNR_LOG_INFO("Loaded glTF '%s': %zu meshes, %zu objects, %zu textures",
                 gltfPath.c_str(), mMeshes.size(), mObjects.size(), mTextures.size());
    return true;
}

void Scene::BeginCustomScene(rhi::IRhiDevice& ctx, const std::string& name, float lightingProfile) {
    Destroy(ctx);
    mPreset = ScenePreset::CustomGltf;
    mSceneName = name.empty() ? "CustomFactoryScene" : name;
    mLightingProfile = lightingProfile;
    CreateDefaultTextures(ctx);
    CreateDummyPbrArraySet(ctx);
    mElapsedTime = 0.0f;
}

void Scene::FinalizeCustomScene(glm::vec3 camTarget, float camDist, float camYawDeg, float camPitchDeg) {
    mCameraTarget = camTarget;
    mCameraDistance = std::max(0.2f, camDist);
    mCameraYawDeg = camYawDeg;
    mCameraPitchDeg = camPitchDeg;
    UpdateTransforms(false);
    for (auto& o : mObjects) o.prevModel = o.model;
}

bool Scene::LoadCustomFactory(rhi::IRhiDevice& ctx, const std::string& factoryName) {
    if (!SceneFactoryRegistry::Instance().Has(factoryName)) {
        MNR_LOG_ERROR("SceneFactoryRegistry: unknown custom scene '%s'", factoryName.c_str());
        return false;
    }
    return SceneFactoryRegistry::Instance().Build(factoryName, *this, ctx);
}

void Scene::UpdateTransforms(bool savePrev) {
    for (auto& o : mObjects) {
        if (savePrev) o.prevModel = o.model;
        if (!o.animated && o.scale == glm::vec3(1.0f) && o.basePos == glm::vec3(0.0f) &&
            o.rotationEulerDeg == glm::vec3(0.0f) && o.model != glm::mat4(1.0f)) {
            continue; // Preserve static glTF world matrix
        }
        glm::vec3 pos = o.basePos;
        if (o.animated && o.orbitRadius > 0.0f) {
            float a = mElapsedTime * o.orbitSpeed + o.orbitPhase;
            pos.x += std::cos(a) * o.orbitRadius;
            pos.z += std::sin(a) * o.orbitRadius;
            pos.y += 0.22f * std::sin(a * 2.0f);
        }
        glm::mat4 m = glm::translate(glm::mat4(1.0f), pos);
        if (std::abs(o.rotationEulerDeg.y) > 1e-4f) m = glm::rotate(m, glm::radians(o.rotationEulerDeg.y), glm::vec3(0.0f, 1.0f, 0.0f));
        if (std::abs(o.rotationEulerDeg.x) > 1e-4f) m = glm::rotate(m, glm::radians(o.rotationEulerDeg.x), glm::vec3(1.0f, 0.0f, 0.0f));
        if (std::abs(o.rotationEulerDeg.z) > 1e-4f) m = glm::rotate(m, glm::radians(o.rotationEulerDeg.z), glm::vec3(0.0f, 0.0f, 1.0f));
        if (o.animated && std::abs(o.spinSpeed) > 1e-4f) {
            m = glm::rotate(m, mElapsedTime * o.spinSpeed, glm::vec3(0.35f, 1.0f, 0.2f));
        }
        m = glm::scale(m, o.scale);
        o.model = m;
    }
}

void Scene::Update(float dt, bool animate) {
    if (mPreset == ScenePreset::DynamicGiLab) return; // Driven deterministically via ApplyDynamicGiLabState
    if (animate) {
        mElapsedTime += dt;
    }
    UpdateTransforms(true);
}

void Scene::SetDeterministicTime(float timeSec) {
    if (mPreset == ScenePreset::DynamicGiLab) return; // Driven deterministically via ApplyDynamicGiLabState
    mElapsedTime = timeSec;
    UpdateTransforms(true);
}

bool Scene::ExportGiLayoutJson(const std::string& jsonPath) const {
    if (mGiPrimitives.empty() || mLightmapAtlasRes == 0) {
        MNR_LOG_WARN("ExportGiLayoutJson: scene '%s' has no UV2 Lightmap layout.", mSceneName.c_str());
        return false;
    }
    std::ofstream f(jsonPath, std::ios::out | std::ios::trunc);
    if (!f.is_open()) {
        MNR_LOG_ERROR("ExportGiLayoutJson: failed to open '%s'", jsonPath.c_str());
        return false;
    }
    f << "{\n";
    f << "  \"scene\": \"" << mSceneName << "\",\n";
    f << "  \"atlas_res\": " << mLightmapAtlasRes << ",\n";
    f << "  \"primitives\": [\n";
    for (size_t i = 0; i < mGiPrimitives.size(); ++i) {
        const auto& p = mGiPrimitives[i];
        const char* kindStr = (p.kind == GiPrimitiveLayout::Kind::Obb)
                                  ? "obb"
                                  : (p.kind == GiPrimitiveLayout::Kind::Cylinder ? "cylinder" : "sphere");
        f << "    {\"kind\": \"" << kindStr << "\""
          << ", \"center\": [" << p.center.x << ", " << p.center.y << ", " << p.center.z << "]"
          << ", \"scale\": [" << p.scale.x << ", " << p.scale.y << ", " << p.scale.z << "]"
          << ", \"yaw_deg\": " << p.yawDeg
          << ", \"radius\": " << p.radius
          << ", \"height\": " << p.height
          << ", \"albedo\": [" << p.albedo.x << ", " << p.albedo.y << ", " << p.albedo.z << "]"
          << ", \"emissive\": [" << p.emissive.x << ", " << p.emissive.y << ", " << p.emissive.z << "]"
          << ", \"is_emitter\": " << (p.isEmitter ? "true" : "false")
          << ", \"charts\": [";
        int nCharts = (p.kind == GiPrimitiveLayout::Kind::Obb) ? 6 : 1;
        for (int c = 0; c < nCharts; ++c) {
            const auto& r = p.charts[c];
            if (c > 0) f << ", ";
            f << "[" << r.px0 << ", " << r.py0 << ", " << r.pw << ", " << r.ph << ", "
              << r.u0 << ", " << r.v0 << ", " << r.u1 << ", " << r.v1 << "]";
        }
        f << "]}" << (i + 1 < mGiPrimitives.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
    MNR_LOG_INFO("Exported exact UV2 GI layout (%zu primitives, %ux%u atlas) to %s",
                 mGiPrimitives.size(), mLightmapAtlasRes, mLightmapAtlasRes, jsonPath.c_str());
    return true;
}

void Scene::Destroy(rhi::IRhiDevice& ctx) {
    for (auto& m : mMeshes) {
        ctx.DestroyBuffer(m.vertexBuffer);
        ctx.DestroyBuffer(m.indexBuffer);
    }
    mMeshes.clear();
    for (auto& t : mTextures) {
        ctx.DestroyTexture(t);
    }
    mTextures.clear();
    DestroyPbrArraySet(ctx, mDummyPbrSet);
    for (auto& s : mPbrModeSets) {
        DestroyPbrArraySet(ctx, s);
    }
    mNtcViewSet = PbrTextureArraySet{};
    mNtcDecoder.Destroy(ctx);
    mLastNtcBackendPref = -1;
    mLastNtcTargetMip = -1;
    mLastNtcBitrateTier = NtcBitrateTier::Medium;
    mLastNtcAllowFp16 = true;
    mLastNtcInlineFast32 = false;
    mTexBudgetMode = false;
    mLastNtcDecodedMode = TextureCompressionMode::Uncompressed;
    mPbrLabMaterials.clear();
    mActiveTexMode = TextureCompressionMode::Uncompressed;
    mObjects.clear();
    mGiPrimitives.clear();
    mLightmapAtlasRes = 0;
}

} // namespace mnr
