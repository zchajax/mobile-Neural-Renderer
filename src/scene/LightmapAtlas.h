#pragma once

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mnr {

struct LightmapChartRect {
    int px0 = 0;
    int py0 = 0;
    int pw = 0;
    int ph = 0;
    // Exact half-texel-inset UV bounds in [0, 1]^2 so hardware bilinear sampling
    // NEVER bleeds across chart edges even at lu=0 or lu=1!
    float u0 = -1.0f;
    float v0 = -1.0f;
    float u1 = -1.0f;
    float v1 = -1.0f;

    bool IsValid() const { return pw > 0 && ph > 0 && u0 >= 0.0f && v0 >= 0.0f; }
};

struct GiPrimitiveLayout {
    enum class Kind { Obb, Cylinder, Sphere };

    Kind kind = Kind::Obb;
    glm::vec3 center{0.0f};
    glm::vec3 scale{1.0f}; // Full OBB dimensions (sx, sy, sz)
    float yawDeg = 0.0f;
    float radius = 0.0f;
    float height = 0.0f;
    glm::vec3 albedo{0.8f};
    glm::vec3 emissive{0.0f};
    bool isEmitter = false;
    bool visibleFaces[6] = {true, true, true, true, true, true};
    LightmapChartRect charts[6]{}; // OBB uses 0..5; Cylinder & Sphere use charts[0]
};

// Deterministic area-weighted 2D shelf Lightmap Atlas packer (UE Lightmass style):
// Packs all visible static surface charts into [0, atlasRes)^2 with 2-texel gutter padding
// so 1-texel border dilation prevents any cross-chart bleeding under FP16 UV2 & bilinear filtering.
class LightmapAtlasPacker {
public:
    struct ChartRequest {
        uint32_t primIndex = 0;
        uint32_t faceIndex = 0;
        float physW = 1.0f;
        float physH = 1.0f;
        int minTexels = 4;
    };

    static float Pack(std::vector<GiPrimitiveLayout>& prims, uint32_t atlasRes, int gutter = 2) {
        std::vector<ChartRequest> reqs;
        reqs.reserve(prims.size() * 4);

        constexpr float kPi = 3.14159265359f;
        for (uint32_t i = 0; i < static_cast<uint32_t>(prims.size()); ++i) {
            auto& p = prims[i];
            for (int f = 0; f < 6; ++f) p.charts[f] = LightmapChartRect{};

            if (p.kind == GiPrimitiveLayout::Kind::Obb) {
                const float faceW[6] = {p.scale.x, p.scale.x, p.scale.z, p.scale.z, p.scale.x, p.scale.x};
                const float faceH[6] = {p.scale.y, p.scale.y, p.scale.y, p.scale.y, p.scale.z, p.scale.z};
                for (int f = 0; f < 6; ++f) {
                    if (!p.visibleFaces[f]) continue;
                    reqs.push_back({i, static_cast<uint32_t>(f), std::max(faceW[f], 0.05f), std::max(faceH[f], 0.05f), 4});
                }
            } else if (p.kind == GiPrimitiveLayout::Kind::Cylinder) {
                reqs.push_back({i, 0, std::max(2.0f * kPi * p.radius, 0.2f), std::max(p.height, 0.2f), 6});
            } else {
                reqs.push_back({i, 0, std::max(2.0f * kPi * p.radius, 0.2f), std::max(kPi * p.radius, 0.2f), 8});
            }
        }

        if (reqs.empty()) return 0.0f;

        // Sort descending by height (tie-break by width, then deterministic prim/face index)
        std::sort(reqs.begin(), reqs.end(), [](const ChartRequest& a, const ChartRequest& b) {
            if (std::abs(a.physH - b.physH) > 1e-4f) return a.physH > b.physH;
            if (std::abs(a.physW - b.physW) > 1e-4f) return a.physW > b.physW;
            if (a.primIndex != b.primIndex) return a.primIndex < b.primIndex;
            return a.faceIndex < b.faceIndex;
        });

        struct Placed {
            uint32_t primIndex;
            uint32_t faceIndex;
            int px0, py0, pw, ph;
        };

        auto tryPack = [&](float tpm, std::vector<Placed>& out) -> bool {
            out.clear();
            out.reserve(reqs.size());
            const int res = static_cast<int>(atlasRes);
            const int border = 1; // 1-texel outer frame for dilation safety
            int curX = border;
            int curY = border;
            int shelfH = 0;

            for (const auto& r : reqs) {
                int pw = std::max(r.minTexels, static_cast<int>(std::round(r.physW * tpm)));
                int ph = std::max(r.minTexels, static_cast<int>(std::round(r.physH * tpm)));
                if (pw + 2 * border > res || ph + 2 * border > res) return false;

                if (curX + pw + border > res) {
                    curX = border;
                    curY += shelfH + gutter;
                    shelfH = 0;
                }
                if (curY + ph + border > res) return false;

                out.push_back({r.primIndex, r.faceIndex, curX, curY, pw, ph});
                curX += pw + gutter;
                shelfH = std::max(shelfH, ph);
            }
            return true;
        };

        float lo = 0.25f;
        float hi = 128.0f;
        std::vector<Placed> best;
        float bestTpm = lo;
        for (int iter = 0; iter < 28; ++iter) {
            float mid = 0.5f * (lo + hi);
            std::vector<Placed> cand;
            if (tryPack(mid, cand)) {
                best = std::move(cand);
                bestTpm = mid;
                lo = mid;
            } else {
                hi = mid;
            }
        }

        const float invRes = 1.0f / static_cast<float>(atlasRes);
        for (const auto& pl : best) {
            auto& rect = prims[pl.primIndex].charts[pl.faceIndex];
            rect.px0 = pl.px0;
            rect.py0 = pl.py0;
            rect.pw = pl.pw;
            rect.ph = pl.ph;
            rect.u0 = (static_cast<float>(pl.px0) + 0.5f) * invRes;
            rect.v0 = (static_cast<float>(pl.py0) + 0.5f) * invRes;
            rect.u1 = (static_cast<float>(pl.px0 + pl.pw) - 0.5f) * invRes;
            rect.v1 = (static_cast<float>(pl.py0 + pl.ph) - 0.5f) * invRes;
        }
        return bestTpm;
    }
};

} // namespace mnr
