#pragma once

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace mnr {

// Single source of truth for Time-Of-Day (TOD) Sun trajectory & atmospheric lighting.
// Mirrored 1:1 in python/train_neural_gi.py so direct sun, shadow map, sky backdrop,
// translucent glass reflections, and NPU Relightable Neural GI match physically at every hour!
struct TodLightingState {
    float hour = 10.2f;
    glm::vec3 sunDir{0.25f, 0.94f, 0.22f};      // Unit vector pointing toward sun
    glm::vec3 sunRadiance{3.4f, 3.05f, 2.55f};  // Physical direct sun linear HDR radiance
    glm::vec3 skyRadiance{0.20f, 0.33f, 0.54f}; // Physical sky zenith linear HDR radiance
    glm::vec3 skyClearColor{0.18f, 0.30f, 0.49f};
    float sunElevation = 0.85f;                 // [0..1] solar arc elevation factor
};

inline float TodSmoothstep(float edge0, float edge1, float x) {
    float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline TodLightingState ComputeTodLighting(float todHour) {
    constexpr float kPi = 3.14159265359f;
    const float h = std::clamp(todHour, 5.0f, 20.0f);
    const float dayFrac = (h - 6.0f) / 12.0f; // 0.0 = 06:00 sunrise, 0.5 = 12:00 noon, 1.0 = 18:00 sunset
    const float phi = dayFrac * kPi;
    const float sinPhi = std::sin(phi);

    // Atrium-penetrating solar arc:
    //   Dawn (6:30):  sun shines from (+X, +Y, +Z) -> golden shafts slash across North (left) colonnade & floor
    //   Noon (12:00): sun nearly overhead (0, +Y, +0.08) -> floods full central courtyard & casts crisp torus ring shadow
    //   Sunset (17:30): sun shines from (-X, +Y, -Z) -> fiery amber light blasts South (right) colonnade & far East wall
    const float u = std::clamp(dayFrac, 0.0f, 1.0f) * 2.0f - 1.0f; // -1 (sunrise) .. 0 (noon) .. +1 (sunset)
    const float arcY = 0.46f + 0.54f * std::cos(u * (kPi * 0.5f));
    glm::vec3 rawDir(-u * 0.68f, arcY, -u * 0.42f + 0.08f);
    glm::vec3 sunDir = glm::normalize(rawDir);

    const float elev = std::clamp(sinPhi, 0.0f, 1.0f);
    // Smooth sunrise (5:55..6:35) and sunset (17:25..18:05) fade
    const float sunMask = TodSmoothstep(0.0f, 0.12f, elev);

    // Rayleigh/Mie solar color shift: deep sunrise/sunset crimson-amber -> crisp bright Mediterranean noon
    const float tintT = std::pow(elev, 0.55f);
    glm::vec3 horizonTint(1.00f, 0.34f, 0.10f);
    glm::vec3 noonTint(1.00f, 0.94f, 0.84f);
    glm::vec3 sunTint = glm::mix(horizonTint, noonTint, tintT);
    const float sunPower = sunMask * glm::mix(2.65f, 4.20f, std::pow(elev, 0.45f));
    glm::vec3 sunRad = sunTint * sunPower;

    // Physical sky radiance: deep moonlit indigo -> warm rose-gold horizon -> bright Mediterranean azure
    const float twilight = TodSmoothstep(-0.28f, 0.14f, sinPhi);
    const float gDist = (elev - 0.12f) / 0.15f;
    const float goldenBand = std::exp(-gDist * gDist) * TodSmoothstep(-0.16f, 0.02f, sinPhi);

    glm::vec3 nightSky(0.014f, 0.024f, 0.062f);
    glm::vec3 daySky(0.20f, 0.34f, 0.58f);
    glm::vec3 goldenSky(0.42f, 0.20f, 0.14f);
    glm::vec3 skyRad = glm::mix(nightSky, daySky, twilight) + goldenSky * (goldenBand * 0.50f);

    TodLightingState out{};
    out.hour = h;
    out.sunDir = sunDir;
    out.sunRadiance = sunRad;
    out.skyRadiance = skyRad;
    out.skyClearColor = skyRad * 0.92f;
    out.sunElevation = elev;
    return out;
}

inline const char* TodPhaseLabel(float todHour) {
    if (todHour < 6.0f) return "Pre-Dawn";
    if (todHour < 7.5f) return "Sunrise";
    if (todHour < 10.5f) return "Morning";
    if (todHour < 14.0f) return "Noon";
    if (todHour < 16.7f) return "Afternoon";
    if (todHour < 18.2f) return "Sunset";
    if (todHour < 19.2f) return "Twilight";
    return "Night";
}

inline void FormatTodClock(float todHour, char* buf, size_t bufSize) {
    float h = std::clamp(todHour, 0.0f, 23.99f);
    int hh = static_cast<int>(h);
    int mm = static_cast<int>(std::round((h - static_cast<float>(hh)) * 60.0f));
    if (mm >= 60) {
        mm = 0;
        hh = (hh + 1) % 24;
    }
    std::snprintf(buf, bufSize, "%02d:%02d (%s)", hh, mm, TodPhaseLabel(todHour));
}

} // namespace mnr
