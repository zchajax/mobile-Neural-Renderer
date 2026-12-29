// Shared UBO & helper definitions for Mobile Neural Renderer (Cross-Platform HLSL -> SPIR-V 1.1 / MSL 2.4)
#ifndef MNR_SCENE_COMMON_HLSLI
#define MNR_SCENE_COMMON_HLSLI

#include "common/rhi_compat.hlsli"

struct FrameUniforms {
    float4x4 viewProjJittered;
    float4x4 viewProjUnjittered;
    float4x4 prevViewProjUnjittered;
    float4x4 lightViewProj;      // Directional shadow map matrix (standard [0..1] ortho depth)
    float4   cameraPosTime;      // xyz = camera world pos, w = elapsed time
    float4   renderSizeInvSize;  // xy = renderExtent, zw = 1 / renderExtent
    float4   displaySizeInvSize; // xy = displayExtent, zw = 1 / displayExtent
    float4   jitterParams;       // xy = jitterUv, zw = jitterPixels
    float4   sunDirIntensity;    // xyz = light dir (toward light), w = intensity
    float4   mipAndSceneParams;  // x = textureMipBias, y = lightingProfile, z = shadowEnabled, w = shadowBias
    float4   shadowTexelSize;    // xy = 1 / shadowExtent, z = normalBias, w = ambientScale (0 when DirectOnly or NeuralGI active)
    float4   sunColorAndHour;    // xyz = physical direct sun linear HDR radiance, w = effective TOD hour
    float4   skyColorAndFactor;  // xyz = physical sky zenith linear HDR radiance, w = todEnabled (1/0)
    float4   texCompareParams;   // x = texSplitActive (1/0), y = splitPos, z = texErrorHeatmap (1/0), w = normalMapStrength
};

struct ObjectData {
    float4x4 model;
    float4x4 prevModel;
    float4   baseColor;
    float4   pbrParams;   // x = roughness, y = metallic, z = emissive, w = textureIndex
    float4   extraParams; // x = pbrArrayIndex (-1 legacy), y = normalStrength, z = ntcMatCount, w = reserved
};

static const float MNR_PI = 3.14159265359;

inline float DistributionGGX(float NdotH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float d = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
    return a2 / max(MNR_PI * d * d, 1e-5);
}

inline float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

inline float GeometrySmith(float NdotV, float NdotL, float roughness) {
    return GeometrySchlickGGX(NdotV, roughness) * GeometrySchlickGGX(NdotL, roughness);
}

inline float3 FresnelSchlick(float cosTheta, float3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

inline float3 EvalPbrLight(float3 N, float3 V, float3 L, float3 radiance,
                           float3 albedo, float roughness, float metallic) {
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return float3(0.0, 0.0, 0.0);

    float3 h = V + L;
    float3 H = (dot(h, h) > 1e-8) ? normalize(h) : N;
    float NdotV = max(dot(N, V), 1e-4);
    float NdotH = max(dot(N, H), 0.0);
    float HdotV = max(dot(H, V), 0.0);

    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float D = DistributionGGX(NdotH, roughness);
    float G = GeometrySmith(NdotV, NdotL, roughness);
    float3 F = FresnelSchlick(HdotV, F0);

    float3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
    float3 kD = (float3(1.0, 1.0, 1.0) - F) * (1.0 - metallic);
    return (kD * albedo / MNR_PI + spec) * radiance * NdotL;
}

// Scale-normalized transpose(inverse(m)) for 3x3 normal direction transformation.
// Normalizing by maxElem before computing cofactors prevents small/large scale underflow/overflow
// (e.g. non-uniform scales like (1e-4, 5e-5, 1e-4)); callers normalize the transformed normal.
inline float3x3 MnrNormalMatrix(float3x3 m) {
    float3 a0 = abs(m[0]);
    float3 a1 = abs(m[1]);
    float3 a2 = abs(m[2]);
    float maxElem = max(max(max(a0.x, a0.y), a0.z),
                    max(max(max(a1.x, a1.y), a1.z),
                        max(max(a2.x, a2.y), a2.z)));
    if (maxElem <= 1e-30) {
        return float3x3(1.0, 0.0, 0.0,
                        0.0, 1.0, 0.0,
                        0.0, 0.0, 1.0);
    }
    float invScale = 1.0 / maxElem;
    float3 r0 = m[0] * invScale;
    float3 r1 = m[1] * invScale;
    float3 r2 = m[2] * invScale;
    float3 c0 = cross(r1, r2);
    float3 c1 = cross(r2, r0);
    float3 c2 = cross(r0, r1);
    float detS = dot(r0, c0);
    if (abs(detS) <= 1e-7) {
        return float3x3(r0, r1, r2);
    }
    float invDetS = 1.0 / detS;
    return float3x3(c0 * invDetS, c1 * invDetS, c2 * invDetS);
}

// ACES Filmic Tonemapping (Narkowicz approximation, matches UE look)
inline float3 AcesTonemap(float3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

inline float3 LinearToSrgb(float3 c) {
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(max(c, float3(0.0, 0.0, 0.0)), float3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
    return lerp(lo, hi, step(float3(0.0031308, 0.0031308, 0.0031308), c));
}

inline float3 SrgbToLinear(float3 c) {
    float3 s = clamp(c, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float3 lo = s * (1.0 / 12.92);
    float3 hi = pow(max((s + 0.055) * (1.0 / 1.055), float3(0.0, 0.0, 0.0)), float3(2.4, 2.4, 2.4));
    return lerp(lo, hi, step(float3(0.04045, 0.04045, 0.04045), s));
}

inline float Luminance(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// Fast Turbo-like heatmap for Error / Motion / Neural residual inspection
inline float3 HeatColor(float v) {
    v = clamp(v, 0.0, 1.0);
    float3 c0 = float3(0.08, 0.10, 0.35);
    float3 c1 = float3(0.05, 0.70, 0.85);
    float3 c2 = float3(0.95, 0.88, 0.15);
    float3 c3 = float3(0.95, 0.18, 0.12);
    if (v < 0.33) return lerp(c0, c1, v / 0.33);
    if (v < 0.66) return lerp(c1, c2, (v - 0.33) / 0.33);
    return lerp(c2, c3, (v - 0.66) / 0.34);
}

// Jimenez SIGGRAPH 2016 physically-based Multi-Bounce AO (preserves colorful indirect bounce in corners)
inline float3 MultiBounceAO(float visibility, float3 albedo) {
    float3 a =  2.0404 * albedo - 0.3324;
    float3 b = -4.7951 * albedo + 0.6417;
    float3 c =  2.7552 * albedo + 0.6903;
    return max(float3(visibility, visibility, visibility), ((visibility * a + b) * visibility + c) * visibility);
}

#endif // MNR_SCENE_COMMON_HLSLI
