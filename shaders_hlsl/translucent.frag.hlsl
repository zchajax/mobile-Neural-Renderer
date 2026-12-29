#include "common/scene_common.hlsli"

struct TranslucentObjectData {
    float4x4 model;
    float4x4 prevModel;
    float4   baseColor;
    float4   pbrParams; // x=roughness, y=metallic, z=emissive, w=textureIndex
};

MNR_BIND(0, 0) cbuffer FrameUBO {
    FrameUniforms uFrame;
};

MNR_BIND(1, 0) StructuredBuffer<TranslucentObjectData> uObjects;

static const float PI = 3.14159265359;

struct PsIn {
    [[vk::location(0)]] float3 inWorldPos    : TEXCOORD0;
    [[vk::location(1)]] float3 inWorldNormal : TEXCOORD1;
    [[vk::location(2)]] float2 inUv          : TEXCOORD2;
    [[vk::location(3)]] nointerpolation uint inObjectIndex : TEXCOORD3;
    bool isFrontFace : SV_IsFrontFace;
};

[[vk::location(0)]] float4 main(PsIn i) : SV_Target0 {
    TranslucentObjectData obj = uObjects[i.inObjectIndex];
    float3 N = (dot(i.inWorldNormal, i.inWorldNormal) > 1e-8) ? normalize(i.inWorldNormal) : float3(0.0, 1.0, 0.0);
    if (!i.isFrontFace) N = -N; // Double-sided glass panels

    float3 toCam = uFrame.cameraPosTime.xyz - i.inWorldPos;
    float3 V = (dot(toCam, toCam) > 1e-8) ? normalize(toCam) : N;
    float3 L = normalize(uFrame.sunDirIntensity.xyz);
    float3 h = V + L;
    float3 H = (dot(h, h) > 1e-8) ? normalize(h) : N;

    float NdotV = max(dot(N, V), 1e-4);
    float NdotL = max(dot(N, L), 0.0);
    float NdotH = max(dot(N, H), 0.0);

    float roughness = clamp(obj.pbrParams.x, 0.04, 1.0);
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
    float D = a2 / max(PI * denom * denom, 1e-5);

    // Physical dielectric glass Fresnel (F0 = 0.04 -> bright reflection at grazing angles)
    float fresnel = 0.04 + 0.96 * pow(clamp(1.0 - NdotV, 0.0, 1.0), 5.0);

    float3 R = reflect(-V, N);
    float3 skyTint = max(uFrame.skyColorAndFactor.rgb * 2.2, float3(0.04, 0.06, 0.12));
    float3 envRefl = lerp(skyTint * 0.25, skyTint, R.y * 0.5 + 0.5) * (1.0 - roughness * 0.65);
    float3 sunCol = uFrame.sunColorAndHour.rgb;
    float3 specSun = sunCol * D * 0.22 * (0.20 + 0.80 * NdotL);

    float3 tint = obj.baseColor.rgb;
    float baseAlpha = clamp(obj.baseColor.a, 0.05, 0.92);

    float dayBounce = clamp(Luminance(sunCol) * 0.35 + Luminance(uFrame.skyColorAndFactor.rgb) * 0.7, 0.12, 1.0);
    float3 color = tint * (0.10 + 0.32 * NdotL * dayBounce) + envRefl * (0.18 + 1.10 * fresnel) + specSun + tint * obj.pbrParams.z;
    float alpha = clamp(baseAlpha + fresnel * 0.45, 0.06, 0.92);

    return float4(color, alpha);
}
