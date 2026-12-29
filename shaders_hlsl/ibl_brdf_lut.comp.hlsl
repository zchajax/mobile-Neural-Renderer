#include "common/rhi_compat.hlsli"

// Karis (UE4/UE5 SIGGRAPH 2013) Split-Sum GGX BRDF Integration LUT (128x128 RG16F, 64 KB)
MNR_BIND(0, 0) [[vk::image_format("rg16f")]] RWTexture2D<float4> uBrdfLut;

static const float PI = 3.14159265359;

float RadicalInverseVdC(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

float2 Hammersley(uint i, uint N) {
    return float2(float(i) / float(N), RadicalInverseVdC(i));
}

float3 ImportanceSampleGGX(float2 xi, float roughness) {
    float a = roughness * roughness;
    float phi = 2.0 * PI * xi.x;
    float cosTheta = sqrt((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6));
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    return float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
}

float GeometrySchlickGGX_IBL(float NdotV, float roughness) {
    float k = (roughness * roughness) * 0.5;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-6);
}

float GeometrySmith_IBL(float NdotV, float NdotL, float roughness) {
    return GeometrySchlickGGX_IBL(NdotV, roughness) * GeometrySchlickGGX_IBL(NdotL, roughness);
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID) {
    int2 px = int2(dispatchId.xy);
    uint w, h;
    uBrdfLut.GetDimensions(w, h);
    int2 sz = int2(w, h);
    if (px.x >= sz.x || px.y >= sz.y) return;

    float NdotV = max((float(px.x) + 0.5) / float(sz.x), 1e-3);
    float roughness = clamp((float(px.y) + 0.5) / float(sz.y), 0.02, 1.0);

    float3 V = float3(sqrt(max(1.0 - NdotV * NdotV, 0.0)), 0.0, NdotV);
    float A = 0.0;
    float B = 0.0;

    const uint kSamples = 128u;
    for (uint i = 0u; i < kSamples; ++i) {
        float2 xi = Hammersley(i, kSamples);
        float3 H = ImportanceSampleGGX(xi, roughness);
        float3 L = normalize(2.0 * dot(V, H) * H - V);

        float NdotL = max(L.z, 0.0);
        float NdotH = max(H.z, 0.0);
        float VdotH = max(dot(V, H), 0.0);

        if (NdotL > 0.0) {
            float G = GeometrySmith_IBL(NdotV, NdotL, roughness);
            float G_Vis = (G * VdotH) / max(NdotH * NdotV, 1e-5);
            float Fc = pow(max(1.0 - VdotH, 0.0), 5.0);
            A += (1.0 - Fc) * G_Vis;
            B += Fc * G_Vis;
        }
    }

    float2 res = float2(A, B) / float(kSamples);
    uBrdfLut[px] = float4(clamp(res, float2(0.0, 0.0), float2(1.0, 1.0)), 0.0, 1.0);
}
