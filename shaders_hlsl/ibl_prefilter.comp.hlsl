#include "common/rhi_compat.hlsli"

// Karis GGX Importance-Sampled Specular Cubemap Prefilter (6 mip levels: 128 -> 4, RGBA16F)
MNR_BIND(0, 0) TextureCube<float4> uEnvCube;
MNR_BIND(1, 0) [[vk::image_format("rgba16f")]] RWTexture2DArray<float4> uPrefilteredMip;
MNR_BIND(2, 0) SamplerState uLinearSampler;

MNR_PUSH_CONST struct PrefilterPush {
    float4 params; // x = mipSize, y = roughness, z = sampleCount, w = unused
} uPC;

static const float PI = 3.14159265359;

float3 CubeDirFromTexel(int2 px, int face, float invSize) {
    float u = (float(px.x) + 0.5) * invSize * 2.0 - 1.0;
    float v = (float(px.y) + 0.5) * invSize * 2.0 - 1.0;
    if (face == 0) return normalize(float3( 1.0, -v, -u));
    if (face == 1) return normalize(float3(-1.0, -v,  u));
    if (face == 2) return normalize(float3(   u,  1.0,  v));
    if (face == 3) return normalize(float3(   u, -1.0, -v));
    if (face == 4) return normalize(float3(   u, -v,  1.0));
    return normalize(float3(-u, -v, -1.0));
}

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

float3 ImportanceSampleGGX(float2 xi, float3 N, float roughness) {
    float a = roughness * roughness;
    float phi = 2.0 * PI * xi.x;
    float cosTheta = sqrt((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6));
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));

    float3 H = float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
    float3 up = abs(N.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(up, N));
    float3 bitangent = cross(N, tangent);
    return normalize(tangent * H.x + bitangent * H.y + N * H.z);
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID) {
    int sz = int(uPC.params.x + 0.5);
    int2 px = int2(dispatchId.xy);
    int face = int(dispatchId.z);
    if (px.x >= sz || px.y >= sz || face >= 6) return;

    float3 N = CubeDirFromTexel(px, face, 1.0 / float(sz));
    float roughness = clamp(uPC.params.y, 0.0, 1.0);

    if (roughness < 0.01) {
        float3 col = uEnvCube.SampleLevel(uLinearSampler, N, 0.0).rgb;
        uPrefilteredMip[int3(px, face)] = float4(col, 1.0);
        return;
    }

    float3 R = N;
    float3 V = R;
    uint sampleCount = max(uint(uPC.params.z + 0.5), 16u);
    float3 prefiltered = float3(0.0, 0.0, 0.0);
    float totalWeight = 0.0;

    for (uint i = 0u; i < sampleCount; ++i) {
        float2 xi = Hammersley(i, sampleCount);
        float3 H = ImportanceSampleGGX(xi, N, roughness);
        float3 L = normalize(2.0 * dot(V, H) * H - V);
        float NdotL = max(dot(N, L), 0.0);
        if (NdotL > 0.0) {
            prefiltered += uEnvCube.SampleLevel(uLinearSampler, L, 0.0).rgb * NdotL;
            totalWeight += NdotL;
        }
    }

    float3 col = prefiltered / max(totalWeight, 1e-4);
    uPrefilteredMip[int3(px, face)] = float4(col, 1.0);
}
