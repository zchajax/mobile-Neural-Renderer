#include "common/scene_common.hlsli"

// Mobile Quarter-Res Bloom Prefilter (4-tap Karis-weighted soft-knee threshold - UE5 Mobile / Unity URP standard)
MNR_BIND(0, 0) Texture2D<float4> uInputHdr;
MNR_BIND(1, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uBloomOut;
MNR_BIND(2, 0) SamplerState uLinearSampler;

MNR_PUSH_CONST struct BloomPrefilterPush {
    float4 bloomSizeInvSize; // xy = bloomExtent, zw = 1 / bloomExtent
    float4 params;           // x = threshold, y = knee, z = clampMax
} uPC;

float3 SoftThreshold(float3 c, float threshold, float knee) {
    float br = max(c.r, max(c.g, c.b));
    float soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / max(4.0 * knee, 1e-4);
    float contrib = max(soft, br - threshold) / max(br, 1e-4);
    return c * max(contrib, 0.0);
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID) {
    int2 px = int2(dispatchThreadId.xy);
    int2 outSize = int2(uPC.bloomSizeInvSize.xy + 0.5);
    if (px.x >= outSize.x || px.y >= outSize.y) return;

    float2 uv = (float2(px) + 0.5) * uPC.bloomSizeInvSize.zw;
    float2 halfTexel = 0.25 * uPC.bloomSizeInvSize.zw;

    // 4-tap box downsample with Karis luminance weighting (prevents specular bloom fireflies on mobile!)
    float3 clampMax = float3(uPC.params.z, uPC.params.z, uPC.params.z);
    float3 s0 = min(max(uInputHdr.SampleLevel(uLinearSampler, uv + float2(-halfTexel.x, -halfTexel.y), 0.0).rgb, float3(0.0, 0.0, 0.0)), clampMax);
    float3 s1 = min(max(uInputHdr.SampleLevel(uLinearSampler, uv + float2( halfTexel.x, -halfTexel.y), 0.0).rgb, float3(0.0, 0.0, 0.0)), clampMax);
    float3 s2 = min(max(uInputHdr.SampleLevel(uLinearSampler, uv + float2(-halfTexel.x,  halfTexel.y), 0.0).rgb, float3(0.0, 0.0, 0.0)), clampMax);
    float3 s3 = min(max(uInputHdr.SampleLevel(uLinearSampler, uv + float2( halfTexel.x,  halfTexel.y), 0.0).rgb, float3(0.0, 0.0, 0.0)), clampMax);

    float w0 = 1.0 / (1.0 + Luminance(s0));
    float w1 = 1.0 / (1.0 + Luminance(s1));
    float w2 = 1.0 / (1.0 + Luminance(s2));
    float w3 = 1.0 / (1.0 + Luminance(s3));

    float3 avg = (s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3) / max(w0 + w1 + w2 + w3, 1e-4);
    float3 bloom = SoftThreshold(avg, uPC.params.x, uPC.params.y);
    uBloomOut[px] = float4(bloom, 1.0);
}
