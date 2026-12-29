#include "common/rhi_compat.hlsli"

// Fast Mobile Separable 9-tap Gaussian Bloom Blur (5 bilinear taps = 9 physical texels!)
MNR_BIND(0, 0) Texture2D<float4> uInputBloom;
MNR_BIND(1, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uOutputBloom;
MNR_BIND(2, 0) SamplerState uLinearSampler;

MNR_PUSH_CONST struct BloomBlurPush {
    float4 bloomSizeInvSize;
    float4 direction; // xy = (1, 0) horizontal or (0, 1) vertical
} uPC;

[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID) {
    int2 px = int2(dispatchThreadId.xy);
    int2 outSize = int2(uPC.bloomSizeInvSize.xy + 0.5);
    if (px.x >= outSize.x || px.y >= outSize.y) return;

    float2 uv = (float2(px) + 0.5) * uPC.bloomSizeInvSize.zw;
    float2 stepUv = uPC.direction.xy * uPC.bloomSizeInvSize.zw;

    // 5-tap linear-sampled Gaussian approximation (covers 9 texels with only 5 texture fetches on mobile!)
    float3 acc = uInputBloom.SampleLevel(uLinearSampler, uv, 0.0).rgb * 0.227027;
    acc += uInputBloom.SampleLevel(uLinearSampler, clamp(uv + stepUv * 1.384615, float2(0.0, 0.0), float2(1.0, 1.0)), 0.0).rgb * 0.316216;
    acc += uInputBloom.SampleLevel(uLinearSampler, clamp(uv - stepUv * 1.384615, float2(0.0, 0.0), float2(1.0, 1.0)), 0.0).rgb * 0.316216;
    acc += uInputBloom.SampleLevel(uLinearSampler, clamp(uv + stepUv * 3.230769, float2(0.0, 0.0), float2(1.0, 1.0)), 0.0).rgb * 0.070270;
    acc += uInputBloom.SampleLevel(uLinearSampler, clamp(uv - stepUv * 3.230769, float2(0.0, 0.0), float2(1.0, 1.0)), 0.0).rgb * 0.070270;

    uOutputBloom[px] = float4(acc, 1.0);
}
