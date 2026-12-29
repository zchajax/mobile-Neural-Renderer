#include "common/scene_common.hlsli"

// Standard UE4/UE5 Mobile TAA Resolve Compute Shader (Karis + YCoCg Variance Clip + Catmull-Rom History)
// Independent from NeuralUpscalePass so users can compare No-AA vs Mobile TAA vs Neural Super-Sampling directly.
MNR_BIND(0, 0) Texture2D<float4> uCurrentColor;
MNR_BIND(1, 0) Texture2D<float4> uHistoryColor;
MNR_BIND(2, 0) Texture2D<float4> uMotionVectors;
MNR_BIND(3, 0) Texture2D<float4> uDepth;
MNR_BIND(4, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uOutputColor;
MNR_BIND(5, 0) SamplerState uLinearSampler;
MNR_BIND(6, 0) SamplerState uNearestSampler;

MNR_PUSH_CONST struct TaaPush {
    float4 renderSizeInvSize;
    float4 displaySizeInvSize;
    float4 params; // x = historyValid, y = blendMax, z = jitterUv.x, w = jitterUv.y
} uPC;

float3 KarisForward(float3 c) {
    c = clamp(c, float3(0.0, 0.0, 0.0), float3(256.0, 256.0, 256.0));
    float peak = max(c.r, max(c.g, c.b));
    return c / (1.0 + peak);
}

float3 KarisInverse(float3 c) {
    c = clamp(c, float3(0.0, 0.0, 0.0), float3(0.995, 0.995, 0.995));
    float peak = max(c.r, max(c.g, c.b));
    return c / max(1.0 - peak, 0.005);
}

float3 RgbToYCoCg(float3 c) {
    return float3(
         0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
         0.5  * c.r             - 0.5  * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b
    );
}

float3 YCoCgToRgb(float3 y) {
    return max(float3(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z), float3(0.0, 0.0, 0.0));
}

float3 ClipAabb(float3 aabbMin, float3 aabbMax, float3 history) {
    float3 center = 0.5 * (aabbMax + aabbMin);
    float3 extents = max(0.5 * (aabbMax - aabbMin), float3(1e-4, 1e-4, 1e-4));
    float3 offset = history - center;
    float3 ts = abs(offset / extents);
    float maxT = max(ts.x, max(ts.y, ts.z));
    return (maxT > 1.0) ? (center + offset / maxT) : history;
}

float3 SampleHistoryCatmullRom(float2 uv) {
    float2 texSize = uPC.displaySizeInvSize.xy;
    float2 invTexSize = uPC.displaySizeInvSize.zw;
    float2 pos = uv * texSize;
    float2 tc1 = floor(pos - 0.5) + 0.5;
    float2 f = pos - tc1;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5 * (f3 + f);
    float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    float2 w3 = 0.5 * (f3 - f2);
    float2 w2 = 1.0 - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 tc0 = (tc1 - 1.0) * invTexSize;
    float2 tc3 = (tc1 + 2.0) * invTexSize;
    float2 tc12 = (tc1 + w2 / max(w12, float2(1e-4, 1e-4))) * invTexSize;

    float3 cTop    = uHistoryColor.SampleLevel(uLinearSampler, float2(tc12.x, tc0.y),  0.0).rgb;
    float3 cLeft   = uHistoryColor.SampleLevel(uLinearSampler, float2(tc0.x,  tc12.y), 0.0).rgb;
    float3 cCenter = uHistoryColor.SampleLevel(uLinearSampler, float2(tc12.x, tc12.y), 0.0).rgb;
    float3 cRight  = uHistoryColor.SampleLevel(uLinearSampler, float2(tc3.x,  tc12.y), 0.0).rgb;
    float3 cBot    = uHistoryColor.SampleLevel(uLinearSampler, float2(tc12.x, tc3.y),  0.0).rgb;

    float3 res = cTop * (w12.x * w0.y) + cLeft * (w0.x * w12.y) + cCenter * (w12.x * w12.y) +
                 cRight * (w3.x * w12.y) + cBot * (w12.x * w3.y);

    float norm = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    res /= max(norm, 1e-4);
    float3 minC = min(cCenter, min(min(cTop, cBot), min(cLeft, cRight)));
    float3 maxC = max(cCenter, max(max(cTop, cBot), max(cLeft, cRight)));
    return clamp(res, max(minC, float3(0.0, 0.0, 0.0)), maxC);
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID) {
    int2 px = int2(dispatchThreadId.xy);
    int2 outSize = int2(uPC.displaySizeInvSize.xy + 0.5);
    if (px.x >= outSize.x || px.y >= outSize.y) return;

    float2 uv = (float2(px) + 0.5) * uPC.displaySizeInvSize.zw;
    float2 jitterUv = uPC.params.zw;
    float2 sampleUv = clamp(uv - jitterUv, float2(0.0, 0.0), float2(1.0, 1.0));
    float2 invLow = uPC.renderSizeInvSize.zw;

    float3 m1 = float3(0.0, 0.0, 0.0);
    float3 m2 = float3(0.0, 0.0, 0.0);
    float3 centerKaris = float3(0.0, 0.0, 0.0);
    float bestDepth = -1.0;
    float2 bestMvUv = sampleUv;

    float centerDepth = uDepth.SampleLevel(uNearestSampler, sampleUv, 0.0).r;
    float minDepth = 1e9;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float2 sUv = clamp(sampleUv + float2(dx, dy) * invLow, float2(0.0, 0.0), float2(1.0, 1.0));
            float3 cK = KarisForward(uCurrentColor.SampleLevel(uLinearSampler, sUv, 0.0).rgb);
            float3 cY = RgbToYCoCg(cK);
            if (dx == 0 && dy == 0) centerKaris = cK;
            m1 += cY;
            m2 += cY * cY;

            float d = uDepth.SampleLevel(uNearestSampler, sUv, 0.0).r;
            if (d > bestDepth) {
                bestDepth = d;
                bestMvUv = sUv;
            }
            minDepth = min(minDepth, d);
        }
    }

    float3 meanY = m1 / 9.0;
    float3 sigmaY = sqrt(max(m2 / 9.0 - meanY * meanY, float3(0.0, 0.0, 0.0)));

    float2 centerMv = uMotionVectors.SampleLevel(uNearestSampler, sampleUv, 0.0).rg;
    float2 dilatedMv = uMotionVectors.SampleLevel(uNearestSampler, bestMvUv, 0.0).rg;
    float velDivPx = length((dilatedMv - centerMv) * uPC.displaySizeInvSize.xy);
    float depthDiscont = clamp((bestDepth - minDepth) / max(bestDepth * 0.14, 1e-4), 0.0, 1.0);
    bool isBgBehindFg = (centerDepth < bestDepth * 0.92) && (velDivPx > 0.75);
    float2 motion = isBgBehindFg ? centerMv : dilatedMv;
    float motionPx = length(motion * uPC.displaySizeInvSize.xy);
    float2 prevUv = uv + motion;
    bool inBounds = (uPC.params.x > 0.5) &&
                    prevUv.x >= 0.0 && prevUv.x <= 1.0 &&
                    prevUv.y >= 0.0 && prevUv.y <= 1.0;

    float3 histHdr = inBounds
                         ? ((motionPx < 0.05) ? max(uHistoryColor.SampleLevel(uLinearSampler, uv, 0.0).rgb, float3(0.0, 0.0, 0.0))
                                              : SampleHistoryCatmullRom(prevUv))
                         : KarisInverse(centerKaris);
    float3 histY = RgbToYCoCg(KarisForward(histHdr));

    float motionFactor = clamp(motionPx * 0.35, 0.0, 1.0);
    float disocclude = clamp(max(velDivPx * 0.45, depthDiscont * motionFactor), 0.0, 1.0);
    float gamma = lerp(1.8, 0.75, max(motionFactor, disocclude));
    float3 clippedHistK = YCoCgToRgb(ClipAabb(meanY - gamma * sigmaY, meanY + gamma * sigmaY, histY));

    float alpha = inBounds ? lerp(uPC.params.y, lerp(0.55, 0.15, disocclude), motionFactor) : 0.0;
    float3 resolved = KarisInverse(lerp(centerKaris, clippedHistK, alpha));
    uOutputColor[px] = float4(resolved, 1.0);
}
