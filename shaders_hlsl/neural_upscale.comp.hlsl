#include "common/scene_common.hlsli"

// Mobile Temporal Neural Super-Sampling (NSS) — UE-style Single-Source Dual-Precision (FP32 & FP16)
// Compiled twice by Shaders.cmake: MNR_FP16=0 (neural_upscale.comp) & MNR_FP16=1 (neural_upscale_fp16.comp)
// - Keeps UV/jitter/depth/motion coordinates in FP32 for crisp sub-pixel stability
// - Runs Karis color transforms, YCoCg variance clipping, and vectorized 12->16->4 Residual MLP in mhalf/mhalf4!
MNR_BIND(0, 0) Texture2D<float4> uLowResColor;
MNR_BIND(1, 0) Texture2D<float4> uHistoryColor;
MNR_BIND(2, 0) Texture2D<float4> uMotionVectors;
MNR_BIND(3, 0) Texture2D<float4> uDepth;
MNR_BIND(4, 0) Texture2D<float4> uNormalRoughness;
MNR_BIND(5, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uOutputColor;

// Packed .mnrw Tiny Residual MLP weights as 69 float4s (276 floats = 1.1 KB, 100% L1 resident!):
//   W1: [0..47] (16 rows x 3 float4), b1: [48..51] (4 float4),
//   W2: [52..67] (4 rows x 4 float4), b2: [68] (1 float4)
MNR_BIND(6, 0) StructuredBuffer<float4> W4;
MNR_BIND(7, 0) SamplerState uLinearSampler;

MNR_PUSH_CONST struct UpscalePush {
    float4 renderSizeInvSize;
    float4 displaySizeInvSize;
    float4 params;     // x=historyValid, y=neuralStrength, z=temporalBlendMax, w=jitterX
    float4 jitterYPad; // x=jitterY
} uPC;

mhalf3 KarisForwardH(float3 c32) {
    mhalf3 c = mhalf3(clamp(c32, float3(0.0, 0.0, 0.0), float3(256.0, 256.0, 256.0)));
    mhalf peak = max(c.r, max(c.g, c.b));
    return c / (mhalf(1.0) + peak);
}

float3 KarisInverseH(mhalf3 c) {
    c = clamp(c, mhalf3(0.0, 0.0, 0.0), mhalf3(MNR_KARIS_INV_CLAMP, MNR_KARIS_INV_CLAMP, MNR_KARIS_INV_CLAMP));
    mhalf peak = max(c.r, max(c.g, c.b));
    return float3(c) / max(1.0 - float(peak), MNR_KARIS_INV_DENOM_MIN);
}

mhalf3 RgbToYCoCgH(mhalf3 c) {
    const mhalf q = mhalf(0.25);
    const mhalf h = mhalf(0.5);
    return mhalf3(
         q * c.r + h * c.g + q * c.b,
         h * c.r           - h * c.b,
        -q * c.r + h * c.g - q * c.b
    );
}

mhalf3 YCoCgToRgbH(mhalf3 y) {
    return max(mhalf3(
        y.x + y.y - y.z,
        y.x + y.z,
        y.x - y.y - y.z
    ), mhalf3(0.0, 0.0, 0.0));
}

mhalf3 ClipAabbH(mhalf3 aabbMin, mhalf3 aabbMax, mhalf3 history) {
    mhalf3 center = mhalf(0.5) * (aabbMax + aabbMin);
    mhalf3 extents = max(mhalf(0.5) * (aabbMax - aabbMin), mhalf3(MNR_HALF_AABB_EPS, MNR_HALF_AABB_EPS, MNR_HALF_AABB_EPS));
    mhalf3 offset = history - center;
    mhalf3 ts = abs(offset / extents);
    mhalf maxT = max(ts.x, max(ts.y, ts.z));
    if (maxT > mhalf(1.0)) {
        return center + offset / maxT;
    }
    return history;
}

float3 SampleHistorySharp(float2 uv) {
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

    float3 res = cTop    * (w12.x * w0.y) +
                 cLeft   * (w0.x  * w12.y) +
                 cCenter * (w12.x * w12.y) +
                 cRight  * (w3.x  * w12.y) +
                 cBot    * (w12.x * w3.y);

    float norm = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    res /= max(norm, 1e-4);

    float3 minC = min(cCenter, min(min(cTop, cBot), min(cLeft, cRight)));
    float3 maxC = max(cCenter, max(max(cTop, cBot), max(cLeft, cRight)));
    return clamp(res, max(minC, float3(0.0, 0.0, 0.0)), maxC);
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID) {
    int2 px = int2(dispatchId.xy);
    int2 outSize = int2(uPC.displaySizeInvSize.xy + 0.5);
    if (px.x >= outSize.x || px.y >= outSize.y) return;

    int2 lowSize = int2(uPC.renderSizeInvSize.xy + 0.5);
    float2 uv = (float2(px) + 0.5) * uPC.displaySizeInvSize.zw;
    float2 jitterUv = float2(uPC.params.w, uPC.jitterYPad.x);

    float2 lowCoord = clamp(uv - jitterUv, float2(0.0, 0.0), float2(1.0, 1.0)) * uPC.renderSizeInvSize.xy;
    int2 baseTexel = clamp(int2(floor(lowCoord)), int2(0, 0), lowSize - int2(1, 1));

    mhalf3 m1 = mhalf3(0.0, 0.0, 0.0);
    mhalf3 m2 = mhalf3(0.0, 0.0, 0.0);
    mhalf3 yMin = mhalf3(10.0, 10.0, 10.0);
    mhalf3 yMax = mhalf3(-10.0, -10.0, -10.0);

    mhalf3 sharpAccum = mhalf3(0.0, 0.0, 0.0);
    mhalf sharpWeightSum = mhalf(0.0);
    float minDistSq = 1e9;
    mhalf3 nearestKaris = mhalf3(0.0, 0.0, 0.0);

    float bestDepth = -1.0;
    float minDepth = 1e9;
    int2 bestMvTexel = baseTexel;
    float centerDepth = uDepth.Load(int3(baseTexel, 0)).r;

    const float kKernelBeta = 4.2;

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int2 t = clamp(baseTexel + int2(dx, dy), int2(0, 0), lowSize - int2(1, 1));
            mhalf3 cKaris = KarisForwardH(uLowResColor.Load(int3(t, 0)).rgb);
            mhalf3 cYcc = RgbToYCoCgH(cKaris);

            m1 += cYcc;
            m2 += cYcc * cYcc;
            yMin = min(yMin, cYcc);
            yMax = max(yMax, cYcc);

            float2 dLow = (float2(t) + 0.5) - lowCoord;
            float distSq = dot(dLow, dLow);
            if (distSq < minDistSq) {
                minDistSq = distSq;
                nearestKaris = cKaris;
            }
            mhalf w = mhalf(exp(-kKernelBeta * distSq));
            sharpAccum += cKaris * w;
            sharpWeightSum += w;

            float d = uDepth.Load(int3(t, 0)).r;
            if (d > bestDepth) {
                bestDepth = d;
                bestMvTexel = t;
            }
            minDepth = min(minDepth, d);
        }
    }

    const mhalf inv9 = mhalf(1.0 / 9.0);
    mhalf3 currentKaris = sharpAccum / max(sharpWeightSum, MNR_HALF_WEIGHT_EPS);
    mhalf3 meanYcc = m1 * inv9;
    mhalf3 sigmaYcc = sqrt(max(m2 * inv9 - meanYcc * meanYcc, mhalf3(0.0, 0.0, 0.0)));

    mhalf subpixelHit = mhalf(exp(-6.0 * minDistSq));
    mhalf3 sampleKaris = lerp(currentKaris, nearestKaris, subpixelHit * mhalf(0.75));

    float2 centerMv = uMotionVectors.Load(int3(baseTexel, 0)).rg;
    float2 dilatedMv = uMotionVectors.Load(int3(bestMvTexel, 0)).rg;
    float depthDiscont = clamp((bestDepth - minDepth) / max(bestDepth * 0.14, 1e-4), 0.0, 1.0);
    float velDivPx = length((dilatedMv - centerMv) * uPC.displaySizeInvSize.xy);
    bool isBgBehindFg = (centerDepth < bestDepth * 0.92) && (velDivPx > 0.75);

    float2 motion = isBgBehindFg ? centerMv : dilatedMv;
    float motionPx = length(motion * uPC.displaySizeInvSize.xy);
    float2 prevUv = uv + motion;
    bool inBounds = (uPC.params.x > 0.5) &&
                    prevUv.x >= 0.0 && prevUv.x <= 1.0 &&
                    prevUv.y >= 0.0 && prevUv.y <= 1.0;

    mhalf3 historyKaris = inBounds
                              ? KarisForwardH((motionPx < 0.05) ? uHistoryColor.SampleLevel(uLinearSampler, uv, 0.0).rgb
                                                                : SampleHistorySharp(prevUv))
                              : sampleKaris;
    mhalf3 historyYcc = RgbToYCoCgH(historyKaris);

    mhalf motionFactor = mhalf(clamp(motionPx * 0.35, 0.0, 1.0));
    mhalf disocclude = mhalf(clamp(max(velDivPx * 0.45, depthDiscont * float(motionFactor)), 0.0, 1.0));
    mhalf mMax = max(motionFactor, disocclude);
    mhalf gamma = lerp(mhalf(2.2), mhalf(0.75), mMax);

    mhalf3 tightMin = max(yMin, meanYcc - gamma * sigmaYcc);
    mhalf3 tightMax = min(yMax, meanYcc + gamma * sigmaYcc);
    mhalf3 clipMin = lerp(min(yMin, meanYcc - gamma * sigmaYcc), tightMin, mMax);
    mhalf3 clipMax = lerp(max(yMax, meanYcc + gamma * sigmaYcc), tightMax, mMax);

    mhalf3 clippedHistKaris = YCoCgToRgbH(ClipAabbH(clipMin, clipMax, historyYcc));
    mhalf3 meanKaris = YCoCgToRgbH(meanYcc);

    float3 nC = uNormalRoughness.Load(int3(baseTexel, 0)).xyz;
    float3 nR = uNormalRoughness.Load(int3(clamp(baseTexel + int2(1, 0), int2(0, 0), lowSize - int2(1, 1)), 0)).xyz;
    float3 nU = uNormalRoughness.Load(int3(clamp(baseTexel + int2(0, 1), int2(0, 0), lowSize - int2(1, 1)), 0)).xyz;
    mhalf edgeCue = mhalf(max(depthDiscont, clamp(1.0 - min(dot(nC, nR), dot(nC, nU)), 0.0, 1.0)));

    mhalf baseHistWeight = inBounds ? lerp(mhalf(0.95), mhalf(0.72), subpixelHit) : mhalf(0.0);
    mhalf3 previewKaris = inBounds
                              ? lerp(sampleKaris, clippedHistKaris, baseHistWeight * (mhalf(1.0) - mhalf(0.65) * mMax))
                              : sampleKaris;
    mhalf3 detailFeat = previewKaris - meanKaris;

    // 3. Vectorized 12 -> 16 -> 4 Tiny Residual MLP in mhalf4 (69 float4 loads, 64 mhalf4 dots!)
    mhalf4 x[3];
    x[0] = mhalf4(sampleKaris, clippedHistKaris.r);
    x[1] = mhalf4(clippedHistKaris.gb, detailFeat.rg);
    x[2] = mhalf4(
        detailFeat.b,
        clamp(sigmaYcc.x * mhalf(2.5), mhalf(0.0), mhalf(1.0)),
        mhalf(clamp(motionPx * 0.08, 0.0, 1.0)),
        clamp(max(edgeCue * motionFactor, disocclude), mhalf(0.0), mhalf(1.0))
    );

    mhalf4 h[4];
    const mhalf ZERO_H = mhalf(0.0);
    [unroll]
    for (int og = 0; og < 4; ++og) {
        mhalf4 b4 = mhalf4(W4[48 + og]);
        mhalf4 out4;
        [unroll]
        for (int k = 0; k < 4; ++k) {
            int row4 = (og * 4 + k) * 3;
            mhalf acc = b4[k];
            acc += dot(mhalf4(W4[row4 + 0]), x[0]);
            acc += dot(mhalf4(W4[row4 + 1]), x[1]);
            acc += dot(mhalf4(W4[row4 + 2]), x[2]);
            out4[k] = max(acc, ZERO_H);
        }
        h[og] = out4;
    }

    mhalf4 b2 = mhalf4(W4[68]);
    mhalf4 y;
    [unroll]
    for (int o = 0; o < 4; ++o) {
        int row4 = 52 + o * 4;
        mhalf acc = b2[o];
        acc += dot(mhalf4(W4[row4 + 0]), h[0]);
        acc += dot(mhalf4(W4[row4 + 1]), h[1]);
        acc += dot(mhalf4(W4[row4 + 2]), h[2]);
        acc += dot(mhalf4(W4[row4 + 3]), h[3]);
        y[o] = acc;
    }

    mhalf learnedAlpha = mhalf(1.0 / (1.0 + exp(-float(y.w))));
    mhalf staticRetention = lerp(mhalf(0.96), mhalf(uPC.params.z), subpixelHit);
    mhalf movingRetention = lerp(mhalf(0.68), mhalf(0.18), disocclude);
    mhalf effectiveRetention = lerp(staticRetention, movingRetention, motionFactor);
    mhalf histWeight = inBounds ? clamp(learnedAlpha * effectiveRetention, mhalf(0.0), mhalf(0.96)) : mhalf(0.0);

    mhalf3 temporalKaris = lerp(sampleKaris, clippedHistKaris, histWeight);
    mhalf residualScale = mhalf(uPC.params.y) * lerp(mhalf(0.55), mhalf(0.12), mMax);
    mhalf3 neuralKaris = clamp(temporalKaris + residualScale * clamp(y.xyz, mhalf3(-0.20, -0.20, -0.20), mhalf3(0.20, 0.20, 0.20)),
                               mhalf3(0.0, 0.0, 0.0), mhalf3(MNR_KARIS_MAX_ENCODE, MNR_KARIS_MAX_ENCODE, MNR_KARIS_MAX_ENCODE));

    uOutputColor[px] = float4(KarisInverseH(neuralKaris), 1.0);
}
