#include "common/gi_common.hlsli"

// Step 3.2 of NeuralGiPass (Sparse Indirect Disocclusion / Silhouette / TOD-Jump Infill — Single-Source FP32/FP16)
// Compiled twice by Shaders.cmake: MNR_FP16=0 (gi_infill_mlp.comp) & MNR_FP16=1 (gi_infill_mlp_fp16.comp)

MNR_BIND(1, 0) Texture2D<float4> uDepth;
MNR_BIND(2, 0) Texture2D<float4> uNormalRoughness;
MNR_BIND(3, 0) Texture2D<float4> uMotionUv2;
MNR_BIND(4, 0) Texture2D<float4> uTriXY;
MNR_BIND(5, 0) Texture2D<float4> uTriXZ;
MNR_BIND(6, 0) Texture2D<float4> uTriYZ;
MNR_BIND(7, 0) Texture2D<float4> uLm0;
MNR_BIND(8, 0) Texture2D<float4> uLm1;
MNR_BIND(9, 0) Texture2D<float4> uLm2;

#if defined(MNR_FP16) && (MNR_FP16 == 1)
MNR_BIND(10, 0) StructuredBuffer<uint2> W16;
#else
MNR_BIND(10, 0) StructuredBuffer<float> W;
#endif

MNR_BIND(11, 0) ByteAddressBuffer uInfill;
MNR_BIND(12, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uResolveGi;
MNR_BIND(13, 0) SamplerState uLinearSampler;

static const float PI = 3.14159265359;

mhalf4 LoadWeight4(uint idx4) {
#if defined(MNR_FP16) && (MNR_FP16 == 1)
    uint2 p = W16[idx4];
    return mhalf4(MnrUnpackHalf2x16(p.x), MnrUnpackHalf2x16(p.y));
#else
    uint r = idx4 * 4u;
    return float4(W[r], W[r + 1u], W[r + 2u], W[r + 3u]);
#endif
}

mhalf3 LoadOutBias3() {
#if defined(MNR_FP16) && (MNR_FP16 == 1)
    return LoadWeight4(GI_OFF4_B4).xyz;
#else
    uint r = GI_OFF4_B4 * 4u;
    return float3(W[r], W[r + 1u], W[r + 2u]);
#endif
}

int2 ResolveToSrcPx(int2 rPx, int resW, int resH, int rw, int rh) {
    if (resW == rw && resH == rh) return rPx;
    float2 rUv = (float2(rPx) + 0.5) * resolveSizeAndInv.zw;
    return clamp(int2(floor(rUv * float2(float(rw), float(rh)))), int2(0, 0), int2(rw - 1, rh - 1));
}

float3 EvalExactGi(float3 p, float3 N, float2 uv2) {
    float3 s1 = sin(PI * p);
    float3 c1 = cos(PI * p);
    float4 fXY, fXZ, fYZ;
    if (uv2Params.x > 0.5 && uv2.x >= 0.0 && uv2.y >= 0.0) {
        fXY = uLm0.SampleLevel(uLinearSampler, uv2, 0.0) * lmScale[0] + lmBias[0];
        fXZ = uLm1.SampleLevel(uLinearSampler, uv2, 0.0) * lmScale[1] + lmBias[1];
        fYZ = uLm2.SampleLevel(uLinearSampler, uv2, 0.0) * lmScale[2] + lmBias[2];
    } else {
        fXY = uTriXY.SampleLevel(uLinearSampler, p.xy * 0.5 + 0.5, 0.0);
        fXZ = uTriXZ.SampleLevel(uLinearSampler, p.xz * 0.5 + 0.5, 0.0);
        fYZ = uTriYZ.SampleLevel(uLinearSampler, p.yz * 0.5 + 0.5, 0.0);
    }

    mhalf4 x[8];
    x[0] = mhalf4(mhalf(p.x), mhalf(p.y), mhalf(p.z), mhalf(N.x));
    x[1] = mhalf4(mhalf(N.y), mhalf(N.z), mhalf(s1.x), mhalf(s1.y));
    x[2] = mhalf4(mhalf(s1.z), mhalf(c1.x), mhalf(c1.y), mhalf(c1.z));
    x[3] = mhalf4(fXY);
    x[4] = mhalf4(fXZ);
    x[5] = mhalf4(fYZ);
    x[6] = mhalf4(mhalf(todSunDirSkyR.x), mhalf(todSunDirSkyR.y), mhalf(todSunDirSkyR.z), mhalf(todSunRadSkyB.x));
    x[7] = mhalf4(mhalf(todSunRadSkyB.y), mhalf(todSunRadSkyB.z), mhalf(todSunDirSkyR.w), mhalf(todSunRadSkyB.w));

    mhalf4 hA[16];
    mhalf4 hB[16];
    const mhalf ZERO_H = mhalf(0.0);

    for (uint og = 0u; og < 16u; ++og) {
        mhalf4 b4 = LoadWeight4(GI_OFF4_B1 + og);
        mhalf4 out4;
        for (uint k = 0u; k < 4u; ++k) {
            uint o = og * 4u + k;
            mhalf acc = b4[k];
            uint row4 = GI_OFF4_W1 + o * 8u;
            for (uint ig = 0u; ig < 8u; ++ig) {
                acc += dot(LoadWeight4(row4 + ig), x[ig]);
            }
            out4[k] = max(acc, ZERO_H);
        }
        hA[og] = out4;
    }

    for (uint og = 0u; og < 16u; ++og) {
        mhalf4 b4 = LoadWeight4(GI_OFF4_B2 + og);
        mhalf4 out4;
        for (uint k = 0u; k < 4u; ++k) {
            uint o = og * 4u + k;
            mhalf acc = b4[k];
            uint row4 = GI_OFF4_W2 + o * 16u;
            for (uint ig = 0u; ig < 16u; ++ig) {
                acc += dot(LoadWeight4(row4 + ig), hA[ig]);
            }
            out4[k] = max(acc + hA[og][k], ZERO_H);
        }
        hB[og] = out4;
    }

    for (uint og = 0u; og < 16u; ++og) {
        mhalf4 b4 = LoadWeight4(GI_OFF4_B3 + og);
        mhalf4 out4;
        for (uint k = 0u; k < 4u; ++k) {
            uint o = og * 4u + k;
            mhalf acc = b4[k];
            uint row4 = GI_OFF4_W3 + o * 16u;
            for (uint ig = 0u; ig < 16u; ++ig) {
                acc += dot(LoadWeight4(row4 + ig), hB[ig]);
            }
            out4[k] = max(acc + hB[og][k], ZERO_H);
        }
        hA[og] = out4;
    }

    mhalf3 bOut = LoadOutBias3();
    float3 outRgb = float3(0.0, 0.0, 0.0);
    for (uint o = 0u; o < 3u; ++o) {
        mhalf acc = bOut[o];
        uint row4 = GI_OFF4_W4 + o * 16u;
        for (uint ig = 0u; ig < 16u; ++ig) {
            acc += dot(LoadWeight4(row4 + ig), hA[ig]);
        }
        outRgb[o] = max(float(acc), 0.0);
    }
    return outRgb;
}

[numthreads(64, 1, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID) {
    uint tid = dispatchId.x;
    int resW = int(resolveSizeAndInv.x + 0.5);
    int resH = int(resolveSizeAndInv.y + 0.5);
    int rw = int(gridAndRenderSize.z + 0.5);
    int rh = int(gridAndRenderSize.w + 0.5);
    uint maxItems = uint(max(resW, 0)) * uint(max(resH, 0));
    uint itemCount = uInfill.Load(12u);
    uint count = min(itemCount, maxItems);
    if (tid >= count) return;

    uint2 item = uInfill.Load2(16u + tid * 8u);
    int2 repRpx = int2(int(item.x & 0xFFFFu), int(item.x >> 16u));
    uint mask = item.y & 0xFFFFu;
    if (repRpx.x >= resW || repRpx.y >= resH || mask == 0u) return;

    int2 repSrcPx = ResolveToSrcPx(repRpx, resW, resH, rw, rh);
    float repDepth = uDepth.Load(int3(repSrcPx, 0)).r;
    if (repDepth <= 1e-5) return;

    float2 repUv = (float2(repSrcPx) + 0.5) / float2(float(rw), float(rh));
    float3 repNRaw = uNormalRoughness.Load(int3(repSrcPx, 0)).xyz;
    float repNLen = length(repNRaw);
    float3 repN = (repNLen > 1e-4) ? (repNRaw / repNLen) : float3(0.0, 1.0, 0.0);
    float4 clipPos = float4(repUv * 2.0 - 1.0, repDepth, 1.0);
    float4 worldH = mul(invViewProj, clipPos);
    float3 repWorldPos = worldH.xyz / max(abs(worldH.w), 1e-5) * sign(worldH.w);
    float3 pCurr = clamp((repWorldPos - sceneCenter.xyz) * sceneInvHalfExtent.xyz, float3(-1.0, -1.0, -1.0), float3(1.0, 1.0, 1.0));
    float2 uv2 = uMotionUv2.Load(int3(repSrcPx, 0)).zw;

    float3 exactGi = EvalExactGi(pCurr, repN, uv2);
    if (any(isnan(exactGi)) || any(isinf(exactGi))) exactGi = float3(0.0, 0.0, 0.0);

    int2 tileOrigin = repRpx & ~int2(3, 3);
    while (mask != 0u) {
        int bit = int(firstbitlow(mask));
        mask &= (mask - 1u);
        int2 rPx = tileOrigin + int2(bit & 3, bit >> 2);
        if (rPx.x >= resW || rPx.y >= resH) continue;

        int2 srcPx = ResolveToSrcPx(rPx, resW, resH, rw, rh);
        float pxDepth = uDepth.Load(int3(srcPx, 0)).r;

        float4 pre = uResolveGi[rPx];
        float3 preRgb = (any(isnan(pre.rgb)) || any(isinf(pre.rgb))) ? float3(0.0, 0.0, 0.0) : pre.rgb;
        float preTrust = (isnan(pre.a) || isinf(pre.a)) ? 0.0 : clamp(pre.a, 0.0, 1.0);
        float3 indirectIrradiance = clamp(lerp(exactGi, preRgb, preTrust) * sceneCenter.w, float3(0.0, 0.0, 0.0), float3(32.0, 32.0, 32.0));

        uResolveGi[rPx] = float4(indirectIrradiance, pxDepth);
    }
}
