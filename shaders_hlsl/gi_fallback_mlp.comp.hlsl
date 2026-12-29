#include "common/gi_common.hlsli"

// Step 2 Fallback of NeuralFeaturePass (UE-style Single-Source Dual-Precision FP32/FP16 Compute MLP)
// Compiled twice by Shaders.cmake: MNR_FP16=0 (gi_fallback_mlp.comp) & MNR_FP16=1 (gi_fallback_mlp_fp16.comp)

MNR_BIND(1, 0) StructuredBuffer<uint>   uInTensorU32;
#if defined(MNR_FP16) && (MNR_FP16 == 1)
MNR_BIND(2, 0) StructuredBuffer<uint2>  W16;
#else
MNR_BIND(2, 0) StructuredBuffer<float>  W;
#endif
MNR_BIND(3, 0) RWStructuredBuffer<uint> uOutTensorU32;

groupshared float3 sOutOdd[32];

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

float ReadInCh(uint c, uint idx, uint stride, uint fmt) {
    if (fmt == 0u) {
        return asfloat(uInTensorU32[c * stride + idx]);
    } else if (fmt == 1u) {
        float2 h = MnrUnpackHalf2x16(uInTensorU32[idx * 16u + (c >> 1u)]);
        return ((c & 1u) == 0u) ? h.x : h.y;
    } else {
        uint e = c * stride + idx;
        float2 h = MnrUnpackHalf2x16(uInTensorU32[e >> 1u]);
        return ((e & 1u) == 0u) ? h.x : h.y;
    }
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID, uint3 localId : SV_GroupThreadID) {
    uint gx = dispatchId.x;
    uint gy = dispatchId.y;
    uint giW = uint(gridAndRenderSize.x + 0.5);
    uint giH = uint(gridAndRenderSize.y + 0.5);
    uint inFmt = uint(uv2Params.z + 0.5);
    uint outFmt = uint(uv2Params.w + 0.5);

    bool inBounds = (gx < giW && gy < giH);
    if (!inBounds && outFmt == 0u) return;

    uint stride = giW * giH;
    uint pixIdx = gy * giW + gx;
    float3 outRgb = float3(0.0, 0.0, 0.0);

    if (inBounds) {
        float3 nCheck = float3(
            ReadInCh(3u, pixIdx, stride, inFmt),
            ReadInCh(4u, pixIdx, stride, inFmt),
            ReadInCh(5u, pixIdx, stride, inFmt)
        );
        if (dot(nCheck, nCheck) >= 0.01) {
            mhalf4 x[8];
            for (uint g = 0u; g < 8u; ++g) {
                uint c0 = g * 4u;
                x[g] = mhalf4(
                    mhalf(ReadInCh(c0 + 0u, pixIdx, stride, inFmt)),
                    mhalf(ReadInCh(c0 + 1u, pixIdx, stride, inFmt)),
                    mhalf(ReadInCh(c0 + 2u, pixIdx, stride, inFmt)),
                    mhalf(ReadInCh(c0 + 3u, pixIdx, stride, inFmt))
                );
            }

            mhalf4 hA[16];
            mhalf4 hB[16];
            const mhalf ZERO_H = mhalf(0.0);

            // Layer 1: 32 -> 64 + ReLU (hA)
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

            // Layer 2: 64 -> 64 + Residual Skip + ReLU (hA -> hB)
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

            // Layer 3: 64 -> 64 + Residual Skip + ReLU (hB -> hA)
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

            // Layer 4: 64 -> 3 + ReLU
            mhalf3 bOut = LoadOutBias3();
            for (uint o = 0u; o < 3u; ++o) {
                mhalf acc = bOut[o];
                uint row4 = GI_OFF4_W4 + o * 16u;
                for (uint ig = 0u; ig < 16u; ++ig) {
                    acc += dot(LoadWeight4(row4 + ig), hA[ig]);
                }
                outRgb[o] = max(float(acc), 0.0);
            }
        }
    }

    if (outFmt == 0u) {
        uOutTensorU32[0u * stride + pixIdx] = asuint(outRgb.r);
        uOutTensorU32[1u * stride + pixIdx] = asuint(outRgb.g);
        uOutTensorU32[2u * stride + pixIdx] = asuint(outRgb.b);
    } else {
        uint pairIdx = (localId.y << 2u) | (localId.x >> 1u);
        if ((localId.x & 1u) == 1u) {
            sOutOdd[pairIdx] = outRgb;
        }
        GroupMemoryBarrierWithGroupSync();

        if ((localId.x & 1u) == 0u && gx + 1u < giW && gy < giH) {
            float3 raw0 = outRgb;
            float3 raw1 = sOutOdd[pairIdx];
            float3 p0 = clamp(float3(
                (isnan(raw0.r) || isinf(raw0.r)) ? 0.0 : raw0.r,
                (isnan(raw0.g) || isinf(raw0.g)) ? 0.0 : raw0.g,
                (isnan(raw0.b) || isinf(raw0.b)) ? 0.0 : raw0.b), float3(0.0, 0.0, 0.0), float3(65000.0, 65000.0, 65000.0));
            float3 p1 = clamp(float3(
                (isnan(raw1.r) || isinf(raw1.r)) ? 0.0 : raw1.r,
                (isnan(raw1.g) || isinf(raw1.g)) ? 0.0 : raw1.g,
                (isnan(raw1.b) || isinf(raw1.b)) ? 0.0 : raw1.b), float3(0.0, 0.0, 0.0), float3(65000.0, 65000.0, 65000.0));
            if (outFmt == 1u) {
                uint wBase = (pixIdx >> 1u) * 3u;
                uOutTensorU32[wBase + 0u] = MnrPackHalf2x16(float2(p0.r, p0.g));
                uOutTensorU32[wBase + 1u] = MnrPackHalf2x16(float2(p0.b, p1.r));
                uOutTensorU32[wBase + 2u] = MnrPackHalf2x16(float2(p1.g, p1.b));
            } else {
                uOutTensorU32[(0u * stride + pixIdx) >> 1u] = MnrPackHalf2x16(float2(p0.r, p1.r));
                uOutTensorU32[(1u * stride + pixIdx) >> 1u] = MnrPackHalf2x16(float2(p0.g, p1.g));
                uOutTensorU32[(2u * stride + pixIdx) >> 1u] = MnrPackHalf2x16(float2(p0.b, p1.b));
            }
        }
    }
}
