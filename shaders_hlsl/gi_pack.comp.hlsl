#include "common/gi_common.hlsli"

// Step 1 of NeuralFeaturePass (Hybrid UV2 Lightmap + 3D Probe Pack with Dynamic TOD Conditioning)

MNR_BIND(1, 0)  Texture2D<float4>        uDepth;
MNR_BIND(2, 0)  Texture2D<float4>        uNormalRoughness;
MNR_BIND(3, 0)  RWStructuredBuffer<uint> uInTensorU32; // 0=FP32 NCHW, 1=FP16 NHWC, 2=FP16 NCHW
MNR_BIND(4, 0)  Texture2D<float4>        uTriXY;
MNR_BIND(5, 0)  Texture2D<float4>        uTriXZ;
MNR_BIND(6, 0)  Texture2D<float4>        uTriYZ;
MNR_BIND(7, 0)  Texture2D<float4>        uMotionUv2;
MNR_BIND(8, 0)  Texture2D<float4>        uLm0;
MNR_BIND(9, 0)  Texture2D<float4>        uLm1;
MNR_BIND(10, 0) Texture2D<float4>        uLm2;
MNR_BIND(11, 0) SamplerState             uLinearSampler;
MNR_BIND(12, 0) SamplerState             uNearestSampler;

// 2 KB shared staging for race-free FP16 NCHW pair packing (used only when inFmt == 2u)
groupshared uint sOddHalf[32][16];

static const float PI = 3.14159265359;

float2 ClampHalf2(float2 v) {
    float2 safe = float2(
        (isnan(v.x) || isinf(v.x)) ? 0.0 : v.x,
        (isnan(v.y) || isinf(v.y)) ? 0.0 : v.y
    );
    return clamp(safe, float2(-65000.0, -65000.0), float2(65000.0, 65000.0));
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID, uint3 localId : SV_GroupThreadID) {
    uint gx = dispatchId.x;
    uint gy = dispatchId.y;
    uint giW = uint(gridAndRenderSize.x + 0.5);
    uint giH = uint(gridAndRenderSize.y + 0.5);
    uint inFmt = uint(uv2Params.z + 0.5); // Uniform: 0=FP32 NCHW, 1=FP16 NHWC, 2=FP16 NCHW

    bool inBounds = (gx < giW && gy < giH);
    if (!inBounds && inFmt != 2u) return;

    uint stride = giW * giH;
    uint pixIdx = gy * giW + gx;

    float4 ch[8];
    [unroll]
    for (uint g = 0u; g < 8u; ++g) ch[g] = float4(0.0, 0.0, 0.0, 0.0);

    bool validSurface = false;
    if (inBounds) {
        float2 uv = (float2(gx, gy) + 0.5) / float2(float(giW), float(giH));
        float depth = uDepth.SampleLevel(uNearestSampler, uv, 0.0).r;
        if (depth > 1e-5) {
            validSurface = true;
            float4 clipPos = float4(uv * 2.0 - 1.0, depth, 1.0);
            float4 worldH = mul(invViewProj, clipPos);
            float3 worldPos = worldH.xyz / max(abs(worldH.w), 1e-5) * sign(worldH.w);

            float3 p = clamp((worldPos - sceneCenter.xyz) * sceneInvHalfExtent.xyz, float3(-1.0, -1.0, -1.0), float3(1.0, 1.0, 1.0));
            float3 nRaw = uNormalRoughness.SampleLevel(uNearestSampler, uv, 0.0).xyz;
            float nLen = length(nRaw);
            float3 N = (nLen > 1e-4) ? (nRaw / nLen) : float3(0.0, 1.0, 0.0);

            float3 s1 = sin(PI * p);
            float3 c1 = cos(PI * p);

            float2 uv2 = uMotionUv2.SampleLevel(uNearestSampler, uv, 0.0).zw;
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

            ch[0] = float4(p.x, p.y, p.z, N.x);
            ch[1] = float4(N.y, N.z, s1.x, s1.y);
            ch[2] = float4(s1.z, c1.x, c1.y, c1.z);
            ch[3] = fXY;
            ch[4] = fXZ;
            ch[5] = fYZ;
            ch[6] = float4(todSunDirSkyR.xyz, todSunRadSkyB.x);
            ch[7] = float4(todSunRadSkyB.y, todSunRadSkyB.z, todSunDirSkyR.w, todSunRadSkyB.w);
        }
    }

    if (inFmt == 0u) {
        if (!validSurface) {
            for (uint c = 0u; c < 32u; ++c) {
                uInTensorU32[c * stride + pixIdx] = 0u;
            }
            return;
        }
        [unroll]
        for (uint g = 0u; g < 8u; ++g) {
            uint c0 = g * 4u;
            uInTensorU32[(c0 + 0u) * stride + pixIdx] = asuint(ch[g].x);
            uInTensorU32[(c0 + 1u) * stride + pixIdx] = asuint(ch[g].y);
            uInTensorU32[(c0 + 2u) * stride + pixIdx] = asuint(ch[g].z);
            uInTensorU32[(c0 + 3u) * stride + pixIdx] = asuint(ch[g].w);
        }
    } else if (inFmt == 1u) {
        uint base = pixIdx * 16u;
        if (!validSurface) {
            for (uint k = 0u; k < 16u; ++k) {
                uInTensorU32[base + k] = 0u;
            }
            return;
        }
        [unroll]
        for (uint g = 0u; g < 8u; ++g) {
            uInTensorU32[base + g * 2u + 0u] = MnrPackHalf2x16(ClampHalf2(ch[g].xy));
            uInTensorU32[base + g * 2u + 1u] = MnrPackHalf2x16(ClampHalf2(ch[g].zw));
        }
    } else {
        uint pairIdx = (localId.y << 2u) | (localId.x >> 1u);
        if ((localId.x & 1u) == 1u) {
            [unroll]
            for (uint g = 0u; g < 8u; ++g) {
                sOddHalf[pairIdx][g * 2u + 0u] = MnrPackHalf2x16(ClampHalf2(ch[g].xy));
                sOddHalf[pairIdx][g * 2u + 1u] = MnrPackHalf2x16(ClampHalf2(ch[g].zw));
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if ((localId.x & 1u) == 0u && gx + 1u < giW && gy < giH) {
            [unroll]
            for (uint g = 0u; g < 8u; ++g) {
                uint c0 = g * 4u;
                float2 o01 = MnrUnpackHalf2x16(sOddHalf[pairIdx][g * 2u + 0u]);
                float2 o23 = MnrUnpackHalf2x16(sOddHalf[pairIdx][g * 2u + 1u]);
                uInTensorU32[((c0 + 0u) * stride + pixIdx) >> 1u] = MnrPackHalf2x16(ClampHalf2(float2(ch[g].x, o01.x)));
                uInTensorU32[((c0 + 1u) * stride + pixIdx) >> 1u] = MnrPackHalf2x16(ClampHalf2(float2(ch[g].y, o01.y)));
                uInTensorU32[((c0 + 2u) * stride + pixIdx) >> 1u] = MnrPackHalf2x16(ClampHalf2(float2(ch[g].z, o23.x)));
                uInTensorU32[((c0 + 3u) * stride + pixIdx) >> 1u] = MnrPackHalf2x16(ClampHalf2(float2(ch[g].w, o23.y)));
            }
        }
    }
}
