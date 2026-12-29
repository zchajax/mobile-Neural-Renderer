#include "common/scene_common.hlsli"
#include "common/gi_common.hlsli"

// Step 3.3 of NeuralGiPass (Ultra-Light Lightmass-Style Full-Res Depth/Normal-Aware GI Apply)

MNR_BIND(1, 0) Texture2D<float4> uDepth;
MNR_BIND(2, 0) Texture2D<float4> uNormalRoughness;
MNR_BIND(3, 0) Texture2D<float4> uAlbedo;
MNR_BIND(4, 0) Texture2D<float4> uAoBuffer;
MNR_BIND(5, 0) Texture2D<float4> uResolveGi;
MNR_BIND(6, 0) Texture2D<float4> uResolveNorm;

MNR_BIND(7, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uSceneColor;
MNR_BIND(8, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uIndirectGi;

[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID) {
    int2 px = int2(dispatchId.xy);
    int rw = int(gridAndRenderSize.z + 0.5);
    int rh = int(gridAndRenderSize.w + 0.5);
    if (px.x >= rw || px.y >= rh) return;

    float depth = uDepth.Load(int3(px, 0)).r;
    if (depth <= 1e-5) {
        uIndirectGi[px] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    int resW = int(resolveSizeAndInv.x + 0.5);
    int resH = int(resolveSizeAndInv.y + 0.5);
    float3 indirectIrradiance;

    if (resW == rw && resH == rh) {
        indirectIrradiance = uResolveGi.Load(int3(px, 0)).rgb;
    } else {
        float3 nRaw = uNormalRoughness.Load(int3(px, 0)).xyz;
        float nLen = length(nRaw);
        float3 N = (nLen > 1e-4) ? (nRaw / nLen) : float3(0.0, 1.0, 0.0);

        float2 uv = (float2(px) + 0.5) / float2(float(rw), float(rh));
        float2 rPos = uv * float2(float(resW), float(resH)) - 0.5;
        int2 baseRp = int2(floor(rPos));
        float2 f = clamp(rPos - float2(baseRp), float2(0.0, 0.0), float2(1.0, 1.0));
        int2 maxRp = int2(resW - 1, resH - 1);

        float invDepth = 1.0 / max(depth, 1e-4);
        float3 sumGi = float3(0.0, 0.0, 0.0);
        float sumW = 0.0;
        float3 bestGi = float3(0.0, 0.0, 0.0);
        float bestW = -1.0;

        [unroll]
        for (int dy = 0; dy <= 1; ++dy) {
            float wy = (dy == 0) ? (1.0 - f.y) : f.y;
            [unroll]
            for (int dx = 0; dx <= 1; ++dx) {
                float wx = (dx == 0) ? (1.0 - f.x) : f.x;
                int2 rp = clamp(baseRp + int2(dx, dy), int2(0, 0), maxRp);

                float4 giD = uResolveGi.Load(int3(rp, 0));
                float4 rnV = uResolveNorm.Load(int3(rp, 0));
                if (rnV.w < 0.5) continue;

                float3 rn = rnV.xyz * 2.0 - 1.0;
                float nDot = max(dot(N, rn), 0.0);
                float wNorm = nDot * nDot;
                wNorm *= wNorm;

                float relD = abs(depth - giD.a) * invDepth;
                float wDepth = 1.0 / (1.0 + relD * relD * 220.0);
                float geomW = wDepth * (wNorm + 1e-4);

                if (geomW > bestW) {
                    bestW = geomW;
                    bestGi = giD.rgb;
                }

                float w = (wx * wy + 1e-4) * wDepth * wNorm;
                sumGi += giD.rgb * w;
                sumW += w;
            }
        }

        indirectIrradiance = (sumW > 1e-4) ? (sumGi / sumW) : bestGi;
    }

    if (any(isnan(indirectIrradiance)) || any(isinf(indirectIrradiance))) {
        indirectIrradiance = float3(0.0, 0.0, 0.0);
    }
    indirectIrradiance = clamp(indirectIrradiance, float3(0.0, 0.0, 0.0), float3(32.0, 32.0, 32.0));

    float ao = clamp(uAoBuffer.Load(int3(px, 0)).r, 0.04, 1.0);
    uIndirectGi[px] = float4(indirectIrradiance * ao, 1.0);

    float4 directRgba = uSceneColor[px];
    if (directRgba.a < 0.5) {
        float4 albMet = uAlbedo.Load(int3(px, 0));
        float3 albedo = albMet.rgb;
        float metallic = clamp(albMet.a, 0.0, 1.0);

        float3 mbAo = MultiBounceAO(ao, albedo);
        float3 diffuseGi = indirectIrradiance * mbAo * albedo * (1.0 - metallic);
        uSceneColor[px] = float4(directRgba.rgb + diffuseGi, directRgba.a);
    }
}
