#include "common/gi_common.hlsli"

// Step 3.0 of NeuralGiPass (Coarse-Grid NCHW SSBO -> L2-Resident 2D Hardware-Tiled RGBA16F Textures)

MNR_BIND(1, 0) StructuredBuffer<uint> uInTensorU32;
MNR_BIND(2, 0) StructuredBuffer<uint> uOutTensorU32;

MNR_BIND(3, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uGridRgb;
MNR_BIND(4, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uGridPos;
MNR_BIND(5, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uGridNorm;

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

float ReadOutCh(uint c, uint idx, uint stride, uint fmt) {
    if (fmt == 0u) {
        return asfloat(uOutTensorU32[c * stride + idx]);
    } else if (fmt == 1u) {
        uint e = idx * 3u + c;
        float2 h = MnrUnpackHalf2x16(uOutTensorU32[e >> 1u]);
        return ((e & 1u) == 0u) ? h.x : h.y;
    } else {
        uint e = c * stride + idx;
        float2 h = MnrUnpackHalf2x16(uOutTensorU32[e >> 1u]);
        return ((e & 1u) == 0u) ? h.x : h.y;
    }
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID) {
    int2 gp = int2(dispatchId.xy);
    uint giW = uint(gridAndRenderSize.x + 0.5);
    uint giH = uint(gridAndRenderSize.y + 0.5);
    if (uint(gp.x) >= giW || uint(gp.y) >= giH) return;

    uint stride = giW * giH;
    uint idx = uint(gp.y) * giW + uint(gp.x);
    uint inFmt = uint(uv2Params.z + 0.5);
    uint outFmt = uint(uv2Params.w + 0.5);

    float3 nRaw = float3(
        ReadInCh(3u, idx, stride, inFmt),
        ReadInCh(4u, idx, stride, inFmt),
        ReadInCh(5u, idx, stride, inFmt)
    );
    float nLen = length(nRaw);
    if (nLen < 0.1 || any(isnan(nRaw)) || any(isinf(nRaw))) {
        uGridRgb[gp] = float4(0.0, 0.0, 0.0, 0.0);
        uGridPos[gp] = float4(0.0, 0.0, 0.0, 0.0);
        uGridNorm[gp] = float4(0.0, 1.0, 0.0, 0.0);
        return;
    }

    float3 pTap = float3(
        ReadInCh(0u, idx, stride, inFmt),
        ReadInCh(1u, idx, stride, inFmt),
        ReadInCh(2u, idx, stride, inFmt)
    );
    if (any(isnan(pTap)) || any(isinf(pTap))) pTap = float3(0.0, 0.0, 0.0);

    float3 tapSunDir = float3(
        ReadInCh(24u, idx, stride, inFmt),
        ReadInCh(25u, idx, stride, inFmt),
        ReadInCh(26u, idx, stride, inFmt)
    );
    float3 tapSunRad = float3(
        ReadInCh(27u, idx, stride, inFmt),
        ReadInCh(28u, idx, stride, inFmt),
        ReadInCh(29u, idx, stride, inFmt)
    );
    float2 tapSkyRB = float2(
        ReadInCh(30u, idx, stride, inFmt),
        ReadInCh(31u, idx, stride, inFmt)
    );
    float2 currSkyRB = float2(todSunDirSkyR.w, todSunRadSkyB.w);

    float sunDiff = length(todSunRadSkyB.xyz - tapSunRad) +
                    length(todSunDirSkyR.xyz - tapSunDir) * 0.5;
    float skyAbs = length(currSkyRB - tapSkyRB);
    float skyRel = skyAbs / max(max(length(currSkyRB), length(tapSkyRB)), 0.08);

    float sunTrust = (isnan(sunDiff) || isinf(sunDiff))
                         ? 0.0
                         : (1.0 - smoothstep(0.04, 0.12, sunDiff));
    float skyTrust = (isnan(skyAbs) || isinf(skyAbs) || isnan(skyRel) || isinf(skyRel))
                         ? 0.0
                         : (1.0 - smoothstep(0.025, 0.08, skyAbs)) *
                           (1.0 - smoothstep(0.15, 0.32, skyRel));
    float todTrust = min(sunTrust, skyTrust);

    float3 rgb = float3(
        ReadOutCh(0u, idx, stride, outFmt),
        ReadOutCh(1u, idx, stride, outFmt),
        ReadOutCh(2u, idx, stride, outFmt)
    );
    if (any(isnan(rgb)) || any(isinf(rgb))) rgb = float3(0.0, 0.0, 0.0);
    rgb = clamp(rgb, float3(0.0, 0.0, 0.0), float3(32.0, 32.0, 32.0));

    uGridRgb[gp] = float4(rgb, todTrust);
    uGridPos[gp] = float4(pTap, 1.0);
    uGridNorm[gp] = float4(nRaw / nLen, 0.0);
}
