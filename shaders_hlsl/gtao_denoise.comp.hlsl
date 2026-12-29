#include "common/scene_common.hlsli"

// Mobile TBDR Edge-Aware 5x5 LDS Bilateral + Motion-Reprojected Temporal Denoise for GTAO
MNR_BIND(0, 0) cbuffer GtaoUBO {
    float4x4 view;
    float4   projUnproj;        // xy = 2/p00, 2/p11; zw = (-1+p20)/p00, (-1+p21)/p11
    float4   depthUnproj;       // x = p32, y = p22, zw = currJitterUv - prevJitterUv
    float4   renderSizeInvSize; // xy = renderExtent, zw = 1 / renderExtent
    float4   params;            // x = worldRadius, y = intensityPower, z = projScaleY, w = reserved
    float4   flags;             // x = applyToSceneColorDirect, y = historyValid, z = halfResEnabled, w = unused
    float4   aoRawSizeInvSize;  // xy = aoRawActiveExtent, zw = 1 / aoRawActiveExtent
};

MNR_BIND(1, 0) Texture2D<float4> uRawAo;
MNR_BIND(2, 0) Texture2D<float4> uDepth;
MNR_BIND(3, 0) Texture2D<float4> uNormalRoughness;
MNR_BIND(4, 0) Texture2D<float4> uAlbedo;
MNR_BIND(5, 0) [[vk::image_format("r8")]]      RWTexture2D<float4> uAoOut;
MNR_BIND(6, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uSceneColor;
MNR_BIND(7, 0) Texture2D<float4> uAoHistory;
MNR_BIND(8, 0) Texture2D<float4> uMotionVectors;
MNR_BIND(9, 0) SamplerState      uLinearSampler;

// 12x12 cooperative workgroup tile (8x8 output + 2px apron on each side = 144 texels, 2.8 KB LDS)
groupshared float  sAo[144];
groupshared float  sZ[144];
groupshared float3 sN[144];

float LinearizeDepth(float depth) {
    return max(depthUnproj.x / max(depth + depthUnproj.y, 1e-6), 0.05);
}

[numthreads(8, 8, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID, uint3 dispatchId : SV_DispatchThreadID) {
    int rw = int(renderSizeInvSize.x + 0.5);
    int rh = int(renderSizeInvSize.y + 0.5);
    bool halfRes = flags.z > 0.5;
    int2 rawMax = int2(max(int(aoRawSizeInvSize.x + 0.5) - 1, 0),
                       max(int(aoRawSizeInvSize.y + 0.5) - 1, 0));
    int2 tileOrigin = int2(groupId.xy) * 8 - int2(2, 2);
    uint localIdx = localId.y * 8u + localId.x;

    for (uint idx = localIdx; idx < 144u; idx += 64u) {
        int tx = int(idx % 12u);
        int ty = int(idx / 12u);
        int2 sp = clamp(tileOrigin + int2(tx, ty), int2(0, 0), int2(rw - 1, rh - 1));
        float d = uDepth.Load(int3(sp, 0)).r;
        if (d <= 1e-5) {
            sZ[idx] = -1.0;
            sAo[idx] = 1.0;
            sN[idx] = float3(0.0, 0.0, 0.0);
        } else {
            sZ[idx] = LinearizeDepth(d);
            int2 aoCoord = halfRes ? clamp(sp >> 1, int2(0, 0), rawMax) : sp;
            sAo[idx] = uRawAo.Load(int3(aoCoord, 0)).r;
            sN[idx] = normalize(uNormalRoughness.Load(int3(sp, 0)).xyz + float3(1e-6, 1e-6, 1e-6));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    int2 px = int2(dispatchId.xy);
    if (px.x >= rw || px.y >= rh) return;

    int cx = int(localId.x) + 2;
    int cy = int(localId.y) + 2;
    int cIdx = cy * 12 + cx;
    float zC = sZ[cIdx];
    if (zC < 0.0) {
        uAoOut[px] = float4(1.0, 1.0, 1.0, 1.0);
        return;
    }
    float3 nC = sN[cIdx];

    float aoSum = 0.0;
    float aoSqSum = 0.0;
    float wSum = 0.0;
    float invDepthSigma = 1.0 / max(zC * 0.06, 0.03);

    int stepXY = halfRes ? 2 : 1;
    int startX = halfRes ? (((px.x & 1) == 0) ? -2 : -1) : -2;
    int startY = halfRes ? (((px.y & 1) == 0) ? -2 : -1) : -2;

    for (int dy = startY; dy <= 2; dy += stepXY) {
        int qy = px.y + dy;
        if (qy < 0 || qy >= rh) continue;
        int rowBase = (cy + dy) * 12 + cx;
        for (int dx = startX; dx <= 2; dx += stepXY) {
            int qx = px.x + dx;
            if (qx < 0 || qx >= rw) continue;
            int qIdx = rowBase + dx;
            float zQ = sZ[qIdx];
            if (zQ < 0.0) continue;

            float relDepthDiff = abs(zC - zQ) * invDepthSigma;
            float wDepth = exp(-relDepthDiff * relDepthDiff);
            float wNorm = pow(max(dot(nC, sN[qIdx]), 0.0), 12.0);
            float wSpatial = exp(-float(dx * dx + dy * dy) * 0.14);
            float w = wSpatial * wDepth * wNorm;

            float aoQ = sAo[qIdx];
            aoSum += aoQ * w;
            aoSqSum += aoQ * aoQ * w;
            wSum += w;
        }
    }

    float aoSpatial = (wSum > 1e-5) ? clamp(aoSum / wSum, 0.04, 1.0) : sAo[cIdx];
    float aoVar = (wSum > 1e-5) ? max(aoSqSum / wSum - aoSpatial * aoSpatial, 0.0) : 0.0;
    float aoStd = sqrt(aoVar);

    float ao = aoSpatial;
    if (flags.y > 0.5) {
        float2 uvC = (float2(px) + 0.5) * renderSizeInvSize.zw;
        float2 motion = uMotionVectors.Load(int3(px, 0)).rg;
        float2 prevUv = uvC + motion + depthUnproj.zw;
        if (prevUv.x >= 0.0 && prevUv.x <= 1.0 && prevUv.y >= 0.0 && prevUv.y <= 1.0 &&
            abs(motion.x) < 1.5 && abs(motion.y) < 1.5) {
            float aoPrev = uAoHistory.SampleLevel(uLinearSampler, prevUv, 0.0).r;
            float motionPx = length(motion * renderSizeInvSize.xy);
            float motionFactor = clamp(motionPx * 0.30, 0.0, 1.0);

            float halfRange = max(lerp(2.0, 1.0, motionFactor) * aoStd, lerp(0.035, 0.015, motionFactor));
            float aoPrevClamped = clamp(aoPrev, max(0.04, aoSpatial - halfRange), min(1.0, aoSpatial + halfRange));

            float diffDisocc = clamp((abs(aoPrev - aoSpatial) - 0.15) * 4.0, 0.0, 1.0) * motionFactor;
            float histWeight = lerp(0.86, 0.50, motionFactor) * (1.0 - 0.75 * diffDisocc);
            ao = lerp(aoSpatial, aoPrevClamped, histWeight);
        }
    }

    ao = clamp(ao, 0.04, 1.0);
    uAoOut[px] = float4(ao, ao, ao, 1.0);

    if (flags.x > 0.5) {
        float4 directRgba = uSceneColor[px];
        float3 albedo = uAlbedo.Load(int3(px, 0)).rgb;
        float3 mbAo = MultiBounceAO(ao, albedo);
        float3 factor = lerp(float3(1.0, 1.0, 1.0), mbAo, 0.55);
        uSceneColor[px] = float4(directRgba.rgb * factor, directRgba.a);
    }
}
