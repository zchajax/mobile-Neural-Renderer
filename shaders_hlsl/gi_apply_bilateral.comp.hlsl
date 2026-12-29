#include "common/gi_common.hlsli"

// Step 3.1 of NeuralGiPass (Resolution-Decoupled Capped GI Bilateral Resolve + 4x4 Coplanar Infill Coalescing)

MNR_BIND(1, 0) Texture2D<float4> uDepth;
MNR_BIND(2, 0) Texture2D<float4> uNormalRoughness;
MNR_BIND(3, 0) Texture2D<float4> uGridRgb;
MNR_BIND(4, 0) Texture2D<float4> uGridPos;
MNR_BIND(5, 0) Texture2D<float4> uGridNorm;

MNR_BIND(6, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uResolveGi;
MNR_BIND(7, 0) [[vk::image_format("rgba8")]]   RWTexture2D<float4> uResolveNorm;

// Byte layout (16B header + uint2[] items):
//   0: dispatchX, 4: dispatchY, 8: dispatchZ, 12: itemCount, 16 + i*8: uint2(packedRep, mask)
MNR_BIND(8, 0) RWByteAddressBuffer uInfill;

groupshared float4 sPosNeed[64];
groupshared float4 sNorm[64];
groupshared uint2  sWgItems[64];
groupshared uint   sWgCount;
groupshared uint   sWgBaseIdx;

[numthreads(8, 8, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID, uint3 dispatchId : SV_DispatchThreadID) {
    uint lx = localId.x;
    uint ly = localId.y;
    uint lid = ly * 8u + lx;
    int2 rPx = int2(dispatchId.xy);
    int resW = int(resolveSizeAndInv.x + 0.5);
    int resH = int(resolveSizeAndInv.y + 0.5);
    int rw = int(gridAndRenderSize.z + 0.5);
    int rh = int(gridAndRenderSize.w + 0.5);

    if (lid == 0u) {
        sWgCount = 0u;
        sWgBaseIdx = 0u;
    }
    sPosNeed[lid] = float4(0.0, 0.0, 0.0, 0.0);
    sNorm[lid] = float4(0.0, 1.0, 0.0, 0.0);

    // Stage 1: Evaluate 2x2 L2-cached 3D-coplanar bilateral NPU GI per resolve texel
    if (rPx.x < resW && rPx.y < resH) {
        float2 rUv = (float2(rPx) + 0.5) * resolveSizeAndInv.zw;
        int2 srcPx = (resW == rw && resH == rh)
                         ? rPx
                         : clamp(int2(floor(rUv * float2(float(rw), float(rh)))), int2(0, 0), int2(rw - 1, rh - 1));

        float depth = uDepth.Load(int3(srcPx, 0)).r;
        if (depth <= 1e-5) {
            uResolveGi[rPx] = float4(0.0, 0.0, 0.0, 0.0);
            uResolveNorm[rPx] = float4(0.5, 0.5, 0.5, 0.0);
        } else {
            float2 srcUv = (float2(srcPx) + 0.5) / float2(float(rw), float(rh));
            float3 nRaw = uNormalRoughness.Load(int3(srcPx, 0)).xyz;
            float nRawLen = length(nRaw);
            float3 N = (nRawLen > 1e-4) ? (nRaw / nRawLen) : float3(0.0, 1.0, 0.0);

            float4 clipPos = float4(srcUv * 2.0 - 1.0, depth, 1.0);
            float4 worldH = mul(invViewProj, clipPos);
            float3 worldPos = worldH.xyz / max(abs(worldH.w), 1e-5) * sign(worldH.w);
            float3 pCurr = clamp((worldPos - sceneCenter.xyz) * sceneInvHalfExtent.xyz, float3(-1.0, -1.0, -1.0), float3(1.0, 1.0, 1.0));
            float3 halfExtent = 1.0 / max(sceneInvHalfExtent.xyz, float3(1e-4, 1e-4, 1e-4));

            float4 reprojClip = mul(reprojViewProj, float4(worldPos, 1.0));
            bool inReprojBounds = false;
            float2 sampleUv = srcUv;
            if (reprojClip.w > 1e-4) {
                float2 cand = (reprojClip.xy / reprojClip.w) * 0.5 + 0.5;
                if (cand.x >= 0.0 && cand.x <= 1.0 && cand.y >= 0.0 && cand.y <= 1.0) {
                    sampleUv = cand;
                    inReprojBounds = true;
                }
            }

            float3 giSum = float3(0.0, 0.0, 0.0);
            float wSum = 0.0;
            float trust = 0.0;

            if (inReprojBounds) {
                int giW = int(gridAndRenderSize.x + 0.5);
                int giH = int(gridAndRenderSize.y + 0.5);
                int2 maxGp = int2(giW - 1, giH - 1);

                float2 gPos = sampleUv * float2(float(giW), float(giH)) - 0.5;
                int2 baseGp = int2(floor(gPos));
                float2 fFrac = clamp(gPos - float2(baseGp), float2(0.0, 0.0), float2(1.0, 1.0));

                float gridRatio = max(float(resW) / max(float(giW), 1.0), float(resH) / max(float(giH), 1.0)) * 0.5;
                float posDecay = 6.0 / max(gridRatio * gridRatio, 1.0);

                float maxGeomScore = 0.0;
                float todTrustSum = 0.0;
                float todWeightSum = 0.0;

                [unroll]
                for (int dy = 0; dy <= 1; ++dy) {
                    float wy = (dy == 0) ? (1.0 - fFrac.y) : fFrac.y;
                    [unroll]
                    for (int dx = 0; dx <= 1; ++dx) {
                        float wx = (dx == 0) ? (1.0 - fFrac.x) : fFrac.x;
                        int2 gp = clamp(baseGp + int2(dx, dy), int2(0, 0), maxGp);

                        float4 posV = uGridPos.Load(int3(gp, 0));
                        if (posV.w < 0.5) continue;

                        float3 nTap = uGridNorm.Load(int3(gp, 0)).xyz;
                        float4 rgbTod = uGridRgb.Load(int3(gp, 0));

                        float3 dWorld = (pCurr - posV.xyz) * halfExtent;
                        float distSq = dot(dWorld, dWorld);
                        float planeDist = abs(dot(dWorld, N));
                        float wPos = exp(-distSq * posDecay) * exp(-planeDist * planeDist * 160.0);
                        float nDot = max(dot(N, nTap), 0.0);
                        float wNorm = pow(nDot, 16.0);
                        float geomScore = wPos * wNorm;
                        maxGeomScore = max(maxGeomScore, geomScore);

                        float bilW = wx * wy + 1e-4;
                        float w = bilW * geomScore;
                        giSum += rgbTod.rgb * w;
                        wSum += w;
                        todTrustSum += rgbTod.a * bilW;
                        todWeightSum += bilW;
                    }
                }

                float todTrust = (todWeightSum > 1e-5) ? (todTrustSum / todWeightSum) : 0.0;
                trust = smoothstep(0.05, 0.22, maxGeomScore) * smoothstep(0.02, 0.12, wSum) * todTrust;
            }

            uResolveNorm[rPx] = float4(N * 0.5 + 0.5, 1.0);

            if (inReprojBounds && trust >= 0.85) {
                float3 indirectIrradiance = clamp(giSum / max(wSum, 1e-5) * sceneCenter.w, float3(0.0, 0.0, 0.0), float3(32.0, 32.0, 32.0));
                uResolveGi[rPx] = float4(indirectIrradiance, depth);
            } else {
                float3 npuGi = (inReprojBounds && wSum > 1e-5) ? (giSum / wSum) : float3(0.0, 0.0, 0.0);
                float blendTrust = (inReprojBounds && wSum > 1e-5) ? trust : 0.0;
                uResolveGi[rPx] = float4(npuGi, blendTrust);
                sPosNeed[lid] = float4(worldPos, 1.0);
                sNorm[lid] = float4(N, 0.0);
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    // Stage 2: 4 sub-tile leaders partition each 4x4 sub-tile into disjoint coplanar clusters
    if ((lx & 3u) == 0u && (ly & 3u) == 0u) {
        uint rem = 0u;
        [unroll]
        for (uint dy = 0u; dy < 4u; ++dy) {
            [unroll]
            for (uint dx = 0u; dx < 4u; ++dx) {
                uint tLid = (ly + dy) * 8u + (lx + dx);
                if (sPosNeed[tLid].w > 0.5) {
                    rem |= (1u << (dy * 4u + dx));
                }
            }
        }

        while (rem != 0u) {
            uint seedBit = ((rem & (1u << 5u)) != 0u)  ? 5u
                         : ((rem & (1u << 10u)) != 0u) ? 10u
                                                       : firstbitlow(rem);
            uint sdx = seedBit & 3u;
            uint sdy = seedBit >> 2u;
            uint seedLid = (ly + sdy) * 8u + (lx + sdx);
            float3 seedPos = sPosNeed[seedLid].xyz;
            float3 seedN = sNorm[seedLid].xyz;

            uint groupMask = (1u << seedBit);
            uint scan = rem & ~groupMask;
            while (scan != 0u) {
                uint b = firstbitlow(scan);
                scan &= (scan - 1u);
                uint bLid = (ly + (b >> 2u)) * 8u + (lx + (b & 3u));
                float3 dW = sPosNeed[bLid].xyz - seedPos;
                float3 bN = sNorm[bLid].xyz;
                float planeDist = abs(dot(dW, seedN));
                if (dot(bN, seedN) > 0.90 && planeDist < 0.08 && dot(dW, dW) < 0.64) {
                    groupMask |= (1u << b);
                }
            }

            rem &= ~groupMask;
            uint repX = groupId.x * 8u + lx + sdx;
            uint repY = groupId.y * 8u + ly + sdy;
            uint slot;
            InterlockedAdd(sWgCount, 1u, slot);
            sWgItems[slot] = uint2((repX & 0xFFFFu) | (repY << 16u), groupMask);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    // Stage 3: Single batched global atomic per 8x8 workgroup
    uint wgCount = sWgCount;
    uint maxItems = uint(max(resW, 0)) * uint(max(resH, 0));
    if (lid == 0u && wgCount > 0u && maxItems > 0u) {
        uint base;
        uInfill.InterlockedAdd(12u, wgCount, base);
        sWgBaseIdx = base;
        uint clampedEnd = (base < maxItems) ? min(base + wgCount, maxItems) : maxItems;
        if (clampedEnd > 0u) {
            uInfill.InterlockedMax(0u, (clampedEnd + 63u) >> 6u);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    // Stage 4: Parallel coalesced write of workgroup items into global indirect infill buffer
    if (lid < wgCount) {
        uint dstIdx = sWgBaseIdx + lid;
        if (dstIdx < maxItems) {
            uInfill.Store2(16u + dstIdx * 8u, sWgItems[lid]);
        }
    }
}
