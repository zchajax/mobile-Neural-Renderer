// Ultra-lean (~20-register, full mobile wave occupancy) full-resolution 2x2 coplanar joint-bilateral
// upsample + composite. Rare (~1-2%) edge/jamb pixels with no coplanar low-res neighbor are batched
// into uEdgeQueue for zero-leak pixel-exact recovery by lab_gi_edge_recover.comp (DispatchIndirect).
//   uOutIndirect   = G (linear RGB irradiance / pi, strictly 0 in sealed rooms & black)
//   uOutLitLinear  = rho * (D + G)
//   uOutSceneColor = display visualization (LitFinal / DirectD / IndirectG / ... / SplitDirectGi)
#include "common/rhi_compat.hlsli"

MNR_BIND(0, 0) Texture2D<float4> uDepth;
MNR_BIND(1, 0) Texture2D<float4> uNormalRoughness;
MNR_BIND(2, 0) Texture2D<float4> uAlbedo;
MNR_BIND(3, 0) Texture2D<uint>   uObjectId;
MNR_BIND(4, 0) Texture2D<float4> uLabDirect;
MNR_BIND(5, 0) Texture2D<float4> uIndirectHalf;
MNR_BIND(6, 0) StructuredBuffer<uint4> labIn;

MNR_BIND(7, 0) cbuffer LabGiCompositeUbo {
    float4x4 invViewProj;
    float4   renderSizeInvSize; // xy = fullSize, zw = 1 / fullSize
    uint4    halfSizeAndMode;   // x = lowW, y = lowH, z = inspectMode, w = useExactAlbedoById
    float4   splitAndParams;    // x = splitPosition [0..1], y = reconDiv (2 or 4), z = repOff, w = maxEdgeItems
};

MNR_BIND(8, 0)  [[vk::image_format("rgba32f")]] RWTexture2D<float4> uOutIndirect;
MNR_BIND(9, 0)  [[vk::image_format("rgba32f")]] RWTexture2D<float4> uOutLitLinear;
MNR_BIND(10, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uOutSceneColor;
MNR_BIND(11, 0) RWByteAddressBuffer uEdgeQueue;

groupshared uint sWgCount;
groupshared uint sWgBase;
groupshared uint sWgPx[64];

inline float SanitizeNonNeg(float v) {
    return (isnan(v) || isinf(v) || v < 0.0) ? 0.0 : v;
}

inline float3 SanitizeNonNeg3(float3 v) {
    return float3(SanitizeNonNeg(v.x), SanitizeNonNeg(v.y), SanitizeNonNeg(v.z));
}

inline float3 ReconstructWorldPos(int2 px, float depth) {
    float2 uv = (float2(px) + 0.5) * renderSizeInvSize.zw;
    float4 clip = float4(uv * 2.0 - 1.0, depth, 1.0);
    float4 worldH = mul(invViewProj, clip);
    float invW = (abs(worldH.w) > 1e-12) ? (1.0 / worldH.w) : 0.0;
    return worldH.xyz * invW;
}

inline float3 ObjectIdFalseColor(uint id) {
    if (id == 0u) return float3(0.0, 0.0, 0.0);
    float r = frac(sin(float(id) * 12.9898 + 1.0) * 43758.5453);
    float g = frac(sin(float(id) * 78.2330 + 2.0) * 43758.5453);
    float b = frac(sin(float(id) * 39.4250 + 3.0) * 43758.5453);
    return float3(0.18, 0.18, 0.18) + 0.78 * float3(r, g, b);
}

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint lane : SV_GroupIndex) {
    if (lane == 0u) sWgCount = 0u;
    GroupMemoryBarrierWithGroupSync();

    int2 px = int2(gid.xy * 8u + gtid.xy);
    int2 fullSz = int2(renderSizeInvSize.xy + 0.5);
    bool inBounds = (px.x < fullSz.x) && (px.y < fullSz.y);

    if (inBounds) {
        float depth = uDepth.Load(int3(px, 0)).r;
        uint objId = uObjectId.Load(int3(px, 0));
        if (depth <= 0.0 || objId == 0u) {
            uOutIndirect[px]   = float4(0.0, 0.0, 0.0, 0.0);
            uOutLitLinear[px]  = float4(0.0, 0.0, 0.0, 0.0);
            uOutSceneColor[px] = float4(0.0, 0.0, 0.0, 1.0);
        } else {
            float3 P = ReconstructWorldPos(px, depth);
            float3 rawN = uNormalRoughness.Load(int3(px, 0)).xyz;
            float n2 = dot(rawN, rawN);
            float3 N = (n2 > 1e-8) ? (rawN * rsqrt(n2)) : float3(0.0, 1.0, 0.0);

            float3 rho = uAlbedo.Load(int3(px, 0)).rgb;
            if (halfSizeAndMode.w != 0u) {
                uint nBoxes = labIn[0].x;
                [loop]
                for (uint b = 0u; b < nBoxes; ++b) {
                    uint base = 4u + b * 5u;
                    if (labIn[base].w == objId) {
                        rho = asfloat(labIn[base + 2].xyz);
                        break;
                    }
                }
            }

            float3 D = SanitizeNonNeg3(uLabDirect.Load(int3(px, 0)).rgb);

            // Enclosing 2x2 strictly-coplanar joint-bilateral upsample with midpoint occluder guard
            int2 lowSz = int2(halfSizeAndMode.xy);
            int reconDiv = max(int(splitAndParams.y + 0.5), 1);
            int repOff   = max(int(splitAndParams.z + 0.5), 0);

            float2 fCoord = (float2(px) - float(repOff)) / float(reconDiv);
            float2 maxLow = float2(max(lowSz.x - 1, 0), max(lowSz.y - 1, 0));
            float2 fClamp = clamp(fCoord, float2(0.0, 0.0), maxLow);
            int2   h0     = int2(floor(fClamp));
            float2 frac2  = saturate(fClamp - float2(h0));

            float maxDist2 = (reconDiv >= 4) ? 2.25 : 0.64;
            float depthTol = ((reconDiv >= 4) ? 0.08 : 0.05) * max(depth, 1e-4);

            float3 sumG = float3(0.0, 0.0, 0.0);
            float sumW = 0.0;

            [unroll]
            for (int dy = 0; dy <= 1; ++dy) {
                float wy = (dy == 0) ? (1.0 - frac2.y) : frac2.y;
                [unroll]
                for (int dx = 0; dx <= 1; ++dx) {
                    int2 hpx = h0 + int2(dx, dy);
                    if (hpx.x >= lowSz.x || hpx.y >= lowSz.y) continue;

                    int2 repPx = min(hpx * reconDiv + repOff, fullSz - 1);
                    uint idH = uObjectId.Load(int3(repPx, 0));
                    float depthH = uDepth.Load(int3(repPx, 0)).r;
                    if (idH == 0u || depthH <= 0.0) continue;
                    if (abs(depth - depthH) > depthTol) continue;

                    // Two-tap intermediate screen-space occluder guard (catches even 2px thin dividers across div=4 spans)
                    int2 q1Px = (px * 2 + repPx) / 3;
                    int2 q2Px = (px + repPx * 2) / 3;
                    uint idQ1 = uObjectId.Load(int3(q1Px, 0));
                    uint idQ2 = uObjectId.Load(int3(q2Px, 0));
                    if ((idQ1 != objId && idQ1 != idH) || (idQ2 != objId && idQ2 != idH)) continue;

                    float3 rawNH = uNormalRoughness.Load(int3(repPx, 0)).xyz;
                    float n2H = dot(rawNH, rawNH);
                    float3 NH = (n2H > 1e-8) ? (rawNH * rsqrt(n2H)) : float3(0.0, 1.0, 0.0);
                    float cosN = dot(N, NH);
                    if (cosN < 0.90) continue;

                    float3 PH = ReconstructWorldPos(repPx, depthH);
                    float3 dP = PH - P;
                    float dist2 = dot(dP, dP);
                    if (dist2 > maxDist2) continue;

                    float planeDist = abs(dot(dP, N));
                    if (planeDist > ((idH == objId) ? 0.06 : 0.015)) continue;

                    float4 gSample = uIndirectHalf.Load(int3(hpx, 0));
                    if (gSample.w < 0.5) continue;

                    float wx = (dx == 0) ? (1.0 - frac2.x) : frac2.x;
                    float wSpat = max(wx * wy, 0.01);
                    float wPlane = 1.0 / (1.0 + planeDist * planeDist * 2500.0);
                    float c2 = cosN * cosN;
                    float c4 = c2 * c2;
                    float wNrm = c4 * c4;
                    float w = wSpat * wPlane * wNrm;
                    sumG += w * SanitizeNonNeg3(gSample.rgb);
                    sumW += w;
                }
            }

            float3 G = float3(0.0, 0.0, 0.0);
            if (sumW > 1e-6) {
                G = SanitizeNonNeg3(sumG / sumW);
            } else if (labIn[0].y > 0u && labIn[0].z > 0u) {
                // Enqueue edge/jamb pixel for exact zero-leak recovery by lab_gi_edge_recover.comp
                uint slot;
                InterlockedAdd(sWgCount, 1u, slot);
                sWgPx[slot] = (uint(px.x) & 0xFFFFu) | (uint(px.y) << 16u);
            }

            float3 Lo = rho * (D + G);
            uOutIndirect[px]  = float4(G, 1.0);
            uOutLitLinear[px] = float4(Lo, 1.0);

            uint inspectMode = halfSizeAndMode.z;
            float3 disp = Lo;
            if (inspectMode == 1u) {
                disp = D;
            } else if (inspectMode == 2u) {
                disp = G;
            } else if (inspectMode == 3u) {
                disp = ObjectIdFalseColor(objId);
            } else if (inspectMode == 4u) {
                disp = N * 0.5 + 0.5;
            } else if (inspectMode == 5u) {
                float dv = clamp(depth * 8.0, 0.0, 1.0);
                disp = float3(dv, dv, dv);
            } else if (inspectMode == 6u) {
                disp = rho;
            } else if (inspectMode == 7u) {
                float u = (float(px.x) + 0.5) * renderSizeInvSize.z;
                float splitX = clamp(splitAndParams.x, 0.0, 1.0);
                if (abs(u - splitX) < renderSizeInvSize.z * 1.5) {
                    disp = float3(1.0, 0.85, 0.25);
                } else {
                    disp = (u < splitX) ? (rho * D) : Lo;
                }
            }
            uOutSceneColor[px] = float4(disp, 1.0);
        }
    }

    // Uniform workgroup flush to uEdgeQueue (single global InterlockedAdd per 8x8 tile)
    GroupMemoryBarrierWithGroupSync();
    uint wgCount = sWgCount;
    uint maxItems = uint(max(splitAndParams.w + 0.5, 0.0));
    if (lane == 0u && wgCount > 0u && maxItems > 0u) {
        uint base;
        uEdgeQueue.InterlockedAdd(12u, wgCount, base);
        sWgBase = base;
        uint clampedEnd = (base < maxItems) ? min(base + wgCount, maxItems) : maxItems;
        if (clampedEnd > 0u) {
            uEdgeQueue.InterlockedMax(0u, (clampedEnd + 63u) >> 6u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < wgCount) {
        uint dst = sWgBase + lane;
        if (dst < maxItems) {
            uEdgeQueue.Store(16u + dst * 4u, sWgPx[lane]);
        }
    }
}
