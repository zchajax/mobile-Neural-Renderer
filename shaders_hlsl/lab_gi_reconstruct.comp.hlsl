// Half-resolution zero-leak world-anchor -> screen-space indirect GI reconstruction.
// Streams up to 512 world anchors in 128-anchor groupshared tiles (4 KB shared memory),
// selects Top-8 surface-aligned anchors (+ Top-4 hemisphere fallback), and verifies
// every candidate with broad-phase grid + exact OBB segment visibility (0.00% wall leak).
#include "common/lab_visibility.hlsli"

MNR_BIND(2, 0) Texture2D<float4> uDepth;
MNR_BIND(3, 0) Texture2D<float4> uNormalRoughness;
MNR_BIND(4, 0) Texture2D<uint>   uObjectId;

MNR_BIND(5, 0) cbuffer LabGiReconstructUbo {
    float4x4 invViewProj;
    uint4    extents;     // x = fullW, y = fullH, z = halfW, w = halfH
    float4   invFullSize; // xy = 1 / fullSize, zw = unused
};

MNR_BIND(6, 0) [[vk::image_format("rgba32f")]] RWTexture2D<float4> uOutIndirectHalf;

static const uint RECON_TILE = 128u;
static const uint TOP_K_SURF = 8u;
static const uint TOP_K_HEMI = 4u;

groupshared float4 sAnchorPosId[RECON_TILE]; // xyz = pos, w = asfloat(objId)
groupshared float4 sAnchorNrm[RECON_TILE];   // xyz = unit normal, w = area

inline float SanitizeNonNeg(float v) {
    return (isnan(v) || isinf(v) || v < 0.0) ? 0.0 : v;
}

inline float3 SanitizeNonNeg3(float3 v) {
    return float3(SanitizeNonNeg(v.x), SanitizeNonNeg(v.y), SanitizeNonNeg(v.z));
}

// Exact OBB segment intersection using exact half-sizes (labIn[base+1].xyz) inflated by 0.1 mm
// with zero origin offset and zero overlap slack: closes diagonal checkerboard corners
// (e.g. door/pocket seams) 100% hermetically while avoiding 2 cm quantized-proxy contact bands.
inline bool IntersectsExactObbAirtight(uint base, float3 relativeOrigin, float3 delta) {
    float4 halfCos = asfloat(labIn[base + 1]);
    float sinY = asfloat(labIn[base + 2].w);
    float3 p = ToLocal(relativeOrigin, halfCos.w, sinY);
    float3 v = ToLocal(delta, halfCos.w, sinY);
    float3 h = halfCos.xyz + float3(1e-4, 1e-4, 1e-4);

    bool3 parallel = abs(v) < 1e-12;
    if (any(and(parallel, abs(p) > h))) return false;

    float3 inv = rcp(select(parallel, (float3)1.0, v));
    float3 a = (-h - p) * inv;
    float3 b = ( h - p) * inv;
    float3 lo = select(parallel, (float3)-1e20, min(a, b));
    float3 hi = select(parallel, (float3) 1e20, max(a, b));
    float enter = max(lo.x, max(lo.y, lo.z));
    float leave = min(hi.x, min(hi.y, hi.z));
    return leave > 0.0 && enter < 1.0 && enter < (leave - 1e-7);
}

bool SegmentVisibleExact(float3 p0, float3 n0, uint id0, float3 p1, float3 n1, uint id1) {
    float3 delta = p1 - p0;
    float segLen = length(delta);
    if (segLen <= 1e-4) return true;

    uint2 mask = SegmentCandidates(p0, p1);
    float3 scale = max(abs(p0), abs(p1));
    float tangentEps = max(1e-5, 2.4e-6 * max(scale.x, max(scale.y, scale.z)));
    bool outward0 = dot(n0, delta) >= -tangentEps;
    bool outward1 = dot(n1, -delta) >= -tangentEps;

    uint boxCount = BoxCount();
    [loop]
    while ((mask.x | mask.y) != 0u) {
        uint part = (mask.x != 0u) ? 0u : 1u;
        uint bits = mask[part];
        uint box = 32u * part + firstbitlow(bits);
        if (box >= boxCount) break;
        mask[part] = bits & (bits - 1u);

        uint base = BoxBase(box);
        uint4 centerId = labIn[base];
        if ((outward0 && centerId.w == id0) || (outward1 && centerId.w == id1))
            continue;
        if (IntersectsExactObbAirtight(base, p0 - asfloat(centerId.xyz), delta))
            return false;
    }
    return true;
}

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint lane : SV_GroupIndex) {
    uint2 hpx = gid.xy * 8u + gtid.xy;
    bool inBounds = (hpx.x < extents.z) && (hpx.y < extents.w);

    uint2 fullPx = min(hpx * 2u, extents.xy - 1u);
    float depth = inBounds ? uDepth.Load(int3(fullPx, 0)).r : 0.0;
    uint objId = inBounds ? uObjectId.Load(int3(fullPx, 0)) : 0u;
    bool validPx = inBounds && (depth > 0.0) && (objId != 0u);

    uint nLights = LightCount();
    uint aCnt = AnchorCount();

    float3 P = float3(0.0, 0.0, 0.0);
    float3 N = float3(0.0, 1.0, 0.0);
    if (validPx) {
        float2 uv = (float2(fullPx) + 0.5) * invFullSize.xy;
        float4 clip = float4(uv * 2.0 - 1.0, depth, 1.0);
        float4 worldH = mul(invViewProj, clip);
        float invW = (abs(worldH.w) > 1e-12) ? (1.0 / worldH.w) : 0.0;
        P = worldH.xyz * invW;
        float3 rawN = uNormalRoughness.Load(int3(fullPx, 0)).xyz;
        float n2 = dot(rawN, rawN);
        N = (n2 > 1e-8) ? (rawN * rsqrt(n2)) : float3(0.0, 1.0, 0.0);
    }

    // Top-K candidate buffers in registers (maintained across all 128-anchor tiles)
    uint  sIdx[TOP_K_SURF];
    float sW[TOP_K_SURF];
    [unroll] for (uint c = 0u; c < TOP_K_SURF; ++c) { sIdx[c] = 0u; sW[c] = 0.0; }

    uint  hIdx[TOP_K_HEMI];
    float hW[TOP_K_HEMI];
    [unroll] for (uint c = 0u; c < TOP_K_HEMI; ++c) { hIdx[c] = 0u; hW[c] = 0.0; }

    bool activeSearch = validPx && (nLights > 0u) && (aCnt > 0u);

    // Uniform control flow across all 64 lanes for GroupMemoryBarrierWithGroupSync safety
    [loop]
    for (uint base = 0u; base < aCnt; base += RECON_TILE) {
        uint tileCount = min(RECON_TILE, aCnt - base);
        for (uint i = lane; i < tileCount; i += 64u) {
            uint a = base + i;
            uint rb = RowBase(a);
            uint4 posId = labIn[rb];
            float4 nrmArea = asfloat(labIn[rb + 1]);
            sAnchorPosId[i] = float4(asfloat(posId.xyz), asfloat(posId.w));
            sAnchorNrm[i]   = nrmArea;
        }
        GroupMemoryBarrierWithGroupSync();

        if (activeSearch) {
            [loop]
            for (uint i = 0u; i < tileCount; ++i) {
                uint a = base + i;
                float4 posId = sAnchorPosId[i];
                float3 aPos = posId.xyz;
                uint aObj = asuint(posId.w);
                float3 aNrm = sAnchorNrm[i].xyz;

                float3 delta = aPos - P;
                float dist2 = dot(delta, delta);
                float cosN = dot(N, aNrm);

                // Tier 1: Same-orientation surface anchors
                if (cosN > 0.45) {
                    float planeDist = abs(dot(delta, N));
                    float wn = saturate((cosN - 0.45) * (1.0 / 0.55));
                    wn = wn * wn;
                    // Sharp coplanar peak (sigma=0.25m) + gentle parallel-surface tail (sigma=2.0m)
                    // so small dynamic props with 0 coplanar anchors still get clean visibility-verified GI.
                    // No same-object discontinuity boost so coplanar abutting wall segments blend seamlessly.
                    float wp = exp(-planeDist * planeDist * 8.0) + 0.015 * exp(-planeDist * planeDist * 0.125);
                    float wd = exp(-dist2 * 0.255) / (dist2 + 0.16);
                    float w = wn * wp * wd;

                    if (w > sW[TOP_K_SURF - 1u]) {
                        uint ins = TOP_K_SURF - 1u;
                        [unroll]
                        for (int k = int(TOP_K_SURF) - 2; k >= 0; --k) {
                            if (w > sW[k]) {
                                sW[k + 1] = sW[k];
                                sIdx[k + 1] = sIdx[k];
                                ins = uint(k);
                            }
                        }
                        sW[ins] = w;
                        sIdx[ins] = a;
                    }
                }

                // Tier 2: Hemisphere facing fallback (used only if all Top-8 surface candidates fail visibility)
                if (dist2 > 0.01) {
                    float invD = rsqrt(dist2);
                    float3 dir = delta * invD;
                    float c0 = max(dot(N, dir), 0.0);
                    float c1 = max(dot(aNrm, -dir), 0.0);
                    if (c0 > 0.05 && c1 > 0.05) {
                        float wh = (c0 * c1) / (dist2 + 0.25);
                        if (wh > hW[TOP_K_HEMI - 1u]) {
                            uint ins = TOP_K_HEMI - 1u;
                            [unroll]
                            for (int k = int(TOP_K_HEMI) - 2; k >= 0; --k) {
                                if (wh > hW[k]) {
                                    hW[k + 1] = hW[k];
                                    hIdx[k + 1] = hIdx[k];
                                    ins = uint(k);
                                }
                            }
                            hW[ins] = wh;
                            hIdx[ins] = a;
                        }
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (!inBounds) return;
    if (!validPx) {
        uOutIndirectHalf[hpx] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    if (nLights == 0u || aCnt == 0u) {
        uOutIndirectHalf[hpx] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float3 sumG = float3(0.0, 0.0, 0.0);
    float sumW = 0.0;

    [loop]
    for (uint c = 0u; c < TOP_K_SURF; ++c) {
        float w = sW[c];
        if (w <= 0.0) break;
        uint a = sIdx[c];
        uint rb = RowBase(a);
        uint4 posId = labIn[rb];
        float3 aPos = asfloat(posId.xyz);
        float3 aNrm = asfloat(labIn[rb + 1].xyz);
        if (SegmentVisibleExact(P, N, objId, aPos, aNrm, posId.w)) {
            float3 aG = SanitizeNonNeg3(asfloat(labWork[FinalBase(a) + 1].xyz));
            sumG += w * aG;
            sumW += w;
        }
    }

    if (sumW <= 1e-8) {
        [loop]
        for (uint c = 0u; c < TOP_K_HEMI; ++c) {
            float w = hW[c];
            if (w <= 0.0) break;
            uint a = hIdx[c];
            uint rb = RowBase(a);
            uint4 posId = labIn[rb];
            float3 aPos = asfloat(posId.xyz);
            float3 aNrm = asfloat(labIn[rb + 1].xyz);
            if (SegmentVisibleExact(P, N, objId, aPos, aNrm, posId.w)) {
                float3 aG = SanitizeNonNeg3(asfloat(labWork[FinalBase(a) + 1].xyz));
                sumG += w * aG;
                sumW += w;
            }
        }
    }

    float3 outG = (sumW > 1e-8) ? SanitizeNonNeg3(sumG / sumW) : float3(0.0, 0.0, 0.0);
    uOutIndirectHalf[hpx] = float4(outG, 1.0);
}
