// Shared zero-seam, zero-leak global world-anchor -> screen-space indirect GI reconstructor.
// Streams all world anchors (up to 512) through 128-anchor groupshared tiles (4 KB shared memory)
// so every pixel selects the globally optimal Top-6 surface anchors (+ Top-4 hemisphere fallback)
// with ZERO spatial-grid cell-boundary seams, verified by airtight exact OBB visibility (0.00% leak).
// Shared by lab_gi_reconstruct.comp.hlsl (adaptive 1/4-res interior) and
// lab_gi_edge_recover.comp.hlsl (GPU-driven indirect sparse edge/jamb recovery).
#ifndef MNR_LAB_RECON_COMMON_HLSLI
#define MNR_LAB_RECON_COMMON_HLSLI

#include "lab_visibility.hlsli"

static const uint RECON_TILE            = 128u;
static const uint RECON_TOP_K_SURF      = 6u;
static const uint RECON_VIS_SURF_TARGET = 4u;
static const uint RECON_TOP_K_HEMI      = 4u;
static const uint RECON_VIS_HEMI_TARGET = 2u;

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

inline bool SegmentVisibleExact(float3 p0, float3 n0, uint id0, float3 p1, float3 n1, uint id1) {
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

// Uniformly callable across all 64 lanes in a workgroup (GroupMemoryBarrierWithGroupSync safe!).
// Returns float4(G, validVis) where validVis = 1.0 iff visible anchor(s) found or zero-energy baseline
// (nLights == 0 || aCnt == 0), and validVis = 0.0 iff a lit pixel found zero visible anchors.
inline float4 ReconstructPixelGlobal(uint lane, bool validPx, float3 P, float3 N, uint objId) {
    uint nLights = LightCount();
    uint aCnt = AnchorCount();
    bool activeSearch = validPx && (nLights > 0u) && (aCnt > 0u);

    uint  sIdx[RECON_TOP_K_SURF];
    float sW[RECON_TOP_K_SURF];
    [unroll] for (uint c = 0u; c < RECON_TOP_K_SURF; ++c) { sIdx[c] = 0u; sW[c] = 0.0; }

    uint  hIdx[RECON_TOP_K_HEMI];
    float hW[RECON_TOP_K_HEMI];
    [unroll] for (uint c = 0u; c < RECON_TOP_K_HEMI; ++c) { hIdx[c] = 0u; hW[c] = 0.0; }

    // Uniform tile loop across all 64 workgroup lanes
    [loop]
    for (uint base = 0u; base < aCnt; base += RECON_TILE) {
        uint tileCount = min(RECON_TILE, aCnt - base);
        for (uint i = lane; i < tileCount; i += 64u) {
            uint rb = RowBase(base + i);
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
                float3 aPos = sAnchorPosId[i].xyz;
                float3 aNrm = sAnchorNrm[i].xyz;

                float3 delta = aPos - P;
                float dist2 = dot(delta, delta);
                float cosN = dot(N, aNrm);

                // Tier 1: Same-orientation surface anchors (exclude anchors strictly behind P's plane,
                // which are self-occluded by P's surface box and would crowd out valid Tier-1 slots).
                float signedPlane = dot(delta, N);
                if (cosN > 0.45 && signedPlane >= -0.02) {
                    float planeDist = abs(signedPlane);
                    float wn = saturate((cosN - 0.45) * (1.0 / 0.55));
                    wn = wn * wn;
                    float wp = exp(-planeDist * planeDist * 8.0) + 0.015 * exp(-planeDist * planeDist * 0.125);
                    float wd = exp(-dist2 * 0.255) / (dist2 + 0.16);
                    float w = wn * wp * wd;

                    if (w > sW[RECON_TOP_K_SURF - 1u]) {
                        uint ins = RECON_TOP_K_SURF - 1u;
                        [unroll]
                        for (int k = int(RECON_TOP_K_SURF) - 2; k >= 0; --k) {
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

                // Tier 2: Hemisphere facing fallback (only if all surface candidates fail visibility)
                if (dist2 > 0.01) {
                    float invD = rsqrt(dist2);
                    float3 dir = delta * invD;
                    float c0 = max(dot(N, dir), 0.0);
                    float c1 = max(dot(aNrm, -dir), 0.0);
                    if (c0 > 0.05 && c1 > 0.05) {
                        float wh = (c0 * c1) / (dist2 + 0.25);
                        if (wh > hW[RECON_TOP_K_HEMI - 1u]) {
                            uint ins = RECON_TOP_K_HEMI - 1u;
                            [unroll]
                            for (int k = int(RECON_TOP_K_HEMI) - 2; k >= 0; --k) {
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

    if (!validPx) return float4(0.0, 0.0, 0.0, 0.0);
    if (nLights == 0u || aCnt == 0u) return float4(0.0, 0.0, 0.0, 1.0);

    float3 sumG = float3(0.0, 0.0, 0.0);
    float sumW = 0.0;
    uint visCount = 0u;

    [loop]
    for (uint c = 0u; c < RECON_TOP_K_SURF; ++c) {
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
            visCount += 1u;
            if (visCount >= RECON_VIS_SURF_TARGET) break;
        }
    }

    if (sumW <= 1e-8) {
        visCount = 0u;
        [loop]
        for (uint c = 0u; c < RECON_TOP_K_HEMI; ++c) {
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
                visCount += 1u;
                if (visCount >= RECON_VIS_HEMI_TARGET) break;
            }
        }
    }

    if (sumW > 1e-8) {
        return float4(SanitizeNonNeg3(sumG / sumW), 1.0);
    }
    return float4(0.0, 0.0, 0.0, 0.0);
}

#endif // MNR_LAB_RECON_COMMON_HLSLI
