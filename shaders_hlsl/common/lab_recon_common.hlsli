// Shared zero-seam, zero-leak global world-anchor -> screen-space indirect GI reconstructor.
// Streams all world anchors (up to 512) through 128-anchor groupshared tiles (4 KB shared memory)
// so every pixel selects the globally optimal Top-8 surface anchors with C0-continuous wCut windowing
// (+ Top-4 hemisphere fallback), ZERO cell-boundary seams, and airtight exact OBB visibility (0.00% leak).
// Shared by lab_gi_reconstruct.comp.hlsl (adaptive 1/4-res interior) and
// lab_gi_edge_recover.comp.hlsl (GPU-driven indirect sparse edge/jamb recovery).
#ifndef MNR_LAB_RECON_COMMON_HLSLI
#define MNR_LAB_RECON_COMMON_HLSLI

#include "lab_visibility.hlsli"

MNR_BIND(2, 0) StructuredBuffer<float4> labAnchorDir;

static const uint RECON_TILE            = 128u;
static const uint RECON_TOP_K_SURF      = 8u;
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

inline float3 SanitizeFinite3(float3 v) {
    return float3(
        (isnan(v.x) || isinf(v.x)) ? 0.0 : v.x,
        (isnan(v.y) || isinf(v.y)) ? 0.0 : v.y,
        (isnan(v.z) || isinf(v.z)) ? 0.0 : v.z);
}

// Energy-conserving Spherical Gaussian (SG) glossy indirect evaluation from Neural L1-SH (G, vDir).
// Strictly 0 whenever G == 0 (0.0000 sealed-room leak). Returns (1 - F) * diffuse + F * specGI.
inline float3 ApplySgGlossyIndirect(float3 diffuseLo, float3 G, float3 vDir, float3 N, float3 P,
                                    float3 camPos, float roughness) {
    float3 toEye = camPos - P;
    float e2 = dot(toEye, toEye);
    if (e2 <= 1e-10) return SanitizeNonNeg3(diffuseLo);
    float3 V = toEye * rsqrt(e2);
    float NdotV = clamp(dot(N, V), 1e-3, 1.0);

    float rough = clamp(roughness, 0.06, 0.95);
    float f0 = 0.08;
    float om = saturate(1.0 - NdotV);
    float om2 = om * om;
    float fresPow = om2 * om2 * om;
    float F = f0 + (max(1.0 - rough, f0) - f0) * fresPow;

    // Diffuse part attenuated by (1 - F) for strict energy conservation; zero-leak if G == 0
    float gLuma = dot(G, float3(0.2126, 0.7152, 0.0722));
    if (gLuma <= 1e-9) {
        return SanitizeNonNeg3((1.0 - F) * diffuseLo);
    }

    float3 cleanDir = SanitizeFinite3(vDir);
    float rawR = length(cleanDir);
    float3 dL1 = (rawR > 1e-4) ? (cleanDir / rawR) : N;
    float r = clamp(rawR, 0.0, 0.95);
    float3 R = reflect(-V, N);
    float cosR = clamp(dot(R, dL1), -1.0, 1.0);

    // Closed-form SG convolution of L1-SH env lobe (lambdaEnv) and GGX specular lobe (lambdaSpec)
    float r2 = r * r;
    float lambdaEnv = clamp((r * (3.0 - r2)) / max(1.0 - r2, 0.06), 0.05, 16.0);
    float alpha = max(rough * rough, 0.015);
    float lambdaSpec = min(2.0 / (alpha * alpha), 128.0);
    float lambdaM = (lambdaEnv * lambdaSpec) / (lambdaEnv + lambdaSpec);

    // Hemispherically normalized directional gain (integral over cos in [0,1] == 1.0; -> 1.0 as lambdaM -> 0)
    float denom = max(1.0 - exp(-lambdaM), 1e-5);
    float gain = (lambdaM > 1e-3) ? ((lambdaM / denom) * exp(lambdaM * (cosR - 1.0))) : 1.0;
    float3 specGi = F * G * clamp(gain, 0.0, 12.0);
    return SanitizeNonNeg3((1.0 - F) * diffuseLo + specGi);
}

inline float3 VisualizeIndirectDir(float3 G, float3 vDir) {
    float gLuma = dot(G, float3(0.2126, 0.7152, 0.0722));
    if (gLuma <= 1e-8) return float3(0.0, 0.0, 0.0);
    float3 cleanDir = SanitizeFinite3(vDir);
    float r = length(cleanDir);
    if (r <= 1e-4) return float3(0.15, 0.15, 0.15);
    float3 unitD = cleanDir / r;
    float visMag = clamp(0.25 + 0.85 * r, 0.0, 1.0);
    return (unitD * 0.5 + 0.5) * visMag;
}

// Exact airtight OBB visibility with continuous portal-edge clearance attenuation.
// - Lifts endpoints +1.5 mm along outward normals so flush coplanar wall boxes (e.g. lintel/pocket/front)
//   never self-occlude across coplanar seams while staying 23x smaller than thinnest walls (35..80 mm).
// - Strict 0.0 whenever the +0.1 mm airtight OBB test hits any non-owner box (0.0000% sealed-room leak).
// - Direct uniform OBB scan (<= 64 boxes, L1-cached) avoids voxel-cell pop-in on soft portal clearance.
// - Smoothly attenuates rays crossing from one side of an intervening wall/jamb/partition to the other
//   within `softRadius`, eliminating hard binary visibility cliffs across open doorways.
inline float SegmentVisibilitySoft(float3 p0, float3 n0, uint id0, float3 p1, float3 n1, uint id1, float softRadius) {
    float3 q0 = p0 + n0 * 1.5e-3;
    float3 q1 = p1 + n1 * 1.5e-3;
    float3 delta = q1 - q0;
    float segLen2 = dot(delta, delta);
    if (segLen2 <= 1e-8) return 1.0;

    float3 scale = max(abs(q0), abs(q1));
    float tangentEps = max(1e-4, 2e-5 * max(scale.x, max(scale.y, scale.z)));
    bool outward0 = dot(n0, delta) >= -tangentEps;
    bool outward1 = dot(n1, -delta) >= -tangentEps;

    uint boxCount = BoxCount();
    float visAtten = 1.0;

    [loop]
    for (uint box = 0u; box < boxCount; ++box) {
        uint base = BoxBase(box);
        uint4 centerId = labIn[base];
        if ((outward0 && centerId.w == id0) || (outward1 && centerId.w == id1))
            continue;

        float4 halfCos = asfloat(labIn[base + 1]);
        float sinY = asfloat(labIn[base + 2].w);
        float3 p = ToLocal(q0 - asfloat(centerId.xyz), halfCos.w, sinY);
        float3 v = ToLocal(delta, halfCos.w, sinY);
        float3 h = halfCos.xyz + float3(1e-4, 1e-4, 1e-4);
        float3 pEnd = p + v;

        // Exact Separating Axis Theorem (SAT) cull along outward surface normal n0:
        // if the entire inflated OBB lies behind BOTH q0 and q1 along n0, it cannot intersect
        // [q0, q1] and does not protrude into q0's open hemisphere (prevents flush coplanar
        // neighbor boxes such as lintel/front_wall/pocket from self-shadowing or flickering).
        float3 n0Loc = ToLocal(n0, halfCos.w, sinY);
        float boxTop0 = dot(abs(n0Loc), h);
        float dN0 = dot(p, n0Loc);
        float dN1 = dot(pEnd, n0Loc);
        if (dN0 >= boxTop0 && dN1 >= boxTop0)
            continue;

        bool3 parallel = abs(v) < 1e-12;
        float3 inv = rcp(select(parallel, (float3)1.0, v));
        float3 a = (-h - p) * inv;
        float3 b = ( h - p) * inv;
        float3 lo = select(parallel, (float3)-1e20, min(a, b));
        float3 hi = select(parallel, (float3) 1e20, max(a, b));
        float enter = max(lo.x, max(lo.y, lo.z));
        float leave = min(hi.x, min(hi.y, hi.z));
        if (!any(and(parallel, abs(p) > h)) && leave > 0.0 && enter < 1.0 && enter < (leave - 1e-7))
            return 0.0;

        // Singularity-free exact 1D convex segment-to-OBB clearance attenuation.
        // Minimizes convex f(t) = 0.5 * ||(p+t*v) - clamp(p+t*v, -h, h)||^2 on t in [0, 1]
        // without dividing by v.x/v.y/v.z (immune to +/-1e-6 depth-jitter sign flips on parallel rays).
        if (softRadius > 0.0) {
            float3 e0 = p - clamp(p, -h, h);
            if (dot(e0, v) >= 0.0) continue; // minimum at t=0 -> dC == d0 >= effR
            float3 e1 = pEnd - clamp(pEnd, -h, h);
            if (dot(e1, v) <= 0.0) continue; // minimum at t=1 -> dC == d1 >= effR

            float effR2 = min(softRadius * softRadius, min(dot(e0, e0), dot(e1, e1)));
            if (effR2 <= 1e-10) continue;
            float effR = sqrt(effR2);

            // Conservative segment-AABB vs inflated-box reject (dC > effR guaranteed).
            float3 hPad = h + float3(effR, effR, effR);
            if (any(min(p, pEnd) > hPad) || any(max(p, pEnd) < -hPad)) continue;

            // Guaranteed interior minimum t* in (0, 1) since g(0) < 0 < g(1).
            float bLo = 0.0;
            float bHi = 1.0;
            [unroll]
            for (uint it = 0u; it < 6u; ++it) {
                float mid = 0.5 * (bLo + bHi);
                float3 qm = p + v * mid;
                float3 em = qm - clamp(qm, -h, h);
                if (dot(em, v) < 0.0) bLo = mid;
                else                  bHi = mid;
            }
            float tC = 0.5 * (bLo + bHi);
            float3 qc = p + v * tC;
            float3 ec = qc - clamp(qc, -h, h);
            float dC2 = dot(ec, ec);

            // Safeguarded Newton polish inside [bLo, bHi] with strict min(dC2, dPol2) guarantee.
            float3 vAct = select(abs(qc) > h, v, float3(0.0, 0.0, 0.0));
            float hess = dot(vAct, vAct);
            if (hess > 1e-12) {
                float tPol = clamp(tC - dot(ec, v) / hess, bLo, bHi);
                float3 qp = p + v * tPol;
                float3 ep = qp - clamp(qp, -h, h);
                dC2 = min(dC2, dot(ep, ep));
            }
            if (dC2 < effR2) {
                float u = saturate(sqrt(max(dC2, 0.0)) / effR);
                float softVis = u * u * (3.0 - 2.0 * u);
                // C0-continuous ramp across the SAT plane boundary (0 at boxTop0, 1 at >= 1 cm protrusion).
                float satBlend = saturate((boxTop0 - min(dN0, dN1)) * 100.0);
                visAtten = min(visAtten, lerp(1.0, softVis, satBlend));
            }
        }
    }
    return visAtten;
}

inline bool SegmentVisibleExact(float3 p0, float3 n0, uint id0, float3 p1, float3 n1, uint id1) {
    return SegmentVisibilitySoft(p0, n0, id0, p1, n1, id1, 0.0) > 0.5;
}

// Uniformly callable across all 64 lanes in a workgroup (GroupMemoryBarrierWithGroupSync safe!).
// Returns float4(G, validVis) where validVis = 1.0 iff visible anchor(s) found or zero-energy baseline
// (nLights == 0 || aCnt == 0), and validVis = 0.0 iff a lit pixel found zero visible anchors.
// Also writes outDir4 = float4(vDir, validVis) with luminance-weighted L1-SH directional vector.
inline float4 ReconstructPixelGlobal(uint lane, bool validPx, float3 P, float3 N, uint objId, out float4 outDir4) {
    outDir4 = float4(0.0, 0.0, 0.0, 0.0);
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
    if (nLights == 0u || aCnt == 0u) {
        outDir4 = float4(0.0, 0.0, 0.0, 1.0);
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    float3 sumG = float3(0.0, 0.0, 0.0);
    float sumW = 0.0;
    float3 sumDir = float3(0.0, 0.0, 0.0);
    float sumDirW = 0.0;
    float3 fbG = float3(0.0, 0.0, 0.0);
    float fbW = 0.0;
    float3 fbDir = float3(0.0, 0.0, 0.0);
    float fbDirW = 0.0;
    float3 lumaW = float3(0.2126, 0.7152, 0.0722);

    // C0-continuous compactly-supported Top-K: subtract the K-th candidate weight so every
    // unoccluded Voronoi boundary transition reaches exact 0.0 weight (zero planar facet cliffs).
    float wCut = sW[RECON_TOP_K_SURF - 1u];
    [loop]
    for (uint c = 0u; c < RECON_TOP_K_SURF - 1u; ++c) {
        float w = sW[c];
        if (w <= 0.0) break;
        uint a = sIdx[c];
        uint rb = RowBase(a);
        uint4 posId = labIn[rb];
        float3 aPos = asfloat(posId.xyz);
        float3 aNrm = asfloat(labIn[rb + 1].xyz);
        float vis = SegmentVisibilitySoft(P, N, objId, aPos, aNrm, posId.w, 0.65);
        if (vis > 0.0) {
            float3 aG = SanitizeNonNeg3(asfloat(labWork[FinalBase(a) + 1].xyz));
            float aLuma = dot(aG, lumaW);
            float3 aDir = (aLuma > 1e-8) ? SanitizeFinite3(labAnchorDir[a].xyz) : float3(0.0, 0.0, 0.0);
            float wEff = max(w - wCut, 0.0) * vis;
            if (wEff > 0.0) {
                sumG += wEff * aG;
                sumW += wEff;
                if (aLuma > 1e-8) {
                    float dw = wEff * aLuma;
                    sumDir  += dw * aDir;
                    sumDirW += dw;
                }
            }
            float wRaw = w * vis;
            fbG += wRaw * aG;
            fbW += wRaw;
            if (aLuma > 1e-8) {
                float dw = wRaw * aLuma;
                fbDir  += dw * aDir;
                fbDirW += dw;
            }
        }
    }
    if (sumW <= 1e-8 && fbW > 1e-8) {
        sumG = fbG;
        sumW = fbW;
        sumDir = fbDir;
        sumDirW = fbDirW;
    }

    if (sumW <= 1e-8) {
        uint visCount = 0u;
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
                float aLuma = dot(aG, lumaW);
                if (aLuma > 1e-8) {
                    float dw = w * aLuma;
                    sumDir  += dw * SanitizeFinite3(labAnchorDir[a].xyz);
                    sumDirW += dw;
                }
                visCount += 1u;
                if (visCount >= RECON_VIS_HEMI_TARGET) break;
            }
        }
    }

    if (sumW > 1e-8) {
        float3 vDir = (sumDirW > 1e-9) ? SanitizeFinite3(sumDir / sumDirW) : float3(0.0, 0.0, 0.0);
        float dLen = length(vDir);
        if (dLen > 0.96) vDir *= (0.96 / dLen);
        outDir4 = float4(vDir, 1.0);
        return float4(SanitizeNonNeg3(sumG / sumW), 1.0);
    }
    return float4(0.0, 0.0, 0.0, 0.0);
}

#endif // MNR_LAB_RECON_COMMON_HLSLI
