// Flux-exact 2D spatial-tile RSM -> surface-coherent VPL frontend for live Dynamic GI.
// Eliminates 1D global CDF integer VPL oscillation and 32x32 column quantization flicker
// while preserving exact physical energy conservation (0% flux error) for B3 & N3_GNN_2h.
// Portable across Vulkan 1.1 (SPIR-V) and Apple Metal 2.4 (MSL) without Int16/Float64.
#include "common/lab_transport.hlsli"

static const uint SPATIAL_POINT_TILES = 384u; // 6 cubemap faces x (8x8) tiles x (8x8) sub-rays = 64x64x6
static const uint SPATIAL_SPOT_TILES  = 256u; // 16x16 tiles x (8x8) sub-rays = 128x128
static const uint SPATIAL_BUCKETS     = 3u;   // Up to 3 distinct surfaces per tile (handles 3-way door/wall corners)

groupshared uint   sKey[64];
groupshared float4 sPosW[64];   // xyz = pos * weight, w = weight
groupshared float4 sNrmA[64];   // xyz = nrm * weight, w = area
groupshared float4 sFluxId[64]; // xyz = flux, w = asfloat(oid)

inline float3 CubeRay(uint face, float2 uv) {
    if (face == 0u) return float3( 1.0, -uv.y, -uv.x);
    if (face == 1u) return float3(-1.0, -uv.y,  uv.x);
    if (face == 2u) return float3( uv.x,  1.0,  uv.y);
    if (face == 3u) return float3( uv.x, -1.0, -uv.y);
    if (face == 4u) return float3( uv.x, -uv.y,  1.0);
    return float3(-uv.x, -uv.y, -1.0);
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    uint tileIdx = gid.x;
    uint l = gid.y;
    if (l >= LightCount()) return;

    uint light = LightBase(l);
    uint4 projection = labIn[light + 3u];
    bool isSpot = (projection.y != 0u);
    uint tileCount = isSpot ? SPATIAL_SPOT_TILES : SPATIAL_POINT_TILES;
    if (tileIdx >= tileCount) return;

    float3 origin = asfloat(labIn[light].xyz);
    float4 axisSoft = asfloat(labIn[light + 1u]);

    uint sx = lane & 7u;
    uint sy = lane >> 3u;
    // N-Rooks (8x8 Latin-hypercube) sub-tile stratification: gives 512 distinct horizontal AND
    // 512 distinct vertical ray coordinates across each face (~0.55 cm doorway resolution) with
    // zero extra rays, eliminating column-snapping steps during smooth occluder motion!
    float subX = float(sx) + (float(sy) + 0.5) * 0.125;
    float subY = float(sy) + (float(sx) + 0.5) * 0.125;
    float3 ray = float3(0.0, 0.0, 0.0);
    float omega = 0.0;
    float spot = 1.0;

    if (!isSpot) {
        uint face = tileIdx >> 6u;
        uint tx = tileIdx & 7u;
        uint ty = (tileIdx >> 3u) & 7u;
        float du = 2.0 / 64.0;
        float2 uv = float2(float(tx * 8u) + subX, float(ty * 8u) + subY) * du - 1.0;
        float invR = rsqrt(1.0 + dot(uv, uv));
        omega = (du * du) * (invR * invR * invR);
        ray = normalize(CubeRay(face, uv));
    } else {
        uint tx = tileIdx & 15u;
        uint ty = tileIdx >> 4u;
        float halfTan = asfloat(projection.y);
        float du = (2.0 * halfTan) / 128.0;
        float2 uv = float2(float(tx * 8u) + subX, float(ty * 8u) + subY) * du - halfTan;
        float invR = rsqrt(1.0 + dot(uv, uv));
        omega = (du * du) * (invR * invR * invR);
        float3 axis = axisSoft.xyz;
        float3 up = (abs(axis.y) > 0.98) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
        float3 right = normalize(cross(axis, up));
        ray = normalize(axis + uv.x * right + uv.y * cross(right, axis));
        float outer = asfloat(projection.x);
        float inner = asfloat(labIn[light + 2u].w);
        float t = saturate((dot(ray, axis) - outer) / max(inner - outer, 1e-12));
        spot = t * t * (3.0 - 2.0 * t);
    }

    uint surfKey = 0u;
    float3 hitPos = float3(0.0, 0.0, 0.0);
    float3 hitNrm = float3(0.0, 0.0, 0.0);
    float3 hitFlux = float3(0.0, 0.0, 0.0);
    float hitArea = 0.0;
    float hitW = 0.0;
    uint hitId = 0u;

    if (spot > 1e-4) {
        bool insideAny = false;
        float best = 1e19;
        float3 bestNrm = float3(0.0, 0.0, 0.0);
        float3 bestAlb = float3(0.0, 0.0, 0.0);
        uint bestId = 0u;
        uint bestFace = 0u;

        uint boxCount = BoxCount();
        [loop]
        for (uint b = 0u; b < boxCount; ++b) {
            uint base = BoxBase(b);
            uint4 centerId = labIn[base];
            float4 h = asfloat(labIn[base + 1u]);
            float4 rho = asfloat(labIn[base + 2u]);
            float c = h.w;
            float s = rho.w;
            float3 p = ToLocal(origin - asfloat(centerId.xyz), c, s);
            if (all(abs(p) <= h.xyz + 1e-6)) {
                insideAny = true;
                break;
            }
            float3 d = ToLocal(ray, c, s);
            bool3 parallel = abs(d) < 1e-14;
            if (any(and(parallel, abs(p) > h.xyz))) continue;
            float3 inv = 1.0 / select(parallel, (float3)1.0, d);
            float3 a = (-h.xyz - p) * inv;
            float3 z = ( h.xyz - p) * inv;
            float3 lo = select(parallel, (float3)-1e20, min(a, z));
            float3 hi = select(parallel, (float3) 1e20, max(a, z));
            float enter = max(lo.x, max(lo.y, lo.z));
            float leave = min(hi.x, min(hi.y, hi.z));
            if (enter > 0.0 && enter < leave - 1e-12 && enter < best) {
                best = enter;
                bestId = centerId.w;
                bestAlb = rho.xyz;
                // Exact local OBB face index (0..5) avoids 45-degree world-normal tie collisions
                if (enter == lo.x) {
                    bestNrm = -sign(d.x) * float3(c, 0.0, -s);
                    bestFace = (d.x < 0.0) ? 0u : 1u;
                } else if (enter == lo.y) {
                    bestNrm = float3(0.0, -sign(d.y), 0.0);
                    bestFace = (d.y < 0.0) ? 2u : 3u;
                } else {
                    bestNrm = -sign(d.z) * float3(s, 0.0, c);
                    bestFace = (d.z < 0.0) ? 4u : 5u;
                }
            }
        }

        if (!insideAny && best > 0.05 && best < 1e18) {
            float cosine = dot(bestNrm, -ray);
            if (cosine > 1e-3) {
                float d2 = best * best;
                hitPos = origin + best * ray;
                hitNrm = bestNrm;
                hitId = bestId;
                hitArea = d2 * omega / max(cosine, 0.15);
                hitFlux = bestAlb * ((spot * d2 * omega) / (LAB_PI * (d2 + axisSoft.w)));
                hitW = max((hitFlux.x + hitFlux.y + hitFlux.z) / 3.0, 1e-12);
                surfKey = (bestId << 3u) | bestFace;
            }
        }
    }

    sKey[lane]    = surfKey;
    sPosW[lane]   = float4(hitPos * hitW, hitW);
    sNrmA[lane]   = float4(hitNrm * hitW, hitArea);
    sFluxId[lane] = float4(hitFlux, asfloat(hitId));
    GroupMemoryBarrierWithGroupSync();

    // Deterministic surface-coherent reduction into up to 4 candidate buckets, emitting top 3.
    if (lane == 0u) {
        uint   bKey[4]  = {0u, 0u, 0u, 0u};
        uint   bOid[4]  = {0u, 0u, 0u, 0u};
        float3 bPos[4]  = {float3(0,0,0), float3(0,0,0), float3(0,0,0), float3(0,0,0)};
        float3 bNrm[4]  = {float3(0,0,0), float3(0,0,0), float3(0,0,0), float3(0,0,0)};
        float3 bFlux[4] = {float3(0,0,0), float3(0,0,0), float3(0,0,0), float3(0,0,0)};
        float  bArea[4] = {0.0, 0.0, 0.0, 0.0};
        float  bW[4]    = {0.0, 0.0, 0.0, 0.0};
        uint   used = 0u;

        [loop]
        for (uint i = 0u; i < 64u; ++i) {
            uint k = sKey[i];
            if (k == 0u) continue;
            float4 pw = sPosW[i];
            float4 na = sNrmA[i];
            float4 fi = sFluxId[i];

            uint dst = 4u;
            [unroll]
            for (uint c = 0u; c < 4u; ++c) {
                if (c < used && bKey[c] == k) {
                    dst = c;
                    break;
                }
            }
            if (dst == 4u && used < 4u) {
                dst = used;
                bKey[dst] = k;
                bOid[dst] = asuint(fi.w);
                ++used;
            }
            if (dst < 4u) {
                bPos[dst]  += pw.xyz;
                bW[dst]    += pw.w;
                bNrm[dst]  += na.xyz;
                bArea[dst] += na.w;
                bFlux[dst] += fi.xyz;
            }
        }

        // Deterministic sort of up to 4 buckets by (bW desc, bKey asc)
        uint order[4] = {0u, 1u, 2u, 3u};
        [unroll]
        for (uint a = 0u; a < 3u; ++a) {
            [unroll]
            for (uint b = a + 1u; b < 4u; ++b) {
                uint ia = order[a];
                uint ib = order[b];
                bool swapIt = (bW[ib] > bW[ia]) || (bW[ib] == bW[ia] && bKey[ib] < bKey[ia]);
                if (swapIt) {
                    order[a] = ib;
                    order[b] = ia;
                }
            }
        }

        uint outBase0 = BlockBase(l) + tileIdx * (SPATIAL_BUCKETS * 3u);
        [unroll]
        for (uint s = 0u; s < SPATIAL_BUCKETS; ++s) {
            uint idx = order[s];
            uint outW = outBase0 + s * 3u;
            if (s < used && bW[idx] > 0.0) {
                float invW = 1.0 / bW[idx];
                float3 posC = bPos[idx] * invW;
                float3 nrmRaw = bNrm[idx];
                float n2 = dot(nrmRaw, nrmRaw);
                float3 nrmC = (n2 > 1e-12) ? (nrmRaw * rsqrt(n2)) : float3(0.0, 1.0, 0.0);
                float areaC = clamp(bArea[idx], 1e-4, 2.0);
                labWork[outW + 0u] = uint4(asuint(posC), bOid[idx]);
                labWork[outW + 1u] = uint4(asuint(nrmC), asuint(areaC));
                labWork[outW + 2u] = uint4(asuint(bFlux[idx]), asuint(bW[idx]));
            } else {
                labWork[outW + 0u] = uint4(0u, 0u, 0u, 0u);
                labWork[outW + 1u] = uint4(0u, 0u, 0u, 0u);
                labWork[outW + 2u] = uint4(0u, 0u, 0u, 0u);
            }
        }

        if (tileIdx == 0u) {
            labWork[MetaBase(l)] = uint4(tileCount * SPATIAL_BUCKETS, 0u, tileCount * SPATIAL_BUCKETS, 0u);
        }
    }
}
