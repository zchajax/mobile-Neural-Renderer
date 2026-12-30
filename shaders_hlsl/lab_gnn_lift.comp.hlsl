// Stage GNN-3: Per-light bias-free anchor lift (6 -> 16) + exact unit-white direct irradiance d_unit.
// Zero-conserving: H0 == 0 -> lat0 == 0 strictly; occluded light -> d_unit == 0 strictly.
#include "common/lab_gnn_layout.hlsli"

inline bool IntersectExactObbSegment(uint boxBase, float3 oWorld, float3 dUnit, float dMax, float endEps) {
    float3 center = asfloat(labIn[boxBase].xyz);
    float4 halfCos = asfloat(labIn[boxBase + 1]);
    float sinY = asfloat(labIn[boxBase + 2].w);

    float3 oLoc = ToLocal(oWorld - center, halfCos.w, sinY);
    float3 dLoc = ToLocal(dUnit, halfCos.w, sinY);
    float3 h = halfCos.xyz;

    bool3 parallel = abs(dLoc) < 1e-12;
    if (any(and(parallel, abs(oLoc) > h))) return false;

    float3 invD = rcp(select(parallel, (float3)1.0, dLoc));
    float3 t0 = (-h - oLoc) * invD;
    float3 t1 = ( h - oLoc) * invD;
    float3 lo = select(parallel, (float3)-1e20, min(t0, t1));
    float3 hi = select(parallel, (float3) 1e20, max(t0, t1));
    float tEnter = max(lo.x, max(lo.y, lo.z));
    float tExit  = min(hi.x, min(hi.y, hi.z));
    if (tEnter >= (tExit - 1e-6)) return false;
    return (tExit > 0.0) && (tEnter < (dMax - endEps));
}

float EvalExactUnitDirect(uint r, uint l) {
    uint rBase = RowBase(r);
    uint4 posId = labIn[rBase];
    float3 pos = asfloat(posId.xyz);
    uint selfId = posId.w;
    float3 nrm = asfloat(labIn[rBase + 1].xyz);
    float nLen = length(nrm);
    if (nLen < 1e-6) return 0.0;
    nrm /= nLen;

    uint lBase = LightBase(l);
    float3 lPos = asfloat(labIn[lBase].xyz);
    float4 axisSoft = asfloat(labIn[lBase + 1]);
    float innerCos = asfloat(labIn[lBase + 2].w);
    uint4 lMeta = labIn[lBase + 3];
    float outerCos = asfloat(lMeta.x);
    bool isSpot = (lMeta.y != 0u);

    float3 v = lPos - pos;
    float d2 = dot(v, v);
    if (d2 <= 1e-12) return 0.0;
    float d = sqrt(d2);
    float3 lDir = v / d;
    float cosTheta = max(dot(nrm, lDir), 0.0);
    if (cosTheta <= 0.0) return 0.0;

    float spotFactor = 1.0;
    if (isSpot) {
        float cosSpot = dot(axisSoft.xyz, -lDir);
        spotFactor = smoothstep(outerCos, innerCos, cosSpot);
        if (spotFactor <= 0.0) return 0.0;
    }

    float eps = 1e-4;
    float3 rayOrigin = pos + nrm * eps;
    float3 seg = lPos - rayOrigin;
    float dSeg = length(seg);
    if (dSeg > eps) {
        float3 dUnit = seg / dSeg;
        uint nBoxes = BoxCount();
        [loop]
        for (uint b = 0; b < nBoxes; ++b) {
            uint bb = BoxBase(b);
            if (labIn[bb].w == selfId) continue;
            if (IntersectExactObbSegment(bb, rayOrigin, dUnit, dSeg, eps)) {
                return 0.0;
            }
        }
    }

    float dVal = (cosTheta * spotFactor) / (LAB_PI * (d2 + axisSoft.w));
    return GnnFiniteNonNeg(dVal);
}

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint r = tid.x;
    uint l = tid.y;
    if (r >= RowCount() || l >= LightCount()) return;

    float dUnit = EvalExactUnitDirect(r, l);
    labGnn[GnnDUnitBase(l, r)] = float4(dUnit, 0.0, 0.0, 0.0);

    if (r >= AnchorCount()) return;

    float3 h0 = GnnFiniteNonNeg3(asfloat(labWork[FeatureBase(l, r)].xyz));
    float3 alb = max(asfloat(labIn[RowBase(r) + 2].xyz), 0.0);
    float3 h0a = h0 * alb;

    float x6[6];
    x6[0] = h0.x;  x6[1] = h0.y;  x6[2] = h0.z;
    x6[3] = h0a.x; x6[4] = h0a.y; x6[5] = h0a.z;

    float lat[16];
    [unroll]
    for (uint o = 0; o < 16; ++o) {
        uint wOff = GNN_OFF_LIFT_W + o * 6u;
        float acc = 0.0;
        [unroll]
        for (uint i = 0; i < 6; ++i) {
            acc += labGnnWeights[wOff + i] * x6[i];
        }
        lat[o] = (isnan(acc) || isinf(acc)) ? 0.0 : acc;
    }

    uint dst = GnnLat0Base(l, r);
    labGnn[dst + 0] = float4(lat[0],  lat[1],  lat[2],  lat[3]);
    labGnn[dst + 1] = float4(lat[4],  lat[5],  lat[6],  lat[7]);
    labGnn[dst + 2] = float4(lat[8],  lat[9],  lat[10], lat[11]);
    labGnn[dst + 3] = float4(lat[12], lat[13], lat[14], lat[15]);
}
