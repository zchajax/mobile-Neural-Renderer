// Stage GI-DirResolve: Converged all-bounce L1-SH directional indirect light resolver.
// Combines per-light 1st-bounce visible VPL directional moments (stored in FeatureBase+8u on live
// spatial RSM runs, MetaBase.w == 0) with multi-bounce visible neural anchor irradiance moments
// (from FinalBase+1 across all 16 anchor edges). Strictly 0 in sealed rooms and zero-light states.
// Outputs labAnchorDir[row] = float4(dirUnit * concentration, concentration) with concentration in [0, 0.96].
#include "common/lab_transport.hlsli"

MNR_BIND(2, 0) RWStructuredBuffer<float4> labAnchorDir;

inline float DirFiniteNonNeg(float v) {
    return (isnan(v) || isinf(v) || v < 0.0) ? 0.0 : v;
}

inline float3 DirFinite3(float3 v) {
    return float3(
        (isnan(v.x) || isinf(v.x)) ? 0.0 : v.x,
        (isnan(v.y) || isinf(v.y)) ? 0.0 : v.y,
        (isnan(v.z) || isinf(v.z)) ? 0.0 : v.z);
}

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint row = tid.x;
    if (row >= RowCount()) return;

    uint nLights = LightCount();
    float3 finalG = max(DirFinite3(asfloat(labWork[FinalBase(row) + 1u].xyz)), float3(0.0, 0.0, 0.0));
    float3 lumaW = float3(0.2126, 0.7152, 0.0722);
    float finalLuma = dot(finalG, lumaW);
    if (nLights == 0u || finalLuma <= 1e-9) {
        labAnchorDir[row] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    uint rBase = RowBase(row);
    float3 rPos = asfloat(labIn[rBase].xyz);
    float3 rNrm = asfloat(labIn[rBase + 1u].xyz);

    float3 dirSum = float3(0.0, 0.0, 0.0);
    float  wSum   = 0.0;

    // 1. 1st-bounce visible VPL directional moment (spatial RSM path sets MetaBase.w == 0)
    [loop]
    for (uint l = 0u; l < nLights; ++l) {
        if (labWork[MetaBase(l)].w != 0u) continue;
        float3 intensity = max(DirFinite3(asfloat(labIn[LightBase(l) + 2u].xyz)), float3(0.0, 0.0, 0.0));
        uint fb = FeatureBase(l, row);
        float3 h0 = max(DirFinite3(asfloat(labWork[fb].xyz)), float3(0.0, 0.0, 0.0));
        float h0Luma = dot(h0, lumaW);
        float effLuma = dot(intensity * h0, lumaW);
        if (h0Luma <= 1e-9 || effLuma <= 1e-9) continue;
        float scale = effLuma / h0Luma;
        float3 v1 = DirFinite3(asfloat(labWork[fb + 8u].xyz));
        dirSum += scale * v1;
        wSum   += effLuma;
    }

    // 2. Multi-bounce visible neural anchor radiance directional moment (exact f_cap normalization)
    uint aCnt = AnchorCount();
    float enclRaw = 0.0;
    [loop]
    for (uint k = 0u; k < LAB_D; ++k) {
        uint4 e = labWork[EdgeBase(row) + k];
        if (e.z != 0u && e.x < aCnt) {
            enclRaw += DirFiniteNonNeg(asfloat(e.y));
        }
    }
    float invScale = 1.0 / max(enclRaw / 0.96, 1.0);

    [loop]
    for (uint k = 0u; k < LAB_D; ++k) {
        uint4 e = labWork[EdgeBase(row) + k];
        uint j = e.x;
        if (e.z == 0u || j >= aCnt) continue;
        float fc = DirFiniteNonNeg(asfloat(e.y)) * invScale;
        if (fc <= 0.0) continue;

        uint aBase = RowBase(j);
        float3 aPos = asfloat(labIn[aBase].xyz);
        float3 aAlb = max(DirFinite3(asfloat(labIn[aBase + 2u].xyz)), float3(0.0, 0.0, 0.0));
        float3 aG   = max(DirFinite3(asfloat(labWork[FinalBase(j) + 1u].xyz)), float3(0.0, 0.0, 0.0));
        float contrib = fc * dot(aG * aAlb, lumaW);
        if (contrib <= 0.0) continue;

        float3 rel = aPos - rPos;
        float d2 = dot(rel, rel);
        if (d2 <= 1e-8) continue;
        float3 u = rel * rsqrt(d2);
        dirSum += contrib * u;
        wSum   += contrib;
    }

    // Project into receiver upper hemisphere so L1 dominant direction is always physically grazing-safe
    float negN = min(dot(dirSum, rNrm), 0.0);
    dirSum -= negN * rNrm;

    float len = length(dirSum);
    if (len <= 1e-9 || wSum <= 1e-9) {
        labAnchorDir[row] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float r = clamp(len / max(wSum, len), 0.0, 0.96);
    float3 unitDir = dirSum / len;
    labAnchorDir[row] = float4(DirFinite3(unitDir * r), r);
}
