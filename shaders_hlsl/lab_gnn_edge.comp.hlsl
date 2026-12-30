// Stage GNN-2: Light-independent edge form-factor corrector MLP (29 -> 32 -> 16).
// Strictly zero whenever f_cap <= 0 (vis_proxy == 0) -> guarantees 0.00% closed-room leak.
#include "common/lab_gnn_layout.hlsli"

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    uint totalEdges = RowCount() * LAB_D;
    if (idx >= totalEdges) return;

    uint r = idx / LAB_D;
    uint k = idx % LAB_D;
    uint outBase = GnnEffWBase(r, k);

    float fc = GnnReadFCap(r, k);
    uint4 e = labWork[EdgeBase(r) + k];
    uint j = e.x;
    if (fc <= 0.0 || e.z == 0u || j >= AnchorCount()) {
        labGnn[outBase + 0] = float4(0.0, 0.0, 0.0, 0.0);
        labGnn[outBase + 1] = float4(0.0, 0.0, 0.0, 0.0);
        labGnn[outBase + 2] = float4(0.0, 0.0, 0.0, 0.0);
        labGnn[outBase + 3] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    uint rBase = RowBase(r);
    uint aBase = RowBase(j);
    float3 rPos = asfloat(labIn[rBase].xyz);
    float3 rNrm = asfloat(labIn[rBase + 1].xyz);
    float3 aPos = asfloat(labIn[aBase].xyz);
    float3 aNrm = asfloat(labIn[aBase + 1].xyz);
    float3 aAlb = max(asfloat(labIn[aBase + 2].xyz), 0.0);

    float3 rel = aPos - rPos;
    float dist = length(rel);
    float3 u = rel / max(dist, 1e-6);
    float cosR = max(dot(u, rNrm), 0.0);
    float cosA = max(dot(-u, aNrm), 0.0);
    float nDot = dot(rNrm, aNrm);
    float mass = max(asfloat(e.y), 0.0);

    float4 rng0 = labGnn[GnnNodeGeomBase(r) + 0];
    float4 rng1 = labGnn[GnnNodeGeomBase(r) + 1];
    float4 rng2 = labGnn[GnnNodeGeomBase(r) + 2];
    float4 sng0 = labGnn[GnnNodeGeomBase(j) + 0];
    float4 sng1 = labGnn[GnnNodeGeomBase(j) + 1];
    float4 sng2 = labGnn[GnnNodeGeomBase(j) + 2];

    float x[29];
    x[0]  = log(1.0 + dist);
    x[1]  = cosR;
    x[2]  = cosA;
    x[3]  = nDot;
    x[4]  = log(1.0 + mass * 10.0);
    x[5]  = fc;
    x[6]  = aAlb.x;
    x[7]  = aAlb.y;
    x[8]  = aAlb.z;

    x[9]  = rng0.x; x[10] = rng0.y; x[11] = rng0.z; x[12] = rng0.w;
    x[13] = rng1.x; x[14] = rng1.y; x[15] = rng1.z; x[16] = rng1.w;
    x[17] = rng2.x; x[18] = rng2.y;

    x[19] = sng0.x; x[20] = sng0.y; x[21] = sng0.z; x[22] = sng0.w;
    x[23] = sng1.x; x[24] = sng1.y; x[25] = sng1.z; x[26] = sng1.w;
    x[27] = sng2.x; x[28] = sng2.y;

    // LayerNorm(29) in FP32, then pack into mhalf4 for native FP16/FP32 vectorized MLP FMA
    float mean = 0.0;
    [unroll] for (uint i = 0; i < 29; ++i) mean += x[i];
    mean *= (1.0 / 29.0);
    float var = 0.0;
    [unroll] for (uint i = 0; i < 29; ++i) {
        float d = x[i] - mean;
        var += d * d;
    }
    float invStd = rsqrt(var * (1.0 / 29.0) + 1e-5);
    mhalf xH[29];
    [unroll] for (uint i = 0; i < 29; ++i) {
        float normV = (x[i] - mean) * invStd * labGnnWeights[GNN_OFF_EDGE_LN_W + i] + labGnnWeights[GNN_OFF_EDGE_LN_B + i];
#if defined(MNR_FP16) && (MNR_FP16 == 1)
        normV = clamp(normV, -512.0, 512.0);
#endif
        xH[i] = mhalf(normV);
    }

    // Fused Linear(29->32) -> SiLU -> Linear(32->16) using 4-wide mhalf4 ALU FMA
    mhalf4 yH[4];
    [unroll]
    for (uint o4 = 0u; o4 < 4u; ++o4) {
        uint bOff = GNN_OFF_EDGE_L2_B + o4 * 4u;
        yH[o4] = mhalf4(
            mhalf(labGnnWeights[bOff + 0u]), mhalf(labGnnWeights[bOff + 1u]),
            mhalf(labGnnWeights[bOff + 2u]), mhalf(labGnnWeights[bOff + 3u]));
    }

    [loop]
    for (uint h = 0u; h < 32u; ++h) {
        mhalf acc = mhalf(labGnnWeights[GNN_OFF_EDGE_L1_B + h]);
        uint wOff = GNN_OFF_EDGE_L1_W + h * 29u;
        [unroll]
        for (uint i = 0u; i < 28u; i += 4u) {
            mhalf4 w4 = mhalf4(
                mhalf(labGnnWeights[wOff + i + 0u]), mhalf(labGnnWeights[wOff + i + 1u]),
                mhalf(labGnnWeights[wOff + i + 2u]), mhalf(labGnnWeights[wOff + i + 3u]));
            mhalf4 x4 = mhalf4(xH[i + 0u], xH[i + 1u], xH[i + 2u], xH[i + 3u]);
            acc += dot(w4, x4);
        }
        acc += mhalf(labGnnWeights[wOff + 28u]) * xH[28u];
        float actF = GnnSafeSiLU(float(acc));
#if defined(MNR_FP16) && (MNR_FP16 == 1)
        actF = clamp(actF, -512.0, 512.0);
#endif
        mhalf actH = mhalf(actF);
        [unroll]
        for (uint o4 = 0u; o4 < 4u; ++o4) {
            uint oBase = o4 * 4u;
            mhalf4 wOut = mhalf4(
                mhalf(labGnnWeights[GNN_OFF_EDGE_L2_W + (oBase + 0u) * 32u + h]),
                mhalf(labGnnWeights[GNN_OFF_EDGE_L2_W + (oBase + 1u) * 32u + h]),
                mhalf(labGnnWeights[GNN_OFF_EDGE_L2_W + (oBase + 2u) * 32u + h]),
                mhalf(labGnnWeights[GNN_OFF_EDGE_L2_W + (oBase + 3u) * 32u + h]));
            yH[o4] += wOut * actH;
        }
    }

    float y[16];
    y[0]  = float(yH[0].x); y[1]  = float(yH[0].y); y[2]  = float(yH[0].z); y[3]  = float(yH[0].w);
    y[4]  = float(yH[1].x); y[5]  = float(yH[1].y); y[6]  = float(yH[1].z); y[7]  = float(yH[1].w);
    y[8]  = float(yH[2].x); y[9]  = float(yH[2].y); y[10] = float(yH[2].z); y[11] = float(yH[2].w);
    y[12] = float(yH[3].x); y[13] = float(yH[3].y); y[14] = float(yH[3].z); y[15] = float(yH[3].w);

    float ew[16];
    [unroll]
    for (uint o = 0; o < 16; ++o) {
        float mod = 1.0 + 1.5 * GnnSafeTanh(y[o]);
        float val = fc * mod;
        ew[o] = (isnan(val) || isinf(val)) ? 0.0 : val;
    }

    labGnn[outBase + 0] = float4(ew[0],  ew[1],  ew[2],  ew[3]);
    labGnn[outBase + 1] = float4(ew[4],  ew[5],  ew[6],  ew[7]);
    labGnn[outBase + 2] = float4(ew[8],  ew[9],  ew[10], ew[11]);
    labGnn[outBase + 3] = float4(ew[12], ew[13], ew[14], ew[15]);
}
