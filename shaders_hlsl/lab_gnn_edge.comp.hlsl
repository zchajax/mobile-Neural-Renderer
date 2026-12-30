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

    // LayerNorm(29)
    float mean = 0.0;
    [unroll] for (uint i = 0; i < 29; ++i) mean += x[i];
    mean *= (1.0 / 29.0);
    float var = 0.0;
    [unroll] for (uint i = 0; i < 29; ++i) {
        float d = x[i] - mean;
        var += d * d;
    }
    float invStd = rsqrt(var * (1.0 / 29.0) + 1e-5);
    [unroll] for (uint i = 0; i < 29; ++i) {
        x[i] = (x[i] - mean) * invStd * labGnnWeights[GNN_OFF_EDGE_LN_W + i] + labGnnWeights[GNN_OFF_EDGE_LN_B + i];
    }

    // Fused Linear(29->32) -> SiLU -> Linear(32->16) (no 32-element hidden array spill)
    float y[16];
    [unroll] for (uint o = 0; o < 16; ++o) y[o] = labGnnWeights[GNN_OFF_EDGE_L2_B + o];

    [loop]
    for (uint h = 0; h < 32; ++h) {
        float acc = labGnnWeights[GNN_OFF_EDGE_L1_B + h];
        uint wOff = GNN_OFF_EDGE_L1_W + h * 29u;
        [loop]
        for (uint i = 0; i < 29; ++i) {
            acc += labGnnWeights[wOff + i] * x[i];
        }
        float act = GnnSafeSiLU(acc);
        [unroll]
        for (uint o = 0; o < 16; ++o) {
            y[o] += labGnnWeights[GNN_OFF_EDGE_L2_W + o * 32u + h] * act;
        }
    }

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
