// Stage GNN-4: Per-light Hop-1 message gather + anchor inter-hop mix & geometry gate.
// Strictly zero-conserving: zero incoming lat0 & H0 -> zero msg1, b3_1, b3_max1, lat1.
#include "common/lab_gnn_layout.hlsli"

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint r = tid.x;
    uint l = tid.y;
    if (r >= RowCount() || l >= LightCount()) return;

    float4 msg0 = float4(0.0, 0.0, 0.0, 0.0);
    float4 msg1 = float4(0.0, 0.0, 0.0, 0.0);
    float4 msg2 = float4(0.0, 0.0, 0.0, 0.0);
    float4 msg3 = float4(0.0, 0.0, 0.0, 0.0);
    float3 b3Sum = float3(0.0, 0.0, 0.0);
    float3 b3Max = float3(0.0, 0.0, 0.0);

    uint aCnt = AnchorCount();
    [loop]
    for (uint k = 0; k < LAB_D; ++k) {
        uint4 e = labWork[EdgeBase(r) + k];
        uint j = e.x;
        if (e.z == 0u || j >= aCnt) continue;

        float fc = GnnReadFCap(r, k);
        uint ewBase = GnnEffWBase(r, k);
        uint latBase = GnnLat0Base(l, j);

        msg0 += labGnn[ewBase + 0] * labGnn[latBase + 0];
        msg1 += labGnn[ewBase + 1] * labGnn[latBase + 1];
        msg2 += labGnn[ewBase + 2] * labGnn[latBase + 2];
        msg3 += labGnn[ewBase + 3] * labGnn[latBase + 3];

        float3 h0j = GnnFiniteNonNeg3(asfloat(labWork[FeatureBase(l, j)].xyz));
        float3 albj = max(asfloat(labIn[RowBase(j) + 2].xyz), 0.0);
        float3 refl = h0j * albj;
        b3Sum += fc * refl;
        b3Max = max(b3Max, refl);
    }

    uint mDst = GnnMsg1Base(l, r);
    labGnn[mDst + 0] = msg0;
    labGnn[mDst + 1] = msg1;
    labGnn[mDst + 2] = msg2;
    labGnn[mDst + 3] = msg3;
    labGnn[GnnB3Hop1Base(l, r)]  = float4(GnnFiniteNonNeg3(b3Sum), 0.0);
    labGnn[GnnMaxHop1Base(l, r)] = float4(GnnFiniteNonNeg3(b3Max), 0.0);

    // Only anchors participate as hop-2 message senders
    if (r >= aCnt) return;

    float m[16];
    m[0]  = msg0.x; m[1]  = msg0.y; m[2]  = msg0.z; m[3]  = msg0.w;
    m[4]  = msg1.x; m[5]  = msg1.y; m[6]  = msg1.z; m[7]  = msg1.w;
    m[8]  = msg2.x; m[9]  = msg2.y; m[10] = msg2.z; m[11] = msg2.w;
    m[12] = msg3.x; m[13] = msg3.y; m[14] = msg3.z; m[15] = msg3.w;

    // Bias-free hop_mix[0] (16 -> 16)
    float mixA[16];
    [unroll]
    for (uint o = 0; o < 16; ++o) {
        uint wOff = GNN_OFF_HOP_MIX_W + o * 16u;
        float acc = 0.0;
        [unroll]
        for (uint i = 0; i < 16; ++i) {
            acc += labGnnWeights[wOff + i] * m[i];
        }
        mixA[o] = acc;
    }

    // Geometry-conditioned hop_gate[0] (26 -> 64 -> 16)
    float4 ng0 = labGnn[GnnNodeGeomBase(r) + 0];
    float4 ng1 = labGnn[GnnNodeGeomBase(r) + 1];
    float4 ng2 = labGnn[GnnNodeGeomBase(r) + 2];

    float gIn[26];
    gIn[0] = ng0.x; gIn[1] = ng0.y; gIn[2] = ng0.z; gIn[3] = ng0.w;
    gIn[4] = ng1.x; gIn[5] = ng1.y; gIn[6] = ng1.z; gIn[7] = ng1.w;
    gIn[8] = ng2.x; gIn[9] = ng2.y;
    [unroll]
    for (uint i = 0; i < 16; ++i) {
        gIn[10 + i] = log(1.0 + abs(m[i]) * 100.0);
    }

    // LayerNorm(26)
    float mean = 0.0;
    [unroll] for (uint i = 0; i < 26; ++i) mean += gIn[i];
    mean *= (1.0 / 26.0);
    float var = 0.0;
    [unroll] for (uint i = 0; i < 26; ++i) {
        float d = gIn[i] - mean;
        var += d * d;
    }
    float invStd = rsqrt(var * (1.0 / 26.0) + 1e-5);
    [unroll] for (uint i = 0; i < 26; ++i) {
        gIn[i] = (gIn[i] - mean) * invStd * labGnnWeights[GNN_OFF_GATE_LN_W + i] + labGnnWeights[GNN_OFF_GATE_LN_B + i];
    }

    // Fused Linear(26->64) -> SiLU -> Linear(64->16)
    float gate[16];
    [unroll] for (uint o = 0; o < 16; ++o) gate[o] = labGnnWeights[GNN_OFF_GATE_L2_B + o];

    [loop]
    for (uint h = 0; h < 64; ++h) {
        float acc = labGnnWeights[GNN_OFF_GATE_L1_B + h];
        uint wOff = GNN_OFF_GATE_L1_W + h * 26u;
        [loop]
        for (uint i = 0; i < 26; ++i) {
            acc += labGnnWeights[wOff + i] * gIn[i];
        }
        float act = GnnSafeSiLU(acc);
        [unroll]
        for (uint o = 0; o < 16; ++o) {
            gate[o] += labGnnWeights[GNN_OFF_GATE_L2_W + o * 64u + h] * act;
        }
    }

    float lat1[16];
    [unroll]
    for (uint o = 0; o < 16; ++o) {
        float val = mixA[o] * (1.0 + GnnSafeTanh(gate[o]));
        lat1[o] = (isnan(val) || isinf(val)) ? 0.0 : val;
    }

    uint lDst = GnnLat1Base(l, r);
    labGnn[lDst + 0] = float4(lat1[0],  lat1[1],  lat1[2],  lat1[3]);
    labGnn[lDst + 1] = float4(lat1[4],  lat1[5],  lat1[6],  lat1[7]);
    labGnn[lDst + 2] = float4(lat1[8],  lat1[9],  lat1[10], lat1[11]);
    labGnn[lDst + 3] = float4(lat1[12], lat1[13], lat1[14], lat1[15]);
}
