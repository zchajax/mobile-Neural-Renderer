// Stage GNN-5: Parallel Hop-2 gather + 103->96->96->48 carrier-weight readout MLP.
// Dispatched as 1 workgroup (64 threads) per (row, light). Total groupshared < 3.4 KB (zero register spill).
#include "common/lab_gnn_layout.hlsli"

groupshared float4 sEdgeMsg[LAB_D][4];
groupshared float4 sEdgeB3[LAB_D];
groupshared float4 sEdgeMax[LAB_D];
groupshared float  sCtx[104];
groupshared float  sH0[96];
groupshared float  sH1[96];
groupshared float  sW[48];
groupshared float3 sCarriers[16];
groupshared float3 sH0Base;
groupshared float  sRed[64];

inline float3 ProjectLatToRgb(uint wOff, float m[16]) {
    float3 rgb = float3(0.0, 0.0, 0.0);
    [unroll]
    for (uint c = 0; c < 3; ++c) {
        float acc = 0.0;
        uint rowOff = wOff + c * 16u;
        [unroll]
        for (uint i = 0; i < 16; ++i) {
            acc += labGnnWeights[rowOff + i] * m[i];
        }
        if (c == 0u) rgb.x = acc;
        else if (c == 1u) rgb.y = acc;
        else rgb.z = acc;
    }
    return rgb;
}

void ParallelLayerNormCtx(uint lane, uint n, uint wOff, uint bOff) {
    float s = 0.0;
    for (uint i = lane; i < n; i += 64u) s += sCtx[i];
    sRed[lane] = s;
    [loop]
    for (uint st = 32u; st > 0u; st >>= 1u) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < st) sRed[lane] += sRed[lane + st];
    }
    GroupMemoryBarrierWithGroupSync();
    float mean = sRed[0] / float(n);
    GroupMemoryBarrierWithGroupSync();

    float v = 0.0;
    for (uint i = lane; i < n; i += 64u) {
        float d = sCtx[i] - mean;
        v += d * d;
    }
    sRed[lane] = v;
    [loop]
    for (uint st = 32u; st > 0u; st >>= 1u) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < st) sRed[lane] += sRed[lane + st];
    }
    GroupMemoryBarrierWithGroupSync();
    float invStd = rsqrt(sRed[0] / float(n) + 1e-5);
    for (uint i = lane; i < n; i += 64u) {
        float z = (sCtx[i] - mean) * invStd * labGnnWeights[wOff + i] + labGnnWeights[bOff + i];
#if defined(MNR_FP16) && (MNR_FP16 == 1)
        z = clamp(z, -512.0, 512.0);
#endif
        sCtx[i] = z;
    }
    GroupMemoryBarrierWithGroupSync();
}

void ParallelLayerNormH0SiLU(uint lane, uint wOff, uint bOff) {
    float s = 0.0;
    for (uint i = lane; i < 96u; i += 64u) s += sH0[i];
    sRed[lane] = s;
    [loop]
    for (uint st = 32u; st > 0u; st >>= 1u) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < st) sRed[lane] += sRed[lane + st];
    }
    GroupMemoryBarrierWithGroupSync();
    float mean = sRed[0] * (1.0 / 96.0);
    GroupMemoryBarrierWithGroupSync();

    float v = 0.0;
    for (uint i = lane; i < 96u; i += 64u) {
        float d = sH0[i] - mean;
        v += d * d;
    }
    sRed[lane] = v;
    [loop]
    for (uint st = 32u; st > 0u; st >>= 1u) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < st) sRed[lane] += sRed[lane + st];
    }
    GroupMemoryBarrierWithGroupSync();
    float invStd = rsqrt(sRed[0] * (1.0 / 96.0) + 1e-5);
    for (uint i = lane; i < 96u; i += 64u) {
        float z = (sH0[i] - mean) * invStd * labGnnWeights[wOff + i] + labGnnWeights[bOff + i];
        float a = GnnSafeSiLU(z);
#if defined(MNR_FP16) && (MNR_FP16 == 1)
        a = clamp(a, -512.0, 512.0);
#endif
        sH0[i] = a;
    }
    GroupMemoryBarrierWithGroupSync();
}

void ParallelLayerNormH1SiLU(uint lane, uint wOff, uint bOff) {
    float s = 0.0;
    for (uint i = lane; i < 96u; i += 64u) s += sH1[i];
    sRed[lane] = s;
    [loop]
    for (uint st = 32u; st > 0u; st >>= 1u) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < st) sRed[lane] += sRed[lane + st];
    }
    GroupMemoryBarrierWithGroupSync();
    float mean = sRed[0] * (1.0 / 96.0);
    GroupMemoryBarrierWithGroupSync();

    float v = 0.0;
    for (uint i = lane; i < 96u; i += 64u) {
        float d = sH1[i] - mean;
        v += d * d;
    }
    sRed[lane] = v;
    [loop]
    for (uint st = 32u; st > 0u; st >>= 1u) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < st) sRed[lane] += sRed[lane + st];
    }
    GroupMemoryBarrierWithGroupSync();
    float invStd = rsqrt(sRed[0] * (1.0 / 96.0) + 1e-5);
    for (uint i = lane; i < 96u; i += 64u) {
        float z = (sH1[i] - mean) * invStd * labGnnWeights[wOff + i] + labGnnWeights[bOff + i];
        float a = GnnSafeSiLU(z);
#if defined(MNR_FP16) && (MNR_FP16 == 1)
        a = clamp(a, -512.0, 512.0);
#endif
        sH1[i] = a;
    }
    GroupMemoryBarrierWithGroupSync();
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    uint row = gid.x;
    uint light = gid.y;
    if (row >= RowCount() || light >= LightCount()) return;

    // Step 1: Parallel Hop-2 gather over 16 anchor edges
    if (lane < LAB_D) {
        uint4 e = labWork[EdgeBase(row) + lane];
        uint j = e.x;
        if (e.z != 0u && j < AnchorCount()) {
            float fc = GnnReadFCap(row, lane);
            uint ewBase = GnnEffWBase(row, lane);
            uint l1Base = GnnLat1Base(light, j);
            sEdgeMsg[lane][0] = labGnn[ewBase + 0] * labGnn[l1Base + 0];
            sEdgeMsg[lane][1] = labGnn[ewBase + 1] * labGnn[l1Base + 1];
            sEdgeMsg[lane][2] = labGnn[ewBase + 2] * labGnn[l1Base + 2];
            sEdgeMsg[lane][3] = labGnn[ewBase + 3] * labGnn[l1Base + 3];

            float3 b3j = GnnFiniteNonNeg3(labGnn[GnnB3Hop1Base(light, j)].xyz);
            float3 albj = max(asfloat(labIn[RowBase(j) + 2].xyz), 0.0);
            float3 refl = b3j * albj;
            float3 contrib = fc * refl;
            sEdgeB3[lane] = float4(contrib, 0.0);
            sEdgeMax[lane] = float4(contrib, 0.0);
        } else {
            sEdgeMsg[lane][0] = float4(0.0, 0.0, 0.0, 0.0);
            sEdgeMsg[lane][1] = float4(0.0, 0.0, 0.0, 0.0);
            sEdgeMsg[lane][2] = float4(0.0, 0.0, 0.0, 0.0);
            sEdgeMsg[lane][3] = float4(0.0, 0.0, 0.0, 0.0);
            sEdgeB3[lane] = float4(0.0, 0.0, 0.0, 0.0);
            sEdgeMax[lane] = float4(0.0, 0.0, 0.0, 0.0);
        }
    }
    [loop]
    for (uint st = 8u; st > 0u; st >>= 1u) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < st) {
            sEdgeMsg[lane][0] += sEdgeMsg[lane + st][0];
            sEdgeMsg[lane][1] += sEdgeMsg[lane + st][1];
            sEdgeMsg[lane][2] += sEdgeMsg[lane + st][2];
            sEdgeMsg[lane][3] += sEdgeMsg[lane + st][3];
            sEdgeB3[lane]     += sEdgeB3[lane + st];
            sEdgeMax[lane]     = max(sEdgeMax[lane], sEdgeMax[lane + st]);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 2: Assemble 103-D context & 16 RGB carriers on lane 0
    if (lane == 0u) {
        uint fb = FeatureBase(light, row);
        float4 f0 = asfloat(labWork[fb + 0]);
        float4 f1 = asfloat(labWork[fb + 1]);
        float4 f2 = asfloat(labWork[fb + 2]);
        float4 f3 = asfloat(labWork[fb + 3]);
        float4 f4 = asfloat(labWork[fb + 4]);
        float4 f5 = asfloat(labWork[fb + 5]);
        float4 f6 = asfloat(labWork[fb + 6]);
        float4 f7 = asfloat(labWork[fb + 7]);

        float3 H0 = GnnFiniteNonNeg3(f0.xyz);
        float3 H1 = GnnFiniteNonNeg3(float3(f0.w, f1.xy));
        float3 H2 = GnnFiniteNonNeg3(float3(f1.zw, f2.x));
        float3 H3 = GnnFiniteNonNeg3(f2.yzw);
        float3 H4 = GnnFiniteNonNeg3(f3.xyz);
        float3 H5 = GnnFiniteNonNeg3(float3(f3.w, f4.xy));
        float3 H6 = GnnFiniteNonNeg3(float3(f4.zw, f5.x));
        float3 H7 = GnnFiniteNonNeg3(f5.yzw);

        sCtx[0]  = GnnLhdr(H0.x); sCtx[1]  = GnnLhdr(H0.y); sCtx[2]  = GnnLhdr(H0.z);
        sCtx[3]  = GnnLhdr(H1.x); sCtx[4]  = GnnLhdr(H1.y); sCtx[5]  = GnnLhdr(H1.z);
        sCtx[6]  = GnnLhdr(H2.x); sCtx[7]  = GnnLhdr(H2.y); sCtx[8]  = GnnLhdr(H2.z);
        sCtx[9]  = GnnLhdr(H3.x); sCtx[10] = GnnLhdr(H3.y); sCtx[11] = GnnLhdr(H3.z);
        sCtx[12] = GnnLhdr(H4.x); sCtx[13] = GnnLhdr(H4.y); sCtx[14] = GnnLhdr(H4.z);
        sCtx[15] = GnnLhdr(H5.x); sCtx[16] = GnnLhdr(H5.y); sCtx[17] = GnnLhdr(H5.z);
        sCtx[18] = GnnLhdr(H6.x); sCtx[19] = GnnLhdr(H6.y); sCtx[20] = GnnLhdr(H6.z);
        sCtx[21] = GnnLhdr(H7.x); sCtx[22] = GnnLhdr(H7.y); sCtx[23] = GnnLhdr(H7.z);

        float3 r01 = clamp(H0 / (H1 + 1e-5), 0.0, 5.0);
        float3 r45 = clamp(H4 / (H5 + 1e-5), 0.0, 5.0);
        float3 r60 = clamp(H6 / (H0 + 1e-5), 0.0, 5.0);
        float3 r20 = clamp(H2 / (H0 + 1e-5), 0.0, 5.0);
        float3 r30 = clamp(H3 / (H0 + 1e-5), 0.0, 5.0);

        sCtx[24] = r01.x; sCtx[25] = r01.y; sCtx[26] = r01.z;
        sCtx[27] = r45.x; sCtx[28] = r45.y; sCtx[29] = r45.z;
        sCtx[30] = r60.x; sCtx[31] = r60.y; sCtx[32] = r60.z;
        sCtx[33] = r20.x; sCtx[34] = r20.y; sCtx[35] = r20.z;
        sCtx[36] = r30.x; sCtx[37] = r30.y; sCtx[38] = r30.z;

        sCtx[39] = f6.y; // normal.y
        sCtx[40] = f6.w; // log1p(dist)
        sCtx[41] = f7.x; // dot(n, toLight)
        sCtx[42] = f7.y; // facing / N
        sCtx[43] = f7.z; // K / N
        sCtx[44] = f7.w; // vis_rate

        float4 ng0 = labGnn[GnnNodeGeomBase(row) + 0];
        float4 ng1 = labGnn[GnnNodeGeomBase(row) + 1];
        float4 ng2 = labGnn[GnnNodeGeomBase(row) + 2];
        sCtx[45] = ng0.x; sCtx[46] = ng0.y; sCtx[47] = ng0.z; sCtx[48] = ng0.w;
        sCtx[49] = ng1.x; sCtx[50] = ng1.y; sCtx[51] = ng1.z; sCtx[52] = ng1.w;
        sCtx[53] = ng2.x; sCtx[54] = ng2.y;

        // Hop 1 latent, B3, maxpool
        uint m1Base = GnnMsg1Base(light, row);
        float4 m1_0 = labGnn[m1Base + 0];
        float4 m1_1 = labGnn[m1Base + 1];
        float4 m1_2 = labGnn[m1Base + 2];
        float4 m1_3 = labGnn[m1Base + 3];
        float m1[16];
        m1[0]  = m1_0.x; m1[1]  = m1_0.y; m1[2]  = m1_0.z; m1[3]  = m1_0.w;
        m1[4]  = m1_1.x; m1[5]  = m1_1.y; m1[6]  = m1_1.z; m1[7]  = m1_1.w;
        m1[8]  = m1_2.x; m1[9]  = m1_2.y; m1[10] = m1_2.z; m1[11] = m1_2.w;
        m1[12] = m1_3.x; m1[13] = m1_3.y; m1[14] = m1_3.z; m1[15] = m1_3.w;
        [unroll] for (uint i = 0; i < 16; ++i) sCtx[55 + i] = GnnLhdrSigned(m1[i]);

        float3 b3_1 = GnnFiniteNonNeg3(labGnn[GnnB3Hop1Base(light, row)].xyz);
        float3 mx_1 = GnnFiniteNonNeg3(labGnn[GnnMaxHop1Base(light, row)].xyz);
        sCtx[71] = log(1.0 + ((b3_1.x + b3_1.y + b3_1.z) * (1.0 / 3.0)) * 100.0);
        sCtx[72] = GnnLhdr(mx_1.x); sCtx[73] = GnnLhdr(mx_1.y); sCtx[74] = GnnLhdr(mx_1.z);

        // Hop 2 latent, B3, maxpool
        float4 m2_0 = sEdgeMsg[0][0];
        float4 m2_1 = sEdgeMsg[0][1];
        float4 m2_2 = sEdgeMsg[0][2];
        float4 m2_3 = sEdgeMsg[0][3];
        float m2[16];
        m2[0]  = m2_0.x; m2[1]  = m2_0.y; m2[2]  = m2_0.z; m2[3]  = m2_0.w;
        m2[4]  = m2_1.x; m2[5]  = m2_1.y; m2[6]  = m2_1.z; m2[7]  = m2_1.w;
        m2[8]  = m2_2.x; m2[9]  = m2_2.y; m2[10] = m2_2.z; m2[11] = m2_2.w;
        m2[12] = m2_3.x; m2[13] = m2_3.y; m2[14] = m2_3.z; m2[15] = m2_3.w;
        [unroll] for (uint i = 0; i < 16; ++i) sCtx[75 + i] = GnnLhdrSigned(m2[i]);

        float3 b3_2 = GnnFiniteNonNeg3(sEdgeB3[0].xyz);
        float3 mx_2 = GnnFiniteNonNeg3(sEdgeMax[0].xyz);
        sCtx[91] = log(1.0 + ((b3_2.x + b3_2.y + b3_2.z) * (1.0 / 3.0)) * 100.0);
        sCtx[92] = GnnLhdr(mx_2.x); sCtx[93] = GnnLhdr(mx_2.y); sCtx[94] = GnnLhdr(mx_2.z);

        // M10 Neumann-series + Omega^2 enclosure-bounded carriers (zero unoccluded H1/H5 leakage!)
        sH0Base = H0;
        float enclCap = GnnFiniteNonNeg(ng2.z); // sum(f_cap) in [0, 0.96], strictly 0 in open sky
        float e2 = enclCap * enclCap;
        float3 cH0 = H0 * enclCap;
        float3 cH2 = H2 * e2;
        float3 cH3 = H3 * e2;
        float3 cH4 = H4 * e2;
        float3 cH6 = H6;

        float dPos = GnnFiniteNonNeg(labGnn[GnnDUnitBase(light, row)].x);
        float3 envAlbQ = max(float3(ng1.z, ng1.w, ng2.x), 0.0);
        float3 rAlb = max(float3(ng0.w, ng1.x, ng1.y), 0.0);
        float3 dEnv = dPos * envAlbQ * enclCap;
        float dGate = dPos / (dPos + 1e-4);
        float3 dH0E = dGate * cH0 * enclCap;
        float3 dSelf2 = dEnv * rAlb;
        float3 dAlbE = dPos * rAlb * e2;

        sCtx[95]  = GnnLhdr(dPos);
        sCtx[96]  = GnnLhdr(dEnv.x); sCtx[97]  = GnnLhdr(dEnv.y); sCtx[98]  = GnnLhdr(dEnv.z);
        sCtx[99]  = GnnLhdr(dH0E.x); sCtx[100] = GnnLhdr(dH0E.y); sCtx[101] = GnnLhdr(dH0E.z);
        sCtx[102] = dGate;

        float3 lumaW = float3(0.2126, 0.7152, 0.0722);
        float eEnv = dot(cH0 + 0.2 * cH4 + b3_1 + b3_2 + dEnv + dSelf2, lumaW);

        sCarriers[0]  = cH0;
        sCarriers[1]  = cH2;
        sCarriers[2]  = cH3;
        sCarriers[3]  = cH4;
        sCarriers[4]  = cH6;
        sCarriers[5]  = ProjectLatToRgb(GNN_OFF_MSG_RGB0_W, m1);
        sCarriers[6]  = ProjectLatToRgb(GNN_OFF_MSG_RGB1_W, m2);
        sCarriers[7]  = b3_1;
        sCarriers[8]  = b3_2;
        sCarriers[9]  = mx_1;
        sCarriers[10] = mx_2;
        sCarriers[11] = dEnv;
        sCarriers[12] = dH0E;
        sCarriers[13] = dSelf2;
        sCarriers[14] = dAlbE;
        sCarriers[15] = float3(eEnv, eEnv, eEnv);
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 3: Parallel LayerNorm(103) -> Linear(103->96) -> LayerNorm(96)+SiLU (4-wide mhalf4 FMA)
    ParallelLayerNormCtx(lane, 103u, GNN_OFF_READ_LN0_W, GNN_OFF_READ_LN0_B);
    for (uint o = lane; o < 96u; o += 64u) {
        mhalf acc = mhalf(labGnnWeights[GNN_OFF_READ_L1_B + o]);
        uint wOff = GNN_OFF_READ_L1_W + o * 103u;
        [loop]
        for (uint i = 0u; i < 100u; i += 4u) {
            mhalf4 w4 = mhalf4(
                mhalf(labGnnWeights[wOff + i + 0u]), mhalf(labGnnWeights[wOff + i + 1u]),
                mhalf(labGnnWeights[wOff + i + 2u]), mhalf(labGnnWeights[wOff + i + 3u]));
            mhalf4 x4 = mhalf4(
                mhalf(sCtx[i + 0u]), mhalf(sCtx[i + 1u]),
                mhalf(sCtx[i + 2u]), mhalf(sCtx[i + 3u]));
            acc += dot(w4, x4);
        }
        acc += mhalf(labGnnWeights[wOff + 100u]) * mhalf(sCtx[100u])
             + mhalf(labGnnWeights[wOff + 101u]) * mhalf(sCtx[101u])
             + mhalf(labGnnWeights[wOff + 102u]) * mhalf(sCtx[102u]);
        sH0[o] = float(acc);
    }
    GroupMemoryBarrierWithGroupSync();
    ParallelLayerNormH0SiLU(lane, GNN_OFF_READ_LN1_W, GNN_OFF_READ_LN1_B);

    // Step 4: Parallel Linear(96->96) -> LayerNorm(96)+SiLU (4-wide mhalf4 FMA)
    for (uint o = lane; o < 96u; o += 64u) {
        mhalf acc = mhalf(labGnnWeights[GNN_OFF_READ_L2_B + o]);
        uint wOff = GNN_OFF_READ_L2_W + o * 96u;
        [loop]
        for (uint i = 0u; i < 96u; i += 4u) {
            mhalf4 w4 = mhalf4(
                mhalf(labGnnWeights[wOff + i + 0u]), mhalf(labGnnWeights[wOff + i + 1u]),
                mhalf(labGnnWeights[wOff + i + 2u]), mhalf(labGnnWeights[wOff + i + 3u]));
            mhalf4 x4 = mhalf4(
                mhalf(sH0[i + 0u]), mhalf(sH0[i + 1u]),
                mhalf(sH0[i + 2u]), mhalf(sH0[i + 3u]));
            acc += dot(w4, x4);
        }
        sH1[o] = float(acc);
    }
    GroupMemoryBarrierWithGroupSync();
    ParallelLayerNormH1SiLU(lane, GNN_OFF_READ_LN2_W, GNN_OFF_READ_LN2_B);

    // Step 5: Parallel Linear(96->48) + 4 * tanh(y / 4) (4-wide mhalf4 FMA)
    if (lane < 48u) {
        mhalf acc = mhalf(labGnnWeights[GNN_OFF_READ_L3_B + lane]);
        uint wOff = GNN_OFF_READ_L3_W + lane * 96u;
        [loop]
        for (uint i = 0u; i < 96u; i += 4u) {
            mhalf4 w4 = mhalf4(
                mhalf(labGnnWeights[wOff + i + 0u]), mhalf(labGnnWeights[wOff + i + 1u]),
                mhalf(labGnnWeights[wOff + i + 2u]), mhalf(labGnnWeights[wOff + i + 3u]));
            mhalf4 x4 = mhalf4(
                mhalf(sH1[i + 0u]), mhalf(sH1[i + 1u]),
                mhalf(sH1[i + 2u]), mhalf(sH1[i + 3u]));
            acc += dot(w4, x4);
        }
        sW[lane] = 4.0 * GnnSafeTanh(float(acc) * 0.25);
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 6: Neumann-series skip + homogeneous weighted carrier sum -> ReLU -> T_l
    if (lane == 0u) {
        float3 sum = sH0Base;
        [unroll]
        for (uint c = 0; c < 16; ++c) {
            float3 wc = float3(sW[c * 3u + 0u], sW[c * 3u + 1u], sW[c * 3u + 2u]);
            sum += wc * sCarriers[c];
        }
        labGnn[GnnTOutBase(light, row)] = float4(GnnFiniteNonNeg3(sum), 0.0);
    }
}
