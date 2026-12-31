// Stage GNN-1: Light-independent per-row f_cap[16] & node_geom[10].
#include "common/lab_gnn_layout.hlsli"

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint r = tid.x;
    if (r >= RowCount()) return;

    uint rBase = RowBase(r);
    float3 rPos = asfloat(labIn[rBase].xyz);
    float3 rNrm = asfloat(labIn[rBase + 1].xyz);
    float3 rAlb = max(asfloat(labIn[rBase + 2].xyz), 0.0);

    float fRaw[LAB_D];
    uint nbr[LAB_D];
    float enclRaw = 0.0;
    float visSum = 0.0;
    uint aCnt = AnchorCount();

    [loop]
    for (uint k = 0; k < LAB_D; ++k) {
        uint4 e = labWork[EdgeBase(r) + k];
        uint j = min(e.x, max(aCnt, 1u) - 1u);
        float mass = max(asfloat(e.y), 0.0);
        float vis = (e.z != 0u && e.x < aCnt) ? 1.0 : 0.0;
        float fr = mass * vis;
        nbr[k] = j;
        fRaw[k] = fr;
        enclRaw += fr;
        visSum += vis;
    }

    float scale = max(enclRaw / 0.96, 1.0);
    float fCap[LAB_D];
    float fSum = 0.0;
    float3 envAlbW = float3(0.0, 0.0, 0.0);
    float distSum = 0.0;

    [loop]
    for (uint k = 0; k < LAB_D; ++k) {
        float fc = fRaw[k] / scale;
        fCap[k] = fc;
        fSum += fc;
        uint aBase = RowBase(nbr[k]);
        float3 aPos = asfloat(labIn[aBase].xyz);
        float3 aAlb = max(asfloat(labIn[aBase + 2].xyz), 0.0);
        float dist = length(aPos - rPos);
        envAlbW += fc * aAlb;
        distSum += fc * dist;
    }

    float meanDist = distSum / max(fSum, 1e-6);
    float visFrac = visSum / float(LAB_D);

    // Store f_cap as 4 float4 words
    uint fcBase = GnnFCapBase(r);
    labGnn[fcBase + 0] = float4(fCap[0],  fCap[1],  fCap[2],  fCap[3]);
    labGnn[fcBase + 1] = float4(fCap[4],  fCap[5],  fCap[6],  fCap[7]);
    labGnn[fcBase + 2] = float4(fCap[8],  fCap[9],  fCap[10], fCap[11]);
    labGnn[fcBase + 3] = float4(fCap[12], fCap[13], fCap[14], fCap[15]);

    // Store node_geom[0..9] as 3 float4 words; ng2.z caches encl_cap = sum(f_cap) in [0, 0.96]:
    // [0..3]: rNrm.y, enclRaw, visFrac, rAlb.x
    // [4..7]: rAlb.y, rAlb.z, envAlbW.x, envAlbW.y
    // [8..10]: envAlbW.z, log1p(meanDist), enclCap
    uint ngBase = GnnNodeGeomBase(r);
    labGnn[ngBase + 0] = float4(rNrm.y, enclRaw, visFrac, rAlb.x);
    labGnn[ngBase + 1] = float4(rAlb.y, rAlb.z, envAlbW.x, envAlbW.y);
    labGnn[ngBase + 2] = float4(envAlbW.z, log(1.0 + max(meanDist, 0.0)), fSum, 0.0);
}
