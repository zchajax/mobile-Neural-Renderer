// Stage GNN-6: Exact per-light linear combination G(r) = sum_l I_l * T_l(r).
// Always runs even for LightCount() == 0, clearing FinalBase(r) deterministically to 0.
#include "common/lab_gnn_layout.hlsli"

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint row = tid.x;
    if (row >= RowCount()) return;

    float3 totalG = float3(0.0, 0.0, 0.0);
    uint nLights = LightCount();
    [loop]
    for (uint l = 0; l < nLights; ++l) {
        float3 intensity = max(asfloat(labIn[LightBase(l) + 2].xyz), 0.0);
        float3 tUnit = GnnFiniteNonNeg3(labGnn[GnnTOutBase(l, row)].xyz);
        totalG += intensity * tUnit;
    }

    float3 cleanG = GnnFiniteNonNeg3(totalG);
    uint dst = FinalBase(row);
    labWork[dst]     = asuint(float4(cleanG, 0.0));
    labWork[dst + 1] = asuint(float4(cleanG, 0.0));
}
