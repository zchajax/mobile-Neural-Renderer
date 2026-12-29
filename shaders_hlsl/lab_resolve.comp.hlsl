#include "common/lab_transport.hlsli"

[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint row = tid.x;
    if (row >= RowCount()) return;
    float4 gains = asfloat(labIn[3]);
    float3 oneHop = 0, twoHops = 0;
    for (uint light = 0; light < LightCount(); ++light) {
        uint base = FeatureBase(light, row);
        float3 intensity = asfloat(labIn[LightBase(light) + 2].xyz);
        float3 h0 = asfloat(labWork[base].xyz);
        float3 p1 = asfloat(labWork[base + 9].xyz);
        float3 p2 = asfloat(labWork[base + 10].xyz); // already includes P1
        oneHop  += intensity * (gains.x * h0 + gains.y * p1);
        twoHops += intensity * (gains.z * h0 + gains.w * p2);
    }
    // Resolve runs even for an empty light list, clearing both complete words.
    uint dst = FinalBase(row);
    labWork[dst]     = asuint(float4(oneHop, 0.0));
    labWork[dst + 1] = asuint(float4(twoHops, 0.0));
}
