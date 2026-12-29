#include "common/lab_gather.hlsli"

[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= RowCount() || tid.y >= LightCount()) return;
    uint base = FeatureBase(tid.y, tid.x);
    float3 p1 = asfloat(labWork[base + 9].xyz);
    float3 secondHop = GatherAnchors(tid.x, tid.y, 9);
    labWork[base + 10] = asuint(float4(p1 + secondHop, 0.0));
}
