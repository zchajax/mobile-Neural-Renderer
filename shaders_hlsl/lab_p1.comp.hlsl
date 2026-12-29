#include "common/lab_gather.hlsli"

[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= RowCount() || tid.y >= LightCount()) return;
    float3 p1 = GatherAnchors(tid.x, tid.y, 0); // H0.xyz
    labWork[FeatureBase(tid.y, tid.x) + 9] = asuint(float4(p1, 0.0));
}
