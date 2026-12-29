#ifndef MNR_LAB_GATHER
#define MNR_LAB_GATHER
#include "lab_transport.hlsli"

// One uncalibrated B3 hop. Only anchors are sources, even for anchor receivers.
float3 GatherAnchors(uint row, uint light, uint sourceOffset) {
    float3 sum = 0;
    float visibleMass = 0;
    [loop]
    for (uint i = 0; i < LAB_D; ++i) {
        uint4 edge = labWork[EdgeBase(row) + i];
        uint j = edge.x;
        if (edge.z == 0 || j >= AnchorCount()) continue;
        float weight = asfloat(edge.y);
        float3 albedo = asfloat(labIn[RowBase(j) + 2].xyz);
        float3 incoming = asfloat(labWork[FeatureBase(light, j) + sourceOffset].xyz);
        sum += weight * (albedo * incoming);
        visibleMass += weight;
    }
    // Same factor for every visible edge; apply it once after the gather.
    return sum / max(visibleMass / 0.96, 1.0);
}
#endif
