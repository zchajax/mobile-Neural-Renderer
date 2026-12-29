#include "common/lab_visibility.hlsli"

groupshared float sCdf[512];

float AnchorMass(float3 pos, float3 normal, uint j) {
    uint base = RowBase(j);
    float3 delta = asfloat(labIn[base].xyz) - pos;
    float r2 = dot(delta, delta);
    if (r2 <= 0.05 * 0.05) return 0.0;
    float3 dir = delta / sqrt(r2);
    float4 surface = asfloat(labIn[base + 1]);
    float c0 = max(dot(normal, dir), 0.0);
    float c1 = max(dot(surface.xyz, -dir), 0.0);
    return surface.w * c0 * c1 / (LAB_PI * (r2 + 0.25));
}

[numthreads(64,1,1)]
void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    uint row = gid.x;
    if (row >= RowCount()) return;
    uint4 receiver = labIn[RowBase(row)];
    float3 normal = asfloat(labIn[RowBase(row) + 1].xyz);
    uint anchors = AnchorCount(); // 16..512, not necessarily a power of two
    uint size = 2u << firstbithigh(anchors - 1u);
    for (uint j = lane; j < size; j += 64) {
        float mass = 0.0;
        if (j < anchors) mass = AnchorMass(asfloat(receiver.xyz), normal, j);
        sCdf[j] = mass;
    }
    GroupMemoryBarrierWithGroupSync();

    // Binary indexed CDF: each aligned subtree ends with its summed mass.
    // Only 16 quantiles are needed, so no full prefix down-sweep is necessary.
    for (uint step = 1; step < size; step <<= 1) {
        for (uint end = (lane + 1) * 2 * step - 1; end < size; end += 128 * step)
            sCdf[end] += sCdf[end - step];
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane >= LAB_D) return;
    float rowSum = sCdf[size - 1];
    float target = rowSum * ((float(lane) + 0.5) / float(LAB_D));
    float prefix = 0.0;
    uint index = 0;
    for (uint step = size >> 1; step > 0; step >>= 1) {
        float left = prefix + sCdf[index + step - 1];
        if (left < target) { // lower_bound, including index 0 for zero rows
            prefix = left;
            index += step;
        }
    }
    index = min(index, anchors - 1u);

    // Selection is unoccluded; repeated indices retain their full stratum mass.
    float weight = rowSum / float(LAB_D);
    uint visible = 0;
    if (weight > 0.0) {
        uint base = RowBase(index);
        visible = SegmentVisible(receiver, normal, labIn[base], asfloat(labIn[base + 1].xyz))
                  ? 1u : 0u;
    }
    labWork[EdgeBase(row) + lane] = uint4(index, asuint(weight), visible, 0);
}
