#include "common/lab_visibility.hlsli"

[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint index = tid.x;
    if (index >= LAB_CELLS) return;
    // Match the reference's meshgrid(indexing="ij").reshape(-1, 3): Z fastest.
    uint3 cell = uint3(index / (LAB_GRID_DIMS.y * LAB_GRID_DIMS.z),
                       (index / LAB_GRID_DIMS.z) % LAB_GRID_DIMS.y,
                       index % LAB_GRID_DIMS.z);
    float3 p = GridMin() + (float3(cell) + 0.5) * CellSize();
    uint2 mask = 0;
    for (uint b = 0; b < BoxCount(); ++b) {
        uint base = BoxBase(b);
        float2 cs = ProxyRotation(base);
        float3 local = ToLocal(p - asfloat(labIn[base].xyz), cs.x, cs.y);
        float3 broad = asfloat(labIn[base + 4].xyz);
        if (all(abs(local) <= broad))
            mask[b >> 5u] |= 1u << (b & 31u);
    }
    labWork[index] = uint4(mask, 0, 0);
}
