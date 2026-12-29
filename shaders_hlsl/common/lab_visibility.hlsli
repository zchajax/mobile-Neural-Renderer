#ifndef MNR_LAB_VISIBILITY
#define MNR_LAB_VISIBILITY
#include "lab_transport.hlsli"

static const uint3 LAB_GRID_DIMS = uint3(32, 16, 32);
static const uint LAB_PROXY_STEPS = 32;

float2 ProxyRotation(uint base) {
    return asfloat(uint2(labIn[base + 1].w, labIn[base + 2].w));
}

uint2 SegmentCandidates(float3 origin, float3 target) {
    float3 lower = GridMin();
    float3 pitch = CellSize();
    float3 upper = lower + float3(LAB_GRID_DIMS) * pitch;
    // Outside the grid, 32 steps may no longer cover every crossing.
    if (any(min(origin, target) < lower) || any(max(origin, target) > upper))
        return uint2(~0u, ~0u);

    float3 start = (origin - lower) / pitch;
    float3 delta = (target - origin) / pitch;
    uint2 mask = 0;
    [loop]
    for (uint i = 0; i < LAB_PROXY_STEPS; ++i) {
        float3 p = start + delta * ((float(i) + 0.5) / float(LAB_PROXY_STEPS));
        uint3 cell = uint3(clamp(p, 0.0, float3(LAB_GRID_DIMS - 1u)));
        uint index = (cell.x * LAB_GRID_DIMS.y + cell.y) * LAB_GRID_DIMS.z + cell.z;
        mask |= labWork[index].xy;
    }
    return mask;
}

bool IntersectsProxy(uint base, float3 relativeOrigin, float3 delta) {
    float2 cs = ProxyRotation(base);
    float3 p = ToLocal(relativeOrigin, cs.x, cs.y);
    float3 v = ToLocal(delta, cs.x, cs.y);
    float3 h = asfloat(labIn[base + 3].xyz);
    bool3 parallel = abs(v) < 1e-12;
    if (any(and(parallel, abs(p) > h))) return false;

    float3 inv = rcp(select(parallel, (float3)1.0, v));
    float3 a = (-h - p) * inv;
    float3 b = ( h - p) * inv;
    float3 lo = select(parallel, (float3)-1e20, min(a, b));
    float3 hi = select(parallel, (float3) 1e20, max(a, b));
    float enter = max(lo.x, max(lo.y, lo.z));
    float leave = min(hi.x, min(hi.y, hi.z));
    // Keep endpoint overlap with adjacent boxes. No origin bias or end trim.
    return leave > 0.0 && enter < 1.0 && enter < leave - 1e-12;
}

// Position words carry stable owner IDs in w. Mask bits use packed box indices.
bool SegmentVisible(uint4 from, float3 n0, uint4 to, float3 n1) {
    float3 origin = asfloat(from.xyz);
    float3 target = asfloat(to.xyz);
    float3 delta = target - origin;
    uint2 mask = SegmentCandidates(origin, target);

    // Coplanar FP32 endpoints can differ by a few ulps after rotation/RSM hits.
    // This tolerance applies only to the owner's outward test, never to slabs.
    float3 scale = max(abs(origin), abs(target));
    float tangentEps = max(1e-6, 2.4e-7 * max(scale.x, max(scale.y, scale.z)));
    bool outward0 = dot(n0, delta) >= -tangentEps;
    bool outward1 = dot(n1, -delta) >= -tangentEps;
    while ((mask.x | mask.y) != 0u) {
        uint part = mask.x != 0u ? 0u : 1u;
        uint bits = mask[part];
        uint box = 32u * part + firstbitlow(bits);
        if (box >= BoxCount()) break; // ascending bits, all-bits outside fallback
        mask[part] = bits & (bits - 1u);
        uint base = BoxBase(box);
        uint4 center = labIn[base];
        if ((outward0 && center.w == from.w) || (outward1 && center.w == to.w))
            continue;
        if (IntersectsProxy(base, origin - asfloat(center.xyz), delta))
            return false;
    }
    return true;
}
#endif
