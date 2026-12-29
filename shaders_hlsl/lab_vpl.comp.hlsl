#include "common/lab_transport.hlsli"

float StratumJitter(uint seed, uint i) {
    uint x = (seed + i) * 747796405u + 2891336453u;
    x = (x ^ (x >> ((x >> 28) + 4))) * 277803737u;
    return float(((x >> 22) ^ x) >> 8) / 16777216.0;
}

groupshared float cdf[96];

uint SelectTexel(uint l, uint count, float target) {
    // Lower bound in weight units. Zero jitter in stratum 0 must still skip
    // leading misses, which are absent from the reference's compact CDF.
    uint lo = 0, hi = count - 1;
    float before = 0;
    while (lo < hi) {
        uint mid = (lo + hi) / 2;
        float end = cdf[mid];
        if (end > 0 && end >= target) hi = mid;
        else {
            lo = mid + 1;
            before = end;
        }
    }
    uint first = lo * 64, chosen = first;
    float local = target - before, sum = 0;
    uint base = TexelBase(l, first);
    for (uint j = 0; j < 64; ++j) {
        float w = asfloat(labWork[base + 3 * j + 2].w);
        if (w > 0) {
            chosen = first + j;
            sum += w;
            if (sum >= local) break;
        }
    }
    return chosen; // Last positive weight if the tree sum rounded upwards.
}

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint l = group.y, count = TexelCount(l) / 64;
    for (uint b = lane; b < count; b += 64) cdf[b] = asfloat(labWork[BlockBase(l) + b].z);
    GroupMemoryBarrierWithGroupSync();
    uint i = group.x * 64 + lane;
    if (i >= LAB_N) return;

    uint4 positionId = 0, normalArea = 0, bounceTexel = 0;
    uint4 meta = labWork[MetaBase(l)];
    if (meta.z != 0) {
        float total = asfloat(meta.y);
        float jitter = StratumJitter(labIn[LightBase(l)].w, i);
        uint selected = SelectTexel(l, count, min(total, (float(i) + jitter) * (total / LAB_N)));
        uint src = TexelBase(l, selected);
        positionId = labWork[src];
        normalArea = labWork[src + 1];
        float4 flux = asfloat(labWork[src + 2]);
        float invNP = total / (LAB_N * flux.w);
        normalArea.w = asuint(clamp(asfloat(normalArea.w) * invNP, 1e-3, 1.5));
        bounceTexel = uint4(asuint(flux.xyz * invNP), selected);
    }
    uint dst = VplBase(l, i);
    labWork[dst] = positionId;
    labWork[dst + 1] = normalArea;
    labWork[dst + 2] = bounceTexel;
    labWork[dst + 3] = 0;
}
