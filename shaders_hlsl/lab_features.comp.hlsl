#include "common/lab_visibility.hlsli"

groupshared uint sRepMask;
groupshared float4 sFeatures[6][64];
groupshared uint sFacing[64];

[numthreads(64,1,1)]
void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    uint row = gid.x;
    uint light = gid.y;
    if (row >= RowCount() || light >= LightCount()) return;
    uint4 receiver = labIn[RowBase(row)];
    float3 pos = asfloat(receiver.xyz);
    float3 normal = asfloat(labIn[RowBase(row) + 1].xyz);
    uint n = labWork[MetaBase(light)].z; // LAB_N or zero, uniform for the group

    if (lane == 0) sRepMask = 0u;
    GroupMemoryBarrierWithGroupSync();
    if (n != 0 && lane < LAB_K) {
        uint rep = labWork[RepBase(light) + lane].x;
        uint base = VplBase(light, rep);
        if (SegmentVisible(receiver, normal, labWork[base], asfloat(labWork[base + 1].xyz)))
            InterlockedOr(sRepMask, 1u << lane);
    }
    GroupMemoryBarrierWithGroupSync();

    float3 h0 = 0, h1 = 0, h2 = 0, h3 = 0;
    float3 h4 = 0, h5 = 0, h6 = 0, h7 = 0;
    uint facing = 0;
    for (uint i = lane; i < n; i += 64) {
        uint base = VplBase(light, i);
        float3 flux = asfloat(labWork[base + 2].xyz);
        h7 += flux; // H7 includes even the near/self patches rejected below.
        float3 delta = asfloat(labWork[base].xyz) - pos;
        float r2 = dot(delta, delta);
        float r = sqrt(max(r2, 1e-8));
        if (r <= 0.02) continue;

        float4 surface = asfloat(labWork[base + 1]);
        float3 dir = delta / r;
        float a = max(dot(normal, dir), 0.0);
        float b = max(dot(surface.xyz, -dir), 0.0);
        if (a > 1e-4 && b > 1e-4) ++facing; // descriptor only, not a flux cutoff

        uint cluster = labWork[base + 3].x;
        float vis = float((sRepMask >> cluster) & 1u);
        float3 bh = flux / (LAB_PI * (r2 + surface.w / LAB_PI));
        float3 pair = bh * (a * b);
        h0 += pair * vis;
        h1 += pair;
        h2 += bh * (a * vis);
        h3 += bh * (b * vis);
        h4 += bh * vis;
        h5 += bh;
        h6 += pair * vis * min(r * 0.25, 1.0);
    }

    // Eight RGB sums, tightly packed into six float4 words as in the dump ABI.
    sFeatures[0][lane] = float4(h0, h1.x);
    sFeatures[1][lane] = float4(h1.yz, h2.xy);
    sFeatures[2][lane] = float4(h2.z, h3);
    sFeatures[3][lane] = float4(h4, h5.x);
    sFeatures[4][lane] = float4(h5.yz, h6.xy);
    sFeatures[5][lane] = float4(h6.z, h7);
    sFacing[lane] = facing;
    [loop]
    for (uint stride = 32; stride > 0; stride >>= 1) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < stride) {
            [unroll]
            for (uint w = 0; w < 6; ++w)
                sFeatures[w][lane] += sFeatures[w][lane + stride];
            sFacing[lane] += sFacing[lane + stride];
        }
    }

    if (lane == 0) {
        uint dst = FeatureBase(light, row);
        [unroll]
        for (uint w = 0; w < 6; ++w)
            labWork[dst + w] = asuint(sFeatures[w][0]);
        // Empty lights retain only the normal and the two light-relative terms.
        float3 toLight = asfloat(labIn[LightBase(light)].xyz) - pos;
        float dist = max(length(toLight), 1e-6);
        labWork[dst + 6] = asuint(float4(normal, log(1.0 + dist)));
        labWork[dst + 7] = asuint(float4(dot(normal, toLight / dist),
            float(sFacing[0]) / float(LAB_N),
            n != 0 ? float(LAB_K) / float(LAB_N) : 0.0,
            float(countbits(sRepMask)) / float(LAB_K)));
        labWork[dst + 8] = uint4(sRepMask, 0, 0, 0);
    }
}
