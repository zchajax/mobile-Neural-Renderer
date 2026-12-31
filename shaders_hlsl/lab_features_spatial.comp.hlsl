// Exact per-VPL visibility E4 feature integration from flux-exact spatial VPLs.
// Produces the exact 32-D E4 physical irradiance feature layout at FeatureBase(light, row)
// for ZeroConservingAnchorGNN_2h & B3 without 1D CDF variance or 16-cluster snapping.
#include "common/lab_visibility.hlsli"

groupshared float4 sFeatures[6][64];
groupshared float4 sFluxStats[64]; // x = totalFlux, y = facingFlux, z = visFlux, w = 0
groupshared float4 sDirV1[64];     // xyz = 1st-bounce visible VPL L1 directional moment, w = 0

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    uint row = gid.x;
    uint light = gid.y;
    if (row >= RowCount() || light >= LightCount()) return;

    uint4 receiver = labIn[RowBase(row)];
    float3 pos = asfloat(receiver.xyz);
    float3 normal = asfloat(labIn[RowBase(row) + 1u].xyz);

    uint slotCount = labWork[MetaBase(light)].z;
    uint base0 = BlockBase(light);

    float3 h0 = float3(0.0, 0.0, 0.0);
    float3 h1 = float3(0.0, 0.0, 0.0);
    float3 h2 = float3(0.0, 0.0, 0.0);
    float3 h3 = float3(0.0, 0.0, 0.0);
    float3 h4 = float3(0.0, 0.0, 0.0);
    float3 h5 = float3(0.0, 0.0, 0.0);
    float3 h6 = float3(0.0, 0.0, 0.0);
    float3 h7 = float3(0.0, 0.0, 0.0);
    float totalFlux = 0.0;
    float facingFlux = 0.0;
    float visFlux = 0.0;
    float3 v1Dir = float3(0.0, 0.0, 0.0);

    [loop]
    for (uint i = lane; i < slotCount; i += 64u) {
        uint vbase = base0 + i * 3u;
        float4 fluxW = asfloat(labWork[vbase + 2u]);
        if (fluxW.w <= 0.0) continue;

        totalFlux += fluxW.w;
        h7 += fluxW.xyz;

        uint4 vPosId = labWork[vbase + 0u];
        float3 delta = asfloat(vPosId.xyz) - pos;
        float r2 = dot(delta, delta);
        float r = sqrt(max(r2, 1e-8));
        if (r <= 0.02) continue;

        float4 vNrmArea = asfloat(labWork[vbase + 1u]);
        float3 dir = delta / r;
        float a = max(dot(normal, dir), 0.0);
        float b = max(dot(vNrmArea.xyz, -dir), 0.0);
        if (a > 1e-4 && b > 1e-4) {
            facingFlux += fluxW.w;
        }

        float vis = 0.0;
        if (a > 0.0 || b > 0.0) {
            if (SegmentVisible(receiver, normal, vPosId, vNrmArea.xyz)) {
                vis = 1.0;
                visFlux += fluxW.w;
            }
        }

        float3 bh = fluxW.xyz / (LAB_PI * (r2 + vNrmArea.w / LAB_PI));
        float3 pair = bh * (a * b);
        float3 pairVis = pair * vis;
        h0 += pairVis;
        h1 += pair;
        h2 += bh * (a * vis);
        h3 += bh * (b * vis);
        h4 += bh * vis;
        h5 += bh;
        h6 += pairVis * min(r * 0.25, 1.0);
        v1Dir += dir * dot(pairVis, float3(0.2126, 0.7152, 0.0722));
    }

    sFeatures[0][lane] = float4(h0, h1.x);
    sFeatures[1][lane] = float4(h1.yz, h2.xy);
    sFeatures[2][lane] = float4(h2.z, h3);
    sFeatures[3][lane] = float4(h4, h5.x);
    sFeatures[4][lane] = float4(h5.yz, h6.xy);
    sFeatures[5][lane] = float4(h6.z, h7);
    sFluxStats[lane]   = float4(totalFlux, facingFlux, visFlux, 0.0);
    sDirV1[lane]       = float4(v1Dir, 0.0);

    [loop]
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < stride) {
            [unroll]
            for (uint w = 0u; w < 6u; ++w) {
                sFeatures[w][lane] += sFeatures[w][lane + stride];
            }
            sFluxStats[lane] += sFluxStats[lane + stride];
            sDirV1[lane]     += sDirV1[lane + stride];
        }
    }

    if (lane == 0u) {
        uint dst = FeatureBase(light, row);
        [unroll]
        for (uint w = 0u; w < 6u; ++w) {
            labWork[dst + w] = asuint(sFeatures[w][0]);
        }
        float3 toLight = asfloat(labIn[LightBase(light)].xyz) - pos;
        float dist = max(length(toLight), 1e-6);
        float totW = sFluxStats[0].x;
        float invTot = (totW > 1e-12) ? (1.0 / totW) : 0.0;
        labWork[dst + 6u] = asuint(float4(normal, log(1.0 + dist)));
        labWork[dst + 7u] = asuint(float4(
            dot(normal, toLight / dist),
            sFluxStats[0].y * invTot,
            (totW > 1e-12) ? (float(LAB_K) / float(LAB_N)) : 0.0,
            sFluxStats[0].z * invTot));
        labWork[dst + 8u] = asuint(float4(sDirV1[0].xyz, 0.0));
    }
}
