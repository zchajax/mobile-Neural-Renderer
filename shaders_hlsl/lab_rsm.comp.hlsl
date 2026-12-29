#include "common/lab_transport.hlsli"

// Texel order is part of the sampler: row-major, then +X,-X,+Y,-Y,+Z,-Z.
float3 CubeRay(uint face, float2 uv) {
    if (face == 0) return float3( 1, -uv.y, -uv.x);
    if (face == 1) return float3(-1, -uv.y,  uv.x);
    if (face == 2) return float3( uv.x,  1,  uv.y);
    if (face == 3) return float3( uv.x, -1, -uv.y);
    if (face == 4) return float3( uv.x, -uv.y,  1);
    return float3(-uv.x, -uv.y, -1);
}

struct RsmTexel {
    uint4 positionId;
    uint4 normalArea;
    float4 fluxWeight;
};

RsmTexel TraceTexel(uint l, uint i) {
    RsmTexel texel = (RsmTexel)0;
    uint light = LightBase(l);
    float3 origin = asfloat(labIn[light].xyz);
    float4 axisSoft = asfloat(labIn[light + 1]);
    uint4 projection = labIn[light + 3];
    float2 uv = (float2(i & 31, (i >> 5) & 31) - 15.5) / 16.0;
    float3 ray;
    float spot = 1.0;
    if (projection.y == 0) {
        ray = normalize(CubeRay(i >> 10, uv));
    } else {
        float3 axis = axisSoft.xyz;
        float3 up = abs(axis.y) > 0.98 ? float3(1, 0, 0) : float3(0, 1, 0);
        float3 right = normalize(cross(axis, up));
        uv *= asfloat(projection.y);
        ray = normalize(axis + uv.x * right + uv.y * cross(right, axis));
        float outer = asfloat(projection.x), inner = asfloat(labIn[light + 2].w);
        float t = saturate((dot(ray, axis) - outer) / max(inner - outer, 1e-12));
        spot = t * t * (3.0 - 2.0 * t);
        if (spot <= 1e-4) return texel;
    }

    float best = 1e19;
    float3 normal = 0, albedo = 0;
    uint id = 0;
    for (uint b = 0; b < BoxCount(); ++b) {
        uint base = BoxBase(b);
        uint4 centerId = labIn[base];
        float4 h = asfloat(labIn[base + 1]), rho = asfloat(labIn[base + 2]);
        float c = h.w, s = rho.w;
        float3 p = ToLocal(origin - asfloat(centerId.xyz), c, s);
        // A light inside or flush with ANY solid cannot illuminate another box.
        if (all(abs(p) <= h.xyz + 1e-6)) return texel;
        float3 d = ToLocal(ray, c, s);
        bool3 parallel = abs(d) < 1e-14;
        if (any(and(parallel, abs(p) > h.xyz))) continue;
        float3 inv = 1.0 / select(parallel, (float3)1.0, d);
        float3 a = (-h.xyz - p) * inv, z = (h.xyz - p) * inv;
        float3 lo = select(parallel, (float3)-1e20, min(a, z));
        float3 hi = select(parallel, (float3) 1e20, max(a, z));
        float enter = max(lo.x, max(lo.y, lo.z)), leave = min(hi.x, min(hi.y, hi.z));
        if (enter > 0 && enter < leave - 1e-12 && enter < best) {
            best = enter;
            id = centerId.w;
            albedo = rho.xyz;
            // Strict closest box; first axis wins on a face tie.
            normal = enter == lo.x ? -sign(d.x) * float3(c, 0, -s) :
                     enter == lo.y ? float3(0, -sign(d.y), 0) :
                                     -sign(d.z) * float3(s, 0, c);
        }
    }

    float cosine = dot(normal, -ray);
    if (best <= 0.05 || cosine <= 1e-3) return texel;
    float omega = asfloat(labIn[projection.z + (i % 1024) / 4][i % 4]);
    float d2 = best * best;
    // Clamp grazing area for regularization only; cosine cancels in unit flux.
    float area = d2 * omega / max(cosine, 0.15);
    float3 flux = albedo * ((spot * d2 * omega) / (LAB_PI * (d2 + axisSoft.w)));
    texel.positionId = uint4(asuint(origin + best * ray), id);
    texel.normalArea = asuint(float4(normal, area));
    texel.fluxWeight = float4(flux, max((flux.x + flux.y + flux.z) / 3.0, 1e-12));
    return texel;
}

groupshared float2 totals[64];

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint l = group.y;
    if (group.x >= TexelCount(l) / 64) return;
    uint i = group.x * 64 + lane;
    RsmTexel texel = TraceTexel(l, i);
    uint dst = TexelBase(l, i);
    labWork[dst] = texel.positionId;
    labWork[dst + 1] = texel.normalArea;
    labWork[dst + 2] = asuint(texel.fluxWeight);

    float w = texel.fluxWeight.w;
    totals[lane] = float2(w, w > 0 ? 1 : 0);
    [unroll] for (uint stride = 32; stride > 0; stride >>= 1) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < stride) totals[lane] += totals[lane + stride];
    }
    if (lane == 0)
        labWork[BlockBase(l) + group.x] = uint4(asuint(totals[0].x), uint(totals[0].y), 0, 0);
}
