#include "common/rhi_compat.hlsli"

// Mobile Horizon-Based Ground-Truth Ambient Occlusion (Jimenez SIGGRAPH 2016 / UE5 Mobile XeGTAO)
MNR_BIND(0, 0) cbuffer GtaoUBO {
    float4x4 view;
    float4   projUnproj;        // xy = 2/p00, 2/p11; zw = (-1+p20)/p00, (-1+p21)/p11
    float4   depthUnproj;       // x = p32, y = p22, zw = jitterDeltaUv
    float4   renderSizeInvSize; // xy = renderExtent, zw = 1 / renderExtent
    float4   params;            // x = worldRadius, y = intensityPower, z = projScaleY, w = reserved
    float4   flags;             // x = applyToSceneColorDirect, y = historyValid, z = halfResEnabled, w = unused
    float4   aoRawSizeInvSize;  // xy = aoRawActiveExtent, zw = 1 / aoRawActiveExtent
};

MNR_BIND(1, 0) Texture2D<float4> uDepth;
MNR_BIND(2, 0) Texture2D<float4> uNormalRoughness;
MNR_BIND(3, 0) [[vk::image_format("r8")]] RWTexture2D<float4> uRawAo;
MNR_BIND(4, 0) Texture2D<float4> uSceneColor; // .a = emissive mask (0..1)

static const float PI = 3.14159265359;
static const float HALF_PI = 1.57079632679;

static const float kBayer4x4[16] = {
     0.0 / 16.0,  8.0 / 16.0,  2.0 / 16.0, 10.0 / 16.0,
    12.0 / 16.0,  4.0 / 16.0, 14.0 / 16.0,  6.0 / 16.0,
     3.0 / 16.0, 11.0 / 16.0,  1.0 / 16.0,  9.0 / 16.0,
    15.0 / 16.0,  7.0 / 16.0, 13.0 / 16.0,  5.0 / 16.0
};

float FastAcos(float x) {
    float ax = abs(x);
    float res = ((-0.0187293 * ax + 0.0742610) * ax - 0.2121144) * ax + 1.5707288;
    res *= sqrt(max(1.0 - ax, 0.0));
    return (x >= 0.0) ? res : (PI - res);
}

float3 ReconstructViewPos(float2 uv, float depth) {
    float z = max(depthUnproj.x / max(depth + depthUnproj.y, 1e-6), 0.05);
    return float3((uv * projUnproj.xy + projUnproj.zw) * z, -z);
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID) {
    int2 outPx = int2(dispatchThreadId.xy);
    int rw = int(renderSizeInvSize.x + 0.5);
    int rh = int(renderSizeInvSize.y + 0.5);
    bool halfRes = flags.z > 0.5;
    int rawW = int(aoRawSizeInvSize.x + 0.5);
    int rawH = int(aoRawSizeInvSize.y + 0.5);
    if (outPx.x >= rawW || outPx.y >= rawH) return;

    int2 px = halfRes ? min(outPx * 2, int2(rw - 1, rh - 1)) : outPx;

    float depth = uDepth.Load(int3(px, 0)).r;
    if (depth <= 1e-5 || uSceneColor.Load(int3(px, 0)).a >= 0.5) {
        uRawAo[outPx] = float4(1.0, 1.0, 1.0, 1.0);
        return;
    }

    float2 uv = (float2(px) + 0.5) * renderSizeInvSize.zw;
    float3 viewPos = ReconstructViewPos(uv, depth);
    float linearZ = max(-viewPos.z, 0.05);
    float3 V = normalize(-viewPos);

    float3 worldN = uNormalRoughness.Load(int3(px, 0)).xyz;
    float nLen = length(worldN);
    if (nLen < 1e-4) {
        uRawAo[outPx] = float4(1.0, 1.0, 1.0, 1.0);
        return;
    }
    float3 N = normalize(mul((float3x3)view, worldN / nLen));

    float worldRadius = max(params.x, 0.05);
    float falloffStart = worldRadius * 0.45;
    float invFalloffRange = 1.0 / max(worldRadius - falloffStart, 1e-4);

    float radiusPx = clamp(worldRadius * params.z / linearZ, 3.0, 32.0);

    int bayerIdxPhi  = (outPx.x & 3) + ((outPx.y & 3) << 2);
    int bayerIdxStep = ((outPx.x + 2 * outPx.y) & 3) + (((outPx.y + 3 * outPx.x) & 3) << 2);
    float randPhi  = kBayer4x4[bayerIdxPhi];
    float randStep = kBayer4x4[bayerIdxStep];

    float visibility = 0.0;
    float weightSum  = 0.0;
    const int kSlices = 2;
    const int kSteps = 4;

    for (int s = 0; s < kSlices; ++s) {
        float phi = (float(s) + randPhi) * (PI / float(kSlices));
        float2 omega = float2(cos(phi), sin(phi));

        float3 dirVec = float3(omega.x, -omega.y, 0.0);
        float3 orthoDir = dirVec - dot(dirVec, V) * V;
        float3 axis = cross(dirVec, V);
        float axisLen = length(axis);
        if (axisLen < 1e-5) {
            visibility += 1.0;
            weightSum  += 1.0;
            continue;
        }
        axis /= axisLen;

        float3 projN = N - axis * dot(N, axis);
        float projNLen = length(projN);
        float cosN = clamp(dot(projN, V) / max(projNLen, 1e-5), 0.0, 1.0);
        float sgn = (dot(orthoDir, projN) >= 0.0) ? 1.0 : -1.0;
        float nAngle = sgn * FastAcos(cosN);
        float sinN = sin(nAngle);

        float maxCos1 =  sinN;
        float maxCos2 = -sinN;

        [unroll]
        for (int side = 0; side < 2; ++side) {
            float dirSign = (side == 0) ? -1.0 : 1.0;
            float maxCos = (side == 0) ? maxCos1 : maxCos2;
            for (int j = 0; j < kSteps; ++j) {
                float t = (float(j) + 0.25 + 0.75 * randStep) / float(kSteps);
                float offsetPx = max(1.0, t * t * radiusPx);
                int2 sPx = int2(round(float2(px) + dirSign * omega * offsetPx));
                if (sPx.x < 0 || sPx.x >= rw || sPx.y < 0 || sPx.y >= rh || (sPx.x == px.x && sPx.y == px.y)) {
                    continue;
                }

                float sDepth = uDepth.Load(int3(sPx, 0)).r;
                if (sDepth <= 1e-5) continue;

                float2 sUv = (float2(sPx) + 0.5) * renderSizeInvSize.zw;
                float3 sPos = ReconstructViewPos(sUv, sDepth);
                float3 diff = sPos - viewPos;
                float distSq = dot(diff, diff);
                if (distSq < 1e-6) continue;

                float dist = sqrt(distSq);
                float falloff = clamp((dist - falloffStart) * invFalloffRange, 0.0, 1.0);
                float hCos = dot(diff / dist, V);
                hCos = lerp(hCos - 0.008, -1.0, falloff * falloff);
                if (hCos > maxCos) {
                    if (uSceneColor.Load(int3(sPx, 0)).a < 0.5) {
                        maxCos = hCos;
                    }
                }
            }
            if (side == 0) maxCos1 = maxCos;
            else maxCos2 = maxCos;
        }

        float h1 = -FastAcos(clamp(maxCos1, -1.0, 1.0));
        float h2 =  FastAcos(clamp(maxCos2, -1.0, 1.0));
        h1 = nAngle + max(h1 - nAngle, -HALF_PI);
        h2 = nAngle + min(h2 - nAngle,  HALF_PI);

        float sliceAo = 0.25 * (
            (-cos(2.0 * h1 - nAngle) + cosN + 2.0 * h1 * sinN) +
            (-cos(2.0 * h2 - nAngle) + cosN + 2.0 * h2 * sinN)
        );
        float unoccludedSlice = max(cosN + nAngle * sinN, 1e-4);
        visibility += projNLen * max(sliceAo, 0.0);
        weightSum  += projNLen * unoccludedSlice;
    }

    visibility = clamp(visibility / max(weightSum, 1e-4), 0.0, 1.0);
    float ao = pow(visibility, max(params.y, 0.1));
    float cAo = clamp(ao, 0.04, 1.0);
    uRawAo[outPx] = float4(cAo, cAo, cAo, 1.0);
}
