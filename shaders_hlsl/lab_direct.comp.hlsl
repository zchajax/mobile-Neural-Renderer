#include "common/rhi_compat.hlsli"

struct LabObjectGpu {
    float4 centerYaw;       // xyz = center, w = yawRad
    float4 halfSizeId;      // xyz = halfSize, w = asfloat(stableId)
    float4 linearAlbedoPad; // rgb = linearAlbedo, w = 0
};

struct LabLightGpu {
    float4 posType;           // xyz = position, w = type (0=point, 1=spot)
    float4 axisSoftening;     // xyz = unit axis (spot), w = softeningSq
    float4 intensityInnerCos; // rgb = intensityRgb, w = innerCos
    float4 outerCosPad;       // x = outerCos, yzw = 0
};

MNR_BIND(0, 0) Texture2D<float4> uDepth;
MNR_BIND(1, 0) Texture2D<float4> uNormalRoughness;
MNR_BIND(2, 0) Texture2D<float4> uAlbedo;
MNR_BIND(3, 0) Texture2D<uint>   uObjectId;

MNR_BIND(4, 0) cbuffer LabDirectUbo {
    float4x4 invViewProj;
    float4   renderSizeInvSize; // xy = renderExtent, zw = 1 / renderExtent
    uint4    countsAndMode;     // x = objectCount, y = lightCount, z = inspectMode, w = useExactAlbedoById
    float4   params;            // x = originEps, y = segmentEndEps, z = splitPosition, w = farPlane
};

MNR_BIND(5, 0) StructuredBuffer<LabObjectGpu> uObjects;
MNR_BIND(6, 0) StructuredBuffer<LabLightGpu>  uLights;

MNR_BIND(7, 0)  [[vk::image_format("rgba32f")]] RWTexture2D<float4> uOutDirect;
MNR_BIND(8, 0)  [[vk::image_format("rgba32f")]] RWTexture2D<float4> uOutIndirect;
MNR_BIND(9, 0)  [[vk::image_format("rgba16f")]] RWTexture2D<float4> uOutSceneColor;
MNR_BIND(10, 0) [[vk::image_format("rgba32f")]] RWTexture2D<float4> uOutLitLinear;

static const float kPi = 3.14159265359;

inline bool UpdateSlabAxis(float oa, float da, float ha, inout float tEnter, inout float tExit) {
    float lo = -ha;
    float hi =  ha;
    if (abs(da) < 1e-7) {
        if (oa < lo || oa > hi) return false;
    } else {
        float invD = 1.0 / da;
        float t0 = (lo - oa) * invD;
        float t1 = (hi - oa) * invD;
        float tMin = min(t0, t1);
        float tMax = max(t0, t1);
        tEnter = max(tEnter, tMin);
        tExit  = min(tExit,  tMax);
        if (tEnter > tExit) return false;
    }
    return true;
}

// Exact OBB finite-segment occlusion check (Manual Section 4.4):
// - Separates originating convex box (skip oid == selfObjId) from adjacent neighbor boxes!
// - NO tEnter > 1e-4 floor, so grazing corner hits against adjacent walls are NEVER skipped.
bool IntersectObbSegment(LabObjectGpu obj, float3 oWorld, float3 dWorldUnit, float dMax, float endEps) {
    float3 rel = oWorld - obj.centerYaw.xyz;
    float negYaw = -obj.centerYaw.w;
    float c = cos(negYaw);
    float s = sin(negYaw);

    float3 oLoc = float3(c * rel.x + s * rel.z, rel.y, -s * rel.x + c * rel.z);
    float3 dLoc = float3(c * dWorldUnit.x + s * dWorldUnit.z, dWorldUnit.y, -s * dWorldUnit.x + c * dWorldUnit.z);
    float3 h = obj.halfSizeId.xyz;

    float tEnter = -1e20;
    float tExit  =  1e20;

    if (!UpdateSlabAxis(oLoc.x, dLoc.x, h.x, tEnter, tExit)) return false;
    if (!UpdateSlabAxis(oLoc.y, dLoc.y, h.y, tEnter, tExit)) return false;
    if (!UpdateSlabAxis(oLoc.z, dLoc.z, h.z, tEnter, tExit)) return false;

    return (tExit > 0.0) && (tEnter < (dMax - endEps));
}

bool IsSegmentOccluded(float3 origin, float3 target, uint selfObjId, float endEps) {
    float3 seg = target - origin;
    float dSeg = length(seg);
    if (dSeg <= endEps) return false;
    float3 dUnit = seg / dSeg;
    uint nObj = countsAndMode.x;
    for (uint i = 0u; i < nObj; ++i) {
        uint oid = asuint(uObjects[i].halfSizeId.w);
        if (oid == selfObjId) continue;
        if (IntersectObbSegment(uObjects[i], origin, dUnit, dSeg, endEps)) {
            return true;
        }
    }
    return false;
}

float3 ObjectIdFalseColor(uint id) {
    if (id == 0u) return float3(0.0, 0.0, 0.0);
    float r = frac(sin(float(id) * 12.9898 + 1.0) * 43758.5453);
    float g = frac(sin(float(id) * 78.2330 + 2.0) * 43758.5453);
    float b = frac(sin(float(id) * 39.4250 + 3.0) * 43758.5453);
    return float3(0.18, 0.18, 0.18) + 0.78 * float3(r, g, b);
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID) {
    int2 px = int2(dispatchThreadId.xy);
    int2 sz = int2(renderSizeInvSize.xy + 0.5);
    if (px.x >= sz.x || px.y >= sz.y) return;

    float depth = uDepth.Load(int3(px, 0)).r;
    uint objId = uObjectId.Load(int3(px, 0));
    if (depth <= 0.0 || objId == 0u) {
        uOutDirect[px]     = float4(0.0, 0.0, 0.0, 0.0);
        uOutIndirect[px]   = float4(0.0, 0.0, 0.0, 0.0);
        uOutLitLinear[px]  = float4(0.0, 0.0, 0.0, 0.0);
        uOutSceneColor[px] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float2 uv = (float2(px) + 0.5) * renderSizeInvSize.zw;
    float4 clip = float4(uv * 2.0 - 1.0, depth, 1.0);
    float4 worldH = mul(invViewProj, clip);
    float3 P = worldH.xyz / worldH.w;

    float3 rawN = uNormalRoughness.Load(int3(px, 0)).xyz;
    float3 N = (dot(rawN, rawN) > 1e-8) ? normalize(rawN) : float3(0.0, 1.0, 0.0);

    float3 rho = uAlbedo.Load(int3(px, 0)).rgb;
    if (countsAndMode.w != 0u) {
        uint nObj = countsAndMode.x;
        for (uint i = 0u; i < nObj; ++i) {
            if (asuint(uObjects[i].halfSizeId.w) == objId) {
                rho = uObjects[i].linearAlbedoPad.rgb;
                break;
            }
        }
    }

    float originEps = params.x;
    float endEps    = params.y;
    float3 rayOrigin = P + N * originEps;

    float3 D = float3(0.0, 0.0, 0.0);
    uint nLights = countsAndMode.y;
    for (uint li = 0u; li < nLights; ++li) {
        LabLightGpu l = uLights[li];
        float3 v = l.posType.xyz - P;
        float d2 = dot(v, v);
        if (d2 <= 1e-10) continue;
        float d = sqrt(d2);
        float3 lDir = v / d;
        float cosTheta = max(dot(N, lDir), 0.0);
        if (cosTheta <= 0.0) continue;

        float spotFactor = 1.0;
        if (l.posType.w > 0.5) {
            float cosSpot = dot(l.axisSoftening.xyz, -lDir);
            spotFactor = smoothstep(l.outerCosPad.x, l.intensityInnerCos.w, cosSpot);
            if (spotFactor <= 0.0) continue;
        }

        if (!IsSegmentOccluded(rayOrigin, l.posType.xyz, objId, endEps)) {
            float denom = kPi * (d2 + l.axisSoftening.w);
            D += l.intensityInnerCos.rgb * (cosTheta * spotFactor / denom);
        }
    }

    // Solver = none -> G = 0 cleanly
    float3 G = float3(0.0, 0.0, 0.0);
    float3 Lo = rho * (D + G);

    uOutDirect[px]    = float4(D, 1.0);
    uOutIndirect[px]  = float4(G, 1.0);
    uOutLitLinear[px] = float4(Lo, 1.0);

    uint inspectMode = countsAndMode.z;
    float3 disp = Lo;
    if (inspectMode == 1u)      disp = D;
    else if (inspectMode == 2u) disp = G;
    else if (inspectMode == 3u) disp = ObjectIdFalseColor(objId);
    else if (inspectMode == 4u) disp = N * 0.5 + 0.5;
    else if (inspectMode == 5u) disp = float3(clamp(depth * 8.0, 0.0, 1.0), clamp(depth * 8.0, 0.0, 1.0), clamp(depth * 8.0, 0.0, 1.0));
    else if (inspectMode == 6u) disp = rho;
    else if (inspectMode == 7u) {
        // A/B Split divider (G == 0 when solver == none, so both halves show rho * D with yellow divider)
        float u = (float(px.x) + 0.5) * renderSizeInvSize.z;
        float splitX = clamp(params.z, 0.0, 1.0);
        if (abs(u - splitX) < renderSizeInvSize.z * 1.5) {
            disp = float3(1.0, 0.85, 0.25);
        }
    } else if (inspectMode == 8u) {
        disp = float3(0.0, 0.0, 0.0);
    }

    uOutSceneColor[px] = float4(disp, 1.0);
}
