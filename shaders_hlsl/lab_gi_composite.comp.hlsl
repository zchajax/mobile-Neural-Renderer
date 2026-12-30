// Full-resolution joint-bilateral upsample of half-res Lab indirect GI + final composite:
//   uOutIndirect   = G (linear RGB irradiance / pi, strictly 0 in sealed rooms & black)
//   uOutLitLinear  = rho * (D + G)
//   uOutSceneColor = display visualization (LitFinal / DirectD / IndirectG / ... / SplitDirectGi)
#include "common/rhi_compat.hlsli"

MNR_BIND(0, 0) Texture2D<float4> uDepth;
MNR_BIND(1, 0) Texture2D<float4> uNormalRoughness;
MNR_BIND(2, 0) Texture2D<float4> uAlbedo;
MNR_BIND(3, 0) Texture2D<uint>   uObjectId;
MNR_BIND(4, 0) Texture2D<float4> uLabDirect;
MNR_BIND(5, 0) Texture2D<float4> uIndirectHalf;
MNR_BIND(6, 0) StructuredBuffer<uint4> labIn;

MNR_BIND(7, 0) cbuffer LabGiCompositeUbo {
    float4x4 invViewProj;
    float4   renderSizeInvSize; // xy = fullSize, zw = 1 / fullSize
    uint4    halfSizeAndMode;   // x = halfW, y = halfH, z = inspectMode, w = useExactAlbedoById
    float4   splitAndParams;    // x = splitPosition [0..1], yzw = unused
};

MNR_BIND(8, 0)  [[vk::image_format("rgba32f")]] RWTexture2D<float4> uOutIndirect;
MNR_BIND(9, 0)  [[vk::image_format("rgba32f")]] RWTexture2D<float4> uOutLitLinear;
MNR_BIND(10, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uOutSceneColor;

inline float SanitizeNonNeg(float v) {
    return (isnan(v) || isinf(v) || v < 0.0) ? 0.0 : v;
}

inline float3 SanitizeNonNeg3(float3 v) {
    return float3(SanitizeNonNeg(v.x), SanitizeNonNeg(v.y), SanitizeNonNeg(v.z));
}

inline float3 ReconstructWorldPos(int2 px, float depth) {
    float2 uv = (float2(px) + 0.5) * renderSizeInvSize.zw;
    float4 clip = float4(uv * 2.0 - 1.0, depth, 1.0);
    float4 worldH = mul(invViewProj, clip);
    float invW = (abs(worldH.w) > 1e-12) ? (1.0 / worldH.w) : 0.0;
    return worldH.xyz * invW;
}

inline float3 ObjectIdFalseColor(uint id) {
    if (id == 0u) return float3(0.0, 0.0, 0.0);
    float r = frac(sin(float(id) * 12.9898 + 1.0) * 43758.5453);
    float g = frac(sin(float(id) * 78.2330 + 2.0) * 43758.5453);
    float b = frac(sin(float(id) * 39.4250 + 3.0) * 43758.5453);
    return float3(0.18, 0.18, 0.18) + 0.78 * float3(r, g, b);
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID) {
    int2 px = int2(dispatchThreadId.xy);
    int2 fullSz = int2(renderSizeInvSize.xy + 0.5);
    if (px.x >= fullSz.x || px.y >= fullSz.y) return;

    float depth = uDepth.Load(int3(px, 0)).r;
    uint objId = uObjectId.Load(int3(px, 0));
    if (depth <= 0.0 || objId == 0u) {
        uOutIndirect[px]   = float4(0.0, 0.0, 0.0, 0.0);
        uOutLitLinear[px]  = float4(0.0, 0.0, 0.0, 0.0);
        uOutSceneColor[px] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float3 P = ReconstructWorldPos(px, depth);
    float3 rawN = uNormalRoughness.Load(int3(px, 0)).xyz;
    float n2 = dot(rawN, rawN);
    float3 N = (n2 > 1e-8) ? (rawN * rsqrt(n2)) : float3(0.0, 1.0, 0.0);

    // Exact linear albedo lookup by stableId (bit-matched to LabDirectPass & LabCapture)
    float3 rho = uAlbedo.Load(int3(px, 0)).rgb;
    if (halfSizeAndMode.w != 0u) {
        uint nBoxes = labIn[0].x;
        [loop]
        for (uint b = 0u; b < nBoxes; ++b) {
            uint base = 4u + b * 5u;
            if (labIn[base].w == objId) {
                rho = asfloat(labIn[base + 2].xyz);
                break;
            }
        }
    }

    float3 D = SanitizeNonNeg3(uLabDirect.Load(int3(px, 0)).rgb);

    // 3x3 half-res strict joint-bilateral upsample:
    //   Tier 1: Coplanar surface samples (seamless across abutting coplanar wall segments!)
    //   Tier 2: Ultra-local (< 30 cm, depth-consistent) fallback for 1-2 px narrow perpendicular jambs
    int2 halfSz = int2(halfSizeAndMode.xy);
    int2 hCenter = px >> 1;
    float3 sumG = float3(0.0, 0.0, 0.0);
    float sumW = 0.0;
    float3 fbG = float3(0.0, 0.0, 0.0);
    float fbW = 0.0;
    float depthTol = 0.05 * max(depth, 1e-4);

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int2 hpx = hCenter + int2(dx, dy);
            if (hpx.x < 0 || hpx.y < 0 || hpx.x >= halfSz.x || hpx.y >= halfSz.y) continue;

            float4 gSample = uIndirectHalf.Load(int3(hpx, 0));
            if (gSample.w < 0.5) continue;

            int2 repPx = min(hpx * 2, fullSz - 1);
            uint idH = uObjectId.Load(int3(repPx, 0));
            float depthH = uDepth.Load(int3(repPx, 0)).r;
            if (idH == 0u || depthH <= 0.0) continue;
            if (abs(depth - depthH) > depthTol) continue;

            float3 PH = ReconstructWorldPos(repPx, depthH);
            float3 dP = PH - P;
            float dist2 = dot(dP, dP);
            if (dist2 > 0.64) continue;

            float3 rawNH = uNormalRoughness.Load(int3(repPx, 0)).xyz;
            float n2H = dot(rawNH, rawNH);
            float3 NH = (n2H > 1e-8) ? (rawNH * rsqrt(n2H)) : float3(0.0, 1.0, 0.0);
            float cosN = dot(N, NH);
            float planeDist = abs(dot(dP, N));
            float3 cleanSample = SanitizeNonNeg3(gSample.rgb);

            bool coplanarMatch = (cosN >= 0.90) && (planeDist <= ((idH == objId) ? 0.06 : 0.015));
            if (coplanarMatch) {
                float2 dpx = float2(px - repPx);
                float wSpat = exp(-dot(dpx, dpx) * (1.0 / 4.5));
                float wPlane = exp(-planeDist * planeDist * (1.0 / (2.0 * 0.02 * 0.02)));
                float wNrm = pow(saturate(cosN), 8.0);
                float w = wSpat * wPlane * wNrm;
                sumG += w * cleanSample;
                sumW += w;
            } else if (dist2 < 0.09 && cosN >= 0.0) {
                float wFb = exp(-dist2 * 40.0);
                fbG += wFb * cleanSample;
                fbW += wFb;
            }
        }
    }

    float3 G = (sumW > 1e-6) ? SanitizeNonNeg3(sumG / sumW)
             : ((fbW > 1e-6) ? SanitizeNonNeg3(fbG / fbW) : float3(0.0, 0.0, 0.0));

    float3 Lo = rho * (D + G);

    uOutIndirect[px]  = float4(G, 1.0);
    uOutLitLinear[px] = float4(Lo, 1.0);

    uint inspectMode = halfSizeAndMode.z;
    float3 disp = Lo;
    if (inspectMode == 1u) {
        disp = D;
    } else if (inspectMode == 2u) {
        disp = G;
    } else if (inspectMode == 3u) {
        disp = ObjectIdFalseColor(objId);
    } else if (inspectMode == 4u) {
        disp = N * 0.5 + 0.5;
    } else if (inspectMode == 5u) {
        float dv = clamp(depth * 8.0, 0.0, 1.0);
        disp = float3(dv, dv, dv);
    } else if (inspectMode == 6u) {
        disp = rho;
    } else if (inspectMode == 7u) {
        // A/B Split: Left = Direct Only (rho * D), Right = Direct + Dynamic GI (rho * (D + G))
        float u = (float(px.x) + 0.5) * renderSizeInvSize.z;
        float splitX = clamp(splitAndParams.x, 0.0, 1.0);
        if (abs(u - splitX) < renderSizeInvSize.z * 1.5) {
            disp = float3(1.0, 0.85, 0.25);
        } else {
            disp = (u < splitX) ? (rho * D) : Lo;
        }
    }

    uOutSceneColor[px] = float4(disp, 1.0);
}
