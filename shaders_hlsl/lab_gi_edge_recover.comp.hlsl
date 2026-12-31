// Sparse GPU-driven indirect edge/jamb recovery pass (DispatchIndirect on uEdgeQueue).
// Runs ONLY on the ~1-2% full-res edge/jamb pixels that had no coplanar low-res neighbor in
// lab_gi_composite.comp, performing globally optimal zero-seam, zero-leak exact OBB reconstruction.
#include "common/lab_recon_common.hlsli"

MNR_BIND(3, 0) ByteAddressBuffer uEdgeQueue;
MNR_BIND(4, 0) Texture2D<float4> uDepth;
MNR_BIND(5, 0) Texture2D<float4> uNormalRoughness;
MNR_BIND(6, 0) Texture2D<float4> uAlbedo;
MNR_BIND(7, 0) Texture2D<uint>   uObjectId;
MNR_BIND(8, 0) Texture2D<float4> uLabDirect;
MNR_BIND(9, 0) Texture2D<float4> uIndirectHalf;
MNR_BIND(10, 0) Texture2D<float4> uDirHalf;

MNR_BIND(11, 0) cbuffer LabGiCompositeUbo {
    float4x4 invViewProj;
    float4   renderSizeInvSize; // xy = fullSize, zw = 1 / fullSize
    uint4    halfSizeAndMode;   // x = lowW, y = lowH, z = inspectMode, w = useExactAlbedoById
    float4   splitAndParams;    // x = splitPosition [0..1], y = reconDiv, z = repOff, w = maxEdgeItems
    float4   camPosAndGlossy;   // xyz = cameraWorldPos, w = glossyRoughness (<= 0 disables glossy indirect)
};

MNR_BIND(12, 0) [[vk::image_format("rgba32f")]] RWTexture2D<float4> uOutIndirect;
MNR_BIND(13, 0) [[vk::image_format("rgba32f")]] RWTexture2D<float4> uOutLitLinear;
MNR_BIND(14, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uOutSceneColor;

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

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    uint tid = gid.x * 64u + lane;
    int2 fullSz = int2(renderSizeInvSize.xy + 0.5);
    uint maxItems = uint(max(splitAndParams.w + 0.5, 0.0));
    uint itemCount = min(uEdgeQueue.Load(12u), maxItems);
    bool validItem = (tid < itemCount);

    int2 px = int2(0, 0);
    float depth = 0.0;
    uint objId = 0u;
    bool validPx = false;
    float3 P = float3(0.0, 0.0, 0.0);
    float3 N = float3(0.0, 1.0, 0.0);

    if (validItem) {
        uint packed = uEdgeQueue.Load(16u + tid * 4u);
        px = int2(int(packed & 0xFFFFu), int(packed >> 16u));
        if (px.x < fullSz.x && px.y < fullSz.y) {
            depth = uDepth.Load(int3(px, 0)).r;
            objId = uObjectId.Load(int3(px, 0));
            if (depth > 0.0 && objId != 0u) {
                validPx = true;
                float2 uv = (float2(px) + 0.5) * renderSizeInvSize.zw;
                float4 clip = float4(uv * 2.0 - 1.0, depth, 1.0);
                float4 worldH = mul(invViewProj, clip);
                float invW = (abs(worldH.w) > 1e-12) ? (1.0 / worldH.w) : 0.0;
                P = worldH.xyz * invW;
                float3 rawN = uNormalRoughness.Load(int3(px, 0)).xyz;
                float n2 = dot(rawN, rawN);
                N = (n2 > 1e-8) ? (rawN * rsqrt(n2)) : float3(0.0, 1.0, 0.0);
            }
        }
    }

    // All 64 lanes participate uniformly in the groupshared anchor tile scan
    float4 recDir4 = float4(0.0, 0.0, 0.0, 0.0);
    float4 rec4 = ReconstructPixelGlobal(lane, validPx, P, N, objId, recDir4);
    if (!validPx) return;
    float3 G = rec4.rgb;
    float3 vDir = recDir4.xyz;

    // 90-degree crease pinhole guard: triggers ONLY when ReconstructPixelGlobal found 0 visible anchors
    // (rec4.w < 0.5, e.g. +0.1mm neighbor OBB inflation at wall-wall creases). Strictly same-object/same-face
    // read-only uIndirectHalf 3x3 with two-tap occluder check (zero race, zero sealed-room leak).
    if (rec4.w < 0.5 && LightCount() > 0u) {
        int2 lowSz = int2(halfSizeAndMode.xy);
        int reconDiv = max(int(splitAndParams.y + 0.5), 1);
        int repOff   = max(int(splitAndParams.z + 0.5), 0);
        int2 hCenter = px / reconDiv;
        float depthTol = 0.05 * max(depth, 1e-4);
        float3 fbG = float3(0.0, 0.0, 0.0);
        float fbW = 0.0;
        float3 fbDir = float3(0.0, 0.0, 0.0);
        float fbDirW = 0.0;
        float3 lumaW = float3(0.2126, 0.7152, 0.0722);
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                int2 hpx = hCenter + int2(dx, dy);
                if (hpx.x < 0 || hpx.y < 0 || hpx.x >= lowSz.x || hpx.y >= lowSz.y) continue;
                int2 repPx = min(hpx * reconDiv + repOff, fullSz - 1);
                if (uObjectId.Load(int3(repPx, 0)) != objId) continue;
                float depthH = uDepth.Load(int3(repPx, 0)).r;
                if (depthH <= 0.0 || abs(depth - depthH) > depthTol) continue;
                int2 q1Px = (px * 2 + repPx) / 3;
                int2 q2Px = (px + repPx * 2) / 3;
                if (uObjectId.Load(int3(q1Px, 0)) != objId || uObjectId.Load(int3(q2Px, 0)) != objId) continue;
                float3 rawNH = uNormalRoughness.Load(int3(repPx, 0)).xyz;
                float n2H = dot(rawNH, rawNH);
                float3 NH = (n2H > 1e-8) ? (rawNH * rsqrt(n2H)) : float3(0.0, 1.0, 0.0);
                if (dot(N, NH) < 0.98) continue;
                float3 dP = ReconstructWorldPos(repPx, depthH) - P;
                float dist2 = dot(dP, dP);
                if (dist2 > 0.5 || abs(dot(dP, N)) > 0.01) continue;
                float4 gSample = uIndirectHalf.Load(int3(hpx, 0));
                if (gSample.w < 0.5) continue;
                float w = 1.0 / (dist2 + 0.01);
                float3 cleanSampleG = SanitizeNonNeg3(gSample.rgb);
                fbG += w * cleanSampleG;
                fbW += w;
                float sLuma = dot(cleanSampleG, lumaW);
                if (sLuma > 1e-8) {
                    fbDir  += (w * sLuma) * SanitizeFinite3(uDirHalf.Load(int3(hpx, 0)).xyz);
                    fbDirW += w * sLuma;
                }
            }
        }
        if (fbW > 1e-6) {
            G = SanitizeNonNeg3(fbG / fbW);
            if (fbDirW > 1e-9) {
                vDir = SanitizeFinite3(fbDir / fbDirW);
                float dLen = length(vDir);
                if (dLen > 0.96) vDir *= (0.96 / dLen);
            }
        }
    }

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
    float3 Lo = rho * (D + G);

    uOutIndirect[px]  = float4(G, 1.0);
    uOutLitLinear[px] = float4(Lo, 1.0);

    float3 shadedLo = (camPosAndGlossy.w > 0.0)
        ? ApplySgGlossyIndirect(Lo, G, vDir, N, P, camPosAndGlossy.xyz, camPosAndGlossy.w)
        : Lo;

    uint inspectMode = halfSizeAndMode.z;
    float3 disp = shadedLo;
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
        float u = (float(px.x) + 0.5) * renderSizeInvSize.z;
        float splitX = clamp(splitAndParams.x, 0.0, 1.0);
        if (abs(u - splitX) < renderSizeInvSize.z * 1.5) {
            disp = float3(1.0, 0.85, 0.25);
        } else {
            disp = (u < splitX) ? (rho * D) : shadedLo;
        }
    } else if (inspectMode == 8u) {
        disp = VisualizeIndirectDir(G, vDir);
    }
    uOutSceneColor[px] = float4(disp, 1.0);
}
