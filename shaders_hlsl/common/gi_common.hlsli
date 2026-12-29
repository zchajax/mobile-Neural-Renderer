// =============================================================================
// Shared Neural GI Uniform Buffer & ResMLP Weight Layout (Single Source of Truth)
// Used by all 6 GI compute shaders (gi_pack, gi_fallback_mlp, gi_grid_to_tex,
// gi_apply_bilateral, gi_infill_mlp, gi_upsample_apply).
// =============================================================================
#ifndef MNR_GI_COMMON_HLSLI
#define MNR_GI_COMMON_HLSLI

#include "common/rhi_compat.hlsli"

MNR_BIND(0, 0) cbuffer GiParamsUBO {
    float4x4 invViewProj;
    float4x4 reprojViewProj;
    float4   sceneCenter;         // xyz = AABB center, w = giIntensity
    float4   sceneInvHalfExtent;  // xyz = 1 / AABB halfExtent, w = isAsyncMode
    float4   gridAndRenderSize;   // xy = giGridSize, zw = renderExtent
    float4   todSunDirSkyR;       // xyz = sunDir, w = skyRadiance.r
    float4   todSunRadSkyB;       // xyz = sunRadiance / 3.5, w = skyRadiance.b
    float4   uv2Params;           // x = hasUv2Lightmap (1.0/0.0), y = lmRes, z = inTensorFmt, w = outTensorFmt
    float4   lmScale[3];          // Per-channel UV2 lightmap dequantization scale
    float4   lmBias[3];           // Per-channel UV2 lightmap dequantization bias
    float4   resolveSizeAndInv;   // xy = resolveExtent (capped <= 960x540), zw = 1 / resolveExtent
};

// Shared 32 -> 64 -> 64 -> 64 -> 3 ResMLP weight buffer offsets (in float4 / packed-half4 units)
static const uint GI_OFF4_W1 = 0u;    // 512 vec4 (64 x 8)
static const uint GI_OFF4_B1 = 512u;  // 16  vec4
static const uint GI_OFF4_W2 = 528u;  // 1024 vec4 (64 x 16)
static const uint GI_OFF4_B2 = 1552u; // 16  vec4
static const uint GI_OFF4_W3 = 1568u; // 1024 vec4 (64 x 16)
static const uint GI_OFF4_B3 = 2592u; // 16  vec4
static const uint GI_OFF4_W4 = 2608u; // 48  vec4 (3 x 16)
static const uint GI_OFF4_B4 = 2656u; // 3 scalars (padded to 4 in W16)

#endif // MNR_GI_COMMON_HLSLI
