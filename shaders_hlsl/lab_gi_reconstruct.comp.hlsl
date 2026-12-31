// Adaptive quarter/half-resolution zero-seam, zero-leak anchor -> screen indirect GI reconstruction.
// Streams all world anchors through groupshared tiles (0 cell-boundary seams, globally optimal Top-8
// with C0-continuous wCut windowing) and verifies candidates with airtight exact OBB visibility (0.00% leak).
#include "common/lab_recon_common.hlsli"

MNR_BIND(3, 0) Texture2D<float4> uDepth;
MNR_BIND(4, 0) Texture2D<float4> uNormalRoughness;
MNR_BIND(5, 0) Texture2D<uint>   uObjectId;

MNR_BIND(6, 0) cbuffer LabGiReconstructUbo {
    float4x4 invViewProj;
    uint4    extents;     // x = fullW, y = fullH, z = lowW, w = lowH
    float4   invFullSize; // xy = 1 / fullSize, z = reconDiv (2 or 4), w = repOff (0 or 2)
};

MNR_BIND(7, 0) [[vk::image_format("rgba32f")]] RWTexture2D<float4> uOutIndirectHalf;
MNR_BIND(8, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uOutDirHalf;

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint lane : SV_GroupIndex) {
    uint2 lpx = gid.xy * 8u + gtid.xy;
    bool inBounds = (lpx.x < extents.z) && (lpx.y < extents.w);

    uint reconDiv = max(uint(invFullSize.z + 0.5), 1u);
    uint repOff   = uint(max(invFullSize.w + 0.5, 0.0));
    uint2 fullPx  = min(lpx * reconDiv + repOff, extents.xy - 1u);

    float depth = inBounds ? uDepth.Load(int3(fullPx, 0)).r : 0.0;
    uint objId  = inBounds ? uObjectId.Load(int3(fullPx, 0)) : 0u;
    bool validPx = inBounds && (depth > 0.0) && (objId != 0u);

    float3 P = float3(0.0, 0.0, 0.0);
    float3 N = float3(0.0, 1.0, 0.0);
    if (validPx) {
        float2 uv = (float2(fullPx) + 0.5) * invFullSize.xy;
        float4 clip = float4(uv * 2.0 - 1.0, depth, 1.0);
        float4 worldH = mul(invViewProj, clip);
        float invW = (abs(worldH.w) > 1e-12) ? (1.0 / worldH.w) : 0.0;
        P = worldH.xyz * invW;
        float3 rawN = uNormalRoughness.Load(int3(fullPx, 0)).xyz;
        float n2 = dot(rawN, rawN);
        N = (n2 > 1e-8) ? (rawN * rsqrt(n2)) : float3(0.0, 1.0, 0.0);
    }

    // Uniform workgroup call (GroupMemoryBarrierWithGroupSync safe for all 64 lanes).
    // Preserves validVis in .w so occluded 0-visible-anchor samples are NOT splatted by Composite.
    float4 outDir4 = float4(0.0, 0.0, 0.0, 0.0);
    float4 outG4 = ReconstructPixelGlobal(lane, validPx, P, N, objId, outDir4);

    if (!inBounds) return;
    uOutIndirectHalf[lpx] = outG4;
    uOutDirHalf[lpx]      = outDir4;
}
