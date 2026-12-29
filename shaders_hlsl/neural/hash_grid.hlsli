// =============================================================================
// Mobile Neural Renderer - Multi-Resolution Grid & Spatial Hash Encoding Helpers
// Shared across NTC, NRC, and Dynamic GI spatial feature tables.
// =============================================================================
#ifndef MNR_NEURAL_HASH_GRID_HLSLI
#define MNR_NEURAL_HASH_GRID_HLSLI

#include "common/rhi_compat.hlsli"

// Instant-NGP prime-XOR spatial hash (2D / 3D) -> table index in [0, tableMask] (power-of-two table)
inline uint MnrSpatialHash2D(uint2 p, uint tableMask) {
    return ((p.x * 1u) ^ (p.y * 2654435761u)) & tableMask;
}

inline uint MnrSpatialHash3D(uint3 p, uint tableMask) {
    return ((p.x * 1u) ^ (p.y * 2654435761u) ^ (p.z * 805459861u)) & tableMask;
}

// Normalized intra-cell phase in [-1, +1] for mip-filtered multi-resolution latent grids
inline float MnrGridCellPhase(uint v, uint stepShift, uint mipLevel) {
    uint span = 1u << mipLevel;
    uint st = 1u << stepShift;
    if (span >= st) return 0.0;
    float c = float(v & (st - 1u)) + 0.5 * float(span);
    return (c - 0.5 * float(st)) / (0.5 * float(st) - 0.5);
}

// Bilinear blend of 4 corner mhalf4 feature taps
inline mhalf4 MnrBilinear4(mhalf4 f00, mhalf4 f10, mhalf4 f01, mhalf4 f11, mhalf fx, mhalf fy) {
    return lerp(lerp(f00, f10, fx), lerp(f01, f11, fx), fy);
}

#endif // MNR_NEURAL_HASH_GRID_HLSLI
