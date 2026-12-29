// =============================================================================
// Mobile Neural Renderer - Shared GPU Neural Quantization & Weight Loaders
// Portable across Vulkan 1.1 (SPIR-V) and Apple Metal 2.4 (MSL) without Int16.
// =============================================================================
#ifndef MNR_NEURAL_QUANT_LOAD_HLSLI
#define MNR_NEURAL_QUANT_LOAD_HLSLI

#include "common/rhi_compat.hlsli"

// Read a single unsigned byte from a uint32 StructuredBuffer at an arbitrary byte offset
inline uint MnrReadByteU32(StructuredBuffer<uint> buf, uint byteOff) {
    return (buf[byteOff >> 2u] >> ((byteOff & 3u) * 8u)) & 0xFFu;
}

// Unpack two 4-bit unsigned nibbles from one byte into symmetric [-1, +1] mhalf2 (no Int16 capability)
inline mhalf2 MnrUnpackInt4PairNorm(uint byteVal) {
    return mhalf2(MnrUIntToHalf(byteVal & 0xFu),
                  MnrUIntToHalf((byteVal >> 4u) & 0xFu)) * mhalf(2.0 / 15.0) - mhalf(1.0);
}

// Unpack two 8-bit unsigned bytes into symmetric [-1, +1] mhalf2 (no Int16 capability)
inline mhalf2 MnrUnpackInt8PairNorm(uint b0, uint b1) {
    return mhalf2(MnrUIntToHalf(b0 & 0xFFu),
                  MnrUIntToHalf(b1 & 0xFFu)) * mhalf(2.0 / 255.0) - mhalf(1.0);
}

// Unpack four packed 8-bit unsigned values from one uint32 into symmetric [-1, +1] mhalf4
inline mhalf4 MnrUnpackInt8x4Norm(uint packedU32) {
    return mhalf4(MnrUIntToHalf(packedU32 & 0xFFu),
                  MnrUIntToHalf((packedU32 >> 8u) & 0xFFu),
                  MnrUIntToHalf((packedU32 >> 16u) & 0xFFu),
                  MnrUIntToHalf((packedU32 >> 24u) & 0xFFu)) * mhalf(2.0 / 255.0) - mhalf(1.0);
}

// Unpack four IEEE-754 half floats from uint2 into mhalf4
inline mhalf4 MnrUnpackHalf4(uint2 packed) {
    return mhalf4(MnrUnpackHalf2x16(packed.x), MnrUnpackHalf2x16(packed.y));
}

// Guard FP32 values against NaN/Inf and clamp to safe FP16 range [0, maxVal]
inline float3 MnrSanitizeNonNegFp16(float3 v, float maxVal) {
    float3 safeV = float3(
        (isnan(v.r) || isinf(v.r)) ? 0.0 : v.r,
        (isnan(v.g) || isinf(v.g)) ? 0.0 : v.g,
        (isnan(v.b) || isinf(v.b)) ? 0.0 : v.b);
    return clamp(safeV, float3(0.0, 0.0, 0.0), float3(maxVal, maxVal, maxVal));
}

#endif // MNR_NEURAL_QUANT_LOAD_HLSLI
