// =============================================================================
// Mobile Neural Renderer - Cross-Platform HLSL Compatibility Header
// Compiled via DXC -> SPIR-V 1.1 (Vulkan) -> SPIRV-Cross -> MSL 2.4 (Metal)
// =============================================================================
#ifndef MNR_RHI_COMPAT_HLSLI
#define MNR_RHI_COMPAT_HLSLI

// Explicit descriptor set/binding attributes matching Vulkan & Metal Tier-2 Argument Buffer [[id(b)]]
#define MNR_BIND(b, s) [[vk::binding(b, s)]]
#define MNR_PUSH_CONST [[vk::push_constant]]

// Unified FP16/FP32 permutation scalar/vector types (UE-style single-source dual precision)
#if defined(MNR_FP16) && (MNR_FP16 == 1)
typedef float16_t  mhalf;
typedef float16_t2 mhalf2;
typedef float16_t3 mhalf3;
typedef float16_t4 mhalf4;
// Precision-specific thresholds calibrated for IEEE-754 binary16 (exact representable constants prevent compiler drift)
static const mhalf MNR_HALF_AABB_EPS    = mhalf(1e-3);
static const mhalf MNR_HALF_WEIGHT_EPS  = mhalf(1e-3);
static const mhalf MNR_KARIS_MAX_ENCODE = mhalf(0.99169921875); // 2031/2048 exact FP16 -> inverse peak 119.47
static const mhalf MNR_KARIS_INV_CLAMP  = mhalf(0.9951171875);  // 2038/2048 exact FP16
#else
typedef float  mhalf;
typedef float2 mhalf2;
typedef float3 mhalf3;
typedef float4 mhalf4;
// Precision-specific thresholds calibrated for IEEE-754 binary32
static const mhalf MNR_HALF_AABB_EPS    = mhalf(1e-4);
static const mhalf MNR_HALF_WEIGHT_EPS  = mhalf(1e-4);
static const mhalf MNR_KARIS_MAX_ENCODE = mhalf(0.992);
static const mhalf MNR_KARIS_INV_CLAMP  = mhalf(0.995);
#endif
static const float MNR_KARIS_INV_DENOM_MIN = 0.005;

// Convert uint -> mhalf via FP32 so DXC never emits SPIR-V OpCapability Int16 (OpUConvert %ushort -> OpConvertUToF %half)
inline mhalf MnrUIntToHalf(uint v) {
    return mhalf(float(v));
}

// Unpack two IEEE-754 half floats stored inside a uint32 (portable across Vulkan 1.1 & Metal 2.4)
inline float2 MnrUnpackHalf2x16(uint packed) {
    return float2(f16tof32(packed & 0xFFFFu), f16tof32(packed >> 16u));
}

inline uint MnrPackHalf2x16(float2 v) {
    return (f32tof16(v.x) & 0xFFFFu) | ((f32tof16(v.y) & 0xFFFFu) << 16u);
}

#endif // MNR_RHI_COMPAT_HLSLI
