// =============================================================================
// Mobile Neural Renderer - Shared Vectorized FP16/FP32 MLP Primitives
// Single-source dual-precision building blocks (ready for CoopVec/CoopMat upgrade).
// =============================================================================
#ifndef MNR_NEURAL_MLP_FP16_HLSLI
#define MNR_NEURAL_MLP_FP16_HLSLI

#include "common/rhi_compat.hlsli"

inline mhalf MnrRelu(mhalf x) {
    return max(x, mhalf(0.0));
}

inline mhalf4 MnrRelu4(mhalf4 x) {
    return max(x, mhalf4(mhalf(0.0), mhalf(0.0), mhalf(0.0), mhalf(0.0)));
}

inline mhalf4 MnrResRelu4(mhalf4 x, mhalf4 residual) {
    return max(x + residual, mhalf4(mhalf(0.0), mhalf(0.0), mhalf(0.0), mhalf(0.0)));
}

inline mhalf4 MnrLeakyRelu4(mhalf4 x, mhalf alpha) {
    return max(x, x * alpha);
}

inline float4 MnrSigmoid4(float4 x) {
    float4 c = clamp(x, float4(-20.0, -20.0, -20.0, -20.0), float4(20.0, 20.0, 20.0, 20.0));
    return float4(1.0, 1.0, 1.0, 1.0) / (float4(1.0, 1.0, 1.0, 1.0) + exp(-c));
}

inline float4 MnrGeluApprox4(float4 x) {
    // Fast sigmoid approximation of GELU: x * sigmoid(1.702 * x)
    return x * MnrSigmoid4(x * 1.702);
}

// 4-wide fused dot accumulate helper (single point for future Cooperative Vector specialization)
inline mhalf MnrDotAccum4(mhalf acc, mhalf4 w, mhalf4 x) {
    return acc + dot(w, x);
}

#endif // MNR_NEURAL_MLP_FP16_HLSLI
