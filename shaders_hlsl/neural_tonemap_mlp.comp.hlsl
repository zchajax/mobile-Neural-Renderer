#include "common/scene_common.hlsli"

// Per-pixel 3-layer inline Tiny MLP Compute Shader (12 -> 16 -> 16 -> 3)
MNR_BIND(0, 0) Texture2D<float4> uSceneColor;
MNR_BIND(1, 0) Texture2D<float4> uAlbedo;
MNR_BIND(2, 0) Texture2D<float4> uNormalRoughness;
MNR_BIND(3, 0) Texture2D<float4> uDepth;
MNR_BIND(4, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uOutputColor;

// Packed .mnrw weights: 531 floats (2.1 KB)
MNR_BIND(5, 0) StructuredBuffer<float> W;
MNR_BIND(6, 0) SamplerState uLinearSampler;
MNR_BIND(7, 0) SamplerState uNearestSampler;

MNR_PUSH_CONST struct MlpPush {
    float4 displaySizeInvSize;
    float4 params; // x = neuralStrength
} uPC;

[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID) {
    int2 px = int2(dispatchId.xy);
    int2 outSize = int2(uPC.displaySizeInvSize.xy + 0.5);
    if (px.x >= outSize.x || px.y >= outSize.y) return;

    float2 uv = (float2(px) + 0.5) * uPC.displaySizeInvSize.zw;

    float3 baseColor = max(uSceneColor.SampleLevel(uLinearSampler, uv, 0.0).rgb, float3(0.0, 0.0, 0.0));
    float4 albMet = uAlbedo.SampleLevel(uLinearSampler, uv, 0.0);
    float4 nrmRgh = uNormalRoughness.SampleLevel(uLinearSampler, uv, 0.0);
    float depth = uDepth.SampleLevel(uNearestSampler, uv, 0.0).r;

    if (depth <= 1e-5) {
        uOutputColor[px] = float4(baseColor, 1.0);
        return;
    }

    float3 logCol = log(float3(1.0, 1.0, 1.0) + baseColor);

    float x[12];
    x[0] = logCol.r;      x[1] = logCol.g;      x[2] = logCol.b;
    x[3] = albMet.r;      x[4] = albMet.g;      x[5] = albMet.b;
    x[6] = nrmRgh.x;      x[7] = nrmRgh.y;      x[8] = nrmRgh.z;
    x[9] = nrmRgh.w;      // roughness
    x[10] = albMet.a;     // metallic
    x[11] = depth;

    // Layer 1: 12 -> 16 (ReLU)
    float h1[16];
    for (int o = 0; o < 16; ++o) {
        float acc = W[192 + o];
        int row = o * 12;
        [unroll]
        for (int i = 0; i < 12; ++i) {
            acc += W[row + i] * x[i];
        }
        h1[o] = max(acc, 0.0);
    }

    // Layer 2: 16 -> 16 (ReLU)
    float h2[16];
    for (int o = 0; o < 16; ++o) {
        float acc = W[464 + o];
        int row = 208 + o * 16;
        [unroll]
        for (int i = 0; i < 16; ++i) {
            acc += W[row + i] * h1[i];
        }
        h2[o] = max(acc, 0.0);
    }

    // Layer 3: 16 -> 3 (Residual HDR output)
    float3 residual = float3(0.0, 0.0, 0.0);
    [unroll]
    for (int o = 0; o < 3; ++o) {
        float acc = W[528 + o];
        int row = 480 + o * 16;
        [unroll]
        for (int i = 0; i < 16; ++i) {
            acc += W[row + i] * h2[i];
        }
        residual[o] = acc;
    }

    float3 outCol = max(baseColor + uPC.params.x * residual, float3(0.0, 0.0, 0.0));
    uOutputColor[px] = float4(outCol, 1.0);
}
