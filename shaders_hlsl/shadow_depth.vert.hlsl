#include "common/rhi_compat.hlsli"

struct ShadowObjectData {
    float4x4 model;
};

MNR_BIND(0, 0) cbuffer ShadowUBO {
    float4x4 lightViewProj;
};

MNR_BIND(1, 0) StructuredBuffer<ShadowObjectData> uObjects;

MNR_PUSH_CONST struct DrawPush {
    uint objectIndex;
} uDraw;

float4 main([[vk::location(0)]] float3 inPos : POSITION) : SV_Position {
    return mul(lightViewProj, mul(uObjects[uDraw.objectIndex].model, float4(inPos, 1.0)));
}
