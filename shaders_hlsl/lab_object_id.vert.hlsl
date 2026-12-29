#include "common/rhi_compat.hlsli"

MNR_BIND(0, 0) cbuffer IdFrameUBO {
    float4x4 viewProjJittered;
};

MNR_BIND(1, 0) StructuredBuffer<float4x4> uModels;

MNR_PUSH_CONST struct IdDrawPush {
    uint objectIndex;
    uint stableId;
} uDraw;

struct VsIn {
    [[vk::location(0)]] float3 inPos     : POSITION;
    [[vk::location(1)]] float3 inNormal  : NORMAL;
    [[vk::location(2)]] float2 inUv      : TEXCOORD0;
    [[vk::location(3)]] float4 inColor   : COLOR0;
    [[vk::location(4)]] float2 inUv2     : TEXCOORD1;
    [[vk::location(5)]] float4 inTangent : TANGENT;
};

struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] nointerpolation uint outStableId : TEXCOORD0;
};

VsOut main(VsIn v) {
    VsOut o;
    float4 worldPos = mul(uModels[uDraw.objectIndex], float4(v.inPos, 1.0));
    o.outStableId = uDraw.stableId;
    o.pos = mul(viewProjJittered, worldPos);
    return o;
}
