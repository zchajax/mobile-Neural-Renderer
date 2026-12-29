#include "common/scene_common.hlsli"

struct TranslucentObjectData {
    float4x4 model;
    float4x4 prevModel;
    float4   baseColor;
    float4   pbrParams; // x=roughness, y=metallic, z=emissive, w=textureIndex
};

MNR_BIND(0, 0) cbuffer FrameUBO {
    FrameUniforms uFrame;
};

MNR_BIND(1, 0) StructuredBuffer<TranslucentObjectData> uObjects;

MNR_PUSH_CONST struct DrawPush {
    uint objectIndex;
} uDraw;

struct VsIn {
    [[vk::location(0)]] float3 inPos    : POSITION;
    [[vk::location(1)]] float3 inNormal : NORMAL;
    [[vk::location(2)]] float2 inUv     : TEXCOORD0;
    [[vk::location(3)]] float4 inColor  : COLOR0;
};

struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float3 outWorldPos    : TEXCOORD0;
    [[vk::location(1)]] float3 outWorldNormal : TEXCOORD1;
    [[vk::location(2)]] float2 outUv          : TEXCOORD2;
    [[vk::location(3)]] nointerpolation uint outObjectIndex : TEXCOORD3;
};

VsOut main(VsIn v) {
    VsOut o;
    TranslucentObjectData obj = uObjects[uDraw.objectIndex];
    float4 worldPos = mul(obj.model, float4(v.inPos, 1.0));
    float3x3 normalMat = MnrNormalMatrix((float3x3)obj.model);

    o.outWorldPos = worldPos.xyz;
    o.outWorldNormal = normalize(mul(normalMat, v.inNormal));
    o.outUv = v.inUv;
    o.outObjectIndex = uDraw.objectIndex;
    o.pos = mul(uFrame.viewProjJittered, worldPos);
    return o;
}
