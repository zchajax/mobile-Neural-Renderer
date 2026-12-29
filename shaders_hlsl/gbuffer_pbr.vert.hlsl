#include "common/scene_common.hlsli"

MNR_BIND(0, 0) cbuffer FrameUBO {
    FrameUniforms uFrame;
};

MNR_BIND(1, 0) StructuredBuffer<ObjectData> uObjects;

// Strictly <= 128 bytes (8 bytes!) for universal Qualcomm/Mali/Metal compliance
MNR_PUSH_CONST struct DrawPush {
    uint objectIndex;
    uint forceRef;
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
    [[vk::location(0)]] float3 outWorldPos           : TEXCOORD0;
    [[vk::location(1)]] float3 outWorldNormal        : TEXCOORD1;
    [[vk::location(2)]] float2 outUv                 : TEXCOORD2;
    [[vk::location(3)]] float4 outVertColor          : COLOR0;
    [[vk::location(4)]] float4 outCurrClipUnjittered : TEXCOORD3;
    [[vk::location(5)]] float4 outPrevClipUnjittered : TEXCOORD4;
    [[vk::location(6)]] nointerpolation uint outObjectIndex : TEXCOORD5;
    [[vk::location(7)]] float2 outUv2                : TEXCOORD6;
    [[vk::location(8)]] float4 outWorldTangent       : TEXCOORD7;
};

VsOut main(VsIn v) {
    VsOut o;
    ObjectData obj = uObjects[uDraw.objectIndex];

    float4 worldPos = mul(obj.model, float4(v.inPos, 1.0));
    float4 prevWorldPos = mul(obj.prevModel, float4(v.inPos, 1.0));

    float3x3 model3 = (float3x3)obj.model;
    float3x3 normalMat = MnrNormalMatrix(model3);
    o.outWorldPos = worldPos.xyz;
    o.outWorldNormal = normalize(mul(normalMat, v.inNormal));
    float3 wTan = mul(model3, v.inTangent.xyz);
    o.outWorldTangent = float4((dot(wTan, wTan) > 1e-8) ? normalize(wTan) : float3(1.0, 0.0, 0.0), v.inTangent.w);
    o.outUv = v.inUv;
    o.outVertColor = v.inColor;
    o.outObjectIndex = uDraw.objectIndex;
    o.outUv2 = v.inUv2;

    o.outCurrClipUnjittered = mul(uFrame.viewProjUnjittered, worldPos);
    o.outPrevClipUnjittered = mul(uFrame.prevViewProjUnjittered, prevWorldPos);

    o.pos = mul(uFrame.viewProjJittered, worldPos);
    return o;
}
