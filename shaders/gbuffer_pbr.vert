#version 450
#include "common/scene_common.glsl"

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) in vec4 inColor;
layout(location = 4) in vec2 inUv2;
layout(location = 5) in vec4 inTangent;

struct ObjectData {
    mat4 model;
    mat4 prevModel;
    vec4 baseColor;
    vec4 pbrParams;   // x=roughness, y=metallic, z=emissive, w=textureIndex
    vec4 extraParams; // x=pbrArrayIndex (-1 legacy), y=normalStrength, z=0, w=0
};

layout(set = 0, binding = 0) uniform FrameUBO {
    FrameUniforms uFrame;
};

layout(std430, set = 0, binding = 2) readonly buffer ObjectSSBO {
    ObjectData uObjects[];
};

// Strictly <= 128 bytes (8 bytes!) for universal Qualcomm/Mali/MoltenVK Vulkan 1.1 compliance
layout(push_constant) uniform DrawPush {
    uint objectIndex;
    uint forceRef;
} uDraw;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec3 outWorldNormal;
layout(location = 2) out vec2 outUv;
layout(location = 3) out vec4 outVertColor;
layout(location = 4) out vec4 outCurrClipUnjittered;
layout(location = 5) out vec4 outPrevClipUnjittered;
layout(location = 6) flat out uint outObjectIndex;
layout(location = 7) out vec2 outUv2;
layout(location = 8) out vec4 outWorldTangent;

void main() {
    ObjectData obj = uObjects[uDraw.objectIndex];

    vec4 worldPos = obj.model * vec4(inPos, 1.0);
    vec4 prevWorldPos = obj.prevModel * vec4(inPos, 1.0);

    mat3 model3 = mat3(obj.model);
    mat3 normalMat = transpose(inverse(model3));
    outWorldPos = worldPos.xyz;
    outWorldNormal = normalize(normalMat * inNormal);
    vec3 wTan = model3 * inTangent.xyz;
    outWorldTangent = vec4((dot(wTan, wTan) > 1e-8) ? normalize(wTan) : vec3(1.0, 0.0, 0.0), inTangent.w);
    outUv = inUv;
    outVertColor = inColor;
    outObjectIndex = uDraw.objectIndex;
    outUv2 = inUv2;

    outCurrClipUnjittered = uFrame.viewProjUnjittered * worldPos;
    outPrevClipUnjittered = uFrame.prevViewProjUnjittered * prevWorldPos;

    gl_Position = uFrame.viewProjJittered * worldPos;
}
