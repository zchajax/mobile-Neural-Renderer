#version 450
#include "common/scene_common.glsl"

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) in vec4 inColor;

struct ObjectData {
    mat4 model;
    mat4 prevModel;
    vec4 baseColor;
    vec4 pbrParams; // x=roughness, y=metallic, z=emissive, w=textureIndex
};

layout(set = 0, binding = 0) uniform FrameUBO {
    FrameUniforms uFrame;
};

layout(std430, set = 0, binding = 1) readonly buffer ObjectSSBO {
    ObjectData uObjects[];
};

layout(push_constant) uniform DrawPush {
    uint objectIndex;
} uDraw;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec3 outWorldNormal;
layout(location = 2) out vec2 outUv;
layout(location = 3) flat out uint outObjectIndex;

void main() {
    ObjectData obj = uObjects[uDraw.objectIndex];
    vec4 worldPos = obj.model * vec4(inPos, 1.0);
    mat3 normalMat = transpose(inverse(mat3(obj.model)));

    outWorldPos = worldPos.xyz;
    outWorldNormal = normalize(normalMat * inNormal);
    outUv = inUv;
    outObjectIndex = uDraw.objectIndex;

    gl_Position = uFrame.viewProjJittered * worldPos;
}
