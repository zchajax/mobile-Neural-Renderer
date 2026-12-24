#version 450

layout(location = 0) in vec3 inPos;

struct ShadowObjectData {
    mat4 model;
};

layout(set = 0, binding = 0) uniform ShadowUBO {
    mat4 lightViewProj;
} uShadow;

layout(std430, set = 0, binding = 1) readonly buffer ShadowObjects {
    ShadowObjectData uObjects[];
};

layout(push_constant) uniform DrawPush {
    uint objectIndex;
} uDraw;

void main() {
    gl_Position = uShadow.lightViewProj * uObjects[uDraw.objectIndex].model * vec4(inPos, 1.0);
}
