#version 450
#include "common/scene_common.glsl"

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inWorldNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) flat in uint inObjectIndex;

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

layout(location = 0) out vec4 outColor;

const float PI = 3.14159265359;

void main() {
    ObjectData obj = uObjects[inObjectIndex];
    vec3 N = normalize(inWorldNormal);
    if (!gl_FrontFacing) N = -N; // Double-sided glass panels

    vec3 V = normalize(uFrame.cameraPosTime.xyz - inWorldPos);
    vec3 L = normalize(uFrame.sunDirIntensity.xyz);
    vec3 H = normalize(V + L);

    float NdotV = max(dot(N, V), 1e-4);
    float NdotL = max(dot(N, L), 0.0);
    float NdotH = max(dot(N, H), 0.0);

    float roughness = clamp(obj.pbrParams.x, 0.04, 1.0);
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
    float D = a2 / max(PI * denom * denom, 1e-5);

    // Physical dielectric glass Fresnel (F0 = 0.04 -> bright reflection at grazing angles)
    float fresnel = 0.04 + 0.96 * pow(clamp(1.0 - NdotV, 0.0, 1.0), 5.0);

    vec3 R = reflect(-V, N);
    vec3 envRefl = mix(vec3(0.22, 0.25, 0.30), vec3(0.75, 0.90, 1.15), R.y * 0.5 + 0.5) * (1.0 - roughness * 0.6);
    vec3 specSun = vec3(2.8, 2.7, 2.5) * D * 0.25 * (0.25 + 0.75 * NdotL);

    vec3 tint = obj.baseColor.rgb;
    float baseAlpha = clamp(obj.baseColor.a, 0.05, 0.95);

    // Subtle procedural glass edge bevel highlight along UV borders
    vec2 border = min(inUv, 1.0 - inUv);
    float rimLine = 1.0 - smoothstep(0.0, 0.025, min(border.x, border.y));

    vec3 color = tint * (0.35 + 0.55 * NdotL) + envRefl * (0.55 + 1.4 * fresnel) + specSun +
                 tint * obj.pbrParams.z + vec3(0.5, 0.85, 1.0) * rimLine * 0.35;
    float alpha = clamp(baseAlpha + fresnel * 0.58 + rimLine * 0.25, 0.08, 0.96);

    outColor = vec4(color, alpha);
}
