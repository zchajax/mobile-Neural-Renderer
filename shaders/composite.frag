#version 450
#include "common/scene_common.glsl"

layout(location = 0) in vec2 inUv;

layout(set = 0, binding = 0) uniform sampler2D uBaselineColor;
layout(set = 0, binding = 1) uniform sampler2D uNeuralColor;
layout(set = 0, binding = 2) uniform sampler2D uAlbedo;
layout(set = 0, binding = 3) uniform sampler2D uNormalRoughness;
layout(set = 0, binding = 4) uniform sampler2D uMotionVectors;
layout(set = 0, binding = 5) uniform sampler2D uDepth;

layout(push_constant) uniform CompositePush {
    vec4 params; // x = debugViewMode, y = splitPosition, z = exposure, w = neuralActive
} uPC;

layout(location = 0) out vec4 outColor;

vec3 ToneAndSrgb(vec3 hdr, float exposure) {
    return LinearToSrgb(AcesTonemap(max(hdr * exposure, vec3(0.0))));
}

void main() {
    int mode = int(uPC.params.x + 0.5);
    float splitPos = uPC.params.y;
    float exposure = uPC.params.z;
    bool neuralActive = uPC.params.w > 0.5;

    vec3 baselineHdr = texture(uBaselineColor, inUv).rgb;
    vec3 neuralHdr = neuralActive ? texture(uNeuralColor, inUv).rgb : baselineHdr;

    vec3 finalSrgb = vec3(0.0);

    if (mode == 0) {
        // FinalComposite
        finalSrgb = ToneAndSrgb(neuralHdr, exposure);
    } else if (mode == 1) {
        // SplitCompare: Left = Baseline low-res, Right = Neural Output
        vec3 chosen = (inUv.x < splitPos) ? baselineHdr : neuralHdr;
        finalSrgb = ToneAndSrgb(chosen, exposure);
        // Subtle crisp split divider line
        if (abs(inUv.x - splitPos) < 0.0018) {
            finalSrgb = vec3(0.15, 0.88, 0.98);
        }
    } else if (mode == 2) {
        // SceneColorLowRes
        finalSrgb = ToneAndSrgb(baselineHdr, exposure);
    } else if (mode == 3) {
        // Albedo
        finalSrgb = LinearToSrgb(texture(uAlbedo, inUv).rgb);
    } else if (mode == 4) {
        // WorldNormal
        vec3 n = texture(uNormalRoughness, inUv).xyz;
        finalSrgb = n * 0.5 + 0.5;
    } else if (mode == 5) {
        // Roughness
        float r = texture(uNormalRoughness, inUv).w;
        finalSrgb = vec3(r);
    } else if (mode == 6) {
        // MotionVectors (amplified for visual debugging)
        vec2 mv = texture(uMotionVectors, inUv).rg;
        finalSrgb = vec3(abs(mv.x) * 35.0, abs(mv.y) * 35.0, clamp(length(mv) * 20.0, 0.0, 1.0));
    } else if (mode == 7) {
        // Reversed-Z Depth (nonlinear enhanced)
        float d = texture(uDepth, inUv).r;
        finalSrgb = vec3(pow(clamp(d, 0.0, 1.0), 0.35));
    } else if (mode == 8) {
        // ErrorHeatmap: |Neural - Baseline| amplified
        vec3 diff = abs(ToneAndSrgb(neuralHdr, exposure) - ToneAndSrgb(baselineHdr, exposure));
        float err = length(diff) * 4.5;
        finalSrgb = HeatColor(err);
    }

    outColor = vec4(finalSrgb, 1.0);
}
