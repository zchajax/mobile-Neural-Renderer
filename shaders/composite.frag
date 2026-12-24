#version 450
#include "common/scene_common.glsl"

layout(location = 0) in vec2 inUv;

layout(set = 0, binding = 0) uniform sampler2D uBaselineColor;
layout(set = 0, binding = 1) uniform sampler2D uNeuralColor;
layout(set = 0, binding = 2) uniform sampler2D uAlbedo;
layout(set = 0, binding = 3) uniform sampler2D uNormalRoughness;
layout(set = 0, binding = 4) uniform sampler2D uMotionVectors;
layout(set = 0, binding = 5) uniform sampler2D uDepth;

// 48 bytes (well under 128B mobile Vulkan 1.1 limit)
layout(push_constant) uniform CompositePush {
    vec4 params;          // x = debugViewMode, y = splitPosition, z = exposure, w = neuralActive
    vec4 jitterAndScreen; // xy = jitterUv, z = displayWidth, w = displayHeight
    vec4 loupeParams;     // xy = loupeCenterUv, z = loupeZoom (<= 1.0 disabled), w = unused
} uPC;

layout(location = 0) out vec4 outColor;

vec3 ToneAndSrgb(vec3 hdr, float exposure) {
    return LinearToSrgb(AcesTonemap(max(hdr * exposure, vec3(0.0))));
}

vec3 EvalView(vec2 uv, int mode, float splitPos, float exposure, bool neuralActive) {
    vec2 lowUv = clamp(uv - uPC.jitterAndScreen.xy, vec2(0.0), vec2(1.0));
    vec3 baselineHdr = texture(uBaselineColor, lowUv).rgb;
    vec3 neuralHdr = neuralActive ? texture(uNeuralColor, uv).rgb : baselineHdr;

    if (mode == 0) {
        return ToneAndSrgb(neuralHdr, exposure);
    } else if (mode == 1) {
        vec3 chosen = (uv.x < splitPos) ? baselineHdr : neuralHdr;
        vec3 srgb = ToneAndSrgb(chosen, exposure);
        float distPx = abs(uv.x - splitPos) * max(uPC.jitterAndScreen.z, 1.0);
        if (distPx < 1.25) {
            srgb = mix(srgb, vec3(0.85, 0.96, 1.0), 0.85);
        }
        return srgb;
    } else if (mode == 2) {
        return ToneAndSrgb(baselineHdr, exposure);
    } else if (mode == 3) {
        return LinearToSrgb(texture(uAlbedo, lowUv).rgb);
    } else if (mode == 4) {
        return texture(uNormalRoughness, lowUv).xyz * 0.5 + 0.5;
    } else if (mode == 5) {
        return vec3(texture(uNormalRoughness, lowUv).w);
    } else if (mode == 6) {
        vec2 mv = texture(uMotionVectors, lowUv).rg;
        return vec3(abs(mv.x) * 35.0, abs(mv.y) * 35.0, clamp(length(mv) * 20.0, 0.0, 1.0));
    } else if (mode == 7) {
        return vec3(pow(clamp(texture(uDepth, lowUv).r, 0.0, 1.0), 0.35));
    } else if (mode == 8) {
        vec3 diff = abs(ToneAndSrgb(neuralHdr, exposure) - ToneAndSrgb(baselineHdr, exposure));
        return HeatColor(length(diff) * 4.5);
    }
    return ToneAndSrgb(neuralHdr, exposure);
}

void main() {
    int mode = int(uPC.params.x + 0.5);
    float splitPos = uPC.params.y;
    float exposure = uPC.params.z;
    bool neuralActive = uPC.params.w > 0.5;

    vec3 finalSrgb = EvalView(inUv, mode, splitPos, exposure, neuralActive);

    // 4K Research Magnifier Loupe (bottom-right picture-in-picture: Left = zoomed Baseline, Right = zoomed Neural)
    float zoom = uPC.loupeParams.z;
    if (zoom > 1.01) {
        vec2 screenSz = max(uPC.jitterAndScreen.zw, vec2(1.0));
        vec2 centerUv = clamp(uPC.loupeParams.xy, vec2(0.05), vec2(0.95));

        // Loupe panel box in bottom-right corner (30% width x 36% height)
        vec2 boxMin = vec2(0.68, 0.61);
        vec2 boxMax = vec2(0.985, 0.975);
        vec2 boxSize = boxMax - boxMin;
        vec2 halfSourceUv = (boxSize * 0.5) / zoom;

        // Draw subtle target reticle box around centerUv on the main viewport
        vec2 dTarget = abs(inUv - centerUv);
        vec2 borderUv = 1.5 / screenSz;
        bool onReticle = (dTarget.x <= halfSourceUv.x + borderUv.x && dTarget.y <= halfSourceUv.y + borderUv.y) &&
                         (dTarget.x >= halfSourceUv.x - borderUv.x || dTarget.y >= halfSourceUv.y - borderUv.y);
        if (onReticle) {
            finalSrgb = mix(finalSrgb, vec3(0.2, 0.95, 1.0), 0.85);
        }

        // Render zoomed side-by-side Baseline | Neural inside bottom-right Loupe box
        if (inUv.x >= boxMin.x && inUv.x <= boxMax.x && inUv.y >= boxMin.y && inUv.y <= boxMax.y) {
            vec2 local = (inUv - boxMin) / boxSize; // [0..1]
            // Snap zoomed sampling to display pixel grid so pixel sharpness differences are unmistakably clear
            vec2 srcUv = clamp(centerUv + (local - 0.5) * (boxSize / zoom), vec2(0.0), vec2(1.0));
            vec2 srcLowUv = clamp(srcUv - uPC.jitterAndScreen.xy, vec2(0.0), vec2(1.0));

            vec3 baseHdr = texture(uBaselineColor, srcLowUv).rgb;
            vec3 neuHdr = neuralActive ? texture(uNeuralColor, srcUv).rgb : baseHdr;
            finalSrgb = ToneAndSrgb((local.x < 0.5) ? baseHdr : neuHdr, exposure);

            // Crisp 2px center split divider inside the Loupe
            if (abs(local.x - 0.5) * boxSize.x * screenSz.x < 1.25) {
                finalSrgb = vec3(0.2, 0.95, 1.0);
            }
            // Crisp 2px outer frame border
            vec2 edgePx = min(inUv - boxMin, boxMax - inUv) * screenSz;
            if (edgePx.x < 2.0 || edgePx.y < 2.0) {
                finalSrgb = vec3(0.88, 0.95, 1.0);
            }
        }
    }

    outColor = vec4(finalSrgb, 1.0);
}
