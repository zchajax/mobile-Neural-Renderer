#version 450
#include "common/scene_common.glsl"

layout(location = 0) in vec2 inUv;

layout(set = 0, binding = 0) uniform sampler2D uBaselineColor;
layout(set = 0, binding = 1) uniform sampler2D uResolvedColor;
layout(set = 0, binding = 2) uniform sampler2D uAlbedo;
layout(set = 0, binding = 3) uniform sampler2D uNormalRoughness;
layout(set = 0, binding = 4) uniform sampler2D uMotionVectors;
layout(set = 0, binding = 5) uniform sampler2D uDepth;
layout(set = 0, binding = 6) uniform sampler2D uBloom;
layout(set = 0, binding = 7) uniform sampler2D uIndirectGi;
layout(set = 0, binding = 8) uniform sampler2D uAoBuffer;

// 64 bytes (half of 128B mobile Vulkan 1.1 push constant limit)
layout(push_constant) uniform CompositePush {
    vec4 params;          // x = debugViewMode, y = splitPos, z = exposure, w = resolvedActive
    vec4 jitterAndScreen; // xy = jitterUv, z = displayWidth, w = displayHeight
    vec4 loupeParams;     // xy = loupeCenterUv, z = loupeZoom (<= 1.0 disabled), w = splitGiMode (1=Direct vs NeuralGI)
    vec4 postParams;      // x = bloomIntensity (0 if off), y = tonemapMode (0=ACES,1=Neutral,2=Reinhard,3=None), z = vignetteStrength, w = postEnabled
} uPC;

layout(location = 0) out vec4 outColor;

// Khronos PBR Neutral Tonemapper (Unity URP / glTF reference - minimal hue shift on mobile)
vec3 NeutralTonemap(vec3 color) {
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;
    float x = min(color.r, min(color.g, color.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;
    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) return clamp(color, 0.0, 1.0);
    float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;
    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return clamp(mix(color, vec3(newPeak), g), 0.0, 1.0);
}

vec3 ReinhardTonemap(vec3 c) {
    return c / (vec3(1.0) + c);
}

vec3 ApplyPostAndSrgb(vec3 hdr, vec2 uv, bool applyBloomAndVignette) {
    vec3 col = max(hdr, vec3(0.0));
    if (uPC.postParams.w > 0.5) {
        if (applyBloomAndVignette && uPC.postParams.x > 0.001) {
            col += texture(uBloom, uv).rgb * uPC.postParams.x;
        }
        col *= uPC.params.z; // exposure
        int tm = int(uPC.postParams.y + 0.5);
        if (tm == 0) col = AcesTonemap(col);
        else if (tm == 1) col = NeutralTonemap(col);
        else if (tm == 2) col = ReinhardTonemap(col);
        else col = clamp(col, 0.0, 1.0);

        if (applyBloomAndVignette && uPC.postParams.z > 0.001) {
            vec2 d = (uv - 0.5) * 1.45;
            float vig = clamp(1.0 - dot(d, d) * uPC.postParams.z, 0.25, 1.0);
            col *= vig;
        }
    } else {
        col = clamp(col * uPC.params.z, 0.0, 1.0);
    }
    return LinearToSrgb(col);
}

vec3 EvalView(vec2 uv, int mode, float splitPos, bool resolvedActive) {
    vec2 lowUv = clamp(uv - uPC.jitterAndScreen.xy, vec2(0.0), vec2(1.0));
    bool giSplit = (uPC.loupeParams.w > 0.5) && (uPC.loupeParams.w < 1.5);
    bool texCompare = (uPC.loupeParams.w > 1.5);
    vec3 resolvedHdr = resolvedActive ? texture(uResolvedColor, uv).rgb : texture(uBaselineColor, lowUv).rgb;
    vec3 baselineHdr = texCompare ? texture(uIndirectGi, lowUv).rgb : texture(uBaselineColor, lowUv).rgb;
    if (giSplit && (mode == 8 || uv.x < splitPos)) {
        // Exact per-texel albedo-invariant direct-light ratio (evaluated on co-located 0.5x G-Buffer texels
        // before bilinear blending): preserves full-res 1.0x NSS sharpness on brick/banner detail while
        // eliminating 100% of 1px silhouette & MultiBounceAO crevice white outlines!
        vec2 lowSize = vec2(textureSize(uBaselineColor, 0));
        vec2 fPos = lowUv * lowSize - 0.5;
        ivec2 i0 = ivec2(floor(fPos));
        vec2 frac = clamp(fPos - vec2(i0), vec2(0.0), vec2(1.0));
        ivec2 maxIdx = ivec2(lowSize) - ivec2(1);

        vec3 ratioSum = vec3(0.0);
        for (int dy = 0; dy <= 1; ++dy) {
            float wy = (dy == 0) ? (1.0 - frac.y) : frac.y;
            for (int dx = 0; dx <= 1; ++dx) {
                float wx = (dx == 0) ? (1.0 - frac.x) : frac.x;
                ivec2 t = clamp(i0 + ivec2(dx, dy), ivec2(0), maxIdx);
                vec3 sc = max(texelFetch(uBaselineColor, t, 0).rgb, vec3(0.0));
                vec4 albMet = texelFetch(uAlbedo, t, 0);
                float ao = clamp(texelFetch(uAoBuffer, t, 0).r, 0.04, 1.0);
                vec3 giW = max(texelFetch(uIndirectGi, t, 0).rgb, vec3(0.0));
                vec3 mbAo = MultiBounceAO(ao, albMet.rgb);
                vec3 giAdd = (giW / ao) * mbAo * albMet.rgb * (1.0 - albMet.a);
                vec3 dirT = max(sc - giAdd, vec3(0.0));
                vec3 fracT = clamp(dirT / max(sc, vec3(1e-4)), vec3(0.0), vec3(1.0));
                ratioSum += fracT * (wx * wy);
            }
        }
        baselineHdr = resolvedHdr * ratioSum;
    }

    if (mode == 0) {
        return ApplyPostAndSrgb(resolvedHdr, uv, true);
    } else if (mode == 1) {
        vec3 chosen = (uv.x < splitPos) ? baselineHdr : resolvedHdr;
        vec3 srgb = ApplyPostAndSrgb(chosen, uv, true);
        float distPx = abs(uv.x - splitPos) * max(uPC.jitterAndScreen.z, 1.0);
        if (distPx < 1.25) {
            srgb = mix(srgb, vec3(0.85, 0.96, 1.0), 0.85);
        }
        return srgb;
    } else if (mode == 2) {
        return ApplyPostAndSrgb(texture(uBaselineColor, lowUv).rgb, uv, true);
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
        vec3 diff = abs(ApplyPostAndSrgb(resolvedHdr, uv, true) - ApplyPostAndSrgb(baselineHdr, uv, true));
        return HeatColor(length(diff) * 4.5);
    } else if (mode == 9) {
        // Pure Indirect GI irradiance buffer: NEVER add direct-lit scene Bloom or Vignette!
        return ApplyPostAndSrgb(texture(uIndirectGi, lowUv).rgb, uv, false);
    } else if (mode == 10) {
        // Mobile Horizon-Based GTAO visibility buffer (grayscale linear -> sRGB)
        return LinearToSrgb(vec3(texture(uAoBuffer, lowUv).r));
    } else if (mode == 11) {
        // Isolated Mobile Split-Sum Specular IBL + Specular Occlusion (written into uBaselineColor by IblPass)
        return ApplyPostAndSrgb(texture(uBaselineColor, lowUv).rgb, uv, false);
    } else if (mode == 12) {
        // Amplified multi-channel compression error heatmap (already sRGB HeatColor from GBufferPbrPass)
        return clamp(texture(uBaselineColor, lowUv).rgb, vec3(0.0), vec3(1.0));
    }
    return ApplyPostAndSrgb(resolvedHdr, uv, true);
}

void main() {
    int mode = int(uPC.params.x + 0.5);
    float splitPos = uPC.params.y;
    bool resolvedActive = uPC.params.w > 0.5;

    vec3 finalSrgb = EvalView(inUv, mode, splitPos, resolvedActive);

    float zoom = uPC.loupeParams.z;
    if (zoom > 1.01) {
        vec2 screenSz = max(uPC.jitterAndScreen.zw, vec2(1.0));
        vec2 centerUv = clamp(uPC.loupeParams.xy, vec2(0.05), vec2(0.95));
        bool texCompare = (uPC.loupeParams.w > 1.5);
        bool giSplit = (uPC.loupeParams.w > 0.5) && (uPC.loupeParams.w < 1.5);

        // Twin Same-Pixel Loupe: BOTH left pane (Reference) and right pane (Active) zoom the EXACT SAME patch!
        vec2 boxMin = vec2(0.64, 0.58);
        vec2 boxMax = vec2(0.985, 0.975);
        vec2 boxSize = boxMax - boxMin;
        vec2 paneBoxSize = vec2(boxSize.x * 0.5, boxSize.y);
        vec2 halfSourceUv = (paneBoxSize * 0.5) / zoom;

        vec2 dTarget = abs(inUv - centerUv);
        vec2 borderUv = 1.5 / screenSz;
        bool onReticle = (dTarget.x <= halfSourceUv.x + borderUv.x && dTarget.y <= halfSourceUv.y + borderUv.y) &&
                         (dTarget.x >= halfSourceUv.x - borderUv.x || dTarget.y >= halfSourceUv.y - borderUv.y);
        if (onReticle) {
            finalSrgb = mix(finalSrgb, vec3(0.2, 0.95, 1.0), 0.85);
        }

        if (inUv.x >= boxMin.x && inUv.x <= boxMax.x && inUv.y >= boxMin.y && inUv.y <= boxMax.y) {
            vec2 local = (inUv - boxMin) / boxSize;
            bool isRightPane = (local.x >= 0.5);
            vec2 paneLocal = vec2(isRightPane ? (local.x - 0.5) * 2.0 : local.x * 2.0, local.y);
            vec2 srcUv = clamp(centerUv + (paneLocal - 0.5) * (paneBoxSize / zoom), vec2(0.0), vec2(1.0));
            vec2 srcLowUv = clamp(srcUv - uPC.jitterAndScreen.xy, vec2(0.0), vec2(1.0));

            // Snap to exact source texels inside the loupe so individual pixels & ASTC 6x6/8x8 blocks stay razor-sharp!
            vec2 lowTexSz = vec2(textureSize(uBaselineColor, 0));
            vec2 snapLowUv = (floor(srcLowUv * lowTexSz) + 0.5) / lowTexSz;
            vec2 resTexSz = vec2(textureSize(uResolvedColor, 0));
            vec2 snapResUv = (floor(srcUv * resTexSz) + 0.5) / resTexSz;

            vec3 leftHdr;
            vec3 rightHdr;
            if (texCompare) {
                leftHdr = texture(uIndirectGi, snapLowUv).rgb;
                rightHdr = resolvedActive ? texture(uResolvedColor, snapResUv).rgb : texture(uBaselineColor, snapLowUv).rgb;
            } else if (giSplit) {
                ivec2 t = clamp(ivec2(floor(srcLowUv * lowTexSz)), ivec2(0), ivec2(lowTexSz) - ivec2(1));
                vec3 sc = max(texelFetch(uBaselineColor, t, 0).rgb, vec3(0.0));
                vec4 albMet = texelFetch(uAlbedo, t, 0);
                float ao = clamp(texelFetch(uAoBuffer, t, 0).r, 0.04, 1.0);
                vec3 giW = max(texelFetch(uIndirectGi, t, 0).rgb, vec3(0.0));
                vec3 mbAo = MultiBounceAO(ao, albMet.rgb);
                vec3 giAdd = (giW / ao) * mbAo * albMet.rgb * (1.0 - albMet.a);
                vec3 dirT = max(sc - giAdd, vec3(0.0));
                vec3 fracT = clamp(dirT / max(sc, vec3(1e-4)), vec3(0.0), vec3(1.0));
                rightHdr = resolvedActive ? texture(uResolvedColor, snapResUv).rgb : sc;
                leftHdr = rightHdr * fracT;
            } else {
                leftHdr = texture(uBaselineColor, snapLowUv).rgb;
                rightHdr = resolvedActive ? texture(uResolvedColor, snapResUv).rgb : leftHdr;
            }

            finalSrgb = ApplyPostAndSrgb(isRightPane ? rightHdr : leftHdr, srcUv, true);

            if (abs(local.x - 0.5) * boxSize.x * screenSz.x < 1.25) {
                finalSrgb = vec3(0.2, 0.95, 1.0);
            }
            vec2 edgePx = min(inUv - boxMin, boxMax - inUv) * screenSz;
            if (edgePx.x < 2.0 || edgePx.y < 2.0) {
                finalSrgb = vec3(0.88, 0.95, 1.0);
            }
        }
    }

    outColor = vec4(finalSrgb, 1.0);
}
