#include "common/scene_common.hlsli"

MNR_BIND(0, 0) Texture2D<float4> uBaselineColor;
MNR_BIND(1, 0) Texture2D<float4> uResolvedColor;
MNR_BIND(2, 0) Texture2D<float4> uAlbedo;
MNR_BIND(3, 0) Texture2D<float4> uNormalRoughness;
MNR_BIND(4, 0) Texture2D<float4> uMotionVectors;
MNR_BIND(5, 0) Texture2D<float4> uDepth;
MNR_BIND(6, 0) Texture2D<float4> uBloom;
MNR_BIND(7, 0) Texture2D<float4> uIndirectGi;
MNR_BIND(8, 0) Texture2D<float4> uAoBuffer;
MNR_BIND(9, 0)  SamplerState uLinearSampler;
MNR_BIND(10, 0) SamplerState uNearestSampler;
MNR_BIND(11, 0) Texture2D<float4> uReferenceColor;
MNR_BIND(12, 0) Texture2D<float4> uCustomInspect;

// 64 bytes (half of 128B mobile Vulkan 1.1 push constant limit)
MNR_PUSH_CONST struct CompositePush {
    float4 params;          // x = debugViewMode, y = splitPos, z = exposure, w = resolvedActive
    float4 jitterAndScreen; // xy = jitterUv, z = displayWidth, w = displayHeight
    float4 loupeParams;     // xy = loupeCenterUv, z = loupeZoom (<= 1.0 disabled), w = splitGiMode (1=Direct vs NeuralGI)
    float4 postParams;      // x = bloomIntensity (0 if off), y = tonemapMode (0=ACES,1=Neutral,2=Reinhard,3=None), z = vignetteStrength, w = postEnabled
} uPC;

// Khronos PBR Neutral Tonemapper (Unity URP / glTF reference - minimal hue shift on mobile)
float3 NeutralTonemap(float3 color) {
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
    return clamp(lerp(color, float3(newPeak, newPeak, newPeak), g), 0.0, 1.0);
}

float3 ReinhardTonemap(float3 c) {
    return c / (float3(1.0, 1.0, 1.0) + c);
}

float3 ApplyPostAndSrgb(float3 hdr, float2 uv, bool applyBloomAndVignette) {
    float3 col = max(hdr, float3(0.0, 0.0, 0.0));
    if (uPC.postParams.w > 0.5) {
        if (applyBloomAndVignette && uPC.postParams.x > 0.001) {
            col += uBloom.SampleLevel(uLinearSampler, uv, 0.0).rgb * uPC.postParams.x;
        }
        col *= uPC.params.z; // exposure
        int tm = int(uPC.postParams.y + 0.5);
        if (tm == 0) col = AcesTonemap(col);
        else if (tm == 1) col = NeutralTonemap(col);
        else if (tm == 2) col = ReinhardTonemap(col);
        else col = clamp(col, 0.0, 1.0);

        if (applyBloomAndVignette && uPC.postParams.z > 0.001) {
            float2 d = (uv - 0.5) * 1.45;
            float vig = clamp(1.0 - dot(d, d) * uPC.postParams.z, 0.25, 1.0);
            col *= vig;
        }
    } else {
        col = clamp(col * uPC.params.z, 0.0, 1.0);
    }
    return LinearToSrgb(col);
}

float3 EvalView(float2 uv, int mode, float splitPos, bool resolvedActive) {
    float2 lowUv = clamp(uv - uPC.jitterAndScreen.xy, float2(0.0, 0.0), float2(1.0, 1.0));
    bool giSplit = (uPC.loupeParams.w > 0.5) && (uPC.loupeParams.w < 1.5);
    bool texCompare = (uPC.loupeParams.w > 1.5);
    float3 resolvedHdr = resolvedActive ? uResolvedColor.SampleLevel(uLinearSampler, uv, 0.0).rgb
                                        : uBaselineColor.SampleLevel(uLinearSampler, lowUv, 0.0).rgb;
    float3 baselineHdr = texCompare ? uReferenceColor.SampleLevel(uLinearSampler, lowUv, 0.0).rgb
                                    : uBaselineColor.SampleLevel(uLinearSampler, lowUv, 0.0).rgb;
    if (giSplit && (mode == 8 || uv.x < splitPos)) {
        // Exact per-texel albedo-invariant direct-light ratio (evaluated on co-located 0.5x G-Buffer texels
        // before bilinear blending): preserves full-res 1.0x NSS sharpness on brick/banner detail while
        // eliminating 100% of 1px silhouette & MultiBounceAO crevice white outlines!
        uint lowW, lowH;
        uBaselineColor.GetDimensions(lowW, lowH);
        float2 lowSize = float2(lowW, lowH);
        float2 fPos = lowUv * lowSize - 0.5;
        int2 i0 = int2(floor(fPos));
        float2 fFrac = clamp(fPos - float2(i0), float2(0.0, 0.0), float2(1.0, 1.0));
        int2 maxIdx = int2(lowW, lowH) - int2(1, 1);

        float3 ratioSum = float3(0.0, 0.0, 0.0);
        [unroll]
        for (int dy = 0; dy <= 1; ++dy) {
            float wy = (dy == 0) ? (1.0 - fFrac.y) : fFrac.y;
            [unroll]
            for (int dx = 0; dx <= 1; ++dx) {
                float wx = (dx == 0) ? (1.0 - fFrac.x) : fFrac.x;
                int2 t = clamp(i0 + int2(dx, dy), int2(0, 0), maxIdx);
                float3 sc = max(uBaselineColor.Load(int3(t, 0)).rgb, float3(0.0, 0.0, 0.0));
                float4 albMet = uAlbedo.Load(int3(t, 0));
                float ao = clamp(uAoBuffer.Load(int3(t, 0)).r, 0.04, 1.0);
                float3 giW = max(uIndirectGi.Load(int3(t, 0)).rgb, float3(0.0, 0.0, 0.0));
                float3 mbAo = MultiBounceAO(ao, albMet.rgb);
                float3 giAdd = (giW / ao) * mbAo * albMet.rgb * (1.0 - albMet.a);
                float3 dirT = max(sc - giAdd, float3(0.0, 0.0, 0.0));
                float3 fracT = clamp(dirT / max(sc, float3(1e-4, 1e-4, 1e-4)), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
                ratioSum += fracT * (wx * wy);
            }
        }
        baselineHdr = resolvedHdr * ratioSum;
    }

    if (mode == 0) {
        return ApplyPostAndSrgb(resolvedHdr, uv, true);
    } else if (mode == 1) {
        float3 chosen = (uv.x < splitPos) ? baselineHdr : resolvedHdr;
        float3 srgb = ApplyPostAndSrgb(chosen, uv, true);
        float distPx = abs(uv.x - splitPos) * max(uPC.jitterAndScreen.z, 1.0);
        if (distPx < 1.25) {
            srgb = lerp(srgb, float3(0.85, 0.96, 1.0), 0.85);
        }
        return srgb;
    } else if (mode == 2) {
        return ApplyPostAndSrgb(uBaselineColor.SampleLevel(uLinearSampler, lowUv, 0.0).rgb, uv, true);
    } else if (mode == 3) {
        return LinearToSrgb(uAlbedo.SampleLevel(uLinearSampler, lowUv, 0.0).rgb);
    } else if (mode == 4) {
        return uNormalRoughness.SampleLevel(uLinearSampler, lowUv, 0.0).xyz * 0.5 + 0.5;
    } else if (mode == 5) {
        float r = uNormalRoughness.SampleLevel(uLinearSampler, lowUv, 0.0).w;
        return float3(r, r, r);
    } else if (mode == 6) {
        float2 mv = uMotionVectors.SampleLevel(uNearestSampler, lowUv, 0.0).rg;
        return float3(abs(mv.x) * 35.0, abs(mv.y) * 35.0, clamp(length(mv) * 20.0, 0.0, 1.0));
    } else if (mode == 7) {
        float dv = pow(clamp(uDepth.SampleLevel(uNearestSampler, lowUv, 0.0).r, 0.0, 1.0), 0.35);
        return float3(dv, dv, dv);
    } else if (mode == 8) {
        float3 diff = abs(ApplyPostAndSrgb(resolvedHdr, uv, true) - ApplyPostAndSrgb(baselineHdr, uv, true));
        return HeatColor(length(diff) * 4.5);
    } else if (mode == 9) {
        // Pure Indirect GI irradiance buffer: NEVER add direct-lit scene Bloom or Vignette!
        return ApplyPostAndSrgb(uIndirectGi.SampleLevel(uLinearSampler, lowUv, 0.0).rgb, uv, false);
    } else if (mode == 10) {
        // Mobile Horizon-Based GTAO visibility buffer (grayscale linear -> sRGB)
        float ao = uAoBuffer.SampleLevel(uLinearSampler, lowUv, 0.0).r;
        return LinearToSrgb(float3(ao, ao, ao));
    } else if (mode == 11) {
        // Isolated Mobile Split-Sum Specular IBL + Specular Occlusion (written into uBaselineColor by IblPass)
        return ApplyPostAndSrgb(uBaselineColor.SampleLevel(uLinearSampler, lowUv, 0.0).rgb, uv, false);
    } else if (mode == 12) {
        // Amplified multi-channel compression error heatmap (already sRGB HeatColor from GBufferPbrPass)
        return clamp(uBaselineColor.SampleLevel(uLinearSampler, lowUv, 0.0).rgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    } else if (mode >= 100) {
        // Generic custom DebugViewRegistry texture inspection (uses nearest sampler for Vulkan 1.1 RGBA32F safety)
        float4 val = uCustomInspect.SampleLevel(uNearestSampler, lowUv, 0.0);
        int viz = mode - 100;
        float sc = max(splitPos, 1e-4);
        if (viz == 0) return ApplyPostAndSrgb(val.rgb * sc, uv, false);                           // HdrTonemap
        if (viz == 1) return LinearToSrgb(clamp(val.rgb * sc, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0))); // LinearToSrgb
        if (viz == 2) return clamp(val.rgb * sc, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));  // RawSrgb
        if (viz == 3) {                                                                          // GrayscaleLinear
            float g = clamp(val.r * sc, 0.0, 1.0);
            return LinearToSrgb(float3(g, g, g));
        }
        if (viz == 4) return clamp(val.xyz * 0.5 + 0.5, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)); // SignedNormal
        return HeatColor(length(max(val.rgb, float3(0.0, 0.0, 0.0))) * sc);                      // HeatmapScaled
    }
    return ApplyPostAndSrgb(resolvedHdr, uv, true);
}

[[vk::location(0)]] float4 main([[vk::location(0)]] float2 inUv : TEXCOORD0) : SV_Target0 {
    int mode = int(uPC.params.x + 0.5);
    float splitPos = uPC.params.y;
    bool resolvedActive = uPC.params.w > 0.5;

    float3 finalSrgb = EvalView(inUv, mode, splitPos, resolvedActive);

    float zoom = uPC.loupeParams.z;
    if (zoom > 1.01) {
        float2 screenSz = max(uPC.jitterAndScreen.zw, float2(1.0, 1.0));
        float2 centerUv = clamp(uPC.loupeParams.xy, float2(0.05, 0.05), float2(0.95, 0.95));
        bool texCompare = (uPC.loupeParams.w > 1.5);
        bool giSplit = (uPC.loupeParams.w > 0.5) && (uPC.loupeParams.w < 1.5);

        // Twin Same-Pixel Loupe: BOTH left pane (Reference) and right pane (Active) zoom the EXACT SAME patch!
        float2 boxMin = float2(0.64, 0.58);
        float2 boxMax = float2(0.985, 0.975);
        float2 boxSize = boxMax - boxMin;
        float2 paneBoxSize = float2(boxSize.x * 0.5, boxSize.y);
        float2 halfSourceUv = (paneBoxSize * 0.5) / zoom;

        float2 dTarget = abs(inUv - centerUv);
        float2 borderUv = 1.5 / screenSz;
        bool onReticle = (dTarget.x <= halfSourceUv.x + borderUv.x && dTarget.y <= halfSourceUv.y + borderUv.y) &&
                         (dTarget.x >= halfSourceUv.x - borderUv.x || dTarget.y >= halfSourceUv.y - borderUv.y);
        if (onReticle) {
            finalSrgb = lerp(finalSrgb, float3(0.2, 0.95, 1.0), 0.85);
        }

        if (inUv.x >= boxMin.x && inUv.x <= boxMax.x && inUv.y >= boxMin.y && inUv.y <= boxMax.y) {
            float2 local = (inUv - boxMin) / boxSize;
            bool isRightPane = (local.x >= 0.5);
            float2 paneLocal = float2(isRightPane ? (local.x - 0.5) * 2.0 : local.x * 2.0, local.y);
            float2 srcUv = clamp(centerUv + (paneLocal - 0.5) * (paneBoxSize / zoom), float2(0.0, 0.0), float2(1.0, 1.0));
            float2 srcLowUv = clamp(srcUv - uPC.jitterAndScreen.xy, float2(0.0, 0.0), float2(1.0, 1.0));

            // Snap to exact source texels inside the loupe so individual pixels & ASTC 6x6/8x8 blocks stay razor-sharp!
            uint lowW, lowH, resW, resH;
            uBaselineColor.GetDimensions(lowW, lowH);
            uResolvedColor.GetDimensions(resW, resH);
            float2 lowTexSz = float2(lowW, lowH);
            float2 snapLowUv = (floor(srcLowUv * lowTexSz) + 0.5) / lowTexSz;
            float2 resTexSz = float2(resW, resH);
            float2 snapResUv = (floor(srcUv * resTexSz) + 0.5) / resTexSz;

            float3 leftHdr;
            float3 rightHdr;
            if (texCompare) {
                leftHdr = uReferenceColor.SampleLevel(uLinearSampler, snapLowUv, 0.0).rgb;
                rightHdr = resolvedActive ? uResolvedColor.SampleLevel(uLinearSampler, snapResUv, 0.0).rgb
                                          : uBaselineColor.SampleLevel(uLinearSampler, snapLowUv, 0.0).rgb;
            } else if (giSplit) {
                int2 t = clamp(int2(floor(srcLowUv * lowTexSz)), int2(0, 0), int2(lowW, lowH) - int2(1, 1));
                float3 sc = max(uBaselineColor.Load(int3(t, 0)).rgb, float3(0.0, 0.0, 0.0));
                float4 albMet = uAlbedo.Load(int3(t, 0));
                float ao = clamp(uAoBuffer.Load(int3(t, 0)).r, 0.04, 1.0);
                float3 giW = max(uIndirectGi.Load(int3(t, 0)).rgb, float3(0.0, 0.0, 0.0));
                float3 mbAo = MultiBounceAO(ao, albMet.rgb);
                float3 giAdd = (giW / ao) * mbAo * albMet.rgb * (1.0 - albMet.a);
                float3 dirT = max(sc - giAdd, float3(0.0, 0.0, 0.0));
                float3 fracT = clamp(dirT / max(sc, float3(1e-4, 1e-4, 1e-4)), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
                rightHdr = resolvedActive ? uResolvedColor.SampleLevel(uLinearSampler, snapResUv, 0.0).rgb : sc;
                leftHdr = rightHdr * fracT;
            } else {
                leftHdr = uBaselineColor.SampleLevel(uLinearSampler, snapLowUv, 0.0).rgb;
                rightHdr = resolvedActive ? uResolvedColor.SampleLevel(uLinearSampler, snapResUv, 0.0).rgb : leftHdr;
            }

            float3 chosenHdr = isRightPane ? rightHdr : leftHdr;
            finalSrgb = (mode == 12) ? clamp(chosenHdr, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0))
                                     : ApplyPostAndSrgb(chosenHdr, srcUv, true);

            if (abs(local.x - 0.5) * boxSize.x * screenSz.x < 1.25) {
                finalSrgb = float3(0.2, 0.95, 1.0);
            }
            float2 edgePx = min(inUv - boxMin, boxMax - inUv) * screenSz;
            if (edgePx.x < 2.0 || edgePx.y < 2.0) {
                finalSrgb = float3(0.88, 0.95, 1.0);
            }
        }
    }

    return float4(finalSrgb, 1.0);
}
