// Shared UBO & helper definitions for Mobile Neural Renderer (Vulkan 1.1 / GLSL 450)
#ifndef MNR_SCENE_COMMON_GLSL
#define MNR_SCENE_COMMON_GLSL

struct FrameUniforms {
    mat4 viewProjJittered;
    mat4 viewProjUnjittered;
    mat4 prevViewProjUnjittered;
    mat4 lightViewProj;      // Directional shadow map matrix (standard [0..1] ortho depth)
    vec4 cameraPosTime;      // xyz = camera world pos, w = elapsed time
    vec4 renderSizeInvSize;  // xy = renderExtent, zw = 1 / renderExtent
    vec4 displaySizeInvSize; // xy = displayExtent, zw = 1 / displayExtent
    vec4 jitterParams;       // xy = jitterUv, zw = jitterPixels
    vec4 sunDirIntensity;    // xyz = light dir (toward light), w = intensity
    vec4 mipAndSceneParams;  // x = textureMipBias, y = lightingProfile, z = shadowEnabled, w = shadowBias
    vec4 shadowTexelSize;    // xy = 1 / shadowExtent, z = normalBias, w = ambientScale (0 when DirectOnly or NeuralGI active)
    vec4 sunColorAndHour;    // xyz = physical direct sun linear HDR radiance, w = effective TOD hour
    vec4 skyColorAndFactor;  // xyz = physical sky zenith linear HDR radiance, w = todEnabled (1/0)
    vec4 texCompareParams;   // x = texSplitActive (1/0), y = splitPos, z = texErrorHeatmap (1/0), w = normalMapStrength
};

// ACES Filmic Tonemapping (Narkowicz approximation, matches UE look)
vec3 AcesTonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 LinearToSrgb(vec3 c) {
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
}

vec3 SrgbToLinear(vec3 c) {
    vec3 s = clamp(c, vec3(0.0), vec3(1.0));
    vec3 lo = s * (1.0 / 12.92);
    vec3 hi = pow((s + 0.055) * (1.0 / 1.055), vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), s));
}

float Luminance(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

// Fast Turbo-like heatmap for Error / Motion / Neural residual inspection
vec3 HeatColor(float v) {
    v = clamp(v, 0.0, 1.0);
    vec3 c0 = vec3(0.08, 0.10, 0.35);
    vec3 c1 = vec3(0.05, 0.70, 0.85);
    vec3 c2 = vec3(0.95, 0.88, 0.15);
    vec3 c3 = vec3(0.95, 0.18, 0.12);
    if (v < 0.33) return mix(c0, c1, v / 0.33);
    if (v < 0.66) return mix(c1, c2, (v - 0.33) / 0.33);
    return mix(c2, c3, (v - 0.66) / 0.34);
}

// Jimenez SIGGRAPH 2016 physically-based Multi-Bounce AO (preserves colorful indirect bounce in corners)
vec3 MultiBounceAO(float visibility, vec3 albedo) {
    vec3 a =  2.0404 * albedo - 0.3324;
    vec3 b = -4.7951 * albedo + 0.6417;
    vec3 c =  2.7552 * albedo + 0.6903;
    return max(vec3(visibility), ((visibility * a + b) * visibility + c) * visibility);
}

#endif
