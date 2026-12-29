#include "common/rhi_compat.hlsli"

// Minimal 25-line starter compute shader for TemplateExperimentModule.
// Reads SceneColor (binding 0), writes Sobel luminance edge magnitude to custom output texture (binding 1).
MNR_BIND(0, 0) Texture2D<float4> uSceneColor;
MNR_BIND(1, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uEdgeOut;

MNR_PUSH_CONST struct EdgeProbePush {
    float4 params; // x = gain, y = width, z = height, w = unused
} uPC;

float Luma(float3 rgb) {
    float3 safeRgb = float3(
        (isnan(rgb.r) || isinf(rgb.r)) ? 0.0 : clamp(rgb.r, 0.0, 65504.0),
        (isnan(rgb.g) || isinf(rgb.g)) ? 0.0 : clamp(rgb.g, 0.0, 65504.0),
        (isnan(rgb.b) || isinf(rgb.b)) ? 0.0 : clamp(rgb.b, 0.0, 65504.0));
    return dot(safeRgb, float3(0.2126, 0.7152, 0.0722));
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    int w = int(uPC.params.y + 0.5);
    int h = int(uPC.params.z + 0.5);
    int2 p = int2(tid.xy);
    if (p.x >= w || p.y >= h) return;

    int2 maxP = int2(max(w - 1, 0), max(h - 1, 0));
    float lL = Luma(uSceneColor.Load(int3(clamp(p + int2(-1, 0), int2(0, 0), maxP), 0)).rgb);
    float lR = Luma(uSceneColor.Load(int3(clamp(p + int2( 1, 0), int2(0, 0), maxP), 0)).rgb);
    float lD = Luma(uSceneColor.Load(int3(clamp(p + int2( 0,-1), int2(0, 0), maxP), 0)).rgb);
    float lU = Luma(uSceneColor.Load(int3(clamp(p + int2( 0, 1), int2(0, 0), maxP), 0)).rgb);

    float dx = lR - lL;
    float dy = lU - lD;
    float gain = (isnan(uPC.params.x) || isinf(uPC.params.x)) ? 0.0 : clamp(uPC.params.x, 0.0, 65504.0);
    float mag = sqrt(max(dx * dx + dy * dy, 0.0)) * gain;
    if (isnan(mag) || isinf(mag)) mag = 0.0;
    mag = clamp(mag, 0.0, 65504.0);
    uEdgeOut[p] = float4(mag, mag, mag, 1.0);
}
