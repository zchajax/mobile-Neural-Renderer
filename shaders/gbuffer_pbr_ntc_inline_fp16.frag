#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
// Zero-Cache NTC-Inline Fragment Shader (Quality 64-wide FP16 f16vec4, 10,952 MACs/px)
// Active NTC VRAM = 7.17 MiB latents+weights (0 MiB decoded texture cache, no pre-decode pass).
// Vectorized vec4 SSBO weight loads reduce SSBO load instructions by 4x on mobile GPUs!

#include "common/gbuffer_pbr_ntc_inline_body.glsl"

const uint kOffW1_4 = 0u;     // 2048 / 4
const uint kOffB1_4 = 512u;   // 64 / 4 = 16
const uint kOffW2_4 = 528u;   // 4096 / 4 = 1024
const uint kOffB2_4 = 1552u;  // 16
const uint kOffW3_4 = 1568u;  // 1024
const uint kOffB3_4 = 2592u;  // 16
const uint kOffW4_4 = 2608u;  // 512 / 4 = 128
const uint kOffB4_4 = 2736u;  // 8 / 4 = 2

f16vec2 UnpackNib16(uint byteOff) {
    uint b = ReadNtcByte(byteOff);
    return f16vec2(float16_t(b & 0xFu), float16_t((b >> 4u) & 0xFu)) * float16_t(2.0 / 15.0) - float16_t(1.0);
}

f16vec4 FetchGrid4(uint baseOff, uint x, uint y, uint shift, bool isInt8) {
    uint idx = (y << shift) + x;
    if (isInt8) {
        uint w = uLatents[(baseOff >> 2u) + idx];
        return f16vec4(float16_t(w & 0xFFu), float16_t((w >> 8u) & 0xFFu),
                       float16_t((w >> 16u) & 0xFFu), float16_t((w >> 24u) & 0xFFu)) * float16_t(2.0 / 255.0) - float16_t(1.0);
    }
    uint off = baseOff + (idx * 2u);
    return f16vec4(UnpackNib16(off), UnpackNib16(off + 1u));
}

f16vec2 FetchGrid2(uint baseOff, uint x, uint y, uint shift, bool isInt8) {
    uint idx = (y << shift) + x;
    if (isInt8) {
        uint off = baseOff + (idx * 2u);
        return f16vec2(float16_t(ReadNtcByte(off)), float16_t(ReadNtcByte(off + 1u))) * float16_t(2.0 / 255.0) - float16_t(1.0);
    }
    return UnpackNib16(baseOff + idx);
}

float CellPhase(uint v, uint stepShift, uint mipLevel) {
    uint span = 1u << mipLevel;
    uint step = 1u << stepShift;
    if (span >= step) return 0.0;
    float c = float(v & (step - 1u)) + 0.5 * float(span);
    return (c - 0.5 * float(step)) / (0.5 * float(step) - 0.5);
}

void EvalNtcInline(uint matIdx, vec2 uv, uint mipLevel, out vec3 outAlbSrgb, out vec2 outNorXy, out vec3 outOrm) {
    uint maxMat = uint(max(uNtcMats.length() - 1, 0));
    NtcMaterialMetaGpu meta = uNtcMats[min(matIdx, maxMat)];
    uint outRes = 1024u >> mipLevel;
    vec2 uvw = fract(uv);
    uvec2 px = min(uvec2(floor(uvw * float(outRes))), uvec2(outRes - 1u));
    uint vx = px.x << mipLevel;
    uint vy = px.y << mipLevel;

    uint gCfg = (meta.gridOffsets.w != 0u) ? meta.gridOffsets.w : ((7u << 8u) | (8u << 4u) | 9u);
    uint g0Shift = gCfg & 0xFu;
    uint g1Shift = (gCfg >> 4u) & 0xFu;
    uint g2Shift = (gCfg >> 8u) & 0xFu;
    bool isInt8  = ((gCfg >> 12u) & 1u) != 0u;
    uint g0Mask = (1u << g0Shift) - 1u;
    uint g1Mask = (1u << g1Shift) - 1u;
    uint g2Res  = 1u << g2Shift;
    int  g2MaskI = int(g2Res - 1u);
    uint g0StepShift = 10u - g0Shift;
    uint g1StepShift = 10u - g1Shift;

    uint x0 = (vx >> g0StepShift) & g0Mask; uint y0 = (vy >> g0StepShift) & g0Mask;
    uint x0p = (x0 + 1u) & g0Mask; uint y0p = (y0 + 1u) & g0Mask;
    uint x1 = (vx >> g1StepShift) & g1Mask; uint y1 = (vy >> g1StepShift) & g1Mask;
    uint x1p = (x1 + 1u) & g1Mask; uint y1p = (y1 + 1u) & g1Mask;

    float scale2 = float(g2Res) / float(outRes);
    float gx2 = (float(px.x) + 0.5) * scale2 - 0.5;
    float gy2 = (float(px.y) + 0.5) * scale2 - 0.5;
    int ix = int(floor(gx2)); int iy = int(floor(gy2));
    float16_t fx = float16_t(gx2 - float(ix));
    float16_t fy = float16_t(gy2 - float(iy));
    uint g2Off = meta.gridOffsets.z;
    f16vec4 g2 = mix(mix(FetchGrid4(g2Off, uint(ix & g2MaskI), uint(iy & g2MaskI), g2Shift, isInt8),
                         FetchGrid4(g2Off, uint((ix + 1) & g2MaskI), uint(iy & g2MaskI), g2Shift, isInt8), fx),
                     mix(FetchGrid4(g2Off, uint(ix & g2MaskI), uint((iy + 1) & g2MaskI), g2Shift, isInt8),
                         FetchGrid4(g2Off, uint((ix + 1) & g2MaskI), uint((iy + 1) & g2MaskI), g2Shift, isInt8), fx), fy);

    f16vec4 ph = f16vec4(CellPhase(vx, g0StepShift, mipLevel),
                         CellPhase(vy, g0StepShift, mipLevel),
                         CellPhase(vx, g1StepShift, mipLevel),
                         CellPhase(vy, g1StepShift, mipLevel));

    uint g0Off = meta.gridOffsets.x;
    uint g1Off = meta.gridOffsets.y;
    f16vec4 inp[8];
    inp[0] = FetchGrid4(g0Off, x0, y0, g0Shift, isInt8);
    inp[1] = FetchGrid4(g0Off, x0p, y0, g0Shift, isInt8);
    inp[2] = FetchGrid4(g0Off, x0, y0p, g0Shift, isInt8);
    inp[3] = FetchGrid4(g0Off, x0p, y0p, g0Shift, isInt8);
    inp[4] = f16vec4(FetchGrid2(g1Off, x1, y1, g1Shift, isInt8), FetchGrid2(g1Off, x1p, y1, g1Shift, isInt8));
    inp[5] = f16vec4(FetchGrid2(g1Off, x1, y1p, g1Shift, isInt8), FetchGrid2(g1Off, x1p, y1p, g1Shift, isInt8));
    inp[6] = g2;
    inp[7] = ph;

    f16vec4 hA[16];
    for (uint og = 0u; og < 16u; ++og) {
        f16vec4 acc = f16vec4(uW4[kOffB1_4 + og]);
        for (uint lane = 0u; lane < 4u; ++lane) {
            uint row4 = kOffW1_4 + (og * 4u + lane) * 8u;
            float16_t s = acc[lane];
            for (uint g = 0u; g < 8u; ++g) {
                s += dot(inp[g], f16vec4(uW4[row4 + g]));
            }
            acc[lane] = max(s, float16_t(0.0));
        }
        hA[og] = acc;
    }

    f16vec4 hB[16];
    for (uint og = 0u; og < 16u; ++og) {
        f16vec4 acc = f16vec4(uW4[kOffB2_4 + og]) + hA[og];
        for (uint lane = 0u; lane < 4u; ++lane) {
            uint row4 = kOffW2_4 + (og * 4u + lane) * 16u;
            float16_t s = acc[lane];
            for (uint g = 0u; g < 16u; ++g) {
                s += dot(hA[g], f16vec4(uW4[row4 + g]));
            }
            acc[lane] = max(s, float16_t(0.0));
        }
        hB[og] = acc;
    }

    for (uint og = 0u; og < 16u; ++og) {
        f16vec4 acc = f16vec4(uW4[kOffB3_4 + og]) + hB[og];
        for (uint lane = 0u; lane < 4u; ++lane) {
            uint row4 = kOffW3_4 + (og * 4u + lane) * 16u;
            float16_t s = acc[lane];
            for (uint g = 0u; g < 16u; ++g) {
                s += dot(hB[g], f16vec4(uW4[row4 + g]));
            }
            acc[lane] = max(s, float16_t(0.0));
        }
        hA[og] = acc;
    }

    vec4 y0v = uW4[kOffB4_4];
    vec4 y1v = uW4[kOffB4_4 + 1u];
    for (uint lane = 0u; lane < 4u; ++lane) {
        uint r0 = kOffW4_4 + lane * 16u;
        uint r1 = kOffW4_4 + (lane + 4u) * 16u;
        float s0 = y0v[lane];
        float s1 = y1v[lane];
        for (uint g = 0u; g < 16u; ++g) {
            s0 += float(dot(hA[g], f16vec4(uW4[r0 + g])));
            s1 += float(dot(hA[g], f16vec4(uW4[r1 + g])));
        }
        y0v[lane] = s0;
        y1v[lane] = s1;
    }

    y0v = y0v * meta.outScale0 + meta.outBias0;
    y1v = y1v * meta.outScale1 + meta.outBias1;
    outAlbSrgb = clamp(y0v.rgb, vec3(0.0), vec3(1.0));
    outNorXy = clamp(vec2(y0v.a, y1v.x), vec2(-1.0), vec2(1.0));
    outOrm = clamp(y1v.yzw, vec3(0.0), vec3(1.0));
}
