#version 450
// Zero-Cache NTC-Inline Fragment Shader (Universal Vulkan 1.1 FP32 64-wide fallback)
// Active NTC VRAM = 7.17 MiB latents+weights (0 MiB decoded texture cache, no pre-decode pass).
// Uses vectorized vec4 SSBO weight loads (4x fewer load instructions).

#include "common/gbuffer_pbr_ntc_inline_body.glsl"

// Offsets in vec4 units (every tensor/row is an exact multiple of 4 floats!)
const uint kOffW1_4 = 0u;     // 2048 / 4
const uint kOffB1_4 = 512u;   // 64 / 4 = 16
const uint kOffW2_4 = 528u;   // 4096 / 4 = 1024
const uint kOffB2_4 = 1552u;  // 16
const uint kOffW3_4 = 1568u;  // 1024
const uint kOffB3_4 = 2592u;  // 16
const uint kOffW4_4 = 2608u;  // 512 / 4 = 128
const uint kOffB4_4 = 2736u;  // 8 / 4 = 2

vec2 UnpackNib32(uint byteOff) {
    uint b = ReadNtcByte(byteOff);
    return vec2(float(b & 0xFu), float((b >> 4u) & 0xFu)) * (2.0 / 15.0) - 1.0;
}

vec4 FetchG0(uint baseOff, uint x, uint y) {
    uint off = baseOff + ((y * 512u + x) * 2u);
    return vec4(UnpackNib32(off), UnpackNib32(off + 1u));
}

vec2 FetchG1(uint baseOff, uint x, uint y) {
    return UnpackNib32(baseOff + (y * 256u + x));
}

vec4 FetchG2(uint baseOff, uint x, uint y) {
    uint off = baseOff + ((y * 128u + x) * 2u);
    return vec4(UnpackNib32(off), UnpackNib32(off + 1u));
}

void EvalNtcInline(uint matIdx, vec2 uv, uint mipLevel, out vec3 outAlbSrgb, out vec2 outNorXy, out vec3 outOrm) {
    uint maxMat = uint(max(uNtcMats.length() - 1, 0));
    NtcMaterialMetaGpu meta = uNtcMats[min(matIdx, maxMat)];
    uint outRes = 1024u >> mipLevel;
    vec2 uvw = fract(uv);
    uvec2 px = min(uvec2(floor(uvw * float(outRes))), uvec2(outRes - 1u));
    uint vx = px.x << mipLevel;
    uint vy = px.y << mipLevel;

    uint x0 = (vx >> 1u) & 511u; uint y0 = (vy >> 1u) & 511u;
    uint x0p = (x0 + 1u) & 511u; uint y0p = (y0 + 1u) & 511u;
    uint x1 = (vx >> 2u) & 255u; uint y1 = (vy >> 2u) & 255u;
    uint x1p = (x1 + 1u) & 255u; uint y1p = (y1 + 1u) & 255u;

    float scale2 = 128.0 / float(outRes);
    float gx2 = (float(px.x) + 0.5) * scale2 - 0.5;
    float gy2 = (float(px.y) + 0.5) * scale2 - 0.5;
    int ix = int(floor(gx2)); int iy = int(floor(gy2));
    float fx = gx2 - float(ix);
    float fy = gy2 - float(iy);
    uint g2Off = meta.gridOffsets.z;
    vec4 g2 = mix(mix(FetchG2(g2Off, uint(ix & 127), uint(iy & 127)),
                      FetchG2(g2Off, uint((ix + 1) & 127), uint(iy & 127)), fx),
                  mix(FetchG2(g2Off, uint(ix & 127), uint((iy + 1) & 127)),
                      FetchG2(g2Off, uint((ix + 1) & 127), uint((iy + 1) & 127)), fx), fy);

    vec4 ph;
    if (mipLevel == 0u) {
        ph = vec4(float(px.x & 1u) * 2.0 - 1.0, float(px.y & 1u) * 2.0 - 1.0,
                  float(px.x & 3u) * (2.0 / 3.0) - 1.0, float(px.y & 3u) * (2.0 / 3.0) - 1.0);
    } else if (mipLevel == 1u) {
        ph = vec4(0.0, 0.0,
                  float(px.x & 1u) * (4.0 / 3.0) - (2.0 / 3.0),
                  float(px.y & 1u) * (4.0 / 3.0) - (2.0 / 3.0));
    } else {
        ph = vec4(0.0);
    }

    uint g0Off = meta.gridOffsets.x;
    uint g1Off = meta.gridOffsets.y;
    vec4 inp[8];
    inp[0] = FetchG0(g0Off, x0, y0);
    inp[1] = FetchG0(g0Off, x0p, y0);
    inp[2] = FetchG0(g0Off, x0, y0p);
    inp[3] = FetchG0(g0Off, x0p, y0p);
    inp[4] = vec4(FetchG1(g1Off, x1, y1), FetchG1(g1Off, x1p, y1));
    inp[5] = vec4(FetchG1(g1Off, x1, y1p), FetchG1(g1Off, x1p, y1p));
    inp[6] = g2;
    inp[7] = ph;

    vec4 hA[16];
    for (uint og = 0u; og < 16u; ++og) {
        vec4 acc = uW4[kOffB1_4 + og];
        for (uint lane = 0u; lane < 4u; ++lane) {
            uint row4 = kOffW1_4 + (og * 4u + lane) * 8u;
            float s = acc[lane];
            for (uint g = 0u; g < 8u; ++g) {
                s += dot(inp[g], uW4[row4 + g]);
            }
            acc[lane] = max(s, 0.0);
        }
        hA[og] = acc;
    }

    vec4 hB[16];
    for (uint og = 0u; og < 16u; ++og) {
        vec4 acc = uW4[kOffB2_4 + og] + hA[og];
        for (uint lane = 0u; lane < 4u; ++lane) {
            uint row4 = kOffW2_4 + (og * 4u + lane) * 16u;
            float s = acc[lane];
            for (uint g = 0u; g < 16u; ++g) {
                s += dot(hA[g], uW4[row4 + g]);
            }
            acc[lane] = max(s, 0.0);
        }
        hB[og] = acc;
    }

    for (uint og = 0u; og < 16u; ++og) {
        vec4 acc = uW4[kOffB3_4 + og] + hB[og];
        for (uint lane = 0u; lane < 4u; ++lane) {
            uint row4 = kOffW3_4 + (og * 4u + lane) * 16u;
            float s = acc[lane];
            for (uint g = 0u; g < 16u; ++g) {
                s += dot(hB[g], uW4[row4 + g]);
            }
            acc[lane] = max(s, 0.0);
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
            s0 += dot(hA[g], uW4[r0 + g]);
            s1 += dot(hA[g], uW4[r1 + g]);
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
