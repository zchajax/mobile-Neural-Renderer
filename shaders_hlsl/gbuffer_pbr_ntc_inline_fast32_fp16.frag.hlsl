// Zero-Cache NTC-Inline Fragment Shader (Lean Mobile 32-wide FP16, 2,304 MACs/px = 4.67x fewer MACs)
// Compiled with -enable-16bit-types -DMNR_FP16=1 by Shaders.cmake
#include "common/gbuffer_pbr_ntc_inline_body.hlsli"

static const uint kOffW1_4 = 0u;    // 1024 / 4 = 256
static const uint kOffB1_4 = 256u;  // 32 / 4 = 8
static const uint kOffW2_4 = 264u;  // 1024 / 4 = 256
static const uint kOffB2_4 = 520u;  // 8
static const uint kOffW3_4 = 528u;  // 256 / 4 = 64
static const uint kOffB3_4 = 592u;  // 8 / 4 = 2

mhalf2 UnpackNib16(uint byteOff) {
    uint b = ReadNtcByte(byteOff);
    return mhalf2(MnrUIntToHalf(b & 0xFu), MnrUIntToHalf((b >> 4u) & 0xFu)) * mhalf(2.0 / 15.0) - mhalf(1.0);
}

mhalf4 FetchGrid4(uint baseOff, uint x, uint y, uint shift, bool isInt8) {
    uint idx = (y << shift) + x;
    if (isInt8) {
        uint w = uLatents[(baseOff >> 2u) + idx];
        return mhalf4(MnrUIntToHalf(w & 0xFFu), MnrUIntToHalf((w >> 8u) & 0xFFu),
                      MnrUIntToHalf((w >> 16u) & 0xFFu), MnrUIntToHalf((w >> 24u) & 0xFFu)) * mhalf(2.0 / 255.0) - mhalf(1.0);
    }
    uint off = baseOff + (idx * 2u);
    return mhalf4(UnpackNib16(off), UnpackNib16(off + 1u));
}

mhalf2 FetchGrid2(uint baseOff, uint x, uint y, uint shift, bool isInt8) {
    uint idx = (y << shift) + x;
    if (isInt8) {
        uint off = baseOff + (idx * 2u);
        return mhalf2(MnrUIntToHalf(ReadNtcByte(off)), MnrUIntToHalf(ReadNtcByte(off + 1u))) * mhalf(2.0 / 255.0) - mhalf(1.0);
    }
    return UnpackNib16(baseOff + idx);
}

float CellPhase(uint v, uint stepShift, uint mipLevel) {
    uint span = 1u << mipLevel;
    uint st = 1u << stepShift;
    if (span >= st) return 0.0;
    float c = float(v & (st - 1u)) + 0.5 * float(span);
    return (c - 0.5 * float(st)) / (0.5 * float(st) - 0.5);
}

void EvalNtcInline(uint matIdx, uint matCount, float2 uv, uint mipLevel, out float3 outAlbSrgb, out float2 outNorXy, out float3 outOrm) {
    uint maxMat = (matCount > 0u) ? (matCount - 1u) : 0u;
    NtcMaterialMetaGpu meta = uNtcMats[min(matIdx, maxMat)];
    uint outRes = 1024u >> mipLevel;
    float2 uvw = frac(uv);
    uint2 px = min(uint2(floor(uvw * float(outRes))), uint2(outRes - 1u, outRes - 1u));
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
    mhalf fx = mhalf(gx2 - float(ix));
    mhalf fy = mhalf(gy2 - float(iy));
    uint g2Off = meta.gridOffsets.z;
    mhalf4 g2 = lerp(lerp(FetchGrid4(g2Off, uint(ix & g2MaskI), uint(iy & g2MaskI), g2Shift, isInt8),
                          FetchGrid4(g2Off, uint((ix + 1) & g2MaskI), uint(iy & g2MaskI), g2Shift, isInt8), fx),
                     lerp(FetchGrid4(g2Off, uint(ix & g2MaskI), uint((iy + 1) & g2MaskI), g2Shift, isInt8),
                          FetchGrid4(g2Off, uint((ix + 1) & g2MaskI), uint((iy + 1) & g2MaskI), g2Shift, isInt8), fx), fy);

    mhalf4 ph = mhalf4(mhalf(CellPhase(vx, g0StepShift, mipLevel)),
                       mhalf(CellPhase(vy, g0StepShift, mipLevel)),
                       mhalf(CellPhase(vx, g1StepShift, mipLevel)),
                       mhalf(CellPhase(vy, g1StepShift, mipLevel)));

    uint g0Off = meta.gridOffsets.x;
    uint g1Off = meta.gridOffsets.y;
    mhalf4 inp[8];
    inp[0] = FetchGrid4(g0Off, x0, y0, g0Shift, isInt8);
    inp[1] = FetchGrid4(g0Off, x0p, y0, g0Shift, isInt8);
    inp[2] = FetchGrid4(g0Off, x0, y0p, g0Shift, isInt8);
    inp[3] = FetchGrid4(g0Off, x0p, y0p, g0Shift, isInt8);
    inp[4] = mhalf4(FetchGrid2(g1Off, x1, y1, g1Shift, isInt8), FetchGrid2(g1Off, x1p, y1, g1Shift, isInt8));
    inp[5] = mhalf4(FetchGrid2(g1Off, x1, y1p, g1Shift, isInt8), FetchGrid2(g1Off, x1p, y1p, g1Shift, isInt8));
    inp[6] = g2;
    inp[7] = ph;

    // 8 x mhalf4 registers (= 32 FP16 activations -> fits completely in Mali/Adreno/Apple register file!)
    mhalf4 hA[8];
    for (uint og = 0u; og < 8u; ++og) {
        mhalf4 acc = mhalf4(uW4[kOffB1_4 + og]);
        for (uint lane = 0u; lane < 4u; ++lane) {
            uint row4 = kOffW1_4 + (og * 4u + lane) * 8u;
            mhalf s = acc[lane];
            for (uint g = 0u; g < 8u; ++g) {
                s += dot(inp[g], mhalf4(uW4[row4 + g]));
            }
            acc[lane] = max(s, mhalf(0.0));
        }
        hA[og] = acc;
    }

    mhalf4 hB[8];
    for (uint og = 0u; og < 8u; ++og) {
        mhalf4 acc = mhalf4(uW4[kOffB2_4 + og]) + hA[og];
        for (uint lane = 0u; lane < 4u; ++lane) {
            uint row4 = kOffW2_4 + (og * 4u + lane) * 8u;
            mhalf s = acc[lane];
            for (uint g = 0u; g < 8u; ++g) {
                s += dot(hA[g], mhalf4(uW4[row4 + g]));
            }
            acc[lane] = max(s, mhalf(0.0));
        }
        hB[og] = acc;
    }

    float4 y0v = uW4[kOffB3_4];
    float4 y1v = uW4[kOffB3_4 + 1u];
    for (uint lane = 0u; lane < 4u; ++lane) {
        uint r0 = kOffW3_4 + lane * 8u;
        uint r1 = kOffW3_4 + (lane + 4u) * 8u;
        float s0 = y0v[lane];
        float s1 = y1v[lane];
        for (uint g = 0u; g < 8u; ++g) {
            s0 += float(dot(hB[g], mhalf4(uW4[r0 + g])));
            s1 += float(dot(hB[g], mhalf4(uW4[r1 + g])));
        }
        y0v[lane] = s0;
        y1v[lane] = s1;
    }

    y0v = y0v * meta.outScale0 + meta.outBias0;
    y1v = y1v * meta.outScale1 + meta.outBias1;
    outAlbSrgb = clamp(y0v.rgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    outNorXy = clamp(float2(y0v.a, y1v.x), float2(-1.0, -1.0), float2(1.0, 1.0));
    outOrm = clamp(y1v.yzw, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
}
