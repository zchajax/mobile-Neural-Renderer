#include "common/rhi_compat.hlsli"

// Mobile Neural Texture Compression (NTC) — UE-style Single-Source Dual-Precision (FP32 & FP16) Tile Decoder
// Compiled twice by Shaders.cmake: MNR_FP16=0 (ntc_decode_tile.comp) & MNR_FP16=1 (ntc_decode_tile_fp16.comp)
MNR_BIND(0, 0) cbuffer NtcTileUbo {
    uint4  tileRect;      // xy = tileOriginPx, zw = tileSizePx
    uint4  mipAndLayer;   // x = outRes, y = mipLevel (0/1/2), z = targetArrayLayer, w = g0ByteOffset
    uint4  gridOffsets;   // x = g1ByteOffset, y = g2ByteOffset, z = gridConfig (g0Sh|g1Sh<<4|g2Sh<<8|isInt8<<12), w = reserved
    float4 outScale0;
    float4 outScale1;
    float4 outBias0;
    float4 outBias1;
};

MNR_BIND(1, 0) StructuredBuffer<uint>  uLatents;
MNR_BIND(2, 0) StructuredBuffer<float> uW;

MNR_BIND(3, 0) [[vk::image_format("rgba8")]] RWTexture2DArray<float4> uOutAlbedo;
MNR_BIND(4, 0) [[vk::image_format("rg8")]]   RWTexture2DArray<float4> uOutNormal;
MNR_BIND(5, 0) [[vk::image_format("rgba8")]] RWTexture2DArray<float4> uOutOrm;

static const uint kOffW1 = 0u;
static const uint kOffB1 = 2048u;
static const uint kOffW2 = 2112u;
static const uint kOffB2 = 6208u;
static const uint kOffW3 = 6272u;
static const uint kOffB3 = 10368u;
static const uint kOffW4 = 10432u;
static const uint kOffB4 = 10944u;

uint ReadByte(uint byteOff) {
    return (uLatents[byteOff >> 2u] >> ((byteOff & 3u) * 8u)) & 0xFFu;
}

mhalf2 UnpackNibblePair(uint byteOff) {
    uint b = ReadByte(byteOff);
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
    return mhalf4(UnpackNibblePair(off), UnpackNibblePair(off + 1u));
}

mhalf2 FetchGrid2(uint baseOff, uint x, uint y, uint shift, bool isInt8) {
    uint idx = (y << shift) + x;
    if (isInt8) {
        uint off = baseOff + (idx * 2u);
        return mhalf2(MnrUIntToHalf(ReadByte(off)), MnrUIntToHalf(ReadByte(off + 1u))) * mhalf(2.0 / 255.0) - mhalf(1.0);
    }
    return UnpackNibblePair(baseOff + idx);
}

float CellPhase(uint v, uint stepShift, uint mipLevel) {
    uint span = 1u << mipLevel;
    uint st = 1u << stepShift;
    if (span >= st) return 0.0;
    float c = float(v & (st - 1u)) + 0.5 * float(span);
    return (c - 0.5 * float(st)) / (0.5 * float(st) - 0.5);
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID) {
    uint2 localPx = dispatchId.xy;
    if (localPx.x >= tileRect.z || localPx.y >= tileRect.w) return;

    uint2 px = tileRect.xy + localPx;
    uint outRes = mipAndLayer.x;
    if (px.x >= outRes || px.y >= outRes) return;

    uint mipLevel = mipAndLayer.y;
    uint vx = px.x << mipLevel;
    uint vy = px.y << mipLevel;

    uint gCfg = (gridOffsets.z != 0u) ? gridOffsets.z : ((7u << 8u) | (8u << 4u) | 9u);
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

    uint x0 = (vx >> g0StepShift) & g0Mask;
    uint y0 = (vy >> g0StepShift) & g0Mask;
    uint x0p = (x0 + 1u) & g0Mask;
    uint y0p = (y0 + 1u) & g0Mask;

    uint x1 = (vx >> g1StepShift) & g1Mask;
    uint y1 = (vy >> g1StepShift) & g1Mask;
    uint x1p = (x1 + 1u) & g1Mask;
    uint y1p = (y1 + 1u) & g1Mask;

    float scale2 = float(g2Res) / float(outRes);
    float gx2 = (float(px.x) + 0.5) * scale2 - 0.5;
    float gy2 = (float(px.y) + 0.5) * scale2 - 0.5;
    int ix = int(floor(gx2));
    int iy = int(floor(gy2));
    mhalf fx = mhalf(gx2 - float(ix));
    mhalf fy = mhalf(gy2 - float(iy));
    uint ix0 = uint(ix & g2MaskI);
    uint ix1 = uint((ix + 1) & g2MaskI);
    uint iy0 = uint(iy & g2MaskI);
    uint iy1 = uint((iy + 1) & g2MaskI);
    uint g2Off = gridOffsets.y;
    mhalf4 g2 = lerp(lerp(FetchGrid4(g2Off, ix0, iy0, g2Shift, isInt8), FetchGrid4(g2Off, ix1, iy0, g2Shift, isInt8), fx),
                     lerp(FetchGrid4(g2Off, ix0, iy1, g2Shift, isInt8), FetchGrid4(g2Off, ix1, iy1, g2Shift, isInt8), fx), fy);

    mhalf4 ph = mhalf4(mhalf(CellPhase(vx, g0StepShift, mipLevel)),
                       mhalf(CellPhase(vy, g0StepShift, mipLevel)),
                       mhalf(CellPhase(vx, g1StepShift, mipLevel)),
                       mhalf(CellPhase(vy, g1StepShift, mipLevel)));

    uint g0Off = mipAndLayer.w;
    uint g1Off = gridOffsets.x;
    mhalf4 inp[8];
    inp[0] = FetchGrid4(g0Off, x0,  y0,  g0Shift, isInt8);
    inp[1] = FetchGrid4(g0Off, x0p, y0,  g0Shift, isInt8);
    inp[2] = FetchGrid4(g0Off, x0,  y0p, g0Shift, isInt8);
    inp[3] = FetchGrid4(g0Off, x0p, y0p, g0Shift, isInt8);
    inp[4] = mhalf4(FetchGrid2(g1Off, x1, y1,  g1Shift, isInt8), FetchGrid2(g1Off, x1p, y1,  g1Shift, isInt8));
    inp[5] = mhalf4(FetchGrid2(g1Off, x1, y1p, g1Shift, isInt8), FetchGrid2(g1Off, x1p, y1p, g1Shift, isInt8));
    inp[6] = g2;
    inp[7] = ph;

    // 16 x mhalf4 ping-pong register arrays
    mhalf4 hA[16];
    for (uint og = 0u; og < 16u; ++og) {
        uint o0 = og * 4u;
        mhalf4 acc = mhalf4(mhalf(uW[kOffB1 + o0]), mhalf(uW[kOffB1 + o0 + 1u]), mhalf(uW[kOffB1 + o0 + 2u]), mhalf(uW[kOffB1 + o0 + 3u]));
        for (uint lane = 0u; lane < 4u; ++lane) {
            uint row = kOffW1 + (o0 + lane) * 32u;
            mhalf s = acc[lane];
            for (uint g = 0u; g < 8u; ++g) {
                uint k = row + g * 4u;
                s += dot(inp[g], mhalf4(mhalf(uW[k]), mhalf(uW[k + 1u]), mhalf(uW[k + 2u]), mhalf(uW[k + 3u])));
            }
            acc[lane] = max(s, mhalf(0.0));
        }
        hA[og] = acc;
    }

    mhalf4 hB[16];
    for (uint og = 0u; og < 16u; ++og) {
        uint o0 = og * 4u;
        mhalf4 acc = mhalf4(mhalf(uW[kOffB2 + o0]), mhalf(uW[kOffB2 + o0 + 1u]), mhalf(uW[kOffB2 + o0 + 2u]), mhalf(uW[kOffB2 + o0 + 3u])) + hA[og];
        for (uint lane = 0u; lane < 4u; ++lane) {
            uint row = kOffW2 + (o0 + lane) * 64u;
            mhalf s = acc[lane];
            for (uint g = 0u; g < 16u; ++g) {
                uint k = row + g * 4u;
                s += dot(hA[g], mhalf4(mhalf(uW[k]), mhalf(uW[k + 1u]), mhalf(uW[k + 2u]), mhalf(uW[k + 3u])));
            }
            acc[lane] = max(s, mhalf(0.0));
        }
        hB[og] = acc;
    }

    for (uint og = 0u; og < 16u; ++og) {
        uint o0 = og * 4u;
        mhalf4 acc = mhalf4(mhalf(uW[kOffB3 + o0]), mhalf(uW[kOffB3 + o0 + 1u]), mhalf(uW[kOffB3 + o0 + 2u]), mhalf(uW[kOffB3 + o0 + 3u])) + hB[og];
        for (uint lane = 0u; lane < 4u; ++lane) {
            uint row = kOffW3 + (o0 + lane) * 64u;
            mhalf s = acc[lane];
            for (uint g = 0u; g < 16u; ++g) {
                uint k = row + g * 4u;
                s += dot(hB[g], mhalf4(mhalf(uW[k]), mhalf(uW[k + 1u]), mhalf(uW[k + 2u]), mhalf(uW[k + 3u])));
            }
            acc[lane] = max(s, mhalf(0.0));
        }
        hA[og] = acc;
    }

    float outCh[8];
    for (uint o = 0u; o < 8u; ++o) {
        float acc = uW[kOffB4 + o];
        uint row = kOffW4 + o * 64u;
        for (uint g = 0u; g < 16u; ++g) {
            uint k = row + g * 4u;
            acc += float(dot(hA[g], mhalf4(mhalf(uW[k]), mhalf(uW[k + 1u]), mhalf(uW[k + 2u]), mhalf(uW[k + 3u]))));
        }
        outCh[o] = acc;
    }

    float4 y0v = float4(outCh[0], outCh[1], outCh[2], outCh[3]) * outScale0 + outBias0;
    float4 y1v = float4(outCh[4], outCh[5], outCh[6], outCh[7]) * outScale1 + outBias1;

    float3 albSrgb = clamp(y0v.rgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float2 norXy = clamp(float2(y0v.a, y1v.x), float2(-1.0, -1.0), float2(1.0, 1.0));
    float2 norEnc = norXy * 0.5 + 0.5;
    float3 orm = clamp(y1v.yzw, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));

    int3 coord = int3(int(px.x), int(px.y), int(mipAndLayer.z));
    uOutAlbedo[coord] = float4(albSrgb, 1.0);
    uOutNormal[coord] = float4(norEnc, 0.0, 1.0);
    uOutOrm[coord]    = float4(orm, 1.0);
}
