#include "common/rhi_compat.hlsli"

// Mobile NTC NPU Tile Feature Packer
MNR_BIND(0, 0) cbuffer NtcPackUbo {
    uint4 tileRect;      // xy = tileOriginPx, zw = tileSizePx (256x256)
    uint4 mipAndFormat;  // x = outRes, y = mipLevel, z = tensorFormat (0=FP32_NCHW, 1=FP16_NHWC, 2=FP16_NCHW), w = g0ByteOffset
    uint4 gridOffsets;   // x = g1ByteOffset, y = g2ByteOffset, z = gridConfig, w = reserved
};

MNR_BIND(1, 0) StructuredBuffer<uint>   uLatents;
MNR_BIND(2, 0) RWStructuredBuffer<uint> uTensorOut;

groupshared float4 sGroup[8][8];

uint ReadByte(uint byteOff) {
    return (uLatents[byteOff >> 2u] >> ((byteOff & 3u) * 8u)) & 0xFFu;
}

float2 UnpackNibblePair(uint byteOff) {
    uint b = ReadByte(byteOff);
    return float2(float(b & 0xFu), float((b >> 4u) & 0xFu)) * (2.0 / 15.0) - 1.0;
}

float4 FetchGrid4(uint baseOff, uint x, uint y, uint shift, bool isInt8) {
    uint idx = (y << shift) + x;
    if (isInt8) {
        uint w = uLatents[(baseOff >> 2u) + idx];
        return float4(float(w & 0xFFu), float((w >> 8u) & 0xFFu),
                      float((w >> 16u) & 0xFFu), float((w >> 24u) & 0xFFu)) * (2.0 / 255.0) - 1.0;
    }
    uint off = baseOff + (idx * 2u);
    return float4(UnpackNibblePair(off), UnpackNibblePair(off + 1u));
}

float2 FetchGrid2(uint baseOff, uint x, uint y, uint shift, bool isInt8) {
    uint idx = (y << shift) + x;
    if (isInt8) {
        uint off = baseOff + (idx * 2u);
        return float2(float(ReadByte(off)), float(ReadByte(off + 1u))) * (2.0 / 255.0) - 1.0;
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
void main(uint3 dispatchId : SV_DispatchThreadID, uint3 localId : SV_GroupThreadID) {
    uint2 lp = dispatchId.xy;
    uint tw = tileRect.z;
    uint th = tileRect.w;
    bool inBounds = (lp.x < tw && lp.y < th);
    uint2 safeLp = min(lp, uint2(max(tw, 1u) - 1u, max(th, 1u) - 1u));

    uint outRes = mipAndFormat.x;
    uint2 px = min(tileRect.xy + safeLp, uint2(outRes - 1u, outRes - 1u));
    uint mipLevel = mipAndFormat.y;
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
    float fx = gx2 - float(ix);
    float fy = gy2 - float(iy);
    uint g2Off = gridOffsets.y;
    float4 g2 = lerp(lerp(FetchGrid4(g2Off, uint(ix & g2MaskI), uint(iy & g2MaskI), g2Shift, isInt8),
                          FetchGrid4(g2Off, uint((ix + 1) & g2MaskI), uint(iy & g2MaskI), g2Shift, isInt8), fx),
                     lerp(FetchGrid4(g2Off, uint(ix & g2MaskI), uint((iy + 1) & g2MaskI), g2Shift, isInt8),
                          FetchGrid4(g2Off, uint((ix + 1) & g2MaskI), uint((iy + 1) & g2MaskI), g2Shift, isInt8), fx), fy);

    float4 ph = float4(CellPhase(vx, g0StepShift, mipLevel),
                       CellPhase(vy, g0StepShift, mipLevel),
                       CellPhase(vx, g1StepShift, mipLevel),
                       CellPhase(vy, g1StepShift, mipLevel));

    uint g0Off = mipAndFormat.w;
    uint g1Off = gridOffsets.x;
    float4 f[8];
    f[0] = FetchGrid4(g0Off, x0,  y0,  g0Shift, isInt8);
    f[1] = FetchGrid4(g0Off, x0p, y0,  g0Shift, isInt8);
    f[2] = FetchGrid4(g0Off, x0,  y0p, g0Shift, isInt8);
    f[3] = FetchGrid4(g0Off, x0p, y0p, g0Shift, isInt8);
    f[4] = float4(FetchGrid2(g1Off, x1, y1,  g1Shift, isInt8), FetchGrid2(g1Off, x1p, y1,  g1Shift, isInt8));
    f[5] = float4(FetchGrid2(g1Off, x1, y1p, g1Shift, isInt8), FetchGrid2(g1Off, x1p, y1p, g1Shift, isInt8));
    f[6] = g2;
    f[7] = ph;

    uint hw = tw * th;
    uint pIdx = safeLp.y * tw + safeLp.x;
    uint fmt = mipAndFormat.z;

    if (fmt == 1u) {
        if (!inBounds) return;
        uint baseU = pIdx * 16u;
        [unroll]
        for (uint g = 0u; g < 8u; ++g) {
            uTensorOut[baseU + g * 2u]      = MnrPackHalf2x16(f[g].xy);
            uTensorOut[baseU + g * 2u + 1u] = MnrPackHalf2x16(f[g].zw);
        }
    } else if (fmt == 2u) {
        uint halfHw = hw >> 1u;
        uint pairIdx = pIdx >> 1u;
        uint lx = localId.x;
        uint ly = localId.y;
        bool writePair = inBounds && ((lx & 1u) == 0u) && ((lp.x + 1u) < tw);
        for (uint g = 0u; g < 8u; ++g) {
            sGroup[ly][lx] = f[g];
            GroupMemoryBarrierWithGroupSync();
            if (writePair) {
                float4 a = sGroup[ly][lx];
                float4 b = sGroup[ly][lx + 1u];
                uint c0 = g * 4u;
                uTensorOut[(c0 + 0u) * halfHw + pairIdx] = MnrPackHalf2x16(float2(a.x, b.x));
                uTensorOut[(c0 + 1u) * halfHw + pairIdx] = MnrPackHalf2x16(float2(a.y, b.y));
                uTensorOut[(c0 + 2u) * halfHw + pairIdx] = MnrPackHalf2x16(float2(a.z, b.z));
                uTensorOut[(c0 + 3u) * halfHw + pairIdx] = MnrPackHalf2x16(float2(a.w, b.w));
            }
            GroupMemoryBarrierWithGroupSync();
        }
    } else {
        if (!inBounds) return;
        [unroll]
        for (uint g = 0u; g < 8u; ++g) {
            uint c0 = g * 4u;
            uTensorOut[(c0 + 0u) * hw + pIdx] = asuint(f[g].x);
            uTensorOut[(c0 + 1u) * hw + pIdx] = asuint(f[g].y);
            uTensorOut[(c0 + 2u) * hw + pIdx] = asuint(f[g].z);
            uTensorOut[(c0 + 3u) * hw + pIdx] = asuint(f[g].w);
        }
    }
}
