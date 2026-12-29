#include "common/rhi_compat.hlsli"

// Mobile NTC -> Native Mobile Hardware Block Transcoder (ETC2 RGB8 + EAC R11G11)
MNR_BIND(0, 0) cbuffer TranscodeUbo {
    uint4 mipInfo; // x = mipW, y = mipH, z = blocksX, w = blocksY
    uint4 offsets; // x = mipLevel, y = albBlockOff (in uint2), z = norBlockOff (in uint4), w = ormBlockOff (in uint2)
};

MNR_PUSH_CONST struct TranscodeStripPC {
    uint startBlockY;
    uint blockRowCount;
} uStrip;

MNR_BIND(1, 0) Texture2DArray<float4> uSrcAlbedo;
MNR_BIND(2, 0) Texture2DArray<float4> uSrcNormal;
MNR_BIND(3, 0) Texture2DArray<float4> uSrcOrm;

MNR_BIND(4, 0) RWStructuredBuffer<uint2> uAlbBlocks;
MNR_BIND(5, 0) RWStructuredBuffer<uint4> uNorBlocks;
MNR_BIND(6, 0) RWStructuredBuffer<uint2> uOrmBlocks;

uint BSwap32(uint v) {
    return ((v & 0x000000FFu) << 24u) |
           ((v & 0x0000FF00u) <<  8u) |
           ((v & 0x00FF0000u) >>  8u) |
           ((v & 0xFF000000u) >> 24u);
}

static const int kEtcMod[8][4] = {
    {  2,   8,  -2,   -8},
    {  5,  17,  -5,  -17},
    {  9,  29,  -9,  -29},
    { 13,  42, -13,  -42},
    { 18,  60, -18,  -60},
    { 24,  80, -24,  -80},
    { 33, 106, -33, -106},
    { 47, 183, -47, -183}
};

static const uint kEacTblId[5] = { 0u, 1u, 2u, 3u, 13u };
static const int kEacMod[5][8] = {
    {-3, -6,  -9, -15, 2, 5, 8, 14},
    {-3, -7, -10, -13, 2, 6, 9, 12},
    {-2, -5,  -8, -13, 1, 4, 7, 12},
    {-2, -4,  -6, -13, 1, 3, 5, 12},
    {-1, -2,  -3, -10, 0, 1, 2,  9}
};

void FitEtcSubblock(float3 subPx[8], uint subEtcIdx[8], float3 baseRgb,
                    out uint outCw, out uint outLsbMask, out uint outMsbMask, out float outErr) {
    outErr = 1e20;
    outCw = 0u;
    outLsbMask = 0u;
    outMsbMask = 0u;

    for (uint cw = 0u; cw < 8u; ++cw) {
        float err = 0.0;
        uint lsbM = 0u;
        uint msbM = 0u;
        for (int p = 0; p < 8; ++p) {
            float3 target = subPx[p];
            float bestPE = 1e12;
            uint bestK = 0u;
            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                float modV = float(kEtcMod[cw][k]);
                float3 cand = clamp(baseRgb + float3(modV, modV, modV), float3(0.0, 0.0, 0.0), float3(255.0, 255.0, 255.0));
                float3 d = target - cand;
                float pe = dot(d, d);
                if (pe < bestPE) {
                    bestPE = pe;
                    bestK = k;
                }
            }
            err += bestPE;
            uint bitPos = subEtcIdx[p];
            if ((bestK & 1u) != 0u) lsbM |= (1u << bitPos);
            if ((bestK & 2u) != 0u) msbM |= (1u << bitPos);
        }
        if (err < outErr) {
            outErr = err;
            outCw = cw;
            outLsbMask = lsbM;
            outMsbMask = msbM;
        }
    }
}

uint2 EncodeEtc2Rgb(float3 px255[16]) {
    float bestTotalErr = 1e20;
    uint bestHigh = 0u;
    uint bestLow = 0u;

    for (uint flip = 0u; flip < 2u; ++flip) {
        float3 s0[8]; uint idx0[8]; float3 avg0 = float3(0.0, 0.0, 0.0);
        float3 s1[8]; uint idx1[8]; float3 avg1 = float3(0.0, 0.0, 0.0);
        int n0 = 0, n1 = 0;
        for (uint y = 0u; y < 4u; ++y) {
            for (uint x = 0u; x < 4u; ++x) {
                float3 c = px255[y * 4u + x];
                uint etcIdx = x * 4u + y;
                bool inFirst = (flip == 0u) ? (x < 2u) : (y < 2u);
                if (inFirst) {
                    s0[n0] = c; idx0[n0] = etcIdx; avg0 += c; ++n0;
                } else {
                    s1[n1] = c; idx1[n1] = etcIdx; avg1 += c; ++n1;
                }
            }
        }
        avg0 *= 0.125;
        avg1 *= 0.125;

        int3 c0_5 = clamp(int3(round(avg0 * (31.0 / 255.0))), int3(0, 0, 0), int3(31, 31, 31));
        int3 c1_5 = clamp(int3(round(avg1 * (31.0 / 255.0))), int3(0, 0, 0), int3(31, 31, 31));
        int3 d5 = c1_5 - c0_5;
        bool useDiff = all(d5 >= int3(-4, -4, -4)) && all(d5 <= int3(3, 3, 3));

        float3 base0, base1;
        uint colorBits = 0u;
        if (useDiff) {
            base0 = float3((c0_5 << 3) | (c0_5 >> 2));
            base1 = float3((c1_5 << 3) | (c1_5 >> 2));
            uint rByte = (uint(c0_5.r) << 3u) | (uint(d5.r) & 7u);
            uint gByte = (uint(c0_5.g) << 3u) | (uint(d5.g) & 7u);
            uint bByte = (uint(c0_5.b) << 3u) | (uint(d5.b) & 7u);
            colorBits = (rByte << 24u) | (gByte << 16u) | (bByte << 8u);
        } else {
            int3 c0_4 = clamp(int3(round(avg0 * (15.0 / 255.0))), int3(0, 0, 0), int3(15, 15, 15));
            int3 c1_4 = clamp(int3(round(avg1 * (15.0 / 255.0))), int3(0, 0, 0), int3(15, 15, 15));
            base0 = float3((c0_4 << 4) | c0_4);
            base1 = float3((c1_4 << 4) | c1_4);
            uint rByte = (uint(c0_4.r) << 4u) | uint(c1_4.r);
            uint gByte = (uint(c0_4.g) << 4u) | uint(c1_4.g);
            uint bByte = (uint(c0_4.b) << 4u) | uint(c1_4.b);
            colorBits = (rByte << 24u) | (gByte << 16u) | (bByte << 8u);
        }

        uint cw0, lsb0, msb0; float err0;
        uint cw1, lsb1, msb1; float err1;
        FitEtcSubblock(s0, idx0, base0, cw0, lsb0, msb0, err0);
        FitEtcSubblock(s1, idx1, base1, cw1, lsb1, msb1, err1);

        if (err0 + err1 < bestTotalErr) {
            bestTotalErr = err0 + err1;
            bestHigh = colorBits | (cw0 << 5u) | (cw1 << 2u) | (useDiff ? 2u : 0u) | flip;
            bestLow = ((msb0 | msb1) << 16u) | (lsb0 | lsb1);
        }
    }
    return uint2(BSwap32(bestHigh), BSwap32(bestLow));
}

uint2 EncodeEacR11ColMajor(float v11[16], float minV, float maxV) {
    uint baseCode = uint(clamp(round(((minV + maxV) * 0.5 - 4.0) * 0.125), 0.0, 255.0));
    float baseCenter = float(baseCode) * 8.0 + 4.0;
    float maxDev = max(maxV - baseCenter, baseCenter - minV);

    float bestErr = 1e20;
    uint bestHigh32 = (baseCode << 24u);
    uint bestLow32 = 0u;

    for (uint tbl = 0u; tbl < 5u; ++tbl) {
        float maxMod = float(-kEacMod[tbl][3]);
        int estMult = int(clamp(round(maxDev / (maxMod * 8.0)), 0.0, 15.0));
        int mStart = max(0, estMult - 1);
        int mEnd = min(15, estMult + 1);
        uint specTblId = kEacTblId[tbl];
        for (int mult = mStart; mult <= mEnd; ++mult) {
            float st = (mult == 0) ? 1.0 : float(mult * 8);
            float cand[8];
            [unroll]
            for (int k = 0; k < 8; ++k) {
                cand[k] = clamp(baseCenter + float(kEacMod[tbl][k]) * st, 0.0, 2047.0);
            }
            float err = 0.0;
            uint curHi = (baseCode << 24u) | (uint(mult) << 20u) | (specTblId << 16u);
            uint curLo = 0u;
            for (uint p = 0u; p < 16u; ++p) {
                float vp = v11[p];
                float bpe = 1e12;
                uint bk = 0u;
                [unroll]
                for (uint k = 0u; k < 8u; ++k) {
                    float d = vp - cand[k];
                    float e = d * d;
                    if (e < bpe) {
                        bpe = e;
                        bk = k;
                    }
                }
                err += bpe;
                uint bitLo = 45u - p * 3u;
                if (bitLo >= 32u) {
                    curHi |= (bk << (bitLo - 32u));
                } else if (bitLo + 3u > 32u) {
                    curLo |= (bk << bitLo);
                    curHi |= (bk >> (32u - bitLo));
                } else {
                    curLo |= (bk << bitLo);
                }
            }
            if (err < bestErr) {
                bestErr = err;
                bestHigh32 = curHi;
                bestLow32 = curLo;
            }
        }
    }
    return uint2(BSwap32(bestHigh32), BSwap32(bestLow32));
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID) {
    uint2 localBlk = dispatchId.xy;
    if (localBlk.x >= mipInfo.z || localBlk.y >= uStrip.blockRowCount) return;
    uint2 blk = uint2(localBlk.x, uStrip.startBlockY + localBlk.y);
    if (blk.y >= mipInfo.w) return;

    int mip = int(offsets.x);
    int2 maxCoord = int2(int(mipInfo.x) - 1, int(mipInfo.y) - 1);
    int2 basePx = int2(blk * 4u);
    uint bIdx = blk.y * mipInfo.z + blk.x;

    {
        float3 albPx[16];
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                int2 tc = min(basePx + int2(x, y), maxCoord);
                albPx[y * 4 + x] = clamp(uSrcAlbedo.Load(int4(tc, 0, mip)).rgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)) * 255.0;
            }
        }
        uAlbBlocks[offsets.y + bIdx] = EncodeEtc2Rgb(albPx);
    }

    uint2 eacX;
    {
        float v11[16];
        float minV = 2047.0, maxV = 0.0;
        for (uint y = 0u; y < 4u; ++y) {
            for (uint x = 0u; x < 4u; ++x) {
                int2 tc = min(basePx + int2(int(x), int(y)), maxCoord);
                float v = clamp(uSrcNormal.Load(int4(tc, 0, mip)).x, 0.0, 1.0) * 2047.0;
                v11[x * 4u + y] = v;
                minV = min(minV, v);
                maxV = max(maxV, v);
            }
        }
        eacX = EncodeEacR11ColMajor(v11, minV, maxV);
    }

    uint2 eacY;
    {
        float v11[16];
        float minV = 2047.0, maxV = 0.0;
        for (uint y = 0u; y < 4u; ++y) {
            for (uint x = 0u; x < 4u; ++x) {
                int2 tc = min(basePx + int2(int(x), int(y)), maxCoord);
                float v = clamp(uSrcNormal.Load(int4(tc, 0, mip)).y, 0.0, 1.0) * 2047.0;
                v11[x * 4u + y] = v;
                minV = min(minV, v);
                maxV = max(maxV, v);
            }
        }
        eacY = EncodeEacR11ColMajor(v11, minV, maxV);
    }
    uNorBlocks[offsets.z + bIdx] = uint4(eacX.x, eacX.y, eacY.x, eacY.y);

    {
        float3 ormPx[16];
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                int2 tc = min(basePx + int2(x, y), maxCoord);
                ormPx[y * 4 + x] = clamp(uSrcOrm.Load(int4(tc, 0, mip)).rgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)) * 255.0;
            }
        }
        uOrmBlocks[offsets.w + bIdx] = EncodeEtc2Rgb(ormPx);
    }
}
