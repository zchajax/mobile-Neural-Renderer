#include "common/rhi_compat.hlsli"

// Mobile NTC -> Desktop Hardware Block Transcoder (BC1 RGB sRGB/UNORM + BC5 RG UNORM)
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

uint PackRgb565(float3 c) {
    uint r = uint(clamp(round(c.r * 31.0), 0.0, 31.0));
    uint g = uint(clamp(round(c.g * 63.0), 0.0, 63.0));
    uint b = uint(clamp(round(c.b * 31.0), 0.0, 31.0));
    return (r << 11u) | (g << 5u) | b;
}

float3 UnpackRgb565(uint p) {
    float r = float((p >> 11u) & 31u) / 31.0;
    float g = float((p >> 5u) & 63u) / 63.0;
    float b = float(p & 31u) / 31.0;
    return float3(r, g, b);
}

uint2 EncodeBc1Rgb(float3 px[16], float3 chanWeights) {
    float3 minC = float3(1.0, 1.0, 1.0);
    float3 maxC = float3(0.0, 0.0, 0.0);
    for (int i = 0; i < 16; ++i) {
        minC = min(minC, px[i]);
        maxC = max(maxC, px[i]);
    }
    float3 span = maxC - minC;
    float3 inset = span * (1.0 / 16.0);
    float3 e0 = clamp(maxC - inset, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float3 e1 = clamp(minC + inset, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));

    float3 mid = 0.5 * (e0 + e1);
    float3 cov = float3(0.0, 0.0, 0.0);
    for (int i = 0; i < 16; ++i) {
        float3 d = px[i] - mid;
        cov.x += d.r * d.g;
        cov.y += d.r * d.b;
        cov.z += d.g * d.b;
    }
    if (span.r >= span.g && span.r >= span.b) {
        if (cov.x < 0.0) { float t = e0.g; e0.g = e1.g; e1.g = t; }
        if (cov.y < 0.0) { float t = e0.b; e0.b = e1.b; e1.b = t; }
    } else if (span.g >= span.b) {
        if (cov.x < 0.0) { float t = e0.r; e0.r = e1.r; e1.r = t; }
        if (cov.z < 0.0) { float t = e0.b; e0.b = e1.b; e1.b = t; }
    } else {
        if (cov.y < 0.0) { float t = e0.r; e0.r = e1.r; e1.r = t; }
        if (cov.z < 0.0) { float t = e0.g; e0.g = e1.g; e1.g = t; }
    }

    uint c0 = PackRgb565(e0);
    uint c1 = PackRgb565(e1);
    if (c0 < c1) {
        uint t = c0; c0 = c1; c1 = t;
    }
    if (c0 == c1) {
        return uint2(c0 | (c1 << 16u), 0u);
    }

    float3 p[4];
    p[0] = UnpackRgb565(c0);
    p[1] = UnpackRgb565(c1);
    p[2] = (2.0 * p[0] + p[1]) * (1.0 / 3.0);
    p[3] = (p[0] + 2.0 * p[1]) * (1.0 / 3.0);

    uint idxBits = 0u;
    for (int i = 0; i < 16; ++i) {
        uint bestK = 0u;
        float bestErr = 1e9;
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            float3 d = px[i] - p[k];
            float err = dot(d * d, chanWeights);
            if (err < bestErr) {
                bestErr = err;
                bestK = k;
            }
        }
        idxBits |= (bestK << (uint(i) * 2u));
    }
    return uint2(c0 | (c1 << 16u), idxBits);
}

uint2 EncodeBc4Channel(float vals[16]) {
    float minV = 1.0;
    float maxV = 0.0;
    for (int i = 0; i < 16; ++i) {
        minV = min(minV, vals[i]);
        maxV = max(maxV, vals[i]);
    }
    uint a0 = uint(clamp(round(maxV * 255.0), 0.0, 255.0));
    uint a1 = uint(clamp(round(minV * 255.0), 0.0, 255.0));
    if (a0 == a1) {
        return uint2(a0 | (a1 << 8u), 0u);
    }
    if (a0 < a1) {
        uint t = a0; a0 = a1; a1 = t;
    }

    float f0 = float(a0) / 255.0;
    float f1 = float(a1) / 255.0;
    float invSpan = 7.0 / max(f0 - f1, 1e-5);

    uint lo = a0 | (a1 << 8u);
    uint hi = 0u;
    for (uint i = 0u; i < 16u; ++i) {
        uint q = uint(clamp(round((f0 - vals[i]) * invSpan), 0.0, 7.0));
        uint code = (q == 0u) ? 0u : ((q == 7u) ? 1u : (q + 1u));
        uint bitPos = 16u + i * 3u;
        if (bitPos < 32u) {
            lo |= (code << bitPos);
            if (bitPos + 3u > 32u) {
                hi |= (code >> (32u - bitPos));
            }
        } else {
            hi |= (code << (bitPos - 32u));
        }
    }
    return uint2(lo, hi);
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
                albPx[y * 4 + x] = clamp(uSrcAlbedo.Load(int4(tc, 0, mip)).rgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
            }
        }
        uAlbBlocks[offsets.y + bIdx] = EncodeBc1Rgb(albPx, float3(0.299, 0.587, 0.114));
    }

    uint2 bc4x;
    {
        float norX[16];
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                int2 tc = min(basePx + int2(x, y), maxCoord);
                norX[y * 4 + x] = clamp(uSrcNormal.Load(int4(tc, 0, mip)).x, 0.0, 1.0);
            }
        }
        bc4x = EncodeBc4Channel(norX);
    }

    uint2 bc4y;
    {
        float norY[16];
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                int2 tc = min(basePx + int2(x, y), maxCoord);
                norY[y * 4 + x] = clamp(uSrcNormal.Load(int4(tc, 0, mip)).y, 0.0, 1.0);
            }
        }
        bc4y = EncodeBc4Channel(norY);
    }
    uNorBlocks[offsets.z + bIdx] = uint4(bc4x.x, bc4x.y, bc4y.x, bc4y.y);

    {
        float3 ormPx[16];
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                int2 tc = min(basePx + int2(x, y), maxCoord);
                ormPx[y * 4 + x] = clamp(uSrcOrm.Load(int4(tc, 0, mip)).rgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
            }
        }
        uOrmBlocks[offsets.w + bIdx] = EncodeBc1Rgb(ormPx, float3(1.0, 1.0, 1.0));
    }
}
