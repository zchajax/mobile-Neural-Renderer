#include "common/rhi_compat.hlsli"

// Mobile NTC NPU Tile Output Unpacker
MNR_BIND(0, 0) cbuffer NtcUnpackUbo {
    uint4  tileRect;      // xy = tileOriginPx, zw = tileSizePx
    uint4  mipAndLayer;   // x = outRes, y = tensorFormat (0=FP32_NCHW, 1=FP16_NHWC, 2=FP16_NCHW), z = targetArrayLayer, w = reserved
    float4 outScale0;
    float4 outScale1;
    float4 outBias0;
    float4 outBias1;
};

MNR_BIND(1, 0) StructuredBuffer<uint> uTensorIn;
MNR_BIND(2, 0) [[vk::image_format("rgba8")]] RWTexture2DArray<float4> uOutAlbedo;
MNR_BIND(3, 0) [[vk::image_format("rg8")]]   RWTexture2DArray<float4> uOutNormal;
MNR_BIND(4, 0) [[vk::image_format("rgba8")]] RWTexture2DArray<float4> uOutOrm;

[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID) {
    uint2 lp = dispatchId.xy;
    uint tw = tileRect.z;
    uint th = tileRect.w;
    if (lp.x >= tw || lp.y >= th) return;

    uint2 px = tileRect.xy + lp;
    uint outRes = mipAndLayer.x;
    if (px.x >= outRes || px.y >= outRes) return;

    uint hw = tw * th;
    uint pIdx = lp.y * tw + lp.x;
    uint fmt = mipAndLayer.y;

    float4 raw0;
    float4 raw1;
    if (fmt == 1u) {
        uint baseU = pIdx * 4u;
        raw0 = float4(MnrUnpackHalf2x16(uTensorIn[baseU + 0u]), MnrUnpackHalf2x16(uTensorIn[baseU + 1u]));
        raw1 = float4(MnrUnpackHalf2x16(uTensorIn[baseU + 2u]), MnrUnpackHalf2x16(uTensorIn[baseU + 3u]));
    } else if (fmt == 2u) {
        uint halfHw = hw >> 1u;
        uint pairIdx = pIdx >> 1u;
        bool odd = (pIdx & 1u) != 0u;
        float2 c0 = MnrUnpackHalf2x16(uTensorIn[0u * halfHw + pairIdx]);
        float2 c1 = MnrUnpackHalf2x16(uTensorIn[1u * halfHw + pairIdx]);
        float2 c2 = MnrUnpackHalf2x16(uTensorIn[2u * halfHw + pairIdx]);
        float2 c3 = MnrUnpackHalf2x16(uTensorIn[3u * halfHw + pairIdx]);
        float2 c4 = MnrUnpackHalf2x16(uTensorIn[4u * halfHw + pairIdx]);
        float2 c5 = MnrUnpackHalf2x16(uTensorIn[5u * halfHw + pairIdx]);
        float2 c6 = MnrUnpackHalf2x16(uTensorIn[6u * halfHw + pairIdx]);
        float2 c7 = MnrUnpackHalf2x16(uTensorIn[7u * halfHw + pairIdx]);
        raw0 = odd ? float4(c0.y, c1.y, c2.y, c3.y) : float4(c0.x, c1.x, c2.x, c3.x);
        raw1 = odd ? float4(c4.y, c5.y, c6.y, c7.y) : float4(c4.x, c5.x, c6.x, c7.x);
    } else {
        raw0 = float4(
            asfloat(uTensorIn[0u * hw + pIdx]),
            asfloat(uTensorIn[1u * hw + pIdx]),
            asfloat(uTensorIn[2u * hw + pIdx]),
            asfloat(uTensorIn[3u * hw + pIdx]));
        raw1 = float4(
            asfloat(uTensorIn[4u * hw + pIdx]),
            asfloat(uTensorIn[5u * hw + pIdx]),
            asfloat(uTensorIn[6u * hw + pIdx]),
            asfloat(uTensorIn[7u * hw + pIdx]));
    }

    float4 y0v = raw0 * outScale0 + outBias0;
    float4 y1v = raw1 * outScale1 + outBias1;

    float3 albSrgb = clamp(y0v.rgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float2 norXy = clamp(float2(y0v.a, y1v.x), float2(-1.0, -1.0), float2(1.0, 1.0));
    float2 norEnc = norXy * 0.5 + 0.5;
    float3 orm = clamp(y1v.yzw, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));

    int3 coord = int3(int(px.x), int(px.y), int(mipAndLayer.z));
    uOutAlbedo[coord] = float4(albSrgb, 1.0);
    uOutNormal[coord] = float4(norEnc, 0.0, 1.0);
    uOutOrm[coord]    = float4(orm, 1.0);
}
