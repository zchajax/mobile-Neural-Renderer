#include "common/rhi_compat.hlsli"

struct PsIn {
    [[vk::location(0)]] nointerpolation uint inStableId : TEXCOORD0;
};

uint main(PsIn i) : SV_Target0 {
    return i.inStableId;
}
