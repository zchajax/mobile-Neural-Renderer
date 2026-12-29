#include "common/lab_transport.hlsli"

groupshared uint4 blocks[96];

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint l = group.y, base = BlockBase(l), count = TexelCount(l) / 64;
    for (uint i = lane; i < count; i += 64) blocks[i] = labWork[base + i];
    GroupMemoryBarrierWithGroupSync();

    // Coalesced I/O, one ordered scan of 16 or 96 sums. Empty blocks must leave
    // the prefix unchanged. Compensate roundoff before testing strata against it.
    if (lane == 0) {
        precise float total = 0, error = 0;
        uint valid = 0;
        for (uint i = 0; i < count; ++i) {
            valid += blocks[i].y;
            if (blocks[i].y != 0) {
                precise float addend = asfloat(blocks[i].x) - error;
                precise float next = total + addend;
                error = (next - total) - addend;
                total = next;
            }
            blocks[i].z = asuint(total);
        }
        labWork[MetaBase(l)] = uint4(valid, asuint(total), valid ? LAB_N : 0, valid ? LAB_K : 0);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = lane; i < count; i += 64) labWork[base + i] = blocks[i];
}
