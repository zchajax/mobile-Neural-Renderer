#include "common/lab_transport.hlsli"

groupshared int3 positions[LAB_N], normals[LAB_N];
groupshared uint owners[LAB_N];
groupshared int2 candidates[64], finalists[8];
groupshared int4 partialP[64];
groupshared int3 partialN[64];

// Lexicographic minimum of (score, stratum). FPS uses negative distances.
static const int2 NoMatch = int2(0x7fffffff, LAB_N);
int2 Better(int2 a, int2 b) {
    return select(a.x == b.x, a.y < b.y, a.x < b.x) ? a : b;
}

uint NextSeed(uint lane, int2 nominee) {
    // Two separate arrays allow the next iteration to start without a third
    // barrier: finalists cannot be overwritten until all lanes submit again.
    candidates[lane] = nominee;
    GroupMemoryBarrierWithGroupSync();
    if (lane < 8) {
        int2 best = candidates[lane];
        [unroll] for (uint j = 1; j < 8; ++j) best = Better(best, candidates[lane + 8 * j]);
        finalists[lane] = best;
    }
    GroupMemoryBarrierWithGroupSync();
    int2 best = finalists[0];
    [unroll] for (uint j = 1; j < 8; ++j) best = Better(best, finalists[j]);
    return uint(best.y);
}

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint l = group.y;
    if (labWork[MetaBase(l)].z == 0) {
        if (lane < LAB_K) labWork[RepBase(l) + lane] = 0;
        for (uint i = lane; i < LAB_N; i += 64) labWork[VplBase(l, i) + 3] = 0;
        return;
    }

    float3 origin = asfloat(labWork[VplBase(l, 0)].xyz);
    for (uint i = lane; i < LAB_N; i += 64) {
        uint src = VplBase(l, i);
        positions[i] = int3(round((asfloat(labWork[src].xyz) - origin) * 64.0));
        normals[i] = int3(round(asfloat(labWork[src + 1].xyz) * 96.0));
    }
    GroupMemoryBarrierWithGroupSync();

    // Each lane owns up to three strata. Strict improvement assigns a tie to
    // the earliest seed; identical features can legitimately reselect seed 0.
    uint seed = 0, fallback = 0;
    int3 nearest = NoMatch.x;
    uint3 cid = 0;
    [loop] for (uint k = 0; k < LAB_K; ++k) {
        if (lane == k) fallback = seed;
        int3 p = positions[seed], n = normals[seed];
        int2 nominee = NoMatch;
        [unroll] for (uint j = 0; j < 3; ++j) {
            uint i = lane + 64 * j;
            if (i < LAB_N) {
                int3 dp = positions[i] - p, dn = normals[i] - n;
                int3 sq = dp * dp + dn * dn;
                int d2 = sq.x + sq.y + sq.z;
                if (d2 < nearest[j]) {
                    nearest[j] = d2;
                    cid[j] = k;
                }
                nominee = Better(nominee, int2(-nearest[j], i));
            }
        }
        if (k + 1 < LAB_K) seed = NextSeed(lane, nominee);
    }
    for (uint i = lane; i < LAB_N; i += 64) {
        owners[i] = cid[i / 64];
        labWork[VplBase(l, i) + 3] = uint4(owners[i], 0, 0, 0);
    }
    GroupMemoryBarrierWithGroupSync();

    // Four lanes per cluster. Sum integer features, then rank members against
    // the same centroid irrespective of partition or execution order.
    uint cluster = lane % LAB_K, part = lane / LAB_K;
    int4 sumP = 0;
    int3 sumN = 0;
    for (uint i = part; i < LAB_N; i += 4) {
        if (owners[i] == cluster) {
            sumP += int4(positions[i], 1);
            sumN += normals[i];
        }
    }
    partialP[lane] = sumP;
    partialN[lane] = sumN;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint j = 1; j < 4; ++j) {
        uint other = (lane + j * LAB_K) % 64;
        sumP += partialP[other];
        sumN += partialN[other];
    }

    int2 winner = NoMatch;
    if (sumP.w > 0) {
        // Shift positions by integer cluster mean baseP so |remS| < m <= 144.
        // ||m*p - S||^2 = ||m*q - remS||^2 = m * q.(m*q - 2*remS) + ||remS||^2,
        // preserving exact ordering while guaranteeing int32 safety across <= 32 m spans.
        int3 baseP = sumP.xyz / sumP.w;
        int3 remS = sumP.xyz - sumP.w * baseP;
        for (uint i = part; i < LAB_N; i += 4) {
            if (owners[i] == cluster) {
                int3 q = positions[i] - baseP;
                int3 n = normals[i];
                int3 score = q * (sumP.w * q - 2 * remS) + n * (sumP.w * n - 2 * sumN);
                winner = Better(winner, int2(score.x + score.y + score.z, i));
            }
        }
    }
    candidates[lane] = winner;
    GroupMemoryBarrierWithGroupSync();
    if (lane < LAB_K) {
        [unroll] for (uint j = 1; j < 4; ++j) winner = Better(winner, candidates[lane + j * LAB_K]);
        labWork[RepBase(l) + lane] = uint4(sumP.w ? uint(winner.y) : fallback, 0, 0, 0);
    }
}
