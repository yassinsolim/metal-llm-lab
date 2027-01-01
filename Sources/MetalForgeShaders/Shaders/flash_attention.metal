// Tiled scaled-dot-product attention with an online softmax.
//
// The score matrix is never materialized. Each threadgroup owns QUERY_TILE queries of one head and
// streams the keys and values through threadgroup memory in tiles of `keyTile`. For every query it
// keeps a running maximum m, a running sum l and an unnormalized output o; a tile whose maximum
// raises m to m' rescales l and o by exp(m - m'), so no exponent ever exceeds zero.

#include <metal_stdlib>
using namespace metal;

constant uint QUERY_TILE = 8;
constant uint MAX_KEY_TILE = 16;

struct AttentionParams {
    uint heads;
    uint kvHeads;
    uint queryLength;
    uint kvLength;
    uint headDim;
    uint queryOffset;   // absolute position of query 0, i.e. the number of cached tokens
    uint causal;
    uint keyTile;
    float scale;
};

// q: [heads][queryLength][headDim], k and v: [kvHeads][kvLength][headDim], out like q.
// Threadgroup grid: (ceil(queryLength / QUERY_TILE), heads), with QUERY_TILE simdgroups each:
// simdgroup r computes query r of the tile and its lanes split the head dimension.
kernel void flash_attn_tiled_f32(device const float *q [[buffer(0)]],
                                 device const float *k [[buffer(1)]],
                                 device const float *v [[buffer(2)]],
                                 device float *out [[buffer(3)]],
                                 constant AttentionParams &p [[buffer(4)]],
                                 threadgroup float *tileQ [[threadgroup(0)]],
                                 threadgroup float *tileO [[threadgroup(1)]],
                                 threadgroup float *tileK [[threadgroup(2)]],
                                 threadgroup float *tileV [[threadgroup(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint thread_index [[thread_index_in_threadgroup]],
                                 uint2 groupSize [[threads_per_threadgroup]],
                                 uint row [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint width [[threads_per_simdgroup]]) {
    const uint threads = groupSize.x;
    const uint dim = p.headDim;
    const uint head = group.y;
    const uint kvHead = head / (p.heads / p.kvHeads);
    const uint firstQuery = group.x * QUERY_TILE;
    const uint queries = min(QUERY_TILE, p.queryLength - firstQuery);
    const uint query = firstQuery + row;

    device const float *headQ = q + (head * p.queryLength + firstQuery) * dim;
    device const float *headK = k + kvHead * p.kvLength * dim;
    device const float *headV = v + kvHead * p.kvLength * dim;

    for (uint i = thread_index; i < QUERY_TILE * dim; i += threads) {
        tileQ[i] = i < queries * dim ? headQ[i] : 0.0f;
        tileO[i] = 0.0f;
    }

    // Keys this query may see, and the most any query of the tile may see. The second is uniform
    // across the threadgroup, so every thread reaches the same barriers.
    uint visible = p.kvLength;
    uint tileVisible = p.kvLength;
    if (p.causal != 0) {
        visible = min(visible, p.queryOffset + query + 1);
        tileVisible = min(tileVisible, p.queryOffset + firstQuery + queries);
    }

    float runningMax = -FLT_MAX;
    float runningSum = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint key0 = 0; key0 < tileVisible; key0 += p.keyTile) {
        const uint keys = min(p.keyTile, tileVisible - key0);
        for (uint i = thread_index; i < keys * dim; i += threads) {
            tileK[i] = headK[key0 * dim + i];
            tileV[i] = headV[key0 * dim + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint mine = visible > key0 ? min(keys, visible - key0) : 0;
        if (mine > 0) {
            float weights[MAX_KEY_TILE];
            float tileMax = -FLT_MAX;
            for (uint j = 0; j < mine; ++j) {
                float score = 0.0f;
                for (uint d = lane; d < dim; d += width) {
                    score += tileQ[row * dim + d] * tileK[j * dim + d];
                }
                weights[j] = simd_sum(score) * p.scale;
                tileMax = max(tileMax, weights[j]);
            }

            const float newMax = max(runningMax, tileMax);
            const float rescale = key0 == 0 ? 0.0f : precise::exp(runningMax - newMax);
            runningSum *= rescale;
            for (uint j = 0; j < mine; ++j) {
                weights[j] = precise::exp(weights[j] - newMax);
                runningSum += weights[j];
            }
            runningMax = newMax;

            for (uint d = lane; d < dim; d += width) {
                float acc = tileO[row * dim + d] * rescale;
                for (uint j = 0; j < mine; ++j) {
                    acc += weights[j] * tileV[j * dim + d];
                }
                tileO[row * dim + d] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < queries) {
        device float *result = out + (head * p.queryLength + query) * dim;
        for (uint d = lane; d < dim; d += width) {
            result[d] = tileO[row * dim + d] / runningSum;
        }
    }
}
