// Matrix-vector and matrix-matrix multiply over GGUF block-quantized and FP16 weights.
//
// GEMV layout: weights are row-major blocks of 32, `x` is FP16, `y` accumulates in FP32.
// One threadgroup is exactly one simdgroup and produces up to ROWS_PER_GROUP outputs. Lane `i`
// takes blocks i, i + W, i + 2W, ... and the lanes are reduced with simd_sum, so each block of
// `x` is loaded once and shared by all rows of the group.

#include <metal_stdlib>
using namespace metal;

constant uint BLOCK = 32;
constant uint ROWS_PER_GROUP = 4;

// GGUF Q4_0: element j is the low nibble of byte j, element 16 + j its high nibble.
struct BlockQ4_0 {
    half scale;
    packed_ushort4 q[2];
};
static_assert(sizeof(BlockQ4_0) == 18, "Q4_0 block must match GGUF");

struct BlockQ8_0 {
    half scale;
    packed_char4 q[8];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block must match GGUF");

struct GemvParams {
    uint rows;
    uint blocksPerRow;
};

// A 16-bit word holds elements 2i, 16 + 2i, 2i + 1, 16 + 2i + 1 (low to high nibble), so `x` is
// split into its even and odd elements once per block instead of reordering every row's nibbles.
kernel void q4_0_gemv_f16(device const BlockQ4_0 *weights [[buffer(0)]],
                          device const half4 *x [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant GemvParams &p [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint width [[threads_per_simdgroup]]) {
    const uint firstRow = group * ROWS_PER_GROUP;
    const uint rows = min(ROWS_PER_GROUP, p.rows - firstRow);
    device const BlockQ4_0 *base = weights + firstRow * p.blocksPerRow;

    float4 sums = 0.0f;
    for (uint b = lane; b < p.blocksPerRow; b += width) {
        float4 even[4];
        float4 odd[4];
        for (uint i = 0; i < 4; ++i) {
            const float4 a = float4(x[b * 8 + i * 2]);
            const float4 c = float4(x[b * 8 + i * 2 + 1]);
            even[i] = float4(a.xz, c.xz);
            odd[i] = float4(a.yw, c.yw);
        }
        for (uint r = 0; r < rows; ++r) {
            device const BlockQ4_0 &block = base[r * p.blocksPerRow + b];
            float acc = 0.0f;
            for (uint i = 0; i < 2; ++i) {
                const ushort4 w = ushort4(block.q[i]);
                acc += dot(float4(w & 15) - 8.0f, even[i]);
                acc += dot(float4((w >> 8) & 15) - 8.0f, odd[i]);
                acc += dot(float4((w >> 4) & 15) - 8.0f, even[i + 2]);
                acc += dot(float4(w >> 12) - 8.0f, odd[i + 2]);
            }
            sums[r] += float(block.scale) * acc;
        }
    }

    sums = simd_sum(sums);
    if (lane == 0) {
        for (uint r = 0; r < rows; ++r) {
            y[firstRow + r] = sums[r];
        }
    }
}

kernel void q8_0_gemv_f16(device const BlockQ8_0 *weights [[buffer(0)]],
                          device const half4 *x [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant GemvParams &p [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint width [[threads_per_simdgroup]]) {
    const uint firstRow = group * ROWS_PER_GROUP;
    const uint rows = min(ROWS_PER_GROUP, p.rows - firstRow);
    device const BlockQ8_0 *base = weights + firstRow * p.blocksPerRow;

    float4 sums = 0.0f;
    for (uint b = lane; b < p.blocksPerRow; b += width) {
        float4 xb[8];
        for (uint i = 0; i < 8; ++i) {
            xb[i] = float4(x[b * 8 + i]);
        }
        for (uint r = 0; r < rows; ++r) {
            device const BlockQ8_0 &block = base[r * p.blocksPerRow + b];
            float acc = 0.0f;
            for (uint i = 0; i < 8; ++i) {
                acc += dot(float4(char4(block.q[i])), xb[i]);
            }
            sums[r] += float(block.scale) * acc;
        }
    }

    sums = simd_sum(sums);
    if (lane == 0) {
        for (uint r = 0; r < rows; ++r) {
            y[firstRow + r] = sums[r];
        }
    }
}

// Unquantized baseline with the same work distribution, so GEMV comparisons differ only in format.
kernel void fp16_gemv_f16(device const half4 *weights [[buffer(0)]],
                          device const half4 *x [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant GemvParams &p [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint width [[threads_per_simdgroup]]) {
    const uint firstRow = group * ROWS_PER_GROUP;
    const uint rows = min(ROWS_PER_GROUP, p.rows - firstRow);
    const uint vectorsPerRow = p.blocksPerRow * (BLOCK / 4);
    device const half4 *base = weights + firstRow * vectorsPerRow;

    float4 sums = 0.0f;
    for (uint b = lane; b < p.blocksPerRow; b += width) {
        float4 xb[8];
        for (uint i = 0; i < 8; ++i) {
            xb[i] = float4(x[b * 8 + i]);
        }
        for (uint r = 0; r < rows; ++r) {
            device const half4 *w = base + r * vectorsPerRow + b * 8;
            float acc = 0.0f;
            for (uint i = 0; i < 8; ++i) {
                acc += dot(float4(w[i]), xb[i]);
            }
            sums[r] += acc;
        }
    }

    sums = simd_sum(sums);
    if (lane == 0) {
        for (uint r = 0; r < rows; ++r) {
            y[firstRow + r] = sums[r];
        }
    }
}

struct GemmParams {
    uint m;
    uint n;
    uint k;
};

constant uint TILE = 32;
constant uint GEMM_THREADS = 128;
constant uint ELEMENTS_PER_THREAD = TILE * TILE / GEMM_THREADS;

// C[m x n] = A[m x k] * B[k x n], all row-major, FP16 inputs and FP32 output.
//
// Outer tiling: each threadgroup owns a 32 x 32 tile of C and walks K in slabs of 32, staging the
// matching tiles of A and B in threadgroup memory (zero-filled past the edges, so any shape
// works). Inner tiling: four simdgroups each own a 16 x 16 quadrant as 2 x 2 hardware 8 x 8
// matrices. Must be dispatched with 128 threads per group and a simdgroup width of 32.
kernel void fp16_gemm_simdgroup(device const half *a [[buffer(0)]],
                                device const half *b [[buffer(1)]],
                                device float *c [[buffer(2)]],
                                constant GemmParams &p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint thread_index [[thread_index_in_threadgroup]],
                                uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    threadgroup half tileA[TILE * TILE];
    threadgroup half tileB[TILE * TILE];
    threadgroup float tileC[TILE * TILE];

    const uint col0 = group.x * TILE;
    const uint row0 = group.y * TILE;
    const uint stageRow = thread_index * ELEMENTS_PER_THREAD / TILE;
    const uint stageCol = thread_index * ELEMENTS_PER_THREAD % TILE;
    const uint quadRow = (simdgroup / 2) * 16;
    const uint quadCol = (simdgroup % 2) * 16;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < p.k; k0 += TILE) {
        const uint aRow = row0 + stageRow;
        const uint bRow = k0 + stageRow;
        for (uint e = 0; e < ELEMENTS_PER_THREAD; ++e) {
            const uint col = stageCol + e;
            const uint slot = stageRow * TILE + col;
            const uint aCol = k0 + col;
            const uint bCol = col0 + col;
            tileA[slot] = (aRow < p.m && aCol < p.k) ? a[aRow * p.k + aCol] : 0.0h;
            tileB[slot] = (bRow < p.k && bCol < p.n) ? b[bRow * p.n + bCol] : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < TILE; kk += 8) {
            simdgroup_half8x8 left[2];
            simdgroup_half8x8 right[2];
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(left[i], tileA + (quadRow + i * 8) * TILE + kk, TILE);
                simdgroup_load(right[i], tileB + kk * TILE + quadCol + i * 8, TILE);
            }
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], left[i], right[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], tileC + (quadRow + i * 8) * TILE + quadCol + j * 8, TILE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = row0 + stageRow;
    if (row < p.m) {
        for (uint e = 0; e < ELEMENTS_PER_THREAD; ++e) {
            const uint col = col0 + stageCol + e;
            if (col < p.n) {
                c[row * p.n + col] = tileC[stageRow * TILE + stageCol + e];
            }
        }
    }
}
