// Per-layer transformer operations: RMSNorm, RoPE, SwiGLU and the INT8 KV cache.
// Every kernel avoids infinities and NaNs, so results do not depend on the fast-math setting.

#include <metal_stdlib>
using namespace metal;

// 1024 threads at the narrowest supported simdgroup width (4).
constant uint MAX_SIMDGROUPS = 256;

struct NormParams {
    uint rows;
    uint dim;
    float eps;
};

// 1 / sqrt(mean(x^2) + eps) for one row, computed by the whole threadgroup: each thread sums a
// stride, each simdgroup reduces with simd_sum, and the partial sums meet in threadgroup memory.
static float rms_scale(device const float *x, constant NormParams &p,
                       threadgroup float *partials, uint thread_index, uint threads,
                       uint simdgroup, uint simdgroups) {
    float sum = 0.0f;
    for (uint i = thread_index; i < p.dim; i += threads) {
        sum += x[i] * x[i];
    }
    partials[simdgroup] = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    for (uint s = 0; s < simdgroups; ++s) {
        total += partials[s];
    }
    return 1.0f / precise::sqrt(total / float(p.dim) + p.eps);
}

// out = x / rms(x) * weight, one threadgroup per row.
kernel void rmsnorm_f32(device const float *x [[buffer(0)]],
                        device const float *weight [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant NormParams &p [[buffer(3)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint thread_index [[thread_index_in_threadgroup]],
                        uint threads [[threads_per_threadgroup]],
                        uint simdgroup [[simdgroup_index_in_threadgroup]],
                        uint simdgroups [[simdgroups_per_threadgroup]]) {
    threadgroup float partials[MAX_SIMDGROUPS];
    device const float *in = x + row * p.dim;
    const float scale = rms_scale(in, p, partials, thread_index, threads, simdgroup, simdgroups);
    for (uint i = thread_index; i < p.dim; i += threads) {
        out[row * p.dim + i] = in[i] * scale * weight[i];
    }
}

// out = residual + x / rms(x) * weight, in one pass over `x`.
kernel void rmsnorm_residual_add(device const float *x [[buffer(0)]],
                                 device const float *weight [[buffer(1)]],
                                 device float *out [[buffer(2)]],
                                 constant NormParams &p [[buffer(3)]],
                                 device const float *residual [[buffer(4)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint thread_index [[thread_index_in_threadgroup]],
                                 uint threads [[threads_per_threadgroup]],
                                 uint simdgroup [[simdgroup_index_in_threadgroup]],
                                 uint simdgroups [[simdgroups_per_threadgroup]]) {
    threadgroup float partials[MAX_SIMDGROUPS];
    device const float *in = x + row * p.dim;
    const float scale = rms_scale(in, p, partials, thread_index, threads, simdgroup, simdgroups);
    for (uint i = thread_index; i < p.dim; i += threads) {
        const uint slot = row * p.dim + i;
        out[slot] = residual[slot] + in[i] * scale * weight[i];
    }
}

struct RopeParams {
    uint heads;
    uint sequence;
    uint headDim;
    uint positionOffset;
    float magnitude;
};

// In-place NeoX rotary embedding on [heads][sequence][headDim]: element i pairs with i + headDim/2.
// `inverseFrequencies` already carries any YaRN interpolation and `magnitude` its attention
// scale. GQA models dispatch Q and K separately, each with its own head count.
// Grid: (headDim / 2, sequence, heads).
kernel void rope_neox_f32(device float *x [[buffer(0)]],
                          device const float *inverseFrequencies [[buffer(1)]],
                          constant RopeParams &p [[buffer(2)]],
                          uint3 pos [[thread_position_in_grid]]) {
    const uint halfDim = p.headDim / 2;
    const uint lower = (pos.z * p.sequence + pos.y) * p.headDim + pos.x;
    const uint upper = lower + halfDim;
    const float angle = float(p.positionOffset + pos.y) * inverseFrequencies[pos.x];
    const float c = precise::cos(angle) * p.magnitude;
    const float s = precise::sin(angle) * p.magnitude;
    const float a = x[lower];
    const float b = x[upper];
    x[lower] = a * c - b * s;
    x[upper] = a * s + b * c;
}

// out = silu(gate) * up. The clamp keeps exp() finite; silu is below 1e-33 past it.
kernel void swiglu_fused_f32(device const float *gate [[buffer(0)]],
                             device const float *up [[buffer(1)]],
                             device float *out [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
    const float g = gate[i];
    out[i] = g / (1.0f + precise::exp(-clamp(g, -80.0f, 80.0f))) * up[i];
}

struct KVQuantParams {
    uint heads;
    uint elementsPerHead;
};

// Symmetric INT8 with one scale per head: scale = max|x| / 127, q = round(x / scale).
// One threadgroup per head finds the maximum and then quantizes.
kernel void kv_cache_quant_int8(device const float *x [[buffer(0)]],
                                device char *q [[buffer(1)]],
                                device float *scales [[buffer(2)]],
                                constant KVQuantParams &p [[buffer(3)]],
                                uint head [[threadgroup_position_in_grid]],
                                uint thread_index [[thread_index_in_threadgroup]],
                                uint threads [[threads_per_threadgroup]],
                                uint simdgroup [[simdgroup_index_in_threadgroup]],
                                uint simdgroups [[simdgroups_per_threadgroup]]) {
    threadgroup float partials[MAX_SIMDGROUPS];
    device const float *in = x + head * p.elementsPerHead;
    device char *out = q + head * p.elementsPerHead;

    float peak = 0.0f;
    for (uint i = thread_index; i < p.elementsPerHead; i += threads) {
        peak = max(peak, abs(in[i]));
    }
    partials[simdgroup] = simd_max(peak);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = 0.0f;
    for (uint s = 0; s < simdgroups; ++s) {
        peak = max(peak, partials[s]);
    }

    // Below this the reciprocal would overflow: store the head as zeros.
    const bool empty = peak < 1e-30f;
    const float inverse = empty ? 0.0f : 127.0f / peak;
    for (uint i = thread_index; i < p.elementsPerHead; i += threads) {
        out[i] = char(clamp(rint(in[i] * inverse), -127.0f, 127.0f));
    }
    if (thread_index == 0) {
        scales[head] = empty ? 0.0f : peak / 127.0f;
    }
}

// Grid: (elementsPerHead, heads).
kernel void kv_cache_dequant_int8(device const char *q [[buffer(0)]],
                                  device const float *scales [[buffer(1)]],
                                  device float *out [[buffer(2)]],
                                  constant KVQuantParams &p [[buffer(3)]],
                                  uint2 pos [[thread_position_in_grid]]) {
    const uint slot = pos.y * p.elementsPerHead + pos.x;
    out[slot] = float(q[slot]) * scales[pos.y];
}
