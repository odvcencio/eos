#include <metal_stdlib>
using namespace metal;

struct MistralAttentionParams {
    uint heads, dim, extra, count, sparse, splits;
    float scale;
};

// Each SIMD group scans a disjoint subset of a head's selected positions.
// Keep the online softmax numerator in registers, one lane per 32-wide stripe.
kernel void mistral_attention(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    device const float *cache [[buffer(2)]],
    constant MistralAttentionParams &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint split = group.x, head = group.y;
    uint width = p.dim + p.extra;
    uint stride = p.extra ? width : 2 * p.dim;
    device const uint *selected = reinterpret_cast<device const uint *>(input + p.heads * width);
    float query[10], acc[8] = {};
    #pragma unroll
    for (uint j = 0; j < 10; ++j) {
        uint i = 32 * j + lane;
        query[j] = i < width ? input[head * width + i] : 0.f;
    }

    float peak = -INFINITY, mass = 0.f;
    for (uint t = split; t < p.count; t += p.splits) {
        uint pos = p.sparse ? selected[t] : t;
        device const float *row = cache + pos * stride;
        float dotProduct = 0.f;
        float values[8];
        #pragma unroll
        for (uint j = 0; j < 10; ++j) {
            uint i = 32 * j + lane;
            float key = i < width ? row[i] : 0.f;
            dotProduct = fma(query[j], key, dotProduct);
            // In MLA the latent prefix is both the non-RoPE key and the value.
            if (j < 8) values[j] = p.extra ? key : (i < p.dim ? row[p.dim + i] : 0.f);
        }
        float score = simd_sum(dotProduct) * p.scale;
        float nextPeak = max(peak, score);
        float keep = t == split ? 0.f : exp(peak - nextPeak);
        float weight = exp(score - nextPeak);
        mass = fma(mass, keep, weight);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) acc[j] = fma(acc[j], keep, weight * values[j]);
        peak = nextPeak;
    }

    if (p.splits == 1) {
        for (uint i = lane; i < p.dim; i += 32)
            output[head * p.dim + i] = acc[i / 32] / mass;
    } else {
        device float *part = output + (head * p.splits + split) * (p.dim + 2);
        if (lane == 0) {
            part[0] = peak;
            part[1] = mass;
        }
        for (uint i = lane; i < p.dim; i += 32) part[2 + i] = acc[i / 32];
    }
}

// Combine up to 128 partial softmaxes at their common peak. The first SIMD
// group computes the weights, then one thread reduces each output coordinate.
kernel void mistral_attention_merge(
    device const float *parts [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant MistralAttentionParams &p [[buffer(3)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float weights[128];
    threadgroup float denominator;
    uint stride = p.dim + 2;
    device const float *base = parts + head * p.splits * stride;
    if (tid < 32) {
        float peak = -INFINITY;
        for (uint s = tid; s < p.splits; s += 32) peak = max(peak, base[s * stride]);
        peak = simd_max(peak);
        float mass = 0.f;
        for (uint s = tid; s < p.splits; s += 32) {
            float weight = exp(base[s * stride] - peak);
            weights[s] = weight;
            mass = fma(weight, base[s * stride + 1], mass);
        }
        mass = simd_sum(mass);
        if (tid == 0) denominator = mass;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.dim) {
        float sum = 0.f;
        for (uint s = 0; s < p.splits; ++s)
            sum = fma(weights[s], base[s * stride + 2 + tid], sum);
        output[head * p.dim + tid] = sum / denominator;
    }
}

struct MistralDeltaParams {
    uint heads, keyDim, valueDim, steps, reset;
};

// Store S transposed as [head, value, key]. One SIMD group owns one column,
// so all delta steps and the readout need only one state load and store.
kernel void mistral_delta(
    device const float *query [[buffer(0)]],
    device float *output [[buffer(1)]],
    device float *state [[buffer(2)]],
    constant MistralDeltaParams &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint col = group.x, head = group.y;
    uint out = head * p.valueDim + col;
    device float *column = state + out * p.keyDim;
    device const float *keys = query + p.heads * p.keyDim;
    device const float *values = keys + p.steps * p.heads * p.keyDim;
    device const float *beta = values + p.steps * p.heads * p.valueDim;
    device const float *decay = beta + p.steps * p.heads;

    float s[8] = {};
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        uint i = 32 * j + lane;
        if (!p.reset && i < p.keyDim) s[j] = column[i] * decay[head];
    }
    for (uint t = 0; t < p.steps; ++t) {
        uint h = t * p.heads + head;
        float pred = 0.f, key[8];
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            uint i = 32 * j + lane;
            key[j] = i < p.keyDim ? keys[h * p.keyDim + i] : 0.f;
            pred = fma(key[j], s[j], pred);
        }
        float residual = beta[h] * (values[h * p.valueDim + col] - simd_sum(pred));
        #pragma unroll
        for (uint j = 0; j < 8; ++j) s[j] = fma(key[j], residual, s[j]);
    }
    float result = 0.f;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        uint i = 32 * j + lane;
        if (i < p.keyDim) {
            column[i] = s[j];
            result = fma(query[head * p.keyDim + i], s[j], result);
        }
    }
    result = simd_sum(result);
    if (lane == 0) output[out] = result * rsqrt(float(p.keyDim));
}
