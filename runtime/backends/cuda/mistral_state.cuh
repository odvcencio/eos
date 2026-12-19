#pragma once

__device__ __forceinline__ float mistral_warp_sum(float x) {
    #pragma unroll
    for (int i = 16; i; i >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}

// Each of the eight warps in a head accumulates a disjoint strided
// subsequence. Keep both the query and weighted values in registers.
extern "C" __global__ void eos_mistral_attention(
        float *cache, const float *input, float *out,
        int pos, int dim, int extra, int selected, float scale) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int head = blockIdx.x, width = dim + extra;
    const int stride = extra ? width : 2 * dim;
    const float *current = input + gridDim.x * width;
    const int *positions = reinterpret_cast<const int *>(current + stride);
    // Every head reads the current token from input, so the cache write
    // needs no grid-wide barrier, including when overwriting a suffix.
    if (!head)
        for (int i = t; i < stride; i += 256)
            cache[pos * stride + i] = current[i];

    float q[10], acc[8] = {};
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        int d = i * 32 + lane;
        q[i] = d < width ? input[head * width + d] : 0.f;
    }
    float peak = -__int_as_float(0x7f800000), mass = 0.f;
    int count = selected ? selected : pos + 1;
    for (int j = warp; j < count; j += 8) {
        int index = selected ? positions[j] : j;
        const float *key = index == pos ? current : cache + index * stride;
        const float *value = extra ? key : key + dim;
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            int d = i * 32 + lane;
            if (d < width) dot = fmaf(q[i], key[d], dot);
        }
        float score = mistral_warp_sum(dot) * scale;
        float next = fmaxf(peak, score);
        float old = __expf(peak - next), weight = __expf(score - next);
        mass = fmaf(mass, old, weight);
        peak = next;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = i * 32 + lane;
            if (d < dim) acc[i] = fmaf(weight, value[d], old * acc[i]);
        }
    }

    // Merge the partial online softmaxes at a common maximum.
    __shared__ float sums[8][256], peaks[8], masses[8], factors[8];
    if (!lane) {
        peaks[warp] = peak;
        masses[warp] = mass;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        sums[warp][i * 32 + lane] = acc[i];
    __syncthreads();
    if (t < 32) {
        float top = peaks[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) top = fmaxf(top, peaks[i]);
        float factor = t < 8 ? __expf(peaks[t] - top) : 0.f;
        float total = mistral_warp_sum(t < 8 ? factor * masses[t] : 0.f);
        if (t < 8) factors[t] = factor / total;
    }
    __syncthreads();
    if (t < dim) {
        float result = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) result = fmaf(factors[i], sums[i][t], result);
        out[head * dim + t] = result;
    }
}

// Transposed [head,value,key] state lets a warp own one output column.
// Read and write state once, regardless of the number of update steps.
extern "C" __global__ void eos_mistral_delta(
        float *state, const float *input, float *out,
        int pos, int heads, int kd, int vd, int steps) {
    int col = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (col >= heads * vd) return;
    int head = col / vd;
    const float *q = input + head * kd;
    const float *keys = input + heads * kd;
    const float *values = keys + steps * heads * kd;
    const float *beta = values + steps * heads * vd;
    const float decay = beta[steps * heads + head];
    state += col * kd;
    float s[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = i * 32 + lane;
        s[i] = pos && d < kd ? state[d] * decay : 0.f;
    }
    for (int step = 0; step < steps; ++step) {
        int row = step * heads + head;
        float key[8], pred = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = i * 32 + lane;
            key[i] = d < kd ? keys[row * kd + d] : 0.f;
            pred = fmaf(key[i], s[i], pred);
        }
        float delta = beta[row] * (values[step * heads * vd + col] - mistral_warp_sum(pred));
        #pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = fmaf(key[i], delta, s[i]);
    }
    float y = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = i * 32 + lane;
        if (d < kd) {
            state[d] = s[i];
            y = fmaf(q[d], s[i], y);
        }
    }
    y = mistral_warp_sum(y);
    if (!lane) out[col] = y * rsqrtf(float(kd));
}
