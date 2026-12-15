#pragma once

// Single-token and batched TQ3 decode must round in the same order. Keep
// the fused operations explicit so nvcc flags cannot change routing or
// recurrent state. Long prefill retains its separate multiply and add.
template<bool Decode = true>
static __device__ __forceinline__ float tq3_accumulate4(float acc, float4 x, float c0, float c1, float c2, float c3, float norm) {
    if constexpr (!Decode) {
        return acc + (c0 * x.x + c1 * x.y + c2 * x.z + c3 * x.w) * norm;
    } else {
        const float yterm = __fmul_rn(c1, x.y);
        float dot = __fmaf_rn(c0, x.x, yterm);
        dot = __fmaf_rn(c2, x.z, dot);
        dot = __fmaf_rn(c3, x.w, dot);
        return __fmaf_rn(norm, dot, acc);
    }
}
