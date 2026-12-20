#include <cuda_fp16.h>
#include "mistral_state.cuh"

// Branchless zero-memory-load E2M1 -> FP32 decode (eliminates constant-mem serialization).
__device__ __forceinline__ float e2m1(int n) {
    unsigned int u = (unsigned int)n;
    unsigned int sign = (u & 8u) << 28;
    unsigned int e = (u >> 1) & 3u;
    unsigned int m = u & 1u;
    unsigned int bits = (e == 0u) ? (m * 0x3f000000u) : (((e + 126u) << 23) | (m << 22));
    return __uint_as_float(bits | sign);
}

__device__ __forceinline__ float block_scale(unsigned s, int format) {
    if (format == 3) {
        if (s >= 127u) return __uint_as_float(0x7fc00000u);
        unsigned e = s >> 3;
        return e ? (1.0f + (float)(s & 7u) * 0.125f) * __uint_as_float((e + 120u) << 23)
                 : (float)(s & 7u) * 0.001953125f;
    }
    if (s == 255u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(s ? (s << 23) : 0x00400000u);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) v += __shfl_down_sync(0xffffffffu, v, i);
    return v;
}

// Compute dot product of one packed row against x[0..cols-1] using vectorized uint2/uint4
// loads when aligned, with exact scalar fallback for odd cols or unaligned pointers.
__device__ __forceinline__ float mistral_dot_row(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    const float* __restrict__ x,
    int format, int cols, float multiplier, int lane)
{
    float sum = 0.0f;
    if (format == 0) {
        const float* wf = (const float*)codes;
        if ((cols & 3) == 0 && ((((size_t)wf) & 15u) == 0u) && ((((size_t)x) & 15u) == 0u)) {
            const float4* w4 = (const float4*)wf;
            const float4* x4 = (const float4*)x;
            const int n4 = cols >> 2;
            for (int c = lane; c < n4; c += 32) {
                const float4 a = w4[c], b = x4[c];
                sum = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, sum))));
            }
        } else {
            for (int c = lane; c < cols; c += 32) sum = fmaf(wf[c], x[c], sum);
        }
        return sum;
    }
    if (format == 1) {
        const unsigned short* wb = (const unsigned short*)codes;
        if ((cols & 3) == 0 && ((((size_t)wb) & 7u) == 0u) && ((((size_t)x) & 15u) == 0u)) {
            const ushort4* w4 = (const ushort4*)wb;
            const float4* x4 = (const float4*)x;
            const int n4 = cols >> 2;
            for (int c = lane; c < n4; c += 32) {
                const ushort4 q = w4[c];
                const float4 b = x4[c];
                sum = fmaf(__uint_as_float((unsigned)q.x << 16), b.x,
                      fmaf(__uint_as_float((unsigned)q.y << 16), b.y,
                      fmaf(__uint_as_float((unsigned)q.z << 16), b.z,
                      fmaf(__uint_as_float((unsigned)q.w << 16), b.w, sum))));
            }
        } else {
            for (int c = lane; c < cols; c += 32) {
                sum = fmaf(__uint_as_float((unsigned)wb[c] << 16), x[c], sum);
            }
        }
        return sum;
    }
    if (format == 2) {
        const __half* wh = (const __half*)codes;
        for (int c = lane; c < cols; c += 32) sum = fmaf(__half2float(wh[c]), x[c], sum);
        return sum;
    }
    if (format == 3) {
        // NVFP4 (group=16, 8 bytes = uint2 per group).
        if ((cols & 15) == 0 && ((((size_t)codes) & 7u) == 0u) && ((((size_t)x) & 15u) == 0u)) {
            const uint2* c8 = (const uint2*)codes;
            const int ng = cols >> 4;
            for (int g = lane; g < ng; g += 32) {
                const float sc = block_scale(scales[g], 3);
                const uint2 p = c8[g];
                const float4* x4 = (const float4*)(x + (g << 4));
                const float4 v0 = x4[0], v1 = x4[1], v2 = x4[2], v3 = x4[3];
                float gs = fmaf(e2m1(p.x & 15u), v0.x, fmaf(e2m1((p.x >> 4) & 15u), v0.y,
                           fmaf(e2m1((p.x >> 8) & 15u), v0.z, e2m1((p.x >> 12) & 15u) * v0.w)));
                gs = fmaf(e2m1((p.x >> 16) & 15u), v1.x, fmaf(e2m1((p.x >> 20) & 15u), v1.y,
                     fmaf(e2m1((p.x >> 24) & 15u), v1.z, fmaf(e2m1((p.x >> 28) & 15u), v1.w, gs))));
                gs = fmaf(e2m1(p.y & 15u), v2.x, fmaf(e2m1((p.y >> 4) & 15u), v2.y,
                     fmaf(e2m1((p.y >> 8) & 15u), v2.z, fmaf(e2m1((p.y >> 12) & 15u), v2.w, gs))));
                gs = fmaf(e2m1((p.y >> 16) & 15u), v3.x, fmaf(e2m1((p.y >> 20) & 15u), v3.y,
                     fmaf(e2m1((p.y >> 24) & 15u), v3.z, fmaf(e2m1((p.y >> 28) & 15u), v3.w, gs))));
                sum = fmaf(gs, sc, sum);
            }
            return sum * multiplier;
        }
        for (int c = 2 * lane; c < cols; c += 64) {
            int pair = codes[c >> 1];
            float s = block_scale(scales[c >> 4], 3);
            sum = fmaf(e2m1(pair & 15) * s * multiplier, x[c], sum);
            if (c + 1 < cols) sum = fmaf(e2m1(pair >> 4) * s * multiplier, x[c + 1], sum);
        }
        return sum;
    }
    // format == 4: MXFP4 (group=32, 16 bytes = uint4 per group).
    if ((cols & 31) == 0 && ((((size_t)codes) & 15u) == 0u) && ((((size_t)x) & 15u) == 0u)) {
        const uint4* c16 = (const uint4*)codes;
        const int ng = cols >> 5;
        for (int g = lane; g < ng; g += 32) {
            const float sc = block_scale(scales[g], 4);
            const uint4 p = c16[g];
            const float4* x4 = (const float4*)(x + (g << 5));
            const unsigned int words[4] = {p.x, p.y, p.z, p.w};
            float gs = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                const unsigned int q = words[w];
                const float4 v0 = x4[w * 2];
                const float4 v1 = x4[w * 2 + 1];
                gs = fmaf(e2m1(q & 15u), v0.x, fmaf(e2m1((q >> 4) & 15u), v0.y,
                     fmaf(e2m1((q >> 8) & 15u), v0.z, fmaf(e2m1((q >> 12) & 15u), v0.w, gs))));
                gs = fmaf(e2m1((q >> 16) & 15u), v1.x, fmaf(e2m1((q >> 20) & 15u), v1.y,
                     fmaf(e2m1((q >> 24) & 15u), v1.z, fmaf(e2m1((q >> 28) & 15u), v1.w, gs))));
            }
            sum = fmaf(gs, sc, sum);
        }
        return sum;
    }
    for (int c = 2 * lane; c < cols; c += 64) {
        int pair = codes[c >> 1];
        float s = block_scale(scales[c >> 5], 4);
        sum = fmaf(e2m1(pair & 15) * s, x[c], sum);
        if (c + 1 < cols) sum = fmaf(e2m1(pair >> 4) * s, x[c + 1], sum);
    }
    return sum;
}

extern "C" __global__ __launch_bounds__(128) void eos_mistral_matvec(
    const unsigned char *w, const float *x, float *y,
    int format, int rows, int cols, int groups, float multiplier)
{
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= rows) return;
    int row = blockIdx.y * rows + r;
    const float* xg = x + (size_t)blockIdx.y * cols;

    float sum;
    if (format < 3) {
        int width = (format == 0) ? 4 : 2;
        sum = mistral_dot_row(w + (size_t)row * cols * width, nullptr, xg, format, cols, multiplier, lane);
    } else {
        int stride = (cols + 1) >> 1;
        int shift = (format == 3) ? 4 : 5;
        int sStride = 1 + ((cols - 1) >> shift);
        const unsigned char* codes = w + (size_t)row * stride;
        const unsigned char* scales = w + (size_t)groups * rows * stride + (size_t)row * sStride;
        sum = mistral_dot_row(codes, scales, xg, format, cols, multiplier, lane);
    }
    sum = warp_sum(sum);
    if (!lane) y[row] = sum;
}

// Fused gate + up + SwiGLU: y[r] = silu(W1[r] @ x) * (W3[r] @ x).
// Reads x ONCE and eliminates an intermediate global write/read + extra launch.
extern "C" __global__ __launch_bounds__(128) void eos_mistral_gate_up_swiglu(
    const unsigned char* __restrict__ w1,
    const unsigned char* __restrict__ w3,
    const float* __restrict__ x,
    float* __restrict__ y,
    int format, int rows, int cols, float m1, float m3)
{
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= rows) return;

    float gate, up;
    if (format < 3) {
        int width = (format == 0) ? 4 : 2;
        size_t off = (size_t)r * cols * width;
        gate = mistral_dot_row(w1 + off, nullptr, x, format, cols, m1, lane);
        up   = mistral_dot_row(w3 + off, nullptr, x, format, cols, m3, lane);
    } else {
        int stride = (cols + 1) >> 1;
        int shift = (format == 3) ? 4 : 5;
        int sStride = 1 + ((cols - 1) >> shift);
        size_t cOff = (size_t)r * stride;
        size_t sBase = (size_t)rows * stride + (size_t)r * sStride;
        gate = mistral_dot_row(w1 + cOff, w1 + sBase, x, format, cols, m1, lane);
        up   = mistral_dot_row(w3 + cOff, w3 + sBase, x, format, cols, m3, lane);
    }
    gate = warp_sum(gate);
    up   = warp_sum(up);
    if (!lane) {
        y[r] = (gate / (1.0f + expf(-gate))) * up;
    }
}

// Batched projection: loads each weight row ONCE per tile of up to 8 tokens.
// grid = ((rows+3)/4, (batch+7)/8, 1), block = 128.
extern "C" __global__ __launch_bounds__(128) void eos_mistral_gemm(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int format, int rows, int cols, int batch, float multiplier)
{
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int b0 = blockIdx.y * 8;
    if (r >= rows || b0 >= batch) return;
    int nb = min(8, batch - b0);

    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; t++) acc[t] = 0.0f;

    if (format < 3) {
        int width = (format == 0) ? 4 : 2;
        const unsigned char* wRow = w + (size_t)r * cols * width;
        for (int c = lane; c < cols; c += 32) {
            float a;
            if (format == 0) a = ((const float*)wRow)[c];
            else if (format == 1) a = __uint_as_float((unsigned)((const unsigned short*)wRow)[c] << 16);
            else a = __half2float(((const __half*)wRow)[c]);
            #pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t < nb) acc[t] = fmaf(a, x[(size_t)(b0 + t) * cols + c], acc[t]);
            }
        }
    } else if (format == 3 && (cols & 15) == 0 && ((((size_t)w) & 7u) == 0u) && ((((size_t)x) & 15u) == 0u)) {
        int stride = cols >> 1;
        int sStride = cols >> 4;
        const unsigned char* cRow = w + (size_t)r * stride;
        const unsigned char* sRow = w + (size_t)rows * stride + (size_t)r * sStride;
        const uint2* c8 = (const uint2*)cRow;
        for (int g = lane; g < sStride; g += 32) {
            const float sc = block_scale(sRow[g], 3);
            const uint2 p = c8[g];
            const float e0  = e2m1(p.x & 15u),        e1  = e2m1((p.x >> 4) & 15u);
            const float e2  = e2m1((p.x >> 8) & 15u), e3  = e2m1((p.x >> 12) & 15u);
            const float e4  = e2m1((p.x >> 16) & 15u),e5  = e2m1((p.x >> 20) & 15u);
            const float e6  = e2m1((p.x >> 24) & 15u),e7  = e2m1((p.x >> 28) & 15u);
            const float e8  = e2m1(p.y & 15u),        e9  = e2m1((p.y >> 4) & 15u);
            const float e10 = e2m1((p.y >> 8) & 15u), e11 = e2m1((p.y >> 12) & 15u);
            const float e12 = e2m1((p.y >> 16) & 15u),e13 = e2m1((p.y >> 20) & 15u);
            const float e14 = e2m1((p.y >> 24) & 15u),e15 = e2m1((p.y >> 28) & 15u);
            const int base = g << 4;
            #pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t < nb) {
                    const float4* x4 = (const float4*)(x + (size_t)(b0 + t) * cols + base);
                    const float4 v0 = x4[0], v1 = x4[1], v2 = x4[2], v3 = x4[3];
                    float gs = fmaf(e0, v0.x, fmaf(e1, v0.y, fmaf(e2, v0.z, e3 * v0.w)));
                    gs = fmaf(e4, v1.x, fmaf(e5, v1.y, fmaf(e6, v1.z, fmaf(e7, v1.w, gs))));
                    gs = fmaf(e8, v2.x, fmaf(e9, v2.y, fmaf(e10, v2.z, fmaf(e11, v2.w, gs))));
                    gs = fmaf(e12, v3.x, fmaf(e13, v3.y, fmaf(e14, v3.z, fmaf(e15, v3.w, gs))));
                    acc[t] = fmaf(gs, sc, acc[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; t++) acc[t] *= multiplier;
    } else if (format == 4 && (cols & 31) == 0 && ((((size_t)w) & 15u) == 0u) && ((((size_t)x) & 15u) == 0u)) {
        int stride = cols >> 1;
        int sStride = cols >> 5;
        const unsigned char* cRow = w + (size_t)r * stride;
        const unsigned char* sRow = w + (size_t)rows * stride + (size_t)r * sStride;
        const uint4* c16 = (const uint4*)cRow;
        for (int g = lane; g < sStride; g += 32) {
            const float sc = block_scale(sRow[g], 4);
            const uint4 p = c16[g];
            const unsigned int words[4] = {p.x, p.y, p.z, p.w};
            const int base = g << 5;
            #pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t < nb) {
                    const float4* x4 = (const float4*)(x + (size_t)(b0 + t) * cols + base);
                    float gs = 0.0f;
                    #pragma unroll
                    for (int wi = 0; wi < 4; wi++) {
                        const unsigned int q = words[wi];
                        const float4 v0 = x4[wi * 2];
                        const float4 v1 = x4[wi * 2 + 1];
                        gs = fmaf(e2m1(q & 15u), v0.x, fmaf(e2m1((q >> 4) & 15u), v0.y,
                             fmaf(e2m1((q >> 8) & 15u), v0.z, fmaf(e2m1((q >> 12) & 15u), v0.w, gs))));
                        gs = fmaf(e2m1((q >> 16) & 15u), v1.x, fmaf(e2m1((q >> 20) & 15u), v1.y,
                             fmaf(e2m1((q >> 24) & 15u), v1.z, fmaf(e2m1((q >> 28) & 15u), v1.w, gs))));
                    }
                    acc[t] = fmaf(gs, sc, acc[t]);
                }
            }
        }
    } else {
        int stride = (cols + 1) >> 1;
        int shift = (format == 3) ? 4 : 5;
        int sStride = 1 + ((cols - 1) >> shift);
        const unsigned char* cRow = w + (size_t)r * stride;
        const unsigned char* sRow = w + (size_t)rows * stride + (size_t)r * sStride;
        float mul = (format == 3) ? multiplier : 1.0f;
        for (int c = 2 * lane; c < cols; c += 64) {
            int pair = cRow[c >> 1];
            float s = block_scale(sRow[c >> shift], format) * mul;
            float w0 = e2m1(pair & 15) * s;
            float w1 = (c + 1 < cols) ? e2m1(pair >> 4) * s : 0.0f;
            #pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t < nb) {
                    acc[t] = fmaf(w0, x[(size_t)(b0 + t) * cols + c], acc[t]);
                    if (c + 1 < cols) acc[t] = fmaf(w1, x[(size_t)(b0 + t) * cols + c + 1], acc[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < 8; t++) {
        if (t < nb) {
            float s = warp_sum(acc[t]);
            if (!lane) y[(size_t)(b0 + t) * rows + r] = s;
        }
    }
}

// In-place squared-ReLU with tanh clamp for MXFP4 Nano/NemoChonk MoE activations,
// keeping MissGateUp -> MissDown fully GPU-resident on computeStream.
extern "C" __global__ __launch_bounds__(256) void eos_mistral_squared_relu(
    float* __restrict__ x, int n, float clamp)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = fmaxf(0.0f, x[i]);
    float u = (clamp > 0.0f) ? (clamp * tanhf(v / clamp)) : v;
    x[i] = u * u;
}
