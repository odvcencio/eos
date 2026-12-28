// Looped MoE kernels. PTX 7.0, compute_75 and newer.
//
// Layouts (all device pointers are 16-byte aligned):
//   Q4 projection: codes[rows*cols/2] bytes packed two nibbles per byte
//     (low nibble first, value-8 matched to row_dot in routed_q4.cu),
//     followed by FP32 scales[rows*cols/64], one scale per row per
//     64-column group. Rows are 4 per block, one warp per row.
//   F32 projection: row-major [rows, cols] floats.
//   LoRA: A row-major [rank, inDim], B row-major [outDim, rank],
//     either F32 or BF16 (uint16 shifted left 16).
//   KV fp32: per slot [maxLen, kvDim] K and V ring buffers.
//   KV q4: per slot packed nibbles [maxLen, kvDim/2] (low nibble at even
//     element) plus per-entry per-head FP32 scales [maxLen, kvHeads],
//     scale = maxAbs(head)/7, code = clamp(round(v/scale)+8, 0, 15).
//   KV posCache: per slot [maxLen] int32 entry token positions, -1 empty.
//     Ring index is visitSequence % maxLen, independent of token position,
//     so skipped loop passes stay exact.
//   Conv state: static [channels, kernel-1] oldest-first history;
//     dynamic uses the same layout and per-lag token mapping below.
//   RelProj: [dRel, relExtent], index j*relExtent + dist.

#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float warp_sum_f(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ float warp_max_f(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

// warp_sums holds one entry per warp (at most 32); scratch is caller owned.
static __device__ __forceinline__ float block_sum_f(float v, float* warp_sums) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_sum_f(v);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = lane < (int)(blockDim.x >> 5) ? warp_sums[lane] : 0.0f;
        w = warp_sum_f(w);
        if (lane == 0) warp_sums[0] = w;
    }
    __syncthreads();
    float r = warp_sums[0];
    __syncthreads();
    return r;
}

static __device__ __forceinline__ float block_max_f(float v, float* warp_sums, float padding) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_max_f(v);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = lane < (int)(blockDim.x >> 5) ? warp_sums[lane] : padding;
        w = warp_max_f(w);
        if (lane == 0) warp_sums[0] = w;
    }
    __syncthreads();
    float r = warp_sums[0];
    __syncthreads();
    return r;
}

static __device__ __forceinline__ float bf16_to_float(unsigned short v) {
    return __int_as_float((int)((uint32_t)v << 16));
}

static __device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float rms_factor(float sumsq, int n, float eps) {
    if (n <= 0) return 0.0f;
    float mean = sumsq / (float)n + eps;
    if (!(mean > 0.0f)) return 0.0f;
    float f = 1.0f / sqrtf(mean);
    return (f == f && f < 3.4028235e38f) ? f : 0.0f;
}

// Exact routed_q4.cu row_dot convention: one warp per row, group-64 scales
// applied per packed uint32 chunk of 8 columns.
static __device__ float looped_q4_row_dot(const unsigned char* __restrict__ weight, int row, int rows, int cols,
                                          const float* __restrict__ x) {
    int lane = threadIdx.x & 31;
    float sum = 0.0f;
    if ((cols & 63) == 0 && cols >= 8) {
        const unsigned int* packed = reinterpret_cast<const unsigned int*>(weight) + (size_t)row * (cols / 8);
        const float* scales = reinterpret_cast<const float*>(weight + (size_t)rows * (cols / 2)) + (size_t)row * (cols / 64);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        #pragma unroll 2
        for (int i = lane; i < cols / 8; i += 32) {
            unsigned int q = __ldg(packed + i);
            float4 a = x4[2 * i], b = x4[2 * i + 1];
            float v = ((int)((q >> 0) & 15) - 8) * a.x + ((int)((q >> 4) & 15) - 8) * a.y
                    + ((int)((q >> 8) & 15) - 8) * a.z + ((int)((q >> 12) & 15) - 8) * a.w
                    + ((int)((q >> 16) & 15) - 8) * b.x + ((int)((q >> 20) & 15) - 8) * b.y
                    + ((int)((q >> 24) & 15) - 8) * b.z + ((int)((q >> 28) & 15) - 8) * b.w;
            sum += v * __ldg(scales + (i >> 3));
        }
    } else {
        const unsigned char* packed = weight + (size_t)row * ((cols + 1) / 2);
        const float* scales = reinterpret_cast<const float*>(weight + (size_t)rows * (cols / 2)) + (size_t)row * ((cols + 63) / 64);
        for (int j = lane; j < cols; j += 32) {
            unsigned char byte = __ldg(packed + (j >> 1));
            int nib = (j & 1) ? (byte >> 4) : (byte & 15);
            sum += ((int)nib - 8) * __ldg(x + j) * __ldg(scales + (j >> 6));
        }
    }
    return warp_sum_f(sum);
}

static __device__ __forceinline__ float looped_f32_row_dot(const float* __restrict__ weight, int row, int cols,
                                                           const float* __restrict__ x) {
    int lane = threadIdx.x & 31;
    const float* w = weight + (size_t)row * cols;
    float sum = 0.0f;
    if ((cols & 3) == 0 && ((uintptr_t)w & 15) == 0 && ((uintptr_t)x & 15) == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(w);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int j = lane; j < cols / 4; j += 32) {
            float4 wv = __ldg(w4 + j);
            float4 xv = x4[j];
            sum += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        for (int j = lane; j < cols; j += 32) sum += __ldg(w + j) * __ldg(x + j);
    }
    return warp_sum_f(sum);
}

// Scalar (single thread) Q4 dot used by the per-element message gate.
static __device__ __forceinline__ float looped_q4_scalar_dot(const unsigned char* __restrict__ weight, int row, int rows,
                                                             int cols, const float* __restrict__ x) {
    if (cols <= 0 || weight == 0 || x == 0) return 0.0f;
    const unsigned char* packed = weight + (size_t)row * ((cols + 1) / 2);
    const float* scales = reinterpret_cast<const float*>(weight + (size_t)rows * (cols / 2)) + (size_t)row * ((cols + 63) / 64);
    float sum = 0.0f;
    if ((cols & 63) == 0 && ((uintptr_t)packed & 3) == 0 && ((uintptr_t)x & 15) == 0) {
        const unsigned int* packed4 = reinterpret_cast<const unsigned int*>(packed);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = 0; i < cols / 8; i++) {
            unsigned int q = __ldg(packed4 + i);
            float4 a = x4[2 * i], b = x4[2 * i + 1];
            float v = ((int)((q >> 0) & 15) - 8) * a.x + ((int)((q >> 4) & 15) - 8) * a.y
                    + ((int)((q >> 8) & 15) - 8) * a.z + ((int)((q >> 12) & 15) - 8) * a.w
                    + ((int)((q >> 16) & 15) - 8) * b.x + ((int)((q >> 20) & 15) - 8) * b.y
                    + ((int)((q >> 24) & 15) - 8) * b.z + ((int)((q >> 28) & 15) - 8) * b.w;
            sum += v * __ldg(scales + (i >> 3));
        }
        return sum;
    }
    for (int j = 0; j < cols; j++) {
        unsigned char byte = packed[j >> 1];
        int nib = (j & 1) ? (byte >> 4) : (byte & 15);
        sum += ((int)nib - 8) * x[j] * scales[j >> 6];
    }
    return sum;
}

// Scalar (single thread) F32 dot; warp reductions would mix message rows.
static __device__ __forceinline__ float looped_f32_scalar_dot(const float* __restrict__ weight, int row, int cols,
                                                             const float* __restrict__ x) {
    if (cols <= 0 || weight == 0 || x == 0) return 0.0f;
    const float* w = weight + (size_t)row * cols;
    float sum = 0.0f;
    if ((cols & 3) == 0 && ((uintptr_t)w & 15) == 0 && ((uintptr_t)x & 15) == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(w);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int j = 0; j < cols / 4; j++) {
            float4 wv = __ldg(w4 + j);
            float4 xv = x4[j];
            sum += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        return sum;
    }
    for (int j = 0; j < cols; j++) sum += w[j] * x[j];
    return sum;
}

static __device__ __forceinline__ float lora_val(const void* p, int idx, int isBF16) {
    if (isBF16) return bf16_to_float(reinterpret_cast<const unsigned short*>(p)[idx]);
    return reinterpret_cast<const float*>(p)[idx];
}

extern "C" __global__ void eos_looped_rmsnorm(const float* x, const float* w, float* dst, int n, float eps) {
    __shared__ float red[32];
    if (n <= 0 || x == 0 || dst == 0) return;
    if ((n & 3) == 0 && ((uintptr_t)x & 15) == 0 && ((uintptr_t)dst & 15) == 0 && (w == 0 || ((uintptr_t)w & 15) == 0)) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        const float4* w4 = (w != 0) ? reinterpret_cast<const float4*>(w) : (const float4*)0;
        float ss = 0.0f;
        for (int i = (int)threadIdx.x; i < n / 4; i += (int)blockDim.x) {
            float4 v = __ldg(x4 + i);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = block_sum_f(ss, red);
        float factor = rms_factor(ss, n, eps);
        for (int i = (int)threadIdx.x; i < n / 4; i += (int)blockDim.x) {
            float4 v = __ldg(x4 + i);
            float4 o;
            if (w4 != 0) {
                float4 wv = __ldg(w4 + i);
                o.x = v.x * factor * wv.x;
                o.y = v.y * factor * wv.y;
                o.z = v.z * factor * wv.z;
                o.w = v.w * factor * wv.w;
            } else {
                o.x = v.x * factor;
                o.y = v.y * factor;
                o.z = v.z * factor;
                o.w = v.w * factor;
            }
            dst4[i] = o;
        }
        return;
    }
    float ss = 0.0f;
    for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    ss = block_sum_f(ss, red);
    float factor = rms_factor(ss, n, eps);
    for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x) {
        float weight = (w != 0) ? w[i] : 1.0f;
        dst[i] = x[i] * factor * weight;
    }
}

// states is a flat [numStates, hidden] buffer. Queries and outputs are flat
// [numQueries, hidden]. Scores follow the host: unweighted RMSNorm of each
// state, dot with the query, divided by sqrt(hidden), softmax, weighted sum.
extern "C" __global__ void eos_looped_block_attnres(const float* states, int numStates, const float* queries,
                                                    float* out, int numQueries, int hidden, float eps) {
    extern __shared__ float smem[];
    float* scores = smem;
    float* inv = smem + numStates;
    float* red = smem + 2 * numStates;
    int qi = (int)blockIdx.x;
    if (qi >= numQueries || hidden <= 0 || out == 0) return;
    float* dst = out + (size_t)qi * hidden;
    if (numStates <= 0 || states == 0) {
        for (int i = (int)threadIdx.x; i < hidden; i += (int)blockDim.x) dst[i] = 0.0f;
        return;
    }
    __shared__ float s_den;
    const float* q = queries + (size_t)qi * hidden;
    float denom_scale = sqrtf((float)hidden);
    for (int s = 0; s < numStates; s++) {
        const float* state = states + (size_t)s * hidden;
        float ss = 0.0f;
        float dot = 0.0f;
        if ((hidden & 3) == 0 && ((uintptr_t)state & 15) == 0 && (q == 0 || ((uintptr_t)q & 15) == 0)) {
            const float4* state4 = reinterpret_cast<const float4*>(state);
            const float4* q4 = (q != 0) ? reinterpret_cast<const float4*>(q) : (const float4*)0;
            for (int i = (int)threadIdx.x; i < hidden / 4; i += (int)blockDim.x) {
                float4 sv = __ldg(state4 + i);
                ss += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
                if (q4 != 0) {
                    float4 qv = __ldg(q4 + i);
                    dot += qv.x * sv.x + qv.y * sv.y + qv.z * sv.z + qv.w * sv.w;
                }
            }
        } else {
            for (int i = (int)threadIdx.x; i < hidden; i += (int)blockDim.x) {
                float v = state[i];
                ss += v * v;
                if (q != 0) dot += q[i] * v;
            }
        }
        ss = block_sum_f(ss, red);
        dot = block_sum_f(dot, red);
        if (threadIdx.x == 0) {
            inv[s] = rms_factor(ss, hidden, eps);
            scores[s] = dot * inv[s] / denom_scale;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = scores[0];
        for (int s = 1; s < numStates; s++) mx = fmaxf(mx, scores[s]);
        float den = 0.0f;
        for (int s = 0; s < numStates; s++) {
            scores[s] = expf(scores[s] - mx);
            den += scores[s];
        }
        s_den = den;
    }
    __syncthreads();
    float den = s_den;
    if (!(den > 0.0f) || den != den) {
        for (int i = (int)threadIdx.x; i < hidden; i += (int)blockDim.x) dst[i] = 0.0f;
        return;
    }
    for (int i = (int)threadIdx.x; i < hidden; i += (int)blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < numStates; s++) {
            acc += (scores[s] / den) * inv[s] * states[(size_t)s * hidden + i];
        }
        dst[i] = acc;
    }
}

// Four warps per block, one row per warp. accum==0 writes sum+bias,
// accum==1 adds sum+bias into dst. bias may be null.
extern "C" __global__ void eos_looped_q4_matvec_add(const unsigned char* weightQ4, const float* x, float* dst,
                                                    const float* bias, int rows, int cols, int accum) {
    int row = 4 * (int)blockIdx.x + (int)(threadIdx.x >> 5);
    if (row >= rows || weightQ4 == 0 || x == 0 || dst == 0) return;
    float sum = looped_q4_row_dot(weightQ4, row, rows, cols, x);
    if ((threadIdx.x & 31) == 0) {
        float v = sum + (bias != 0 ? bias[row] : 0.0f);
        if (accum == 1) dst[row] += v; else dst[row] = v;
    }
}

extern "C" __global__ void eos_looped_f32_matvec_add(const float* weightF32, const float* x, float* dst,
                                                     const float* bias, int rows, int cols, int accum) {
    int row = 4 * (int)blockIdx.x + (int)(threadIdx.x >> 5);
    if (row >= rows || weightF32 == 0 || x == 0 || dst == 0) return;
    float sum = looped_f32_row_dot(weightF32, row, cols, x);
    if ((threadIdx.x & 31) == 0) {
        float v = sum + (bias != 0 ? bias[row] : 0.0f);
        if (accum == 1) dst[row] += v; else dst[row] = v;
    }
}

// dst += scale * B @ (A @ x). Dynamic shared memory holds the rank vector
// (caller launches with (rank + 32) * sizeof(float) bytes of shared memory).
extern "C" __global__ void eos_looped_lora_apply(const float* x, const void* A, const void* B, float* dst,
                                                 int inDim, int outDim, int rank, float scale, int isBF16) {
    extern __shared__ float smem[];
    float* tmp = smem;
    float* red = smem + rank;
    if (rank <= 0 || inDim <= 0 || outDim <= 0 || x == 0 || A == 0 || B == 0 || dst == 0) return;
    for (int r = 0; r < rank; r++) {
        float s = 0.0f;
        const void* arow = (const unsigned char*)A + (isBF16 ? (size_t)r * inDim * 2 : (size_t)r * inDim * 4);
        for (int i = (int)threadIdx.x; i < inDim; i += (int)blockDim.x) {
            s += lora_val(arow, i, isBF16) * x[i];
        }
        s = block_sum_f(s, red);
        if (threadIdx.x == 0) tmp[r] = s;
        __syncthreads();
    }
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int row = 4 * (int)blockIdx.x + warp;
    if (row < outDim) {
        const void* brow = (const unsigned char*)B + (isBF16 ? (size_t)row * rank * 2 : (size_t)row * rank * 4);
        float s = 0.0f;
        for (int i = lane; i < rank; i += 32) s += lora_val(brow, i, isBF16) * tmp[i];
        s = warp_sum_f(s);
        if (lane == 0) dst[row] += scale * s;
    }
}

// dst[i] = (1 - tanh(forget @ downOut)) * h[i] + tanh(gain @ downOut) * msg[i].
// forgetW/gainW are [hidden, gateCols]; Q4 blobs use the projection layout.
// msg may be null (treated as zero); either projection may be null (zero).
extern "C" __global__ void eos_looped_msg_gate(const float* h, const float* msg, const float* downOut,
                                               const float* forgetW, const float* gainW,
                                               int forgetIsQ4, int gainIsQ4, float* dst, int hidden, int gateCols) {
    __shared__ __align__(16) float s_down[128];
    const float* gateX = downOut;
    if (downOut != 0 && gateCols > 0 && gateCols <= 128) {
        if ((int)threadIdx.x < gateCols) s_down[threadIdx.x] = __ldg(downOut + threadIdx.x);
        if ((int)threadIdx.x == 0) {
            for (int j = (int)blockDim.x; j < gateCols; j++) s_down[j] = __ldg(downOut + j);
        }
        __syncthreads();
        gateX = s_down;
    }
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= hidden || dst == 0) return;
    float forget = 0.0f;
    float gain = 0.0f;
    if (gateX != 0 && gateCols > 0) {
        if (forgetW != 0) {
            float d = forgetIsQ4 ? looped_q4_scalar_dot(reinterpret_cast<const unsigned char*>(forgetW), i, hidden, gateCols, gateX)
                               : looped_f32_scalar_dot(forgetW, i, gateCols, gateX);
            forget = tanhf(d);
        }
        if (gainW != 0) {
            float d = gainIsQ4 ? looped_q4_scalar_dot(reinterpret_cast<const unsigned char*>(gainW), i, hidden, gateCols, gateX)
                               : looped_f32_scalar_dot(gainW, i, gateCols, gateX);
            gain = tanhf(d);
        }
    }
    float hv = (h != 0) ? h[i] : 0.0f;
    float mv = (msg != 0) ? msg[i] : 0.0f;
    dst[i] = (1.0f - forget) * hv + gain * mv;
}

// combined[0:hidden] is unweighted RMSNorm(h); combined[hidden:2*hidden] is
// unweighted RMSNorm(msg), or zeros when msg is null.
extern "C" __global__ void eos_looped_concat_rms(const float* h, const float* msg, float* combined, int hidden, float eps) {
    __shared__ float red[32];
    if (hidden <= 0 || combined == 0) return;
    if ((hidden & 3) == 0 && ((uintptr_t)combined & 15) == 0 && (h == 0 || ((uintptr_t)h & 15) == 0) && (msg == 0 || ((uintptr_t)msg & 15) == 0)) {
        const float4* h4 = (h != 0) ? reinterpret_cast<const float4*>(h) : (const float4*)0;
        const float4* msg4 = (msg != 0) ? reinterpret_cast<const float4*>(msg) : (const float4*)0;
        float4* combined4 = reinterpret_cast<float4*>(combined);
        float ss = 0.0f;
        if (h4 != 0) {
            for (int i = (int)threadIdx.x; i < hidden / 4; i += (int)blockDim.x) {
                float4 v = __ldg(h4 + i);
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss = block_sum_f(ss, red);
        float factor = rms_factor(ss, hidden, eps);
        for (int i = (int)threadIdx.x; i < hidden / 4; i += (int)blockDim.x) {
            if (h4 != 0) {
                float4 v = __ldg(h4 + i);
                float4 o = {v.x * factor, v.y * factor, v.z * factor, v.w * factor};
                combined4[i] = o;
            } else {
                combined4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        float ss2 = 0.0f;
        if (msg4 != 0) {
            for (int i = (int)threadIdx.x; i < hidden / 4; i += (int)blockDim.x) {
                float4 v = __ldg(msg4 + i);
                ss2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss2 = block_sum_f(ss2, red);
        float factor2 = rms_factor(ss2, hidden, eps);
        for (int i = (int)threadIdx.x; i < hidden / 4; i += (int)blockDim.x) {
            if (msg4 != 0) {
                float4 v = __ldg(msg4 + i);
                float4 o = {v.x * factor2, v.y * factor2, v.z * factor2, v.w * factor2};
                combined4[hidden / 4 + i] = o;
            } else {
                combined4[hidden / 4 + i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }
    float ss = 0.0f;
    if (h != 0) {
        for (int i = (int)threadIdx.x; i < hidden; i += (int)blockDim.x) {
            float v = h[i];
            ss += v * v;
        }
    }
    ss = block_sum_f(ss, red);
    float factor = rms_factor(ss, hidden, eps);
    for (int i = (int)threadIdx.x; i < hidden; i += (int)blockDim.x) {
        combined[i] = (h != 0) ? h[i] * factor : 0.0f;
    }
    float ss2 = 0.0f;
    if (msg != 0) {
        for (int i = (int)threadIdx.x; i < hidden; i += (int)blockDim.x) {
            float v = msg[i];
            ss2 += v * v;
        }
    }
    ss2 = block_sum_f(ss2, red);
    float factor2 = rms_factor(ss2, hidden, eps);
    for (int i = (int)threadIdx.x; i < hidden; i += (int)blockDim.x) {
        combined[hidden + i] = (msg != 0) ? msg[i] * factor2 : 0.0f;
    }
}

// Optional per-element scale, then per-head L2 clip, then global scale.
// This is the exact host composition order for q, rel, and k.
extern "C" __global__ void eos_looped_l2clip_scale(float* x, int numHeads, int headDim, float clipThresh,
                                                   const float* perElemScale, float globalScale) {
    __shared__ float red[32];
    int head = (int)blockIdx.x;
    if (head >= numHeads || headDim <= 0 || x == 0) return;
    float* base = x + (size_t)head * headDim;
    const float* pscale = (perElemScale != 0) ? perElemScale + (size_t)head * headDim : (const float*)0;
    float ss = 0.0f;
    for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) {
        if (pscale != 0) base[j] *= pscale[j];
        ss += base[j] * base[j];
    }
    ss = block_sum_f(ss, red);
    float clip = 1.0f;
    if (clipThresh > 0.0f) {
        float sc = clipThresh / (sqrtf(ss) + 1e-6f);
        clip = sc < 1.0f ? sc : 1.0f;
        if (clip < 0.0f) clip = 0.0f;
    }
    float factor = clip * globalScale;
    for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) base[j] *= factor;
}

// Static short convolution. State is per-channel oldest-first history of
// length kernelSize-1 and is shifted in place after the convolution.
extern "C" __global__ void eos_looped_static_sconv(const float* x, const float* weight, float* state, float* dst,
                                                   int channels, int kernelSize) {
    int ch = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (ch >= channels || x == 0 || dst == 0 || kernelSize <= 0) return;
    int hist = kernelSize - 1;
    float value = x[ch];
    float conv = 0.0f;
    const float* w = (weight != 0) ? weight + (size_t)ch * kernelSize : (const float*)0;
    float* st = (state != 0) ? state + (size_t)ch * hist : (float*)0;
    if (w != 0) {
        for (int k = 0; k < hist; k++) conv += w[k] * st[k];
        conv += w[hist] * value;
    }
    float scale = 1.0f / sqrtf((float)(kernelSize + 1));
    dst[ch] = (conv + value) * scale;
    if (st != 0) {
        for (int k = 0; k + 1 < hist; k++) st[k] = st[k + 1];
        if (hist > 0) st[hist - 1] = value;
    }
}

// Dynamic short convolution. staticW is [kernelSize, channels]; dyn is
// [kvHeads, kernelSize] (may be null) and is added per head and lag.
extern "C" __global__ void eos_looped_dyn_sconv(const float* x, const float* staticW, const float* dyn, float* state,
                                                float* dst, int channels, int kvHeads, int kernelSize) {
    int ch = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (ch >= channels || x == 0 || dst == 0 || kernelSize <= 0) return;
    int hist = kernelSize - 1;
    int headDim = 1;
    if (kvHeads > 0) {
        headDim = channels / kvHeads;
        if (headDim <= 0) headDim = 1;
    }
    int head = 0;
    if (kvHeads > 0) {
        head = ch / headDim;
        if (head >= kvHeads) head = kvHeads - 1;
    }
    float value = x[ch];
    float* st = (state != 0) ? state + (size_t)ch * hist : (float*)0;
    float conv = 0.0f;
    for (int lag = 0; lag < kernelSize; lag++) {
        float combined = 0.0f;
        if (staticW != 0) combined += staticW[(size_t)lag * channels + ch];
        if (dyn != 0) combined += dyn[(size_t)head * kernelSize + lag];
        float token = value;
        if (lag > 0 && st != 0) token = st[kernelSize - 1 - lag];
        conv += combined * token;
    }
    float scale = 1.0f / sqrtf((float)(2 * kernelSize + 1));
    dst[ch] = (conv + value) * scale;
    if (st != 0) {
        for (int k = 0; k + 1 < hist; k++) st[k] = st[k + 1];
        if (hist > 0) st[hist - 1] = value;
    }
}

extern "C" __global__ void eos_looped_v_rmsnorm(float* v, int kvHeads, int headDim, float eps) {
    __shared__ float red[32];
    int head = (int)blockIdx.x;
    if (head >= kvHeads || headDim <= 0 || v == 0) return;
    float* base = v + (size_t)head * headDim;
    float ss = 0.0f;
    for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) ss += base[j] * base[j];
    ss = block_sum_f(ss, red);
    float factor = rms_factor(ss, headDim, eps);
    for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) base[j] *= factor;
}

extern "C" __global__ void eos_looped_kv_store_fp32(const float* k, const float* v, float* kCache, float* vCache,
                                                    int* posCache, int kvDim, int maxLen, int ringIdx, int entryPos) {
    if (maxLen <= 0 || ringIdx < 0 || ringIdx >= maxLen) return;
    float* kd = kCache + (size_t)ringIdx * kvDim;
    float* vd = vCache + (size_t)ringIdx * kvDim;
    for (int i = (int)threadIdx.x; i < kvDim; i += (int)blockDim.x) {
        kd[i] = (k != 0) ? k[i] : 0.0f;
        vd[i] = (v != 0) ? v[i] : 0.0f;
    }
    if (threadIdx.x == 0 && posCache != 0) posCache[ringIdx] = entryPos;
}

static __device__ __forceinline__ float head_absmax_scale(const float* src, int head, int headDim, float* red) {
    float m = 0.0f;
    const float* base = src + (size_t)head * headDim;
    for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) m = fmaxf(m, fabsf(base[j]));
    m = block_max_f(m, red, 0.0f);
    return (m > 0.0f) ? m / 7.0f : 0.0f;
}

static __device__ __forceinline__ int quant_code(float v, float scale) {
    if (scale == 0.0f) return 8;
    int c = (int)roundf(v / scale) + 8;
    if (c < 0) c = 0;
    if (c > 15) c = 15;
    return c;
}

static __device__ __forceinline__ void pack_head_q4(const float* src, unsigned char* cache, float* scales,
                                                    int ringIdx, int kvHeads, int head, int headDim, int kvDim, float scale) {
    if (threadIdx.x == 0 && scales != 0) scales[(size_t)ringIdx * kvHeads + head] = scale;
    __syncthreads();
    if (src == 0 || cache == 0) return;
    unsigned char* dst = cache + (size_t)ringIdx * (kvDim / 2) + (size_t)head * (headDim / 2);
    const float* base = src + (size_t)head * headDim;
    for (int j = (int)threadIdx.x * 2; j + 1 < headDim; j += (int)blockDim.x * 2) {
        int c0 = quant_code(base[j], scale);
        int c1 = quant_code(base[j + 1], scale);
        dst[j >> 1] = (unsigned char)(c0 | (c1 << 4));
    }
    if ((headDim & 1) && threadIdx.x == 0) {
        int j = headDim - 1;
        dst[j >> 1] = (unsigned char)quant_code(base[j], scale);
    }
}

extern "C" __global__ void eos_looped_kv_store_q4(const float* k, const float* v, unsigned char* kCache, unsigned char* vCache,
                                                  float* kScales, float* vScales, int* posCache,
                                                  int kvDim, int kvHeads, int headDim, int maxLen, int ringIdx, int entryPos) {
    __shared__ float red[32];
    int head = (int)blockIdx.x;
    if (maxLen <= 0 || ringIdx < 0 || ringIdx >= maxLen || headDim <= 0 || kvHeads <= 0) return;
    if (head == 0 && threadIdx.x == 0 && posCache != 0) posCache[ringIdx] = entryPos;
    float ks = (k != 0) ? head_absmax_scale(k, head, headDim, red) : 0.0f;
    pack_head_q4(k, kCache, kScales, ringIdx, kvHeads, head, headDim, kvDim, ks);
    float vs = (v != 0) ? head_absmax_scale(v, head, headDim, red) : 0.0f;
    pack_head_q4(v, vCache, vScales, ringIdx, kvHeads, head, headDim, kvDim, vs);
}

static __device__ __forceinline__ float kv_read(const void* cache, const float* scales, int ringIdx, int kvHeads,
                                                int kvDim, int elem, int kvFormat, int kh) {
    if (kvFormat == 1) {
        const unsigned char* c = reinterpret_cast<const unsigned char*>(cache);
        unsigned char byte = c[(size_t)ringIdx * (kvDim / 2) + (elem >> 1)];
        int nib = (elem & 1) ? (byte >> 4) : (byte & 15);
        float sc = (scales != 0) ? scales[(size_t)ringIdx * kvHeads + kh] : 0.0f;
        return (float)((int)nib - 8) * sc;
    }
    return reinterpret_cast<const float*>(cache)[(size_t)ringIdx * kvDim + elem];
}

// Full attention for one token over a ring KV cache. Entry positions come
// from posCache (-1 skips); dist = pos - entryPos. Sliding layers skip
// dist >= windowEff when windowEff > 0. Relative bias adds rel @ relProj
// for dist in [0, relExtent). A learned sink logit joins the softmax
// denominator only. The gate (when present) is applied as sigmoid(gate)
// elementwise after the weighted sum. attnOut is overwritten.
// Caller launches shared memory of (maxLen + 32) floats.
extern "C" __global__ void eos_looped_attn_forward(const float* q, const float* rel, const float* relProj,
                                                   const float* sinks, const float* gate,
                                                   const void* kCache, const void* vCache, const float* kScales, const float* vScales,
                                                   const int* posCache, float* attnOut,
                                                   int heads, int kvHeads, int headDim, int dRel, int relExtent,
                                                   int pos, int maxLen, int sliding, int windowEff, int kvFormat,
                                                   float attnScale) {
    extern __shared__ float smem[];
    float* scores = smem;
    float* red = smem + maxLen;
    int head = (int)blockIdx.x;
    if (head >= heads || headDim <= 0 || kvHeads <= 0 || maxLen <= 0 || attnOut == 0) return;
    int group = heads / kvHeads;
    if (group <= 0) group = 1;
    int kh = head / group;
    if (kh >= kvHeads) kh = kvHeads - 1;
    if (kh < 0) kh = 0;
    float* out = attnOut + (size_t)head * headDim;
    for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) out[j] = 0.0f;
    const float sentinel = -1.0e30f;
    for (int ring = 0; ring < maxLen; ring++) {
        int entryPos = (posCache != 0) ? posCache[ring] : -1;
        int dist = pos - entryPos;
        bool valid = entryPos >= 0 && dist >= 0 && !(sliding && windowEff > 0 && dist >= windowEff);
        float score = sentinel;
        if (valid && q != 0 && kCache != 0) {
            float dot = 0.0f;
            for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) {
                dot += q[(size_t)head * headDim + j] * kv_read(kCache, kScales, ring, kvHeads, kvHeads * headDim, kh * headDim + j, kvFormat, kh);
            }
            dot = block_sum_f(dot, red);
            score = dot * attnScale;
            if (rel != 0 && relProj != 0 && dRel > 0 && relExtent > 0 && dist < relExtent) {
                float rd = 0.0f;
                for (int j = (int)threadIdx.x; j < dRel; j += (int)blockDim.x) {
                    rd += rel[(size_t)head * dRel + j] * relProj[(size_t)j * relExtent + dist];
                }
                rd = block_sum_f(rd, red);
                score += rd;
            }
        }
        if (threadIdx.x == 0) scores[ring] = score;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        bool has = false;
        float mx = sentinel;
        if (sinks != 0) {
            mx = sinks[head];
            has = true;
        }
        for (int ring = 0; ring < maxLen; ring++) {
            if (scores[ring] > sentinel) {
                if (!has || scores[ring] > mx) mx = scores[ring];
                has = true;
            }
        }
        red[0] = has ? mx : 0.0f;
        red[1] = has ? 1.0f : 0.0f;
    }
    __syncthreads();
    if (red[1] == 0.0f) return;
    if (threadIdx.x == 0) {
        float den = 0.0f;
        if (sinks != 0) den += expf(sinks[head] - red[0]);
        for (int ring = 0; ring < maxLen; ring++) {
            if (scores[ring] > sentinel) den += expf(scores[ring] - red[0]);
        }
        red[2] = den;
    }
    __syncthreads();
    float den = red[2];
    if (!(den > 0.0f) || den != den) return;
    float mx = red[0];
    int kvDim = kvHeads * headDim;
    for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) {
        float acc = 0.0f;
        for (int ring = 0; ring < maxLen; ring++) {
            if (scores[ring] <= sentinel) continue;
            float w = expf(scores[ring] - mx) / den;
            acc += w * kv_read(vCache, vScales, ring, kvHeads, kvDim, kh * headDim + j, kvFormat, kh);
        }
        float o = acc;
        if (gate != 0) o *= sigmoid_f(gate[(size_t)head * headDim + j]);
        out[j] = o;
    }
}

// Deterministic biased top-k. Ranking key is score+bias (host sort order:
// key descending, lower index wins ties); coefficients use unbiased scores.
extern "C" __global__ void eos_looped_biased_topk(const float* logits, const float* bias, int numExperts, int topK,
                                                  int isSoftmax, float routeScale, int* outIDs, float* outCoefs) {
    extern __shared__ float smem[];
    float* scores = smem;
    float* keys = smem + numExperts;
    float* scratch = smem + 2 * numExperts;
    if (blockIdx.x != 0 || numExperts <= 0 || topK <= 0 || topK > 32 || logits == 0) return;
    if (threadIdx.x == 0) {
        float mx = logits[0];
        for (int i = 1; i < numExperts; i++) mx = fmaxf(mx, logits[i]);
        scratch[0] = mx;
    }
    __syncthreads();
    for (int i = (int)threadIdx.x; i < numExperts; i += (int)blockDim.x) {
        float sc = isSoftmax ? expf(logits[i] - scratch[0]) : sigmoid_f(logits[i]);
        scores[i] = sc;
        keys[i] = sc + (bias != 0 ? bias[i] : 0.0f);
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    int sel[32];
    float total = 0.0f;
    for (int t = 0; t < topK; t++) {
        int best = -1;
        float bv = 0.0f;
        for (int i = 0; i < numExperts; i++) {
            bool taken = false;
            for (int u = 0; u < t; u++) {
                if (sel[u] == i) taken = true;
            }
            if (taken) continue;
            if (best < 0 || keys[i] > bv) {
                best = i;
                bv = keys[i];
            }
        }
        sel[t] = best;
        total += scores[best];
        if (outIDs != 0) outIDs[t] = best;
    }
    for (int t = 0; t < topK; t++) {
        if (outCoefs != 0) outCoefs[t] = scores[sel[t]] / (total + 1e-20f) * routeScale;
    }
}

extern "C" __global__ void eos_looped_vec_add(const float* a, const float* b, float* dst, int n) {
    if (dst == 0 || n <= 0) return;
    if ((n & 3) == 0 && ((uintptr_t)dst & 15) == 0 && (a == 0 || ((uintptr_t)a & 15) == 0) && (b == 0 || ((uintptr_t)b & 15) == 0)) {
        const float4* a4 = (a != 0) ? reinterpret_cast<const float4*>(a) : (const float4*)0;
        const float4* b4 = (b != 0) ? reinterpret_cast<const float4*>(b) : (const float4*)0;
        float4* dst4 = reinterpret_cast<float4*>(dst);
        int stride = (int)gridDim.x * (int)blockDim.x;
        for (int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x; i < n / 4; i += stride) {
            float4 av = (a4 != 0) ? __ldg(a4 + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 bv = (b4 != 0) ? __ldg(b4 + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 o = {av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w};
            dst4[i] = o;
        }
        return;
    }
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= n || dst == 0) return;
    float av = (a != 0) ? a[i] : 0.0f;
    float bv = (b != 0) ? b[i] : 0.0f;
    dst[i] = av + bv;
}

extern "C" __global__ void eos_looped_vec_scale_add(float* dst, const float* src, float alpha, int n) {
    if (dst == 0 || src == 0 || n <= 0) return;
    if ((n & 3) == 0 && ((uintptr_t)dst & 15) == 0 && ((uintptr_t)src & 15) == 0) {
        float4* dst4 = reinterpret_cast<float4*>(dst);
        const float4* src4 = reinterpret_cast<const float4*>(src);
        int stride = (int)gridDim.x * (int)blockDim.x;
        for (int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x; i < n / 4; i += stride) {
            float4 dv = dst4[i];
            float4 sv = __ldg(src4 + i);
            float4 o = {dv.x + alpha * sv.x, dv.y + alpha * sv.y, dv.z + alpha * sv.z, dv.w + alpha * sv.w};
            dst4[i] = o;
        }
        return;
    }
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= n || dst == 0 || src == 0) return;
    dst[i] += alpha * src[i];
}

extern "C" __global__ void eos_looped_softcap_vec(float* v, int n, float cap) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= n || v == 0 || !(cap > 0.0f)) return;
    v[i] = tanhf(v[i] / cap) * cap;
}

extern "C" __global__ void eos_looped_argmax(const float* logits, int n, int* outTok) {
    __shared__ float vals[256];
    __shared__ int idxs[256];
    int tid = (int)threadIdx.x;
    // Empty lanes must lose even when every real value is negative.
    // Index n breaks ties with a real -infinity in favor of the token.
    float best = -INFINITY;
    int bestIdx = n;
    bool have = false;
    for (int i = tid; i < n; i += 256) {
        float v = (logits != 0) ? logits[i] : 0.0f;
        // The host starts at token zero. A later NaN must not hide a
        // higher score in this lane or in another branch of the tree.
        if (i != 0 && isnan(v)) continue;
        if (!have || v > best || (v == best && i < bestIdx)) {
            best = v;
            bestIdx = i;
            have = true;
        }
    }
    vals[tid] = best;
    idxs[tid] = bestIdx;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float cv = vals[tid + stride];
            int ci = idxs[tid + stride];
            if (cv > vals[tid] || (cv == vals[tid] && ci < idxs[tid])) {
                vals[tid] = cv;
                idxs[tid] = ci;
            }
        }
        __syncthreads();
    }
    if (tid == 0 && outTok != 0) outTok[0] = idxs[0];
}

// ---- Class 2 LoRA training kernels ----
// Layouts: x [batch, inDim], A [rank, inDim], B [outDim, rank],
// dst/dx [batch, outDim or inDim], dA [rank, inDim], dB [outDim, rank].
// Forward and backward kernels accumulate into their outputs (+=) so
// callers can sum gradients over micro-batches in place.
// One block per output element; threads split the reduction and a
// shared-memory tree combines partials (blockDim.x <= 256).

static __device__ __forceinline__ float block_reduce_sum_256(float v, float* partials) {
    partials[threadIdx.x] = v;
    __syncthreads();
    for (int stride = (int)blockDim.x >> 1; stride > 0; stride >>= 1) {
        if ((int)threadIdx.x < stride) partials[threadIdx.x] += partials[threadIdx.x + stride];
        __syncthreads();
    }
    return (threadIdx.x == 0) ? partials[0] : 0.0f;
}

extern "C" __global__ void eos_lora_fwd_batch(const float* x, const float* A, const float* B, float* dst,
                                              int batch, int inDim, int outDim, int rank, float scale) {
    __shared__ float partials[256];
    int b = (int)blockIdx.y;
    int o = (int)blockIdx.x;
    if (x == 0 || A == 0 || B == 0 || dst == 0 || batch <= 0 || inDim <= 0 || outDim <= 0 || rank <= 0) return;
    if (b >= batch || o >= outDim) return;
    const float* xRow = x + (size_t)b * inDim;
    float acc = 0.0f;
    for (int r = (int)threadIdx.x; r < rank; r += (int)blockDim.x) {
        const float* aRow = A + (size_t)r * inDim;
        float h = 0.0f;
        for (int i = 0; i < inDim; i++) h += aRow[i] * xRow[i];
        acc += B[(size_t)o * rank + r] * h;
    }
    float total = block_reduce_sum_256(acc, partials);
    __syncthreads();
    if (threadIdx.x == 0) dst[(size_t)b * outDim + o] += scale * total;
}

extern "C" __global__ void eos_lora_bwd_da(const float* x, const float* dy, const float* B, float* dA,
                                           int batch, int inDim, int outDim, int rank, float scale) {
    __shared__ float partials[256];
    int r = (int)blockIdx.x;
    int i = (int)blockIdx.y;
    if (x == 0 || dy == 0 || B == 0 || dA == 0 || batch <= 0 || inDim <= 0 || outDim <= 0 || rank <= 0) return;
    if (r >= rank || i >= inDim) return;
    float acc = 0.0f;
    for (int b = (int)threadIdx.x; b < batch; b += (int)blockDim.x) {
        float dh = 0.0f;
        for (int o = 0; o < outDim; o++) dh += dy[(size_t)b * outDim + o] * B[(size_t)o * rank + r];
        acc += (scale * dh) * x[(size_t)b * inDim + i];
    }
    float total = block_reduce_sum_256(acc, partials);
    __syncthreads();
    if (threadIdx.x == 0) dA[(size_t)r * inDim + i] += total;
}

extern "C" __global__ void eos_lora_bwd_db(const float* x, const float* dy, const float* A, float* dB,
                                           int batch, int inDim, int outDim, int rank, float scale) {
    __shared__ float partials[256];
    int o = (int)blockIdx.x;
    int r = (int)blockIdx.y;
    if (x == 0 || dy == 0 || A == 0 || dB == 0 || batch <= 0 || inDim <= 0 || outDim <= 0 || rank <= 0) return;
    if (o >= outDim || r >= rank) return;
    const float* aRow = A + (size_t)r * inDim;
    float acc = 0.0f;
    for (int b = (int)threadIdx.x; b < batch; b += (int)blockDim.x) {
        const float* xRow = x + (size_t)b * inDim;
        float h = 0.0f;
        for (int i = 0; i < inDim; i++) h += aRow[i] * xRow[i];
        acc += dy[(size_t)b * outDim + o] * h;
    }
    float total = block_reduce_sum_256(acc, partials);
    __syncthreads();
    if (threadIdx.x == 0) dB[(size_t)o * rank + r] += scale * total;
}

extern "C" __global__ void eos_lora_bwd_dx(const float* dy, const float* A, const float* B, float* dx,
                                           int batch, int inDim, int outDim, int rank, float scale) {
    __shared__ float partials[256];
    int b = (int)blockIdx.y;
    int i = (int)blockIdx.x;
    if (dy == 0 || A == 0 || B == 0 || dx == 0 || batch <= 0 || inDim <= 0 || outDim <= 0 || rank <= 0) return;
    if (b >= batch || i >= inDim) return;
    float acc = 0.0f;
    for (int r = (int)threadIdx.x; r < rank; r += (int)blockDim.x) {
        float dh = 0.0f;
        for (int o = 0; o < outDim; o++) dh += dy[(size_t)b * outDim + o] * B[(size_t)o * rank + r];
        acc += (scale * dh) * A[(size_t)r * inDim + i];
    }
    float total = block_reduce_sum_256(acc, partials);
    __syncthreads();
    if (threadIdx.x == 0) dx[(size_t)b * inDim + i] += total;
}

extern "C" __global__ void eos_adamw_update(float* param, const float* grad, float* m, float* v,
                                            float lr, float beta1, float beta2, float eps, float wd,
                                            float bc1, float bc2, int n) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= n || param == 0 || grad == 0 || m == 0 || v == 0) return;
    float g = grad[i];
    float mi = beta1 * m[i] + (1.0f - beta1) * g;
    float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mi;
    v[i] = vi;
    float c1 = (bc1 > 0.0f) ? bc1 : 1.0f;
    float c2 = (bc2 > 0.0f) ? bc2 : 1.0f;
    float mhat = mi / c1;
    float vhat = vi / c2;
    float denom = sqrtf(vhat) + eps;
    float adapt = (denom > 0.0f) ? mhat / denom : 0.0f;
    param[i] -= lr * (adapt + wd * param[i]);
}

// ---- Transposed Q4/TQ3, rotate transpose, and expert backward kernels ----
// Q4 transposes read the group-64 layout (codes then FP32 scales) and
// accumulate in registers before a four-warp shared reduction, so each
// output column is written once per block instead of via atomics.

static __device__ __forceinline__ float fwht128_warp_shuffle_looped(float v, float* work, int lane) {
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, step);
        v = (lane & step) ? (other - v) : (v + other);
    }
    work[lane] = v;
    __syncthreads();
    int b0 = lane & 31;
    int q = lane >> 5;
    float x0 = work[b0], x1 = work[b0 + 32], x2 = work[b0 + 64], x3 = work[b0 + 96];
    float y0 = (q & 1) ? (x0 - x1) : (x0 + x1);
    float y2 = (q & 1) ? (x2 - x3) : (x2 + x3);
    return (q & 2) ? (y0 - y2) : (y0 + y2);
}

// dst[0..cols-1] += W^T @ x[0..rows-1] for the Q4 group-64 layout.
// Launch grid = (cols/64, tileCount), block = 128 (four warps per block).
extern "C" __global__ void eos_looped_q4_tmatvec(const unsigned char* weight, const float* x, float* dst,
                                                 int rows, int cols) {
    __shared__ float sh0[4][32];
    __shared__ float sh1[4][32];
    int g = (int)blockIdx.x;
    int lane = (int)(threadIdx.x & 31);
    int warp = (int)(threadIdx.x >> 5);
    if (weight == 0 || x == 0 || dst == 0 || rows <= 0 || cols <= 0 || (cols & 63) != 0) return;
    int totalWarps = (int)gridDim.y * 4;
    int warpGlobal = (int)blockIdx.y * 4 + warp;
    float acc0 = 0.0f, acc1 = 0.0f;
    const float* scales = reinterpret_cast<const float*>(weight + (size_t)rows * (cols / 2));
    for (int r = warpGlobal; r < rows; r += totalWarps) {
        unsigned char b = __ldg(weight + (size_t)r * (cols / 2) + g * 32 + lane);
        float xs = __ldg(x + r) * __ldg(scales + (size_t)r * (cols / 64) + g);
        acc0 += ((int)(b & 15) - 8) * xs;
        acc1 += ((int)(b >> 4) - 8) * xs;
    }
    sh0[warp][lane] = acc0;
    sh1[warp][lane] = acc1;
    __syncthreads();
    if (warp == 0) {
        float s0 = sh0[0][lane] + sh0[1][lane] + sh0[2][lane] + sh0[3][lane];
        float s1 = sh1[0][lane] + sh1[1][lane] + sh1[2][lane] + sh1[3][lane];
        atomicAdd(dst + g * 64 + 2 * lane, s0);
        atomicAdd(dst + g * 64 + 2 * lane + 1, s1);
    }
}

// out[slot, :] = W_ids[slot]^T @ (coef[slot] * y[slot, :]) with no atomics.
// Q4 grid.x = cols/64; TQ3 grid.x = cols/128. Block = 128 in both cases.
extern "C" __global__ void eos_resident_expert_tmatvec(const unsigned char* bank, const float* y, float* out,
                                                       const int* ids, const float* centroids, int is_tq3,
                                                       int rows, int cols, int weight_stride, int y_stride,
                                                       const float* coef) {
    __shared__ float sh0[4][32];
    __shared__ float sh1[4][32];
    __shared__ float sh[4][4][32];
    int slot = (int)blockIdx.y;
    int lane = (int)(threadIdx.x & 31);
    int warp = (int)(threadIdx.x >> 5);
    if (bank == 0 || y == 0 || out == 0 || ids == 0 || rows <= 0 || cols <= 0) return;
    const unsigned char* weight = bank + (size_t)ids[slot] * weight_stride;
    const float* ys = y + (size_t)slot * y_stride;
    float cscale = (coef != 0) ? __ldg(coef + slot) : 1.0f;
    if (is_tq3 == 0) {
        if ((cols & 63) != 0) return;
        int g = (int)blockIdx.x;
        const float* scales = reinterpret_cast<const float*>(weight + (size_t)rows * (cols / 2));
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int r = warp; r < rows; r += 4) {
            unsigned char b = __ldg(weight + (size_t)r * (cols / 2) + g * 32 + lane);
            float xs = __ldg(ys + r) * cscale * __ldg(scales + (size_t)r * (cols / 64) + g);
            acc0 += ((int)(b & 15) - 8) * xs;
            acc1 += ((int)(b >> 4) - 8) * xs;
        }
        sh0[warp][lane] = acc0;
        sh1[warp][lane] = acc1;
        __syncthreads();
        if (warp == 0) {
            float s0 = sh0[0][lane] + sh0[1][lane] + sh0[2][lane] + sh0[3][lane];
            float s1 = sh1[0][lane] + sh1[1][lane] + sh1[2][lane] + sh1[3][lane];
            out[(size_t)slot * cols + g * 64 + 2 * lane] = s0;
            out[(size_t)slot * cols + g * 64 + 2 * lane + 1] = s1;
        }
        return;
    }
    if (centroids == 0 || (cols & 127) != 0) return;
    int group = (int)blockIdx.x;
    int groups = cols / 128;
    int rowBytes = cols * 3 / 8;
    const unsigned char* norms = weight + (size_t)rows * rowBytes;
    bool log8 = (is_tq3 == 2);
    float codebook = __ldg(centroids + (lane & 7));
    int bit = lane * 12, shift = bit & 31, word = bit >> 5;
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = warp; r < rows; r += 4) {
        const unsigned char* rowPtr = weight + (size_t)r * rowBytes + (size_t)group * 48;
        unsigned int w0 = 0u, w1 = 0u;
        if ((((size_t)rowPtr) & 3u) != 0) {
            const unsigned char* wp = rowPtr + (size_t)word * 4;
            w0 = (unsigned int)wp[0] | ((unsigned int)wp[1] << 8) | ((unsigned int)wp[2] << 16) | ((unsigned int)wp[3] << 24);
            if (shift > 20) {
                const unsigned char* wp1 = wp + 4;
                w1 = (unsigned int)wp1[0] | ((unsigned int)wp1[1] << 8) | ((unsigned int)wp1[2] << 16) | ((unsigned int)wp1[3] << 24);
            }
        } else {
            const unsigned int* words = reinterpret_cast<const unsigned int*>(rowPtr);
            w0 = __ldg(words + word);
            w1 = shift > 20 ? __ldg(words + word + 1) : 0u;
        }
        unsigned int codes = __funnelshift_r(w0, w1, shift);
        float norm = log8 ? __ldg(centroids + 8 + __ldg(norms + (size_t)r * groups + group))
                          : __ldg(reinterpret_cast<const float*>(norms) + (size_t)r * groups + group);
        float s = __ldg(ys + r) * cscale * norm;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            a[k] += __shfl_sync(0xffffffffu, codebook, (codes >> (3 * k)) & 7) * s;
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; k++) sh[warp][k][lane] = a[k];
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float sumk = sh[0][k][lane] + sh[1][k][lane] + sh[2][k][lane] + sh[3][k][lane];
            out[(size_t)slot * cols + group * 128 + 4 * lane + k] = sumk;
        }
    }
}

// Exact transpose of eos_resident_expert_rotate: rounds run in reverse
// with the signs swapped and the permutation applied as a scatter.
extern "C" __global__ void eos_resident_expert_rotate_t(const float* input, float* output, const int* permutation,
                                                        const float* signs1, const float* signs2, int cols, int rounds) {
    __shared__ float work[128];
    __shared__ float rotated[128];
    int lane = (int)threadIdx.x;
    int base = (int)blockIdx.y * cols + (int)blockIdx.x * 128;
    if (input == 0 || output == 0 || permutation == 0 || signs1 == 0 || signs2 == 0 || cols <= 0 || rounds <= 0) return;
    for (int round = rounds - 1; round >= 0; --round) {
        int index = round * 128 + lane;
        int source = __ldg(permutation + index);
        float v = (round == rounds - 1 ? __ldg(input + base + source) : rotated[source]) * (__ldg(signs2 + index) * 0.08838834764831845f);
        v = fwht128_warp_shuffle_looped(v, work, lane);
        float outv = v * __ldg(signs1 + index);
        if (round == 0) {
            output[base + source] = outv;
        } else {
            rotated[source] = outv;
            __syncthreads();
        }
    }
}

// Gradient of softcap(g, gate_cap) * sigmoid(g) * softcap(u, up_cap),
// matching eos_routed_q4_softcap_swiglu. Grid ((width+127)/128, count).
extern "C" __global__ void eos_routed_q4_softcap_swiglu_bwd(const float* gate_up, const float* d_act, float* d_gate_up,
                                                            int width, float gate_cap, float up_cap) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= width || gate_up == 0 || d_act == 0 || d_gate_up == 0 || width <= 0) return;
    const float* expert = gate_up + (size_t)blockIdx.y * 2 * width;
    float* dexpert = d_gate_up + (size_t)blockIdx.y * 2 * width;
    float g = __ldg(expert + i);
    float u = __ldg(expert + width + i);
    float tg = gate_cap > 0.0f ? tanhf(g / gate_cap) : 0.0f;
    float sg = gate_cap > 0.0f ? tg * gate_cap : g;
    float dsg = gate_cap > 0.0f ? 1.0f - tg * tg : 1.0f;
    float tu = up_cap > 0.0f ? tanhf(u / up_cap) : 0.0f;
    float su = up_cap > 0.0f ? tu * up_cap : u;
    float dsu = up_cap > 0.0f ? 1.0f - tu * tu : 1.0f;
    float sig = sigmoid_f(g);
    float da = __ldg(d_act + (size_t)blockIdx.y * width + i);
    dexpert[i] = da * su * sig * (dsg + sg * (1.0f - sig));
    dexpert[width + i] = da * sg * sig * dsu;
}

// dst[i] = sum over the count rows of length width in src.
extern "C" __global__ void eos_looped_sum_rows(const float* src, float* dst, int width, int count) {
    if (src == 0 || dst == 0 || width <= 0 || count <= 0) return;
    int stride = (int)gridDim.x * (int)blockDim.x;
    for (int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x; i < width; i += stride) {
        float s = 0.0f;
        for (int r = 0; r < count; r++) s += __ldg(src + (size_t)r * width + i);
        dst[i] = s;
    }
}

// dW[slot] = dot(partial[slot, :], dOut) for one block per slot.
extern "C" __global__ void eos_looped_expert_dweights(const float* partial, const float* dOut, float* dW,
                                                      int hidden, int count) {
    __shared__ float red[32];
    int slot = ((int)gridDim.x == 1 && (int)gridDim.y > 1) ? (int)blockIdx.y : (int)blockIdx.x;
    if (partial == 0 || dOut == 0 || dW == 0 || hidden <= 0 || slot >= count) return;
    float acc = 0.0f;
    for (int i = (int)threadIdx.x; i < hidden; i += (int)blockDim.x) {
        acc += __ldg(partial + (size_t)slot * hidden + i) * __ldg(dOut + i);
    }
    float total = block_sum_f(acc, red);
    if ((int)threadIdx.x == 0) dW[slot] = total;
}

extern "C" __global__ void eos_looped_lora_a(const float* x, const void* A, float* tmp, int inDim, int rank, int isBF16) {
    __shared__ float red[32];
    int r = (int)blockIdx.x;
    if (r >= rank || inDim <= 0 || x == 0 || A == 0 || tmp == 0) return;
    const void* arow = (const unsigned char*)A + (isBF16 ? (size_t)r * inDim * 2 : (size_t)r * inDim * 4);
    float s = 0.0f;
    for (int i = (int)threadIdx.x; i < inDim; i += (int)blockDim.x) {
        s += lora_val(arow, i, isBF16) * __ldg(x + i);
    }
    s = block_sum_f(s, red);
    if (threadIdx.x == 0) tmp[r] = s;
}

extern "C" __global__ void eos_looped_lora_b(const float* tmp, const void* B, float* dst, int outDim, int rank, float scale, int isBF16) {
    extern __shared__ float smem[];
    if (rank <= 0 || outDim <= 0 || tmp == 0 || B == 0 || dst == 0) return;
    for (int i = (int)threadIdx.x; i < rank; i += (int)blockDim.x) smem[i] = __ldg(tmp + i);
    __syncthreads();
    int row = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (row < outDim) {
        const void* brow = (const unsigned char*)B + (isBF16 ? (size_t)row * rank * 2 : (size_t)row * rank * 4);
        float s = 0.0f;
        for (int i = 0; i < rank; i++) s += lora_val(brow, i, isBF16) * smem[i];
        dst[row] += scale * s;
    }
}

extern "C" __global__ void eos_looped_argmax_stage1(const float* logits, int n, float* partVals, int* partIdxs) {
    __shared__ float sVal[256];
    __shared__ int sIdx[256];
    if (partVals == 0 || partIdxs == 0) return;
    float bestVal = 0.0f;
    int bestIdx = -1;
    if (logits != 0 && n > 0) {
        int stride = (int)gridDim.x * (int)blockDim.x;
        int start = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
        for (int i = start; i < n; i += stride) {
            float v = __ldg(logits + i);
            // Keep a NaN at token zero, ignore every later NaN.
            if (i != 0 && isnan(v)) continue;
            if (bestIdx < 0 || v > bestVal) {
                bestVal = v;
                bestIdx = i;
            }
        }
    }
    sVal[(int)threadIdx.x] = bestVal;
    sIdx[(int)threadIdx.x] = bestIdx;
    __syncthreads();
    for (int offset = (int)blockDim.x / 2; offset > 0; offset /= 2) {
        if ((int)threadIdx.x < offset) {
            float ov = sVal[(int)threadIdx.x + offset];
            int oi = sIdx[(int)threadIdx.x + offset];
            if (oi >= 0 && (sIdx[(int)threadIdx.x] < 0 || ov > sVal[(int)threadIdx.x] ||
                            (ov == sVal[(int)threadIdx.x] && oi < sIdx[(int)threadIdx.x]))) {
                sVal[(int)threadIdx.x] = ov;
                sIdx[(int)threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if ((int)threadIdx.x == 0) {
        partVals[blockIdx.x] = sVal[0];
        partIdxs[blockIdx.x] = sIdx[0];
    }
}

extern "C" __global__ void eos_looped_argmax_stage2(const float* partVals, const int* partIdxs, int numParts, int* outTok) {
    __shared__ float sVal[256];
    __shared__ int sIdx[256];
    if (outTok == 0) return;
    float bestVal = 0.0f;
    int bestIdx = -1;
    if (partVals != 0 && partIdxs != 0 && numParts > 0) {
        for (int i = (int)threadIdx.x; i < numParts; i += (int)blockDim.x) {
            int idx = __ldg(partIdxs + i);
            if (idx < 0) continue;
            float v = __ldg(partVals + i);
            if (bestIdx < 0 || v > bestVal || (v == bestVal && idx < bestIdx)) {
                bestVal = v;
                bestIdx = idx;
            }
        }
    }
    sVal[(int)threadIdx.x] = bestVal;
    sIdx[(int)threadIdx.x] = bestIdx;
    __syncthreads();
    for (int offset = (int)blockDim.x / 2; offset > 0; offset /= 2) {
        if ((int)threadIdx.x < offset) {
            float ov = sVal[(int)threadIdx.x + offset];
            int oi = sIdx[(int)threadIdx.x + offset];
            if (oi >= 0 && (sIdx[(int)threadIdx.x] < 0 || ov > sVal[(int)threadIdx.x] ||
                            (ov == sVal[(int)threadIdx.x] && oi < sIdx[(int)threadIdx.x]))) {
                sVal[(int)threadIdx.x] = ov;
                sIdx[(int)threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if ((int)threadIdx.x == 0) outTok[0] = (sIdx[0] >= 0) ? sIdx[0] : 0;
}

extern "C" __global__ void eos_looped_memset32(unsigned int* dst, unsigned int val, int words) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < words && dst != 0) dst[i] = val;
}

// Graph-safe variants: token position and per-slot visit counters live on
// device, so a captured graph replays correctly for every subsequent token
// without any host-side mutation between replays. The visit counter is
// incremented by eos_looped_inc_slot_visit immediately after the KV store
// and before attention, so attention for token t reads rings [0, t]
// (bounded by limit = min(visit, maxLen)) including the entry just stored.

extern "C" __global__ void eos_looped_l2clip_scale_dev(float* x, int numHeads, int headDim, float clipThresh,
                                                       const float* perElemScale, const int* posPtr,
                                                       int logFloor, float logFloorAlpha, int sliding) {
    __shared__ float red[32];
    int head = (int)blockIdx.x;
    if (head >= numHeads || headDim <= 0 || x == 0) return;
    float globalScale = 1.0f;
    if (!sliding && logFloor > 0) {
        int pos = (posPtr != 0) ? *posPtr : 0;
        float ratio = (float)(pos + 1) / (float)logFloor;
        if (ratio < 1.0f) ratio = 1.0f;
        globalScale = 1.0f + logFloorAlpha * logf(ratio);
    }
    float* base = x + (size_t)head * headDim;
    const float* pscale = (perElemScale != 0) ? perElemScale + (size_t)head * headDim : (const float*)0;
    float ss = 0.0f;
    for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) {
        if (pscale != 0) base[j] *= pscale[j];
        ss += base[j] * base[j];
    }
    ss = block_sum_f(ss, red);
    float clip = 1.0f;
    if (clipThresh > 0.0f) {
        float sc = clipThresh / (sqrtf(ss) + 1e-6f);
        clip = sc < 1.0f ? sc : 1.0f;
        if (clip < 0.0f) clip = 0.0f;
    }
    float factor = clip * globalScale;
    for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) base[j] *= factor;
}

extern "C" __global__ void eos_looped_kv_store_fp32_dev(const float* k, const float* v, float* kCache, float* vCache,
                                                        int* posCache, int kvDim, int maxLen,
                                                        const int* posPtr, const int* visitPtr) {
    if (maxLen <= 0 || kvDim <= 0 || posPtr == 0 || visitPtr == 0) return;
    int vis = *visitPtr;
    int entryPos = *posPtr;
    int ring = vis % maxLen;
    if (ring < 0) ring += maxLen;
    float* kd = kCache + (size_t)ring * kvDim;
    float* vd = vCache + (size_t)ring * kvDim;
    for (int i = (int)threadIdx.x; i < kvDim; i += (int)blockDim.x) {
        kd[i] = (k != 0) ? k[i] : 0.0f;
        vd[i] = (v != 0) ? v[i] : 0.0f;
    }
    if (threadIdx.x == 0 && posCache != 0) posCache[ring] = entryPos;
}

extern "C" __global__ void eos_looped_kv_store_q4_dev(const float* k, const float* v, unsigned char* kCache, unsigned char* vCache,
                                                      float* kScales, float* vScales, int* posCache,
                                                      int kvDim, int kvHeads, int headDim, int maxLen,
                                                      const int* posPtr, const int* visitPtr) {
    __shared__ float red[32];
    int head = (int)blockIdx.x;
    if (maxLen <= 0 || headDim <= 0 || kvHeads <= 0 || posPtr == 0 || visitPtr == 0) return;
    int vis = *visitPtr;
    int entryPos = *posPtr;
    int ring = vis % maxLen;
    if (ring < 0) ring += maxLen;
    if (head == 0 && threadIdx.x == 0 && posCache != 0) posCache[ring] = entryPos;
    float ks = (k != 0) ? head_absmax_scale(k, head, headDim, red) : 0.0f;
    pack_head_q4(k, kCache, kScales, ring, kvHeads, head, headDim, kvDim, ks);
    float vs = (v != 0) ? head_absmax_scale(v, head, headDim, red) : 0.0f;
    pack_head_q4(v, vCache, vScales, ring, kvHeads, head, headDim, kvDim, vs);
}

extern "C" __global__ void eos_looped_inc_slot_visit(int* visitPtr) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && visitPtr != 0) (*visitPtr)++;
}

extern "C" __global__ void eos_looped_attn_forward_dev(const float* q, const float* rel, const float* relProj,
                                                       const float* sinks, const float* gate,
                                                       const void* kCache, const void* vCache, const float* kScales, const float* vScales,
                                                       const int* posCache, float* attnOut,
                                                       int heads, int kvHeads, int headDim, int dRel, int relExtent,
                                                       const int* posPtr, const int* visitPtr,
                                                       int maxLen, int sliding, int windowEff, int kvFormat,
                                                       float attnScale) {
    extern __shared__ float smem[];
    float* scores = smem;
    float* red = smem + maxLen;
    int head = (int)blockIdx.x;
    if (head >= heads || headDim <= 0 || kvHeads <= 0 || maxLen <= 0 || attnOut == 0) return;
    int pos = (posPtr != 0) ? *posPtr : 0;
    int vis = (visitPtr != 0) ? *visitPtr : 0;
    int limit = (vis < maxLen) ? vis : maxLen;
    if (limit < 0) limit = 0;
    int group = heads / kvHeads;
    if (group <= 0) group = 1;
    int kh = head / group;
    if (kh >= kvHeads) kh = kvHeads - 1;
    if (kh < 0) kh = 0;
    float* out = attnOut + (size_t)head * headDim;
    for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) out[j] = 0.0f;
    const float sentinel = -1.0e30f;
    for (int ring = 0; ring < limit; ring++) {
        int entryPos = (posCache != 0) ? posCache[ring] : -1;
        int dist = pos - entryPos;
        bool valid = entryPos >= 0 && dist >= 0 && !(sliding && windowEff > 0 && dist >= windowEff);
        float score = sentinel;
        if (valid && q != 0 && kCache != 0) {
            float dot = 0.0f;
            for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) {
                dot += q[(size_t)head * headDim + j] * kv_read(kCache, kScales, ring, kvHeads, kvHeads * headDim, kh * headDim + j, kvFormat, kh);
            }
            dot = block_sum_f(dot, red);
            score = dot * attnScale;
            if (rel != 0 && relProj != 0 && dRel > 0 && relExtent > 0 && dist < relExtent) {
                float rd = 0.0f;
                for (int j = (int)threadIdx.x; j < dRel; j += (int)blockDim.x) {
                    rd += rel[(size_t)head * dRel + j] * relProj[(size_t)j * relExtent + dist];
                }
                rd = block_sum_f(rd, red);
                score += rd;
            }
        }
        if (threadIdx.x == 0) scores[ring] = score;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        bool has = false;
        float mx = sentinel;
        if (sinks != 0) {
            mx = sinks[head];
            has = true;
        }
        for (int ring = 0; ring < limit; ring++) {
            if (scores[ring] > sentinel) {
                if (!has || scores[ring] > mx) mx = scores[ring];
                has = true;
            }
        }
        red[0] = has ? mx : 0.0f;
        red[1] = has ? 1.0f : 0.0f;
    }
    __syncthreads();
    if (red[1] == 0.0f) return;
    if (threadIdx.x == 0) {
        float den = 0.0f;
        if (sinks != 0) den += expf(sinks[head] - red[0]);
        for (int ring = 0; ring < limit; ring++) {
            if (scores[ring] > sentinel) den += expf(scores[ring] - red[0]);
        }
        red[2] = den;
    }
    __syncthreads();
    float den = red[2];
    if (!(den > 0.0f) || den != den) return;
    float mx = red[0];
    int kvDim = kvHeads * headDim;
    for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) {
        float acc = 0.0f;
        for (int ring = 0; ring < limit; ring++) {
            if (scores[ring] <= sentinel) continue;
            float w = expf(scores[ring] - mx) / den;
            acc += w * kv_read(vCache, vScales, ring, kvHeads, kvDim, kh * headDim + j, kvFormat, kh);
        }
        float o = acc;
        if (gate != 0) o *= sigmoid_f(gate[(size_t)head * headDim + j]);
        out[j] = o;
    }
}

// Batched dense projections for prefill: blockIdx.y selects the token row
// in xBatch/dstBatch, blockIdx.x and the warp select the output row.
// accum==0 writes sum+bias, accum==1 adds sum+bias into dst. bias may be null.
extern "C" __global__ void eos_looped_q4_mmatvec_add(const unsigned char* weightQ4, const float* xBatch, float* dstBatch,
                                                    const float* bias, int rows, int cols, int accum) {
    int tok = (int)blockIdx.y;
    int row = 4 * (int)blockIdx.x + (int)(threadIdx.x >> 5);
    if (row >= rows || weightQ4 == 0 || xBatch == 0 || dstBatch == 0) return;
    const float* x = xBatch + (size_t)tok * cols;
    float* dst = dstBatch + (size_t)tok * rows;
    float sum = looped_q4_row_dot(weightQ4, row, rows, cols, x);
    if ((threadIdx.x & 31) == 0) {
        float v = sum + (bias != 0 ? bias[row] : 0.0f);
        if (accum == 1) dst[row] += v; else dst[row] = v;
    }
}

extern "C" __global__ void eos_looped_f32_mmatvec_add(const float* weightF32, const float* xBatch, float* dstBatch,
                                                     const float* bias, int rows, int cols, int accum) {
    int tok = (int)blockIdx.y;
    int row = 4 * (int)blockIdx.x + (int)(threadIdx.x >> 5);
    if (row >= rows || weightF32 == 0 || xBatch == 0 || dstBatch == 0) return;
    const float* x = xBatch + (size_t)tok * cols;
    float* dst = dstBatch + (size_t)tok * rows;
    float sum = looped_f32_row_dot(weightF32, row, cols, x);
    if ((threadIdx.x & 31) == 0) {
        float v = sum + (bias != 0 ? bias[row] : 0.0f);
        if (accum == 1) dst[row] += v; else dst[row] = v;
    }
}

// A fixed grid also works in a captured graph. Each block owns a disjoint
// subset of the ring and uses the scalar kernel's 256-thread dot products.
extern "C" __global__ void eos_looped_attn_scores_dev(const float* q, const float* rel, const float* relProj,
                                                       const void* kCache, const float* kScales, const int* posCache,
                                                       float* scores, int kvHeads, int headDim, int dRel, int relExtent,
                                                       const int* posPtr, const int* visitPtr, int maxLen,
                                                       int sliding, int windowEff, int kvFormat, float attnScale) {
    __shared__ float red[32];
    int head = (int)blockIdx.x;
    int kh = min(head / max((int)gridDim.x / kvHeads, 1), kvHeads - 1);
    int limit = min(*visitPtr, maxLen);
    int pos = *posPtr;
    for (int ring = (int)blockIdx.y; ring < limit; ring += (int)gridDim.y) {
        int entryPos = posCache[ring];
        int dist = pos - entryPos;
        bool valid = entryPos >= 0 && dist >= 0 && !(sliding && windowEff > 0 && dist >= windowEff);
        float score = -1.0e30f;
        if (valid) {
            float dot = 0.0f;
            for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) {
                dot += q[(size_t)head * headDim + j] * kv_read(kCache, kScales, ring, kvHeads, kvHeads * headDim, kh * headDim + j, kvFormat, kh);
            }
            score = block_sum_f(dot, red) * attnScale;
            if (rel != 0 && relProj != 0 && dRel > 0 && relExtent > 0 && dist < relExtent) {
                float rd = 0.0f;
                for (int j = (int)threadIdx.x; j < dRel; j += (int)blockDim.x) {
                    rd += rel[(size_t)head * dRel + j] * relProj[(size_t)j * relExtent + dist];
                }
                score += block_sum_f(rd, red);
            }
        }
        if (threadIdx.x == 0) scores[(size_t)head * maxLen + ring] = score;
    }
}

// Keep both sums in physical ring order. Compute exp and division once per
// score in parallel, then broadcast the weights to all value channels.
extern "C" __global__ void eos_looped_attn_values_dev(const float* scores, const float* sinks, const float* gate,
                                                       const void* vCache, const float* vScales, float* attnOut,
                                                       int kvHeads, int headDim, const int* visitPtr, int maxLen, int kvFormat) {
    extern __shared__ float weights[];
    __shared__ float red[32], den;
    int head = (int)blockIdx.x;
    int kh = min(head / max((int)gridDim.x / kvHeads, 1), kvHeads - 1);
    int limit = min(*visitPtr, maxLen);
    const float sentinel = -1.0e30f;
    float* out = attnOut + (size_t)head * headDim;
    for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) out[j] = 0.0f;
    // Fold the peak into the parallel load. The sentinel masks cache rows
    // only, so a sink below it still participates when all rows are masked.
    float peak = sentinel;
    for (int ring = (int)threadIdx.x; ring < limit; ring += (int)blockDim.x) {
        float s = scores[(size_t)head * maxLen + ring];
        weights[ring] = s;
        if (s > peak) peak = s;
    }
    // Padding with zero would shift the softmax for all-negative scores.
    float mx = block_max_f(peak, red, sentinel);
    if (sinks != 0) {
        float sink = sinks[head];
        if (!(mx > sentinel && mx > sink)) mx = sink;
    } else if (!(mx > sentinel)) {
        return;
    }
    for (int ring = (int)threadIdx.x; ring < limit; ring += (int)blockDim.x) {
        float s = weights[ring];
        if (s > sentinel) weights[ring] = expf(s - mx);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        if (sinks != 0) total += expf(sinks[head] - mx);
        for (int ring = 0; ring < limit; ring++) {
            if (weights[ring] > sentinel) total += weights[ring];
        }
        den = total;
    }
    __syncthreads();
    if (!(den > 0.0f)) return;
    for (int ring = (int)threadIdx.x; ring < limit; ring += (int)blockDim.x) {
        if (weights[ring] > sentinel) weights[ring] /= den;
    }
    __syncthreads();
    for (int j = (int)threadIdx.x; j < headDim; j += (int)blockDim.x) {
        float acc = 0.0f;
        // Expose independent value loads while retaining one accumulator
        // and the scalar kernel's physical ring order, including the tail.
        #pragma unroll 4
        for (int ring = 0; ring < limit; ring++) {
            float w = weights[ring];
            if (w <= sentinel) continue;
            acc += w * kv_read(vCache, vScales, ring, kvHeads, kvHeads * headDim, kh * headDim + j, kvFormat, kh);
        }
        if (gate != 0) acc *= sigmoid_f(gate[(size_t)head * headDim + j]);
        out[j] = acc;
    }
}
