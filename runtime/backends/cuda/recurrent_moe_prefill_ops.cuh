// Reproduce the x86 eight-lane FMA accumulation and horizontal sum. The
// scalar mode follows the scalar accumulation order for CPU fallback parity.
static __device__ float recurrentMoE_dot(const float* a, const float* b, int n, int lane, int avx, unsigned int mask) {
    float sum = 0;
    if (avx) {
        for (int i = lane; i < n; i += 8) sum = __fmaf_rn(a[i], b[i], sum);
        sum += __shfl_xor_sync(mask, sum, 4, 8);
        sum += __shfl_xor_sync(mask, sum, 1, 8);
        sum += __shfl_xor_sync(mask, sum, 2, 8);
    } else if (lane == 0) {
        for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    }
    return sum;
}

static __device__ __forceinline__ float residual_rms_from_sum(float sum, int cols, float eps) {
    const int column = threadIdx.x;
    __shared__ float partial[16];
    __shared__ float scale;
    #pragma unroll
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if ((column & 31) == 0) partial[column >> 5] = sum;
    __syncthreads();
    if (column == 0) {
        const int warps = blockDim.x >> 5;
        double squares = 0.0;
        for (int w = 0; w < warps; ++w) squares += (double)partial[w];
        scale = (float)(1.0 / sqrt(squares / (double)cols + (double)eps));
    }
    __syncthreads();
    return scale;
}

static __device__ __forceinline__ float residual_rms_scale(const float* __restrict__ stream, int cols, float eps) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = stream[i];
        sum = __fmaf_rn(v, v, sum);
    }
    return residual_rms_from_sum(sum, cols, eps);
}

extern "C" __global__ void eos_rmoe_residual_norm(const float* source, float* streams, const float* norm, int cols, float eps) {
    const int column = threadIdx.x;
    const int offset = (blockIdx.y * gridDim.x + blockIdx.x) * cols;
    const float* src = source + offset;
    float* stream = streams + offset;
    const float* weight = norm + blockIdx.x * cols;
    const float scale = residual_rms_scale(src, cols, eps);
    for (int i = column; i < cols; i += blockDim.x) stream[i] = (src[i] * scale) * weight[i];
}

extern "C" __global__ void eos_rmoe_residual_activation(float* low, int elements, float invStreams) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const float value = low[i] * invStreams;
    low[i] = value * sigmoid(value);
}

extern "C" __global__ void eos_rmoe_residual_combine(const float* normed, const float* gates,
        float* mixed, int cols, int streams, float invStreams) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    const int token = blockIdx.y;
    float sum = 0;
    for (int i = 0; i < streams; ++i) {
        const int index = (token * streams + i) * cols + col;
        sum += sigmoid(gates[index]) * normed[index];
    }
    mixed[token * cols + col] = sum * invStreams;
}

extern "C" __global__ void eos_rmoe_residual_inject_weights(const float* normed, const float* weight,
        float* output, int cols, int streams, float invStreams, int avx) {
    const int stream = blockIdx.x * 4 + threadIdx.x / 8;
    const int token = blockIdx.y;
    const int lane = threadIdx.x & 7;
    // Padded groups still participate in the warp shuffle.
    const int row = stream < streams ? stream : 0;
    const float score = recurrentMoE_dot(normed + token * cols, weight + row * cols, cols, lane, avx, 0xffffffffu);
    if (lane == 0 && stream < streams) output[token * streams + stream] = 2 * sigmoid(score * invStreams);
}

// Tiled prefill injection gates: 1 CTA = 1 stream x 32 tokens (256 threads = 32 sub-warps of 8 lanes).
// Cooperatively stages weight in 1024-float tiles (1 float4/thread -> 32x fewer global weight reads!)
// while preserving exact 8-lane AVX FMA accumulation order.
extern "C" __global__ void eos_rmoe_residual_inject_weights_tiled(const float* __restrict__ normed,
        const float* __restrict__ weight, float* __restrict__ output, int cols, int streams, int tokens, float invStreams) {
    constexpr int tile = 1024;
    __shared__ __align__(16) float wSmem[tile];
    const int stream = blockIdx.x;
    const int tid = threadIdx.x;
    const int tok = blockIdx.y * 32 + (tid >> 3);
    const int lane = tid & 7;
    const bool active = tok < tokens;
    const float* wRow = weight + (size_t)stream * cols;
    const float* xRow = active ? (normed + (size_t)tok * cols) : nullptr;
    float score = 0.0f;
    for (int first = 0; first < cols; first += tile) {
        const int off = first + tid * 4;
        if (off + 3 < cols) {
            *reinterpret_cast<float4*>(wSmem + tid * 4) = __ldg(reinterpret_cast<const float4*>(wRow + off));
        } else {
            for (int j = 0; j < 4; ++j) {
                wSmem[tid * 4 + j] = (off + j < cols) ? wRow[off + j] : 0.0f;
            }
        }
        __syncthreads();
        if (active) {
            const int limit = min(tile, cols - first);
            const float* xp = xRow + first;
            #pragma unroll 8
            for (int i = 0; i < limit; i += 8) {
                score = __fmaf_rn(__ldg(xp + i + lane), wSmem[i + lane], score);
            }
        }
        __syncthreads();
    }
    if (active) {
        const unsigned int mask = 0xffu << (tid & 24);
        score += __shfl_xor_sync(mask, score, 4, 8);
        score += __shfl_xor_sync(mask, score, 1, 8);
        score += __shfl_xor_sync(mask, score, 2, 8);
        if (lane == 0) output[(size_t)tok * streams + stream] = 2.0f * sigmoid(score * invStreams);
    }
}

// Vectorized float2 + register-cached RMSNorm + group-64 int8 quantizer:
// For cols == 2048 (128 threads = 4 warps, 8 float2/thread), caches all 16 floats in
// registers during pass 1 so pass 2 does ZERO global re-reads of src/stream and uses
// coalesced LDG.64 / STG.64 / STG.16 instructions. Bit-for-bit identical between
// decode_norm and add_norm.
static __device__ __forceinline__ void residual_quantize_group_pair(
        float a, float b, float* normed, signed char* quantized, float* scales, int group, int i, int lane) {
    *reinterpret_cast<float2*>(normed + i) = make_float2(a, b);
    float largest = fmaxf(fabsf(a), fabsf(b));
    #pragma unroll
    for (int delta = 16; delta > 0; delta /= 2) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, delta));
    const float scale = __fdiv_rn(largest, 127.0f);
    const float inverse = scale == 0.0f ? 0.0f : __fdiv_rn(1.0f, scale);
    if (lane == 0) scales[group] = scale;
    const unsigned char c0 = (unsigned char)activation_code(a, inverse);
    const unsigned char c1 = (unsigned char)activation_code(b, inverse);
    *reinterpret_cast<unsigned short*>(quantized + i) = (unsigned short)c0 | ((unsigned short)c1 << 8);
}

static __device__ __forceinline__ void residual_norm_quantize(const float* __restrict__ src, float* __restrict__ normed,
        const float* __restrict__ weight, signed char* __restrict__ quantized, float* __restrict__ scales, int cols, float rms) {
    const int lane = threadIdx.x & 31;
    for (int group = threadIdx.x >> 5; group < cols / 64; group += blockDim.x >> 5) {
        const int i = group * 64 + 2 * lane;
        const float2 sv = __ldg(reinterpret_cast<const float2*>(src + i));
        const float2 wv = __ldg(reinterpret_cast<const float2*>(weight + i));
        residual_quantize_group_pair((sv.x * rms) * wv.x, (sv.y * rms) * wv.y, normed, quantized, scales, group, i, lane);
    }
}

// The next projection consumes the codes and uses the FP32 values for its injection gates.
extern "C" __global__ void eos_rmoe_residual_decode_norm(const float* __restrict__ input, float* __restrict__ normed,
        const float* __restrict__ norm, signed char* __restrict__ quantized, float* __restrict__ scales, int cols, float eps) {
    const int first = (blockIdx.y * gridDim.x + blockIdx.x) * cols;
    const float* src = input + first;
    const float* weight = norm + blockIdx.x * cols;
    float* outNorm = normed + first;
    signed char* outQ = quantized + first;
    float* outS = scales + first / 64;
    if (cols == 2048 && blockDim.x == 512) {
        const int warp = threadIdx.x >> 5; // 0..15
        const int lane = threadIdx.x & 31;
        const int i0 = warp * 64 + 2 * lane;
        const int i1 = (warp + 16) * 64 + 2 * lane;
        const float2 v0 = __ldg(reinterpret_cast<const float2*>(src + i0));
        const float2 v1 = __ldg(reinterpret_cast<const float2*>(src + i1));
        const float2 w0 = __ldg(reinterpret_cast<const float2*>(weight + i0));
        const float2 w1 = __ldg(reinterpret_cast<const float2*>(weight + i1));
        float sum = __fmaf_rn(v0.x, v0.x, 0.0f);
        sum = __fmaf_rn(v0.y, v0.y, sum);
        sum = __fmaf_rn(v1.x, v1.x, sum);
        sum = __fmaf_rn(v1.y, v1.y, sum);
        const float rms = residual_rms_from_sum(sum, cols, eps);
        residual_quantize_group_pair((v0.x * rms) * w0.x, (v0.y * rms) * w0.y, outNorm, outQ, outS, warp, i0, lane);
        residual_quantize_group_pair((v1.x * rms) * w1.x, (v1.y * rms) * w1.y, outNorm, outQ, outS, warp + 16, i1, lane);
        return;
    }
    if (cols == 2048 && blockDim.x == 128) {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        float2 vals[8];
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = (k * 4 + warp) * 64 + 2 * lane;
            const float2 v = __ldg(reinterpret_cast<const float2*>(src + i));
            vals[k] = v;
            sum = __fmaf_rn(v.x, v.x, sum);
            sum = __fmaf_rn(v.y, v.y, sum);
        }
        const float rms = residual_rms_from_sum(sum, cols, eps);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int group = k * 4 + warp;
            const int i = group * 64 + 2 * lane;
            const float2 w = __ldg(reinterpret_cast<const float2*>(weight + i));
            residual_quantize_group_pair((vals[k].x * rms) * w.x, (vals[k].y * rms) * w.y, outNorm, outQ, outS, group, i, lane);
        }
        return;
    }
    const float rms = residual_rms_scale(src, cols, eps);
    residual_norm_quantize(src, outNorm, weight, outQ, outS, cols, rms);
}

extern "C" __global__ void eos_rmoe_residual_add_norm(float* __restrict__ streams, const float* __restrict__ update,
        const float* __restrict__ injection, const float* __restrict__ norm, float* __restrict__ normed,
        signed char* __restrict__ quantized, float* __restrict__ scales, int cols, float eps) {
    const int index = blockIdx.y * gridDim.x + blockIdx.x;
    const int first = index * cols;
    float* stream = streams + first;
    const float* delta = update + blockIdx.y * cols;
    const float* weight = norm + blockIdx.x * cols;
    float* outNorm = normed + first;
    signed char* outQ = quantized + first;
    float* outS = scales + first / 64;
    const float gate = injection[index];
    if (cols == 2048 && blockDim.x == 512) {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int i0 = warp * 64 + 2 * lane;
        const int i1 = (warp + 16) * 64 + 2 * lane;
        const float2 s0 = *reinterpret_cast<const float2*>(stream + i0);
        const float2 s1 = *reinterpret_cast<const float2*>(stream + i1);
        const float2 d0 = __ldg(reinterpret_cast<const float2*>(delta + i0));
        const float2 d1 = __ldg(reinterpret_cast<const float2*>(delta + i1));
        const float2 w0 = __ldg(reinterpret_cast<const float2*>(weight + i0));
        const float2 w1 = __ldg(reinterpret_cast<const float2*>(weight + i1));
        const float2 v0 = make_float2(__fmaf_rn(d0.x, gate, s0.x), __fmaf_rn(d0.y, gate, s0.y));
        const float2 v1 = make_float2(__fmaf_rn(d1.x, gate, s1.x), __fmaf_rn(d1.y, gate, s1.y));
        *reinterpret_cast<float2*>(stream + i0) = v0;
        *reinterpret_cast<float2*>(stream + i1) = v1;
        float sum = __fmaf_rn(v0.x, v0.x, 0.0f);
        sum = __fmaf_rn(v0.y, v0.y, sum);
        sum = __fmaf_rn(v1.x, v1.x, sum);
        sum = __fmaf_rn(v1.y, v1.y, sum);
        const float rms = residual_rms_from_sum(sum, cols, eps);
        residual_quantize_group_pair((v0.x * rms) * w0.x, (v0.y * rms) * w0.y, outNorm, outQ, outS, warp, i0, lane);
        residual_quantize_group_pair((v1.x * rms) * w1.x, (v1.y * rms) * w1.y, outNorm, outQ, outS, warp + 16, i1, lane);
        return;
    }
    if (cols == 2048 && blockDim.x == 128) {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        float2 vals[8];
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = (k * 4 + warp) * 64 + 2 * lane;
            const float2 s = *reinterpret_cast<const float2*>(stream + i);
            const float2 d = __ldg(reinterpret_cast<const float2*>(delta + i));
            const float2 v = make_float2(__fmaf_rn(d.x, gate, s.x), __fmaf_rn(d.y, gate, s.y));
            *reinterpret_cast<float2*>(stream + i) = v;
            vals[k] = v;
            sum = __fmaf_rn(v.x, v.x, sum);
            sum = __fmaf_rn(v.y, v.y, sum);
        }
        const float rms = residual_rms_from_sum(sum, cols, eps);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int group = k * 4 + warp;
            const int i = group * 64 + 2 * lane;
            const float2 w = __ldg(reinterpret_cast<const float2*>(weight + i));
            residual_quantize_group_pair((vals[k].x * rms) * w.x, (vals[k].y * rms) * w.y, outNorm, outQ, outS, group, i, lane);
        }
        return;
    }
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = __fmaf_rn(delta[i], gate, stream[i]);
        stream[i] = v;
        sum = __fmaf_rn(v, v, sum);
    }
    const float rms = residual_rms_from_sum(sum, cols, eps);
    residual_norm_quantize(stream, outNorm, weight, outQ, outS, cols, rms);
}

// Cooperative float4 exact-order injection gate (tile=1024 -> 4x fewer barriers,
// 4x fewer load instructions, full 8-warp memory-level parallelism, exact AVX order).
static __device__ void residual_cooperative_gate(const float* __restrict__ input, const float* __restrict__ weight,
        float* work, float* __restrict__ gate, int cols) {
    constexpr int tile = 1024;
    float* weights = work + tile;
    const int tid = threadIdx.x;
    const int lane = tid & 7;
    float score = 0.0f;
    for (int first = 0; first < cols; first += tile) {
        const int off = first + tid * 4;
        if (off + 3 < cols) {
            *reinterpret_cast<float4*>(work + tid * 4) = __ldg(reinterpret_cast<const float4*>(input + off));
            *reinterpret_cast<float4*>(weights + tid * 4) = __ldg(reinterpret_cast<const float4*>(weight + off));
        } else {
            for (int j = 0; j < 4; ++j) {
                const int idx = off + j;
                work[tid * 4 + j] = idx < cols ? input[idx] : 0.0f;
                weights[tid * 4 + j] = idx < cols ? weight[idx] : 0.0f;
            }
        }
        __syncthreads();
        if (tid < 8) {
            const int limit = min(tile, cols - first);
            #pragma unroll 8
            for (int i = 0; i < limit; i += 8)
                score = __fmaf_rn(work[i + lane], weights[i + lane], score);
        }
        __syncthreads();
    }
    if (tid < 8) {
        score += __shfl_xor_sync(0xffu, score, 4, 8);
        score += __shfl_xor_sync(0xffu, score, 1, 8);
        score += __shfl_xor_sync(0xffu, score, 2, 8);
        if (lane == 0) *gate = 2.0f * sigmoid(score * 0.25f);
    }
}

// Vectorized float4 residual injection add (4x fewer memory transactions).
extern "C" __global__ void eos_rmoe_residual_add(float* __restrict__ streams, const float* __restrict__ update,
        const float* __restrict__ injection, int hidden, int streamsWidth) {
    const int vecIdx = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = vecIdx * 4;
    if (i >= streamsWidth) return;
    const int token = blockIdx.y;
    const int stream = i / hidden;
    const int col = i % hidden;
    const float gate = injection[token * (streamsWidth / hidden) + stream];
    if ((hidden & 3) == 0 && i + 3 < streamsWidth) {
        float4* dst = reinterpret_cast<float4*>(streams + (size_t)token * streamsWidth + i);
        const float4 cur = *dst;
        const float4 upd = __ldg(reinterpret_cast<const float4*>(update + (size_t)token * hidden + col));
        *dst = make_float4(__fmaf_rn(upd.x, gate, cur.x), __fmaf_rn(upd.y, gate, cur.y),
                           __fmaf_rn(upd.z, gate, cur.z), __fmaf_rn(upd.w, gate, cur.w));
    } else {
        for (int j = 0; j < 4 && i + j < streamsWidth; ++j) {
            const int idx = i + j;
            streams[token * streamsWidth + idx] +=
                update[token * hidden + idx % hidden] * injection[token * (streamsWidth / hidden) + idx / hidden];
        }
    }
}

extern "C" __global__ void eos_rmoe_residual_seed(const float* embeddings, float* streams, int hidden, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = blockIdx.y;
    if (i < width) streams[token * width + i] = embeddings[token * hidden + i % hidden];
}

// Unified 256-thread float4 parallel injection gate: zero dynamic smem,
// 100% bit-identical across tokens=1..8, preloads 2 float4s for vecCols==2048.
template <int Tokens>
static __device__ __forceinline__ void residual_fast_gate(const float* __restrict__ normed,
        const float* __restrict__ weight, float* smem, float* __restrict__ injection,
        int cols, int stream) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int vecCols = cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    const float4* x4 = reinterpret_cast<const float4*>(normed);
    float s[Tokens] = {};
    if (vecCols == 2048) {
        #pragma unroll 2
        for (int i = tid; i < 2048; i += 512) {
            const float4 wa = __ldg(w4 + i);
            const float4 wb = __ldg(w4 + i + 256);
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const float4 xa = __ldg(x4 + (size_t)t * 2048 + i);
                const float4 xb = __ldg(x4 + (size_t)t * 2048 + i + 256);
                s[t] = __fmaf_rn(xa.x, wa.x, s[t]); s[t] = __fmaf_rn(xa.y, wa.y, s[t]);
                s[t] = __fmaf_rn(xa.z, wa.z, s[t]); s[t] = __fmaf_rn(xa.w, wa.w, s[t]);
                s[t] = __fmaf_rn(xb.x, wb.x, s[t]); s[t] = __fmaf_rn(xb.y, wb.y, s[t]);
                s[t] = __fmaf_rn(xb.z, wb.z, s[t]); s[t] = __fmaf_rn(xb.w, wb.w, s[t]);
            }
        }
    } else {
        for (int i = tid; i < vecCols; i += 256) {
            const float4 w = __ldg(w4 + i);
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const float4 x = __ldg(x4 + (size_t)t * vecCols + i);
                s[t] = __fmaf_rn(x.x, w.x, s[t]); s[t] = __fmaf_rn(x.y, w.y, s[t]);
                s[t] = __fmaf_rn(x.z, w.z, s[t]); s[t] = __fmaf_rn(x.w, w.w, s[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s[t] += __shfl_down_sync(0xffffffffu, s[t], off);
        if (lane == 0) smem[t * 8 + warp] = s[t];
    }
    __syncthreads();
    if (tid < Tokens) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[tid * 8 + w];
        injection[tid * 4 + stream] = 2.0f * sigmoid(tot * 0.25f);
    }
}

static __device__ __forceinline__ void residual_fast_gate_generic(const float* __restrict__ normed,
        const float* __restrict__ weight, float* smem, float* __restrict__ injection,
        int cols, int tokens, int stream) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int vecCols = cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    const float4* x4 = reinterpret_cast<const float4*>(normed);
    float s[8] = {};
    if (vecCols == 2048) {
        for (int i = tid; i < 2048; i += 512) {
            const float4 wa = __ldg(w4 + i);
            const float4 wb = __ldg(w4 + i + 256);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t >= tokens) continue;
                const float4 xa = __ldg(x4 + (size_t)t * 2048 + i);
                const float4 xb = __ldg(x4 + (size_t)t * 2048 + i + 256);
                s[t] = __fmaf_rn(xa.x, wa.x, s[t]); s[t] = __fmaf_rn(xa.y, wa.y, s[t]);
                s[t] = __fmaf_rn(xa.z, wa.z, s[t]); s[t] = __fmaf_rn(xa.w, wa.w, s[t]);
                s[t] = __fmaf_rn(xb.x, wb.x, s[t]); s[t] = __fmaf_rn(xb.y, wb.y, s[t]);
                s[t] = __fmaf_rn(xb.z, wb.z, s[t]); s[t] = __fmaf_rn(xb.w, wb.w, s[t]);
            }
        }
    } else {
        for (int i = tid; i < vecCols; i += 256) {
            const float4 w = __ldg(w4 + i);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t >= tokens) continue;
                const float4 x = __ldg(x4 + (size_t)t * vecCols + i);
                s[t] = __fmaf_rn(x.x, w.x, s[t]); s[t] = __fmaf_rn(x.y, w.y, s[t]);
                s[t] = __fmaf_rn(x.z, w.z, s[t]); s[t] = __fmaf_rn(x.w, w.w, s[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= tokens) continue;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s[t] += __shfl_down_sync(0xffffffffu, s[t], off);
        if (lane == 0) smem[t * 8 + warp] = s[t];
    }
    __syncthreads();
    if (tid < tokens) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[tid * 8 + w];
        injection[tid * 4 + stream] = 2.0f * sigmoid(tot * 0.25f);
    }
}

// Unified 32-subwarp parallel residual down-projection: zero dynamic smem,
// 4-group preloaded weight MLP for cols==8192, bit-identical across tokens=1..8.
template <int Tokens>
static __device__ __forceinline__ void residual_down_subwarp(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ quantized, const float* __restrict__ inputScales,
        float* smem, float* __restrict__ low, int row, int rank, int cols) {
    const int tid = threadIdx.x;
    const int subLane = tid & 7;
    const int subWarp = tid >> 3; // 0..31
    const int groups = cols / 64;
    const int tokStride = cols / 4;
    const unsigned int* weight = reinterpret_cast<const unsigned int*>(packed) + (size_t)row * (cols / 8);
    const float* scales = reinterpret_cast<const float*>(packed + (size_t)rank * (cols / 2)) + (size_t)row * groups;
    const int* xBase = reinterpret_cast<const int*>(quantized);
    float sum[Tokens] = {};
    if (groups == 128) {
        unsigned int w[4];
        float ws[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int g = subWarp + k * 32;
            w[k] = __ldg(weight + g * 8 + subLane);
            ws[k] = (subLane == 0) ? __ldg(scales + g) : 0.0f;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int g = subWarp + k * 32;
            const int lo = signed_q4x4(w[k]);
            const int hi = signed_q4x4(w[k] >> 16);
            const int off = g * 16 + subLane * 2;
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const int2 xv = __ldg(reinterpret_cast<const int2*>(xBase + (size_t)t * tokStride + off));
                int d = __dp4a(hi, xv.y, __dp4a(lo, xv.x, 0));
                d += __shfl_xor_sync(0xffffffffu, d, 4, 8);
                d += __shfl_xor_sync(0xffffffffu, d, 2, 8);
                d += __shfl_xor_sync(0xffffffffu, d, 1, 8);
                if (subLane == 0) {
                    sum[t] = __fmaf_rn((float)d, ws[k] * __ldg(inputScales + (size_t)t * 128 + g), sum[t]);
                }
            }
        }
    } else {
        for (int g = subWarp; g < groups; g += 32) {
            const unsigned int word = __ldg(weight + g * 8 + subLane);
            const int lo = signed_q4x4(word);
            const int hi = signed_q4x4(word >> 16);
            const int off = g * 16 + subLane * 2;
            const float ws = (subLane == 0) ? __ldg(scales + g) : 0.0f;
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const int2 xv = __ldg(reinterpret_cast<const int2*>(xBase + (size_t)t * tokStride + off));
                int d = __dp4a(hi, xv.y, __dp4a(lo, xv.x, 0));
                d += __shfl_xor_sync(0xffffffffu, d, 4, 8);
                d += __shfl_xor_sync(0xffffffffu, d, 2, 8);
                d += __shfl_xor_sync(0xffffffffu, d, 1, 8);
                if (subLane == 0) {
                    sum[t] = __fmaf_rn((float)d, ws * __ldg(inputScales + (size_t)t * groups + g), sum[t]);
                }
            }
        }
    }
    if (subLane == 0) {
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) smem[t * 32 + subWarp] = sum[t];
    }
    __syncthreads();
    if (tid < 32) {
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float v = smem[t * 32 + tid];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (tid == 0) {
                const float a = v * 0.25f;
                low[(size_t)t * rank + row] = a * sigmoid(a);
            }
        }
    }
}

static __device__ __forceinline__ void residual_down_subwarp_generic(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ quantized, const float* __restrict__ inputScales,
        float* smem, float* __restrict__ low, int row, int rank, int cols, int tokens) {
    const int tid = threadIdx.x;
    const int subLane = tid & 7;
    const int subWarp = tid >> 3;
    const int groups = cols / 64;
    const int tokStride = cols / 4;
    const unsigned int* weight = reinterpret_cast<const unsigned int*>(packed) + (size_t)row * (cols / 8);
    const float* scales = reinterpret_cast<const float*>(packed + (size_t)rank * (cols / 2)) + (size_t)row * groups;
    const int* xBase = reinterpret_cast<const int*>(quantized);
    float sum[8] = {};
    for (int g = subWarp; g < groups; g += 32) {
        const unsigned int word = __ldg(weight + g * 8 + subLane);
        const int lo = signed_q4x4(word);
        const int hi = signed_q4x4(word >> 16);
        const int off = g * 16 + subLane * 2;
        const float ws = (subLane == 0) ? __ldg(scales + g) : 0.0f;
        for (int t = 0; t < tokens; ++t) {
            const int2 xv = __ldg(reinterpret_cast<const int2*>(xBase + (size_t)t * tokStride + off));
            int d = __dp4a(hi, xv.y, __dp4a(lo, xv.x, 0));
            d += __shfl_xor_sync(0xffffffffu, d, 4, 8);
            d += __shfl_xor_sync(0xffffffffu, d, 2, 8);
            d += __shfl_xor_sync(0xffffffffu, d, 1, 8);
            if (subLane == 0) {
                sum[t] = __fmaf_rn((float)d, ws * __ldg(inputScales + (size_t)t * groups + g), sum[t]);
            }
        }
    }
    if (subLane == 0) {
        for (int t = 0; t < tokens; ++t) smem[t * 32 + subWarp] = sum[t];
    }
    __syncthreads();
    if (tid < 32) {
        for (int t = 0; t < tokens; ++t) {
            float v = smem[t * 32 + tid];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (tid == 0) {
                const float a = v * 0.25f;
                low[(size_t)t * rank + row] = a * sigmoid(a);
            }
        }
    }
}

extern "C" __global__ void eos_rmoe_residual_decode_down(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ quantized, const float* __restrict__ inputScales, const float* __restrict__ normed,
        const float* __restrict__ inject, float* __restrict__ low, float* __restrict__ injection, int rank, int cols) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    if (inject != nullptr) {
        if (blockIdx.x < 4) {
            const int stream = blockIdx.x;
            residual_fast_gate<1>(normed, inject + (size_t)stream * cols, smem, injection, cols, stream);
            return;
        }
        row = blockIdx.x - 4;
    }
    residual_down_subwarp<1>(packed, quantized, inputScales, smem, low, row, rank, cols);
}

extern "C" __global__ void eos_rmoe_residual_pair_down(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ quantized, const float* __restrict__ inputScales,
        const float* __restrict__ normed, const float* __restrict__ inject,
        float* __restrict__ low, float* __restrict__ injection, int rank, int cols) {
    __shared__ float smem[64];
    int row = blockIdx.x;
    if (inject != nullptr) {
        if (blockIdx.x < 4) {
            const int stream = blockIdx.x;
            residual_fast_gate<2>(normed, inject + (size_t)stream * cols, smem, injection, cols, stream);
            return;
        }
        row = blockIdx.x - 4;
    }
    residual_down_subwarp<2>(packed, quantized, inputScales, smem, low, row, rank, cols);
}

extern "C" __global__ void eos_rmoe_residual_short_down(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ quantized, const float* __restrict__ inputScales, const float* __restrict__ normed,
        const float* __restrict__ inject, float* __restrict__ low, float* __restrict__ injection, int rank, int cols, int tokens) {
    __shared__ float smem[8 * 32];
    int row = blockIdx.x;
    if (inject != nullptr) {
        if (blockIdx.x < 4) {
            const int stream = blockIdx.x;
            if (tokens == 2) {
                residual_fast_gate<2>(normed, inject + (size_t)stream * cols, smem, injection, cols, stream);
            } else if (tokens == 3) {
                residual_fast_gate<3>(normed, inject + (size_t)stream * cols, smem, injection, cols, stream);
            } else if (tokens == 4) {
                residual_fast_gate<4>(normed, inject + (size_t)stream * cols, smem, injection, cols, stream);
            } else {
                residual_fast_gate_generic(normed, inject + (size_t)stream * cols, smem, injection, cols, tokens, stream);
            }
            return;
        }
        row = blockIdx.x - 4;
    }
    if (tokens == 2) {
        residual_down_subwarp<2>(packed, quantized, inputScales, smem, low, row, rank, cols);
    } else if (tokens == 3) {
        residual_down_subwarp<3>(packed, quantized, inputScales, smem, low, row, rank, cols);
    } else if (tokens == 4) {
        residual_down_subwarp<4>(packed, quantized, inputScales, smem, low, row, rank, cols);
    } else {
        residual_down_subwarp_generic(packed, quantized, inputScales, smem, low, row, rank, cols, tokens);
    }
}

// 8-warp split-K m16n8k32 INT8 Tensor Core residual down-projection for cols==8192 (groups==128):
// 1 CTA = 256 threads (8 warps) = 16 rank rows x <=8 tokens. Warp w computes sub-warps
// w, w+16, w+8, w+24 (4 groups each, stride 32) and pre-reduces Levels 1-2 in registers so
// Warp 0 finishes Levels 3-5 in bit-exact order matching residual_down_subwarp!
static __device__ __forceinline__ void residual_down_tc8_8192(
        const unsigned char* __restrict__ packed, const signed char* __restrict__ quantized,
        const float* __restrict__ inputScales, float4* smem, float* __restrict__ low,
        int firstRow, int rank, int tokens) {
    const int warp = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;
    const int laneRow = lane >> 2;
    const int laneCol = lane & 3;
    const int r0 = firstRow + laneRow;
    const int r1 = r0 + 8;
    const int t0 = laneCol * 2;
    const int t1 = t0 + 1;
    constexpr int groups = 128;
    constexpr int rowWords = 1024;       // 8192 / 8
    constexpr int colWords = 2048;       // 8192 / 4
    const unsigned int* packedU32 = reinterpret_cast<const unsigned int*>(packed);
    const float* scales = reinterpret_cast<const float*>(packed + (size_t)rank * 4096);
    const int* inputI32 = reinterpret_cast<const int*>(quantized);

    const bool validR0 = r0 < rank;
    const bool validR1 = r1 < rank;
    const bool validB = laneRow < tokens;
    const bool validT0 = t0 < tokens;
    const bool validT1 = t1 < tokens;

    const unsigned int* w0Base = validR0 ? (packedU32 + (size_t)r0 * rowWords + laneCol * 2) : nullptr;
    const unsigned int* w1Base = validR1 ? (packedU32 + (size_t)r1 * rowWords + laneCol * 2) : nullptr;
    const float* ws0Base = validR0 ? (scales + (size_t)r0 * groups) : nullptr;
    const float* ws1Base = validR1 ? (scales + (size_t)r1 * groups) : nullptr;
    const int* xBase = validB ? (inputI32 + (size_t)laneRow * colWords + laneCol * 4) : nullptr;
    const float* is0Base = validT0 ? (inputScales + (size_t)t0 * groups) : nullptr;
    const float* is1Base = validT1 ? (inputScales + (size_t)t1 * groups) : nullptr;

    auto evalSubWarp = [&](int sw) -> float4 {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        // Preload 2 groups at a time (sw, sw+32) then (sw+64, sw+96) for high MLP at low reg count.
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int g0 = sw + pair * 64;
            const int g1 = g0 + 32;
            const uint2 w0a = validR0 ? __ldg(reinterpret_cast<const uint2*>(w0Base + g0 * 8)) : make_uint2(0x88888888u, 0x88888888u);
            const uint2 w1a = validR1 ? __ldg(reinterpret_cast<const uint2*>(w1Base + g0 * 8)) : make_uint2(0x88888888u, 0x88888888u);
            const uint2 w0b = validR0 ? __ldg(reinterpret_cast<const uint2*>(w0Base + g1 * 8)) : make_uint2(0x88888888u, 0x88888888u);
            const uint2 w1b = validR1 ? __ldg(reinterpret_cast<const uint2*>(w1Base + g1 * 8)) : make_uint2(0x88888888u, 0x88888888u);
            const int4 vxa = validB ? __ldg(reinterpret_cast<const int4*>(xBase + g0 * 16)) : make_int4(0, 0, 0, 0);
            const int4 vxb = validB ? __ldg(reinterpret_cast<const int4*>(xBase + g1 * 16)) : make_int4(0, 0, 0, 0);
            const float ws0a = validR0 ? __ldg(ws0Base + g0) : 0.0f;
            const float ws1a = validR1 ? __ldg(ws1Base + g0) : 0.0f;
            const float ws0b = validR0 ? __ldg(ws0Base + g1) : 0.0f;
            const float ws1b = validR1 ? __ldg(ws1Base + g1) : 0.0f;
            const float is0a = validT0 ? __ldg(is0Base + g0) : 0.0f;
            const float is1a = validT1 ? __ldg(is1Base + g0) : 0.0f;
            const float is0b = validT0 ? __ldg(is0Base + g1) : 0.0f;
            const float is1b = validT1 ? __ldg(is1Base + g1) : 0.0f;
            q4_tc_mma_group(w0a, w1a, vxa, ws0a, ws1a, is0a, is1a, a0, a1, a2, a3);
            q4_tc_mma_group(w0b, w1b, vxb, ws0b, ws1b, is0b, is1b, a0, a1, a2, a3);
        }
        return make_float4(a0, a1, a2, a3);
    };

    const float4 p0 = evalSubWarp(warp);
    const float4 p2 = evalSubWarp(warp + 16);
    const float4 s0 = make_float4(p0.x + p2.x, p0.y + p2.y, p0.z + p2.z, p0.w + p2.w);
    const float4 p1 = evalSubWarp(warp + 8);
    const float4 p3 = evalSubWarp(warp + 24);
    const float4 q = make_float4(s0.x + (p1.x + p3.x), s0.y + (p1.y + p3.y), s0.z + (p1.z + p3.z), s0.w + (p1.w + p3.w));

    if (warp > 0) {
        smem[(warp - 1) * 32 + lane] = q;
    }
    __syncthreads();
    if (warp == 0) {
        const float4 q1 = smem[0 * 32 + lane];
        const float4 q2 = smem[1 * 32 + lane];
        const float4 q3 = smem[2 * 32 + lane];
        const float4 q4 = smem[3 * 32 + lane];
        const float4 q5 = smem[4 * 32 + lane];
        const float4 q6 = smem[5 * 32 + lane];
        const float4 q7 = smem[6 * 32 + lane];
        auto finish = [](float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) -> float {
            const float r0v = v0 + v4, r1v = v1 + v5, r2v = v2 + v6, r3v = v3 + v7;
            const float a = ((r0v + r2v) + (r1v + r3v)) * 0.25f;
            return a * sigmoid(a);
        };
        if (validR0) {
            if (validT0) low[(size_t)t0 * rank + r0] = finish(q.x, q1.x, q2.x, q3.x, q4.x, q5.x, q6.x, q7.x);
            if (validT1) low[(size_t)t1 * rank + r0] = finish(q.y, q1.y, q2.y, q3.y, q4.y, q5.y, q6.y, q7.y);
        }
        if (validR1) {
            if (validT0) low[(size_t)t0 * rank + r1] = finish(q.z, q1.z, q2.z, q3.z, q4.z, q5.z, q6.z, q7.z);
            if (validT1) low[(size_t)t1 * rank + r1] = finish(q.w, q1.w, q2.w, q3.w, q4.w, q5.w, q6.w, q7.w);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void eos_rmoe_residual_batch_down(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ quantized, const float* __restrict__ inputScales, const float* __restrict__ normed,
        const float* __restrict__ inject, float* __restrict__ low, float* __restrict__ injection, int rank, int cols, int tokens) {
    const int tokBase = blockIdx.y << 3;
    const int remTok = tokens - tokBase;
    if (remTok <= 0) return;
    const int tileTok = remTok < 8 ? remTok : 8;

    __shared__ __align__(16) float4 tcSmem[7 * 32];
    int tile = blockIdx.x;
    if (inject != nullptr) {
        if (blockIdx.x < 4) {
            float* smem = reinterpret_cast<float*>(tcSmem);
            const int stream = blockIdx.x;
            residual_fast_gate_generic(normed + (size_t)tokBase * cols, inject + (size_t)stream * cols,
                smem, injection + (size_t)tokBase * 4, cols, tileTok, stream);
            return;
        }
        tile = blockIdx.x - 4;
    }
    residual_down_tc8_8192(packed, quantized + ((size_t)tokBase << 13), inputScales + ((size_t)tokBase << 7),
        tcSmem, low + (size_t)tokBase * rank, tile * 16, rank, tileTok);
}

// Cooperatively quantize `tokens * rank` floats (`rank <= 256`, multiple of 64) from
// `low` into shared memory (`sQ`, `sS`) using exact `eos_delta_quantize` math,
// utilizing all 8 warps across tokens for multi-token verify batches.
template <int MaxTokens, bool Exact = true>
static __device__ __forceinline__ void residual_quantize_low_smem(
        const float* __restrict__ low, signed char* sQ, float* sS, int rank, int tokens = MaxTokens) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groups = rank >> 6;
    const int totalGroups = (Exact ? MaxTokens : tokens) * groups;
    const int numWarps = blockDim.x >> 5;
    for (int idx = warp; idx < totalGroups; idx += numWarps) {
        const int t = idx / groups;
        const int g = idx % groups;
        const int off = g * 64 + lane * 2;
        const float2 v = __ldg(reinterpret_cast<const float2*>(low + t * rank + off));
        const float scale = rmoe_activation_scale_warp(v.x, v.y);
        if (lane == 0) sS[idx] = scale;
        unsigned short packed2 = 0;
        if (scale != 0.0f) {
            const float inv = __fdiv_rn(1.0f, scale);
            const unsigned char c0 = (unsigned char)activation_code(v.x, inv);
            const unsigned char c1 = (unsigned char)activation_code(v.y, inv);
            packed2 = (unsigned short)c0 | ((unsigned short)c1 << 8);
        }
        *reinterpret_cast<unsigned short*>(sQ + t * rank + off) = packed2;
    }
    __syncthreads();
}

// Coalesced 2-column-per-warp rank=256 Q4 up-projection + stream gating:
// Halves CTAs (128 vs 256) and quantize barriers, preloads all 4 stream weights + scales
// across 2 adjacent columns (8 coalesced 128 B LDG.32 loads in flight/warp), bit-exact!
template <int MaxTokens, bool Exact = true>
static __device__ __forceinline__ void residual_up_rank256_coalesced2(
        const unsigned char* __restrict__ packed, const signed char* __restrict__ quantized,
        const float* __restrict__ inputScales, const float* __restrict__ normed,
        float* __restrict__ mixed, int hidden, int col0, int lane, int tokens = MaxTokens) {
    const int width = 4 * hidden;
    const int group = lane >> 3;   // 0..3
    const int subLane = lane & 7;  // 0..7
    const unsigned int* wBase = reinterpret_cast<const unsigned int*>(packed);
    const float* sBase = reinterpret_cast<const float*>(packed + (size_t)width * 128);
    const int* xBase = reinterpret_cast<const int*>(quantized);
    const int off = group * 16 + subLane * 2;

    int2 xv[MaxTokens];
    float xs[MaxTokens];
    #pragma unroll
    for (int t = 0; t < MaxTokens; ++t) {
        if (!Exact && t >= tokens) continue;
        xv[t] = *reinterpret_cast<const int2*>(xBase + t * 64 + off);
        xs[t] = inputScales[t * 4 + group];
    }

    const bool has1 = (col0 + 1) < hidden;
    const int c1 = has1 ? (col0 + 1) : col0;

    unsigned int w0[4], w1[4];
    float ws0[4], ws1[4];
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        const int r0 = st * hidden + col0;
        const int r1 = st * hidden + c1;
        w0[st] = __ldg(wBase + (size_t)r0 * 32 + lane);
        w1[st] = __ldg(wBase + (size_t)r1 * 32 + lane);
        ws0[st] = (subLane == 0) ? __ldg(sBase + (size_t)r0 * 4 + group) : 0.0f;
        ws1[st] = (subLane == 0) ? __ldg(sBase + (size_t)r1 * 4 + group) : 0.0f;
    }

    float acc0[MaxTokens] = {};
    float acc1[MaxTokens] = {};
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        const int r0 = st * hidden + col0;
        const int lo0 = signed_q4x4(w0[st]), hi0 = signed_q4x4(w0[st] >> 16);
        const int lo1 = signed_q4x4(w1[st]), hi1 = signed_q4x4(w1[st] >> 16);
        #pragma unroll
        for (int t = 0; t < MaxTokens; ++t) {
            if (!Exact && t >= tokens) continue;
            int d0 = __dp4a(hi0, xv[t].y, __dp4a(lo0, xv[t].x, 0));
            int d1 = __dp4a(hi1, xv[t].y, __dp4a(lo1, xv[t].x, 0));
            d0 += __shfl_xor_sync(0xffffffffu, d0, 4, 8);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 4, 8);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 2, 8);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 2, 8);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 1, 8);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 1, 8);
            float g0 = (subLane == 0) ? ((float)d0 * (ws0[st] * xs[t])) : 0.0f;
            float g1 = (subLane == 0) ? ((float)d1 * (ws1[st] * xs[t])) : 0.0f;
            g0 += __shfl_down_sync(0xffffffffu, g0, 16);
            g1 += __shfl_down_sync(0xffffffffu, g1, 16);
            g0 += __shfl_down_sync(0xffffffffu, g0, 8);
            g1 += __shfl_down_sync(0xffffffffu, g1, 8);
            if (lane == 0) {
                acc0[t] += sigmoid(g0) * __ldg(normed + (size_t)t * width + r0);
                if (has1) acc1[t] += sigmoid(g1) * __ldg(normed + (size_t)t * width + r0 + 1);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < MaxTokens; ++t) {
            if (!Exact && t >= tokens) continue;
            mixed[(size_t)t * hidden + col0] = acc0[t] * 0.25f;
            if (has1) mixed[(size_t)t * hidden + col0 + 1] = acc1[t] * 0.25f;
        }
    }
}

// A warp produces all four stream gates for two output columns (rank==256) or one column
// and combines them in stream order, without writing an intermediate gate vector.
extern "C" __global__ void eos_rmoe_residual_decode_up(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ quantized, const float* __restrict__ inputScales,
        const float* __restrict__ normed, float* __restrict__ mixed,
        const float* __restrict__ low, int hidden, int rank) {
    __shared__ __align__(16) signed char sQ[256];
    __shared__ float sS[4];
    if (low != nullptr) {
        residual_quantize_low_smem<1>(low, sQ, sS, rank);
        quantized = sQ;
        inputScales = sS;
    }
    const int warpIdx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (rank == 256) {
        const int col0 = warpIdx * 2;
        if (col0 >= hidden) return;
        residual_up_rank256_coalesced2<1>(packed, quantized, inputScales, normed, mixed, hidden, col0, lane);
        return;
    }
    const int column = warpIdx;
    if (column >= hidden) return;
    const int row = (lane / 8) * hidden + column;
    const float gate = q4_one_row(packed, quantized, inputScales, row, 4 * hidden, rank, lane & 7, 0xffffffffu);
    const float contribution = (lane & 7) == 0 ? sigmoid(gate) * __ldg(normed + row) : 0.0f;
    float sum = 0.0f;
    #pragma unroll
    for (int stream = 0; stream < 4; ++stream) sum += __shfl_sync(0xffffffffu, contribution, stream * 8);
    if (lane == 0) mixed[column] = sum * 0.25f;
}

// Fused two-token residual up-projection + stream gating + stream combine.
extern "C" __global__ void eos_rmoe_residual_pair_up(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ quantized, const float* __restrict__ inputScales,
        const float* __restrict__ normed, float* __restrict__ mixed,
        const float* __restrict__ low, int hidden, int rank) {
    __shared__ __align__(16) signed char sQ[2 * 256];
    __shared__ float sS[2 * 4];
    if (low != nullptr) {
        residual_quantize_low_smem<2>(low, sQ, sS, rank);
        quantized = sQ;
        inputScales = sS;
    }
    const int warpIdx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (rank == 256) {
        const int col0 = warpIdx * 2;
        if (col0 >= hidden) return;
        residual_up_rank256_coalesced2<2>(packed, quantized, inputScales, normed, mixed, hidden, col0, lane);
        return;
    }
    const int column = warpIdx;
    if (column >= hidden) return;
    const int stream = lane >> 3;
    const int subLane = lane & 7;
    const int width = 4 * hidden;
    const int row = stream * hidden + column;
    const float2 gate = q4_pair_row(packed, quantized, inputScales, row, width, rank, subLane, 0xffffffffu);
    const float c0 = subLane == 0 ? sigmoid(gate.x) * __ldg(normed + row) : 0.0f;
    const float c1 = subLane == 0 ? sigmoid(gate.y) * __ldg(normed + width + row) : 0.0f;
    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        s0 += __shfl_sync(0xffffffffu, c0, st * 8);
        s1 += __shfl_sync(0xffffffffu, c1, st * 8);
    }
    if (lane == 0) {
        mixed[column] = s0 * 0.25f;
        mixed[hidden + column] = s1 * 0.25f;
    }
}

// Fused three-token residual up-projection + stream gating + stream combine.
extern "C" __global__ void eos_rmoe_residual_triple_up(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ quantized, const float* __restrict__ inputScales,
        const float* __restrict__ normed, float* __restrict__ mixed,
        const float* __restrict__ low, int hidden, int rank) {
    __shared__ __align__(16) signed char sQ[3 * 256];
    __shared__ float sS[3 * 4];
    if (low != nullptr) {
        residual_quantize_low_smem<3>(low, sQ, sS, rank);
        quantized = sQ;
        inputScales = sS;
    }
    const int warpIdx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (rank == 256) {
        const int col0 = warpIdx * 2;
        if (col0 >= hidden) return;
        residual_up_rank256_coalesced2<3>(packed, quantized, inputScales, normed, mixed, hidden, col0, lane);
        return;
    }
    const int column = warpIdx;
    if (column >= hidden) return;
    const int stream = lane >> 3;
    const int subLane = lane & 7;
    const int width = 4 * hidden;
    const int row = stream * hidden + column;
    const float3 gate = q4_triple_row(packed, quantized, inputScales, row, width, rank, subLane, 0xffffffffu);
    const float c0 = subLane == 0 ? sigmoid(gate.x) * __ldg(normed + row) : 0.0f;
    const float c1 = subLane == 0 ? sigmoid(gate.y) * __ldg(normed + width + row) : 0.0f;
    const float c2 = subLane == 0 ? sigmoid(gate.z) * __ldg(normed + 2 * width + row) : 0.0f;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        s0 += __shfl_sync(0xffffffffu, c0, st * 8);
        s1 += __shfl_sync(0xffffffffu, c1, st * 8);
        s2 += __shfl_sync(0xffffffffu, c2, st * 8);
    }
    if (lane == 0) {
        mixed[column] = s0 * 0.25f;
        mixed[hidden + column] = s1 * 0.25f;
        mixed[2 * hidden + column] = s2 * 0.25f;
    }
}

// 4-warp stream-split m16n8k32 INT8 Tensor Core residual up-projection + parallel sigmoid + stream combine:
// 1 CTA = 128 threads (4 warps, 1 warp per stream) = 16 output columns x <=8 tokens (512 warps across 70 SMs!).
// All 32 lanes compute sigmoid + coalesced normed loads in parallel; bit-exact with residual_up_rank256_coalesced2!
extern "C" __global__ __launch_bounds__(128, 8) void eos_rmoe_residual_batch_up(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ quantized, const float* __restrict__ inputScales,
        const float* __restrict__ normed, float* __restrict__ mixed,
        const float* __restrict__ low, int hidden, int rank, int tokens) {
    const int tokBase = blockIdx.y * 8;
    const int remTok = tokens - tokBase;
    if (remTok <= 0) return;
    const int tileTok = remTok < 8 ? remTok : 8;
    const int width = 4 * hidden;
    normed += (size_t)tokBase * width;
    mixed += (size_t)tokBase * hidden;

    __shared__ __align__(16) signed char sQ[8 * 256];
    __shared__ __align__(16) float sS[8 * 4];
    __shared__ __align__(16) float4 red[3 * 32];
    if (low != nullptr) {
        residual_quantize_low_smem<8, false>(low + (size_t)tokBase * rank, sQ, sS, rank, tileTok);
        quantized = sQ;
        inputScales = sS;
    } else {
        quantized += (size_t)tokBase * rank;
        inputScales += (size_t)tokBase * (rank >> 6);
    }
    const int st = threadIdx.x >> 5;     // 0..3 (stream index)
    const int lane = threadIdx.x & 31;
    const int laneRow = lane >> 2;       // 0..7
    const int laneCol = lane & 3;        // 0..3
    const int col0 = blockIdx.x * 16 + laneRow;
    const int col1 = col0 + 8;
    const int t0 = laneCol * 2;
    const int t1 = t0 + 1;
    const bool validC0 = col0 < hidden;
    const bool validC1 = col1 < hidden;
    const bool validB = laneRow < tileTok;
    const bool validT0 = t0 < tileTok;
    const bool validT1 = t1 < tileTok;

    const int r0 = st * hidden + col0;
    const int r1 = st * hidden + col1;
    const unsigned int* packedU32 = reinterpret_cast<const unsigned int*>(packed);
    const float* scales = reinterpret_cast<const float*>(packed + (size_t)width * 128);
    const unsigned int* w0Base = validC0 ? (packedU32 + (size_t)r0 * 32 + laneCol * 2) : nullptr;
    const unsigned int* w1Base = validC1 ? (packedU32 + (size_t)r1 * 32 + laneCol * 2) : nullptr;

    const float4 ws0 = validC0 ? __ldg(reinterpret_cast<const float4*>(scales + (size_t)r0 * 4)) : make_float4(0, 0, 0, 0);
    const float4 ws1 = validC1 ? __ldg(reinterpret_cast<const float4*>(scales + (size_t)r1 * 4)) : make_float4(0, 0, 0, 0);
    const float4 is0 = validT0 ? *reinterpret_cast<const float4*>(inputScales + t0 * 4) : make_float4(0, 0, 0, 0);
    const float4 is1 = validT1 ? *reinterpret_cast<const float4*>(inputScales + t1 * 4) : make_float4(0, 0, 0, 0);

    // Preload all 4 groups of stream st's weights (256B/warp in flight).
    uint2 w0[4], w1[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        w0[g] = validC0 ? __ldg(reinterpret_cast<const uint2*>(w0Base + g * 8)) : make_uint2(0x88888888u, 0x88888888u);
        w1[g] = validC1 ? __ldg(reinterpret_cast<const uint2*>(w1Base + g * 8)) : make_uint2(0x88888888u, 0x88888888u);
    }

    auto evalGroup = [&](int g, float ws0g, float ws1g, float is0g, float is1g) -> float4 {
        const int4 vx = validB ? *reinterpret_cast<const int4*>(quantized + laneRow * 256 + g * 64 + laneCol * 16) : make_int4(0, 0, 0, 0);
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        q4_tc_mma_group(w0[g], w1[g], vx, ws0g, ws1g, is0g, is1g, p0, p1, p2, p3);
        return make_float4(p0, p1, p2, p3);
    };

    const float4 g0 = evalGroup(0, ws0.x, ws1.x, is0.x, is1.x);
    const float4 g1 = evalGroup(1, ws0.y, ws1.y, is0.y, is1.y);
    const float4 g2 = evalGroup(2, ws0.z, ws1.z, is0.z, is1.z);
    const float4 g3 = evalGroup(3, ws0.w, ws1.w, is0.w, is1.w);

    const float gate0 = (g0.x + g2.x) + (g1.x + g3.x);
    const float gate1 = (g0.y + g2.y) + (g1.y + g3.y);
    const float gate2 = (g0.z + g2.z) + (g1.z + g3.z);
    const float gate3 = (g0.w + g2.w) + (g1.w + g3.w);

    const float c0 = (validC0 && validT0) ? (sigmoid(gate0) * __ldg(normed + (size_t)t0 * width + r0)) : 0.0f;
    const float c1 = (validC0 && validT1) ? (sigmoid(gate1) * __ldg(normed + (size_t)t1 * width + r0)) : 0.0f;
    const float c2 = (validC1 && validT0) ? (sigmoid(gate2) * __ldg(normed + (size_t)t0 * width + r1)) : 0.0f;
    const float c3 = (validC1 && validT1) ? (sigmoid(gate3) * __ldg(normed + (size_t)t1 * width + r1)) : 0.0f;

    if (st > 0) {
        red[(st - 1) * 32 + lane] = make_float4(c0, c1, c2, c3);
    }
    __syncthreads();
    if (st == 0) {
        const float4 s1 = red[0 * 32 + lane];
        const float4 s2 = red[1 * 32 + lane];
        const float4 s3 = red[2 * 32 + lane];
        if (validC0) {
            if (validT0) { float a = 0.0f; a += c0; a += s1.x; a += s2.x; a += s3.x; mixed[(size_t)t0 * hidden + col0] = a * 0.25f; }
            if (validT1) { float a = 0.0f; a += c1; a += s1.y; a += s2.y; a += s3.y; mixed[(size_t)t1 * hidden + col0] = a * 0.25f; }
        }
        if (validC1) {
            if (validT0) { float a = 0.0f; a += c2; a += s1.z; a += s2.z; a += s3.z; mixed[(size_t)t0 * hidden + col1] = a * 0.25f; }
            if (validT1) { float a = 0.0f; a += c3; a += s1.w; a += s2.w; a += s3.w; mixed[(size_t)t1 * hidden + col1] = a * 0.25f; }
        }
    }
}

// Query and output gate are interleaved by head. Only the query and key
// halves are normalized and rotated. One CTA prepares one head and token.
static __device__ __forceinline__ void recurrentMoE_attention_norm_rope(float* vector, const float* norm,
        const float* angles, int width, int halfRotary, float eps) {
    const int col = threadIdx.x;
    float sq = 0.0f;
    for (int i = col; i < width; i += blockDim.x) {
        const float v = vector[i];
        sq = __fmaf_rn(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    __shared__ float partial[8], inv;
    if ((col & 31) == 0) partial[col >> 5] = sq;
    __syncthreads();
    if (col == 0) {
        double total = 0.0;
        const int warps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < warps; ++w) total += (double)partial[w];
        inv = (float)(1.0 / sqrt(total / (double)width + (double)eps));
    }
    __syncthreads();
    for (int i = col; i < width; i += blockDim.x) vector[i] = (vector[i] * inv) * norm[i];
    __syncthreads();
    for (int i = col; i < halfRotary; i += blockDim.x) {
        const int j = i + halfRotary;
        const float a = vector[i], b = vector[j];
        const float sine = angles[i], cosine = angles[j];
        vector[i] = a * cosine - b * sine;
        vector[j] = b * cosine + a * sine;
    }
}

extern "C" __global__ void eos_rmoe_attention_norm_rope(float* __restrict__ vectors, const float* __restrict__ norm,
        const float* __restrict__ rotary, int width, int halfRotary, int stride, float eps) {
    float* vector = vectors + (blockIdx.y * gridDim.x + blockIdx.x) * stride;
    recurrentMoE_attention_norm_rope(vector, norm, rotary + blockIdx.y * 2 * halfRotary, width, halfRotary, eps);
}

extern "C" __global__ void eos_rmoe_attention_prepare_decode(float* query, float* nextKeys, const float* nextValues,
        const float* queryNorm, const float* keyNorm, const float* rotary,
        float* cacheKeys, float* cacheValues, const int* position, int heads, int kvHeads, int width, int halfRotary, float eps) {
    const int head = blockIdx.x, token = blockIdx.y;
    const float* angles = rotary + token * 2 * halfRotary;
    if (head < heads) {
        recurrentMoE_attention_norm_rope(query + (token * heads + head) * 2 * width, queryNorm, angles, width, halfRotary, eps);
        return;
    }
    const int kvHead = head - heads;
    const int offset = (token * kvHeads + kvHead) * width;
    float* key = nextKeys + offset;
    recurrentMoE_attention_norm_rope(key, keyNorm, angles, width, halfRotary, eps);
    if (position) {
        __syncthreads();
        const int dst = *position * kvHeads * width + offset;
        for (int col = threadIdx.x; col < width; col += blockDim.x) {
            cacheKeys[dst + col] = key[col];
            cacheValues[dst + col] = nextValues[offset + col];
        }
    }
}

extern "C" __global__ void eos_rmoe_attention_prepare_decode_fp16(float* query, float* nextKeys, const float* nextValues,
        const float* queryNorm, const float* keyNorm, const float* rotary,
        __half* cacheKeys, __half* cacheValues, const int* position, int past, int heads, int kvHeads, int width, int halfRotary, float eps) {
    const int head = blockIdx.x, token = blockIdx.y;
    const float* angles = rotary + token * 2 * halfRotary;
    if (head < heads) {
        recurrentMoE_attention_norm_rope(query + (token * heads + head) * 2 * width, queryNorm, angles, width, halfRotary, eps);
        return;
    }
    const int kvHead = head - heads;
    const int offset = (token * kvHeads + kvHead) * width;
    float* key = nextKeys + offset;
    recurrentMoE_attention_norm_rope(key, keyNorm, angles, width, halfRotary, eps);
    __syncthreads();
    const int basePos = position ? *position : past;
    const int dst = basePos * kvHeads * width + offset;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        cacheKeys[dst + col] = __float2half_rn(key[col]);
        cacheValues[dst + col] = __float2half_rn(nextValues[offset + col]);
    }
}

extern "C" __global__ void eos_rmoe_attention_prepare_batch(float* query, float* nextKeys, const float* nextValues,
        const float* queryNorm, const float* keyNorm, const float* rotary,
        const unsigned long long* cacheKeysPtrs, const unsigned long long* cacheValuesPtrs, const int* positions,
        int heads, int kvHeads, int width, int halfRotary, float eps) {
    const int head = blockIdx.x, token = blockIdx.y;
    const float* angles = rotary + token * 2 * halfRotary;
    if (head < heads) {
        recurrentMoE_attention_norm_rope(query + (token * heads + head) * 2 * width, queryNorm, angles, width, halfRotary, eps);
        return;
    }
    const int kvHead = head - heads;
    const int offset = (token * kvHeads + kvHead) * width;
    float* key = nextKeys + offset;
    recurrentMoE_attention_norm_rope(key, keyNorm, angles, width, halfRotary, eps);
    __syncthreads();
    float* cacheKeys = reinterpret_cast<float*>(cacheKeysPtrs[token]);
    float* cacheValues = reinterpret_cast<float*>(cacheValuesPtrs[token]);
    const int dst = (positions[token] * kvHeads + kvHead) * width;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        cacheKeys[dst + col] = key[col];
        cacheValues[dst + col] = nextValues[offset + col];
    }
}

extern "C" __global__ void eos_rmoe_attention_prepare_batch_fp16(float* query, float* nextKeys, const float* nextValues,
        const float* queryNorm, const float* keyNorm, const float* rotary,
        const unsigned long long* cacheKeysPtrs, const unsigned long long* cacheValuesPtrs, const int* positions,
        int heads, int kvHeads, int width, int halfRotary, float eps) {
    const int head = blockIdx.x, token = blockIdx.y;
    const float* angles = rotary + token * 2 * halfRotary;
    if (head < heads) {
        recurrentMoE_attention_norm_rope(query + (token * heads + head) * 2 * width, queryNorm, angles, width, halfRotary, eps);
        return;
    }
    const int kvHead = head - heads;
    const int offset = (token * kvHeads + kvHead) * width;
    float* key = nextKeys + offset;
    recurrentMoE_attention_norm_rope(key, keyNorm, angles, width, halfRotary, eps);
    __syncthreads();
    __half* cacheKeys = reinterpret_cast<__half*>(cacheKeysPtrs[token]);
    __half* cacheValues = reinterpret_cast<__half*>(cacheValuesPtrs[token]);
    const int dst = (positions[token] * kvHeads + kvHead) * width;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        cacheKeys[dst + col] = __float2half_rn(key[col]);
        cacheValues[dst + col] = __float2half_rn(nextValues[offset + col]);
    }
}

static __device__ __forceinline__ Q4ProjectionTile attention_input_tile(
        const unsigned char* query, const unsigned char* key, const unsigned char* value,
        float* queryOut, float* keyOut, float* valueOut, int queryRows, int kvRows) {
    const int queryBlocks = (queryRows + 3) / 4, kvBlocks = (kvRows + 3) / 4;
    int tile = blockIdx.x;
    if (tile < queryBlocks) return {query, queryOut, queryRows, tile};
    tile -= queryBlocks;
    if (tile < kvBlocks) return {key, keyOut, kvRows, tile};
    return {value, valueOut, kvRows, tile - kvBlocks};
}

extern "C" __global__ void eos_rmoe_attention_qkv_one(const signed char* input, const float* inputScales,
        const unsigned char* query, const unsigned char* key, const unsigned char* value,
        float* queryOut, float* keyOut, float* valueOut, int queryRows, int kvRows, int cols) {
    q4_project_short_tile<1>(attention_input_tile(query, key, value, queryOut, keyOut, valueOut, queryRows, kvRows), input, inputScales, cols);
}

extern "C" __global__ void eos_rmoe_attention_qkv_pair(const signed char* input, const float* inputScales,
        const unsigned char* query, const unsigned char* key, const unsigned char* value,
        float* queryOut, float* keyOut, float* valueOut, int queryRows, int kvRows, int cols) {
    q4_project_short_tile<2>(attention_input_tile(query, key, value, queryOut, keyOut, valueOut, queryRows, kvRows), input, inputScales, cols);
}

extern "C" __global__ void eos_rmoe_attention_qkv_triple(const signed char* input, const float* inputScales,
        const unsigned char* query, const unsigned char* key, const unsigned char* value,
        float* queryOut, float* keyOut, float* valueOut, int queryRows, int kvRows, int cols) {
    q4_project_short_tile<3>(attention_input_tile(query, key, value, queryOut, keyOut, valueOut, queryRows, kvRows), input, inputScales, cols);
}

extern "C" __global__ void eos_rmoe_attention_qkv_batch(const signed char* __restrict__ input, const float* __restrict__ inputScales,
        const unsigned char* __restrict__ query, const unsigned char* __restrict__ key, const unsigned char* __restrict__ value,
        float* __restrict__ queryOut, float* __restrict__ keyOut, float* __restrict__ valueOut, int queryRows, int kvRows, int cols, int tokens) {
    const Q4ProjectionTile tile = attention_input_tile(query, key, value, queryOut, keyOut, valueOut, queryRows, kvRows);
    const int row = tile.block * 4 + (threadIdx.x >> 5);
    if (row >= tile.rows) return;
    const int lane = threadIdx.x & 31;
    if (tokens == 4) {
        q4_warp_row<4, true>(tile.packed, input, inputScales, tile.output, row, tile.rows, cols, lane, 4);
        return;
    }
    if (tokens == 6) {
        q4_warp_row<6, true>(tile.packed, input, inputScales, tile.output, row, tile.rows, cols, lane, 6);
        return;
    }
    if (tokens == 8) {
        q4_warp_row<8, true>(tile.packed, input, inputScales, tile.output, row, tile.rows, cols, lane, 8);
        return;
    }
    q4_warp_row<8, false>(tile.packed, input, inputScales, tile.output, row, tile.rows, cols, lane, tokens);
}

extern "C" __global__ __launch_bounds__(128, 8) void eos_rmoe_attention_qkv_tc8(
        const signed char* __restrict__ input, const float* __restrict__ inputScales,
        const unsigned char* __restrict__ query, const unsigned char* __restrict__ key, const unsigned char* __restrict__ value,
        float* __restrict__ queryOut, float* __restrict__ keyOut, float* __restrict__ valueOut,
        int queryRows, int kvRows, int cols, int tokens) {
    __shared__ __align__(16) float4 smem[3 * 32];
    const int queryBlocks = (queryRows + 15) >> 4;
    const int kvBlocks = (kvRows + 15) >> 4;
    int tile = blockIdx.x;
    const unsigned char* packed;
    float* output;
    int rows;
    if (tile < queryBlocks) {
        packed = query; output = queryOut; rows = queryRows;
    } else if ((tile -= queryBlocks) < kvBlocks) {
        packed = key; output = keyOut; rows = kvRows;
    } else {
        tile -= kvBlocks;
        packed = value; output = valueOut; rows = kvRows;
    }
    q4_tc_tile16x8_splitk(packed, input, inputScales, output, smem, tile * 16, rows, cols, tokens);
}

static __device__ __forceinline__ float recurrentMoE_dot_smem(const float* aSmem, const float* __restrict__ b,
        int n, int lane, int avx, unsigned int mask) {
    float sum = 0.0f;
    if (avx) {
        if ((n & 31) == 0 && (((size_t)b & 15u) == 0)) {
            const float4* a4 = reinterpret_cast<const float4*>(aSmem);
            const float4* b4 = reinterpret_cast<const float4*>(b);
            const int vecN = n >> 2;
            #pragma unroll 4
            for (int i = lane; i < vecN; i += 8) {
                const float4 av = a4[i];
                const float4 bv = __ldg(b4 + i);
                sum = __fmaf_rn(av.x, bv.x, sum);
                sum = __fmaf_rn(av.y, bv.y, sum);
                sum = __fmaf_rn(av.z, bv.z, sum);
                sum = __fmaf_rn(av.w, bv.w, sum);
            }
        } else {
            #pragma unroll 4
            for (int i = lane; i < n; i += 8) sum = __fmaf_rn(aSmem[i], __ldg(b + i), sum);
        }
        sum += __shfl_xor_sync(mask, sum, 4, 8);
        sum += __shfl_xor_sync(mask, sum, 1, 8);
        sum += __shfl_xor_sync(mask, sum, 2, 8);
    } else if (lane == 0) {
        for (int i = 0; i < n; ++i) sum += aSmem[i] * __ldg(b + i);
    }
    return sum;
}

static __device__ __forceinline__ float recurrentMoE_dot_smem_fp16(const float* aSmem, const __half* __restrict__ b,
        int n, int lane, int avx, unsigned int mask) {
    float sum = 0.0f;
    if (avx) {
        if ((n & 31) == 0 && (((size_t)b & 7u) == 0)) {
            const float4* a4 = reinterpret_cast<const float4*>(aSmem);
            const uint2* b4 = reinterpret_cast<const uint2*>(b);
            const int vecN = n >> 2;
            #pragma unroll 4
            for (int i = lane; i < vecN; i += 8) {
                const float4 av = a4[i];
                const uint2 raw = __ldg(b4 + i);
                const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                sum = __fmaf_rn(av.x, b0.x, sum);
                sum = __fmaf_rn(av.y, b0.y, sum);
                sum = __fmaf_rn(av.z, b1.x, sum);
                sum = __fmaf_rn(av.w, b1.y, sum);
            }
        } else {
            #pragma unroll 4
            for (int i = lane; i < n; i += 8) sum = __fmaf_rn(aSmem[i], __half2float(__ldg(b + i)), sum);
        }
        sum += __shfl_xor_sync(mask, sum, 4, 8);
        sum += __shfl_xor_sync(mask, sum, 1, 8);
        sum += __shfl_xor_sync(mask, sum, 2, 8);
    } else if (lane == 0) {
        for (int i = 0; i < n; ++i) sum += aSmem[i] * __half2float(__ldg(b + i));
    }
    return sum;
}

static __device__ __forceinline__ float recurrentMoE_dot_kv(const float* a, const float* __restrict__ b, int n, int lane, int avx, unsigned int mask, bool smem) {
    return smem ? recurrentMoE_dot_smem(a, b, n, lane, avx, mask) : recurrentMoE_dot(a, b, n, lane, avx, mask);
}

static __device__ __forceinline__ float recurrentMoE_dot_kv(const float* a, const __half* __restrict__ b, int n, int lane, int avx, unsigned int mask, bool smem) {
    return recurrentMoE_dot_smem_fp16(a, b, n, lane, avx, mask);
}

static __device__ __forceinline__ float kv_load_elem(const float* p) { return __ldg(p); }
static __device__ __forceinline__ float kv_load_elem(const __half* p) { return __half2float(__ldg(p)); }

template <typename KVT>
static __device__ __forceinline__ void indexed_attention_impl(const float* __restrict__ queryGate, const KVT* __restrict__ keys,
        const KVT* __restrict__ values, const int* __restrict__ offsets, const int* __restrict__ positions, float* __restrict__ output,
        signed char* __restrict__ quantized, float* __restrict__ qScales,
        int past, int width, int heads, int kvHeads, float scale, int avx, const int* __restrict__ devicePosition) {
    const int token = blockIdx.y, head = blockIdx.x, lane = threadIdx.x;
    const int begin = offsets ? offsets[token] : 0;
    const int end = offsets ? offsets[token + 1] : 0;
    const bool sparse = end > begin;
    const int count = sparse ? end - begin : (devicePosition ? *devicePosition : past) + token + 1;
    const int kvHead = head / (heads / kvHeads), stride = kvHeads * width;
    const float* q = queryGate + (token * heads + head) * 2 * width;
    extern __shared__ float scores[];
    __shared__ __align__(16) float qSmem[256];
    __shared__ float warpBuf[8], maximum, invTotal;

    const bool cacheQ = width <= 256;
    if (cacheQ) {
        for (int col = lane; col < width; col += blockDim.x) qSmem[col] = __ldg(q + col);
        __syncthreads();
    }

    const int group = lane / 8;
    const int subLane = lane & 7;
    for (int tile = 0; tile < count; tile += blockDim.x / 8) {
        const int i = tile + group;
        const unsigned int active = __ballot_sync(0xffffffffu, i < count);
        if (i >= count) continue;
        const int position = sparse ? positions[begin + i] : i;
        const KVT* k = keys + (size_t)position * stride + kvHead * width;
        const float dot = recurrentMoE_dot_kv(cacheQ ? qSmem : q, k, width, subLane, avx, active, cacheQ);
        if (subLane == 0) scores[i] = dot * scale;
    }
    __syncthreads();
    float localMax = -INFINITY;
    for (int i = lane; i < count; i += blockDim.x) localMax = fmaxf(localMax, scores[i]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) localMax = fmaxf(localMax, __shfl_down_sync(0xffffffffu, localMax, off));
    const int warp = lane >> 5, warps = (blockDim.x + 31) >> 5;
    if ((lane & 31) == 0) warpBuf[warp] = localMax;
    __syncthreads();
    if (lane == 0) {
        float m = -INFINITY;
        for (int w = 0; w < warps; ++w) m = fmaxf(m, warpBuf[w]);
        maximum = m;
    }
    __syncthreads();
    const float maxVal = maximum;
    float localSum = 0.0f;
    for (int i = lane; i < count; i += blockDim.x) {
        const float e = expf(scores[i] - maxVal);
        scores[i] = e;
        localSum += e;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) localSum += __shfl_down_sync(0xffffffffu, localSum, off);
    if ((lane & 31) == 0) warpBuf[warp] = localSum;
    __syncthreads();
    if (lane == 0) {
        float sum = 0.0f;
        for (int w = 0; w < warps; ++w) sum += warpBuf[w];
        invTotal = __fdiv_rn(1.0f, sum);
    }
    __syncthreads();
    const float invT = invTotal;
    if (quantized != nullptr && width == 256 && blockDim.x == 256) {
        float sum = 0.0f;
        if (!sparse) {
            const KVT* vBase = values + kvHead * width + lane;
            int i = 0;
            for (; i + 3 < count; i += 4) {
                const float v0 = kv_load_elem(vBase + (size_t)(i + 0) * stride);
                const float v1 = kv_load_elem(vBase + (size_t)(i + 1) * stride);
                const float v2 = kv_load_elem(vBase + (size_t)(i + 2) * stride);
                const float v3 = kv_load_elem(vBase + (size_t)(i + 3) * stride);
                sum = __fmaf_rn(v0, scores[i + 0], sum);
                sum = __fmaf_rn(v1, scores[i + 1], sum);
                sum = __fmaf_rn(v2, scores[i + 2], sum);
                sum = __fmaf_rn(v3, scores[i + 3], sum);
            }
            for (; i < count; ++i) {
                sum = __fmaf_rn(kv_load_elem(vBase + (size_t)i * stride), scores[i], sum);
            }
        } else {
            for (int i = 0; i < count; ++i) {
                const int position = positions[begin + i];
                sum = __fmaf_rn(kv_load_elem(values + (size_t)position * stride + kvHead * width + lane), scores[i], sum);
            }
        }
        const float val = (sum * invT) * sigmoid(__ldg(q + width + lane));
        float largest = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, off));
        if ((lane & 31) == 0) warpBuf[warp] = largest;
        __syncthreads();
        const int g64 = warp >> 1;
        const float groupMax = fmaxf(warpBuf[g64 * 2], warpBuf[g64 * 2 + 1]);
        const float qScale = __fdiv_rn(groupMax, 127.0f);
        const int outOff = (token * heads + head) * width;
        if ((lane & 63) == 0) qScales[(outOff >> 6) + g64] = qScale;
        signed char code = 0;
        if (qScale != 0.0f) {
            code = activation_code(val, __fdiv_rn(1.0f, qScale));
        }
        quantized[outOff + lane] = code;
        return;
    }
    for (int col = lane; col < width; col += blockDim.x) {
        float sum = 0.0f;
        if (!sparse) {
            const KVT* vBase = values + kvHead * width + col;
            #pragma unroll 4
            for (int i = 0; i < count; ++i) {
                sum = __fmaf_rn(kv_load_elem(vBase + (size_t)i * stride), scores[i], sum);
            }
        } else {
            for (int i = 0; i < count; ++i) {
                const int position = positions[begin + i];
                sum = __fmaf_rn(kv_load_elem(values + (size_t)position * stride + kvHead * width + col), scores[i], sum);
            }
        }
        output[(token * heads + head) * width + col] = (sum * invT) * sigmoid(__ldg(q + width + col));
    }
}

extern "C" __global__ void eos_rmoe_indexed_attention(const float* __restrict__ queryGate, const float* __restrict__ keys,
        const float* __restrict__ values, const int* __restrict__ offsets, const int* __restrict__ positions, float* __restrict__ output,
        signed char* __restrict__ quantized, float* __restrict__ qScales,
        int past, int width, int heads, int kvHeads, float scale, int avx, const int* __restrict__ devicePosition) {
    indexed_attention_impl<float>(queryGate, keys, values, offsets, positions, output, quantized, qScales, past, width, heads, kvHeads, scale, avx, devicePosition);
}

extern "C" __global__ void eos_rmoe_indexed_attention_fp16(const float* __restrict__ queryGate, const __half* __restrict__ keys,
        const __half* __restrict__ values, const int* __restrict__ offsets, const int* __restrict__ positions, float* __restrict__ output,
        signed char* __restrict__ quantized, float* __restrict__ qScales,
        int past, int width, int heads, int kvHeads, float scale, int avx, const int* __restrict__ devicePosition) {
    indexed_attention_impl<__half>(queryGate, keys, values, offsets, positions, output, quantized, qScales, past, width, heads, kvHeads, scale, avx, devicePosition);
}

template <typename KVT>
static __device__ __forceinline__ void indexed_attention_splitk_core(
        const float* __restrict__ queryGate, const KVT* __restrict__ keys, const KVT* __restrict__ values,
        float* __restrict__ splitOut, float* __restrict__ splitMeta,
        int token, int head, int sp, int count, int heads, int kvHeads, int splits, float scale, int avx) {
    const int lane = threadIdx.x;
    const int chunk = (count + splits - 1) / splits;
    const int lo = sp * chunk;
    const int hi = min(count, lo + chunk);
    const int n = hi - lo;
    const int splitIdx = (token * heads + head) * splits + sp;
    if (n <= 0) {
        if (lane == 0) {
            splitMeta[splitIdx * 2] = -INFINITY;
            splitMeta[splitIdx * 2 + 1] = 0.0f;
        }
        splitOut[(size_t)splitIdx * 256 + lane] = 0.0f;
        return;
    }
    const int kvHead = head / (heads / kvHeads);
    const int stride = kvHeads * 256;
    const float* q = queryGate + (size_t)(token * heads + head) * 512;
    extern __shared__ float scores[];
    __shared__ __align__(16) float qSmem[256];
    __shared__ float warpBuf[8], maximum;

    qSmem[lane] = __ldg(q + lane);
    __syncthreads();

    const int group = lane >> 3;
    const int subLane = lane & 7;
    for (int tile = 0; tile < n; tile += 32) {
        const int j = tile + group;
        const unsigned int active = __ballot_sync(0xffffffffu, j < n);
        if (j >= n) continue;
        const KVT* k = keys + (size_t)(lo + j) * stride + kvHead * 256;
        const float dot = recurrentMoE_dot_kv(qSmem, k, 256, subLane, avx, active, true);
        if (subLane == 0) scores[j] = dot * scale;
    }
    __syncthreads();

    float localMax = -INFINITY;
    for (int j = lane; j < n; j += 256) localMax = fmaxf(localMax, scores[j]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) localMax = fmaxf(localMax, __shfl_down_sync(0xffffffffu, localMax, off));
    const int warp = lane >> 5;
    if ((lane & 31) == 0) warpBuf[warp] = localMax;
    __syncthreads();
    if (lane == 0) {
        float m = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, warpBuf[w]);
        maximum = m;
    }
    __syncthreads();

    const float maxVal = maximum;
    float localSum = 0.0f;
    for (int j = lane; j < n; j += 256) {
        const float e = expf(scores[j] - maxVal);
        scores[j] = e;
        localSum += e;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) localSum += __shfl_down_sync(0xffffffffu, localSum, off);
    if ((lane & 31) == 0) warpBuf[warp] = localSum;
    __syncthreads();
    if (lane == 0) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += warpBuf[w];
        splitMeta[splitIdx * 2] = maxVal;
        splitMeta[splitIdx * 2 + 1] = s;
    }

    const KVT* vBase = values + (size_t)lo * stride + kvHead * 256 + lane;
    float vSum = 0.0f;
    int j = 0;
    for (; j + 3 < n; j += 4) {
        const float v0 = kv_load_elem(vBase + (size_t)(j + 0) * stride);
        const float v1 = kv_load_elem(vBase + (size_t)(j + 1) * stride);
        const float v2 = kv_load_elem(vBase + (size_t)(j + 2) * stride);
        const float v3 = kv_load_elem(vBase + (size_t)(j + 3) * stride);
        vSum = __fmaf_rn(v0, scores[j + 0], vSum);
        vSum = __fmaf_rn(v1, scores[j + 1], vSum);
        vSum = __fmaf_rn(v2, scores[j + 2], vSum);
        vSum = __fmaf_rn(v3, scores[j + 3], vSum);
    }
    for (; j < n; ++j) {
        vSum = __fmaf_rn(kv_load_elem(vBase + (size_t)j * stride), scores[j], vSum);
    }
    splitOut[(size_t)splitIdx * 256 + lane] = vSum;
}

extern "C" __global__ void eos_rmoe_indexed_attention_splitk(
        const float* __restrict__ queryGate, const float* __restrict__ keys, const float* __restrict__ values,
        float* __restrict__ splitOut, float* __restrict__ splitMeta,
        int past, int heads, int kvHeads, int splits, float scale, int avx, const int* __restrict__ devicePosition) {
    const int token = blockIdx.y;
    const int head = blockIdx.x / splits;
    const int sp = blockIdx.x % splits;
    const int count = (devicePosition ? *devicePosition : past) + token + 1;
    indexed_attention_splitk_core<float>(queryGate, keys, values, splitOut, splitMeta, token, head, sp, count, heads, kvHeads, splits, scale, avx);
}

extern "C" __global__ void eos_rmoe_indexed_attention_splitk_fp16(
        const float* __restrict__ queryGate, const __half* __restrict__ keys, const __half* __restrict__ values,
        float* __restrict__ splitOut, float* __restrict__ splitMeta,
        int past, int heads, int kvHeads, int splits, float scale, int avx, const int* __restrict__ devicePosition) {
    const int token = blockIdx.y;
    const int head = blockIdx.x / splits;
    const int sp = blockIdx.x % splits;
    const int count = (devicePosition ? *devicePosition : past) + token + 1;
    indexed_attention_splitk_core<__half>(queryGate, keys, values, splitOut, splitMeta, token, head, sp, count, heads, kvHeads, splits, scale, avx);
}

extern "C" __global__ void eos_rmoe_indexed_attention_splitk_batch(
        const float* __restrict__ queryGate,
        const unsigned long long* __restrict__ keysPtrs, const unsigned long long* __restrict__ valuesPtrs,
        const int* __restrict__ positions,
        float* __restrict__ splitOut, float* __restrict__ splitMeta,
        int heads, int kvHeads, int splits, float scale, int avx) {
    const int token = blockIdx.y;
    const int head = blockIdx.x / splits;
    const int sp = blockIdx.x % splits;
    const int count = positions[token] + 1;
    const float* keys = reinterpret_cast<const float*>(keysPtrs[token]);
    const float* values = reinterpret_cast<const float*>(valuesPtrs[token]);
    indexed_attention_splitk_core<float>(queryGate, keys, values, splitOut, splitMeta, token, head, sp, count, heads, kvHeads, splits, scale, avx);
}

extern "C" __global__ void eos_rmoe_indexed_attention_splitk_batch_fp16(
        const float* __restrict__ queryGate,
        const unsigned long long* __restrict__ keysPtrs, const unsigned long long* __restrict__ valuesPtrs,
        const int* __restrict__ positions,
        float* __restrict__ splitOut, float* __restrict__ splitMeta,
        int heads, int kvHeads, int splits, float scale, int avx) {
    const int token = blockIdx.y;
    const int head = blockIdx.x / splits;
    const int sp = blockIdx.x % splits;
    const int count = positions[token] + 1;
    const __half* keys = reinterpret_cast<const __half*>(keysPtrs[token]);
    const __half* values = reinterpret_cast<const __half*>(valuesPtrs[token]);
    indexed_attention_splitk_core<__half>(queryGate, keys, values, splitOut, splitMeta, token, head, sp, count, heads, kvHeads, splits, scale, avx);
}

extern "C" __global__ void eos_rmoe_indexed_attention_reduce(
        const float* __restrict__ queryGate, const float* __restrict__ splitOut, const float* __restrict__ splitMeta,
        signed char* __restrict__ quantized, float* __restrict__ qScales,
        int heads, int splits) {
    const int token = blockIdx.y;
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const int baseSplit = (token * heads + head) * splits;
    float globalMax = -INFINITY;
    for (int sp = 0; sp < splits; ++sp) {
        globalMax = fmaxf(globalMax, __ldg(splitMeta + (baseSplit + sp) * 2));
    }
    float globalSum = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        const float s = __ldg(splitMeta + (baseSplit + sp) * 2 + 1);
        if (s > 0.0f) {
            const float m = __ldg(splitMeta + (baseSplit + sp) * 2);
            const float w = expf(m - globalMax);
            globalSum += s * w;
            acc = __fmaf_rn(__ldg(splitOut + (size_t)(baseSplit + sp) * 256 + lane), w, acc);
        }
    }
    const float* q = queryGate + (size_t)(token * heads + head) * 512;
    const float val = (acc * __fdiv_rn(1.0f, globalSum)) * sigmoid(__ldg(q + 256 + lane));
    __shared__ float warpBuf[8];
    const int warp = lane >> 5;
    float largest = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, off));
    if ((lane & 31) == 0) warpBuf[warp] = largest;
    __syncthreads();
    const int g64 = warp >> 1;
    const float groupMax = fmaxf(warpBuf[g64 * 2], warpBuf[g64 * 2 + 1]);
    const float qScale = __fdiv_rn(groupMax, 127.0f);
    const int outOff = (token * heads + head) * 256;
    if ((lane & 63) == 0) qScales[(outOff >> 6) + g64] = qScale;
    signed char code = 0;
    if (qScale != 0.0f) {
        code = activation_code(val, __fdiv_rn(1.0f, qScale));
    }
    quantized[outOff + lane] = code;
}

extern "C" __global__ void eos_rmoe_indexed_append_decode_kv(float* keys, float* values,
        const float* key, const float* value, const int* position, int stride) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= stride) return;
    const int offset = blockIdx.y * stride + column;
    const int index = *position * stride + offset;
    keys[index] = key[offset];
    values[index] = value[offset];
}

extern "C" __global__ void eos_rmoe_indexed_append_decode_kv_fp16(__half* keys, __half* values,
        const float* key, const float* value, const int* position, int past, int stride) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= stride) return;
    const int offset = blockIdx.y * stride + column;
    const int basePos = position ? *position : past;
    const int index = basePos * stride + offset;
    keys[index] = __float2half_rn(key[offset]);
    values[index] = __float2half_rn(value[offset]);
}

template <typename KVT>
static __device__ __forceinline__ void indexed_attention_tree_impl(const float* __restrict__ queryGate, const KVT* __restrict__ keys,
        const KVT* __restrict__ values, float* __restrict__ output, signed char* __restrict__ quantized, float* __restrict__ qScales,
        unsigned long long treeMask, int past, int treeTokens, int width, int heads, int kvHeads, float scale, int avx, const int* __restrict__ devicePosition) {
    const int token = blockIdx.y, head = blockIdx.x, lane = threadIdx.x;
    const int basePast = devicePosition ? *devicePosition : past;
    const int count = basePast + treeTokens;
    const unsigned int rowMask = (unsigned int)((treeMask >> (token * 8)) & 0xffULL);
    const int kvHead = head / (heads / kvHeads), stride = kvHeads * width;
    const float* q = queryGate + (token * heads + head) * 2 * width;
    extern __shared__ float scores[];
    __shared__ __align__(16) float qSmem[256];
    __shared__ float warpBuf[8], maximum, invTotal;

    const bool cacheQ = width <= 256;
    if (cacheQ) {
        for (int col = lane; col < width; col += blockDim.x) qSmem[col] = __ldg(q + col);
        __syncthreads();
    }

    const int group = lane / 8;
    const int subLane = lane & 7;
    for (int tile = 0; tile < count; tile += blockDim.x / 8) {
        const int i = tile + group;
        const unsigned int active = __ballot_sync(0xffffffffu, i < count);
        if (i >= count) continue;
        const KVT* k = keys + (size_t)i * stride + kvHead * width;
        const float dot = recurrentMoE_dot_kv(cacheQ ? qSmem : q, k, width, subLane, avx, active, cacheQ);
        if (subLane == 0) {
            const bool allowed = (i < basePast) || (((rowMask >> (i - basePast)) & 1u) != 0u);
            scores[i] = allowed ? (dot * scale) : -INFINITY;
        }
    }
    __syncthreads();
    float localMax = -INFINITY;
    for (int i = lane; i < count; i += blockDim.x) localMax = fmaxf(localMax, scores[i]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) localMax = fmaxf(localMax, __shfl_down_sync(0xffffffffu, localMax, off));
    const int warp = lane >> 5, warps = (blockDim.x + 31) >> 5;
    if ((lane & 31) == 0) warpBuf[warp] = localMax;
    __syncthreads();
    if (lane == 0) {
        float m = -INFINITY;
        for (int w = 0; w < warps; ++w) m = fmaxf(m, warpBuf[w]);
        maximum = m;
    }
    __syncthreads();
    const float maxVal = maximum;
    float localSum = 0.0f;
    for (int i = lane; i < count; i += blockDim.x) {
        const float e = expf(scores[i] - maxVal);
        scores[i] = e;
        localSum += e;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) localSum += __shfl_down_sync(0xffffffffu, localSum, off);
    if ((lane & 31) == 0) warpBuf[warp] = localSum;
    __syncthreads();
    if (lane == 0) {
        float sum = 0.0f;
        for (int w = 0; w < warps; ++w) sum += warpBuf[w];
        invTotal = __fdiv_rn(1.0f, sum);
    }
    __syncthreads();
    const float invT = invTotal;
    if (quantized != nullptr && width == 256 && blockDim.x == 256) {
        float sum = 0.0f;
        const KVT* vBase = values + kvHead * width + lane;
        for (int i = 0; i < count; ++i) {
            const float w = scores[i];
            if (w != 0.0f) {
                sum = __fmaf_rn(kv_load_elem(vBase + (size_t)i * stride), w, sum);
            }
        }
        const float val = (sum * invT) * sigmoid(__ldg(q + width + lane));
        float largest = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, off));
        if ((lane & 31) == 0) warpBuf[warp] = largest;
        __syncthreads();
        const int g64 = warp >> 1;
        const float groupMax = fmaxf(warpBuf[g64 * 2], warpBuf[g64 * 2 + 1]);
        const float qScale = __fdiv_rn(groupMax, 127.0f);
        const int outOff = (token * heads + head) * width;
        if ((lane & 63) == 0) qScales[(outOff >> 6) + g64] = qScale;
        signed char code = 0;
        if (qScale != 0.0f) {
            code = activation_code(val, __fdiv_rn(1.0f, qScale));
        }
        quantized[outOff + lane] = code;
        return;
    }
    for (int col = lane; col < width; col += blockDim.x) {
        float sum = 0.0f;
        const KVT* vBase = values + kvHead * width + col;
        for (int i = 0; i < count; ++i) {
            const float w = scores[i];
            if (w != 0.0f) {
                sum = __fmaf_rn(kv_load_elem(vBase + (size_t)i * stride), w, sum);
            }
        }
        output[(token * heads + head) * width + col] = (sum * invT) * sigmoid(__ldg(q + width + col));
    }
}

extern "C" __global__ void eos_rmoe_indexed_attention_tree(const float* __restrict__ queryGate, const float* __restrict__ keys,
        const float* __restrict__ values, float* __restrict__ output, signed char* __restrict__ quantized, float* __restrict__ qScales,
        unsigned long long treeMask, int past, int treeTokens, int width, int heads, int kvHeads, float scale, int avx, const int* __restrict__ devicePosition) {
    indexed_attention_tree_impl<float>(queryGate, keys, values, output, quantized, qScales, treeMask, past, treeTokens, width, heads, kvHeads, scale, avx, devicePosition);
}

extern "C" __global__ void eos_rmoe_indexed_attention_tree_fp16(const float* __restrict__ queryGate, const __half* __restrict__ keys,
        const __half* __restrict__ values, float* __restrict__ output, signed char* __restrict__ quantized, float* __restrict__ qScales,
        unsigned long long treeMask, int past, int treeTokens, int width, int heads, int kvHeads, float scale, int avx, const int* __restrict__ devicePosition) {
    indexed_attention_tree_impl<__half>(queryGate, keys, values, output, quantized, qScales, treeMask, past, treeTokens, width, heads, kvHeads, scale, avx, devicePosition);
}

// Hazard-free in-place KV row compaction along packedNodes (topological order guarantees src >= k).
extern "C" __global__ void eos_rmoe_kv_compact_path(unsigned char* __restrict__ buf,
        unsigned long long packedNodes, int basePast, int committed, int rowBytes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int words = rowBytes >> 2;
    if (idx < words && (rowBytes & 3) == 0 && (((size_t)buf) & 3) == 0) {
        unsigned int* wbuf = reinterpret_cast<unsigned int*>(buf);
        for (int k = 0; k < committed; ++k) {
            const int src = (int)((packedNodes >> (k * 8)) & 0xffULL);
            if (src != k) {
                wbuf[(size_t)(basePast + k) * words + idx] = wbuf[(size_t)(basePast + src) * words + idx];
            }
        }
        return;
    }
    for (int off = idx; off < rowBytes; off += gridDim.x * blockDim.x) {
        for (int k = 0; k < committed; ++k) {
            const int src = (int)((packedNodes >> (k * 8)) & 0xffULL);
            if (src != k) {
                buf[(size_t)(basePast + k) * rowBytes + off] = buf[(size_t)(basePast + src) * rowBytes + off];
            }
        }
    }
}
