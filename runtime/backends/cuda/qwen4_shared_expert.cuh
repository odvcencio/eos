static __device__ __forceinline__ float shared_bf16(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

// One full warp (32 lanes) evaluates one row with coalesced 128-bit uint4 BF16 loads
// (8 BF16 weights = 16 B/lane -> 512 B/warp) and __ldg float4 input loads, reusing weights across Tile tokens.
template <int Tile, bool Pair>
static __device__ __forceinline__ void shared_dot_warp(const unsigned short* __restrict__ weight,
        const unsigned short* __restrict__ up, const float* __restrict__ input,
        int cols, int valid, int lane, float (&sum)[Tile], float (&upSum)[Tile]) {
    const bool aligned16 = ((cols & 7) == 0) && ((((size_t)weight | (size_t)(Pair ? up : weight)) & 15u) == 0) && (((size_t)input & 15u) == 0);
    const int vecCols = aligned16 ? (cols & ~255) : 0;
    const uint4* wVec = reinterpret_cast<const uint4*>(weight);
    const uint4* uVec = Pair ? reinterpret_cast<const uint4*>(up) : nullptr;
    if (Tile <= 4 && aligned16 && (cols & 511) == 0) {
        for (int base = 0; base < cols; base += 512) {
            const int vIdx0 = (base >> 3) + lane;
            const int vIdx1 = ((base + 256) >> 3) + lane;
            const uint4 aw0 = __ldg(wVec + vIdx0);
            const uint4 aw1 = __ldg(wVec + vIdx1);
            uint4 bw0 = {}, bw1 = {};
            if (Pair) {
                bw0 = __ldg(uVec + vIdx0);
                bw1 = __ldg(uVec + vIdx1);
            }
            const int colOff0 = base + (lane << 3);
            const int colOff1 = base + 256 + (lane << 3);
            const float a00 = shared_bf16((unsigned short)(aw0.x & 0xffffu));
            const float a01 = shared_bf16((unsigned short)(aw0.x >> 16));
            const float a02 = shared_bf16((unsigned short)(aw0.y & 0xffffu));
            const float a03 = shared_bf16((unsigned short)(aw0.y >> 16));
            const float a04 = shared_bf16((unsigned short)(aw0.z & 0xffffu));
            const float a05 = shared_bf16((unsigned short)(aw0.z >> 16));
            const float a06 = shared_bf16((unsigned short)(aw0.w & 0xffffu));
            const float a07 = shared_bf16((unsigned short)(aw0.w >> 16));
            const float a10 = shared_bf16((unsigned short)(aw1.x & 0xffffu));
            const float a11 = shared_bf16((unsigned short)(aw1.x >> 16));
            const float a12 = shared_bf16((unsigned short)(aw1.y & 0xffffu));
            const float a13 = shared_bf16((unsigned short)(aw1.y >> 16));
            const float a14 = shared_bf16((unsigned short)(aw1.z & 0xffffu));
            const float a15 = shared_bf16((unsigned short)(aw1.z >> 16));
            const float a16 = shared_bf16((unsigned short)(aw1.w & 0xffffu));
            const float a17 = shared_bf16((unsigned short)(aw1.w >> 16));
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t >= valid) continue;
                const float* xp0 = input + (size_t)t * cols + colOff0;
                const float* xp1 = input + (size_t)t * cols + colOff1;
                const float4 x0a = __ldg(reinterpret_cast<const float4*>(xp0));
                const float4 x0b = __ldg(reinterpret_cast<const float4*>(xp0 + 4));
                const float4 x1a = __ldg(reinterpret_cast<const float4*>(xp1));
                const float4 x1b = __ldg(reinterpret_cast<const float4*>(xp1 + 4));
                sum[t] = __fmaf_rn(a00, x0a.x, sum[t]);
                sum[t] = __fmaf_rn(a01, x0a.y, sum[t]);
                sum[t] = __fmaf_rn(a02, x0a.z, sum[t]);
                sum[t] = __fmaf_rn(a03, x0a.w, sum[t]);
                sum[t] = __fmaf_rn(a04, x0b.x, sum[t]);
                sum[t] = __fmaf_rn(a05, x0b.y, sum[t]);
                sum[t] = __fmaf_rn(a06, x0b.z, sum[t]);
                sum[t] = __fmaf_rn(a07, x0b.w, sum[t]);
                sum[t] = __fmaf_rn(a10, x1a.x, sum[t]);
                sum[t] = __fmaf_rn(a11, x1a.y, sum[t]);
                sum[t] = __fmaf_rn(a12, x1a.z, sum[t]);
                sum[t] = __fmaf_rn(a13, x1a.w, sum[t]);
                sum[t] = __fmaf_rn(a14, x1b.x, sum[t]);
                sum[t] = __fmaf_rn(a15, x1b.y, sum[t]);
                sum[t] = __fmaf_rn(a16, x1b.z, sum[t]);
                sum[t] = __fmaf_rn(a17, x1b.w, sum[t]);
                if (Pair) {
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw0.x & 0xffffu)), x0a.x, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw0.x >> 16)), x0a.y, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw0.y & 0xffffu)), x0a.z, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw0.y >> 16)), x0a.w, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw0.z & 0xffffu)), x0b.x, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw0.z >> 16)), x0b.y, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw0.w & 0xffffu)), x0b.z, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw0.w >> 16)), x0b.w, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw1.x & 0xffffu)), x1a.x, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw1.x >> 16)), x1a.y, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw1.y & 0xffffu)), x1a.z, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw1.y >> 16)), x1a.w, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw1.z & 0xffffu)), x1b.x, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw1.z >> 16)), x1b.y, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw1.w & 0xffffu)), x1b.z, upSum[t]);
                    upSum[t] = __fmaf_rn(shared_bf16((unsigned short)(bw1.w >> 16)), x1b.w, upSum[t]);
                }
            }
        }
    } else for (int base = 0; base < vecCols; base += 256) {
        const int vIdx = (base >> 3) + lane;
        const uint4 aw = __ldg(wVec + vIdx);
        const float a0 = shared_bf16((unsigned short)(aw.x & 0xffffu));
        const float a1 = shared_bf16((unsigned short)(aw.x >> 16));
        const float a2 = shared_bf16((unsigned short)(aw.y & 0xffffu));
        const float a3 = shared_bf16((unsigned short)(aw.y >> 16));
        const float a4 = shared_bf16((unsigned short)(aw.z & 0xffffu));
        const float a5 = shared_bf16((unsigned short)(aw.z >> 16));
        const float a6 = shared_bf16((unsigned short)(aw.w & 0xffffu));
        const float a7 = shared_bf16((unsigned short)(aw.w >> 16));
        float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
        if (Pair) {
            const uint4 bw = __ldg(uVec + vIdx);
            b0 = shared_bf16((unsigned short)(bw.x & 0xffffu));
            b1 = shared_bf16((unsigned short)(bw.x >> 16));
            b2 = shared_bf16((unsigned short)(bw.y & 0xffffu));
            b3 = shared_bf16((unsigned short)(bw.y >> 16));
            b4 = shared_bf16((unsigned short)(bw.z & 0xffffu));
            b5 = shared_bf16((unsigned short)(bw.z >> 16));
            b6 = shared_bf16((unsigned short)(bw.w & 0xffffu));
            b7 = shared_bf16((unsigned short)(bw.w >> 16));
        }
        const int colOff = base + (lane << 3);
        #pragma unroll
        for (int t = 0; t < Tile; ++t) {
            if (t >= valid) continue;
            const float* xp = input + (size_t)t * cols + colOff;
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
            sum[t] = __fmaf_rn(a0, x0.x, sum[t]);
            sum[t] = __fmaf_rn(a1, x0.y, sum[t]);
            sum[t] = __fmaf_rn(a2, x0.z, sum[t]);
            sum[t] = __fmaf_rn(a3, x0.w, sum[t]);
            sum[t] = __fmaf_rn(a4, x1.x, sum[t]);
            sum[t] = __fmaf_rn(a5, x1.y, sum[t]);
            sum[t] = __fmaf_rn(a6, x1.z, sum[t]);
            sum[t] = __fmaf_rn(a7, x1.w, sum[t]);
            if (Pair) {
                upSum[t] = __fmaf_rn(b0, x0.x, upSum[t]);
                upSum[t] = __fmaf_rn(b1, x0.y, upSum[t]);
                upSum[t] = __fmaf_rn(b2, x0.z, upSum[t]);
                upSum[t] = __fmaf_rn(b3, x0.w, upSum[t]);
                upSum[t] = __fmaf_rn(b4, x1.x, upSum[t]);
                upSum[t] = __fmaf_rn(b5, x1.y, upSum[t]);
                upSum[t] = __fmaf_rn(b6, x1.z, upSum[t]);
                upSum[t] = __fmaf_rn(b7, x1.w, upSum[t]);
            }
        }
    }
    for (int i = vecCols + lane; i < cols; i += 32) {
        const float a = shared_bf16(weight[i]);
        const float b = Pair ? shared_bf16(up[i]) : 0.0f;
        #pragma unroll
        for (int t = 0; t < Tile; ++t) {
            if (t >= valid) continue;
            const float x = input[t * cols + i];
            sum[t] = __fmaf_rn(a, x, sum[t]);
            if (Pair) upSum[t] = __fmaf_rn(b, x, upSum[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < Tile; ++t) {
        if (t >= valid) continue;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], off);
            if (Pair) upSum[t] += __shfl_xor_sync(0xffffffffu, upSum[t], off);
        }
    }
}

template <int Tile>
static __device__ void shared_gate_up(const unsigned short* __restrict__ gate, const unsigned short* __restrict__ up,
        const unsigned short* __restrict__ score, const float* __restrict__ input, float* __restrict__ act, float* __restrict__ coefficient,
        int hidden, int width, int tokens, int avx) {
    (void)avx;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row > width) return;
    const int lane = threadIdx.x & 31;
    const int first = blockIdx.y * Tile;
    const int valid = min(Tile, tokens - first);
    input += first * hidden;
    float a[Tile] = {}, b[Tile] = {};
    if (row == width) {
        shared_dot_warp<Tile, false>(score, nullptr, input, hidden, valid, lane, a, b);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < Tile; ++t) if (t < valid) coefficient[first + t] = sigmoid(a[t]);
        }
    } else {
        shared_dot_warp<Tile, true>(gate + row * hidden, up + row * hidden, input, hidden, valid, lane, a, b);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < Tile; ++t) if (t < valid) act[(first + t) * width + row] = a[t] * sigmoid(a[t]) * b[t];
        }
    }
}

extern "C" __global__ void eos_qwen4_shared_gate_up(const unsigned short* gate, const unsigned short* up,
        const unsigned short* score, const float* input, float* act, float* coefficient,
        int hidden, int width, int tokens, int avx) {
    if (gridDim.y == tokens) shared_gate_up<1>(gate, up, score, input, act, coefficient, hidden, width, tokens, avx);
    else shared_gate_up<16>(gate, up, score, input, act, coefficient, hidden, width, tokens, avx);
}

extern "C" __global__ void eos_qwen4_shared_gate_up_quad(const unsigned short* gate, const unsigned short* up,
        const unsigned short* score, const float* input, float* act, float* coefficient,
        int hidden, int width, int tokens, int avx) {
    shared_gate_up<4>(gate, up, score, input, act, coefficient, hidden, width, tokens, avx);
}

extern "C" __global__ void eos_qwen4_shared_gate_up_batch(const unsigned short* gate, const unsigned short* up,
        const unsigned short* score, const float* input, float* act, float* coefficient,
        int hidden, int width, int tokens, int avx) {
    shared_gate_up<8>(gate, up, score, input, act, coefficient, hidden, width, tokens, avx);
}

extern "C" __global__ void eos_qwen4_shared_gate_up_pair(const unsigned short* gate, const unsigned short* up,
        const unsigned short* score, const float* input, float* act, float* coefficient,
        int hidden, int width, int tokens, int avx) {
    shared_gate_up<2>(gate, up, score, input, act, coefficient, hidden, width, tokens, avx);
}

extern "C" __global__ void eos_qwen4_shared_gate_up_triple(const unsigned short* gate, const unsigned short* up,
        const unsigned short* score, const float* input, float* act, float* coefficient,
        int hidden, int width, int tokens, int avx) {
    shared_gate_up<3>(gate, up, score, input, act, coefficient, hidden, width, tokens, avx);
}

template <int Tile>
static __device__ void shared_down(const unsigned short* __restrict__ down, const float* __restrict__ act, const float* __restrict__ coefficient,
        float* __restrict__ output, int hidden, int width, int tokens, int overwrite) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= hidden) return;
    const int lane = threadIdx.x & 31;
    const int first = blockIdx.y * Tile;
    const int valid = min(Tile, tokens - first);
    float a[Tile] = {}, unused[Tile] = {};
    shared_dot_warp<Tile, false>(down + row * width, nullptr, act + first * width, width, valid, lane, a, unused);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < Tile; ++t) {
            if (t < valid) {
                const float val = a[t] * coefficient[first + t];
                if (overwrite) output[(first + t) * hidden + row] = val;
                else output[(first + t) * hidden + row] += val;
            }
        }
    }
}

extern "C" __global__ void eos_qwen4_shared_down(const unsigned short* down, const float* act, const float* coefficient,
        float* output, int hidden, int width, int tokens, int overwrite) {
    if (gridDim.y == tokens) shared_down<1>(down, act, coefficient, output, hidden, width, tokens, overwrite);
    else shared_down<16>(down, act, coefficient, output, hidden, width, tokens, overwrite);
}

extern "C" __global__ void eos_qwen4_shared_down_quad(const unsigned short* down, const float* act, const float* coefficient,
        float* output, int hidden, int width, int tokens, int overwrite) {
    shared_down<4>(down, act, coefficient, output, hidden, width, tokens, overwrite);
}

extern "C" __global__ void eos_qwen4_shared_down_batch(const unsigned short* down, const float* act, const float* coefficient,
        float* output, int hidden, int width, int tokens, int overwrite) {
    shared_down<8>(down, act, coefficient, output, hidden, width, tokens, overwrite);
}

extern "C" __global__ void eos_qwen4_shared_down_pair(const unsigned short* down, const float* act, const float* coefficient,
        float* output, int hidden, int width, int tokens, int overwrite) {
    shared_down<2>(down, act, coefficient, output, hidden, width, tokens, overwrite);
}

extern "C" __global__ void eos_qwen4_shared_down_triple(const unsigned short* down, const float* act, const float* coefficient,
        float* output, int hidden, int width, int tokens, int overwrite) {
    shared_down<3>(down, act, coefficient, output, hidden, width, tokens, overwrite);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ unsigned short shared_f32_to_bf16(float f) {
    unsigned short b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(f));
    return b;
}

static __device__ __forceinline__ void shared_split_bf16x3_pair(
        float f0, float f1, unsigned int& p0, unsigned int& p1, unsigned int& p2) {
    const unsigned short a0 = shared_f32_to_bf16(f0);
    const float ra1 = f0 - shared_bf16(a0);
    const unsigned short a1 = shared_f32_to_bf16(ra1);
    const unsigned short a2 = shared_f32_to_bf16(ra1 - shared_bf16(a1));

    const unsigned short b0 = shared_f32_to_bf16(f1);
    const float rb1 = f1 - shared_bf16(b0);
    const unsigned short b1 = shared_f32_to_bf16(rb1);
    const unsigned short b2 = shared_f32_to_bf16(rb1 - shared_bf16(b1));

    p0 = (unsigned int)a0 | ((unsigned int)b0 << 16);
    p1 = (unsigned int)a1 | ((unsigned int)b1 << 16);
    p2 = (unsigned int)a2 | ((unsigned int)b2 << 16);
}
#endif

// Shared expert gate/up prefill GEMM (BM=64, BN=64, BK=16, 256 threads):
// Uses native sm_80+ 3-slice BF16 m16n8k16 Tensor Cores (full 24-bit FP32 precision!)
// with compute_75 LDS.128 FP32 fallback.
extern "C" __global__ void eos_qwen4_shared_gate_up_gemm(
        const unsigned short* __restrict__ gate, const unsigned short* __restrict__ up,
        const unsigned short* __restrict__ score, const float* __restrict__ input,
        float* __restrict__ act, float* __restrict__ coefficient,
        int hidden, int width, int tokens) {
    const int tid = threadIdx.x; // 0..255
    const int firstRow = blockIdx.x * 64;
    const int firstTok = blockIdx.y * 64;
    if (firstRow > width || firstTok >= tokens) return;

    // Dedicated tail block handles the single score row (row == width) cleanly.
    if (firstRow == width) {
        const int warp = tid >> 5, lane = tid & 31;
        const int valid = min(64, tokens - firstTok);
        for (int t = warp; t < valid; t += 8) {
            float sum = 0.0f;
            const float* x = input + (size_t)(firstTok + t) * hidden;
            for (int c = lane * 4; c < hidden; c += 128) {
                const uint2 sw = __ldg(reinterpret_cast<const uint2*>(score + c));
                const float4 xv = __ldg(reinterpret_cast<const float4*>(x + c));
                sum = __fmaf_rn(shared_bf16((unsigned short)(sw.x & 0xffffu)), xv.x, sum);
                sum = __fmaf_rn(shared_bf16((unsigned short)(sw.x >> 16)), xv.y, sum);
                sum = __fmaf_rn(shared_bf16((unsigned short)(sw.y & 0xffffu)), xv.z, sum);
                sum = __fmaf_rn(shared_bf16((unsigned short)(sw.y >> 16)), xv.w, sum);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (lane == 0) coefficient[firstTok + t] = sigmoid(sum);
        }
        return;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // BK=32 with padded stride 40 shorts (80 B = 20 banks -> 0 bank conflicts, 16-byte uint4 LDG.128/STS.128, 2x fewer barriers).
    __shared__ __align__(16) unsigned short gSmem[64][40];
    __shared__ __align__(16) unsigned short uSmem[64][40];
    __shared__ __align__(16) unsigned short x0Smem[64][40];
    __shared__ __align__(16) unsigned short x1Smem[64][40];
    __shared__ __align__(16) unsigned short x2Smem[64][40];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 1; // 0..3 -> 16 rows
    const int warpN = warp & 1;  // 0..1 -> 32 tokens (4 N=8 tiles)
    const int groupID = lane >> 2;
    const int laneInGrp = lane & 3;
    const int rBase = warpM * 16;
    const int tBase = warpN * 32;

    float accG[4][4] = {};
    float accU[4][4] = {};

    const int loadRow = tid >> 2;     // 0..63
    const int loadK8 = (tid & 3) * 8; // 0, 8, 16, 24
    const int rowIdx = firstRow + loadRow;
    const int tokIdx = firstTok + loadRow;

    for (int k0 = 0; k0 < hidden; k0 += 32) {
        if (rowIdx < width) {
            *reinterpret_cast<uint4*>(&gSmem[loadRow][loadK8]) =
                __ldg(reinterpret_cast<const uint4*>(gate + (size_t)rowIdx * hidden + k0 + loadK8));
            *reinterpret_cast<uint4*>(&uSmem[loadRow][loadK8]) =
                __ldg(reinterpret_cast<const uint4*>(up + (size_t)rowIdx * hidden + k0 + loadK8));
        } else {
            *reinterpret_cast<uint4*>(&gSmem[loadRow][loadK8]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&uSmem[loadRow][loadK8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tokIdx < tokens) {
            const float* inPtr = input + (size_t)tokIdx * hidden + k0 + loadK8;
            const float4 xv0 = __ldg(reinterpret_cast<const float4*>(inPtr));
            const float4 xv1 = __ldg(reinterpret_cast<const float4*>(inPtr + 4));
            unsigned int p0a, p1a, p2a, p0b, p1b, p2b, p0c, p1c, p2c, p0d, p1d, p2d;
            shared_split_bf16x3_pair(xv0.x, xv0.y, p0a, p1a, p2a);
            shared_split_bf16x3_pair(xv0.z, xv0.w, p0b, p1b, p2b);
            shared_split_bf16x3_pair(xv1.x, xv1.y, p0c, p1c, p2c);
            shared_split_bf16x3_pair(xv1.z, xv1.w, p0d, p1d, p2d);
            *reinterpret_cast<uint4*>(&x0Smem[loadRow][loadK8]) = make_uint4(p0a, p0b, p0c, p0d);
            *reinterpret_cast<uint4*>(&x1Smem[loadRow][loadK8]) = make_uint4(p1a, p1b, p1c, p1d);
            *reinterpret_cast<uint4*>(&x2Smem[loadRow][loadK8]) = make_uint4(p2a, p2b, p2c, p2d);
        } else {
            *reinterpret_cast<uint4*>(&x0Smem[loadRow][loadK8]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&x1Smem[loadRow][loadK8]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&x2Smem[loadRow][loadK8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kLo = ks * 16 + laneInGrp * 2;
            const int kHi = kLo + 8;
            const unsigned int g0 = *reinterpret_cast<const unsigned int*>(&gSmem[rBase + groupID][kLo]);
            const unsigned int g1 = *reinterpret_cast<const unsigned int*>(&gSmem[rBase + groupID + 8][kLo]);
            const unsigned int g2 = *reinterpret_cast<const unsigned int*>(&gSmem[rBase + groupID][kHi]);
            const unsigned int g3 = *reinterpret_cast<const unsigned int*>(&gSmem[rBase + groupID + 8][kHi]);
            const unsigned int u0 = *reinterpret_cast<const unsigned int*>(&uSmem[rBase + groupID][kLo]);
            const unsigned int u1 = *reinterpret_cast<const unsigned int*>(&uSmem[rBase + groupID + 8][kLo]);
            const unsigned int u2 = *reinterpret_cast<const unsigned int*>(&uSmem[rBase + groupID][kHi]);
            const unsigned int u3 = *reinterpret_cast<const unsigned int*>(&uSmem[rBase + groupID + 8][kHi]);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int bTok = tBase + nt * 8 + groupID;
                const unsigned int b0a = *reinterpret_cast<const unsigned int*>(&x0Smem[bTok][kLo]);
                const unsigned int b0b = *reinterpret_cast<const unsigned int*>(&x0Smem[bTok][kHi]);
                const unsigned int b1a = *reinterpret_cast<const unsigned int*>(&x1Smem[bTok][kLo]);
                const unsigned int b1b = *reinterpret_cast<const unsigned int*>(&x1Smem[bTok][kHi]);
                const unsigned int b2a = *reinterpret_cast<const unsigned int*>(&x2Smem[bTok][kLo]);
                const unsigned int b2b = *reinterpret_cast<const unsigned int*>(&x2Smem[bTok][kHi]);
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(accG[nt][0]), "+f"(accG[nt][1]), "+f"(accG[nt][2]), "+f"(accG[nt][3])
                    : "r"(g0), "r"(g1), "r"(g2), "r"(g3), "r"(b0a), "r"(b0b));
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(accG[nt][0]), "+f"(accG[nt][1]), "+f"(accG[nt][2]), "+f"(accG[nt][3])
                    : "r"(g0), "r"(g1), "r"(g2), "r"(g3), "r"(b1a), "r"(b1b));
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(accG[nt][0]), "+f"(accG[nt][1]), "+f"(accG[nt][2]), "+f"(accG[nt][3])
                    : "r"(g0), "r"(g1), "r"(g2), "r"(g3), "r"(b2a), "r"(b2b));
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(accU[nt][0]), "+f"(accU[nt][1]), "+f"(accU[nt][2]), "+f"(accU[nt][3])
                    : "r"(u0), "r"(u1), "r"(u2), "r"(u3), "r"(b0a), "r"(b0b));
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(accU[nt][0]), "+f"(accU[nt][1]), "+f"(accU[nt][2]), "+f"(accU[nt][3])
                    : "r"(u0), "r"(u1), "r"(u2), "r"(u3), "r"(b1a), "r"(b1b));
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(accU[nt][0]), "+f"(accU[nt][1]), "+f"(accU[nt][2]), "+f"(accU[nt][3])
                    : "r"(u0), "r"(u1), "r"(u2), "r"(u3), "r"(b2a), "r"(b2b));
            }
        }
        __syncthreads();
    }

    const int r0 = firstRow + rBase + groupID;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int t0 = firstTok + tBase + nt * 8 + laneInGrp * 2;
        const int t1 = t0 + 1;
        if (r0 < width) {
            if (t0 < tokens) { const float g = accG[nt][0]; act[(size_t)t0 * width + r0] = g * sigmoid(g) * accU[nt][0]; }
            if (t1 < tokens) { const float g = accG[nt][1]; act[(size_t)t1 * width + r0] = g * sigmoid(g) * accU[nt][1]; }
        }
        if (r1 < width) {
            if (t0 < tokens) { const float g = accG[nt][2]; act[(size_t)t0 * width + r1] = g * sigmoid(g) * accU[nt][2]; }
            if (t1 < tokens) { const float g = accG[nt][3]; act[(size_t)t1 * width + r1] = g * sigmoid(g) * accU[nt][3]; }
        }
    }
#else
    __shared__ __align__(16) float gSmem[16][64];
    __shared__ __align__(16) float uSmem[16][64];
    __shared__ __align__(16) float xSmem[16][64];

    const int tm = tid & 15; // 0..15 -> 4 rows: tm*4..tm*4+3
    const int tn = tid >> 4; // 0..15 -> 4 toks: tn*4..tn*4+3
    float accG[4][4] = {};
    float accU[4][4] = {};

    const int loadRow = tid >> 2;        // 0..63
    const int loadK4 = (tid & 3) * 4;    // 0, 4, 8, 12
    const int rowIdx = firstRow + loadRow;
    const int tokIdx = firstTok + loadRow;

    for (int k0 = 0; k0 < hidden; k0 += 16) {
        if (rowIdx < width) {
            const uint2 gw = __ldg(reinterpret_cast<const uint2*>(gate + (size_t)rowIdx * hidden + k0 + loadK4));
            const uint2 uw = __ldg(reinterpret_cast<const uint2*>(up + (size_t)rowIdx * hidden + k0 + loadK4));
            gSmem[loadK4 + 0][loadRow] = shared_bf16((unsigned short)(gw.x & 0xffffu));
            gSmem[loadK4 + 1][loadRow] = shared_bf16((unsigned short)(gw.x >> 16));
            gSmem[loadK4 + 2][loadRow] = shared_bf16((unsigned short)(gw.y & 0xffffu));
            gSmem[loadK4 + 3][loadRow] = shared_bf16((unsigned short)(gw.y >> 16));
            uSmem[loadK4 + 0][loadRow] = shared_bf16((unsigned short)(uw.x & 0xffffu));
            uSmem[loadK4 + 1][loadRow] = shared_bf16((unsigned short)(uw.x >> 16));
            uSmem[loadK4 + 2][loadRow] = shared_bf16((unsigned short)(uw.y & 0xffffu));
            uSmem[loadK4 + 3][loadRow] = shared_bf16((unsigned short)(uw.y >> 16));
        } else {
            gSmem[loadK4 + 0][loadRow] = 0.0f; gSmem[loadK4 + 1][loadRow] = 0.0f;
            gSmem[loadK4 + 2][loadRow] = 0.0f; gSmem[loadK4 + 3][loadRow] = 0.0f;
            uSmem[loadK4 + 0][loadRow] = 0.0f; uSmem[loadK4 + 1][loadRow] = 0.0f;
            uSmem[loadK4 + 2][loadRow] = 0.0f; uSmem[loadK4 + 3][loadRow] = 0.0f;
        }
        if (tokIdx < tokens) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(input + (size_t)tokIdx * hidden + k0 + loadK4));
            xSmem[loadK4 + 0][loadRow] = xv.x;
            xSmem[loadK4 + 1][loadRow] = xv.y;
            xSmem[loadK4 + 2][loadRow] = xv.z;
            xSmem[loadK4 + 3][loadRow] = xv.w;
        } else {
            xSmem[loadK4 + 0][loadRow] = 0.0f; xSmem[loadK4 + 1][loadRow] = 0.0f;
            xSmem[loadK4 + 2][loadRow] = 0.0f; xSmem[loadK4 + 3][loadRow] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float4 gv = *reinterpret_cast<const float4*>(&gSmem[k][tm * 4]);
            const float4 uv = *reinterpret_cast<const float4*>(&uSmem[k][tm * 4]);
            const float4 xv = *reinterpret_cast<const float4*>(&xSmem[k][tn * 4]);
            accG[0][0] = __fmaf_rn(gv.x, xv.x, accG[0][0]); accG[0][1] = __fmaf_rn(gv.x, xv.y, accG[0][1]);
            accG[0][2] = __fmaf_rn(gv.x, xv.z, accG[0][2]); accG[0][3] = __fmaf_rn(gv.x, xv.w, accG[0][3]);
            accG[1][0] = __fmaf_rn(gv.y, xv.x, accG[1][0]); accG[1][1] = __fmaf_rn(gv.y, xv.y, accG[1][1]);
            accG[1][2] = __fmaf_rn(gv.y, xv.z, accG[1][2]); accG[1][3] = __fmaf_rn(gv.y, xv.w, accG[1][3]);
            accG[2][0] = __fmaf_rn(gv.z, xv.x, accG[2][0]); accG[2][1] = __fmaf_rn(gv.z, xv.y, accG[2][1]);
            accG[2][2] = __fmaf_rn(gv.z, xv.z, accG[2][2]); accG[2][3] = __fmaf_rn(gv.z, xv.w, accG[2][3]);
            accG[3][0] = __fmaf_rn(gv.w, xv.x, accG[3][0]); accG[3][1] = __fmaf_rn(gv.w, xv.y, accG[3][1]);
            accG[3][2] = __fmaf_rn(gv.w, xv.z, accG[3][2]); accG[3][3] = __fmaf_rn(gv.w, xv.w, accG[3][3]);

            accU[0][0] = __fmaf_rn(uv.x, xv.x, accU[0][0]); accU[0][1] = __fmaf_rn(uv.x, xv.y, accU[0][1]);
            accU[0][2] = __fmaf_rn(uv.x, xv.z, accU[0][2]); accU[0][3] = __fmaf_rn(uv.x, xv.w, accU[0][3]);
            accU[1][0] = __fmaf_rn(uv.y, xv.x, accU[1][0]); accU[1][1] = __fmaf_rn(uv.y, xv.y, accU[1][1]);
            accU[1][2] = __fmaf_rn(uv.y, xv.z, accU[1][2]); accU[1][3] = __fmaf_rn(uv.y, xv.w, accU[1][3]);
            accU[2][0] = __fmaf_rn(uv.z, xv.x, accU[2][0]); accU[2][1] = __fmaf_rn(uv.z, xv.y, accU[2][1]);
            accU[2][2] = __fmaf_rn(uv.z, xv.z, accU[2][2]); accU[2][3] = __fmaf_rn(uv.z, xv.w, accU[2][3]);
            accU[3][0] = __fmaf_rn(uv.w, xv.x, accU[3][0]); accU[3][1] = __fmaf_rn(uv.w, xv.y, accU[3][1]);
            accU[3][2] = __fmaf_rn(uv.w, xv.z, accU[3][2]); accU[3][3] = __fmaf_rn(uv.w, xv.w, accU[3][3]);
        }
        __syncthreads();
    }

    const int rBase = firstRow + tm * 4;
    const int tBase = firstTok + tn * 4;
    #pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
        const int r = rBase + mr;
        if (r < width) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t = tBase + nt;
                if (t < tokens) {
                    const float g = accG[mr][nt];
                    act[(size_t)t * width + r] = g * sigmoid(g) * accU[mr][nt];
                }
            }
        }
    }
#endif
}
extern "C" __global__ void eos_qwen4_shared_down_gemm(
        const unsigned short* __restrict__ down, const float* __restrict__ act,
        const float* __restrict__ coefficient, float* __restrict__ output,
        int hidden, int width, int tokens) {
    const int tid = threadIdx.x;
    const int firstRow = blockIdx.x * 64;
    const int firstTok = blockIdx.y * 64;
    if (firstRow >= hidden || firstTok >= tokens) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short wSmem[64][40];
    __shared__ __align__(16) unsigned short x0Smem[64][40];
    __shared__ __align__(16) unsigned short x1Smem[64][40];
    __shared__ __align__(16) unsigned short x2Smem[64][40];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 1;
    const int warpN = warp & 1;
    const int groupID = lane >> 2;
    const int laneInGrp = lane & 3;
    const int rBase = warpM * 16;
    const int tBase = warpN * 32;

    float acc[4][4] = {};

    const int loadRow = tid >> 2;
    const int loadK8 = (tid & 3) * 8;
    const int rowIdx = firstRow + loadRow;
    const int tokIdx = firstTok + loadRow;

    for (int k0 = 0; k0 < width; k0 += 32) {
        if (rowIdx < hidden) {
            *reinterpret_cast<uint4*>(&wSmem[loadRow][loadK8]) =
                __ldg(reinterpret_cast<const uint4*>(down + (size_t)rowIdx * width + k0 + loadK8));
        } else {
            *reinterpret_cast<uint4*>(&wSmem[loadRow][loadK8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tokIdx < tokens) {
            const float* inPtr = act + (size_t)tokIdx * width + k0 + loadK8;
            const float4 xv0 = __ldg(reinterpret_cast<const float4*>(inPtr));
            const float4 xv1 = __ldg(reinterpret_cast<const float4*>(inPtr + 4));
            unsigned int p0a, p1a, p2a, p0b, p1b, p2b, p0c, p1c, p2c, p0d, p1d, p2d;
            shared_split_bf16x3_pair(xv0.x, xv0.y, p0a, p1a, p2a);
            shared_split_bf16x3_pair(xv0.z, xv0.w, p0b, p1b, p2b);
            shared_split_bf16x3_pair(xv1.x, xv1.y, p0c, p1c, p2c);
            shared_split_bf16x3_pair(xv1.z, xv1.w, p0d, p1d, p2d);
            *reinterpret_cast<uint4*>(&x0Smem[loadRow][loadK8]) = make_uint4(p0a, p0b, p0c, p0d);
            *reinterpret_cast<uint4*>(&x1Smem[loadRow][loadK8]) = make_uint4(p1a, p1b, p1c, p1d);
            *reinterpret_cast<uint4*>(&x2Smem[loadRow][loadK8]) = make_uint4(p2a, p2b, p2c, p2d);
        } else {
            *reinterpret_cast<uint4*>(&x0Smem[loadRow][loadK8]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&x1Smem[loadRow][loadK8]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&x2Smem[loadRow][loadK8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kLo = ks * 16 + laneInGrp * 2;
            const int kHi = kLo + 8;
            const unsigned int w0 = *reinterpret_cast<const unsigned int*>(&wSmem[rBase + groupID][kLo]);
            const unsigned int w1 = *reinterpret_cast<const unsigned int*>(&wSmem[rBase + groupID + 8][kLo]);
            const unsigned int w2 = *reinterpret_cast<const unsigned int*>(&wSmem[rBase + groupID][kHi]);
            const unsigned int w3 = *reinterpret_cast<const unsigned int*>(&wSmem[rBase + groupID + 8][kHi]);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int bTok = tBase + nt * 8 + groupID;
                const unsigned int b0a = *reinterpret_cast<const unsigned int*>(&x0Smem[bTok][kLo]);
                const unsigned int b0b = *reinterpret_cast<const unsigned int*>(&x0Smem[bTok][kHi]);
                const unsigned int b1a = *reinterpret_cast<const unsigned int*>(&x1Smem[bTok][kLo]);
                const unsigned int b1b = *reinterpret_cast<const unsigned int*>(&x1Smem[bTok][kHi]);
                const unsigned int b2a = *reinterpret_cast<const unsigned int*>(&x2Smem[bTok][kLo]);
                const unsigned int b2b = *reinterpret_cast<const unsigned int*>(&x2Smem[bTok][kHi]);
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(b0a), "r"(b0b));
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(b1a), "r"(b1b));
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(b2a), "r"(b2b));
            }
        }
        __syncthreads();
    }

    const int r0 = firstRow + rBase + groupID;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int t0 = firstTok + tBase + nt * 8 + laneInGrp * 2;
        const int t1 = t0 + 1;
        const float c0 = t0 < tokens ? __ldg(coefficient + t0) : 0.0f;
        const float c1 = t1 < tokens ? __ldg(coefficient + t1) : 0.0f;
        if (r0 < hidden) {
            if (t0 < tokens) output[(size_t)t0 * hidden + r0] += acc[nt][0] * c0;
            if (t1 < tokens) output[(size_t)t1 * hidden + r0] += acc[nt][1] * c1;
        }
        if (r1 < hidden) {
            if (t0 < tokens) output[(size_t)t0 * hidden + r1] += acc[nt][2] * c0;
            if (t1 < tokens) output[(size_t)t1 * hidden + r1] += acc[nt][3] * c1;
        }
    }
#else
    __shared__ __align__(16) float wSmem[16][64];
    __shared__ __align__(16) float xSmem[16][64];

    const int tm = tid & 15;
    const int tn = tid >> 4;
    float acc[4][4] = {};

    const int loadRow = tid >> 2;
    const int loadK4 = (tid & 3) * 4;
    const int rowIdx = firstRow + loadRow;
    const int tokIdx = firstTok + loadRow;

    for (int k0 = 0; k0 < width; k0 += 16) {
        if (rowIdx < hidden) {
            const uint2 dw = __ldg(reinterpret_cast<const uint2*>(down + (size_t)rowIdx * width + k0 + loadK4));
            wSmem[loadK4 + 0][loadRow] = shared_bf16((unsigned short)(dw.x & 0xffffu));
            wSmem[loadK4 + 1][loadRow] = shared_bf16((unsigned short)(dw.x >> 16));
            wSmem[loadK4 + 2][loadRow] = shared_bf16((unsigned short)(dw.y & 0xffffu));
            wSmem[loadK4 + 3][loadRow] = shared_bf16((unsigned short)(dw.y >> 16));
        } else {
            wSmem[loadK4 + 0][loadRow] = 0.0f; wSmem[loadK4 + 1][loadRow] = 0.0f;
            wSmem[loadK4 + 2][loadRow] = 0.0f; wSmem[loadK4 + 3][loadRow] = 0.0f;
        }
        if (tokIdx < tokens) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(act + (size_t)tokIdx * width + k0 + loadK4));
            xSmem[loadK4 + 0][loadRow] = xv.x;
            xSmem[loadK4 + 1][loadRow] = xv.y;
            xSmem[loadK4 + 2][loadRow] = xv.z;
            xSmem[loadK4 + 3][loadRow] = xv.w;
        } else {
            xSmem[loadK4 + 0][loadRow] = 0.0f; xSmem[loadK4 + 1][loadRow] = 0.0f;
            xSmem[loadK4 + 2][loadRow] = 0.0f; xSmem[loadK4 + 3][loadRow] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float4 wv = *reinterpret_cast<const float4*>(&wSmem[k][tm * 4]);
            const float4 xv = *reinterpret_cast<const float4*>(&xSmem[k][tn * 4]);
            acc[0][0] = __fmaf_rn(wv.x, xv.x, acc[0][0]); acc[0][1] = __fmaf_rn(wv.x, xv.y, acc[0][1]);
            acc[0][2] = __fmaf_rn(wv.x, xv.z, acc[0][2]); acc[0][3] = __fmaf_rn(wv.x, xv.w, acc[0][3]);
            acc[1][0] = __fmaf_rn(wv.y, xv.x, acc[1][0]); acc[1][1] = __fmaf_rn(wv.y, xv.y, acc[1][1]);
            acc[1][2] = __fmaf_rn(wv.y, xv.z, acc[1][2]); acc[1][3] = __fmaf_rn(wv.y, xv.w, acc[1][3]);
            acc[2][0] = __fmaf_rn(wv.z, xv.x, acc[2][0]); acc[2][1] = __fmaf_rn(wv.z, xv.y, acc[2][1]);
            acc[2][2] = __fmaf_rn(wv.z, xv.z, acc[2][2]); acc[2][3] = __fmaf_rn(wv.z, xv.w, acc[2][3]);
            acc[3][0] = __fmaf_rn(wv.w, xv.x, acc[3][0]); acc[3][1] = __fmaf_rn(wv.w, xv.y, acc[3][1]);
            acc[3][2] = __fmaf_rn(wv.w, xv.z, acc[3][2]); acc[3][3] = __fmaf_rn(wv.w, xv.w, acc[3][3]);
        }
        __syncthreads();
    }

    const int rBase = firstRow + tm * 4;
    const int tBase = firstTok + tn * 4;
    float coef[4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int t = tBase + nt;
        coef[nt] = t < tokens ? coefficient[t] : 0.0f;
    }
    #pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
        const int r = rBase + mr;
        if (r < hidden) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t = tBase + nt;
                if (t < tokens) {
                    output[(size_t)t * hidden + r] += acc[mr][nt] * coef[nt];
                }
            }
        }
    }
#endif
}

// Fast score sigmoid projection for Q4/NVFP4 shared experts.
extern "C" __global__ void eos_qwen4_shared_score(
        const unsigned short* __restrict__ score,
        const float* __restrict__ input,
        float* __restrict__ coefficient,
        int hidden, int tokens) {
    const int tok = blockIdx.x;
    if (tok >= tokens) return;
    const int tid = threadIdx.x;
    const float* x = input + (size_t)tok * hidden;
    float sum = 0.0f;
    for (int c = tid * 4; c + 3 < hidden; c += blockDim.x * 4) {
        const uint2 sw = __ldg(reinterpret_cast<const uint2*>(score + c));
        const float4 xv = __ldg(reinterpret_cast<const float4*>(x + c));
        sum = __fmaf_rn(shared_bf16((unsigned short)(sw.x & 0xffffu)), xv.x, sum);
        sum = __fmaf_rn(shared_bf16((unsigned short)(sw.x >> 16)), xv.y, sum);
        sum = __fmaf_rn(shared_bf16((unsigned short)(sw.y & 0xffffu)), xv.z, sum);
        sum = __fmaf_rn(shared_bf16((unsigned short)(sw.y >> 16)), xv.w, sum);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    __shared__ float warpSum[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) warpSum[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        const int warps = blockDim.x >> 5;
        for (int w = 0; w < warps; ++w) tot += warpSum[w];
        coefficient[tok] = sigmoid(tot);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void shared_bf16_tc8_accum(
        const unsigned short* __restrict__ weight,
        const float* __restrict__ input,
        float4* smem,
        int firstRow, int rows, int cols, int tokens,
        float& o0, float& o1, float& o2, float& o3) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int laneInGrp = lane & 3;
    const int r0 = firstRow + groupID;
    const int r1 = r0 + 8;
    const bool validR0 = r0 < rows;
    const bool validR1 = r1 < rows;
    const int kOff0 = laneInGrp * 2;
    const int kOff1 = kOff0 + 8;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int k0 = warp * 16; k0 < cols; k0 += 64) {
        unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (validR0) {
            const unsigned short* row0 = weight + (size_t)r0 * cols + k0;
            a0 = *reinterpret_cast<const unsigned int*>(row0 + kOff0);
            a2 = *reinterpret_cast<const unsigned int*>(row0 + kOff1);
        }
        if (validR1) {
            const unsigned short* row1 = weight + (size_t)r1 * cols + k0;
            a1 = *reinterpret_cast<const unsigned int*>(row1 + kOff0);
            a3 = *reinterpret_cast<const unsigned int*>(row1 + kOff1);
        }
        unsigned int b0Hi = 0u, b1Hi = 0u, b0Lo = 0u, b1Lo = 0u;
        if (groupID < tokens) {
            const float* xp = input + (size_t)groupID * cols + k0;
            const float2 f0 = *reinterpret_cast<const float2*>(xp + kOff0);
            const float2 f1 = *reinterpret_cast<const float2*>(xp + kOff1);
            const unsigned short h00 = shared_f32_to_bf16(f0.x);
            const unsigned short l00 = shared_f32_to_bf16(f0.x - shared_bf16(h00));
            const unsigned short h01 = shared_f32_to_bf16(f0.y);
            const unsigned short l01 = shared_f32_to_bf16(f0.y - shared_bf16(h01));
            b0Hi = (unsigned int)h00 | ((unsigned int)h01 << 16);
            b0Lo = (unsigned int)l00 | ((unsigned int)l01 << 16);

            const unsigned short h10 = shared_f32_to_bf16(f1.x);
            const unsigned short l10 = shared_f32_to_bf16(f1.x - shared_bf16(h10));
            const unsigned short h11 = shared_f32_to_bf16(f1.y);
            const unsigned short l11 = shared_f32_to_bf16(f1.y - shared_bf16(h11));
            b1Hi = (unsigned int)h10 | ((unsigned int)h11 << 16);
            b1Lo = (unsigned int)l10 | ((unsigned int)l11 << 16);
        }
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0Hi), "r"(b1Hi));
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0Lo), "r"(b1Lo));
    }
    if (warp > 0) smem[(warp - 1) * 32 + lane] = make_float4(d0, d1, d2, d3);
    __syncthreads();
    if (warp == 0) {
        const float4 s1 = smem[0 * 32 + lane];
        const float4 s2 = smem[1 * 32 + lane];
        const float4 s3 = smem[2 * 32 + lane];
        o0 = (d0 + s2.x) + (s1.x + s3.x);
        o1 = (d1 + s2.y) + (s1.y + s3.y);
        o2 = (d2 + s2.z) + (s1.z + s3.z);
        o3 = (d3 + s2.w) + (s1.w + s3.w);
    }
}
#endif

// Short-batch (2..8) BF16 2-slice Tensor Core shared expert gate+up+SwiGLU+score.
// Grid: ((width + 15)/16 + 1, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 8) void eos_qwen4_shared_gate_up_bf16_tc8(
        const unsigned short* __restrict__ gate,
        const unsigned short* __restrict__ up,
        const unsigned short* __restrict__ score,
        const float* __restrict__ input,
        float* __restrict__ act,
        float* __restrict__ coefficient,
        int hidden, int width, int tokens) {
    const int widthBlocks = (width + 15) >> 4;
    if (blockIdx.x == widthBlocks) {
        const int tid = threadIdx.x;
        const int warp = tid >> 5, lane = tid & 31;
        for (int tok = warp; tok < tokens; tok += 4) {
            const float* x = input + (size_t)tok * hidden;
            float sum = 0.0f;
            for (int c = lane * 4; c + 3 < hidden; c += 128) {
                const uint2 sw = __ldg(reinterpret_cast<const uint2*>(score + c));
                const float4 xv = __ldg(reinterpret_cast<const float4*>(x + c));
                sum = __fmaf_rn(shared_bf16((unsigned short)(sw.x & 0xffffu)), xv.x, sum);
                sum = __fmaf_rn(shared_bf16((unsigned short)(sw.x >> 16)), xv.y, sum);
                sum = __fmaf_rn(shared_bf16((unsigned short)(sw.y & 0xffffu)), xv.z, sum);
                sum = __fmaf_rn(shared_bf16((unsigned short)(sw.y >> 16)), xv.w, sum);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (lane == 0) coefficient[tok] = sigmoid(sum);
        }
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) float4 smem[3 * 32];
    const int firstRow = blockIdx.x * 16;
    if (firstRow >= width) return;
    float g0, g1, g2, g3, u0, u1, u2, u3;
    shared_bf16_tc8_accum(gate, input, smem, firstRow, width, hidden, tokens, g0, g1, g2, g3);
    __syncthreads();
    shared_bf16_tc8_accum(up, input, smem, firstRow, width, hidden, tokens, u0, u1, u2, u3);
    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int r0 = firstRow + (lane >> 2);
        const int r1 = r0 + 8;
        const int t0 = (lane & 3) * 2;
        const int t1 = t0 + 1;
        if (r0 < width) {
            if (t0 < tokens) act[(size_t)t0 * width + r0] = (g0 * sigmoid(g0)) * u0;
            if (t1 < tokens) act[(size_t)t1 * width + r0] = (g1 * sigmoid(g1)) * u1;
        }
        if (r1 < width) {
            if (t0 < tokens) act[(size_t)t0 * width + r1] = (g2 * sigmoid(g2)) * u2;
            if (t1 < tokens) act[(size_t)t1 * width + r1] = (g3 * sigmoid(g3)) * u3;
        }
    }
#else
    (void)gate; (void)up; (void)score; (void)input; (void)act; (void)coefficient; (void)hidden; (void)width; (void)tokens;
#endif
}

// Short-batch (2..8) BF16 2-slice Tensor Core shared expert down + weighted residual add.
extern "C" __global__ __launch_bounds__(128, 8) void eos_qwen4_shared_down_bf16_tc8(
        const unsigned short* __restrict__ down,
        const float* __restrict__ act,
        const float* __restrict__ coefficient,
        float* __restrict__ output,
        int hidden, int width, int tokens, int overwrite) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) float4 smem[3 * 32];
    const int firstRow = blockIdx.x * 16;
    if (firstRow >= hidden) return;
    float o0, o1, o2, o3;
    shared_bf16_tc8_accum(down, act, smem, firstRow, hidden, width, tokens, o0, o1, o2, o3);
    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int r0 = firstRow + (lane >> 2);
        const int r1 = r0 + 8;
        const int t0 = (lane & 3) * 2;
        const int t1 = t0 + 1;
        const float c0 = (t0 < tokens) ? __ldg(coefficient + t0) : 0.0f;
        const float c1 = (t1 < tokens) ? __ldg(coefficient + t1) : 0.0f;
        if (r0 < hidden) {
            if (t0 < tokens) { const float v = o0 * c0; if (overwrite) output[(size_t)t0 * hidden + r0] = v; else output[(size_t)t0 * hidden + r0] += v; }
            if (t1 < tokens) { const float v = o1 * c1; if (overwrite) output[(size_t)t1 * hidden + r0] = v; else output[(size_t)t1 * hidden + r0] += v; }
        }
        if (r1 < hidden) {
            if (t0 < tokens) { const float v = o2 * c0; if (overwrite) output[(size_t)t0 * hidden + r1] = v; else output[(size_t)t0 * hidden + r1] += v; }
            if (t1 < tokens) { const float v = o3 * c1; if (overwrite) output[(size_t)t1 * hidden + r1] = v; else output[(size_t)t1 * hidden + r1] += v; }
        }
    }
#else
    (void)down; (void)act; (void)coefficient; (void)output; (void)hidden; (void)width; (void)tokens; (void)overwrite;
#endif
}

// Q4 INT8 TC8 shared expert gate+up+SwiGLU for tokens = 2..64 (grid.y = (tokens+7)/8).
extern "C" __global__ __launch_bounds__(128, 8) void eos_qwen4_shared_q4_gate_up_tc8(
        const unsigned char* __restrict__ gate,
        const unsigned char* __restrict__ up,
        const signed char* __restrict__ inputQ,
        const float* __restrict__ inputScales,
        float* __restrict__ act,
        int hidden, int width, int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) float4 smem[3 * 32];
    const int firstRow = blockIdx.x * 16;
    const int tokBase = blockIdx.y * 8;
    const int remTok = tokens - tokBase;
    if (remTok <= 0 || firstRow >= width) return;
    const int tileTok = remTok < 8 ? remTok : 8;
    inputQ += (size_t)tokBase * hidden;
    inputScales += (size_t)tokBase * (hidden >> 6);
    act += (size_t)tokBase * width;

    float g0, g1, g2, g3, u0, u1, u2, u3;
    q4_tc_tile16x8_accum(gate, inputQ, inputScales, smem, firstRow, width, hidden, tileTok, g0, g1, g2, g3);
    __syncthreads();
    q4_tc_tile16x8_accum(up, inputQ, inputScales, smem, firstRow, width, hidden, tileTok, u0, u1, u2, u3);
    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int r0 = firstRow + (lane >> 2);
        const int r1 = r0 + 8;
        const int t0 = (lane & 3) * 2;
        const int t1 = t0 + 1;
        if (r0 < width) {
            if (t0 < tileTok) act[(size_t)t0 * width + r0] = (g0 * sigmoid(g0)) * u0;
            if (t1 < tileTok) act[(size_t)t1 * width + r0] = (g1 * sigmoid(g1)) * u1;
        }
        if (r1 < width) {
            if (t0 < tileTok) act[(size_t)t0 * width + r1] = (g2 * sigmoid(g2)) * u2;
            if (t1 < tileTok) act[(size_t)t1 * width + r1] = (g3 * sigmoid(g3)) * u3;
        }
    }
#else
    (void)gate; (void)up; (void)inputQ; (void)inputScales; (void)act; (void)hidden; (void)width; (void)tokens;
#endif
}

// Q4 INT8 TC8 shared expert down + weighted residual add for tokens = 2..64.
extern "C" __global__ __launch_bounds__(128, 8) void eos_qwen4_shared_q4_down_tc8(
        const unsigned char* __restrict__ down,
        const signed char* __restrict__ actQ,
        const float* __restrict__ actScales,
        const float* __restrict__ coefficient,
        float* __restrict__ output,
        int hidden, int width, int tokens, int overwrite) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) float4 smem[3 * 32];
    const int firstRow = blockIdx.x * 16;
    const int tokBase = blockIdx.y * 8;
    const int remTok = tokens - tokBase;
    if (remTok <= 0 || firstRow >= hidden) return;
    const int tileTok = remTok < 8 ? remTok : 8;
    actQ += (size_t)tokBase * width;
    actScales += (size_t)tokBase * (width >> 6);
    coefficient += tokBase;
    output += (size_t)tokBase * hidden;

    float o0, o1, o2, o3;
    q4_tc_tile16x8_accum(down, actQ, actScales, smem, firstRow, hidden, width, tileTok, o0, o1, o2, o3);
    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int r0 = firstRow + (lane >> 2);
        const int r1 = r0 + 8;
        const int t0 = (lane & 3) * 2;
        const int t1 = t0 + 1;
        const float c0 = (t0 < tileTok) ? __ldg(coefficient + t0) : 0.0f;
        const float c1 = (t1 < tileTok) ? __ldg(coefficient + t1) : 0.0f;
        if (r0 < hidden) {
            if (t0 < tileTok) { const float v = o0 * c0; if (overwrite) output[(size_t)t0 * hidden + r0] = v; else output[(size_t)t0 * hidden + r0] += v; }
            if (t1 < tileTok) { const float v = o1 * c1; if (overwrite) output[(size_t)t1 * hidden + r0] = v; else output[(size_t)t1 * hidden + r0] += v; }
        }
        if (r1 < hidden) {
            if (t0 < tileTok) { const float v = o2 * c0; if (overwrite) output[(size_t)t0 * hidden + r1] = v; else output[(size_t)t0 * hidden + r1] += v; }
            if (t1 < tileTok) { const float v = o3 * c1; if (overwrite) output[(size_t)t1 * hidden + r1] = v; else output[(size_t)t1 * hidden + r1] += v; }
        }
    }
#else
    (void)down; (void)actQ; (void)actScales; (void)coefficient; (void)output; (void)hidden; (void)width; (void)tokens; (void)overwrite;
#endif
}

// Single-token Q4 shared expert SIMT kernels (token = 1).
extern "C" __global__ void eos_qwen4_shared_q4_gate_up_one(
        const unsigned char* __restrict__ gate,
        const unsigned char* __restrict__ up,
        const signed char* __restrict__ inputQ,
        const float* __restrict__ inputScales,
        float* __restrict__ act,
        int hidden, int width) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= width) return;
    const float g = q4_one_row(gate, inputQ, inputScales, row, width, hidden, lane, 0xffffffffu);
    const float u = q4_one_row(up, inputQ, inputScales, row, width, hidden, lane, 0xffffffffu);
    if (lane == 0) act[row] = (g * sigmoid(g)) * u;
}

extern "C" __global__ void eos_qwen4_shared_q4_down_one(
        const unsigned char* __restrict__ down,
        const signed char* __restrict__ actQ,
        const float* __restrict__ actScales,
        const float* __restrict__ coefficient,
        float* __restrict__ output,
        int hidden, int width, int overwrite) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= hidden) return;
    const float v = q4_one_row(down, actQ, actScales, row, hidden, width, lane, 0xffffffffu);
    if (lane == 0) {
        const float val = v * coefficient[0];
        if (overwrite) output[row] = val;
        else output[row] += val;
    }
}
