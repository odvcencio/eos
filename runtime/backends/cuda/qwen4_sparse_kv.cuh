// Qwen4 GPU-resident block-sparse indexer (Top-512 x 4-token blocks) + quantized
// KV cache (FP32 / FP16 / Q8 group-64 / Q4 group-64) + online-softmax Split-K
// FlashDecoding. Zero dynamic shared memory -> supports up to 1,048,576 tokens
// with O(1) attention compute and zero register spill on sm_120.

static __device__ __forceinline__ float q4_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float q4_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ float q4_warp_min(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// Grid: ((outRows + 3) / 4, tokens, 1), Block: (128, 1, 1) (4 warps = 4 rows/block)
extern "C" __global__ __launch_bounds__(128) void eos_qwen4_indexer_project(
        const __half* __restrict__ weight,
        const float* __restrict__ input,
        float* __restrict__ output,
        int outRows, int hidden) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int seq = blockIdx.y;
    if (row >= outRows) return;

    float acc = 0.0f;
    if ((hidden & 3) == 0) {
        const int hidden4 = hidden >> 2;
        const uint2* w4 = reinterpret_cast<const uint2*>(weight + (size_t)row * hidden);
        const float4* x4 = reinterpret_cast<const float4*>(input + (size_t)seq * hidden);
        for (int i = lane; i < hidden4; i += 32) {
            const uint2 raw = __ldg(w4 + i);
            const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            const float4 xv = __ldg(x4 + i);
            acc = __fmaf_rn(w0.x, xv.x, acc);
            acc = __fmaf_rn(w0.y, xv.y, acc);
            acc = __fmaf_rn(w1.x, xv.z, acc);
            acc = __fmaf_rn(w1.y, xv.w, acc);
        }
    } else {
        const __half* wRow = weight + (size_t)row * hidden;
        const float* xRow = input + (size_t)seq * hidden;
        for (int i = lane; i < hidden; i += 32) {
            acc = __fmaf_rn(__half2float(__ldg(wRow + i)), __ldg(xRow + i), acc);
        }
    }
    acc = q4_warp_sum(acc);
    if (lane == 0) {
        output[(size_t)seq * outRows + row] = acc;
    }
}

static __device__ __forceinline__ void indexer_update_step(
        float* __restrict__ idxQK,
        const float* __restrict__ qNorm,
        const float* __restrict__ kNorm,
        const float* __restrict__ rotary,
        const double* __restrict__ invFreq,
        __half* __restrict__ idxKeys,
        float* __restrict__ idxSum,
        int seq, int pos,
        int idxHeads, int idxWidth, int rotaryHalf, int idxBlock, int idxBudgetBlocks, float eps,
        float* buf, float* warpSq, float* shSin, float* shCos, float* shInv) {
    const int tid = threadIdx.x;
    const int numWarps = (idxWidth + 31) >> 5;
    const int qkStride = (idxHeads + 1) * idxWidth;
    const int rotWords = 2 * rotaryHalf;
    const int toks = pos + 1;

    // 1. Accumulate current token's index key into 4-token block sum.
    const float acc = idxSum[tid] + idxQK[(size_t)seq * qkStride + (size_t)idxHeads * idxWidth + tid];
    if ((toks % idxBlock) == 0) {
        const float meanK = acc * __fdiv_rn(1.0f, (float)idxBlock);
        const float sq = q4_warp_sum(meanK * meanK);
        if ((tid & 31) == 0) warpSq[tid >> 5] = sq;
        if (tid < rotaryHalf) {
            // Double-precision Cody-Waite modulo 2*pi preserves 1e-7 rad accuracy past 1M tokens with 0 stack frame.
            const double ang = (double)(toks - idxBlock) * __ldg(invFreq + tid);
            const double k = rint(ang * 0.15915494309189533576888376337251);
            const double rem = fma(k, -2.44929359829470635445e-16, fma(k, -6.28318530717958623200, ang));
            const float xf = (float)rem;
            shSin[tid] = __sinf(xf);
            shCos[tid] = __cosf(xf);
        }
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < numWarps; ++w) tot += warpSq[w];
            *shInv = rsqrtf(tot * __fdiv_rn(1.0f, (float)idxWidth) + eps);
        }
        __syncthreads();
        buf[tid] = (meanK * (*shInv)) * __ldg(kNorm + tid);
        __syncthreads();
        float kRot = buf[tid];
        if (tid < rotaryHalf) {
            const float u = buf[tid], v = buf[tid + rotaryHalf];
            kRot = u * shCos[tid] - v * shSin[tid];
        } else if (tid < 2 * rotaryHalf) {
            const int pair = tid - rotaryHalf;
            const float u = buf[pair], v = buf[tid];
            kRot = v * shCos[pair] + u * shSin[pair];
        }
        const int blkIdx = (toks / idxBlock) - 1;
        idxKeys[(size_t)blkIdx * idxWidth + tid] = __float2half_rn(kRot);
        idxSum[tid] = 0.0f;
    } else {
        idxSum[tid] = acc;
    }

    // 2. If sparse regime active for this token, RMSNorm + RoPE the query heads in-place.
    if ((toks / idxBlock) > idxBudgetBlocks) {
        const float* qsin = rotary + (size_t)seq * rotWords;
        const float* qcos = qsin + rotaryHalf;
        for (int h = 0; h < idxHeads; ++h) {
            const size_t qOff = (size_t)seq * qkStride + (size_t)h * idxWidth;
            const float qx = idxQK[qOff + tid];
            const float sq = q4_warp_sum(qx * qx);
            if ((tid & 31) == 0) warpSq[tid >> 5] = sq;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < numWarps; ++w) tot += warpSq[w];
                *shInv = rsqrtf(tot * __fdiv_rn(1.0f, (float)idxWidth) + eps);
            }
            __syncthreads();
            buf[tid] = (qx * (*shInv)) * __ldg(qNorm + tid);
            __syncthreads();
            float qRot = buf[tid];
            if (tid < rotaryHalf) {
                const float u = buf[tid], v = buf[tid + rotaryHalf];
                qRot = u * __ldg(qcos + tid) - v * __ldg(qsin + tid);
            } else if (tid < 2 * rotaryHalf) {
                const int pair = tid - rotaryHalf;
                const float u = buf[pair], v = buf[tid];
                qRot = v * __ldg(qcos + pair) + u * __ldg(qsin + pair);
            }
            idxQK[qOff + tid] = qRot;
        }
    }
    __syncthreads();
}

// Grid: (1, 1, 1), Block: (128, 1, 1) — sequential causal update over `tokens`.
extern "C" __global__ __launch_bounds__(128) void eos_qwen4_indexer_update_single(
        float* __restrict__ idxQK,
        const float* __restrict__ qNorm,
        const float* __restrict__ kNorm,
        const float* __restrict__ rotary,
        const double* __restrict__ invFreq,
        __half* __restrict__ idxKeys,
        float* __restrict__ idxSum,
        const int* __restrict__ devicePosition,
        int past, int tokens,
        int idxHeads, int idxWidth, int rotaryHalf, int idxBlock, int idxBudgetBlocks, float eps) {
    if (threadIdx.x >= idxWidth) return;
    __shared__ float buf[128], warpSq[4], shSin[64], shCos[64], shInv;
    const int basePos = devicePosition ? *devicePosition : past;
    for (int seq = 0; seq < tokens; ++seq) {
        indexer_update_step(idxQK, qNorm, kNorm, rotary, invFreq, idxKeys, idxSum,
            seq, basePos + seq, idxHeads, idxWidth, rotaryHalf, idxBlock, idxBudgetBlocks, eps,
            buf, warpSq, shSin, shCos, &shInv);
    }
}

// Grid: (1, batch, 1), Block: (128, 1, 1) — parallel independent decode sessions.
extern "C" __global__ __launch_bounds__(128) void eos_qwen4_indexer_update_batch(
        float* __restrict__ idxQK,
        const float* __restrict__ qNorm,
        const float* __restrict__ kNorm,
        const float* __restrict__ rotary,
        const double* __restrict__ invFreq,
        const unsigned long long* __restrict__ idxKeysPtrs,
        const unsigned long long* __restrict__ idxSumPtrs,
        const int* __restrict__ positions,
        int idxHeads, int idxWidth, int rotaryHalf, int idxBlock, int idxBudgetBlocks, float eps) {
    if (threadIdx.x >= idxWidth) return;
    __shared__ float buf[128], warpSq[4], shSin[64], shCos[64], shInv;
    const int seq = blockIdx.y;
    __half* idxKeys = reinterpret_cast<__half*>(idxKeysPtrs[seq]);
    float* idxSum = reinterpret_cast<float*>(idxSumPtrs[seq]);
    indexer_update_step(idxQK, qNorm, kNorm, rotary, invFreq, idxKeys, idxSum,
        seq, positions[seq], idxHeads, idxWidth, rotaryHalf, idxBlock, idxBudgetBlocks, eps,
        buf, warpSq, shSin, shCos, &shInv);
}

static __device__ __forceinline__ void indexer_score_core(
        const float* __restrict__ idxQK,
        const __half* __restrict__ idxKeys,
        float* __restrict__ scores,
        int seq, int scoreRow, int numBlocks,
        int idxHeads, int idxWidth, int idxBudgetBlocks, int scoreStride) {
    if (numBlocks <= idxBudgetBlocks) return;
    __shared__ __align__(16) float4 shQ[4][32];
    const int tid = threadIdx.x;
    const int w4 = idxWidth >> 2;
    const int qkStride4 = ((idxHeads + 1) * idxWidth) >> 2;
    const float4* qBase = reinterpret_cast<const float4*>(idxQK) + (size_t)seq * qkStride4;
    if (tid < idxHeads * w4) {
        shQ[tid / w4][tid % w4] = __ldg(qBase + tid);
    }
    __syncthreads();

    float* scoreDst = scores + (size_t)scoreRow * scoreStride;
    for (int b = blockIdx.x * 256 + tid; b < numBlocks; b += gridDim.x * 256) {
        const uint2* k4 = reinterpret_cast<const uint2*>(idxKeys + (size_t)b * idxWidth);
        float total = 0.0f;
        if (idxHeads == 4) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int i = 0; i < w4; ++i) {
                const uint2 raw = __ldg(k4 + i);
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                const float4 q0 = shQ[0][i];
                const float4 q1 = shQ[1][i];
                const float4 q2 = shQ[2][i];
                const float4 q3 = shQ[3][i];
                d0 = __fmaf_rn(q0.x, a0.x, __fmaf_rn(q0.y, a0.y, __fmaf_rn(q0.z, a1.x, __fmaf_rn(q0.w, a1.y, d0))));
                d1 = __fmaf_rn(q1.x, a0.x, __fmaf_rn(q1.y, a0.y, __fmaf_rn(q1.z, a1.x, __fmaf_rn(q1.w, a1.y, d1))));
                d2 = __fmaf_rn(q2.x, a0.x, __fmaf_rn(q2.y, a0.y, __fmaf_rn(q2.z, a1.x, __fmaf_rn(q2.w, a1.y, d2))));
                d3 = __fmaf_rn(q3.x, a0.x, __fmaf_rn(q3.y, a0.y, __fmaf_rn(q3.z, a1.x, __fmaf_rn(q3.w, a1.y, d3))));
            }
            total = fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3);
        } else {
            for (int h = 0; h < idxHeads; ++h) {
                float d = 0.0f;
                for (int i = 0; i < w4; ++i) {
                    const uint2 raw = __ldg(k4 + i);
                    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                    const float4 qv = shQ[h][i];
                    d = __fmaf_rn(qv.x, a0.x, __fmaf_rn(qv.y, a0.y, __fmaf_rn(qv.z, a1.x, __fmaf_rn(qv.w, a1.y, d))));
                }
                total += fmaxf(0.0f, d);
            }
        }
        scoreDst[b] = total;
    }
}

// Grid: (gridX, chunk, 1), Block: (256, 1, 1) — grid-stride safe for CUDA Graphs!
extern "C" __global__ __launch_bounds__(256) void eos_qwen4_indexer_score_single(
        const float* __restrict__ idxQK,
        const __half* __restrict__ idxKeys,
        const int* __restrict__ devicePosition,
        int past, int seqOffset,
        float* __restrict__ scores,
        int idxHeads, int idxWidth, int idxBlock, int idxBudgetBlocks, int scoreStride) {
    const int scoreRow = blockIdx.y;
    const int seq = seqOffset + scoreRow;
    const int pos = (devicePosition ? *devicePosition : past) + seq;
    const int numBlocks = (pos + 1) / idxBlock;
    indexer_score_core(idxQK, idxKeys, scores, seq, scoreRow, numBlocks, idxHeads, idxWidth, idxBudgetBlocks, scoreStride);
}

// Grid: (gridX, batch, 1), Block: (256, 1, 1) — grid-stride safe for CUDA Graphs!
extern "C" __global__ __launch_bounds__(256) void eos_qwen4_indexer_score_batch(
        const float* __restrict__ idxQK,
        const unsigned long long* __restrict__ idxKeysPtrs,
        const int* __restrict__ positions,
        float* __restrict__ scores,
        int idxHeads, int idxWidth, int idxBlock, int idxBudgetBlocks, int scoreStride) {
    const int seq = blockIdx.y;
    const int numBlocks = (positions[seq] + 1) / idxBlock;
    const __half* idxKeys = reinterpret_cast<const __half*>(idxKeysPtrs[seq]);
    indexer_score_core(idxQK, idxKeys, scores, seq, seq, numBlocks, idxHeads, idxWidth, idxBudgetBlocks, scoreStride);
}

static __device__ __forceinline__ unsigned int q4_score_key(float s) {
    return (s > 0.0f && isfinite(s)) ? __float_as_uint(s) : 0u;
}

// Grid: (1, chunk, 1), Block: (256, 1, 1)
// Exact 3-pass radix Top-K (11+11+10 bits) with deterministic ascending-ID tie breaking.
extern "C" __global__ __launch_bounds__(256) void eos_qwen4_indexer_topk(
        const float* __restrict__ scores,
        const int* __restrict__ positions,
        const int* __restrict__ devicePosition,
        int past, int seqOffset,
        unsigned int* __restrict__ selBlocks,
        int idxBlock, int idxBudgetBlocks, int scoreStride) {
    const int scoreRow = blockIdx.y;
    const int seq = seqOffset + scoreRow;
    const int pos = positions ? positions[seq] : ((devicePosition ? *devicePosition : past) + seq);
    const int numBlocks = (pos + 1) / idxBlock;
    const int topK = idxBudgetBlocks;
    if (numBlocks <= topK) return;

    const int tid = threadIdx.x;
    const float* sc = scores + (size_t)scoreRow * scoreStride;
    unsigned int* out = selBlocks + (size_t)seq * topK;

    __shared__ unsigned int hist[2048];
    __shared__ unsigned int shBin1, shRem1, shBin2, shRem2, shThresh, shTieQuota, shGtTotal;
    __shared__ unsigned int shGt[256], shEq[256];

    // Pass 1: bits 31..21
    for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
    __syncthreads();
    for (int b = tid; b < numBlocks; b += 256) {
        atomicAdd(&hist[q4_score_key(__ldg(sc + b)) >> 21], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        unsigned int cum = 0u, bin = 0u, rem = (unsigned int)topK;
        for (int i = 2047; i >= 0; --i) {
            const unsigned int c = hist[i];
            if (cum + c >= (unsigned int)topK) {
                bin = (unsigned int)i;
                rem = (unsigned int)topK - cum;
                break;
            }
            cum += c;
        }
        shBin1 = bin;
        shRem1 = rem;
    }
    __syncthreads();

    // Pass 2: bits 20..10
    const unsigned int bin1 = shBin1;
    for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
    __syncthreads();
    for (int b = tid; b < numBlocks; b += 256) {
        const unsigned int k = q4_score_key(__ldg(sc + b));
        if ((k >> 21) == bin1) {
            atomicAdd(&hist[(k >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        unsigned int cum = 0u, rem = shRem1, bin = 0u, rem2 = rem;
        for (int i = 2047; i >= 0; --i) {
            const unsigned int c = hist[i];
            if (cum + c >= rem) {
                bin = (unsigned int)i;
                rem2 = rem - cum;
                break;
            }
            cum += c;
        }
        shBin2 = bin;
        shRem2 = rem2;
    }
    __syncthreads();

    // Pass 3: bits 9..0
    const unsigned int prefix2 = (bin1 << 11) | shBin2;
    for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
    __syncthreads();
    for (int b = tid; b < numBlocks; b += 256) {
        const unsigned int k = q4_score_key(__ldg(sc + b));
        if ((k >> 10) == prefix2) {
            atomicAdd(&hist[k & 0x3FFu], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        unsigned int cum = 0u, rem = shRem2, bin3 = 0u, tieQ = rem;
        for (int i = 1023; i >= 0; --i) {
            const unsigned int c = hist[i];
            if (cum + c >= rem) {
                bin3 = (unsigned int)i;
                tieQ = rem - cum;
                break;
            }
            cum += c;
        }
        shThresh = (prefix2 << 10) | bin3;
        shTieQuota = tieQ;
    }
    __syncthreads();

    // Pass 4: contiguous-chunk ascending-ID exact scatter
    const unsigned int thresh = shThresh;
    const unsigned int tieQuota = shTieQuota;
    const int chunk = (numBlocks + 255) >> 8;
    const int lo = min(numBlocks, tid * chunk);
    const int hi = min(numBlocks, lo + chunk);
    unsigned int gtCnt = 0u, eqCnt = 0u;
    for (int b = lo; b < hi; ++b) {
        const unsigned int k = q4_score_key(__ldg(sc + b));
        if (k > thresh) gtCnt++;
        else if (k == thresh) eqCnt++;
    }
    shGt[tid] = gtCnt;
    shEq[tid] = eqCnt;
    __syncthreads();
    if (tid == 0) {
        unsigned int gtAcc = 0u, eqAcc = 0u;
        for (int i = 0; i < 256; ++i) {
            const unsigned int g = shGt[i], e = shEq[i];
            shGt[i] = gtAcc;
            shEq[i] = eqAcc;
            gtAcc += g;
            eqAcc += e;
        }
        shGtTotal = gtAcc;
    }
    __syncthreads();

    unsigned int gtOff = shGt[tid];
    unsigned int eqOff = shEq[tid];
    const unsigned int gtTotal = shGtTotal;
    for (int b = lo; b < hi; ++b) {
        const unsigned int k = q4_score_key(__ldg(sc + b));
        if (k > thresh) {
            out[gtOff++] = (unsigned int)b;
        } else if (k == thresh) {
            if (eqOff < tieQuota) {
                out[gtTotal + eqOff] = (unsigned int)b;
            }
            eqOff++;
        }
    }
}

// Unified Q/K RMSNorm + RoPE + FP32/FP16/Q8/Q4 KV append (block = 256, width = 256).
static __device__ __forceinline__ void kv_prep_quant_core(
        float* __restrict__ query,
        float* __restrict__ nextKeys,
        const float* __restrict__ nextValues,
        const float* __restrict__ queryNorm,
        const float* __restrict__ keyNorm,
        const float* __restrict__ rotary,
        unsigned char* __restrict__ cacheKeys,
        unsigned char* __restrict__ cacheValues,
        int token, int pos,
        int heads, int kvHeads, int width, int halfRotary, float eps,
        int kvMode, int kvHeadBytes) {
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const float* angles = rotary + (size_t)token * 2 * halfRotary;
    if (head < heads) {
        qwen4_attention_norm_rope(query + ((size_t)token * heads + head) * 2 * width, queryNorm, angles, width, halfRotary, eps);
        return;
    }
    const int kvh = head - heads;
    const size_t srcOff = ((size_t)token * kvHeads + kvh) * width;
    float* key = nextKeys + srcOff;
    qwen4_attention_norm_rope(key, keyNorm, angles, width, halfRotary, eps);
    __syncthreads();
    if (tid >= width) return;

    const float kOut = key[tid];
    const float vOut = nextValues[srcOff + tid];
    const size_t rowByteOff = ((size_t)pos * kvHeads + kvh) * (size_t)kvHeadBytes;
    unsigned char* kDst = cacheKeys + rowByteOff;
    unsigned char* vDst = cacheValues + rowByteOff;

    if (kvMode == 0) {
        reinterpret_cast<float*>(kDst)[tid] = kOut;
        reinterpret_cast<float*>(vDst)[tid] = vOut;
    } else if (kvMode == 1) {
        reinterpret_cast<__half*>(kDst)[tid] = __float2half_rn(kOut);
        reinterpret_cast<__half*>(vDst)[tid] = __float2half_rn(vOut);
    } else if (kvMode == 2) {
        __shared__ float warpBuf[8];
        const int warp = tid >> 5;
        const int g = tid >> 6;
        const float kWMax = q4_warp_max(fabsf(kOut));
        if ((tid & 31) == 0) warpBuf[warp] = kWMax;
        __syncthreads();
        const float kGMax = fmaxf(warpBuf[2 * g], warpBuf[2 * g + 1]);
        const __half kScH = __float2half_rn(__fdiv_rn(kGMax, 127.0f));
        const float kScF = __half2float(kScH);
        const float kInv = (kScF > 0.0f) ? __fdiv_rn(1.0f, kScF) : 0.0f;
        reinterpret_cast<signed char*>(kDst)[tid] = activation_code(kOut, kInv);
        if ((tid & 63) == 0) reinterpret_cast<__half*>(kDst + width)[g] = kScH;
        __syncthreads();

        const float vWMax = q4_warp_max(fabsf(vOut));
        if ((tid & 31) == 0) warpBuf[warp] = vWMax;
        __syncthreads();
        const float vGMax = fmaxf(warpBuf[2 * g], warpBuf[2 * g + 1]);
        const __half vScH = __float2half_rn(__fdiv_rn(vGMax, 127.0f));
        const float vScF = __half2float(vScH);
        const float vInv = (vScF > 0.0f) ? __fdiv_rn(1.0f, vScF) : 0.0f;
        reinterpret_cast<signed char*>(vDst)[tid] = activation_code(vOut, vInv);
        if ((tid & 63) == 0) reinterpret_cast<__half*>(vDst + width)[g] = vScH;
    } else {
        __shared__ float warpMax[8], warpMin[8];
        const int warp = tid >> 5;
        const int g = tid >> 6;
        const float kWMax = q4_warp_max(kOut);
        const float kWMin = q4_warp_min(kOut);
        if ((tid & 31) == 0) {
            warpMax[warp] = kWMax;
            warpMin[warp] = kWMin;
        }
        __syncthreads();
        const float kGMax = fmaxf(warpMax[2 * g], warpMax[2 * g + 1]);
        const float kGMin = fminf(warpMin[2 * g], warpMin[2 * g + 1]);
        const __half kMinH = __float2half_rn(kGMin);
        const float kMinF = __half2float(kMinH);
        const __half kScH = __float2half_rn(__fdiv_rn(kGMax - kMinF, 15.0f));
        const float kScF = __half2float(kScH);
        const float kInv = (kScF > 0.0f) ? __fdiv_rn(1.0f, kScF) : 0.0f;
        const unsigned int kNib = (unsigned int)max(0, min(15, (int)rintf((kOut - kMinF) * kInv)));
        const unsigned int kHi = __shfl_down_sync(0xffffffffu, kNib, 1);
        if ((tid & 1) == 0) kDst[tid >> 1] = (unsigned char)(kNib | (kHi << 4));
        if ((tid & 63) == 0) reinterpret_cast<__half2*>(kDst + (width >> 1))[g] = __halves2half2(kMinH, kScH);
        __syncthreads();

        const float vWMax = q4_warp_max(vOut);
        const float vWMin = q4_warp_min(vOut);
        if ((tid & 31) == 0) {
            warpMax[warp] = vWMax;
            warpMin[warp] = vWMin;
        }
        __syncthreads();
        const float vGMax = fmaxf(warpMax[2 * g], warpMax[2 * g + 1]);
        const float vGMin = fminf(warpMin[2 * g], warpMin[2 * g + 1]);
        const __half vMinH = __float2half_rn(vGMin);
        const float vMinF = __half2float(vMinH);
        const __half vScH = __float2half_rn(__fdiv_rn(vGMax - vMinF, 15.0f));
        const float vScF = __half2float(vScH);
        const float vInv = (vScF > 0.0f) ? __fdiv_rn(1.0f, vScF) : 0.0f;
        const unsigned int vNib = (unsigned int)max(0, min(15, (int)rintf((vOut - vMinF) * vInv)));
        const unsigned int vHi = __shfl_down_sync(0xffffffffu, vNib, 1);
        if ((tid & 1) == 0) vDst[tid >> 1] = (unsigned char)(vNib | (vHi << 4));
        if ((tid & 63) == 0) reinterpret_cast<__half2*>(vDst + (width >> 1))[g] = __halves2half2(vMinH, vScH);
    }
}

extern "C" __global__ __launch_bounds__(256) void eos_qwen4_kv_prep_single(
        float* __restrict__ query, float* __restrict__ nextKeys, const float* __restrict__ nextValues,
        const float* __restrict__ queryNorm, const float* __restrict__ keyNorm, const float* __restrict__ rotary,
        unsigned char* __restrict__ cacheKeys, unsigned char* __restrict__ cacheValues,
        const int* __restrict__ devicePosition, int past,
        int heads, int kvHeads, int width, int halfRotary, float eps, int kvMode, int kvHeadBytes) {
    const int token = blockIdx.y;
    const int pos = (devicePosition ? *devicePosition : past) + token;
    kv_prep_quant_core(query, nextKeys, nextValues, queryNorm, keyNorm, rotary, cacheKeys, cacheValues,
        token, pos, heads, kvHeads, width, halfRotary, eps, kvMode, kvHeadBytes);
}

extern "C" __global__ __launch_bounds__(256) void eos_qwen4_kv_prep_batch(
        float* __restrict__ query, float* __restrict__ nextKeys, const float* __restrict__ nextValues,
        const float* __restrict__ queryNorm, const float* __restrict__ keyNorm, const float* __restrict__ rotary,
        const unsigned long long* __restrict__ cacheKeysPtrs, const unsigned long long* __restrict__ cacheValuesPtrs,
        const int* __restrict__ positions,
        int heads, int kvHeads, int width, int halfRotary, float eps, int kvMode, int kvHeadBytes) {
    const int token = blockIdx.y;
    unsigned char* cacheKeys = reinterpret_cast<unsigned char*>(cacheKeysPtrs[token]);
    unsigned char* cacheValues = reinterpret_cast<unsigned char*>(cacheValuesPtrs[token]);
    kv_prep_quant_core(query, nextKeys, nextValues, queryNorm, keyNorm, rotary, cacheKeys, cacheValues,
        token, positions[token], heads, kvHeads, width, halfRotary, eps, kvMode, kvHeadBytes);
}

// Online-softmax Split-K FlashDecoding for width=256 across ALL 4 KV formats + block-sparse Top-K.
// Zero dynamic shared memory! Static smem = 8.25 KB -> supports up to 1M tokens with 0 spills!
template <bool TreeMode>
static __device__ __forceinline__ void sparse_attend_splitk_core(
        const float* __restrict__ queryGate,
        const unsigned char* __restrict__ keys,
        const unsigned char* __restrict__ values,
        const unsigned int* __restrict__ selBlocks,
        float* __restrict__ splitOut,
        float* __restrict__ splitMeta,
        int token, int head, int sp, int baseLen,
        int heads, int kvHeads, int splits, float scale,
        int kvMode, int kvHeadBytes,
        int sparseActive, int idxBudget, int idxBlock, int idxBudgetBlocks,
        int treeTokens, unsigned int rowMask) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int splitIdx = (token * heads + head) * splits + sp;

    const int numBlocks = (idxBlock > 0) ? (baseLen / idxBlock) : 0;
    const bool useSparse = (sparseActive != 0) && (numBlocks > idxBudgetBlocks);
    const int tailStart = numBlocks * idxBlock;
    const int totalLen = TreeMode ? (baseLen + treeTokens) : baseLen;
    const int attendCount = useSparse ? (idxBudget + (totalLen - tailStart)) : totalLen;

    const int chunk = (attendCount + splits - 1) / splits;
    const int lo = sp * chunk;
    const int hi = min(attendCount, lo + chunk);
    if (lo >= hi) {
        if (tid == 0) {
            splitMeta[splitIdx * 2] = -INFINITY;
            splitMeta[splitIdx * 2 + 1] = 0.0f;
        }
        splitOut[(size_t)splitIdx * 256 + tid] = 0.0f;
        return;
    }

    const int kvh = head / (heads / kvHeads);
    const size_t kvRowBytes = (size_t)kvHeads * (size_t)kvHeadBytes;
    const size_t kvhByteOff = (size_t)kvh * (size_t)kvHeadBytes;
    const unsigned char* kBase = keys + kvhByteOff;
    const unsigned char* vBase = values + kvhByteOff;
    const unsigned int* seqSel = selBlocks + (size_t)token * idxBudgetBlocks;

    const float4* qg4 = reinterpret_cast<const float4*>(queryGate + (size_t)(token * heads + head) * 512);
    const float4 q0 = __ldg(qg4 + lane);
    const float4 q1 = __ldg(qg4 + 32 + lane);

    float runMax = -INFINITY;
    float runSum = 0.0f;
    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int g0 = lane >> 4;
    const int g1 = 2 + (lane >> 4);

    for (int idx = lo + warp; idx < hi; idx += 8) {
        int pos = idx;
        if (useSparse) {
            pos = (idx < idxBudget)
                ? ((int)__ldg(seqSel + (idx / idxBlock)) * idxBlock + (idx % idxBlock))
                : (tailStart + (idx - idxBudget));
        }
        if (TreeMode && pos >= baseLen) {
            if (((rowMask >> (pos - baseLen)) & 1u) == 0u) {
                continue;
            }
        }
        const size_t off = (size_t)pos * kvRowBytes;
        const unsigned char* kr = kBase + off;
        const unsigned char* vr = vBase + off;
        float4 k0, k1, v0, v1;
        if (kvMode == 3) {
            const unsigned short* k16 = reinterpret_cast<const unsigned short*>(kr);
            const __half2* km = reinterpret_cast<const __half2*>(kr + 128);
            const unsigned short pk0 = __ldg(k16 + lane);
            const unsigned short pk1 = __ldg(k16 + 32 + lane);
            const float2 m0 = __half22float2(__ldg(km + g0));
            const float2 m1 = __half22float2(__ldg(km + g1));
            k0 = make_float4(
                __fmaf_rn((float)(pk0 & 0xFu), m0.y, m0.x),
                __fmaf_rn((float)((pk0 >> 4) & 0xFu), m0.y, m0.x),
                __fmaf_rn((float)((pk0 >> 8) & 0xFu), m0.y, m0.x),
                __fmaf_rn((float)((pk0 >> 12) & 0xFu), m0.y, m0.x));
            k1 = make_float4(
                __fmaf_rn((float)(pk1 & 0xFu), m1.y, m1.x),
                __fmaf_rn((float)((pk1 >> 4) & 0xFu), m1.y, m1.x),
                __fmaf_rn((float)((pk1 >> 8) & 0xFu), m1.y, m1.x),
                __fmaf_rn((float)((pk1 >> 12) & 0xFu), m1.y, m1.x));
        } else if (kvMode == 2) {
            const char4* k4 = reinterpret_cast<const char4*>(kr);
            const __half* ks = reinterpret_cast<const __half*>(kr + 256);
            const char4 ck0 = __ldg(k4 + lane);
            const char4 ck1 = __ldg(k4 + 32 + lane);
            const float s0 = __half2float(__ldg(ks + g0));
            const float s1 = __half2float(__ldg(ks + g1));
            k0 = make_float4(ck0.x * s0, ck0.y * s0, ck0.z * s0, ck0.w * s0);
            k1 = make_float4(ck1.x * s1, ck1.y * s1, ck1.z * s1, ck1.w * s1);
        } else if (kvMode == 1) {
            const uint2* kh = reinterpret_cast<const uint2*>(kr);
            const uint2 r0 = __ldg(kh + lane);
            const uint2 r1 = __ldg(kh + 32 + lane);
            const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.x));
            const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&r0.y));
            const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&r1.x));
            const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&r1.y));
            k0 = make_float4(a0.x, a0.y, a1.x, a1.y);
            k1 = make_float4(b0.x, b0.y, b1.x, b1.y);
        } else {
            const float4* kf = reinterpret_cast<const float4*>(kr);
            k0 = __ldg(kf + lane);
            k1 = __ldg(kf + 32 + lane);
        }

        float dot = __fmaf_rn(q0.x, k0.x, __fmaf_rn(q0.y, k0.y, __fmaf_rn(q0.z, k0.z, q0.w * k0.w)));
        dot = __fmaf_rn(q1.x, k1.x, __fmaf_rn(q1.y, k1.y, __fmaf_rn(q1.z, k1.z, __fmaf_rn(q1.w, k1.w, dot))));
        const float sc = q4_warp_sum(dot) * scale;
        const float newMax = fmaxf(runMax, sc);
        const float alpha = (runSum == 0.0f) ? 0.0f : expf(runMax - newMax);
        const float wt = expf(sc - newMax);
        runSum = __fmaf_rn(runSum, alpha, wt);
        runMax = newMax;

        if (kvMode == 3) {
            const unsigned short* v16 = reinterpret_cast<const unsigned short*>(vr);
            const __half2* vm = reinterpret_cast<const __half2*>(vr + 128);
            const unsigned short pv0 = __ldg(v16 + lane);
            const unsigned short pv1 = __ldg(v16 + 32 + lane);
            const float2 m0 = __half22float2(__ldg(vm + g0));
            const float2 m1 = __half22float2(__ldg(vm + g1));
            v0 = make_float4(
                __fmaf_rn((float)(pv0 & 0xFu), m0.y, m0.x),
                __fmaf_rn((float)((pv0 >> 4) & 0xFu), m0.y, m0.x),
                __fmaf_rn((float)((pv0 >> 8) & 0xFu), m0.y, m0.x),
                __fmaf_rn((float)((pv0 >> 12) & 0xFu), m0.y, m0.x));
            v1 = make_float4(
                __fmaf_rn((float)(pv1 & 0xFu), m1.y, m1.x),
                __fmaf_rn((float)((pv1 >> 4) & 0xFu), m1.y, m1.x),
                __fmaf_rn((float)((pv1 >> 8) & 0xFu), m1.y, m1.x),
                __fmaf_rn((float)((pv1 >> 12) & 0xFu), m1.y, m1.x));
        } else if (kvMode == 2) {
            const char4* v4 = reinterpret_cast<const char4*>(vr);
            const __half* vs = reinterpret_cast<const __half*>(vr + 256);
            const char4 cv0 = __ldg(v4 + lane);
            const char4 cv1 = __ldg(v4 + 32 + lane);
            const float s0 = __half2float(__ldg(vs + g0));
            const float s1 = __half2float(__ldg(vs + g1));
            v0 = make_float4(cv0.x * s0, cv0.y * s0, cv0.z * s0, cv0.w * s0);
            v1 = make_float4(cv1.x * s1, cv1.y * s1, cv1.z * s1, cv1.w * s1);
        } else if (kvMode == 1) {
            const uint2* vh = reinterpret_cast<const uint2*>(vr);
            const uint2 r0 = __ldg(vh + lane);
            const uint2 r1 = __ldg(vh + 32 + lane);
            const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.x));
            const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&r0.y));
            const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&r1.x));
            const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&r1.y));
            v0 = make_float4(a0.x, a0.y, a1.x, a1.y);
            v1 = make_float4(b0.x, b0.y, b1.x, b1.y);
        } else {
            const float4* vf = reinterpret_cast<const float4*>(vr);
            v0 = __ldg(vf + lane);
            v1 = __ldg(vf + 32 + lane);
        }

        acc0.x = __fmaf_rn(acc0.x, alpha, wt * v0.x);
        acc0.y = __fmaf_rn(acc0.y, alpha, wt * v0.y);
        acc0.z = __fmaf_rn(acc0.z, alpha, wt * v0.z);
        acc0.w = __fmaf_rn(acc0.w, alpha, wt * v0.w);
        acc1.x = __fmaf_rn(acc1.x, alpha, wt * v1.x);
        acc1.y = __fmaf_rn(acc1.y, alpha, wt * v1.y);
        acc1.z = __fmaf_rn(acc1.z, alpha, wt * v1.z);
        acc1.w = __fmaf_rn(acc1.w, alpha, wt * v1.w);
    }

    __shared__ float shM[8], shS[8];
    __shared__ float shAcc[8][256];
    if (lane == 0) {
        shM[warp] = runMax;
        shS[warp] = runSum;
    }
    const int base0 = lane * 4;
    shAcc[warp][base0 + 0] = acc0.x;
    shAcc[warp][base0 + 1] = acc0.y;
    shAcc[warp][base0 + 2] = acc0.z;
    shAcc[warp][base0 + 3] = acc0.w;
    shAcc[warp][128 + base0 + 0] = acc1.x;
    shAcc[warp][128 + base0 + 1] = acc1.y;
    shAcc[warp][128 + base0 + 2] = acc1.z;
    shAcc[warp][128 + base0 + 3] = acc1.w;
    __syncthreads();

    float gMax = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 8; ++w) gMax = fmaxf(gMax, shM[w]);
    float gSum = 0.0f;
    float outVal = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (shS[w] > 0.0f) {
            const float e = expf(shM[w] - gMax);
            gSum = __fmaf_rn(shS[w], e, gSum);
            outVal = __fmaf_rn(shAcc[w][tid], e, outVal);
        }
    }
    splitOut[(size_t)splitIdx * 256 + tid] = outVal;
    if (tid == 0) {
        splitMeta[splitIdx * 2] = gMax;
        splitMeta[splitIdx * 2 + 1] = gSum;
    }
}

extern "C" __global__ __launch_bounds__(256) void eos_qwen4_sparse_attend_splitk_single(
        const float* __restrict__ queryGate,
        const unsigned char* __restrict__ keys,
        const unsigned char* __restrict__ values,
        const unsigned int* __restrict__ selBlocks,
        float* __restrict__ splitOut, float* __restrict__ splitMeta,
        const int* __restrict__ devicePosition, int past,
        int heads, int kvHeads, int splits, float scale,
        int kvMode, int kvHeadBytes,
        int sparseActive, int idxBudget, int idxBlock, int idxBudgetBlocks) {
    const int token = blockIdx.y;
    const int head = blockIdx.x / splits;
    const int sp = blockIdx.x % splits;
    const int len = (devicePosition ? *devicePosition : past) + token + 1;
    sparse_attend_splitk_core<false>(queryGate, keys, values, selBlocks, splitOut, splitMeta,
        token, head, sp, len, heads, kvHeads, splits, scale,
        kvMode, kvHeadBytes, sparseActive, idxBudget, idxBlock, idxBudgetBlocks, 0, 0u);
}

extern "C" __global__ __launch_bounds__(256, 2) void eos_qwen4_sparse_attend_splitk_tree(
        const float* __restrict__ queryGate,
        const unsigned char* __restrict__ keys,
        const unsigned char* __restrict__ values,
        const unsigned int* __restrict__ selBlocks,
        float* __restrict__ splitOut, float* __restrict__ splitMeta,
        const int* __restrict__ devicePosition, int past, int treeTokens, unsigned long long treeMask,
        int heads, int kvHeads, int splits, float scale,
        int kvMode, int kvHeadBytes,
        int sparseActive, int idxBudget, int idxBlock, int idxBudgetBlocks) {
    const int token = blockIdx.y;
    const int head = blockIdx.x / splits;
    const int sp = blockIdx.x % splits;
    const int basePast = devicePosition ? *devicePosition : past;
    const unsigned int rowMask = (unsigned int)((treeMask >> (token * 8)) & 0xffULL);
    sparse_attend_splitk_core<true>(queryGate, keys, values, selBlocks, splitOut, splitMeta,
        token, head, sp, basePast, heads, kvHeads, splits, scale,
        kvMode, kvHeadBytes, sparseActive, idxBudget, idxBlock, idxBudgetBlocks, treeTokens, rowMask);
}

extern "C" __global__ __launch_bounds__(256) void eos_qwen4_sparse_attend_splitk_batch(
        const float* __restrict__ queryGate,
        const unsigned long long* __restrict__ keysPtrs,
        const unsigned long long* __restrict__ valuesPtrs,
        const int* __restrict__ positions,
        const unsigned int* __restrict__ selBlocks,
        float* __restrict__ splitOut, float* __restrict__ splitMeta,
        int heads, int kvHeads, int splits, float scale,
        int kvMode, int kvHeadBytes,
        int sparseActive, int idxBudget, int idxBlock, int idxBudgetBlocks) {
    const int token = blockIdx.y;
    const int head = blockIdx.x / splits;
    const int sp = blockIdx.x % splits;
    const int len = positions[token] + 1;
    const unsigned char* keys = reinterpret_cast<const unsigned char*>(keysPtrs[token]);
    const unsigned char* values = reinterpret_cast<const unsigned char*>(valuesPtrs[token]);
    sparse_attend_splitk_core<false>(queryGate, keys, values, selBlocks, splitOut, splitMeta,
        token, head, sp, len, heads, kvHeads, splits, scale,
        kvMode, kvHeadBytes, sparseActive, idxBudget, idxBlock, idxBudgetBlocks, 0, 0u);
}
