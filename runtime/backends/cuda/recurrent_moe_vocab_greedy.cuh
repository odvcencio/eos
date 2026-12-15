struct RecurrentMoEVocabPick {
    float score;
    int token, invalid;
};

static __device__ RecurrentMoEVocabPick recurrentMoE_vocab_merge(RecurrentMoEVocabPick a, RecurrentMoEVocabPick b) {
    const int invalid = min(a.invalid, b.invalid);
    if (b.score > a.score || (b.score == a.score && b.token < a.token)) a = b;
    a.invalid = invalid;
    return a;
}

static __device__ RecurrentMoEVocabPick recurrentMoE_vocab_reduce(RecurrentMoEVocabPick pick) {
    __shared__ RecurrentMoEVocabPick partial[128];
    const int lane = threadIdx.x;
    partial[lane] = pick;
    __syncthreads();
    for (int stride = 64; stride > 0; stride /= 2) {
        if (lane < stride) partial[lane] = recurrentMoE_vocab_merge(partial[lane], partial[lane + stride]);
        __syncthreads();
    }
    return partial[0];
}

extern "C" __global__ void eos_rmoe_vocab_argmax_partial(const float* logits, RecurrentMoEVocabPick* partial, int rows) {
    logits += blockIdx.y * rows;
    partial += blockIdx.y * gridDim.x;
    const int sentinel = 0x7fffffff;
    RecurrentMoEVocabPick pick{-INFINITY, sentinel, sentinel};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows; i += gridDim.x * blockDim.x) {
        const float score = logits[i];
        if (isfinite(score)) pick = recurrentMoE_vocab_merge(pick, {score, i, sentinel});
        else pick.invalid = min(pick.invalid, i);
    }
    const RecurrentMoEVocabPick result = recurrentMoE_vocab_reduce(pick);
    if (threadIdx.x == 0) partial[blockIdx.x] = result;
}

extern "C" __global__ void eos_rmoe_vocab_argmax_final(const RecurrentMoEVocabPick* partial, int* result, int blocks) {
    partial += blockIdx.y * blocks;
    result += blockIdx.y * 2;
    const int lane = threadIdx.x, sentinel = 0x7fffffff;
    const RecurrentMoEVocabPick empty{-INFINITY, sentinel, sentinel};
    const RecurrentMoEVocabPick pick = recurrentMoE_vocab_reduce(lane < blocks ? partial[lane] : empty);
    if (lane == 0) {
        result[0] = pick.token;
        result[1] = pick.invalid;
    }
}

// Reuse the packed vocabulary row across the positions in a short block.
// Keep the same FP32 contraction and warp reduction as the single-token head.
template <int Positions, bool ExactTokens = false>
static __device__ __forceinline__ void recurrentMoE_vocab_matvec_short(const unsigned char* __restrict__ weight,
        const float* __restrict__ input, float* __restrict__ output, int rows, int cols, int tokens,
        int rowBlock = -1, int firstToken = 0) {
    const int bx = rowBlock >= 0 ? rowBlock : blockIdx.x;
    const int lane = threadIdx.x & 31, row = 4 * bx + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned int* packed = reinterpret_cast<const unsigned int*>(weight) + (size_t)row * (cols / 8);
    const float* scales = reinterpret_cast<const float*>(weight + (size_t)rows * (cols / 2)) + (size_t)row * (cols / 64);
    const float4* x = reinterpret_cast<const float4*>(input + (size_t)firstToken * cols);
    const int stride4 = cols / 4;
    float sum[Positions] = {};
    #pragma unroll 2
    for (int i = lane; i < cols / 8; i += 32) {
        const unsigned int word = __ldg(packed + i);
        float q[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = (float)((int)((word >> (4 * j)) & 15) - 8);
        const float scale = __ldg(scales + (i >> 3));
        #pragma unroll
        for (int t = 0; t < Positions; ++t) {
            if (!ExactTokens && t >= tokens) continue;
            const float4* vector = x + t * stride4 + 2 * i;
            const float4 a = __ldg(vector), b = __ldg(vector + 1);
            float v = __fmaf_rn(a.x, q[0], __fmul_rn(a.y, q[1]));
            v = __fmaf_rn(a.z, q[2], v);
            v = __fmaf_rn(a.w, q[3], v);
            v = __fmaf_rn(b.x, q[4], v);
            v = __fmaf_rn(b.y, q[5], v);
            v = __fmaf_rn(b.z, q[6], v);
            v = __fmaf_rn(b.w, q[7], v);
            sum[t] = __fmaf_rn(v, scale, sum[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < Positions; ++t) {
        if (!ExactTokens && t >= tokens) continue;
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], offset);
        }
        if (lane == 0) output[(size_t)(firstToken + t) * rows + row] = sum[t];
    }
}

extern "C" __global__ void eos_rmoe_vocab_matvec_short(const unsigned char* __restrict__ weight,
        const float* __restrict__ input, float* __restrict__ output, int rows, int cols, int tokens) {
    recurrentMoE_vocab_matvec_short<8, false>(weight, input, output, rows, cols, tokens);
}

extern "C" __global__ void eos_rmoe_vocab_matvec_quad(const unsigned char* __restrict__ weight,
        const float* __restrict__ input, float* __restrict__ output, int rows, int cols, int tokens) {
    if (tokens > 4 && gridDim.x == (unsigned int)(((rows + 3) / 4) * 2)) {
        const int rowBlock = blockIdx.x >> 1;
        const int tile = blockIdx.x & 1;
        const int firstTok = tile * 4;
        const int valid = min(4, tokens - firstTok);
        if (valid == 4) {
            recurrentMoE_vocab_matvec_short<4, true>(weight, input, output, rows, cols, 4, rowBlock, firstTok);
            return;
        }
        if (valid == 2) {
            recurrentMoE_vocab_matvec_short<2, true>(weight, input, output, rows, cols, 2, rowBlock, firstTok);
            return;
        }
        recurrentMoE_vocab_matvec_short<4, false>(weight, input, output, rows, cols, valid, rowBlock, firstTok);
        return;
    }
    if (tokens == 4) {
        recurrentMoE_vocab_matvec_short<4, true>(weight, input, output, rows, cols, 4);
        return;
    }
    recurrentMoE_vocab_matvec_short<4, false>(weight, input, output, rows, cols, tokens);
}

extern "C" __global__ void eos_rmoe_vocab_matvec_triple(const unsigned char* __restrict__ weight,
        const float* __restrict__ input, float* __restrict__ output, int rows, int cols, int tokens) {
    if (tokens == 3) {
        recurrentMoE_vocab_matvec_short<3, true>(weight, input, output, rows, cols, 3);
        return;
    }
    recurrentMoE_vocab_matvec_short<3, false>(weight, input, output, rows, cols, tokens);
}

extern "C" __global__ void eos_rmoe_vocab_matvec_pair(const unsigned char* __restrict__ weight,
        const float* __restrict__ input, float* __restrict__ output, int rows, int cols, int tokens) {
    if (tokens == 2) {
        recurrentMoE_vocab_matvec_short<2, true>(weight, input, output, rows, cols, 2);
        return;
    }
    recurrentMoE_vocab_matvec_short<2, false>(weight, input, output, rows, cols, tokens);
}

// ---------------------------------------------------------------------------
// On-GPU exact Top-64 + shift-invariant online-softmax (maxLogit, logZ, entropy)
// and compact SelectedLogits gather. Zero register spills, deterministic tie-break.
// ---------------------------------------------------------------------------

struct RecurrentMoEVocabTopKBlock {
    float val[64];
    int idx[64];
    float maxVal;
    float sumExp;
    float sumDiffExp;
    int invalid;
};

struct RecurrentMoEVocabTopKOut {
    int idx[64];
    float val[64];
    float maxVal;
    float logZ;
    float entropy;
    int invalid;
};

static __device__ __forceinline__ bool recurrentMoE_topk_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Bitonic sort 512 elements descending (best at 0) using 256 threads in shared memory.
static __device__ __forceinline__ void recurrentMoE_topk_bitonic_512(float* shVal, int* shIdx, int tid) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int mask = j - 1;
            const int lo = ((tid & ~mask) << 1) | (tid & mask);
            const int hi = lo + j;
            const bool asc = ((lo & k) != 0);
            const float vlo = shVal[lo], vhi = shVal[hi];
            const int ilo = shIdx[lo], ihi = shIdx[hi];
            const bool doSwap = asc ? recurrentMoE_topk_better(vlo, ilo, vhi, ihi) : recurrentMoE_topk_better(vhi, ihi, vlo, ilo);
            if (doSwap) {
                shVal[lo] = vhi; shIdx[lo] = ihi;
                shVal[hi] = vlo; shIdx[hi] = ilo;
            }
            __syncthreads();
        }
    }
}

static __device__ __forceinline__ void recurrentMoE_softmax_merge(
        float& ma, float& Za, float& Da, int& invA,
        float mb, float Zb, float Db, int invB) {
    invA = min(invA, invB);
    if (Za == 0.0f) {
        ma = mb;
        Za = Zb;
        Da = Db;
        return;
    }
    if (Zb == 0.0f) return;
    const float m = fmaxf(ma, mb);
    const float sa = expf(ma - m);
    const float sb = expf(mb - m);
    Da = sa * (Da + (ma - m) * Za) + sb * (Db + (mb - m) * Zb);
    Za = sa * Za + sb * Zb;
    ma = m;
}

extern "C" __global__ void eos_rmoe_vocab_topk_partial(
        const float* __restrict__ logits,
        RecurrentMoEVocabTopKBlock* __restrict__ partial,
        int rows) {
    __shared__ float shVal[512];
    __shared__ int shIdx[512];
    __shared__ unsigned int shCount;
    __shared__ float shM[256];
    __shared__ float shZ[256];
    __shared__ float shD[256];
    __shared__ int shInv[256];

    const int tid = threadIdx.x;
    const int sentinel = 0x7fffffff;
    logits += (size_t)blockIdx.y * rows;
    partial += (size_t)blockIdx.y * gridDim.x;

    shVal[tid] = -INFINITY;
    shIdx[tid] = sentinel;
    shVal[tid + 256] = -INFINITY;
    shIdx[tid + 256] = sentinel;
    if (tid == 0) shCount = 0;
    __syncthreads();

    float m = -INFINITY, Z = 0.0f, D = 0.0f;
    int inv = sentinel;

    const int stride = gridDim.x * 256;
    for (int base = blockIdx.x * 256; base < rows; base += stride) {
        const int i = base + tid;
        if (i < rows) {
            const float v = __ldg(logits + i);
            if (isfinite(v)) {
                if (Z == 0.0f) {
                    m = v; Z = 1.0f; D = 0.0f;
                } else if (v > m) {
                    const float s = expf(m - v);
                    D = s * (D + (m - v) * Z);
                    Z = s * Z + 1.0f;
                    m = v;
                } else {
                    const float d = v - m;
                    const float e = expf(d);
                    Z += e;
                    D += d * e;
                }
                const float threshV = shVal[63];
                const int threshI = shIdx[63];
                if (recurrentMoE_topk_better(v, i, threshV, threshI)) {
                    const unsigned int slot = atomicAdd(&shCount, 1u);
                    shVal[64 + slot] = v;
                    shIdx[64 + slot] = i;
                }
            } else {
                inv = min(inv, i);
            }
        }
        __syncthreads();
        const unsigned int cnt = shCount;
        if (cnt > 192u) {
            const unsigned int used = 64u + cnt;
            if ((unsigned int)tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
            if ((unsigned int)(tid + 256) >= used) { shVal[tid + 256] = -INFINITY; shIdx[tid + 256] = sentinel; }
            __syncthreads();
            recurrentMoE_topk_bitonic_512(shVal, shIdx, tid);
            if (tid == 0) shCount = 0u;
            __syncthreads();
        }
    }

    const unsigned int rem = shCount;
    if (rem > 0u) {
        const unsigned int used = 64u + rem;
        if ((unsigned int)tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
        if ((unsigned int)(tid + 256) >= used) { shVal[tid + 256] = -INFINITY; shIdx[tid + 256] = sentinel; }
        __syncthreads();
        recurrentMoE_topk_bitonic_512(shVal, shIdx, tid);
    }

    // Tree-reduce online softmax metrics across all 256 threads.
    shM[tid] = m;
    shZ[tid] = Z;
    shD[tid] = D;
    shInv[tid] = inv;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            recurrentMoE_softmax_merge(
                shM[tid], shZ[tid], shD[tid], shInv[tid],
                shM[tid + off], shZ[tid + off], shD[tid + off], shInv[tid + off]);
        }
        __syncthreads();
    }

    RecurrentMoEVocabTopKBlock* dst = partial + blockIdx.x;
    if (tid < 64) {
        dst->val[tid] = shVal[tid];
        dst->idx[tid] = shIdx[tid];
    }
    if (tid == 0) {
        dst->maxVal = shM[0];
        dst->sumExp = shZ[0];
        dst->sumDiffExp = shD[0];
        dst->invalid = shInv[0];
    }
}

extern "C" __global__ void eos_rmoe_vocab_topk_final(
        const RecurrentMoEVocabTopKBlock* __restrict__ partial,
        RecurrentMoEVocabTopKOut* __restrict__ out,
        int* __restrict__ choices,
        int blocks) {
    __shared__ float shVal[512];
    __shared__ int shIdx[512];
    __shared__ unsigned int shCount;
    __shared__ float shM[64];
    __shared__ float shZ[64];
    __shared__ float shD[64];
    __shared__ int shInv[64];

    const int tid = threadIdx.x;
    const int sentinel = 0x7fffffff;
    partial += (size_t)blockIdx.y * blocks;
    out += blockIdx.y;
    choices += blockIdx.y * 2;

    shVal[tid] = -INFINITY;
    shIdx[tid] = sentinel;
    shVal[tid + 256] = -INFINITY;
    shIdx[tid + 256] = sentinel;
    if (tid == 0) shCount = 0u;
    if (tid < 64) {
        if (tid < blocks) {
            shM[tid] = partial[tid].maxVal;
            shZ[tid] = partial[tid].sumExp;
            shD[tid] = partial[tid].sumDiffExp;
            shInv[tid] = partial[tid].invalid;
        } else {
            shM[tid] = -INFINITY;
            shZ[tid] = 0.0f;
            shD[tid] = 0.0f;
            shInv[tid] = sentinel;
        }
    }
    __syncthreads();

    // Reduce up to 64 partial blocks' softmax summaries.
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) {
            recurrentMoE_softmax_merge(
                shM[tid], shZ[tid], shD[tid], shInv[tid],
                shM[tid + off], shZ[tid + off], shD[tid + off], shInv[tid + off]);
        }
        __syncthreads();
    }

    // Merge blocks * 64 Top-64 candidates into exact global Top-64.
    const int total = blocks * 64;
    for (int base = 0; base < total; base += 256) {
        const int elem = base + tid;
        if (elem < total) {
            const int b = elem >> 6;
            const int k = elem & 63;
            const float v = partial[b].val[k];
            const int idx = partial[b].idx[k];
            if (idx != sentinel && recurrentMoE_topk_better(v, idx, shVal[63], shIdx[63])) {
                const unsigned int slot = atomicAdd(&shCount, 1u);
                shVal[64 + slot] = v;
                shIdx[64 + slot] = idx;
            }
        }
        __syncthreads();
        const unsigned int cnt = shCount;
        if (cnt > 192u) {
            const unsigned int used = 64u + cnt;
            if ((unsigned int)tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
            if ((unsigned int)(tid + 256) >= used) { shVal[tid + 256] = -INFINITY; shIdx[tid + 256] = sentinel; }
            __syncthreads();
            recurrentMoE_topk_bitonic_512(shVal, shIdx, tid);
            if (tid == 0) shCount = 0u;
            __syncthreads();
        }
    }
    const unsigned int rem = shCount;
    if (rem > 0u) {
        const unsigned int used = 64u + rem;
        if ((unsigned int)tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
        if ((unsigned int)(tid + 256) >= used) { shVal[tid + 256] = -INFINITY; shIdx[tid + 256] = sentinel; }
        __syncthreads();
        recurrentMoE_topk_bitonic_512(shVal, shIdx, tid);
    }

    if (tid < 64) {
        const int idx = shIdx[tid];
        out->idx[tid] = (idx == sentinel) ? -1 : idx;
        out->val[tid] = shVal[tid];
    }
    if (tid == 0) {
        const float gm = shM[0];
        const float gZ = shZ[0];
        const float gD = shD[0];
        const int inv = shInv[0];
        float logZ = -INFINITY;
        float ent = 0.0f;
        if (gZ > 0.0f) {
            const float lnZ = logf(gZ);
            logZ = gm + lnZ;
            ent = lnZ - (gD / gZ);
            if (ent < 0.0f) ent = 0.0f;
        }
        out->maxVal = gm;
        out->logZ = logZ;
        out->entropy = ent;
        out->invalid = inv;
        choices[0] = shIdx[0];
        choices[1] = inv;
    }
}

extern "C" __global__ void eos_rmoe_vocab_gather_selected(
        const float* __restrict__ logits,
        const int* __restrict__ selected_ids,
        const int* __restrict__ selected_counts,
        float* __restrict__ out_vals,
        int rows,
        int max_sel,
        int first_tok) {
    const int t = blockIdx.x;
    const int j = threadIdx.x;
    const int slot = first_tok + t;
    const int cnt = selected_counts[slot];
    if (j >= cnt || j >= max_sel) return;
    const int id = selected_ids[slot * max_sel + j];
    out_vals[slot * max_sel + j] = (id >= 0 && id < rows) ? logits[(size_t)t * rows + id] : -INFINITY;
}

// ---------------------------------------------------------------------------
// Fast Top-16 (zero expf/softmax) + Fused TC8 Q4 VocabHead Greedy & Top-16
// ---------------------------------------------------------------------------

struct RecurrentMoEVocabTopK16Block {
    float val[16];
    int idx[16];
    int invalid;
};

struct RecurrentMoEVocabTopK16Out {
    int idx[16];
    float val[16];
    int invalid;
    int pad;
};

// Bitonic sort 256 elements descending (best at 0) using 128 threads in shared memory.
static __device__ __forceinline__ void recurrentMoE_topk_bitonic_256(float* shVal, int* shIdx, int tid) {
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int mask = j - 1;
            const int lo = ((tid & ~mask) << 1) | (tid & mask);
            const int hi = lo + j;
            const bool asc = ((lo & k) != 0);
            const float vlo = shVal[lo], vhi = shVal[hi];
            const int ilo = shIdx[lo], ihi = shIdx[hi];
            const bool doSwap = asc ? recurrentMoE_topk_better(vlo, ilo, vhi, ihi) : recurrentMoE_topk_better(vhi, ihi, vlo, ilo);
            if (doSwap) {
                shVal[lo] = vhi; shIdx[lo] = ihi;
                shVal[hi] = vlo; shIdx[hi] = ilo;
            }
            __syncthreads();
        }
    }
}

// Fast exact Top-16 without expf/softmax (for DFlash2 draft selection).
// Grid: (blocks <= 128, tokens, 1), Block: (128, 1, 1)
extern "C" __global__ void eos_rmoe_vocab_topk16_partial(
        const float* __restrict__ logits,
        RecurrentMoEVocabTopK16Block* __restrict__ partial,
        int rows) {
    __shared__ float shVal[256];
    __shared__ int shIdx[256];
    __shared__ unsigned int shCount;
    __shared__ int shInv[128];

    const int tid = threadIdx.x;
    const int sentinel = 0x7fffffff;
    logits += (size_t)blockIdx.y * rows;
    partial += (size_t)blockIdx.y * gridDim.x;

    shVal[tid] = -INFINITY;
    shIdx[tid] = sentinel;
    shVal[tid + 128] = -INFINITY;
    shIdx[tid + 128] = sentinel;
    if (tid == 0) shCount = 0u;
    __syncthreads();

    int inv = sentinel;
    const int stride = gridDim.x * 128;
    for (int base = blockIdx.x * 128; base < rows; base += stride) {
        const int i = base + tid;
        if (i < rows) {
            const float v = __ldg(logits + i);
            if (isfinite(v)) {
                if (recurrentMoE_topk_better(v, i, shVal[15], shIdx[15])) {
                    const unsigned int slot = atomicAdd(&shCount, 1u);
                    shVal[16 + slot] = v;
                    shIdx[16 + slot] = i;
                }
            } else {
                inv = min(inv, i);
            }
        }
        __syncthreads();
        const unsigned int cnt = shCount;
        if (cnt > 112u) {
            const unsigned int used = 16u + cnt;
            if ((unsigned int)tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
            if ((unsigned int)(tid + 128) >= used) { shVal[tid + 128] = -INFINITY; shIdx[tid + 128] = sentinel; }
            __syncthreads();
            recurrentMoE_topk_bitonic_256(shVal, shIdx, tid);
            if (tid == 0) shCount = 0u;
            __syncthreads();
        }
    }

    const unsigned int rem = shCount;
    if (rem > 0u) {
        const unsigned int used = 16u + rem;
        if ((unsigned int)tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
        if ((unsigned int)(tid + 128) >= used) { shVal[tid + 128] = -INFINITY; shIdx[tid + 128] = sentinel; }
        __syncthreads();
        recurrentMoE_topk_bitonic_256(shVal, shIdx, tid);
    }

    shInv[tid] = inv;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) shInv[tid] = min(shInv[tid], shInv[tid + off]);
        __syncthreads();
    }

    RecurrentMoEVocabTopK16Block* dst = partial + blockIdx.x;
    if (tid < 16) {
        dst->val[tid] = shVal[tid];
        dst->idx[tid] = shIdx[tid];
    }
    if (tid == 0) dst->invalid = shInv[0];
}

// Grid: (1, tokens, 1), Block: (128, 1, 1)
extern "C" __global__ void eos_rmoe_vocab_topk16_final(
        const RecurrentMoEVocabTopK16Block* __restrict__ partial,
        RecurrentMoEVocabTopK16Out* __restrict__ out,
        int blocks) {
    __shared__ float shVal[256];
    __shared__ int shIdx[256];
    __shared__ unsigned int shCount;
    __shared__ int shInv[128];

    const int tid = threadIdx.x;
    const int sentinel = 0x7fffffff;
    partial += (size_t)blockIdx.y * blocks;
    out += blockIdx.y;

    shVal[tid] = -INFINITY;
    shIdx[tid] = sentinel;
    shVal[tid + 128] = -INFINITY;
    shIdx[tid + 128] = sentinel;
    shInv[tid] = (tid < blocks) ? partial[tid].invalid : sentinel;
    if (tid == 0) shCount = 0u;
    __syncthreads();

    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) shInv[tid] = min(shInv[tid], shInv[tid + off]);
        __syncthreads();
    }

    const int total = blocks * 16;
    for (int base = 0; base < total; base += 128) {
        const int elem = base + tid;
        if (elem < total) {
            const int b = elem >> 4;
            const int k = elem & 15;
            const float v = partial[b].val[k];
            const int idx = partial[b].idx[k];
            if (idx != sentinel && recurrentMoE_topk_better(v, idx, shVal[15], shIdx[15])) {
                const unsigned int slot = atomicAdd(&shCount, 1u);
                shVal[16 + slot] = v;
                shIdx[16 + slot] = idx;
            }
        }
        __syncthreads();
        const unsigned int cnt = shCount;
        if (cnt > 112u) {
            const unsigned int used = 16u + cnt;
            if ((unsigned int)tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
            if ((unsigned int)(tid + 128) >= used) { shVal[tid + 128] = -INFINITY; shIdx[tid + 128] = sentinel; }
            __syncthreads();
            recurrentMoE_topk_bitonic_256(shVal, shIdx, tid);
            if (tid == 0) shCount = 0u;
            __syncthreads();
        }
    }
    const unsigned int rem = shCount;
    if (rem > 0u) {
        const unsigned int used = 16u + rem;
        if ((unsigned int)tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
        if ((unsigned int)(tid + 128) >= used) { shVal[tid + 128] = -INFINITY; shIdx[tid + 128] = sentinel; }
        __syncthreads();
        recurrentMoE_topk_bitonic_256(shVal, shIdx, tid);
    }

    if (tid < 16) {
        const int idx = shIdx[tid];
        out->idx[tid] = (idx == sentinel) ? -1 : idx;
        out->val[tid] = shVal[tid];
    }
    if (tid == 0) {
        out->invalid = shInv[0];
        out->pad = 0;
    }
}

// Persistent Fused INT8 Tensor Core Q4 VocabHead + Exact Online ArgMax (zero logits DRAM traffic!).
// Grid: (blocks <= 128, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 8) void eos_delta_q4_vocab_greedy_tc8(
        const unsigned char* __restrict__ packed,
        const signed char* __restrict__ input,
        const float* __restrict__ inputScales,
        RecurrentMoEVocabPick* __restrict__ partial,
        int rows,
        int cols,
        int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) float4 smem[3 * 32];
    const int sentinel = 0x7fffffff;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int laneRow = lane >> 2;
    const int laneCol = lane & 3;
    const int t0 = laneCol * 2;
    const int t1 = t0 + 1;
    const bool validT0 = t0 < tokens;
    const bool validT1 = t1 < tokens;
    RecurrentMoEVocabPick best0{-INFINITY, sentinel, sentinel};
    RecurrentMoEVocabPick best1{-INFINITY, sentinel, sentinel};

    for (int firstRow = blockIdx.x * 16; firstRow < rows; firstRow += gridDim.x * 16) {
        float o0, o1, o2, o3;
        q4_tc_tile16x8_accum(packed, input, inputScales, smem, firstRow, rows, cols, tokens, o0, o1, o2, o3);
        if (warp == 0) {
            const int r0 = firstRow + laneRow;
            const int r1 = r0 + 8;
            if (r0 < rows) {
                if (validT0) {
                    if (isfinite(o0)) best0 = recurrentMoE_vocab_merge(best0, {o0, r0, sentinel});
                    else best0.invalid = min(best0.invalid, r0);
                }
                if (validT1) {
                    if (isfinite(o1)) best1 = recurrentMoE_vocab_merge(best1, {o1, r0, sentinel});
                    else best1.invalid = min(best1.invalid, r0);
                }
            }
            if (r1 < rows) {
                if (validT0) {
                    if (isfinite(o2)) best0 = recurrentMoE_vocab_merge(best0, {o2, r1, sentinel});
                    else best0.invalid = min(best0.invalid, r1);
                }
                if (validT1) {
                    if (isfinite(o3)) best1 = recurrentMoE_vocab_merge(best1, {o3, r1, sentinel});
                    else best1.invalid = min(best1.invalid, r1);
                }
            }
        }
        __syncthreads();
    }
    if (warp == 0) {
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const float bs0 = __shfl_xor_sync(0xffffffffu, best0.score, off);
            const int bt0 = __shfl_xor_sync(0xffffffffu, best0.token, off);
            const int bi0 = __shfl_xor_sync(0xffffffffu, best0.invalid, off);
            best0 = recurrentMoE_vocab_merge(best0, {bs0, bt0, bi0});
            const float bs1 = __shfl_xor_sync(0xffffffffu, best1.score, off);
            const int bt1 = __shfl_xor_sync(0xffffffffu, best1.token, off);
            const int bi1 = __shfl_xor_sync(0xffffffffu, best1.invalid, off);
            best1 = recurrentMoE_vocab_merge(best1, {bs1, bt1, bi1});
        }
        if (laneRow == 0) {
            if (validT0) partial[(size_t)t0 * gridDim.x + blockIdx.x] = best0;
            if (validT1) partial[(size_t)t1 * gridDim.x + blockIdx.x] = best1;
        }
    }
#else
    (void)packed; (void)input; (void)inputScales; (void)partial; (void)rows; (void)cols; (void)tokens;
#endif
}

// Persistent Fused INT8 Tensor Core Q4 VocabHead + Exact Online Top-16 (zero logits DRAM traffic!).
// Grid: (blocks <= 128, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 8) void eos_delta_q4_vocab_topk16_tc8(
        const unsigned char* __restrict__ packed,
        const signed char* __restrict__ input,
        const float* __restrict__ inputScales,
        RecurrentMoEVocabTopK16Block* __restrict__ partial,
        int rows,
        int cols,
        int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) float4 smem[3 * 32];
    __shared__ float shVal[8][16];
    __shared__ int shIdx[8][16];
    __shared__ float shMinV[8];
    __shared__ int shMinI[8];
    __shared__ int shInv[8];
    __shared__ float shTileV[8][16];
    __shared__ int shTileI[8][16];

    const int sentinel = 0x7fffffff;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int laneRow = lane >> 2;
    const int laneCol = lane & 3;
    const int t0 = laneCol * 2;
    const int t1 = t0 + 1;
    const bool validT0 = t0 < tokens;
    const bool validT1 = t1 < tokens;

    {
        const int tInit = tid >> 4;
        const int kInit = tid & 15;
        shVal[tInit][kInit] = -INFINITY;
        shIdx[tInit][kInit] = sentinel;
    }
    if (tid < 8) {
        shMinV[tid] = -INFINITY;
        shMinI[tid] = sentinel;
        shInv[tid] = sentinel;
    }
    __syncthreads();

    for (int firstRow = blockIdx.x * 16; firstRow < rows; firstRow += gridDim.x * 16) {
        float o0, o1, o2, o3;
        q4_tc_tile16x8_accum(packed, input, inputScales, smem, firstRow, rows, cols, tokens, o0, o1, o2, o3);
        if (warp == 0) {
            const int r0 = firstRow + laneRow;
            const int r1 = r0 + 8;
            const bool validR0 = r0 < rows;
            const bool validR1 = r1 < rows;
            bool hit = false;
            if (validR0) {
                if (validT0 && (!isfinite(o0) || recurrentMoE_topk_better(o0, r0, shMinV[t0], shMinI[t0]))) hit = true;
                if (validT1 && (!isfinite(o1) || recurrentMoE_topk_better(o1, r0, shMinV[t1], shMinI[t1]))) hit = true;
            }
            if (validR1) {
                if (validT0 && (!isfinite(o2) || recurrentMoE_topk_better(o2, r1, shMinV[t0], shMinI[t0]))) hit = true;
                if (validT1 && (!isfinite(o3) || recurrentMoE_topk_better(o3, r1, shMinV[t1], shMinI[t1]))) hit = true;
            }
            if (__any_sync(0xffffffffu, hit)) {
                if (validT0) {
                    shTileV[t0][laneRow] = validR0 ? o0 : -INFINITY;
                    shTileI[t0][laneRow] = validR0 ? r0 : sentinel;
                    shTileV[t0][laneRow + 8] = validR1 ? o2 : -INFINITY;
                    shTileI[t0][laneRow + 8] = validR1 ? r1 : sentinel;
                }
                if (validT1) {
                    shTileV[t1][laneRow] = validR0 ? o1 : -INFINITY;
                    shTileI[t1][laneRow] = validR0 ? r0 : sentinel;
                    shTileV[t1][laneRow + 8] = validR1 ? o3 : -INFINITY;
                    shTileI[t1][laneRow + 8] = validR1 ? r1 : sentinel;
                }
                __syncwarp();
                if (lane < tokens) {
                    const int t = lane;
                    for (int r = 0; r < 16; ++r) {
                        const float v = shTileV[t][r];
                        const int idx = shTileI[t][r];
                        if (idx == sentinel) continue;
                        if (!isfinite(v)) {
                            shInv[t] = min(shInv[t], idx);
                        } else if (recurrentMoE_topk_better(v, idx, shVal[t][15], shIdx[t][15])) {
                            int pos = 15;
                            while (pos > 0 && recurrentMoE_topk_better(v, idx, shVal[t][pos - 1], shIdx[t][pos - 1])) {
                                shVal[t][pos] = shVal[t][pos - 1];
                                shIdx[t][pos] = shIdx[t][pos - 1];
                                --pos;
                            }
                            shVal[t][pos] = v;
                            shIdx[t][pos] = idx;
                        }
                    }
                    shMinV[t] = shVal[t][15];
                    shMinI[t] = shIdx[t][15];
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    const int tOut = tid >> 4;
    const int kOut = tid & 15;
    if (tOut < tokens) {
        RecurrentMoEVocabTopK16Block* dst = partial + (size_t)tOut * gridDim.x + blockIdx.x;
        dst->val[kOut] = shVal[tOut][kOut];
        dst->idx[kOut] = shIdx[tOut][kOut];
        if (kOut == 0) dst->invalid = shInv[tOut];
    }
#else
    (void)packed; (void)input; (void)inputScales; (void)partial; (void)rows; (void)cols; (void)tokens;
#endif
}
