template <int Tile>
static __device__ void recurrent_moe_router_project(const unsigned short* __restrict__ weights,
        const float* __restrict__ input, float* __restrict__ scores, int experts, int hidden, int tokens, int avx) {
    (void)avx;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= experts) return;
    const int lane = threadIdx.x & 31;
    const int first = blockIdx.y * Tile;
    const int valid = min(Tile, tokens - first);
    float sum[Tile] = {}, unused[Tile] = {};
    shared_dot_warp<Tile, false>(weights + row * hidden, nullptr, input + first * hidden, hidden, valid, lane, sum, unused);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < Tile; ++t) if (t < valid) scores[(first + t) * experts + row] = sum[t];
    }
}

extern "C" __global__ void eos_rmoe_router_prefill(const unsigned short* weights,
        const float* input, float* scores, int experts, int hidden, int tokens, int avx) {
    recurrent_moe_router_project<16>(weights, input, scores, experts, hidden, tokens, avx);
}

// High-occupancy split-K router projection: 1 CTA (4 warps = 128 threads) per expert row
// saturates all SMs (256 CTAs = 1024 warps vs 64 CTAs = 256 warps) with coalesced uint4 BF16 loads.
template <int Tile>
static __device__ void recurrent_moe_router_project_splitk(const unsigned short* __restrict__ weights,
        const float* __restrict__ input, float* __restrict__ scores, int experts, int hidden, int tokens) {
    const int row = blockIdx.x;
    if (row >= experts) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int first = blockIdx.y * Tile;
    const int valid = min(Tile, tokens - first);
    const unsigned short* wRow = weights + (size_t)row * hidden;
    const float* xBase = input + (size_t)first * hidden;
    const uint4* wVec = reinterpret_cast<const uint4*>(wRow);

    float sum[Tile] = {};
    if (hidden == 2048) {
        const int base0 = warp * 256;
        const int base1 = base0 + 1024;
        const uint4 aw0 = __ldg(wVec + (base0 >> 3) + lane);
        const uint4 aw1 = __ldg(wVec + (base1 >> 3) + lane);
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
        const int colOff0 = base0 + (lane << 3);
        const int colOff1 = base1 + (lane << 3);
        #pragma unroll
        for (int t = 0; t < Tile; ++t) {
            if (t >= valid) continue;
            const float* xp0 = xBase + (size_t)t * 2048 + colOff0;
            const float* xp1 = xBase + (size_t)t * 2048 + colOff1;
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
        }
    } else for (int base = warp * 256; base < hidden; base += 1024) {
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
        const int colOff = base + (lane << 3);
        #pragma unroll
        for (int t = 0; t < Tile; ++t) {
            if (t >= valid) continue;
            const float* xp = xBase + (size_t)t * hidden + colOff;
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
        }
    }
    __shared__ float partials[4][Tile];
    #pragma unroll
    for (int t = 0; t < Tile; ++t) {
        if (t >= valid) continue;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], off);
        }
        if (lane == 0) partials[warp][t] = sum[t];
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        #pragma unroll
        for (int t = 0; t < Tile; ++t) {
            if (t < valid) {
                scores[(first + t) * experts + row] =
                    (partials[0][t] + partials[1][t]) + (partials[2][t] + partials[3][t]);
            }
        }
    }
}

extern "C" __global__ void eos_rmoe_router_project_one(const unsigned short* weights,
        const float* input, float* scores, int experts, int hidden, int tokens, int avx) {
    if (gridDim.x == (unsigned int)experts && (hidden & 255) == 0 &&
        ((((size_t)weights | (size_t)input) & 15u) == 0)) {
        recurrent_moe_router_project_splitk<1>(weights, input, scores, experts, hidden, tokens);
        return;
    }
    recurrent_moe_router_project<1>(weights, input, scores, experts, hidden, tokens, avx);
}

extern "C" __global__ void eos_rmoe_router_project_pair(const unsigned short* weights,
        const float* input, float* scores, int experts, int hidden, int tokens, int avx) {
    if (gridDim.x == (unsigned int)experts && (hidden & 255) == 0 &&
        ((((size_t)weights | (size_t)input) & 15u) == 0)) {
        recurrent_moe_router_project_splitk<2>(weights, input, scores, experts, hidden, tokens);
        return;
    }
    recurrent_moe_router_project<2>(weights, input, scores, experts, hidden, tokens, avx);
}

extern "C" __global__ void eos_rmoe_router_project_triple(const unsigned short* weights,
        const float* input, float* scores, int experts, int hidden, int tokens, int avx) {
    if (gridDim.x == (unsigned int)experts && (hidden & 255) == 0 &&
        ((((size_t)weights | (size_t)input) & 15u) == 0)) {
        recurrent_moe_router_project_splitk<3>(weights, input, scores, experts, hidden, tokens);
        return;
    }
    recurrent_moe_router_project<3>(weights, input, scores, experts, hidden, tokens, avx);
}

extern "C" __global__ void eos_rmoe_router_project_batch(const unsigned short* weights,
        const float* input, float* scores, int experts, int hidden, int tokens, int avx) {
    if (gridDim.x == (unsigned int)experts && (hidden & 255) == 0 &&
        ((((size_t)weights | (size_t)input) & 15u) == 0)) {
        if (tokens == 4) {
            recurrent_moe_router_project_splitk<4>(weights, input, scores, experts, hidden, 4);
            return;
        }
        recurrent_moe_router_project_splitk<8>(weights, input, scores, experts, hidden, tokens);
        return;
    }
    recurrent_moe_router_project<8>(weights, input, scores, experts, hidden, tokens, avx);
}

// Router prefill GEMM (BM=64, BN=64, BK=16, 256 threads):
// Native sm_80+ 3-slice BF16 m16n8k16 Tensor Cores (full 24-bit FP32 precision) with compute_75 fallback.
extern "C" __global__ void eos_rmoe_router_gemm(const unsigned short* __restrict__ weights,
        const float* __restrict__ input, float* __restrict__ scores, int experts, int hidden, int tokens) {
    const int tid = threadIdx.x;
    const int firstRow = blockIdx.x * 64;
    const int firstTok = blockIdx.y * 64;
    if (firstRow >= experts || firstTok >= tokens) return;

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

    for (int k0 = 0; k0 < hidden; k0 += 32) {
        if (rowIdx < experts) {
            *reinterpret_cast<uint4*>(&wSmem[loadRow][loadK8]) =
                __ldg(reinterpret_cast<const uint4*>(weights + (size_t)rowIdx * hidden + k0 + loadK8));
        } else {
            *reinterpret_cast<uint4*>(&wSmem[loadRow][loadK8]) = make_uint4(0u, 0u, 0u, 0u);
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
        if (r0 < experts) {
            if (t0 < tokens) scores[(size_t)t0 * experts + r0] = acc[nt][0];
            if (t1 < tokens) scores[(size_t)t1 * experts + r0] = acc[nt][1];
        }
        if (r1 < experts) {
            if (t0 < tokens) scores[(size_t)t0 * experts + r1] = acc[nt][2];
            if (t1 < tokens) scores[(size_t)t1 * experts + r1] = acc[nt][3];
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

    for (int k0 = 0; k0 < hidden; k0 += 16) {
        if (rowIdx < experts) {
            const uint2 rw = __ldg(reinterpret_cast<const uint2*>(weights + (size_t)rowIdx * hidden + k0 + loadK4));
            wSmem[loadK4 + 0][loadRow] = shared_bf16((unsigned short)(rw.x & 0xffffu));
            wSmem[loadK4 + 1][loadRow] = shared_bf16((unsigned short)(rw.x >> 16));
            wSmem[loadK4 + 2][loadRow] = shared_bf16((unsigned short)(rw.y & 0xffffu));
            wSmem[loadK4 + 3][loadRow] = shared_bf16((unsigned short)(rw.y >> 16));
        } else {
            wSmem[loadK4 + 0][loadRow] = 0.0f; wSmem[loadK4 + 1][loadRow] = 0.0f;
            wSmem[loadK4 + 2][loadRow] = 0.0f; wSmem[loadK4 + 3][loadRow] = 0.0f;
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
    #pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
        const int r = rBase + mr;
        if (r < experts) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t = tBase + nt;
                if (t < tokens) scores[(size_t)t * experts + r] = acc[mr][nt];
            }
        }
    }
#endif
}

template <int Capacity>
static __device__ __forceinline__ void recurrentMoE_store_routes(const int* ranks, const double* exponentials,
        double total, float* weights, int* ids, int top) {
    __shared__ int selected[Capacity];
    __shared__ float coefficients[Capacity];
    for (int i = 0; i < top; ++i) {
        const int expert = ranks[i];
        const float weight = total > 0 ? (float)(exponentials[i] / total) : 0;
        int slot = i;
        while (slot > 0 && expert < selected[slot - 1]) {
            selected[slot] = selected[slot - 1];
            coefficients[slot] = coefficients[slot - 1];
            --slot;
        }
        selected[slot] = expert;
        coefficients[slot] = weight;
    }
    for (int i = 0; i < top; ++i) {
        ids[i] = selected[i];
        weights[i] = coefficients[i];
    }
}

static __device__ __forceinline__ bool recurrentMoE_better_route(float a, int ai, float b, int bi) {
    return a > b || (a == b && ai < bi);
}

// Match Go's score rank, expert ID tie break and FP64 normalization order.
// The expert reduction consumes the selected pairs in ascending expert ID.
extern "C" __global__ void eos_rmoe_route_decode(const float* scores, float* weights, int* ids,
        int* status, int experts, int top, int normalize, int layer) {
    scores += blockIdx.x * experts;
    weights += blockIdx.x * top;
    ids += blockIdx.x * top;
    extern __shared__ float values[];
    int* ranks = reinterpret_cast<int*>(values + blockDim.x);
    __shared__ double exponentials[32];
    const int lane = threadIdx.x;
    float score = lane < experts ? scores[lane] : -INFINITY;
    if (lane < experts && !isfinite(score)) {
        atomicMin(status, layer * experts + lane);
        score = -INFINITY;
    }
    values[lane] = score;
    ranks[lane] = lane;
    __syncthreads();
    for (int size = 2; size <= blockDim.x; size *= 2) {
        for (int distance = size / 2; distance > 0; distance /= 2) {
            const int peer = lane ^ distance;
            if (lane < peer) {
                const float a = values[lane], b = values[peer];
                const int ai = ranks[lane], bi = ranks[peer];
                const bool aBetter = recurrentMoE_better_route(a, ai, b, bi);
                const bool descending = (lane & size) == 0;
                if (aBetter != descending) {
                    values[lane] = b; ranks[lane] = bi;
                    values[peer] = a; ranks[peer] = ai;
                }
            }
            __syncthreads();
        }
    }
    if (lane != 0) return;
    const double shift = (double)values[0];
    double total = 0;
    for (int i = 0; i < (normalize ? top : experts); ++i) {
        const double e = isfinite(shift) ? exp((double)values[i] - shift) : 0;
        if (i < top) exponentials[i] = e;
        total += e;
    }
    recurrentMoE_store_routes<32>(ranks, exponentials, total, weights, ids, top);
}

// RecurrentMoE selects eight of 256 experts and normalizes only that prefix.
// Keep eight candidates per warp, then merge those sorted lists.
extern "C" __global__ void eos_rmoe_route_top8(const float* scores, float* weights, int* ids,
        int* status, int experts, int top, int normalize, int layer) {
    constexpr unsigned int warpMask = 0xffffffffu, mergeMask = 0xffu;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int id = threadIdx.x;
    float score = scores[blockIdx.x * experts + id];
    if (!isfinite(score)) {
        atomicMin(status, layer * experts + id);
        score = -INFINITY;
    }
    #pragma unroll
    for (int size = 2; size <= 32; size *= 2) {
        #pragma unroll
        for (int distance = size / 2; distance > 0; distance /= 2) {
            const float peer = __shfl_xor_sync(warpMask, score, distance);
            const int peerID = __shfl_xor_sync(warpMask, id, distance);
            const bool keepBetter = ((lane & size) == 0) == ((lane & distance) == 0);
            if (recurrentMoE_better_route(peer, peerID, score, id) == keepBetter) {
                score = peer;
                id = peerID;
            }
        }
    }
    __shared__ float candidates[64], rankedScores[8];
    __shared__ int candidateIDs[64], rankedIDs[8];
    __shared__ double exponentials[8];
    if (lane < 8) {
        candidates[warp * 8 + lane] = score;
        candidateIDs[warp * 8 + lane] = id;
    }
    __syncthreads();
    if (threadIdx.x >= 8) return;

    int cursor = lane * 8;
    #pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = candidates[cursor];
        int bestID = candidateIDs[cursor];
        const int firstID = bestID;
        #pragma unroll
        for (int distance = 4; distance > 0; distance /= 2) {
            const float peer = __shfl_xor_sync(mergeMask, best, distance, 8);
            const int peerID = __shfl_xor_sync(mergeMask, bestID, distance, 8);
            if (recurrentMoE_better_route(peer, peerID, best, bestID)) {
                best = peer;
                bestID = peerID;
            }
        }
        cursor += firstID == bestID;
        if (lane == 0) {
            rankedScores[rank] = best;
            rankedIDs[rank] = bestID;
        }
    }
    __syncwarp(mergeMask);
    const double shift = rankedScores[0];
    exponentials[lane] = isfinite(shift) ? exp((double)rankedScores[lane] - shift) : 0;
    __syncwarp(mergeMask);
    if (lane != 0) return;
    double total = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) total += exponentials[i];
    recurrentMoE_store_routes<8>(rankedIDs, exponentials, total, weights + blockIdx.x * top, ids + blockIdx.x * top, 8);
}

// Fused top-8 routing + short-block route packing for 256 experts, top-8, normalized, tokens <= 8.
// When launched with tokens*256 threads (tokens <= 4), sorts and normalizes all tokens in parallel!
extern "C" __global__ __launch_bounds__(1024, 1) void eos_rmoe_route_top8_pack(const float* __restrict__ scores, float* __restrict__ weights,
        int* __restrict__ ids, int* __restrict__ status, int* __restrict__ groups, int* __restrict__ active,
        int* __restrict__ tokenIDs, int* __restrict__ scatter, int tokens, int tile, int layer) {
    constexpr unsigned int warpMask = 0xffffffffu, mergeMask = 0xffu;
    const int tid = threadIdx.x;
    __shared__ int sIds[128];
    __shared__ int groupStart[128];

    const int activeGroups = blockDim.x >> 8;
    const int group = tid >> 8;
    const int local = tid & 255;
    const int lane = local & 31, warp = local >> 5;
    __shared__ float candidates[4][64], rankedScores[4][8];
    __shared__ int candidateIDs[4][64], rankedIDs[4][8];
    __shared__ double exponentials[4][8];
    __shared__ int selIds[4][8];
    __shared__ float selWeights[4][8];

    const int passes = (tokens + activeGroups - 1) / activeGroups;
    for (int pass = 0; pass < passes; ++pass) {
        const int tok = pass * activeGroups + group;
        if (tok < tokens) {
            int id = local;
            float score = __ldg(scores + tok * 256 + id);
            if (!isfinite(score)) {
                atomicMin(status, layer * 256 + id);
                score = -INFINITY;
            }
            #pragma unroll
            for (int size = 2; size <= 32; size *= 2) {
                #pragma unroll
                for (int distance = size / 2; distance > 0; distance /= 2) {
                    const float peer = __shfl_xor_sync(warpMask, score, distance);
                    const int peerID = __shfl_xor_sync(warpMask, id, distance);
                    const bool keepBetter = ((lane & size) == 0) == ((lane & distance) == 0);
                    if (recurrentMoE_better_route(peer, peerID, score, id) == keepBetter) {
                        score = peer;
                        id = peerID;
                    }
                }
            }
            if (lane < 8) {
                candidates[group][warp * 8 + lane] = score;
                candidateIDs[group][warp * 8 + lane] = id;
            }
        }
        __syncthreads();
        if (tok < tokens && local < 8) {
            int cursor = lane * 8;
            #pragma unroll
            for (int rank = 0; rank < 8; ++rank) {
                float best = candidates[group][cursor];
                int bestID = candidateIDs[group][cursor];
                const int firstID = bestID;
                #pragma unroll
                for (int distance = 4; distance > 0; distance /= 2) {
                    const float peer = __shfl_xor_sync(mergeMask, best, distance, 8);
                    const int peerID = __shfl_xor_sync(mergeMask, bestID, distance, 8);
                    if (recurrentMoE_better_route(peer, peerID, best, bestID)) {
                        best = peer;
                        bestID = peerID;
                    }
                }
                cursor += firstID == bestID;
                if (lane == 0) {
                    rankedScores[group][rank] = best;
                    rankedIDs[group][rank] = bestID;
                }
            }
            __syncwarp(mergeMask);
            const double shift = rankedScores[group][0];
            exponentials[group][lane] = isfinite(shift) ? exp((double)rankedScores[group][lane] - shift) : 0;
            __syncwarp(mergeMask);
            if (lane == 0) {
                double total = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) total += exponentials[group][i];
                for (int i = 0; i < 8; ++i) {
                    const int expert = rankedIDs[group][i];
                    const float weight = total > 0 ? (float)(exponentials[group][i] / total) : 0;
                    int slot = i;
                    while (slot > 0 && expert < selIds[group][slot - 1]) {
                        selIds[group][slot] = selIds[group][slot - 1];
                        selWeights[group][slot] = selWeights[group][slot - 1];
                        --slot;
                    }
                    selIds[group][slot] = expert;
                    selWeights[group][slot] = weight;
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sIds[tok * 8 + i] = selIds[group][i];
                    ids[tok * 8 + i] = selIds[group][i];
                    weights[tok * 8 + i] = selWeights[group][i];
                }
            }
        }
        __syncthreads();
    }

    const int routes = tokens * 8;
    int expert = 0, rank = 0, sameBefore = 0, sameCount = 0;
    bool starts = false;
    if (tid < routes) {
        expert = sIds[tid];
        for (int i = 0; i < routes; ++i) {
            const int id = sIds[i];
            sameCount += id == expert;
            sameBefore += id == expert && i < tid;
            rank += id < expert || (id == expert && i < tid);
        }
        starts = sameBefore % tile == 0;
        groupStart[rank] = starts;
        tokenIDs[rank] = tid >> 3;
        scatter[tid] = rank;
    }
    __syncthreads();
    if (tid == 0) {
        int count = 0;
        for (int i = 0; i < routes; ++i) count += groupStart[i];
        *active = count;
    }
    if (starts) {
        int slot = 0;
        for (int i = 0; i < rank; ++i) slot += groupStart[i];
        groups[3 * slot] = expert;
        groups[3 * slot + 1] = rank;
        groups[3 * slot + 2] = min(tile, sameCount - sameBefore);
    }
}
