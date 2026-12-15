// Integer tensor products estimate the score and bound the original FP32 FMA score.
// The prefilter may keep extra keys. Only the original FP32 arithmetic ranks them.
template <typename Input, int Heads>
static __device__ __forceinline__ void indexer_pack_bounded(
        const Input* __restrict__ input, signed char* __restrict__ codes,
        float4* __restrict__ stats, int count, int padded) {
    constexpr int Width = 128, Warps = 8;
    const int vec = blockIdx.x * Warps + (threadIdx.x >> 5);
    if (vec >= padded * Heads) return;
    const int row = vec / Heads, head = vec % Heads, lane = threadIdx.x & 31;
    const size_t src = (size_t)row * (Heads == 1 ? Width : 5*Width) + head * Width + lane*4;
    float x[4], maximum = 0.0f;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        x[j] = row < count ? (float)input[src+j] : 0.0f;
        const float a = isfinite(x[j]) && fabsf(x[j]) <= 1024.0f ? fabsf(x[j]) : INFINITY;
        maximum = fmaxf(maximum,a);
    }
    maximum = q4_warp_max(maximum);
    // Power-of-two scales make the integer dot-product rescaling exact.
    const int exponent = (__float_as_uint(maximum) >> 23) & 255;
    const float scale = exponent == 255 ? 0.0f : __uint_as_float(max(103, exponent-13) << 23);
    const float inv = scale != 0.0f ? 1.0f/scale : 0.0f;
    float sq = 0.0f, quantSq = 0.0f, errSq = 0.0f;
    unsigned int packedHi = 0, packedLo = 0;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        const int code = scale == 0.0f ? 0 : max(-16256,min(16256,__float2int_rn(x[j]*inv)));
        const int hi = (code+64) >> 7;
        const int lo = code-hi*128;
        packedHi |= (static_cast<unsigned int>(hi)&255) << (j*8);
        packedLo |= (static_cast<unsigned int>(lo)&255) << (j*8);
        const float approx = code*scale, err = x[j]-approx;
        sq += x[j]*x[j];
        quantSq += approx*approx;
        errSq += err*err;
    }
#if __CUDA_ARCH__ >= 800
    if constexpr (Heads == 1) {
        const int p = lane >> 3, c = lane & 3, half = (lane >> 2) & 1;
        reinterpret_cast<uint2*>(codes)[(size_t)((((vec >> 3) * 4 + p) * 32 + (vec & 7) * 4 + c) * 2 + half)] = make_uint2(packedHi, packedLo);
    } else
#endif
    {
        reinterpret_cast<unsigned int*>(codes)[(size_t)vec*64+lane] = packedHi;
        reinterpret_cast<unsigned int*>(codes)[(size_t)vec*64+32+lane] = packedLo;
    }
    const float n = q4_warp_sum(sq), nq = q4_warp_sum(quantSq), ne = q4_warp_sum(errSq);
    if (lane == 0) {
        // Inflate for the rounded subtraction, squared sum, and square root.
        stats[vec] = make_float4(scale, sqrtf(n)*1.00001f+1.0e-15f,
                                sqrtf(nq)*1.00001f+1.0e-15f, sqrtf(ne)*1.00001f+1.0e-15f);
    }
}

extern "C" __global__ __launch_bounds__(256) void eos_index_bound_pack_query(
        const float* input, signed char* codes, float4* stats, int count, int padded) {
    indexer_pack_bounded<float,4>(input,codes,stats,count,padded);
}
extern "C" __global__ __launch_bounds__(256) void eos_index_bound_pack_key(
        const __half* input, signed char* codes, float4* stats, int count, int padded) {
    indexer_pack_bounded<__half,1>(input,codes,stats,count,padded);
}

extern "C" __global__ __launch_bounds__(128) void eos_index_bound_tensor(
        const signed char* __restrict__ queries,
        const signed char* __restrict__ keys,
        const float4* __restrict__ qStats,
        const float4* __restrict__ kStats,
        float* __restrict__ lower,
        int past, int seqOffset, int chunk, int idxBlock, int topK, int stride) {
    constexpr int Width = 128, Q = 16, K = 64, Heads = 4;
    const int tid = threadIdx.x;
    const int firstRow = blockIdx.y * Q;
    const int firstPosition = past + seqOffset;
    const int maxBlocks = (firstPosition + min(chunk,firstRow + Q)) / idxBlock;
    if (maxBlocks <= topK) return;
    __shared__ __align__(32) float dots[Heads][Q][K];
    const float4* norms = qStats + (size_t)(seqOffset + firstRow) * Heads;
    __shared__ float scales[Heads][Q];
    __shared__ float4 summedNorms[Q];
    if (tid < Q) {
        float n = 0.0f, nq = 0.0f, err = 0.0f, scaleSum = 0.0f;
        bool valid = true;
        #pragma unroll
        for (int h = 0; h < Heads; ++h) {
            const float4 qn = norms[tid*Heads+h];
            scales[h][tid] = qn.x;
            n += qn.y;
            nq += qn.z;
            err += qn.w;
            scaleSum += qn.x;
            if (qn.x == 0.0f) valid = false;
        }
        summedNorms[tid] = make_float4(valid ? scaleSum : 0.0f,n,nq,err);
    }
    __syncthreads();
#if __CUDA_ARCH__ >= 800
    // Keep query fragments in registers across the larger key tiles.
    const int head = tid >> 5;
    const int lane = tid & 31, row = lane >> 2, col = lane & 3;
    const signed char* q = queries + ((size_t)(seqOffset + firstRow) * Heads + head) * 2*Width;
    const auto* q0 = reinterpret_cast<const int*>(q + (size_t)row*Heads*2*Width) + col;
    const auto* q1 = q0 + 8*Heads*64;
    int qHi[4][4], qLo[4][4];
    #pragma unroll
    for (int part = 0; part < 4; ++part) {
        const int i = part * 8;
        qHi[part][0] = __ldg(q0+i);
        qHi[part][1] = __ldg(q1+i);
        qHi[part][2] = __ldg(q0+i+4);
        qHi[part][3] = __ldg(q1+i+4);
        qLo[part][0] = __ldg(q0+32+i);
        qLo[part][1] = __ldg(q1+32+i);
        qLo[part][2] = __ldg(q0+32+i+4);
        qLo[part][3] = __ldg(q1+32+i+4);
    }
#endif
    for (int firstKey = blockIdx.x*K; firstKey < maxBlocks; firstKey += gridDim.x*K) {
#if __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int tile = 0; tile < 8; ++tile) {
            int hh0=0,hh1=0,hh2=0,hh3=0, cross0=0,cross1=0,cross2=0,cross3=0;
            #pragma unroll
            for (int i=0; i<32; i+=8) {
                const int* a = qHi[i/8];
                const int* x = qLo[i/8];
                const int4 v = __ldg(reinterpret_cast<const int4*>(keys) + (((size_t)(firstKey >> 3) + tile) * 4 + i / 8) * 32 + lane);
                const int b0 = v.x, y0 = v.y, b1 = v.z, y1 = v.w;
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(hh0), "+r"(hh1), "+r"(hh2), "+r"(hh3)
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(cross0), "+r"(cross1), "+r"(cross2), "+r"(cross3)
                    : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(b0), "r"(b1));
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(cross0), "+r"(cross1), "+r"(cross2), "+r"(cross3)
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(y0), "r"(y1));
            }
            // Store the dot divided by 128. The missing low/low term is
            // handled by the score bound using |low| <= 64.
            // Paired stores stay adjacent while lanes spread across shared banks.
            reinterpret_cast<float2*>(&dots[head][row])[((tile*8+2*col) ^ ((row & 3) << 3)) >> 1] = make_float2(hh0*128.0f+cross0, hh1*128.0f+cross1);
            reinterpret_cast<float2*>(&dots[head][row+8])[((tile*8+2*col) ^ ((row & 3) << 3)) >> 1] = make_float2(hh2*128.0f+cross2, hh3*128.0f+cross3);
        }
#else
        for (int i=tid; i<Heads*Q*K; i+=128) {
            const int h=i/(Q*K), row=(i/K)%Q, col=i%K;
            const signed char* qrow=queries+((size_t)(seqOffset+firstRow+row)*Heads+h)*2*Width;
            const signed char* krow=keys+(size_t)(firstKey+col)*2*Width;
            int hh=0,cross=0;
            for (int j=0; j<Width; ++j) {
                hh += (int)qrow[j]*(int)krow[j];
                cross += (int)qrow[j]*(int)krow[j+Width]+(int)qrow[j+Width]*(int)krow[j];
            }
            dots[h][row][col ^ ((row & 3) << 3)]=hh*128.0f+cross;
        }
#endif
        __syncthreads();
        for (int i = tid; i < Q*K; i += 128) {
            const int row = i / K, block = i % K;
            const int keyID = firstKey + block, scoreRow = firstRow + row;
            const int blocks = (firstPosition + scoreRow + 1) / idxBlock;
            if (scoreRow < chunk && keyID < blocks && blocks > topK) {
                const float4 kn = kStats[keyID];
                const float4 qn = summedNorms[row];
                // Lifetime: this row's float32 workspace is temporarily two
                // uint16 planes (low, then high); rescore overwrites it as
                // float32 after the filter has consumed the bounds.
                unsigned short* const lowPlane = reinterpret_cast<unsigned short*>(lower + (size_t)scoreRow*stride);
                unsigned short* const highPlane = lowPlane + stride;
                if (qn.x == 0.0f || kn.x == 0.0f) {
                    lowPlane[keyID] = 0;
                    highPlane[keyID] = 0x7c00;
                } else {
                    float value = 0.0f;
                    #pragma unroll
                    for (int h = 0; h < Heads; ++h) {
                        const float dot = dots[h][row][block ^ ((row & 3) << 3)] * (128.0f*scales[h][row]*kn.x);
                        value += fmaxf(0.0f,dot);
                    }
                    // All four ReLUs are 1-Lipschitz. Bound the sum of the dot
                    // errors with the summed query norms, then account for
                    // rounding of both four-head sums.
                    const float err0 = qn.w*kn.y + qn.z*kn.w;
                    const float err1 = qn.y*kn.w + qn.w*kn.z;
                    const float err = ((fminf(err0,err1) + 0.00001f*qn.y*kn.y + 524288.0f*qn.x*kn.x)*1.00002f +
                                       value*0.000002f) + 1.0e-12f;
                    // Round the endpoints outward when packing the interval.
                    const unsigned int low = __half_as_ushort(__float2half_rd(
                        fmaxf(0.0f, __fsub_rd(value, err)))) & 0x7fffu;
                    const unsigned int high = __half_as_ushort(__float2half_ru(__fadd_ru(value, err)));
                    lowPlane[keyID] = static_cast<unsigned short>(low);
                    highPlane[keyID] = static_cast<unsigned short>(high);
                }
            }
        }
        __syncthreads();
    }
}

// Find a conservative cutoff from the lower bounds. Only keys whose upper
// bound reaches the cutoff can be in the original top-k, including ties.
extern "C" __global__ __launch_bounds__(256) void eos_index_bound_filter(
        float* __restrict__ scores,
        unsigned int* __restrict__ candidates, unsigned int* __restrict__ counts,
        int past, int seqOffset, int idxBlock, int topK, int stride, int capacity) {
    constexpr int Bits = 11, Bins = 1 << Bits, Shift = 16 - Bits;
    const int row = blockIdx.y, t = threadIdx.x;
    const int blocks = (past + seqOffset + row + 1) / idxBlock;
    if (blocks <= topK) return;
    const size_t off = (size_t)row * stride;
    unsigned short* const lows = reinterpret_cast<unsigned short*>(scores + off);
    unsigned short* const highs = lows + stride;
    __shared__ unsigned int hist[8192], warpSums[8], threshold;
    for (int i=t; i<Bins; i+=256) hist[i]=0;
    __syncthreads();
    unsigned int zero=0;
    for (int i=t*4; i<blocks; i+=1024) {
        const uint2 v = reinterpret_cast<const uint2*>(lows)[i/4];
        const unsigned int v2[] = {v.x, v.y};
        #pragma unroll
        for (int j=0; j<4; ++j) {
            const unsigned int bin = ((v2[j>>1] >> (16*(j&1))) & 65535u) >> Shift;
            if (i+j < blocks) {
                if (bin) atomicAdd(hist+bin,1u);
                else ++zero;
            }
        }
    }
    if (zero) atomicAdd(hist,zero);
    __syncthreads();

    // Find the least lower-bound bin that still includes topK keys.
    const int lane=t&31, warp=t>>5;
    constexpr int PerThread = Bins / 256;
    const int hi = Bins-1-t*PerThread;
    unsigned int subtotal = 0u;
    for (int i=0; i<PerThread; ++i) subtotal += hist[hi-i];
    const unsigned int inclusive = indexer_lane_prefix(subtotal,lane);
    if (lane==31) warpSums[warp]=inclusive;
    __syncthreads();
    unsigned int before = inclusive - subtotal;
    for (int i=0; i<warp; ++i) before += warpSums[i];
    if (before < topK && before+subtotal >= topK) {
        for (int i=0; i<PerThread; ++i) {
            const unsigned int n = hist[hi-i];
            if (before+n >= topK) {
                threshold = (hi-i) << Shift;
                break;
            }
            before += n;
        }
    }
    __syncthreads();
    const unsigned int cutoff = threshold;
    // Once the histogram is consumed, reuse it to record each warp's masks.
    // Warps own contiguous ranges, so the resulting list is in key order.
    const int wordsPerWarp = (blocks + 255) / 256;
    const int firstWord = warp * wordsPerWarp;
    unsigned int retained = 0;
    for (int word = firstWord; word < firstWord + wordsPerWarp; ++word) {
        const int id = word*32 + lane;
        const bool keep = id < blocks && static_cast<unsigned int>(__ldg(highs + id)) >= cutoff;
        const unsigned int mask = __ballot_sync(0xffffffffu, keep);
        if (lane == 0) hist[word] = mask;
        retained += __popc(mask);
    }
    if (lane == 0) warpSums[warp] = retained;
    __syncthreads();
    unsigned int total = 0, first = 0;
    for (int w = 0; w < 8; ++w) {
        total += warpSums[w];
        if (w < warp) first += warpSums[w];
    }
    if (t == 0) counts[row] = total;
    if (total > capacity || total < topK) return;
    unsigned int* list = candidates + (size_t)row * capacity;
    for (int word = firstWord; word < firstWord + wordsPerWarp; ++word) {
        const unsigned int mask = hist[word];
        if (mask & (1u << lane)) {
            list[first + __popc(mask & ((1u << lane) - 1u))] = word*32 + lane;
        }
        first += __popc(mask);
    }
}

// Warps advance through the retained keys. If compaction filled the bounded
// worklist, rescore every causal key in that row using the same FP32 routine.
extern "C" __global__ __launch_bounds__(256) void eos_index_bound_rescore(
        const float* __restrict__ idxQK, const __half* __restrict__ idxKeys,
        float* __restrict__ scores, const unsigned int* __restrict__ candidates,
        const unsigned int* __restrict__ counts,
        int past, int seqOffset, int idxBlock, int topK, int stride, int capacity) {
    const int row = blockIdx.y, t = threadIdx.x;
    const int seq=seqOffset+row;
    const int blocks = (past+seq+1)/idxBlock;
    if (blocks<=topK) return;
    const int count = __ldg(counts+row);
    const bool fallback = count > capacity || count < topK;
    const int n = fallback ? blocks : count;
    if (blockIdx.x*256 >= n) return;
    __shared__ float4 q[4][32];
    if (t<128) q[t/32][t%32] = __ldg(reinterpret_cast<const float4*>(idxQK)+(size_t)seq*160+t);
    __syncthreads();
    for (int i = blockIdx.x*256+t; i < n; i += gridDim.x*256) {
        const int id = fallback ? i : __ldg(candidates+(size_t)row*capacity+i);
        const auto* key = reinterpret_cast<const uint2*>(idxKeys)+(size_t)id*32;
        float d0=0.0f,d1=0.0f,d2=0.0f,d3=0.0f;
        #pragma unroll 4
        for (int j=0; j<32; ++j) {
            const uint2 raw=__ldg(key+j);
            const float2 lo=__half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 hi=__half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            d0=indexer_dot4(q[0][j],lo,hi,d0);
            d1=indexer_dot4(q[1][j],lo,hi,d1);
            d2=indexer_dot4(q[2][j],lo,hi,d2);
            d3=indexer_dot4(q[3][j],lo,hi,d3);
        }
        scores[(size_t)row*stride+i] =
            fmaxf(0.0f,d0)+fmaxf(0.0f,d1)+fmaxf(0.0f,d2)+fmaxf(0.0f,d3);
    }
}


extern "C" __global__ __launch_bounds__(256) void eos_index_bound_topk(
        const float* __restrict__ scores, const unsigned int* __restrict__ candidates,
        const unsigned int* __restrict__ counts, int past, int seqOffset,
        unsigned int* __restrict__ selBlocks, int idxBlock, int idxBudgetBlocks, int scoreStride, int capacity) {
    const int scoreRow = blockIdx.y;
    const int seq = seqOffset + scoreRow;
    const int available = (past + seq + 1) / idxBlock;
    if (idxBudgetBlocks <= 0 || available <= idxBudgetBlocks) return;
    const int count = __ldg(counts + scoreRow);
    const bool fallback = count > capacity || count < idxBudgetBlocks;
    const int blocks = fallback ? available : count;
    const unsigned int* list = candidates + (size_t)scoreRow * capacity;
    indexer_topk_prefill_rank(reinterpret_cast<const float4*>(scores + (size_t)scoreRow * scoreStride),
                             blocks, idxBudgetBlocks, selBlocks + (size_t)seq * idxBudgetBlocks,
                             fallback ? nullptr : list);
}
extern "C" __global__ __launch_bounds__(128) void eos_index_bound_histogram_split(
        const float* __restrict__ scores,
        unsigned int* __restrict__ candidates,
        int past, int seqOffset, int idxBlock, int topK, int stride, int capacity) {
    const int row = blockIdx.y, shard = blockIdx.x, t = threadIdx.x;
    const int blocks = (past + seqOffset + row + 1) / idxBlock;
    if (blocks <= topK) return;
    const int part = ((blocks + 31) / 32) * 4;
    const int start = shard * part;
    const int end = min(blocks, (shard + 1) * part);
    const size_t off = (size_t)row * stride;
    const unsigned short* const lows = reinterpret_cast<const unsigned short*>(scores + off);
    __shared__ unsigned int hist[1024];
    for (int i = t; i < 1024; i += 128) hist[i] = 0;
    __syncthreads();
    unsigned int zero = 0;
    for (int i = start + t * 4; i < end; i += 512) {
        const uint2 v = reinterpret_cast<const uint2*>(lows)[i / 4];
        const unsigned int v2[] = {v.x, v.y};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned int low = ((v2[j >> 1] >> (16 * (j & 1))) & 65535u) & 0x7fffu;
            const unsigned int bin = low >> 5;
            if (i + j < end) {
                if (bin) atomicAdd(hist + bin, 1u);
                else ++zero;
            }
        }
    }
    if (zero) atomicAdd(hist, zero);
    __syncthreads();
    unsigned short* const out = reinterpret_cast<unsigned short*>(candidates + (size_t)row * capacity) + shard * 1024;
    for (int i = t; i < 1024; i += 128) out[i] = static_cast<unsigned short>(hist[i]);
}

extern "C" __global__ __launch_bounds__(256) void eos_index_bound_filter_split_sharded(
        float* __restrict__ scores,
        unsigned int* __restrict__ candidates, unsigned int* __restrict__ counts,
        int past, int seqOffset, int idxBlock, int topK, int stride, int capacity) {
    constexpr int Bits = 10, Bins = 1 << Bits, Shift = 5;
    const int row = blockIdx.y, t = threadIdx.x;
    const int blocks = (past + seqOffset + row + 1) / idxBlock;
    if (blocks <= topK) return;
    const size_t off = (size_t)row * stride;
    unsigned short* const lows = reinterpret_cast<unsigned short*>(scores + off);
    unsigned short* const highs = lows + stride;
    (void)lows;
    const unsigned short* const histRow = reinterpret_cast<const unsigned short*>(candidates + (size_t)row * capacity);
    __shared__ unsigned int hist[8192], warpSums[8], threshold;
    for (int i = t; i < Bins; i += 256) {
        unsigned int sum = 0;
        #pragma unroll
        for (int shard = 0; shard < 8; ++shard) sum += histRow[shard * 1024 + i];
        hist[i] = sum;
    }
    __syncthreads();

    // Find the least lower-bound bin that still includes topK keys.
    const int lane = t & 31, warp = t >> 5;
    constexpr int PerThread = Bins / 256;
    const int hi = Bins - 1 - t * PerThread;
    unsigned int subtotal = 0u;
    for (int i = 0; i < PerThread; ++i) subtotal += hist[hi - i];
    const unsigned int inclusive = indexer_lane_prefix(subtotal, lane);
    if (lane == 31) warpSums[warp] = inclusive;
    __syncthreads();
    unsigned int before = inclusive - subtotal;
    for (int i = 0; i < warp; ++i) before += warpSums[i];
    if (before < topK && before + subtotal >= topK) {
        for (int i = 0; i < PerThread; ++i) {
            const unsigned int n = hist[hi - i];
            if (before + n >= topK) {
                threshold = (hi - i) << Shift;
                break;
            }
            before += n;
        }
    }
    __syncthreads();
    const unsigned int cutoff = threshold;
    // Once the histogram is consumed, reuse it to record each warp's masks.
    // Warps own contiguous ranges, so the resulting list is in key order.
    const int wordsPerWarp = (blocks + 255) / 256;
    const int firstWord = warp * wordsPerWarp;
    unsigned int retained = 0;
    for (int word = firstWord; word < firstWord + wordsPerWarp; ++word) {
        const int id = word * 32 + lane;
        const bool keep = id < blocks && static_cast<unsigned int>(__ldg(highs + id)) >= cutoff;
        const unsigned int mask = __ballot_sync(0xffffffffu, keep);
        if (lane == 0) hist[word] = mask;
        retained += __popc(mask);
    }
    if (lane == 0) warpSums[warp] = retained;
    __syncthreads();
    unsigned int total = 0, first = 0;
    for (int w = 0; w < 8; ++w) {
        total += warpSums[w];
        if (w < warp) first += warpSums[w];
    }
    if (t == 0) counts[row] = total;
    if (total > capacity || total < topK) return;
    unsigned int* list = candidates + (size_t)row * capacity;
    for (int word = firstWord; word < firstWord + wordsPerWarp; ++word) {
        const unsigned int mask = hist[word];
        if (mask & (1u << lane)) {
            list[first + __popc(mask & ((1u << lane) - 1u))] = word * 32 + lane;
        }
        first += __popc(mask);
    }
}
