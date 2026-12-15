#include <cuda_fp16.h>
#include <stdint.h>

// B=1 routed_q4 (tq3_row_dot2) contracts multiply-adds. This prefill
// module is built with --fmad=false. Explicit RN intrinsics reproduce the B=1
// rounding order here regardless of module flags, without changing long prefill.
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

// Fast multi-row-per-warp TQ3 matvec for short batches (decode/MTP verify: Routes <= 5).
// Shares input vector loads across RowsPerWarp rows (up to 4), preloads weight words before
// unpacking to maximize cold-HBM MLP (+16% on sm_120), preloads row norms once before the
// K-group loop, and preserves exact tq3_row_dot accumulation order.
template <int Routes, int RowsPerWarp = 2, bool RegisterPointers = false, bool Decode = true>
static __device__ __forceinline__ void tq3_short_matvec(
    const unsigned char* __restrict__ bank, const float* __restrict__ input, float* __restrict__ output,
    const int* __restrict__ groups, const int* __restrict__ tokens, const float* __restrict__ centroids,
    int rows, int cols, int stride, int compact_norms, const int* __restrict__ active_groups) {
    if (active_groups && blockIdx.y >= *active_groups) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (4 * RowsPerWarp) * blockIdx.x + warp * RowsPerWarp;

    const int* group = groups + 3 * blockIdx.y;
    const int first = group[1], count = group[2];

    const float4* input4 = reinterpret_cast<const float4*>(input);
    const int vecStride = cols >> 2;
    __shared__ int sOffsets[Routes];
    int rowOffsets[RegisterPointers ? Routes : 1];
    if constexpr (Routes >= 4) {
        if (count >= 4) {
            if constexpr (RegisterPointers) {
                #pragma unroll
                for (int i = 0; i < Routes; ++i) {
                    if (i < count) {
                        const int token = tokens ? tokens[first + i] : first + i;
                        rowOffsets[i] = token * vecStride;
                    }
                }
            } else {
                if (tid < Routes && tid < count) {
                    const int token = tokens ? tokens[first + tid] : first + tid;
                    sOffsets[tid] = token * vecStride;
                }
                __syncthreads();
            }
        }
    }
    if (row0 >= rows) return;

    const unsigned char* weight = bank + (size_t)group[0] * stride;
    const int rowBytes = cols * 3 / 8;
    const unsigned char* norms = weight + (size_t)rows * rowBytes;
    const int group_count = cols / 128;
    const float codebook = __ldg(centroids + (lane & 7));
    const int shift = (lane * 12) & 31, word = (lane * 12) >> 5;

    int rowIdx[RowsPerWarp];
    bool hasRow[RowsPerWarp];
    const unsigned char* packed[RowsPerWarp];
    float preloadedNorm[RowsPerWarp] = {};
    const bool preloadNorms = group_count <= 32;
    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        hasRow[r] = (row0 + r) < rows;
        rowIdx[r] = hasRow[r] ? (row0 + r) : row0;
        packed[r] = weight + (size_t)rowIdx[r] * rowBytes;
        if (preloadNorms && lane < group_count && hasRow[r]) {
            const int idx = rowIdx[r] * group_count + lane;
            preloadedNorm[r] = compact_norms ? __ldg(centroids + 8 + __ldg(norms + idx))
                : __ldg(reinterpret_cast<const float*>(norms) + idx);
        }
    }

    __shared__ __align__(16) uint4 sW[4][24];
    const bool useVec4 = ((group_count & 3) == 0) &&
                         ((((size_t)packed[0] | (size_t)(RowsPerWarp > 1 && hasRow[1] ? packed[1] : packed[0])) & 15u) == 0);

    if (count == 1) {
        const int off0 = (tokens ? tokens[first] : first) * vecStride + lane;
        float s0[RowsPerWarp] = {};
        if (useVec4 && RowsPerWarp <= 2) {
            unsigned int* sU = reinterpret_cast<unsigned int*>(&sW[warp][0]);
            const uint4* vecPtr = (lane < 12) ? (reinterpret_cast<const uint4*>(packed[0]) + lane)
                : ((RowsPerWarp > 1 && hasRow[1] && lane < 24) ? (reinterpret_cast<const uint4*>(packed[1]) + (lane - 12)) : nullptr);
            #pragma unroll 1
            for (int g4 = 0; g4 < group_count; g4 += 4) {
                if (vecPtr) sW[warp][lane] = __ldg(vecPtr + (g4 >> 2) * 12);
                __syncwarp();
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int g = g4 + k;
                    const float4 x = __ldg(input4 + off0 + 32 * g);
                    #pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        if (!hasRow[r]) continue;
                        const unsigned int* words = sU + r * 48 + k * 12;
                        const unsigned int w0 = words[word];
                        const unsigned int w1 = shift > 20 ? words[word + 1] : 0u;
                        const unsigned int codes = __funnelshift_r(w0, w1, shift);
                        const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                            : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + rowIdx[r] * group_count + g))
                                             : __ldg(reinterpret_cast<const float*>(norms) + rowIdx[r] * group_count + g));
                        const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                        const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                        const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                        const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                        s0[r] = tq3_accumulate4<Decode>(s0[r], x, c0, c1, c2, c3, norm);
                    }
                }
                if (g4 + 4 < group_count) __syncwarp();
            }
        } else {
            #pragma unroll 1
            for (int g = 0; g < group_count; ++g) {
                unsigned int w0[RowsPerWarp], w1[RowsPerWarp];
                #pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    const unsigned int* words = reinterpret_cast<const unsigned int*>(packed[r] + g * 48);
                    w0[r] = __ldg(words + word);
                    w1[r] = shift > 20 ? __ldg(words + word + 1) : 0u;
                }
                const float4 x = __ldg(input4 + off0 + 32 * g);
                #pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    if (!hasRow[r]) continue;
                    const unsigned int codes = __funnelshift_r(w0[r], w1[r], shift);
                    const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                        : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + rowIdx[r] * group_count + g))
                                         : __ldg(reinterpret_cast<const float*>(norms) + rowIdx[r] * group_count + g));
                    const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                    const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                    const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                    const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                    s0[r] = tq3_accumulate4<Decode>(s0[r], x, c0, c1, c2, c3, norm);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            if (!hasRow[r]) continue;
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                s0[r] += __shfl_xor_sync(0xffffffffu, s0[r], offset);
            }
            if (lane == 0) output[(size_t)first * rows + row0 + r] = s0[r];
        }
        return;
    }
    if (Routes >= 2 && count == 2) {
        const int off0 = (tokens ? tokens[first] : first) * vecStride + lane;
        const int off1 = (tokens ? tokens[first + 1] : first + 1) * vecStride + lane;
        float s0[RowsPerWarp] = {}, s1[RowsPerWarp] = {};
        if (useVec4 && RowsPerWarp <= 2) {
            unsigned int* sU = reinterpret_cast<unsigned int*>(&sW[warp][0]);
            const uint4* vecPtr = (lane < 12) ? (reinterpret_cast<const uint4*>(packed[0]) + lane)
                : ((RowsPerWarp > 1 && hasRow[1] && lane < 24) ? (reinterpret_cast<const uint4*>(packed[1]) + (lane - 12)) : nullptr);
            #pragma unroll 1
            for (int g4 = 0; g4 < group_count; g4 += 4) {
                if (vecPtr) sW[warp][lane] = __ldg(vecPtr + (g4 >> 2) * 12);
                __syncwarp();
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int g = g4 + k;
                    const int gOff = 32 * g;
                    const float4 x0 = __ldg(input4 + off0 + gOff);
                    const float4 x1 = __ldg(input4 + off1 + gOff);
                    #pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        if (!hasRow[r]) continue;
                        const unsigned int* words = sU + r * 48 + k * 12;
                        const unsigned int w0 = words[word];
                        const unsigned int w1 = shift > 20 ? words[word + 1] : 0u;
                        const unsigned int codes = __funnelshift_r(w0, w1, shift);
                        const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                            : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + rowIdx[r] * group_count + g))
                                             : __ldg(reinterpret_cast<const float*>(norms) + rowIdx[r] * group_count + g));
                        const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                        const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                        const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                        const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                        s0[r] = tq3_accumulate4<Decode>(s0[r], x0, c0, c1, c2, c3, norm);
                        s1[r] = tq3_accumulate4<Decode>(s1[r], x1, c0, c1, c2, c3, norm);
                    }
                }
                if (g4 + 4 < group_count) __syncwarp();
            }
        } else {
            #pragma unroll 1
            for (int g = 0; g < group_count; ++g) {
                unsigned int w0[RowsPerWarp], w1[RowsPerWarp];
                #pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    const unsigned int* words = reinterpret_cast<const unsigned int*>(packed[r] + g * 48);
                    w0[r] = __ldg(words + word);
                    w1[r] = shift > 20 ? __ldg(words + word + 1) : 0u;
                }
                const int gOff = 32 * g;
                const float4 x0 = __ldg(input4 + off0 + gOff);
                const float4 x1 = __ldg(input4 + off1 + gOff);
                #pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    if (!hasRow[r]) continue;
                    const unsigned int codes = __funnelshift_r(w0[r], w1[r], shift);
                    const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                        : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + rowIdx[r] * group_count + g))
                                         : __ldg(reinterpret_cast<const float*>(norms) + rowIdx[r] * group_count + g));
                    const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                    const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                    const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                    const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                    s0[r] = tq3_accumulate4<Decode>(s0[r], x0, c0, c1, c2, c3, norm);
                    s1[r] = tq3_accumulate4<Decode>(s1[r], x1, c0, c1, c2, c3, norm);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            if (!hasRow[r]) continue;
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                s0[r] += __shfl_xor_sync(0xffffffffu, s0[r], offset);
                s1[r] += __shfl_xor_sync(0xffffffffu, s1[r], offset);
            }
            if (lane == 0) {
                output[(size_t)first * rows + row0 + r] = s0[r];
                output[(size_t)(first + 1) * rows + row0 + r] = s1[r];
            }
        }
        return;
    }
    if constexpr (Routes >= 3) {
    if (count == 3) {
        const int off0 = (tokens ? tokens[first] : first) * vecStride + lane;
        const int off1 = (tokens ? tokens[first + 1] : first + 1) * vecStride + lane;
        const int off2 = (tokens ? tokens[first + 2] : first + 2) * vecStride + lane;
        float s0[RowsPerWarp] = {}, s1[RowsPerWarp] = {}, s2[RowsPerWarp] = {};
        if (useVec4 && RowsPerWarp <= 2) {
            unsigned int* sU = reinterpret_cast<unsigned int*>(&sW[warp][0]);
            const uint4* vecPtr = (lane < 12) ? (reinterpret_cast<const uint4*>(packed[0]) + lane)
                : ((RowsPerWarp > 1 && hasRow[1] && lane < 24) ? (reinterpret_cast<const uint4*>(packed[1]) + (lane - 12)) : nullptr);
            #pragma unroll 1
            for (int g4 = 0; g4 < group_count; g4 += 4) {
                if (vecPtr) sW[warp][lane] = __ldg(vecPtr + (g4 >> 2) * 12);
                __syncwarp();
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int g = g4 + k;
                    const int gOff = 32 * g;
                    const float4 x0 = __ldg(input4 + off0 + gOff);
                    const float4 x1 = __ldg(input4 + off1 + gOff);
                    const float4 x2 = __ldg(input4 + off2 + gOff);
                    #pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        if (!hasRow[r]) continue;
                        const unsigned int* words = sU + r * 48 + k * 12;
                        const unsigned int w0 = words[word];
                        const unsigned int w1 = shift > 20 ? words[word + 1] : 0u;
                        const unsigned int codes = __funnelshift_r(w0, w1, shift);
                        const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                            : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + rowIdx[r] * group_count + g))
                                             : __ldg(reinterpret_cast<const float*>(norms) + rowIdx[r] * group_count + g));
                        const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                        const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                        const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                        const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                        s0[r] = tq3_accumulate4<Decode>(s0[r], x0, c0, c1, c2, c3, norm);
                        s1[r] = tq3_accumulate4<Decode>(s1[r], x1, c0, c1, c2, c3, norm);
                        s2[r] = tq3_accumulate4<Decode>(s2[r], x2, c0, c1, c2, c3, norm);
                    }
                }
                if (g4 + 4 < group_count) __syncwarp();
            }
        } else {
            #pragma unroll 1
            for (int g = 0; g < group_count; ++g) {
                unsigned int w0[RowsPerWarp], w1[RowsPerWarp];
                #pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    const unsigned int* words = reinterpret_cast<const unsigned int*>(packed[r] + g * 48);
                    w0[r] = __ldg(words + word);
                    w1[r] = shift > 20 ? __ldg(words + word + 1) : 0u;
                }
                const int gOff = 32 * g;
                const float4 x0 = __ldg(input4 + off0 + gOff);
                const float4 x1 = __ldg(input4 + off1 + gOff);
                const float4 x2 = __ldg(input4 + off2 + gOff);
                #pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    if (!hasRow[r]) continue;
                    const unsigned int codes = __funnelshift_r(w0[r], w1[r], shift);
                    const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                        : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + rowIdx[r] * group_count + g))
                                         : __ldg(reinterpret_cast<const float*>(norms) + rowIdx[r] * group_count + g));
                    const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                    const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                    const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                    const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                    s0[r] = tq3_accumulate4<Decode>(s0[r], x0, c0, c1, c2, c3, norm);
                    s1[r] = tq3_accumulate4<Decode>(s1[r], x1, c0, c1, c2, c3, norm);
                    s2[r] = tq3_accumulate4<Decode>(s2[r], x2, c0, c1, c2, c3, norm);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            if (!hasRow[r]) continue;
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                s0[r] += __shfl_xor_sync(0xffffffffu, s0[r], offset);
                s1[r] += __shfl_xor_sync(0xffffffffu, s1[r], offset);
                s2[r] += __shfl_xor_sync(0xffffffffu, s2[r], offset);
            }
            if (lane == 0) {
                output[(size_t)first * rows + row0 + r] = s0[r];
                output[(size_t)(first + 1) * rows + row0 + r] = s1[r];
                output[(size_t)(first + 2) * rows + row0 + r] = s2[r];
            }
        }
        return;
    }
    }

    // Single-pass count >= 4 path: reads weights ONCE per row, unpacks codebook ONCE,
    // and accumulates all active routes in registers (zero weight re-reads!).
    if constexpr (Routes >= 4) {
    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        if (!hasRow[r]) continue;
        float sum[Routes] = {};
        #pragma unroll 1
        for (int g = 0; g < group_count; ++g) {
            const unsigned int* words = reinterpret_cast<const unsigned int*>(packed[r] + g * 48);
            const unsigned int w0 = __ldg(words + word);
            const unsigned int w1 = shift > 20 ? __ldg(words + word + 1) : 0u;
            const unsigned int codes = __funnelshift_r(w0, w1, shift);
            const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + rowIdx[r] * group_count + g))
                                 : __ldg(reinterpret_cast<const float*>(norms) + rowIdx[r] * group_count + g));
            const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
            const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
            const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
            const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
            const int vecOff = 32 * g + lane;
            #pragma unroll
            for (int i = 0; i < Routes; ++i) {
                if (i < count) {
                    const int off = RegisterPointers ? rowOffsets[i] : sOffsets[i];
                    const float4 x = __ldg(input4 + off + vecOff);
                    sum[i] = tq3_accumulate4<Decode>(sum[i], x, c0, c1, c2, c3, norm);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < Routes; ++i) {
            if (i < count) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset /= 2) {
                    sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], offset);
                }
                if (lane == 0) output[(size_t)(first + i) * rows + row0 + r] = sum[i];
            }
        }
    }
    }
}

// Unpack 2 TQ3 codes (6 bits) into Ozaki 2-slice FP16 half2 words using packed codebook register.
static __device__ __forceinline__ void tq3_codes_to_ozaki(
    unsigned int codes, unsigned int cPairBits, unsigned int& outHi, unsigned int& outLo) {
    const unsigned int p0 = __shfl_sync(0xffffffffu, cPairBits, codes & 7u);
    const unsigned int p1 = __shfl_sync(0xffffffffu, cPairBits, (codes >> 3) & 7u);
    outHi = __byte_perm(p0, p1, 0x5410u);
    outLo = __byte_perm(p0, p1, 0x7632u);
}

// Ozaki 2-slice FP16 Tensor Core TQ3 prefill GEMM:
// - 256 threads (8 warps x 16 rows = 128 rows/CTA), up to 32 routes in 8-route N-tiles.
// - Uses native mma.sync.aligned.m16n8k16 on sm_80+ (2x Tensor Core throughput) and m16n8k8 on sm_75.
// - Halves activation loads and FP32-to-Ozaki conversions compared with 64 rows/CTA.
template <int Routes, bool PreloadUVA = false, int RowsPerCTA = 128, bool ReuseUVA = false, int UVACols = 512, bool PackedB = false, bool FixedPackedTiles = false, bool VectorWeights = false>
static __device__ __forceinline__ void tq3_tensor_gemm(
    const unsigned char* __restrict__ bank, const float* __restrict__ input, float* __restrict__ output,
    const int* __restrict__ groups, const int* __restrict__ tokens, const float* __restrict__ centroids,
    int rows, int cols, int stride, int compact_norms, const int* __restrict__ active_groups,
    const int* __restrict__ expert_offsets = nullptr, const int* __restrict__ expert_counts = nullptr,
    uint4 (*sharedPacked)[36] = nullptr, const float4** sharedVectors = nullptr,
    uint4* sharedNormRows = nullptr, float* sharedNormLUT = nullptr) {
    if constexpr (!ReuseUVA) {
        if (active_groups && blockIdx.y >= *active_groups) return;
    }
    constexpr int Threads = 2 * RowsPerCTA;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2; // 0..7
    const int laneInGrp = lane & 3; // 0..3
    const int firstRow = blockIdx.x * RowsPerCTA;
    if (firstRow >= rows) return;

    int expert, expertFirst, expertRoutes;
    if constexpr (ReuseUVA) {
        expert = blockIdx.y;
        expertRoutes = expert_counts[expert];
        if (expertRoutes == 0) return;
        expertFirst = expert_offsets[expert];
    } else {
        const int* group = groups + 3 * blockIdx.y;
        expert = group[0];
        expertFirst = group[1];
        expertRoutes = group[2];
    }
    const unsigned char* weight = bank + (size_t)expert * stride;
    const int rowPackedBytes = cols * 3 / 8;
    const unsigned char* norms = weight + (size_t)rows * rowPackedBytes;
    const int group_count = cols / 128;
    const bool stagedNormGuard = cols == 2048 && rows == 1024 && compact_norms &&
        firstRow + RowsPerCTA <= rows &&
        (reinterpret_cast<uintptr_t>(norms + (size_t)firstRow * 16) & 15u) == 0;
    bool useStagedNorms = false;
    if constexpr (FixedPackedTiles) {
        if (stagedNormGuard && sharedNormRows != nullptr && sharedNormLUT != nullptr) {
            useStagedNorms = true;
            if (tid < 128) {
                sharedNormRows[tid] = __ldg(reinterpret_cast<const uint4*>(norms) + firstRow + tid);
            }
            if (tid < 256) {
                sharedNormLUT[tid] = __ldg(centroids + 8 + tid);
            }
        }
    }

    // Fetch one compact Q3 row tile with contiguous UVA loads.
    constexpr int PackedRowBytes = UVACols * 3 / 8;
    constexpr int NormBytesPerRow = UVACols / 128;
    constexpr int PackedVectors = RowsPerCTA * PackedRowBytes / sizeof(uint4);
    constexpr int NormVectors = RowsPerCTA * NormBytesPerRow / sizeof(uint4);
    __shared__ uint4 localPacked[PreloadUVA ? PackedVectors : 1];
    __shared__ uint4 localNorms[PreloadUVA ? NormVectors : 1];
    if constexpr (PreloadUVA) {
        const uint4* source = reinterpret_cast<const uint4*>(weight + (size_t)firstRow * PackedRowBytes);
        for (int i = tid; i < PackedVectors; i += Threads) {
            localPacked[i] = __ldg(source + i);
        }
        if (tid < NormVectors) {
            const uint4* sourceNorms = reinterpret_cast<const uint4*>(norms + (size_t)firstRow * NormBytesPerRow);
            localNorms[tid] = __ldg(sourceNorms + tid);
        }
    }

    // Pack Ozaki 2-slice FP16 codebook into one 32-bit register (halves codebook shuffles!).
    const float cVal = __ldg(centroids + (lane & 7));
    const half cHiH = __float2half(cVal);
    const half cLoH = __float2half(cVal - __half2float(cHiH));
    const unsigned int cPairBits = (unsigned int)__half_as_ushort(cHiH) | ((unsigned int)__half_as_ushort(cLoH) << 16);

    // Precompute per-lane bit shifts for the 4 sub-steps inside each 96-bit (32-element) chunk.
    const unsigned int shift0 = (unsigned int)(laneInGrp * 6);
    const unsigned int shift1 = (shift0 + 24u) & 31u;
    const unsigned int shift2 = (shift0 + 16u) & 31u;
    const unsigned int shift3 = shift0 + 8u;
    const bool s1First = laneInGrp < 2;
    const bool s2First = laneInGrp < 3;

    // Stage 128-element group of X in shared memory as 2-slice FP16 (padded stride 136 = 68 banks = 4 mod 32 -> 0 bank conflicts!).
    __shared__ __align__(16) unsigned short xHi[Routes][PackedB ? 1 : 136];
    __shared__ __align__(16) unsigned short xLo[Routes][PackedB ? 1 : 136];
    __shared__ __align__(16) uint4 localXPacked[Routes][(PackedB && !FixedPackedTiles) ? 36 : 1];
    uint4 (*xPacked)[36];
    if constexpr (FixedPackedTiles) {
        xPacked = sharedPacked;
    } else {
        xPacked = reinterpret_cast<uint4 (*)[36]>(localXPacked);
    }

    const int r0 = firstRow + warp * 16 + groupID;
    const int r1 = r0 + 8;
    const int safeR0 = min(r0, rows - 1);
    const int safeR1 = min(r1, rows - 1);
    const unsigned char* packed0 = PreloadUVA
        ? reinterpret_cast<const unsigned char*>(localPacked) + (size_t)(safeR0 - firstRow) * PackedRowBytes
        : weight + (size_t)safeR0 * rowPackedBytes;
    const unsigned char* packed1 = PreloadUVA
        ? reinterpret_cast<const unsigned char*>(localPacked) + (size_t)(safeR1 - firstRow) * PackedRowBytes
        : weight + (size_t)safeR1 * rowPackedBytes;

    __shared__ const float4* localSVectors[FixedPackedTiles ? 1 : Routes];
    const float4** sVectors;
    if constexpr (FixedPackedTiles) {
        sVectors = sharedVectors;
    } else {
        sVectors = localSVectors;
    }
    // Keep compact weights staged across route tiles for the same expert.
    for (int offset = 0; offset < expertRoutes; offset += Routes) {
        const int first = expertFirst + offset;
        const int count = min(Routes, expertRoutes - offset);
        if (tid < Routes) {
            if (tid < count) {
                const int index = tokens ? tokens[first + tid] : first + tid;
                sVectors[tid] = reinterpret_cast<const float4*>(input + (size_t)index * cols);
            } else {
                sVectors[tid] = nullptr;
            }
        }
        unsigned int r0w0 = 0u, r0w1 = 0u, r0w2 = 0u;
        unsigned int r1w0 = 0u, r1w1 = 0u, r1w2 = 0u;
        // Four lanes cover one row. The fourth lane duplicates the last
        // vector so that all loads stay within the 48-byte group.
        uint4 row0, row1;
        const int vectorLane = min(laneInGrp, 2);
        if constexpr (VectorWeights) {
            row0 = __ldg(reinterpret_cast<const uint4*>(packed0) + vectorLane);
            row1 = __ldg(reinterpret_cast<const uint4*>(packed1) + vectorLane);
        } else if constexpr (FixedPackedTiles) {
            if (group_count > 0) {
                const unsigned int* seedWords0 =
                    reinterpret_cast<const unsigned int*>(packed0);
                const unsigned int* seedWords1 =
                    reinterpret_cast<const unsigned int*>(packed1);
                r0w0 = __ldg(seedWords0 + laneInGrp * 3 + 0);
                r0w1 = __ldg(seedWords0 + laneInGrp * 3 + 1);
                r0w2 = __ldg(seedWords0 + laneInGrp * 3 + 2);
                r1w0 = __ldg(seedWords1 + laneInGrp * 3 + 0);
                r1w1 = __ldg(seedWords1 + laneInGrp * 3 + 1);
                r1w2 = __ldg(seedWords1 + laneInGrp * 3 + 2);
            }
        }
        __syncthreads();

        constexpr int NTiles = Routes / 8;
        int liveTiles = NTiles;
        if constexpr (!FixedPackedTiles) {
            if constexpr (Routes > 16) {
                liveTiles = min(NTiles, (count + 7) / 8);
            } else if constexpr (PreloadUVA && NTiles == 2) {
                liveTiles = count <= 8 ? 1 : NTiles;
            }
        }
        float acc[NTiles][4] = {};

        for (int g = 0; g < group_count; ++g) {
            // Cooperatively load Routes x 128 floats into xHi/xLo using vectorized half2 STS.64.
            if constexpr (FixedPackedTiles) {
                uint4 tile[NTiles];
                #pragma unroll
                for (int nt = 0; nt < NTiles; ++nt) {
                    const int rIdx = warp + nt * 8;
                    const int vecIdx = lane;
                    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                    if (nt != NTiles - 1 || rIdx < count) {
                        xv = __ldg(reinterpret_cast<const uint4*>(sVectors[rIdx]) + g * 32 + vecIdx);
                    }
                    tile[nt] = xv;
                }
                #pragma unroll
                for (int nt = 0; nt < NTiles; ++nt) {
                    const int rIdx = warp + nt * 8;
                    const int vecIdx = lane;
                    xPacked[rIdx][vecIdx] = tile[nt];
                }
            } else {
                for (int idx = tid; idx < liveTiles * 8 * 32; idx += Threads) {
                    const int rIdx = idx >> 5;
                    const int vecIdx = idx & 31;
                    if constexpr (PackedB) {
                        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                        if (rIdx < count) {
                            xv = *(reinterpret_cast<const uint4*>(sVectors[rIdx]) + g * 32 + vecIdx);
                        }
                        xPacked[rIdx][vecIdx] = xv;
                    } else {
                        const int kOff = vecIdx * 4;
                        float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (rIdx < count) {
                            xv = __ldg(sVectors[rIdx] + g * 32 + vecIdx);
                        }
                        const half2 h01 = __float22half2_rn(make_float2(xv.x, xv.y));
                        const half2 h23 = __float22half2_rn(make_float2(xv.z, xv.w));
                        const float2 f01 = __half22float2(h01);
                        const float2 f23 = __half22float2(h23);
                        const half2 l01 = __float22half2_rn(make_float2(xv.x - f01.x, xv.y - f01.y));
                        const half2 l23 = __float22half2_rn(make_float2(xv.z - f23.x, xv.w - f23.y));
                        *reinterpret_cast<uint2*>(&xHi[rIdx][kOff]) = make_uint2(
                            *reinterpret_cast<const unsigned int*>(&h01), *reinterpret_cast<const unsigned int*>(&h23));
                        *reinterpret_cast<uint2*>(&xLo[rIdx][kOff]) = make_uint2(
                            *reinterpret_cast<const unsigned int*>(&l01), *reinterpret_cast<const unsigned int*>(&l23));
                    }
                }
            }
            __syncthreads();

            if constexpr (!FixedPackedTiles) {
                const unsigned int* words0 = reinterpret_cast<const unsigned int*>(packed0 + g * 48);
                const unsigned int* words1 = reinterpret_cast<const unsigned int*>(packed1 + g * 48);
                r0w0 = PreloadUVA ? *(words0 + laneInGrp * 3 + 0) : __ldg(words0 + laneInGrp * 3 + 0);
                r0w1 = PreloadUVA ? *(words0 + laneInGrp * 3 + 1) : __ldg(words0 + laneInGrp * 3 + 1);
                r0w2 = PreloadUVA ? *(words0 + laneInGrp * 3 + 2) : __ldg(words0 + laneInGrp * 3 + 2);
                r1w0 = PreloadUVA ? *(words1 + laneInGrp * 3 + 0) : __ldg(words1 + laneInGrp * 3 + 0);
                r1w1 = PreloadUVA ? *(words1 + laneInGrp * 3 + 1) : __ldg(words1 + laneInGrp * 3 + 1);
                r1w2 = PreloadUVA ? *(words1 + laneInGrp * 3 + 2) : __ldg(words1 + laneInGrp * 3 + 2);
            }
            const int groupBase = groupID * 4;

            float gd[NTiles][4] = {};
            #pragma unroll (VectorWeights ? 4 : 1)
            for (int chunk = 0; chunk < 4; ++chunk) {
                unsigned a0w0, a0w1, a0w2, a1w0, a1w1, a1w2;
                if constexpr (VectorWeights) {
                    // Recover each 96-bit chunk from three aligned uint4s.
                    auto word = [](uint4 v, int index) {
                        const int field = index & 3;
                        const unsigned bits = field == 0 ? v.x : field == 1 ? v.y : field == 2 ? v.z : v.w;
                        return __shfl_sync(0xffffffffu, bits, index >> 2, 4);
                    };
                    a0w0 = word(row0, 3 * chunk);
                    a0w1 = word(row0, 3 * chunk + 1);
                    a0w2 = word(row0, 3 * chunk + 2);
                    a1w0 = word(row1, 3 * chunk);
                    a1w1 = word(row1, 3 * chunk + 1);
                    a1w2 = word(row1, 3 * chunk + 2);
                } else {
                    const int srcLane = groupBase + chunk;
                    a0w0 = __shfl_sync(0xffffffffu, r0w0, srcLane);
                    a0w1 = __shfl_sync(0xffffffffu, r0w1, srcLane);
                    a0w2 = __shfl_sync(0xffffffffu, r0w2, srcLane);
                    a1w0 = __shfl_sync(0xffffffffu, r1w0, srcLane);
                    a1w1 = __shfl_sync(0xffffffffu, r1w1, srcLane);
                    a1w2 = __shfl_sync(0xffffffffu, r1w2, srcLane);
                }
                const int chunkK = chunk * 32;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                // Two m16n8k16 steps per 32-element chunk (2x Tensor Core throughput on Ampere/Ada/Blackwell).
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    unsigned int c0a, c1a, c0b, c1b;
                    if (pair == 0) {
                        c0a = a0w0 >> shift0;
                        c1a = a1w0 >> shift0;
                        c0b = __funnelshift_r(s1First ? a0w0 : a0w1, s1First ? a0w1 : 0u, shift1);
                        c1b = __funnelshift_r(s1First ? a1w0 : a1w1, s1First ? a1w1 : 0u, shift1);
                    } else {
                        c0a = __funnelshift_r(s2First ? a0w1 : a0w2, s2First ? a0w2 : 0u, shift2);
                        c1a = __funnelshift_r(s2First ? a1w1 : a1w2, s2First ? a1w2 : 0u, shift2);
                        c0b = a0w2 >> shift3;
                        c1b = a1w2 >> shift3;
                    }
                    unsigned int a0Hi, a0Lo, a1Hi, a1Lo, a2Hi, a2Lo, a3Hi, a3Lo;
                    tq3_codes_to_ozaki(c0a, cPairBits, a0Hi, a0Lo);
                    tq3_codes_to_ozaki(c1a, cPairBits, a1Hi, a1Lo);
                    tq3_codes_to_ozaki(c0b, cPairBits, a2Hi, a2Lo);
                    tq3_codes_to_ozaki(c1b, cPairBits, a3Hi, a3Lo);
                    const int kOff0 = chunkK + pair * 16 + laneInGrp * 2;
                    const int kOff1 = kOff0 + 8;
                    #pragma unroll
                    for (int nt = 0; nt < NTiles; ++nt) {
                        if (nt >= liveTiles) break;
                        const int bRoute = nt * 8 + groupID;
                        unsigned int b0Hi, b1Hi, b0Lo, b1Lo;
                        if constexpr (PackedB) {
                            const uint4 v = xPacked[bRoute][4 * (chunk * 2 + pair) + laneInGrp];
                            b0Hi = v.x;
                            b1Hi = v.y;
                            b0Lo = v.z;
                            b1Lo = v.w;
                        } else {
                            b0Hi = *reinterpret_cast<const unsigned int*>(&xHi[bRoute][kOff0]);
                            b1Hi = *reinterpret_cast<const unsigned int*>(&xHi[bRoute][kOff1]);
                            b0Lo = *reinterpret_cast<const unsigned int*>(&xLo[bRoute][kOff0]);
                            b1Lo = *reinterpret_cast<const unsigned int*>(&xLo[bRoute][kOff1]);
                        }
                        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(gd[nt][0]), "+f"(gd[nt][1]), "+f"(gd[nt][2]), "+f"(gd[nt][3])
                            : "r"(a0Hi), "r"(a1Hi), "r"(a2Hi), "r"(a3Hi), "r"(b0Hi), "r"(b1Hi));
                        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(gd[nt][0]), "+f"(gd[nt][1]), "+f"(gd[nt][2]), "+f"(gd[nt][3])
                            : "r"(a0Hi), "r"(a1Hi), "r"(a2Hi), "r"(a3Hi), "r"(b0Lo), "r"(b1Lo));
                        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(gd[nt][0]), "+f"(gd[nt][1]), "+f"(gd[nt][2]), "+f"(gd[nt][3])
                            : "r"(a0Lo), "r"(a1Lo), "r"(a2Lo), "r"(a3Lo), "r"(b0Hi), "r"(b1Hi));
                    }
                }
#else
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    unsigned int c0, c1;
                    if (sub == 0) {
                        c0 = a0w0 >> shift0;
                        c1 = a1w0 >> shift0;
                    } else if (sub == 1) {
                        c0 = __funnelshift_r(s1First ? a0w0 : a0w1, s1First ? a0w1 : 0u, shift1);
                        c1 = __funnelshift_r(s1First ? a1w0 : a1w1, s1First ? a1w1 : 0u, shift1);
                    } else if (sub == 2) {
                        c0 = __funnelshift_r(s2First ? a0w1 : a0w2, s2First ? a0w2 : 0u, shift2);
                        c1 = __funnelshift_r(s2First ? a1w1 : a1w2, s2First ? a1w2 : 0u, shift2);
                    } else {
                        c0 = a0w2 >> shift3;
                        c1 = a1w2 >> shift3;
                    }
                    unsigned int a0Hi, a0Lo, a1Hi, a1Lo;
                    tq3_codes_to_ozaki(c0, cPairBits, a0Hi, a0Lo);
                    tq3_codes_to_ozaki(c1, cPairBits, a1Hi, a1Lo);
                    const int kOff = chunkK + sub * 8 + laneInGrp * 2;
                    #pragma unroll
                    for (int nt = 0; nt < NTiles; ++nt) {
                        if (nt >= liveTiles) break;
                        const int bRoute = nt * 8 + groupID;
                        unsigned int bHi, bLo;
                        if constexpr (PackedB) {
                            const uint4 v = xPacked[bRoute][4 * (chunk * 2 + sub / 2) + laneInGrp];
                            bHi = (sub & 1) ? v.y : v.x;
                            bLo = (sub & 1) ? v.w : v.z;
                        } else {
                            bHi = *reinterpret_cast<const unsigned int*>(&xHi[bRoute][kOff]);
                            bLo = *reinterpret_cast<const unsigned int*>(&xLo[bRoute][kOff]);
                        }
                        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                            : "+f"(gd[nt][0]), "+f"(gd[nt][1]), "+f"(gd[nt][2]), "+f"(gd[nt][3])
                            : "r"(a0Hi), "r"(a1Hi), "r"(bHi));
                        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                            : "+f"(gd[nt][0]), "+f"(gd[nt][1]), "+f"(gd[nt][2]), "+f"(gd[nt][3])
                            : "r"(a0Hi), "r"(a1Hi), "r"(bLo));
                        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                            : "+f"(gd[nt][0]), "+f"(gd[nt][1]), "+f"(gd[nt][2]), "+f"(gd[nt][3])
                            : "r"(a0Lo), "r"(a1Lo), "r"(bHi));
                    }
                }
#endif
            }

            if constexpr (VectorWeights) {
                if (g + 1 < group_count) {
                    const int vec = (g + 1) * 3 + vectorLane;
                    row0 = __ldg(reinterpret_cast<const uint4*>(packed0) + vec);
                    row1 = __ldg(reinterpret_cast<const uint4*>(packed1) + vec);
                }
            } else if constexpr (FixedPackedTiles) {
                if (g + 1 < group_count) {
                    const unsigned int* nextWords0 =
                        reinterpret_cast<const unsigned int*>(packed0 + (g + 1) * 48);
                    const unsigned int* nextWords1 =
                        reinterpret_cast<const unsigned int*>(packed1 + (g + 1) * 48);
                    r0w0 = __ldg(nextWords0 + laneInGrp * 3 + 0);
                    r0w1 = __ldg(nextWords0 + laneInGrp * 3 + 1);
                    r0w2 = __ldg(nextWords0 + laneInGrp * 3 + 2);
                    r1w0 = __ldg(nextWords1 + laneInGrp * 3 + 0);
                    r1w1 = __ldg(nextWords1 + laneInGrp * 3 + 1);
                    r1w2 = __ldg(nextWords1 + laneInGrp * 3 + 2);
                }
            }
            const int nIdx0 = safeR0 * group_count + g;
            const int nIdx1 = safeR1 * group_count + g;
            const float norm0 = useStagedNorms
                ? sharedNormLUT[reinterpret_cast<const unsigned char*>(sharedNormRows)[(safeR0 - firstRow) * 16 + g]]
                : PreloadUVA
                ? __ldg(centroids + 8 + reinterpret_cast<const unsigned char*>(localNorms)[(safeR0 - firstRow) * NormBytesPerRow + g])
                : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + nIdx0))
                                 : __ldg(reinterpret_cast<const float*>(norms) + nIdx0));
            const float norm1 = useStagedNorms
                ? sharedNormLUT[reinterpret_cast<const unsigned char*>(sharedNormRows)[(safeR1 - firstRow) * 16 + g]]
                : PreloadUVA
                ? __ldg(centroids + 8 + reinterpret_cast<const unsigned char*>(localNorms)[(safeR1 - firstRow) * NormBytesPerRow + g])
                : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + nIdx1))
                                 : __ldg(reinterpret_cast<const float*>(norms) + nIdx1));
            #pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                if (nt >= liveTiles) break;
                acc[nt][0] = __fmaf_rn(gd[nt][0], norm0, acc[nt][0]);
                acc[nt][1] = __fmaf_rn(gd[nt][1], norm0, acc[nt][1]);
                acc[nt][2] = __fmaf_rn(gd[nt][2], norm1, acc[nt][2]);
                acc[nt][3] = __fmaf_rn(gd[nt][3], norm1, acc[nt][3]);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            if (nt >= liveTiles) break;
            const int c0 = nt * 8 + laneInGrp * 2;
            const int c1 = c0 + 1;
            if (r0 < rows) {
                if (c0 < count) output[(size_t)(first + c0) * rows + r0] = acc[nt][0];
                if (c1 < count) output[(size_t)(first + c1) * rows + r0] = acc[nt][1];
            }
            if (r1 < rows) {
                if (c0 < count) output[(size_t)(first + c0) * rows + r1] = acc[nt][2];
                if (c1 < count) output[(size_t)(first + c1) * rows + r1] = acc[nt][3];
            }
        }
        if constexpr (!ReuseUVA) break;
    }
}

extern "C" __global__ void eos_tq3_prefill_matvec(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    // The generic prefill fallback keeps separate multiply and add rounding.
    tq3_short_matvec<4, 1, false, false>(bank, input, output, groups, tokens, centroids,
                           rows, cols, stride, compact_norms, active_groups);
}

extern "C" __global__ void eos_tq3_prefill_matvec8(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_tensor_gemm<8>(bank, input, output, groups, tokens, centroids,
                       rows, cols, stride, compact_norms, active_groups);
}

extern "C" __global__ __launch_bounds__(256, 4) void eos_tq3_prefill_matvec16(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_tensor_gemm<16>(bank, input, output, groups, tokens, centroids,
                        rows, cols, stride, compact_norms, active_groups);
}

// The launcher checks the compact, aligned 512-wide down-bank layout.
extern "C" __global__ __launch_bounds__(256, 4) void eos_tq3_prefill_matvec16_uva_down(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_tensor_gemm<16, true>(bank, input, output, groups, tokens, centroids,
                              rows, cols, stride, compact_norms, active_groups);
}

extern "C" __global__ __launch_bounds__(256, 3) void eos_tq3_prefill_matvec32(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_tensor_gemm<32>(bank, input, output, groups, tokens, centroids,
                        rows, cols, stride, compact_norms, active_groups);
}

template <bool VectorWeights>
static __device__ __forceinline__ void tq3_prefill_packed_b32(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
#if __CUDA_ARCH__ >= 800
    if (active_groups && blockIdx.y >= *active_groups) return;
    __shared__ __align__(16) uint4 packed[32][36];
    __shared__ const float4* vectors[32];
    __shared__ __align__(16) uint4 normRows[128];
    __shared__ __align__(16) float normLUT[256];
    const int routeCount = groups[3 * blockIdx.y + 2];
    if (routeCount <= 8) {
        tq3_tensor_gemm<8, false, 128, false, 512, true, true, VectorWeights>(bank, input, output, groups, tokens, centroids,
                            rows, cols, stride, compact_norms, active_groups, nullptr, nullptr, packed, vectors, normRows, normLUT);
    } else if (routeCount <= 16) {
        tq3_tensor_gemm<16, false, 128, false, 512, true, true, VectorWeights>(bank, input, output, groups, tokens, centroids,
                            rows, cols, stride, compact_norms, active_groups, nullptr, nullptr, packed, vectors, normRows, normLUT);
    } else if (routeCount <= 24) {
        tq3_tensor_gemm<24, false, 128, false, 512, true, true, VectorWeights>(bank, input, output, groups, tokens, centroids,
                            rows, cols, stride, compact_norms, active_groups, nullptr, nullptr, packed, vectors, normRows, normLUT);
    } else {
        tq3_tensor_gemm<32, false, 128, false, 512, true, true, VectorWeights>(bank, input, output, groups, tokens, centroids,
                            rows, cols, stride, compact_norms, active_groups, nullptr, nullptr, packed, vectors, normRows, normLUT);
    }
#else
    tq3_tensor_gemm<32, false, 128, false, 512, true>(bank, input, output, groups, tokens, centroids,
                        rows, cols, stride, compact_norms, active_groups);
#endif
}

extern "C" __global__ __launch_bounds__(256, 3) void eos_tq3_prefill_gate_packed_b32(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_prefill_packed_b32<true>(bank, input, output, groups, tokens, centroids,
        rows, cols, stride, compact_norms, active_groups);
}

extern "C" __global__ __launch_bounds__(256, 3) void eos_tq3_prefill_down_packed_b32(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_prefill_packed_b32<false>(bank, input, output, groups, tokens, centroids,
        rows, cols, stride, compact_norms, active_groups);
}

extern "C" __global__ __launch_bounds__(256, 3) void eos_tq3_prefill_matvec32_uva_down(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_tensor_gemm<32, true>(bank, input, output, groups, tokens, centroids,
                              rows, cols, stride, compact_norms, active_groups);
}

extern "C" __global__ __launch_bounds__(256, 2) void eos_tq3_prefill_matvec40(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_tensor_gemm<40>(bank, input, output, groups, tokens, centroids,
                        rows, cols, stride, compact_norms, active_groups);
}

extern "C" __global__ __launch_bounds__(256, 2) void eos_tq3_prefill_matvec40_uva_down(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_tensor_gemm<40, true>(bank, input, output, groups, tokens, centroids,
                              rows, cols, stride, compact_norms, active_groups);
}

// Counts and offsets come from the same on-device grouping as gate/up.
extern "C" __global__ __launch_bounds__(256, 2) void eos_tq3_prefill_uva_down_by_expert(
        const unsigned char* bank, const float* input, float* output,
        const int* offsets, const int* counts, const float* centroids,
        int rows, int cols, int stride) {
    tq3_tensor_gemm<40, true, 128, true>(
        bank, input, output, nullptr, nullptr, centroids, rows, cols, stride, 1, nullptr, offsets, counts);
}

extern "C" __global__ __launch_bounds__(64, 4) void eos_tq3_prefill_uva_gate_by_expert(
        const unsigned char* bank, const float* input, float* output,
        const int* offsets, const int* counts, const int* tokens, const float* centroids,
        int rows, int cols, int stride) {
    tq3_tensor_gemm<40, true, 32, true, 2048>(
        bank, input, output, nullptr, tokens, centroids, rows, cols, stride, 1, nullptr, offsets, counts);
}

extern "C" __global__ __launch_bounds__(128, 8) void eos_tq3_prefill_matvec_short(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_short_matvec<5, 2>(bank, input, output, groups, tokens, centroids,
                           rows, cols, stride, compact_norms, active_groups);
}

extern "C" __global__ void eos_tq3_prefill_matvec_batch(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_short_matvec<8, 2>(bank, input, output, groups, tokens, centroids,
                           rows, cols, stride, compact_norms, active_groups);
}

extern "C" __global__ void eos_tq3_prefill_matvec_pair(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_short_matvec<2, 2>(bank, input, output, groups, tokens, centroids,
                           rows, cols, stride, compact_norms, active_groups);
}

extern "C" __global__ void eos_tq3_prefill_matvec_triple(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_short_matvec<3, 2>(bank, input, output, groups, tokens, centroids,
                           rows, cols, stride, compact_norms, active_groups);
}

extern "C" __global__ void eos_tq3_prefill_matvec_pair_registers(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_short_matvec<2, 2, true>(bank, input, output, groups, tokens, centroids,
                                 rows, cols, stride, compact_norms, active_groups);
}

extern "C" __global__ void eos_tq3_prefill_matvec_triple_registers(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_short_matvec<3, 2, true>(bank, input, output, groups, tokens, centroids,
                                 rows, cols, stride, compact_norms, active_groups);
}

// Fused TQ3 Gate+Up+SwiGLU for short batches (routes <= 8 per group):
// Each warp computes one (gate[row], up[row]) pair so input loads are shared 2x
// and output HBM traffic is halved vs separate matvec + SwiGLU.
extern "C" __global__ void eos_tq3_prefill_gate_up_swiglu_batch(
    const unsigned char* __restrict__ bank, const float* __restrict__ input, float* __restrict__ output,
    const int* __restrict__ groups, const int* __restrict__ tokens, const float* __restrict__ centroids,
    int width, int cols, int stride, int compact_norms, const int* __restrict__ active_groups) {
    if (active_groups && blockIdx.y >= *active_groups) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = 4 * blockIdx.x + warp;

    const int* group = groups + 3 * blockIdx.y;
    const int first = group[1], count = group[2];
    const float4* input4 = reinterpret_cast<const float4*>(input);
    const int vecStride = cols >> 2;
    __shared__ int sOffsets[8];
    __shared__ float gateSh[4][8];
    if (count >= 4) {
        if (tid < 8 && tid < count) {
            const int token = tokens ? tokens[first + tid] : first + tid;
            sOffsets[tid] = token * vecStride;
        }
        __syncthreads();
    }
    if (row >= width) return;

    const int totalRows = 2 * width;
    const unsigned char* weight = bank + (size_t)group[0] * stride;
    const int rowBytes = cols * 3 / 8;
    const unsigned char* norms = weight + (size_t)totalRows * rowBytes;
    const int group_count = cols / 128;
    const float codebook = __ldg(centroids + (lane & 7));
    const int shift = (lane * 12) & 31, word = (lane * 12) >> 5;

    const int rowIdx[2] = {row, width + row};
    const unsigned char* packed[2] = {weight + (size_t)rowIdx[0] * rowBytes, weight + (size_t)rowIdx[1] * rowBytes};
    float preloadedNorm[2] = {};
    const bool preloadNorms = group_count <= 32;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (preloadNorms && lane < group_count) {
            const int idx = rowIdx[r] * group_count + lane;
            preloadedNorm[r] = compact_norms ? __ldg(centroids + 8 + __ldg(norms + idx))
                : __ldg(reinterpret_cast<const float*>(norms) + idx);
        }
    }

    auto readNorm = [&](int r, int g) -> float {
        if (preloadNorms) return __shfl_sync(0xffffffffu, preloadedNorm[r], g);
        const int idx = rowIdx[r] * group_count + g;
        return compact_norms ? __ldg(centroids + 8 + __ldg(norms + idx))
                             : __ldg(reinterpret_cast<const float*>(norms) + idx);
    };

    if (count == 1) {
        const int off0 = (tokens ? tokens[first] : first) * vecStride + lane;
        float s0[2] = {};
        #pragma unroll 1
        for (int g = 0; g < group_count; ++g) {
            unsigned int w0[2], w1[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned int* words = reinterpret_cast<const unsigned int*>(packed[r] + g * 48);
                w0[r] = __ldg(words + word);
                w1[r] = shift > 20 ? __ldg(words + word + 1) : 0u;
            }
            const float4 x = __ldg(input4 + off0 + 32 * g);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned int codes = __funnelshift_r(w0[r], w1[r], shift);
                const float norm = readNorm(r, g);
                const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                s0[r] = tq3_accumulate4(s0[r], x, c0, c1, c2, c3, norm);
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) s0[r] += __shfl_xor_sync(0xffffffffu, s0[r], offset);
        }
        if (lane == 0) output[(size_t)first * width + row] = (s0[0] / (1.0f + __expf(-s0[0]))) * s0[1];
        return;
    }
    if (count == 2) {
        const int off0 = (tokens ? tokens[first] : first) * vecStride + lane;
        const int off1 = (tokens ? tokens[first + 1] : first + 1) * vecStride + lane;
        float s0[2] = {}, s1[2] = {};
        #pragma unroll 1
        for (int g = 0; g < group_count; ++g) {
            unsigned int w0[2], w1[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned int* words = reinterpret_cast<const unsigned int*>(packed[r] + g * 48);
                w0[r] = __ldg(words + word);
                w1[r] = shift > 20 ? __ldg(words + word + 1) : 0u;
            }
            const int gOff = 32 * g;
            const float4 x0 = __ldg(input4 + off0 + gOff);
            const float4 x1 = __ldg(input4 + off1 + gOff);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned int codes = __funnelshift_r(w0[r], w1[r], shift);
                const float norm = readNorm(r, g);
                const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                s0[r] = tq3_accumulate4(s0[r], x0, c0, c1, c2, c3, norm);
                s1[r] = tq3_accumulate4(s1[r], x1, c0, c1, c2, c3, norm);
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                s0[r] += __shfl_xor_sync(0xffffffffu, s0[r], offset);
                s1[r] += __shfl_xor_sync(0xffffffffu, s1[r], offset);
            }
        }
        if (lane == 0) {
            output[(size_t)first * width + row] = (s0[0] / (1.0f + __expf(-s0[0]))) * s0[1];
            output[(size_t)(first + 1) * width + row] = (s1[0] / (1.0f + __expf(-s1[0]))) * s1[1];
        }
        return;
    }
    if (count == 3) {
        const int off0 = (tokens ? tokens[first] : first) * vecStride + lane;
        const int off1 = (tokens ? tokens[first + 1] : first + 1) * vecStride + lane;
        const int off2 = (tokens ? tokens[first + 2] : first + 2) * vecStride + lane;
        float s0[2] = {}, s1[2] = {}, s2[2] = {};
        #pragma unroll 1
        for (int g = 0; g < group_count; ++g) {
            unsigned int w0[2], w1[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned int* words = reinterpret_cast<const unsigned int*>(packed[r] + g * 48);
                w0[r] = __ldg(words + word);
                w1[r] = shift > 20 ? __ldg(words + word + 1) : 0u;
            }
            const int gOff = 32 * g;
            const float4 x0 = __ldg(input4 + off0 + gOff);
            const float4 x1 = __ldg(input4 + off1 + gOff);
            const float4 x2 = __ldg(input4 + off2 + gOff);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned int codes = __funnelshift_r(w0[r], w1[r], shift);
                const float norm = readNorm(r, g);
                const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                s0[r] = tq3_accumulate4(s0[r], x0, c0, c1, c2, c3, norm);
                s1[r] = tq3_accumulate4(s1[r], x1, c0, c1, c2, c3, norm);
                s2[r] = tq3_accumulate4(s2[r], x2, c0, c1, c2, c3, norm);
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                s0[r] += __shfl_xor_sync(0xffffffffu, s0[r], offset);
                s1[r] += __shfl_xor_sync(0xffffffffu, s1[r], offset);
                s2[r] += __shfl_xor_sync(0xffffffffu, s2[r], offset);
            }
        }
        if (lane == 0) {
            output[(size_t)first * width + row] = (s0[0] / (1.0f + __expf(-s0[0]))) * s0[1];
            output[(size_t)(first + 1) * width + row] = (s1[0] / (1.0f + __expf(-s1[0]))) * s1[1];
            output[(size_t)(first + 2) * width + row] = (s2[0] / (1.0f + __expf(-s2[0]))) * s2[1];
        }
        return;
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float sum[8] = {};
        #pragma unroll 1
        for (int g = 0; g < group_count; ++g) {
            const unsigned int* words = reinterpret_cast<const unsigned int*>(packed[r] + g * 48);
            const unsigned int w0 = __ldg(words + word);
            const unsigned int w1 = shift > 20 ? __ldg(words + word + 1) : 0u;
            const unsigned int codes = __funnelshift_r(w0, w1, shift);
            const float norm = readNorm(r, g);
            const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
            const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
            const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
            const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
            const int vecOff = 32 * g + lane;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < count) {
                    const float4 x = __ldg(input4 + sOffsets[i] + vecOff);
                    sum[i] = tq3_accumulate4(sum[i], x, c0, c1, c2, c3, norm);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < count) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset /= 2) {
                    sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], offset);
                }
                if (lane == 0) {
                    if (r == 0) {
                        gateSh[warp][i] = sum[i];
                    } else {
                        const float gVal = gateSh[warp][i];
                        output[(size_t)(first + i) * width + row] = (gVal / (1.0f + __expf(-gVal))) * sum[i];
                    }
                }
            }
        }
    }
}

// Aligned uint4-streamed TQ3 Gate+Up+SwiGLU for short batches (routes <= 8 per group):
// Preconditions: cols % 512 == 0, stride % 16 == 0, (bank & 15) == 0.
// Uses coalesced 128-bit warp-staged loads into sW for count=1..3 and 4-route chunking for
// count=4..8 to stay <= 64 regs (8 blocks/SM) with zero spills.
extern "C" __global__ void eos_tq3_prefill_gate_up_swiglu_vec4(
    const unsigned char* __restrict__ bank, const float* __restrict__ input, float* __restrict__ output,
    const int* __restrict__ groups, const int* __restrict__ tokens, const float* __restrict__ centroids,
    int width, int cols, int stride, int compact_norms, const int* __restrict__ active_groups) {
    if (active_groups && blockIdx.y >= *active_groups) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = 4 * blockIdx.x + warp;

    const int* group = groups + 3 * blockIdx.y;
    const int first = group[1], count = group[2];
    const float4* input4 = reinterpret_cast<const float4*>(input);
    const int vecStride = cols >> 2;
    __shared__ int sOffsets[8];
    __shared__ __align__(16) uint4 sW[4][24];
    if (count >= 4) {
        if (tid < 8 && tid < count) {
            const int token = tokens ? tokens[first + tid] : first + tid;
            sOffsets[tid] = token * vecStride;
        }
        __syncthreads();
    }
    if (row >= width) return;

    const unsigned char* weight = bank + (size_t)group[0] * stride;
    const int rowBytes = cols * 3 / 8;
    const unsigned char* norms = weight + (size_t)(2 * width) * rowBytes;
    const int group_count = cols / 128;
    const float codebook = __ldg(centroids + (lane & 7));
    const int shift = (lane * 12) & 31, word = (lane * 12) >> 5;

    const unsigned char* packed0 = weight + (size_t)row * rowBytes;
    const unsigned char* packed1 = packed0 + (size_t)width * rowBytes;
    float preloadedNorm[2] = {};
    const bool preloadNorms = group_count <= 32;
    if (preloadNorms && lane < group_count) {
        const int idx0 = row * group_count + lane;
        const int idx1 = (width + row) * group_count + lane;
        preloadedNorm[0] = compact_norms ? __ldg(centroids + 8 + __ldg(norms + idx0))
            : __ldg(reinterpret_cast<const float*>(norms) + idx0);
        preloadedNorm[1] = compact_norms ? __ldg(centroids + 8 + __ldg(norms + idx1))
            : __ldg(reinterpret_cast<const float*>(norms) + idx1);
    }

    unsigned int* sU = reinterpret_cast<unsigned int*>(&sW[warp][0]);

    if (count == 1) {
        const uint4* vecPtr = (lane < 12) ? (reinterpret_cast<const uint4*>(packed0) + lane)
            : ((lane < 24) ? (reinterpret_cast<const uint4*>(packed1) + (lane - 12)) : nullptr);
        const int off0 = (tokens ? tokens[first] : first) * vecStride + lane;
        float s0[2] = {};
        #pragma unroll 1
        for (int g4 = 0; g4 < group_count; g4 += 4) {
            if (vecPtr) sW[warp][lane] = __ldg(vecPtr + (g4 >> 2) * 12);
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int g = g4 + k;
                const float4 x = __ldg(input4 + off0 + 32 * g);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const unsigned int* words = sU + r * 48 + k * 12;
                    const unsigned int w0 = words[word];
                    const unsigned int w1 = shift > 20 ? words[word + 1] : 0u;
                    const unsigned int codes = __funnelshift_r(w0, w1, shift);
                    const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                        : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + (row + r * width) * group_count + g))
                                         : __ldg(reinterpret_cast<const float*>(norms) + (row + r * width) * group_count + g));
                    const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                    const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                    const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                    const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                    s0[r] = tq3_accumulate4(s0[r], x, c0, c1, c2, c3, norm);
                }
            }
            if (g4 + 4 < group_count) __syncwarp();
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) s0[r] += __shfl_xor_sync(0xffffffffu, s0[r], offset);
        }
        if (lane == 0) output[(size_t)first * width + row] = (s0[0] / (1.0f + __expf(-s0[0]))) * s0[1];
        return;
    }
    if (count == 2) {
        const uint4* vecPtr = (lane < 12) ? (reinterpret_cast<const uint4*>(packed0) + lane)
            : ((lane < 24) ? (reinterpret_cast<const uint4*>(packed1) + (lane - 12)) : nullptr);
        const int off0 = (tokens ? tokens[first] : first) * vecStride + lane;
        const int off1 = (tokens ? tokens[first + 1] : first + 1) * vecStride + lane;
        float s0[2] = {}, s1[2] = {};
        #pragma unroll 1
        for (int g4 = 0; g4 < group_count; g4 += 4) {
            if (vecPtr) sW[warp][lane] = __ldg(vecPtr + (g4 >> 2) * 12);
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int g = g4 + k;
                const int gOff = 32 * g;
                const float4 x0 = __ldg(input4 + off0 + gOff);
                const float4 x1 = __ldg(input4 + off1 + gOff);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const unsigned int* words = sU + r * 48 + k * 12;
                    const unsigned int w0 = words[word];
                    const unsigned int w1 = shift > 20 ? words[word + 1] : 0u;
                    const unsigned int codes = __funnelshift_r(w0, w1, shift);
                    const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                        : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + (row + r * width) * group_count + g))
                                         : __ldg(reinterpret_cast<const float*>(norms) + (row + r * width) * group_count + g));
                    const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                    const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                    const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                    const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                    s0[r] = tq3_accumulate4(s0[r], x0, c0, c1, c2, c3, norm);
                    s1[r] = tq3_accumulate4(s1[r], x1, c0, c1, c2, c3, norm);
                }
            }
            if (g4 + 4 < group_count) __syncwarp();
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                s0[r] += __shfl_xor_sync(0xffffffffu, s0[r], offset);
                s1[r] += __shfl_xor_sync(0xffffffffu, s1[r], offset);
            }
        }
        if (lane == 0) {
            output[(size_t)first * width + row] = (s0[0] / (1.0f + __expf(-s0[0]))) * s0[1];
            output[(size_t)(first + 1) * width + row] = (s1[0] / (1.0f + __expf(-s1[0]))) * s1[1];
        }
        return;
    }
    if (count == 3) {
        const uint4* vecPtr = (lane < 12) ? (reinterpret_cast<const uint4*>(packed0) + lane)
            : ((lane < 24) ? (reinterpret_cast<const uint4*>(packed1) + (lane - 12)) : nullptr);
        const int off0 = (tokens ? tokens[first] : first) * vecStride + lane;
        const int off1 = (tokens ? tokens[first + 1] : first + 1) * vecStride + lane;
        const int off2 = (tokens ? tokens[first + 2] : first + 2) * vecStride + lane;
        float s0[2] = {}, s1[2] = {}, s2[2] = {};
        #pragma unroll 1
        for (int g4 = 0; g4 < group_count; g4 += 4) {
            if (vecPtr) sW[warp][lane] = __ldg(vecPtr + (g4 >> 2) * 12);
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int g = g4 + k;
                const int gOff = 32 * g;
                const float4 x0 = __ldg(input4 + off0 + gOff);
                const float4 x1 = __ldg(input4 + off1 + gOff);
                const float4 x2 = __ldg(input4 + off2 + gOff);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const unsigned int* words = sU + r * 48 + k * 12;
                    const unsigned int w0 = words[word];
                    const unsigned int w1 = shift > 20 ? words[word + 1] : 0u;
                    const unsigned int codes = __funnelshift_r(w0, w1, shift);
                    const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                        : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + (row + r * width) * group_count + g))
                                         : __ldg(reinterpret_cast<const float*>(norms) + (row + r * width) * group_count + g));
                    const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                    const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                    const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                    const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                    s0[r] = tq3_accumulate4(s0[r], x0, c0, c1, c2, c3, norm);
                    s1[r] = tq3_accumulate4(s1[r], x1, c0, c1, c2, c3, norm);
                    s2[r] = tq3_accumulate4(s2[r], x2, c0, c1, c2, c3, norm);
                }
            }
            if (g4 + 4 < group_count) __syncwarp();
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                s0[r] += __shfl_xor_sync(0xffffffffu, s0[r], offset);
                s1[r] += __shfl_xor_sync(0xffffffffu, s1[r], offset);
                s2[r] += __shfl_xor_sync(0xffffffffu, s2[r], offset);
            }
        }
        if (lane == 0) {
            output[(size_t)first * width + row] = (s0[0] / (1.0f + __expf(-s0[0]))) * s0[1];
            output[(size_t)(first + 1) * width + row] = (s1[0] / (1.0f + __expf(-s1[0]))) * s1[1];
            output[(size_t)(first + 2) * width + row] = (s2[0] / (1.0f + __expf(-s2[0]))) * s2[1];
        }
        return;
    }

    float* gateSh = reinterpret_cast<float*>(&sW[warp][0]);
    for (int base = 0; base < count; base += 4) {
        const int rem = min(4, count - base);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const unsigned char* rowPacked = (r == 0) ? packed0 : packed1;
            float sum[4] = {};
            #pragma unroll 1
            for (int g = 0; g < group_count; ++g) {
                const unsigned int* words = reinterpret_cast<const unsigned int*>(rowPacked + g * 48);
                const unsigned int w0 = __ldg(words + word);
                const unsigned int w1 = shift > 20 ? __ldg(words + word + 1) : 0u;
                const unsigned int codes = __funnelshift_r(w0, w1, shift);
                const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                    : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + (row + r * width) * group_count + g))
                                     : __ldg(reinterpret_cast<const float*>(norms) + (row + r * width) * group_count + g));
                const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                const int vecOff = 32 * g + lane;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < rem) {
                        const float4 x = __ldg(input4 + sOffsets[base + i] + vecOff);
                        sum[i] = tq3_accumulate4(sum[i], x, c0, c1, c2, c3, norm);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < rem) {
                    #pragma unroll
                    for (int offset = 16; offset > 0; offset /= 2) {
                        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], offset);
                    }
                    if (lane == 0) {
                        if (r == 0) {
                            gateSh[i] = sum[i];
                        } else {
                            const float gVal = gateSh[i];
                            output[(size_t)(first + base + i) * width + row] = (gVal / (1.0f + __expf(-gVal))) * sum[i];
                        }
                    }
                }
            }
        }
    }
}

// Aligned uint4-streamed 8-route batched TQ3 matvec (<= 64 regs -> 8 blocks/SM, 0 spills):
// Preconditions: cols % 512 == 0, stride % 16 == 0, (bank & 15) == 0.
extern "C" __global__ void eos_tq3_prefill_matvec_batch_vec4(
    const unsigned char* __restrict__ bank, const float* __restrict__ input, float* __restrict__ output,
    const int* __restrict__ groups, const int* __restrict__ tokens, const float* __restrict__ centroids,
    int rows, int cols, int stride, int compact_norms, const int* __restrict__ active_groups) {
    if (active_groups && blockIdx.y >= *active_groups) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = 8 * blockIdx.x + warp * 2;

    const int* group = groups + 3 * blockIdx.y;
    const int first = group[1], count = group[2];
    const float4* input4 = reinterpret_cast<const float4*>(input);
    const int vecStride = cols >> 2;
    __shared__ int sOffsets[8];
    if (count >= 4) {
        if (tid < 8 && tid < count) {
            const int token = tokens ? tokens[first + tid] : first + tid;
            sOffsets[tid] = token * vecStride;
        }
        __syncthreads();
    }
    if (row0 >= rows) return;

    const unsigned char* weight = bank + (size_t)group[0] * stride;
    const int rowBytes = cols * 3 / 8;
    const unsigned char* norms = weight + (size_t)rows * rowBytes;
    const int group_count = cols / 128;
    const float codebook = __ldg(centroids + (lane & 7));
    const int shift = (lane * 12) & 31, word = (lane * 12) >> 5;

    const bool hasRow1 = (row0 + 1) < rows;
    const int rowIdx[2] = {row0, hasRow1 ? (row0 + 1) : row0};
    const unsigned char* packed[2] = {weight + (size_t)rowIdx[0] * rowBytes, weight + (size_t)rowIdx[1] * rowBytes};
    float preloadedNorm[2] = {};
    const bool preloadNorms = group_count <= 32;
    if (preloadNorms && lane < group_count) {
        const int idx0 = rowIdx[0] * group_count + lane;
        preloadedNorm[0] = compact_norms ? __ldg(centroids + 8 + __ldg(norms + idx0))
            : __ldg(reinterpret_cast<const float*>(norms) + idx0);
        if (hasRow1) {
            const int idx1 = rowIdx[1] * group_count + lane;
            preloadedNorm[1] = compact_norms ? __ldg(centroids + 8 + __ldg(norms + idx1))
                : __ldg(reinterpret_cast<const float*>(norms) + idx1);
        }
    }

    __shared__ __align__(16) uint4 sW[4][24];
    unsigned int* sU = reinterpret_cast<unsigned int*>(&sW[warp][0]);

    if (count == 1) {
        const uint4* vecPtr = (lane < 12) ? (reinterpret_cast<const uint4*>(packed[0]) + lane)
            : ((hasRow1 && lane < 24) ? (reinterpret_cast<const uint4*>(packed[1]) + (lane - 12)) : nullptr);
        const int off0 = (tokens ? tokens[first] : first) * vecStride + lane;
        float s0[2] = {};
        #pragma unroll 1
        for (int g4 = 0; g4 < group_count; g4 += 4) {
            if (vecPtr) sW[warp][lane] = __ldg(vecPtr + (g4 >> 2) * 12);
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int g = g4 + k;
                const float4 x = __ldg(input4 + off0 + 32 * g);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (r == 1 && !hasRow1) continue;
                    const unsigned int* words = sU + r * 48 + k * 12;
                    const unsigned int w0 = words[word];
                    const unsigned int w1 = shift > 20 ? words[word + 1] : 0u;
                    const unsigned int codes = __funnelshift_r(w0, w1, shift);
                    const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                        : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + rowIdx[r] * group_count + g))
                                         : __ldg(reinterpret_cast<const float*>(norms) + rowIdx[r] * group_count + g));
                    const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                    const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                    const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                    const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                    s0[r] = tq3_accumulate4(s0[r], x, c0, c1, c2, c3, norm);
                }
            }
            if (g4 + 4 < group_count) __syncwarp();
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r == 1 && !hasRow1) continue;
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) s0[r] += __shfl_xor_sync(0xffffffffu, s0[r], offset);
            if (lane == 0) output[(size_t)first * rows + row0 + r] = s0[r];
        }
        return;
    }
    if (count == 2) {
        const uint4* vecPtr = (lane < 12) ? (reinterpret_cast<const uint4*>(packed[0]) + lane)
            : ((hasRow1 && lane < 24) ? (reinterpret_cast<const uint4*>(packed[1]) + (lane - 12)) : nullptr);
        const int off0 = (tokens ? tokens[first] : first) * vecStride + lane;
        const int off1 = (tokens ? tokens[first + 1] : first + 1) * vecStride + lane;
        float s0[2] = {}, s1[2] = {};
        #pragma unroll 1
        for (int g4 = 0; g4 < group_count; g4 += 4) {
            if (vecPtr) sW[warp][lane] = __ldg(vecPtr + (g4 >> 2) * 12);
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int g = g4 + k;
                const int gOff = 32 * g;
                const float4 x0 = __ldg(input4 + off0 + gOff);
                const float4 x1 = __ldg(input4 + off1 + gOff);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (r == 1 && !hasRow1) continue;
                    const unsigned int* words = sU + r * 48 + k * 12;
                    const unsigned int w0 = words[word];
                    const unsigned int w1 = shift > 20 ? words[word + 1] : 0u;
                    const unsigned int codes = __funnelshift_r(w0, w1, shift);
                    const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                        : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + rowIdx[r] * group_count + g))
                                         : __ldg(reinterpret_cast<const float*>(norms) + rowIdx[r] * group_count + g));
                    const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                    const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                    const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                    const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                    s0[r] = tq3_accumulate4(s0[r], x0, c0, c1, c2, c3, norm);
                    s1[r] = tq3_accumulate4(s1[r], x1, c0, c1, c2, c3, norm);
                }
            }
            if (g4 + 4 < group_count) __syncwarp();
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r == 1 && !hasRow1) continue;
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                s0[r] += __shfl_xor_sync(0xffffffffu, s0[r], offset);
                s1[r] += __shfl_xor_sync(0xffffffffu, s1[r], offset);
            }
            if (lane == 0) {
                output[(size_t)first * rows + row0 + r] = s0[r];
                output[(size_t)(first + 1) * rows + row0 + r] = s1[r];
            }
        }
        return;
    }
    if (count == 3) {
        const uint4* vecPtr = (lane < 12) ? (reinterpret_cast<const uint4*>(packed[0]) + lane)
            : ((hasRow1 && lane < 24) ? (reinterpret_cast<const uint4*>(packed[1]) + (lane - 12)) : nullptr);
        const int off0 = (tokens ? tokens[first] : first) * vecStride + lane;
        const int off1 = (tokens ? tokens[first + 1] : first + 1) * vecStride + lane;
        const int off2 = (tokens ? tokens[first + 2] : first + 2) * vecStride + lane;
        float s0[2] = {}, s1[2] = {}, s2[2] = {};
        #pragma unroll 1
        for (int g4 = 0; g4 < group_count; g4 += 4) {
            if (vecPtr) sW[warp][lane] = __ldg(vecPtr + (g4 >> 2) * 12);
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int g = g4 + k;
                const int gOff = 32 * g;
                const float4 x0 = __ldg(input4 + off0 + gOff);
                const float4 x1 = __ldg(input4 + off1 + gOff);
                const float4 x2 = __ldg(input4 + off2 + gOff);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (r == 1 && !hasRow1) continue;
                    const unsigned int* words = sU + r * 48 + k * 12;
                    const unsigned int w0 = words[word];
                    const unsigned int w1 = shift > 20 ? words[word + 1] : 0u;
                    const unsigned int codes = __funnelshift_r(w0, w1, shift);
                    const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                        : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + rowIdx[r] * group_count + g))
                                         : __ldg(reinterpret_cast<const float*>(norms) + rowIdx[r] * group_count + g));
                    const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                    const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                    const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                    const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                    s0[r] = tq3_accumulate4(s0[r], x0, c0, c1, c2, c3, norm);
                    s1[r] = tq3_accumulate4(s1[r], x1, c0, c1, c2, c3, norm);
                    s2[r] = tq3_accumulate4(s2[r], x2, c0, c1, c2, c3, norm);
                }
            }
            if (g4 + 4 < group_count) __syncwarp();
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r == 1 && !hasRow1) continue;
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                s0[r] += __shfl_xor_sync(0xffffffffu, s0[r], offset);
                s1[r] += __shfl_xor_sync(0xffffffffu, s1[r], offset);
                s2[r] += __shfl_xor_sync(0xffffffffu, s2[r], offset);
            }
            if (lane == 0) {
                output[(size_t)first * rows + row0 + r] = s0[r];
                output[(size_t)(first + 1) * rows + row0 + r] = s1[r];
                output[(size_t)(first + 2) * rows + row0 + r] = s2[r];
            }
        }
        return;
    }

    for (int base = 0; base < count; base += 4) {
        const int rem = min(4, count - base);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r == 1 && !hasRow1) continue;
            float sum[4] = {};
            #pragma unroll 1
            for (int g = 0; g < group_count; ++g) {
                const unsigned int* words = reinterpret_cast<const unsigned int*>(packed[r] + g * 48);
                const unsigned int w0 = __ldg(words + word);
                const unsigned int w1 = shift > 20 ? __ldg(words + word + 1) : 0u;
                const unsigned int codes = __funnelshift_r(w0, w1, shift);
                const float norm = preloadNorms ? __shfl_sync(0xffffffffu, preloadedNorm[r], g)
                    : (compact_norms ? __ldg(centroids + 8 + __ldg(norms + rowIdx[r] * group_count + g))
                                     : __ldg(reinterpret_cast<const float*>(norms) + rowIdx[r] * group_count + g));
                const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                const int vecOff = 32 * g + lane;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < rem) {
                        const float4 x = __ldg(input4 + sOffsets[base + i] + vecOff);
                        sum[i] = tq3_accumulate4(sum[i], x, c0, c1, c2, c3, norm);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < rem) {
                    #pragma unroll
                    for (int offset = 16; offset > 0; offset /= 2) {
                        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], offset);
                    }
                    if (lane == 0) output[(size_t)(first + base + i) * rows + row0 + r] = sum[i];
                }
            }
        }
    }
}

extern "C" __global__ void eos_tq3_clear_route_counts(int* counts, int experts) {
    const int expert = blockIdx.x * blockDim.x + threadIdx.x;
    if (expert < experts) counts[expert] = 0;
}

extern "C" __global__ void eos_tq3_count_routes(const int* ids, int* counts, int* slots, int routes) {
    const int route = blockIdx.x * blockDim.x + threadIdx.x;
    if (route < routes) slots[route] = atomicAdd(counts + ids[route], 1);
}

extern "C" __global__ void eos_tq3_route_groups(const int* counts, int* offsets, int* groups,
        int* active_groups, int experts, int routes_per_tile) {
    int first = 0, group = 0;
    for (int expert = 0; expert < experts; ++expert) {
        offsets[expert] = first;
        const int end = first + counts[expert];
        while (first < end) {
            const int count = min(routes_per_tile, end - first);
            groups[3 * group] = expert;
            groups[3 * group + 1] = first;
            groups[3 * group + 2] = count;
            first += count;
            ++group;
        }
    }
    *active_groups = group;
}

extern "C" __global__ __launch_bounds__(256) void eos_tq3_route_groups_parallel(
        const int* counts, int* offsets, int* groups, int* active_groups,
        int experts, int routes_per_tile) {
    const int expert = threadIdx.x;
    const int lane = expert & 31, warp = expert >> 5;
    const int routes = expert < experts ? counts[expert] : 0;
    const int tiles = (routes + routes_per_tile - 1) / routes_per_tile;
    int routesInclusive = routes, tilesInclusive = tiles;
    #pragma unroll
    for (int distance = 1; distance < 32; distance <<= 1) {
        const int r = __shfl_up_sync(0xffffffffu, routesInclusive, distance);
        const int g = __shfl_up_sync(0xffffffffu, tilesInclusive, distance);
        if (lane >= distance) {
            routesInclusive += r;
            tilesInclusive += g;
        }
    }
    __shared__ int2 warpTotals[8];
    if (lane == 31) warpTotals[warp] = make_int2(routesInclusive, tilesInclusive);
    __syncthreads();

    int first = routesInclusive - routes;
    int group = tilesInclusive - tiles;
    for (int w = 0; w < warp; ++w) {
        first += warpTotals[w].x;
        group += warpTotals[w].y;
    }
    if (expert == experts - 1) *active_groups = group + tiles;
    if (expert >= experts) return;

    offsets[expert] = first;
    const int end = first + routes;
    while (first < end) {
        const int count = min(routes_per_tile, end - first);
        groups[3 * group] = expert;
        groups[3 * group + 1] = first;
        groups[3 * group + 2] = count;
        first += count;
        ++group;
    }
}

// Routes can occupy any slot within one expert. Scatter maps results back to
// each token's canonical expert order for the weighted reduction.
extern "C" __global__ void eos_tq3_scatter_routes(const int* ids, const int* slots, const int* offsets,
        int* tokens, int* scatter, int routes, int top) {
    const int route = blockIdx.x * blockDim.x + threadIdx.x;
    if (route < routes) {
        const int slot = offsets[ids[route]] + slots[route];
        tokens[slot] = route / top;
        scatter[route] = slot;
    }
}

// A short block has few routes. Rank them within one CTA to emit sorted
// groups and scatter indices without a global histogram.
extern "C" __global__ void eos_tq3_pack_short_routes(const int* ids, int* groups, int* active,
        int* tokens, int* scatter, int routes, int top, int tile) {
    extern __shared__ int groupStart[];
    const int route = threadIdx.x;
    int expert = 0, rank = 0, sameBefore = 0, sameCount = 0;
    bool starts = false;
    if (route < routes) {
        expert = ids[route];
        for (int i = 0; i < routes; ++i) {
            const int id = ids[i];
            sameCount += id == expert;
            sameBefore += id == expert && i < route;
            rank += id < expert || (id == expert && i < route);
        }
        starts = sameBefore % tile == 0;
        groupStart[rank] = starts;
        tokens[rank] = route / top;
        scatter[route] = rank;
    }
    __syncthreads();
    if (route == 0) {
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

template<bool Decode>
__device__ __forceinline__ void eos_tq3_reduce_impl(const float* __restrict__ input, const int* __restrict__ order,
    const float* __restrict__ weights, float* __restrict__ output, const float* __restrict__ bias, int width, int top_k) {
    const int route = blockIdx.y * top_k;
    if ((width & 3) == 0 && ((((size_t)input | (size_t)output | (size_t)bias) & 15u) == 0)) {
        const int col4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
        if (col4 >= width) return;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = route; i < route + top_k; ++i) {
            const float w = __ldg(weights + i);
            const float4 v = __ldg(reinterpret_cast<const float4*>(input + (size_t)__ldg(order + i) * width + col4));
            if constexpr (Decode) {
                sum.x = __fmaf_rn(v.x, w, sum.x);
                sum.y = __fmaf_rn(v.y, w, sum.y);
                sum.z = __fmaf_rn(v.z, w, sum.z);
                sum.w = __fmaf_rn(v.w, w, sum.w);
            } else {
                sum.x += v.x * w;
                sum.y += v.y * w;
                sum.z += v.z * w;
                sum.w += v.w * w;
            }
        }
        if (bias != nullptr) {
            const float4 b = __ldg(reinterpret_cast<const float4*>(bias + (size_t)blockIdx.y * width + col4));
            sum.x += b.x;
            sum.y += b.y;
            sum.z += b.z;
            sum.w += b.w;
        }
        *reinterpret_cast<float4*>(output + (size_t)blockIdx.y * width + col4) = sum;
        return;
    }
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= width) return;
    float sum = 0.0f;
    for (int i = route; i < route + top_k; ++i) {
        if constexpr (Decode) {
            const float w = __ldg(weights + i);
            const float v = __ldg(input + (size_t)__ldg(order + i) * width + column);
            sum = __fmaf_rn(v, w, sum);
        } else {
            sum += __ldg(input + (size_t)__ldg(order + i) * width + column) * __ldg(weights + i);
        }
    }
    if (bias != nullptr) sum += __ldg(bias + (size_t)blockIdx.y * width + column);
    output[(size_t)blockIdx.y * width + column] = sum;
}

extern "C" __global__ void eos_tq3_prefill_reduce(const float* __restrict__ input, const int* __restrict__ order,
    const float* __restrict__ weights, float* __restrict__ output, const float* __restrict__ bias, int width, int top_k) {
    eos_tq3_reduce_impl<false>(input, order, weights, output, bias, width, top_k);
}

extern "C" __global__ void eos_tq3_batch_reduce(const float* __restrict__ input, const int* __restrict__ order,
    const float* __restrict__ weights, float* __restrict__ output, const float* __restrict__ bias, int width, int top_k) {
    eos_tq3_reduce_impl<true>(input, order, weights, output, bias, width, top_k);
}
