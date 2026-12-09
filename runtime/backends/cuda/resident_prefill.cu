#include <cuda_fp16.h>

// Fast multi-row-per-warp TQ3 matvec for short batches (decode/MTP verify: Routes <= 5).
// Shares input vector loads across RowsPerWarp rows (up to 4), preloads weight words before
// unpacking to maximize cold-HBM MLP (+16% on sm_120), preloads row norms once before the
// K-group loop, and preserves exact tq3_row_dot accumulation order.
template <int Routes, int RowsPerWarp = 2, bool RegisterPointers = false>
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
                        s0[r] += (c0 * x.x + c1 * x.y + c2 * x.z + c3 * x.w) * norm;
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
                    s0[r] += (c0 * x.x + c1 * x.y + c2 * x.z + c3 * x.w) * norm;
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
                        s0[r] += (c0 * x0.x + c1 * x0.y + c2 * x0.z + c3 * x0.w) * norm;
                        s1[r] += (c0 * x1.x + c1 * x1.y + c2 * x1.z + c3 * x1.w) * norm;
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
                    s0[r] += (c0 * x0.x + c1 * x0.y + c2 * x0.z + c3 * x0.w) * norm;
                    s1[r] += (c0 * x1.x + c1 * x1.y + c2 * x1.z + c3 * x1.w) * norm;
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
                        s0[r] += (c0 * x0.x + c1 * x0.y + c2 * x0.z + c3 * x0.w) * norm;
                        s1[r] += (c0 * x1.x + c1 * x1.y + c2 * x1.z + c3 * x1.w) * norm;
                        s2[r] += (c0 * x2.x + c1 * x2.y + c2 * x2.z + c3 * x2.w) * norm;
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
                    s0[r] += (c0 * x0.x + c1 * x0.y + c2 * x0.z + c3 * x0.w) * norm;
                    s1[r] += (c0 * x1.x + c1 * x1.y + c2 * x1.z + c3 * x1.w) * norm;
                    s2[r] += (c0 * x2.x + c1 * x2.y + c2 * x2.z + c3 * x2.w) * norm;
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
                    sum[i] += (c0 * x.x + c1 * x.y + c2 * x.z + c3 * x.w) * norm;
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
// - 256 threads (8 warps x 16 rows = 128 rows/CTA), Routes = 8 (1 N-tile) or 16 (2 N-tiles).
// - Uses native mma.sync.aligned.m16n8k16 on sm_80+ (2x Tensor Core throughput) and m16n8k8 on sm_75.
// - Halves X global loads and FP32->Ozaki conversions vs 64 rows/CTA with the same 4-8 KB smem!
template <int Routes>
static __device__ __forceinline__ void tq3_tensor_gemm(
    const unsigned char* __restrict__ bank, const float* __restrict__ input, float* __restrict__ output,
    const int* __restrict__ groups, const int* __restrict__ tokens, const float* __restrict__ centroids,
    int rows, int cols, int stride, int compact_norms, const int* __restrict__ active_groups) {
    if (active_groups && blockIdx.y >= *active_groups) return;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int groupID = lane >> 2; // 0..7
    const int laneInGrp = lane & 3; // 0..3
    const int firstRow = blockIdx.x * 128;
    if (firstRow >= rows) return;

    const int* group = groups + 3 * blockIdx.y;
    const int first = group[1], count = group[2];
    const unsigned char* weight = bank + (size_t)group[0] * stride;
    const int rowPackedBytes = cols * 3 / 8;
    const unsigned char* norms = weight + (size_t)rows * rowPackedBytes;
    const int group_count = cols / 128;

    __shared__ const float4* sVectors[Routes];
    if (tid < Routes) {
        if (tid < count) {
            const int index = tokens ? tokens[first + tid] : first + tid;
            sVectors[tid] = reinterpret_cast<const float4*>(input + (size_t)index * cols);
        } else {
            sVectors[tid] = nullptr;
        }
    }
    __syncthreads();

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
    __shared__ __align__(16) unsigned short xHi[Routes][136];
    __shared__ __align__(16) unsigned short xLo[Routes][136];

    const int r0 = firstRow + warp * 16 + groupID;
    const int r1 = r0 + 8;
    const int safeR0 = min(r0, rows - 1);
    const int safeR1 = min(r1, rows - 1);
    const unsigned char* packed0 = weight + (size_t)safeR0 * rowPackedBytes;
    const unsigned char* packed1 = weight + (size_t)safeR1 * rowPackedBytes;

    constexpr int NTiles = Routes / 8; // 1 for Routes=8, 2 for Routes=16
    float acc[NTiles][4] = {};

    for (int g = 0; g < group_count; ++g) {
        // Cooperatively load Routes x 128 floats into xHi/xLo using 256 threads + vectorized half2 STS.64.
        for (int idx = tid; idx < Routes * 32; idx += 256) {
            const int rIdx = idx >> 5;
            const int vecIdx = idx & 31;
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
        __syncthreads();

        const unsigned int* words0 = reinterpret_cast<const unsigned int*>(packed0 + g * 48);
        const unsigned int* words1 = reinterpret_cast<const unsigned int*>(packed1 + g * 48);
        const unsigned int r0w0 = __ldg(words0 + laneInGrp * 3 + 0);
        const unsigned int r0w1 = __ldg(words0 + laneInGrp * 3 + 1);
        const unsigned int r0w2 = __ldg(words0 + laneInGrp * 3 + 2);
        const unsigned int r1w0 = __ldg(words1 + laneInGrp * 3 + 0);
        const unsigned int r1w1 = __ldg(words1 + laneInGrp * 3 + 1);
        const unsigned int r1w2 = __ldg(words1 + laneInGrp * 3 + 2);
        const int groupBase = groupID * 4;

        float gd[NTiles][4] = {};
        #pragma unroll 1
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int srcLane = groupBase + chunk;
            const unsigned int a0w0 = __shfl_sync(0xffffffffu, r0w0, srcLane);
            const unsigned int a0w1 = __shfl_sync(0xffffffffu, r0w1, srcLane);
            const unsigned int a0w2 = __shfl_sync(0xffffffffu, r0w2, srcLane);
            const unsigned int a1w0 = __shfl_sync(0xffffffffu, r1w0, srcLane);
            const unsigned int a1w1 = __shfl_sync(0xffffffffu, r1w1, srcLane);
            const unsigned int a1w2 = __shfl_sync(0xffffffffu, r1w2, srcLane);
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
                    const int bRoute = nt * 8 + groupID;
                    const unsigned int b0Hi = *reinterpret_cast<const unsigned int*>(&xHi[bRoute][kOff0]);
                    const unsigned int b1Hi = *reinterpret_cast<const unsigned int*>(&xHi[bRoute][kOff1]);
                    const unsigned int b0Lo = *reinterpret_cast<const unsigned int*>(&xLo[bRoute][kOff0]);
                    const unsigned int b1Lo = *reinterpret_cast<const unsigned int*>(&xLo[bRoute][kOff1]);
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
                    const int bRoute = nt * 8 + groupID;
                    const unsigned int bHi = *reinterpret_cast<const unsigned int*>(&xHi[bRoute][kOff]);
                    const unsigned int bLo = *reinterpret_cast<const unsigned int*>(&xLo[bRoute][kOff]);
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

        const int nIdx0 = safeR0 * group_count + g;
        const int nIdx1 = safeR1 * group_count + g;
        const float norm0 = compact_norms ? __ldg(centroids + 8 + __ldg(norms + nIdx0))
            : __ldg(reinterpret_cast<const float*>(norms) + nIdx0);
        const float norm1 = compact_norms ? __ldg(centroids + 8 + __ldg(norms + nIdx1))
            : __ldg(reinterpret_cast<const float*>(norms) + nIdx1);
        #pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            acc[nt][0] = __fmaf_rn(gd[nt][0], norm0, acc[nt][0]);
            acc[nt][1] = __fmaf_rn(gd[nt][1], norm0, acc[nt][1]);
            acc[nt][2] = __fmaf_rn(gd[nt][2], norm1, acc[nt][2]);
            acc[nt][3] = __fmaf_rn(gd[nt][3], norm1, acc[nt][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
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
}

extern "C" __global__ void eos_tq3_prefill_matvec(
    const unsigned char* bank, const float* input, float* output,
    const int* groups, const int* tokens, const float* centroids,
    int rows, int cols, int stride, int compact_norms, const int* active_groups) {
    tq3_short_matvec<4, 1>(bank, input, output, groups, tokens, centroids,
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
                s0[r] += (c0 * x.x + c1 * x.y + c2 * x.z + c3 * x.w) * norm;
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
                s0[r] += (c0 * x0.x + c1 * x0.y + c2 * x0.z + c3 * x0.w) * norm;
                s1[r] += (c0 * x1.x + c1 * x1.y + c2 * x1.z + c3 * x1.w) * norm;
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
                s0[r] += (c0 * x0.x + c1 * x0.y + c2 * x0.z + c3 * x0.w) * norm;
                s1[r] += (c0 * x1.x + c1 * x1.y + c2 * x1.z + c3 * x1.w) * norm;
                s2[r] += (c0 * x2.x + c1 * x2.y + c2 * x2.z + c3 * x2.w) * norm;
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
                    sum[i] += (c0 * x.x + c1 * x.y + c2 * x.z + c3 * x.w) * norm;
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
                    s0[r] += (c0 * x.x + c1 * x.y + c2 * x.z + c3 * x.w) * norm;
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
                    s0[r] += (c0 * x0.x + c1 * x0.y + c2 * x0.z + c3 * x0.w) * norm;
                    s1[r] += (c0 * x1.x + c1 * x1.y + c2 * x1.z + c3 * x1.w) * norm;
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
                    s0[r] += (c0 * x0.x + c1 * x0.y + c2 * x0.z + c3 * x0.w) * norm;
                    s1[r] += (c0 * x1.x + c1 * x1.y + c2 * x1.z + c3 * x1.w) * norm;
                    s2[r] += (c0 * x2.x + c1 * x2.y + c2 * x2.z + c3 * x2.w) * norm;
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
                        sum[i] += (c0 * x.x + c1 * x.y + c2 * x.z + c3 * x.w) * norm;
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
                    s0[r] += (c0 * x.x + c1 * x.y + c2 * x.z + c3 * x.w) * norm;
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
                    s0[r] += (c0 * x0.x + c1 * x0.y + c2 * x0.z + c3 * x0.w) * norm;
                    s1[r] += (c0 * x1.x + c1 * x1.y + c2 * x1.z + c3 * x1.w) * norm;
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
                    s0[r] += (c0 * x0.x + c1 * x0.y + c2 * x0.z + c3 * x0.w) * norm;
                    s1[r] += (c0 * x1.x + c1 * x1.y + c2 * x1.z + c3 * x1.w) * norm;
                    s2[r] += (c0 * x2.x + c1 * x2.y + c2 * x2.z + c3 * x2.w) * norm;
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
                        sum[i] += (c0 * x.x + c1 * x.y + c2 * x.z + c3 * x.w) * norm;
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

extern "C" __global__ void eos_tq3_prefill_reduce(const float* __restrict__ input, const int* __restrict__ order,
    const float* __restrict__ weights, float* __restrict__ output, const float* __restrict__ bias, int width, int top_k) {
    const int route = blockIdx.y * top_k;
    if ((width & 3) == 0 && ((((size_t)input | (size_t)output | (size_t)bias) & 15u) == 0)) {
        const int col4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
        if (col4 >= width) return;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = route; i < route + top_k; ++i) {
            const float w = __ldg(weights + i);
            const float4 v = __ldg(reinterpret_cast<const float4*>(input + (size_t)__ldg(order + i) * width + col4));
            sum.x += v.x * w;
            sum.y += v.y * w;
            sum.z += v.z * w;
            sum.w += v.w * w;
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
    for (int i = route; i < route + top_k; ++i)
        sum += __ldg(input + (size_t)__ldg(order + i) * width + column) * __ldg(weights + i);
    if (bias != nullptr) sum += __ldg(bias + (size_t)blockIdx.y * width + column);
    output[(size_t)blockIdx.y * width + column] = sum;
}
