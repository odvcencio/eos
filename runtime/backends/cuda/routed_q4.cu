#include <cuda_fp16.h>
#include "tq3_accumulate.cuh"

// Each warp evaluates one row of a packed Eos group-64 matrix.
static __device__ float row_dot(const unsigned char* __restrict__ weight, int row, int rows, int cols,
                                const float* __restrict__ x) {
    const unsigned int* packed = reinterpret_cast<const unsigned int*>(weight) + (size_t)row * (cols / 8);
    const float* scales = reinterpret_cast<const float*>(weight + (size_t)rows * (cols / 2)) + (size_t)row * (cols / 64);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    int lane = threadIdx.x & 31;
    float sum = 0.0f;
    #pragma unroll 2
    for (int i = lane; i < cols / 8; i += 32) {
        unsigned int q = __ldg(packed + i);
        float4 a = __ldg(x4 + 2 * i), b = __ldg(x4 + 2 * i + 1);
        float v = ((int)((q >>  0) & 15) - 8) * a.x + ((int)((q >>  4) & 15) - 8) * a.y
                + ((int)((q >>  8) & 15) - 8) * a.z + ((int)((q >> 12) & 15) - 8) * a.w
                + ((int)((q >> 16) & 15) - 8) * b.x + ((int)((q >> 20) & 15) - 8) * b.y
                + ((int)((q >> 24) & 15) - 8) * b.z + ((int)((q >> 28) & 15) - 8) * b.w;
        sum += v * __ldg(scales + (i >> 3));
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    return sum;
}

extern "C" __global__ void eos_routed_q4_matvec(const unsigned char* weight, const float* x, float* out,
                                               int rows, int cols, int weight_stride, int input_stride) {
    int expert = blockIdx.y;
    int row = 4 * blockIdx.x + (threadIdx.x >> 5);
    if (row < rows) {
        float sum = row_dot(weight + expert * weight_stride, row, rows, cols, x + expert * input_stride);
        if ((threadIdx.x & 31) == 0) out[expert * rows + row] = sum;
    }
}

__device__ __forceinline__ float softcap_val(float x, float cap) { return cap > 0.0f ? tanhf(x / cap) * cap : x; }

extern "C" __global__ void eos_routed_q4_swiglu(const float* gate_up, float* activation, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        const float* expert = gate_up + blockIdx.y * (2 * width);
        float gate = expert[i];
        activation[blockIdx.y * width + i] = (gate / (1.0f + __expf(-gate))) * expert[width + i];
    }
}

extern "C" __global__ void eos_routed_q4_softcap_swiglu(const float* gate_up, float* activation, int width, float gate_cap, float up_cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        const float* expert = gate_up + blockIdx.y * (2 * width);
        float g = expert[i];
        float u = expert[width + i];
        activation[blockIdx.y * width + i] = softcap_val(g, gate_cap) * (1.0f / (1.0f + __expf(-g))) * softcap_val(u, up_cap);
    }
}

extern "C" __global__ void eos_routed_q4_reduce(const float* __restrict__ experts, const float* __restrict__ coefficients,
                                               float* __restrict__ out, const float* __restrict__ bias, int width, int count) {
    if ((width & 3) == 0 && ((((size_t)experts | (size_t)out | (size_t)bias) & 15u) == 0)) {
        const int col4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
        if (col4 >= width) return;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int e = 0; e < count; ++e) {
            const float c = __ldg(coefficients + e);
            const float4 v = __ldg(reinterpret_cast<const float4*>(experts + (size_t)e * width + col4));
            // Match eos_tq3_batch_reduce even with --fmad=false.
            sum.x = __fmaf_rn(v.x, c, sum.x);
            sum.y = __fmaf_rn(v.y, c, sum.y);
            sum.z = __fmaf_rn(v.z, c, sum.z);
            sum.w = __fmaf_rn(v.w, c, sum.w);
        }
        if (bias != nullptr) {
            const float4 b = __ldg(reinterpret_cast<const float4*>(bias + col4));
            sum.x += b.x;
            sum.y += b.y;
            sum.z += b.z;
            sum.w += b.w;
        }
        *reinterpret_cast<float4*>(out + col4) = sum;
        return;
    }
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        float sum = 0.0f;
        for (int e = 0; e < count; ++e) {
            sum = __fmaf_rn(__ldg(experts + (size_t)e * width + i), __ldg(coefficients + e), sum);
        }
        if (bias != nullptr) sum += __ldg(bias + i);
        out[i] = sum;
    }
}

// TQ3 stores 48 packed bytes per group and a separate FP32/log8 norm per group.
// 2-rows-per-warp without software pipelining keeps register count low (~48 regs) for high SM occupancy.
static __device__ void tq3_row_dot2(const unsigned char* __restrict__ weight, int row0, int rows, int cols,
                                    const float* __restrict__ x, const float* __restrict__ centroids, bool log8,
                                    float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int groups = cols / 128;
    const int rowBytes = cols * 3 / 8;
    const unsigned char* norms = weight + (size_t)rows * rowBytes;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float codebook = __ldg(centroids + (lane & 7));
    const int bit = lane * 12, shift = bit & 31, word = bit >> 5;
    int rIdx[2];
    bool valid[2];
    float pn[2] = {};
    const bool preloadNorms = groups <= 32;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        valid[r] = (row0 + r) < rows;
        rIdx[r] = valid[r] ? (row0 + r) : row0;
        if (preloadNorms && lane < groups && valid[r]) {
            const int idx = rIdx[r] * groups + lane;
            pn[r] = log8 ? __ldg(centroids + 8 + __ldg(norms + idx))
                         : __ldg(reinterpret_cast<const float*>(norms) + idx);
        }
    }
    float sum[2] = {};
    const unsigned char* rowPtr0 = weight + (size_t)rIdx[0] * rowBytes;
    const unsigned char* rowPtr1 = weight + (size_t)rIdx[1] * rowBytes;
    __shared__ __align__(16) uint4 sW[4][24];
    // A group is 48 bytes. Stage only complete, aligned four-group tiles.
    // The scalar loop handles the remaining groups or an unaligned bank.
    const int vecGroups = (((size_t)rowPtr0 | (size_t)rowPtr1) & 15u) == 0 ? groups & ~3 : 0;
    if (vecGroups) {
        const int warp = threadIdx.x >> 5;
        unsigned int* sU = reinterpret_cast<unsigned int*>(&sW[warp][0]);
        const uint4* vecPtr = (lane < 12) ? (reinterpret_cast<const uint4*>(rowPtr0) + lane)
            : ((valid[1] && lane < 24) ? (reinterpret_cast<const uint4*>(rowPtr1) + (lane - 12)) : nullptr);
        #pragma unroll 1
        for (int g4 = 0; g4 < vecGroups; g4 += 4) {
            if (vecPtr) sW[warp][lane] = __ldg(vecPtr + (g4 >> 2) * 12);
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int group = g4 + k;
                const float4 value = __ldg(x4 + group * 32 + lane);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (!valid[r]) continue;
                    const unsigned int* words = sU + r * 48 + k * 12;
                    const unsigned int w0 = words[word];
                    const unsigned int w1 = shift > 20 ? words[word + 1] : 0u;
                    const unsigned int codes = __funnelshift_r(w0, w1, shift);
                    const float norm = preloadNorms ? __shfl_sync(0xffffffffu, pn[r], group)
                        : (log8 ? __ldg(centroids + 8 + __ldg(norms + rIdx[r] * groups + group))
                                : __ldg(reinterpret_cast<const float*>(norms) + rIdx[r] * groups + group));
                    const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                    const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                    const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                    const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                    sum[r] = tq3_accumulate4(sum[r], value, c0, c1, c2, c3, norm);
                }
            }
            if (g4 + 4 < vecGroups) __syncwarp();
        }
    }
    if (vecGroups < groups) {
        #pragma unroll 1
        for (int group = vecGroups; group < groups; ++group) {
            const int off = group * 48;
            const unsigned int* p0 = reinterpret_cast<const unsigned int*>(rowPtr0 + off);
            const unsigned int* p1 = reinterpret_cast<const unsigned int*>(rowPtr1 + off);
            const unsigned int w0_0 = __ldg(p0 + word);
            const unsigned int t0_0 = shift > 20 ? __ldg(p0 + word + 1) : 0u;
            const unsigned int w0_1 = __ldg(p1 + word);
            const unsigned int t0_1 = shift > 20 ? __ldg(p1 + word + 1) : 0u;
            const float4 value = __ldg(x4 + group * 32 + lane);
            {
                const unsigned int codes = __funnelshift_r(w0_0, t0_0, shift);
                const float norm = preloadNorms ? __shfl_sync(0xffffffffu, pn[0], group)
                    : (log8 ? __ldg(centroids + 8 + __ldg(norms + rIdx[0] * groups + group))
                            : __ldg(reinterpret_cast<const float*>(norms) + rIdx[0] * groups + group));
                const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                sum[0] = tq3_accumulate4(sum[0], value, c0, c1, c2, c3, norm);
            }
            if (valid[1]) {
                const unsigned int codes = __funnelshift_r(w0_1, t0_1, shift);
                const float norm = preloadNorms ? __shfl_sync(0xffffffffu, pn[1], group)
                    : (log8 ? __ldg(centroids + 8 + __ldg(norms + rIdx[1] * groups + group))
                            : __ldg(reinterpret_cast<const float*>(norms) + rIdx[1] * groups + group));
                const float c0 = __shfl_sync(0xffffffffu, codebook, codes & 7);
                const float c1 = __shfl_sync(0xffffffffu, codebook, (codes >> 3) & 7);
                const float c2 = __shfl_sync(0xffffffffu, codebook, (codes >> 6) & 7);
                const float c3 = __shfl_sync(0xffffffffu, codebook, (codes >> 9) & 7);
                sum[1] = tq3_accumulate4(sum[1], value, c0, c1, c2, c3, norm);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (!valid[r]) continue;
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], offset);
        }
        if (lane == 0) out[row0 + r] = sum[r];
    }
}

static __device__ __forceinline__ void expert_rows(const unsigned char* weight, const float* x, float* out,
                                                    const float* centroids, int is_tq3, int rows, int cols, int input_stride, int slot) {
    const float* input = x + slot * input_stride;
    if (is_tq3) {
        int row0 = 8 * blockIdx.x + 2 * (threadIdx.x >> 5);
        if (row0 < rows) {
            tq3_row_dot2(weight, row0, rows, cols, input, centroids, is_tq3 == 2, out + (size_t)slot * rows);
        }
        return;
    }
    int row = 4 * blockIdx.x + (threadIdx.x >> 5);
    if (row < rows) {
        float sum = row_dot(weight, row, rows, cols, input);
        if ((threadIdx.x & 31) == 0) out[slot * rows + row] = sum;
    }
}

extern "C" __global__ void eos_resident_expert_matvec(const unsigned char* bank, const float* x, float* out,
                                                     const int* ids, const float* centroids, int is_tq3,
                                                     int rows, int cols, int weight_stride, int input_stride) {
    int slot = blockIdx.y;
    const unsigned char* weight = bank + (size_t)ids[slot] * weight_stride;
    expert_rows(weight, x, out, centroids, is_tq3, rows, cols, input_stride, slot);
}

// A single planner protects all current hits before assigning cold pages.
// Negative routes are pending fills. Only the first occurrence copies a page.
extern "C" __global__ void eos_hot_plan(const int* ids, int* tags, int* ages, int* routes,
                                         unsigned long long* stats, int count, int slots, int bytes) {
    if (blockIdx.x || threadIdx.x) return;
    unsigned long long hits = 0, misses = 0, evictions = 0;
    for (int i = 0; i < count; ++i) routes[i] = -1;
    for (int s = 0; s < slots; ++s) if (ages[s] < 2147483647) ++ages[s];
    // Discover all resident hits first, so a later route hit is never evicted.
    for (int i = 0; i < count; ++i) {
        int found = -1;
        for (int s = 0; s < slots; ++s) if (tags[s] == ids[i]) { found = s; break; }
        if (found >= 0) { routes[i] = found; ages[found] = 0; ++hits; }
    }
    for (int i = 0; i < count; ++i) {
        if (routes[i] >= 0) continue;
        int earlier = -1;
        for (int j = 0; j < i; ++j) if (ids[j] == ids[i]) { earlier = j; break; }
        if (earlier >= 0) { routes[i] = routes[earlier]; ++hits; continue; }
        int chosen = -1;
        for (int s = 0; s < slots; ++s) if (ages[s] != 0 && tags[s] == -1) { chosen = s; break; }
        if (chosen < 0) {
            int oldest = -1;
            for (int s = 0; s < slots; ++s) if (ages[s] != 0 && (oldest < 0 || ages[s] > ages[oldest])) oldest = s;
            chosen = oldest;
        }
        // slots >= count guarantees an unprotected slot.
        if (tags[chosen] != -1) ++evictions;
        tags[chosen] = ids[i]; ages[chosen] = 0;
        routes[i] = ~chosen; ++misses;
    }
    stats[0] += hits; stats[1] += misses; stats[2] += evictions;
    stats[3] += misses * (unsigned long long)bytes;
}

extern "C" __global__ void eos_hot_fill(const unsigned char* bank, unsigned char* cache,
                                         const int* ids, const int* routes, int stride) {
    int i = blockIdx.y;
    size_t off = (size_t)blockIdx.x * 4096 + (size_t)threadIdx.x * 16;
    if (off + 16 > (size_t)stride || routes[i] >= 0) return;
    for (int j = 0; j < i; ++j) if (ids[j] == ids[i]) return;
    uint4 v = *reinterpret_cast<const uint4*>(bank + (size_t)ids[i] * stride + off);
    *reinterpret_cast<uint4*>(cache + (size_t)(~routes[i]) * stride + off) = v;
}

extern "C" __global__ void eos_hot_matvec(const unsigned char* bank, const float* x, float* out,
                                           const int* ids, const float* centroids, int is_tq3,
                                           int rows, int cols, int weight_stride, int input_stride, int misses) {
    int slot = blockIdx.y;
    int route = ids[slot];
    if ((route < 0) != (misses != 0)) return;
    int cache_slot = route < 0 ? ~route : route;
    const unsigned char* weight = bank + (size_t)cache_slot * weight_stride;
    expert_rows(weight, x, out, centroids, is_tq3, rows, cols, input_stride, slot);
}

// 1-barrier 128-point FWHT: 5 warp-shuffle stages + 1 __syncthreads() + 2x2 radix-4
// register butterfly across warps (cuts barriers from 3 -> 1 per round, bit-for-bit identical!).
static __device__ __forceinline__ float fwht128_warp_shuffle(float v, float* work, int lane) {
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, step);
        v = (lane & step) ? (other - v) : (v + other);
    }
    work[lane] = v;
    __syncthreads();
    const int b0 = lane & 31;
    const int q = lane >> 5;
    const float x0 = work[b0];
    const float x1 = work[b0 + 32];
    const float x2 = work[b0 + 64];
    const float x3 = work[b0 + 96];
    const float y0 = (q & 1) ? (x0 - x1) : (x0 + x1);
    const float y2 = (q & 1) ? (x2 - x3) : (x2 + x3);
    return (q & 2) ? (y0 - y2) : (y0 + y2);
}

extern "C" __global__ void eos_resident_expert_rotate(const float* __restrict__ input, float* __restrict__ output,
                                                    const int* __restrict__ permutation,
                                                    const float* __restrict__ signs1, const float* __restrict__ signs2,
                                                    int cols, int rounds) {
    __shared__ float work[128];
    __shared__ float rotated[128];
    int lane = threadIdx.x;
    int base = blockIdx.y * cols + blockIdx.x * 128;
    for (int round = 0; round < rounds; ++round) {
        int index = round * 128 + lane;
        int source = __ldg(permutation + index);
        float v = (round == 0 ? __ldg(input + base + source) : rotated[source]) * __ldg(signs1 + index);
        v = fwht128_warp_shuffle(v, work, lane);
        float out = v * (__ldg(signs2 + index) * 0.08838834764831845f);
        if (round + 1 == rounds) {
            output[base + source] = out;
        } else {
            rotated[source] = out;
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void store_rotated_packed_b(float* dst, const float* rotated, int lane) {
    if (lane < 32) {
        const int j = lane;
        const int k16 = j / 4;
        const int laneWithin = j % 4;
        const int k = 16 * k16 + 2 * laneWithin;
        const __half2 halfPairHi0 = __float22half2_rn(make_float2(rotated[k], rotated[k + 1]));
        const __half2 halfPairHi1 = __float22half2_rn(make_float2(rotated[k + 8], rotated[k + 9]));
        const float2 hi0 = __half22float2(halfPairHi0);
        const float2 hi1 = __half22float2(halfPairHi1);
        const __half2 halfPairLo0 = __float22half2_rn(make_float2(rotated[k] - hi0.x, rotated[k + 1] - hi0.y));
        const __half2 halfPairLo1 = __float22half2_rn(make_float2(rotated[k + 8] - hi1.x, rotated[k + 9] - hi1.y));
        uint4 packed;
        packed.x = reinterpret_cast<const unsigned int*>(&halfPairHi0)[0];
        packed.y = reinterpret_cast<const unsigned int*>(&halfPairHi1)[0];
        packed.z = reinterpret_cast<const unsigned int*>(&halfPairLo0)[0];
        packed.w = reinterpret_cast<const unsigned int*>(&halfPairLo1)[0];
        reinterpret_cast<uint4*>(dst)[j] = packed;
    }
}

extern "C" __global__ void eos_resident_expert_rotate_packed_b(const float* __restrict__ input, float* __restrict__ output,
                                                    const int* __restrict__ permutation,
                                                    const float* __restrict__ signs1, const float* __restrict__ signs2,
                                                    int cols, int rounds) {
    __shared__ float work[128];
    __shared__ float rotated[128];
    int lane = threadIdx.x;
    int base = blockIdx.y * cols + blockIdx.x * 128;
    for (int round = 0; round < rounds; ++round) {
        int index = round * 128 + lane;
        int source = __ldg(permutation + index);
        float v = (round == 0 ? __ldg(input + base + source) : rotated[source]) * __ldg(signs1 + index);
        v = fwht128_warp_shuffle(v, work, lane);
        float out = v * (__ldg(signs2 + index) * 0.08838834764831845f);
        if (round + 1 == rounds) {
            rotated[source] = out;
            __syncthreads();
            store_rotated_packed_b(output + base, rotated, lane);
        } else {
            rotated[source] = out;
            __syncthreads();
        }
    }
}

template <bool PackedB>
__device__ __forceinline__ void swiglu_rotate_body(const float* __restrict__ gate_up, float* __restrict__ output,
                                                     const int* __restrict__ permutation,
                                                     const float* __restrict__ signs1, const float* __restrict__ signs2,
                                                     int width, int rounds) {
    __shared__ float work[128];
    __shared__ float rotated[128];
    int lane = threadIdx.x;
    const float* expert = gate_up + (size_t)blockIdx.y * (2 * width);
    int groupOff = blockIdx.x * 128;
    float* dst = output + (size_t)blockIdx.y * width + groupOff;
    for (int round = 0; round < rounds; ++round) {
        int index = round * 128 + lane;
        int source = __ldg(permutation + index);
        float val;
        if (round == 0) {
            float g = __ldg(expert + groupOff + source);
            float u = __ldg(expert + width + groupOff + source);
            val = (g / (1.0f + __expf(-g))) * u;
        } else {
            val = rotated[source];
        }
        float v = fwht128_warp_shuffle(val * __ldg(signs1 + index), work, lane);
        float out = v * (__ldg(signs2 + index) * 0.08838834764831845f);
        if (round + 1 == rounds) {
            if constexpr (PackedB) {
                rotated[source] = out;
                __syncthreads();
                store_rotated_packed_b(dst, rotated, lane);
            } else {
                dst[source] = out;
            }
        } else {
            rotated[source] = out;
            __syncthreads();
        }
    }
}

// Fused SwiGLU + 128-element FWHT rotation: eliminates separate swiglu launch and HBM round-trip.
extern "C" __global__ void eos_routed_q4_swiglu_rotate(const float* __restrict__ gate_up, float* __restrict__ output,
                                                       const int* __restrict__ permutation,
                                                       const float* __restrict__ signs1, const float* __restrict__ signs2,
                                                       int width, int rounds) {
    swiglu_rotate_body<false>(gate_up, output, permutation, signs1, signs2, width, rounds);
}

extern "C" __global__ void eos_routed_q4_softcap_swiglu_rotate(const float* __restrict__ gate_up, float* __restrict__ output,
                                                       const int* __restrict__ permutation,
                                                       const float* __restrict__ signs1, const float* __restrict__ signs2,
                                                       int width, int rounds, float gate_cap, float up_cap) {
    __shared__ float work[128];
    __shared__ float rotated[128];
    int lane = threadIdx.x;
    const float* expert = gate_up + (size_t)blockIdx.y * (2 * width);
    int groupOff = blockIdx.x * 128;
    float* dst = output + (size_t)blockIdx.y * width + groupOff;
    for (int round = 0; round < rounds; ++round) {
        int index = round * 128 + lane;
        int source = __ldg(permutation + index);
        float val;
        if (round == 0) {
            float g = __ldg(expert + groupOff + source);
            float u = __ldg(expert + width + groupOff + source);
            val = softcap_val(g, gate_cap) * (1.0f / (1.0f + __expf(-g))) * softcap_val(u, up_cap);
        } else {
            val = rotated[source];
        }
        float v = fwht128_warp_shuffle(val * __ldg(signs1 + index), work, lane);
        float out = v * (__ldg(signs2 + index) * 0.08838834764831845f);
        if (round + 1 == rounds) {
            dst[source] = out;
        } else {
            rotated[source] = out;
            __syncthreads();
        }
    }
}

extern "C" __global__ void eos_routed_q4_swiglu_rotate_packed_b(const float* __restrict__ gate_up, float* __restrict__ output,
                                                       const int* __restrict__ permutation,
                                                       const float* __restrict__ signs1, const float* __restrict__ signs2,
                                                       int width, int rounds) {
    swiglu_rotate_body<true>(gate_up, output, permutation, signs1, signs2, width, rounds);
}

// 128-element FWHT rotation only (for fused Gate+Up+SwiGLU paths where SwiGLU already ran).
extern "C" __global__ void eos_routed_q4_rotate_only(const float* __restrict__ input, float* __restrict__ output,
                                                      const int* __restrict__ permutation,
                                                      const float* __restrict__ signs1, const float* __restrict__ signs2,
                                                      int width, int rounds) {
    __shared__ float work[128];
    __shared__ float rotated[128];
    int lane = threadIdx.x;
    int groupOff = blockIdx.x * 128;
    const float* src = input + (size_t)blockIdx.y * width + groupOff;
    float* dst = output + (size_t)blockIdx.y * width + groupOff;
    for (int round = 0; round < rounds; ++round) {
        int index = round * 128 + lane;
        int source = __ldg(permutation + index);
        float val = (round == 0) ? __ldg(src + source) : rotated[source];
        float v = fwht128_warp_shuffle(val * __ldg(signs1 + index), work, lane);
        float out = v * (__ldg(signs2 + index) * 0.08838834764831845f);
        if (round + 1 == rounds) {
            dst[source] = out;
        } else {
            rotated[source] = out;
            __syncthreads();
        }
    }
}
