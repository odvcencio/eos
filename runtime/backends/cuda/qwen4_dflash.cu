#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Eos Native Qwen4 DFlash2 Block-Diffusion Speculative Drafter Kernels
// Zero-stack, zero-spill sm_75+ / sm_80+ / sm_120 PTX module.
// ---------------------------------------------------------------------------

// Grid: ((hidden + 255) / 256, batch, 1), Block: (256, 1, 1)
// Copies target mixedBuf [batch, hidden] into interleaved tap buffer [batch, numTaps, hidden].
extern "C" __global__ void eos_qwen4_dflash_tap_copy(
        const float* __restrict__ src,
        float* __restrict__ dst,
        int hidden,
        int numTaps,
        int tapIdx,
        int batch) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (i >= hidden || tok >= batch) return;
    dst[(size_t)tok * ((size_t)numTaps * hidden) + (size_t)tapIdx * hidden + i] =
        src[(size_t)tok * hidden + i];
}

// Hazard-free in-place tap compaction along packedNodes (topological order guarantees src >= k).
extern "C" __global__ void eos_qwen4_dflash_tap_compact_path(
        float* __restrict__ tapBuf,
        unsigned long long packedNodes,
        int tapFloats,
        int committed) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= tapFloats) return;
    for (int k = 0; k < committed; ++k) {
        const int src = (int)((packedNodes >> (k * 8)) & 0xffULL);
        if (src != k) {
            tapBuf[(size_t)k * tapFloats + col] = tapBuf[(size_t)src * tapFloats + col];
        }
    }
}

// Grid: ((hidden + 255) / 256, blockSize, 1), Block: (256, 1, 1)
// Populates [anchor, mask, ..., mask] directly on GPU without CPU tiling or H2D mask upload per round.
extern "C" __global__ void eos_qwen4_dflash_fill_block(
        const float* __restrict__ anchor,
        const float* __restrict__ mask,
        float* __restrict__ xOut,
        int hidden,
        int blockSize) {
    const int t = blockIdx.y;
    if (t >= blockSize) return;
    const float* __restrict__ src = (t == 0) ? anchor : mask;
    if ((hidden & 3) == 0) {
        const int i4 = blockIdx.x * 256 + threadIdx.x;
        const int h4 = hidden >> 2;
        if (i4 >= h4) return;
        const float4 v = __ldg(reinterpret_cast<const float4*>(src) + i4);
        reinterpret_cast<float4*>(xOut + (size_t)t * hidden)[i4] = v;
        return;
    }
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= hidden) return;
    xOut[(size_t)t * hidden + i] = src[i];
}

// Warp-per-row BF16 matrix multiply: output[t, row] = sum_k weight[row, k] * input[t, k].
// Weight is row-major [rows, cols] uint16 BF16; input is [tokens, cols] float32.
// Grid: ((rows + 3) / 4, (tokens + TileN - 1) / TileN, 1), Block: (128, 1, 1).
template <int TileN, bool Exact>
static __device__ __forceinline__ void dflash_bf16_mm_impl(
        const unsigned short* __restrict__ weight,
        const float* __restrict__ input,
        float* __restrict__ output,
        int rows,
        int cols,
        int tokens) {
    const int lane = threadIdx.x & 31;
    const int row = 4 * blockIdx.x + (threadIdx.x >> 5);
    const int firstTok = blockIdx.y * TileN;
    if (row >= rows || firstTok >= tokens) return;
    const int valid = min(TileN, tokens - firstTok);

    const uint4* w8 = reinterpret_cast<const uint4*>(weight + (size_t)row * cols);
    const float4* x4 = reinterpret_cast<const float4*>(input + (size_t)firstTok * cols);
    const int cols8 = cols >> 3;
    const int stride4 = cols >> 2;

    float acc[TileN];
    #pragma unroll
    for (int t = 0; t < TileN; ++t) acc[t] = 0.0f;

    for (int i = lane; i < cols8; i += 32) {
        const uint4 v = __ldg(w8 + i);
        const float w0 = __uint_as_float(v.x << 16);
        const float w1 = __uint_as_float(v.x & 0xffff0000u);
        const float w2 = __uint_as_float(v.y << 16);
        const float w3 = __uint_as_float(v.y & 0xffff0000u);
        const float w4 = __uint_as_float(v.z << 16);
        const float w5 = __uint_as_float(v.z & 0xffff0000u);
        const float w6 = __uint_as_float(v.w << 16);
        const float w7 = __uint_as_float(v.w & 0xffff0000u);

        #pragma unroll
        for (int t = 0; t < TileN; ++t) {
            if (!Exact && t >= valid) break;
            const float4* xv = x4 + (size_t)t * stride4 + (2 * i);
            const float4 a = __ldg(xv);
            const float4 b = __ldg(xv + 1);
            float s = __fmaf_rn(a.x, w0, __fmul_rn(a.y, w1));
            s = __fmaf_rn(a.z, w2, s);
            s = __fmaf_rn(a.w, w3, s);
            s = __fmaf_rn(b.x, w4, s);
            s = __fmaf_rn(b.y, w5, s);
            s = __fmaf_rn(b.z, w6, s);
            s = __fmaf_rn(b.w, w7, s);
            acc[t] += s;
        }
    }

    #pragma unroll
    for (int t = 0; t < TileN; ++t) {
        if (!Exact && t >= valid) break;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], off);
        }
        if (lane == 0) {
            output[(size_t)(firstTok + t) * rows + row] = acc[t];
        }
    }
}

extern "C" __global__ void eos_qwen4_dflash_bf16_mm_b1(
        const unsigned short* __restrict__ weight,
        const float* __restrict__ input,
        float* __restrict__ output,
        int rows,
        int cols,
        int tokens) {
    dflash_bf16_mm_impl<1, true>(weight, input, output, rows, cols, tokens);
}

extern "C" __global__ void eos_qwen4_dflash_bf16_mm_b4(
        const unsigned short* __restrict__ weight,
        const float* __restrict__ input,
        float* __restrict__ output,
        int rows,
        int cols,
        int tokens) {
    if (blockIdx.y * 4 + 4 <= tokens) {
        dflash_bf16_mm_impl<4, true>(weight, input, output, rows, cols, tokens);
        return;
    }
    dflash_bf16_mm_impl<4, false>(weight, input, output, rows, cols, tokens);
}

extern "C" __global__ void eos_qwen4_dflash_bf16_mm_b8(
        const unsigned short* __restrict__ weight,
        const float* __restrict__ input,
        float* __restrict__ output,
        int rows,
        int cols,
        int tokens) {
    if (blockIdx.y * 8 + 8 <= tokens) {
        dflash_bf16_mm_impl<8, true>(weight, input, output, rows, cols, tokens);
        return;
    }
    dflash_bf16_mm_impl<8, false>(weight, input, output, rows, cols, tokens);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ unsigned short dflash_f32_to_bf16(float f) {
    unsigned short b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(f));
    return b;
}

static __device__ __forceinline__ float dflash_bf16_to_f32(unsigned short b) {
    return __uint_as_float((unsigned int)b << 16);
}

static __device__ __forceinline__ void dflash_split_bf16x2_pair(
        float f0, float f1, unsigned int& p0, unsigned int& p1) {
    const unsigned short a0 = dflash_f32_to_bf16(f0);
    const unsigned short a1 = dflash_f32_to_bf16(f0 - dflash_bf16_to_f32(a0));
    const unsigned short b0 = dflash_f32_to_bf16(f1);
    const unsigned short b1 = dflash_f32_to_bf16(f1 - dflash_bf16_to_f32(b0));
    p0 = (unsigned int)a0 | ((unsigned int)b0 << 16);
    p1 = (unsigned int)a1 | ((unsigned int)b1 << 16);
}

// 4-warp Split-K register-loaded m16n8k16 2-slice BF16 Tensor Core GEMM (16 rows x <=8 tokens per CTA).
// Zero inner-loop barriers, coalesced __ldg loads, ~15-bit activation precision (<1e-4 relDiff vs FP32).
static __device__ __forceinline__ void dflash_bf16_tc8_tile(
        const unsigned short* __restrict__ weight,
        const float* __restrict__ input,
        float* __restrict__ output,
        float4* smem,
        int firstRow,
        int rows,
        int cols,
        int tokens) {
    const int tokBase = blockIdx.y * 8;
    const int remTok = tokens - tokBase;
    if (remTok <= 0) return;
    const int tileTok = remTok < 8 ? remTok : 8;
    input += (size_t)tokBase * cols;
    output += (size_t)tokBase * rows;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int laneInGrp = lane & 3;
    const int r0 = firstRow + groupID;
    const int r1 = r0 + 8;
    const int kOff = laneInGrp * 2;
    const int t0 = laneInGrp * 2;
    const int t1 = t0 + 1;

    const bool validR0 = r0 < rows;
    const bool validR1 = r1 < rows;
    const bool validB = groupID < tileTok;
    const bool validT0 = t0 < tileTok;
    const bool validT1 = t1 < tileTok;

    const unsigned short* w0Base = validR0 ? (weight + (size_t)r0 * cols + kOff) : nullptr;
    const unsigned short* w1Base = validR1 ? (weight + (size_t)r1 * cols + kOff) : nullptr;
    const float* xBase = validB ? (input + (size_t)groupID * cols + kOff) : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k0 = warp * 16; k0 < cols; k0 += 64) {
        const unsigned int w0 = validR0 ? __ldg(reinterpret_cast<const unsigned int*>(w0Base + k0)) : 0u;
        const unsigned int w1 = validR1 ? __ldg(reinterpret_cast<const unsigned int*>(w1Base + k0)) : 0u;
        const unsigned int w2 = validR0 ? __ldg(reinterpret_cast<const unsigned int*>(w0Base + k0 + 8)) : 0u;
        const unsigned int w3 = validR1 ? __ldg(reinterpret_cast<const unsigned int*>(w1Base + k0 + 8)) : 0u;

        unsigned int b0a = 0u, b1a = 0u, b0b = 0u, b1b = 0u;
        if (validB) {
            const float2 xv0 = __ldg(reinterpret_cast<const float2*>(xBase + k0));
            const float2 xv1 = __ldg(reinterpret_cast<const float2*>(xBase + k0 + 8));
            dflash_split_bf16x2_pair(xv0.x, xv0.y, b0a, b1a);
            dflash_split_bf16x2_pair(xv1.x, xv1.y, b0b, b1b);
        }
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
            : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(b0a), "r"(b0b));
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
            : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(b1a), "r"(b1b));
    }

    if (warp > 0) {
        smem[(warp - 1) * 32 + lane] = make_float4(acc0, acc1, acc2, acc3);
    }
    __syncthreads();
    if (warp == 0) {
        const float4 s1 = smem[0 * 32 + lane];
        const float4 s2 = smem[1 * 32 + lane];
        const float4 s3 = smem[2 * 32 + lane];
        const float o0 = (acc0 + s2.x) + (s1.x + s3.x);
        const float o1 = (acc1 + s2.y) + (s1.y + s3.y);
        const float o2 = (acc2 + s2.z) + (s1.z + s3.z);
        const float o3 = (acc3 + s2.w) + (s1.w + s3.w);
        if (validR0) {
            if (validT0) output[(size_t)t0 * rows + r0] = o0;
            if (validT1) output[(size_t)t1 * rows + r0] = o1;
        }
        if (validR1) {
            if (validT0) output[(size_t)t0 * rows + r1] = o2;
            if (validT1) output[(size_t)t1 * rows + r1] = o3;
        }
    }
}
#endif

extern "C" __global__ __launch_bounds__(128, 8) void eos_qwen4_dflash_bf16_tc8(
        const unsigned short* __restrict__ weight,
        const float* __restrict__ input,
        float* __restrict__ output,
        int rows,
        int cols,
        int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) float4 smem[3 * 32];
    dflash_bf16_tc8_tile(weight, input, output, smem, blockIdx.x * 16, rows, cols, tokens);
#else
    const int baseRow = blockIdx.x * 16;
    const int lane = threadIdx.x & 31;
    const int tokBase = blockIdx.y * 8;
    const int valid = min(8, tokens - tokBase);
    if (valid <= 0) return;
    for (int sub = 0; sub < 4; ++sub) {
        const int row = baseRow + sub * 4 + (threadIdx.x >> 5);
        if (row >= rows) continue;
        const unsigned short* wRow = weight + (size_t)row * cols;
        float acc[8] = {};
        for (int c = lane; c < cols; c += 32) {
            const float w = __uint_as_float((unsigned int)wRow[c] << 16);
            for (int t = 0; t < valid; ++t) {
                acc[t] = __fmaf_rn(w, input[(size_t)(tokBase + t) * cols + c], acc[t]);
            }
        }
        for (int t = 0; t < valid; ++t) {
            for (int off = 16; off > 0; off >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], off);
            if (lane == 0) output[(size_t)(tokBase + t) * rows + row] = acc[t];
        }
    }
#endif
}

// Fused Q, K, V BF16 projection sharing the same input tensor in one CTA grid.
// Grid: (qBlocks + kBlocks + vBlocks, (tokens + 7) / 8, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void eos_qwen4_dflash_bf16_qkv_tc8(
        const unsigned short* __restrict__ qW,
        const unsigned short* __restrict__ kW,
        const unsigned short* __restrict__ vW,
        const float* __restrict__ input,
        float* __restrict__ qOut,
        float* __restrict__ kOut,
        float* __restrict__ vOut,
        int qRows,
        int kvRows,
        int cols,
        int tokens) {
    const int qBlocks = (qRows + 15) >> 4;
    const int kBlocks = (kvRows + 15) >> 4;
    int tile = blockIdx.x;
    const unsigned short* weight;
    float* output;
    int rows;
    if (tile < qBlocks) {
        weight = qW; output = qOut; rows = qRows;
    } else if ((tile -= qBlocks) < kBlocks) {
        weight = kW; output = kOut; rows = kvRows;
    } else {
        tile -= kBlocks;
        weight = vW; output = vOut; rows = kvRows;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) float4 smem[3 * 32];
    dflash_bf16_tc8_tile(weight, input, output, smem, tile * 16, rows, cols, tokens);
#else
    const int baseRow = tile * 16;
    const int lane = threadIdx.x & 31;
    const int tokBase = blockIdx.y * 8;
    const int valid = min(8, tokens - tokBase);
    if (valid <= 0) return;
    for (int sub = 0; sub < 4; ++sub) {
        const int row = baseRow + sub * 4 + (threadIdx.x >> 5);
        if (row >= rows) continue;
        const unsigned short* wRow = weight + (size_t)row * cols;
        float acc[8] = {};
        for (int c = lane; c < cols; c += 32) {
            const float w = __uint_as_float((unsigned int)wRow[c] << 16);
            for (int t = 0; t < valid; ++t) {
                acc[t] = __fmaf_rn(w, input[(size_t)(tokBase + t) * cols + c], acc[t]);
            }
        }
        for (int t = 0; t < valid; ++t) {
            for (int off = 16; off > 0; off >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], off);
            if (lane == 0) output[(size_t)(tokBase + t) * rows + row] = acc[t];
        }
    }
#endif
}

// Fused Gate + Up + SwiGLU BF16 projection reading input ONCE per K-step with zero upBuf traffic.
// Grid: ((inter + 15) / 16, (tokens + 7) / 8, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void eos_qwen4_dflash_bf16_gate_up_swiglu_tc8(
        const unsigned short* __restrict__ gateW,
        const unsigned short* __restrict__ upW,
        const float* __restrict__ input,
        float* __restrict__ out,
        int rows,
        int cols,
        int tokens) {
    const int firstRow = blockIdx.x * 16;
    const int tokBase = blockIdx.y * 8;
    const int remTok = tokens - tokBase;
    if (remTok <= 0) return;
    const int tileTok = remTok < 8 ? remTok : 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) float4 smem[6 * 32];
    input += (size_t)tokBase * cols;
    out += (size_t)tokBase * rows;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int laneInGrp = lane & 3;
    const int r0 = firstRow + groupID;
    const int r1 = r0 + 8;
    const int kOff = laneInGrp * 2;
    const int t0 = laneInGrp * 2;
    const int t1 = t0 + 1;

    const bool validR0 = r0 < rows;
    const bool validR1 = r1 < rows;
    const bool validB = groupID < tileTok;
    const bool validT0 = t0 < tileTok;
    const bool validT1 = t1 < tileTok;

    const unsigned short* g0Base = validR0 ? (gateW + (size_t)r0 * cols + kOff) : nullptr;
    const unsigned short* g1Base = validR1 ? (gateW + (size_t)r1 * cols + kOff) : nullptr;
    const unsigned short* u0Base = validR0 ? (upW + (size_t)r0 * cols + kOff) : nullptr;
    const unsigned short* u1Base = validR1 ? (upW + (size_t)r1 * cols + kOff) : nullptr;
    const float* xBase = validB ? (input + (size_t)groupID * cols + kOff) : nullptr;

    float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
    float ua0 = 0.0f, ua1 = 0.0f, ua2 = 0.0f, ua3 = 0.0f;
    for (int k0 = warp * 16; k0 < cols; k0 += 64) {
        unsigned int b0a = 0u, b1a = 0u, b0b = 0u, b1b = 0u;
        if (validB) {
            const float2 xv0 = __ldg(reinterpret_cast<const float2*>(xBase + k0));
            const float2 xv1 = __ldg(reinterpret_cast<const float2*>(xBase + k0 + 8));
            dflash_split_bf16x2_pair(xv0.x, xv0.y, b0a, b1a);
            dflash_split_bf16x2_pair(xv1.x, xv1.y, b0b, b1b);
        }
        const unsigned int gw0 = validR0 ? __ldg(reinterpret_cast<const unsigned int*>(g0Base + k0)) : 0u;
        const unsigned int gw1 = validR1 ? __ldg(reinterpret_cast<const unsigned int*>(g1Base + k0)) : 0u;
        const unsigned int gw2 = validR0 ? __ldg(reinterpret_cast<const unsigned int*>(g0Base + k0 + 8)) : 0u;
        const unsigned int gw3 = validR1 ? __ldg(reinterpret_cast<const unsigned int*>(g1Base + k0 + 8)) : 0u;
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(ga0), "+f"(ga1), "+f"(ga2), "+f"(ga3)
            : "r"(gw0), "r"(gw1), "r"(gw2), "r"(gw3), "r"(b0a), "r"(b0b));
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(ga0), "+f"(ga1), "+f"(ga2), "+f"(ga3)
            : "r"(gw0), "r"(gw1), "r"(gw2), "r"(gw3), "r"(b1a), "r"(b1b));

        const unsigned int uw0 = validR0 ? __ldg(reinterpret_cast<const unsigned int*>(u0Base + k0)) : 0u;
        const unsigned int uw1 = validR1 ? __ldg(reinterpret_cast<const unsigned int*>(u1Base + k0)) : 0u;
        const unsigned int uw2 = validR0 ? __ldg(reinterpret_cast<const unsigned int*>(u0Base + k0 + 8)) : 0u;
        const unsigned int uw3 = validR1 ? __ldg(reinterpret_cast<const unsigned int*>(u1Base + k0 + 8)) : 0u;
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(ua0), "+f"(ua1), "+f"(ua2), "+f"(ua3)
            : "r"(uw0), "r"(uw1), "r"(uw2), "r"(uw3), "r"(b0a), "r"(b0b));
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(ua0), "+f"(ua1), "+f"(ua2), "+f"(ua3)
            : "r"(uw0), "r"(uw1), "r"(uw2), "r"(uw3), "r"(b1a), "r"(b1b));
    }

    if (warp > 0) {
        smem[(warp - 1) * 32 + lane] = make_float4(ga0, ga1, ga2, ga3);
        smem[(warp + 2) * 32 + lane] = make_float4(ua0, ua1, ua2, ua3);
    }
    __syncthreads();
    if (warp == 0) {
        const float4 sg1 = smem[0 * 32 + lane];
        const float4 sg2 = smem[1 * 32 + lane];
        const float4 sg3 = smem[2 * 32 + lane];
        const float4 su1 = smem[3 * 32 + lane];
        const float4 su2 = smem[4 * 32 + lane];
        const float4 su3 = smem[5 * 32 + lane];
        const float g0 = (ga0 + sg2.x) + (sg1.x + sg3.x);
        const float g1 = (ga1 + sg2.y) + (sg1.y + sg3.y);
        const float g2 = (ga2 + sg2.z) + (sg1.z + sg3.z);
        const float g3 = (ga3 + sg2.w) + (sg1.w + sg3.w);
        const float u0 = (ua0 + su2.x) + (su1.x + su3.x);
        const float u1 = (ua1 + su2.y) + (su1.y + su3.y);
        const float u2 = (ua2 + su2.z) + (su1.z + su3.z);
        const float u3 = (ua3 + su2.w) + (su1.w + su3.w);
        if (validR0) {
            if (validT0) out[(size_t)t0 * rows + r0] = (g0 / (1.0f + expf(-g0))) * u0;
            if (validT1) out[(size_t)t1 * rows + r0] = (g1 / (1.0f + expf(-g1))) * u1;
        }
        if (validR1) {
            if (validT0) out[(size_t)t0 * rows + r1] = (g2 / (1.0f + expf(-g2))) * u2;
            if (validT1) out[(size_t)t1 * rows + r1] = (g3 / (1.0f + expf(-g3))) * u3;
        }
    }
#else
    const int lane = threadIdx.x & 31;
    for (int sub = 0; sub < 4; ++sub) {
        const int row = firstRow + sub * 4 + (threadIdx.x >> 5);
        if (row >= rows) continue;
        const unsigned short* gRow = gateW + (size_t)row * cols;
        const unsigned short* uRow = upW + (size_t)row * cols;
        float ga[8] = {}, ua[8] = {};
        for (int c = lane; c < cols; c += 32) {
            const float gw = __uint_as_float((unsigned int)gRow[c] << 16);
            const float uw = __uint_as_float((unsigned int)uRow[c] << 16);
            for (int t = 0; t < tileTok; ++t) {
                const float x = input[(size_t)(tokBase + t) * cols + c];
                ga[t] = __fmaf_rn(gw, x, ga[t]);
                ua[t] = __fmaf_rn(uw, x, ua[t]);
            }
        }
        for (int t = 0; t < tileTok; ++t) {
            for (int off = 16; off > 0; off >>= 1) {
                ga[t] += __shfl_xor_sync(0xffffffffu, ga[t], off);
                ua[t] += __shfl_xor_sync(0xffffffffu, ua[t], off);
            }
            if (lane == 0) {
                const float g = ga[t];
                out[(size_t)(tokBase + t) * rows + row] = (g / (1.0f + expf(-g))) * ua[t];
            }
        }
    }
#endif
}

// Warp-per-row group-64 symmetric Q4 matrix multiply.
// Weight layout: codes [rows, cols/2] uint8 nibbles (nib - 8), followed by scales [rows, cols/64] float32.
// Grid: ((rows + 3) / 4, (tokens + TileN - 1) / TileN, 1), Block: (128, 1, 1).
template <int TileN, bool Exact>
static __device__ __forceinline__ void dflash_q4_mm_impl(
        const unsigned char* __restrict__ weight,
        const float* __restrict__ input,
        float* __restrict__ output,
        int rows,
        int cols,
        int tokens) {
    const int lane = threadIdx.x & 31;
    const int row = 4 * blockIdx.x + (threadIdx.x >> 5);
    const int firstTok = blockIdx.y * TileN;
    if (row >= rows || firstTok >= tokens) return;
    const int valid = min(TileN, tokens - firstTok);

    const unsigned int* packed = reinterpret_cast<const unsigned int*>(weight) + (size_t)row * (cols / 8);
    const float* scales = reinterpret_cast<const float*>(weight + (size_t)rows * (cols / 2)) + (size_t)row * (cols / 64);
    const float4* x4 = reinterpret_cast<const float4*>(input + (size_t)firstTok * cols);
    const int cols8 = cols >> 3;
    const int stride4 = cols >> 2;

    float acc[TileN];
    #pragma unroll
    for (int t = 0; t < TileN; ++t) acc[t] = 0.0f;

    for (int i = lane; i < cols8; i += 32) {
        const unsigned int word = __ldg(packed + i);
        const float scale = __ldg(scales + (i >> 3));
        const float q0 = (float)((int)((word >> 0) & 15u) - 8);
        const float q1 = (float)((int)((word >> 4) & 15u) - 8);
        const float q2 = (float)((int)((word >> 8) & 15u) - 8);
        const float q3 = (float)((int)((word >> 12) & 15u) - 8);
        const float q4 = (float)((int)((word >> 16) & 15u) - 8);
        const float q5 = (float)((int)((word >> 20) & 15u) - 8);
        const float q6 = (float)((int)((word >> 24) & 15u) - 8);
        const float q7 = (float)((int)((word >> 28) & 15u) - 8);

        #pragma unroll
        for (int t = 0; t < TileN; ++t) {
            if (!Exact && t >= valid) break;
            const float4* xv = x4 + (size_t)t * stride4 + (2 * i);
            const float4 a = __ldg(xv);
            const float4 b = __ldg(xv + 1);
            float v = __fmaf_rn(a.x, q0, __fmul_rn(a.y, q1));
            v = __fmaf_rn(a.z, q2, v);
            v = __fmaf_rn(a.w, q3, v);
            v = __fmaf_rn(b.x, q4, v);
            v = __fmaf_rn(b.y, q5, v);
            v = __fmaf_rn(b.z, q6, v);
            v = __fmaf_rn(b.w, q7, v);
            acc[t] = __fmaf_rn(v, scale, acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < TileN; ++t) {
        if (!Exact && t >= valid) break;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], off);
        }
        if (lane == 0) {
            output[(size_t)(firstTok + t) * rows + row] = acc[t];
        }
    }
}

extern "C" __global__ void eos_qwen4_dflash_q4_mm_b8(
        const unsigned char* __restrict__ weight,
        const float* __restrict__ input,
        float* __restrict__ output,
        int rows,
        int cols,
        int tokens) {
    if (blockIdx.y * 8 + 8 <= tokens) {
        dflash_q4_mm_impl<8, true>(weight, input, output, rows, cols, tokens);
        return;
    }
    dflash_q4_mm_impl<8, false>(weight, input, output, rows, cols, tokens);
}

// Grid: (1, tokens, 1), Block: (256, 1, 1)
// Standard RMSNorm (no +1 offset), optionally fusing x += add in-place before normalizing into dst.
extern "C" __global__ void eos_qwen4_dflash_rmsnorm(
        float* __restrict__ x,
        const float* __restrict__ add,
        const float* __restrict__ weight,
        float* __restrict__ dst,
        int cols,
        int hasAdd,
        float eps) {
    const int tid = threadIdx.x;
    const int tok = blockIdx.y;
    const size_t base = (size_t)tok * cols;

    float sq = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        float v = x[base + i];
        if (hasAdd != 0) {
            v += add[base + i];
            x[base + i] = v;
        }
        sq = __fmaf_rn(v, v, sq);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }

    __shared__ float warpSq[8];
    if ((tid & 31) == 0) warpSq[tid >> 5] = sq;
    __syncthreads();

    __shared__ float invRms;
    if (tid == 0) {
        const float tot = (warpSq[0] + warpSq[1]) + (warpSq[2] + warpSq[3])
                        + (warpSq[4] + warpSq[5]) + (warpSq[6] + warpSq[7]);
        invRms = rsqrtf(tot / (float)cols + eps);
    }
    __syncthreads();

    const float sc = invRms;
    for (int i = tid; i < cols; i += 256) {
        dst[base + i] = (x[base + i] * sc) * weight[i];
    }
}

// Grid: ((hidden + 255) / 256, blockSize, 1), Block: (256, 1, 1)
// Two-tap grouped dynamic depthwise convolution over a DFlash2 draft block.
extern "C" __global__ void eos_qwen4_dflash_grouped_conv(
        const float* __restrict__ x,
        const float* __restrict__ delta,
        const float* __restrict__ baseKernel,
        float* __restrict__ out,
        int hidden,
        int blockSize,
        int taps,
        int groupSize,
        int side,
        int addResidual) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= hidden || t >= blockSize) return;
    const int numGroups = hidden / groupSize;
    const int g = d / groupSize;
    const int deltaBase = (t * 2 + side) * taps * numGroups;
    const int baseOff = side * taps * hidden;
    const float k0 = baseKernel[baseOff + d] + delta[deltaBase + g];
    float y = k0 * x[(size_t)t * hidden + d];
    if (taps > 1 && t >= 1) {
        const float k1 = baseKernel[baseOff + hidden + d] + delta[deltaBase + numGroups + g];
        y = __fmaf_rn(k1, x[(size_t)(t - 1) * hidden + d], y);
    }
    if (addResidual != 0) {
        out[(size_t)t * hidden + d] += y;
    } else {
        out[(size_t)t * hidden + d] = y;
    }
}

// Grid: (1, blockSize, 1), Block: (256, 1, 1)
// Fuses output grouped_conv(side=1, addResidual=1) into xRes + RMSNorm into dst in one pass!
extern "C" __global__ void eos_qwen4_dflash_conv_res_rmsnorm(
        const float* __restrict__ subOut,
        const float* __restrict__ convDelta,
        const float* __restrict__ baseKernel,
        float* __restrict__ xRes,
        const float* __restrict__ normWeight,
        float* __restrict__ dst,
        int hidden,
        int blockSize,
        int taps,
        int groupSize,
        float eps) {
    const int tid = threadIdx.x;
    const int tok = blockIdx.y;
    if (tok >= blockSize) return;
    const int numGroups = hidden / groupSize;
    const int deltaBase = (tok * 2 + 1) * taps * numGroups;
    const int baseOff = taps * hidden; // side == 1
    const size_t rowBase = (size_t)tok * hidden;

    __shared__ float shVals[2048];
    float sq = 0.0f;
    if (hidden <= 2048) {
        for (int d = tid; d < hidden; d += 256) {
            const int g = d / groupSize;
            const float k0 = baseKernel[baseOff + d] + convDelta[deltaBase + g];
            float y = k0 * subOut[rowBase + d];
            if (taps > 1 && tok >= 1) {
                const float k1 = baseKernel[baseOff + hidden + d] + convDelta[deltaBase + numGroups + g];
                y = __fmaf_rn(k1, subOut[(size_t)(tok - 1) * hidden + d], y);
            }
            const float v = xRes[rowBase + d] + y;
            xRes[rowBase + d] = v;
            sq = __fmaf_rn(v, v, sq);
            shVals[d] = v;
        }
    } else {
        for (int d = tid; d < hidden; d += 256) {
            const int g = d / groupSize;
            const float k0 = baseKernel[baseOff + d] + convDelta[deltaBase + g];
            float y = k0 * subOut[rowBase + d];
            if (taps > 1 && tok >= 1) {
                const float k1 = baseKernel[baseOff + hidden + d] + convDelta[deltaBase + numGroups + g];
                y = __fmaf_rn(k1, subOut[(size_t)(tok - 1) * hidden + d], y);
            }
            const float v = xRes[rowBase + d] + y;
            xRes[rowBase + d] = v;
            sq = __fmaf_rn(v, v, sq);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float warpSq[8];
    if ((tid & 31) == 0) warpSq[tid >> 5] = sq;
    __syncthreads();

    __shared__ float invRms;
    if (tid == 0) {
        const float tot = (warpSq[0] + warpSq[1]) + (warpSq[2] + warpSq[3])
                        + (warpSq[4] + warpSq[5]) + (warpSq[6] + warpSq[7]);
        invRms = rsqrtf(tot / (float)hidden + eps);
    }
    __syncthreads();

    const float sc = invRms;
    if (hidden <= 2048) {
        for (int d = tid; d < hidden; d += 256) {
            dst[rowBase + d] = (shVals[d] * sc) * normWeight[d];
        }
    } else {
        for (int d = tid; d < hidden; d += 256) {
            dst[rowBase + d] = (xRes[rowBase + d] * sc) * normWeight[d];
        }
    }
}

// Grid: (kvHeads, tokens, 1), Block: (128, 1, 1)
// Applies per-head RMSNorm + on-GPU full NeoX RoPE to context K and writes FP16 (K, V) into sliding ring KV.
extern "C" __global__ void eos_qwen4_dflash_kv_write_ctx(
        const float* __restrict__ kIn,
        const float* __restrict__ vIn,
        const float* __restrict__ kNorm,
        const float* __restrict__ invFreq,
        const int* __restrict__ ctrlPtr,
        int ctrlIdx,
        __half* __restrict__ ringKV,
        int kvHeads,
        int headDim,
        int ringCap,
        float eps) {
    const int tid = threadIdx.x;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int startPos = ctrlPtr[ctrlIdx];
    const int tokens = ctrlPtr[2];
    if (h >= kvHeads || t >= tokens) return;
    const int kvDim = kvHeads * headDim;
    const bool active = tid < headDim;
    const size_t inIdx = (size_t)t * kvDim + (size_t)h * headDim + tid;
    const float kv = active ? kIn[inIdx] : 0.0f;
    const float vv = active ? vIn[inIdx] : 0.0f;

    float sq = kv * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float warpSq[4];
    if ((tid & 31) == 0) warpSq[tid >> 5] = sq;
    __syncthreads();

    __shared__ float invRms;
    if (tid == 0) {
        const float tot = warpSq[0] + warpSq[1] + warpSq[2] + warpSq[3];
        invRms = rsqrtf(tot / (float)headDim + eps);
    }
    __syncthreads();

    __shared__ float shK[128];
    shK[tid] = active ? ((kv * invRms) * kNorm[tid]) : 0.0f;
    __syncthreads();

    if (!active) return;
    const int halfDim = headDim >> 1;
    const int i = (tid < halfDim) ? tid : (tid - halfDim);
    float s, c;
    __sincosf((float)(startPos + t) * invFreq[i], &s, &c);
    float kRot;
    if (tid < halfDim) {
        kRot = shK[tid] * c - shK[tid + halfDim] * s;
    } else {
        kRot = shK[tid] * c + shK[i] * s;
    }
    const int slot = (startPos + t) % ringCap;
    const size_t dstBase = (size_t)slot * kvDim + (size_t)h * headDim + tid;
    ringKV[dstBase] = __float2half_rn(kRot);
    ringKV[(size_t)ringCap * kvDim + dstBase] = __float2half_rn(vv);
}

// Grid: (numHeads + kvHeads, tokens, 1), Block: (128, 1, 1)
// In-place per-head Q/K RMSNorm + on-GPU full NeoX RoPE for a DFlash2 draft block.
extern "C" __global__ void eos_qwen4_dflash_qk_prep(
        float* __restrict__ qBuf,
        float* __restrict__ kBuf,
        const float* __restrict__ qNorm,
        const float* __restrict__ kNorm,
        const float* __restrict__ invFreq,
        const int* __restrict__ ctrlPtr,
        int numHeads,
        int kvHeads,
        int headDim,
        int tokens,
        float eps) {
    const int tid = threadIdx.x;
    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= tokens) return;
    const int startPos = ctrlPtr[0];
    const bool isQ = blk < numHeads;
    const int h = isQ ? blk : (blk - numHeads);
    const int stride = (isQ ? numHeads : kvHeads) * headDim;
    float* vec = (isQ ? qBuf : kBuf) + (size_t)t * stride + (size_t)h * headDim;
    const float* nw = isQ ? qNorm : kNorm;

    const bool active = tid < headDim;
    const float v = active ? vec[tid] : 0.0f;

    float sq = v * v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float warpSq[4];
    if ((tid & 31) == 0) warpSq[tid >> 5] = sq;
    __syncthreads();

    __shared__ float invRms;
    if (tid == 0) {
        const float tot = warpSq[0] + warpSq[1] + warpSq[2] + warpSq[3];
        invRms = rsqrtf(tot / (float)headDim + eps);
    }
    __syncthreads();

    __shared__ float shV[128];
    shV[tid] = active ? ((v * invRms) * nw[tid]) : 0.0f;
    __syncthreads();

    if (!active) return;
    const int halfDim = headDim >> 1;
    const int i = (tid < halfDim) ? tid : (tid - halfDim);
    float s, c;
    __sincosf((float)(startPos + t) * invFreq[i], &s, &c);
    if (tid < halfDim) {
        vec[tid] = shV[tid] * c - shV[tid + halfDim] * s;
    } else {
        vec[tid] = shV[tid] * c + shV[i] * s;
    }
}

// Grid: (numHeads, blockSize, 1), Block: (128, 1, 1) -> 4-warp Split-K per (qHead, tok)!
// Uses power-of-2 ring bitmask, base-2 exp2f with pre-scaled qv, and warp-parallel ring KV scan.
extern "C" __global__ void eos_qwen4_dflash_attend(
        const float* __restrict__ qBuf,
        const __half* __restrict__ ringKV,
        const float* __restrict__ kBlk,
        const float* __restrict__ vBlk,
        float* __restrict__ outBuf,
        const int* __restrict__ ctrlPtr,
        int numHeads,
        int kvHeads,
        int headDim,
        int window,
        int ringCap,
        int blockSize,
        int isCausal,
        float scale) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (qh >= numHeads || t >= blockSize) return;

    const int startPos = ctrlPtr[0];
    const int headsPerKV = numHeads / kvHeads;
    const int kh = qh / headsPerKV;
    const int qDim = numHeads * headDim;
    const int kvDim = kvHeads * headDim;
    const int d4 = headDim >> 2;
    const bool active = lane < d4;

    const float4* q4 = reinterpret_cast<const float4*>(qBuf + (size_t)t * qDim + (size_t)qh * headDim);
    const float scaleLog2 = scale * 1.4426950408889634f;
    float4 qv = active ? __ldg(q4 + lane) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    qv.x *= scaleLog2;
    qv.y *= scaleLog2;
    qv.z *= scaleLog2;
    qv.w *= scaleLog2;

    const int posQ = startPos + t;
    const int minPos = (posQ + 1 > window) ? (posQ + 1 - window) : 0;
    const int maxBlk = (isCausal != 0) ? t : (blockSize - 1);

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const size_t vPlaneOff = (size_t)ringCap * kvDim;
    const size_t headOff = (size_t)kh * headDim;

    int slot = (minPos + warp) % ringCap;
    for (int kPos = minPos + warp; kPos < startPos; kPos += 4) {
        const size_t rowOff = (size_t)slot * kvDim + headOff;
        float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            const uint2 kRaw = __ldg(reinterpret_cast<const uint2*>(ringKV + rowOff) + lane);
            const uint2 vRaw = __ldg(reinterpret_cast<const uint2*>(ringKV + vPlaneOff + rowOff) + lane);
            const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kRaw.x));
            const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kRaw.y));
            const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vRaw.x));
            const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vRaw.y));
            kv = make_float4(k01.x, k01.y, k23.x, k23.y);
            vv = make_float4(v01.x, v01.y, v23.x, v23.y);
        }
        float sc = __fmaf_rn(qv.x, kv.x, __fmul_rn(qv.y, kv.y));
        sc = __fmaf_rn(qv.z, kv.z, sc);
        sc = __fmaf_rn(qv.w, kv.w, sc);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sc += __shfl_xor_sync(0xffffffffu, sc, off);
        }
        const float mNew = fmaxf(m, sc);
        const float alpha = (m == -INFINITY) ? 0.0f : exp2f(m - mNew);
        const float w = exp2f(sc - mNew);
        l = __fmaf_rn(l, alpha, w);
        acc.x = __fmaf_rn(acc.x, alpha, w * vv.x);
        acc.y = __fmaf_rn(acc.y, alpha, w * vv.y);
        acc.z = __fmaf_rn(acc.z, alpha, w * vv.z);
        acc.w = __fmaf_rn(acc.w, alpha, w * vv.w);
        m = mNew;
        slot += 4;
        if (slot >= ringCap) slot -= ringCap;
    }

    if (warp == 0) {
        for (int j = 0; j <= maxBlk; ++j) {
            const size_t rowOff = (size_t)j * kvDim + headOff;
            const float4* k4 = reinterpret_cast<const float4*>(kBlk + rowOff);
            const float4* v4 = reinterpret_cast<const float4*>(vBlk + rowOff);
            const float4 kv = active ? __ldg(k4 + lane) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 vv = active ? __ldg(v4 + lane) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float sc = __fmaf_rn(qv.x, kv.x, __fmul_rn(qv.y, kv.y));
            sc = __fmaf_rn(qv.z, kv.z, sc);
            sc = __fmaf_rn(qv.w, kv.w, sc);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sc += __shfl_xor_sync(0xffffffffu, sc, off);
            }
            const float mNew = fmaxf(m, sc);
            const float alpha = (m == -INFINITY) ? 0.0f : exp2f(m - mNew);
            const float w = exp2f(sc - mNew);
            l = __fmaf_rn(l, alpha, w);
            acc.x = __fmaf_rn(acc.x, alpha, w * vv.x);
            acc.y = __fmaf_rn(acc.y, alpha, w * vv.y);
            acc.z = __fmaf_rn(acc.z, alpha, w * vv.z);
            acc.w = __fmaf_rn(acc.w, alpha, w * vv.w);
            m = mNew;
        }
    }

    __shared__ float shM[4];
    __shared__ float shL[4];
    __shared__ float4 shAcc[4][32];
    if (lane == 0) {
        shM[warp] = m;
        shL[warp] = l;
    }
    if (active) {
        shAcc[warp][lane] = acc;
    }
    __syncthreads();

    if (warp == 0 && active) {
        const float mMax = fmaxf(fmaxf(shM[0], shM[1]), fmaxf(shM[2], shM[3]));
        float totL = 0.0f;
        float4 totAcc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float lk = shL[k];
            if (lk > 0.0f) {
                const float sc = exp2f(shM[k] - mMax);
                const float4 ak = shAcc[k][lane];
                totL = __fmaf_rn(lk, sc, totL);
                totAcc.x = __fmaf_rn(ak.x, sc, totAcc.x);
                totAcc.y = __fmaf_rn(ak.y, sc, totAcc.y);
                totAcc.z = __fmaf_rn(ak.z, sc, totAcc.z);
                totAcc.w = __fmaf_rn(ak.w, sc, totAcc.w);
            }
        }
        const float invL = (totL > 0.0f) ? (1.0f / totL) : 0.0f;
        float4* o4 = reinterpret_cast<float4*>(outBuf + (size_t)t * qDim + (size_t)qh * headDim);
        o4[lane] = make_float4(totAcc.x * invL, totAcc.y * invL, totAcc.z * invL, totAcc.w * invL);
    }
}

// Grid: ((count + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void eos_qwen4_dflash_swiglu(
        const float* __restrict__ gate,
        const float* __restrict__ up,
        float* __restrict__ dst,
        int count) {
    const int gid = blockIdx.x * 256 + threadIdx.x;
    if (gid >= count) return;
    const float g = gate[gid];
    dst[gid] = (g / (1.0f + expf(-g))) * up[gid];
}

// Packs a subset [subRows] of Q4_0 rows from full VocabHead into contiguous Q4 layout
// (all codes [subRows, cols/2] followed by scales [subRows, cols/64]).
// Grid: (subRows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void eos_qwen4_vocab_pack_subset(
        const unsigned char* __restrict__ srcPacked,
        unsigned char* __restrict__ dstPacked,
        const int* __restrict__ rowMap,
        int subRows,
        int fullRows,
        int cols) {
    const int subRow = blockIdx.x;
    if (subRow >= subRows) return;
    const int srcRow = rowMap[subRow];
    if (srcRow < 0 || srcRow >= fullRows) return;
    const int tid = threadIdx.x;

    const int rowCodeBytes = cols >> 1;
    const int rowCodeWords = rowCodeBytes >> 2;
    const unsigned int* __restrict__ srcCodes = reinterpret_cast<const unsigned int*>(srcPacked + (size_t)srcRow * rowCodeBytes);
    unsigned int* __restrict__ dstCodes = reinterpret_cast<unsigned int*>(dstPacked + (size_t)subRow * rowCodeBytes);
    for (int i = tid; i < rowCodeWords; i += 256) {
        dstCodes[i] = srcCodes[i];
    }

    const int groups = cols >> 6;
    const float* __restrict__ srcScales = reinterpret_cast<const float*>(srcPacked + (size_t)fullRows * rowCodeBytes) + (size_t)srcRow * groups;
    float* __restrict__ dstScales = reinterpret_cast<float*>(dstPacked + (size_t)subRows * rowCodeBytes) + (size_t)subRow * groups;
    for (int g = tid; g < groups; g += 256) {
        dstScales[g] = srcScales[g];
    }
}

// Single-CTA GPU DFlash2 sequential greedy path selector + confidence early-exit
// over pinned UVA BF16 predecessor/successor codebooks.
// ctrlBuf layout: [3]=anchorToken (int32), [4]=minCumProb (f32 bits).
// topKOut layout: per slot stride = topKStrideWords uint32s; IDs at [0..topK-1], logits at [logitOffWords..].
// outTokens layout: [0]=actualCount (or -1 on non-finite vocab logit), [1..count]=selected global token IDs.
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void eos_qwen4_dflash_select_greedy(
        const unsigned int* __restrict__ ctrlBuf,
        const unsigned int* __restrict__ topKOut,
        const float* __restrict__ selProj,
        const unsigned short* __restrict__ predCodebook,
        const unsigned short* __restrict__ succCodebook,
        const int* __restrict__ shortVocabMap,
        int* __restrict__ outTokens,
        int vocabSize,
        int rank,
        int topK,
        int count,
        int topKStrideWords,
        int logitOffWords,
        int invalidWordOff,
        float outputMult) {
    __shared__ float shCtx[1024];
    __shared__ int shCandID[64];
    __shared__ float shCandLogit[64];
    __shared__ float shScores[64];
    __shared__ int shPrev;
    __shared__ int shStop;
    __shared__ float shCumProb;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k = topK <= 64 ? topK : 64;
    const float minCumProb = __uint_as_float(ctrlBuf[4]);

    if (tid == 0) {
        shPrev = (int)ctrlBuf[3];
        shStop = 0;
        shCumProb = 1.0f;
        outTokens[0] = 0;
    }
    __syncthreads();

    for (int slot = 0; slot < count; ++slot) {
        if (shStop) break;
        const int prev = shPrev;
        if (prev < 0 || prev >= vocabSize) {
            if (tid == 0) outTokens[0] = -2;
            return;
        }
        const unsigned int* slotOut = topKOut + (size_t)slot * topKStrideWords;
        if (tid == 0 && invalidWordOff >= 0) {
            if ((int)slotOut[invalidWordOff] != 0x7fffffff) {
                shStop = 1;
                outTokens[0] = -1;
            }
        }
        __syncthreads();
        if (shStop) return;

        // 1. Form context vector shCtx = predCodebook[prev, :] * selProj[slot, :]
        const unsigned short* predRow = predCodebook + (size_t)prev * rank;
        const float* hp = selProj + (size_t)slot * rank;
        for (int r = tid; r < rank && r < 1024; r += 256) {
            const float p = __uint_as_float((unsigned int)__ldg(predRow + r) << 16);
            shCtx[r] = p * __ldg(hp + r);
        }
        if (tid < k) {
            const int localID = (int)slotOut[tid];
            int gid = localID;
            if (shortVocabMap != nullptr && localID >= 0) {
                gid = __ldg(shortVocabMap + localID);
            }
            shCandID[tid] = gid;
            shCandLogit[tid] = __uint_as_float(slotOut[logitOffWords + tid]);
        }
        __syncthreads();

        // 2. Score each top-K candidate across 8 warps (32 lanes along rank).
        for (int ci = warp; ci < k; ci += 8) {
            const int gid = shCandID[ci];
            float score = -INFINITY;
            if (gid >= 0 && gid < vocabSize) {
                const unsigned short* succRow = succCodebook + (size_t)gid * rank;
                float sum = 0.0f;
                for (int r = lane; r < rank && r < 1024; r += 32) {
                    const float s = __uint_as_float((unsigned int)__ldg(succRow + r) << 16);
                    sum = __fmaf_rn(shCtx[r], s, sum);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum += __shfl_xor_sync(0xffffffffu, sum, off);
                }
                if (lane == 0) {
                    score = __fmaf_rn(shCandLogit[ci], outputMult, sum);
                }
            }
            if (lane == 0) {
                shScores[ci] = score;
            }
        }
        __syncthreads();

        // 3. Pick argmax candidate and apply exact confidence early-exit rule.
        if (tid == 0) {
            int bestIdx = 0;
            float bestScore = -INFINITY;
            for (int ci = 0; ci < k; ++ci) {
                const float sc = shScores[ci];
                if (sc > bestScore) {
                    bestScore = sc;
                    bestIdx = ci;
                }
            }
            const int chosen = shCandID[bestIdx];
            outTokens[1 + slot] = chosen;
            outTokens[0] = slot + 1;
            shPrev = chosen;
            if (minCumProb > 0.0f && isfinite(bestScore)) {
                float sumExp = 0.0f;
                for (int ci = 0; ci < k; ++ci) {
                    const float sc = shScores[ci];
                    if (isfinite(sc)) {
                        sumExp += expf(sc - bestScore);
                    }
                }
                if (sumExp > 0.0f) {
                    const float cp = shCumProb * (1.0f / sumExp);
                    shCumProb = cp;
                    if (slot >= 2 && cp < minCumProb) {
                        shStop = 1;
                    }
                }
            }
        }
        __syncthreads();
    }
}
