//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"runtime"
	"unsafe"
)

// waveZB128CUDASource contains:
//   Z1) BK=128 weight-reusing 64x64x128 NVFP4 Tensor Core GEMM + fused Gate+Up+SwiGLU
//       using transposed [kb][row] scales (100% coalesced 128 B scale reads!) and
//       proven zero-bank-conflict A0/A1/B0/B1 XOR-swizzled sub-arrays (half the CTA barriers!).
//   Z2) uint4 (16 B) vectorized lm_head greedy argmax stage 1 kernel (halves global load
//       instructions across 202,048 vocab rows!).
const waveZB128CUDASource = `
__device__ __forceinline__ unsigned int wz_smem_u32(const void* ptr) {
    return static_cast<unsigned int>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void wz_cp_async_16(void* smemDst, const void* gmemSrc, int srcSize) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned int dst = wz_smem_u32(smemDst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(gmemSrc), "r"(srcSize));
#else
    if (srcSize == 16) *reinterpret_cast<uint4*>(smemDst) = *reinterpret_cast<const uint4*>(gmemSrc);
    else *reinterpret_cast<uint4*>(smemDst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void wz_cp_async_4(void* smemDst, const void* gmemSrc, int srcSize) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned int dst = wz_smem_u32(smemDst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(gmemSrc), "r"(srcSize));
#else
    if (srcSize == 4) *reinterpret_cast<unsigned int*>(smemDst) = *reinterpret_cast<const unsigned int*>(gmemSrc);
    else *reinterpret_cast<unsigned int*>(smemDst) = 0u;
#endif
}

__device__ __forceinline__ void wz_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void wz_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void wz_mma_m16n8k64(
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sa, unsigned int sb,
    float& d0, float& d1, float& d2, float& d3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
#endif
}

__device__ __forceinline__ int wz_sw(int row, int word) { return word ^ (row & 4); }

struct __align__(16) Stage128 {
    unsigned int A0[64][8]; // K=0..63
    unsigned int A1[64][8]; // K=64..127
    unsigned int B0[64][8];
    unsigned int B1[64][8];
    unsigned int SA0[64];
    unsigned int SA1[64];
    unsigned int SB0[64];
    unsigned int SB1[64];
}; // 9216 bytes/stage -> 3 stages = 27,648 B

__device__ __forceinline__ void wz_load_stage128_transposed(
    Stage128& st,
    const unsigned char* __restrict__ wCodes,
    const unsigned int* __restrict__ wScalesT, // [cols/64, rows] coalesced!
    const unsigned char* __restrict__ xCodes,
    const unsigned char* __restrict__ xScales,
    int mBase, int nBase, int kb2, int rows, int tokens, int cols
) {
    int tid = threadIdx.x;
    int local = tid & 127;
    int row = local >> 1;      // 0..63
    int half = local & 1;      // 0..1
    int shHalf = half ^ ((row >> 2) & 1);
    int codeStride = cols >> 1;
    int scaleStride = cols >> 4;
    int kb0 = kb2 << 1;
    int kb1 = kb0 + 1;
    int cOff0 = (kb0 << 5) + (half << 4);
    int cOff1 = (kb1 << 5) + (half << 4);

    if (tid < 128) {
        int gr = mBase + row;
        bool valid = (gr < rows);
        const unsigned char* s0 = valid ? (wCodes + (size_t)gr * codeStride + cOff0) : wCodes;
        const unsigned char* s1 = valid ? (wCodes + (size_t)gr * codeStride + cOff1) : wCodes;
        wz_cp_async_16(&st.A0[row][shHalf << 2], s0, valid ? 16 : 0);
        wz_cp_async_16(&st.A1[row][shHalf << 2], s1, valid ? 16 : 0);
        if (half == 0) {
            // Coalesced [kb][row] read!
            const unsigned int* ts0 = valid ? (wScalesT + (size_t)kb0 * rows + gr) : wScalesT;
            const unsigned int* ts1 = valid ? (wScalesT + (size_t)kb1 * rows + gr) : wScalesT;
            wz_cp_async_4(&st.SA0[row], ts0, valid ? 4 : 0);
            wz_cp_async_4(&st.SA1[row], ts1, valid ? 4 : 0);
        }
    } else {
        int gt = nBase + row;
        bool valid = (gt < tokens);
        const unsigned char* s0 = valid ? (xCodes + (size_t)gt * codeStride + cOff0) : xCodes;
        const unsigned char* s1 = valid ? (xCodes + (size_t)gt * codeStride + cOff1) : xCodes;
        wz_cp_async_16(&st.B0[row][shHalf << 2], s0, valid ? 16 : 0);
        wz_cp_async_16(&st.B1[row][shHalf << 2], s1, valid ? 16 : 0);
        if (half == 0) {
            const unsigned char* xs0 = valid ? (xScales + (size_t)gt * scaleStride + (kb0 << 2)) : xScales;
            const unsigned char* xs1 = valid ? (xScales + (size_t)gt * scaleStride + (kb1 << 2)) : xScales;
            wz_cp_async_4(&st.SB0[row], xs0, valid ? 4 : 0);
            wz_cp_async_4(&st.SB1[row], xs1, valid ? 4 : 0);
        }
    }
}

__device__ __forceinline__ void wz_compute_half64(
    const unsigned int A[64][8],
    const unsigned int B[64][8],
    const unsigned int SA[64],
    const unsigned int SB[64],
    int wm, int wn, int lane,
    float& c00_0, float& c00_1, float& c00_2, float& c00_3,
    float& c01_0, float& c01_1, float& c01_2, float& c01_3,
    float& c10_0, float& c10_1, float& c10_2, float& c10_3,
    float& c11_0, float& c11_1, float& c11_2, float& c11_3
) {
    int g = lane >> 2;
    int t = lane & 3;
    int m0 = wm * 32, m1 = m0 + 16;
    int n0 = wn * 16, n1 = n0 + 8;
    int mr0a = m0 + g, mr0b = m0 + g + 8;
    int mr1a = m1 + g, mr1b = m1 + g + 8;
    int nr0 = n0 + g, nr1 = n1 + g;

    unsigned int a0_0 = A[mr0a][wz_sw(mr0a, t)];
    unsigned int a0_1 = A[mr0b][wz_sw(mr0b, t)];
    unsigned int a0_2 = A[mr0a][wz_sw(mr0a, t + 4)];
    unsigned int a0_3 = A[mr0b][wz_sw(mr0b, t + 4)];
    unsigned int sa0 = (t == 0) ? SA[mr0a] : ((t == 1) ? SA[mr0b] : 0u);

    unsigned int a1_0 = A[mr1a][wz_sw(mr1a, t)];
    unsigned int a1_1 = A[mr1b][wz_sw(mr1b, t)];
    unsigned int a1_2 = A[mr1a][wz_sw(mr1a, t + 4)];
    unsigned int a1_3 = A[mr1b][wz_sw(mr1b, t + 4)];
    unsigned int sa1 = (t == 0) ? SA[mr1a] : ((t == 1) ? SA[mr1b] : 0u);

    unsigned int b0_0 = B[nr0][wz_sw(nr0, t)];
    unsigned int b0_1 = B[nr0][wz_sw(nr0, t + 4)];
    unsigned int sb0 = (t == 0) ? SB[nr0] : 0u;

    unsigned int b1_0 = B[nr1][wz_sw(nr1, t)];
    unsigned int b1_1 = B[nr1][wz_sw(nr1, t + 4)];
    unsigned int sb1 = (t == 0) ? SB[nr1] : 0u;

    wz_mma_m16n8k64(a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sa0, sb0, c00_0, c00_1, c00_2, c00_3);
    wz_mma_m16n8k64(a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sa0, sb1, c01_0, c01_1, c01_2, c01_3);
    wz_mma_m16n8k64(a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sa1, sb0, c10_0, c10_1, c10_2, c10_3);
    wz_mma_m16n8k64(a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sa1, sb1, c11_0, c11_1, c11_2, c11_3);
}

// Z1a) 64x64x128 weight-reusing GEMM with transposed [kb][row] scales (2x less barriers!).
// Requires cols % 128 == 0. Grid: ((rows+63)/64, (tokens+63)/64), Block: 256.
extern "C" __global__ __launch_bounds__(256, 2) void glimmer_nvfp4_gemm_b64_bk128(
    const unsigned char* __restrict__ wCodes,
    const unsigned int* __restrict__ wScalesT,
    float wGlobalScale,
    const unsigned char* __restrict__ xCodes,
    const unsigned char* __restrict__ xScales,
    const float* __restrict__ xGlobalScale,
    float* __restrict__ output,
    int rows, int cols, int tokens
) {
    __shared__ Stage128 stages[3];
    int mBase = blockIdx.x * 64;
    int nBase = blockIdx.y * 64;
    if (mBase >= rows || nBase >= tokens) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = warp >> 2;
    int wn = warp & 3;
    int kBlocks2 = cols >> 7;

    float c00_0 = 0.0f, c00_1 = 0.0f, c00_2 = 0.0f, c00_3 = 0.0f;
    float c01_0 = 0.0f, c01_1 = 0.0f, c01_2 = 0.0f, c01_3 = 0.0f;
    float c10_0 = 0.0f, c10_1 = 0.0f, c10_2 = 0.0f, c10_3 = 0.0f;
    float c11_0 = 0.0f, c11_1 = 0.0f, c11_2 = 0.0f, c11_3 = 0.0f;

    wz_load_stage128_transposed(stages[0], wCodes, wScalesT, xCodes, xScales, mBase, nBase, 0, rows, tokens, cols);
    wz_cp_async_commit();

    #pragma unroll 1
    for (int kb2 = 0; kb2 < kBlocks2; ++kb2) {
        if (kb2 + 1 < kBlocks2) {
            wz_load_stage128_transposed(stages[(kb2 + 1) % 3], wCodes, wScalesT, xCodes, xScales, mBase, nBase, kb2 + 1, rows, tokens, cols);
            wz_cp_async_commit();
            wz_cp_async_wait<1>();
        } else {
            wz_cp_async_wait<0>();
        }
        __syncthreads();
        const Stage128& st = stages[kb2 % 3];
        wz_compute_half64(st.A0, st.B0, st.SA0, st.SB0, wm, wn, lane,
            c00_0, c00_1, c00_2, c00_3, c01_0, c01_1, c01_2, c01_3,
            c10_0, c10_1, c10_2, c10_3, c11_0, c11_1, c11_2, c11_3);
        wz_compute_half64(st.A1, st.B1, st.SA1, st.SB1, wm, wn, lane,
            c00_0, c00_1, c00_2, c00_3, c01_0, c01_1, c01_2, c01_3,
            c10_0, c10_1, c10_2, c10_3, c11_0, c11_1, c11_2, c11_3);
    }

    int g = lane >> 2;
    int t = lane & 3;
    int r0 = mBase + wm * 32 + g;
    int r1 = mBase + wm * 32 + 16 + g;
    int t0 = nBase + wn * 16 + t * 2;
    int t1 = t0 + 8;
    auto store = [&](int rr, int tt, float d0, float d1, float d2, float d3) {
        int rb = rr + 8, tb = tt + 1;
        if (tt < tokens) {
            float s0 = wGlobalScale * xGlobalScale[tt];
            if (rr < rows) output[(size_t)tt * rows + rr] = d0 * s0;
            if (rb < rows) output[(size_t)tt * rows + rb] = d2 * s0;
        }
        if (tb < tokens) {
            float s1 = wGlobalScale * xGlobalScale[tb];
            if (rr < rows) output[(size_t)tb * rows + rr] = d1 * s1;
            if (rb < rows) output[(size_t)tb * rows + rb] = d3 * s1;
        }
    };
    store(r0, t0, c00_0, c00_1, c00_2, c00_3);
    store(r0, t1, c01_0, c01_1, c01_2, c01_3);
    store(r1, t0, c10_0, c10_1, c10_2, c10_3);
    store(r1, t1, c11_0, c11_1, c11_2, c11_3);
}

// Z1b) 64x64x128 Down+Coeff epilogue GEMM with transposed [kb][row] scales.
extern "C" __global__ __launch_bounds__(256, 2) void glimmer_nvfp4_down_add_b64_bk128(
    const unsigned char* __restrict__ wCodes,
    const unsigned int* __restrict__ wScalesT,
    float wGlobalScale,
    const unsigned char* __restrict__ xCodes,
    const unsigned char* __restrict__ xScales,
    const float* __restrict__ xGlobalScale,
    const float* __restrict__ coeff,
    float* __restrict__ output,
    int rows, int cols, int tokens, int overwrite
) {
    __shared__ Stage128 stages[3];
    int mBase = blockIdx.x * 64;
    int nBase = blockIdx.y * 64;
    if (mBase >= rows || nBase >= tokens) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = warp >> 2;
    int wn = warp & 3;
    int kBlocks2 = cols >> 7;

    float c00_0 = 0.0f, c00_1 = 0.0f, c00_2 = 0.0f, c00_3 = 0.0f;
    float c01_0 = 0.0f, c01_1 = 0.0f, c01_2 = 0.0f, c01_3 = 0.0f;
    float c10_0 = 0.0f, c10_1 = 0.0f, c10_2 = 0.0f, c10_3 = 0.0f;
    float c11_0 = 0.0f, c11_1 = 0.0f, c11_2 = 0.0f, c11_3 = 0.0f;

    wz_load_stage128_transposed(stages[0], wCodes, wScalesT, xCodes, xScales, mBase, nBase, 0, rows, tokens, cols);
    wz_cp_async_commit();

    #pragma unroll 1
    for (int kb2 = 0; kb2 < kBlocks2; ++kb2) {
        if (kb2 + 1 < kBlocks2) {
            wz_load_stage128_transposed(stages[(kb2 + 1) % 3], wCodes, wScalesT, xCodes, xScales, mBase, nBase, kb2 + 1, rows, tokens, cols);
            wz_cp_async_commit();
            wz_cp_async_wait<1>();
        } else {
            wz_cp_async_wait<0>();
        }
        __syncthreads();
        const Stage128& st = stages[kb2 % 3];
        wz_compute_half64(st.A0, st.B0, st.SA0, st.SB0, wm, wn, lane,
            c00_0, c00_1, c00_2, c00_3, c01_0, c01_1, c01_2, c01_3,
            c10_0, c10_1, c10_2, c10_3, c11_0, c11_1, c11_2, c11_3);
        wz_compute_half64(st.A1, st.B1, st.SA1, st.SB1, wm, wn, lane,
            c00_0, c00_1, c00_2, c00_3, c01_0, c01_1, c01_2, c01_3,
            c10_0, c10_1, c10_2, c10_3, c11_0, c11_1, c11_2, c11_3);
    }

    int g = lane >> 2;
    int t = lane & 3;
    int r0 = mBase + wm * 32 + g;
    int r1 = mBase + wm * 32 + 16 + g;
    int t0 = nBase + wn * 16 + t * 2;
    int t1 = t0 + 8;
    auto store = [&](int rr, int tt, float d0, float d1, float d2, float d3) {
        int rb = rr + 8, tb = tt + 1;
        if (tt < tokens) {
            float s0 = wGlobalScale * xGlobalScale[tt] * coeff[tt];
            if (rr < rows) { if (overwrite) output[(size_t)tt * rows + rr] = d0 * s0; else output[(size_t)tt * rows + rr] += d0 * s0; }
            if (rb < rows) { if (overwrite) output[(size_t)tt * rows + rb] = d2 * s0; else output[(size_t)tt * rows + rb] += d2 * s0; }
        }
        if (tb < tokens) {
            float s1 = wGlobalScale * xGlobalScale[tb] * coeff[tb];
            if (rr < rows) { if (overwrite) output[(size_t)tb * rows + rr] = d1 * s1; else output[(size_t)tb * rows + rr] += d1 * s1; }
            if (rb < rows) { if (overwrite) output[(size_t)tb * rows + rb] = d3 * s1; else output[(size_t)tb * rows + rb] += d3 * s1; }
        }
    };
    store(r0, t0, c00_0, c00_1, c00_2, c00_3);
    store(r0, t1, c01_0, c01_1, c01_2, c01_3);
    store(r1, t0, c10_0, c10_1, c10_2, c10_3);
    store(r1, t1, c11_0, c11_1, c11_2, c11_3);
}

// Z1c) Fused Gate + Up + SwiGLU 32x64x128 with transposed [kb][row] scales.
extern "C" __global__ __launch_bounds__(256, 2) void glimmer_nvfp4_gate_up_swiglu_b64_bk128(
    const unsigned char* __restrict__ gCodes, const unsigned int* __restrict__ gScalesT, float gGlobal,
    const unsigned char* __restrict__ uCodes, const unsigned int* __restrict__ uScalesT, float uGlobal,
    const unsigned char* __restrict__ xCodes, const unsigned char* __restrict__ xScales, const float* __restrict__ xGlobal,
    float* __restrict__ out,
    int inter, int cols, int tokens
) {
    __shared__ Stage128 stages[3];
    int mBase = blockIdx.x * 32;
    int nBase = blockIdx.y * 64;
    if (mBase >= inter || nBase >= tokens) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm = warp >> 2;
    int wn = warp & 3;
    int kBlocks2 = cols >> 7;
    int codeStride = cols >> 1;
    int scaleStride = cols >> 4;

    auto loadStage = [&](Stage128& st, int kb2) {
        int local = tid & 127;
        int row = local >> 1;
        int half = local & 1;
        int shHalf = half ^ ((row >> 2) & 1);
        int kb0 = kb2 << 1;
        int kb1 = kb0 + 1;
        int cOff0 = (kb0 << 5) + (half << 4);
        int cOff1 = (kb1 << 5) + (half << 4);
        if (tid < 64) {
            int gr = mBase + row;
            bool valid = (gr < inter);
            wz_cp_async_16(&st.A0[row][shHalf << 2], valid ? (gCodes + (size_t)gr * codeStride + cOff0) : gCodes, valid ? 16 : 0);
            wz_cp_async_16(&st.A1[row][shHalf << 2], valid ? (gCodes + (size_t)gr * codeStride + cOff1) : gCodes, valid ? 16 : 0);
            if (half == 0) {
                wz_cp_async_4(&st.SA0[row], valid ? (gScalesT + (size_t)kb0 * inter + gr) : gScalesT, valid ? 4 : 0);
                wz_cp_async_4(&st.SA1[row], valid ? (gScalesT + (size_t)kb1 * inter + gr) : gScalesT, valid ? 4 : 0);
            }
        } else if (tid < 128) {
            int ur = row - 32;
            int gr = mBase + ur;
            bool valid = (gr < inter);
            wz_cp_async_16(&st.A0[row][shHalf << 2], valid ? (uCodes + (size_t)gr * codeStride + cOff0) : uCodes, valid ? 16 : 0);
            wz_cp_async_16(&st.A1[row][shHalf << 2], valid ? (uCodes + (size_t)gr * codeStride + cOff1) : uCodes, valid ? 16 : 0);
            if (half == 0) {
                wz_cp_async_4(&st.SA0[row], valid ? (uScalesT + (size_t)kb0 * inter + gr) : uScalesT, valid ? 4 : 0);
                wz_cp_async_4(&st.SA1[row], valid ? (uScalesT + (size_t)kb1 * inter + gr) : uScalesT, valid ? 4 : 0);
            }
        } else {
            int gt = nBase + row;
            bool valid = (gt < tokens);
            wz_cp_async_16(&st.B0[row][shHalf << 2], valid ? (xCodes + (size_t)gt * codeStride + cOff0) : xCodes, valid ? 16 : 0);
            wz_cp_async_16(&st.B1[row][shHalf << 2], valid ? (xCodes + (size_t)gt * codeStride + cOff1) : xCodes, valid ? 16 : 0);
            if (half == 0) {
                wz_cp_async_4(&st.SB0[row], valid ? (xScales + (size_t)gt * scaleStride + (kb0 << 2)) : xScales, valid ? 4 : 0);
                wz_cp_async_4(&st.SB1[row], valid ? (xScales + (size_t)gt * scaleStride + (kb1 << 2)) : xScales, valid ? 4 : 0);
            }
        }
    };

    float g00_0 = 0.0f, g00_1 = 0.0f, g00_2 = 0.0f, g00_3 = 0.0f;
    float g01_0 = 0.0f, g01_1 = 0.0f, g01_2 = 0.0f, g01_3 = 0.0f;
    float u00_0 = 0.0f, u00_1 = 0.0f, u00_2 = 0.0f, u00_3 = 0.0f;
    float u01_0 = 0.0f, u01_1 = 0.0f, u01_2 = 0.0f, u01_3 = 0.0f;

    loadStage(stages[0], 0);
    wz_cp_async_commit();

    auto stepHalf = [&](const unsigned int A[64][8], const unsigned int B[64][8], const unsigned int SA[64], const unsigned int SB[64]) {
        int gr_id = lane >> 2;
        int t = lane & 3;
        int mrG0 = wm * 16 + gr_id, mrG1 = mrG0 + 8;
        int mrU0 = 32 + wm * 16 + gr_id, mrU1 = mrU0 + 8;
        int nr0 = wn * 16 + gr_id, nr1 = nr0 + 8;
        unsigned int ag0 = A[mrG0][wz_sw(mrG0, t)], ag1 = A[mrG1][wz_sw(mrG1, t)];
        unsigned int ag2 = A[mrG0][wz_sw(mrG0, t + 4)], ag3 = A[mrG1][wz_sw(mrG1, t + 4)];
        unsigned int sag = (t == 0) ? SA[mrG0] : ((t == 1) ? SA[mrG1] : 0u);
        unsigned int au0 = A[mrU0][wz_sw(mrU0, t)], au1 = A[mrU1][wz_sw(mrU1, t)];
        unsigned int au2 = A[mrU0][wz_sw(mrU0, t + 4)], au3 = A[mrU1][wz_sw(mrU1, t + 4)];
        unsigned int sau = (t == 0) ? SA[mrU0] : ((t == 1) ? SA[mrU1] : 0u);
        unsigned int b0_0 = B[nr0][wz_sw(nr0, t)], b0_1 = B[nr0][wz_sw(nr0, t + 4)];
        unsigned int sb0 = (t == 0) ? SB[nr0] : 0u;
        unsigned int b1_0 = B[nr1][wz_sw(nr1, t)], b1_1 = B[nr1][wz_sw(nr1, t + 4)];
        unsigned int sb1 = (t == 0) ? SB[nr1] : 0u;
        wz_mma_m16n8k64(ag0, ag1, ag2, ag3, b0_0, b0_1, sag, sb0, g00_0, g00_1, g00_2, g00_3);
        wz_mma_m16n8k64(ag0, ag1, ag2, ag3, b1_0, b1_1, sag, sb1, g01_0, g01_1, g01_2, g01_3);
        wz_mma_m16n8k64(au0, au1, au2, au3, b0_0, b0_1, sau, sb0, u00_0, u00_1, u00_2, u00_3);
        wz_mma_m16n8k64(au0, au1, au2, au3, b1_0, b1_1, sau, sb1, u01_0, u01_1, u01_2, u01_3);
    };

    #pragma unroll 1
    for (int kb2 = 0; kb2 < kBlocks2; ++kb2) {
        if (kb2 + 1 < kBlocks2) {
            loadStage(stages[(kb2 + 1) % 3], kb2 + 1);
            wz_cp_async_commit();
            wz_cp_async_wait<1>();
        } else {
            wz_cp_async_wait<0>();
        }
        __syncthreads();
        const Stage128& st = stages[kb2 % 3];
        stepHalf(st.A0, st.B0, st.SA0, st.SB0);
        stepHalf(st.A1, st.B1, st.SA1, st.SB1);
    }

    int gr_id = lane >> 2;
    int t = lane & 3;
    int r0 = mBase + wm * 16 + gr_id, r1 = r0 + 8;
    int t0 = nBase + wn * 16 + t * 2, t1 = t0 + 8;
    auto siluMulStore = [&](int tt, float g0, float g1, float g2, float g3, float u0, float u1, float u2, float u3) {
        int tb = tt + 1;
        if (tt < tokens) {
            float sg = gGlobal * xGlobal[tt], su = uGlobal * xGlobal[tt];
            if (r0 < inter) { float gv = g0 * sg; out[(size_t)tt * inter + r0] = (gv / (1.0f + __expf(-gv))) * (u0 * su); }
            if (r1 < inter) { float gv = g2 * sg; out[(size_t)tt * inter + r1] = (gv / (1.0f + __expf(-gv))) * (u2 * su); }
        }
        if (tb < tokens) {
            float sg = gGlobal * xGlobal[tb], su = uGlobal * xGlobal[tb];
            if (r0 < inter) { float gv = g1 * sg; out[(size_t)tb * inter + r0] = (gv / (1.0f + __expf(-gv))) * (u1 * su); }
            if (r1 < inter) { float gv = g3 * sg; out[(size_t)tb * inter + r1] = (gv / (1.0f + __expf(-gv))) * (u3 * su); }
        }
    };
    siluMulStore(t0, g00_0, g00_1, g00_2, g00_3, u00_0, u00_1, u00_2, u00_3);
    siluMulStore(t1, g01_0, g01_1, g01_2, g01_3, u01_0, u01_1, u01_2, u01_3);
}

__device__ __forceinline__ void wz_cp_async_8(void* smemDst, const void* gmemSrc, int srcSize) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned int dst = wz_smem_u32(smemDst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(dst), "l"(gmemSrc), "r"(srcSize));
#else
    if (srcSize == 8) *reinterpret_cast<uint2*>(smemDst) = *reinterpret_cast<const uint2*>(gmemSrc);
    else *reinterpret_cast<uint2*>(smemDst) = make_uint2(0u, 0u);
#endif
}

struct __align__(16) Stage128RM {
    unsigned int A0[64][8];
    unsigned int A1[64][8];
    unsigned int B0[64][8];
    unsigned int B1[64][8];
    uint2 SA[64];
    uint2 SB[64];
};

__device__ __forceinline__ void wz_load_stage128_rm(
    Stage128RM& st,
    const unsigned char* __restrict__ wCodes,
    const unsigned char* __restrict__ wScales,
    const unsigned char* __restrict__ xCodes,
    const unsigned char* __restrict__ xScales,
    int mBase, int nBase, int kb2, int rows, int tokens, int cols
) {
    int tid = threadIdx.x;
    int local = tid & 127;
    int row = local >> 1;
    int half = local & 1;
    int shHalf = half ^ ((row >> 2) & 1);
    int codeStride = cols >> 1;
    int scaleStride = cols >> 4;
    int kb0 = kb2 << 1;
    int kb1 = kb0 + 1;
    int cOff0 = (kb0 << 5) + (half << 4);
    int cOff1 = (kb1 << 5) + (half << 4);
    if (tid < 128) {
        int gr = mBase + row;
        bool valid = (gr < rows);
        wz_cp_async_16(&st.A0[row][shHalf << 2], valid ? (wCodes + (size_t)gr * codeStride + cOff0) : wCodes, valid ? 16 : 0);
        wz_cp_async_16(&st.A1[row][shHalf << 2], valid ? (wCodes + (size_t)gr * codeStride + cOff1) : wCodes, valid ? 16 : 0);
        if (half == 0) {
            wz_cp_async_8(&st.SA[row], valid ? (wScales + (size_t)gr * scaleStride + (kb0 << 2)) : wScales, valid ? 8 : 0);
        }
    } else {
        int gt = nBase + row;
        bool valid = (gt < tokens);
        wz_cp_async_16(&st.B0[row][shHalf << 2], valid ? (xCodes + (size_t)gt * codeStride + cOff0) : xCodes, valid ? 16 : 0);
        wz_cp_async_16(&st.B1[row][shHalf << 2], valid ? (xCodes + (size_t)gt * codeStride + cOff1) : xCodes, valid ? 16 : 0);
        if (half == 0) {
            wz_cp_async_8(&st.SB[row], valid ? (xScales + (size_t)gt * scaleStride + (kb0 << 2)) : xScales, valid ? 8 : 0);
        }
    }
}

__device__ __forceinline__ void wz_compute_half64_rm(
    const unsigned int A[64][8],
    const unsigned int B[64][8],
    const uint2 SA[64],
    const uint2 SB[64],
    int isSecond,
    int wm, int wn, int lane,
    float& c00_0, float& c00_1, float& c00_2, float& c00_3,
    float& c01_0, float& c01_1, float& c01_2, float& c01_3,
    float& c10_0, float& c10_1, float& c10_2, float& c10_3,
    float& c11_0, float& c11_1, float& c11_2, float& c11_3
) {
    int g = lane >> 2;
    int t = lane & 3;
    int m0 = wm * 32, m1 = m0 + 16;
    int n0 = wn * 16, n1 = n0 + 8;
    int mr0a = m0 + g, mr0b = m0 + g + 8;
    int mr1a = m1 + g, mr1b = m1 + g + 8;
    int nr0 = n0 + g, nr1 = n1 + g;

    unsigned int a0_0 = A[mr0a][wz_sw(mr0a, t)];
    unsigned int a0_1 = A[mr0b][wz_sw(mr0b, t)];
    unsigned int a0_2 = A[mr0a][wz_sw(mr0a, t + 4)];
    unsigned int a0_3 = A[mr0b][wz_sw(mr0b, t + 4)];
    unsigned int sa0 = (t == 0) ? (isSecond ? SA[mr0a].y : SA[mr0a].x) : ((t == 1) ? (isSecond ? SA[mr0b].y : SA[mr0b].x) : 0u);

    unsigned int a1_0 = A[mr1a][wz_sw(mr1a, t)];
    unsigned int a1_1 = A[mr1b][wz_sw(mr1b, t)];
    unsigned int a1_2 = A[mr1a][wz_sw(mr1a, t + 4)];
    unsigned int a1_3 = A[mr1b][wz_sw(mr1b, t + 4)];
    unsigned int sa1 = (t == 0) ? (isSecond ? SA[mr1a].y : SA[mr1a].x) : ((t == 1) ? (isSecond ? SA[mr1b].y : SA[mr1b].x) : 0u);

    unsigned int b0_0 = B[nr0][wz_sw(nr0, t)];
    unsigned int b0_1 = B[nr0][wz_sw(nr0, t + 4)];
    unsigned int sb0 = (t == 0) ? (isSecond ? SB[nr0].y : SB[nr0].x) : 0u;

    unsigned int b1_0 = B[nr1][wz_sw(nr1, t)];
    unsigned int b1_1 = B[nr1][wz_sw(nr1, t + 4)];
    unsigned int sb1 = (t == 0) ? (isSecond ? SB[nr1].y : SB[nr1].x) : 0u;

    wz_mma_m16n8k64(a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sa0, sb0, c00_0, c00_1, c00_2, c00_3);
    wz_mma_m16n8k64(a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sa0, sb1, c01_0, c01_1, c01_2, c01_3);
    wz_mma_m16n8k64(a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sa1, sb0, c10_0, c10_1, c10_2, c10_3);
    wz_mma_m16n8k64(a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sa1, sb1, c11_0, c11_1, c11_2, c11_3);
}

// Z1d) Zero-extra-VRAM row-major 64x64x128 GEMM (cp.async.ca.8, 1 barrier/K=128).
extern "C" __global__ __launch_bounds__(256, 2) void glimmer_nvfp4_gemm_b64_bk128_rm(
    const unsigned char* __restrict__ wCodes,
    const unsigned char* __restrict__ wScales,
    float wGlobalScale,
    const unsigned char* __restrict__ xCodes,
    const unsigned char* __restrict__ xScales,
    const float* __restrict__ xGlobalScale,
    float* __restrict__ output,
    int rows, int cols, int tokens
) {
    __shared__ Stage128RM stages[3];
    int mBase = blockIdx.x * 64;
    int nBase = blockIdx.y * 64;
    if (mBase >= rows || nBase >= tokens) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = warp >> 2;
    int wn = warp & 3;
    int kBlocks2 = cols >> 7;

    float c00_0 = 0.0f, c00_1 = 0.0f, c00_2 = 0.0f, c00_3 = 0.0f;
    float c01_0 = 0.0f, c01_1 = 0.0f, c01_2 = 0.0f, c01_3 = 0.0f;
    float c10_0 = 0.0f, c10_1 = 0.0f, c10_2 = 0.0f, c10_3 = 0.0f;
    float c11_0 = 0.0f, c11_1 = 0.0f, c11_2 = 0.0f, c11_3 = 0.0f;

    wz_load_stage128_rm(stages[0], wCodes, wScales, xCodes, xScales, mBase, nBase, 0, rows, tokens, cols);
    wz_cp_async_commit();

    #pragma unroll 1
    for (int kb2 = 0; kb2 < kBlocks2; ++kb2) {
        if (kb2 + 1 < kBlocks2) {
            wz_load_stage128_rm(stages[(kb2 + 1) % 3], wCodes, wScales, xCodes, xScales, mBase, nBase, kb2 + 1, rows, tokens, cols);
            wz_cp_async_commit();
            wz_cp_async_wait<1>();
        } else {
            wz_cp_async_wait<0>();
        }
        __syncthreads();
        const Stage128RM& st = stages[kb2 % 3];
        wz_compute_half64_rm(st.A0, st.B0, st.SA, st.SB, 0, wm, wn, lane,
            c00_0, c00_1, c00_2, c00_3, c01_0, c01_1, c01_2, c01_3,
            c10_0, c10_1, c10_2, c10_3, c11_0, c11_1, c11_2, c11_3);
        wz_compute_half64_rm(st.A1, st.B1, st.SA, st.SB, 1, wm, wn, lane,
            c00_0, c00_1, c00_2, c00_3, c01_0, c01_1, c01_2, c01_3,
            c10_0, c10_1, c10_2, c10_3, c11_0, c11_1, c11_2, c11_3);
    }

    int g = lane >> 2;
    int t = lane & 3;
    int r0 = mBase + wm * 32 + g;
    int r1 = mBase + wm * 32 + 16 + g;
    int t0 = nBase + wn * 16 + t * 2;
    int t1 = t0 + 8;
    auto store = [&](int rr, int tt, float d0, float d1, float d2, float d3) {
        int rb = rr + 8, tb = tt + 1;
        if (tt < tokens) {
            float s0 = wGlobalScale * xGlobalScale[tt];
            if (rr < rows) output[(size_t)tt * rows + rr] = d0 * s0;
            if (rb < rows) output[(size_t)tt * rows + rb] = d2 * s0;
        }
        if (tb < tokens) {
            float s1 = wGlobalScale * xGlobalScale[tb];
            if (rr < rows) output[(size_t)tb * rows + rr] = d1 * s1;
            if (rb < rows) output[(size_t)tb * rows + rb] = d3 * s1;
        }
    };
    store(r0, t0, c00_0, c00_1, c00_2, c00_3);
    store(r0, t1, c01_0, c01_1, c01_2, c01_3);
    store(r1, t0, c10_0, c10_1, c10_2, c10_3);
    store(r1, t1, c11_0, c11_1, c11_2, c11_3);
}

// Z1e) Zero-extra-VRAM row-major 64x64x128 Down+Coeff epilogue GEMM.
extern "C" __global__ __launch_bounds__(256, 2) void glimmer_nvfp4_down_add_b64_bk128_rm(
    const unsigned char* __restrict__ wCodes,
    const unsigned char* __restrict__ wScales,
    float wGlobalScale,
    const unsigned char* __restrict__ xCodes,
    const unsigned char* __restrict__ xScales,
    const float* __restrict__ xGlobalScale,
    const float* __restrict__ coeff,
    float* __restrict__ output,
    int rows, int cols, int tokens, int overwrite
) {
    __shared__ Stage128RM stages[3];
    int mBase = blockIdx.x * 64;
    int nBase = blockIdx.y * 64;
    if (mBase >= rows || nBase >= tokens) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = warp >> 2;
    int wn = warp & 3;
    int kBlocks2 = cols >> 7;

    float c00_0 = 0.0f, c00_1 = 0.0f, c00_2 = 0.0f, c00_3 = 0.0f;
    float c01_0 = 0.0f, c01_1 = 0.0f, c01_2 = 0.0f, c01_3 = 0.0f;
    float c10_0 = 0.0f, c10_1 = 0.0f, c10_2 = 0.0f, c10_3 = 0.0f;
    float c11_0 = 0.0f, c11_1 = 0.0f, c11_2 = 0.0f, c11_3 = 0.0f;

    wz_load_stage128_rm(stages[0], wCodes, wScales, xCodes, xScales, mBase, nBase, 0, rows, tokens, cols);
    wz_cp_async_commit();

    #pragma unroll 1
    for (int kb2 = 0; kb2 < kBlocks2; ++kb2) {
        if (kb2 + 1 < kBlocks2) {
            wz_load_stage128_rm(stages[(kb2 + 1) % 3], wCodes, wScales, xCodes, xScales, mBase, nBase, kb2 + 1, rows, tokens, cols);
            wz_cp_async_commit();
            wz_cp_async_wait<1>();
        } else {
            wz_cp_async_wait<0>();
        }
        __syncthreads();
        const Stage128RM& st = stages[kb2 % 3];
        wz_compute_half64_rm(st.A0, st.B0, st.SA, st.SB, 0, wm, wn, lane,
            c00_0, c00_1, c00_2, c00_3, c01_0, c01_1, c01_2, c01_3,
            c10_0, c10_1, c10_2, c10_3, c11_0, c11_1, c11_2, c11_3);
        wz_compute_half64_rm(st.A1, st.B1, st.SA, st.SB, 1, wm, wn, lane,
            c00_0, c00_1, c00_2, c00_3, c01_0, c01_1, c01_2, c01_3,
            c10_0, c10_1, c10_2, c10_3, c11_0, c11_1, c11_2, c11_3);
    }

    int g = lane >> 2;
    int t = lane & 3;
    int r0 = mBase + wm * 32 + g;
    int r1 = mBase + wm * 32 + 16 + g;
    int t0 = nBase + wn * 16 + t * 2;
    int t1 = t0 + 8;
    auto store = [&](int rr, int tt, float d0, float d1, float d2, float d3) {
        int rb = rr + 8, tb = tt + 1;
        if (tt < tokens) {
            float s0 = wGlobalScale * xGlobalScale[tt] * coeff[tt];
            if (rr < rows) { if (overwrite) output[(size_t)tt * rows + rr] = d0 * s0; else output[(size_t)tt * rows + rr] += d0 * s0; }
            if (rb < rows) { if (overwrite) output[(size_t)tt * rows + rb] = d2 * s0; else output[(size_t)tt * rows + rb] += d2 * s0; }
        }
        if (tb < tokens) {
            float s1 = wGlobalScale * xGlobalScale[tb] * coeff[tb];
            if (rr < rows) { if (overwrite) output[(size_t)tb * rows + rr] = d1 * s1; else output[(size_t)tb * rows + rr] += d1 * s1; }
            if (rb < rows) { if (overwrite) output[(size_t)tb * rows + rb] = d3 * s1; else output[(size_t)tb * rows + rb] += d3 * s1; }
        }
    };
    store(r0, t0, c00_0, c00_1, c00_2, c00_3);
    store(r0, t1, c01_0, c01_1, c01_2, c01_3);
    store(r1, t0, c10_0, c10_1, c10_2, c10_3);
    store(r1, t1, c11_0, c11_1, c11_2, c11_3);
}

// Z1f) Zero-extra-VRAM row-major Fused Gate + Up + SwiGLU 32x64x128.
extern "C" __global__ __launch_bounds__(256, 2) void glimmer_nvfp4_gate_up_swiglu_b64_bk128_rm(
    const unsigned char* __restrict__ gCodes, const unsigned char* __restrict__ gScales, float gGlobal,
    const unsigned char* __restrict__ uCodes, const unsigned char* __restrict__ uScales, float uGlobal,
    const unsigned char* __restrict__ xCodes, const unsigned char* __restrict__ xScales, const float* __restrict__ xGlobal,
    float* __restrict__ out,
    int inter, int cols, int tokens
) {
    __shared__ Stage128RM stages[3];
    int mBase = blockIdx.x * 32;
    int nBase = blockIdx.y * 64;
    if (mBase >= inter || nBase >= tokens) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm = warp >> 2;
    int wn = warp & 3;
    int kBlocks2 = cols >> 7;
    int codeStride = cols >> 1;
    int scaleStride = cols >> 4;

    auto loadStage = [&](Stage128RM& st, int kb2) {
        int local = tid & 127;
        int row = local >> 1;
        int half = local & 1;
        int shHalf = half ^ ((row >> 2) & 1);
        int kb0 = kb2 << 1;
        int kb1 = kb0 + 1;
        int cOff0 = (kb0 << 5) + (half << 4);
        int cOff1 = (kb1 << 5) + (half << 4);
        if (tid < 64) {
            int gr = mBase + row;
            bool valid = (gr < inter);
            wz_cp_async_16(&st.A0[row][shHalf << 2], valid ? (gCodes + (size_t)gr * codeStride + cOff0) : gCodes, valid ? 16 : 0);
            wz_cp_async_16(&st.A1[row][shHalf << 2], valid ? (gCodes + (size_t)gr * codeStride + cOff1) : gCodes, valid ? 16 : 0);
            if (half == 0) {
                wz_cp_async_8(&st.SA[row], valid ? (gScales + (size_t)gr * scaleStride + (kb0 << 2)) : gScales, valid ? 8 : 0);
            }
        } else if (tid < 128) {
            int ur = row - 32;
            int gr = mBase + ur;
            bool valid = (gr < inter);
            wz_cp_async_16(&st.A0[row][shHalf << 2], valid ? (uCodes + (size_t)gr * codeStride + cOff0) : uCodes, valid ? 16 : 0);
            wz_cp_async_16(&st.A1[row][shHalf << 2], valid ? (uCodes + (size_t)gr * codeStride + cOff1) : uCodes, valid ? 16 : 0);
            if (half == 0) {
                wz_cp_async_8(&st.SA[row], valid ? (uScales + (size_t)gr * scaleStride + (kb0 << 2)) : uScales, valid ? 8 : 0);
            }
        } else {
            int gt = nBase + row;
            bool valid = (gt < tokens);
            wz_cp_async_16(&st.B0[row][shHalf << 2], valid ? (xCodes + (size_t)gt * codeStride + cOff0) : xCodes, valid ? 16 : 0);
            wz_cp_async_16(&st.B1[row][shHalf << 2], valid ? (xCodes + (size_t)gt * codeStride + cOff1) : xCodes, valid ? 16 : 0);
            if (half == 0) {
                wz_cp_async_8(&st.SB[row], valid ? (xScales + (size_t)gt * scaleStride + (kb0 << 2)) : xScales, valid ? 8 : 0);
            }
        }
    };

    float g00_0 = 0.0f, g00_1 = 0.0f, g00_2 = 0.0f, g00_3 = 0.0f;
    float g01_0 = 0.0f, g01_1 = 0.0f, g01_2 = 0.0f, g01_3 = 0.0f;
    float u00_0 = 0.0f, u00_1 = 0.0f, u00_2 = 0.0f, u00_3 = 0.0f;
    float u01_0 = 0.0f, u01_1 = 0.0f, u01_2 = 0.0f, u01_3 = 0.0f;

    loadStage(stages[0], 0);
    wz_cp_async_commit();

    auto stepHalf = [&](const unsigned int A[64][8], const unsigned int B[64][8], const uint2 SA[64], const uint2 SB[64], int isSecond) {
        int gr_id = lane >> 2;
        int t = lane & 3;
        int mrG0 = wm * 16 + gr_id, mrG1 = mrG0 + 8;
        int mrU0 = 32 + wm * 16 + gr_id, mrU1 = mrU0 + 8;
        int nr0 = wn * 16 + gr_id, nr1 = nr0 + 8;
        unsigned int ag0 = A[mrG0][wz_sw(mrG0, t)], ag1 = A[mrG1][wz_sw(mrG1, t)];
        unsigned int ag2 = A[mrG0][wz_sw(mrG0, t + 4)], ag3 = A[mrG1][wz_sw(mrG1, t + 4)];
        unsigned int sag = (t == 0) ? (isSecond ? SA[mrG0].y : SA[mrG0].x) : ((t == 1) ? (isSecond ? SA[mrG1].y : SA[mrG1].x) : 0u);
        unsigned int au0 = A[mrU0][wz_sw(mrU0, t)], au1 = A[mrU1][wz_sw(mrU1, t)];
        unsigned int au2 = A[mrU0][wz_sw(mrU0, t + 4)], au3 = A[mrU1][wz_sw(mrU1, t + 4)];
        unsigned int sau = (t == 0) ? (isSecond ? SA[mrU0].y : SA[mrU0].x) : ((t == 1) ? (isSecond ? SA[mrU1].y : SA[mrU1].x) : 0u);
        unsigned int b0_0 = B[nr0][wz_sw(nr0, t)], b0_1 = B[nr0][wz_sw(nr0, t + 4)];
        unsigned int sb0 = (t == 0) ? (isSecond ? SB[nr0].y : SB[nr0].x) : 0u;
        unsigned int b1_0 = B[nr1][wz_sw(nr1, t)], b1_1 = B[nr1][wz_sw(nr1, t + 4)];
        unsigned int sb1 = (t == 0) ? (isSecond ? SB[nr1].y : SB[nr1].x) : 0u;
        wz_mma_m16n8k64(ag0, ag1, ag2, ag3, b0_0, b0_1, sag, sb0, g00_0, g00_1, g00_2, g00_3);
        wz_mma_m16n8k64(ag0, ag1, ag2, ag3, b1_0, b1_1, sag, sb1, g01_0, g01_1, g01_2, g01_3);
        wz_mma_m16n8k64(au0, au1, au2, au3, b0_0, b0_1, sau, sb0, u00_0, u00_1, u00_2, u00_3);
        wz_mma_m16n8k64(au0, au1, au2, au3, b1_0, b1_1, sau, sb1, u01_0, u01_1, u01_2, u01_3);
    };

    #pragma unroll 1
    for (int kb2 = 0; kb2 < kBlocks2; ++kb2) {
        if (kb2 + 1 < kBlocks2) {
            loadStage(stages[(kb2 + 1) % 3], kb2 + 1);
            wz_cp_async_commit();
            wz_cp_async_wait<1>();
        } else {
            wz_cp_async_wait<0>();
        }
        __syncthreads();
        const Stage128RM& st = stages[kb2 % 3];
        stepHalf(st.A0, st.B0, st.SA, st.SB, 0);
        stepHalf(st.A1, st.B1, st.SA, st.SB, 1);
    }

    int gr_id = lane >> 2;
    int t = lane & 3;
    int r0 = mBase + wm * 16 + gr_id, r1 = r0 + 8;
    int t0 = nBase + wn * 16 + t * 2, t1 = t0 + 8;
    auto siluMulStore = [&](int tt, float g0, float g1, float g2, float g3, float u0, float u1, float u2, float u3) {
        int tb = tt + 1;
        if (tt < tokens) {
            float sg = gGlobal * xGlobal[tt], su = uGlobal * xGlobal[tt];
            if (r0 < inter) { float gv = g0 * sg; out[(size_t)tt * inter + r0] = (gv / (1.0f + __expf(-gv))) * (u0 * su); }
            if (r1 < inter) { float gv = g2 * sg; out[(size_t)tt * inter + r1] = (gv / (1.0f + __expf(-gv))) * (u2 * su); }
        }
        if (tb < tokens) {
            float sg = gGlobal * xGlobal[tb], su = uGlobal * xGlobal[tb];
            if (r0 < inter) { float gv = g1 * sg; out[(size_t)tb * inter + r0] = (gv / (1.0f + __expf(-gv))) * (u1 * su); }
            if (r1 < inter) { float gv = g3 * sg; out[(size_t)tb * inter + r1] = (gv / (1.0f + __expf(-gv))) * (u3 * su); }
        }
    };
    siluMulStore(t0, g00_0, g00_1, g00_2, g00_3, u00_0, u00_1, u00_2, u00_3);
    siluMulStore(t1, g01_0, g01_1, g01_2, g01_3, u01_0, u01_1, u01_2, u01_3);
}

// ============================================================================
// Z2) uint4 (16 B = 32 NVFP4 weights) vectorized lm_head greedy argmax stage 1
// ============================================================================

__device__ __forceinline__ uint4 wz_ld_cg_u4(const void* p) {
    uint4 v;
    asm("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ unsigned short wz_ld_cg_u16(const void* p) {
    unsigned int v;
    asm("ld.global.cg.u16 %0, [%1];" : "=r"(v) : "l"(p));
    return (unsigned short)v;
}

__device__ __forceinline__ float wz_decode_ue4m3(unsigned char raw) {
    unsigned int b = (unsigned int)(raw & 0x7fu);
    if (b == 0x7fu) return 0.0f;
    unsigned int e = b >> 3;
    if (e == 0u) return (float)b * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23) | ((b & 7u) << 20));
}

__device__ __forceinline__ void wz_decode_e2m1x2(unsigned int byteVal, float& f0, float& f1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned int h2;
    asm("{\n\t.reg .b8 _b;\n\tcvt.u8.u32 _b, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, _b;\n\t}" : "=r"(h2) : "r"(byteVal));
    unsigned short h0 = (unsigned short)(h2 & 0xffffu);
    unsigned short h1 = (unsigned short)(h2 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(h1));
#else
    const float lut[16] = {0,0.5f,1,1.5f,2,3,4,6,0,-0.5f,-1,-1.5f,-2,-3,-4,-6};
    f0 = lut[byteVal & 0xfu];
    f1 = lut[(byteVal >> 4) & 0xfu];
#endif
}

__device__ __forceinline__ float wz_dot_u2(unsigned int x, unsigned int y, const float4& a0, const float4& a1, const float4& a2, const float4& a3) {
    float s = 0.0f, w0, w1;
    wz_decode_e2m1x2(x & 0xffu, w0, w1); s = fmaf(w0, a0.x, s); s = fmaf(w1, a0.y, s);
    wz_decode_e2m1x2((x >> 8) & 0xffu, w0, w1); s = fmaf(w0, a0.z, s); s = fmaf(w1, a0.w, s);
    wz_decode_e2m1x2((x >> 16) & 0xffu, w0, w1); s = fmaf(w0, a1.x, s); s = fmaf(w1, a1.y, s);
    wz_decode_e2m1x2((x >> 24) & 0xffu, w0, w1); s = fmaf(w0, a1.z, s); s = fmaf(w1, a1.w, s);
    wz_decode_e2m1x2(y & 0xffu, w0, w1); s = fmaf(w0, a2.x, s); s = fmaf(w1, a2.y, s);
    wz_decode_e2m1x2((y >> 8) & 0xffu, w0, w1); s = fmaf(w0, a2.z, s); s = fmaf(w1, a2.w, s);
    wz_decode_e2m1x2((y >> 16) & 0xffu, w0, w1); s = fmaf(w0, a3.x, s); s = fmaf(w1, a3.y, s);
    wz_decode_e2m1x2((y >> 24) & 0xffu, w0, w1); s = fmaf(w0, a3.z, s); s = fmaf(w1, a3.w, s);
    return s;
}

extern "C" __global__ __launch_bounds__(128, 8) void glimmer_nvfp4_lmhead_argmax_s1_v4(
    const unsigned char* __restrict__ wCodes,
    const unsigned char* __restrict__ wScales,
    float wGlobalScale,
    const float* __restrict__ x,
    int vocab,
    int cols,
    float* __restrict__ blockBestVal,
    int* __restrict__ blockBestIdx
) {
    __shared__ float sVal[4];
    __shared__ int sIdx[4];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int stride = gridDim.x * 4;
    int pairs32 = cols >> 5;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float bestV = -1e30f;
    int bestI = 0x7fffffff;

    for (int row = blockIdx.x * 4 + warp; row < vocab; row += stride) {
        const unsigned char* rowC = wCodes + (size_t)row * (cols >> 1);
        const unsigned char* rowS = wScales + (size_t)row * (cols >> 4);
        float acc = 0.0f;
        for (int p = lane; p < pairs32; p += 32) {
            uint4 c4 = wz_ld_cg_u4(rowC + (p << 4));
            unsigned short sc2 = wz_ld_cg_u16(rowS + (p << 1));
            float s0 = wz_decode_ue4m3((unsigned char)(sc2 & 0xffu));
            float s1 = wz_decode_ue4m3((unsigned char)(sc2 >> 8));
            int b4 = p << 3;
            float d0 = wz_dot_u2(c4.x, c4.y, __ldg(x4+b4), __ldg(x4+b4+1), __ldg(x4+b4+2), __ldg(x4+b4+3));
            float d1 = wz_dot_u2(c4.z, c4.w, __ldg(x4+b4+4), __ldg(x4+b4+5), __ldg(x4+b4+6), __ldg(x4+b4+7));
            acc = fmaf(d0, s0, fmaf(d1, s1, acc));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            float v = acc * wGlobalScale;
            if (v > bestV || (v == bestV && row < bestI)) {
                bestV = v;
                bestI = row;
            }
        }
    }
    if (lane == 0) { sVal[warp] = bestV; sIdx[warp] = bestI; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sVal[0]; int bi = sIdx[0];
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (sVal[i] > bv || (sVal[i] == bv && sIdx[i] < bi)) { bv = sVal[i]; bi = sIdx[i]; }
        }
        blockBestVal[blockIdx.x] = bv;
        blockBestIdx[blockIdx.x] = bi;
    }
}
`

type waveZOps struct {
	module            uintptr
	kGEMMB64BK128     uintptr
	kDownB64BK128     uintptr
	kGateUpB64BK128   uintptr
	kGEMMB64BK128RM   uintptr
	kDownB64BK128RM   uintptr
	kGateUpB64BK128RM uintptr
	kLMHeadS1V4       uintptr
}

func compileWaveZOps(d nvfp4Driver, smMajor, smMinor int) (*waveZOps, error) {
	ptx, err := compileNVRTCSourceToPTX(waveZB128CUDASource, "wave_z.cu", smMajor, smMinor)
	if err != nil {
		return nil, err
	}
	ops := &waveZOps{}
	if err := cudaErr("cuModuleLoadData(wave_z)", d.load(&ops.module, unsafe.Pointer(&ptx[0]))); err != nil {
		return nil, err
	}
	runtime.KeepAlive(ptx)
	for _, s := range []struct {
		n   string
		dst *uintptr
	}{
		{"glimmer_nvfp4_gemm_b64_bk128", &ops.kGEMMB64BK128},
		{"glimmer_nvfp4_down_add_b64_bk128", &ops.kDownB64BK128},
		{"glimmer_nvfp4_gate_up_swiglu_b64_bk128", &ops.kGateUpB64BK128},
		{"glimmer_nvfp4_gemm_b64_bk128_rm", &ops.kGEMMB64BK128RM},
		{"glimmer_nvfp4_down_add_b64_bk128_rm", &ops.kDownB64BK128RM},
		{"glimmer_nvfp4_gate_up_swiglu_b64_bk128_rm", &ops.kGateUpB64BK128RM},
		{"glimmer_nvfp4_lmhead_argmax_s1_v4", &ops.kLMHeadS1V4},
	} {
		cn := append([]byte(s.n), 0)
		e := cudaErr("cuModuleGetFunction("+s.n+")", d.fn(s.dst, ops.module, &cn[0]))
		runtime.KeepAlive(cn)
		if e != nil {
			_ = d.unload(ops.module)
			return nil, e
		}
	}
	return ops, nil
}

func (o *waveZOps) close(d nvfp4Driver) {
	if o != nil && o.module != 0 {
		_ = d.unload(o.module)
		o.module = 0
	}
}
