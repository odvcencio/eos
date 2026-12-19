//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"runtime"
	"unsafe"

	"github.com/ebitengine/purego"
)

// waveYB64CUDASource implements true weight-reusing Blackwell SM 12.0 B=64/128
// NVFP4 Tensor Core GEMMs using mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.
//
// Each 64x64x64 CTA (8 warps, 256 threads) loads every NVFP4 weight byte ONCE
// for 64 tokens into double-buffered XOR-swizzled SMEM (9,216 B) via cp.async.cg,
// with 16 FP32 accumulators/thread and ZERO Split-K reduction!
const waveYB64CUDASource = `
__device__ __forceinline__ unsigned int wy_smem_u32(const void* ptr) {
    return static_cast<unsigned int>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void wy_cp_async_16(void* smemDst, const void* gmemSrc, int srcSize) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned int dst = wy_smem_u32(smemDst);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(gmemSrc), "r"(srcSize));
#else
    if (srcSize == 16) {
        *reinterpret_cast<uint4*>(smemDst) = *reinterpret_cast<const uint4*>(gmemSrc);
    } else {
        *reinterpret_cast<uint4*>(smemDst) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void wy_cp_async_4(void* smemDst, const void* gmemSrc, int srcSize) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned int dst = wy_smem_u32(smemDst);
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
        :: "r"(dst), "l"(gmemSrc), "r"(srcSize));
#else
    if (srcSize == 4) {
        *reinterpret_cast<unsigned int*>(smemDst) = *reinterpret_cast<const unsigned int*>(gmemSrc);
    } else {
        *reinterpret_cast<unsigned int*>(smemDst) = 0u;
    }
#endif
}

__device__ __forceinline__ void wy_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void wy_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void wy_mma_m16n8k64(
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

// XOR 16-byte-half swizzle eliminates SMEM bank conflicts for 8-word (32 B) rows.
__device__ __forceinline__ int wy_sw(int row, int word) {
    return word ^ (row & 4);
}

struct __align__(16) Stage64 {
    unsigned int A[64][8];   // 2048 B
    unsigned int B[64][8];   // 2048 B
    unsigned int SA[64];     //  256 B
    unsigned int SB[64];     //  256 B
};

__device__ __forceinline__ void wy_load_stage64(
    Stage64& st,
    const unsigned char* __restrict__ wCodes,
    const unsigned char* __restrict__ wScales,
    const unsigned char* __restrict__ xCodes,
    const unsigned char* __restrict__ xScales,
    int mBase, int nBase, int kb, int rows, int tokens, int cols
) {
    int tid = threadIdx.x;
    int local = tid & 127;
    int row = local >> 1;      // 0..63
    int half = local & 1;      // 0..1
    int shHalf = half ^ ((row >> 2) & 1);
    int codeStride = cols >> 1;
    int scaleStride = cols >> 4;
    int kbOffC = (kb << 5) + (half << 4);
    int kbOffS = kb << 2;

    if (tid < 128) {
        int gr = mBase + row;
        bool valid = (gr < rows);
        const unsigned char* src = valid ? (wCodes + (size_t)gr * codeStride + kbOffC) : wCodes;
        wy_cp_async_16(&st.A[row][shHalf << 2], src, valid ? 16 : 0);
        if (half == 0) {
            const unsigned char* sSrc = valid ? (wScales + (size_t)gr * scaleStride + kbOffS) : wScales;
            wy_cp_async_4(&st.SA[row], sSrc, valid ? 4 : 0);
        }
    } else {
        int gt = nBase + row;
        bool valid = (gt < tokens);
        const unsigned char* src = valid ? (xCodes + (size_t)gt * codeStride + kbOffC) : xCodes;
        wy_cp_async_16(&st.B[row][shHalf << 2], src, valid ? 16 : 0);
        if (half == 0) {
            const unsigned char* sSrc = valid ? (xScales + (size_t)gt * scaleStride + kbOffS) : xScales;
            wy_cp_async_4(&st.SB[row], sSrc, valid ? 4 : 0);
        }
    }
}

__device__ __forceinline__ void wy_compute_tile64(
    const Stage64& st,
    int wm, int wn, int lane,
    float& c00_0, float& c00_1, float& c00_2, float& c00_3,
    float& c01_0, float& c01_1, float& c01_2, float& c01_3,
    float& c10_0, float& c10_1, float& c10_2, float& c10_3,
    float& c11_0, float& c11_1, float& c11_2, float& c11_3
) {
    int g = lane >> 2;   // 0..7
    int t = lane & 3;    // 0..3
    int m0 = wm * 32;
    int m1 = m0 + 16;
    int n0 = wn * 16;
    int n1 = n0 + 8;

    int mr0a = m0 + g, mr0b = m0 + g + 8;
    int mr1a = m1 + g, mr1b = m1 + g + 8;
    int nr0 = n0 + g, nr1 = n1 + g;

    unsigned int a0_0 = st.A[mr0a][wy_sw(mr0a, t)];
    unsigned int a0_1 = st.A[mr0b][wy_sw(mr0b, t)];
    unsigned int a0_2 = st.A[mr0a][wy_sw(mr0a, t + 4)];
    unsigned int a0_3 = st.A[mr0b][wy_sw(mr0b, t + 4)];
    unsigned int sa0 = (t == 0) ? st.SA[mr0a] : ((t == 1) ? st.SA[mr0b] : 0u);

    unsigned int a1_0 = st.A[mr1a][wy_sw(mr1a, t)];
    unsigned int a1_1 = st.A[mr1b][wy_sw(mr1b, t)];
    unsigned int a1_2 = st.A[mr1a][wy_sw(mr1a, t + 4)];
    unsigned int a1_3 = st.A[mr1b][wy_sw(mr1b, t + 4)];
    unsigned int sa1 = (t == 0) ? st.SA[mr1a] : ((t == 1) ? st.SA[mr1b] : 0u);

    unsigned int b0_0 = st.B[nr0][wy_sw(nr0, t)];
    unsigned int b0_1 = st.B[nr0][wy_sw(nr0, t + 4)];
    unsigned int sb0 = (t == 0) ? st.SB[nr0] : 0u;

    unsigned int b1_0 = st.B[nr1][wy_sw(nr1, t)];
    unsigned int b1_1 = st.B[nr1][wy_sw(nr1, t + 4)];
    unsigned int sb1 = (t == 0) ? st.SB[nr1] : 0u;

    wy_mma_m16n8k64(a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sa0, sb0, c00_0, c00_1, c00_2, c00_3);
    wy_mma_m16n8k64(a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sa0, sb1, c01_0, c01_1, c01_2, c01_3);
    wy_mma_m16n8k64(a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sa1, sb0, c10_0, c10_1, c10_2, c10_3);
    wy_mma_m16n8k64(a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sa1, sb1, c11_0, c11_1, c11_2, c11_3);
}

__device__ __forceinline__ void wy_store_frag(
    float* __restrict__ out, int rows, int tokens, int r0, int t0,
    float wGlobal, const float* __restrict__ xGlobal,
    float d0, float d1, float d2, float d3,
    const float* __restrict__ coeff, int hasCoeff
) {
    int r1 = r0 + 8;
    int t1 = t0 + 1;
    if (t0 < tokens) {
        float s0 = wGlobal * xGlobal[t0];
        if (hasCoeff) s0 *= coeff[t0];
        if (r0 < rows) out[(size_t)t0 * rows + r0] = d0 * s0;
        if (r1 < rows) out[(size_t)t0 * rows + r1] = d2 * s0;
    }
    if (t1 < tokens) {
        float s1 = wGlobal * xGlobal[t1];
        if (hasCoeff) s1 *= coeff[t1];
        if (r0 < rows) out[(size_t)t1 * rows + r0] = d1 * s1;
        if (r1 < rows) out[(size_t)t1 * rows + r1] = d3 * s1;
    }
}

// 1) Weight-reusing 64x64x64 NVFP4 Tensor Core GEMM (no Split-K!).
// Grid: ((rows + 63)/64, (tokens + 63)/64), Block: 256 (8 warps).
extern "C" __global__ __launch_bounds__(256, 2) void glimmer_nvfp4_gemm_b64(
    const unsigned char* __restrict__ wCodes,
    const unsigned char* __restrict__ wScales,
    float wGlobalScale,
    const unsigned char* __restrict__ xCodes,
    const unsigned char* __restrict__ xScales,
    const float* __restrict__ xGlobalScale,
    float* __restrict__ output,
    int rows, int cols, int tokens
) {
    __shared__ Stage64 stages[4];
    int mBase = blockIdx.x * 64;
    int nBase = blockIdx.y * 64;
    if (mBase >= rows || nBase >= tokens) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = warp >> 2;
    int wn = warp & 3;
    int kBlocks = cols >> 6;

    float c00_0 = 0.0f, c00_1 = 0.0f, c00_2 = 0.0f, c00_3 = 0.0f;
    float c01_0 = 0.0f, c01_1 = 0.0f, c01_2 = 0.0f, c01_3 = 0.0f;
    float c10_0 = 0.0f, c10_1 = 0.0f, c10_2 = 0.0f, c10_3 = 0.0f;
    float c11_0 = 0.0f, c11_1 = 0.0f, c11_2 = 0.0f, c11_3 = 0.0f;

    wy_load_stage64(stages[0], wCodes, wScales, xCodes, xScales, mBase, nBase, 0, rows, tokens, cols);
    wy_cp_async_commit();
    if (kBlocks > 1) {
        wy_load_stage64(stages[1], wCodes, wScales, xCodes, xScales, mBase, nBase, 1, rows, tokens, cols);
        wy_cp_async_commit();
    }

    #pragma unroll 1
    for (int kb = 0; kb < kBlocks; ++kb) {
        int prefetch = kb + 2;
        if (prefetch < kBlocks) {
            wy_load_stage64(stages[prefetch & 3], wCodes, wScales, xCodes, xScales, mBase, nBase, prefetch, rows, tokens, cols);
            wy_cp_async_commit();
            wy_cp_async_wait<2>();
        } else if (kb + 1 < kBlocks) {
            wy_cp_async_wait<1>();
        } else {
            wy_cp_async_wait<0>();
        }
        __syncthreads();
        wy_compute_tile64(
            stages[kb & 3], wm, wn, lane,
            c00_0, c00_1, c00_2, c00_3,
            c01_0, c01_1, c01_2, c01_3,
            c10_0, c10_1, c10_2, c10_3,
            c11_0, c11_1, c11_2, c11_3);
    }

    int g = lane >> 2;
    int t = lane & 3;
    int r0 = mBase + wm * 32 + g;
    int r1 = mBase + wm * 32 + 16 + g;
    int t0 = nBase + wn * 16 + t * 2;
    int t1 = t0 + 8;
    wy_store_frag(output, rows, tokens, r0, t0, wGlobalScale, xGlobalScale, c00_0, c00_1, c00_2, c00_3, nullptr, 0);
    wy_store_frag(output, rows, tokens, r0, t1, wGlobalScale, xGlobalScale, c01_0, c01_1, c01_2, c01_3, nullptr, 0);
    wy_store_frag(output, rows, tokens, r1, t0, wGlobalScale, xGlobalScale, c10_0, c10_1, c10_2, c10_3, nullptr, 0);
    wy_store_frag(output, rows, tokens, r1, t1, wGlobalScale, xGlobalScale, c11_0, c11_1, c11_2, c11_3, nullptr, 0);
}

// 2) Weight-reusing 64x64x64 Down+Coeff epilogue GEMM.
// Grid: ((rows + 63)/64, (tokens + 63)/64), Block: 256 (8 warps).
extern "C" __global__ __launch_bounds__(256, 2) void glimmer_nvfp4_down_add_b64(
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
    __shared__ Stage64 stages[4];
    int mBase = blockIdx.x * 64;
    int nBase = blockIdx.y * 64;
    if (mBase >= rows || nBase >= tokens) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = warp >> 2;
    int wn = warp & 3;
    int kBlocks = cols >> 6;

    float c00_0 = 0.0f, c00_1 = 0.0f, c00_2 = 0.0f, c00_3 = 0.0f;
    float c01_0 = 0.0f, c01_1 = 0.0f, c01_2 = 0.0f, c01_3 = 0.0f;
    float c10_0 = 0.0f, c10_1 = 0.0f, c10_2 = 0.0f, c10_3 = 0.0f;
    float c11_0 = 0.0f, c11_1 = 0.0f, c11_2 = 0.0f, c11_3 = 0.0f;

    wy_load_stage64(stages[0], wCodes, wScales, xCodes, xScales, mBase, nBase, 0, rows, tokens, cols);
    wy_cp_async_commit();
    if (kBlocks > 1) {
        wy_load_stage64(stages[1], wCodes, wScales, xCodes, xScales, mBase, nBase, 1, rows, tokens, cols);
        wy_cp_async_commit();
    }

    #pragma unroll 1
    for (int kb = 0; kb < kBlocks; ++kb) {
        int prefetch = kb + 2;
        if (prefetch < kBlocks) {
            wy_load_stage64(stages[prefetch & 3], wCodes, wScales, xCodes, xScales, mBase, nBase, prefetch, rows, tokens, cols);
            wy_cp_async_commit();
            wy_cp_async_wait<2>();
        } else if (kb + 1 < kBlocks) {
            wy_cp_async_wait<1>();
        } else {
            wy_cp_async_wait<0>();
        }
        __syncthreads();
        wy_compute_tile64(
            stages[kb & 3], wm, wn, lane,
            c00_0, c00_1, c00_2, c00_3,
            c01_0, c01_1, c01_2, c01_3,
            c10_0, c10_1, c10_2, c10_3,
            c11_0, c11_1, c11_2, c11_3);
    }

    int g = lane >> 2;
    int t = lane & 3;
    int r0 = mBase + wm * 32 + g;
    int r1 = mBase + wm * 32 + 16 + g;
    int t0 = nBase + wn * 16 + t * 2;
    int t1 = t0 + 8;
    if (overwrite) {
        wy_store_frag(output, rows, tokens, r0, t0, wGlobalScale, xGlobalScale, c00_0, c00_1, c00_2, c00_3, coeff, 1);
        wy_store_frag(output, rows, tokens, r0, t1, wGlobalScale, xGlobalScale, c01_0, c01_1, c01_2, c01_3, coeff, 1);
        wy_store_frag(output, rows, tokens, r1, t0, wGlobalScale, xGlobalScale, c10_0, c10_1, c10_2, c10_3, coeff, 1);
        wy_store_frag(output, rows, tokens, r1, t1, wGlobalScale, xGlobalScale, c11_0, c11_1, c11_2, c11_3, coeff, 1);
    } else {
        auto addFrag = [&](int rr, int tt, float d0, float d1, float d2, float d3) {
            int rb = rr + 8;
            int tb = tt + 1;
            if (tt < tokens) {
                float s0 = wGlobalScale * xGlobalScale[tt] * coeff[tt];
                if (rr < rows) output[(size_t)tt * rows + rr] += d0 * s0;
                if (rb < rows) output[(size_t)tt * rows + rb] += d2 * s0;
            }
            if (tb < tokens) {
                float s1 = wGlobalScale * xGlobalScale[tb] * coeff[tb];
                if (rr < rows) output[(size_t)tb * rows + rr] += d1 * s1;
                if (rb < rows) output[(size_t)tb * rows + rb] += d3 * s1;
            }
        };
        addFrag(r0, t0, c00_0, c00_1, c00_2, c00_3);
        addFrag(r0, t1, c01_0, c01_1, c01_2, c01_3);
        addFrag(r1, t0, c10_0, c10_1, c10_2, c10_3);
        addFrag(r1, t1, c11_0, c11_1, c11_2, c11_3);
    }
}

// 3) Fused Gate + Up + SwiGLU 32x64x64 weight-reusing Tensor Core GEMM.
// Halves logical M to 32 so each thread holds EXACTLY 16 FP32 accumulators (8 Gate + 8 Up)!
// Grid: ((inter + 31)/32, (tokens + 63)/64), Block: 256 (8 warps).
extern "C" __global__ __launch_bounds__(256, 2) void glimmer_nvfp4_gate_up_swiglu_b64(
    const unsigned char* __restrict__ gCodes, const unsigned char* __restrict__ gScales, float gGlobal,
    const unsigned char* __restrict__ uCodes, const unsigned char* __restrict__ uScales, float uGlobal,
    const unsigned char* __restrict__ xCodes, const unsigned char* __restrict__ xScales, const float* __restrict__ xGlobal,
    float* __restrict__ out,
    int inter, int cols, int tokens
) {
    // Reuse Stage64 layout: A[0..31] = Gate rows, A[32..63] = Up rows!
    __shared__ Stage64 stages[4];
    int mBase = blockIdx.x * 32;
    int nBase = blockIdx.y * 64;
    if (mBase >= inter || nBase >= tokens) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm = warp >> 2;  // 0..1 (16 rows each)
    int wn = warp & 3;   // 0..3 (16 tokens each)
    int kBlocks = cols >> 6;
    int codeStride = cols >> 1;
    int scaleStride = cols >> 4;

    auto loadStage = [&](Stage64& st, int kb) {
        int local = tid & 127;
        int row = local >> 1;
        int half = local & 1;
        int shHalf = half ^ ((row >> 2) & 1);
        int kbOffC = (kb << 5) + (half << 4);
        int kbOffS = kb << 2;
        if (tid < 64) {
            int gr = mBase + row;
            bool valid = (gr < inter);
            const unsigned char* src = valid ? (gCodes + (size_t)gr * codeStride + kbOffC) : gCodes;
            wy_cp_async_16(&st.A[row][shHalf << 2], src, valid ? 16 : 0);
            if (half == 0) {
                const unsigned char* sSrc = valid ? (gScales + (size_t)gr * scaleStride + kbOffS) : gScales;
                wy_cp_async_4(&st.SA[row], sSrc, valid ? 4 : 0);
            }
        } else if (tid < 128) {
            int ur = row - 32;
            int gr = mBase + ur;
            bool valid = (gr < inter);
            const unsigned char* src = valid ? (uCodes + (size_t)gr * codeStride + kbOffC) : uCodes;
            wy_cp_async_16(&st.A[row][shHalf << 2], src, valid ? 16 : 0);
            if (half == 0) {
                const unsigned char* sSrc = valid ? (uScales + (size_t)gr * scaleStride + kbOffS) : uScales;
                wy_cp_async_4(&st.SA[row], sSrc, valid ? 4 : 0);
            }
        } else {
            int gt = nBase + row;
            bool valid = (gt < tokens);
            const unsigned char* src = valid ? (xCodes + (size_t)gt * codeStride + kbOffC) : xCodes;
            wy_cp_async_16(&st.B[row][shHalf << 2], src, valid ? 16 : 0);
            if (half == 0) {
                const unsigned char* sSrc = valid ? (xScales + (size_t)gt * scaleStride + kbOffS) : xScales;
                wy_cp_async_4(&st.SB[row], sSrc, valid ? 4 : 0);
            }
        }
    };

    float g00_0 = 0.0f, g00_1 = 0.0f, g00_2 = 0.0f, g00_3 = 0.0f;
    float g01_0 = 0.0f, g01_1 = 0.0f, g01_2 = 0.0f, g01_3 = 0.0f;
    float u00_0 = 0.0f, u00_1 = 0.0f, u00_2 = 0.0f, u00_3 = 0.0f;
    float u01_0 = 0.0f, u01_1 = 0.0f, u01_2 = 0.0f, u01_3 = 0.0f;

    loadStage(stages[0], 0);
    wy_cp_async_commit();
    if (kBlocks > 1) {
        loadStage(stages[1], 1);
        wy_cp_async_commit();
    }

    #pragma unroll 1
    for (int kb = 0; kb < kBlocks; ++kb) {
        int prefetch = kb + 2;
        if (prefetch < kBlocks) {
            loadStage(stages[prefetch & 3], prefetch);
            wy_cp_async_commit();
            wy_cp_async_wait<2>();
        } else if (kb + 1 < kBlocks) {
            wy_cp_async_wait<1>();
        } else {
            wy_cp_async_wait<0>();
        }
        __syncthreads();

        const Stage64& st = stages[kb & 3];
        int gr_id = lane >> 2;
        int t = lane & 3;
        int mg0 = wm * 16;
        int mu0 = 32 + wm * 16;
        int n0 = wn * 16;
        int n1 = n0 + 8;

        int mrG0 = mg0 + gr_id, mrG1 = mrG0 + 8;
        int mrU0 = mu0 + gr_id, mrU1 = mrU0 + 8;
        int nr0 = n0 + gr_id, nr1 = n1 + gr_id;

        unsigned int ag0 = st.A[mrG0][wy_sw(mrG0, t)];
        unsigned int ag1 = st.A[mrG1][wy_sw(mrG1, t)];
        unsigned int ag2 = st.A[mrG0][wy_sw(mrG0, t + 4)];
        unsigned int ag3 = st.A[mrG1][wy_sw(mrG1, t + 4)];
        unsigned int sag = (t == 0) ? st.SA[mrG0] : ((t == 1) ? st.SA[mrG1] : 0u);

        unsigned int au0 = st.A[mrU0][wy_sw(mrU0, t)];
        unsigned int au1 = st.A[mrU1][wy_sw(mrU1, t)];
        unsigned int au2 = st.A[mrU0][wy_sw(mrU0, t + 4)];
        unsigned int au3 = st.A[mrU1][wy_sw(mrU1, t + 4)];
        unsigned int sau = (t == 0) ? st.SA[mrU0] : ((t == 1) ? st.SA[mrU1] : 0u);

        unsigned int b0_0 = st.B[nr0][wy_sw(nr0, t)];
        unsigned int b0_1 = st.B[nr0][wy_sw(nr0, t + 4)];
        unsigned int sb0 = (t == 0) ? st.SB[nr0] : 0u;

        unsigned int b1_0 = st.B[nr1][wy_sw(nr1, t)];
        unsigned int b1_1 = st.B[nr1][wy_sw(nr1, t + 4)];
        unsigned int sb1 = (t == 0) ? st.SB[nr1] : 0u;

        wy_mma_m16n8k64(ag0, ag1, ag2, ag3, b0_0, b0_1, sag, sb0, g00_0, g00_1, g00_2, g00_3);
        wy_mma_m16n8k64(ag0, ag1, ag2, ag3, b1_0, b1_1, sag, sb1, g01_0, g01_1, g01_2, g01_3);
        wy_mma_m16n8k64(au0, au1, au2, au3, b0_0, b0_1, sau, sb0, u00_0, u00_1, u00_2, u00_3);
        wy_mma_m16n8k64(au0, au1, au2, au3, b1_0, b1_1, sau, sb1, u01_0, u01_1, u01_2, u01_3);
    }

    int gr_id = lane >> 2;
    int t = lane & 3;
    int r0 = mBase + wm * 16 + gr_id;
    int r1 = r0 + 8;
    int t0 = nBase + wn * 16 + t * 2;
    int t1 = t0 + 8;

    auto siluMulStore = [&](int tt, float g0, float g1, float g2, float g3, float u0, float u1, float u2, float u3) {
        int tb = tt + 1;
        if (tt < tokens) {
            float sg = gGlobal * xGlobal[tt];
            float su = uGlobal * xGlobal[tt];
            if (r0 < inter) { float gv = g0 * sg; out[(size_t)tt * inter + r0] = (gv / (1.0f + __expf(-gv))) * (u0 * su); }
            if (r1 < inter) { float gv = g2 * sg; out[(size_t)tt * inter + r1] = (gv / (1.0f + __expf(-gv))) * (u2 * su); }
        }
        if (tb < tokens) {
            float sg = gGlobal * xGlobal[tb];
            float su = uGlobal * xGlobal[tb];
            if (r0 < inter) { float gv = g1 * sg; out[(size_t)tb * inter + r0] = (gv / (1.0f + __expf(-gv))) * (u1 * su); }
            if (r1 < inter) { float gv = g3 * sg; out[(size_t)tb * inter + r1] = (gv / (1.0f + __expf(-gv))) * (u3 * su); }
        }
    };
    siluMulStore(t0, g00_0, g00_1, g00_2, g00_3, u00_0, u00_1, u00_2, u00_3);
    siluMulStore(t1, g01_0, g01_1, g01_2, g01_3, u01_0, u01_1, u01_2, u01_3);
}
`

type waveYB64Ops struct {
	module     uintptr
	kGEMMB64   uintptr
	kDownB64   uintptr
	kGateUpB64 uintptr
}

func compileWaveYB64Ops(d nvfp4Driver, smMajor, smMinor int) (*waveYB64Ops, error) {
	ptx, err := compileNVRTCSourceToPTX(waveYB64CUDASource, "wave_y_b64.cu", smMajor, smMinor)
	if err != nil {
		return nil, err
	}
	ops := &waveYB64Ops{}
	if err := cudaErr("cuModuleLoadData(wave_y_b64)", d.load(&ops.module, unsafe.Pointer(&ptx[0]))); err != nil {
		return nil, err
	}
	runtime.KeepAlive(ptx)
	for _, spec := range []struct {
		name string
		dst  *uintptr
	}{
		{"glimmer_nvfp4_gemm_b64", &ops.kGEMMB64},
		{"glimmer_nvfp4_down_add_b64", &ops.kDownB64},
		{"glimmer_nvfp4_gate_up_swiglu_b64", &ops.kGateUpB64},
	} {
		cn := append([]byte(spec.name), 0)
		e := cudaErr("cuModuleGetFunction("+spec.name+")", d.fn(spec.dst, ops.module, &cn[0]))
		runtime.KeepAlive(cn)
		if e != nil {
			_ = d.unload(ops.module)
			return nil, e
		}
	}
	return ops, nil
}

func (o *waveYB64Ops) close(d nvfp4Driver) {
	if o != nil && o.module != 0 {
		_ = d.unload(o.module)
		o.module = 0
	}
}

// Keep purego referenced for build consistency.
var _ = purego.Dlclose
var _ = fmt.Errorf
