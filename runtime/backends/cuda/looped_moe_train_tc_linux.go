//go:build linux && (amd64 || arm64)

package cuda

import (
	"errors"
	"fmt"
	"os"
	"sync"
	"unsafe"
)

// Pure-Go NVRTC sm_80+ TF32 Tensor Core GEMM kernels for LoopedMoE training:
//   - eos_ltc_gemm_nt: C = (accum ? C : 0) + alpha * A * B^T   (A:[M,K], B:[N,K], C:[M,N])
//   - eos_ltc_gemm_tn: C = (accum ? C : 0) + alpha * A^T * B   (A:[K,M], B:[K,N], C:[M,N])
//   - eos_ltc_gemm_nn: C = (accum ? C : 0) + alpha * A * B     (A:[M,K], B:[K,N], C:[M,N])
//   - eos_ltc_q4_tgemm_nn: C = (accum ? C : 0) + alpha * A * W_q4  (A:[M,K], W_q4:[K,N] group-64, C:[M,N])
//
// Uses mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 on SM80+ with RNA
// TF32 rounding for minimal error relative to FP32.
const loopedTrainTCSource = `
static __device__ __forceinline__ unsigned int lttc_to_tf32(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned int r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
#else
    return __float_as_uint(v) & 0xffffe000u;
#endif
}

static __device__ __forceinline__ void lttc_mma_m16n8k8(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Tile: BM=32, BN=32, BK=16, 4 warps (128 threads, 2x2).
// Each warp owns a 16x16 subtile (2 m16n8k8 tiles = 8 FP32 accumulators).
template<bool TA, bool TB>
static __device__ __forceinline__ void lttc_gemm_32x32_impl(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    float alpha, int accum)
{
    __shared__ __align__(16) unsigned int sA[32][20]; // [m][k]
    __shared__ __align__(16) unsigned int sB[16][36]; // [k][n]

    const int rowBase = (int)blockIdx.y * 32;
    const int colBase = (int)blockIdx.x * 32;
    if (rowBase >= M || colBase >= N) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int lt = lane & 3;    // 0..3
    const int wRow = (warp >> 1) * 16;
    const int wCol = (warp & 1) * 16;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        // Load A tile [32, 16] (512 elems -> 4 per thread).
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 128;
            const int m = idx >> 4;
            const int k = idx & 15;
            const int gm = rowBase + m;
            const int gk = k0 + k;
            float val = 0.0f;
            if (gm < M && gk < K) {
                if (TA) {
                    val = __ldg(A + (size_t)gk * M + gm);
                } else {
                    val = __ldg(A + (size_t)gm * K + gk);
                }
            }
            sA[m][k] = lttc_to_tf32(val);
        }
        // Load B tile [16, 32] (512 elems -> 4 per thread).
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 128;
            const int k = idx >> 5;
            const int n = idx & 31;
            const int gk = k0 + k;
            const int gn = colBase + n;
            float val = 0.0f;
            if (gk < K && gn < N) {
                if (TB) {
                    val = __ldg(B + (size_t)gn * K + gk);
                } else {
                    val = __ldg(B + (size_t)gk * N + gn);
                }
            }
            sB[k][n] = lttc_to_tf32(val);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            const int r0 = wRow + gid;
            const int r1 = r0 + 8;
            const unsigned int a0 = sA[r0][ks + lt];
            const unsigned int a1 = sA[r1][ks + lt];
            const unsigned int a2 = sA[r0][ks + lt + 4];
            const unsigned int a3 = sA[r1][ks + lt + 4];

            const int col0 = wCol + gid;
            lttc_mma_m16n8k8(c00, c01, c02, c03, a0, a1, a2, a3,
                sB[ks + lt][col0], sB[ks + lt + 4][col0]);

            const int col1 = wCol + 8 + gid;
            lttc_mma_m16n8k8(c10, c11, c12, c13, a0, a1, a2, a3,
                sB[ks + lt][col1], sB[ks + lt + 4][col1]);
        }
        __syncthreads();
    }

    const int gr0 = rowBase + wRow + gid;
    const int gr1 = gr0 + 8;
    const int gc0 = colBase + wCol + lt * 2;
    const int gc1 = gc0 + 1;
    const int gc2 = gc0 + 8;
    const int gc3 = gc2 + 1;

    auto store = [&](int gr, int gc, float v) {
        if (gr >= M || gc >= N) return;
        size_t idx = (size_t)gr * N + gc;
        float out = alpha * v;
        if (accum) C[idx] += out;
        else C[idx] = out;
    };

    store(gr0, gc0, c00);
    store(gr0, gc1, c01);
    store(gr1, gc0, c02);
    store(gr1, gc1, c03);
    store(gr0, gc2, c10);
    store(gr0, gc3, c11);
    store(gr1, gc2, c12);
    store(gr1, gc3, c13);
}

// Wider tile: BM=64, BN=64, BK=16, 4 warps (128 threads, 2x2).
// Each warp owns a 32x32 subtile (2x4 = 8 m16n8k8 tiles = 32 FP32 accumulators).
template<bool TA, bool TB>
static __device__ __forceinline__ void lttc_gemm_64x64_impl(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    float alpha, int accum)
{
    __shared__ __align__(16) unsigned int sA[64][20]; // [m][k]
    __shared__ __align__(16) unsigned int sB[16][68]; // [k][n]

    const int rowBase = (int)blockIdx.y * 64;
    const int colBase = (int)blockIdx.x * 64;
    if (rowBase >= M || colBase >= N) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lt = lane & 3;
    const int wRow = (warp >> 1) * 32;
    const int wCol = (warp & 1) * 32;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < K; k0 += 16) {
        // Load A tile [64, 16] (1024 elems -> 8 per thread).
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = tid + p * 128;
            const int m = idx >> 4;
            const int k = idx & 15;
            const int gm = rowBase + m;
            const int gk = k0 + k;
            float val = 0.0f;
            if (gm < M && gk < K) {
                val = TA ? __ldg(A + (size_t)gk * M + gm) : __ldg(A + (size_t)gm * K + gk);
            }
            sA[m][k] = lttc_to_tf32(val);
        }
        // Load B tile [16, 64] (1024 elems -> 8 per thread).
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = tid + p * 128;
            const int k = idx >> 6;
            const int n = idx & 63;
            const int gk = k0 + k;
            const int gn = colBase + n;
            float val = 0.0f;
            if (gk < K && gn < N) {
                val = TB ? __ldg(B + (size_t)gn * K + gk) : __ldg(B + (size_t)gk * N + gn);
            }
            sB[k][n] = lttc_to_tf32(val);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            unsigned int a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wRow + mi * 16 + gid;
                const int r1 = r0 + 8;
                a0[mi] = sA[r0][ks + lt];
                a1[mi] = sA[r1][ks + lt];
                a2[mi] = sA[r0][ks + lt + 4];
                a3[mi] = sA[r1][ks + lt + 4];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col = wCol + ni * 8 + gid;
                const unsigned int b0 = sB[ks + lt][col];
                const unsigned int b1 = sB[ks + lt + 4][col];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    lttc_mma_m16n8k8(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gr0 = rowBase + wRow + mi * 16 + gid;
        const int gr1 = gr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gc0 = colBase + wCol + ni * 8 + lt * 2;
            const int gc1 = gc0 + 1;
            if (gr0 < M) {
                size_t rowOff = (size_t)gr0 * N;
                if (gc0 < N) {
                    float v = alpha * acc[mi][ni][0];
                    if (accum) C[rowOff + gc0] += v; else C[rowOff + gc0] = v;
                }
                if (gc1 < N) {
                    float v = alpha * acc[mi][ni][1];
                    if (accum) C[rowOff + gc1] += v; else C[rowOff + gc1] = v;
                }
            }
            if (gr1 < M) {
                size_t rowOff = (size_t)gr1 * N;
                if (gc0 < N) {
                    float v = alpha * acc[mi][ni][2];
                    if (accum) C[rowOff + gc0] += v; else C[rowOff + gc0] = v;
                }
                if (gc1 < N) {
                    float v = alpha * acc[mi][ni][3];
                    if (accum) C[rowOff + gc1] += v; else C[rowOff + gc1] = v;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void eos_ltc_gemm_nt(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, float alpha, int accum) {
    lttc_gemm_32x32_impl<false, true>(A, B, C, M, N, K, alpha, accum);
}

extern "C" __global__ __launch_bounds__(128) void eos_ltc_gemm_tn(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, float alpha, int accum) {
    lttc_gemm_32x32_impl<true, false>(A, B, C, M, N, K, alpha, accum);
}

extern "C" __global__ __launch_bounds__(128) void eos_ltc_gemm_nn(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, float alpha, int accum) {
    lttc_gemm_32x32_impl<false, false>(A, B, C, M, N, K, alpha, accum);
}

extern "C" __global__ __launch_bounds__(128) void eos_ltc_gemm_nt_64(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, float alpha, int accum) {
    lttc_gemm_64x64_impl<false, true>(A, B, C, M, N, K, alpha, accum);
}

extern "C" __global__ __launch_bounds__(128) void eos_ltc_gemm_tn_64(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, float alpha, int accum) {
    lttc_gemm_64x64_impl<true, false>(A, B, C, M, N, K, alpha, accum);
}

extern "C" __global__ __launch_bounds__(128) void eos_ltc_gemm_nn_64(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, float alpha, int accum) {
    lttc_gemm_64x64_impl<false, false>(A, B, C, M, N, K, alpha, accum);
}

// Batched Q4 transposed GEMM for BackwardLoopedProjBatchGPU / BackwardVocabHeadBatch:
//   C[M, N] = (accum ? C : 0) + alpha * A[M, K] @ W_q4[K, N]
// where W_q4 is group-64 Q4: codes[K * (N/2)] followed by FP32 scales[K * (N/64)].
// Requires N % 64 == 0. Tile: BM=32, BN=32, BK=16, 4 warps (128 threads).
extern "C" __global__ __launch_bounds__(128) void eos_ltc_q4_tgemm_nn(
    const float* __restrict__ A,
    const unsigned char* __restrict__ weightQ4,
    float* __restrict__ C,
    int M, int N, int K,
    float alpha, int accum)
{
    __shared__ __align__(16) unsigned int sA[32][20];
    __shared__ __align__(16) unsigned int sB[16][36];

    const int rowBase = (int)blockIdx.y * 32;
    const int colBase = (int)blockIdx.x * 32;
    if (rowBase >= M || colBase >= N || (N & 63) != 0) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lt = lane & 3;
    const int wRow = (warp >> 1) * 16;
    const int wCol = (warp & 1) * 16;

    const int bpr = N >> 1;
    const int nGroups = N >> 6;
    const int grp = colBase >> 6;
    const int isHiHalf = (colBase & 32) ? 16 : 0; // byte offset within 32-byte group
    const float* scales = reinterpret_cast<const float*>(weightQ4 + (size_t)K * bpr);

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 128;
            const int m = idx >> 4;
            const int k = idx & 15;
            const int gm = rowBase + m;
            const int gk = k0 + k;
            float val = (gm < M && gk < K) ? __ldg(A + (size_t)gm * K + gk) : 0.0f;
            sA[m][k] = lttc_to_tf32(val);
        }
        // Each row k loads 16 packed bytes = 32 Q4 nibbles. 16*16 = 256 bytes -> 2 bytes/thread.
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128; // 0..255
            const int k = idx >> 4;        // 0..15
            const int nb = idx & 15;       // 0..15 byte index
            const int gk = k0 + k;
            float v0 = 0.0f, v1 = 0.0f;
            if (gk < K) {
                unsigned char b = __ldg(weightQ4 + (size_t)gk * bpr + grp * 32 + isHiHalf + nb);
                float sc = __ldg(scales + (size_t)gk * nGroups + grp);
                v0 = (float)((int)(b & 15u) - 8) * sc;
                v1 = (float)((int)((b >> 4) & 15u) - 8) * sc;
            }
            sB[k][nb * 2] = lttc_to_tf32(v0);
            sB[k][nb * 2 + 1] = lttc_to_tf32(v1);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            const int r0 = wRow + gid;
            const int r1 = r0 + 8;
            const unsigned int a0 = sA[r0][ks + lt];
            const unsigned int a1 = sA[r1][ks + lt];
            const unsigned int a2 = sA[r0][ks + lt + 4];
            const unsigned int a3 = sA[r1][ks + lt + 4];

            const int col0 = wCol + gid;
            lttc_mma_m16n8k8(c00, c01, c02, c03, a0, a1, a2, a3,
                sB[ks + lt][col0], sB[ks + lt + 4][col0]);

            const int col1 = wCol + 8 + gid;
            lttc_mma_m16n8k8(c10, c11, c12, c13, a0, a1, a2, a3,
                sB[ks + lt][col1], sB[ks + lt + 4][col1]);
        }
        __syncthreads();
    }

    const int gr0 = rowBase + wRow + gid;
    const int gr1 = gr0 + 8;
    const int gc0 = colBase + wCol + lt * 2;
    const int gc1 = gc0 + 1;
    const int gc2 = gc0 + 8;
    const int gc3 = gc2 + 1;

    auto store = [&](int gr, int gc, float v) {
        if (gr >= M || gc >= N) return;
        size_t idx = (size_t)gr * N + gc;
        float out = alpha * v;
        if (accum) C[idx] += out;
        else C[idx] = out;
    };

    store(gr0, gc0, c00);
    store(gr0, gc1, c01);
    store(gr1, gc0, c02);
    store(gr1, gc1, c03);
    store(gr0, gc2, c10);
    store(gr0, gc3, c11);
    store(gr1, gc2, c12);
    store(gr1, gc3, c13);
}
`

type loopedTrainTCKernels struct {
	mod       uintptr
	nt, tn    uintptr
	nn        uintptr
	nt64      uintptr
	tn64      uintptr
	nn64      uintptr
	q4TGemmNN uintptr
	failed    bool
}

var (
	loopedTrainTCMu    sync.Mutex
	loopedTrainTCCache = map[uintptr]loopedTrainTCKernels{}
)

func init() {
	loopedLoRAForwardTCHook = func(m *ResidentExperts, r *RoutedQ4, td *loopedTrainDevice, x, a, b, dst []float32, batch, inDim, outDim, rank int, scale float32) (bool, error) {
		return m.loraForwardBatchTCLocked(r, td, x, a, b, dst, batch, inDim, outDim, rank, scale)
	}
	loopedLoRABackwardTCHook = func(m *ResidentExperts, r *RoutedQ4, td *loopedTrainDevice, x, dy, a, b, dA, dB, dx []float32, batch, inDim, outDim, rank int, scale float32) (bool, error) {
		return m.loraBackwardBatchTCLocked(r, td, x, dy, a, b, dA, dB, dx, batch, inDim, outDim, rank, scale)
	}
}

func loopedTrainTCEligible(r *RoutedQ4, batch int) bool {
	return r != nil && r.smMajor >= 8 && batch >= 8 && os.Getenv("EOS_LOOPED_TRAIN_NO_TC") != "1"
}

func loadLoopedTrainTCKernelsLocked(r *RoutedQ4) (loopedTrainTCKernels, bool) {
	if r == nil || r.smMajor < 8 || os.Getenv("EOS_LOOPED_TRAIN_NO_TC") == "1" {
		return loopedTrainTCKernels{failed: true}, false
	}
	key := r.ctx
	loopedTrainTCMu.Lock()
	defer loopedTrainTCMu.Unlock()
	if k, ok := loopedTrainTCCache[key]; ok {
		return k, !k.failed
	}
	mod, err := compileNVRTCModule(r, "eos_looped_train_tc.cu", loopedTrainTCSource)
	if err != nil {
		if os.Getenv("EOS_LOOPED_TC_DEBUG") == "1" {
			fmt.Fprintf(os.Stderr, "looped train TF32 TC NVRTC compile failed: %v\n", err)
		}
		k := loopedTrainTCKernels{failed: true}
		loopedTrainTCCache[key] = k
		return k, false
	}
	var k loopedTrainTCKernels
	k.mod = mod
	if routedCUDAError("eos_ltc_gemm_nt", r.d.function(&k.nt, mod, "eos_ltc_gemm_nt")) != nil ||
		routedCUDAError("eos_ltc_gemm_tn", r.d.function(&k.tn, mod, "eos_ltc_gemm_tn")) != nil ||
		routedCUDAError("eos_ltc_gemm_nn", r.d.function(&k.nn, mod, "eos_ltc_gemm_nn")) != nil ||
		routedCUDAError("eos_ltc_gemm_nt_64", r.d.function(&k.nt64, mod, "eos_ltc_gemm_nt_64")) != nil ||
		routedCUDAError("eos_ltc_gemm_tn_64", r.d.function(&k.tn64, mod, "eos_ltc_gemm_tn_64")) != nil ||
		routedCUDAError("eos_ltc_gemm_nn_64", r.d.function(&k.nn64, mod, "eos_ltc_gemm_nn_64")) != nil ||
		routedCUDAError("eos_ltc_q4_tgemm_nn", r.d.function(&k.q4TGemmNN, mod, "eos_ltc_q4_tgemm_nn")) != nil {
		k.failed = true
		loopedTrainTCCache[key] = k
		return k, false
	}
	loopedTrainTCCache[key] = k
	return k, true
}

func launchLoopedTrainTCGemm(r *RoutedQ4, fn32, fn64 uintptr, a, b, c uint64, M, N, K int, alpha float32, accum int) error {
	fn, bm, bn := fn32, 32, 32
	if M >= 64 && N >= 64 {
		fn, bm, bn = fn64, 64, 64
	}
	m32, n32, k32, a32 := int32(M), int32(N), int32(K), int32(accum)
	return r.gpuLaunch(fn, (N+bn-1)/bn, (M+bm-1)/bm, 128,
		unsafe.Pointer(&a), unsafe.Pointer(&b), unsafe.Pointer(&c),
		unsafe.Pointer(&m32), unsafe.Pointer(&n32), unsafe.Pointer(&k32),
		unsafe.Pointer(&alpha), unsafe.Pointer(&a32))
}

func launchLoopedTrainTCQ4TGemm(r *RoutedQ4, k loopedTrainTCKernels, a, weightQ4, c uint64, M, N, K int, alpha float32, accum int) error {
	m32, n32, k32, a32 := int32(M), int32(N), int32(K), int32(accum)
	return r.gpuLaunch(k.q4TGemmNN, (N+31)/32, (M+31)/32, 128,
		unsafe.Pointer(&a), unsafe.Pointer(&weightQ4), unsafe.Pointer(&c),
		unsafe.Pointer(&m32), unsafe.Pointer(&n32), unsafe.Pointer(&k32),
		unsafe.Pointer(&alpha), unsafe.Pointer(&a32))
}

// loraForwardBatchTCLocked runs dst += scale * (x @ A^T) @ B^T using TF32 Tensor Cores.
// Caller holds r.mu with the CUDA context current.
func (m *ResidentExperts) loraForwardBatchTCLocked(r *RoutedQ4, td *loopedTrainDevice, x, a, b, dst []float32, batch, inDim, outDim, rank int, scale float32) (bool, error) {
	if !loopedTrainTCEligible(r, batch) {
		return false, nil
	}
	k, ok := loadLoopedTrainTCKernelsLocked(r)
	if !ok {
		return false, nil
	}
	needX, needA, needB, needDst := batch*inDim, rank*inDim, outDim*rank, batch*outDim
	needH := batch * rank
	if err := td.ensureBuf(r, &td.xBuf, &td.capX, needX); err != nil {
		return false, err
	}
	if err := td.ensureBuf(r, &td.aBuf, &td.capA, needA); err != nil {
		return false, err
	}
	if err := td.ensureBuf(r, &td.bBuf, &td.capB, needB); err != nil {
		return false, err
	}
	if err := td.ensureBuf(r, &td.dstBuf, &td.capDst, needDst); err != nil {
		return false, err
	}
	if err := td.ensureBuf(r, &td.tcHBuf, &td.capTCH, needH); err != nil {
		return false, err
	}
	if err := uploadLoopedTrainF32(r, td.xBuf, x[:needX]); err != nil {
		return true, err
	}
	if err := uploadLoopedTrainF32(r, td.aBuf, a[:needA]); err != nil {
		return true, err
	}
	if err := uploadLoopedTrainF32(r, td.bBuf, b[:needB]); err != nil {
		return true, err
	}
	if err := uploadLoopedTrainF32(r, td.dstBuf, dst[:needDst]); err != nil {
		return true, err
	}
	// h[B, R] = x[B, in] @ A[R, in]^T
	if err := launchLoopedTrainTCGemm(r, k.nt, k.nt64, td.xBuf, td.aBuf, td.tcHBuf, batch, rank, inDim, 1.0, 0); err != nil {
		return true, err
	}
	// dst[B, out] += scale * h[B, R] @ B[out, R]^T
	if err := launchLoopedTrainTCGemm(r, k.nt, k.nt64, td.tcHBuf, td.bBuf, td.dstBuf, batch, outDim, rank, scale, 1); err != nil {
		return true, err
	}
	return true, downloadLoopedTrainF32(r, dst[:needDst], td.dstBuf)
}

// loraBackwardBatchTCLocked runs dB, dA, dx accumulation using TF32 Tensor Cores.
// Caller holds r.mu with the CUDA context current.
func (m *ResidentExperts) loraBackwardBatchTCLocked(r *RoutedQ4, td *loopedTrainDevice, x, dy, a, b, dA, dB, dx []float32, batch, inDim, outDim, rank int, scale float32) (bool, error) {
	if !loopedTrainTCEligible(r, batch) {
		return false, nil
	}
	k, ok := loadLoopedTrainTCKernelsLocked(r)
	if !ok {
		return false, nil
	}
	needX, needDY, needA, needB := batch*inDim, batch*outDim, rank*inDim, outDim*rank
	needDA, needDB, needDX := rank*inDim, outDim*rank, batch*inDim
	needH := batch * rank

	if err := td.ensureBuf(r, &td.xBuf, &td.capX, needX); err != nil {
		return false, err
	}
	if err := td.ensureBuf(r, &td.dyBuf, &td.capDY, needDY); err != nil {
		return false, err
	}
	if err := td.ensureBuf(r, &td.aBuf, &td.capA, needA); err != nil {
		return false, err
	}
	if err := td.ensureBuf(r, &td.bBuf, &td.capB, needB); err != nil {
		return false, err
	}
	if len(dB) > 0 {
		if err := td.ensureBuf(r, &td.tcHBuf, &td.capTCH, needH); err != nil {
			return false, err
		}
		if err := td.ensureBuf(r, &td.dBBuf, &td.capDB, needDB); err != nil {
			return false, err
		}
	}
	if len(dA) > 0 || len(dx) > 0 {
		if err := td.ensureBuf(r, &td.tcDHBuf, &td.capTCDH, needH); err != nil {
			return false, err
		}
	}
	if len(dA) > 0 {
		if err := td.ensureBuf(r, &td.dABuf, &td.capDA, needDA); err != nil {
			return false, err
		}
	}
	if len(dx) > 0 {
		if err := td.ensureBuf(r, &td.dxBuf, &td.capDX, needDX); err != nil {
			return false, err
		}
	}
	if err := uploadLoopedTrainF32(r, td.xBuf, x[:needX]); err != nil {
		return true, err
	}
	if err := uploadLoopedTrainF32(r, td.dyBuf, dy[:needDY]); err != nil {
		return true, err
	}
	if err := uploadLoopedTrainF32(r, td.aBuf, a[:needA]); err != nil {
		return true, err
	}
	if err := uploadLoopedTrainF32(r, td.bBuf, b[:needB]); err != nil {
		return true, err
	}
	if len(dB) > 0 {
		if err := uploadLoopedTrainF32(r, td.dBBuf, dB[:needDB]); err != nil {
			return true, err
		}
		// h[B, R] = x[B, in] @ A[R, in]^T
		if err := launchLoopedTrainTCGemm(r, k.nt, k.nt64, td.xBuf, td.aBuf, td.tcHBuf, batch, rank, inDim, 1.0, 0); err != nil {
			return true, err
		}
		// dB[out, R] += scale * dy[B, out]^T @ h[B, R]
		if err := launchLoopedTrainTCGemm(r, k.tn, k.tn64, td.dyBuf, td.tcHBuf, td.dBBuf, outDim, rank, batch, scale, 1); err != nil {
			return true, err
		}
	}
	if len(dA) > 0 || len(dx) > 0 {
		// dh[B, R] = scale * dy[B, out] @ B[out, R]
		if err := launchLoopedTrainTCGemm(r, k.nn, k.nn64, td.dyBuf, td.bBuf, td.tcDHBuf, batch, rank, outDim, scale, 0); err != nil {
			return true, err
		}
	}
	if len(dA) > 0 {
		if err := uploadLoopedTrainF32(r, td.dABuf, dA[:needDA]); err != nil {
			return true, err
		}
		// dA[R, in] += dh[B, R]^T @ x[B, in]
		if err := launchLoopedTrainTCGemm(r, k.tn, k.tn64, td.tcDHBuf, td.xBuf, td.dABuf, rank, inDim, batch, 1.0, 1); err != nil {
			return true, err
		}
	}
	if len(dx) > 0 {
		if err := uploadLoopedTrainF32(r, td.dxBuf, dx[:needDX]); err != nil {
			return true, err
		}
		// dx[B, in] += dh[B, R] @ A[R, in]
		if err := launchLoopedTrainTCGemm(r, k.nn, k.nn64, td.tcDHBuf, td.aBuf, td.dxBuf, batch, inDim, rank, 1.0, 1); err != nil {
			return true, err
		}
	}
	if len(dA) > 0 {
		if err := downloadLoopedTrainF32(r, dA[:needDA], td.dABuf); err != nil {
			return true, err
		}
	}
	if len(dB) > 0 {
		if err := downloadLoopedTrainF32(r, dB[:needDB], td.dBBuf); err != nil {
			return true, err
		}
	}
	if len(dx) > 0 {
		if err := downloadLoopedTrainF32(r, dx[:needDX], td.dxBuf); err != nil {
			return true, err
		}
	}
	return true, nil
}

// BackwardVocabHeadBatch computes dx[batch, hidden] = dLogits[batch, vocab] @ W_q4[vocab, hidden]
// using TF32 Tensor Cores when sm >= 80 and batch >= 8.
func (m *ResidentExperts) BackwardVocabHeadBatch(dx, dLogits []float32, batch int) error {
	if batch <= 0 {
		return nil
	}
	if batch == 1 {
		return m.BackwardVocabHead(dx, dLogits)
	}
	if m == nil || m.r == nil {
		return fmt.Errorf("looped CUDA device is not initialized")
	}
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || m.vocabWeights == 0 || len(dx) != batch*r.hidden || len(dLogits) != batch*m.vocabRows || r.hidden%64 != 0 {
		return fmt.Errorf("invalid looped vocab head batch backward: batch=%d lib=%d weights=%d dx=%d hidden=%d dLogits=%d vocabRows=%d",
			batch, r.lib, m.vocabWeights, len(dx), r.hidden, len(dLogits), m.vocabRows)
	}
	return r.withContext(func() error {
		td, terr := m.ensureLoopedTrainLocked()
		if terr != nil {
			return terr
		}
		if loopedTrainTCEligible(r, batch) {
			if k, ok := loadLoopedTrainTCKernelsLocked(r); ok {
				if err := td.ensureBuf(r, &td.vDLogitsBuf, &td.capVDL, batch*m.vocabRows); err != nil {
					return err
				}
				if err := td.ensureBuf(r, &td.vDxBuf, &td.capVDx, batch*r.hidden); err != nil {
					return err
				}
				if err := uploadLoopedTrainF32(r, td.vDLogitsBuf, dLogits); err != nil {
					return err
				}
				if err := launchLoopedTrainTCQ4TGemm(r, k, td.vDLogitsBuf, m.vocabWeights, td.vDxBuf, batch, r.hidden, m.vocabRows, 1.0, 0); err != nil {
					return err
				}
				return downloadLoopedTrainF32(r, dx, td.vDxBuf)
			}
		}
		if !td.bwdReady {
			return fmt.Errorf("looped vocab head backward kernels unavailable: %w", errLoopedTrainGPUUnavailable)
		}
		if err := td.ensureBuf(r, &td.vDLogitsBuf, &td.capVDL, m.vocabRows); err != nil {
			return err
		}
		if err := td.ensureBuf(r, &td.vDxBuf, &td.capVDx, r.hidden); err != nil {
			return err
		}
		weight, x, dst := m.vocabWeights, td.vDLogitsBuf, td.vDxBuf
		rows, cols := int32(m.vocabRows), int32(r.hidden)
		gy := min(64, max(1, (m.vocabRows+255)/256))
		for b := 0; b < batch; b++ {
			if err := uploadLoopedTrainF32(r, td.vDLogitsBuf, dLogits[b*m.vocabRows:(b+1)*m.vocabRows]); err != nil {
				return err
			}
			if err := routedCUDAError("zero looped vocab dx", r.d.memset32(td.vDxBuf, 0, uintptr(r.hidden))); err != nil {
				return err
			}
			if err := r.gpuLaunch(td.kQ4TMatvec, r.hidden/64, gy, 128,
				unsafe.Pointer(&weight), unsafe.Pointer(&x), unsafe.Pointer(&dst),
				unsafe.Pointer(&rows), unsafe.Pointer(&cols)); err != nil {
				return err
			}
			if err := downloadLoopedTrainF32(r, dx[b*r.hidden:(b+1)*r.hidden], td.vDxBuf); err != nil {
				return err
			}
		}
		return nil
	})
}

// BackwardLoopedProjBatchGPU applies a batched Q4 looped projection transpose
// dx[batch, cols] = dy[batch, rows] @ W_q4[rows, cols] using TF32 Tensor Cores
// when sm >= 80 and batch >= 8, falling back to scalar kQ4TMatvec otherwise.
func (m *ResidentExperts) BackwardLoopedProjBatchGPU(layer int, proj string, dy, dx []float32, batch int) (bool, error) {
	if batch <= 0 {
		return true, nil
	}
	if batch == 1 {
		return m.BackwardLoopedProjGPU(layer, proj, dy, dx)
	}
	if m == nil || m.r == nil {
		return false, nil
	}
	ld := m.loopedDevice()
	if ld == nil || layer < 0 || layer >= len(ld.layers) {
		return false, nil
	}
	var p loopedProjDev
	switch proj {
	case "wo":
		p = ld.layers[layer].wo
	case "wq":
		p = ld.layers[layer].wq
	case "wk":
		p = ld.layers[layer].wk
	case "wv":
		p = ld.layers[layer].wv
	case "gate_attn":
		p = ld.layers[layer].gateAttn
	case "wr":
		p = ld.layers[layer].wr
	default:
		return false, nil
	}
	if !p.valid || !p.isQ4 || p.cols%64 != 0 || len(dy) < batch*p.rows || len(dx) < batch*p.cols {
		return false, nil
	}
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return false, nil
	}
	handled := false
	err := r.withContext(func() error {
		td, terr := m.ensureLoopedTrainLocked()
		if terr != nil {
			return terr
		}
		if loopedTrainTCEligible(r, batch) {
			if k, ok := loadLoopedTrainTCKernelsLocked(r); ok {
				if err := td.ensureBuf(r, &td.projDyBuf, &td.capProjDy, batch*p.rows); err != nil {
					return err
				}
				if err := td.ensureBuf(r, &td.projDxBuf, &td.capProjDx, batch*p.cols); err != nil {
					return err
				}
				if err := uploadLoopedTrainF32(r, td.projDyBuf, dy[:batch*p.rows]); err != nil {
					return err
				}
				if err := launchLoopedTrainTCQ4TGemm(r, k, td.projDyBuf, p.ptr, td.projDxBuf, batch, p.cols, p.rows, 1.0, 0); err != nil {
					return err
				}
				if err := downloadLoopedTrainF32(r, dx[:batch*p.cols], td.projDxBuf); err != nil {
					return err
				}
				handled = true
				return nil
			}
		}
		if !td.bwdReady {
			return nil
		}
		if err := td.ensureBuf(r, &td.projDyBuf, &td.capProjDy, p.rows); err != nil {
			return err
		}
		if err := td.ensureBuf(r, &td.projDxBuf, &td.capProjDx, p.cols); err != nil {
			return err
		}
		weight, x, dst := p.ptr, td.projDyBuf, td.projDxBuf
		rows, cols := int32(p.rows), int32(p.cols)
		gy := min(64, max(1, (p.rows+255)/256))
		for b := 0; b < batch; b++ {
			if err := uploadLoopedTrainF32(r, td.projDyBuf, dy[b*p.rows:(b+1)*p.rows]); err != nil {
				return err
			}
			if err := routedCUDAError("zero looped projection dx", r.d.memset32(td.projDxBuf, 0, uintptr(p.cols))); err != nil {
				return err
			}
			if err := r.gpuLaunch(td.kQ4TMatvec, p.cols/64, gy, 128,
				unsafe.Pointer(&weight), unsafe.Pointer(&x), unsafe.Pointer(&dst),
				unsafe.Pointer(&rows), unsafe.Pointer(&cols)); err != nil {
				return err
			}
			if err := downloadLoopedTrainF32(r, dx[b*p.cols:(b+1)*p.cols], td.projDxBuf); err != nil {
				return err
			}
		}
		handled = true
		return nil
	})
	if errors.Is(err, errLoopedTrainGPUUnavailable) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return handled, nil
}
