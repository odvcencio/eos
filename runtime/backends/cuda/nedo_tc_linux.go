//go:build linux && (amd64 || arm64)

package cuda

import (
	"os"
	"sync"
)

// Pure-Go NVRTC sm_80+ TF32 Tensor Core dense GEMM for NeDO:
// y[n, width] = act(x[n, inner] * w[inner, width] + bias[width]) + residual[n, width]
// Uses mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 on SM80+.
const nedoTCSource = `
static __device__ __forceinline__ float nedo_tc_gelu(float x) {
    float cube = x * x * x;
    float a = 0.7978845608f * (x + 0.044715f * cube);
    return (0.5f * x) * (1.0f + (float)tanh((double)a));
}

static __device__ __forceinline__ unsigned int nedo_to_tf32(float v) {
    unsigned int r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
}

static __device__ __forceinline__ void nedo_mma_tf32_m16n8k8(
        float& d0, float& d1, float& d2, float& d3,
        unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
        unsigned int b0, unsigned int b1) {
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

static __device__ __forceinline__ void nedo_load_tf32_f4(unsigned int* dst, const float* src) {
    float4 v = __ldg(reinterpret_cast<const float4*>(src));
    dst[0] = nedo_to_tf32(v.x);
    dst[1] = nedo_to_tf32(v.y);
    dst[2] = nedo_to_tf32(v.z);
    dst[3] = nedo_to_tf32(v.w);
}

// Tile: BM=32 rows x BN=32 cols, BK=32 fast path (when inner%32==0 && width%4==0 && aligned)
// with BK=16 fallback. 4 warps (128 threads, 2x2 warps).
// Each warp owns 16 rows x 16 cols (2 m16n8k8 tiles = 8 FP32 accumulators).
extern "C" __global__ __launch_bounds__(128, 6) void nedo_dense_tc(
        const float* __restrict__ x,
        const float* __restrict__ w,
        const float* __restrict__ bias,
        float* __restrict__ y,
        const float* __restrict__ residual,
        int n, int inner, int width, int activate) {
    __shared__ __align__(16) unsigned int sX[32][36]; // [row][k] as TF32 bits
    __shared__ __align__(16) unsigned int sW[32][36]; // [k][col] as TF32 bits

    const int rowBase = blockIdx.x * 32;
    const int colBase = blockIdx.y * 32;
    if (rowBase >= n || colBase >= width) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lt = lane & 3;
    const int wRow = (warp >> 1) * 16; // 0 or 16
    const int wCol = (warp & 1) * 16;  // 0 or 16

    const bool fastK32 = ((inner & 31) == 0) && ((width & 3) == 0) &&
        ((((size_t)x | (size_t)w) & 15u) == 0u);

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    if (fastK32) {
        const int vRow = tid >> 3;        // 0..15
        const int vCol4 = (tid & 7) << 2; // 0,4,8..28
        for (int k0 = 0; k0 < inner; k0 += 32) {
            #pragma unroll
            for (int p = 0; p < 2; p++) {
                const int r = vRow + p * 16;
                const int gr = rowBase + r;
                if (gr < n) {
                    nedo_load_tf32_f4(&sX[r][vCol4], x + (size_t)gr * inner + k0 + vCol4);
                } else {
                    *reinterpret_cast<uint4*>(&sX[r][vCol4]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            #pragma unroll
            for (int p = 0; p < 2; p++) {
                const int kr = vRow + p * 16;
                const int gc = colBase + vCol4;
                if (gc < width) {
                    nedo_load_tf32_f4(&sW[kr][vCol4], w + (size_t)(k0 + kr) * width + gc);
                } else {
                    *reinterpret_cast<uint4*>(&sW[kr][vCol4]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {
                const int r0 = wRow + gid;
                const int r1 = r0 + 8;
                const unsigned int a0 = sX[r0][ks + lt];
                const unsigned int a1 = sX[r1][ks + lt];
                const unsigned int a2 = sX[r0][ks + lt + 4];
                const unsigned int a3 = sX[r1][ks + lt + 4];

                const int col0 = wCol + gid;
                nedo_mma_tf32_m16n8k8(c00, c01, c02, c03, a0, a1, a2, a3,
                    sW[ks + lt][col0], sW[ks + lt + 4][col0]);

                const int col1 = wCol + 8 + gid;
                nedo_mma_tf32_m16n8k8(c10, c11, c12, c13, a0, a1, a2, a3,
                    sW[ks + lt][col1], sW[ks + lt + 4][col1]);
            }
            __syncthreads();
        }
    } else {
        for (int k0 = 0; k0 < inner; k0 += 16) {
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                const int idx = tid + p * 128;
                const int r = idx >> 4;
                const int c = idx & 15;
                const int gr = rowBase + r;
                const float val = (gr < n) ? __ldg(x + (size_t)gr * inner + k0 + c) : 0.0f;
                sX[r][c] = nedo_to_tf32(val);
            }
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                const int idx = tid + p * 128;
                const int kr = idx >> 5;
                const int cc = idx & 31;
                const int gc = colBase + cc;
                const float val = (gc < width) ? __ldg(w + (size_t)(k0 + kr) * width + gc) : 0.0f;
                sW[kr][cc] = nedo_to_tf32(val);
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 16; ks += 8) {
                const int r0 = wRow + gid;
                const int r1 = r0 + 8;
                const unsigned int a0 = sX[r0][ks + lt];
                const unsigned int a1 = sX[r1][ks + lt];
                const unsigned int a2 = sX[r0][ks + lt + 4];
                const unsigned int a3 = sX[r1][ks + lt + 4];

                const int col0 = wCol + gid;
                nedo_mma_tf32_m16n8k8(c00, c01, c02, c03, a0, a1, a2, a3,
                    sW[ks + lt][col0], sW[ks + lt + 4][col0]);

                const int col1 = wCol + 8 + gid;
                nedo_mma_tf32_m16n8k8(c10, c11, c12, c13, a0, a1, a2, a3,
                    sW[ks + lt][col1], sW[ks + lt + 4][col1]);
            }
            __syncthreads();
        }
    }

    const int gr0 = rowBase + wRow + gid;
    const int gr1 = gr0 + 8;
    const int gc0 = colBase + wCol + lt * 2;
    const int gc1 = gc0 + 1;
    const int gc2 = gc0 + 8;
    const int gc3 = gc2 + 1;

    float b0 = (gc0 < width) ? __ldg(bias + gc0) : 0.0f;
    float b1 = (gc1 < width) ? __ldg(bias + gc1) : 0.0f;
    float b2 = (gc2 < width) ? __ldg(bias + gc2) : 0.0f;
    float b3 = (gc3 < width) ? __ldg(bias + gc3) : 0.0f;

    auto epilogue = [&](int gr, int gc, float v, float bv) {
        if (gr >= n || gc >= width) return;
        float val = v + bv;
        if (activate) val = nedo_tc_gelu(val);
        const size_t idx = (size_t)gr * width + gc;
        if (residual != nullptr) val = residual[idx] + val;
        y[idx] = val;
    };

    epilogue(gr0, gc0, c00, b0);
    epilogue(gr0, gc1, c01, b1);
    epilogue(gr1, gc0, c02, b0);
    epilogue(gr1, gc1, c03, b1);
    epilogue(gr0, gc2, c10, b2);
    epilogue(gr0, gc3, c11, b3);
    epilogue(gr1, gc2, c12, b2);
    epilogue(gr1, gc3, c13, b3);
}
`

type nedoTCEntry struct {
	mod    uintptr
	fn     uintptr
	failed bool
}

var (
	nedoTCMu    sync.Mutex
	nedoTCCache = map[uintptr]nedoTCEntry{}
)

func init() {
	nedoDenseTCHook = func(r *RoutedQ4) uintptr {
		return r.nedoDenseTCFn()
	}
}

func (r *RoutedQ4) nedoDenseTCFn() uintptr {
	if r == nil || r.smMajor < 8 || os.Getenv("EOS_NEDO_NO_TC") == "1" {
		return 0
	}
	nedoTCMu.Lock()
	defer nedoTCMu.Unlock()
	if e, ok := nedoTCCache[r.module]; ok {
		if e.failed {
			return 0
		}
		return e.fn
	}
	mod, err := compileNVRTCModule(r, "eos_nedo_tc.cu", nedoTCSource)
	if err != nil {
		nedoTCCache[r.module] = nedoTCEntry{failed: true}
		return 0
	}
	var fn uintptr
	if err := routedCUDAError("nedo_dense_tc", r.d.function(&fn, mod, "nedo_dense_tc")); err != nil {
		_ = r.d.unload(mod)
		nedoTCCache[r.module] = nedoTCEntry{failed: true}
		return 0
	}
	nedoTCCache[r.module] = nedoTCEntry{mod: mod, fn: fn}
	return fn
}
