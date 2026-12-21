//go:build linux && (amd64 || arm64)

package cuda

import (
	"fmt"
	"os"
	"runtime"
	"sync"
	"unsafe"
)

// Pure-Go NVRTC sm_80+ TF32 Tensor Core GEMM for NeuCodec:
// dst[N, M] = input[N, K] * weight[M, K]^T + bias[M] (optional SiLU & addDst).
// Matches eos_neucodec_gemm_f32 argument signature exactly:
//   (weight, input, bias, dst, M, N, K, silu, addDst)
// Uses mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32.
const neuCodecTCSource = `
static __device__ __forceinline__ float nc_tc_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ unsigned int nc_to_tf32(float v) {
    unsigned int r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
}

static __device__ __forceinline__ void nc_mma_tf32_m16n8k8(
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

// Coalesced float4 loader helper: loads 1 float4 from src into dst[0..3] as TF32 bits.
static __device__ __forceinline__ void nc_load_tf32_f4(unsigned int* dst, const float* src) {
    float4 v = __ldg(reinterpret_cast<const float4*>(src));
    dst[0] = nc_to_tf32(v.x);
    dst[1] = nc_to_tf32(v.y);
    dst[2] = nc_to_tf32(v.z);
    dst[3] = nc_to_tf32(v.w);
}

// Tile: BM_N=16 frames x BN_M=64 out channels, BK=16, 4 warps (128 threads).
// Coalesced float4 loads when K%16==0 and aligned; zero wasted rows even when N=16.
extern "C" __global__ __launch_bounds__(128, 6) void eos_neucodec_gemm_tc(
        const float* __restrict__ weight,
        const float* __restrict__ input,
        const float* __restrict__ bias,
        float* __restrict__ dst,
        int M, int N, int K, int silu, int addDst) {
    __shared__ __align__(16) unsigned int sX[16][20]; // [n][k]
    __shared__ __align__(16) unsigned int sW[64][20]; // [m][k]

    const int firstM = blockIdx.x * 64;
    const int firstN = blockIdx.y * 16;
    if (firstM >= M || firstN >= N) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lt = lane & 3;
    const int wM = warp * 16;
    const int vRow = tid >> 2;       // 0..31
    const int vCol4 = (tid & 3) << 2; // 0, 4, 8, 12

    const bool aligned = ((((size_t)weight | (size_t)input) & 15u) == 0u);

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        if (aligned) {
            if (vRow < 16) {
                const int gn = firstN + vRow;
                if (gn < N) {
                    nc_load_tf32_f4(&sX[vRow][vCol4], input + (size_t)gn * K + k0 + vCol4);
                } else {
                    *reinterpret_cast<uint4*>(&sX[vRow][vCol4]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            #pragma unroll
            for (int p = 0; p < 2; p++) {
                const int lm = vRow + p * 32;
                const int gm = firstM + lm;
                if (gm < M) {
                    nc_load_tf32_f4(&sW[lm][vCol4], weight + (size_t)gm * K + k0 + vCol4);
                } else {
                    *reinterpret_cast<uint4*>(&sW[lm][vCol4]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 2; p++) {
                const int idx = tid + p * 128;
                const int ln = idx >> 4;
                const int lk = idx & 15;
                const int gn = firstN + ln;
                sX[ln][lk] = (gn < N) ? nc_to_tf32(__ldg(input + (size_t)gn * K + k0 + lk)) : 0u;
            }
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                const int idx = tid + p * 128;
                const int lm = idx >> 4;
                const int lk = idx & 15;
                const int gm = firstM + lm;
                sW[lm][lk] = (gm < M) ? nc_to_tf32(__ldg(weight + (size_t)gm * K + k0 + lk)) : 0u;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            const unsigned int a0 = sX[gid][ks + lt];
            const unsigned int a1 = sX[gid + 8][ks + lt];
            const unsigned int a2 = sX[gid][ks + lt + 4];
            const unsigned int a3 = sX[gid + 8][ks + lt + 4];

            const int m0 = wM + gid;
            nc_mma_tf32_m16n8k8(c00, c01, c02, c03, a0, a1, a2, a3,
                sW[m0][ks + lt], sW[m0][ks + lt + 4]);

            const int m1 = wM + 8 + gid;
            nc_mma_tf32_m16n8k8(c10, c11, c12, c13, a0, a1, a2, a3,
                sW[m1][ks + lt], sW[m1][ks + lt + 4]);
        }
        __syncthreads();
    }

    const int gn0 = firstN + gid;
    const int gn1 = gn0 + 8;
    const int gm0 = firstM + wM + lt * 2;
    const int gm1 = gm0 + 1;
    const int gm2 = gm0 + 8;
    const int gm3 = gm2 + 1;

    float b0 = (bias != nullptr && gm0 < M) ? __ldg(bias + gm0) : 0.0f;
    float b1 = (bias != nullptr && gm1 < M) ? __ldg(bias + gm1) : 0.0f;
    float b2 = (bias != nullptr && gm2 < M) ? __ldg(bias + gm2) : 0.0f;
    float b3 = (bias != nullptr && gm3 < M) ? __ldg(bias + gm3) : 0.0f;

    auto store = [&](int gn, int gm, float v, float bv) {
        if (gn >= N || gm >= M) return;
        float val = v + bv;
        if (silu) val = nc_tc_silu(val);
        const size_t idx = (size_t)gn * M + gm;
        if (addDst) dst[idx] += val;
        else dst[idx] = val;
    };

    store(gn0, gm0, c00, b0);
    store(gn0, gm1, c01, b1);
    store(gn1, gm0, c02, b0);
    store(gn1, gm1, c03, b1);
    store(gn0, gm2, c10, b2);
    store(gn0, gm3, c11, b3);
    store(gn1, gm2, c12, b2);
    store(gn1, gm3, c13, b3);
}

// High-throughput tile for N >= 32: BM_N=32 frames x BN_M=64 out channels, BK=32 (when K%32==0).
// Uses coalesced 128-bit float4 global loads, 4x m16n8k8 steps per barrier, 2x weight reuse across frames.
extern "C" __global__ __launch_bounds__(128, 4) void eos_neucodec_gemm_tc_32x64(
        const float* __restrict__ weight,
        const float* __restrict__ input,
        const float* __restrict__ bias,
        float* __restrict__ dst,
        int M, int N, int K, int silu, int addDst) {
    __shared__ __align__(16) unsigned int sX[32][36];
    __shared__ __align__(16) unsigned int sW[64][36];

    const int firstM = blockIdx.x * 64;
    const int firstN = blockIdx.y * 32;
    if (firstM >= M || firstN >= N) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lt = lane & 3;
    const int wN = (warp >> 1) * 16; // 0 or 16
    const int wM = (warp & 1) * 32;  // 0 or 32

    const int vRow = tid >> 3;        // 0..15
    const int vCol4 = (tid & 7) << 2; // 0,4,8,12,16,20,24,28
    const bool fastK32 = ((K & 31) == 0) && ((((size_t)weight | (size_t)input) & 15u) == 0u);

    float acc[4][4] = {};

    if (fastK32) {
        for (int k0 = 0; k0 < K; k0 += 32) {
            #pragma unroll
            for (int p = 0; p < 2; p++) {
                const int ln = vRow + p * 16;
                const int gn = firstN + ln;
                if (gn < N) {
                    nc_load_tf32_f4(&sX[ln][vCol4], input + (size_t)gn * K + k0 + vCol4);
                } else {
                    *reinterpret_cast<uint4*>(&sX[ln][vCol4]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                const int lm = vRow + p * 16;
                const int gm = firstM + lm;
                if (gm < M) {
                    nc_load_tf32_f4(&sW[lm][vCol4], weight + (size_t)gm * K + k0 + vCol4);
                } else {
                    *reinterpret_cast<uint4*>(&sW[lm][vCol4]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {
                const unsigned int a0 = sX[wN + gid][ks + lt];
                const unsigned int a1 = sX[wN + gid + 8][ks + lt];
                const unsigned int a2 = sX[wN + gid][ks + lt + 4];
                const unsigned int a3 = sX[wN + gid + 8][ks + lt + 4];

                #pragma unroll
                for (int mi = 0; mi < 4; mi++) {
                    const int mIdx = wM + mi * 8 + gid;
                    nc_mma_tf32_m16n8k8(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3],
                        a0, a1, a2, a3, sW[mIdx][ks + lt], sW[mIdx][ks + lt + 4]);
                }
            }
            __syncthreads();
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += 16) {
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                const int idx = tid + p * 128;
                const int ln = idx >> 4;
                const int lk = idx & 15;
                const int gn = firstN + ln;
                sX[ln][lk] = (gn < N) ? nc_to_tf32(__ldg(input + (size_t)gn * K + k0 + lk)) : 0u;
            }
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                const int idx = tid + p * 128;
                const int lm = idx >> 4;
                const int lk = idx & 15;
                const int gm = firstM + lm;
                sW[lm][lk] = (gm < M) ? nc_to_tf32(__ldg(weight + (size_t)gm * K + k0 + lk)) : 0u;
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 16; ks += 8) {
                const unsigned int a0 = sX[wN + gid][ks + lt];
                const unsigned int a1 = sX[wN + gid + 8][ks + lt];
                const unsigned int a2 = sX[wN + gid][ks + lt + 4];
                const unsigned int a3 = sX[wN + gid + 8][ks + lt + 4];

                #pragma unroll
                for (int mi = 0; mi < 4; mi++) {
                    const int mIdx = wM + mi * 8 + gid;
                    nc_mma_tf32_m16n8k8(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3],
                        a0, a1, a2, a3, sW[mIdx][ks + lt], sW[mIdx][ks + lt + 4]);
                }
            }
            __syncthreads();
        }
    }

    const int gn0 = firstN + wN + gid;
    const int gn1 = gn0 + 8;
    #pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        const int gm0 = firstM + wM + mi * 8 + lt * 2;
        const int gm1 = gm0 + 1;
        const float b0 = (bias != nullptr && gm0 < M) ? __ldg(bias + gm0) : 0.0f;
        const float b1 = (bias != nullptr && gm1 < M) ? __ldg(bias + gm1) : 0.0f;

        auto store = [&](int gn, int gm, float v, float bv) {
            if (gn >= N || gm >= M) return;
            float val = v + bv;
            if (silu) val = nc_tc_silu(val);
            const size_t idx = (size_t)gn * M + gm;
            if (addDst) dst[idx] += val;
            else dst[idx] = val;
        };

        store(gn0, gm0, acc[mi][0], b0);
        store(gn0, gm1, acc[mi][1], b1);
        store(gn1, gm0, acc[mi][2], b0);
        store(gn1, gm1, acc[mi][3], b1);
    }
}
`

type neuCodecTCEntry struct {
	mod       uintptr
	gemm16x64 uintptr
	gemm32x64 uintptr
	failed    bool
}

var (
	neuCodecTCMu    sync.Mutex
	neuCodecTCCache = map[uintptr]neuCodecTCEntry{}
)

func compileNeuCodecTCModule(c *NeuCodecCUDA, smMajor, smMinor int) (neuCodecTCEntry, error) {
	if smMajor < 8 || os.Getenv("EOS_NEUCODEC_NO_TC") == "1" {
		return neuCodecTCEntry{failed: true}, nil
	}
	api, err := loadNVRTC()
	if err != nil {
		return neuCodecTCEntry{failed: true}, err
	}
	archs := []string{
		fmt.Sprintf("--gpu-architecture=compute_%d%d", smMajor, smMinor),
		"--gpu-architecture=compute_80",
	}
	var lastErr error
	for _, archOpt := range archs {
		var prog uintptr
		if res := api.createProgram(&prog, neuCodecTCSource, "eos_neucodec_tc.cu", 0, nil, nil); res != nvrtcSuccess {
			return neuCodecTCEntry{failed: true}, fmt.Errorf("nvrtcCreateProgram(neucodec_tc): %s", api.getErrorString(res))
		}
		opts := []string{"--std=c++14", archOpt}
		cOpts := make([][]byte, len(opts))
		ptrs := make([]*byte, len(opts))
		for i, opt := range opts {
			b := append([]byte(opt), 0)
			cOpts[i] = b
			ptrs[i] = &b[0]
		}
		res := api.compileProgram(prog, int32(len(ptrs)), unsafe.Pointer(&ptrs[0]))
		runtime.KeepAlive(cOpts)
		runtime.KeepAlive(ptrs)
		if res != nvrtcSuccess {
			var logSize uintptr
			api.getLogSize(prog, &logSize)
			var logStr string
			if logSize > 1 {
				logBuf := make([]byte, logSize)
				api.getLog(prog, &logBuf[0])
				logStr = string(logBuf[:logSize-1])
			}
			api.destroyProgram(&prog)
			lastErr = fmt.Errorf("nvrtcCompileProgram(neucodec_tc, %s): %s\n%s", archOpt, api.getErrorString(res), logStr)
			continue
		}
		var ptxSize uintptr
		if res := api.getPTXSize(prog, &ptxSize); res != nvrtcSuccess {
			api.destroyProgram(&prog)
			return neuCodecTCEntry{failed: true}, fmt.Errorf("nvrtcGetPTXSize(neucodec_tc): %s", api.getErrorString(res))
		}
		ptx := make([]byte, ptxSize)
		if res := api.getPTX(prog, &ptx[0]); res != nvrtcSuccess {
			api.destroyProgram(&prog)
			return neuCodecTCEntry{failed: true}, fmt.Errorf("nvrtcGetPTX(neucodec_tc): %s", api.getErrorString(res))
		}
		api.destroyProgram(&prog)
		var mod uintptr
		if err := routedCUDAError("cuModuleLoadData(neucodec_tc)", c.d.load(&mod, string(ptx))); err != nil {
			return neuCodecTCEntry{failed: true}, err
		}
		e := neuCodecTCEntry{mod: mod}
		if err := routedCUDAError("eos_neucodec_gemm_tc", c.d.function(&e.gemm16x64, mod, "eos_neucodec_gemm_tc")); err != nil {
			_ = c.d.unload(mod)
			return neuCodecTCEntry{failed: true}, err
		}
		if err := routedCUDAError("eos_neucodec_gemm_tc_32x64", c.d.function(&e.gemm32x64, mod, "eos_neucodec_gemm_tc_32x64")); err != nil {
			_ = c.d.unload(mod)
			return neuCodecTCEntry{failed: true}, err
		}
		return e, nil
	}
	return neuCodecTCEntry{failed: true}, lastErr
}

func init() {
	neuCodecTCInitHook = func(c *NeuCodecCUDA, smMajor, smMinor int) {
		c.initTCKernelsLocked(smMajor, smMinor)
	}
}

func (c *NeuCodecCUDA) initTCKernelsLocked(smMajor, smMinor int) {
	if smMajor < 8 || os.Getenv("EOS_NEUCODEC_NO_TC") == "1" {
		return
	}
	neuCodecTCMu.Lock()
	if e, ok := neuCodecTCCache[c.ctx]; ok {
		neuCodecTCMu.Unlock()
		if !e.failed {
			c.gemmTCFn = e.gemm16x64
			c.gemmTC32x64Fn = e.gemm32x64
		}
		return
	}
	neuCodecTCMu.Unlock()

	e, _ := compileNeuCodecTCModule(c, smMajor, smMinor)
	neuCodecTCMu.Lock()
	neuCodecTCCache[c.ctx] = e
	neuCodecTCMu.Unlock()
	if !e.failed {
		c.gemmTCFn = e.gemm16x64
		c.gemmTC32x64Fn = e.gemm32x64
	}
}
