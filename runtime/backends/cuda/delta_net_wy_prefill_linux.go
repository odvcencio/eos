//go:build linux && (amd64 || arm64)

package cuda

import (
	"fmt"
	"os"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
	"m31labs.dev/eos/internal/nvrtcguard"
)

const (
	deltaNetWYChunkSize  = 32
	deltaNetWYMaxChunks  = 16 // 512 tokens per macro-batch
	deltaNetWYHeadWidth  = 128
	deltaNetWYMinTokens  = 32
	nvrtcSuccess         = 0
	nvrtcMaxArchFallback = 2
)

type nvrtcFuncs struct {
	lib            uintptr
	createProgram  func(*uintptr, string, string, int32, unsafe.Pointer, unsafe.Pointer) int32
	compileProgram func(uintptr, int32, unsafe.Pointer) int32
	getLogSize     func(uintptr, *uintptr) int32
	getLog         func(uintptr, *byte) int32
	getPTXSize     func(uintptr, *uintptr) int32
	getPTX         func(uintptr, *byte) int32
	destroyProgram func(*uintptr) int32
	getErrorString func(int32) string
}

var (
	nvrtcOnce sync.Once
	nvrtcAPI  *nvrtcFuncs
	nvrtcErr  error
)

func loadNVRTC() (*nvrtcFuncs, error) {
	nvrtcOnce.Do(func() {
		candidates := []string{
			"libnvrtc.so",
			"libnvrtc.so.13",
			"libnvrtc.so.12",
			"/usr/local/cuda/lib64/libnvrtc.so",
		}
		var lib uintptr
		var lastErr error
		for _, name := range candidates {
			h, err := purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_LOCAL)
			if err == nil {
				lib = h
				break
			}
			lastErr = err
		}
		if lib == 0 {
			nvrtcErr = fmt.Errorf("load libnvrtc: %w", lastErr)
			return
		}
		api := &nvrtcFuncs{lib: lib}
		for _, sym := range []struct {
			name string
			fn   any
		}{
			{"nvrtcCreateProgram", &api.createProgram},
			{"nvrtcCompileProgram", &api.compileProgram},
			{"nvrtcGetProgramLogSize", &api.getLogSize},
			{"nvrtcGetProgramLog", &api.getLog},
			{"nvrtcGetPTXSize", &api.getPTXSize},
			{"nvrtcGetPTX", &api.getPTX},
			{"nvrtcDestroyProgram", &api.destroyProgram},
			{"nvrtcGetErrorString", &api.getErrorString},
		} {
			addr, err := purego.Dlsym(lib, sym.name)
			if err != nil {
				_ = purego.Dlclose(lib)
				nvrtcErr = fmt.Errorf("load NVRTC symbol %s: %w", sym.name, err)
				return
			}
			purego.RegisterFunc(sym.fn, addr)
		}
		api.compileProgram = nvrtcguard.Wrap(api.compileProgram)
		nvrtcAPI = api
	})
	return nvrtcAPI, nvrtcErr
}

// compileNVRTCModule compiles self-contained CUDA C++ source via pure-Go libnvrtc
// and loads the resulting PTX into the active CUDA context.
func compileNVRTCModule(r *RoutedQ4, unitName, src string, extraOpts ...string) (uintptr, error) {
	ptx, err := compileNVRTCPTX(r, unitName, src, extraOpts...)
	if err != nil {
		return 0, err
	}
	return loadNVRTCPTX(r, unitName, ptx)
}

func loadNVRTCPTX(r *RoutedQ4, unitName, ptx string) (uintptr, error) {
	var mod uintptr
	if err := routedCUDAError("cuModuleLoadData(NVRTC "+unitName+")", r.d.load(&mod, ptx)); err != nil {
		return 0, err
	}
	return mod, nil
}

func compileNVRTCPTX(r *RoutedQ4, unitName, src string, extraOpts ...string) (string, error) {
	api, err := loadNVRTC()
	if err != nil {
		return "", err
	}
	archs := make([]string, 0, nvrtcMaxArchFallback+1)
	if r.smMajor >= 7 {
		archs = append(archs, fmt.Sprintf("--gpu-architecture=compute_%d%d", r.smMajor, r.smMinor))
	}
	archs = append(archs, "--gpu-architecture=compute_80", "--gpu-architecture=compute_75")

	var lastErr error
	for _, archOpt := range archs {
		var prog uintptr
		if res := api.createProgram(&prog, src, unitName, 0, nil, nil); res != nvrtcSuccess {
			return "", fmt.Errorf("nvrtcCreateProgram(%s): %s", unitName, api.getErrorString(res))
		}
		opts := make([]string, 0, 2+len(extraOpts))
		opts = append(opts, "--std=c++14", archOpt)
		opts = append(opts, extraOpts...)
		cOpts := make([][]byte, len(opts))
		ptrs := make([]*byte, len(opts))
		for i, opt := range opts {
			b := make([]byte, len(opt)+1)
			copy(b, opt)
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
			lastErr = fmt.Errorf("nvrtcCompileProgram(%s, %s): %s\n%s", unitName, archOpt, api.getErrorString(res), logStr)
			continue
		}
		var ptxSize uintptr
		if res := api.getPTXSize(prog, &ptxSize); res != nvrtcSuccess {
			api.destroyProgram(&prog)
			return "", fmt.Errorf("nvrtcGetPTXSize(%s): %s", unitName, api.getErrorString(res))
		}
		ptx := make([]byte, ptxSize)
		if res := api.getPTX(prog, &ptx[0]); res != nvrtcSuccess {
			api.destroyProgram(&prog)
			return "", fmt.Errorf("nvrtcGetPTX(%s): %s", unitName, api.getErrorString(res))
		}
		api.destroyProgram(&prog)
		return string(ptx), nil
	}
	return "", lastErr
}

const deltaNetWYSource = `
static __device__ __forceinline__ float wy_state_load(const float* p) { return *p; }
static __device__ __forceinline__ void wy_state_store(float* p, float v) { *p = v; }

static __device__ __forceinline__ float wy_state_load(const unsigned short* p) {
    unsigned short h = __ldg(p);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
static __device__ __forceinline__ void wy_state_store(unsigned short* p, float v) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    *p = h;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ unsigned int f32_to_tf32(float x) {
    unsigned int r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
static __device__ __forceinline__ void mma_tf32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Stage 1 (parallel over all chunks x valueHeads):
// Exact C=32 chunked WY factorization using parallel warp scan, TF32 Tensor Cores
// (on sm_80+), and 5-step parallel block-triangular inversion for M = (I+A)^(-1).
// Per-head fallback if any decay is outside (0, 1] or logG[L-1] < -20.0f.
// Grid: (numChunks, valueHeads), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(128) void eos_delta_wy_prepare(
    const float* __restrict__ convolved,
    const float* __restrict__ queryKey,
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    float* __restrict__ wOut,
    float* __restrict__ uOut,
    float* __restrict__ qkOut,
    float* __restrict__ gammaOut,
    float* __restrict__ tailOut,
    int* __restrict__ fbOut,
    int keyHeads, int heads, int rows, int tokens, int tokenOffset
) {
    const int chunk = blockIdx.x;
    const int head = blockIdx.y;
    const int chOff = chunk * heads + head;
    const int t0 = tokenOffset + chunk * 32;
    const int rem = tokens - t0;
    const int L = rem < 32 ? rem : 32;
    if (L <= 0) return;
    const int qHead = head / (heads / keyHeads);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float s_q[32][132];
    __shared__ __align__(16) float s_k[32][132];
    __shared__ __align__(16) float s_A[32][36];
    __shared__ __align__(16) float s_M[32][36];
    __shared__ float s_beta[32];
    __shared__ float s_logG[32];
    __shared__ float s_gamma[32];
    __shared__ float s_tail[32];
    __shared__ int s_fb;

    // Parallel warp inclusive scan for logG + fallback flag.
    if (warp == 0) {
        int bad = 0;
        float lg = 0.0f;
        float bi = 0.0f;
        if (lane < L) {
            float g = __ldg(decay + (size_t)(t0 + lane) * heads + head);
            bi = __ldg(beta + (size_t)(t0 + lane) * heads + head);
            if (!(g > 0.0f && g <= 1.0f)) {
                bad = 1;
            } else {
                lg = logf(g);
            }
        }
        s_beta[lane] = bi;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float prev = __shfl_up_sync(0xffffffffu, lg, off);
            if (lane >= off) lg += prev;
        }
        float lastLog = __shfl_sync(0xffffffffu, lg, L - 1);
        int anyBad = __any_sync(0xffffffffu, bad);
        int fb = (anyBad || lastLog < -20.0f) ? 1 : 0;
        s_logG[lane] = lg;
        if (lane == 0) {
            s_fb = fb;
            fbOut[chOff] = fb;
        }
        if (!fb && lane < L) {
            float gi = expf(lg);
            float ti = expf(lastLog - lg);
            s_gamma[lane] = gi;
            s_tail[lane] = ti;
            gammaOut[(size_t)chOff * 32 + lane] = gi;
            tailOut[(size_t)chOff * 32 + lane] = ti;
        }
    }
    // Load Q and K cooperatively in parallel (4 bytes/thread x 32 rows, vectorized per 4 threads).
    for (int i = warp; i < L; i += 4) {
        const float* qPtr = convolved + (size_t)(t0 + i) * rows + qHead * 128;
        const float* kPtr = qPtr + keyHeads * 128;
        reinterpret_cast<float4*>(&s_q[i][0])[lane] = reinterpret_cast<const float4*>(qPtr)[lane];
        reinterpret_cast<float4*>(&s_k[i][0])[lane] = reinterpret_cast<const float4*>(kPtr)[lane];
    }
    __syncthreads();
    if (s_fb) return;

    // Zero s_A upper triangle and initialize identity s_M.
    for (int idx = tid; idx < 1024; idx += 128) {
        int r = idx >> 5, c = idx & 31;
        s_A[r][c] = 0.0f;
        s_M[r][c] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Compute lower triangle of KK^T and QK^T using TF32 Tensor Cores.
    // 4 warps cover 4 (16x16) or 4 (16x8) tiles: warp w covers tile (mTile, nTile).
    // Only 3 of 4 16x16 blocks are needed (00, 10, 11): assign 4 warps to 8 (16x8) sub-tiles
    // (skipping strictly upper tiles m=0, n>=16 -> 6 tiles total, 2 per warp max).
    const int g = lane >> 2;
    const int t = lane & 3;
    #pragma unroll
    for (int tile = warp; tile < 6; tile += 4) {
        // tile map: 0:(m=0,n=0), 1:(m=0,n=8), 2:(m=16,n=0), 3:(m=16,n=8), 4:(m=16,n=16), 5:(m=16,n=24)
        const int mBase = (tile < 2) ? 0 : 16;
        const int nBase = (tile < 2) ? (tile * 8) : ((tile - 2) * 8);
        if (mBase >= L || nBase >= L) continue;
        float kk0 = 0.0f, kk1 = 0.0f, kk2 = 0.0f, kk3 = 0.0f;
        float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 8) {
            unsigned int kb0 = f32_to_tf32(s_k[nBase + g][ks + t]);
            unsigned int kb1 = f32_to_tf32(s_k[nBase + g][ks + t + 4]);
            unsigned int ka0 = f32_to_tf32(s_k[mBase + g][ks + t]);
            unsigned int ka1 = f32_to_tf32(s_k[mBase + g + 8][ks + t]);
            unsigned int ka2 = f32_to_tf32(s_k[mBase + g][ks + t + 4]);
            unsigned int ka3 = f32_to_tf32(s_k[mBase + g + 8][ks + t + 4]);
            mma_tf32(kk0, kk1, kk2, kk3, ka0, ka1, ka2, ka3, kb0, kb1);
            unsigned int qa0 = f32_to_tf32(s_q[mBase + g][ks + t]);
            unsigned int qa1 = f32_to_tf32(s_q[mBase + g + 8][ks + t]);
            unsigned int qa2 = f32_to_tf32(s_q[mBase + g][ks + t + 4]);
            unsigned int qa3 = f32_to_tf32(s_q[mBase + g + 8][ks + t + 4]);
            mma_tf32(qk0, qk1, qk2, qk3, qa0, qa1, qa2, qa3, kb0, kb1);
        }
        const int r0 = mBase + g, r1 = r0 + 8;
        const int c0 = nBase + t * 2, c1 = c0 + 1;
        auto writeCell = [&](int r, int c, float kk, float qk) {
            if (r < L && c <= r) {
                if (c < r) {
                    const float gij = expf(s_logG[r] - s_logG[c]);
                    s_A[r][c] = s_beta[r] * gij * kk;
                    qkOut[(size_t)chOff * 1024 + r * 32 + c] = gij * qk;
                } else {
                    qkOut[(size_t)chOff * 1024 + r * 32 + r] = __ldg(queryKey + (size_t)(t0 + r) * keyHeads + qHead);
                }
            }
        };
        writeCell(r0, c0, kk0, qk0);
        writeCell(r0, c1, kk1, qk1);
        writeCell(r1, c0, kk2, qk2);
        writeCell(r1, c1, kk3, qk3);
    }
#else
    for (int i = warp; i < L; i += 4) {
        const float ki0 = s_k[i][lane], ki1 = s_k[i][lane + 32], ki2 = s_k[i][lane + 64], ki3 = s_k[i][lane + 96];
        const float qi0 = s_q[i][lane], qi1 = s_q[i][lane + 32], qi2 = s_q[i][lane + 64], qi3 = s_q[i][lane + 96];
        const float logGi = s_logG[i], bi = s_beta[i];
        for (int j = 0; j <= i; ++j) {
            const float kj0 = s_k[j][lane], kj1 = s_k[j][lane + 32], kj2 = s_k[j][lane + 64], kj3 = s_k[j][lane + 96];
            float kk = ki0 * kj0 + ki1 * kj1 + ki2 * kj2 + ki3 * kj3;
            float qk = qi0 * kj0 + qi1 * kj1 + qi2 * kj2 + qi3 * kj3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                kk += __shfl_down_sync(0xffffffffu, kk, off);
                qk += __shfl_down_sync(0xffffffffu, qk, off);
            }
            if (lane == 0) {
                if (j < i) {
                    const float gij = expf(logGi - s_logG[j]);
                    s_A[i][j] = bi * gij * kk;
                    qkOut[(size_t)chOff * 1024 + i * 32 + j] = gij * qk;
                } else {
                    qkOut[(size_t)chOff * 1024 + i * 32 + i] = queryKey[(size_t)(t0 + i) * keyHeads + qHead];
                }
            }
        }
    }
#endif
    __syncthreads();

    // Parallel exact 5-step inversion of unit lower-triangular (I + A) using
    // block doubling: [[L00,0],[L10,L11]]^-1 = [[M00,0],[-M11*L10*M00,M11]].
    // Step 1 (1x1 -> 2x2): 16 independent pairs
    if (tid < 16) {
        int b = tid * 2;
        s_M[b + 1][b] = -s_A[b + 1][b];
    }
    __syncthreads();
    // Step 2 (2x2 -> 4x4): 8 blocks x 4 entries = 32 threads
    if (tid < 32) {
        int blk = tid >> 2;
        int r = (tid >> 1) & 1;
        int c = tid & 1;
        int b = blk * 4;
        float acc = 0.0f;
        #pragma unroll
        for (int p = 0; p < 2; ++p)
            for (int q = 0; q < 2; ++q)
                acc += s_M[b + 2 + r][b + 2 + p] * s_A[b + 2 + p][b + q] * s_M[b + q][b + c];
        s_M[b + 2 + r][b + c] = -acc;
    }
    __syncthreads();
    // Step 3 (4x4 -> 8x8): 4 blocks x 16 entries = 64 threads (T = -L10 @ M00, then -M11 @ T)
    if (tid < 64) {
        int blk = tid >> 4;
        int r = (tid >> 2) & 3;
        int c = tid & 3;
        int b = blk * 8;
        float tval = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) tval += s_A[b + 4 + r][b + q] * s_M[b + q][b + c];
        s_A[b + 4 + r][b + c] = tval;
    }
    __syncthreads();
    if (tid < 64) {
        int blk = tid >> 4;
        int r = (tid >> 2) & 3;
        int c = tid & 3;
        int b = blk * 8;
        float acc = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) acc += s_M[b + 4 + r][b + 4 + p] * s_A[b + 4 + p][b + c];
        s_M[b + 4 + r][b + c] = -acc;
    }
    __syncthreads();
    // Step 4 (8x8 -> 16x16): 2 blocks x 64 entries = 128 threads
    {
        int blk = tid >> 6;
        int r = (tid >> 3) & 7;
        int c = tid & 7;
        int b = blk * 16;
        float tval = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) tval += s_A[b + 8 + r][b + q] * s_M[b + q][b + c];
        s_A[b + 8 + r][b + c] = tval;
    }
    __syncthreads();
    {
        int blk = tid >> 6;
        int r = (tid >> 3) & 7;
        int c = tid & 7;
        int b = blk * 16;
        float acc = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) acc += s_M[b + 8 + r][b + 8 + p] * s_A[b + 8 + p][b + c];
        s_M[b + 8 + r][b + c] = -acc;
    }
    __syncthreads();
    // Step 5 (16x16 -> 32x32): 1 block x 256 entries (2 entries/thread)
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int idx = pass * 128 + tid;
        int r = idx >> 4;
        int c = idx & 15;
        float tval = 0.0f;
        #pragma unroll
        for (int q = 0; q < 16; ++q) tval += s_A[16 + r][q] * s_M[q][c];
        s_A[16 + r][c] = tval;
    }
    __syncthreads();
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int idx = pass * 128 + tid;
        int r = idx >> 4;
        int c = idx & 15;
        float acc = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) acc += s_M[16 + r][16 + p] * s_A[16 + p][c];
        s_M[16 + r][c] = -acc;
    }
    __syncthreads();

    // Compute W = M @ diag(beta * gamma) @ K and U_rhs = M @ diag(beta) @ V.
    // Reuse s_q to hold V (no longer needed!).
    const float* vBase = convolved + (size_t)t0 * rows + (2 * keyHeads + head) * 128;
    for (int j = warp; j < L; j += 4) {
        float b = s_beta[j];
        float bg = b * s_gamma[j];
        const float4 vv = reinterpret_cast<const float4*>(vBase + (size_t)j * rows)[lane];
        const float4 kv = reinterpret_cast<const float4*>(&s_k[j][0])[lane];
        reinterpret_cast<float4*>(&s_k[j][0])[lane] = make_float4(bg * kv.x, bg * kv.y, bg * kv.z, bg * kv.w);
        reinterpret_cast<float4*>(&s_q[j][0])[lane] = make_float4(b * vv.x, b * vv.y, b * vv.z, b * vv.w);
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // 4 warps compute W and U_rhs via TF32 Tensor Cores:
    // M is [32, 32], K/V is [32, 128]. Split N=128 across 4 warps (32 cols each = 4 tiles of 8 cols)
    // and M=32 into 2 tiles of 16 rows.
    const int g2 = lane >> 2;
    const int t2 = lane & 3;
    const int nWarp = warp * 32;
    for (int mBase = 0; mBase < L; mBase += 16) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nBase = nWarp + nt * 8;
            float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {
                if (ks > mBase + 15) break;
                unsigned int ma0 = f32_to_tf32(s_M[mBase + g2][ks + t2]);
                unsigned int ma1 = f32_to_tf32(s_M[mBase + g2 + 8][ks + t2]);
                unsigned int ma2 = f32_to_tf32(s_M[mBase + g2][ks + t2 + 4]);
                unsigned int ma3 = f32_to_tf32(s_M[mBase + g2 + 8][ks + t2 + 4]);
                unsigned int kb0 = f32_to_tf32(s_k[ks + t2][nBase + g2]);
                unsigned int kb1 = f32_to_tf32(s_k[ks + t2 + 4][nBase + g2]);
                mma_tf32(w0, w1, w2, w3, ma0, ma1, ma2, ma3, kb0, kb1);
                unsigned int vb0 = f32_to_tf32(s_q[ks + t2][nBase + g2]);
                unsigned int vb1 = f32_to_tf32(s_q[ks + t2 + 4][nBase + g2]);
                mma_tf32(u0, u1, u2, u3, ma0, ma1, ma2, ma3, vb0, vb1);
            }
            const int r0 = mBase + g2, r1 = r0 + 8;
            const int c0 = nBase + t2 * 2, c1 = c0 + 1;
            float* wDst = wOut + (size_t)chOff * 4096;
            float* uDst = uOut + (size_t)chOff * 4096;
            if (r0 < L) {
                wDst[r0 * 128 + c0] = w0; wDst[r0 * 128 + c1] = w1;
                uDst[r0 * 128 + c0] = u0; uDst[r0 * 128 + c1] = u1;
            }
            if (r1 < L) {
                wDst[r1 * 128 + c0] = w2; wDst[r1 * 128 + c1] = w3;
                uDst[r1 * 128 + c0] = u2; uDst[r1 * 128 + c1] = u3;
            }
        }
    }
#else
    float* wDst = wOut + (size_t)chOff * 4096 + tid;
    float* uDst = uOut + (size_t)chOff * 4096 + tid;
    for (int i = 0; i < L; ++i) {
        float wSum = 0.0f, uSum = 0.0f;
        for (int j = 0; j <= i; ++j) {
            const float mij = s_M[i][j];
            wSum += mij * s_k[j][tid];
            uSum += mij * s_q[j][tid];
        }
        wDst[i * 128] = wSum;
        uDst[i * 128] = uSum;
    }
#endif
}

// Stage 2 (register-resident state S across chunks in macro-batch):
// Uses TF32 Tensor Cores (sm_80+) with pi-bijection layout so S NEVER leaves
// registers and needs ZERO shuffles/transposes between chunks!
// Grid: (valueHeads * 4, 1) -> 32 cols/block, 128 blocks for 32 heads (2x less Q/K/W/QK reads!).
// Block: 256 threads (4 row-warps x 2 col-warps), 16 state floats/thread.
template <typename StateT>
static __device__ __forceinline__ void delta_wy_apply_impl(
    const float* __restrict__ convolved,
    const float* __restrict__ queryKey,
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* __restrict__ wIn,
    const float* __restrict__ uIn,
    const float* __restrict__ qkIn,
    const float* __restrict__ gammaIn,
    const float* __restrict__ tailIn,
    const int* __restrict__ fbIn,
    StateT* __restrict__ recurrent,
    float* __restrict__ output,
    int keyHeads, int heads, int rows, int tokens, int tokenOffset, int numChunks
) {
    const int head = blockIdx.x >> 2;
    const int colTile = blockIdx.x & 3;
    const int blockColBase = colTile * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int rowWarp = warp >> 1; // 0..3 (each owns 32 rows)
    const int colWarp = warp & 1;  // 0..1 (each owns 16 cols)
    const int colBase = blockColBase + colWarp * 16;
    const int lane = tid & 31;
    const int qHead = head / (heads / keyHeads);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int g = lane >> 2; // 0..7 -> col offset within 8-col half
    const int t = lane & 3;  // 0..3 -> row pair offset (pi: r = base + 2*t, base + 2*t + 1)
    const int warpRowBase = rowWarp * 32;

    // Load S[r, c] in pi-bijection layout:
    // s[ks][0] = S[r0, c0], s[ks][1] = S[r1, c0], s[ks][2] = S[r0, c1], s[ks][3] = S[r1, c1]
    StateT* matHead = recurrent + (size_t)head * 128 * 128;
    float s[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int r0 = warpRowBase + ks * 8 + t * 2;
        const int r1 = r0 + 1;
        const int c0 = colBase + g;
        const int c1 = c0 + 8;
        s[ks][0] = wy_state_load(matHead + (size_t)r0 * 128 + c0);
        s[ks][1] = wy_state_load(matHead + (size_t)r1 * 128 + c0);
        s[ks][2] = wy_state_load(matHead + (size_t)r0 * 128 + c1);
        s[ks][3] = wy_state_load(matHead + (size_t)r1 * 128 + c1);
    }

    __shared__ __align__(16) float s_W[32][132];
    __shared__ __align__(16) float s_U[32][36];
    __shared__ __align__(16) float s_QS[32][36];
    __shared__ __align__(16) float s_QK[32][36];
    __shared__ __align__(16) float s_red[4][32][32]; // 16 KB (2 colWarps share!)
    __shared__ float s_gamma[32];
    __shared__ float s_tail[32];
    __shared__ float s_err[32];

    for (int chunk = 0; chunk < numChunks; ++chunk) {
        const int chOff = chunk * heads + head;
        const int t0 = tokenOffset + chunk * 32;
        const int rem = tokens - t0;
        const int L = rem < 32 ? rem : 32;
        if (L <= 0) break;

        if (fbIn[chOff]) {
            // Exact per-head sequential fallback using the same S registers.
            for (int i = 0; i < L; ++i) {
                const int tok = t0 + i;
                const float* qRow = convolved + (size_t)tok * rows + qHead * 128;
                const float* kRow = qRow + keyHeads * 128;
                const float dec = __ldg(decay + (size_t)tok * heads + head);
                float pred0 = 0.0f, pred1 = 0.0f, proj0 = 0.0f, proj1 = 0.0f;
                float kReg[4][2];
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int r0 = warpRowBase + ks * 8 + t * 2;
                    const int r1 = r0 + 1;
                    const float kv0 = kRow[r0], kv1 = kRow[r1];
                    const float qv0 = qRow[r0], qv1 = qRow[r1];
                    kReg[ks][0] = kv0;
                    kReg[ks][1] = kv1;
                    s[ks][0] *= dec; s[ks][1] *= dec; s[ks][2] *= dec; s[ks][3] *= dec;
                    pred0 += kv0 * s[ks][0] + kv1 * s[ks][1];
                    pred1 += kv0 * s[ks][2] + kv1 * s[ks][3];
                    proj0 += qv0 * s[ks][0] + qv1 * s[ks][1];
                    proj1 += qv0 * s[ks][2] + qv1 * s[ks][3];
                }
                #pragma unroll
                for (int off = 1; off < 4; off <<= 1) {
                    pred0 += __shfl_xor_sync(0xffffffffu, pred0, off, 4);
                    pred1 += __shfl_xor_sync(0xffffffffu, pred1, off, 4);
                    proj0 += __shfl_xor_sync(0xffffffffu, proj0, off, 4);
                    proj1 += __shfl_xor_sync(0xffffffffu, proj1, off, 4);
                }
                const int localCol = colWarp * 16;
                if (t == 0) {
                    s_red[rowWarp][0][localCol + g] = pred0;
                    s_red[rowWarp][0][localCol + g + 8] = pred1;
                    s_red[rowWarp][1][localCol + g] = proj0;
                    s_red[rowWarp][1][localCol + g + 8] = proj1;
                }
                __syncthreads();
                if (tid < 32) {
                    float pr = s_red[0][0][tid] + s_red[1][0][tid] + s_red[2][0][tid] + s_red[3][0][tid];
                    float pj = s_red[0][1][tid] + s_red[1][1][tid] + s_red[2][1][tid] + s_red[3][1][tid];
                    const int weight = tok * heads + head;
                    const float v = __ldg(convolved + (size_t)tok * rows + (2 * keyHeads + head) * 128 + blockColBase + tid);
                    const float b = __ldg(beta + weight);
                    const float qkv = __ldg(queryKey + (size_t)tok * keyHeads + qHead);
                    const float err = (v - pr) * b;
                    output[(size_t)weight * 128 + blockColBase + tid] = pj + qkv * err;
                    s_err[tid] = err;
                }
                __syncthreads();
                const float e0 = s_err[localCol + g], e1 = s_err[localCol + g + 8];
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    s[ks][0] += kReg[ks][0] * e0;
                    s[ks][1] += kReg[ks][1] * e0;
                    s[ks][2] += kReg[ks][0] * e1;
                    s[ks][3] += kReg[ks][1] * e1;
                }
            }
            continue;
        }

        // Load gamma, tail, QK_g, W into shared memory (all 256 threads cooperating!).
        if (tid < L) {
            s_gamma[tid] = gammaIn[(size_t)chOff * 32 + tid];
            s_tail[tid] = tailIn[(size_t)chOff * 32 + tid];
        }
        const float* qkSrc = qkIn + (size_t)chOff * 1024;
        for (int idx = tid; idx < L * 32; idx += 256) {
            s_QK[idx >> 5][idx & 31] = qkSrc[idx];
        }
        const float* wSrc = wIn + (size_t)chOff * 4096;
        for (int i = warp; i < L; i += 8) {
            reinterpret_cast<float4*>(&s_W[i][0])[lane] = reinterpret_cast<const float4*>(wSrc + i * 128)[lane];
        }
        __syncthreads();

        // Compute W @ S (32 tokens x 32 cols) using TF32 Tensor Cores!
        const int localCol = colWarp * 16;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nBase = nt * 8;
            if (nBase >= L) break;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int r0 = warpRowBase + ks * 8 + t * 2;
                const int r1 = r0 + 1;
                unsigned int a0 = f32_to_tf32(s[ks][0]);
                unsigned int a1 = f32_to_tf32(s[ks][2]);
                unsigned int a2 = f32_to_tf32(s[ks][1]);
                unsigned int a3 = f32_to_tf32(s[ks][3]);
                unsigned int b0 = f32_to_tf32(s_W[nBase + g][r0]);
                unsigned int b1 = f32_to_tf32(s_W[nBase + g][r1]);
                mma_tf32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            s_red[rowWarp][nBase + t * 2][localCol + g] = acc0;
            s_red[rowWarp][nBase + t * 2 + 1][localCol + g] = acc1;
            s_red[rowWarp][nBase + t * 2][localCol + g + 8] = acc2;
            s_red[rowWarp][nBase + t * 2 + 1][localCol + g + 8] = acc3;
        }
        __syncthreads();

        // Reduce U AND load Q into s_W!
        for (int idx = tid; idx < L * 32; idx += 256) {
            const int tok = idx >> 5;
            const int cl = idx & 31;
            const float ws = s_red[0][tok][cl] + s_red[1][tok][cl] + s_red[2][tok][cl] + s_red[3][tok][cl];
            s_U[tok][cl] = uIn[(size_t)chOff * 4096 + tok * 128 + blockColBase + cl] - ws;
        }
        const float* qSrc = convolved + (size_t)t0 * rows + qHead * 128;
        for (int i = warp; i < L; i += 8) {
            reinterpret_cast<float4*>(&s_W[i][0])[lane] = reinterpret_cast<const float4*>(qSrc + (size_t)i * rows)[lane];
        }
        __syncthreads();

        // Compute Q @ S (32 tokens x 32 cols) using exact same S registers!
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nBase = nt * 8;
            if (nBase >= L) break;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int r0 = warpRowBase + ks * 8 + t * 2;
                const int r1 = r0 + 1;
                unsigned int a0 = f32_to_tf32(s[ks][0]);
                unsigned int a1 = f32_to_tf32(s[ks][2]);
                unsigned int a2 = f32_to_tf32(s[ks][1]);
                unsigned int a3 = f32_to_tf32(s[ks][3]);
                unsigned int b0 = f32_to_tf32(s_W[nBase + g][r0]);
                unsigned int b1 = f32_to_tf32(s_W[nBase + g][r1]);
                mma_tf32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            s_red[rowWarp][nBase + t * 2][localCol + g] = acc0;
            s_red[rowWarp][nBase + t * 2 + 1][localCol + g] = acc1;
            s_red[rowWarp][nBase + t * 2][localCol + g + 8] = acc2;
            s_red[rowWarp][nBase + t * 2 + 1][localCol + g + 8] = acc3;
        }
        __syncthreads();

        // Reduce Q_g @ S AND load K_tail into s_W!
        for (int idx = tid; idx < L * 32; idx += 256) {
            const int tok = idx >> 5;
            const int cl = idx & 31;
            const float qs = s_red[0][tok][cl] + s_red[1][tok][cl] + s_red[2][tok][cl] + s_red[3][tok][cl];
            s_QS[tok][cl] = s_gamma[tok] * qs;
        }
        const float* kSrc = qSrc + keyHeads * 128;
        for (int i = warp; i < L; i += 8) {
            const float ti = s_tail[i];
            const float4 kv = reinterpret_cast<const float4*>(kSrc + (size_t)i * rows)[lane];
            reinterpret_cast<float4*>(&s_W[i][0])[lane] = make_float4(kv.x * ti, kv.y * ti, kv.z * ti, kv.w * ti);
        }
        __syncthreads();

        // Write outputs O[i, c] = (Q_g S0)[i, c] + sum_{j<=i} QK_g[i, j] * U[j, c].
        for (int idx = tid; idx < L * 32; idx += 256) {
            const int i = idx >> 5;
            const int cl = idx & 31;
            float acc = s_QS[i][cl];
            for (int j = 0; j <= i; ++j) {
                acc += s_QK[i][j] * s_U[j][cl];
            }
            output[(size_t)(t0 + i) * heads * 128 + head * 128 + blockColBase + cl] = acc;
        }

        // Update state S = gamma[L-1] * S + U^T @ K_tail directly in registers via TF32 MMA!
        const float gLast = s_gamma[L - 1];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            s[ks][0] *= gLast;
            s[ks][1] *= gLast;
            s[ks][2] *= gLast;
            s[ks][3] *= gLast;
        }
        for (int jBase = 0; jBase < L; jBase += 8) {
            unsigned int ua0 = (jBase + t < L) ? f32_to_tf32(s_U[jBase + t][localCol + g]) : 0u;
            unsigned int ua1 = (jBase + t < L) ? f32_to_tf32(s_U[jBase + t][localCol + g + 8]) : 0u;
            unsigned int ua2 = (jBase + t + 4 < L) ? f32_to_tf32(s_U[jBase + t + 4][localCol + g]) : 0u;
            unsigned int ua3 = (jBase + t + 4 < L) ? f32_to_tf32(s_U[jBase + t + 4][localCol + g + 8]) : 0u;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int r = warpRowBase + ks * 8 + g;
                unsigned int kb0 = (jBase + t < L) ? f32_to_tf32(s_W[jBase + t][r]) : 0u;
                unsigned int kb1 = (jBase + t + 4 < L) ? f32_to_tf32(s_W[jBase + t + 4][r]) : 0u;
                mma_tf32(s[ks][0], s[ks][1], s[ks][2], s[ks][3], ua0, ua1, ua2, ua3, kb0, kb1);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int r0 = warpRowBase + ks * 8 + t * 2;
        const int r1 = r0 + 1;
        const int c0 = colBase + g;
        const int c1 = c0 + 8;
        wy_state_store(matHead + (size_t)r0 * 128 + c0, s[ks][0]);
        wy_state_store(matHead + (size_t)r1 * 128 + c0, s[ks][1]);
        wy_state_store(matHead + (size_t)r0 * 128 + c1, s[ks][2]);
        wy_state_store(matHead + (size_t)r1 * 128 + c1, s[ks][3]);
    }
#else
    const int rowGroup = tid >> 5;
    const int colLocal = tid & 31;
    const int rowBase = rowGroup * 16;
    const int col = blockColBase + colLocal;
    StateT* matrix = recurrent + (size_t)head * 128 * 128 + (size_t)rowBase * 128 + col;
    float s[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) s[m] = wy_state_load(matrix + m * 128);
    __shared__ float s_partW[8][32];
    __shared__ float s_partQ[8][32];
    __shared__ float s_U[32][32];
    __shared__ float s_QS[32][32];
    __shared__ float s_QK[32][32];
    __shared__ float s_gamma[32];
    __shared__ float s_tail[32];
    __shared__ float s_err[32];
    for (int chunk = 0; chunk < numChunks; ++chunk) {
        const int chOff = chunk * heads + head;
        const int t0 = tokenOffset + chunk * 32;
        const int rem = tokens - t0;
        const int L = rem < 32 ? rem : 32;
        if (L <= 0) break;
        if (fbIn[chOff]) {
            for (int i = 0; i < L; ++i) {
                const int tok = t0 + i;
                const float* qPtr = convolved + (size_t)tok * rows + qHead * 128 + rowBase;
                const float* kPtr = qPtr + keyHeads * 128;
                const float g = __ldg(decay + (size_t)tok * heads + head);
                float pred = 0.0f, proj = 0.0f;
                float kReg[16];
                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    const float sv = s[m] * g;
                    s[m] = sv;
                    kReg[m] = kPtr[m];
                    pred += kReg[m] * sv;
                    proj += qPtr[m] * sv;
                }
                s_partW[rowGroup][colLocal] = pred;
                s_partQ[rowGroup][colLocal] = proj;
                __syncthreads();
                if (rowGroup == 0) {
                    float predTot = 0.0f, projTot = 0.0f;
                    #pragma unroll
                    for (int rg = 0; rg < 8; ++rg) { predTot += s_partW[rg][colLocal]; projTot += s_partQ[rg][colLocal]; }
                    const int weight = tok * heads + head;
                    const float v = __ldg(convolved + (size_t)tok * rows + (2 * keyHeads + head) * 128 + col);
                    const float err = (v - predTot) * __ldg(beta + weight);
                    output[(size_t)weight * 128 + col] = projTot + __ldg(queryKey + (size_t)tok * keyHeads + qHead) * err;
                    s_err[colLocal] = err;
                }
                __syncthreads();
                float err = s_err[colLocal];
                #pragma unroll
                for (int m = 0; m < 16; ++m) s[m] += kReg[m] * err;
            }
            continue;
        }
        if (tid < L) { s_gamma[tid] = gammaIn[(size_t)chOff * 32 + tid]; s_tail[tid] = tailIn[(size_t)chOff * 32 + tid]; }
        for (int idx = tid; idx < L * 32; idx += 256) s_QK[idx >> 5][idx & 31] = qkIn[(size_t)chOff * 1024 + idx];
        const float* wBase = wIn + (size_t)chOff * 4096;
        const float* uBase = uIn + (size_t)chOff * 4096;
        const float* qBase = convolved + (size_t)t0 * rows + qHead * 128;
        for (int tok = 0; tok < L; ++tok) {
            float ws = 0.0f, qs = 0.0f;
            for (int m = 0; m < 16; ++m) {
                ws += wBase[tok * 128 + rowBase + m] * s[m];
                qs += qBase[(size_t)tok * rows + rowBase + m] * s[m];
            }
            s_partW[rowGroup][colLocal] = ws;
            s_partQ[rowGroup][colLocal] = qs;
            __syncthreads();
            if (rowGroup == 0) {
                float wTot = 0.0f, qTot = 0.0f;
                for (int rg = 0; rg < 8; ++rg) { wTot += s_partW[rg][colLocal]; qTot += s_partQ[rg][colLocal]; }
                s_U[tok][colLocal] = uBase[tok * 128 + col] - wTot;
                s_QS[tok][colLocal] = s_gamma[tok] * qTot;
            }
            __syncthreads();
        }
        for (int idx = tid; idx < L * 32; idx += 256) {
            const int i = idx >> 5, cl = idx & 31;
            float acc = s_QS[i][cl];
            for (int j = 0; j <= i; ++j) acc += s_QK[i][j] * s_U[j][cl];
            output[(size_t)(t0 + i) * heads * 128 + head * 128 + blockColBase + cl] = acc;
        }
        const float gLast = s_gamma[L - 1];
        for (int m = 0; m < 16; ++m) s[m] *= gLast;
        for (int j = 0; j < L; ++j) {
            const float uScaled = s_U[j][colLocal] * s_tail[j];
            const float* kRow = qBase + keyHeads * 128 + (size_t)j * rows + rowBase;
            for (int m = 0; m < 16; ++m) s[m] += kRow[m] * uScaled;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) wy_state_store(matrix + m * 128, s[m]);
#endif
}

extern "C" __global__ __launch_bounds__(256) void eos_delta_wy_apply(
    const float* __restrict__ convolved, const float* __restrict__ queryKey,
    const float* __restrict__ decay, const float* __restrict__ beta,
    const float* __restrict__ wIn, const float* __restrict__ uIn,
    const float* __restrict__ qkIn, const float* __restrict__ gammaIn,
    const float* __restrict__ tailIn, const int* __restrict__ fbIn,
    float* __restrict__ recurrent, float* __restrict__ output,
    int keyHeads, int heads, int rows, int tokens, int tokenOffset, int numChunks
) {
    delta_wy_apply_impl<float>(convolved, queryKey, decay, beta, wIn, uIn, qkIn,
        gammaIn, tailIn, fbIn, recurrent, output, keyHeads, heads, rows, tokens, tokenOffset, numChunks);
}

extern "C" __global__ __launch_bounds__(256) void eos_delta_wy_apply_fp16(
    const float* __restrict__ convolved, const float* __restrict__ queryKey,
    const float* __restrict__ decay, const float* __restrict__ beta,
    const float* __restrict__ wIn, const float* __restrict__ uIn,
    const float* __restrict__ qkIn, const float* __restrict__ gammaIn,
    const float* __restrict__ tailIn, const int* __restrict__ fbIn,
    unsigned short* __restrict__ recurrent, float* __restrict__ output,
    int keyHeads, int heads, int rows, int tokens, int tokenOffset, int numChunks
) {
    delta_wy_apply_impl<unsigned short>(convolved, queryKey, decay, beta, wIn, uIn, qkIn,
        gammaIn, tailIn, fbIn, recurrent, output, keyHeads, heads, rows, tokens, tokenOffset, numChunks);
}
`

type deltaNetWYOps struct {
	mod       uintptr
	prepare   uintptr
	applyFP32 uintptr
	applyFP16 uintptr
	maxChunks int
	wBuf      uint64
	uBuf      uint64
	qkBuf     uint64
	gammaBuf  uint64
	tailBuf   uint64
	fbBuf     uint64
	alloc     uint64
}

func (o *deltaNetWYOps) forward(r *RoutedQ4, shape deltaNetShape, tokens int,
	convOut, dot, decay, beta, recurrentState, gated uint64, fp16State bool) error {
	keys := int32(shape.keyHeads)
	heads := int32(shape.valueHeads)
	rows := int32(shape.qkvRows())
	toks := int32(tokens)
	applyFn := o.applyFP32
	if fp16State {
		applyFn = o.applyFP16
	}
	macroTokens := o.maxChunks * deltaNetWYChunkSize
	for off := 0; off < tokens; off += macroTokens {
		rem := tokens - off
		if rem > macroTokens {
			rem = macroTokens
		}
		numChunks := (rem + deltaNetWYChunkSize - 1) / deltaNetWYChunkSize
		off32 := int32(off)
		chunks32 := int32(numChunks)
		if err := r.gpuLaunch(o.prepare, numChunks, shape.valueHeads, 128,
			unsafe.Pointer(&convOut), unsafe.Pointer(&dot), unsafe.Pointer(&decay), unsafe.Pointer(&beta),
			unsafe.Pointer(&o.wBuf), unsafe.Pointer(&o.uBuf), unsafe.Pointer(&o.qkBuf),
			unsafe.Pointer(&o.gammaBuf), unsafe.Pointer(&o.tailBuf), unsafe.Pointer(&o.fbBuf),
			unsafe.Pointer(&keys), unsafe.Pointer(&heads), unsafe.Pointer(&rows),
			unsafe.Pointer(&toks), unsafe.Pointer(&off32)); err != nil {
			return err
		}
		if err := r.gpuLaunch(applyFn, shape.valueHeads*4, 1, 256,
			unsafe.Pointer(&convOut), unsafe.Pointer(&dot), unsafe.Pointer(&decay), unsafe.Pointer(&beta),
			unsafe.Pointer(&o.wBuf), unsafe.Pointer(&o.uBuf), unsafe.Pointer(&o.qkBuf),
			unsafe.Pointer(&o.gammaBuf), unsafe.Pointer(&o.tailBuf), unsafe.Pointer(&o.fbBuf),
			unsafe.Pointer(&recurrentState), unsafe.Pointer(&gated),
			unsafe.Pointer(&keys), unsafe.Pointer(&heads), unsafe.Pointer(&rows),
			unsafe.Pointer(&toks), unsafe.Pointer(&off32), unsafe.Pointer(&chunks32)); err != nil {
			return err
		}
	}
	return nil
}

func newDeltaNetWYOps(r *RoutedQ4, shape deltaNetShape, maxTokens int) (deltaNetWYLauncher, error) {
	if os.Getenv("EOS_DELTANET_WY_PREFILL") == "0" {
		return nil, nil
	}
	if maxTokens < deltaNetWYMinTokens || shape.valueHeads < 1 {
		return nil, nil
	}
	mod, err := compileNVRTCModule(r, "eos_delta_net_wy_prefill.cu", deltaNetWYSource)
	if err != nil {
		return nil, err
	}
	ops := &deltaNetWYOps{mod: mod}
	for _, k := range []struct {
		name string
		fn   *uintptr
	}{
		{"eos_delta_wy_prepare", &ops.prepare},
		{"eos_delta_wy_apply", &ops.applyFP32},
		{"eos_delta_wy_apply_fp16", &ops.applyFP16},
	} {
		if err := routedCUDAError(k.name, r.d.function(k.fn, mod, k.name)); err != nil {
			_ = r.d.unload(mod)
			return nil, err
		}
	}
	maxChunks := (maxTokens + deltaNetWYChunkSize - 1) / deltaNetWYChunkSize
	if maxChunks > deltaNetWYMaxChunks {
		maxChunks = deltaNetWYMaxChunks
	}
	ops.maxChunks = maxChunks
	slots := maxChunks * shape.valueHeads
	align4 := func(words int) int { return (words + 3) &^ 3 }
	wWords := align4(slots * deltaNetWYChunkSize * deltaNetWYHeadWidth)
	uWords := wWords
	qkWords := align4(slots * deltaNetWYChunkSize * deltaNetWYChunkSize)
	gWords := align4(slots * deltaNetWYChunkSize)
	tWords := gWords
	fbWords := align4(slots)
	totalBytes := 4 * (wWords + uWords + qkWords + gWords + tWords + fbWords)
	var base uint64
	if err := routedCUDAError("allocate DeltaNet WY workspace", r.d.alloc(&base, uintptr(totalBytes))); err != nil {
		_ = r.d.unload(mod)
		return nil, err
	}
	r.allocations = append(r.allocations, base)
	r.stats.TotalDeviceBufferBytes += uint64(totalBytes)
	ops.alloc = base
	ops.wBuf = base
	ops.uBuf = ops.wBuf + uint64(4*wWords)
	ops.qkBuf = ops.uBuf + uint64(4*uWords)
	ops.gammaBuf = ops.qkBuf + uint64(4*qkWords)
	ops.tailBuf = ops.gammaBuf + uint64(4*gWords)
	ops.fbBuf = ops.tailBuf + uint64(4*tWords)
	return ops, nil
}

func init() {
	initDeltaNetWY = newDeltaNetWYOps
}
