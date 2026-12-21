//go:build linux && (amd64 || arm64)

package cuda

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

// Pure-Go NVRTC sm_120 Blackwell NVFP4 weight-reusing B=64/128 prefill kernels.
// Uses mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.
// Each 64-row weight tile (codes + ue4m3 scales) is cooperatively loaded into
// shared memory ONCE per K=64 slice and reused across all 64 (or 128) tokens,
// eliminating the 8x-16x redundant global weight re-reads of eos_nvfp4_gemm_b8.
const nvfp4B64SM120Source = `
static __device__ __forceinline__ void nvfp4_b64_mma(
        unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
        unsigned int b0, unsigned int b1,
        unsigned int sa, unsigned int sb,
        float& d0, float& d1, float& d2, float& d3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
    (void)d0; (void)d1; (void)d2; (void)d3;
#endif
}

static __device__ __forceinline__ float nvfp4_b64_swiglu(float g, float u) {
    return (g / (1.0f + __expf(-g))) * u;
}

// Tile: BM=64 rows x BN=64 tokens, 4 warps (128 threads), BK=64 per iteration.
// Single-buffered with 1 coalesced uint4 load/thread for BOTH sW and sX (exact 1:1
// thread-to-chunk mapping, zero branch divergence, zero register spills!).
// Each warp owns 16 rows x 64 tokens (8 m16n8k64 tiles = 32 FP32 accumulators).
// Template WN: 1 -> B=64 (128 threads), 2 -> B=128 (256 threads, 16x weight reuse!).
template<int WN>
static __device__ __forceinline__ void nvfp4_gemm_bm64_impl(
        const unsigned char* __restrict__ wCodes,
        const unsigned char* __restrict__ wScales,
        float wGlobalScale,
        const unsigned char* __restrict__ xCodes,
        const unsigned char* __restrict__ xScales,
        const float* __restrict__ xGlobalScale,
        float* __restrict__ output,
        int rows, int cols, int tokens) {
    constexpr int BN = WN * 64;
    constexpr int THREADS = WN * 128;

    __shared__ __align__(16) unsigned int sW[64 * 8];
    __shared__ __align__(16) unsigned int sWS[64];
    __shared__ __align__(16) unsigned int sX[BN * 8];
    __shared__ __align__(16) unsigned int sXS[BN];

    const int firstRow = blockIdx.x * 64;
    const int tokBase = blockIdx.y * BN;
    if (firstRow >= rows || tokBase >= tokens) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lt = lane & 3;
    const int wRow = warp & 3;     // 0..3 -> 16 rows each (64 total)
    const int wCol = warp >> 2;    // 0..WN-1 -> 64 tokens each

    const int kBlocks64 = cols >> 6;
    const int rowCodeU32 = cols >> 3;
    const int rowScaleU32 = cols >> 6;

    const unsigned int* wCodePtr = reinterpret_cast<const unsigned int*>(wCodes);
    const unsigned int* wScalePtr = reinterpret_cast<const unsigned int*>(wScales);
    const unsigned int* xCodePtr = reinterpret_cast<const unsigned int*>(xCodes);
    const unsigned int* xScalePtr = reinterpret_cast<const unsigned int*>(xScales);

    const int wr0 = wRow * 16 + gid;
    const int wr1 = wr0 + 8;
    const int xBase = wCol * 64 + gid;

    // Precomputed load coordinates (128 threads -> 64 rows * 2 uint4).
    const int lr = tid >> 1;
    const int lc4 = (tid & 1) << 2;
    const int gwr = firstRow + lr;
    const int gtr = tokBase + lr;
    const bool validLR = (gwr < rows);
    const bool validTR = (gtr < tokens);

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int kb = 0; kb < kBlocks64; kb++) {
        const int u32Off = kb * 8;
        if (tid < 128) {
            *reinterpret_cast<uint4*>(&sW[lr * 8 + lc4]) = validLR
                ? __ldg(reinterpret_cast<const uint4*>(wCodePtr + (size_t)gwr * rowCodeU32 + u32Off + lc4))
                : make_uint4(0u, 0u, 0u, 0u);
            if (tid < 64) {
                const int sr = firstRow + tid;
                sWS[tid] = (sr < rows) ? __ldg(wScalePtr + (size_t)sr * rowScaleU32 + kb) : 0u;
            }
        }
        *reinterpret_cast<uint4*>(&sX[lr * 8 + lc4]) = validTR
            ? __ldg(reinterpret_cast<const uint4*>(xCodePtr + (size_t)gtr * rowCodeU32 + u32Off + lc4))
            : make_uint4(0u, 0u, 0u, 0u);
        if (tid < BN) {
            const int st = tokBase + tid;
            sXS[tid] = (st < tokens) ? __ldg(xScalePtr + (size_t)st * rowScaleU32 + kb) : 0u;
        }
        __syncthreads();

        const unsigned int a0 = sW[wr0 * 8 + lt];
        const unsigned int a2 = sW[wr0 * 8 + lt + 4];
        const unsigned int a1 = sW[wr1 * 8 + lt];
        const unsigned int a3 = sW[wr1 * 8 + lt + 4];
        unsigned int sa = 0u;
        if (lt == 0) sa = sWS[wr0];
        else if (lt == 1) sa = sWS[wr1];

        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            const int xt = xBase + nt * 8;
            const unsigned int b0 = sX[xt * 8 + lt];
            const unsigned int b1 = sX[xt * 8 + lt + 4];
            const unsigned int sb = (lt == 0) ? sXS[xt] : 0u;
            nvfp4_b64_mma(a0, a1, a2, a3, b0, b1, sa, sb,
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
        }
        __syncthreads();
    }
    (void)THREADS;

    const int gr0 = firstRow + wr0;
    const int gr1 = firstRow + wr1;
    const bool validR0 = (gr0 < rows);
    const bool validR1 = (gr1 < rows);
    const int tokWarpBase = tokBase + wCol * 64;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        const int t0 = tokWarpBase + nt * 8 + lt * 2;
        const int t1 = t0 + 1;
        if (t0 < tokens) {
            const float s0 = wGlobalScale * xGlobalScale[t0];
            if (validR0) output[(size_t)t0 * rows + gr0] = acc[nt][0] * s0;
            if (validR1) output[(size_t)t0 * rows + gr1] = acc[nt][2] * s0;
        }
        if (t1 < tokens) {
            const float s1 = wGlobalScale * xGlobalScale[t1];
            if (validR0) output[(size_t)t1 * rows + gr0] = acc[nt][1] * s1;
            if (validR1) output[(size_t)t1 * rows + gr1] = acc[nt][3] * s1;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void eos_nvfp4_gemm_b64_sm120(
        const unsigned char* __restrict__ wCodes,
        const unsigned char* __restrict__ wScales,
        float wGlobalScale,
        const unsigned char* __restrict__ xCodes,
        const unsigned char* __restrict__ xScales,
        const float* __restrict__ xGlobalScale,
        float* __restrict__ output,
        int rows, int cols, int tokens) {
    nvfp4_gemm_bm64_impl<1>(wCodes, wScales, wGlobalScale, xCodes, xScales, xGlobalScale, output, rows, cols, tokens);
}

extern "C" __global__ __launch_bounds__(256, 3) void eos_nvfp4_gemm_b128_sm120(
        const unsigned char* __restrict__ wCodes,
        const unsigned char* __restrict__ wScales,
        float wGlobalScale,
        const unsigned char* __restrict__ xCodes,
        const unsigned char* __restrict__ xScales,
        const float* __restrict__ xGlobalScale,
        float* __restrict__ output,
        int rows, int cols, int tokens) {
    nvfp4_gemm_bm64_impl<2>(wCodes, wScales, wGlobalScale, xCodes, xScales, xGlobalScale, output, rows, cols, tokens);
}

// Fused gate + up + SwiGLU sharing each activation tile sX across BOTH gate and up
// AND reusing each 64-row weight tile across all 64 tokens (8x weight reuse).
// Grid: (ceil(rows/64), ceil(tokens/64), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 3) void eos_nvfp4_gate_up_swiglu_b64_sm120(
        const unsigned char* __restrict__ gateCodes,
        const unsigned char* __restrict__ gateScales,
        float gateGlobal,
        const unsigned char* __restrict__ upCodes,
        const unsigned char* __restrict__ upScales,
        float upGlobal,
        const unsigned char* __restrict__ xCodes,
        const unsigned char* __restrict__ xScales,
        const float* __restrict__ xGlobalScale,
        float* __restrict__ actOut,
        int rows, int cols, int tokens) {
    __shared__ __align__(16) unsigned int sX[64 * 8];
    __shared__ __align__(16) unsigned int sXS[64];
    __shared__ __align__(16) unsigned int sG[64 * 8];
    __shared__ __align__(16) unsigned int sGS[64];
    __shared__ __align__(16) unsigned int sU[64 * 8];
    __shared__ __align__(16) unsigned int sUS[64];

    const int firstRow = blockIdx.x * 64;
    const int tokBase = blockIdx.y * 64;
    if (firstRow >= rows || tokBase >= tokens) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lt = lane & 3;
    const int wr0 = warp * 16 + gid;
    const int wr1 = wr0 + 8;

    const int kBlocks64 = cols >> 6;
    const int rowCodeU32 = cols >> 3;
    const int rowScaleU32 = cols >> 6;

    const unsigned int* gCodePtr = reinterpret_cast<const unsigned int*>(gateCodes);
    const unsigned int* gScalePtr = reinterpret_cast<const unsigned int*>(gateScales);
    const unsigned int* uCodePtr = reinterpret_cast<const unsigned int*>(upCodes);
    const unsigned int* uScalePtr = reinterpret_cast<const unsigned int*>(upScales);
    const unsigned int* xCodePtr = reinterpret_cast<const unsigned int*>(xCodes);
    const unsigned int* xScalePtr = reinterpret_cast<const unsigned int*>(xScales);

    float gAcc[8][4];
    float uAcc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        gAcc[nt][0] = 0.0f; gAcc[nt][1] = 0.0f; gAcc[nt][2] = 0.0f; gAcc[nt][3] = 0.0f;
        uAcc[nt][0] = 0.0f; uAcc[nt][1] = 0.0f; uAcc[nt][2] = 0.0f; uAcc[nt][3] = 0.0f;
    }

    for (int kb = 0; kb < kBlocks64; kb++) {
        const int u32Off = kb * 8;
        // 128 threads -> 1 uint4 per thread for each 64x8 u32 matrix!
        const int r = tid >> 1;
        const int c4 = (tid & 1) << 2;
        const int gr = firstRow + r;
        const int gt = tokBase + r;

        uint4 xv = (gt < tokens) ? __ldg(reinterpret_cast<const uint4*>(xCodePtr + (size_t)gt * rowCodeU32 + u32Off + c4))
                                 : make_uint4(0u, 0u, 0u, 0u);
        uint4 gv = (gr < rows) ? __ldg(reinterpret_cast<const uint4*>(gCodePtr + (size_t)gr * rowCodeU32 + u32Off + c4))
                               : make_uint4(0u, 0u, 0u, 0u);
        uint4 uv = (gr < rows) ? __ldg(reinterpret_cast<const uint4*>(uCodePtr + (size_t)gr * rowCodeU32 + u32Off + c4))
                               : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sX[r * 8 + c4]) = xv;
        *reinterpret_cast<uint4*>(&sG[r * 8 + c4]) = gv;
        *reinterpret_cast<uint4*>(&sU[r * 8 + c4]) = uv;

        if (tid < 64) {
            const int sr = firstRow + tid;
            const int st = tokBase + tid;
            sXS[tid] = (st < tokens) ? __ldg(xScalePtr + (size_t)st * rowScaleU32 + kb) : 0u;
            sGS[tid] = (sr < rows) ? __ldg(gScalePtr + (size_t)sr * rowScaleU32 + kb) : 0u;
            sUS[tid] = (sr < rows) ? __ldg(uScalePtr + (size_t)sr * rowScaleU32 + kb) : 0u;
        }
        __syncthreads();

        const unsigned int ga0 = sG[wr0 * 8 + lt];
        const unsigned int ga2 = sG[wr0 * 8 + lt + 4];
        const unsigned int ga1 = sG[wr1 * 8 + lt];
        const unsigned int ga3 = sG[wr1 * 8 + lt + 4];
        const unsigned int ua0 = sU[wr0 * 8 + lt];
        const unsigned int ua2 = sU[wr0 * 8 + lt + 4];
        const unsigned int ua1 = sU[wr1 * 8 + lt];
        const unsigned int ua3 = sU[wr1 * 8 + lt + 4];
        unsigned int gsa = 0u, usa = 0u;
        if (lt == 0) {
            gsa = sGS[wr0]; usa = sUS[wr0];
        } else if (lt == 1) {
            gsa = sGS[wr1]; usa = sUS[wr1];
        }

        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            const int xt = gid + nt * 8;
            const unsigned int b0 = sX[xt * 8 + lt];
            const unsigned int b1 = sX[xt * 8 + lt + 4];
            const unsigned int sb = (lt == 0) ? sXS[xt] : 0u;
            nvfp4_b64_mma(ga0, ga1, ga2, ga3, b0, b1, gsa, sb,
                gAcc[nt][0], gAcc[nt][1], gAcc[nt][2], gAcc[nt][3]);
            nvfp4_b64_mma(ua0, ua1, ua2, ua3, b0, b1, usa, sb,
                uAcc[nt][0], uAcc[nt][1], uAcc[nt][2], uAcc[nt][3]);
        }
        __syncthreads();
    }

    const int gr0 = firstRow + wr0;
    const int gr1 = firstRow + wr1;
    const bool validR0 = (gr0 < rows);
    const bool validR1 = (gr1 < rows);
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        const int t0 = tokBase + nt * 8 + lt * 2;
        const int t1 = t0 + 1;
        if (t0 < tokens) {
            const float xg = xGlobalScale[t0];
            const float gs0 = gateGlobal * xg;
            const float us0 = upGlobal * xg;
            if (validR0) actOut[(size_t)t0 * rows + gr0] = nvfp4_b64_swiglu(gAcc[nt][0] * gs0, uAcc[nt][0] * us0);
            if (validR1) actOut[(size_t)t0 * rows + gr1] = nvfp4_b64_swiglu(gAcc[nt][2] * gs0, uAcc[nt][2] * us0);
        }
        if (t1 < tokens) {
            const float xg = xGlobalScale[t1];
            const float gs1 = gateGlobal * xg;
            const float us1 = upGlobal * xg;
            if (validR0) actOut[(size_t)t1 * rows + gr0] = nvfp4_b64_swiglu(gAcc[nt][1] * gs1, uAcc[nt][1] * us1);
            if (validR1) actOut[(size_t)t1 * rows + gr1] = nvfp4_b64_swiglu(gAcc[nt][3] * gs1, uAcc[nt][3] * us1);
        }
    }
}
`

type nvfp4B64Kernels struct {
	mod       uintptr
	gemmB64   uintptr
	gemmB128  uintptr
	gateUpB64 uintptr
}

var (
	nvfp4B64Mu    sync.Mutex
	nvfp4B64Cache = map[uintptr]nvfp4B64Kernels{}
)

func compileNVFP4SM120NVRTCModule(r *RoutedQ4, unitName, src string) (uintptr, error) {
	api, err := loadNVRTC()
	if err != nil {
		return 0, err
	}
	archs := []string{
		fmt.Sprintf("--gpu-architecture=compute_%d%da", r.smMajor, r.smMinor),
		fmt.Sprintf("--gpu-architecture=compute_%d%d", r.smMajor, r.smMinor),
	}
	var lastErr error
	for _, archOpt := range archs {
		var prog uintptr
		if res := api.createProgram(&prog, src, unitName, 0, nil, nil); res != nvrtcSuccess {
			return 0, fmt.Errorf("nvrtcCreateProgram(%s): %s", unitName, api.getErrorString(res))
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
			lastErr = fmt.Errorf("nvrtcCompileProgram(%s, %s): %s\n%s", unitName, archOpt, api.getErrorString(res), logStr)
			continue
		}
		var ptxSize uintptr
		if res := api.getPTXSize(prog, &ptxSize); res != nvrtcSuccess {
			api.destroyProgram(&prog)
			return 0, fmt.Errorf("nvrtcGetPTXSize(%s): %s", unitName, api.getErrorString(res))
		}
		ptx := make([]byte, ptxSize)
		if res := api.getPTX(prog, &ptx[0]); res != nvrtcSuccess {
			api.destroyProgram(&prog)
			return 0, fmt.Errorf("nvrtcGetPTX(%s): %s", unitName, api.getErrorString(res))
		}
		api.destroyProgram(&prog)
		var mod uintptr
		if err := routedCUDAError("cuModuleLoadData(NVRTC "+unitName+")", r.d.load(&mod, string(ptx))); err != nil {
			return 0, err
		}
		return mod, nil
	}
	return 0, lastErr
}

func (r *RoutedQ4) ensureNVFP4B64Kernels() (nvfp4B64Kernels, error) {
	if r.smMajor < 12 {
		return nvfp4B64Kernels{}, fmt.Errorf("nvfp4 b64 sm_120: device sm_%d%d < sm_120", r.smMajor, r.smMinor)
	}
	nvfp4B64Mu.Lock()
	defer nvfp4B64Mu.Unlock()
	if k, ok := nvfp4B64Cache[r.module]; ok {
		return k, nil
	}
	mod, err := compileNVFP4SM120NVRTCModule(r, "eos_nvfp4_b64_sm120.cu", nvfp4B64SM120Source)
	if err != nil {
		return nvfp4B64Kernels{}, err
	}
	k := nvfp4B64Kernels{mod: mod}
	for _, spec := range []struct {
		name string
		fn   *uintptr
	}{
		{"eos_nvfp4_gemm_b64_sm120", &k.gemmB64},
		{"eos_nvfp4_gemm_b128_sm120", &k.gemmB128},
		{"eos_nvfp4_gate_up_swiglu_b64_sm120", &k.gateUpB64},
	} {
		if err := routedCUDAError(spec.name, r.d.function(spec.fn, mod, spec.name)); err != nil {
			_ = r.d.unload(mod)
			return nvfp4B64Kernels{}, err
		}
	}
	nvfp4B64Cache[r.module] = k
	return k, nil
}

// LaunchNVFP4GEMMB64 launches the sm_120 weight-reusing NVFP4 GEMM (BM=64, BN=64 or BN=128).
func (r *RoutedQ4) LaunchNVFP4GEMMB64(wCodes, wScales uint64, wGlobal float32, xCodes, xScales, xGlobal, out uint64, rows, cols, tokens int) error {
	if rows <= 0 || cols <= 0 || tokens <= 0 || cols%64 != 0 {
		return fmt.Errorf("nvfp4 b64: invalid shape rows=%d cols=%d tokens=%d", rows, cols, tokens)
	}
	k, err := r.ensureNVFP4B64Kernels()
	if err != nil {
		return err
	}
	r32, c32, t32 := int32(rows), int32(cols), int32(tokens)
	wg := wGlobal
	gx := (rows + 63) / 64
	gy := (tokens + 63) / 64
	err = r.gpuLaunch(k.gemmB64, gx, gy, 128,
		unsafe.Pointer(&wCodes), unsafe.Pointer(&wScales), unsafe.Pointer(&wg),
		unsafe.Pointer(&xCodes), unsafe.Pointer(&xScales), unsafe.Pointer(&xGlobal),
		unsafe.Pointer(&out),
		unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&t32))
	runtime.KeepAlive(r32)
	runtime.KeepAlive(c32)
	runtime.KeepAlive(t32)
	runtime.KeepAlive(wg)
	return err
}

// LaunchNVFP4GEMMB128 forces the BM=64, BN=128 variant (16x weight reuse).
func (r *RoutedQ4) LaunchNVFP4GEMMB128(wCodes, wScales uint64, wGlobal float32, xCodes, xScales, xGlobal, out uint64, rows, cols, tokens int) error {
	if rows <= 0 || cols <= 0 || tokens <= 0 || cols%64 != 0 {
		return fmt.Errorf("nvfp4 b128: invalid shape rows=%d cols=%d tokens=%d", rows, cols, tokens)
	}
	k, err := r.ensureNVFP4B64Kernels()
	if err != nil {
		return err
	}
	r32, c32, t32 := int32(rows), int32(cols), int32(tokens)
	wg := wGlobal
	err = r.gpuLaunch(k.gemmB128, (rows+63)/64, (tokens+127)/128, 256,
		unsafe.Pointer(&wCodes), unsafe.Pointer(&wScales), unsafe.Pointer(&wg),
		unsafe.Pointer(&xCodes), unsafe.Pointer(&xScales), unsafe.Pointer(&xGlobal),
		unsafe.Pointer(&out),
		unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&t32))
	runtime.KeepAlive(r32)
	runtime.KeepAlive(c32)
	runtime.KeepAlive(t32)
	runtime.KeepAlive(wg)
	return err
}

// LaunchNVFP4GEMMB64Only forces the BM=64, BN=64 variant (useful for testing/benchmarking both tiles).
func (r *RoutedQ4) LaunchNVFP4GEMMB64Only(wCodes, wScales uint64, wGlobal float32, xCodes, xScales, xGlobal, out uint64, rows, cols, tokens int) error {
	if rows <= 0 || cols <= 0 || tokens <= 0 || cols%64 != 0 {
		return fmt.Errorf("nvfp4 b64: invalid shape rows=%d cols=%d tokens=%d", rows, cols, tokens)
	}
	k, err := r.ensureNVFP4B64Kernels()
	if err != nil {
		return err
	}
	r32, c32, t32 := int32(rows), int32(cols), int32(tokens)
	wg := wGlobal
	err = r.gpuLaunch(k.gemmB64, (rows+63)/64, (tokens+63)/64, 128,
		unsafe.Pointer(&wCodes), unsafe.Pointer(&wScales), unsafe.Pointer(&wg),
		unsafe.Pointer(&xCodes), unsafe.Pointer(&xScales), unsafe.Pointer(&xGlobal),
		unsafe.Pointer(&out),
		unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&t32))
	runtime.KeepAlive(r32)
	runtime.KeepAlive(c32)
	runtime.KeepAlive(t32)
	runtime.KeepAlive(wg)
	return err
}

// LaunchNVFP4GateUpSwiGLUB64 launches the sm_120 fused gate+up+SwiGLU NVFP4 B=64 kernel.
func (r *RoutedQ4) LaunchNVFP4GateUpSwiGLUB64(gCodes, gScales uint64, gGlobal float32, uCodes, uScales uint64, uGlobal float32, xCodes, xScales, xGlobal, actOut uint64, rows, cols, tokens int) error {
	if rows <= 0 || cols <= 0 || tokens <= 0 || cols%64 != 0 {
		return fmt.Errorf("nvfp4 gate_up b64: invalid shape rows=%d cols=%d tokens=%d", rows, cols, tokens)
	}
	k, err := r.ensureNVFP4B64Kernels()
	if err != nil {
		return err
	}
	r32, c32, t32 := int32(rows), int32(cols), int32(tokens)
	gg, ug := gGlobal, uGlobal
	err = r.gpuLaunch(k.gateUpB64, (rows+63)/64, (tokens+63)/64, 128,
		unsafe.Pointer(&gCodes), unsafe.Pointer(&gScales), unsafe.Pointer(&gg),
		unsafe.Pointer(&uCodes), unsafe.Pointer(&uScales), unsafe.Pointer(&ug),
		unsafe.Pointer(&xCodes), unsafe.Pointer(&xScales), unsafe.Pointer(&xGlobal),
		unsafe.Pointer(&actOut),
		unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&t32))
	runtime.KeepAlive(r32)
	runtime.KeepAlive(c32)
	runtime.KeepAlive(t32)
	runtime.KeepAlive(gg)
	runtime.KeepAlive(ug)
	return err
}
