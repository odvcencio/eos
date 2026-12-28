//go:build linux && (amd64 || arm64)

package cuda

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
	"m31labs.dev/eos/internal/nvrtcguard"
)

const q3tCodecTCSource = `
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ uint32_t q3t_f32_to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void q3t_mma_m16n8k8_tf32(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// TF32 Tensor Core 1x1 Conv1d: out[oc, t] = (accum ? out[oc, t] : 0) + bias[oc] + sum_ic w[oc, ic] * x[ic, t].
// Block: 128 threads (4 warps = 2x2 warp grid). Tile: BM=64 (outCh), BN=64 (T), BK=16 (inCh).
// Each warp computes a 32x32 output subtile (2x4 atoms of m16n8k8 = 32 FP32 accumulators/thread).
extern "C" __global__ __launch_bounds__(128) void q3t_conv1d_k1_tc(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int inCh,
    int outCh,
    int T,
    int accumulate
) {
    __shared__ uint32_t As[64][17];
    __shared__ uint32_t Bs[16][65];

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tidInGrp = lane & 3;

    int warpM = (warp >> 1) * 32; // 0 or 32
    int warpN = (warp & 1) * 32;  // 0 or 32

    int rowBase = (int)blockIdx.y * 64; // outCh
    int colBase = (int)blockIdx.x * 64; // T

    float c[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            c[mi][ni][0] = c[mi][ni][1] = c[mi][ni][2] = c[mi][ni][3] = 0.0f;

    int aRowBase = tid >> 4;   // 0..7
    int aCol = tid & 15;       // 0..15
    int bRowBase = tid >> 6;   // 0..1
    int bCol = tid & 63;       // 0..63

    for (int k0 = 0; k0 < inCh; k0 += 16) {
        // Load As[64][16] from w[outCh, inCh]
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int ar = aRowBase + p * 8;
            int gr = rowBase + ar;
            int gk = k0 + aCol;
            float v = (gr < outCh && gk < inCh)
                ? w[(size_t)gr * (size_t)inCh + (size_t)gk]
                : 0.0f;
            As[ar][aCol] = q3t_f32_to_tf32(v);
        }
        // Load Bs[16][64] from x[inCh, T] (100% coalesced along T)
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int br = bRowBase + p * 2;
            int gk = k0 + br;
            int gt = colBase + bCol;
            float v = (gk < inCh && gt < T)
                ? x[(size_t)gk * (size_t)T + (size_t)gt]
                : 0.0f;
            Bs[br][bCol] = q3t_f32_to_tf32(v);
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 16; kk += 8) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warpM + mi * 16 + groupID;
                a0[mi] = As[r][kk + tidInGrp];
                a1[mi] = As[r + 8][kk + tidInGrp];
                a2[mi] = As[r][kk + tidInGrp + 4];
                a3[mi] = As[r + 8][kk + tidInGrp + 4];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int n = warpN + ni * 8 + groupID;
                uint32_t b0 = Bs[kk + tidInGrp][n];
                uint32_t b1 = Bs[kk + tidInGrp + 4][n];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    q3t_mma_m16n8k8_tf32(
                        c[mi][ni][0], c[mi][ni][1], c[mi][ni][2], c[mi][ni][3],
                        a0[mi], a1[mi], a2[mi], a3[mi], b0, b1
                    );
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = rowBase + warpM + mi * 16 + groupID;
        int r1 = r0 + 8;
        float bi0 = (bias != nullptr && r0 < outCh) ? bias[r0] : 0.0f;
        float bi1 = (bias != nullptr && r1 < outCh) ? bias[r1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int t0 = colBase + warpN + ni * 8 + tidInGrp * 2;
            int t1 = t0 + 1;
            if (r0 < outCh) {
                size_t base0 = (size_t)r0 * (size_t)T;
                if (t0 < T) {
                    size_t i = base0 + (size_t)t0;
                    out[i] = (accumulate ? out[i] : 0.0f) + c[mi][ni][0] + bi0;
                }
                if (t1 < T) {
                    size_t i = base0 + (size_t)t1;
                    out[i] = (accumulate ? out[i] : 0.0f) + c[mi][ni][1] + bi0;
                }
            }
            if (r1 < outCh) {
                size_t base1 = (size_t)r1 * (size_t)T;
                if (t0 < T) {
                    size_t i = base1 + (size_t)t0;
                    out[i] = (accumulate ? out[i] : 0.0f) + c[mi][ni][2] + bi1;
                }
                if (t1 < T) {
                    size_t i = base1 + (size_t)t1;
                    out[i] = (accumulate ? out[i] : 0.0f) + c[mi][ni][3] + bi1;
                }
            }
        }
    }
}

// TF32 Tensor Core implicit-GEMM Causal Conv1d:
// w: [outCh, inCh, kernelSize], x: [inCh, T], out: [outCh, T].
// Block: 128 threads (4 warps = 2x2 warp grid). Tile: BM=64 (outCh), BN=64 (T), BK=16 per tap.
extern "C" __global__ __launch_bounds__(128) void q3t_causal_conv1d_tc(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int inCh,
    int outCh,
    int T,
    int kernelSize,
    int dilation,
    int addResidual,
    int clampOut
) {
    __shared__ uint32_t As[64][17];
    __shared__ uint32_t Bs[16][65];

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tidInGrp = lane & 3;

    int warpM = (warp >> 1) * 32;
    int warpN = (warp & 1) * 32;

    int rowBase = (int)blockIdx.y * 64;
    int colBase = (int)blockIdx.x * 64;
    int padLeft = (kernelSize - 1) * dilation;

    float c[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            c[mi][ni][0] = c[mi][ni][1] = c[mi][ni][2] = c[mi][ni][3] = 0.0f;

    int aRowBase = tid >> 4;   // 0..7
    int aCol = tid & 15;       // 0..15
    int bRowBase = tid >> 6;   // 0..1
    int bCol = tid & 63;       // 0..63

    for (int tap = 0; tap < kernelSize; ++tap) {
        int shift = tap * dilation - padLeft;
        bool interiorT = (colBase + shift >= 0) && (colBase + 64 + shift <= T);
        for (int ic0 = 0; ic0 < inCh; ic0 += 16) {
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                int ar = aRowBase + p * 8;
                int gr = rowBase + ar;
                int gk = ic0 + aCol;
                float v = (gr < outCh && gk < inCh)
                    ? w[((size_t)gr * (size_t)inCh + (size_t)gk) * (size_t)kernelSize + (size_t)tap]
                    : 0.0f;
                As[ar][aCol] = q3t_f32_to_tf32(v);
            }
            if (interiorT) {
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    int br = bRowBase + p * 2;
                    int ic = ic0 + br;
                    int gt = colBase + bCol + shift;
                    float v = (ic < inCh) ? x[(size_t)ic * (size_t)T + (size_t)gt] : 0.0f;
                    Bs[br][bCol] = q3t_f32_to_tf32(v);
                }
            } else {
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    int br = bRowBase + p * 2;
                    int ic = ic0 + br;
                    int gt = colBase + bCol + shift;
                    float v = (ic < inCh && gt >= 0 && gt < T)
                        ? x[(size_t)ic * (size_t)T + (size_t)gt]
                        : 0.0f;
                    Bs[br][bCol] = q3t_f32_to_tf32(v);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 16; kk += 8) {
                uint32_t a0[2], a1[2], a2[2], a3[2];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int r = warpM + mi * 16 + groupID;
                    a0[mi] = As[r][kk + tidInGrp];
                    a1[mi] = As[r + 8][kk + tidInGrp];
                    a2[mi] = As[r][kk + tidInGrp + 4];
                    a3[mi] = As[r + 8][kk + tidInGrp + 4];
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int n = warpN + ni * 8 + groupID;
                    uint32_t b0 = Bs[kk + tidInGrp][n];
                    uint32_t b1 = Bs[kk + tidInGrp + 4][n];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        q3t_mma_m16n8k8_tf32(
                            c[mi][ni][0], c[mi][ni][1], c[mi][ni][2], c[mi][ni][3],
                            a0[mi], a1[mi], a2[mi], a3[mi], b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = rowBase + warpM + mi * 16 + groupID;
        int r1 = r0 + 8;
        float bi0 = (bias != nullptr && r0 < outCh) ? bias[r0] : 0.0f;
        float bi1 = (bias != nullptr && r1 < outCh) ? bias[r1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int t0 = colBase + warpN + ni * 8 + tidInGrp * 2;
            int t1 = t0 + 1;
            if (r0 < outCh) {
                size_t base0 = (size_t)r0 * (size_t)T;
                if (t0 < T) {
                    size_t i = base0 + (size_t)t0;
                    float v = c[mi][ni][0] + bi0 + (addResidual ? out[i] : 0.0f);
                    if (clampOut) v = fminf(1.0f, fmaxf(-1.0f, v));
                    out[i] = v;
                }
                if (t1 < T) {
                    size_t i = base0 + (size_t)t1;
                    float v = c[mi][ni][1] + bi0 + (addResidual ? out[i] : 0.0f);
                    if (clampOut) v = fminf(1.0f, fmaxf(-1.0f, v));
                    out[i] = v;
                }
            }
            if (r1 < outCh) {
                size_t base1 = (size_t)r1 * (size_t)T;
                if (t0 < T) {
                    size_t i = base1 + (size_t)t0;
                    float v = c[mi][ni][2] + bi1 + (addResidual ? out[i] : 0.0f);
                    if (clampOut) v = fminf(1.0f, fmaxf(-1.0f, v));
                    out[i] = v;
                }
                if (t1 < T) {
                    size_t i = base1 + (size_t)t1;
                    float v = c[mi][ni][3] + bi1 + (addResidual ? out[i] : 0.0f);
                    if (clampOut) v = fminf(1.0f, fmaxf(-1.0f, v));
                    out[i] = v;
                }
            }
        }
    }
}

// TF32 Tensor Core gather-only Causal ConvTranspose1d:
// w: [inCh, outCh, kernelSize], x: [inCh, inT], out: [outCh, inT * stride].
// Block: 128 threads (4 warps = 2x2). Tile: BM=64 (outCh), BN=64 (inT), BK=16 (inCh), phase = blockIdx.z.
extern "C" __global__ __launch_bounds__(128) void q3t_causal_conv_transpose1d_tc(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int inCh,
    int outCh,
    int inT,
    int kernelSize,
    int stride
) {
    __shared__ uint32_t As[64][17];
    __shared__ uint32_t Bs[16][65];

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tidInGrp = lane & 3;

    int warpM = (warp >> 1) * 32;
    int warpN = (warp & 1) * 32;

    int ocBase = (int)blockIdx.y * 64;
    int tinBase = (int)blockIdx.x * 64;
    int phase = (int)blockIdx.z;
    int outT = inT * stride;

    float c[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            c[mi][ni][0] = c[mi][ni][1] = c[mi][ni][2] = c[mi][ni][3] = 0.0f;

    int aRowBase = tid >> 4;   // 0..7 (oc)
    int aCol = tid & 15;       // 0..15 (ic)
    int bRowBase = tid >> 6;   // 0..1 (ic)
    int bCol = tid & 63;       // 0..63 (tin)

    for (int k = phase; k < kernelSize; k += stride) {
        int tinOff = -(k / stride);
        bool interiorT = (tinBase + tinOff >= 0) && (tinBase + 64 + tinOff <= inT);
        for (int ic0 = 0; ic0 < inCh; ic0 += 16) {
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                int ar = aRowBase + p * 8;
                int oc = ocBase + ar;
                int ic = ic0 + aCol;
                float v = (oc < outCh && ic < inCh)
                    ? w[((size_t)ic * (size_t)outCh + (size_t)oc) * (size_t)kernelSize + (size_t)k]
                    : 0.0f;
                As[ar][aCol] = q3t_f32_to_tf32(v);
            }
            if (interiorT) {
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    int br = bRowBase + p * 2;
                    int ic = ic0 + br;
                    int s = tinBase + bCol + tinOff;
                    float v = (ic < inCh) ? x[(size_t)ic * (size_t)inT + (size_t)s] : 0.0f;
                    Bs[br][bCol] = q3t_f32_to_tf32(v);
                }
            } else {
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    int br = bRowBase + p * 2;
                    int ic = ic0 + br;
                    int s = tinBase + bCol + tinOff;
                    float v = (ic < inCh && s >= 0 && s < inT)
                        ? x[(size_t)ic * (size_t)inT + (size_t)s]
                        : 0.0f;
                    Bs[br][bCol] = q3t_f32_to_tf32(v);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 16; kk += 8) {
                uint32_t a0[2], a1[2], a2[2], a3[2];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int r = warpM + mi * 16 + groupID;
                    a0[mi] = As[r][kk + tidInGrp];
                    a1[mi] = As[r + 8][kk + tidInGrp];
                    a2[mi] = As[r][kk + tidInGrp + 4];
                    a3[mi] = As[r + 8][kk + tidInGrp + 4];
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int n = warpN + ni * 8 + groupID;
                    uint32_t b0 = Bs[kk + tidInGrp][n];
                    uint32_t b1 = Bs[kk + tidInGrp + 4][n];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        q3t_mma_m16n8k8_tf32(
                            c[mi][ni][0], c[mi][ni][1], c[mi][ni][2], c[mi][ni][3],
                            a0[mi], a1[mi], a2[mi], a3[mi], b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int oc0 = ocBase + warpM + mi * 16 + groupID;
        int oc1 = oc0 + 8;
        float bi0 = (bias != nullptr && oc0 < outCh) ? bias[oc0] : 0.0f;
        float bi1 = (bias != nullptr && oc1 < outCh) ? bias[oc1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int ti0 = tinBase + warpN + ni * 8 + tidInGrp * 2;
            int ot0 = ti0 * stride + phase;
            int ot1 = (ti0 + 1) * stride + phase;
            if (oc0 < outCh) {
                size_t base0 = (size_t)oc0 * (size_t)outT;
                if (ot0 < outT) out[base0 + (size_t)ot0] = c[mi][ni][0] + bi0;
                if (ot1 < outT) out[base0 + (size_t)ot1] = c[mi][ni][1] + bi0;
            }
            if (oc1 < outCh) {
                size_t base1 = (size_t)oc1 * (size_t)outT;
                if (ot0 < outT) out[base1 + (size_t)ot0] = c[mi][ni][2] + bi1;
                if (ot1 < outT) out[base1 + (size_t)ot1] = c[mi][ni][3] + bi1;
            }
        }
    }
}
`

var (
	q3tNVRTCExtraOnce sync.Once
	q3tNVRTCExtraAPI  *nvrtcFuncs
	q3tNVRTCExtraErr  error
)

func loadQ3TNVRTC() (*nvrtcFuncs, error) {
	if api, err := loadNVRTC(); err == nil {
		return api, nil
	}
	q3tNVRTCExtraOnce.Do(func() {
		candidates := []string{
			"/usr/local/cuda-13.0/targets/x86_64-linux/lib/libnvrtc.so",
			"/usr/local/cuda-13.0/lib64/libnvrtc.so",
			"/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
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
			q3tNVRTCExtraErr = fmt.Errorf("load libnvrtc fallback: %w", lastErr)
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
				q3tNVRTCExtraErr = fmt.Errorf("load NVRTC symbol %s: %w", sym.name, err)
				return
			}
			purego.RegisterFunc(sym.fn, addr)
		}
		api.compileProgram = nvrtcguard.Wrap(api.compileProgram)
		q3tNVRTCExtraAPI = api
	})
	return q3tNVRTCExtraAPI, q3tNVRTCExtraErr
}

// compileQ3TCodecTCModule compiles the TF32 Tensor Core implicit-GEMM Conv1d kernels
// at runtime via pure-Go NVRTC for sm_80+. Caller must hold the target CUDA context current.
func compileQ3TCodecTCModule(loadFn func(*uintptr, string) int32, smMajor, smMinor int32) (uintptr, error) {
	if smMajor < 8 {
		return 0, fmt.Errorf("q3t codec tc: requires sm_80+, got sm_%d%d", smMajor, smMinor)
	}
	api, err := loadQ3TNVRTC()
	if err != nil {
		return 0, err
	}
	archs := []string{
		fmt.Sprintf("--gpu-architecture=compute_%d%d", smMajor, smMinor),
		"--gpu-architecture=compute_80",
	}
	var lastErr error
	for _, archOpt := range archs {
		var prog uintptr
		if res := api.createProgram(&prog, q3tCodecTCSource, "qwen3tts_codec_tc.cu", 0, nil, nil); res != nvrtcSuccess {
			return 0, fmt.Errorf("nvrtcCreateProgram(q3t_codec_tc): %s", api.getErrorString(res))
		}
		opts := []string{"--std=c++14", archOpt}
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
			lastErr = fmt.Errorf("nvrtcCompileProgram(q3t_codec_tc, %s): %s\n%s", archOpt, api.getErrorString(res), logStr)
			continue
		}
		var ptxSize uintptr
		if res := api.getPTXSize(prog, &ptxSize); res != nvrtcSuccess {
			api.destroyProgram(&prog)
			return 0, fmt.Errorf("nvrtcGetPTXSize(q3t_codec_tc): %s", api.getErrorString(res))
		}
		ptx := make([]byte, ptxSize)
		if res := api.getPTX(prog, &ptx[0]); res != nvrtcSuccess {
			api.destroyProgram(&prog)
			return 0, fmt.Errorf("nvrtcGetPTX(q3t_codec_tc): %s", api.getErrorString(res))
		}
		api.destroyProgram(&prog)
		var mod uintptr
		if err := routedCUDAError("cuModuleLoadData(q3t_codec_tc)", loadFn(&mod, string(ptx))); err != nil {
			return 0, err
		}
		return mod, nil
	}
	return 0, lastErr
}
