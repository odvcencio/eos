//go:build linux && cgo

package cuda

/*
#cgo CFLAGS: -I/usr/local/cuda/include -I${SRCDIR}
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <cuda.h>
#include <nvrtc.h>
#include "eos_cuda_abi.h"

static char* eosEmbDupCuError(const char* prefix, CUresult res) {
	const char* name = NULL;
	const char* detail = NULL;
	cuGetErrorName(res, &name);
	cuGetErrorString(res, &detail);
	if (name == NULL) name = "CU_UNKNOWN";
	if (detail == NULL) detail = "unknown";
	size_t n = strlen(prefix) + strlen(name) + strlen(detail) + 6;
	char* out = (char*)malloc(n);
	if (out == NULL) return NULL;
	snprintf(out, n, "%s: %s (%s)", prefix, name, detail);
	return out;
}

static char* eosEmbDupNvrtcError(const char* prefix, nvrtcResult res) {
	const char* detail = nvrtcGetErrorString(res);
	if (detail == NULL) detail = "unknown";
	size_t n = strlen(prefix) + strlen(detail) + 3;
	char* out = (char*)malloc(n);
	if (out == NULL) return NULL;
	snprintf(out, n, "%s: %s", prefix, detail);
	return out;
}

static int eosEmbCompileModule(
	EosCudaRuntime* rt,
	const char* src,
	const char* const* entries,
	int numEntries,
	CUmodule* outModule,
	CUfunction* outFuncs,
	char** logOut,
	char** err
) {
	if (rt == NULL || rt->ctx == NULL) {
		*err = strdup("eosEmbCompileModule: nil runtime");
		return 1;
	}
	nvrtcProgram program = NULL;
	nvrtcResult nvRes = nvrtcCreateProgram(&program, src, "eos_fast_embedder_kernels.cu", 0, NULL, NULL);
	if (nvRes != NVRTC_SUCCESS) {
		*err = eosEmbDupNvrtcError("nvrtcCreateProgram", nvRes);
		return 1;
	}
	char arch[64];
	snprintf(arch, sizeof(arch), "--gpu-architecture=compute_%d%d", rt->major, rt->minor);
	const char* opts[] = {"--std=c++14", arch};
	nvRes = nvrtcCompileProgram(program, 2, opts);
	size_t logSize = 0;
	nvrtcGetProgramLogSize(program, &logSize);
	if (logSize > 1) {
		*logOut = (char*)malloc(logSize);
		if (*logOut != NULL) {
			nvrtcGetProgramLog(program, *logOut);
		}
	}
	if (nvRes != NVRTC_SUCCESS) {
		*err = eosEmbDupNvrtcError("nvrtcCompileProgram", nvRes);
		nvrtcDestroyProgram(&program);
		return 1;
	}
	size_t ptxSize = 0;
	nvRes = nvrtcGetPTXSize(program, &ptxSize);
	if (nvRes != NVRTC_SUCCESS) {
		*err = eosEmbDupNvrtcError("nvrtcGetPTXSize", nvRes);
		nvrtcDestroyProgram(&program);
		return 1;
	}
	char* ptx = (char*)malloc(ptxSize);
	if (ptx == NULL) {
		nvrtcDestroyProgram(&program);
		*err = strdup("eosEmbCompileModule: malloc PTX failed");
		return 1;
	}
	nvRes = nvrtcGetPTX(program, ptx);
	nvrtcDestroyProgram(&program);
	if (nvRes != NVRTC_SUCCESS) {
		free(ptx);
		*err = eosEmbDupNvrtcError("nvrtcGetPTX", nvRes);
		return 1;
	}
	CUresult cuRes = cuCtxSetCurrent(rt->ctx);
	if (cuRes != CUDA_SUCCESS) {
		free(ptx);
		*err = eosEmbDupCuError("cuCtxSetCurrent", cuRes);
		return 1;
	}
	CUmodule mod = NULL;
	cuRes = cuModuleLoadDataEx(&mod, ptx, 0, NULL, NULL);
	free(ptx);
	if (cuRes != CUDA_SUCCESS) {
		*err = eosEmbDupCuError("cuModuleLoadDataEx", cuRes);
		return 1;
	}
	for (int i = 0; i < numEntries; ++i) {
		cuRes = cuModuleGetFunction(&outFuncs[i], mod, entries[i]);
		if (cuRes != CUDA_SUCCESS) {
			cuModuleUnload(mod);
			char buf[256];
			snprintf(buf, sizeof(buf), "cuModuleGetFunction(%s)", entries[i]);
			*err = eosEmbDupCuError(buf, cuRes);
			return 1;
		}
	}
	*outModule = mod;
	return 0;
}

static void eosEmbUnloadModule(EosCudaRuntime* rt, CUmodule mod) {
	if (mod == NULL) return;
	if (rt != NULL && rt->ctx != NULL) {
		cuCtxSetCurrent(rt->ctx);
	}
	cuModuleUnload(mod);
}

static int eosEmbAllocDevice(EosCudaRuntime* rt, size_t bytes, CUdeviceptr* out, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosEmbDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuMemAlloc(out, bytes);
	if (res != CUDA_SUCCESS) {
		*err = eosEmbDupCuError("cuMemAlloc", res);
		return 1;
	}
	return 0;
}

static int eosEmbAllocPinned(EosCudaRuntime* rt, size_t bytes, void** out, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosEmbDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuMemAllocHost(out, bytes);
	if (res != CUDA_SUCCESS) {
		*err = eosEmbDupCuError("cuMemAllocHost", res);
		return 1;
	}
	return 0;
}

static void eosEmbFreePinned(EosCudaRuntime* rt, void* ptr) {
	if (ptr == NULL) return;
	if (rt != NULL && rt->ctx != NULL) {
		cuCtxSetCurrent(rt->ctx);
	}
	cuMemFreeHost(ptr);
}

static int eosEmbMemcpyHtoDAsync(EosCudaRuntime* rt, CUdeviceptr dst, const void* src, size_t bytes, CUstream stream, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosEmbDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuMemcpyHtoDAsync(dst, src, bytes, stream);
	if (res != CUDA_SUCCESS) {
		*err = eosEmbDupCuError("cuMemcpyHtoDAsync", res);
		return 1;
	}
	return 0;
}

static int eosEmbMemcpyDtoHAsync(EosCudaRuntime* rt, void* dst, CUdeviceptr src, size_t bytes, CUstream stream, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosEmbDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuMemcpyDtoHAsync(dst, src, bytes, stream);
	if (res != CUDA_SUCCESS) {
		*err = eosEmbDupCuError("cuMemcpyDtoHAsync", res);
		return 1;
	}
	return 0;
}

static int eosEmbStreamSynchronize(EosCudaRuntime* rt, CUstream stream, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosEmbDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuStreamSynchronize(stream);
	if (res != CUDA_SUCCESS) {
		*err = eosEmbDupCuError("cuStreamSynchronize", res);
		return 1;
	}
	return 0;
}

static int eosEmbLaunchKernel(
	EosCudaRuntime* rt,
	uint64_t streamAddr,
	CUfunction fn,
	unsigned int gx,
	unsigned int gy,
	unsigned int gz,
	unsigned int bx,
	unsigned int by,
	unsigned int bz,
	void** args,
	char** err
) {
	CUresult cuRes = cuCtxSetCurrent(rt->ctx);
	if (cuRes != CUDA_SUCCESS) {
		*err = eosEmbDupCuError("cuCtxSetCurrent", cuRes);
		return 1;
	}
	CUstream s = streamAddr != 0 ? (CUstream)(uintptr_t)streamAddr : rt->stream;
	cuRes = cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, s, args, NULL);
	if (cuRes != CUDA_SUCCESS) {
		*err = eosEmbDupCuError("cuLaunchKernel", cuRes);
		return 1;
	}
	return 0;
}

static int eosEmbLaunchComputeSeqLens(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t masks, uint64_t seqLens, int n, int t, char** err) {
	unsigned int grid = (unsigned int)((n + 127) / 128);
	void* args[] = {&masks, &seqLens, &n, &t};
	return eosEmbLaunchKernel(rt, stream, fn, grid, 1, 1, 128, 1, 1, args, err);
}

static int eosEmbLaunchPoolFwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t hidden, uint64_t masks, uint64_t pooled, int n, int t, int d, int isCLS, char** err) {
	unsigned int gx = (unsigned int)((d + 255) / 256);
	unsigned int gy = (unsigned int)n;
	void* args[] = {&hidden, &masks, &pooled, &n, &t, &d, &isCLS};
	return eosEmbLaunchKernel(rt, stream, fn, gx, gy, 1, 256, 1, 1, args, err);
}

static int eosEmbLaunchPoolBwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t dPooled, uint64_t masks, uint64_t dHidden, int n, int t, int d, int isCLS, char** err) {
	unsigned int gx = (unsigned int)((d + 255) / 256);
	unsigned int gy = (unsigned int)t;
	unsigned int gz = (unsigned int)n;
	void* args[] = {&dPooled, &masks, &dHidden, &n, &t, &d, &isCLS};
	return eosEmbLaunchKernel(rt, stream, fn, gx, gy, gz, 256, 1, 1, args, err);
}

static int eosEmbLaunchPrefixL2Fwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t pooled, uint64_t normed, uint64_t invNorms, int n, int fullD, int prefixD, char** err) {
	void* args[] = {&pooled, &normed, &invNorms, &n, &fullD, &prefixD};
	return eosEmbLaunchKernel(rt, stream, fn, (unsigned int)n, 1, 1, 256, 1, 1, args, err);
}

static int eosEmbLaunchPrefixL2BwdAccum(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t dNormed, uint64_t normed, uint64_t invNorms, uint64_t dPooled, int n, int fullD, int prefixD, char** err) {
	void* args[] = {&dNormed, &normed, &invNorms, &dPooled, &n, &fullD, &prefixD};
	return eosEmbLaunchKernel(rt, stream, fn, (unsigned int)n, 1, 1, 256, 1, 1, args, err);
}

static int eosEmbLaunchTurboQuantSTEQuant(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t u, int n, int prefixD, int bits, char** err) {
	void* args[] = {&u, &n, &prefixD, &bits};
	return eosEmbLaunchKernel(rt, stream, fn, (unsigned int)n, 1, 1, 256, 1, 1, args, err);
}

static int eosEmbLaunchInfoNCEMarginMSE(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t sim, uint64_t teacherMargins, uint64_t dSim, uint64_t dimMetrics, int b, float invTemp, float dimWeight, float marginWeight, int teacherStride, char** err) {
	void* args[] = {&sim, &teacherMargins, &dSim, &dimMetrics, &b, &invTemp, &dimWeight, &marginWeight, &teacherStride};
	return eosEmbLaunchKernel(rt, stream, fn, (unsigned int)b, 1, 1, 128, 1, 1, args, err);
}
*/
import "C"

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
	"unsafe"

	"m31labs.dev/eos/internal/nvrtcguard"
)

const embedderKernelsSource = `
typedef unsigned short eos_bf16;

__device__ __forceinline__ float bf16_to_f32(eos_bf16 h) {
    unsigned int u = ((unsigned int)h) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ eos_bf16 f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (eos_bf16)((u >> 16) | 0x0040u);
    }
    unsigned int rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return (eos_bf16)((u + rounding_bias) >> 16);
}

template<typename T> __device__ __forceinline__ float load_f32(const T* p, int idx);
template<> __device__ __forceinline__ float load_f32<float>(const float* p, int idx) { return p[idx]; }
template<> __device__ __forceinline__ float load_f32<eos_bf16>(const eos_bf16* p, int idx) { return bf16_to_f32(p[idx]); }

template<typename T> __device__ __forceinline__ void store_f32(T* p, int idx, float v);
template<> __device__ __forceinline__ void store_f32<float>(float* p, int idx, float v) { p[idx] = v; }
template<> __device__ __forceinline__ void store_f32<eos_bf16>(eos_bf16* p, int idx, float v) { p[idx] = f32_to_bf16(v); }

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();
    int numWarps = (blockDim.x + 31) >> 5;
    float blockVal = (threadIdx.x < numWarps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        blockVal = warp_reduce_sum(blockVal);
        if (lane == 0) {
            smem[0] = blockVal;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();
    int numWarps = (blockDim.x + 31) >> 5;
    float blockVal = (threadIdx.x < numWarps) ? smem[lane] : -1e30f;
    if (wid == 0) {
        blockVal = warp_reduce_max(blockVal);
        if (lane == 0) {
            smem[0] = blockVal;
        }
    }
    __syncthreads();
    return smem[0];
}

extern "C" __global__ void eos_emb_compute_seqlens(const int* masks, int* seqLens, int N, int T) {
    int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= N) return;
    int base = b * T;
    int lastActive = 0;
    for (int t = 0; t < T; ++t) {
        if (masks[base + t] != 0) {
            lastActive = t + 1;
        }
    }
    seqLens[b] = lastActive;
}

template<typename T>
__device__ __forceinline__ void pool_fwd_impl(const T* hidden, const int* masks, float* pooled, int N, int seqLen, int D, int isCLS) {
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int b = (int)blockIdx.y;
    if (b >= N || d >= D) return;
    if (isCLS) {
        pooled[b * D + d] = (masks[b * seqLen] != 0) ? load_f32(hidden, (b * seqLen) * D + d) : 0.0f;
        return;
    }
    int mBase = b * seqLen;
    int count = 0;
    float sum = 0.0f;
    for (int t = 0; t < seqLen; ++t) {
        if (masks[mBase + t] != 0) {
            sum += load_f32(hidden, (mBase + t) * D + d);
            count += 1;
        }
    }
    pooled[b * D + d] = (count > 0) ? (sum / (float)count) : 0.0f;
}

extern "C" __global__ void eos_emb_pool_fwd_f32(const float* hidden, const int* masks, float* pooled, int N, int seqLen, int D, int isCLS) {
    pool_fwd_impl(hidden, masks, pooled, N, seqLen, D, isCLS);
}
extern "C" __global__ void eos_emb_pool_fwd_bf16(const eos_bf16* hidden, const int* masks, float* pooled, int N, int seqLen, int D, int isCLS) {
    pool_fwd_impl(hidden, masks, pooled, N, seqLen, D, isCLS);
}

template<typename T>
__device__ __forceinline__ void pool_bwd_impl(const float* dPooled, const int* masks, T* dHidden, int N, int seqLen, int D, int isCLS) {
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (b >= N || t >= seqLen || d >= D) return;
    int outIdx = (b * seqLen + t) * D + d;
    if (isCLS) {
        float g = (t == 0 && masks[b * seqLen] != 0) ? dPooled[b * D + d] : 0.0f;
        store_f32(dHidden, outIdx, g);
        return;
    }
    int mBase = b * seqLen;
    if (masks[mBase + t] == 0) {
        store_f32(dHidden, outIdx, 0.0f);
        return;
    }
    int count = 0;
    for (int k = 0; k < seqLen; ++k) {
        if (masks[mBase + k] != 0) {
            count += 1;
        }
    }
    float g = (count > 0) ? (dPooled[b * D + d] / (float)count) : 0.0f;
    store_f32(dHidden, outIdx, g);
}

extern "C" __global__ void eos_emb_pool_bwd_f32(const float* dPooled, const int* masks, float* dHidden, int N, int seqLen, int D, int isCLS) {
    pool_bwd_impl(dPooled, masks, dHidden, N, seqLen, D, isCLS);
}
extern "C" __global__ void eos_emb_pool_bwd_bf16(const float* dPooled, const int* masks, eos_bf16* dHidden, int N, int seqLen, int D, int isCLS) {
    pool_bwd_impl(dPooled, masks, dHidden, N, seqLen, D, isCLS);
}

extern "C" __global__ void eos_emb_prefix_l2_fwd(const float* pooled, float* normed, float* invNorms, int N, int fullD, int prefixD) {
    int row = (int)blockIdx.x;
    if (row >= N) return;
    int inBase = row * fullD;
    int outBase = row * prefixD;
    float sumSq = 0.0f;
    for (int d = (int)threadIdx.x; d < prefixD; d += (int)blockDim.x) {
        float v = pooled[inBase + d];
        sumSq += v * v;
    }
    float totalSq = block_reduce_sum(sumSq);
    float invNorm = (totalSq > 1e-24f) ? (1.0f / sqrtf(totalSq)) : 0.0f;
    if (threadIdx.x == 0) {
        invNorms[row] = invNorm;
    }
    for (int d = (int)threadIdx.x; d < prefixD; d += (int)blockDim.x) {
        normed[outBase + d] = pooled[inBase + d] * invNorm;
    }
}

extern "C" __global__ void eos_emb_prefix_l2_bwd_accum(const float* dNormed, const float* normed, const float* invNorms, float* dPooled, int N, int fullD, int prefixD) {
    int row = (int)blockIdx.x;
    if (row >= N) return;
    float invNorm = invNorms[row];
    if (invNorm == 0.0f) return;
    int nBase = row * prefixD;
    int pBase = row * fullD;
    float dot = 0.0f;
    for (int d = (int)threadIdx.x; d < prefixD; d += (int)blockDim.x) {
        dot += dNormed[nBase + d] * normed[nBase + d];
    }
    float totalDot = block_reduce_sum(dot);
    for (int d = (int)threadIdx.x; d < prefixD; d += (int)blockDim.x) {
        float g = invNorm * (dNormed[nBase + d] - normed[nBase + d] * totalDot);
        dPooled[pBase + d] += g;
    }
}

extern "C" __global__ void eos_emb_turboquant_ste_quant(float* u, int N, int prefixD, int bits) {
    int row = (int)blockIdx.x;
    if (row >= N) return;
    int base = row * prefixD;
    float localMax = 0.0f;
    for (int d = (int)threadIdx.x; d < prefixD; d += (int)blockDim.x) {
        localMax = fmaxf(localMax, fabsf(u[base + d]));
    }
    float maxAbs = block_reduce_max(localMax);
    if (maxAbs <= 1e-12f) {
        return;
    }
    float qmax = ((float)(1 << bits) - 1.0f) * 0.5f;
    float step = maxAbs / qmax;
    float invStep = qmax / maxAbs;
    for (int d = (int)threadIdx.x; d < prefixD; d += (int)blockDim.x) {
        float v = u[base + d];
        float q = floorf(v * invStep) + 0.5f;
        q = fminf(fmaxf(q, -qmax), qmax);
        u[base + d] = q * step;
    }
}

extern "C" __global__ void eos_emb_infonce_margin_mse(
    const float* sim,
    const float* teacherMargins,
    float* dSim,
    float* dimMetrics,
    int B,
    float invTemp,
    float dimWeight,
    float marginWeight,
    int teacherStride
) {
    int row = (int)blockIdx.x;
    if (row >= B) return;
    int rowBase = row * B;

    float localMax = -1e30f;
    for (int j = (int)threadIdx.x; j < B; j += (int)blockDim.x) {
        localMax = fmaxf(localMax, sim[rowBase + j] * invTemp);
    }
    float maxLogit = block_reduce_max(localMax);

    float sDiag = sim[rowBase + row];
    float localSumExp = 0.0f;
    float localErrSum = 0.0f;
    float localNegCosSum = 0.0f;
    bool useMargin = (marginWeight > 0.0f && teacherMargins != NULL && teacherStride > 0 && B > 1);
    for (int j = (int)threadIdx.x; j < B; j += (int)blockDim.x) {
        float s = sim[rowBase + j];
        localSumExp += expf(s * invTemp - maxLogit);
        if (j != row) {
            localNegCosSum += s;
            if (useMargin) {
                float tMargin = (teacherStride == 1) ? teacherMargins[row] : teacherMargins[rowBase + j];
                localErrSum += (sDiag - s) - tMargin;
            }
        }
    }
    float sumExp = block_reduce_sum(localSumExp);
    float errSum = block_reduce_sum(localErrSum);
    float negCosSum = block_reduce_sum(localNegCosSum);

    float invSumExp = (sumExp > 0.0f) ? (1.0f / sumExp) : 0.0f;
    float invB = 1.0f / (float)B;
    float marginSqCoeff = useMargin ? (marginWeight / (float)(B * (B - 1))) : 0.0f;
    float marginCoeff = 2.0f * marginSqCoeff;

    float localMarginLoss = 0.0f;
    for (int j = (int)threadIdx.x; j < B; j += (int)blockDim.x) {
        float s = sim[rowBase + j];
        float p = expf(s * invTemp - maxLogit) * invSumExp;
        float gInfo = invB * invTemp * (p - (j == row ? 1.0f : 0.0f));
        float gMargin = 0.0f;
        if (useMargin) {
            if (j == row) {
                gMargin = marginCoeff * errSum;
            } else {
                float tMargin = (teacherStride == 1) ? teacherMargins[row] : teacherMargins[rowBase + j];
                float err = (sDiag - s) - tMargin;
                gMargin = -marginCoeff * err;
                localMarginLoss += marginSqCoeff * err * err;
            }
        }
        dSim[rowBase + j] = dimWeight * (gInfo + gMargin);
    }
    float rowMarginLoss = block_reduce_sum(localMarginLoss);

    if (threadIdx.x == 0) {
        float pDiag = expf(sDiag * invTemp - maxLogit) * invSumExp;
        float rowInfoLoss = -logf(fmaxf(pDiag, 1e-30f)) * invB;
        atomicAdd(&dimMetrics[0], rowInfoLoss);
        atomicAdd(&dimMetrics[1], rowMarginLoss);
        atomicAdd(&dimMetrics[2], sDiag);
        atomicAdd(&dimMetrics[3], negCosSum);
    }
}
`

type embKernelKind int

const (
	ekComputeSeqLens embKernelKind = iota
	ekPoolFwdF32
	ekPoolFwdBF16
	ekPoolBwdF32
	ekPoolBwdBF16
	ekPrefixL2Fwd
	ekPrefixL2BwdAccum
	ekTurboQuantSTEQuant
	ekInfoNCEMarginMSE
	ekCount
)

var embKernelEntryNames = [ekCount]string{
	ekComputeSeqLens:     "eos_emb_compute_seqlens",
	ekPoolFwdF32:         "eos_emb_pool_fwd_f32",
	ekPoolFwdBF16:        "eos_emb_pool_fwd_bf16",
	ekPoolBwdF32:         "eos_emb_pool_bwd_f32",
	ekPoolBwdBF16:        "eos_emb_pool_bwd_bf16",
	ekPrefixL2Fwd:        "eos_emb_prefix_l2_fwd",
	ekPrefixL2BwdAccum:   "eos_emb_prefix_l2_bwd_accum",
	ekTurboQuantSTEQuant: "eos_emb_turboquant_ste_quant",
	ekInfoNCEMarginMSE:   "eos_emb_infonce_margin_mse",
}

type embedderKernels struct {
	rt     *deviceRuntime
	module C.CUmodule
	funcs  [ekCount]C.CUfunction
}

func newEmbedderKernels(rt *deviceRuntime) (*embedderKernels, error) {
	if rt == nil || rt.ptr == nil {
		return nil, fmt.Errorf("embedderKernels requires valid deviceRuntime")
	}
	cSrc := C.CString(embedderKernelsSource)
	defer C.free(unsafe.Pointer(cSrc))

	cEntries := make([]*C.char, ekCount)
	for i := 0; i < int(ekCount); i++ {
		cEntries[i] = C.CString(embKernelEntryNames[i])
	}
	defer func() {
		for _, p := range cEntries {
			C.free(unsafe.Pointer(p))
		}
	}()

	var mod C.CUmodule
	var funcs [ekCount]C.CUfunction
	var logStr *C.char
	var errStr *C.char
	rc := nvrtcguard.Compile(func() C.int {
		return C.eosEmbCompileModule(
			rt.ptr,
			cSrc,
			(**C.char)(unsafe.Pointer(&cEntries[0])),
			C.int(ekCount),
			&mod,
			(*C.CUfunction)(unsafe.Pointer(&funcs[0])),
			&logStr,
			&errStr,
		)
	})
	logText := cStringValue(logStr)
	if rc != 0 {
		err := cStringError(errStr)
		if logText != "" {
			return nil, fmt.Errorf("%w\nNVRTC log:\n%s", err, logText)
		}
		return nil, err
	}
	return &embedderKernels{
		rt:     rt,
		module: mod,
		funcs:  funcs,
	}, nil
}

func (k *embedderKernels) Close() {
	if k == nil {
		return
	}
	if k.module != nil && k.rt != nil && k.rt.ptr != nil {
		C.eosEmbUnloadModule(k.rt.ptr, k.module)
		k.module = nil
	}
}

func (k *embedderKernels) ComputeSeqLens(stream uintptr, masks, seqLens uint64, n, t int) error {
	if n <= 0 {
		return nil
	}
	var errStr *C.char
	if C.eosEmbLaunchComputeSeqLens(k.rt.ptr, C.uint64_t(stream), k.funcs[ekComputeSeqLens], C.uint64_t(masks), C.uint64_t(seqLens), C.int(n), C.int(t), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *embedderKernels) PoolFwd(stream uintptr, hidden, masks, pooled uint64, n, t, d int, isCLS, bf16 bool) error {
	if n <= 0 || t <= 0 || d <= 0 {
		return nil
	}
	fk := ekPoolFwdF32
	if bf16 {
		fk = ekPoolFwdBF16
	}
	clsInt := C.int(0)
	if isCLS {
		clsInt = 1
	}
	var errStr *C.char
	if C.eosEmbLaunchPoolFwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(hidden), C.uint64_t(masks), C.uint64_t(pooled), C.int(n), C.int(t), C.int(d), clsInt, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *embedderKernels) PoolBwd(stream uintptr, dPooled, masks, dHidden uint64, n, t, d int, isCLS, bf16 bool) error {
	if n <= 0 || t <= 0 || d <= 0 {
		return nil
	}
	fk := ekPoolBwdF32
	if bf16 {
		fk = ekPoolBwdBF16
	}
	clsInt := C.int(0)
	if isCLS {
		clsInt = 1
	}
	var errStr *C.char
	if C.eosEmbLaunchPoolBwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(dPooled), C.uint64_t(masks), C.uint64_t(dHidden), C.int(n), C.int(t), C.int(d), clsInt, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *embedderKernels) PrefixL2Fwd(stream uintptr, pooled, normed, invNorms uint64, n, fullD, prefixD int) error {
	if n <= 0 || prefixD <= 0 {
		return nil
	}
	var errStr *C.char
	if C.eosEmbLaunchPrefixL2Fwd(k.rt.ptr, C.uint64_t(stream), k.funcs[ekPrefixL2Fwd], C.uint64_t(pooled), C.uint64_t(normed), C.uint64_t(invNorms), C.int(n), C.int(fullD), C.int(prefixD), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *embedderKernels) PrefixL2BwdAccum(stream uintptr, dNormed, normed, invNorms, dPooled uint64, n, fullD, prefixD int) error {
	if n <= 0 || prefixD <= 0 {
		return nil
	}
	var errStr *C.char
	if C.eosEmbLaunchPrefixL2BwdAccum(k.rt.ptr, C.uint64_t(stream), k.funcs[ekPrefixL2BwdAccum], C.uint64_t(dNormed), C.uint64_t(normed), C.uint64_t(invNorms), C.uint64_t(dPooled), C.int(n), C.int(fullD), C.int(prefixD), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *embedderKernels) TurboQuantSTEQuant(stream uintptr, u uint64, n, prefixD, bits int) error {
	if n <= 0 || prefixD <= 0 || bits <= 0 {
		return nil
	}
	var errStr *C.char
	if C.eosEmbLaunchTurboQuantSTEQuant(k.rt.ptr, C.uint64_t(stream), k.funcs[ekTurboQuantSTEQuant], C.uint64_t(u), C.int(n), C.int(prefixD), C.int(bits), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *embedderKernels) InfoNCEMarginMSE(stream uintptr, sim, teacherMargins, dSim, dimMetrics uint64, b int, invTemp, dimWeight, marginWeight float32, teacherStride int) error {
	if b <= 0 {
		return nil
	}
	var errStr *C.char
	if C.eosEmbLaunchInfoNCEMarginMSE(k.rt.ptr, C.uint64_t(stream), k.funcs[ekInfoNCEMarginMSE], C.uint64_t(sim), C.uint64_t(teacherMargins), C.uint64_t(dSim), C.uint64_t(dimMetrics), C.int(b), C.float(invTemp), C.float(dimWeight), C.float(marginWeight), C.int(teacherStride), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

// FastEmbedderTrainConfig configures a native CUDA contrastive/Matryoshka embedder trainer.
type FastEmbedderTrainConfig struct {
	VocabSize               int
	MaxSeqLen               int
	MaxBatchSize            int
	ModelDim                int
	FFNDim                  int
	NumLayers               int
	NumHeads                int
	NumKVHeads              int
	UseBF16                 bool
	UseRMSNorm              bool
	UseSwiGLU               bool
	ActivationCheckpointing bool
	NormEps                 float32
	RoPEBase                float32
	Pooling                 string
	Temperature             float32
	MatryoshkaDims          []int
	MatryoshkaWeights       []float32
	MarginMSEWeight         float32
	TurboQuantNoiseBits     int
	TurboQuantSeed          int64
	LearningRate            float32
	Beta1                   float32
	Beta2                   float32
	Epsilon                 float32
	WeightDecay             float32
	GradClip                float32
	InitSeed                int64
}

// FastEmbedderStepMetrics reports losses, cosine margins, and throughput counters from one contrastive step.
type FastEmbedderStepMetrics struct {
	Loss            float32
	ContrastiveLoss float32
	MarginMSELoss   float32
	MeanPosCosine   float32
	MeanNegCosine   float32
	DimLosses       []float32
	DimPosCosines   []float32
	DimNegCosines   []float32
	Step            int
	TokensProcessed int
	PairsProcessed  int
}

// FastEmbedderTrainer trains bidirectional transformer embedders end-to-end on GPU
// using cublasLt Tensor Cores, FlashAttention-2, static 4-slab memory, Matryoshka InfoNCE,
// MarginMSE distillation, and optional TurboQuant STE noise injection.
type FastEmbedderTrainer struct {
	cfg         FastEmbedderTrainConfig
	pedanticF32 bool
	headDim     int
	qDim        int
	kvDim       int
	allocMaxB   int

	rt         *deviceRuntime
	lt         *FastCublasLt
	kernels    *FastKernels
	embKernels *embedderKernels

	computeStream C.CUstream

	// Static 4 device slabs.
	slabWeights     C.CUdeviceptr
	slabGrads       C.CUdeviceptr
	slabCheckpoints C.CUdeviceptr
	slabScratch     C.CUdeviceptr

	weightsBytes     int
	gradsBytes       int
	checkpointsBytes int
	scratchBytes     int

	// Parameter slab layout.
	totalParams int
	decayCutoff int
	paramMap    map[string]fastParamRange
	paramOrder  []string
	layerParams []fastLayerParamRanges
	tokEmbed    fastParamRange
	finalNormW  fastParamRange
	finalNormB  fastParamRange

	// Slab 1 pointers.
	masterParams C.CUdeviceptr
	mSlab        C.CUdeviceptr
	vSlab        C.CUdeviceptr
	bf16Params   C.CUdeviceptr
	cosTable     C.CUdeviceptr
	sinTable     C.CUdeviceptr
	rotMats      []C.CUdeviceptr
	devStep      C.CUdeviceptr
	devInvCorr   C.CUdeviceptr
	devNormSq    C.CUdeviceptr

	// Slab 2 pointer.
	gradSlab C.CUdeviceptr

	// Slab 3 pointers.
	layerIn      []C.CUdeviceptr
	finalPreNorm C.CUdeviceptr
	layerActs    []fastLayerActBufs

	// Slab 4 scratch pointers.
	devTokens         C.CUdeviceptr
	devMasks          C.CUdeviceptr
	devSeqLens        C.CUdeviceptr
	devTeacherMargins C.CUdeviceptr

	dH            C.CUdeviceptr
	dHNext        C.CUdeviceptr
	dN            C.CUdeviceptr
	dFfnAct       C.CUdeviceptr
	dFfnPre       C.CUdeviceptr
	dAttnOut      C.CUdeviceptr
	dRowScratch   C.CUdeviceptr
	dQF32         C.CUdeviceptr
	dKF32         C.CUdeviceptr
	dVF32         C.CUdeviceptr
	dQAct         C.CUdeviceptr
	dKAct         C.CUdeviceptr
	dVAct         C.CUdeviceptr
	finalNormOut  C.CUdeviceptr
	finalInvRms   C.CUdeviceptr
	finalMean     C.CUdeviceptr
	dFinalNormOut C.CUdeviceptr

	pooled      C.CUdeviceptr
	dPooled     C.CUdeviceptr
	normed      C.CUdeviceptr
	invNorms    C.CUdeviceptr
	quantNormed C.CUdeviceptr
	rotScratch  C.CUdeviceptr
	dNormed     C.CUdeviceptr
	simMatrix   C.CUdeviceptr
	dSimMatrix  C.CUdeviceptr
	dimMetrics  C.CUdeviceptr

	// Pinned host staging buffers.
	pinnedTokens  unsafe.Pointer
	pinnedMasks   unsafe.Pointer
	pinnedMargins unsafe.Pointer
	pinnedMetrics unsafe.Pointer

	stepCount int
}

func normalizeFastEmbedderConfig(cfg FastEmbedderTrainConfig) (FastEmbedderTrainConfig, error) {
	if cfg.VocabSize <= 0 {
		return cfg, fmt.Errorf("VocabSize must be > 0, got %d", cfg.VocabSize)
	}
	if cfg.MaxSeqLen <= 0 {
		return cfg, fmt.Errorf("MaxSeqLen must be > 0, got %d", cfg.MaxSeqLen)
	}
	if cfg.MaxBatchSize <= 0 {
		cfg.MaxBatchSize = 64
	}
	if cfg.ModelDim <= 0 || cfg.FFNDim <= 0 || cfg.NumLayers <= 0 || cfg.NumHeads <= 0 {
		return cfg, fmt.Errorf("invalid model dims: D=%d FFN=%d L=%d Heads=%d", cfg.ModelDim, cfg.FFNDim, cfg.NumLayers, cfg.NumHeads)
	}
	if cfg.NumKVHeads <= 0 {
		cfg.NumKVHeads = cfg.NumHeads
	}
	if cfg.ModelDim%cfg.NumHeads != 0 {
		return cfg, fmt.Errorf("ModelDim %d must be divisible by NumHeads %d", cfg.ModelDim, cfg.NumHeads)
	}
	if cfg.NumHeads%cfg.NumKVHeads != 0 {
		return cfg, fmt.Errorf("NumHeads %d must be divisible by NumKVHeads %d", cfg.NumHeads, cfg.NumKVHeads)
	}
	headDim := cfg.ModelDim / cfg.NumHeads
	if headDim%2 != 0 || headDim > 256 {
		return cfg, fmt.Errorf("headDim %d must be even and <= 256", headDim)
	}
	if cfg.NormEps <= 0 {
		cfg.NormEps = 1e-5
	}
	if cfg.RoPEBase <= 0 {
		cfg.RoPEBase = 10000.0
	}
	cfg.Pooling = strings.ToLower(strings.TrimSpace(cfg.Pooling))
	if cfg.Pooling == "" {
		cfg.Pooling = "masked_mean"
	}
	if cfg.Pooling != "masked_mean" && cfg.Pooling != "cls" {
		return cfg, fmt.Errorf("Pooling must be \"cls\" or \"masked_mean\", got %q", cfg.Pooling)
	}
	if cfg.Temperature <= 0 {
		cfg.Temperature = 0.05
	}
	if len(cfg.MatryoshkaDims) == 0 {
		cfg.MatryoshkaDims = []int{cfg.ModelDim}
	} else {
		dimsCopy := make([]int, len(cfg.MatryoshkaDims))
		copy(dimsCopy, cfg.MatryoshkaDims)
		cfg.MatryoshkaDims = dimsCopy
	}
	for i, d := range cfg.MatryoshkaDims {
		if d <= 0 || d > cfg.ModelDim {
			return cfg, fmt.Errorf("MatryoshkaDims[%d]=%d out of range [1, %d]", i, d, cfg.ModelDim)
		}
	}
	if len(cfg.MatryoshkaWeights) == 0 {
		w := float32(1.0) / float32(len(cfg.MatryoshkaDims))
		cfg.MatryoshkaWeights = make([]float32, len(cfg.MatryoshkaDims))
		for i := range cfg.MatryoshkaWeights {
			cfg.MatryoshkaWeights[i] = w
		}
	} else {
		if len(cfg.MatryoshkaWeights) != len(cfg.MatryoshkaDims) {
			return cfg, fmt.Errorf("MatryoshkaWeights len=%d must match MatryoshkaDims len=%d", len(cfg.MatryoshkaWeights), len(cfg.MatryoshkaDims))
		}
		wCopy := make([]float32, len(cfg.MatryoshkaWeights))
		copy(wCopy, cfg.MatryoshkaWeights)
		cfg.MatryoshkaWeights = wCopy
	}
	if cfg.MarginMSEWeight < 0 {
		return cfg, fmt.Errorf("MarginMSEWeight must be >= 0, got %v", cfg.MarginMSEWeight)
	}
	if cfg.TurboQuantNoiseBits != 0 && (cfg.TurboQuantNoiseBits < 2 || cfg.TurboQuantNoiseBits > 8) {
		return cfg, fmt.Errorf("TurboQuantNoiseBits must be 0 or in [2, 8], got %d", cfg.TurboQuantNoiseBits)
	}
	if cfg.LearningRate <= 0 {
		cfg.LearningRate = 1e-3
	}
	if cfg.Beta1 <= 0 {
		cfg.Beta1 = 0.9
	}
	if cfg.Beta2 <= 0 {
		cfg.Beta2 = 0.999
	}
	if cfg.Epsilon <= 0 {
		cfg.Epsilon = 1e-8
	}
	if cfg.GradClip < 0 {
		return cfg, fmt.Errorf("GradClip must be >= 0, got %v", cfg.GradClip)
	}
	if cfg.InitSeed == 0 {
		cfg.InitSeed = 42
	}
	return cfg, nil
}

// NewFastEmbedderTrainer allocates static 4-slab GPU memory, compiles NVRTC kernels,
// initializes cublasLt, and precomputes RoPE and TurboQuant orthogonal tables.
func NewFastEmbedderTrainer(cfg FastEmbedderTrainConfig) (*FastEmbedderTrainer, error) {
	cfg, err := normalizeFastEmbedderConfig(cfg)
	if err != nil {
		return nil, err
	}
	rt, err := newDeviceRuntime()
	if err != nil {
		return nil, err
	}
	if rt == nil {
		return nil, fmt.Errorf("cuda runtime unavailable")
	}

	lt, err := NewFastCublasLt(rt)
	if err != nil {
		rt.close()
		return nil, err
	}
	kernels, err := NewFastKernels(rt)
	if err != nil {
		lt.Close()
		rt.close()
		return nil, err
	}
	embKernels, err := newEmbedderKernels(rt)
	if err != nil {
		kernels.Close()
		lt.Close()
		rt.close()
		return nil, err
	}

	t := &FastEmbedderTrainer{
		cfg:           cfg,
		headDim:       cfg.ModelDim / cfg.NumHeads,
		qDim:          cfg.ModelDim,
		kvDim:         cfg.NumKVHeads * (cfg.ModelDim / cfg.NumHeads),
		allocMaxB:     cfg.MaxBatchSize,
		rt:            rt,
		lt:            lt,
		kernels:       kernels,
		embKernels:    embKernels,
		computeStream: rt.ptr.stream,
		paramMap:      make(map[string]fastParamRange),
	}

	if err := t.buildWeightsLayoutAndAllocate(); err != nil {
		_ = t.Close()
		return nil, err
	}
	if err := t.allocateActivationSlabs(t.allocMaxB); err != nil {
		_ = t.Close()
		return nil, err
	}
	if err := t.initParametersAndTables(); err != nil {
		_ = t.Close()
		return nil, err
	}
	return t, nil
}

func (t *FastEmbedderTrainer) allocParam(name string, elems int) fastParamRange {
	r := fastParamRange{offset: t.totalParams, size: elems}
	t.paramMap[name] = r
	t.paramOrder = append(t.paramOrder, name)
	t.totalParams += alignUp(elems, 128)
	return r
}

func (t *FastEmbedderTrainer) allocDeviceBytes(bytes int) (C.CUdeviceptr, error) {
	var ptr C.CUdeviceptr
	var errStr *C.char
	if C.eosEmbAllocDevice(t.rt.ptr, C.size_t(bytes), &ptr, &errStr) != 0 {
		return 0, cStringError(errStr)
	}
	return ptr, nil
}

func (t *FastEmbedderTrainer) buildWeightsLayoutAndAllocate() error {
	cfg := t.cfg
	d := cfg.ModelDim
	ffn := cfg.FFNDim

	t.layerParams = make([]fastLayerParamRanges, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		lp := &t.layerParams[l]
		lp.wq = t.allocParam(fmt.Sprintf("layer.%d.wq", l), t.qDim*d)
		lp.wk = t.allocParam(fmt.Sprintf("layer.%d.wk", l), t.kvDim*d)
		lp.wv = t.allocParam(fmt.Sprintf("layer.%d.wv", l), t.kvDim*d)
		lp.wo = t.allocParam(fmt.Sprintf("layer.%d.wo", l), d*t.qDim)
		if cfg.UseSwiGLU {
			lp.wGateUp = t.allocParam(fmt.Sprintf("layer.%d.wgate_up", l), 2*ffn*d)
		} else {
			lp.w1 = t.allocParam(fmt.Sprintf("layer.%d.w1", l), ffn*d)
		}
		lp.wDown = t.allocParam(fmt.Sprintf("layer.%d.wdown", l), d*ffn)
	}
	t.tokEmbed = t.allocParam("tok_embed", cfg.VocabSize*d)
	t.decayCutoff = t.totalParams

	for l := 0; l < cfg.NumLayers; l++ {
		lp := &t.layerParams[l]
		lp.norm1W = t.allocParam(fmt.Sprintf("layer.%d.norm1_w", l), d)
		if !cfg.UseRMSNorm {
			lp.norm1B = t.allocParam(fmt.Sprintf("layer.%d.norm1_b", l), d)
		}
		lp.norm2W = t.allocParam(fmt.Sprintf("layer.%d.norm2_w", l), d)
		if !cfg.UseRMSNorm {
			lp.norm2B = t.allocParam(fmt.Sprintf("layer.%d.norm2_b", l), d)
		}
	}
	t.finalNormW = t.allocParam("final_norm_w", d)
	if !cfg.UseRMSNorm {
		t.finalNormB = t.allocParam("final_norm_b", d)
	}

	halfDim := t.headDim / 2
	ropeElems := cfg.MaxSeqLen * halfDim

	wOff := 0
	allocW := func(bytes int) int {
		off := alignUp(wOff, 256)
		wOff = off + alignUp(bytes, 256)
		return off
	}
	masterOff := allocW(t.totalParams * 4)
	mOff := allocW(t.totalParams * 4)
	vOff := allocW(t.totalParams * 4)
	bf16Off := -1
	if cfg.UseBF16 {
		bf16Off = allocW(t.totalParams * 2)
	}
	cosOff := allocW(ropeElems * 4)
	sinOff := allocW(ropeElems * 4)
	var rotOffs []int
	if cfg.TurboQuantNoiseBits > 0 {
		rotOffs = make([]int, len(cfg.MatryoshkaDims))
		for k, dk := range cfg.MatryoshkaDims {
			rotOffs[k] = allocW(dk * dk * 4)
		}
	}
	stepOff := allocW(4)
	invCorrOff := allocW(8)
	normSqOff := allocW(4)
	t.weightsBytes = alignUp(wOff, 256)

	var err error
	t.slabWeights, err = t.allocDeviceBytes(t.weightsBytes)
	if err != nil {
		return fmt.Errorf("alloc slabWeights (%d bytes): %w", t.weightsBytes, err)
	}
	t.masterParams = t.slabWeights + C.CUdeviceptr(masterOff)
	t.mSlab = t.slabWeights + C.CUdeviceptr(mOff)
	t.vSlab = t.slabWeights + C.CUdeviceptr(vOff)
	if bf16Off >= 0 {
		t.bf16Params = t.slabWeights + C.CUdeviceptr(bf16Off)
	}
	t.cosTable = t.slabWeights + C.CUdeviceptr(cosOff)
	t.sinTable = t.slabWeights + C.CUdeviceptr(sinOff)
	if len(rotOffs) > 0 {
		t.rotMats = make([]C.CUdeviceptr, len(rotOffs))
		for k, off := range rotOffs {
			t.rotMats[k] = t.slabWeights + C.CUdeviceptr(off)
		}
	}
	t.devStep = t.slabWeights + C.CUdeviceptr(stepOff)
	t.devInvCorr = t.slabWeights + C.CUdeviceptr(invCorrOff)
	t.devNormSq = t.slabWeights + C.CUdeviceptr(normSqOff)

	// Slab 2: Contiguous FP32 gradient slab.
	t.gradsBytes = alignUp(t.totalParams*4, 256)
	t.slabGrads, err = t.allocDeviceBytes(t.gradsBytes)
	if err != nil {
		return fmt.Errorf("alloc slabGrads (%d bytes): %w", t.gradsBytes, err)
	}
	t.gradSlab = t.slabGrads
	return nil
}

func (t *FastEmbedderTrainer) freeActivationSlabs() {
	if t.rt == nil || t.rt.ptr == nil {
		return
	}
	C.eosEmbFreePinned(t.rt.ptr, t.pinnedTokens)
	C.eosEmbFreePinned(t.rt.ptr, t.pinnedMasks)
	C.eosEmbFreePinned(t.rt.ptr, t.pinnedMargins)
	C.eosEmbFreePinned(t.rt.ptr, t.pinnedMetrics)
	t.pinnedTokens = nil
	t.pinnedMasks = nil
	t.pinnedMargins = nil
	t.pinnedMetrics = nil
	if t.slabScratch != 0 {
		_ = t.rt.freeBuffer(t.slabScratch)
		t.slabScratch = 0
	}
	if t.slabCheckpoints != 0 {
		_ = t.rt.freeBuffer(t.slabCheckpoints)
		t.slabCheckpoints = 0
	}
}

func (t *FastEmbedderTrainer) allocateActivationSlabs(maxB int) error {
	t.freeActivationSlabs()
	t.allocMaxB = maxB

	cfg := t.cfg
	d := cfg.ModelDim
	ffn := cfg.FFNDim
	actElemBytes := 4
	if cfg.UseBF16 {
		actElemBytes = 2
	}
	maxSeqs := 2 * maxB
	maxN := maxSeqs * cfg.MaxSeqLen
	lseElems := maxSeqs * cfg.NumHeads * cfg.MaxSeqLen

	ffnPreCols := ffn
	if cfg.UseSwiGLU {
		ffnPreCols = 2 * ffn
	}
	allocLayerActs := func(allocFn func(int) int) fastLayerActBufs {
		return fastLayerActBufs{
			n1:      C.CUdeviceptr(allocFn(maxN * d * actElemBytes)),
			q:       C.CUdeviceptr(allocFn(maxN * t.qDim * actElemBytes)),
			k:       C.CUdeviceptr(allocFn(maxN * t.kvDim * actElemBytes)),
			v:       C.CUdeviceptr(allocFn(maxN * t.kvDim * actElemBytes)),
			attnOut: C.CUdeviceptr(allocFn(maxN * t.qDim * actElemBytes)),
			hMid:    C.CUdeviceptr(allocFn(maxN * d * actElemBytes)),
			n2:      C.CUdeviceptr(allocFn(maxN * d * actElemBytes)),
			ffnPre:  C.CUdeviceptr(allocFn(maxN * ffnPreCols * actElemBytes)),
			ffnAct:  C.CUdeviceptr(allocFn(maxN * ffn * actElemBytes)),
			invRms1: C.CUdeviceptr(allocFn(maxN * 4)),
			mean1:   C.CUdeviceptr(allocFn(maxN * 4)),
			invRms2: C.CUdeviceptr(allocFn(maxN * 4)),
			mean2:   C.CUdeviceptr(allocFn(maxN * 4)),
			lse:     C.CUdeviceptr(allocFn(lseElems * 4)),
		}
	}
	resolveLayerActs := func(base C.CUdeviceptr, rel fastLayerActBufs) fastLayerActBufs {
		return fastLayerActBufs{
			n1:      base + rel.n1,
			q:       base + rel.q,
			k:       base + rel.k,
			v:       base + rel.v,
			attnOut: base + rel.attnOut,
			hMid:    base + rel.hMid,
			n2:      base + rel.n2,
			ffnPre:  base + rel.ffnPre,
			ffnAct:  base + rel.ffnAct,
			invRms1: base + rel.invRms1,
			mean1:   base + rel.mean1,
			invRms2: base + rel.invRms2,
			mean2:   base + rel.mean2,
			lse:     base + rel.lse,
		}
	}

	// Slab 3: Checkpoints.
	cOff := 0
	allocC := func(bytes int) int {
		off := alignUp(cOff, 256)
		cOff = off + alignUp(bytes, 256)
		return off
	}
	layerInOffs := make([]int, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		layerInOffs[l] = allocC(maxN * d * actElemBytes)
	}
	finalPreNormOff := allocC(maxN * d * actElemBytes)
	var ckptActRels []fastLayerActBufs
	if !cfg.ActivationCheckpointing {
		ckptActRels = make([]fastLayerActBufs, cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			ckptActRels[l] = allocLayerActs(allocC)
		}
	}
	t.checkpointsBytes = alignUp(cOff, 256)
	var err error
	t.slabCheckpoints, err = t.allocDeviceBytes(t.checkpointsBytes)
	if err != nil {
		return fmt.Errorf("alloc slabCheckpoints (%d bytes): %w", t.checkpointsBytes, err)
	}
	t.layerIn = make([]C.CUdeviceptr, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		t.layerIn[l] = t.slabCheckpoints + C.CUdeviceptr(layerInOffs[l])
	}
	t.finalPreNorm = t.slabCheckpoints + C.CUdeviceptr(finalPreNormOff)

	// Slab 4: Scratch + batch staging + contrastive buffers.
	sOff := 0
	allocS := func(bytes int) int {
		off := alignUp(sOff, 256)
		sOff = off + alignUp(bytes, 256)
		return off
	}
	var scratchActRel fastLayerActBufs
	if cfg.ActivationCheckpointing {
		scratchActRel = allocLayerActs(allocS)
	}
	tokensOff := allocS(maxN * 4)
	masksOff := allocS(maxN * 4)
	seqLensOff := allocS(maxSeqs * 4)
	marginsOff := allocS(maxB * maxB * 4)

	dHOff := allocS(maxN * d * actElemBytes)
	dHNextOff := allocS(maxN * d * actElemBytes)
	dNOff := allocS(maxN * d * actElemBytes)
	dFfnActOff := allocS(maxN * ffn * actElemBytes)
	dFfnPreOff := allocS(maxN * ffnPreCols * actElemBytes)
	dAttnOutOff := allocS(maxN * t.qDim * actElemBytes)
	dRowOff := allocS(lseElems * 4)
	dQF32Off := allocS(maxN * t.qDim * 4)
	dKF32Off := allocS(maxN * t.kvDim * 4)
	dVF32Off := allocS(maxN * t.kvDim * 4)
	dQActOff, dKActOff, dVActOff := dQF32Off, dKF32Off, dVF32Off
	if cfg.UseBF16 {
		dQActOff = allocS(maxN * t.qDim * 2)
		dKActOff = allocS(maxN * t.kvDim * 2)
		dVActOff = allocS(maxN * t.kvDim * 2)
	}
	finalNormOutOff := allocS(maxN * d * actElemBytes)
	finalInvRmsOff := allocS(maxN * 4)
	finalMeanOff := allocS(maxN * 4)
	dFinalNormOutOff := allocS(maxN * d * actElemBytes)

	pooledOff := allocS(maxSeqs * d * 4)
	dPooledOff := allocS(maxSeqs * d * 4)
	normedOff := allocS(maxSeqs * d * 4)
	invNormsOff := allocS(maxSeqs * 4)
	quantNormedOff := allocS(maxSeqs * d * 4)
	rotScratchOff := allocS(maxSeqs * d * 4)
	dNormedOff := allocS(maxSeqs * d * 4)
	simMatrixOff := allocS(maxB * maxB * 4)
	dSimMatrixOff := allocS(maxB * maxB * 4)
	dimMetricsOff := allocS(len(cfg.MatryoshkaDims) * 4 * 4)

	t.scratchBytes = alignUp(sOff, 256)
	t.slabScratch, err = t.allocDeviceBytes(t.scratchBytes)
	if err != nil {
		return fmt.Errorf("alloc slabScratch (%d bytes): %w", t.scratchBytes, err)
	}

	if cfg.ActivationCheckpointing {
		t.layerActs = []fastLayerActBufs{resolveLayerActs(t.slabScratch, scratchActRel)}
	} else {
		t.layerActs = make([]fastLayerActBufs, cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			t.layerActs[l] = resolveLayerActs(t.slabCheckpoints, ckptActRels[l])
		}
	}

	t.devTokens = t.slabScratch + C.CUdeviceptr(tokensOff)
	t.devMasks = t.slabScratch + C.CUdeviceptr(masksOff)
	t.devSeqLens = t.slabScratch + C.CUdeviceptr(seqLensOff)
	t.devTeacherMargins = t.slabScratch + C.CUdeviceptr(marginsOff)

	t.dH = t.slabScratch + C.CUdeviceptr(dHOff)
	t.dHNext = t.slabScratch + C.CUdeviceptr(dHNextOff)
	t.dN = t.slabScratch + C.CUdeviceptr(dNOff)
	t.dFfnAct = t.slabScratch + C.CUdeviceptr(dFfnActOff)
	t.dFfnPre = t.slabScratch + C.CUdeviceptr(dFfnPreOff)
	t.dAttnOut = t.slabScratch + C.CUdeviceptr(dAttnOutOff)
	t.dRowScratch = t.slabScratch + C.CUdeviceptr(dRowOff)
	t.dQF32 = t.slabScratch + C.CUdeviceptr(dQF32Off)
	t.dKF32 = t.slabScratch + C.CUdeviceptr(dKF32Off)
	t.dVF32 = t.slabScratch + C.CUdeviceptr(dVF32Off)
	t.dQAct = t.slabScratch + C.CUdeviceptr(dQActOff)
	t.dKAct = t.slabScratch + C.CUdeviceptr(dKActOff)
	t.dVAct = t.slabScratch + C.CUdeviceptr(dVActOff)
	t.finalNormOut = t.slabScratch + C.CUdeviceptr(finalNormOutOff)
	t.finalInvRms = t.slabScratch + C.CUdeviceptr(finalInvRmsOff)
	t.finalMean = t.slabScratch + C.CUdeviceptr(finalMeanOff)
	t.dFinalNormOut = t.slabScratch + C.CUdeviceptr(dFinalNormOutOff)

	t.pooled = t.slabScratch + C.CUdeviceptr(pooledOff)
	t.dPooled = t.slabScratch + C.CUdeviceptr(dPooledOff)
	t.normed = t.slabScratch + C.CUdeviceptr(normedOff)
	t.invNorms = t.slabScratch + C.CUdeviceptr(invNormsOff)
	t.quantNormed = t.slabScratch + C.CUdeviceptr(quantNormedOff)
	t.rotScratch = t.slabScratch + C.CUdeviceptr(rotScratchOff)
	t.dNormed = t.slabScratch + C.CUdeviceptr(dNormedOff)
	t.simMatrix = t.slabScratch + C.CUdeviceptr(simMatrixOff)
	t.dSimMatrix = t.slabScratch + C.CUdeviceptr(dSimMatrixOff)
	t.dimMetrics = t.slabScratch + C.CUdeviceptr(dimMetricsOff)

	var errStr *C.char
	if C.eosEmbAllocPinned(t.rt.ptr, C.size_t(maxN*4), &t.pinnedTokens, &errStr) != 0 {
		return cStringError(errStr)
	}
	if C.eosEmbAllocPinned(t.rt.ptr, C.size_t(maxN*4), &t.pinnedMasks, &errStr) != 0 {
		return cStringError(errStr)
	}
	if C.eosEmbAllocPinned(t.rt.ptr, C.size_t(maxB*maxB*4), &t.pinnedMargins, &errStr) != 0 {
		return cStringError(errStr)
	}
	if C.eosEmbAllocPinned(t.rt.ptr, C.size_t(len(cfg.MatryoshkaDims)*4*4), &t.pinnedMetrics, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (t *FastEmbedderTrainer) ensureBatchCapacity(batchSize int) error {
	if batchSize <= t.allocMaxB {
		return nil
	}
	return t.allocateActivationSlabs(batchSize)
}

func generateOrthogonalMatrixF32(dim int, seed int64) []float32 {
	rng := rand.New(rand.NewSource(seed))
	mat := make([]float64, dim*dim)
	for i := range mat {
		mat[i] = rng.NormFloat64()
	}
	// Two-pass Modified Gram-Schmidt for machine-precision orthogonality.
	for pass := 0; pass < 2; pass++ {
		for r := 0; r < dim; r++ {
			row := mat[r*dim : (r+1)*dim]
			for prev := 0; prev < r; prev++ {
				pRow := mat[prev*dim : (prev+1)*dim]
				var dot float64
				for c := 0; c < dim; c++ {
					dot += row[c] * pRow[c]
				}
				for c := 0; c < dim; c++ {
					row[c] -= dot * pRow[c]
				}
			}
			var normSq float64
			for c := 0; c < dim; c++ {
				normSq += row[c] * row[c]
			}
			invNorm := 1.0 / math.Sqrt(math.Max(normSq, 1e-24))
			for c := 0; c < dim; c++ {
				row[c] *= invNorm
			}
		}
	}
	out := make([]float32, dim*dim)
	for i, v := range mat {
		out[i] = float32(v)
	}
	return out
}

func (t *FastEmbedderTrainer) initParametersAndTables() error {
	cfg := t.cfg
	rng := rand.New(rand.NewSource(cfg.InitSeed))
	params := make([]float32, t.totalParams)

	initNormal := func(r fastParamRange, std float64) {
		for i := 0; i < r.size; i++ {
			params[r.offset+i] = float32(rng.NormFloat64() * std)
		}
	}
	initOnes := func(r fastParamRange) {
		for i := 0; i < r.size; i++ {
			params[r.offset+i] = 1.0
		}
	}

	stdProj := 0.02
	stdOut := 0.02 / math.Sqrt(2.0*float64(cfg.NumLayers))
	for l := 0; l < cfg.NumLayers; l++ {
		lp := &t.layerParams[l]
		initNormal(lp.wq, stdProj)
		initNormal(lp.wk, stdProj)
		initNormal(lp.wv, stdProj)
		initNormal(lp.wo, stdOut)
		if cfg.UseSwiGLU {
			initNormal(lp.wGateUp, stdProj)
		} else {
			initNormal(lp.w1, stdProj)
		}
		initNormal(lp.wDown, stdOut)
		initOnes(lp.norm1W)
		initOnes(lp.norm2W)
	}
	initNormal(t.tokEmbed, 0.02)
	initOnes(t.finalNormW)

	if err := t.WriteMasterParams(params); err != nil {
		return err
	}

	cs := uintptr(unsafe.Pointer(t.computeStream))
	if err := t.kernels.ZeroF32(cs, uint64(t.mSlab), t.totalParams); err != nil {
		return err
	}
	if err := t.kernels.ZeroF32(cs, uint64(t.vSlab), t.totalParams); err != nil {
		return err
	}
	if err := t.kernels.ZeroF32(cs, uint64(t.gradSlab), t.totalParams); err != nil {
		return err
	}
	if err := t.kernels.ZeroF32(cs, uint64(t.devStep), 1); err != nil {
		return err
	}

	halfDim := t.headDim / 2
	cosData := make([]float32, cfg.MaxSeqLen*halfDim)
	sinData := make([]float32, cfg.MaxSeqLen*halfDim)
	for pos := 0; pos < cfg.MaxSeqLen; pos++ {
		for i := 0; i < halfDim; i++ {
			freq := 1.0 / math.Pow(float64(cfg.RoPEBase), float64(2*i)/float64(t.headDim))
			theta := float64(pos) * freq
			cosData[pos*halfDim+i] = float32(math.Cos(theta))
			sinData[pos*halfDim+i] = float32(math.Sin(theta))
		}
	}
	if err := t.rt.copyFloat32ToBuffer(t.cosTable, cosData); err != nil {
		return err
	}
	if err := t.rt.copyFloat32ToBuffer(t.sinTable, sinData); err != nil {
		return err
	}

	if cfg.TurboQuantNoiseBits > 0 {
		for k, dk := range cfg.MatryoshkaDims {
			rotSeed := cfg.TurboQuantSeed ^ int64(uint64(dk)*0x9e3779b97f4a7c15) ^ int64(k+1)
			rot := generateOrthogonalMatrixF32(dk, rotSeed)
			if err := t.rt.copyFloat32ToBuffer(t.rotMats[k], rot); err != nil {
				return err
			}
		}
	}

	return t.rt.synchronize()
}

// Close releases all pinned host buffers, 4 device slabs, compiled kernels, cublasLt, and runtime.
func (t *FastEmbedderTrainer) Close() error {
	if t == nil {
		return nil
	}
	t.freeActivationSlabs()
	if t.rt != nil && t.rt.ptr != nil {
		if t.slabGrads != 0 {
			_ = t.rt.freeBuffer(t.slabGrads)
			t.slabGrads = 0
		}
		if t.slabWeights != 0 {
			_ = t.rt.freeBuffer(t.slabWeights)
			t.slabWeights = 0
		}
	}
	if t.embKernels != nil {
		t.embKernels.Close()
		t.embKernels = nil
	}
	if t.kernels != nil {
		t.kernels.Close()
		t.kernels = nil
	}
	if t.lt != nil {
		t.lt.Close()
		t.lt = nil
	}
	if t.rt != nil {
		t.rt.close()
		t.rt = nil
	}
	return nil
}

func (t *FastEmbedderTrainer) Config() FastEmbedderTrainConfig {
	if t == nil {
		return FastEmbedderTrainConfig{}
	}
	return t.cfg
}

func (t *FastEmbedderTrainer) TotalParams() int {
	if t == nil {
		return 0
	}
	return t.totalParams
}

func (t *FastEmbedderTrainer) SlabBytes() (weightsBytes, gradsBytes, checkpointsBytes, scratchBytes int) {
	if t == nil {
		return 0, 0, 0, 0
	}
	return t.weightsBytes, t.gradsBytes, t.checkpointsBytes, t.scratchBytes
}

func (t *FastEmbedderTrainer) ParamOffset(name string) (int, int, bool) {
	r, ok := t.paramMap[name]
	return r.offset, r.size, ok
}

func (t *FastEmbedderTrainer) ReadMasterParams() ([]float32, error) {
	out := make([]float32, t.totalParams)
	if err := t.rt.downloadFloat32(out, t.masterParams); err != nil {
		return nil, err
	}
	return out, nil
}

func (t *FastEmbedderTrainer) WriteMasterParams(params []float32) error {
	if len(params) != t.totalParams {
		return fmt.Errorf("WriteMasterParams len=%d want %d", len(params), t.totalParams)
	}
	if err := t.rt.copyFloat32ToBuffer(t.masterParams, params); err != nil {
		return err
	}
	if t.cfg.UseBF16 {
		if err := t.kernels.F32ToBF16(uintptr(unsafe.Pointer(t.computeStream)), uint64(t.masterParams), uint64(t.bf16Params), t.totalParams); err != nil {
			return err
		}
		return t.rt.synchronize()
	}
	return nil
}

func (t *FastEmbedderTrainer) ReadGradSlab() ([]float32, error) {
	out := make([]float32, t.totalParams)
	if err := t.rt.downloadFloat32(out, t.gradSlab); err != nil {
		return nil, err
	}
	return out, nil
}

// ExportWeightsF32 downloads the FP32 master parameter slab and returns named copies of each weight tensor.
func (t *FastEmbedderTrainer) ExportWeightsF32() (map[string][]float32, error) {
	if t == nil || t.rt == nil {
		return nil, fmt.Errorf("FastEmbedderTrainer is closed")
	}
	if err := t.rt.synchronize(); err != nil {
		return nil, err
	}
	params, err := t.ReadMasterParams()
	if err != nil {
		return nil, err
	}
	out := make(map[string][]float32, len(t.paramOrder))
	for _, name := range t.paramOrder {
		r := t.paramMap[name]
		buf := make([]float32, r.size)
		copy(buf, params[r.offset:r.offset+r.size])
		out[name] = buf
	}
	return out, nil
}

// LoadWeightsF32 validates and loads named FP32 tensors into masterParams (and syncs BF16 shadows).
func (t *FastEmbedderTrainer) LoadWeightsF32(weights map[string][]float32) error {
	if t == nil || t.rt == nil {
		return fmt.Errorf("FastEmbedderTrainer is closed")
	}
	params := make([]float32, t.totalParams)
	for _, name := range t.paramOrder {
		r := t.paramMap[name]
		w, ok := weights[name]
		if !ok {
			return fmt.Errorf("LoadWeightsF32 missing parameter %q", name)
		}
		if len(w) != r.size {
			return fmt.Errorf("LoadWeightsF32 parameter %q len=%d want %d", name, len(w), r.size)
		}
		copy(params[r.offset:r.offset+r.size], w)
	}
	return t.WriteMasterParams(params)
}

func (t *FastEmbedderTrainer) weightPtr(r fastParamRange) C.CUdeviceptr {
	if t.cfg.UseBF16 {
		return t.bf16Params + C.CUdeviceptr(r.offset*2)
	}
	return t.masterParams + C.CUdeviceptr(r.offset*4)
}

func (t *FastEmbedderTrainer) gradPtr(r fastParamRange) C.CUdeviceptr {
	return t.gradSlab + C.CUdeviceptr(r.offset*4)
}

func (t *FastEmbedderTrainer) actElemSize() int {
	if t.cfg.UseBF16 {
		return 2
	}
	return 4
}

func (t *FastEmbedderTrainer) gemmAct(stream C.CUstream, a, b, c C.CUdeviceptr, m, n, k int, transA, transB bool, alpha, beta float32) error {
	s := uintptr(unsafe.Pointer(stream))
	if t.cfg.UseBF16 {
		return t.lt.MatMulBF16(s, uint64(a), uint64(b), uint64(c), m, n, k, transA, transB, alpha, beta)
	}
	if t.pedanticF32 {
		return t.lt.MatMulF32Pedantic(s, uint64(a), uint64(b), uint64(c), m, n, k, transA, transB, alpha, beta)
	}
	return t.lt.MatMulTF32(s, uint64(a), uint64(b), uint64(c), m, n, k, transA, transB, alpha, beta)
}

func (t *FastEmbedderTrainer) gemmGradW(stream C.CUstream, a, b, c C.CUdeviceptr, m, n, k int, transA, transB bool, alpha, beta float32) error {
	s := uintptr(unsafe.Pointer(stream))
	if t.cfg.UseBF16 {
		return t.lt.MatMulBF16ToF32(s, uint64(a), uint64(b), uint64(c), m, n, k, transA, transB, alpha, beta)
	}
	if t.pedanticF32 {
		return t.lt.MatMulF32Pedantic(s, uint64(a), uint64(b), uint64(c), m, n, k, transA, transB, alpha, beta)
	}
	return t.lt.MatMulTF32(s, uint64(a), uint64(b), uint64(c), m, n, k, transA, transB, alpha, beta)
}

func (t *FastEmbedderTrainer) gemmF32(stream C.CUstream, a, b, c C.CUdeviceptr, m, n, k int, transA, transB bool, alpha, beta float32) error {
	s := uintptr(unsafe.Pointer(stream))
	return t.lt.MatMulF32Pedantic(s, uint64(a), uint64(b), uint64(c), m, n, k, transA, transB, alpha, beta)
}

func (t *FastEmbedderTrainer) forwardNorm(stream C.CUstream, x C.CUdeviceptr, wRange, bRange fastParamRange, out, invRms, mean C.CUdeviceptr, rows int) error {
	s := uintptr(unsafe.Pointer(stream))
	if t.cfg.UseRMSNorm {
		return t.kernels.RMSNormFwd(s, uint64(x), uint64(t.weightPtr(wRange)), uint64(out), uint64(invRms), rows, t.cfg.ModelDim, t.cfg.NormEps, t.cfg.UseBF16)
	}
	return t.kernels.LayerNormFwd(s, uint64(x), uint64(t.weightPtr(wRange)), uint64(t.weightPtr(bRange)), uint64(out), uint64(mean), uint64(invRms), rows, t.cfg.ModelDim, t.cfg.NormEps, t.cfg.UseBF16)
}

func (t *FastEmbedderTrainer) backwardNorm(stream C.CUstream, gradOut, x C.CUdeviceptr, wRange, bRange fastParamRange, mean, invRms, gradIn C.CUdeviceptr, rows int) error {
	s := uintptr(unsafe.Pointer(stream))
	if t.cfg.UseRMSNorm {
		return t.kernels.RMSNormBwd(s, uint64(gradOut), uint64(x), uint64(t.weightPtr(wRange)), uint64(invRms), uint64(gradIn), uint64(t.gradPtr(wRange)), rows, t.cfg.ModelDim, t.cfg.UseBF16)
	}
	return t.kernels.LayerNormBwd(s, uint64(gradOut), uint64(x), uint64(t.weightPtr(wRange)), uint64(mean), uint64(invRms), uint64(gradIn), uint64(t.gradPtr(wRange)), uint64(t.gradPtr(bRange)), rows, t.cfg.ModelDim, t.cfg.UseBF16)
}

func (t *FastEmbedderTrainer) forwardLayer(stream C.CUstream, l, numSeqs, seqLen int, hIn C.CUdeviceptr, acts fastLayerActBufs, hOut C.CUdeviceptr) error {
	cfg := t.cfg
	lp := &t.layerParams[l]
	n := numSeqs * seqLen
	d := cfg.ModelDim
	ffn := cfg.FFNDim
	bf16 := cfg.UseBF16
	s := uintptr(unsafe.Pointer(stream))

	if err := t.forwardNorm(stream, hIn, lp.norm1W, lp.norm1B, acts.n1, acts.invRms1, acts.mean1, n); err != nil {
		return err
	}
	if err := t.gemmAct(stream, acts.n1, t.weightPtr(lp.wq), acts.q, n, t.qDim, d, false, true, 1.0, 0.0); err != nil {
		return err
	}
	if err := t.gemmAct(stream, acts.n1, t.weightPtr(lp.wk), acts.k, n, t.kvDim, d, false, true, 1.0, 0.0); err != nil {
		return err
	}
	if err := t.gemmAct(stream, acts.n1, t.weightPtr(lp.wv), acts.v, n, t.kvDim, d, false, true, 1.0, 0.0); err != nil {
		return err
	}
	if err := t.kernels.RoPEFwd(s, uint64(acts.q), uint64(acts.q), uint64(t.cosTable), uint64(t.sinTable), numSeqs, seqLen, cfg.NumHeads, t.headDim, 0, bf16); err != nil {
		return err
	}
	if err := t.kernels.RoPEFwd(s, uint64(acts.k), uint64(acts.k), uint64(t.cosTable), uint64(t.sinTable), numSeqs, seqLen, cfg.NumKVHeads, t.headDim, 0, bf16); err != nil {
		return err
	}
	attnScale := float32(1.0 / math.Sqrt(float64(t.headDim)))
	if err := t.kernels.FlashAttnFwd(s, uint64(acts.q), uint64(acts.k), uint64(acts.v), uint64(acts.attnOut), uint64(acts.lse), uint64(t.devSeqLens), numSeqs, seqLen, cfg.NumHeads, cfg.NumKVHeads, t.headDim, attnScale, false, bf16); err != nil {
		return err
	}
	if err := t.gemmAct(stream, acts.attnOut, t.weightPtr(lp.wo), acts.hMid, n, d, t.qDim, false, true, 1.0, 0.0); err != nil {
		return err
	}
	if err := t.kernels.AddInplace(s, uint64(acts.hMid), uint64(hIn), n*d, bf16); err != nil {
		return err
	}
	if err := t.forwardNorm(stream, acts.hMid, lp.norm2W, lp.norm2B, acts.n2, acts.invRms2, acts.mean2, n); err != nil {
		return err
	}
	if cfg.UseSwiGLU {
		if err := t.gemmAct(stream, acts.n2, t.weightPtr(lp.wGateUp), acts.ffnPre, n, 2*ffn, d, false, true, 1.0, 0.0); err != nil {
			return err
		}
		upPtr := acts.ffnPre + C.CUdeviceptr(ffn*t.actElemSize())
		if err := t.kernels.SwiGLUFwd(s, uint64(acts.ffnPre), uint64(upPtr), uint64(acts.ffnAct), n, ffn, 2*ffn, bf16); err != nil {
			return err
		}
	} else {
		if err := t.gemmAct(stream, acts.n2, t.weightPtr(lp.w1), acts.ffnPre, n, ffn, d, false, true, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.kernels.GELUFwd(s, uint64(acts.ffnPre), uint64(acts.ffnAct), n*ffn, bf16); err != nil {
			return err
		}
	}
	if err := t.gemmAct(stream, acts.ffnAct, t.weightPtr(lp.wDown), hOut, n, d, ffn, false, true, 1.0, 0.0); err != nil {
		return err
	}
	return t.kernels.AddInplace(s, uint64(hOut), uint64(acts.hMid), n*d, bf16)
}

func (t *FastEmbedderTrainer) backwardLayer(stream C.CUstream, l, numSeqs, seqLen int, hIn C.CUdeviceptr, acts fastLayerActBufs) error {
	cfg := t.cfg
	lp := &t.layerParams[l]
	n := numSeqs * seqLen
	d := cfg.ModelDim
	ffn := cfg.FFNDim
	bf16 := cfg.UseBF16
	elemSize := t.actElemSize()
	s := uintptr(unsafe.Pointer(stream))

	// 1. FFN backward (input grad in t.dH)
	if err := t.gemmAct(stream, t.dH, t.weightPtr(lp.wDown), t.dFfnAct, n, ffn, d, false, false, 1.0, 0.0); err != nil {
		return err
	}
	if err := t.gemmGradW(stream, t.dH, acts.ffnAct, t.gradPtr(lp.wDown), d, ffn, n, true, false, 1.0, 1.0); err != nil {
		return err
	}
	if cfg.UseSwiGLU {
		upPtr := acts.ffnPre + C.CUdeviceptr(ffn*elemSize)
		dUpPtr := t.dFfnPre + C.CUdeviceptr(ffn*elemSize)
		if err := t.kernels.SwiGLUBwd(s, uint64(t.dFfnAct), uint64(acts.ffnPre), uint64(upPtr), uint64(t.dFfnPre), uint64(dUpPtr), n, ffn, 2*ffn, bf16); err != nil {
			return err
		}
		if err := t.gemmAct(stream, t.dFfnPre, t.weightPtr(lp.wGateUp), t.dN, n, d, 2*ffn, false, false, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.gemmGradW(stream, t.dFfnPre, acts.n2, t.gradPtr(lp.wGateUp), 2*ffn, d, n, true, false, 1.0, 1.0); err != nil {
			return err
		}
	} else {
		if err := t.kernels.GELUBwd(s, uint64(t.dFfnAct), uint64(acts.ffnPre), uint64(t.dFfnPre), n*ffn, bf16); err != nil {
			return err
		}
		if err := t.gemmAct(stream, t.dFfnPre, t.weightPtr(lp.w1), t.dN, n, d, ffn, false, false, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.gemmGradW(stream, t.dFfnPre, acts.n2, t.gradPtr(lp.w1), ffn, d, n, true, false, 1.0, 1.0); err != nil {
			return err
		}
	}

	// 2. Norm2 backward + FFN residual -> t.dHNext
	if err := t.backwardNorm(stream, t.dN, acts.hMid, lp.norm2W, lp.norm2B, acts.mean2, acts.invRms2, t.dHNext, n); err != nil {
		return err
	}
	if err := t.kernels.AddInplace(s, uint64(t.dHNext), uint64(t.dH), n*d, bf16); err != nil {
		return err
	}

	// 3. Attention backward (input grad in t.dHNext)
	if err := t.gemmAct(stream, t.dHNext, t.weightPtr(lp.wo), t.dAttnOut, n, t.qDim, d, false, false, 1.0, 0.0); err != nil {
		return err
	}
	if err := t.gemmGradW(stream, t.dHNext, acts.attnOut, t.gradPtr(lp.wo), d, t.qDim, n, true, false, 1.0, 1.0); err != nil {
		return err
	}
	// Ensure padded token positions have zero dK/dV when MHA (numQHeads == numKVHeads) skips them.
	if cfg.NumHeads == cfg.NumKVHeads {
		if err := t.kernels.ZeroF32(s, uint64(t.dKF32), n*t.kvDim); err != nil {
			return err
		}
		if err := t.kernels.ZeroF32(s, uint64(t.dVF32), n*t.kvDim); err != nil {
			return err
		}
	}
	attnScale := float32(1.0 / math.Sqrt(float64(t.headDim)))
	if err := t.kernels.FlashAttnBwd(s, uint64(acts.q), uint64(acts.k), uint64(acts.v), uint64(acts.attnOut), uint64(t.dAttnOut), uint64(acts.lse), uint64(t.dRowScratch), uint64(t.dQF32), uint64(t.dKF32), uint64(t.dVF32), uint64(t.devSeqLens), numSeqs, seqLen, cfg.NumHeads, cfg.NumKVHeads, t.headDim, attnScale, false, bf16); err != nil {
		return err
	}
	if bf16 {
		if err := t.kernels.F32ToBF16(s, uint64(t.dQF32), uint64(t.dQAct), n*t.qDim); err != nil {
			return err
		}
		if err := t.kernels.F32ToBF16(s, uint64(t.dKF32), uint64(t.dKAct), n*t.kvDim); err != nil {
			return err
		}
		if err := t.kernels.F32ToBF16(s, uint64(t.dVF32), uint64(t.dVAct), n*t.kvDim); err != nil {
			return err
		}
	}
	if err := t.kernels.RoPEBwd(s, uint64(t.dQAct), uint64(t.dQAct), uint64(t.cosTable), uint64(t.sinTable), numSeqs, seqLen, cfg.NumHeads, t.headDim, 0, bf16); err != nil {
		return err
	}
	if err := t.kernels.RoPEBwd(s, uint64(t.dKAct), uint64(t.dKAct), uint64(t.cosTable), uint64(t.sinTable), numSeqs, seqLen, cfg.NumKVHeads, t.headDim, 0, bf16); err != nil {
		return err
	}

	if err := t.gemmAct(stream, t.dQAct, t.weightPtr(lp.wq), t.dN, n, d, t.qDim, false, false, 1.0, 0.0); err != nil {
		return err
	}
	if err := t.gemmAct(stream, t.dKAct, t.weightPtr(lp.wk), t.dN, n, d, t.kvDim, false, false, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmAct(stream, t.dVAct, t.weightPtr(lp.wv), t.dN, n, d, t.kvDim, false, false, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmGradW(stream, t.dQAct, acts.n1, t.gradPtr(lp.wq), t.qDim, d, n, true, false, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmGradW(stream, t.dKAct, acts.n1, t.gradPtr(lp.wk), t.kvDim, d, n, true, false, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmGradW(stream, t.dVAct, acts.n1, t.gradPtr(lp.wv), t.kvDim, d, n, true, false, 1.0, 1.0); err != nil {
		return err
	}

	// 4. Norm1 backward + Attention residual -> t.dH
	if err := t.backwardNorm(stream, t.dN, hIn, lp.norm1W, lp.norm1B, acts.mean1, acts.invRms1, t.dH, n); err != nil {
		return err
	}
	return t.kernels.AddInplace(s, uint64(t.dH), uint64(t.dHNext), n*d, bf16)
}

func (t *FastEmbedderTrainer) runForwardBackbone(stream C.CUstream, numSeqs, seqLen int) error {
	cfg := t.cfg
	n := numSeqs * seqLen
	s := uintptr(unsafe.Pointer(stream))
	if err := t.embKernels.ComputeSeqLens(s, uint64(t.devMasks), uint64(t.devSeqLens), numSeqs, seqLen); err != nil {
		return err
	}
	if err := t.kernels.EmbedGatherFwd(s, uint64(t.devTokens), uint64(t.weightPtr(t.tokEmbed)), uint64(t.layerIn[0]), n, cfg.ModelDim, cfg.VocabSize, cfg.UseBF16); err != nil {
		return err
	}
	for l := 0; l < cfg.NumLayers; l++ {
		hOut := t.finalPreNorm
		if l+1 < cfg.NumLayers {
			hOut = t.layerIn[l+1]
		}
		acts := t.layerActs[0]
		if !cfg.ActivationCheckpointing {
			acts = t.layerActs[l]
		}
		if err := t.forwardLayer(stream, l, numSeqs, seqLen, t.layerIn[l], acts, hOut); err != nil {
			return err
		}
	}
	return t.forwardNorm(stream, t.finalPreNorm, t.finalNormW, t.finalNormB, t.finalNormOut, t.finalInvRms, t.finalMean, n)
}

func (t *FastEmbedderTrainer) runContrastiveAndBackward(stream C.CUstream, batchSize, seqLen, teacherStride int) error {
	cfg := t.cfg
	numSeqs := 2 * batchSize
	n := numSeqs * seqLen
	d := cfg.ModelDim
	bf16 := cfg.UseBF16
	isCLS := cfg.Pooling == "cls"
	s := uintptr(unsafe.Pointer(stream))

	// Zero gradient slab and contrastive accumulators.
	if err := t.kernels.ZeroF32(s, uint64(t.gradSlab), t.totalParams); err != nil {
		return err
	}
	if err := t.kernels.ZeroF32(s, uint64(t.dPooled), numSeqs*d); err != nil {
		return err
	}
	if err := t.kernels.ZeroF32(s, uint64(t.dimMetrics), len(cfg.MatryoshkaDims)*4); err != nil {
		return err
	}

	// Pooling forward: finalNormOut [2B, T, D] -> pooled [2B, D] (FP32)
	if err := t.embKernels.PoolFwd(s, uint64(t.finalNormOut), uint64(t.devMasks), uint64(t.pooled), numSeqs, seqLen, d, isCLS, bf16); err != nil {
		return err
	}

	invTemp := float32(1.0) / cfg.Temperature
	var marginPtr uint64
	if teacherStride > 0 && cfg.MarginMSEWeight > 0 {
		marginPtr = uint64(t.devTeacherMargins)
	}

	// Matryoshka loop over prefix dims.
	for k, dk := range cfg.MatryoshkaDims {
		w := cfg.MatryoshkaWeights[k]
		// Slice [0:dk] + L2 normalize -> normed [2B, dk]
		if err := t.embKernels.PrefixL2Fwd(s, uint64(t.pooled), uint64(t.normed), uint64(t.invNorms), numSeqs, d, dk); err != nil {
			return err
		}

		embPtr := t.normed
		if cfg.TurboQuantNoiseBits > 0 {
			// Rotate: rotScratch [2B, dk] = normed @ R_k^T
			if err := t.gemmF32(stream, t.normed, t.rotMats[k], t.rotScratch, numSeqs, dk, dk, false, true, 1.0, 0.0); err != nil {
				return err
			}
			// Uniform b-bit quantization with STE in rotated space.
			if err := t.embKernels.TurboQuantSTEQuant(s, uint64(t.rotScratch), numSeqs, dk, cfg.TurboQuantNoiseBits); err != nil {
				return err
			}
			// Inverse rotate: quantNormed [2B, dk] = rotScratch @ R_k
			if err := t.gemmF32(stream, t.rotScratch, t.rotMats[k], t.quantNormed, numSeqs, dk, dk, false, false, 1.0, 0.0); err != nil {
				return err
			}
			embPtr = t.quantNormed
		}

		qPtr := embPtr
		pPtr := embPtr + C.CUdeviceptr(batchSize*dk*4)

		// Similarity GEMM: sim [B, B] = Q[B, dk] @ P^T[dk, B]
		if err := t.gemmF32(stream, qPtr, pPtr, t.simMatrix, batchSize, batchSize, dk, false, true, 1.0, 0.0); err != nil {
			return err
		}

		// InfoNCE + MarginMSE loss & dSim [B, B]
		dimMetricPtr := uint64(t.dimMetrics) + uint64(k*4*4)
		if err := t.embKernels.InfoNCEMarginMSE(s, uint64(t.simMatrix), marginPtr, uint64(t.dSimMatrix), dimMetricPtr, batchSize, invTemp, w, cfg.MarginMSEWeight, teacherStride); err != nil {
			return err
		}

		// Backward Similarity GEMMs -> dNormed [2B, dk]
		dQPtr := t.dNormed
		dPPtr := t.dNormed + C.CUdeviceptr(batchSize*dk*4)
		if err := t.gemmF32(stream, t.dSimMatrix, pPtr, dQPtr, batchSize, dk, batchSize, false, false, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.gemmF32(stream, t.dSimMatrix, qPtr, dPPtr, batchSize, dk, batchSize, true, false, 1.0, 0.0); err != nil {
			return err
		}

		// STE passes gradient directly through TurboQuant rotation+quant to PrefixL2BwdAccum.
		if err := t.embKernels.PrefixL2BwdAccum(s, uint64(t.dNormed), uint64(t.normed), uint64(t.invNorms), uint64(t.dPooled), numSeqs, d, dk); err != nil {
			return err
		}
	}

	// Pooling backward: dPooled [2B, D] -> dFinalNormOut [2B, T, D]
	if err := t.embKernels.PoolBwd(s, uint64(t.dPooled), uint64(t.devMasks), uint64(t.dFinalNormOut), numSeqs, seqLen, d, isCLS, bf16); err != nil {
		return err
	}

	// Final Norm backward -> t.dH
	if err := t.backwardNorm(stream, t.dFinalNormOut, t.finalPreNorm, t.finalNormW, t.finalNormB, t.finalMean, t.finalInvRms, t.dH, n); err != nil {
		return err
	}

	// Layer backward loop
	for l := cfg.NumLayers - 1; l >= 0; l-- {
		var acts fastLayerActBufs
		if cfg.ActivationCheckpointing {
			acts = t.layerActs[0]
			hOut := t.finalPreNorm
			if l+1 < cfg.NumLayers {
				hOut = t.layerIn[l+1]
			}
			if err := t.forwardLayer(stream, l, numSeqs, seqLen, t.layerIn[l], acts, hOut); err != nil {
				return err
			}
		} else {
			acts = t.layerActs[l]
		}
		if err := t.backwardLayer(stream, l, numSeqs, seqLen, t.layerIn[l], acts); err != nil {
			return err
		}
	}

	// O(B*T*D) embedding scatter backward into gradSlab[tokEmbed].
	return t.kernels.EmbedScatterBwd(s, uint64(t.devTokens), uint64(t.dH), uint64(t.gradPtr(t.tokEmbed)), n, d, cfg.VocabSize, bf16)
}

func (t *FastEmbedderTrainer) runOptimizerStep(stream C.CUstream) error {
	cfg := t.cfg
	s := uintptr(unsafe.Pointer(stream))
	if err := t.kernels.IncAdamStep(s, uint64(t.devStep), uint64(t.devInvCorr), cfg.Beta1, cfg.Beta2); err != nil {
		return err
	}
	var normPtr uint64
	if cfg.GradClip > 0 {
		if err := t.kernels.GradNormSq(s, uint64(t.gradSlab), uint64(t.devNormSq), t.totalParams); err != nil {
			return err
		}
		normPtr = uint64(t.devNormSq)
	}
	return t.kernels.AdamWSlabStep(
		s,
		uint64(t.masterParams),
		uint64(t.mSlab),
		uint64(t.vSlab),
		uint64(t.gradSlab),
		uint64(t.bf16Params),
		t.totalParams,
		t.decayCutoff,
		cfg.LearningRate,
		cfg.Beta1,
		cfg.Beta2,
		cfg.Epsilon,
		cfg.WeightDecay,
		uint64(t.devInvCorr),
		1.0,
		1.0,
		1.0,
		normPtr,
		cfg.GradClip,
	)
}

func (t *FastEmbedderTrainer) stageContrastiveInputs(queryTokens, queryMasks, posTokens, posMasks []int32, batchSize, seqLen int, teacherMargins []float32) (int, error) {
	if batchSize <= 0 {
		return 0, fmt.Errorf("batchSize must be > 0, got %d", batchSize)
	}
	if seqLen <= 0 || seqLen > t.cfg.MaxSeqLen {
		return 0, fmt.Errorf("seqLen=%d out of range [1, %d]", seqLen, t.cfg.MaxSeqLen)
	}
	perSide := batchSize * seqLen
	if len(queryTokens) != perSide {
		return 0, fmt.Errorf("queryTokens len=%d want %d", len(queryTokens), perSide)
	}
	if len(posTokens) != perSide {
		return 0, fmt.Errorf("posTokens len=%d want %d", len(posTokens), perSide)
	}
	if queryMasks != nil && len(queryMasks) != perSide {
		return 0, fmt.Errorf("queryMasks len=%d want %d", len(queryMasks), perSide)
	}
	if posMasks != nil && len(posMasks) != perSide {
		return 0, fmt.Errorf("posMasks len=%d want %d", len(posMasks), perSide)
	}

	teacherStride := 0
	if len(teacherMargins) > 0 && t.cfg.MarginMSEWeight > 0 {
		switch len(teacherMargins) {
		case batchSize:
			teacherStride = 1
		case batchSize * batchSize:
			teacherStride = batchSize
		default:
			return 0, fmt.Errorf("teacherMargins len=%d want %d or %d", len(teacherMargins), batchSize, batchSize*batchSize)
		}
	}

	if err := t.ensureBatchCapacity(batchSize); err != nil {
		return 0, err
	}

	totalElems := 2 * perSide
	hostTok := unsafe.Slice((*int32)(t.pinnedTokens), totalElems)
	copy(hostTok[:perSide], queryTokens)
	copy(hostTok[perSide:], posTokens)

	hostMask := unsafe.Slice((*int32)(t.pinnedMasks), totalElems)
	if queryMasks != nil {
		copy(hostMask[:perSide], queryMasks)
	} else {
		for i := 0; i < perSide; i++ {
			hostMask[i] = 1
		}
	}
	if posMasks != nil {
		copy(hostMask[perSide:], posMasks)
	} else {
		for i := perSide; i < totalElems; i++ {
			hostMask[i] = 1
		}
	}

	var errStr *C.char
	if C.eosEmbMemcpyHtoDAsync(t.rt.ptr, t.devTokens, t.pinnedTokens, C.size_t(totalElems*4), t.computeStream, &errStr) != 0 {
		return 0, cStringError(errStr)
	}
	if C.eosEmbMemcpyHtoDAsync(t.rt.ptr, t.devMasks, t.pinnedMasks, C.size_t(totalElems*4), t.computeStream, &errStr) != 0 {
		return 0, cStringError(errStr)
	}
	if teacherStride > 0 {
		hostMargins := unsafe.Slice((*float32)(t.pinnedMargins), len(teacherMargins))
		copy(hostMargins, teacherMargins)
		if C.eosEmbMemcpyHtoDAsync(t.rt.ptr, t.devTeacherMargins, t.pinnedMargins, C.size_t(len(teacherMargins)*4), t.computeStream, &errStr) != 0 {
			return 0, cStringError(errStr)
		}
	}
	return teacherStride, nil
}

func (t *FastEmbedderTrainer) readStepMetrics(batchSize, seqLen, step int) (FastEmbedderStepMetrics, error) {
	numDims := len(t.cfg.MatryoshkaDims)
	var errStr *C.char
	if C.eosEmbMemcpyDtoHAsync(t.rt.ptr, t.pinnedMetrics, t.dimMetrics, C.size_t(numDims*4*4), t.computeStream, &errStr) != 0 {
		return FastEmbedderStepMetrics{}, cStringError(errStr)
	}
	if C.eosEmbStreamSynchronize(t.rt.ptr, t.computeStream, &errStr) != 0 {
		return FastEmbedderStepMetrics{}, cStringError(errStr)
	}

	raw := unsafe.Slice((*float32)(t.pinnedMetrics), numDims*4)
	m := FastEmbedderStepMetrics{
		DimLosses:       make([]float32, numDims),
		DimPosCosines:   make([]float32, numDims),
		DimNegCosines:   make([]float32, numDims),
		Step:            step,
		TokensProcessed: 2 * batchSize * seqLen,
		PairsProcessed:  batchSize,
	}
	var totalWeight float32
	for k := 0; k < numDims; k++ {
		w := t.cfg.MatryoshkaWeights[k]
		infoLoss := raw[k*4+0]
		marginLoss := raw[k*4+1]
		posSum := raw[k*4+2]
		negSum := raw[k*4+3]
		dimLoss := infoLoss + marginLoss
		m.DimLosses[k] = dimLoss
		m.ContrastiveLoss += w * infoLoss
		m.MarginMSELoss += w * marginLoss
		m.Loss += w * dimLoss
		posMean := posSum / float32(batchSize)
		var negMean float32
		if batchSize > 1 {
			negMean = negSum / float32(batchSize*(batchSize-1))
		}
		m.DimPosCosines[k] = posMean
		m.DimNegCosines[k] = negMean
		m.MeanPosCosine += w * posMean
		m.MeanNegCosine += w * negMean
		totalWeight += w
	}
	if totalWeight > 0 {
		m.MeanPosCosine /= totalWeight
		m.MeanNegCosine /= totalWeight
	}
	return m, nil
}

// StepContrastive runs one complete GPU-resident contrastive training step:
// encoder forward -> pooling -> Matryoshka prefix L2 norm -> optional TurboQuant STE ->
// InfoNCE + MarginMSE -> backward through backbone + embedding scatter -> fused AdamW slab step.
func (t *FastEmbedderTrainer) StepContrastive(queryTokens, queryMasks, posTokens, posMasks []int32, batchSize, seqLen int, teacherMargins []float32) (FastEmbedderStepMetrics, error) {
	if t == nil || t.rt == nil {
		return FastEmbedderStepMetrics{}, fmt.Errorf("FastEmbedderTrainer is closed")
	}
	teacherStride, err := t.stageContrastiveInputs(queryTokens, queryMasks, posTokens, posMasks, batchSize, seqLen, teacherMargins)
	if err != nil {
		return FastEmbedderStepMetrics{}, err
	}
	t.stepCount++
	if err := t.runForwardBackbone(t.computeStream, 2*batchSize, seqLen); err != nil {
		return FastEmbedderStepMetrics{}, err
	}
	if err := t.runContrastiveAndBackward(t.computeStream, batchSize, seqLen, teacherStride); err != nil {
		return FastEmbedderStepMetrics{}, err
	}
	if err := t.runOptimizerStep(t.computeStream); err != nil {
		return FastEmbedderStepMetrics{}, err
	}
	return t.readStepMetrics(batchSize, seqLen, t.stepCount)
}

// ComputeGradientsContrastive runs forward + Matryoshka contrastive/MarginMSE loss + backward
// without applying an optimizer step, leaving FP32 gradients in gradSlab.
func (t *FastEmbedderTrainer) ComputeGradientsContrastive(queryTokens, queryMasks, posTokens, posMasks []int32, batchSize, seqLen int, teacherMargins []float32) (FastEmbedderStepMetrics, error) {
	if t == nil || t.rt == nil {
		return FastEmbedderStepMetrics{}, fmt.Errorf("FastEmbedderTrainer is closed")
	}
	teacherStride, err := t.stageContrastiveInputs(queryTokens, queryMasks, posTokens, posMasks, batchSize, seqLen, teacherMargins)
	if err != nil {
		return FastEmbedderStepMetrics{}, err
	}
	if err := t.runForwardBackbone(t.computeStream, 2*batchSize, seqLen); err != nil {
		return FastEmbedderStepMetrics{}, err
	}
	if err := t.runContrastiveAndBackward(t.computeStream, batchSize, seqLen, teacherStride); err != nil {
		return FastEmbedderStepMetrics{}, err
	}
	return t.readStepMetrics(batchSize, seqLen, t.stepCount)
}

// EncodeBatch encodes a batch of token sequences directly on GPU into [batchSize * ModelDim] FP32 L2-normalized embeddings.
func (t *FastEmbedderTrainer) EncodeBatch(tokens, masks []int32, batchSize, seqLen int) ([]float32, error) {
	if t == nil || t.rt == nil {
		return nil, fmt.Errorf("FastEmbedderTrainer is closed")
	}
	if batchSize <= 0 {
		return nil, fmt.Errorf("batchSize must be > 0, got %d", batchSize)
	}
	if seqLen <= 0 || seqLen > t.cfg.MaxSeqLen {
		return nil, fmt.Errorf("seqLen=%d out of range [1, %d]", seqLen, t.cfg.MaxSeqLen)
	}
	n := batchSize * seqLen
	if len(tokens) != n {
		return nil, fmt.Errorf("tokens len=%d want %d", len(tokens), n)
	}
	if masks != nil && len(masks) != n {
		return nil, fmt.Errorf("masks len=%d want %d", len(masks), n)
	}
	// Ensure scratch capacity for batchSize (need at least (batchSize+1)/2 in pair capacity so 2*maxB >= batchSize).
	reqPairB := (batchSize + 1) / 2
	if err := t.ensureBatchCapacity(reqPairB); err != nil {
		return nil, err
	}

	hostTok := unsafe.Slice((*int32)(t.pinnedTokens), n)
	copy(hostTok, tokens)
	hostMask := unsafe.Slice((*int32)(t.pinnedMasks), n)
	if masks != nil {
		copy(hostMask, masks)
	} else {
		for i := 0; i < n; i++ {
			hostMask[i] = 1
		}
	}

	var errStr *C.char
	if C.eosEmbMemcpyHtoDAsync(t.rt.ptr, t.devTokens, t.pinnedTokens, C.size_t(n*4), t.computeStream, &errStr) != 0 {
		return nil, cStringError(errStr)
	}
	if C.eosEmbMemcpyHtoDAsync(t.rt.ptr, t.devMasks, t.pinnedMasks, C.size_t(n*4), t.computeStream, &errStr) != 0 {
		return nil, cStringError(errStr)
	}

	if err := t.runForwardBackbone(t.computeStream, batchSize, seqLen); err != nil {
		return nil, err
	}
	s := uintptr(unsafe.Pointer(t.computeStream))
	d := t.cfg.ModelDim
	if err := t.embKernels.PoolFwd(s, uint64(t.finalNormOut), uint64(t.devMasks), uint64(t.pooled), batchSize, seqLen, d, t.cfg.Pooling == "cls", t.cfg.UseBF16); err != nil {
		return nil, err
	}
	if err := t.embKernels.PrefixL2Fwd(s, uint64(t.pooled), uint64(t.normed), uint64(t.invNorms), batchSize, d, d); err != nil {
		return nil, err
	}
	if err := t.rt.synchronize(); err != nil {
		return nil, err
	}
	out := make([]float32, batchSize*d)
	if err := t.rt.downloadFloat32(out, t.normed); err != nil {
		return nil, err
	}
	return out, nil
}
