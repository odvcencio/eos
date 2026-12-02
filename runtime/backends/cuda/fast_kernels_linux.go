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

static char* eosFastKrnDupCuError(const char* prefix, CUresult res) {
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

static char* eosFastKrnDupNvrtcError(const char* prefix, nvrtcResult res) {
	const char* detail = nvrtcGetErrorString(res);
	if (detail == NULL) detail = "unknown";
	size_t n = strlen(prefix) + strlen(detail) + 3;
	char* out = (char*)malloc(n);
	if (out == NULL) return NULL;
	snprintf(out, n, "%s: %s", prefix, detail);
	return out;
}

static int eosFastCompileModule(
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
		*err = strdup("eosFastCompileModule: nil runtime");
		return 1;
	}
	nvrtcProgram program = NULL;
	nvrtcResult nvRes = nvrtcCreateProgram(&program, src, "eos_fast_kernels.cu", 0, NULL, NULL);
	if (nvRes != NVRTC_SUCCESS) {
		*err = eosFastKrnDupNvrtcError("nvrtcCreateProgram", nvRes);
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
		*err = eosFastKrnDupNvrtcError("nvrtcCompileProgram", nvRes);
		nvrtcDestroyProgram(&program);
		return 1;
	}
	size_t ptxSize = 0;
	nvRes = nvrtcGetPTXSize(program, &ptxSize);
	if (nvRes != NVRTC_SUCCESS) {
		*err = eosFastKrnDupNvrtcError("nvrtcGetPTXSize", nvRes);
		nvrtcDestroyProgram(&program);
		return 1;
	}
	char* ptx = (char*)malloc(ptxSize);
	if (ptx == NULL) {
		nvrtcDestroyProgram(&program);
		*err = strdup("eosFastCompileModule: malloc PTX failed");
		return 1;
	}
	nvRes = nvrtcGetPTX(program, ptx);
	nvrtcDestroyProgram(&program);
	if (nvRes != NVRTC_SUCCESS) {
		free(ptx);
		*err = eosFastKrnDupNvrtcError("nvrtcGetPTX", nvRes);
		return 1;
	}
	CUresult cuRes = cuCtxSetCurrent(rt->ctx);
	if (cuRes != CUDA_SUCCESS) {
		free(ptx);
		*err = eosFastKrnDupCuError("cuCtxSetCurrent", cuRes);
		return 1;
	}
	CUmodule mod = NULL;
	cuRes = cuModuleLoadDataEx(&mod, ptx, 0, NULL, NULL);
	free(ptx);
	if (cuRes != CUDA_SUCCESS) {
		*err = eosFastKrnDupCuError("cuModuleLoadDataEx", cuRes);
		return 1;
	}
	for (int i = 0; i < numEntries; ++i) {
		cuRes = cuModuleGetFunction(&outFuncs[i], mod, entries[i]);
		if (cuRes != CUDA_SUCCESS) {
			cuModuleUnload(mod);
			char buf[256];
			snprintf(buf, sizeof(buf), "cuModuleGetFunction(%s)", entries[i]);
			*err = eosFastKrnDupCuError(buf, cuRes);
			return 1;
		}
	}
	*outModule = mod;
	return 0;
}

static void eosFastUnloadModule(EosCudaRuntime* rt, CUmodule mod) {
	if (mod == NULL) {
		return;
	}
	if (rt != NULL && rt->ctx != NULL) {
		cuCtxSetCurrent(rt->ctx);
	}
	cuModuleUnload(mod);
}

static int eosFastSetMaxSharedMem(EosCudaRuntime* rt, CUfunction fn, int bytes, char** err) {
	CUresult cuRes = cuCtxSetCurrent(rt->ctx);
	if (cuRes != CUDA_SUCCESS) {
		*err = eosFastKrnDupCuError("cuCtxSetCurrent", cuRes);
		return 1;
	}
	cuRes = cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes);
	if (cuRes != CUDA_SUCCESS) {
		*err = eosFastKrnDupCuError("cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)", cuRes);
		return 1;
	}
	return 0;
}

static int eosFastLaunchKernel(
	EosCudaRuntime* rt,
	uint64_t streamAddr,
	CUfunction fn,
	unsigned int gx,
	unsigned int gy,
	unsigned int gz,
	unsigned int bx,
	unsigned int by,
	unsigned int bz,
	unsigned int sharedBytes,
	void** args,
	char** err
) {
	CUresult cuRes = cuCtxSetCurrent(rt->ctx);
	if (cuRes != CUDA_SUCCESS) {
		*err = eosFastKrnDupCuError("cuCtxSetCurrent", cuRes);
		return 1;
	}
	CUstream s = streamAddr != 0 ? (CUstream)(uintptr_t)streamAddr : rt->stream;
	cuRes = cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, sharedBytes, s, args, NULL);
	if (cuRes != CUDA_SUCCESS) {
		*err = eosFastKrnDupCuError("cuLaunchKernel", cuRes);
		return 1;
	}
	return 0;
}

typedef struct {
	int kind; // 0=uint64 ptr, 1=int, 2=float
	uint64_t ptr;
	int ival;
	float fval;
} EosFastTypedArg;

static int eosFastLaunchTyped1D(
	EosCudaRuntime* rt,
	uint64_t streamAddr,
	CUfunction fn,
	unsigned int gx,
	unsigned int bx,
	EosFastTypedArg* typedArgs,
	int numArgs,
	char** err
) {
	void* ptrs[32];
	if (numArgs < 0 || numArgs > 32) {
		*err = strdup("eosFastLaunchTyped1D: argument count exceeds 32");
		return 1;
	}
	for (int i = 0; i < numArgs; ++i) {
		if (typedArgs[i].kind == 0) {
			ptrs[i] = &typedArgs[i].ptr;
		} else if (typedArgs[i].kind == 1) {
			ptrs[i] = &typedArgs[i].ival;
		} else {
			ptrs[i] = &typedArgs[i].fval;
		}
	}
	return eosFastLaunchKernel(rt, streamAddr, fn, gx, 1, 1, bx, 1, 1, 0, ptrs, err);
}

static int eosFastLaunchF32ToBF16(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t src, uint64_t dst, int n, char** err) {
	unsigned int grid = (unsigned int)((n + 255) / 256);
	void* args[] = {&src, &dst, &n};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchBF16ToF32(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t src, uint64_t dst, int n, char** err) {
	unsigned int grid = (unsigned int)((n + 255) / 256);
	void* args[] = {&src, &dst, &n};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchZeroF32(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t dst, int n, char** err) {
	unsigned int grid = (unsigned int)((n + 255) / 256);
	void* args[] = {&dst, &n};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchAdd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t a, uint64_t b, uint64_t out, int n, char** err) {
	unsigned int grid = (unsigned int)((n + 255) / 256);
	void* args[] = {&a, &b, &out, &n};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchAddInplace(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t dst, uint64_t src, int n, char** err) {
	unsigned int grid = (unsigned int)((n + 255) / 256);
	void* args[] = {&dst, &src, &n};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchAddColSlice2D(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t dst2D, uint64_t src2D, int rows, int dstCols, int srcCols, int colOffset, char** err) {
	int total = rows * srcCols;
	unsigned int grid = (unsigned int)((total + 255) / 256);
	void* args[] = {&dst2D, &src2D, &rows, &dstCols, &srcCols, &colOffset};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchExtractColSlice2D(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t src2D, uint64_t dst2D, int rows, int srcCols, int dstCols, int colOffset, char** err) {
	int total = rows * dstCols;
	unsigned int grid = (unsigned int)((total + 255) / 256);
	void* args[] = {&src2D, &dst2D, &rows, &srcCols, &dstCols, &colOffset};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchIncAdamStep(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t stepPtr, uint64_t invCorrPtr, float beta1, float beta2, char** err) {
	void* args[] = {&stepPtr, &invCorrPtr, &beta1, &beta2};
	return eosFastLaunchKernel(rt, stream, fn, 1, 1, 1, 1, 1, 1, 0, args, err);
}

static int eosFastLaunchEmbedGatherFwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t tokens, uint64_t table, uint64_t out, int totalTokens, int d, int vocabSize, char** err) {
	unsigned int block = d <= 128 ? 128 : 256;
	void* args[] = {&tokens, &table, &out, &totalTokens, &d, &vocabSize};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)totalTokens, 1, 1, block, 1, 1, 0, args, err);
}

static int eosFastLaunchEmbedScatterBwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t tokens, uint64_t gradOut, uint64_t gradTable, int totalTokens, int d, int vocabSize, char** err) {
	unsigned int block = d <= 128 ? 128 : 256;
	void* args[] = {&tokens, &gradOut, &gradTable, &totalTokens, &d, &vocabSize};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)totalTokens, 1, 1, block, 1, 1, 0, args, err);
}

static int eosFastLaunchRMSNormFwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t x, uint64_t weight, uint64_t out, uint64_t invRmsOut, int rows, int d, float eps, char** err) {
	unsigned int block = d <= 128 ? 128 : 256;
	void* args[] = {&x, &weight, &out, &invRmsOut, &rows, &d, &eps};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)rows, 1, 1, block, 1, 1, 0, args, err);
}

static int eosFastLaunchRMSNormBwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t gradOut, uint64_t x, uint64_t weight, uint64_t invRms, uint64_t gradIn, uint64_t gradWeight, int rows, int d, char** err) {
	unsigned int block = d <= 128 ? 128 : 256;
	void* args[] = {&gradOut, &x, &weight, &invRms, &gradIn, &gradWeight, &rows, &d};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)rows, 1, 1, block, 1, 1, 0, args, err);
}

static int eosFastLaunchLayerNormFwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t x, uint64_t weight, uint64_t bias, uint64_t out, uint64_t meanOut, uint64_t invStdOut, int rows, int d, float eps, char** err) {
	unsigned int block = d <= 128 ? 128 : 256;
	void* args[] = {&x, &weight, &bias, &out, &meanOut, &invStdOut, &rows, &d, &eps};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)rows, 1, 1, block, 1, 1, 0, args, err);
}

static int eosFastLaunchLayerNormBwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t gradOut, uint64_t x, uint64_t weight, uint64_t mean, uint64_t invStd, uint64_t gradIn, uint64_t gradWeight, uint64_t gradBias, int rows, int d, char** err) {
	unsigned int block = d <= 128 ? 128 : 256;
	void* args[] = {&gradOut, &x, &weight, &mean, &invStd, &gradIn, &gradWeight, &gradBias, &rows, &d};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)rows, 1, 1, block, 1, 1, 0, args, err);
}

static int eosFastLaunchRoPE(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t in, uint64_t out, uint64_t cosTable, uint64_t sinTable, int batch, int seqLen, int numHeads, int headDim, int posOffset, char** err) {
	int halfDim = headDim / 2;
	int totalPairs = batch * seqLen * numHeads * halfDim;
	unsigned int grid = (unsigned int)((totalPairs + 255) / 256);
	void* args[] = {&in, &out, &cosTable, &sinTable, &batch, &seqLen, &numHeads, &headDim, &posOffset};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchSwiGLUFwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t gate, uint64_t up, uint64_t out, int rows, int ffnDim, int stride, char** err) {
	int total = rows * ffnDim;
	unsigned int grid = (unsigned int)((total + 255) / 256);
	void* args[] = {&gate, &up, &out, &rows, &ffnDim, &stride};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchSwiGLUBwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t gradOut, uint64_t gate, uint64_t up, uint64_t gradGate, uint64_t gradUp, int rows, int ffnDim, int stride, char** err) {
	int total = rows * ffnDim;
	unsigned int grid = (unsigned int)((total + 255) / 256);
	void* args[] = {&gradOut, &gate, &up, &gradGate, &gradUp, &rows, &ffnDim, &stride};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchGELUFwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t in, uint64_t out, int n, char** err) {
	unsigned int grid = (unsigned int)((n + 255) / 256);
	void* args[] = {&in, &out, &n};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchGELUBwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t gradOut, uint64_t preAct, uint64_t gradIn, int n, char** err) {
	unsigned int grid = (unsigned int)((n + 255) / 256);
	void* args[] = {&gradOut, &preAct, &gradIn, &n};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchFlashAttnFwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t q, uint64_t k, uint64_t v, uint64_t out, uint64_t lse, uint64_t seqLens, int b, int t, int numQHeads, int numKVHeads, int headDim, float scale, int causal, int windowSize, char** err) {
	unsigned int gx = (unsigned int)((t + 7) / 8);
	unsigned int gy = (unsigned int)numQHeads;
	unsigned int gz = (unsigned int)b;
	unsigned int sharedBytes = (unsigned int)(2 * 32 * (headDim + 1) * (int)sizeof(float));
	void* args[] = {&q, &k, &v, &out, &lse, &seqLens, &b, &t, &numQHeads, &numKVHeads, &headDim, &scale, &causal, &windowSize};
	return eosFastLaunchKernel(rt, stream, fn, gx, gy, gz, 256, 1, 1, sharedBytes, args, err);
}

static int eosFastLaunchFlashAttnBwdPrep(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t dOut, uint64_t out, uint64_t dRow, int b, int t, int numQHeads, int headDim, char** err) {
	unsigned int totalRows = (unsigned int)(b * t * numQHeads);
	void* args[] = {&dOut, &out, &dRow, &b, &t, &numQHeads, &headDim};
	return eosFastLaunchKernel(rt, stream, fn, totalRows, 1, 1, 32, 1, 1, 0, args, err);
}

static int eosFastLaunchFlashAttnBwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t q, uint64_t k, uint64_t v, uint64_t dOut, uint64_t lse, uint64_t dRow, uint64_t dQ, uint64_t dK, uint64_t dV, uint64_t seqLens, int b, int t, int numQHeads, int numKVHeads, int headDim, float scale, int causal, int windowSize, char** err) {
	unsigned int gx = (unsigned int)((t + 7) / 8);
	unsigned int gy = (unsigned int)numQHeads;
	unsigned int gz = (unsigned int)b;
	unsigned int sharedBytes = (unsigned int)((3 * 16 * (headDim + 1) + 32) * (int)sizeof(float));
	void* args[] = {&q, &k, &v, &dOut, &lse, &dRow, &dQ, &dK, &dV, &seqLens, &b, &t, &numQHeads, &numKVHeads, &headDim, &scale, &causal, &windowSize};
	return eosFastLaunchKernel(rt, stream, fn, gx, gy, gz, 256, 1, 1, sharedBytes, args, err);
}

static int eosFastLaunchCEChunkStats(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t chunkLogits, uint64_t targets, uint64_t rowMax, uint64_t rowSumExp, uint64_t targetLogit, uint64_t validCount, int n, int vStart, int vc, int vocabSize, int isFirstChunk, char** err) {
	void* args[] = {&chunkLogits, &targets, &rowMax, &rowSumExp, &targetLogit, &validCount, &n, &vStart, &vc, &vocabSize, &isFirstChunk};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)n, 1, 1, 128, 1, 1, 0, args, err);
}

static int eosFastLaunchCEChunkGrad(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t chunkLogits, uint64_t targets, uint64_t rowMax, uint64_t rowSumExp, uint64_t targetLogit, uint64_t validCount, uint64_t lossSum, int n, int vStart, int vc, int vocabSize, int isFirstChunk, char** err) {
	void* args[] = {&chunkLogits, &targets, &rowMax, &rowSumExp, &targetLogit, &validCount, &lossSum, &n, &vStart, &vc, &vocabSize, &isFirstChunk};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)n, 1, 1, 128, 1, 1, 0, args, err);
}

static int eosFastLaunchCEChunkDistillGrad(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t chunkLogits, uint64_t targets, uint64_t teacherIDs, uint64_t teacherProbs, uint64_t rowMax, uint64_t rowSumExp, uint64_t targetLogit, uint64_t validCount, uint64_t lossSum, int n, int vStart, int vc, int vocabSize, int topK, float distillAlpha, int isFirstChunk, char** err) {
	void* args[] = {&chunkLogits, &targets, &teacherIDs, &teacherProbs, &rowMax, &rowSumExp, &targetLogit, &validCount, &lossSum, &n, &vStart, &vc, &vocabSize, &topK, &distillAlpha, &isFirstChunk};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)n, 1, 1, 128, 1, 1, 0, args, err);
}

static int eosFastLaunchGradNormSq(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t gradSlab, uint64_t outNormSq, int n, char** err) {
	unsigned int grid = (unsigned int)((n + 255) / 256);
	if (grid > 1024) grid = 1024;
	void* args[] = {&gradSlab, &outNormSq, &n};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchAdamWSlabStep(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t masterParams, uint64_t mSlab, uint64_t vSlab, uint64_t gradSlab, uint64_t bf16Params, int totalParams, int decayCutoff, float lr, uint64_t devLRPtr, float beta1, float beta2, float eps, float weightDecay, uint64_t invCorrPtr, float invCorr1Fallback, float invCorr2Fallback, float gradScale, uint64_t devNormSq, float maxGradNorm, char** err) {
	unsigned int grid = (unsigned int)((totalParams + 255) / 256);
	void* args[] = {&masterParams, &mSlab, &vSlab, &gradSlab, &bf16Params, &totalParams, &decayCutoff, &lr, &devLRPtr, &beta1, &beta2, &eps, &weightDecay, &invCorrPtr, &invCorr1Fallback, &invCorr2Fallback, &gradScale, &devNormSq, &maxGradNorm};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}
*/
import "C"

import (
	"fmt"
	"unsafe"
)

const fastKernelsSource = `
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

// =========================================================================
// 1. Utility & Conversion Kernels
// =========================================================================

extern "C" __global__ void eos_fast_f32_to_bf16(const float* src, eos_bf16* dst, int n) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        dst[idx] = f32_to_bf16(src[idx]);
    }
}

extern "C" __global__ void eos_fast_bf16_to_f32(const eos_bf16* src, float* dst, int n) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        dst[idx] = bf16_to_f32(src[idx]);
    }
}

extern "C" __global__ void eos_fast_zero_f32(float* dst, int n) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        dst[idx] = 0.0f;
    }
}

template<typename T>
__device__ __forceinline__ void add_impl(const T* a, const T* b, T* out, int n) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        store_f32(out, idx, load_f32(a, idx) + load_f32(b, idx));
    }
}

extern "C" __global__ void eos_fast_add_f32(const float* a, const float* b, float* out, int n) { add_impl(a, b, out, n); }
extern "C" __global__ void eos_fast_add_bf16(const eos_bf16* a, const eos_bf16* b, eos_bf16* out, int n) { add_impl(a, b, out, n); }

template<typename T>
__device__ __forceinline__ void add_inplace_impl(T* dst, const T* src, int n) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        store_f32(dst, idx, load_f32(dst, idx) + load_f32(src, idx));
    }
}

extern "C" __global__ void eos_fast_add_inplace_f32(float* dst, const float* src, int n) { add_inplace_impl(dst, src, n); }
extern "C" __global__ void eos_fast_add_inplace_bf16(eos_bf16* dst, const eos_bf16* src, int n) { add_inplace_impl(dst, src, n); }

template<typename T>
__device__ __forceinline__ void add_col_slice_2d_impl(T* dst2D, const T* src2D, int rows, int dstCols, int srcCols, int colOffset) {
    int total = rows * srcCols;
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total) return;
    int r = idx / srcCols;
    int c = idx % srcCols;
    int dstIdx = r * dstCols + colOffset + c;
    store_f32(dst2D, dstIdx, load_f32(dst2D, dstIdx) + load_f32(src2D, idx));
}

extern "C" __global__ void eos_fast_add_col_slice_2d_f32(float* dst2D, const float* src2D, int rows, int dstCols, int srcCols, int colOffset) {
    add_col_slice_2d_impl(dst2D, src2D, rows, dstCols, srcCols, colOffset);
}
extern "C" __global__ void eos_fast_add_col_slice_2d_bf16(eos_bf16* dst2D, const eos_bf16* src2D, int rows, int dstCols, int srcCols, int colOffset) {
    add_col_slice_2d_impl(dst2D, src2D, rows, dstCols, srcCols, colOffset);
}

template<typename T>
__device__ __forceinline__ void extract_col_slice_2d_impl(const T* src2D, T* dst2D, int rows, int srcCols, int dstCols, int colOffset) {
    int total = rows * dstCols;
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total) return;
    int r = idx / dstCols;
    int c = idx % dstCols;
    int srcIdx = r * srcCols + colOffset + c;
    dst2D[idx] = src2D[srcIdx];
}

extern "C" __global__ void eos_fast_extract_col_slice_2d_f32(const float* src2D, float* dst2D, int rows, int srcCols, int dstCols, int colOffset) {
    extract_col_slice_2d_impl(src2D, dst2D, rows, srcCols, dstCols, colOffset);
}
extern "C" __global__ void eos_fast_extract_col_slice_2d_bf16(const eos_bf16* src2D, eos_bf16* dst2D, int rows, int srcCols, int dstCols, int colOffset) {
    extract_col_slice_2d_impl(src2D, dst2D, rows, srcCols, dstCols, colOffset);
}

extern "C" __global__ void eos_fast_inc_adam_step(int* stepPtr, float* invCorrPtr, float beta1, float beta2) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int s = *stepPtr + 1;
        *stepPtr = s;
        float c1 = 1.0f - powf(beta1, (float)s);
        float c2 = 1.0f - powf(beta2, (float)s);
        invCorrPtr[0] = (c1 > 1e-12f) ? (1.0f / c1) : 1.0f;
        invCorrPtr[1] = (c2 > 1e-12f) ? (1.0f / c2) : 1.0f;
    }
}

// =========================================================================
// 2. Embedding Gather & O(B*T*D) Scatter Backward
// =========================================================================

template<typename T>
__device__ __forceinline__ void embed_gather_fwd_impl(const int* tokens, const T* table, T* out, int totalTokens, int D, int vocabSize) {
    int row = (int)blockIdx.x;
    if (row >= totalTokens) return;
    int tok = tokens[row];
    int outBase = row * D;
    if (tok >= 0 && tok < vocabSize) {
        int tblBase = tok * D;
        for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
            out[outBase + d] = table[tblBase + d];
        }
    } else {
        for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
            store_f32(out, outBase + d, 0.0f);
        }
    }
}

extern "C" __global__ void eos_fast_embed_gather_fwd_f32(const int* tokens, const float* table, float* out, int totalTokens, int D, int vocabSize) {
    embed_gather_fwd_impl(tokens, table, out, totalTokens, D, vocabSize);
}
extern "C" __global__ void eos_fast_embed_gather_fwd_bf16(const int* tokens, const eos_bf16* table, eos_bf16* out, int totalTokens, int D, int vocabSize) {
    embed_gather_fwd_impl(tokens, table, out, totalTokens, D, vocabSize);
}

template<typename T>
__device__ __forceinline__ void embed_scatter_bwd_impl(const int* tokens, const T* gradOut, float* gradTable, int totalTokens, int D, int vocabSize) {
    int row = (int)blockIdx.x;
    if (row >= totalTokens) return;
    int tok = tokens[row];
    if (tok < 0 || tok >= vocabSize) return;
    int gBase = row * D;
    int tBase = tok * D;
    for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
        atomicAdd(&gradTable[tBase + d], load_f32(gradOut, gBase + d));
    }
}

extern "C" __global__ void eos_fast_embed_scatter_bwd_f32(const int* tokens, const float* gradOut, float* gradTable, int totalTokens, int D, int vocabSize) {
    embed_scatter_bwd_impl(tokens, gradOut, gradTable, totalTokens, D, vocabSize);
}
extern "C" __global__ void eos_fast_embed_scatter_bwd_bf16(const int* tokens, const eos_bf16* gradOut, float* gradTable, int totalTokens, int D, int vocabSize) {
    embed_scatter_bwd_impl(tokens, gradOut, gradTable, totalTokens, D, vocabSize);
}

// =========================================================================
// 3. RMSNorm & LayerNorm Forward / Backward (1 Block per Row, Warp Shuffles)
// =========================================================================

template<typename T>
__device__ __forceinline__ void rmsnorm_fwd_impl(const T* x, const T* weight, T* out, float* invRmsOut, int rows, int D, float eps) {
    int row = (int)blockIdx.x;
    if (row >= rows) return;
    int base = row * D;
    float sumSq = 0.0f;
    for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
        float v = load_f32(x, base + d);
        sumSq += v * v;
    }
    float totalSq = block_reduce_sum(sumSq);
    float invRms = rsqrtf(totalSq / (float)D + eps);
    if (threadIdx.x == 0 && invRmsOut != NULL) {
        invRmsOut[row] = invRms;
    }
    for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
        float w = (weight != NULL) ? load_f32(weight, d) : 1.0f;
        float v = load_f32(x, base + d);
        store_f32(out, base + d, (v * invRms) * w);
    }
}

extern "C" __global__ void eos_fast_rmsnorm_fwd_f32(const float* x, const float* weight, float* out, float* invRmsOut, int rows, int D, float eps) {
    rmsnorm_fwd_impl(x, weight, out, invRmsOut, rows, D, eps);
}
extern "C" __global__ void eos_fast_rmsnorm_fwd_bf16(const eos_bf16* x, const eos_bf16* weight, eos_bf16* out, float* invRmsOut, int rows, int D, float eps) {
    rmsnorm_fwd_impl(x, weight, out, invRmsOut, rows, D, eps);
}

template<typename T>
__device__ __forceinline__ void rmsnorm_bwd_impl(const T* gradOut, const T* x, const T* weight, const float* invRmsArr, T* gradIn, float* gradWeight, int rows, int D) {
    int row = (int)blockIdx.x;
    if (row >= rows) return;
    int base = row * D;
    float invRms = invRmsArr[row];
    float dot = 0.0f;
    for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
        float g = load_f32(gradOut, base + d);
        float w = (weight != NULL) ? load_f32(weight, d) : 1.0f;
        float xhat = load_f32(x, base + d) * invRms;
        dot += (g * w) * xhat;
    }
    float meanDot = block_reduce_sum(dot) / (float)D;
    for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
        float g = load_f32(gradOut, base + d);
        float w = (weight != NULL) ? load_f32(weight, d) : 1.0f;
        float xhat = load_f32(x, base + d) * invRms;
        float dx = invRms * (g * w - xhat * meanDot);
        store_f32(gradIn, base + d, dx);
        if (gradWeight != NULL) {
            atomicAdd(&gradWeight[d], g * xhat);
        }
    }
}

extern "C" __global__ void eos_fast_rmsnorm_bwd_f32(const float* gradOut, const float* x, const float* weight, const float* invRms, float* gradIn, float* gradWeight, int rows, int D) {
    rmsnorm_bwd_impl(gradOut, x, weight, invRms, gradIn, gradWeight, rows, D);
}
extern "C" __global__ void eos_fast_rmsnorm_bwd_bf16(const eos_bf16* gradOut, const eos_bf16* x, const eos_bf16* weight, const float* invRms, eos_bf16* gradIn, float* gradWeight, int rows, int D) {
    rmsnorm_bwd_impl(gradOut, x, weight, invRms, gradIn, gradWeight, rows, D);
}

template<typename T>
__device__ __forceinline__ void layernorm_fwd_impl(const T* x, const T* weight, const T* bias, T* out, float* meanOut, float* invStdOut, int rows, int D, float eps) {
    int row = (int)blockIdx.x;
    if (row >= rows) return;
    int base = row * D;
    float sum = 0.0f;
    for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
        sum += load_f32(x, base + d);
    }
    float mean = block_reduce_sum(sum) / (float)D;
    float varSum = 0.0f;
    for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
        float diff = load_f32(x, base + d) - mean;
        varSum += diff * diff;
    }
    float invStd = rsqrtf(block_reduce_sum(varSum) / (float)D + eps);
    if (threadIdx.x == 0) {
        if (meanOut != NULL) meanOut[row] = mean;
        if (invStdOut != NULL) invStdOut[row] = invStd;
    }
    for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
        float w = (weight != NULL) ? load_f32(weight, d) : 1.0f;
        float b = (bias != NULL) ? load_f32(bias, d) : 0.0f;
        float xhat = (load_f32(x, base + d) - mean) * invStd;
        store_f32(out, base + d, xhat * w + b);
    }
}

extern "C" __global__ void eos_fast_layernorm_fwd_f32(const float* x, const float* weight, const float* bias, float* out, float* meanOut, float* invStdOut, int rows, int D, float eps) {
    layernorm_fwd_impl(x, weight, bias, out, meanOut, invStdOut, rows, D, eps);
}
extern "C" __global__ void eos_fast_layernorm_fwd_bf16(const eos_bf16* x, const eos_bf16* weight, const eos_bf16* bias, eos_bf16* out, float* meanOut, float* invStdOut, int rows, int D, float eps) {
    layernorm_fwd_impl(x, weight, bias, out, meanOut, invStdOut, rows, D, eps);
}

template<typename T>
__device__ __forceinline__ void layernorm_bwd_impl(const T* gradOut, const T* x, const T* weight, const float* meanArr, const float* invStdArr, T* gradIn, float* gradWeight, float* gradBias, int rows, int D) {
    int row = (int)blockIdx.x;
    if (row >= rows) return;
    int base = row * D;
    float mean = meanArr[row];
    float invStd = invStdArr[row];
    float sumDxhat = 0.0f;
    float sumDxhatXhat = 0.0f;
    for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
        float g = load_f32(gradOut, base + d);
        float w = (weight != NULL) ? load_f32(weight, d) : 1.0f;
        float xhat = (load_f32(x, base + d) - mean) * invStd;
        float dxhat = g * w;
        sumDxhat += dxhat;
        sumDxhatXhat += dxhat * xhat;
    }
    float meanDxhat = block_reduce_sum(sumDxhat) / (float)D;
    float meanDxhatXhat = block_reduce_sum(sumDxhatXhat) / (float)D;
    for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
        float g = load_f32(gradOut, base + d);
        float w = (weight != NULL) ? load_f32(weight, d) : 1.0f;
        float xhat = (load_f32(x, base + d) - mean) * invStd;
        float dxhat = g * w;
        float dx = invStd * (dxhat - meanDxhat - xhat * meanDxhatXhat);
        store_f32(gradIn, base + d, dx);
        if (gradWeight != NULL) {
            atomicAdd(&gradWeight[d], g * xhat);
        }
        if (gradBias != NULL) {
            atomicAdd(&gradBias[d], g);
        }
    }
}

extern "C" __global__ void eos_fast_layernorm_bwd_f32(const float* gradOut, const float* x, const float* weight, const float* mean, const float* invStd, float* gradIn, float* gradWeight, float* gradBias, int rows, int D) {
    layernorm_bwd_impl(gradOut, x, weight, mean, invStd, gradIn, gradWeight, gradBias, rows, D);
}
extern "C" __global__ void eos_fast_layernorm_bwd_bf16(const eos_bf16* gradOut, const eos_bf16* x, const eos_bf16* weight, const float* mean, const float* invStd, eos_bf16* gradIn, float* gradWeight, float* gradBias, int rows, int D) {
    layernorm_bwd_impl(gradOut, x, weight, mean, invStd, gradIn, gradWeight, gradBias, rows, D);
}

// =========================================================================
// 4. RoPE Forward / Backward (Half-Split (x[i], x[i + headDim/2]), Precomputed Tables)
// =========================================================================

template<typename T, bool BWD>
__device__ __forceinline__ void rope_impl(const T* in, T* out, const float* cosTable, const float* sinTable, int batch, int seqLen, int numHeads, int headDim, int posOffset) {
    int halfDim = headDim >> 1;
    int totalPairs = batch * seqLen * numHeads * halfDim;
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= totalPairs) return;
    int i = idx % halfDim;
    int headRow = idx / halfDim;
    int bt = headRow / numHeads;
    int pos = (bt % seqLen) + posOffset;
    int base = headRow * headDim;
    int tblIdx = pos * halfDim + i;
    float c = cosTable[tblIdx];
    float s = sinTable[tblIdx];
    float x0 = load_f32(in, base + i);
    float x1 = load_f32(in, base + i + halfDim);
    if (!BWD) {
        store_f32(out, base + i, x0 * c - x1 * s);
        store_f32(out, base + i + halfDim, x0 * s + x1 * c);
    } else {
        store_f32(out, base + i, x0 * c + x1 * s);
        store_f32(out, base + i + halfDim, -x0 * s + x1 * c);
    }
}

extern "C" __global__ void eos_fast_rope_fwd_f32(const float* in, float* out, const float* cosTable, const float* sinTable, int batch, int seqLen, int numHeads, int headDim, int posOffset) {
    rope_impl<float, false>(in, out, cosTable, sinTable, batch, seqLen, numHeads, headDim, posOffset);
}
extern "C" __global__ void eos_fast_rope_fwd_bf16(const eos_bf16* in, eos_bf16* out, const float* cosTable, const float* sinTable, int batch, int seqLen, int numHeads, int headDim, int posOffset) {
    rope_impl<eos_bf16, false>(in, out, cosTable, sinTable, batch, seqLen, numHeads, headDim, posOffset);
}
extern "C" __global__ void eos_fast_rope_bwd_f32(const float* in, float* out, const float* cosTable, const float* sinTable, int batch, int seqLen, int numHeads, int headDim, int posOffset) {
    rope_impl<float, true>(in, out, cosTable, sinTable, batch, seqLen, numHeads, headDim, posOffset);
}
extern "C" __global__ void eos_fast_rope_bwd_bf16(const eos_bf16* in, eos_bf16* out, const float* cosTable, const float* sinTable, int batch, int seqLen, int numHeads, int headDim, int posOffset) {
    rope_impl<eos_bf16, true>(in, out, cosTable, sinTable, batch, seqLen, numHeads, headDim, posOffset);
}

// =========================================================================
// 5. SwiGLU & GELU Forward / Backward
// =========================================================================

template<typename T>
__device__ __forceinline__ void swiglu_fwd_impl(const T* gate, const T* up, T* out, int rows, int ffnDim, int stride) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = rows * ffnDim;
    if (idx >= total) return;
    int r = idx / ffnDim;
    int c = idx % ffnDim;
    int srcIdx = r * stride + c;
    float g = load_f32(gate, srcIdx);
    float u = load_f32(up, srcIdx);
    float sig = 1.0f / (1.0f + expf(-g));
    store_f32(out, idx, (g * sig) * u);
}

extern "C" __global__ void eos_fast_swiglu_fwd_f32(const float* gate, const float* up, float* out, int rows, int ffnDim, int stride) {
    swiglu_fwd_impl(gate, up, out, rows, ffnDim, stride);
}
extern "C" __global__ void eos_fast_swiglu_fwd_bf16(const eos_bf16* gate, const eos_bf16* up, eos_bf16* out, int rows, int ffnDim, int stride) {
    swiglu_fwd_impl(gate, up, out, rows, ffnDim, stride);
}

template<typename T>
__device__ __forceinline__ void swiglu_bwd_impl(const T* gradOut, const T* gate, const T* up, T* gradGate, T* gradUp, int rows, int ffnDim, int stride) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = rows * ffnDim;
    if (idx >= total) return;
    int r = idx / ffnDim;
    int c = idx % ffnDim;
    int srcIdx = r * stride + c;
    float go = load_f32(gradOut, idx);
    float g = load_f32(gate, srcIdx);
    float u = load_f32(up, srcIdx);
    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    float dSilu = sig * (1.0f + g * (1.0f - sig));
    store_f32(gradUp, srcIdx, go * silu);
    store_f32(gradGate, srcIdx, go * u * dSilu);
}

extern "C" __global__ void eos_fast_swiglu_bwd_f32(const float* gradOut, const float* gate, const float* up, float* gradGate, float* gradUp, int rows, int ffnDim, int stride) {
    swiglu_bwd_impl(gradOut, gate, up, gradGate, gradUp, rows, ffnDim, stride);
}
extern "C" __global__ void eos_fast_swiglu_bwd_bf16(const eos_bf16* gradOut, const eos_bf16* gate, const eos_bf16* up, eos_bf16* gradGate, eos_bf16* gradUp, int rows, int ffnDim, int stride) {
    swiglu_bwd_impl(gradOut, gate, up, gradGate, gradUp, rows, ffnDim, stride);
}

template<typename T>
__device__ __forceinline__ void gelu_fwd_impl(const T* in, T* out, int n) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) return;
    float x = load_f32(in, idx);
    float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
    store_f32(out, idx, 0.5f * x * (1.0f + tanhf(inner)));
}

extern "C" __global__ void eos_fast_gelu_fwd_f32(const float* in, float* out, int n) { gelu_fwd_impl(in, out, n); }
extern "C" __global__ void eos_fast_gelu_fwd_bf16(const eos_bf16* in, eos_bf16* out, int n) { gelu_fwd_impl(in, out, n); }

template<typename T>
__device__ __forceinline__ void gelu_bwd_impl(const T* gradOut, const T* preAct, T* gradIn, int n) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) return;
    float go = load_f32(gradOut, idx);
    float x = load_f32(preAct, idx);
    float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
    float t = tanhf(inner);
    float sech2 = 1.0f - t * t;
    float dInner = 0.7978845608f * (1.0f + (3.0f * 0.044715f) * x * x);
    float grad = 0.5f * (1.0f + t) + 0.5f * x * sech2 * dInner;
    store_f32(gradIn, idx, go * grad);
}

extern "C" __global__ void eos_fast_gelu_bwd_f32(const float* gradOut, const float* preAct, float* gradIn, int n) { gelu_bwd_impl(gradOut, preAct, gradIn, n); }
extern "C" __global__ void eos_fast_gelu_bwd_bf16(const eos_bf16* gradOut, const eos_bf16* preAct, eos_bf16* gradIn, int n) { gelu_bwd_impl(gradOut, preAct, gradIn, n); }

// =========================================================================
// 6. FlashAttention-2 Forward & Backward (Tiled Shared Memory, Online Softmax, GQA + Causal)
//    Layout: Q[B, T, numQHeads, headDim], K/V[B, T, numKVHeads, headDim], Out[B, T, numQHeads, headDim]
//    LSE[B, numQHeads, T]
// =========================================================================

template<typename ScalarT>
__device__ __forceinline__ void flash_attn_fwd_impl(
    const ScalarT* Q,
    const ScalarT* K,
    const ScalarT* V,
    ScalarT* Out,
    float* LSE,
    const int* seqLens,
    int B,
    int T,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float scale,
    int causal,
    int windowSize
) {
    // 8 warps = 256 threads per block. Br = 8, Bc = 32.
    extern __shared__ float smem[];
    int stride = headDim + 1;
    float* K_tile = smem;
    float* V_tile = K_tile + 32 * stride;

    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    int qBlockStart = (int)blockIdx.x * 8;
    int h = (int)blockIdx.y;
    int b = (int)blockIdx.z;

    int groupSize = numQHeads / numKVHeads;
    int kvHead = h / groupSize;
    int validLen = (seqLens != NULL) ? seqLens[b] : T;
    if (validLen > T) validLen = T;
    if (validLen < 0) validLen = 0;

    int qPos = qBlockStart + warpId;
    int dIters = (headDim + 31) >> 5;
    if (dIters > 8) dIters = 8;

    float qReg[8];
    float oReg[8];
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        qReg[it] = 0.0f;
        oReg[it] = 0.0f;
    }

    if (qPos < validLen) {
        int qBase = ((b * T + qPos) * numQHeads + h) * headDim;
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            if (d < headDim) {
                qReg[it] = load_f32(Q, qBase + d);
            }
        }
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    int minK = 0;
    int maxK = 0;
    if (qBlockStart < validLen) {
        int blockEndQ = qBlockStart + 7;
        if (blockEndQ >= validLen) blockEndQ = validLen - 1;
        maxK = validLen;
        if (causal) {
            if (windowSize > 0) {
                minK = qBlockStart - windowSize + 1;
                if (minK < 0) minK = 0;
            }
            maxK = blockEndQ + 1;
            if (maxK > validLen) maxK = validLen;
        } else if (windowSize > 0) {
            int halfW = windowSize >> 1;
            minK = qBlockStart - halfW;
            if (minK < 0) minK = 0;
            maxK = blockEndQ + halfW + 1;
            if (maxK > validLen) maxK = validLen;
        }
    }

    for (int kStart = minK; kStart < maxK; kStart += 32) {
        int tileK = maxK - kStart;
        if (tileK > 32) tileK = 32;

        // Cooperative load of K_tile[tileK, headDim] and V_tile[tileK, headDim].
        int totalElems = tileK * headDim;
        for (int idx = tid; idx < totalElems; idx += 256) {
            int kr = idx / headDim;
            int kd = idx % headDim;
            int kPos = kStart + kr;
            int kvBase = ((b * T + kPos) * numKVHeads + kvHead) * headDim;
            K_tile[kr * stride + kd] = load_f32(K, kvBase + kd);
            V_tile[kr * stride + kd] = load_f32(V, kvBase + kd);
        }
        __syncthreads();

        if (qPos < validLen) {
            float s_lane = -1e30f;
            for (int j = 0; j < tileK; ++j) {
                float part = 0.0f;
                for (int it = 0; it < dIters; ++it) {
                    int d = lane + (it << 5);
                    if (d < headDim) {
                        part += qReg[it] * K_tile[j * stride + d];
                    }
                }
                float dot = warp_reduce_sum(part);
                if (lane == j) {
                    int kPos = kStart + j;
                    bool inWin = true;
                    if (causal) {
                        inWin = (kPos <= qPos) && (windowSize <= 0 || kPos >= qPos - windowSize + 1);
                    } else if (windowSize > 0) {
                        int halfW = windowSize >> 1;
                        inWin = (kPos >= qPos - halfW) && (kPos <= qPos + halfW);
                    }
                    if (inWin) {
                        s_lane = dot * scale;
                    }
                }
            }
            float m_ij = warp_reduce_max(s_lane);
            if (m_ij > -1e29f) {
                float m_new = fmaxf(m_i, m_ij);
                float p_lane = (lane < tileK && s_lane > -1e29f) ? expf(s_lane - m_new) : 0.0f;
                float l_ij = warp_reduce_sum(p_lane);
                float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                for (int it = 0; it < dIters; ++it) {
                    oReg[it] *= alpha;
                }
                for (int j = 0; j < tileK; ++j) {
                    float pj = __shfl_sync(0xFFFFFFFFu, p_lane, j);
                    if (pj != 0.0f) {
                        for (int it = 0; it < dIters; ++it) {
                            int d = lane + (it << 5);
                            if (d < headDim) {
                                oReg[it] += pj * V_tile[j * stride + d];
                            }
                        }
                    }
                }
                m_i = m_new;
                l_i = l_i * alpha + l_ij;
            }
        }
        __syncthreads();
    }

    if (qPos < T) {
        int outBase = ((b * T + qPos) * numQHeads + h) * headDim;
        float invL = (l_i > 0.0f && qPos < validLen) ? (1.0f / l_i) : 0.0f;
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            if (d < headDim) {
                store_f32(Out, outBase + d, oReg[it] * invL);
            }
        }
        if (lane == 0 && LSE != NULL) {
            LSE[(b * numQHeads + h) * T + qPos] = (l_i > 0.0f && qPos < validLen) ? (m_i + logf(l_i)) : -1e30f;
        }
    }
}

extern "C" __global__ void eos_fast_flash_attn_fwd_f32(const float* Q, const float* K, const float* V, float* Out, float* LSE, const int* seqLens, int B, int T, int numQHeads, int numKVHeads, int headDim, float scale, int causal, int windowSize) {
    flash_attn_fwd_impl(Q, K, V, Out, LSE, seqLens, B, T, numQHeads, numKVHeads, headDim, scale, causal, windowSize);
}
extern "C" __global__ void eos_fast_flash_attn_fwd_bf16(const eos_bf16* Q, const eos_bf16* K, const eos_bf16* V, eos_bf16* Out, float* LSE, const int* seqLens, int B, int T, int numQHeads, int numKVHeads, int headDim, float scale, int causal, int windowSize) {
    flash_attn_fwd_impl(Q, K, V, Out, LSE, seqLens, B, T, numQHeads, numKVHeads, headDim, scale, causal, windowSize);
}

template<typename ScalarT>
__device__ __forceinline__ void flash_attn_bwd_prep_impl(const ScalarT* dOut, const ScalarT* Out, float* D_row, int B, int T, int numQHeads, int headDim) {
    int row = (int)blockIdx.x;
    int total = B * T * numQHeads;
    if (row >= total) return;
    int h = row % numQHeads;
    int bt = row / numQHeads;
    int t = bt % T;
    int b = bt / T;
    int base = row * headDim;
    float sum = 0.0f;
    for (int d = (int)threadIdx.x; d < headDim; d += 32) {
        sum += load_f32(dOut, base + d) * load_f32(Out, base + d);
    }
    sum = warp_reduce_sum(sum);
    if (threadIdx.x == 0) {
        D_row[(b * numQHeads + h) * T + t] = sum;
    }
}

extern "C" __global__ void eos_fast_flash_attn_bwd_prep_f32(const float* dOut, const float* Out, float* D_row, int B, int T, int numQHeads, int headDim) {
    flash_attn_bwd_prep_impl(dOut, Out, D_row, B, T, numQHeads, headDim);
}
extern "C" __global__ void eos_fast_flash_attn_bwd_prep_bf16(const eos_bf16* dOut, const eos_bf16* Out, float* D_row, int B, int T, int numQHeads, int headDim) {
    flash_attn_bwd_prep_impl(dOut, Out, D_row, B, T, numQHeads, headDim);
}

template<typename ScalarT>
__device__ __forceinline__ void flash_attn_bwd_impl(
    const ScalarT* Q,
    const ScalarT* K,
    const ScalarT* V,
    const ScalarT* dOut,
    const float* LSE,
    const float* D_row,
    float* dQ,
    float* dK,
    float* dV,
    const int* seqLens,
    int B,
    int T,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float scale,
    int causal,
    int windowSize
) {
    // 8 warps = 256 threads. Bc = 8 (1 warp per K/V row), Br = 16.
    extern __shared__ float smem[];
    int stride = headDim + 1;
    float* Q_tile = smem;
    float* dO_tile = Q_tile + 16 * stride;
    float* dQ_tile = dO_tile + 16 * stride;
    float* LSE_tile = dQ_tile + 16 * stride;
    float* D_tile = LSE_tile + 16;

    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    int kBlockStart = (int)blockIdx.x * 8;
    int h = (int)blockIdx.y;
    int b = (int)blockIdx.z;

    int groupSize = numQHeads / numKVHeads;
    int kvHead = h / groupSize;
    int validLen = (seqLens != NULL) ? seqLens[b] : T;
    if (validLen > T) validLen = T;
    if (validLen < 0) validLen = 0;

    int kPos = kBlockStart + warpId;
    int dIters = (headDim + 31) >> 5;
    if (dIters > 8) dIters = 8;

    float kReg[8];
    float vReg[8];
    float dkReg[8];
    float dvReg[8];
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        kReg[it] = 0.0f;
        vReg[it] = 0.0f;
        dkReg[it] = 0.0f;
        dvReg[it] = 0.0f;
    }

    if (kPos < validLen) {
        int kvBase = ((b * T + kPos) * numKVHeads + kvHead) * headDim;
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            if (d < headDim) {
                kReg[it] = load_f32(K, kvBase + d);
                vReg[it] = load_f32(V, kvBase + d);
            }
        }
    }

    int qStart0 = 0;
    int qEnd = 0;
    if (kBlockStart < validLen) {
        int kBlockEnd = kBlockStart + 7;
        if (kBlockEnd >= validLen) kBlockEnd = validLen - 1;
        qEnd = validLen;
        if (causal) {
            qStart0 = (kBlockStart / 16) * 16;
            if (windowSize > 0) {
                qEnd = kBlockEnd + windowSize;
                if (qEnd > validLen) qEnd = validLen;
            }
        } else if (windowSize > 0) {
            int halfW = windowSize >> 1;
            int qMin = kBlockStart - halfW;
            if (qMin < 0) qMin = 0;
            qStart0 = (qMin / 16) * 16;
            qEnd = kBlockEnd + halfW + 1;
            if (qEnd > validLen) qEnd = validLen;
        }
    }

    for (int qStart = qStart0; qStart < qEnd; qStart += 16) {
        int tileQ = qEnd - qStart;
        if (tileQ > 16) tileQ = 16;

        int totalElems = tileQ * headDim;
        for (int idx = tid; idx < totalElems; idx += 256) {
            int qr = idx / headDim;
            int qd = idx % headDim;
            int qPos = qStart + qr;
            int qBase = ((b * T + qPos) * numQHeads + h) * headDim;
            Q_tile[qr * stride + qd] = load_f32(Q, qBase + qd);
            dO_tile[qr * stride + qd] = load_f32(dOut, qBase + qd);
            dQ_tile[qr * stride + qd] = 0.0f;
        }
        if (tid < tileQ) {
            int qPos = qStart + tid;
            int statIdx = (b * numQHeads + h) * T + qPos;
            LSE_tile[tid] = LSE[statIdx];
            D_tile[tid] = D_row[statIdx];
        }
        __syncthreads();

        for (int qi = 0; qi < tileQ; ++qi) {
            int qPos = qStart + qi;
            float partS = 0.0f;
            float partDP = 0.0f;
            for (int it = 0; it < dIters; ++it) {
                int d = lane + (it << 5);
                if (d < headDim) {
                    partS += Q_tile[qi * stride + d] * kReg[it];
                    partDP += dO_tile[qi * stride + d] * vReg[it];
                }
            }
            float s = warp_reduce_sum(partS) * scale;
            float dp = warp_reduce_sum(partDP);
            float lseVal = LSE_tile[qi];
            bool inWin = true;
            if (causal) {
                inWin = (kPos <= qPos) && (windowSize <= 0 || kPos >= qPos - windowSize + 1);
            } else if (windowSize > 0) {
                int halfW = windowSize >> 1;
                inWin = (kPos >= qPos - halfW) && (kPos <= qPos + halfW);
            }
            bool valid = (kPos < validLen) && inWin && (lseVal > -1e29f);
            float p = valid ? expf(s - lseVal) : 0.0f;
            float ds = valid ? (p * (dp - D_tile[qi]) * scale) : 0.0f;

            if (valid) {
                for (int it = 0; it < dIters; ++it) {
                    int d = lane + (it << 5);
                    if (d < headDim) {
                        dvReg[it] += p * dO_tile[qi * stride + d];
                        dkReg[it] += ds * Q_tile[qi * stride + d];
                        atomicAdd(&dQ_tile[qi * stride + d], ds * kReg[it]);
                    }
                }
            }
        }
        __syncthreads();

        for (int idx = tid; idx < totalElems; idx += 256) {
            int qr = idx / headDim;
            int qd = idx % headDim;
            int qPos = qStart + qr;
            int qBase = ((b * T + qPos) * numQHeads + h) * headDim;
            atomicAdd(&dQ[qBase + qd], dQ_tile[qr * stride + qd]);
        }
        __syncthreads();
    }

    if (kPos < validLen) {
        int kvBase = ((b * T + kPos) * numKVHeads + kvHead) * headDim;
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            if (d < headDim) {
                if (numQHeads == numKVHeads) {
                    dK[kvBase + d] = dkReg[it];
                    dV[kvBase + d] = dvReg[it];
                } else {
                    atomicAdd(&dK[kvBase + d], dkReg[it]);
                    atomicAdd(&dV[kvBase + d], dvReg[it]);
                }
            }
        }
    }
}

extern "C" __global__ void eos_fast_flash_attn_bwd_f32(const float* Q, const float* K, const float* V, const float* dOut, const float* LSE, const float* D_row, float* dQ, float* dK, float* dV, const int* seqLens, int B, int T, int numQHeads, int numKVHeads, int headDim, float scale, int causal, int windowSize) {
    flash_attn_bwd_impl(Q, K, V, dOut, LSE, D_row, dQ, dK, dV, seqLens, B, T, numQHeads, numKVHeads, headDim, scale, causal, windowSize);
}
extern "C" __global__ void eos_fast_flash_attn_bwd_bf16(const eos_bf16* Q, const eos_bf16* K, const eos_bf16* V, const eos_bf16* dOut, const float* LSE, const float* D_row, float* dQ, float* dK, float* dV, const int* seqLens, int B, int T, int numQHeads, int numKVHeads, int headDim, float scale, int causal, int windowSize) {
    flash_attn_bwd_impl(Q, K, V, dOut, LSE, D_row, dQ, dK, dV, seqLens, B, T, numQHeads, numKVHeads, headDim, scale, causal, windowSize);
}

// =========================================================================
// 7. Chunked Cross-Entropy Forward + Backward (Online Softmax over Vocab Chunks)
// =========================================================================

template<typename T>
__device__ __forceinline__ void ce_chunk_stats_impl(
    const T* chunkLogits,
    const int* targets,
    float* rowMax,
    float* rowSumExp,
    float* targetLogit,
    int* validCount,
    int N,
    int vStart,
    int vc,
    int vocabSize,
    int isFirstChunk
) {
    int row = (int)blockIdx.x;
    if (row >= N) return;
    int tgt = targets[row];
    bool valid = (tgt >= 0 && tgt < vocabSize);
    if (isFirstChunk && threadIdx.x == 0) {
        rowMax[row] = -1e30f;
        rowSumExp[row] = 0.0f;
        targetLogit[row] = 0.0f;
        if (valid && validCount != NULL) {
            atomicAdd(validCount, 1);
        }
    }
    if (!valid) return;
    __syncthreads();

    int base = row * vc;
    float localMax = -1e30f;
    for (int c = (int)threadIdx.x; c < vc; c += (int)blockDim.x) {
        float z = load_f32(chunkLogits, base + c);
        localMax = fmaxf(localMax, z);
    }
    float chunkMax = block_reduce_max(localMax);
    float prevMax = rowMax[row];
    float prevSum = rowSumExp[row];
    float newMax = fmaxf(prevMax, chunkMax);

    float localSum = 0.0f;
    for (int c = (int)threadIdx.x; c < vc; c += (int)blockDim.x) {
        float z = load_f32(chunkLogits, base + c);
        localSum += expf(z - newMax);
        if (vStart + c == tgt) {
            targetLogit[row] = z;
        }
    }
    float chunkSum = block_reduce_sum(localSum);
    if (threadIdx.x == 0) {
        float alpha = (prevSum > 0.0f) ? expf(prevMax - newMax) : 0.0f;
        rowMax[row] = newMax;
        rowSumExp[row] = prevSum * alpha + chunkSum;
    }
}

extern "C" __global__ void eos_fast_ce_chunk_stats_f32(const float* chunkLogits, const int* targets, float* rowMax, float* rowSumExp, float* targetLogit, int* validCount, int N, int vStart, int vc, int vocabSize, int isFirstChunk) {
    ce_chunk_stats_impl(chunkLogits, targets, rowMax, rowSumExp, targetLogit, validCount, N, vStart, vc, vocabSize, isFirstChunk);
}
extern "C" __global__ void eos_fast_ce_chunk_stats_bf16(const eos_bf16* chunkLogits, const int* targets, float* rowMax, float* rowSumExp, float* targetLogit, int* validCount, int N, int vStart, int vc, int vocabSize, int isFirstChunk) {
    ce_chunk_stats_impl(chunkLogits, targets, rowMax, rowSumExp, targetLogit, validCount, N, vStart, vc, vocabSize, isFirstChunk);
}

template<typename T>
__device__ __forceinline__ void ce_chunk_grad_impl(
    T* chunkLogitsInOut,
    const int* targets,
    const float* rowMax,
    const float* rowSumExp,
    const float* targetLogit,
    const int* validCount,
    float* lossSum,
    int N,
    int vStart,
    int vc,
    int vocabSize,
    int isFirstChunk
) {
    int row = (int)blockIdx.x;
    if (row >= N) return;
    int tgt = targets[row];
    int vcnt = (validCount != NULL) ? *validCount : N;
    float invValid = (vcnt > 0) ? (1.0f / (float)vcnt) : 0.0f;
    bool valid = (tgt >= 0 && tgt < vocabSize && vcnt > 0);
    int base = row * vc;
    if (!valid) {
        for (int c = (int)threadIdx.x; c < vc; c += (int)blockDim.x) {
            store_f32(chunkLogitsInOut, base + c, 0.0f);
        }
        return;
    }
    float m = rowMax[row];
    float l = rowSumExp[row];
    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (isFirstChunk && threadIdx.x == 0 && lossSum != NULL) {
        float nll = -(targetLogit[row] - m - logf(fmaxf(l, 1e-30f)));
        atomicAdd(lossSum, nll * invValid);
    }
    for (int c = (int)threadIdx.x; c < vc; c += (int)blockDim.x) {
        float z = load_f32(chunkLogitsInOut, base + c);
        float p = expf(z - m) * invL;
        float g = (p - ((vStart + c == tgt) ? 1.0f : 0.0f)) * invValid;
        store_f32(chunkLogitsInOut, base + c, g);
    }
}

extern "C" __global__ void eos_fast_ce_chunk_grad_f32(float* chunkLogitsInOut, const int* targets, const float* rowMax, const float* rowSumExp, const float* targetLogit, const int* validCount, float* lossSum, int N, int vStart, int vc, int vocabSize, int isFirstChunk) {
    ce_chunk_grad_impl(chunkLogitsInOut, targets, rowMax, rowSumExp, targetLogit, validCount, lossSum, N, vStart, vc, vocabSize, isFirstChunk);
}
extern "C" __global__ void eos_fast_ce_chunk_grad_bf16(eos_bf16* chunkLogitsInOut, const int* targets, const float* rowMax, const float* rowSumExp, const float* targetLogit, const int* validCount, float* lossSum, int N, int vStart, int vc, int vocabSize, int isFirstChunk) {
    ce_chunk_grad_impl(chunkLogitsInOut, targets, rowMax, rowSumExp, targetLogit, validCount, lossSum, N, vStart, vc, vocabSize, isFirstChunk);
}

template<typename T>
__device__ __forceinline__ void ce_chunk_distill_grad_impl(
    T* chunkLogitsInOut,
    const int* targets,
    const int* teacherIDs,
    const float* teacherProbs,
    const float* rowMax,
    const float* rowSumExp,
    const float* targetLogit,
    const int* validCount,
    float* lossSum,
    int N,
    int vStart,
    int vc,
    int vocabSize,
    int topK,
    float distillAlpha,
    int isFirstChunk
) {
    int row = (int)blockIdx.x;
    if (row >= N) return;
    int tgt = targets[row];
    int vcnt = (validCount != NULL) ? *validCount : N;
    float invValid = (vcnt > 0) ? (1.0f / (float)vcnt) : 0.0f;
    bool valid = (tgt >= 0 && tgt < vocabSize && vcnt > 0);
    int base = row * vc;
    if (!valid) {
        for (int c = (int)threadIdx.x; c < vc; c += (int)blockDim.x) {
            store_f32(chunkLogitsInOut, base + c, 0.0f);
        }
        return;
    }

    float m = rowMax[row];
    float l = rowSumExp[row];
    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float logZ = m + logf(fmaxf(l, 1e-30f));

    float alpha = distillAlpha;
    float hardWeight = 1.0f - alpha;
    int tBase = row * topK;
    float softSum = 0.0f;
    if (alpha != 0.0f && topK > 0 && teacherIDs != NULL && teacherProbs != NULL) {
        for (int k = 0; k < topK; k++) {
            int tid = teacherIDs[tBase + k];
            if (tid >= 0 && tid < vocabSize) {
                softSum += teacherProbs[tBase + k];
            }
        }
    }
    // Exact derivative of (1-alpha)*(-log p_tgt) + alpha*sum_k q_k*(-log p_{tid_k})
    // is ((1-alpha + alpha*sum_k q_k)*p_v - targetMass_v) even if top-K mass < 1.0.
    float sRow = hardWeight + alpha * softSum;

    if (isFirstChunk && threadIdx.x == 0 && lossSum != NULL && hardWeight != 0.0f) {
        float hardNLL = -(targetLogit[row] - logZ);
        atomicAdd(lossSum, hardWeight * hardNLL * invValid);
    }

    float softLossThread = 0.0f;
    for (int c = (int)threadIdx.x; c < vc; c += (int)blockDim.x) {
        float z = load_f32(chunkLogitsInOut, base + c);
        float p = expf(z - m) * invL;
        int globalV = vStart + c;
        float targetMass = (globalV == tgt) ? hardWeight : 0.0f;
        if (alpha != 0.0f && topK > 0 && teacherIDs != NULL && teacherProbs != NULL) {
            for (int k = 0; k < topK; k++) {
                if (teacherIDs[tBase + k] == globalV) {
                    float q = teacherProbs[tBase + k];
                    targetMass += alpha * q;
                    softLossThread += -alpha * q * (z - logZ);
                }
            }
        }
        float g = (sRow * p - targetMass) * invValid;
        store_f32(chunkLogitsInOut, base + c, g);
    }

    if (alpha != 0.0f && topK > 0 && lossSum != NULL) {
        float blockSoftLoss = block_reduce_sum(softLossThread);
        if (threadIdx.x == 0 && blockSoftLoss != 0.0f) {
            atomicAdd(lossSum, blockSoftLoss * invValid);
        }
    }
}

extern "C" __global__ void eos_fast_ce_chunk_distill_grad_f32(float* chunkLogitsInOut, const int* targets, const int* teacherIDs, const float* teacherProbs, const float* rowMax, const float* rowSumExp, const float* targetLogit, const int* validCount, float* lossSum, int N, int vStart, int vc, int vocabSize, int topK, float distillAlpha, int isFirstChunk) {
    ce_chunk_distill_grad_impl(chunkLogitsInOut, targets, teacherIDs, teacherProbs, rowMax, rowSumExp, targetLogit, validCount, lossSum, N, vStart, vc, vocabSize, topK, distillAlpha, isFirstChunk);
}
extern "C" __global__ void eos_fast_ce_chunk_distill_grad_bf16(eos_bf16* chunkLogitsInOut, const int* targets, const int* teacherIDs, const float* teacherProbs, const float* rowMax, const float* rowSumExp, const float* targetLogit, const int* validCount, float* lossSum, int N, int vStart, int vc, int vocabSize, int topK, float distillAlpha, int isFirstChunk) {
    ce_chunk_distill_grad_impl(chunkLogitsInOut, targets, teacherIDs, teacherProbs, rowMax, rowSumExp, targetLogit, validCount, lossSum, N, vStart, vc, vocabSize, topK, distillAlpha, isFirstChunk);
}

// =========================================================================
// 8. Grad Norm & Single-Launch Multi-Tensor Fused AdamW Slab Step
// =========================================================================

extern "C" __global__ void eos_fast_grad_norm_sq(const float* gradSlab, float* outNormSq, int n) {
    float sum = 0.0f;
    int stride = (int)(gridDim.x * blockDim.x);
    for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < n; idx += stride) {
        float g = gradSlab[idx];
        sum += g * g;
    }
    float bsum = block_reduce_sum(sum);
    if (threadIdx.x == 0) {
        atomicAdd(outNormSq, bsum);
    }
}

extern "C" __global__ void eos_fast_adamw_slab_step(
    float* masterParams,
    float* mSlab,
    float* vSlab,
    const float* gradSlab,
    eos_bf16* bf16Params,
    int totalParams,
    int decayCutoff,
    float lr,
    const float* devLR,
    float beta1,
    float beta2,
    float eps,
    float weightDecay,
    const float* invCorrPtr,
    float invCorr1Fallback,
    float invCorr2Fallback,
    float gradScale,
    const float* devNormSq,
    float maxGradNorm
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= totalParams) return;

    float effectiveLR = (devLR != NULL) ? *devLR : lr;

    float clipScale = 1.0f;
    if (devNormSq != NULL && maxGradNorm > 0.0f) {
        float gn = sqrtf(*devNormSq) * gradScale;
        if (gn > maxGradNorm) {
            clipScale = maxGradNorm / gn;
        }
    }

    float g = gradSlab[idx] * gradScale * clipScale;
    float p = masterParams[idx];
    float wd = (idx < decayCutoff) ? weightDecay : 0.0f;
    if (wd != 0.0f) {
        p -= effectiveLR * wd * p;
    }

    float m = beta1 * mSlab[idx] + (1.0f - beta1) * g;
    float v = beta2 * vSlab[idx] + (1.0f - beta2) * g * g;
    mSlab[idx] = m;
    vSlab[idx] = v;

    float invCorr1 = (invCorrPtr != NULL) ? invCorrPtr[0] : invCorr1Fallback;
    float invCorr2 = (invCorrPtr != NULL) ? invCorrPtr[1] : invCorr2Fallback;
    float mHat = m * invCorr1;
    float vHat = v * invCorr2;
    p -= effectiveLR * (mHat / (sqrtf(vHat) + eps));

    masterParams[idx] = p;
    if (bf16Params != NULL) {
        bf16Params[idx] = f32_to_bf16(p);
    }
}
`

type fastKernelKind int

const (
	fkF32ToBF16 fastKernelKind = iota
	fkBF16ToF32
	fkZeroF32
	fkAddF32
	fkAddBF16
	fkAddInplaceF32
	fkAddInplaceBF16
	fkAddColSlice2DF32
	fkAddColSlice2DBF16
	fkExtractColSlice2DF32
	fkExtractColSlice2DBF16
	fkIncAdamStep
	fkEmbedGatherFwdF32
	fkEmbedGatherFwdBF16
	fkEmbedScatterBwdF32
	fkEmbedScatterBwdBF16
	fkRMSNormFwdF32
	fkRMSNormFwdBF16
	fkRMSNormBwdF32
	fkRMSNormBwdBF16
	fkLayerNormFwdF32
	fkLayerNormFwdBF16
	fkLayerNormBwdF32
	fkLayerNormBwdBF16
	fkRoPEFwdF32
	fkRoPEFwdBF16
	fkRoPEBwdF32
	fkRoPEBwdBF16
	fkSwiGLUFwdF32
	fkSwiGLUFwdBF16
	fkSwiGLUBwdF32
	fkSwiGLUBwdBF16
	fkGELUFwdF32
	fkGELUFwdBF16
	fkGELUBwdF32
	fkGELUBwdBF16
	fkFlashAttnFwdF32
	fkFlashAttnFwdBF16
	fkFlashAttnBwdPrepF32
	fkFlashAttnBwdPrepBF16
	fkFlashAttnBwdF32
	fkFlashAttnBwdBF16
	fkCEChunkStatsF32
	fkCEChunkStatsBF16
	fkCEChunkGradF32
	fkCEChunkGradBF16
	fkCEChunkDistillGradF32
	fkCEChunkDistillGradBF16
	fkGradNormSq
	fkAdamWSlabStep
	fkCount
)

var fastKernelEntryNames = [fkCount]string{
	fkF32ToBF16:            "eos_fast_f32_to_bf16",
	fkBF16ToF32:            "eos_fast_bf16_to_f32",
	fkZeroF32:              "eos_fast_zero_f32",
	fkAddF32:               "eos_fast_add_f32",
	fkAddBF16:              "eos_fast_add_bf16",
	fkAddInplaceF32:         "eos_fast_add_inplace_f32",
	fkAddInplaceBF16:        "eos_fast_add_inplace_bf16",
	fkAddColSlice2DF32:      "eos_fast_add_col_slice_2d_f32",
	fkAddColSlice2DBF16:     "eos_fast_add_col_slice_2d_bf16",
	fkExtractColSlice2DF32:  "eos_fast_extract_col_slice_2d_f32",
	fkExtractColSlice2DBF16: "eos_fast_extract_col_slice_2d_bf16",
	fkIncAdamStep:           "eos_fast_inc_adam_step",
	fkEmbedGatherFwdF32:    "eos_fast_embed_gather_fwd_f32",
	fkEmbedGatherFwdBF16:   "eos_fast_embed_gather_fwd_bf16",
	fkEmbedScatterBwdF32:   "eos_fast_embed_scatter_bwd_f32",
	fkEmbedScatterBwdBF16:  "eos_fast_embed_scatter_bwd_bf16",
	fkRMSNormFwdF32:        "eos_fast_rmsnorm_fwd_f32",
	fkRMSNormFwdBF16:       "eos_fast_rmsnorm_fwd_bf16",
	fkRMSNormBwdF32:        "eos_fast_rmsnorm_bwd_f32",
	fkRMSNormBwdBF16:       "eos_fast_rmsnorm_bwd_bf16",
	fkLayerNormFwdF32:      "eos_fast_layernorm_fwd_f32",
	fkLayerNormFwdBF16:     "eos_fast_layernorm_fwd_bf16",
	fkLayerNormBwdF32:      "eos_fast_layernorm_bwd_f32",
	fkLayerNormBwdBF16:     "eos_fast_layernorm_bwd_bf16",
	fkRoPEFwdF32:           "eos_fast_rope_fwd_f32",
	fkRoPEFwdBF16:          "eos_fast_rope_fwd_bf16",
	fkRoPEBwdF32:           "eos_fast_rope_bwd_f32",
	fkRoPEBwdBF16:          "eos_fast_rope_bwd_bf16",
	fkSwiGLUFwdF32:         "eos_fast_swiglu_fwd_f32",
	fkSwiGLUFwdBF16:        "eos_fast_swiglu_fwd_bf16",
	fkSwiGLUBwdF32:         "eos_fast_swiglu_bwd_f32",
	fkSwiGLUBwdBF16:        "eos_fast_swiglu_bwd_bf16",
	fkGELUFwdF32:           "eos_fast_gelu_fwd_f32",
	fkGELUFwdBF16:          "eos_fast_gelu_fwd_bf16",
	fkGELUBwdF32:           "eos_fast_gelu_bwd_f32",
	fkGELUBwdBF16:          "eos_fast_gelu_bwd_bf16",
	fkFlashAttnFwdF32:      "eos_fast_flash_attn_fwd_f32",
	fkFlashAttnFwdBF16:     "eos_fast_flash_attn_fwd_bf16",
	fkFlashAttnBwdPrepF32:  "eos_fast_flash_attn_bwd_prep_f32",
	fkFlashAttnBwdPrepBF16: "eos_fast_flash_attn_bwd_prep_bf16",
	fkFlashAttnBwdF32:      "eos_fast_flash_attn_bwd_f32",
	fkFlashAttnBwdBF16:     "eos_fast_flash_attn_bwd_bf16",
	fkCEChunkStatsF32:        "eos_fast_ce_chunk_stats_f32",
	fkCEChunkStatsBF16:       "eos_fast_ce_chunk_stats_bf16",
	fkCEChunkGradF32:         "eos_fast_ce_chunk_grad_f32",
	fkCEChunkGradBF16:        "eos_fast_ce_chunk_grad_bf16",
	fkCEChunkDistillGradF32:  "eos_fast_ce_chunk_distill_grad_f32",
	fkCEChunkDistillGradBF16: "eos_fast_ce_chunk_distill_grad_bf16",
	fkGradNormSq:             "eos_fast_grad_norm_sq",
	fkAdamWSlabStep:        "eos_fast_adamw_slab_step",
}

// FastKernels holds the single NVRTC-compiled module and all warp-level CUDA kernels.
type FastKernels struct {
	rt     *deviceRuntime
	ownsRT bool
	module C.CUmodule
	funcs  [fkCount]C.CUfunction
}

// NewFastKernels compiles all warp-level training/inference kernels via NVRTC in a single pass.
func NewFastKernels(rt *deviceRuntime) (*FastKernels, error) {
	ownsRT := false
	if rt == nil {
		var err error
		rt, err = newDeviceRuntime()
		if err != nil {
			return nil, err
		}
		if rt == nil {
			return nil, fmt.Errorf("cuda runtime unavailable")
		}
		ownsRT = true
	}

	cSrc := C.CString(fastKernelsSource)
	defer C.free(unsafe.Pointer(cSrc))

	cEntries := make([]*C.char, fkCount)
	for i := 0; i < int(fkCount); i++ {
		cEntries[i] = C.CString(fastKernelEntryNames[i])
	}
	defer func() {
		for _, p := range cEntries {
			C.free(unsafe.Pointer(p))
		}
	}()

	var mod C.CUmodule
	var funcs [fkCount]C.CUfunction
	var logStr *C.char
	var errStr *C.char
	rc := C.eosFastCompileModule(
		rt.ptr,
		cSrc,
		(**C.char)(unsafe.Pointer(&cEntries[0])),
		C.int(fkCount),
		&mod,
		(*C.CUfunction)(unsafe.Pointer(&funcs[0])),
		&logStr,
		&errStr,
	)
	logText := cStringValue(logStr)
	if rc != 0 {
		err := cStringError(errStr)
		if ownsRT {
			rt.close()
		}
		if logText != "" {
			return nil, fmt.Errorf("%w\nNVRTC log:\n%s", err, logText)
		}
		return nil, err
	}

	// Allow >48 KiB dynamic shared memory on FlashAttention-2 kernels for headDim up to 256.
	for _, fk := range []fastKernelKind{fkFlashAttnFwdF32, fkFlashAttnFwdBF16, fkFlashAttnBwdF32, fkFlashAttnBwdBF16} {
		var attrErr *C.char
		_ = C.eosFastSetMaxSharedMem(rt.ptr, funcs[fk], C.int(98304), &attrErr)
		if attrErr != nil {
			C.free(unsafe.Pointer(attrErr))
		}
	}

	return &FastKernels{
		rt:     rt,
		ownsRT: ownsRT,
		module: mod,
		funcs:  funcs,
	}, nil
}

type fastCustomModule struct {
	rt    *deviceRuntime
	mod   C.CUmodule
	funcs []C.CUfunction
}

func compileFastCustomModule(rt *deviceRuntime, src string, entryNames []string) (*fastCustomModule, error) {
	if rt == nil || rt.ptr == nil {
		return nil, fmt.Errorf("compileFastCustomModule: runtime is not initialized")
	}
	if len(entryNames) == 0 {
		return nil, fmt.Errorf("compileFastCustomModule: empty entry list")
	}
	cSrc := C.CString(src)
	defer C.free(unsafe.Pointer(cSrc))

	cEntries := make([]*C.char, len(entryNames))
	for i, name := range entryNames {
		cEntries[i] = C.CString(name)
	}
	defer func() {
		for _, p := range cEntries {
			C.free(unsafe.Pointer(p))
		}
	}()

	var mod C.CUmodule
	funcs := make([]C.CUfunction, len(entryNames))
	var logStr, errStr *C.char
	rc := C.eosFastCompileModule(
		rt.ptr,
		cSrc,
		(**C.char)(unsafe.Pointer(&cEntries[0])),
		C.int(len(entryNames)),
		&mod,
		(*C.CUfunction)(unsafe.Pointer(&funcs[0])),
		&logStr,
		&errStr,
	)
	logText := cStringValue(logStr)
	if rc != 0 {
		err := cStringError(errStr)
		if logText != "" {
			return nil, fmt.Errorf("%w\nNVRTC log:\n%s", err, logText)
		}
		return nil, err
	}
	return &fastCustomModule{rt: rt, mod: mod, funcs: funcs}, nil
}

func (m *fastCustomModule) Close() {
	if m == nil {
		return
	}
	if m.mod != nil && m.rt != nil && m.rt.ptr != nil {
		C.eosFastUnloadModule(m.rt.ptr, m.mod)
		m.mod = nil
	}
}

type fastTypedArg = C.EosFastTypedArg

func fastPtrArg(ptr uint64) fastTypedArg {
	return fastTypedArg{kind: 0, ptr: C.uint64_t(ptr)}
}

func fastIntArg(v int) fastTypedArg {
	return fastTypedArg{kind: 1, ival: C.int(v)}
}

func fastFloatArg(v float32) fastTypedArg {
	return fastTypedArg{kind: 2, fval: C.float(v)}
}

func (m *fastCustomModule) LaunchTyped1D(stream uintptr, funcIdx int, gx, bx uint32, args []fastTypedArg) error {
	if m == nil || m.mod == nil || funcIdx < 0 || funcIdx >= len(m.funcs) {
		return fmt.Errorf("fastCustomModule invalid launch index %d", funcIdx)
	}
	var errStr *C.char
	var argsPtr *fastTypedArg
	if len(args) > 0 {
		argsPtr = &args[0]
	}
	if C.eosFastLaunchTyped1D(
		m.rt.ptr,
		C.uint64_t(stream),
		m.funcs[funcIdx],
		C.uint(gx),
		C.uint(bx),
		argsPtr,
		C.int(len(args)),
		&errStr,
	) != 0 {
		return cStringError(errStr)
	}
	return nil
}

// Close unloads the compiled CUDA module.
func (k *FastKernels) Close() {
	if k == nil {
		return
	}
	if k.module != nil && k.rt != nil && k.rt.ptr != nil {
		C.eosFastUnloadModule(k.rt.ptr, k.module)
		k.module = nil
	}
	if k.ownsRT && k.rt != nil {
		k.rt.close()
		k.rt = nil
	}
}

// Stream returns the underlying compute stream handle as a uintptr (0 for default).
func (k *FastKernels) Stream() uintptr {
	if k == nil || k.rt == nil || k.rt.ptr == nil {
		return 0
	}
	return uintptr(unsafe.Pointer(k.rt.ptr.stream))
}

func (k *FastKernels) AllocF32(n int) (uint64, error) {
	p, err := k.rt.allocFloat32(n)
	return uint64(p), err
}

func (k *FastKernels) AllocI32(n int) (uint64, error) {
	p, err := k.rt.allocInt32(n)
	return uint64(p), err
}

func (k *FastKernels) AllocBF16(n int) (uint64, error) {
	p, err := k.rt.allocFloat32((n + 1) / 2)
	return uint64(p), err
}

func (k *FastKernels) UploadF32(data []float32) (uint64, error) {
	p, err := k.rt.uploadFloat32(data)
	return uint64(p), err
}

func (k *FastKernels) UploadI32(data []int32) (uint64, error) {
	p, err := k.rt.uploadInt32(data)
	return uint64(p), err
}

func (k *FastKernels) CopyF32(dst uint64, data []float32) error {
	return k.rt.copyFloat32ToBuffer(C.CUdeviceptr(dst), data)
}

func (k *FastKernels) DownloadF32(dst []float32, src uint64) error {
	return k.rt.downloadFloat32(dst, C.CUdeviceptr(src))
}

func (k *FastKernels) Free(ptr uint64) {
	if ptr != 0 && k != nil && k.rt != nil {
		_ = k.rt.freeBuffer(C.CUdeviceptr(ptr))
	}
}

func (k *FastKernels) Sync() error {
	return k.rt.synchronize()
}

func (k *FastKernels) F32ToBF16(stream uintptr, src, dst uint64, n int) error {
	if n <= 0 {
		return nil
	}
	var errStr *C.char
	if C.eosFastLaunchF32ToBF16(k.rt.ptr, C.uint64_t(stream), k.funcs[fkF32ToBF16], C.uint64_t(src), C.uint64_t(dst), C.int(n), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) BF16ToF32(stream uintptr, src, dst uint64, n int) error {
	if n <= 0 {
		return nil
	}
	var errStr *C.char
	if C.eosFastLaunchBF16ToF32(k.rt.ptr, C.uint64_t(stream), k.funcs[fkBF16ToF32], C.uint64_t(src), C.uint64_t(dst), C.int(n), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) ZeroF32(stream uintptr, dst uint64, n int) error {
	if n <= 0 {
		return nil
	}
	var errStr *C.char
	if C.eosFastLaunchZeroF32(k.rt.ptr, C.uint64_t(stream), k.funcs[fkZeroF32], C.uint64_t(dst), C.int(n), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) Add(stream uintptr, a, b, out uint64, n int, bf16 bool) error {
	if n <= 0 {
		return nil
	}
	fk := fkAddF32
	if bf16 {
		fk = fkAddBF16
	}
	var errStr *C.char
	if C.eosFastLaunchAdd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(a), C.uint64_t(b), C.uint64_t(out), C.int(n), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) AddInplace(stream uintptr, dst, src uint64, n int, bf16 bool) error {
	if n <= 0 {
		return nil
	}
	fk := fkAddInplaceF32
	if bf16 {
		fk = fkAddInplaceBF16
	}
	var errStr *C.char
	if C.eosFastLaunchAddInplace(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(dst), C.uint64_t(src), C.int(n), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) AddColSlice2D(stream uintptr, dst2D, src2D uint64, rows, dstCols, srcCols, colOffset int, bf16 bool) error {
	if rows <= 0 || srcCols <= 0 {
		return nil
	}
	if colOffset < 0 || colOffset+srcCols > dstCols {
		return fmt.Errorf("AddColSlice2D invalid slice [%d, %d) for dstCols=%d", colOffset, colOffset+srcCols, dstCols)
	}
	fk := fkAddColSlice2DF32
	if bf16 {
		fk = fkAddColSlice2DBF16
	}
	var errStr *C.char
	if C.eosFastLaunchAddColSlice2D(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(dst2D), C.uint64_t(src2D), C.int(rows), C.int(dstCols), C.int(srcCols), C.int(colOffset), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) ExtractColSlice2D(stream uintptr, src2D, dst2D uint64, rows, srcCols, dstCols, colOffset int, bf16 bool) error {
	if rows <= 0 || dstCols <= 0 {
		return nil
	}
	if colOffset < 0 || colOffset+dstCols > srcCols {
		return fmt.Errorf("ExtractColSlice2D invalid slice [%d, %d) for srcCols=%d", colOffset, colOffset+dstCols, srcCols)
	}
	fk := fkExtractColSlice2DF32
	if bf16 {
		fk = fkExtractColSlice2DBF16
	}
	var errStr *C.char
	if C.eosFastLaunchExtractColSlice2D(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(src2D), C.uint64_t(dst2D), C.int(rows), C.int(srcCols), C.int(dstCols), C.int(colOffset), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) IncAdamStep(stream uintptr, stepPtr, invCorrPtr uint64, beta1, beta2 float32) error {
	var errStr *C.char
	if C.eosFastLaunchIncAdamStep(k.rt.ptr, C.uint64_t(stream), k.funcs[fkIncAdamStep], C.uint64_t(stepPtr), C.uint64_t(invCorrPtr), C.float(beta1), C.float(beta2), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) EmbedGatherFwd(stream uintptr, tokens, table, out uint64, totalTokens, d, vocabSize int, bf16 bool) error {
	if totalTokens <= 0 {
		return nil
	}
	fk := fkEmbedGatherFwdF32
	if bf16 {
		fk = fkEmbedGatherFwdBF16
	}
	var errStr *C.char
	if C.eosFastLaunchEmbedGatherFwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(tokens), C.uint64_t(table), C.uint64_t(out), C.int(totalTokens), C.int(d), C.int(vocabSize), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) EmbedScatterBwd(stream uintptr, tokens, gradOut, gradTable uint64, totalTokens, d, vocabSize int, bf16 bool) error {
	if totalTokens <= 0 {
		return nil
	}
	fk := fkEmbedScatterBwdF32
	if bf16 {
		fk = fkEmbedScatterBwdBF16
	}
	var errStr *C.char
	if C.eosFastLaunchEmbedScatterBwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(tokens), C.uint64_t(gradOut), C.uint64_t(gradTable), C.int(totalTokens), C.int(d), C.int(vocabSize), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) RMSNormFwd(stream uintptr, x, weight, out, invRmsOut uint64, rows, d int, eps float32, bf16 bool) error {
	if rows <= 0 {
		return nil
	}
	fk := fkRMSNormFwdF32
	if bf16 {
		fk = fkRMSNormFwdBF16
	}
	var errStr *C.char
	if C.eosFastLaunchRMSNormFwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(x), C.uint64_t(weight), C.uint64_t(out), C.uint64_t(invRmsOut), C.int(rows), C.int(d), C.float(eps), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) RMSNormBwd(stream uintptr, gradOut, x, weight, invRms, gradIn, gradWeight uint64, rows, d int, bf16 bool) error {
	if rows <= 0 {
		return nil
	}
	fk := fkRMSNormBwdF32
	if bf16 {
		fk = fkRMSNormBwdBF16
	}
	var errStr *C.char
	if C.eosFastLaunchRMSNormBwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(gradOut), C.uint64_t(x), C.uint64_t(weight), C.uint64_t(invRms), C.uint64_t(gradIn), C.uint64_t(gradWeight), C.int(rows), C.int(d), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) LayerNormFwd(stream uintptr, x, weight, bias, out, meanOut, invStdOut uint64, rows, d int, eps float32, bf16 bool) error {
	if rows <= 0 {
		return nil
	}
	fk := fkLayerNormFwdF32
	if bf16 {
		fk = fkLayerNormFwdBF16
	}
	var errStr *C.char
	if C.eosFastLaunchLayerNormFwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(x), C.uint64_t(weight), C.uint64_t(bias), C.uint64_t(out), C.uint64_t(meanOut), C.uint64_t(invStdOut), C.int(rows), C.int(d), C.float(eps), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) LayerNormBwd(stream uintptr, gradOut, x, weight, mean, invStd, gradIn, gradWeight, gradBias uint64, rows, d int, bf16 bool) error {
	if rows <= 0 {
		return nil
	}
	fk := fkLayerNormBwdF32
	if bf16 {
		fk = fkLayerNormBwdBF16
	}
	var errStr *C.char
	if C.eosFastLaunchLayerNormBwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(gradOut), C.uint64_t(x), C.uint64_t(weight), C.uint64_t(mean), C.uint64_t(invStd), C.uint64_t(gradIn), C.uint64_t(gradWeight), C.uint64_t(gradBias), C.int(rows), C.int(d), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) RoPEFwd(stream uintptr, in, out, cosTable, sinTable uint64, batch, seqLen, numHeads, headDim, posOffset int, bf16 bool) error {
	if batch <= 0 || seqLen <= 0 || numHeads <= 0 || headDim < 2 {
		return nil
	}
	fk := fkRoPEFwdF32
	if bf16 {
		fk = fkRoPEFwdBF16
	}
	var errStr *C.char
	if C.eosFastLaunchRoPE(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(in), C.uint64_t(out), C.uint64_t(cosTable), C.uint64_t(sinTable), C.int(batch), C.int(seqLen), C.int(numHeads), C.int(headDim), C.int(posOffset), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) RoPEBwd(stream uintptr, gradOut, gradIn, cosTable, sinTable uint64, batch, seqLen, numHeads, headDim, posOffset int, bf16 bool) error {
	if batch <= 0 || seqLen <= 0 || numHeads <= 0 || headDim < 2 {
		return nil
	}
	fk := fkRoPEBwdF32
	if bf16 {
		fk = fkRoPEBwdBF16
	}
	var errStr *C.char
	if C.eosFastLaunchRoPE(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(gradOut), C.uint64_t(gradIn), C.uint64_t(cosTable), C.uint64_t(sinTable), C.int(batch), C.int(seqLen), C.int(numHeads), C.int(headDim), C.int(posOffset), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) SwiGLUFwd(stream uintptr, gate, up, out uint64, rows, ffnDim, stride int, bf16 bool) error {
	if rows <= 0 || ffnDim <= 0 {
		return nil
	}
	fk := fkSwiGLUFwdF32
	if bf16 {
		fk = fkSwiGLUFwdBF16
	}
	var errStr *C.char
	if C.eosFastLaunchSwiGLUFwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(gate), C.uint64_t(up), C.uint64_t(out), C.int(rows), C.int(ffnDim), C.int(stride), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) SwiGLUBwd(stream uintptr, gradOut, gate, up, gradGate, gradUp uint64, rows, ffnDim, stride int, bf16 bool) error {
	if rows <= 0 || ffnDim <= 0 {
		return nil
	}
	fk := fkSwiGLUBwdF32
	if bf16 {
		fk = fkSwiGLUBwdBF16
	}
	var errStr *C.char
	if C.eosFastLaunchSwiGLUBwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(gradOut), C.uint64_t(gate), C.uint64_t(up), C.uint64_t(gradGate), C.uint64_t(gradUp), C.int(rows), C.int(ffnDim), C.int(stride), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) GELUFwd(stream uintptr, in, out uint64, n int, bf16 bool) error {
	if n <= 0 {
		return nil
	}
	fk := fkGELUFwdF32
	if bf16 {
		fk = fkGELUFwdBF16
	}
	var errStr *C.char
	if C.eosFastLaunchGELUFwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(in), C.uint64_t(out), C.int(n), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) GELUBwd(stream uintptr, gradOut, preAct, gradIn uint64, n int, bf16 bool) error {
	if n <= 0 {
		return nil
	}
	fk := fkGELUBwdF32
	if bf16 {
		fk = fkGELUBwdBF16
	}
	var errStr *C.char
	if C.eosFastLaunchGELUBwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(gradOut), C.uint64_t(preAct), C.uint64_t(gradIn), C.int(n), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) FlashAttnFwd(stream uintptr, q, kPtr, v, out, lse, seqLens uint64, b, t, numQHeads, numKVHeads, headDim int, scale float32, causal bool, bf16 bool) error {
	return k.FlashAttnFwdWindow(stream, q, kPtr, v, out, lse, seqLens, b, t, numQHeads, numKVHeads, headDim, scale, causal, 0, bf16)
}

func (k *FastKernels) FlashAttnFwdWindow(stream uintptr, q, kPtr, v, out, lse, seqLens uint64, b, t, numQHeads, numKVHeads, headDim int, scale float32, causal bool, windowSize int, bf16 bool) error {
	if b <= 0 || t <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return nil
	}
	if headDim > 256 {
		return fmt.Errorf("FlashAttnFwd headDim=%d exceeds max supported 256", headDim)
	}
	fk := fkFlashAttnFwdF32
	if bf16 {
		fk = fkFlashAttnFwdBF16
	}
	causalInt := C.int(0)
	if causal {
		causalInt = 1
	}
	var errStr *C.char
	if C.eosFastLaunchFlashAttnFwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(q), C.uint64_t(kPtr), C.uint64_t(v), C.uint64_t(out), C.uint64_t(lse), C.uint64_t(seqLens), C.int(b), C.int(t), C.int(numQHeads), C.int(numKVHeads), C.int(headDim), C.float(scale), causalInt, C.int(windowSize), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

// FlashAttnBwd computes FP32 dQ, dK, dV. dQ (and dK, dV for GQA) are zeroed before accumulation.
func (k *FastKernels) FlashAttnBwd(stream uintptr, q, kPtr, v, out, dOut, lse, dRowScratch, dQ, dK, dV, seqLens uint64, b, t, numQHeads, numKVHeads, headDim int, scale float32, causal bool, bf16 bool) error {
	return k.FlashAttnBwdWindow(stream, q, kPtr, v, out, dOut, lse, dRowScratch, dQ, dK, dV, seqLens, b, t, numQHeads, numKVHeads, headDim, scale, causal, 0, bf16)
}

// FlashAttnBwdWindow computes FP32 dQ, dK, dV with optional sliding-window attention (windowSize <= 0 for full attention).
func (k *FastKernels) FlashAttnBwdWindow(stream uintptr, q, kPtr, v, out, dOut, lse, dRowScratch, dQ, dK, dV, seqLens uint64, b, t, numQHeads, numKVHeads, headDim int, scale float32, causal bool, windowSize int, bf16 bool) error {
	if b <= 0 || t <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return nil
	}
	if headDim > 256 {
		return fmt.Errorf("FlashAttnBwd headDim=%d exceeds max supported 256", headDim)
	}
	if err := k.ZeroF32(stream, dQ, b*t*numQHeads*headDim); err != nil {
		return err
	}
	if numQHeads != numKVHeads {
		kvElems := b * t * numKVHeads * headDim
		if err := k.ZeroF32(stream, dK, kvElems); err != nil {
			return err
		}
		if err := k.ZeroF32(stream, dV, kvElems); err != nil {
			return err
		}
	}

	fkPrep := fkFlashAttnBwdPrepF32
	fkBwd := fkFlashAttnBwdF32
	if bf16 {
		fkPrep = fkFlashAttnBwdPrepBF16
		fkBwd = fkFlashAttnBwdBF16
	}
	var errStr *C.char
	if C.eosFastLaunchFlashAttnBwdPrep(k.rt.ptr, C.uint64_t(stream), k.funcs[fkPrep], C.uint64_t(dOut), C.uint64_t(out), C.uint64_t(dRowScratch), C.int(b), C.int(t), C.int(numQHeads), C.int(headDim), &errStr) != 0 {
		return cStringError(errStr)
	}
	causalInt := C.int(0)
	if causal {
		causalInt = 1
	}
	if C.eosFastLaunchFlashAttnBwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fkBwd], C.uint64_t(q), C.uint64_t(kPtr), C.uint64_t(v), C.uint64_t(dOut), C.uint64_t(lse), C.uint64_t(dRowScratch), C.uint64_t(dQ), C.uint64_t(dK), C.uint64_t(dV), C.uint64_t(seqLens), C.int(b), C.int(t), C.int(numQHeads), C.int(numKVHeads), C.int(headDim), C.float(scale), causalInt, C.int(windowSize), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) CEChunkStats(stream uintptr, chunkLogits, targets, rowMax, rowSumExp, targetLogit, validCount uint64, n, vStart, vc, vocabSize int, isFirstChunk bool, bf16 bool) error {
	fk := fkCEChunkStatsF32
	if bf16 {
		fk = fkCEChunkStatsBF16
	}
	firstInt := C.int(0)
	if isFirstChunk {
		firstInt = 1
	}
	var errStr *C.char
	if C.eosFastLaunchCEChunkStats(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(chunkLogits), C.uint64_t(targets), C.uint64_t(rowMax), C.uint64_t(rowSumExp), C.uint64_t(targetLogit), C.uint64_t(validCount), C.int(n), C.int(vStart), C.int(vc), C.int(vocabSize), firstInt, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) CEChunkGrad(stream uintptr, chunkLogitsInOut, targets, rowMax, rowSumExp, targetLogit, validCount, lossSum uint64, n, vStart, vc, vocabSize int, isFirstChunk bool, bf16 bool) error {
	fk := fkCEChunkGradF32
	if bf16 {
		fk = fkCEChunkGradBF16
	}
	firstInt := C.int(0)
	if isFirstChunk {
		firstInt = 1
	}
	var errStr *C.char
	if C.eosFastLaunchCEChunkGrad(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(chunkLogitsInOut), C.uint64_t(targets), C.uint64_t(rowMax), C.uint64_t(rowSumExp), C.uint64_t(targetLogit), C.uint64_t(validCount), C.uint64_t(lossSum), C.int(n), C.int(vStart), C.int(vc), C.int(vocabSize), firstInt, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) CEChunkDistillGrad(stream uintptr, chunkLogitsInOut, targets, teacherIDs, teacherProbs, rowMax, rowSumExp, targetLogit, validCount, lossSum uint64, n, vStart, vc, vocabSize, topK int, distillAlpha float32, isFirstChunk bool, bf16 bool) error {
	fk := fkCEChunkDistillGradF32
	if bf16 {
		fk = fkCEChunkDistillGradBF16
	}
	firstInt := C.int(0)
	if isFirstChunk {
		firstInt = 1
	}
	var errStr *C.char
	if C.eosFastLaunchCEChunkDistillGrad(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(chunkLogitsInOut), C.uint64_t(targets), C.uint64_t(teacherIDs), C.uint64_t(teacherProbs), C.uint64_t(rowMax), C.uint64_t(rowSumExp), C.uint64_t(targetLogit), C.uint64_t(validCount), C.uint64_t(lossSum), C.int(n), C.int(vStart), C.int(vc), C.int(vocabSize), C.int(topK), C.float(distillAlpha), firstInt, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) GradNormSq(stream uintptr, gradSlab, outNormSq uint64, n int) error {
	if err := k.ZeroF32(stream, outNormSq, 1); err != nil {
		return err
	}
	var errStr *C.char
	if C.eosFastLaunchGradNormSq(k.rt.ptr, C.uint64_t(stream), k.funcs[fkGradNormSq], C.uint64_t(gradSlab), C.uint64_t(outNormSq), C.int(n), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) AdamWSlabStep(
	stream uintptr,
	masterParams, mSlab, vSlab, gradSlab, bf16Params uint64,
	totalParams, decayCutoff int,
	lr, beta1, beta2, eps, weightDecay float32,
	invCorrPtr uint64,
	invCorr1Fallback, invCorr2Fallback, gradScale float32,
	devNormSq uint64,
	maxGradNorm float32,
) error {
	return k.AdamWSlabStepWithLR(stream, masterParams, mSlab, vSlab, gradSlab, bf16Params, totalParams, decayCutoff, lr, 0, beta1, beta2, eps, weightDecay, invCorrPtr, invCorr1Fallback, invCorr2Fallback, gradScale, devNormSq, maxGradNorm)
}

func (k *FastKernels) AdamWSlabStepWithLR(
	stream uintptr,
	masterParams, mSlab, vSlab, gradSlab, bf16Params uint64,
	totalParams, decayCutoff int,
	lr float32,
	devLRPtr uint64,
	beta1, beta2, eps, weightDecay float32,
	invCorrPtr uint64,
	invCorr1Fallback, invCorr2Fallback, gradScale float32,
	devNormSq uint64,
	maxGradNorm float32,
) error {
	if totalParams <= 0 {
		return nil
	}
	var errStr *C.char
	if C.eosFastLaunchAdamWSlabStep(
		k.rt.ptr,
		C.uint64_t(stream),
		k.funcs[fkAdamWSlabStep],
		C.uint64_t(masterParams),
		C.uint64_t(mSlab),
		C.uint64_t(vSlab),
		C.uint64_t(gradSlab),
		C.uint64_t(bf16Params),
		C.int(totalParams),
		C.int(decayCutoff),
		C.float(lr),
		C.uint64_t(devLRPtr),
		C.float(beta1),
		C.float(beta2),
		C.float(eps),
		C.float(weightDecay),
		C.uint64_t(invCorrPtr),
		C.float(invCorr1Fallback),
		C.float(invCorr2Fallback),
		C.float(gradScale),
		C.uint64_t(devNormSq),
		C.float(maxGradNorm),
		&errStr,
	) != 0 {
		return cStringError(errStr)
	}
	return nil
}
