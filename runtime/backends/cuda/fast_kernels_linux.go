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

static int eosFastLoadPTX(
	EosCudaRuntime* rt,
	const char* ptx,
	const char* const* entries,
	int numEntries,
	CUmodule* outModule,
	CUfunction* outFuncs,
	char** err
) {
	if (rt == NULL || rt->ctx == NULL) {
		*err = strdup("eosFastLoadPTX: nil runtime");
		return 1;
	}
	CUresult cuRes = cuCtxSetCurrent(rt->ctx);
	if (cuRes != CUDA_SUCCESS) {
		*err = eosFastKrnDupCuError("cuCtxSetCurrent", cuRes);
		return 1;
	}
	CUmodule mod = NULL;
	cuRes = cuModuleLoadDataEx(&mod, ptx, 0, NULL, NULL);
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
	int rc = eosFastLoadPTX(rt, ptx, entries, numEntries, outModule, outFuncs, err);
	free(ptx);
	return rc;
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
	unsigned int grid = ((unsigned int)n + 255u) / 256u;
	void* args[] = {&src, &dst, &n};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchBF16ToF32(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t src, uint64_t dst, int n, char** err) {
	unsigned int grid = ((unsigned int)n + 255u) / 256u;
	void* args[] = {&src, &dst, &n};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchZeroF32(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t dst, int n, char** err) {
	unsigned int grid = (unsigned int)((n + 255) / 256);
	void* args[] = {&dst, &n};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchAdd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t a, uint64_t b, uint64_t out, int n, char** err) {
	if (n <= 0) return 0;
	unsigned int grid = (unsigned int)(((uint64_t)(unsigned int)n + 255u) / 256u);
	void* args[] = {&a, &b, &out, &n};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchAddInplace(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t dst, uint64_t src, int n, char** err) {
	if (n <= 0) return 0;
	unsigned int grid = (unsigned int)(((uint64_t)(unsigned int)n + 255u) / 256u);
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

static int eosFastLaunchDequantQ4(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t q4, uint64_t scales, uint64_t out, int rows, int cols, int groupSize, char** err) {
	int total = rows * cols;
	unsigned int grid = (unsigned int)((total + 255) / 256);
	void* args[] = {&q4, &scales, &out, &rows, &cols, &groupSize};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchEmbedGatherQ4(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t tokens, uint64_t q4, uint64_t scales, uint64_t out, int totalTokens, int d, int vocabSize, int groupSize, char** err) {
	unsigned int block = d <= 128 ? 128 : 256;
	void* args[] = {&tokens, &q4, &scales, &out, &totalTokens, &d, &vocabSize, &groupSize};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)totalTokens, 1, 1, block, 1, 1, 0, args, err);
}

static int eosFastLaunchEmbedScatterBwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t tokens, uint64_t gradOut, uint64_t gradTable, int totalTokens, int d, int vocabSize, char** err) {
	unsigned int block = d <= 128 ? 128 : 256;
	void* args[] = {&tokens, &gradOut, &gradTable, &totalTokens, &d, &vocabSize};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)totalTokens, 1, 1, block, 1, 1, 0, args, err);
}

static int eosFastLaunchRMSNormFwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t x, uint64_t weight, uint64_t out, uint64_t invRmsOut, int rows, int d, float eps, char** err) {
	unsigned int block = d <= 64 ? 64 : (d <= 128 ? 128 : 256);
	void* args[] = {&x, &weight, &out, &invRmsOut, &rows, &d, &eps};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)rows, 1, 1, block, 1, 1, 0, args, err);
}

static int eosFastLaunchResidualRMSNormFwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t x, uint64_t residual, uint64_t weight, uint64_t resOut, uint64_t normOut, uint64_t invRmsOut, int rows, int d, float eps, int cached, char** err) {
	unsigned int block = d <= 64 ? 64 : (d <= 128 ? 128 : 256);
	unsigned int sharedBytes = (!cached && d > 0 && d <= 4096) ? (unsigned int)(d * (int)sizeof(float)) : 0u;
	void* args[] = {&x, &residual, &weight, &resOut, &normOut, &invRmsOut, &rows, &d, &eps};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)rows, 1, 1, block, 1, 1, sharedBytes, args, err);
}

static int eosFastLaunchRMSNormBwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t gradOut, uint64_t x, uint64_t weight, uint64_t invRms, uint64_t gradIn, uint64_t gradWeight, int rows, int d, char** err) {
	unsigned int block = d <= 64 ? 64 : (d <= 128 ? 128 : 256);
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

static int eosFastLaunchFlashAttnFwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t q, uint64_t k, uint64_t v, uint64_t out, uint64_t lse, uint64_t seqLens, uint64_t docIDs, int b, int t, int numQHeads, int numKVHeads, int headDim, float scale, int causal, int windowSize, char** err) {
	unsigned int gx = (unsigned int)((t + 7) / 8);
	unsigned int gy = (unsigned int)numQHeads;
	unsigned int gz = (unsigned int)b;
	unsigned int sharedBytes = (unsigned int)(2 * 32 * (headDim + 1) * (int)sizeof(float));
	void* args[] = {&q, &k, &v, &out, &lse, &seqLens, &docIDs, &b, &t, &numQHeads, &numKVHeads, &headDim, &scale, &causal, &windowSize};
	return eosFastLaunchKernel(rt, stream, fn, gx, gy, gz, 256, 1, 1, sharedBytes, args, err);
}

static int eosFastLaunchFlashAttnFwdTC(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t q, uint64_t k, uint64_t v, uint64_t out, uint64_t lse, uint64_t seqLens, uint64_t docIDs, int b, int t, int numQHeads, int numKVHeads, int headDim, float scale, int causal, int windowSize, char** err) {
	unsigned int gx = (unsigned int)((t + 63) / 64);
	unsigned int gy = (unsigned int)numQHeads;
	unsigned int gz = (unsigned int)b;
	unsigned int dStride = (unsigned int)(headDim + 8);
	unsigned int sharedBytes = (unsigned int)((32 * dStride + (unsigned int)headDim * 40) * 2 + 32 * 4);
	void* args[] = {&q, &k, &v, &out, &lse, &seqLens, &docIDs, &b, &t, &numQHeads, &numKVHeads, &headDim, &scale, &causal, &windowSize};
	return eosFastLaunchKernel(rt, stream, fn, gx, gy, gz, 128, 1, 1, sharedBytes, args, err);
}

static int eosFastLaunchFlashAttnBwdPrep(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t dOut, uint64_t out, uint64_t dRow, int b, int t, int numQHeads, int headDim, char** err) {
	unsigned int totalRows = (unsigned int)(b * t * numQHeads);
	void* args[] = {&dOut, &out, &dRow, &b, &t, &numQHeads, &headDim};
	return eosFastLaunchKernel(rt, stream, fn, totalRows, 1, 1, 32, 1, 1, 0, args, err);
}

static int eosFastLaunchFlashAttnBwd(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t q, uint64_t k, uint64_t v, uint64_t dOut, uint64_t lse, uint64_t dRow, uint64_t dQ, uint64_t dK, uint64_t dV, uint64_t seqLens, uint64_t docIDs, int b, int t, int numQHeads, int numKVHeads, int headDim, float scale, int causal, int windowSize, char** err) {
	unsigned int gx = (unsigned int)((t + 7) / 8);
	unsigned int gy = (unsigned int)numQHeads;
	unsigned int gz = (unsigned int)b;
	unsigned int sharedBytes = (unsigned int)((3 * 16 * (headDim + 1) + 32) * (int)sizeof(float));
	void* args[] = {&q, &k, &v, &dOut, &lse, &dRow, &dQ, &dK, &dV, &seqLens, &docIDs, &b, &t, &numQHeads, &numKVHeads, &headDim, &scale, &causal, &windowSize};
	return eosFastLaunchKernel(rt, stream, fn, gx, gy, gz, 256, 1, 1, sharedBytes, args, err);
}

static int eosFastLaunchFlashAttnBwdTC(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t q, uint64_t k, uint64_t v, uint64_t dOut, uint64_t lse, uint64_t dRow, uint64_t dQ, uint64_t dK, uint64_t dV, uint64_t seqLens, uint64_t docIDs, int b, int t, int numQHeads, int numKVHeads, int headDim, float scale, int causal, int windowSize, char** err) {
	unsigned int gx = (unsigned int)((t + 63) / 64);
	unsigned int gy = (unsigned int)numKVHeads;
	unsigned int gz = (unsigned int)b;
	unsigned int dStride = (unsigned int)(headDim + 8);
	unsigned int bf16Elems = (unsigned int)headDim * 72 + 2 * 32 * dStride + 2 * (unsigned int)headDim * 40 + 32 * 72;
	unsigned int sharedBytes = bf16Elems * 2 + 3 * 32 * 4;
	void* args[] = {&q, &k, &v, &dOut, &lse, &dRow, &dQ, &dK, &dV, &seqLens, &docIDs, &b, &t, &numQHeads, &numKVHeads, &headDim, &scale, &causal, &windowSize};
	return eosFastLaunchKernel(rt, stream, fn, gx, gy, gz, 128, 1, 1, sharedBytes, args, err);
}

static int eosFastLaunchCEChunkStats(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t chunkLogits, uint64_t targets, uint64_t rowMax, uint64_t rowSumExp, uint64_t targetLogit, uint64_t validCount, int n, int vStart, int vc, int vocabSize, float softcap, int isFirstChunk, char** err) {
	void* args[] = {&chunkLogits, &targets, &rowMax, &rowSumExp, &targetLogit, &validCount, &n, &vStart, &vc, &vocabSize, &softcap, &isFirstChunk};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)n, 1, 1, 128, 1, 1, 0, args, err);
}

static int eosFastLaunchCEChunkGrad(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t chunkLogits, uint64_t targets, uint64_t rowMax, uint64_t rowSumExp, uint64_t targetLogit, uint64_t validCount, uint64_t lossSum, int n, int vStart, int vc, int vocabSize, float softcap, int isFirstChunk, char** err) {
	void* args[] = {&chunkLogits, &targets, &rowMax, &rowSumExp, &targetLogit, &validCount, &lossSum, &n, &vStart, &vc, &vocabSize, &softcap, &isFirstChunk};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)n, 1, 1, 128, 1, 1, 0, args, err);
}

static int eosFastLaunchCEChunkDistillGrad(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t chunkLogits, uint64_t targets, uint64_t teacherIDs, uint64_t teacherProbs, uint64_t rowMax, uint64_t rowSumExp, uint64_t targetLogit, uint64_t validCount, uint64_t lossSum, int n, int vStart, int vc, int vocabSize, int topK, float distillAlpha, float softcap, int isFirstChunk, char** err) {
	void* args[] = {&chunkLogits, &targets, &teacherIDs, &teacherProbs, &rowMax, &rowSumExp, &targetLogit, &validCount, &lossSum, &n, &vStart, &vc, &vocabSize, &topK, &distillAlpha, &softcap, &isFirstChunk};
	return eosFastLaunchKernel(rt, stream, fn, (unsigned int)n, 1, 1, 128, 1, 1, 0, args, err);
}

static int eosFastLaunchCEEvalLoss(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t targets, uint64_t rowMax, uint64_t rowSumExp, uint64_t targetLogit, uint64_t validCount, uint64_t lossSum, int n, int vocabSize, char** err) {
	unsigned int grid = (unsigned int)((n + 255) / 256);
	if (grid == 0) grid = 1;
	void* args[] = {&targets, &rowMax, &rowSumExp, &targetLogit, &validCount, &lossSum, &n, &vocabSize};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
}

static int eosFastLaunchQATFakeQuantQ4(EosCudaRuntime* rt, uint64_t stream, CUfunction fn, uint64_t masterParams, uint64_t outParams, int totalElems, int groupSize, char** err) {
	int groups = (totalElems + groupSize - 1) / groupSize;
	if (groups <= 0) return 0;
	unsigned int grid = (unsigned int)((groups + 7) / 8);
	void* args[] = {&masterParams, &outParams, &totalElems, &groupSize};
	return eosFastLaunchKernel(rt, stream, fn, grid, 1, 1, 256, 1, 1, 0, args, err);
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
	"math"
	"os"
	"strings"
	"unsafe"

	"m31labs.dev/eos/internal/kudamap"
	"m31labs.dev/eos/internal/nvrtcguard"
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

template<typename T> __device__ __forceinline__ float store_round_f32(T* p, int idx, float v);
template<> __device__ __forceinline__ float store_round_f32<float>(float* p, int idx, float v) {
    p[idx] = v;
    return v;
}
template<> __device__ __forceinline__ float store_round_f32<eos_bf16>(eos_bf16* p, int idx, float v) {
    eos_bf16 h = f32_to_bf16(v);
    p[idx] = h;
    return bf16_to_f32(h);
}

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
__device__ __forceinline__ void dequant_q4_impl(const unsigned char* q4, const float* scales, T* out, int rows, int cols, int groupSize) {
    int total = rows * cols;
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total) return;
    int r = idx / cols;
    int c = idx - r * cols;
    int bytesPerRow = (cols + 1) >> 1;
    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    unsigned char packed = q4[r * bytesPerRow + (c >> 1)];
    int nibble = ((c & 1) == 0) ? (int)(packed & 0x0f) : (int)((packed >> 4) & 0x0f);
    float s = scales[r * groupsPerRow + (c / groupSize)];
    store_f32(out, idx, (float)(nibble - 8) * s);
}

extern "C" __global__ void eos_fast_dequant_q4_f32(const unsigned char* q4, const float* scales, float* out, int rows, int cols, int groupSize) {
    dequant_q4_impl(q4, scales, out, rows, cols, groupSize);
}
extern "C" __global__ void eos_fast_dequant_q4_bf16(const unsigned char* q4, const float* scales, eos_bf16* out, int rows, int cols, int groupSize) {
    dequant_q4_impl(q4, scales, out, rows, cols, groupSize);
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
__device__ __forceinline__ void embed_gather_q4_impl(const int* tokens, const unsigned char* q4, const float* scales, T* out, int totalTokens, int D, int vocabSize, int groupSize) {
    int row = (int)blockIdx.x;
    if (row >= totalTokens) return;
    int tok = tokens[row];
    int outBase = row * D;
    if (tok >= 0 && tok < vocabSize) {
        int bytesPerRow = (D + 1) >> 1;
        int groupsPerRow = (D + groupSize - 1) / groupSize;
        int q4RowBase = tok * bytesPerRow;
        int scaleRowBase = tok * groupsPerRow;
        for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
            unsigned char packed = q4[q4RowBase + (d >> 1)];
            int nibble = ((d & 1) == 0) ? (int)(packed & 0x0f) : (int)((packed >> 4) & 0x0f);
            float s = scales[scaleRowBase + (d / groupSize)];
            store_f32(out, outBase + d, (float)(nibble - 8) * s);
        }
    } else {
        for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
            store_f32(out, outBase + d, 0.0f);
        }
    }
}

extern "C" __global__ void eos_fast_embed_gather_q4_f32(const int* tokens, const unsigned char* q4, const float* scales, float* out, int totalTokens, int D, int vocabSize, int groupSize) {
    embed_gather_q4_impl(tokens, q4, scales, out, totalTokens, D, vocabSize, groupSize);
}
extern "C" __global__ void eos_fast_embed_gather_q4_bf16(const int* tokens, const unsigned char* q4, const float* scales, eos_bf16* out, int totalTokens, int D, int vocabSize, int groupSize) {
    embed_gather_q4_impl(tokens, q4, scales, out, totalTokens, D, vocabSize, groupSize);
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
__device__ __forceinline__ void residual_rmsnorm_fwd_impl(const T* x, const T* residual, const T* weight, T* resOut, T* normOut, float* invRmsOut, int rows, int D, float eps) {
    extern __shared__ float sRow[];
    int row = (int)blockIdx.x;
    if (row >= rows) return;
    int base = row * D;
    const int useSmem = (D <= 4096);
    float sumSq = 0.0f;
    for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
        float s = load_f32(x, base + d) + load_f32(residual, base + d);
        float v = store_round_f32(resOut, base + d, s);
        sumSq += v * v;
        if (useSmem) {
            sRow[d] = v;
        }
    }
    float totalSq = block_reduce_sum(sumSq);
    float invRms = rsqrtf(totalSq / (float)D + eps);
    if (threadIdx.x == 0 && invRmsOut != NULL) {
        invRmsOut[row] = invRms;
    }
    for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
        float v = useSmem ? sRow[d] : load_f32(resOut, base + d);
        float w = (weight != NULL) ? load_f32(weight, d) : 1.0f;
        store_f32(normOut, base + d, (v * invRms) * w);
    }
}

extern "C" __global__ void eos_fast_residual_rmsnorm_fwd_f32(const float* x, const float* residual, const float* weight, float* resOut, float* normOut, float* invRmsOut, int rows, int D, float eps) {
    residual_rmsnorm_fwd_impl(x, residual, weight, resOut, normOut, invRmsOut, rows, D, eps);
}
extern "C" __global__ void eos_fast_residual_rmsnorm_fwd_bf16(const eos_bf16* x, const eos_bf16* residual, const eos_bf16* weight, eos_bf16* resOut, eos_bf16* normOut, float* invRmsOut, int rows, int D, float eps) {
    residual_rmsnorm_fwd_impl(x, residual, weight, resOut, normOut, invRmsOut, rows, D, eps);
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

// A packed document may recur in disjoint spans. Only skip a tile if the
// fixed side has one ID and a block-wide vote proves no valid lane matches.
// Every branch surrounding a barrier here is uniform across the CTA.
__device__ __forceinline__ bool flash_single_doc(
    const int* docs, int start, int count, int validLen, int* doc) {
    if (docs == NULL || start >= validLen) return false;
    *doc = docs[start];
    int t = (int)threadIdx.x;
    return !__syncthreads_or(t < count && start + t < validLen && docs[start + t] != *doc);
}

__device__ __forceinline__ bool flash_disjoint_docs(
    const int* docs, int start, int count, int doc) {
    if (docs[start] == doc) return false;
    int t = (int)threadIdx.x;
    return !__syncthreads_or(t < count && docs[start + t] == doc);
}

template<typename ScalarT>
__device__ __forceinline__ void flash_attn_fwd_impl(
    const ScalarT* Q,
    const ScalarT* K,
    const ScalarT* V,
    ScalarT* Out,
    float* LSE,
    const int* seqLens,
    const int* docIDs,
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
    const int* batchDocs = docIDs != NULL ? docIDs + b * T : NULL;
    int blockDoc = 0;
    bool singleDoc = flash_single_doc(batchDocs, qBlockStart, 8, validLen, &blockDoc);

    int qPos = qBlockStart + warpId;
    int qDoc = (docIDs != NULL && qPos < validLen) ? docIDs[b * T + qPos] : 0;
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
        if (singleDoc && flash_disjoint_docs(batchDocs, kStart, tileK, blockDoc)) continue;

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
                    if (inWin && docIDs != NULL) {
                        inWin = (docIDs[b * T + kPos] == qDoc);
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

extern "C" __global__ void eos_fast_flash_attn_fwd_f32(const float* Q, const float* K, const float* V, float* Out, float* LSE, const int* seqLens, const int* docIDs, int B, int T, int numQHeads, int numKVHeads, int headDim, float scale, int causal, int windowSize) {
    flash_attn_fwd_impl(Q, K, V, Out, LSE, seqLens, docIDs, B, T, numQHeads, numKVHeads, headDim, scale, causal, windowSize);
}
extern "C" __global__ void eos_fast_flash_attn_fwd_bf16(const eos_bf16* Q, const eos_bf16* K, const eos_bf16* V, eos_bf16* Out, float* LSE, const int* seqLens, const int* docIDs, int B, int T, int numQHeads, int numKVHeads, int headDim, float scale, int causal, int windowSize) {
    flash_attn_fwd_impl(Q, K, V, Out, LSE, seqLens, docIDs, B, T, numQHeads, numKVHeads, headDim, scale, causal, windowSize);
}

// BF16 Tensor Core FlashAttention-2 Forward (sm_80+ mma.sync.m16n8k16, Br=64, Bc=32, headDim<=128, headDim%16==0)
__device__ __forceinline__ unsigned int pack_bf16x2(eos_bf16 lo, eos_bf16 hi) {
    return ((unsigned int)lo) | (((unsigned int)hi) << 16);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4],
    const unsigned int a[4],
    const unsigned int b[2],
    const float c[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
#endif
}

__device__ __forceinline__ bool attn_in_window(int qPos, int kPos, int qDoc, int kDoc, int hasDoc, int causal, int windowSize) {
    bool inWin = true;
    if (causal) {
        inWin = (kPos <= qPos) && (windowSize <= 0 || kPos >= qPos - windowSize + 1);
    } else if (windowSize > 0) {
        int halfW = windowSize >> 1;
        inWin = (kPos >= qPos - halfW) && (kPos <= qPos + halfW);
    }
    if (inWin && hasDoc) {
        inWin = (qDoc == kDoc);
    }
    return inWin;
}

extern "C" __global__ void eos_fast_flash_attn_fwd_tc_bf16(
    const eos_bf16* Q,
    const eos_bf16* K,
    const eos_bf16* V,
    eos_bf16* Out,
    float* LSE,
    const int* seqLens,
    const int* docIDs,
    int B,
    int T,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float scale,
    int causal,
    int windowSize
) {
    // 4 warps = 128 threads. Br = 64 (16 Q rows/warp), Bc = 32.
    extern __shared__ unsigned char smemRaw[];
    int dStride = headDim + 8;
    int vStride = 40;
    eos_bf16* K_tile = (eos_bf16*)smemRaw;                          // [32, dStride]
    eos_bf16* V_T = K_tile + 32 * dStride;                          // [headDim, 40]
    int* docK_tile = (int*)(V_T + headDim * vStride);               // [32]

    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;      // 0..7
    int tLane = lane & 3;   // 0..3

    int qBlockStart = (int)blockIdx.x * 64;
    int qWarpStart = qBlockStart + warpId * 16;
    int h = (int)blockIdx.y;
    int b = (int)blockIdx.z;

    int groupSize = numQHeads / numKVHeads;
    int kvHead = h / groupSize;
    int validLen = (seqLens != NULL) ? seqLens[b] : T;
    if (validLen > T) validLen = T;
    if (validLen < 0) validLen = 0;
    const int* batchDocs = docIDs != NULL ? docIDs + b * T : NULL;
    int blockDoc = 0;
    bool singleDoc = flash_single_doc(batchDocs, qBlockStart, 64, validLen, &blockDoc);

    int dTiles16 = headDim >> 4; // <= 8
    int dCols8 = headDim >> 3;   // <= 16
    int hasDoc = (docIDs != NULL) ? 1 : 0;

    int qPos0 = qWarpStart + g;
    int qPos1 = qWarpStart + g + 8;
    int qDoc0 = (hasDoc && qPos0 < validLen) ? docIDs[b * T + qPos0] : 0;
    int qDoc1 = (hasDoc && qPos1 < validLen) ? docIDs[b * T + qPos1] : 0;

    unsigned int qFrag[8][4];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        qFrag[kt][0] = 0u;
        qFrag[kt][1] = 0u;
        qFrag[kt][2] = 0u;
        qFrag[kt][3] = 0u;
    }
    for (int kt = 0; kt < dTiles16; ++kt) {
        int d0 = kt * 16 + tLane * 2;
        int d1 = d0 + 8;
        if (qPos0 < validLen) {
            int qBase0 = ((b * T + qPos0) * numQHeads + h) * headDim;
            qFrag[kt][0] = pack_bf16x2(Q[qBase0 + d0], Q[qBase0 + d0 + 1]);
            qFrag[kt][2] = pack_bf16x2(Q[qBase0 + d1], Q[qBase0 + d1 + 1]);
        }
        if (qPos1 < validLen) {
            int qBase1 = ((b * T + qPos1) * numQHeads + h) * headDim;
            qFrag[kt][1] = pack_bf16x2(Q[qBase1 + d0], Q[qBase1 + d0 + 1]);
            qFrag[kt][3] = pack_bf16x2(Q[qBase1 + d1], Q[qBase1 + d1 + 1]);
        }
    }

    float oReg[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        oReg[dt][0] = 0.0f;
        oReg[dt][1] = 0.0f;
        oReg[dt][2] = 0.0f;
        oReg[dt][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    int minK = 0;
    int maxK = 0;
    if (qBlockStart < validLen) {
        int blockEndQ = qBlockStart + 63;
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

    int totalTileElems = 32 * headDim;
    for (int kStart = minK; kStart < maxK; kStart += 32) {
        int tileK = maxK - kStart;
        if (tileK > 32) tileK = 32;
        if (singleDoc && flash_disjoint_docs(batchDocs, kStart, tileK, blockDoc)) continue;

        for (int idx = tid; idx < totalTileElems; idx += 128) {
            int kr = idx / headDim;
            int kd = idx % headDim;
            eos_bf16 kv = 0;
            eos_bf16 vv = 0;
            if (kr < tileK) {
                int kPos = kStart + kr;
                int kvBase = ((b * T + kPos) * numKVHeads + kvHead) * headDim;
                kv = K[kvBase + kd];
                vv = V[kvBase + kd];
            }
            K_tile[kr * dStride + kd] = kv;
            V_T[kd * vStride + kr] = vv;
        }
        if (hasDoc && tid < 32) {
            docK_tile[tid] = (tid < tileK) ? docIDs[b * T + kStart + tid] : -1;
        }
        __syncthreads();

        if (qWarpStart < validLen) {
            float sReg[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sReg[nt][0] = 0.0f;
                sReg[nt][1] = 0.0f;
                sReg[nt][2] = 0.0f;
                sReg[nt][3] = 0.0f;
                int kRow = nt * 8 + g;
                const eos_bf16* kPtr = K_tile + kRow * dStride;
                for (int kt = 0; kt < dTiles16; ++kt) {
                    int d0 = kt * 16 + tLane * 2;
                    int d1 = d0 + 8;
                    unsigned int bFrag[2];
                    bFrag[0] = pack_bf16x2(kPtr[d0], kPtr[d0 + 1]);
                    bFrag[1] = pack_bf16x2(kPtr[d1], kPtr[d1 + 1]);
                    mma_m16n8k16_bf16(sReg[nt], qFrag[kt], bFrag, sReg[nt]);
                }
            }

            float rowMax0 = -1e30f;
            float rowMax1 = -1e30f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int kc0 = nt * 8 + tLane * 2;
                int kc1 = kc0 + 1;
                int kPos0 = kStart + kc0;
                int kPos1 = kStart + kc1;
                int kDoc0 = (hasDoc && kc0 < tileK) ? docK_tile[kc0] : 0;
                int kDoc1 = (hasDoc && kc1 < tileK) ? docK_tile[kc1] : 0;

                bool ok00 = (qPos0 < validLen) && (kc0 < tileK) && attn_in_window(qPos0, kPos0, qDoc0, kDoc0, hasDoc, causal, windowSize);
                bool ok01 = (qPos0 < validLen) && (kc1 < tileK) && attn_in_window(qPos0, kPos1, qDoc0, kDoc1, hasDoc, causal, windowSize);
                bool ok10 = (qPos1 < validLen) && (kc0 < tileK) && attn_in_window(qPos1, kPos0, qDoc1, kDoc0, hasDoc, causal, windowSize);
                bool ok11 = (qPos1 < validLen) && (kc1 < tileK) && attn_in_window(qPos1, kPos1, qDoc1, kDoc1, hasDoc, causal, windowSize);

                sReg[nt][0] = ok00 ? (sReg[nt][0] * scale) : -1e30f;
                sReg[nt][1] = ok01 ? (sReg[nt][1] * scale) : -1e30f;
                sReg[nt][2] = ok10 ? (sReg[nt][2] * scale) : -1e30f;
                sReg[nt][3] = ok11 ? (sReg[nt][3] * scale) : -1e30f;

                rowMax0 = fmaxf(rowMax0, fmaxf(sReg[nt][0], sReg[nt][1]));
                rowMax1 = fmaxf(rowMax1, fmaxf(sReg[nt][2], sReg[nt][3]));
            }
            // Reduce across the 4 threads sharing groupID g (lanes 4*g + 0..3).
            rowMax0 = fmaxf(rowMax0, __shfl_xor_sync(0xFFFFFFFFu, rowMax0, 1));
            rowMax0 = fmaxf(rowMax0, __shfl_xor_sync(0xFFFFFFFFu, rowMax0, 2));
            rowMax1 = fmaxf(rowMax1, __shfl_xor_sync(0xFFFFFFFFu, rowMax1, 1));
            rowMax1 = fmaxf(rowMax1, __shfl_xor_sync(0xFFFFFFFFu, rowMax1, 2));

            bool any0 = (rowMax0 > -1e29f);
            bool any1 = (rowMax1 > -1e29f);
            float mNew0 = any0 ? fmaxf(m0, rowMax0) : m0;
            float mNew1 = any1 ? fmaxf(m1, rowMax1) : m1;
            float alpha0 = (any0 && l0 > 0.0f) ? expf(m0 - mNew0) : (any0 ? 0.0f : 1.0f);
            float alpha1 = (any1 && l1 > 0.0f) ? expf(m1 - mNew1) : (any1 ? 0.0f : 1.0f);

            float sum0 = 0.0f;
            float sum1 = 0.0f;
            eos_bf16 pHalf[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float p00 = (any0 && sReg[nt][0] > -1e29f) ? expf(sReg[nt][0] - mNew0) : 0.0f;
                float p01 = (any0 && sReg[nt][1] > -1e29f) ? expf(sReg[nt][1] - mNew0) : 0.0f;
                float p10 = (any1 && sReg[nt][2] > -1e29f) ? expf(sReg[nt][2] - mNew1) : 0.0f;
                float p11 = (any1 && sReg[nt][3] > -1e29f) ? expf(sReg[nt][3] - mNew1) : 0.0f;
                sum0 += p00 + p01;
                sum1 += p10 + p11;
                pHalf[nt][0] = f32_to_bf16(p00);
                pHalf[nt][1] = f32_to_bf16(p01);
                pHalf[nt][2] = f32_to_bf16(p10);
                pHalf[nt][3] = f32_to_bf16(p11);
            }
            sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1);
            sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
            sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1);
            sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);

            if (__any_sync(0xFFFFFFFFu, any0 || any1)) {
                for (int dt = 0; dt < dCols8; ++dt) {
                    oReg[dt][0] *= alpha0;
                    oReg[dt][1] *= alpha0;
                    oReg[dt][2] *= alpha1;
                    oReg[dt][3] *= alpha1;
                }
                unsigned int pFrag[2][4];
                pFrag[0][0] = pack_bf16x2(pHalf[0][0], pHalf[0][1]);
                pFrag[0][1] = pack_bf16x2(pHalf[0][2], pHalf[0][3]);
                pFrag[0][2] = pack_bf16x2(pHalf[1][0], pHalf[1][1]);
                pFrag[0][3] = pack_bf16x2(pHalf[1][2], pHalf[1][3]);
                pFrag[1][0] = pack_bf16x2(pHalf[2][0], pHalf[2][1]);
                pFrag[1][1] = pack_bf16x2(pHalf[2][2], pHalf[2][3]);
                pFrag[1][2] = pack_bf16x2(pHalf[3][0], pHalf[3][1]);
                pFrag[1][3] = pack_bf16x2(pHalf[3][2], pHalf[3][3]);

                for (int dt = 0; dt < dCols8; ++dt) {
                    int dRow = dt * 8 + g;
                    const eos_bf16* vPtr = V_T + dRow * vStride;
                    unsigned int b0[2];
                    b0[0] = pack_bf16x2(vPtr[tLane * 2], vPtr[tLane * 2 + 1]);
                    b0[1] = pack_bf16x2(vPtr[tLane * 2 + 8], vPtr[tLane * 2 + 9]);
                    mma_m16n8k16_bf16(oReg[dt], pFrag[0], b0, oReg[dt]);

                    unsigned int b1[2];
                    b1[0] = pack_bf16x2(vPtr[16 + tLane * 2], vPtr[16 + tLane * 2 + 1]);
                    b1[1] = pack_bf16x2(vPtr[16 + tLane * 2 + 8], vPtr[16 + tLane * 2 + 9]);
                    mma_m16n8k16_bf16(oReg[dt], pFrag[1], b1, oReg[dt]);
                }
            }
            if (any0) {
                m0 = mNew0;
                l0 = l0 * alpha0 + sum0;
            }
            if (any1) {
                m1 = mNew1;
                l1 = l1 * alpha1 + sum1;
            }
        }
        __syncthreads();
    }

    if (qPos0 < T) {
        int outBase0 = ((b * T + qPos0) * numQHeads + h) * headDim;
        float invL0 = (l0 > 0.0f && qPos0 < validLen) ? (1.0f / l0) : 0.0f;
        for (int dt = 0; dt < dCols8; ++dt) {
            int dc = dt * 8 + tLane * 2;
            Out[outBase0 + dc] = f32_to_bf16(oReg[dt][0] * invL0);
            Out[outBase0 + dc + 1] = f32_to_bf16(oReg[dt][1] * invL0);
        }
        if (tLane == 0 && LSE != NULL) {
            LSE[(b * numQHeads + h) * T + qPos0] = (l0 > 0.0f && qPos0 < validLen) ? (m0 + logf(l0)) : -1e30f;
        }
    }
    if (qPos1 < T) {
        int outBase1 = ((b * T + qPos1) * numQHeads + h) * headDim;
        float invL1 = (l1 > 0.0f && qPos1 < validLen) ? (1.0f / l1) : 0.0f;
        for (int dt = 0; dt < dCols8; ++dt) {
            int dc = dt * 8 + tLane * 2;
            Out[outBase1 + dc] = f32_to_bf16(oReg[dt][2] * invL1);
            Out[outBase1 + dc + 1] = f32_to_bf16(oReg[dt][3] * invL1);
        }
        if (tLane == 0 && LSE != NULL) {
            LSE[(b * numQHeads + h) * T + qPos1] = (l1 > 0.0f && qPos1 < validLen) ? (m1 + logf(l1)) : -1e30f;
        }
    }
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
    const int* docIDs,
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
    const int* batchDocs = docIDs != NULL ? docIDs + b * T : NULL;
    int blockDoc = 0;
    bool singleDoc = flash_single_doc(batchDocs, kBlockStart, 8, validLen, &blockDoc);

    int kPos = kBlockStart + warpId;
    int kDoc = (docIDs != NULL && kPos < validLen) ? docIDs[b * T + kPos] : 0;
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
        if (singleDoc && flash_disjoint_docs(batchDocs, qStart, tileQ, blockDoc)) continue;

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
            if (inWin && docIDs != NULL) {
                inWin = (docIDs[b * T + qPos] == kDoc);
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

extern "C" __global__ void eos_fast_flash_attn_bwd_f32(const float* Q, const float* K, const float* V, const float* dOut, const float* LSE, const float* D_row, float* dQ, float* dK, float* dV, const int* seqLens, const int* docIDs, int B, int T, int numQHeads, int numKVHeads, int headDim, float scale, int causal, int windowSize) {
    flash_attn_bwd_impl(Q, K, V, dOut, LSE, D_row, dQ, dK, dV, seqLens, docIDs, B, T, numQHeads, numKVHeads, headDim, scale, causal, windowSize);
}
extern "C" __global__ void eos_fast_flash_attn_bwd_bf16(const eos_bf16* Q, const eos_bf16* K, const eos_bf16* V, const eos_bf16* dOut, const float* LSE, const float* D_row, float* dQ, float* dK, float* dV, const int* seqLens, const int* docIDs, int B, int T, int numQHeads, int numKVHeads, int headDim, float scale, int causal, int windowSize) {
    flash_attn_bwd_impl(Q, K, V, dOut, LSE, D_row, dQ, dK, dV, seqLens, docIDs, B, T, numQHeads, numKVHeads, headDim, scale, causal, windowSize);
}

// BF16 Tensor Core FlashAttention-2 Backward (sm_80+, KV-head-grouped: zero global dK/dV atomics!)
extern "C" __global__ void eos_fast_flash_attn_bwd_tc_bf16(
    const eos_bf16* Q,
    const eos_bf16* K,
    const eos_bf16* V,
    const eos_bf16* dOut,
    const float* LSE,
    const float* D_row,
    float* dQ,
    float* dK,
    float* dV,
    const int* seqLens,
    const int* docIDs,
    int B,
    int T,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float scale,
    int causal,
    int windowSize
) {
    // 4 warps = 128 threads. Bc = 64 (16 K/V rows/warp), Br = 32 Q rows.
    extern __shared__ unsigned char smemRaw[];
    int dStride = headDim + 8;
    int qTStride = 40;
    int kTStride = 72;

    eos_bf16* K_T = (eos_bf16*)smemRaw;                         // [headDim, 72]
    eos_bf16* Q_tile = K_T + headDim * kTStride;                // [32, dStride]
    eos_bf16* dO_tile = Q_tile + 32 * dStride;                  // [32, dStride]
    eos_bf16* Q_T = dO_tile + 32 * dStride;                     // [headDim, 40]
    eos_bf16* dO_T = Q_T + headDim * qTStride;                  // [headDim, 40]
    eos_bf16* dS_tile = dO_T + headDim * qTStride;              // [32, 72]
    float* LSE_tile = (float*)(dS_tile + 32 * kTStride);        // [32]
    float* D_tile = LSE_tile + 32;                              // [32]
    int* docQ_tile = (int*)(D_tile + 32);                       // [32]

    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int tLane = lane & 3;

    int kBlockStart = (int)blockIdx.x * 64;
    int kWarpStart = kBlockStart + warpId * 16;
    int kvHead = (int)blockIdx.y;
    int b = (int)blockIdx.z;

    int groupSize = numQHeads / numKVHeads;
    int validLen = (seqLens != NULL) ? seqLens[b] : T;
    if (validLen > T) validLen = T;
    if (validLen < 0) validLen = 0;
    const int* batchDocs = docIDs != NULL ? docIDs + b * T : NULL;
    int blockDoc = 0;
    bool singleDoc = flash_single_doc(batchDocs, kBlockStart, 64, validLen, &blockDoc);

    int dTiles16 = headDim >> 4;
    int dCols8 = headDim >> 3;
    int hasDoc = (docIDs != NULL) ? 1 : 0;

    int kPos0 = kWarpStart + g;
    int kPos1 = kWarpStart + g + 8;
    int kDoc0 = (hasDoc && kPos0 < validLen) ? docIDs[b * T + kPos0] : 0;
    int kDoc1 = (hasDoc && kPos1 < validLen) ? docIDs[b * T + kPos1] : 0;

    // Load K_T[headDim, 64] once into shared memory for dQ = dS @ K.
    int totalKBlockElems = 64 * headDim;
    for (int idx = tid; idx < totalKBlockElems; idx += 128) {
        int kr = idx / headDim;
        int kd = idx % headDim;
        int kp = kBlockStart + kr;
        eos_bf16 kv = 0;
        if (kp < validLen) {
            kv = K[((b * T + kp) * numKVHeads + kvHead) * headDim + kd];
        }
        K_T[kd * kTStride + kr] = kv;
    }

    // Load K and V fragments for this warp's 16 K/V rows into registers.
    unsigned int kFrag[8][4];
    unsigned int vFrag[8][4];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        kFrag[kt][0] = kFrag[kt][1] = kFrag[kt][2] = kFrag[kt][3] = 0u;
        vFrag[kt][0] = vFrag[kt][1] = vFrag[kt][2] = vFrag[kt][3] = 0u;
    }
    for (int kt = 0; kt < dTiles16; ++kt) {
        int d0 = kt * 16 + tLane * 2;
        int d1 = d0 + 8;
        if (kPos0 < validLen) {
            int kvBase0 = ((b * T + kPos0) * numKVHeads + kvHead) * headDim;
            kFrag[kt][0] = pack_bf16x2(K[kvBase0 + d0], K[kvBase0 + d0 + 1]);
            kFrag[kt][2] = pack_bf16x2(K[kvBase0 + d1], K[kvBase0 + d1 + 1]);
            vFrag[kt][0] = pack_bf16x2(V[kvBase0 + d0], V[kvBase0 + d0 + 1]);
            vFrag[kt][2] = pack_bf16x2(V[kvBase0 + d1], V[kvBase0 + d1 + 1]);
        }
        if (kPos1 < validLen) {
            int kvBase1 = ((b * T + kPos1) * numKVHeads + kvHead) * headDim;
            kFrag[kt][1] = pack_bf16x2(K[kvBase1 + d0], K[kvBase1 + d0 + 1]);
            kFrag[kt][3] = pack_bf16x2(K[kvBase1 + d1], K[kvBase1 + d1 + 1]);
            vFrag[kt][1] = pack_bf16x2(V[kvBase1 + d0], V[kvBase1 + d0 + 1]);
            vFrag[kt][3] = pack_bf16x2(V[kvBase1 + d1], V[kvBase1 + d1 + 1]);
        }
    }

    float dkReg[16][4];
    float dvReg[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        dkReg[dt][0] = dkReg[dt][1] = dkReg[dt][2] = dkReg[dt][3] = 0.0f;
        dvReg[dt][0] = dvReg[dt][1] = dvReg[dt][2] = dvReg[dt][3] = 0.0f;
    }

    int qStart0 = 0;
    int qEnd = 0;
    if (kBlockStart < validLen) {
        int kBlockEnd = kBlockStart + 63;
        if (kBlockEnd >= validLen) kBlockEnd = validLen - 1;
        qEnd = validLen;
        if (causal) {
            qStart0 = (kBlockStart / 32) * 32;
            if (windowSize > 0) {
                qEnd = kBlockEnd + windowSize;
                if (qEnd > validLen) qEnd = validLen;
            }
        } else if (windowSize > 0) {
            int halfW = windowSize >> 1;
            int qMin = kBlockStart - halfW;
            if (qMin < 0) qMin = 0;
            qStart0 = (qMin / 32) * 32;
            qEnd = kBlockEnd + halfW + 1;
            if (qEnd > validLen) qEnd = validLen;
        }
    }

    int totalQTileElems = 32 * headDim;
    int qHalf = warpId >> 1; // 0 -> qLocal 0..15, 1 -> qLocal 16..31
    int dHalf = warpId & 1;
    int dtBegin = dHalf * (dCols8 >> 1);
    int dtEnd = dtBegin + (dCols8 >> 1);
    int kLocal0 = warpId * 16 + g;
    int kLocal1 = warpId * 16 + g + 8;

    for (int gh = 0; gh < groupSize; ++gh) {
        int h = kvHead * groupSize + gh;
        for (int qStart = qStart0; qStart < qEnd; qStart += 32) {
            int tileQ = qEnd - qStart;
            if (tileQ > 32) tileQ = 32;
            if (singleDoc && flash_disjoint_docs(batchDocs, qStart, tileQ, blockDoc)) continue;

            for (int idx = tid; idx < totalQTileElems; idx += 128) {
                int qr = idx / headDim;
                int qd = idx % headDim;
                eos_bf16 qv = 0;
                eos_bf16 dov = 0;
                if (qr < tileQ) {
                    int qPos = qStart + qr;
                    int qBase = ((b * T + qPos) * numQHeads + h) * headDim;
                    qv = Q[qBase + qd];
                    dov = dOut[qBase + qd];
                }
                Q_tile[qr * dStride + qd] = qv;
                dO_tile[qr * dStride + qd] = dov;
                Q_T[qd * qTStride + qr] = qv;
                dO_T[qd * qTStride + qr] = dov;
            }
            if (tid < 32) {
                if (tid < tileQ) {
                    int qPos = qStart + tid;
                    int statIdx = (b * numQHeads + h) * T + qPos;
                    LSE_tile[tid] = LSE[statIdx];
                    D_tile[tid] = D_row[statIdx];
                    docQ_tile[tid] = hasDoc ? docIDs[b * T + qPos] : 0;
                } else {
                    LSE_tile[tid] = -1e30f;
                    D_tile[tid] = 0.0f;
                    docQ_tile[tid] = -1;
                }
            }
            __syncthreads();

            // S^T = K @ Q^T and dP^T = V @ dO^T (16 K rows x 32 Q cols per warp)
            eos_bf16 pTHalf[4][4];
            eos_bf16 dsTHalf[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float st[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                int qRow = nt * 8 + g;
                const eos_bf16* qPtr = Q_tile + qRow * dStride;
                const eos_bf16* doPtr = dO_tile + qRow * dStride;
                for (int kt = 0; kt < dTiles16; ++kt) {
                    int d0 = kt * 16 + tLane * 2;
                    int d1 = d0 + 8;
                    unsigned int qB[2];
                    qB[0] = pack_bf16x2(qPtr[d0], qPtr[d0 + 1]);
                    qB[1] = pack_bf16x2(qPtr[d1], qPtr[d1 + 1]);
                    mma_m16n8k16_bf16(st, kFrag[kt], qB, st);

                    unsigned int doB[2];
                    doB[0] = pack_bf16x2(doPtr[d0], doPtr[d0 + 1]);
                    doB[1] = pack_bf16x2(doPtr[d1], doPtr[d1 + 1]);
                    mma_m16n8k16_bf16(dp, vFrag[kt], doB, dp);
                }

                int qc0 = nt * 8 + tLane * 2;
                int qc1 = qc0 + 1;
                int qp0 = qStart + qc0;
                int qp1 = qStart + qc1;
                float lse0 = LSE_tile[qc0];
                float lse1 = LSE_tile[qc1];
                float drow0 = D_tile[qc0];
                float drow1 = D_tile[qc1];
                int qDoc0 = docQ_tile[qc0];
                int qDoc1 = docQ_tile[qc1];

                bool ok00 = (kPos0 < validLen) && (qc0 < tileQ) && (lse0 > -1e29f) && attn_in_window(qp0, kPos0, qDoc0, kDoc0, hasDoc, causal, windowSize);
                bool ok01 = (kPos0 < validLen) && (qc1 < tileQ) && (lse1 > -1e29f) && attn_in_window(qp1, kPos0, qDoc1, kDoc0, hasDoc, causal, windowSize);
                bool ok10 = (kPos1 < validLen) && (qc0 < tileQ) && (lse0 > -1e29f) && attn_in_window(qp0, kPos1, qDoc0, kDoc1, hasDoc, causal, windowSize);
                bool ok11 = (kPos1 < validLen) && (qc1 < tileQ) && (lse1 > -1e29f) && attn_in_window(qp1, kPos1, qDoc1, kDoc1, hasDoc, causal, windowSize);

                float p00 = ok00 ? expf(st[0] * scale - lse0) : 0.0f;
                float p01 = ok01 ? expf(st[1] * scale - lse1) : 0.0f;
                float p10 = ok10 ? expf(st[2] * scale - lse0) : 0.0f;
                float p11 = ok11 ? expf(st[3] * scale - lse1) : 0.0f;

                float ds00 = ok00 ? (p00 * (dp[0] - drow0) * scale) : 0.0f;
                float ds01 = ok01 ? (p01 * (dp[1] - drow1) * scale) : 0.0f;
                float ds10 = ok10 ? (p10 * (dp[2] - drow0) * scale) : 0.0f;
                float ds11 = ok11 ? (p11 * (dp[3] - drow1) * scale) : 0.0f;

                pTHalf[nt][0] = f32_to_bf16(p00);
                pTHalf[nt][1] = f32_to_bf16(p01);
                pTHalf[nt][2] = f32_to_bf16(p10);
                pTHalf[nt][3] = f32_to_bf16(p11);

                eos_bf16 bds00 = f32_to_bf16(ds00);
                eos_bf16 bds01 = f32_to_bf16(ds01);
                eos_bf16 bds10 = f32_to_bf16(ds10);
                eos_bf16 bds11 = f32_to_bf16(ds11);
                dsTHalf[nt][0] = bds00;
                dsTHalf[nt][1] = bds01;
                dsTHalf[nt][2] = bds10;
                dsTHalf[nt][3] = bds11;

                // Store transposed dS[qLocal, kLocal] for dQ = dS @ K.
                dS_tile[qc0 * kTStride + kLocal0] = bds00;
                dS_tile[qc1 * kTStride + kLocal0] = bds01;
                dS_tile[qc0 * kTStride + kLocal1] = bds10;
                dS_tile[qc1 * kTStride + kLocal1] = bds11;
            }

            unsigned int pTFrag[2][4];
            unsigned int dsTFrag[2][4];
            pTFrag[0][0] = pack_bf16x2(pTHalf[0][0], pTHalf[0][1]);
            pTFrag[0][1] = pack_bf16x2(pTHalf[0][2], pTHalf[0][3]);
            pTFrag[0][2] = pack_bf16x2(pTHalf[1][0], pTHalf[1][1]);
            pTFrag[0][3] = pack_bf16x2(pTHalf[1][2], pTHalf[1][3]);
            pTFrag[1][0] = pack_bf16x2(pTHalf[2][0], pTHalf[2][1]);
            pTFrag[1][1] = pack_bf16x2(pTHalf[2][2], pTHalf[2][3]);
            pTFrag[1][2] = pack_bf16x2(pTHalf[3][0], pTHalf[3][1]);
            pTFrag[1][3] = pack_bf16x2(pTHalf[3][2], pTHalf[3][3]);

            dsTFrag[0][0] = pack_bf16x2(dsTHalf[0][0], dsTHalf[0][1]);
            dsTFrag[0][1] = pack_bf16x2(dsTHalf[0][2], dsTHalf[0][3]);
            dsTFrag[0][2] = pack_bf16x2(dsTHalf[1][0], dsTHalf[1][1]);
            dsTFrag[0][3] = pack_bf16x2(dsTHalf[1][2], dsTHalf[1][3]);
            dsTFrag[1][0] = pack_bf16x2(dsTHalf[2][0], dsTHalf[2][1]);
            dsTFrag[1][1] = pack_bf16x2(dsTHalf[2][2], dsTHalf[2][3]);
            dsTFrag[1][2] = pack_bf16x2(dsTHalf[3][0], dsTHalf[3][1]);
            dsTFrag[1][3] = pack_bf16x2(dsTHalf[3][2], dsTHalf[3][3]);

            for (int dt = 0; dt < dCols8; ++dt) {
                int dRow = dt * 8 + g;
                const eos_bf16* doTPtr = dO_T + dRow * qTStride;
                const eos_bf16* qTPtr = Q_T + dRow * qTStride;

                unsigned int doB0[2], doB1[2], qB0[2], qB1[2];
                doB0[0] = pack_bf16x2(doTPtr[tLane * 2], doTPtr[tLane * 2 + 1]);
                doB0[1] = pack_bf16x2(doTPtr[tLane * 2 + 8], doTPtr[tLane * 2 + 9]);
                doB1[0] = pack_bf16x2(doTPtr[16 + tLane * 2], doTPtr[16 + tLane * 2 + 1]);
                doB1[1] = pack_bf16x2(doTPtr[16 + tLane * 2 + 8], doTPtr[16 + tLane * 2 + 9]);
                mma_m16n8k16_bf16(dvReg[dt], pTFrag[0], doB0, dvReg[dt]);
                mma_m16n8k16_bf16(dvReg[dt], pTFrag[1], doB1, dvReg[dt]);

                qB0[0] = pack_bf16x2(qTPtr[tLane * 2], qTPtr[tLane * 2 + 1]);
                qB0[1] = pack_bf16x2(qTPtr[tLane * 2 + 8], qTPtr[tLane * 2 + 9]);
                qB1[0] = pack_bf16x2(qTPtr[16 + tLane * 2], qTPtr[16 + tLane * 2 + 1]);
                qB1[1] = pack_bf16x2(qTPtr[16 + tLane * 2 + 8], qTPtr[16 + tLane * 2 + 9]);
                mma_m16n8k16_bf16(dkReg[dt], dsTFrag[0], qB0, dkReg[dt]);
                mma_m16n8k16_bf16(dkReg[dt], dsTFrag[1], qB1, dkReg[dt]);
            }
            __syncthreads();

            // dQ += dS_tile[32, 64] @ K_T^T[64, headDim] across all 4 warps.
            int qOut0 = qStart + qHalf * 16 + g;
            int qOut1 = qOut0 + 8;
            const eos_bf16* dsRow0 = dS_tile + (qHalf * 16 + g) * kTStride;
            const eos_bf16* dsRow1 = dS_tile + (qHalf * 16 + g + 8) * kTStride;
            for (int dt = dtBegin; dt < dtEnd; ++dt) {
                float dq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const eos_bf16* ktPtr = K_T + (dt * 8 + g) * kTStride;
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    int kb = kt * 16;
                    unsigned int aFrag[4];
                    aFrag[0] = pack_bf16x2(dsRow0[kb + tLane * 2], dsRow0[kb + tLane * 2 + 1]);
                    aFrag[1] = pack_bf16x2(dsRow1[kb + tLane * 2], dsRow1[kb + tLane * 2 + 1]);
                    aFrag[2] = pack_bf16x2(dsRow0[kb + tLane * 2 + 8], dsRow0[kb + tLane * 2 + 9]);
                    aFrag[3] = pack_bf16x2(dsRow1[kb + tLane * 2 + 8], dsRow1[kb + tLane * 2 + 9]);

                    unsigned int bFrag[2];
                    bFrag[0] = pack_bf16x2(ktPtr[kb + tLane * 2], ktPtr[kb + tLane * 2 + 1]);
                    bFrag[1] = pack_bf16x2(ktPtr[kb + tLane * 2 + 8], ktPtr[kb + tLane * 2 + 9]);
                    mma_m16n8k16_bf16(dq, aFrag, bFrag, dq);
                }
                int dc = dt * 8 + tLane * 2;
                if (qOut0 < validLen && (qHalf * 16 + g) < tileQ) {
                    int base0 = ((b * T + qOut0) * numQHeads + h) * headDim + dc;
                    atomicAdd(&dQ[base0], dq[0]);
                    atomicAdd(&dQ[base0 + 1], dq[1]);
                }
                if (qOut1 < validLen && (qHalf * 16 + g + 8) < tileQ) {
                    int base1 = ((b * T + qOut1) * numQHeads + h) * headDim + dc;
                    atomicAdd(&dQ[base1], dq[2]);
                    atomicAdd(&dQ[base1 + 1], dq[3]);
                }
            }
            __syncthreads();
        }
    }

    // Direct non-atomic write of dK and dV for this warp's 16 K/V rows.
    if (kPos0 < T) {
        int kvBase0 = ((b * T + kPos0) * numKVHeads + kvHead) * headDim;
        bool v0 = (kPos0 < validLen);
        for (int dt = 0; dt < dCols8; ++dt) {
            int dc = dt * 8 + tLane * 2;
            dK[kvBase0 + dc] = v0 ? dkReg[dt][0] : 0.0f;
            dK[kvBase0 + dc + 1] = v0 ? dkReg[dt][1] : 0.0f;
            dV[kvBase0 + dc] = v0 ? dvReg[dt][0] : 0.0f;
            dV[kvBase0 + dc + 1] = v0 ? dvReg[dt][1] : 0.0f;
        }
    }
    if (kPos1 < T) {
        int kvBase1 = ((b * T + kPos1) * numKVHeads + kvHead) * headDim;
        bool v1 = (kPos1 < validLen);
        for (int dt = 0; dt < dCols8; ++dt) {
            int dc = dt * 8 + tLane * 2;
            dK[kvBase1 + dc] = v1 ? dkReg[dt][2] : 0.0f;
            dK[kvBase1 + dc + 1] = v1 ? dkReg[dt][3] : 0.0f;
            dV[kvBase1 + dc] = v1 ? dvReg[dt][2] : 0.0f;
            dV[kvBase1 + dc + 1] = v1 ? dvReg[dt][3] : 0.0f;
        }
    }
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
    float softcap,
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
        if (softcap > 0.0f) {
            z = softcap * tanhf(z / softcap);
        }
        localMax = fmaxf(localMax, z);
    }
    float chunkMax = block_reduce_max(localMax);
    float prevMax = rowMax[row];
    float prevSum = rowSumExp[row];
    float newMax = fmaxf(prevMax, chunkMax);

    float localSum = 0.0f;
    for (int c = (int)threadIdx.x; c < vc; c += (int)blockDim.x) {
        float z = load_f32(chunkLogits, base + c);
        if (softcap > 0.0f) {
            z = softcap * tanhf(z / softcap);
        }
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

extern "C" __global__ void eos_fast_ce_chunk_stats_f32(const float* chunkLogits, const int* targets, float* rowMax, float* rowSumExp, float* targetLogit, int* validCount, int N, int vStart, int vc, int vocabSize, float softcap, int isFirstChunk) {
    ce_chunk_stats_impl(chunkLogits, targets, rowMax, rowSumExp, targetLogit, validCount, N, vStart, vc, vocabSize, softcap, isFirstChunk);
}
extern "C" __global__ void eos_fast_ce_chunk_stats_bf16(const eos_bf16* chunkLogits, const int* targets, float* rowMax, float* rowSumExp, float* targetLogit, int* validCount, int N, int vStart, int vc, int vocabSize, float softcap, int isFirstChunk) {
    ce_chunk_stats_impl(chunkLogits, targets, rowMax, rowSumExp, targetLogit, validCount, N, vStart, vc, vocabSize, softcap, isFirstChunk);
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
    float softcap,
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
        float jac = 1.0f;
        if (softcap > 0.0f) {
            float t = tanhf(z / softcap);
            z = softcap * t;
            jac = 1.0f - t * t;
        }
        float p = expf(z - m) * invL;
        float g = (p - ((vStart + c == tgt) ? 1.0f : 0.0f)) * invValid * jac;
        store_f32(chunkLogitsInOut, base + c, g);
    }
}

extern "C" __global__ void eos_fast_ce_chunk_grad_f32(float* chunkLogitsInOut, const int* targets, const float* rowMax, const float* rowSumExp, const float* targetLogit, const int* validCount, float* lossSum, int N, int vStart, int vc, int vocabSize, float softcap, int isFirstChunk) {
    ce_chunk_grad_impl(chunkLogitsInOut, targets, rowMax, rowSumExp, targetLogit, validCount, lossSum, N, vStart, vc, vocabSize, softcap, isFirstChunk);
}
extern "C" __global__ void eos_fast_ce_chunk_grad_bf16(eos_bf16* chunkLogitsInOut, const int* targets, const float* rowMax, const float* rowSumExp, const float* targetLogit, const int* validCount, float* lossSum, int N, int vStart, int vc, int vocabSize, float softcap, int isFirstChunk) {
    ce_chunk_grad_impl(chunkLogitsInOut, targets, rowMax, rowSumExp, targetLogit, validCount, lossSum, N, vStart, vc, vocabSize, softcap, isFirstChunk);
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
    float softcap,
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
    bool teacher = alpha != 0.0f && topK > 0 && teacherIDs != NULL && teacherProbs != NULL;
    // This thread owns columns threadIdx.x + n*blockDim.x. While computing
    // the full teacher mass, record only entries that can affect its columns.
    // A bit per entry keeps duplicates distinct and in their original order.
    unsigned int pending = 0;
    if (teacher) {
        for (int k = 0; k < topK; k++) {
            int tid = teacherIDs[tBase + k];
            if (tid >= 0 && tid < vocabSize) {
                softSum += teacherProbs[tBase + k];
                int local = tid - vStart;
                if (topK <= 32 && local >= 0 && local < vc &&
                    (unsigned int)local % blockDim.x == threadIdx.x) {
                    pending |= 1u << k;
                }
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
        float jac = 1.0f;
        if (softcap > 0.0f) {
            float t = tanhf(z / softcap);
            z = softcap * t;
            jac = 1.0f - t * t;
        }
        float p = expf(z - m) * invL;
        int globalV = vStart + c;
        float targetMass = (globalV == tgt) ? hardWeight : 0.0f;
        if (topK <= 32) {
            for (unsigned int bits = pending; bits; bits &= bits - 1) {
                int k = __ffs((int)bits) - 1;
                if (teacherIDs[tBase + k] == globalV) {
                    float q = teacherProbs[tBase + k];
                    targetMass += alpha * q;
                    softLossThread += -alpha * q * (z - logZ);
                    pending &= ~(1u << k);
                }
            }
        } else if (teacher) {
            for (int k = 0; k < topK; k++) {
                if (teacherIDs[tBase + k] == globalV) {
                    float q = teacherProbs[tBase + k];
                    targetMass += alpha * q;
                    softLossThread += -alpha * q * (z - logZ);
                }
            }
        }
        float g = (sRow * p - targetMass) * invValid * jac;
        store_f32(chunkLogitsInOut, base + c, g);
    }

    if (alpha != 0.0f && topK > 0 && lossSum != NULL) {
        float blockSoftLoss = block_reduce_sum(softLossThread);
        if (threadIdx.x == 0 && blockSoftLoss != 0.0f) {
            atomicAdd(lossSum, blockSoftLoss * invValid);
        }
    }
}

extern "C" __global__ void eos_fast_ce_chunk_distill_grad_f32(float* chunkLogitsInOut, const int* targets, const int* teacherIDs, const float* teacherProbs, const float* rowMax, const float* rowSumExp, const float* targetLogit, const int* validCount, float* lossSum, int N, int vStart, int vc, int vocabSize, int topK, float distillAlpha, float softcap, int isFirstChunk) {
    ce_chunk_distill_grad_impl(chunkLogitsInOut, targets, teacherIDs, teacherProbs, rowMax, rowSumExp, targetLogit, validCount, lossSum, N, vStart, vc, vocabSize, topK, distillAlpha, softcap, isFirstChunk);
}
extern "C" __global__ void eos_fast_ce_chunk_distill_grad_bf16(eos_bf16* chunkLogitsInOut, const int* targets, const int* teacherIDs, const float* teacherProbs, const float* rowMax, const float* rowSumExp, const float* targetLogit, const int* validCount, float* lossSum, int N, int vStart, int vc, int vocabSize, int topK, float distillAlpha, float softcap, int isFirstChunk) {
    ce_chunk_distill_grad_impl(chunkLogitsInOut, targets, teacherIDs, teacherProbs, rowMax, rowSumExp, targetLogit, validCount, lossSum, N, vStart, vc, vocabSize, topK, distillAlpha, softcap, isFirstChunk);
}

extern "C" __global__ void eos_fast_ce_eval_loss(
    const int* targets,
    const float* rowMax,
    const float* rowSumExp,
    const float* targetLogit,
    const int* validCount,
    float* lossSum,
    int N,
    int vocabSize
) {
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int vcnt = (validCount != NULL) ? *validCount : N;
    float invValid = (vcnt > 0) ? (1.0f / (float)vcnt) : 0.0f;
    float contrib = 0.0f;
    if (row < N && vcnt > 0) {
        int tgt = targets[row];
        if (tgt >= 0 && tgt < vocabSize) {
            float m = rowMax[row];
            float l = rowSumExp[row];
            contrib = -(targetLogit[row] - m - logf(fmaxf(l, 1e-30f))) * invValid;
        }
    }
    float bsum = block_reduce_sum(contrib);
    if (threadIdx.x == 0 && bsum != 0.0f) {
        atomicAdd(lossSum, bsum);
    }
}

// =========================================================================
// 7b. Native Group-Wise Q4 STE Fake-Quantization (matches Eos offset-binary Q4 [-7..+7])
// =========================================================================

template<typename OutT>
__device__ __forceinline__ void qat_fake_quant_q4_impl(const float* masterParams, OutT* outParams, int totalElems, int groupSize) {
    int warpGlobal = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = (int)(threadIdx.x & 31);
    int gStart = warpGlobal * groupSize;
    if (gStart >= totalElems) return;
    int gEnd = gStart + groupSize;
    if (gEnd > totalElems) gEnd = totalElems;

    float maxAbs = 0.0f;
    for (int idx = gStart + lane; idx < gEnd; idx += 32) {
        float w = masterParams[idx];
        maxAbs = fmaxf(maxAbs, fabsf(w));
    }
    maxAbs = warp_reduce_max(maxAbs);
    float scale = maxAbs / 7.0f;
    float invScale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    for (int idx = gStart + lane; idx < gEnd; idx += 32) {
        float w = masterParams[idx];
        float wq = 0.0f;
        if (scale > 0.0f) {
            float q = rintf(w * invScale);
            q = fmaxf(-7.0f, fminf(7.0f, q));
            wq = q * scale;
        }
        store_f32(outParams, idx, wq);
    }
}

extern "C" __global__ void eos_fast_qat_fake_quant_q4_f32(const float* masterParams, float* outParams, int totalElems, int groupSize) {
    qat_fake_quant_q4_impl(masterParams, outParams, totalElems, groupSize);
}
extern "C" __global__ void eos_fast_qat_fake_quant_q4_bf16(const float* masterParams, eos_bf16* outParams, int totalElems, int groupSize) {
    qat_fake_quant_q4_impl(masterParams, outParams, totalElems, groupSize);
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
	fkDequantQ4F32
	fkDequantQ4BF16
	fkEmbedGatherQ4F32
	fkEmbedGatherQ4BF16
	fkEmbedScatterBwdF32
	fkEmbedScatterBwdBF16
	fkRMSNormFwdF32
	fkRMSNormFwdBF16
	fkResidualRMSNormFwdF32
	fkResidualRMSNormFwdBF16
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
	fkFlashAttnFwdTCBF16
	fkFlashAttnBwdPrepF32
	fkFlashAttnBwdPrepBF16
	fkFlashAttnBwdF32
	fkFlashAttnBwdBF16
	fkFlashAttnBwdTCBF16
	fkCEChunkStatsF32
	fkCEChunkStatsBF16
	fkCEChunkGradF32
	fkCEChunkGradBF16
	fkCEChunkDistillGradF32
	fkCEChunkDistillGradBF16
	fkCEEvalLoss
	fkQATFakeQuantQ4F32
	fkQATFakeQuantQ4BF16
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
	fkDequantQ4F32:         "eos_fast_dequant_q4_f32",
	fkDequantQ4BF16:        "eos_fast_dequant_q4_bf16",
	fkEmbedGatherQ4F32:     "eos_fast_embed_gather_q4_f32",
	fkEmbedGatherQ4BF16:    "eos_fast_embed_gather_q4_bf16",
	fkEmbedScatterBwdF32:   "eos_fast_embed_scatter_bwd_f32",
	fkEmbedScatterBwdBF16:  "eos_fast_embed_scatter_bwd_bf16",
	fkRMSNormFwdF32:          "eos_fast_rmsnorm_fwd_f32",
	fkRMSNormFwdBF16:         "eos_fast_rmsnorm_fwd_bf16",
	fkResidualRMSNormFwdF32:  "eos_fast_residual_rmsnorm_fwd_f32",
	fkResidualRMSNormFwdBF16: "eos_fast_residual_rmsnorm_fwd_bf16",
	fkRMSNormBwdF32:          "eos_fast_rmsnorm_bwd_f32",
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
	fkFlashAttnFwdF32:       "eos_fast_flash_attn_fwd_f32",
	fkFlashAttnFwdBF16:      "eos_fast_flash_attn_fwd_bf16",
	fkFlashAttnFwdTCBF16:    "eos_fast_flash_attn_fwd_tc_bf16",
	fkFlashAttnBwdPrepF32:   "eos_fast_flash_attn_bwd_prep_f32",
	fkFlashAttnBwdPrepBF16:  "eos_fast_flash_attn_bwd_prep_bf16",
	fkFlashAttnBwdF32:       "eos_fast_flash_attn_bwd_f32",
	fkFlashAttnBwdBF16:      "eos_fast_flash_attn_bwd_bf16",
	fkFlashAttnBwdTCBF16:    "eos_fast_flash_attn_bwd_tc_bf16",
	fkCEChunkStatsF32:       "eos_fast_ce_chunk_stats_f32",
	fkCEChunkStatsBF16:      "eos_fast_ce_chunk_stats_bf16",
	fkCEChunkGradF32:        "eos_fast_ce_chunk_grad_f32",
	fkCEChunkGradBF16:       "eos_fast_ce_chunk_grad_bf16",
	fkCEChunkDistillGradF32: "eos_fast_ce_chunk_distill_grad_f32",
	fkCEChunkDistillGradBF16: "eos_fast_ce_chunk_distill_grad_bf16",
	fkCEEvalLoss:            "eos_fast_ce_eval_loss",
	fkQATFakeQuantQ4F32:     "eos_fast_qat_fake_quant_q4_f32",
	fkQATFakeQuantQ4BF16:    "eos_fast_qat_fake_quant_q4_bf16",
	fkGradNormSq:            "eos_fast_grad_norm_sq",
	fkAdamWSlabStep:         "eos_fast_adamw_slab_step",
}

// Resolve the complete table once. No environment or function lookups
// occur inside CUDA graph capture.
var kudaNormEntries = [...]struct {
	kind fastKernelKind
	name string
}{
	{fkAddF32, "eos_add"}, {fkAddInplaceF32, "eos_add_inplace"},
	{fkF32ToBF16, "eos_f32_to_bf16"}, {fkBF16ToF32, "eos_bf16_to_f32"},
	{fkAddBF16, "eos_add_bf16"}, {fkAddInplaceBF16, "eos_add_inplace_bf16"},
	{fkRMSNormFwdF32, "eos_rms_f32"}, {fkRMSNormFwdBF16, "eos_rms_bf16"},
	{fkResidualRMSNormFwdF32, "eos_add_rms_f32"}, {fkResidualRMSNormFwdBF16, "eos_add_rms_bf16"},
	{fkLayerNormFwdF32, "eos_layer_f32"}, {fkLayerNormFwdBF16, "eos_layer_bf16"},
	{fkLayerNormBwdF32, "eos_layer_grad_f32"}, {fkLayerNormBwdBF16, "eos_layer_grad_bf16"},
	{fkGELUFwdF32, "eos_gelu"}, {fkGELUFwdBF16, "eos_gelu_bf16"},
	{fkGELUBwdF32, "eos_gelu_grad"}, {fkGELUBwdBF16, "eos_gelu_grad_bf16"},
	{fkRMSNormBwdF32, "eos_rms_grad_f32"}, {fkRMSNormBwdBF16, "eos_rms_grad_bf16"},
}

// Each complete tile assigns this many columns per thread in a 256-thread block.
var kudaRMSTiles = [...]int{3, 4, 6, 8, 12, 16, 20, 24, 32, 48}

// Short kernels require an exact width. Keep the register-only kernels
// through 16K columns. Above that, spend 40 KiB of shared memory to
// avoid rereading a further 4096 columns after the block reduction.
func kudaRMSTile(cols int) int {
	if cols < 4096 {
		if cols%256 != 0 {
			return 0
		}
		return cols / 256
	}
	for i := len(kudaRMSTiles) - 1; i >= 0; i-- {
		lanes := kudaRMSTiles[i]
		if lanes == 48 && cols <= 16384 {
			continue
		}
		if cols >= lanes*256 {
			return lanes
		}
	}
	return 0
}

// FastKernels owns the CUDA modules used for training and inference.
type FastKernels struct {
	rt       *deviceRuntime
	ownsRT   bool
	module   C.CUmodule
	maps     *fastCustomModule
	funcs    [fkCount]C.CUfunction
	rmsTiles [49]C.CUfunction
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
	rc := nvrtcguard.Compile(func() C.int {
		return C.eosFastCompileModule(
			rt.ptr,
			cSrc,
			(**C.char)(unsafe.Pointer(&cEntries[0])),
			C.int(fkCount),
			&mod,
			(*C.CUfunction)(unsafe.Pointer(&funcs[0])),
			&logStr,
			&errStr,
		)
	})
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
	for _, fk := range []fastKernelKind{
		fkFlashAttnFwdF32, fkFlashAttnFwdBF16, fkFlashAttnFwdTCBF16,
		fkFlashAttnBwdF32, fkFlashAttnBwdBF16, fkFlashAttnBwdTCBF16,
	} {
		var attrErr *C.char
		_ = C.eosFastSetMaxSharedMem(rt.ptr, funcs[fk], C.int(98304), &attrErr)
		if attrErr != nil {
			C.free(unsafe.Pointer(attrErr))
		}
	}

	k := &FastKernels{rt: rt, ownsRT: ownsRT, module: mod, funcs: funcs}
	// Keep the original launch ABI, including optional weights and saved
	// inverse RMS. Resolve once before any stream enters graph capture.
	if os.Getenv("EOS_KUDA") == "all" && supportsKudaPTX(int(rt.ptr.major), int(rt.ptr.minor)) {
		names := make([]string, len(kudaNormEntries), len(kudaNormEntries)+len(kudaRMSTiles))
		for i, entry := range kudaNormEntries {
			names[i] = entry.name
		}
		for _, lanes := range kudaRMSTiles {
			names = append(names, fmt.Sprintf("eos_rms_grad_bf16_%d", lanes*256))
		}
		maps, err := newFastCustomModule(rt, kudamap.Module(), names, true)
		if err != nil {
			k.Close()
			return nil, fmt.Errorf("load Kuda residuals, activations and normalization: %w", err)
		}
		k.maps = maps
		for i, entry := range kudaNormEntries {
			k.funcs[entry.kind] = maps.funcs[i]
		}
		for i, lanes := range kudaRMSTiles {
			k.rmsTiles[lanes] = maps.funcs[len(kudaNormEntries)+i]
		}
	}
	return k, nil
}

func supportsKudaPTX(major, minor int) bool {
	return major > 7 || (major == 7 && minor >= 5)
}

type fastCustomModule struct {
	rt    *deviceRuntime
	mod   C.CUmodule
	funcs []C.CUfunction
}

func compileFastCustomModule(rt *deviceRuntime, src string, entryNames []string) (*fastCustomModule, error) {
	return newFastCustomModule(rt, src, entryNames, false)
}

// Precompiled PTX goes straight to the driver. Both paths resolve the
// complete entry list in the decoder's context before graph capture.
func newFastCustomModule(rt *deviceRuntime, src string, entryNames []string, precompiled bool) (*fastCustomModule, error) {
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
	entries := (**C.char)(unsafe.Pointer(&cEntries[0]))
	out := (*C.CUfunction)(unsafe.Pointer(&funcs[0]))
	var rc C.int
	if precompiled {
		rc = C.eosFastLoadPTX(rt.ptr, cSrc, entries, C.int(len(entryNames)), &mod, out, &errStr)
	} else {
		rc = nvrtcguard.Compile(func() C.int {
			return C.eosFastCompileModule(rt.ptr, cSrc, entries, C.int(len(entryNames)), &mod, out, &logStr, &errStr)
		})
	}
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
	k.maps.Close()
	k.maps = nil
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
	if n > math.MaxInt32 {
		return fmt.Errorf("element count %d exceeds int32", n)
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
	if n > math.MaxInt32 {
		return fmt.Errorf("element count %d exceeds int32", n)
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
	if n > math.MaxInt32 {
		return fmt.Errorf("Add element count %d exceeds int32 limit", n)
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
	if n > math.MaxInt32 {
		return fmt.Errorf("AddInplace element count %d exceeds int32 limit", n)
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

func (k *FastKernels) DequantQ4(stream uintptr, q4, scales, out uint64, rows, cols, groupSize int, bf16 bool) error {
	if rows <= 0 || cols <= 0 {
		return nil
	}
	fk := fkDequantQ4F32
	if bf16 {
		fk = fkDequantQ4BF16
	}
	var errStr *C.char
	if C.eosFastLaunchDequantQ4(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(q4), C.uint64_t(scales), C.uint64_t(out), C.int(rows), C.int(cols), C.int(groupSize), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) EmbedGatherQ4(stream uintptr, tokens, q4, scales, out uint64, totalTokens, d, vocabSize, groupSize int, bf16 bool) error {
	if totalTokens <= 0 {
		return nil
	}
	fk := fkEmbedGatherQ4F32
	if bf16 {
		fk = fkEmbedGatherQ4BF16
	}
	var errStr *C.char
	if C.eosFastLaunchEmbedGatherQ4(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(tokens), C.uint64_t(q4), C.uint64_t(scales), C.uint64_t(out), C.int(totalTokens), C.int(d), C.int(vocabSize), C.int(groupSize), &errStr) != 0 {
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

// Both paths use the same signed 32-bit launch arguments. The CUDA
// reference also indexes rows with row*d and advances columns by up to
// 256 lanes. Validate positive dimensions before either path narrows them.
func checkNormShape(rows, d int) error {
	if d > math.MaxInt32-255 || rows > math.MaxInt32/d {
		return fmt.Errorf("normalization shape [%d,%d] exceeds int32 indexing", rows, d)
	}
	return nil
}

func (k *FastKernels) RMSNormFwd(stream uintptr, x, weight, out, invRmsOut uint64, rows, d int, eps float32, bf16 bool) error {
	if rows <= 0 || d <= 0 {
		return nil
	}
	if err := checkNormShape(rows, d); err != nil {
		return err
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

func (k *FastKernels) ResidualRMSNormFwd(stream uintptr, x, residual, weight, resOut, normOut, invRmsOut uint64, rows, d int, eps float32, bf16 bool) error {
	if rows <= 0 || d <= 0 {
		return nil
	}
	if err := checkNormShape(rows, d); err != nil {
		return err
	}
	fk := fkResidualRMSNormFwdF32
	if bf16 {
		fk = fkResidualRMSNormFwdBF16
	}
	var errStr *C.char
	var cached C.int
	if k.maps != nil {
		cached = 1
	}
	if C.eosFastLaunchResidualRMSNormFwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(x), C.uint64_t(residual), C.uint64_t(weight), C.uint64_t(resOut), C.uint64_t(normOut), C.uint64_t(invRmsOut), C.int(rows), C.int(d), C.float(eps), cached, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) RMSNormBwd(stream uintptr, gradOut, x, weight, invRms, gradIn, gradWeight uint64, rows, d int, bf16 bool) error {
	if rows <= 0 || d <= 0 {
		return nil
	}
	if err := checkNormShape(rows, d); err != nil {
		return err
	}
	if invRms == 0 {
		return fmt.Errorf("RMSNorm backward requires saved inverse RMS")
	}
	fn := k.funcs[fkRMSNormBwdF32]
	if bf16 {
		fn = k.funcs[fkRMSNormBwdBF16]
		if lanes := kudaRMSTile(d); k.rmsTiles[lanes] != nil {
			fn = k.rmsTiles[lanes]
		}
	}
	var errStr *C.char
	if C.eosFastLaunchRMSNormBwd(k.rt.ptr, C.uint64_t(stream), fn, C.uint64_t(gradOut), C.uint64_t(x), C.uint64_t(weight), C.uint64_t(invRms), C.uint64_t(gradIn), C.uint64_t(gradWeight), C.int(rows), C.int(d), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) LayerNormFwd(stream uintptr, x, weight, bias, out, meanOut, invStdOut uint64, rows, d int, eps float32, bf16 bool) error {
	if rows <= 0 || d <= 0 {
		return nil
	}
	if err := checkNormShape(rows, d); err != nil {
		return err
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
	if rows <= 0 || d <= 0 {
		return nil
	}
	if err := checkNormShape(rows, d); err != nil {
		return err
	}
	if mean == 0 || invStd == 0 {
		return fmt.Errorf("LayerNorm backward requires saved mean and inverse standard deviation")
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
	if n > math.MaxInt32-255 {
		return fmt.Errorf("GELU element count %d exceeds int32 launch range", n)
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
	if n > math.MaxInt32-255 {
		return fmt.Errorf("GELU element count %d exceeds int32 launch range", n)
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

func fastAttnForceScalar() bool {
	v := strings.TrimSpace(os.Getenv("EOS_FAST_ATTN_SCALAR"))
	return v == "1" || strings.EqualFold(v, "true")
}

func (k *FastKernels) useTensorCoreAttn(bf16 bool, headDim int) bool {
	if !bf16 || fastAttnForceScalar() || k == nil || k.rt == nil || k.rt.ptr == nil {
		return false
	}
	return int(k.rt.ptr.major) >= 8 && headDim >= 32 && headDim <= 128 && headDim%16 == 0
}

func (k *FastKernels) FlashAttnFwd(stream uintptr, q, kPtr, v, out, lse, seqLens uint64, b, t, numQHeads, numKVHeads, headDim int, scale float32, causal bool, bf16 bool) error {
	return k.FlashAttnFwdWindowDoc(stream, q, kPtr, v, out, lse, seqLens, 0, b, t, numQHeads, numKVHeads, headDim, scale, causal, 0, bf16)
}

func (k *FastKernels) FlashAttnFwdWindow(stream uintptr, q, kPtr, v, out, lse, seqLens uint64, b, t, numQHeads, numKVHeads, headDim int, scale float32, causal bool, windowSize int, bf16 bool) error {
	return k.FlashAttnFwdWindowDoc(stream, q, kPtr, v, out, lse, seqLens, 0, b, t, numQHeads, numKVHeads, headDim, scale, causal, windowSize, bf16)
}

func (k *FastKernels) FlashAttnFwdWindowDoc(stream uintptr, q, kPtr, v, out, lse, seqLens, docIDs uint64, b, t, numQHeads, numKVHeads, headDim int, scale float32, causal bool, windowSize int, bf16 bool) error {
	if b <= 0 || t <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return nil
	}
	if headDim > 256 {
		return fmt.Errorf("FlashAttnFwd headDim=%d exceeds max supported 256", headDim)
	}
	causalInt := C.int(0)
	if causal {
		causalInt = 1
	}
	var errStr *C.char
	if k.useTensorCoreAttn(bf16, headDim) {
		if C.eosFastLaunchFlashAttnFwdTC(k.rt.ptr, C.uint64_t(stream), k.funcs[fkFlashAttnFwdTCBF16], C.uint64_t(q), C.uint64_t(kPtr), C.uint64_t(v), C.uint64_t(out), C.uint64_t(lse), C.uint64_t(seqLens), C.uint64_t(docIDs), C.int(b), C.int(t), C.int(numQHeads), C.int(numKVHeads), C.int(headDim), C.float(scale), causalInt, C.int(windowSize), &errStr) != 0 {
			return cStringError(errStr)
		}
		return nil
	}
	fk := fkFlashAttnFwdF32
	if bf16 {
		fk = fkFlashAttnFwdBF16
	}
	if C.eosFastLaunchFlashAttnFwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(q), C.uint64_t(kPtr), C.uint64_t(v), C.uint64_t(out), C.uint64_t(lse), C.uint64_t(seqLens), C.uint64_t(docIDs), C.int(b), C.int(t), C.int(numQHeads), C.int(numKVHeads), C.int(headDim), C.float(scale), causalInt, C.int(windowSize), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

// FlashAttnBwd computes FP32 dQ, dK, dV. dQ (and dK, dV for GQA on the scalar path) are zeroed before accumulation.
func (k *FastKernels) FlashAttnBwd(stream uintptr, q, kPtr, v, out, dOut, lse, dRowScratch, dQ, dK, dV, seqLens uint64, b, t, numQHeads, numKVHeads, headDim int, scale float32, causal bool, bf16 bool) error {
	return k.FlashAttnBwdWindowDoc(stream, q, kPtr, v, out, dOut, lse, dRowScratch, dQ, dK, dV, seqLens, 0, b, t, numQHeads, numKVHeads, headDim, scale, causal, 0, bf16)
}

// FlashAttnBwdWindow computes FP32 dQ, dK, dV with optional sliding-window attention (windowSize <= 0 for full attention).
func (k *FastKernels) FlashAttnBwdWindow(stream uintptr, q, kPtr, v, out, dOut, lse, dRowScratch, dQ, dK, dV, seqLens uint64, b, t, numQHeads, numKVHeads, headDim int, scale float32, causal bool, windowSize int, bf16 bool) error {
	return k.FlashAttnBwdWindowDoc(stream, q, kPtr, v, out, dOut, lse, dRowScratch, dQ, dK, dV, seqLens, 0, b, t, numQHeads, numKVHeads, headDim, scale, causal, windowSize, bf16)
}

// FlashAttnBwdWindowDoc computes FP32 dQ, dK, dV with optional sliding-window and document-ID boundary isolation.
func (k *FastKernels) FlashAttnBwdWindowDoc(stream uintptr, q, kPtr, v, out, dOut, lse, dRowScratch, dQ, dK, dV, seqLens, docIDs uint64, b, t, numQHeads, numKVHeads, headDim int, scale float32, causal bool, windowSize int, bf16 bool) error {
	if b <= 0 || t <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return nil
	}
	if headDim > 256 {
		return fmt.Errorf("FlashAttnBwd headDim=%d exceeds max supported 256", headDim)
	}
	if err := k.ZeroF32(stream, dQ, b*t*numQHeads*headDim); err != nil {
		return err
	}
	useTC := k.useTensorCoreAttn(bf16, headDim)
	if !useTC && numQHeads != numKVHeads {
		kvElems := b * t * numKVHeads * headDim
		if err := k.ZeroF32(stream, dK, kvElems); err != nil {
			return err
		}
		if err := k.ZeroF32(stream, dV, kvElems); err != nil {
			return err
		}
	}

	fkPrep := fkFlashAttnBwdPrepF32
	if bf16 {
		fkPrep = fkFlashAttnBwdPrepBF16
	}
	var errStr *C.char
	if C.eosFastLaunchFlashAttnBwdPrep(k.rt.ptr, C.uint64_t(stream), k.funcs[fkPrep], C.uint64_t(dOut), C.uint64_t(out), C.uint64_t(dRowScratch), C.int(b), C.int(t), C.int(numQHeads), C.int(headDim), &errStr) != 0 {
		return cStringError(errStr)
	}
	causalInt := C.int(0)
	if causal {
		causalInt = 1
	}
	if useTC {
		if C.eosFastLaunchFlashAttnBwdTC(k.rt.ptr, C.uint64_t(stream), k.funcs[fkFlashAttnBwdTCBF16], C.uint64_t(q), C.uint64_t(kPtr), C.uint64_t(v), C.uint64_t(dOut), C.uint64_t(lse), C.uint64_t(dRowScratch), C.uint64_t(dQ), C.uint64_t(dK), C.uint64_t(dV), C.uint64_t(seqLens), C.uint64_t(docIDs), C.int(b), C.int(t), C.int(numQHeads), C.int(numKVHeads), C.int(headDim), C.float(scale), causalInt, C.int(windowSize), &errStr) != 0 {
			return cStringError(errStr)
		}
		return nil
	}
	fkBwd := fkFlashAttnBwdF32
	if bf16 {
		fkBwd = fkFlashAttnBwdBF16
	}
	if C.eosFastLaunchFlashAttnBwd(k.rt.ptr, C.uint64_t(stream), k.funcs[fkBwd], C.uint64_t(q), C.uint64_t(kPtr), C.uint64_t(v), C.uint64_t(dOut), C.uint64_t(lse), C.uint64_t(dRowScratch), C.uint64_t(dQ), C.uint64_t(dK), C.uint64_t(dV), C.uint64_t(seqLens), C.uint64_t(docIDs), C.int(b), C.int(t), C.int(numQHeads), C.int(numKVHeads), C.int(headDim), C.float(scale), causalInt, C.int(windowSize), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) CEChunkStats(stream uintptr, chunkLogits, targets, rowMax, rowSumExp, targetLogit, validCount uint64, n, vStart, vc, vocabSize int, isFirstChunk bool, bf16 bool) error {
	return k.CEChunkStatsSoftcap(stream, chunkLogits, targets, rowMax, rowSumExp, targetLogit, validCount, n, vStart, vc, vocabSize, 0, isFirstChunk, bf16)
}

func (k *FastKernels) CEChunkStatsSoftcap(stream uintptr, chunkLogits, targets, rowMax, rowSumExp, targetLogit, validCount uint64, n, vStart, vc, vocabSize int, softcap float32, isFirstChunk bool, bf16 bool) error {
	fk := fkCEChunkStatsF32
	if bf16 {
		fk = fkCEChunkStatsBF16
	}
	firstInt := C.int(0)
	if isFirstChunk {
		firstInt = 1
	}
	var errStr *C.char
	if C.eosFastLaunchCEChunkStats(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(chunkLogits), C.uint64_t(targets), C.uint64_t(rowMax), C.uint64_t(rowSumExp), C.uint64_t(targetLogit), C.uint64_t(validCount), C.int(n), C.int(vStart), C.int(vc), C.int(vocabSize), C.float(softcap), firstInt, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) CEChunkGrad(stream uintptr, chunkLogitsInOut, targets, rowMax, rowSumExp, targetLogit, validCount, lossSum uint64, n, vStart, vc, vocabSize int, isFirstChunk bool, bf16 bool) error {
	return k.CEChunkGradSoftcap(stream, chunkLogitsInOut, targets, rowMax, rowSumExp, targetLogit, validCount, lossSum, n, vStart, vc, vocabSize, 0, isFirstChunk, bf16)
}

func (k *FastKernels) CEChunkGradSoftcap(stream uintptr, chunkLogitsInOut, targets, rowMax, rowSumExp, targetLogit, validCount, lossSum uint64, n, vStart, vc, vocabSize int, softcap float32, isFirstChunk bool, bf16 bool) error {
	fk := fkCEChunkGradF32
	if bf16 {
		fk = fkCEChunkGradBF16
	}
	firstInt := C.int(0)
	if isFirstChunk {
		firstInt = 1
	}
	var errStr *C.char
	if C.eosFastLaunchCEChunkGrad(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(chunkLogitsInOut), C.uint64_t(targets), C.uint64_t(rowMax), C.uint64_t(rowSumExp), C.uint64_t(targetLogit), C.uint64_t(validCount), C.uint64_t(lossSum), C.int(n), C.int(vStart), C.int(vc), C.int(vocabSize), C.float(softcap), firstInt, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) CEChunkDistillGrad(stream uintptr, chunkLogitsInOut, targets, teacherIDs, teacherProbs, rowMax, rowSumExp, targetLogit, validCount, lossSum uint64, n, vStart, vc, vocabSize, topK int, distillAlpha float32, isFirstChunk bool, bf16 bool) error {
	return k.CEChunkDistillGradSoftcap(stream, chunkLogitsInOut, targets, teacherIDs, teacherProbs, rowMax, rowSumExp, targetLogit, validCount, lossSum, n, vStart, vc, vocabSize, topK, distillAlpha, 0, isFirstChunk, bf16)
}

func (k *FastKernels) CEChunkDistillGradSoftcap(stream uintptr, chunkLogitsInOut, targets, teacherIDs, teacherProbs, rowMax, rowSumExp, targetLogit, validCount, lossSum uint64, n, vStart, vc, vocabSize, topK int, distillAlpha, softcap float32, isFirstChunk bool, bf16 bool) error {
	fk := fkCEChunkDistillGradF32
	if bf16 {
		fk = fkCEChunkDistillGradBF16
	}
	firstInt := C.int(0)
	if isFirstChunk {
		firstInt = 1
	}
	var errStr *C.char
	if C.eosFastLaunchCEChunkDistillGrad(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(chunkLogitsInOut), C.uint64_t(targets), C.uint64_t(teacherIDs), C.uint64_t(teacherProbs), C.uint64_t(rowMax), C.uint64_t(rowSumExp), C.uint64_t(targetLogit), C.uint64_t(validCount), C.uint64_t(lossSum), C.int(n), C.int(vStart), C.int(vc), C.int(vocabSize), C.int(topK), C.float(distillAlpha), C.float(softcap), firstInt, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) CEEvalLoss(stream uintptr, targets, rowMax, rowSumExp, targetLogit, validCount, lossSum uint64, n, vocabSize int) error {
	var errStr *C.char
	if C.eosFastLaunchCEEvalLoss(k.rt.ptr, C.uint64_t(stream), k.funcs[fkCEEvalLoss], C.uint64_t(targets), C.uint64_t(rowMax), C.uint64_t(rowSumExp), C.uint64_t(targetLogit), C.uint64_t(validCount), C.uint64_t(lossSum), C.int(n), C.int(vocabSize), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (k *FastKernels) QATFakeQuantQ4(stream uintptr, masterParams, outParams uint64, totalElems, groupSize int, bf16 bool) error {
	if totalElems <= 0 || groupSize <= 0 {
		return nil
	}
	fk := fkQATFakeQuantQ4F32
	if bf16 {
		fk = fkQATFakeQuantQ4BF16
	}
	var errStr *C.char
	if C.eosFastLaunchQATFakeQuantQ4(k.rt.ptr, C.uint64_t(stream), k.funcs[fk], C.uint64_t(masterParams), C.uint64_t(outParams), C.int(totalElems), C.int(groupSize), &errStr) != 0 {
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
