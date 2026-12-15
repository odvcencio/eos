//go:build linux && cgo

package cuda

/*
#cgo CFLAGS: -I/usr/local/cuda/include -I${SRCDIR}
#cgo LDFLAGS: -L/usr/local/cuda/lib64 -L/usr/lib/wsl/lib -L/usr/lib/x86_64-linux-gnu -lcublasLt -lcublas -lnvrtc -lcuda
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <cuda.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include "eos_cuda_abi.h"

typedef struct {
	cublasLtMatmulDesc_t opDesc;
	cublasLtMatrixLayout_t aDesc;
	cublasLtMatrixLayout_t bDesc;
	cublasLtMatrixLayout_t cDesc;
	cublasLtMatmulAlgo_t algo;
	size_t workspaceSize;
} EosFastLtPlan;

static char* eosFastLtDupCuError(const char* prefix, CUresult res) {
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

static char* eosFastLtDupStatusError(const char* prefix, cublasStatus_t status) {
	const char* name = cublasGetStatusName(status);
	if (name == NULL) name = "CUBLAS_STATUS_UNKNOWN";
	size_t n = strlen(prefix) + strlen(name) + 3;
	char* out = (char*)malloc(n);
	if (out == NULL) return NULL;
	snprintf(out, n, "%s: %s", prefix, name);
	return out;
}

static int eosFastLtCreate(EosCudaRuntime* rt, cublasLtHandle_t* outHandle, CUdeviceptr* outWorkspace, size_t workspaceBytes, char** err) {
	if (rt == NULL || rt->ctx == NULL) {
		*err = strdup("eosFastLtCreate: nil runtime");
		return 1;
	}
	CUresult cuRes = cuCtxSetCurrent(rt->ctx);
	if (cuRes != CUDA_SUCCESS) {
		*err = eosFastLtDupCuError("cuCtxSetCurrent", cuRes);
		return 1;
	}
	cublasStatus_t st = cublasLtCreate(outHandle);
	if (st != CUBLAS_STATUS_SUCCESS) {
		*err = eosFastLtDupStatusError("cublasLtCreate", st);
		return 1;
	}
	if (workspaceBytes == 0) {
		*outWorkspace = 0;
		return 0;
	}
	cuRes = cuMemAlloc(outWorkspace, workspaceBytes);
	if (cuRes != CUDA_SUCCESS) {
		cublasLtDestroy(*outHandle);
		*outHandle = NULL;
		*err = eosFastLtDupCuError("cuMemAlloc(cublasLt workspace)", cuRes);
		return 1;
	}
	return 0;
}

static void eosFastLtDestroy(EosCudaRuntime* rt, cublasLtHandle_t handle, CUdeviceptr workspace) {
	if (rt != NULL && rt->ctx != NULL) {
		cuCtxSetCurrent(rt->ctx);
	}
	if (workspace != 0) {
		cuMemFree(workspace);
	}
	if (handle != NULL) {
		cublasLtDestroy(handle);
	}
}

static void eosFastLtPlanDestroy(EosFastLtPlan* plan) {
	if (plan == NULL) {
		return;
	}
	if (plan->cDesc != NULL) cublasLtMatrixLayoutDestroy(plan->cDesc);
	if (plan->bDesc != NULL) cublasLtMatrixLayoutDestroy(plan->bDesc);
	if (plan->aDesc != NULL) cublasLtMatrixLayoutDestroy(plan->aDesc);
	if (plan->opDesc != NULL) cublasLtMatmulDescDestroy(plan->opDesc);
	free(plan);
}

// eosFastLtPlanCreate builds a column-major cublasLt plan implementing row-major
// C[M, N] = alpha * opA(A) @ opB(B) + beta * C[M, N] via C^T = opB(B)^T @ opA(A)^T.
static int eosFastLtPlanCreate(
	EosCudaRuntime* rt,
	cublasLtHandle_t handle,
	size_t maxWorkspaceBytes,
	cudaDataType_t aType,
	cudaDataType_t bType,
	cudaDataType_t cType,
	cublasComputeType_t computeType,
	int transA,
	int transB,
	uint64_t m,
	uint64_t n,
	uint64_t k,
	EosFastLtPlan** outPlan,
	char** err
) {
	if (rt == NULL || handle == NULL) {
		*err = strdup("eosFastLtPlanCreate: uninitialized handle");
		return 1;
	}
	CUresult cuRes = cuCtxSetCurrent(rt->ctx);
	if (cuRes != CUDA_SUCCESS) {
		*err = eosFastLtDupCuError("cuCtxSetCurrent", cuRes);
		return 1;
	}

	EosFastLtPlan* plan = (EosFastLtPlan*)calloc(1, sizeof(EosFastLtPlan));
	if (plan == NULL) {
		*err = strdup("eosFastLtPlanCreate: out of memory");
		return 1;
	}

	cublasStatus_t st = cublasLtMatmulDescCreate(&plan->opDesc, computeType, CUDA_R_32F);
	if (st != CUBLAS_STATUS_SUCCESS) {
		eosFastLtPlanDestroy(plan);
		*err = eosFastLtDupStatusError("cublasLtMatmulDescCreate", st);
		return 1;
	}

	// Row-major C[M,N] = opA(A)[M,K] @ opB(B)[K,N] corresponds in column-major to
	// C_col[N,M] = opLtA(B_col) @ opLtB(A_col).
	int32_t opLtA = transB ? (int32_t)CUBLAS_OP_T : (int32_t)CUBLAS_OP_N;
	int32_t opLtB = transA ? (int32_t)CUBLAS_OP_T : (int32_t)CUBLAS_OP_N;

	st = cublasLtMatmulDescSetAttribute(plan->opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opLtA, sizeof(opLtA));
	if (st != CUBLAS_STATUS_SUCCESS) {
		eosFastLtPlanDestroy(plan);
		*err = eosFastLtDupStatusError("cublasLtMatmulDescSetAttribute(TRANSA)", st);
		return 1;
	}
	st = cublasLtMatmulDescSetAttribute(plan->opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opLtB, sizeof(opLtB));
	if (st != CUBLAS_STATUS_SUCCESS) {
		eosFastLtPlanDestroy(plan);
		*err = eosFastLtDupStatusError("cublasLtMatmulDescSetAttribute(TRANSB)", st);
		return 1;
	}

	// B stored row-major: if !transB shape is [K, N] -> col-major [N, K], ld=N;
	// if transB shape is [N, K] -> col-major [K, N], ld=K.
	uint64_t bColRows = transB ? k : n;
	uint64_t bColCols = transB ? n : k;
	int64_t bLd = (int64_t)bColRows;
	st = cublasLtMatrixLayoutCreate(&plan->aDesc, bType, bColRows, bColCols, bLd);
	if (st != CUBLAS_STATUS_SUCCESS) {
		eosFastLtPlanDestroy(plan);
		*err = eosFastLtDupStatusError("cublasLtMatrixLayoutCreate(A_lt)", st);
		return 1;
	}

	// A stored row-major: if !transA shape is [M, K] -> col-major [K, M], ld=K;
	// if transA shape is [K, M] -> col-major [M, K], ld=M.
	uint64_t aColRows = transA ? m : k;
	uint64_t aColCols = transA ? k : m;
	int64_t aLd = (int64_t)aColRows;
	st = cublasLtMatrixLayoutCreate(&plan->bDesc, aType, aColRows, aColCols, aLd);
	if (st != CUBLAS_STATUS_SUCCESS) {
		eosFastLtPlanDestroy(plan);
		*err = eosFastLtDupStatusError("cublasLtMatrixLayoutCreate(B_lt)", st);
		return 1;
	}

	// C stored row-major [M, N] -> col-major [N, M], ld=N.
	st = cublasLtMatrixLayoutCreate(&plan->cDesc, cType, n, m, (int64_t)n);
	if (st != CUBLAS_STATUS_SUCCESS) {
		eosFastLtPlanDestroy(plan);
		*err = eosFastLtDupStatusError("cublasLtMatrixLayoutCreate(C_lt)", st);
		return 1;
	}

	cublasLtMatmulPreference_t pref = NULL;
	st = cublasLtMatmulPreferenceCreate(&pref);
	if (st != CUBLAS_STATUS_SUCCESS) {
		eosFastLtPlanDestroy(plan);
		*err = eosFastLtDupStatusError("cublasLtMatmulPreferenceCreate", st);
		return 1;
	}
	uint64_t wsBytes = (uint64_t)maxWorkspaceBytes;
	st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsBytes, sizeof(wsBytes));
	if (st != CUBLAS_STATUS_SUCCESS) {
		cublasLtMatmulPreferenceDestroy(pref);
		eosFastLtPlanDestroy(plan);
		*err = eosFastLtDupStatusError("cublasLtMatmulPreferenceSetAttribute", st);
		return 1;
	}

	cublasLtMatmulHeuristicResult_t results[8];
	int returnedCount = 0;
	st = cublasLtMatmulAlgoGetHeuristic(
		handle,
		plan->opDesc,
		plan->aDesc,
		plan->bDesc,
		plan->cDesc,
		plan->cDesc,
		pref,
		8,
		results,
		&returnedCount
	);
	cublasLtMatmulPreferenceDestroy(pref);
	if (st != CUBLAS_STATUS_SUCCESS) {
		eosFastLtPlanDestroy(plan);
		*err = eosFastLtDupStatusError("cublasLtMatmulAlgoGetHeuristic", st);
		return 1;
	}

	int chosen = -1;
	for (int i = 0; i < returnedCount; ++i) {
		if (results[i].state == CUBLAS_STATUS_SUCCESS && results[i].workspaceSize <= maxWorkspaceBytes) {
			chosen = i;
			break;
		}
	}
	if (chosen < 0) {
		eosFastLtPlanDestroy(plan);
		*err = strdup("cublasLtMatmulAlgoGetHeuristic: no suitable algorithm returned");
		return 1;
	}

	plan->algo = results[chosen].algo;
	plan->workspaceSize = results[chosen].workspaceSize;
	*outPlan = plan;
	return 0;
}

static int eosFastLtExecute(
	EosCudaRuntime* rt,
	cublasLtHandle_t handle,
	const EosFastLtPlan* plan,
	uint64_t streamAddr,
	uint64_t a,
	uint64_t b,
	uint64_t c,
	CUdeviceptr workspace,
	float alpha,
	float beta,
	char** err
) {
	if (rt == NULL || handle == NULL || plan == NULL) {
		*err = strdup("eosFastLtExecute: uninitialized plan");
		return 1;
	}
	CUresult cuRes = cuCtxSetCurrent(rt->ctx);
	if (cuRes != CUDA_SUCCESS) {
		*err = eosFastLtDupCuError("cuCtxSetCurrent", cuRes);
		return 1;
	}
	CUstream execStream = streamAddr != 0 ? (CUstream)(uintptr_t)streamAddr : rt->stream;
	cublasStatus_t st = cublasLtMatmul(
		handle,
		plan->opDesc,
		&alpha,
		(const void*)(uintptr_t)b,
		plan->aDesc,
		(const void*)(uintptr_t)a,
		plan->bDesc,
		&beta,
		(const void*)(uintptr_t)c,
		plan->cDesc,
		(void*)(uintptr_t)c,
		plan->cDesc,
		&plan->algo,
		(void*)(uintptr_t)workspace,
		plan->workspaceSize,
		execStream
	);
	if (st != CUBLAS_STATUS_SUCCESS) {
		*err = eosFastLtDupStatusError("cublasLtMatmul", st);
		return 1;
	}
	return 0;
}
*/
import "C"

import (
	"fmt"
	"sync"
)

const fastCublasLtWorkspaceBytes = 32 << 20 // 32 MiB

type fastLtPlanKey struct {
	aType       C.cudaDataType_t
	bType       C.cudaDataType_t
	cType       C.cudaDataType_t
	computeType C.cublasComputeType_t
	transA      bool
	transB      bool
	m           int
	n           int
	k           int
}

// FastCublasLt wraps a cublasLt handle, a device workspace,
// and a heuristic plan cache keyed by (dtype, computeType, transA, transB, M, N, K).
type FastCublasLt struct {
	mu             sync.Mutex
	rt             *deviceRuntime
	ownsRT         bool
	handle         C.cublasLtHandle_t
	workspace      C.CUdeviceptr
	workspaceBytes int
	plans          map[fastLtPlanKey]*C.EosFastLtPlan
}

// NewFastCublasLt initializes a cublasLt engine with a pre-allocated 32 MiB workspace.
// If rt is nil, a dedicated deviceRuntime is created and owned by the returned instance.
func NewFastCublasLt(rt *deviceRuntime) (*FastCublasLt, error) {
	return newFastCublasLt(rt, fastCublasLtWorkspaceBytes)
}

// Only the serialized BERT executor starts with zero workspace. Other
// engines can capture the preallocated pointer in long-lived CUDA graphs.
func newFastCublasLt(rt *deviceRuntime, initialBytes int) (*FastCublasLt, error) {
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
	var handle C.cublasLtHandle_t
	var workspace C.CUdeviceptr
	var errStr *C.char
	if C.eosFastLtCreate(rt.ptr, &handle, &workspace, C.size_t(initialBytes), &errStr) != 0 {
		err := cStringError(errStr)
		if ownsRT {
			rt.close()
		}
		return nil, err
	}
	return &FastCublasLt{
		rt:             rt,
		ownsRT:         ownsRT,
		handle:         handle,
		workspace:      workspace,
		workspaceBytes: initialBytes,
		plans:          make(map[fastLtPlanKey]*C.EosFastLtPlan),
	}, nil
}

// Close frees all cached plans, the workspace, and the cublasLt handle.
func (lt *FastCublasLt) Close() {
	if lt == nil {
		return
	}
	lt.mu.Lock()
	for k, plan := range lt.plans {
		C.eosFastLtPlanDestroy(plan)
		delete(lt.plans, k)
	}
	handle := lt.handle
	workspace := lt.workspace
	lt.handle = nil
	lt.workspace = 0
	lt.workspaceBytes = 0
	rt := lt.rt
	ownsRT := lt.ownsRT
	lt.rt = nil
	lt.mu.Unlock()

	if rt != nil && rt.ptr != nil {
		C.eosFastLtDestroy(rt.ptr, handle, workspace)
	}
	if ownsRT && rt != nil {
		rt.close()
	}
}

func (lt *FastCublasLt) getOrCreatePlan(key fastLtPlanKey) (*C.EosFastLtPlan, error) {
	lt.mu.Lock()
	defer lt.mu.Unlock()
	if lt.handle == nil || lt.rt == nil || lt.rt.ptr == nil {
		return nil, fmt.Errorf("FastCublasLt is closed")
	}
	if plan, ok := lt.plans[key]; ok {
		return plan, nil
	}
	transAInt := C.int(0)
	if key.transA {
		transAInt = 1
	}
	transBInt := C.int(0)
	if key.transB {
		transBInt = 1
	}
	var plan *C.EosFastLtPlan
	var errStr *C.char
	rc := C.eosFastLtPlanCreate(
		lt.rt.ptr,
		lt.handle,
		C.size_t(fastCublasLtWorkspaceBytes),
		key.aType,
		key.bType,
		key.cType,
		key.computeType,
		transAInt,
		transBInt,
		C.uint64_t(key.m),
		C.uint64_t(key.n),
		C.uint64_t(key.k),
		&plan,
		&errStr,
	)
	if rc != 0 && key.computeType == C.CUBLAS_COMPUTE_32F_FAST_TF32 {
		// Fallback to CUBLAS_COMPUTE_32F if TF32 heuristic rejects an edge-case shape.
		fallbackErr := errStr
		var errStr2 *C.char
		rc2 := C.eosFastLtPlanCreate(
			lt.rt.ptr,
			lt.handle,
			C.size_t(fastCublasLtWorkspaceBytes),
			key.aType,
			key.bType,
			key.cType,
			C.CUBLAS_COMPUTE_32F,
			transAInt,
			transBInt,
			C.uint64_t(key.m),
			C.uint64_t(key.n),
			C.uint64_t(key.k),
			&plan,
			&errStr2,
		)
		if rc2 == 0 {
			_ = cStringError(fallbackErr)
			return lt.cachePlan(key, plan)
		}
		_ = cStringError(errStr2)
		return nil, cStringError(fallbackErr)
	}
	if rc != 0 {
		return nil, cStringError(errStr)
	}
	return lt.cachePlan(key, plan)
}

// Caller holds lt.mu. Preserve the full heuristic budget when selecting an
// algorithm, then grow only if that algorithm needs more temporary storage.
func (lt *FastCublasLt) cachePlan(key fastLtPlanKey, plan *C.EosFastLtPlan) (*C.EosFastLtPlan, error) {
	if n := int(plan.workspaceSize); n > lt.workspaceBytes {
		const quantum = 1 << 20
		size := (n + quantum - 1) &^ (quantum - 1)
		ptr, err := lt.rt.allocBytes(size)
		if err != nil {
			C.eosFastLtPlanDestroy(plan)
			return nil, err
		}
		if lt.workspace != 0 {
			if err := lt.rt.freeBuffer(lt.workspace); err != nil {
				_ = lt.rt.freeBuffer(ptr)
				C.eosFastLtPlanDestroy(plan)
				return nil, err
			}
		}
		lt.workspace, lt.workspaceBytes = ptr, size
	}
	lt.plans[key] = plan
	return plan, nil
}

func (lt *FastCublasLt) matMul(
	stream uintptr,
	a, b, c uint64,
	m, n, k int,
	transA, transB bool,
	alpha, beta float32,
	aType, bType, cType C.cudaDataType_t,
	computeType C.cublasComputeType_t,
) error {
	if lt == nil {
		return fmt.Errorf("FastCublasLt is nil")
	}
	if m < 0 || n < 0 || k < 0 {
		return fmt.Errorf("invalid MatMul dimensions M=%d N=%d K=%d", m, n, k)
	}
	if m == 0 || n == 0 || k == 0 {
		return nil
	}
	key := fastLtPlanKey{
		aType:       aType,
		bType:       bType,
		cType:       cType,
		computeType: computeType,
		transA:      transA,
		transB:      transB,
		m:           m,
		n:           n,
		k:           k,
	}
	plan, err := lt.getOrCreatePlan(key)
	if err != nil {
		return err
	}
	var errStr *C.char
	if C.eosFastLtExecute(
		lt.rt.ptr,
		lt.handle,
		plan,
		C.uint64_t(stream),
		C.uint64_t(a),
		C.uint64_t(b),
		C.uint64_t(c),
		lt.workspace,
		C.float(alpha),
		C.float(beta),
		&errStr,
	) != 0 {
		return cStringError(errStr)
	}
	return nil
}

// MatMulBF16 computes row-major C[M,N] = alpha * opA(A) @ opB(B) + beta * C[M,N]
// with BF16 inputs/output and FP32 accumulation (Tensor Cores).
func (lt *FastCublasLt) MatMulBF16(stream uintptr, a, b, c uint64, m, n, k int, transA, transB bool, alpha, beta float32) error {
	return lt.matMul(stream, a, b, c, m, n, k, transA, transB, alpha, beta, C.CUDA_R_16BF, C.CUDA_R_16BF, C.CUDA_R_16BF, C.CUBLAS_COMPUTE_32F)
}

// MatMulBF16ToF32 computes row-major C[M,N] = alpha * opA(A) @ opB(B) + beta * C[M,N]
// with BF16 inputs and FP32 output/accumulation.
func (lt *FastCublasLt) MatMulBF16ToF32(stream uintptr, a, b, c uint64, m, n, k int, transA, transB bool, alpha, beta float32) error {
	return lt.matMul(stream, a, b, c, m, n, k, transA, transB, alpha, beta, C.CUDA_R_16BF, C.CUDA_R_16BF, C.CUDA_R_32F, C.CUBLAS_COMPUTE_32F)
}

// MatMulTF32 computes row-major C[M,N] = alpha * opA(A) @ opB(B) + beta * C[M,N]
// with FP32 inputs/output using TF32 Tensor Cores on Ampere+ (SM 8.0+) or IEEE FP32 on Turing/older.
func (lt *FastCublasLt) MatMulTF32(stream uintptr, a, b, c uint64, m, n, k int, transA, transB bool, alpha, beta float32) error {
	computeType := C.cublasComputeType_t(C.CUBLAS_COMPUTE_32F_FAST_TF32)
	if lt != nil && lt.rt != nil && lt.rt.ptr != nil && lt.rt.ptr.major < 8 {
		computeType = C.CUBLAS_COMPUTE_32F
	}
	return lt.matMul(stream, a, b, c, m, n, k, transA, transB, alpha, beta, C.CUDA_R_32F, C.CUDA_R_32F, C.CUDA_R_32F, computeType)
}

// MatMulF32Pedantic computes row-major C[M,N] = alpha * opA(A) @ opB(B) + beta * C[M,N]
// using strict IEEE FP32 arithmetic (CUBLAS_COMPUTE_32F_PEDANTIC).
func (lt *FastCublasLt) MatMulF32Pedantic(stream uintptr, a, b, c uint64, m, n, k int, transA, transB bool, alpha, beta float32) error {
	return lt.matMul(stream, a, b, c, m, n, k, transA, transB, alpha, beta, C.CUDA_R_32F, C.CUDA_R_32F, C.CUDA_R_32F, C.CUBLAS_COMPUTE_32F_PEDANTIC)
}
