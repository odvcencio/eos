//go:build linux && cgo

package cuda

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"
	"unsafe"

	/*
	#cgo CFLAGS: -I/usr/local/cuda/include -I${SRCDIR}
	#include <stdlib.h>
	#include <stdio.h>
	#include <string.h>
	#include <cuda.h>
	#include "eos_cuda_abi.h"

	static char* eosBSDupCuErr(const char* prefix, CUresult res) {
		const char* name = NULL;
		const char* detail = NULL;
		cuGetErrorName(res, &name);
		cuGetErrorString(res, &detail);
		if (!name) name = "CU_UNKNOWN";
		if (!detail) detail = "unknown";
		size_t n = strlen(prefix) + strlen(name) + strlen(detail) + 6;
		char* out = (char*)malloc(n);
		if (out) snprintf(out, n, "%s: %s (%s)", prefix, name, detail);
		return out;
	}

	static int eosBSHostAlloc(EosCudaRuntime* rt, size_t bytes, void** outPtr, char** err) {
		if (!rt || !rt->ctx) { *err = strdup("eosBSHostAlloc: nil runtime"); return 1; }
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuCtxSetCurrent", r); return 1; }
		r = cuMemHostAlloc(outPtr, bytes, CU_MEMHOSTALLOC_PORTABLE);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuMemHostAlloc", r); return 1; }
		return 0;
	}

	static void eosBSHostFree(EosCudaRuntime* rt, void* ptr) {
		if (!ptr) return;
		if (rt && rt->ctx) cuCtxSetCurrent(rt->ctx);
		cuMemFreeHost(ptr);
	}

	static int eosBSUploadAsync(EosCudaRuntime* rt, CUdeviceptr dst, const void* src, size_t bytes, uintptr_t streamHandle, char** err) {
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuCtxSetCurrent", r); return 1; }
		r = cuMemcpyHtoDAsync(dst, src, bytes, (CUstream)streamHandle);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuMemcpyHtoDAsync", r); return 1; }
		return 0;
	}

	static int eosBSDownloadAsync(EosCudaRuntime* rt, void* dst, CUdeviceptr src, size_t bytes, uintptr_t streamHandle, char** err) {
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuCtxSetCurrent", r); return 1; }
		r = cuMemcpyDtoHAsync(dst, src, bytes, (CUstream)streamHandle);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuMemcpyDtoHAsync", r); return 1; }
		return 0;
	}

	static int eosBSStreamSync(EosCudaRuntime* rt, uintptr_t streamHandle, char** err) {
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuCtxSetCurrent", r); return 1; }
		r = cuStreamSynchronize((CUstream)streamHandle);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuStreamSynchronize", r); return 1; }
		return 0;
	}

	static int eosBSBeginCapture(EosCudaRuntime* rt, uintptr_t streamHandle, char** err) {
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuCtxSetCurrent", r); return 1; }
		r = cuStreamBeginCapture((CUstream)streamHandle, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuStreamBeginCapture", r); return 1; }
		return 0;
	}

	static int eosBSEndCapture(EosCudaRuntime* rt, uintptr_t streamHandle, CUgraph* outGraph, CUgraphExec* outExec, char** err) {
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuCtxSetCurrent", r); return 1; }
		CUgraph g = NULL;
		r = cuStreamEndCapture((CUstream)streamHandle, &g);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuStreamEndCapture", r); return 1; }
		CUgraphExec exec = NULL;
		r = cuGraphInstantiate(&exec, g, 0);
		if (r != CUDA_SUCCESS) {
			cuGraphDestroy(g);
			*err = eosBSDupCuErr("cuGraphInstantiate", r);
			return 1;
		}
		*outGraph = g;
		*outExec = exec;
		return 0;
	}

	static int eosBSLaunchGraph(EosCudaRuntime* rt, CUgraphExec exec, uintptr_t streamHandle, char** err) {
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuCtxSetCurrent", r); return 1; }
		r = cuGraphLaunch(exec, (CUstream)streamHandle);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuGraphLaunch", r); return 1; }
		return 0;
	}

	static void eosBSDestroyGraph(EosCudaRuntime* rt, CUgraph g, CUgraphExec exec) {
		if (rt && rt->ctx) cuCtxSetCurrent(rt->ctx);
		if (exec) cuGraphExecDestroy(exec);
		if (g) cuGraphDestroy(g);
	}

	static int eosBSAllocBytes(EosCudaRuntime* rt, size_t bytes, CUdeviceptr* outPtr, char** err) {
		if (!rt || !rt->ctx) { *err = strdup("eosBSAllocBytes: nil runtime"); return 1; }
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuCtxSetCurrent", r); return 1; }
		r = cuMemAlloc(outPtr, bytes);
		if (r != CUDA_SUCCESS) { *err = eosBSDupCuErr("cuMemAlloc", r); return 1; }
		return 0;
	}
	*/
	"C"
)

// MaxBatchDecoderSlots is the maximum number of concurrent KV slots supported
// by FastDecoderCUDA.ForwardEmbeddingsBatch.
const MaxBatchDecoderSlots = 16

const decoderBatchSlotsSource = `
#ifndef NULL
#define NULL 0
#endif

static __device__ __forceinline__ float bs_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

extern "C" __global__ void eos_dec_bs_rmsnorm_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Out,
    int C,
    float eps
) {
    int b = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;
    const float* xRow = X + (size_t)b * (size_t)C;
    float* oRow = Out + (size_t)b * (size_t)C;
    float sum = 0.0f;
    for (int i = tid; i < C; i += 256) {
        float v = xRow[i];
        sum = fmaf(v, v, sum);
    }
    sum = bs_warp_sum(sum);
    __shared__ float smem[8];
    if (lane == 0) smem[warpId] = sum;
    __syncthreads();
    if (warpId == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = bs_warp_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s / (float)C + eps);
    }
    __syncthreads();
    float inv = smem[0];
    if (W != NULL) {
        for (int i = tid; i < C; i += 256) {
            oRow[i] = xRow[i] * inv * __ldg(W + i);
        }
    } else {
        for (int i = tid; i < C; i += 256) {
            oRow[i] = xRow[i] * inv;
        }
    }
}

extern "C" __global__ void eos_dec_bs_add_rmsnorm_f32(
    float* __restrict__ X,
    const float* __restrict__ Delta,
    const float* __restrict__ W,
    float* __restrict__ Out,
    int C,
    float eps
) {
    int b = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;
    float* xRow = X + (size_t)b * (size_t)C;
    const float* dRow = Delta + (size_t)b * (size_t)C;
    float* oRow = Out + (size_t)b * (size_t)C;
    float sum = 0.0f;
    for (int i = tid; i < C; i += 256) {
        float v = xRow[i] + dRow[i];
        xRow[i] = v;
        sum = fmaf(v, v, sum);
    }
    sum = bs_warp_sum(sum);
    __shared__ float smem[8];
    if (lane == 0) smem[warpId] = sum;
    __syncthreads();
    if (warpId == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = bs_warp_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s / (float)C + eps);
    }
    __syncthreads();
    float inv = smem[0];
    if (W != NULL) {
        for (int i = tid; i < C; i += 256) {
            oRow[i] = xRow[i] * inv * __ldg(W + i);
        }
    } else {
        for (int i = tid; i < C; i += 256) {
            oRow[i] = xRow[i] * inv;
        }
    }
}

extern "C" __global__ void eos_dec_bs_swiglu_f32(
    float* __restrict__ Gate,
    const float* __restrict__ Up,
    int B,
    int I
) {
    int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int total = B * I;
    if (idx < total) {
        float g = Gate[idx];
        float s = g / (1.0f + expf(-g));
        Gate[idx] = s * Up[idx];
    }
}

extern "C" __global__ void eos_dec_bs_softcap_f32(
    float* __restrict__ Logits,
    int B,
    int V,
    float cap
) {
    int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int total = B * V;
    if (idx < total) {
        float inv = 1.0f / cap;
        Logits[idx] = tanhf(Logits[idx] * inv) * cap;
    }
}

// Multi-slot fused QK RMSNorm + NeoX RoPE + KV cache append.
// Reads per-slot kCachePtrs[b], vCachePtrs[b], kvLayerStrides[b] (in floats), seqLens[b].
// Padding slots with kCachePtrs[b] == 0 are skipped cleanly.
extern "C" __global__ void eos_dec_bs_qknorm_rope_kv_f32(
    float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const unsigned long long* __restrict__ kCachePtrs,
    const unsigned long long* __restrict__ vCachePtrs,
    const unsigned long long* __restrict__ kvLayerStrides,
    const int* __restrict__ seqLens,
    int layerIdx,
    const float* __restrict__ qNorm,
    const float* __restrict__ kNorm,
    const float* __restrict__ cosTable,
    const float* __restrict__ sinTable,
    int B,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float eps
) {
    __shared__ float sBuf[4][512];
    int totalHeads = numQHeads + numKVHeads;
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int gh = (int)blockIdx.x * 4 + warpId;
    if (gh >= totalHeads * B) return;
    int b = gh / totalHeads;
    int h = gh - b * totalHeads;

    unsigned long long kBaseAddr = kCachePtrs[b];
    if (kBaseAddr == 0ULL) return;
    unsigned long long vBaseAddr = vCachePtrs[b];
    unsigned long long layerOff = kvLayerStrides[b] * (unsigned long long)layerIdx;
    float* kCache = (float*)kBaseAddr + layerOff;
    float* vCache = (float*)vBaseAddr + layerOff;
    int pos = seqLens[b];
    int half = headDim >> 1;
    const float* cs = cosTable + (size_t)pos * (size_t)half;
    const float* sn = sinTable + (size_t)pos * (size_t)half;

    if (h < numQHeads) {
        int qDim = numQHeads * headDim;
        float* qh = Q + (size_t)b * (size_t)qDim + (size_t)h * (size_t)headDim;
        if (qNorm != NULL) {
            float vsum = 0.0f;
            for (int d = lane; d < headDim; d += 32) {
                float v = qh[d];
                vsum = fmaf(v, v, vsum);
                sBuf[warpId][d] = v;
            }
            vsum = bs_warp_sum(vsum);
            float inv = rsqrtf(vsum / (float)headDim + eps);
            for (int d = lane; d < headDim; d += 32) {
                sBuf[warpId][d] *= inv * __ldg(qNorm + d);
            }
        } else {
            for (int d = lane; d < headDim; d += 32) {
                sBuf[warpId][d] = qh[d];
            }
        }
        __syncwarp();
        for (int i = lane; i < half; i += 32) {
            float x0 = sBuf[warpId][i];
            float x1 = sBuf[warpId][i + half];
            float c = __ldg(cs + i);
            float s = __ldg(sn + i);
            qh[i] = x0 * c - x1 * s;
            qh[i + half] = x1 * c + x0 * s;
        }
    } else {
        int kh = h - numQHeads;
        int kvDim = numKVHeads * headDim;
        const float* srcK = K + (size_t)b * (size_t)kvDim + (size_t)kh * (size_t)headDim;
        const float* srcV = V + (size_t)b * (size_t)kvDim + (size_t)kh * (size_t)headDim;
        float* dstK = kCache + (size_t)pos * (size_t)kvDim + (size_t)kh * (size_t)headDim;
        float* dstV = vCache + (size_t)pos * (size_t)kvDim + (size_t)kh * (size_t)headDim;
        if (kNorm != NULL) {
            float vsum = 0.0f;
            for (int d = lane; d < headDim; d += 32) {
                float v = srcK[d];
                vsum = fmaf(v, v, vsum);
                sBuf[warpId][d] = v;
            }
            vsum = bs_warp_sum(vsum);
            float inv = rsqrtf(vsum / (float)headDim + eps);
            for (int d = lane; d < headDim; d += 32) {
                sBuf[warpId][d] *= inv * __ldg(kNorm + d);
            }
        } else {
            for (int d = lane; d < headDim; d += 32) {
                sBuf[warpId][d] = srcK[d];
            }
        }
        __syncwarp();
        for (int i = lane; i < half; i += 32) {
            float x0 = sBuf[warpId][i];
            float x1 = sBuf[warpId][i + half];
            float c = __ldg(cs + i);
            float s = __ldg(sn + i);
            dstK[i] = x0 * c - x1 * s;
            dstK[i + half] = x1 * c + x0 * s;
        }
        for (int d = lane; d < headDim; d += 32) {
            dstV[d] = srcV[d];
        }
    }
}

// Multi-slot GQA decode attention (8 warps / CTA, 1 CTA per (b, qh)).
// Supports headDim <= 256, optional sliding window, and per-slot KV pointers / seqLens.
extern "C" __global__ void eos_dec_bs_attn_decode_f32(
    const float* __restrict__ Q,
    const unsigned long long* __restrict__ kCachePtrs,
    const unsigned long long* __restrict__ vCachePtrs,
    const unsigned long long* __restrict__ kvLayerStrides,
    const int* __restrict__ seqLens,
    int layerIdx,
    float* __restrict__ Out,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float scale,
    int window
) {
    int bid = (int)blockIdx.x;
    int b = bid / numQHeads;
    int qh = bid - b * numQHeads;

    unsigned long long kBaseAddr = kCachePtrs[b];
    if (kBaseAddr == 0ULL) return;
    unsigned long long vBaseAddr = vCachePtrs[b];
    unsigned long long layerOff = kvLayerStrides[b] * (unsigned long long)layerIdx;
    const float* kCache = (const float*)kBaseAddr + layerOff;
    const float* vCache = (const float*)vBaseAddr + layerOff;
    int cacheLen = seqLens[b] + 1;
    int headsPerKV = numQHeads / numKVHeads;
    int kvh = qh / headsPerKV;
    int kMin = (window > 0 && cacheLen > window) ? (cacheLen - window) : 0;

    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    int qDim = numQHeads * headDim;
    size_t qBase = (size_t)b * (size_t)qDim + (size_t)qh * (size_t)headDim;
    const float* qRow = Q + qBase;
    float* oRow = Out + qBase;

    float m_w = -1e30f;
    float l_w = 0.0f;
    __shared__ float smemM[8];
    __shared__ float smemL[8];
    __shared__ float smemO[8 * 256];
    float* myO = smemO + warpId * 256;
    for (int d = lane; d < headDim; d += 32) myO[d] = 0.0f;
    __syncwarp();

    for (int t = kMin + warpId; t < cacheLen; t += 8) {
        size_t kvBase = ((size_t)t * (size_t)numKVHeads + (size_t)kvh) * (size_t)headDim;
        float part = 0.0f;
        for (int d = lane; d < headDim; d += 32) {
            part = fmaf(__ldg(qRow + d), __ldg(kCache + kvBase + d), part);
        }
        part = bs_warp_sum(part);
        float s = part * scale;
        float m_new = fmaxf(m_w, s);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(s - m_new);
        for (int d = lane; d < headDim; d += 32) {
            myO[d] = fmaf(p, __ldg(vCache + kvBase + d), myO[d] * alpha);
        }
        m_w = m_new;
        l_w = l_w * alpha + p;
    }
    if (lane == 0) {
        smemM[warpId] = m_w;
        smemL[warpId] = l_w;
    }
    __syncthreads();

    float m_g = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (smemL[w] > 0.0f) m_g = fmaxf(m_g, smemM[w]);
    }
    float l_g = 0.0f;
    float wSc[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (smemL[w] > 0.0f) {
            wSc[w] = expf(smemM[w] - m_g);
            l_g += smemL[w] * wSc[w];
        } else {
            wSc[w] = 0.0f;
        }
    }
    float invL = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;
    for (int d = tid; d < headDim; d += 256) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (wSc[w] > 0.0f) acc = fmaf(wSc[w], smemO[w * 256 + d], acc);
        }
        oRow[d] = acc * invL;
    }
}

// ---------- Batched Linear Kernels (Pure FP32 FMA, shared weight loads) ----------
// 4 warps/CTA (128 threads), 1 output row/warp = 4 rows/CTA.
// Template-like specializations for TILE_B = 2, 4, 8, 16 via compile-time macro.
// Shared memory caches x[0..TB-1][k0..k0+31] across all 4 warps so each weight
// value loaded from DRAM is reused across TB batch rows with zero redundant X loads.

#define DEFINE_BS_GEMM_F32(NAME, TB) \
extern "C" __global__ void NAME( \
    const float* __restrict__ W, \
    const float* __restrict__ X, \
    const float* __restrict__ bias, \
    float* __restrict__ Out, \
    int outDim, \
    int inDim \
) { \
    __shared__ float sX[TB][32]; \
    int tid = (int)threadIdx.x; \
    int warpId = tid >> 5; \
    int lane = tid & 31; \
    int row = (int)blockIdx.x * 4 + warpId; \
    int bBase = (int)blockIdx.y * TB; \
    bool validRow = (row < outDim); \
    const float* wRow = validRow ? (W + (size_t)row * (size_t)inDim) : W; \
    float acc[TB]; \
    _Pragma("unroll") \
    for (int b = 0; b < TB; ++b) acc[b] = 0.0f; \
    for (int k0 = 0; k0 < inDim; k0 += 32) { \
        for (int idx = tid; idx < TB * 32; idx += 128) { \
            int bi = idx >> 5; \
            int ki = idx & 31; \
            int kc = k0 + ki; \
            sX[bi][ki] = (kc < inDim) ? __ldg(X + (size_t)(bBase + bi) * (size_t)inDim + (size_t)kc) : 0.0f; \
        } \
        __syncthreads(); \
        if (validRow) { \
            int kc = k0 + lane; \
            if (kc < inDim) { \
                float wv = __ldg(wRow + kc); \
                _Pragma("unroll") \
                for (int b = 0; b < TB; ++b) { \
                    acc[b] = fmaf(wv, sX[b][lane], acc[b]); \
                } \
            } \
        } \
        __syncthreads(); \
    } \
    if (validRow) { \
        float bv = (bias != NULL) ? __ldg(bias + row) : 0.0f; \
        _Pragma("unroll") \
        for (int b = 0; b < TB; ++b) { \
            float s = bs_warp_sum(acc[b]); \
            if (lane == 0) { \
                Out[(size_t)(bBase + b) * (size_t)outDim + (size_t)row] = s + bv; \
            } \
        } \
    } \
}

#define DEFINE_BS_GEMM_Q8(NAME, TB) \
extern "C" __global__ void NAME( \
    const signed char* __restrict__ W, \
    const float* __restrict__ scales, \
    const float* __restrict__ X, \
    const float* __restrict__ bias, \
    float* __restrict__ Out, \
    int outDim, \
    int inDim, \
    int groupSize \
) { \
    __shared__ float sX[TB][32]; \
    int tid = (int)threadIdx.x; \
    int warpId = tid >> 5; \
    int lane = tid & 31; \
    int row = (int)blockIdx.x * 4 + warpId; \
    int bBase = (int)blockIdx.y * TB; \
    bool validRow = (row < outDim); \
    int gpr = (inDim + groupSize - 1) / groupSize; \
    const signed char* wRow = validRow ? (W + (size_t)row * (size_t)inDim) : W; \
    const float* scRow = validRow ? (scales + (size_t)row * (size_t)gpr) : scales; \
    bool perRowScale = (gpr == 1); \
    bool pow2GS = (!perRowScale && groupSize > 0 && ((groupSize & (groupSize - 1)) == 0)); \
    int gShift = pow2GS ? (__ffs(groupSize) - 1) : 0; \
    float acc[TB]; \
    _Pragma("unroll") \
    for (int b = 0; b < TB; ++b) acc[b] = 0.0f; \
    for (int k0 = 0; k0 < inDim; k0 += 32) { \
        for (int idx = tid; idx < TB * 32; idx += 128) { \
            int bi = idx >> 5; \
            int ki = idx & 31; \
            int kc = k0 + ki; \
            sX[bi][ki] = (kc < inDim) ? __ldg(X + (size_t)(bBase + bi) * (size_t)inDim + (size_t)kc) : 0.0f; \
        } \
        __syncthreads(); \
        if (validRow) { \
            int kc = k0 + lane; \
            if (kc < inDim) { \
                int g = perRowScale ? 0 : (pow2GS ? (kc >> gShift) : (kc / groupSize)); \
                float wv = (float)__ldg(wRow + kc) * __ldg(scRow + g); \
                _Pragma("unroll") \
                for (int b = 0; b < TB; ++b) { \
                    acc[b] = fmaf(wv, sX[b][lane], acc[b]); \
                } \
            } \
        } \
        __syncthreads(); \
    } \
    if (validRow) { \
        float bv = (bias != NULL) ? __ldg(bias + row) : 0.0f; \
        _Pragma("unroll") \
        for (int b = 0; b < TB; ++b) { \
            float s = bs_warp_sum(acc[b]); \
            if (lane == 0) { \
                Out[(size_t)(bBase + b) * (size_t)outDim + (size_t)row] = s + bv; \
            } \
        } \
    } \
}

#define DEFINE_BS_GEMM_Q4(NAME, TB) \
extern "C" __global__ void NAME( \
    const unsigned char* __restrict__ W, \
    const float* __restrict__ scales, \
    const float* __restrict__ X, \
    const float* __restrict__ bias, \
    float* __restrict__ Out, \
    int outDim, \
    int inDim, \
    int groupSize \
) { \
    __shared__ float sX[TB][32]; \
    int tid = (int)threadIdx.x; \
    int warpId = tid >> 5; \
    int lane = tid & 31; \
    int row = (int)blockIdx.x * 4 + warpId; \
    int bBase = (int)blockIdx.y * TB; \
    bool validRow = (row < outDim); \
    int bpr = (inDim + 1) >> 1; \
    int gpr = (inDim + groupSize - 1) / groupSize; \
    const unsigned char* wRow = validRow ? (W + (size_t)row * (size_t)bpr) : W; \
    const float* scRow = validRow ? (scales + (size_t)row * (size_t)gpr) : scales; \
    bool perRowScale = (gpr == 1); \
    bool pow2GS = (!perRowScale && groupSize > 0 && ((groupSize & (groupSize - 1)) == 0)); \
    int gShift = pow2GS ? (__ffs(groupSize) - 1) : 0; \
    float acc[TB]; \
    _Pragma("unroll") \
    for (int b = 0; b < TB; ++b) acc[b] = 0.0f; \
    for (int k0 = 0; k0 < inDim; k0 += 32) { \
        for (int idx = tid; idx < TB * 32; idx += 128) { \
            int bi = idx >> 5; \
            int ki = idx & 31; \
            int kc = k0 + ki; \
            sX[bi][ki] = (kc < inDim) ? __ldg(X + (size_t)(bBase + bi) * (size_t)inDim + (size_t)kc) : 0.0f; \
        } \
        __syncthreads(); \
        if (validRow) { \
            int kc = k0 + lane; \
            if (kc < inDim) { \
                int g = perRowScale ? 0 : (pow2GS ? (kc >> gShift) : (kc / groupSize)); \
                unsigned char bv = __ldg(wRow + (kc >> 1)); \
                int nib = ((kc & 1) == 0) ? (int)(bv & 0x0Fu) : (int)(bv >> 4); \
                float wv = (float)(nib - 8) * __ldg(scRow + g); \
                _Pragma("unroll") \
                for (int b = 0; b < TB; ++b) { \
                    acc[b] = fmaf(wv, sX[b][lane], acc[b]); \
                } \
            } \
        } \
        __syncthreads(); \
    } \
    if (validRow) { \
        float bv = (bias != NULL) ? __ldg(bias + row) : 0.0f; \
        _Pragma("unroll") \
        for (int b = 0; b < TB; ++b) { \
            float s = bs_warp_sum(acc[b]); \
            if (lane == 0) { \
                Out[(size_t)(bBase + b) * (size_t)outDim + (size_t)row] = s + bv; \
            } \
        } \
    } \
}

// Vectorized tiled GEMM for aligned dims (BK=128/256):
// Uses shared memory sX[TB][BK] for f32/q8/q4 (proved faster than direct L1 on both
// RTX 5070 Ti and M4 Pro for B=4/8/16), with scale factored outside each 4/8-elem dot.
#define DEFINE_BS_GEMM_F32_V4(NAME, TB) \
extern "C" __global__ void NAME( \
    const float* __restrict__ W, \
    const float* __restrict__ X, \
    const float* __restrict__ bias, \
    float* __restrict__ Out, \
    int outDim, \
    int inDim \
) { \
    __shared__ float sX[TB][128]; \
    int tid = (int)threadIdx.x; \
    int warpId = tid >> 5; \
    int lane = tid & 31; \
    int row = (int)blockIdx.x * 4 + warpId; \
    bool validRow = (row < outDim); \
    const float* wRow = validRow ? (W + (size_t)row * (size_t)inDim) : W; \
    float acc[TB]; \
    _Pragma("unroll") \
    for (int b = 0; b < TB; ++b) acc[b] = 0.0f; \
    int vecN = inDim >> 2; \
    for (int k0 = 0; k0 < inDim; k0 += 128) { \
        for (int idx = tid; idx < TB * 32; idx += 128) { \
            int bi = idx >> 5; \
            int ki = idx & 31; \
            float4 xv = __ldg((const float4*)(X + (size_t)bi * (size_t)inDim + (size_t)k0) + ki); \
            *(float4*)&sX[bi][ki << 2] = xv; \
        } \
        __syncthreads(); \
        if (validRow) { \
            int wi = (k0 >> 2) + lane; \
            if (wi < vecN) { \
                float4 wv = __ldg((const float4*)wRow + wi); \
                int kl = lane << 2; \
                _Pragma("unroll") \
                for (int b = 0; b < TB; ++b) { \
                    float4 xv = *(const float4*)&sX[b][kl]; \
                    acc[b] = fmaf(wv.x, xv.x, acc[b]); \
                    acc[b] = fmaf(wv.y, xv.y, acc[b]); \
                    acc[b] = fmaf(wv.z, xv.z, acc[b]); \
                    acc[b] = fmaf(wv.w, xv.w, acc[b]); \
                } \
            } \
        } \
        __syncthreads(); \
    } \
    if (validRow) { \
        float bv = (bias != NULL) ? __ldg(bias + row) : 0.0f; \
        _Pragma("unroll") \
        for (int b = 0; b < TB; ++b) { \
            float s = bs_warp_sum(acc[b]); \
            if (lane == 0) { \
                Out[(size_t)b * (size_t)outDim + (size_t)row] = s + bv; \
            } \
        } \
    } \
}

#define DEFINE_BS_GEMM_Q8_V4(NAME, TB) \
extern "C" __global__ void NAME( \
    const signed char* __restrict__ W, \
    const float* __restrict__ scales, \
    const float* __restrict__ X, \
    const float* __restrict__ bias, \
    float* __restrict__ Out, \
    int outDim, \
    int inDim, \
    int groupSize \
) { \
    __shared__ float sX[TB][128]; \
    int tid = (int)threadIdx.x; \
    int warpId = tid >> 5; \
    int lane = tid & 31; \
    int row = (int)blockIdx.x * 4 + warpId; \
    bool validRow = (row < outDim); \
    int gpr = (inDim + groupSize - 1) / groupSize; \
    const signed char* wRow = validRow ? (W + (size_t)row * (size_t)inDim) : W; \
    const float* scRow = validRow ? (scales + (size_t)row * (size_t)gpr) : scales; \
    bool perRowScale = (gpr == 1); \
    int gShift = (perRowScale) ? 0 : (__ffs(groupSize) - 1); \
    float acc[TB]; \
    _Pragma("unroll") \
    for (int b = 0; b < TB; ++b) acc[b] = 0.0f; \
    for (int k0 = 0; k0 < inDim; k0 += 128) { \
        for (int idx = tid; idx < TB * 32; idx += 128) { \
            int bi = idx >> 5; \
            int ki = idx & 31; \
            float4 xv = __ldg((const float4*)(X + (size_t)bi * (size_t)inDim + (size_t)k0) + ki); \
            *(float4*)&sX[bi][ki << 2] = xv; \
        } \
        __syncthreads(); \
        if (validRow) { \
            int kc = k0 + (lane << 2); \
            int g = perRowScale ? 0 : (kc >> gShift); \
            float sc = __ldg(scRow + g); \
            char4 q = __ldg((const char4*)(wRow + kc)); \
            float w0 = (float)q.x, w1 = (float)q.y, w2 = (float)q.z, w3 = (float)q.w; \
            int kl = lane << 2; \
            _Pragma("unroll") \
            for (int b = 0; b < TB; ++b) { \
                float4 xv = *(const float4*)&sX[b][kl]; \
                float d = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w))); \
                acc[b] = fmaf(sc, d, acc[b]); \
            } \
        } \
        __syncthreads(); \
    } \
    if (validRow) { \
        float bv = (bias != NULL) ? __ldg(bias + row) : 0.0f; \
        _Pragma("unroll") \
        for (int b = 0; b < TB; ++b) { \
            float s = bs_warp_sum(acc[b]); \
            if (lane == 0) { \
                Out[(size_t)b * (size_t)outDim + (size_t)row] = s + bv; \
            } \
        } \
    } \
}

#define DEFINE_BS_GEMM_Q4_V8(NAME, TB) \
extern "C" __global__ void NAME( \
    const unsigned char* __restrict__ W, \
    const float* __restrict__ scales, \
    const float* __restrict__ X, \
    const float* __restrict__ bias, \
    float* __restrict__ Out, \
    int outDim, \
    int inDim, \
    int groupSize \
) { \
    __shared__ float sX[TB][256]; \
    int tid = (int)threadIdx.x; \
    int warpId = tid >> 5; \
    int lane = tid & 31; \
    int row = (int)blockIdx.x * 4 + warpId; \
    bool validRow = (row < outDim); \
    int bpr = inDim >> 1; \
    int gpr = (inDim + groupSize - 1) / groupSize; \
    const unsigned char* wRow = validRow ? (W + (size_t)row * (size_t)bpr) : W; \
    const float* scRow = validRow ? (scales + (size_t)row * (size_t)gpr) : scales; \
    bool perRowScale = (gpr == 1); \
    int gShift = (perRowScale) ? 0 : (__ffs(groupSize) - 1); \
    float acc[TB]; \
    _Pragma("unroll") \
    for (int b = 0; b < TB; ++b) acc[b] = 0.0f; \
    for (int k0 = 0; k0 < inDim; k0 += 256) { \
        for (int idx = tid; idx < TB * 64; idx += 128) { \
            int bi = idx >> 6; \
            int ki = idx & 63; \
            float4 xv = __ldg((const float4*)(X + (size_t)bi * (size_t)inDim + (size_t)k0) + ki); \
            *(float4*)&sX[bi][ki << 2] = xv; \
        } \
        __syncthreads(); \
        if (validRow) { \
            int kc = k0 + (lane << 3); \
            int g = perRowScale ? 0 : (kc >> gShift); \
            float sc = __ldg(scRow + g); \
            unsigned int packed = __ldg((const unsigned int*)(wRow + (kc >> 1))); \
            float w0 = (float)((int)(packed & 0x0Fu) - 8); \
            float w1 = (float)((int)((packed >> 4) & 0x0Fu) - 8); \
            float w2 = (float)((int)((packed >> 8) & 0x0Fu) - 8); \
            float w3 = (float)((int)((packed >> 12) & 0x0Fu) - 8); \
            float w4 = (float)((int)((packed >> 16) & 0x0Fu) - 8); \
            float w5 = (float)((int)((packed >> 20) & 0x0Fu) - 8); \
            float w6 = (float)((int)((packed >> 24) & 0x0Fu) - 8); \
            float w7 = (float)((int)((packed >> 28) & 0x0Fu) - 8); \
            int kl = lane << 3; \
            _Pragma("unroll") \
            for (int b = 0; b < TB; ++b) { \
                float4 xa = *(const float4*)&sX[b][kl]; \
                float4 xb = *(const float4*)&sX[b][kl + 4]; \
                float d = fmaf(w0, xa.x, fmaf(w1, xa.y, fmaf(w2, xa.z, fmaf(w3, xa.w, fmaf(w4, xb.x, fmaf(w5, xb.y, fmaf(w6, xb.z, w7 * xb.w))))))); \
                acc[b] = fmaf(sc, d, acc[b]); \
            } \
        } \
        __syncthreads(); \
    } \
    if (validRow) { \
        float bv = (bias != NULL) ? __ldg(bias + row) : 0.0f; \
        _Pragma("unroll") \
        for (int b = 0; b < TB; ++b) { \
            float s = bs_warp_sum(acc[b]); \
            if (lane == 0) { \
                Out[(size_t)b * (size_t)outDim + (size_t)row] = s + bv; \
            } \
        } \
    } \
}

#define DEFINE_BS_GATE_UP_Q4_V8(NAME, TB) \
extern "C" __global__ void NAME( \
    const unsigned char* __restrict__ WG, \
    const float* __restrict__ sG, \
    const unsigned char* __restrict__ WU, \
    const float* __restrict__ sU, \
    const float* __restrict__ X, \
    float* __restrict__ Out, \
    int outDim, \
    int inDim, \
    int groupSize \
) { \
    __shared__ float sX[TB][256]; \
    int tid = (int)threadIdx.x; \
    int warpId = tid >> 5; \
    int lane = tid & 31; \
    int row = (int)blockIdx.x * 4 + warpId; \
    bool validRow = (row < outDim); \
    int bpr = inDim >> 1; \
    int gpr = (inDim + groupSize - 1) / groupSize; \
    const unsigned char* wgRow = validRow ? (WG + (size_t)row * (size_t)bpr) : WG; \
    const unsigned char* wuRow = validRow ? (WU + (size_t)row * (size_t)bpr) : WU; \
    const float* sgRow = validRow ? (sG + (size_t)row * (size_t)gpr) : sG; \
    const float* suRow = validRow ? (sU + (size_t)row * (size_t)gpr) : sU; \
    bool perRowScale = (gpr == 1); \
    int gShift = (perRowScale) ? 0 : (__ffs(groupSize) - 1); \
    float ag[TB], au[TB]; \
    _Pragma("unroll") \
    for (int b = 0; b < TB; ++b) { ag[b] = 0.0f; au[b] = 0.0f; } \
    for (int k0 = 0; k0 < inDim; k0 += 256) { \
        for (int idx = tid; idx < TB * 64; idx += 128) { \
            int bi = idx >> 6; \
            int ki = idx & 63; \
            float4 xv = __ldg((const float4*)(X + (size_t)bi * (size_t)inDim + (size_t)k0) + ki); \
            *(float4*)&sX[bi][ki << 2] = xv; \
        } \
        __syncthreads(); \
        if (validRow) { \
            int kc = k0 + (lane << 3); \
            int g = perRowScale ? 0 : (kc >> gShift); \
            float scg = __ldg(sgRow + g); \
            float scu = __ldg(suRow + g); \
            unsigned int pg = __ldg((const unsigned int*)(wgRow + (kc >> 1))); \
            unsigned int pu = __ldg((const unsigned int*)(wuRow + (kc >> 1))); \
            float gw[8], uw[8]; \
            _Pragma("unroll") \
            for (int i = 0; i < 8; ++i) { \
                gw[i] = (float)((int)((pg >> (i * 4)) & 0x0Fu) - 8); \
                uw[i] = (float)((int)((pu >> (i * 4)) & 0x0Fu) - 8); \
            } \
            int kl = lane << 3; \
            _Pragma("unroll") \
            for (int b = 0; b < TB; ++b) { \
                float4 xa = *(const float4*)&sX[b][kl]; \
                float4 xb = *(const float4*)&sX[b][kl + 4]; \
                float dg = fmaf(gw[0], xa.x, fmaf(gw[1], xa.y, fmaf(gw[2], xa.z, fmaf(gw[3], xa.w, fmaf(gw[4], xb.x, fmaf(gw[5], xb.y, fmaf(gw[6], xb.z, gw[7] * xb.w))))))); \
                float du = fmaf(uw[0], xa.x, fmaf(uw[1], xa.y, fmaf(uw[2], xa.z, fmaf(uw[3], xa.w, fmaf(uw[4], xb.x, fmaf(uw[5], xb.y, fmaf(uw[6], xb.z, uw[7] * xb.w))))))); \
                ag[b] = fmaf(scg, dg, ag[b]); \
                au[b] = fmaf(scu, du, au[b]); \
            } \
        } \
        __syncthreads(); \
    } \
    if (validRow) { \
        _Pragma("unroll") \
        for (int b = 0; b < TB; ++b) { \
            float sgv = bs_warp_sum(ag[b]); \
            float suv = bs_warp_sum(au[b]); \
            if (lane == 0) { \
                float silu = sgv / (1.0f + expf(-sgv)); \
                Out[(size_t)b * (size_t)outDim + (size_t)row] = silu * suv; \
            } \
        } \
    } \
}

#define DEFINE_BS_GATE_UP_Q8_V4(NAME, TB) \
extern "C" __global__ void NAME( \
    const signed char* __restrict__ WG, \
    const float* __restrict__ sG, \
    const signed char* __restrict__ WU, \
    const float* __restrict__ sU, \
    const float* __restrict__ X, \
    float* __restrict__ Out, \
    int outDim, \
    int inDim, \
    int groupSize \
) { \
    __shared__ float sX[TB][128]; \
    int tid = (int)threadIdx.x; \
    int warpId = tid >> 5; \
    int lane = tid & 31; \
    int row = (int)blockIdx.x * 4 + warpId; \
    bool validRow = (row < outDim); \
    int gpr = (inDim + groupSize - 1) / groupSize; \
    const signed char* wgRow = validRow ? (WG + (size_t)row * (size_t)inDim) : WG; \
    const signed char* wuRow = validRow ? (WU + (size_t)row * (size_t)inDim) : WU; \
    const float* sgRow = validRow ? (sG + (size_t)row * (size_t)gpr) : sG; \
    const float* suRow = validRow ? (sU + (size_t)row * (size_t)gpr) : sU; \
    bool perRowScale = (gpr == 1); \
    int gShift = (perRowScale) ? 0 : (__ffs(groupSize) - 1); \
    float ag[TB], au[TB]; \
    _Pragma("unroll") \
    for (int b = 0; b < TB; ++b) { ag[b] = 0.0f; au[b] = 0.0f; } \
    for (int k0 = 0; k0 < inDim; k0 += 128) { \
        for (int idx = tid; idx < TB * 32; idx += 128) { \
            int bi = idx >> 5; \
            int ki = idx & 31; \
            float4 xv = __ldg((const float4*)(X + (size_t)bi * (size_t)inDim + (size_t)k0) + ki); \
            *(float4*)&sX[bi][ki << 2] = xv; \
        } \
        __syncthreads(); \
        if (validRow) { \
            int kc = k0 + (lane << 2); \
            int g = perRowScale ? 0 : (kc >> gShift); \
            float scg = __ldg(sgRow + g); \
            float scu = __ldg(suRow + g); \
            char4 qg = __ldg((const char4*)(wgRow + kc)); \
            char4 qu = __ldg((const char4*)(wuRow + kc)); \
            float g0 = (float)qg.x, g1 = (float)qg.y, g2 = (float)qg.z, g3 = (float)qg.w; \
            float u0 = (float)qu.x, u1 = (float)qu.y, u2 = (float)qu.z, u3 = (float)qu.w; \
            int kl = lane << 2; \
            _Pragma("unroll") \
            for (int b = 0; b < TB; ++b) { \
                float4 xv = *(const float4*)&sX[b][kl]; \
                float dg = fmaf(g0, xv.x, fmaf(g1, xv.y, fmaf(g2, xv.z, g3 * xv.w))); \
                float du = fmaf(u0, xv.x, fmaf(u1, xv.y, fmaf(u2, xv.z, u3 * xv.w))); \
                ag[b] = fmaf(scg, dg, ag[b]); \
                au[b] = fmaf(scu, du, au[b]); \
            } \
        } \
        __syncthreads(); \
    } \
    if (validRow) { \
        _Pragma("unroll") \
        for (int b = 0; b < TB; ++b) { \
            float sgv = bs_warp_sum(ag[b]); \
            float suv = bs_warp_sum(au[b]); \
            if (lane == 0) { \
                float silu = sgv / (1.0f + expf(-sgv)); \
                Out[(size_t)b * (size_t)outDim + (size_t)row] = silu * suv; \
            } \
        } \
    } \
}

DEFINE_BS_GEMM_F32(eos_dec_bs_gemm_f32_b2, 2)
DEFINE_BS_GEMM_F32(eos_dec_bs_gemm_f32_b4, 4)
DEFINE_BS_GEMM_F32(eos_dec_bs_gemm_f32_b8, 8)
DEFINE_BS_GEMM_F32(eos_dec_bs_gemm_f32_b16, 16)
DEFINE_BS_GEMM_Q8(eos_dec_bs_gemm_q8_b2, 2)
DEFINE_BS_GEMM_Q8(eos_dec_bs_gemm_q8_b4, 4)
DEFINE_BS_GEMM_Q8(eos_dec_bs_gemm_q8_b8, 8)
DEFINE_BS_GEMM_Q8(eos_dec_bs_gemm_q8_b16, 16)
DEFINE_BS_GEMM_Q4(eos_dec_bs_gemm_q4_b2, 2)
DEFINE_BS_GEMM_Q4(eos_dec_bs_gemm_q4_b4, 4)
DEFINE_BS_GEMM_Q4(eos_dec_bs_gemm_q4_b8, 8)
DEFINE_BS_GEMM_Q4(eos_dec_bs_gemm_q4_b16, 16)

DEFINE_BS_GEMM_F32_V4(eos_dec_bs_gemm_f32_v4_b2, 2)
DEFINE_BS_GEMM_F32_V4(eos_dec_bs_gemm_f32_v4_b4, 4)
DEFINE_BS_GEMM_F32_V4(eos_dec_bs_gemm_f32_v4_b8, 8)
DEFINE_BS_GEMM_F32_V4(eos_dec_bs_gemm_f32_v4_b16, 16)

DEFINE_BS_GEMM_Q8_V4(eos_dec_bs_gemm_q8_v4_b2, 2)
DEFINE_BS_GEMM_Q8_V4(eos_dec_bs_gemm_q8_v4_b4, 4)
DEFINE_BS_GEMM_Q8_V4(eos_dec_bs_gemm_q8_v4_b8, 8)
DEFINE_BS_GEMM_Q8_V4(eos_dec_bs_gemm_q8_v4_b16, 16)

DEFINE_BS_GEMM_Q4_V8(eos_dec_bs_gemm_q4_v8_b2, 2)
DEFINE_BS_GEMM_Q4_V8(eos_dec_bs_gemm_q4_v8_b4, 4)
DEFINE_BS_GEMM_Q4_V8(eos_dec_bs_gemm_q4_v8_b8, 8)
DEFINE_BS_GEMM_Q4_V8(eos_dec_bs_gemm_q4_v8_b16, 16)

DEFINE_BS_GATE_UP_Q4_V8(eos_dec_bs_gate_up_q4_v8_b2, 2)
DEFINE_BS_GATE_UP_Q4_V8(eos_dec_bs_gate_up_q4_v8_b4, 4)
DEFINE_BS_GATE_UP_Q4_V8(eos_dec_bs_gate_up_q4_v8_b8, 8)
DEFINE_BS_GATE_UP_Q4_V8(eos_dec_bs_gate_up_q4_v8_b16, 16)

DEFINE_BS_GATE_UP_Q8_V4(eos_dec_bs_gate_up_q8_v4_b2, 2)
DEFINE_BS_GATE_UP_Q8_V4(eos_dec_bs_gate_up_q8_v4_b4, 4)
DEFINE_BS_GATE_UP_Q8_V4(eos_dec_bs_gate_up_q8_v4_b8, 8)
DEFINE_BS_GATE_UP_Q8_V4(eos_dec_bs_gate_up_q8_v4_b16, 16)
`

type decBSKernelKind int

const (
	dbsRMSNormF32 decBSKernelKind = iota
	dbsAddRMSNormF32
	dbsSwiGLUF32
	dbsSoftcapF32
	dbsQKNormRoPEKV
	dbsAttnDecode
	dbsGemmF32B2
	dbsGemmF32B4
	dbsGemmF32B8
	dbsGemmF32B16
	dbsGemmQ8B2
	dbsGemmQ8B4
	dbsGemmQ8B8
	dbsGemmQ8B16
	dbsGemmQ4B2
	dbsGemmQ4B4
	dbsGemmQ4B8
	dbsGemmQ4B16
	dbsGemmF32V4B2
	dbsGemmF32V4B4
	dbsGemmF32V4B8
	dbsGemmF32V4B16
	dbsGemmQ8V4B2
	dbsGemmQ8V4B4
	dbsGemmQ8V4B8
	dbsGemmQ8V4B16
	dbsGemmQ4V8B2
	dbsGemmQ4V8B4
	dbsGemmQ4V8B8
	dbsGemmQ4V8B16
	dbsGateUpQ4V8B2
	dbsGateUpQ4V8B4
	dbsGateUpQ4V8B8
	dbsGateUpQ4V8B16
	dbsGateUpQ8V4B2
	dbsGateUpQ8V4B4
	dbsGateUpQ8V4B8
	dbsGateUpQ8V4B16
)

var decBSKernelNames = []string{
	dbsRMSNormF32:    "eos_dec_bs_rmsnorm_f32",
	dbsAddRMSNormF32: "eos_dec_bs_add_rmsnorm_f32",
	dbsSwiGLUF32:     "eos_dec_bs_swiglu_f32",
	dbsSoftcapF32:    "eos_dec_bs_softcap_f32",
	dbsQKNormRoPEKV:  "eos_dec_bs_qknorm_rope_kv_f32",
	dbsAttnDecode:    "eos_dec_bs_attn_decode_f32",
	dbsGemmF32B2:     "eos_dec_bs_gemm_f32_b2",
	dbsGemmF32B4:     "eos_dec_bs_gemm_f32_b4",
	dbsGemmF32B8:     "eos_dec_bs_gemm_f32_b8",
	dbsGemmF32B16:    "eos_dec_bs_gemm_f32_b16",
	dbsGemmQ8B2:      "eos_dec_bs_gemm_q8_b2",
	dbsGemmQ8B4:      "eos_dec_bs_gemm_q8_b4",
	dbsGemmQ8B8:      "eos_dec_bs_gemm_q8_b8",
	dbsGemmQ8B16:     "eos_dec_bs_gemm_q8_b16",
	dbsGemmQ4B2:      "eos_dec_bs_gemm_q4_b2",
	dbsGemmQ4B4:      "eos_dec_bs_gemm_q4_b4",
	dbsGemmQ4B8:      "eos_dec_bs_gemm_q4_b8",
	dbsGemmQ4B16:     "eos_dec_bs_gemm_q4_b16",
	dbsGemmF32V4B2:   "eos_dec_bs_gemm_f32_v4_b2",
	dbsGemmF32V4B4:   "eos_dec_bs_gemm_f32_v4_b4",
	dbsGemmF32V4B8:   "eos_dec_bs_gemm_f32_v4_b8",
	dbsGemmF32V4B16:  "eos_dec_bs_gemm_f32_v4_b16",
	dbsGemmQ8V4B2:    "eos_dec_bs_gemm_q8_v4_b2",
	dbsGemmQ8V4B4:    "eos_dec_bs_gemm_q8_v4_b4",
	dbsGemmQ8V4B8:    "eos_dec_bs_gemm_q8_v4_b8",
	dbsGemmQ8V4B16:   "eos_dec_bs_gemm_q8_v4_b16",
	dbsGemmQ4V8B2:    "eos_dec_bs_gemm_q4_v8_b2",
	dbsGemmQ4V8B4:    "eos_dec_bs_gemm_q4_v8_b4",
	dbsGemmQ4V8B8:    "eos_dec_bs_gemm_q4_v8_b8",
	dbsGemmQ4V8B16:   "eos_dec_bs_gemm_q4_v8_b16",
	dbsGateUpQ4V8B2:  "eos_dec_bs_gate_up_q4_v8_b2",
	dbsGateUpQ4V8B4:  "eos_dec_bs_gate_up_q4_v8_b4",
	dbsGateUpQ4V8B8:  "eos_dec_bs_gate_up_q4_v8_b8",
	dbsGateUpQ4V8B16: "eos_dec_bs_gate_up_q4_v8_b16",
	dbsGateUpQ8V4B2:  "eos_dec_bs_gate_up_q8_v4_b2",
	dbsGateUpQ8V4B4:  "eos_dec_bs_gate_up_q8_v4_b4",
	dbsGateUpQ8V4B8:  "eos_dec_bs_gate_up_q8_v4_b8",
	dbsGateUpQ8V4B16: "eos_dec_bs_gate_up_q8_v4_b16",
}

type decBSGraphKey struct {
	bucketB       int
	computeLogits bool
	loraGen       uint64
	logitRangeGen uint64
	scratchCap    int
	ropeMax       int
}

type decBSGraphEntry struct {
	graph C.CUgraph
	exec  C.CUgraphExec
}

type decBatchSlotsState struct {
	mod *fastCustomModule

	// Device pointer tables sized to MaxBatchDecoderSlots.
	dKPtrs     uint64
	dVPtrs     uint64
	dKVStrides uint64
	dSeqLens   uint64
	dLogits    uint64
	dLogitsCap int
	dLastNorm  uint64

	// Pinned host staging buffers sized to MaxBatchDecoderSlots.
	hKPtrs     unsafe.Pointer
	hVPtrs     unsafe.Pointer
	hKVStrides unsafe.Pointer
	hSeqLens   unsafe.Pointer
	hEmbeds    unsafe.Pointer
	hEmbedsCap int
	hHidden    unsafe.Pointer
	hHiddenCap int
	hLogits    unsafe.Pointer
	hLogitsCap int

	graphs map[decBSGraphKey]decBSGraphEntry
}

var decBatchSlotsRegistry sync.Map // map[*FastDecoderCUDA]*decBatchSlotsState

func batchSlotBucket(n int) int {
	switch {
	case n <= 2:
		return 2
	case n <= 4:
		return 4
	case n <= 8:
		return 8
	default:
		return 16
	}
}

func (d *FastDecoderCUDA) ensureBatchSlotsStateLocked() (*decBatchSlotsState, error) {
	if raw, ok := decBatchSlotsRegistry.Load(d); ok {
		return raw.(*decBatchSlotsState), nil
	}
	mod, err := compileFastCustomModule(d.rt, decoderBatchSlotsSource, decBSKernelNames)
	if err != nil {
		return nil, fmt.Errorf("compile decoder batch-slots kernels: %w", err)
	}
	st := &decBatchSlotsState{
		mod:    mod,
		graphs: make(map[decBSGraphKey]decBSGraphEntry),
	}
	cleanup := func(err error) (*decBatchSlotsState, error) {
		d.destroyBatchSlotsStateLocked(st)
		return nil, err
	}
	allocU64 := func(count int) (uint64, error) {
		var ptr C.CUdeviceptr
		var cErr *C.char
		if C.eosBSAllocBytes(d.rt.ptr, C.size_t(count*8), &ptr, &cErr) != 0 {
			return 0, cStringError(cErr)
		}
		return uint64(ptr), nil
	}
	if st.dKPtrs, err = allocU64(MaxBatchDecoderSlots); err != nil {
		return cleanup(err)
	}
	if st.dVPtrs, err = allocU64(MaxBatchDecoderSlots); err != nil {
		return cleanup(err)
	}
	if st.dKVStrides, err = allocU64(MaxBatchDecoderSlots); err != nil {
		return cleanup(err)
	}
	if st.dSeqLens, err = d.kernels.AllocI32(MaxBatchDecoderSlots); err != nil {
		return cleanup(err)
	}
	if st.dLastNorm, err = d.kernels.AllocF32(MaxBatchDecoderSlots * d.cfg.HiddenSize); err != nil {
		return cleanup(err)
	}

	hostAlloc := func(bytes int) (unsafe.Pointer, error) {
		var p unsafe.Pointer
		var cErr *C.char
		if C.eosBSHostAlloc(d.rt.ptr, C.size_t(bytes), &p, &cErr) != 0 {
			return nil, cStringError(cErr)
		}
		return p, nil
	}
	if st.hKPtrs, err = hostAlloc(MaxBatchDecoderSlots * 8); err != nil {
		return cleanup(err)
	}
	if st.hVPtrs, err = hostAlloc(MaxBatchDecoderSlots * 8); err != nil {
		return cleanup(err)
	}
	if st.hKVStrides, err = hostAlloc(MaxBatchDecoderSlots * 8); err != nil {
		return cleanup(err)
	}
	if st.hSeqLens, err = hostAlloc(MaxBatchDecoderSlots * 4); err != nil {
		return cleanup(err)
	}
	st.hEmbedsCap = MaxBatchDecoderSlots * d.cfg.HiddenSize
	if st.hEmbeds, err = hostAlloc(st.hEmbedsCap * 4); err != nil {
		return cleanup(err)
	}
	st.hHiddenCap = MaxBatchDecoderSlots * d.cfg.HiddenSize
	if st.hHidden, err = hostAlloc(st.hHiddenCap * 4); err != nil {
		return cleanup(err)
	}
	decBatchSlotsRegistry.Store(d, st)
	return st, nil
}

func (d *FastDecoderCUDA) destroyBatchSlotsStateLocked(st *decBatchSlotsState) {
	if st == nil {
		return
	}
	if d.rt != nil {
		for _, g := range st.graphs {
			C.eosBSDestroyGraph(d.rt.ptr, g.graph, g.exec)
		}
		st.graphs = nil
		if st.hKPtrs != nil {
			C.eosBSHostFree(d.rt.ptr, st.hKPtrs)
			st.hKPtrs = nil
		}
		if st.hVPtrs != nil {
			C.eosBSHostFree(d.rt.ptr, st.hVPtrs)
			st.hVPtrs = nil
		}
		if st.hKVStrides != nil {
			C.eosBSHostFree(d.rt.ptr, st.hKVStrides)
			st.hKVStrides = nil
		}
		if st.hSeqLens != nil {
			C.eosBSHostFree(d.rt.ptr, st.hSeqLens)
			st.hSeqLens = nil
		}
		if st.hEmbeds != nil {
			C.eosBSHostFree(d.rt.ptr, st.hEmbeds)
			st.hEmbeds = nil
		}
		if st.hHidden != nil {
			C.eosBSHostFree(d.rt.ptr, st.hHidden)
			st.hHidden = nil
		}
		if st.hLogits != nil {
			C.eosBSHostFree(d.rt.ptr, st.hLogits)
			st.hLogits = nil
		}
	}
	if d.kernels != nil {
		for _, p := range []*uint64{&st.dKPtrs, &st.dVPtrs, &st.dKVStrides, &st.dSeqLens, &st.dLogits, &st.dLastNorm} {
			if *p != 0 {
				d.kernels.Free(*p)
				*p = 0
			}
		}
	}
	if st.mod != nil {
		st.mod.Close()
		st.mod = nil
	}
}

// CloseBatchSlots releases GPU/host buffers and CUDA graphs allocated for ForwardEmbeddingsBatch.
func (d *FastDecoderCUDA) CloseBatchSlots() {
	if d == nil {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if raw, ok := decBatchSlotsRegistry.LoadAndDelete(d); ok {
		d.destroyBatchSlotsStateLocked(raw.(*decBatchSlotsState))
	}
}

// ForwardEmbeddingsBatch executes a single fused batched decode step across up to
// MaxBatchDecoderSlots (16) independent KV caches, reading every weight matrix once
// per bucket B (B=2, 4, 8, 16) with bucketed CUDA Graph capture/replay.
func (d *FastDecoderCUDA) ForwardEmbeddingsBatch(
	embeds []float32,
	caches []*FastDecoderKVCache,
	computeLogits bool,
) (logits []float32, hiddens []float32, err error) {
	return d.forwardEmbeddingsBatchOpts(embeds, caches, computeLogits, os.Getenv("EOS_DEC_NO_BATCH_GRAPH") != "1")
}

func (d *FastDecoderCUDA) forwardEmbeddingsBatchOpts(
	embeds []float32,
	caches []*FastDecoderKVCache,
	computeLogits bool,
	useGraph bool,
) (logits []float32, hiddens []float32, err error) {
	if d == nil {
		return nil, nil, fmt.Errorf("nil FastDecoderCUDA")
	}
	n := len(caches)
	if n == 0 {
		return nil, nil, nil
	}
	if n > MaxBatchDecoderSlots {
		return nil, nil, fmt.Errorf("ForwardEmbeddingsBatch: batch size %d exceeds MaxBatchDecoderSlots=%d", n, MaxBatchDecoderSlots)
	}
	if n == 1 {
		return d.ForwardEmbeddings(embeds, caches[0], computeLogits)
	}
	hidden := d.cfg.HiddenSize
	if len(embeds) != n*hidden {
		return nil, nil, fmt.Errorf("ForwardEmbeddingsBatch: embeds len=%d, want %d*%d=%d", len(embeds), n, hidden, n*hidden)
	}
	// Check distinct caches.
	for i := 0; i < n; i++ {
		if caches[i] == nil {
			return nil, nil, fmt.Errorf("ForwardEmbeddingsBatch: caches[%d] is nil", i)
		}
		for j := i + 1; j < n; j++ {
			if caches[i] == caches[j] {
				return nil, nil, fmt.Errorf("ForwardEmbeddingsBatch: duplicate cache at indices %d and %d", i, j)
			}
		}
	}

	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return nil, nil, fmt.Errorf("FastDecoderCUDA is closed")
	}
	if computeLogits && d.lmHead.dataPtr == 0 {
		return nil, nil, fmt.Errorf("FastDecoderCUDA has no lm_head weights")
	}
	if d.cfg.HeadDim > 256 {
		return nil, nil, fmt.Errorf("ForwardEmbeddingsBatch: headDim=%d > 256 unsupported", d.cfg.HeadDim)
	}

	// Lock all caches in caller order (already checked distinct).
	for i := 0; i < n; i++ {
		caches[i].mu.Lock()
		defer caches[i].mu.Unlock()
	}
	logical := d.cfg.LogicalLayers()
	ropeNeed := 0
	for i := 0; i < n; i++ {
		c := caches[i]
		if c.tqEnabled {
			return nil, nil, fmt.Errorf("ForwardEmbeddingsBatch does not support TurboQuant KV caches")
		}
		if c.kCache == 0 || c.vCache == 0 {
			return nil, nil, fmt.Errorf("FastDecoderKVCache[%d] is closed", i)
		}
		if c.logicalLayers != logical || c.numKVHeads != d.cfg.NumKeyValueHeads || c.headDim != d.cfg.HeadDim {
			return nil, nil, fmt.Errorf("FastDecoderKVCache[%d] geometry mismatch", i)
		}
		pos := c.seqLens[0]
		if c.maxSeqLen > 0 && pos+1 > c.maxSeqLen {
			return nil, nil, fmt.Errorf("FastDecoderKVCache[%d] exceeded max_seq_len (pos=%d)", i, pos)
		}
		if pos+1 > ropeNeed {
			ropeNeed = pos + 1
		}
	}

	bucketB := batchSlotBucket(n)
	if err := d.ensureScratch(bucketB); err != nil {
		return nil, nil, err
	}
	if err := d.ensureRoPETables(ropeNeed); err != nil {
		return nil, nil, err
	}
	st, err := d.ensureBatchSlotsStateLocked()
	if err != nil {
		return nil, nil, err
	}

	lmHead, outWidth := d.activeLMHeadLocked()
	if computeLogits {
		need := MaxBatchDecoderSlots * outWidth
		if st.dLogitsCap < need {
			if st.dLogits != 0 {
				d.kernels.Free(st.dLogits)
				st.dLogits = 0
				st.dLogitsCap = 0
			}
			if st.dLogits, err = d.kernels.AllocF32(need); err != nil {
				return nil, nil, err
			}
			st.dLogitsCap = need
		}
		if st.hLogitsCap < need {
			if st.hLogits != nil {
				C.eosBSHostFree(d.rt.ptr, st.hLogits)
				st.hLogits = nil
				st.hLogitsCap = 0
			}
			var p unsafe.Pointer
			var cErr *C.char
			if C.eosBSHostAlloc(d.rt.ptr, C.size_t(need*4), &p, &cErr) != 0 {
				return nil, nil, cStringError(cErr)
			}
			st.hLogits = p
			st.hLogitsCap = need
		}
	}

	// Populate pinned host metadata tables for bucketB (padding slots have kPtr=0 so kernels skip KV/attn).
	kPtrs := unsafe.Slice((*uint64)(st.hKPtrs), bucketB)
	vPtrs := unsafe.Slice((*uint64)(st.hVPtrs), bucketB)
	kvStrides := unsafe.Slice((*uint64)(st.hKVStrides), bucketB)
	seqLens := unsafe.Slice((*int32)(st.hSeqLens), bucketB)
	hEmb := unsafe.Slice((*float32)(st.hEmbeds), bucketB*hidden)
	for i := 0; i < n; i++ {
		c := caches[i]
		kPtrs[i] = c.kCache
		vPtrs[i] = c.vCache
		kvStrides[i] = uint64(c.maxSeqLen) * uint64(d.kvDim)
		seqLens[i] = int32(c.seqLens[0])
	}
	copy(hEmb[:n*hidden], embeds)
	for i := n; i < bucketB; i++ {
		kPtrs[i] = 0
		vPtrs[i] = 0
		kvStrides[i] = 0
		seqLens[i] = 0
		clear(hEmb[i*hidden : (i+1)*hidden])
	}

	inter := d.cfg.IntermediateSize
	eps := d.cfg.RMSNormEps
	attnScale := float32(1.0 / math.Sqrt(float64(d.cfg.HeadDim)))
	stream := d.kernels.Stream()
	cuStream := C.uintptr_t(stream)

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	var cErr *C.char
	if C.eosBSUploadAsync(d.rt.ptr, C.CUdeviceptr(d.dX), st.hEmbeds, C.size_t(bucketB*hidden*4), cuStream, &cErr) != 0 {
		return nil, nil, cStringError(cErr)
	}
	if C.eosBSUploadAsync(d.rt.ptr, C.CUdeviceptr(st.dKPtrs), st.hKPtrs, C.size_t(bucketB*8), cuStream, &cErr) != 0 {
		return nil, nil, cStringError(cErr)
	}
	if C.eosBSUploadAsync(d.rt.ptr, C.CUdeviceptr(st.dVPtrs), st.hVPtrs, C.size_t(bucketB*8), cuStream, &cErr) != 0 {
		return nil, nil, cStringError(cErr)
	}
	if C.eosBSUploadAsync(d.rt.ptr, C.CUdeviceptr(st.dKVStrides), st.hKVStrides, C.size_t(bucketB*8), cuStream, &cErr) != 0 {
		return nil, nil, cStringError(cErr)
	}
	if C.eosBSUploadAsync(d.rt.ptr, C.CUdeviceptr(st.dSeqLens), st.hSeqLens, C.size_t(bucketB*4), cuStream, &cErr) != 0 {
		return nil, nil, cStringError(cErr)
	}

	launchGemm := func(w fastDecoderWeightGPU, x, bias, out uint64, outDim, inDim int) error {
		if d.kudaRows != nil {
			return d.kudaProject(stream, x, w, bias, out, bucketB)
		}
		gx := uint32((outDim + 3) / 4)
		// Fast vectorized paths when dims/alignments allow.
		isPow2OrPerRow := func(gs int) bool {
			return gs >= inDim || (gs > 0 && (gs&(gs-1)) == 0)
		}
		switch w.format {
		case "f32":
			if (inDim&127) == 0 && (w.dataPtr&15) == 0 && (x&15) == 0 {
				var k decBSKernelKind
				switch bucketB {
				case 2:
					k = dbsGemmF32V4B2
				case 4:
					k = dbsGemmF32V4B4
				case 8:
					k = dbsGemmF32V4B8
				default:
					k = dbsGemmF32V4B16
				}
				return st.mod.LaunchTyped1D(stream, int(k), gx, 128, []fastTypedArg{
					fastPtrArg(w.dataPtr), fastPtrArg(x), fastPtrArg(bias), fastPtrArg(out),
					fastIntArg(outDim), fastIntArg(inDim),
				})
			}
			var k decBSKernelKind
			switch bucketB {
			case 2:
				k = dbsGemmF32B2
			case 4:
				k = dbsGemmF32B4
			case 8:
				k = dbsGemmF32B8
			default:
				k = dbsGemmF32B16
			}
			return st.mod.LaunchTyped1D(stream, int(k), gx, 128, []fastTypedArg{
				fastPtrArg(w.dataPtr), fastPtrArg(x), fastPtrArg(bias), fastPtrArg(out),
				fastIntArg(outDim), fastIntArg(inDim),
			})
		case "q8":
			if (inDim&127) == 0 && (w.groupSize&3) == 0 && isPow2OrPerRow(w.groupSize) && (w.dataPtr&3) == 0 && (x&15) == 0 {
				var k decBSKernelKind
				switch bucketB {
				case 2:
					k = dbsGemmQ8V4B2
				case 4:
					k = dbsGemmQ8V4B4
				case 8:
					k = dbsGemmQ8V4B8
				default:
					k = dbsGemmQ8V4B16
				}
				return st.mod.LaunchTyped1D(stream, int(k), gx, 128, []fastTypedArg{
					fastPtrArg(w.dataPtr), fastPtrArg(w.scalesPtr), fastPtrArg(x), fastPtrArg(bias), fastPtrArg(out),
					fastIntArg(outDim), fastIntArg(inDim), fastIntArg(w.groupSize),
				})
			}
			var k decBSKernelKind
			switch bucketB {
			case 2:
				k = dbsGemmQ8B2
			case 4:
				k = dbsGemmQ8B4
			case 8:
				k = dbsGemmQ8B8
			default:
				k = dbsGemmQ8B16
			}
			return st.mod.LaunchTyped1D(stream, int(k), gx, 128, []fastTypedArg{
				fastPtrArg(w.dataPtr), fastPtrArg(w.scalesPtr), fastPtrArg(x), fastPtrArg(bias), fastPtrArg(out),
				fastIntArg(outDim), fastIntArg(inDim), fastIntArg(w.groupSize),
			})
		case "q4":
			if (inDim&255) == 0 && (w.groupSize&7) == 0 && isPow2OrPerRow(w.groupSize) && (w.dataPtr&3) == 0 && (x&15) == 0 {
				var k decBSKernelKind
				switch bucketB {
				case 2:
					k = dbsGemmQ4V8B2
				case 4:
					k = dbsGemmQ4V8B4
				case 8:
					k = dbsGemmQ4V8B8
				default:
					k = dbsGemmQ4V8B16
				}
				return st.mod.LaunchTyped1D(stream, int(k), gx, 128, []fastTypedArg{
					fastPtrArg(w.dataPtr), fastPtrArg(w.scalesPtr), fastPtrArg(x), fastPtrArg(bias), fastPtrArg(out),
					fastIntArg(outDim), fastIntArg(inDim), fastIntArg(w.groupSize),
				})
			}
			var k decBSKernelKind
			switch bucketB {
			case 2:
				k = dbsGemmQ4B2
			case 4:
				k = dbsGemmQ4B4
			case 8:
				k = dbsGemmQ4B8
			default:
				k = dbsGemmQ4B16
			}
			return st.mod.LaunchTyped1D(stream, int(k), gx, 128, []fastTypedArg{
				fastPtrArg(w.dataPtr), fastPtrArg(w.scalesPtr), fastPtrArg(x), fastPtrArg(bias), fastPtrArg(out),
				fastIntArg(outDim), fastIntArg(inDim), fastIntArg(w.groupSize),
			})
		default:
			return fmt.Errorf("ForwardEmbeddingsBatch: unsupported weight format %q", w.format)
		}
	}

	enqueueStep := func() error {
		totalQK := bucketB * (d.cfg.NumAttentionHeads + d.cfg.NumKeyValueHeads)
		qkGrid := uint32((totalQK + 3) / 4)
		attnGrid := uint32(bucketB * d.cfg.NumAttentionHeads)
		swGrid := uint32((bucketB*inter + 255) / 256)
		fusedPrev := false

		for l := 0; l < logical; l++ {
			layer := &d.layers[d.cfg.LogicalPhysicalLayer(l)]
			window := d.cfg.WindowForLayer(l)

			if !fusedPrev {
				if err := st.mod.LaunchTyped1D(stream, int(dbsRMSNormF32), uint32(bucketB), 256, []fastTypedArg{
					fastPtrArg(d.dX), fastPtrArg(layer.norm1W), fastPtrArg(d.dXNorm),
					fastIntArg(hidden), fastFloatArg(eps),
				}); err != nil {
					return err
				}
			}

			if err := launchGemm(layer.wq, d.dXNorm, layer.bq, d.dQ, d.qDim, hidden); err != nil {
				return err
			}
			if err := launchGemm(layer.wk, d.dXNorm, layer.bk, d.dK, d.kvDim, hidden); err != nil {
				return err
			}
			if err := launchGemm(layer.wv, d.dXNorm, layer.bv, d.dV, d.kvDim, hidden); err != nil {
				return err
			}

			if err := st.mod.LaunchTyped1D(stream, int(dbsQKNormRoPEKV), qkGrid, 128, []fastTypedArg{
				fastPtrArg(d.dQ), fastPtrArg(d.dK), fastPtrArg(d.dV),
				fastPtrArg(st.dKPtrs), fastPtrArg(st.dVPtrs), fastPtrArg(st.dKVStrides), fastPtrArg(st.dSeqLens),
				fastIntArg(l), fastPtrArg(layer.qNorm), fastPtrArg(layer.kNorm),
				fastPtrArg(d.cosTable), fastPtrArg(d.sinTable),
				fastIntArg(bucketB), fastIntArg(d.cfg.NumAttentionHeads), fastIntArg(d.cfg.NumKeyValueHeads),
				fastIntArg(d.cfg.HeadDim), fastFloatArg(eps),
			}); err != nil {
				return err
			}

			if err := st.mod.LaunchTyped1D(stream, int(dbsAttnDecode), attnGrid, 256, []fastTypedArg{
				fastPtrArg(d.dQ), fastPtrArg(st.dKPtrs), fastPtrArg(st.dVPtrs),
				fastPtrArg(st.dKVStrides), fastPtrArg(st.dSeqLens), fastIntArg(l),
				fastPtrArg(d.dAttnOut),
				fastIntArg(d.cfg.NumAttentionHeads), fastIntArg(d.cfg.NumKeyValueHeads),
				fastIntArg(d.cfg.HeadDim), fastFloatArg(attnScale), fastIntArg(window),
			}); err != nil {
				return err
			}

			if err := launchGemm(layer.wo, d.dAttnOut, layer.bo, d.dOOut, hidden, d.qDim); err != nil {
				return err
			}

			if err := st.mod.LaunchTyped1D(stream, int(dbsAddRMSNormF32), uint32(bucketB), 256, []fastTypedArg{
				fastPtrArg(d.dX), fastPtrArg(d.dOOut), fastPtrArg(layer.norm2W), fastPtrArg(d.dXNorm),
				fastIntArg(hidden), fastFloatArg(eps),
			}); err != nil {
				return err
			}

			fusedMLP := false
			isPow2OrPerRow := func(gs int) bool {
				return gs >= hidden || (gs > 0 && (gs&(gs-1)) == 0)
			}
			if d.kudaRows == nil && layer.wGate.format == layer.wUp.format && layer.wGate.groupSize == layer.wUp.groupSize &&
				isPow2OrPerRow(layer.wGate.groupSize) && (d.dXNorm&15) == 0 {
				gxM := uint32((inter + 3) / 4)
				if layer.wGate.format == "q4" && (hidden&255) == 0 && (layer.wGate.groupSize&7) == 0 &&
					(layer.wGate.dataPtr&3) == 0 && (layer.wUp.dataPtr&3) == 0 {
					var k decBSKernelKind
					switch bucketB {
					case 2:
						k = dbsGateUpQ4V8B2
					case 4:
						k = dbsGateUpQ4V8B4
					case 8:
						k = dbsGateUpQ4V8B8
					default:
						k = dbsGateUpQ4V8B16
					}
					if err := st.mod.LaunchTyped1D(stream, int(k), gxM, 128, []fastTypedArg{
						fastPtrArg(layer.wGate.dataPtr), fastPtrArg(layer.wGate.scalesPtr),
						fastPtrArg(layer.wUp.dataPtr), fastPtrArg(layer.wUp.scalesPtr),
						fastPtrArg(d.dXNorm), fastPtrArg(d.dGate),
						fastIntArg(inter), fastIntArg(hidden), fastIntArg(layer.wGate.groupSize),
					}); err != nil {
						return err
					}
					fusedMLP = true
				} else if layer.wGate.format == "q8" && (hidden&127) == 0 && (layer.wGate.groupSize&3) == 0 &&
					(layer.wGate.dataPtr&3) == 0 && (layer.wUp.dataPtr&3) == 0 {
					var k decBSKernelKind
					switch bucketB {
					case 2:
						k = dbsGateUpQ8V4B2
					case 4:
						k = dbsGateUpQ8V4B4
					case 8:
						k = dbsGateUpQ8V4B8
					default:
						k = dbsGateUpQ8V4B16
					}
					if err := st.mod.LaunchTyped1D(stream, int(k), gxM, 128, []fastTypedArg{
						fastPtrArg(layer.wGate.dataPtr), fastPtrArg(layer.wGate.scalesPtr),
						fastPtrArg(layer.wUp.dataPtr), fastPtrArg(layer.wUp.scalesPtr),
						fastPtrArg(d.dXNorm), fastPtrArg(d.dGate),
						fastIntArg(inter), fastIntArg(hidden), fastIntArg(layer.wGate.groupSize),
					}); err != nil {
						return err
					}
					fusedMLP = true
				}
			}
			if !fusedMLP {
				if err := launchGemm(layer.wGate, d.dXNorm, 0, d.dGate, inter, hidden); err != nil {
					return err
				}
				if err := launchGemm(layer.wUp, d.dXNorm, 0, d.dUp, inter, hidden); err != nil {
					return err
				}
				if err := st.mod.LaunchTyped1D(stream, int(dbsSwiGLUF32), swGrid, 256, []fastTypedArg{
					fastPtrArg(d.dGate), fastPtrArg(d.dUp), fastIntArg(bucketB), fastIntArg(inter),
				}); err != nil {
					return err
				}
			}

			if err := launchGemm(layer.wDown, d.dGate, 0, d.dDown, hidden, inter); err != nil {
				return err
			}

			var nextNorm, dst uint64
			if l+1 < logical {
				nextNorm = d.layers[d.cfg.LogicalPhysicalLayer(l+1)].norm1W
				dst = d.dXNorm
			} else {
				nextNorm = d.finalNormW
				dst = st.dLastNorm
			}
			if err := st.mod.LaunchTyped1D(stream, int(dbsAddRMSNormF32), uint32(bucketB), 256, []fastTypedArg{
				fastPtrArg(d.dX), fastPtrArg(d.dDown), fastPtrArg(nextNorm), fastPtrArg(dst),
				fastIntArg(hidden), fastFloatArg(eps),
			}); err != nil {
				return err
			}
			fusedPrev = true
		}

		if computeLogits {
			if err := launchGemm(lmHead, st.dLastNorm, 0, st.dLogits, outWidth, hidden); err != nil {
				return err
			}
			if d.cfg.FinalLogitSoftcap > 0 {
				gxS := uint32((bucketB*outWidth + 255) / 256)
				if err := st.mod.LaunchTyped1D(stream, int(dbsSoftcapF32), gxS, 256, []fastTypedArg{
					fastPtrArg(st.dLogits), fastIntArg(bucketB), fastIntArg(outWidth), fastFloatArg(float32(d.cfg.FinalLogitSoftcap)),
				}); err != nil {
					return err
				}
			}
		}
		return nil
	}

	if useGraph {
		key := decBSGraphKey{
			bucketB:       bucketB,
			computeLogits: computeLogits,
			loraGen:       d.loraGen,
			logitRangeGen: d.logitRangeGen,
			scratchCap:    d.scratchCap,
			ropeMax:       d.ropeMax,
		}
		entry, ok := st.graphs[key]
		if !ok {
			if C.eosBSBeginCapture(d.rt.ptr, cuStream, &cErr) != 0 {
				return nil, nil, cStringError(cErr)
			}
			enqErr := enqueueStep()
			var g C.CUgraph
			var exec C.CUgraphExec
			var endErr error
			if C.eosBSEndCapture(d.rt.ptr, cuStream, &g, &exec, &cErr) != 0 {
				endErr = cStringError(cErr)
			}
			if enqErr != nil {
				if g != nil || exec != nil {
					C.eosBSDestroyGraph(d.rt.ptr, g, exec)
				}
				return nil, nil, enqErr
			}
			if endErr != nil {
				return nil, nil, endErr
			}
			entry = decBSGraphEntry{graph: g, exec: exec}
			st.graphs[key] = entry
		}
		if C.eosBSLaunchGraph(d.rt.ptr, entry.exec, cuStream, &cErr) != 0 {
			return nil, nil, cStringError(cErr)
		}
	} else {
		if err := enqueueStep(); err != nil {
			return nil, nil, err
		}
	}

	if computeLogits {
		if C.eosBSDownloadAsync(d.rt.ptr, st.hLogits, C.CUdeviceptr(st.dLogits), C.size_t(n*outWidth*4), cuStream, &cErr) != 0 {
			return nil, nil, cStringError(cErr)
		}
	}
	if C.eosBSDownloadAsync(d.rt.ptr, st.hHidden, C.CUdeviceptr(st.dLastNorm), C.size_t(n*hidden*4), cuStream, &cErr) != 0 {
		return nil, nil, cStringError(cErr)
	}
	if C.eosBSStreamSync(d.rt.ptr, cuStream, &cErr) != 0 {
		return nil, nil, cStringError(cErr)
	}

	hiddens = make([]float32, n*hidden)
	copy(hiddens, unsafe.Slice((*float32)(st.hHidden), n*hidden))
	if computeLogits {
		logits = make([]float32, n*outWidth)
		copy(logits, unsafe.Slice((*float32)(st.hLogits), n*outWidth))
	}
	for i := 0; i < n; i++ {
		for l := 0; l < logical; l++ {
			caches[i].seqLens[l]++
		}
	}
	return logits, hiddens, nil
}
