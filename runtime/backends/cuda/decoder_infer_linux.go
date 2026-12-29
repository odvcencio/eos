//go:build linux && cgo

package cuda

import (
	"encoding/binary"
	"fmt"
	"math"
	mrand "math/rand"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"

	/*
	#cgo CFLAGS: -I/usr/local/cuda/include -I${SRCDIR}
	#include <stdint.h>
	#include <stdlib.h>
	#include <stdio.h>
	#include <string.h>
	#include <cuda.h>
	#include "eos_cuda_abi.h"

	static char* eosDecDupCuError(const char* prefix, CUresult res) {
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

	static int eosDecUploadBytes(EosCudaRuntime* rt, const void* src, size_t bytes, CUdeviceptr* outPtr, char** err) {
		if (rt == NULL || rt->ctx == NULL) {
			*err = strdup("eosDecUploadBytes: nil runtime");
			return 1;
		}
		CUresult cuRes = cuCtxSetCurrent(rt->ctx);
		if (cuRes != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuCtxSetCurrent", cuRes);
			return 1;
		}
		CUdeviceptr ptr = 0;
		cuRes = cuMemAlloc(&ptr, bytes);
		if (cuRes != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuMemAlloc", cuRes);
			return 1;
		}
		if (bytes > 0 && src != NULL) {
			cuRes = cuMemcpyHtoD(ptr, src, bytes);
			if (cuRes != CUDA_SUCCESS) {
				cuMemFree(ptr);
				*err = eosDecDupCuError("cuMemcpyHtoD", cuRes);
				return 1;
			}
		}
		*outPtr = ptr;
		return 0;
	}

	static int eosDecBeginCapture(EosCudaRuntime* rt, uintptr_t streamHandle, char** err) {
		CUstream stream = (CUstream)streamHandle;
		if (rt == NULL || rt->ctx == NULL) {
			*err = strdup("eosDecBeginCapture: nil runtime");
			return 1;
		}
		CUresult res = cuCtxSetCurrent(rt->ctx);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuCtxSetCurrent", res);
			return 1;
		}
		res = cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuStreamBeginCapture", res);
			return 1;
		}
		return 0;
	}

	static int eosDecEndCapture(EosCudaRuntime* rt, uintptr_t streamHandle, CUgraph* outGraph, CUgraphExec* outExec, char** err) {
		CUstream stream = (CUstream)streamHandle;
		CUresult res = cuCtxSetCurrent(rt->ctx);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuCtxSetCurrent", res);
			return 1;
		}
		CUgraph graph = NULL;
		res = cuStreamEndCapture(stream, &graph);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuStreamEndCapture", res);
			return 1;
		}
		CUgraphExec exec = NULL;
		res = cuGraphInstantiate(&exec, graph, 0);
		if (res != CUDA_SUCCESS) {
			cuGraphDestroy(graph);
			*err = eosDecDupCuError("cuGraphInstantiate", res);
			return 1;
		}
		*outGraph = graph;
		*outExec = exec;
		return 0;
	}

	static int eosDecLaunchGraph(EosCudaRuntime* rt, CUgraphExec exec, uintptr_t streamHandle, char** err) {
		CUstream stream = (CUstream)streamHandle;
		CUresult res = cuCtxSetCurrent(rt->ctx);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuCtxSetCurrent", res);
			return 1;
		}
		res = cuGraphLaunch(exec, stream);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuGraphLaunch", res);
			return 1;
		}
		return 0;
	}

	static void eosDecDestroyGraph(EosCudaRuntime* rt, CUgraph graph, CUgraphExec exec) {
		if (rt != NULL && rt->ctx != NULL) {
			cuCtxSetCurrent(rt->ctx);
		}
		if (exec != NULL) cuGraphExecDestroy(exec);
		if (graph != NULL) cuGraphDestroy(graph);
	}

	static int eosDecMemcpyDtoD(EosCudaRuntime* rt, CUdeviceptr dst, CUdeviceptr src, size_t bytes, char** err) {
		if (bytes == 0) return 0;
		if (rt == NULL || rt->ctx == NULL) {
			*err = strdup("eosDecMemcpyDtoD: nil runtime");
			return 1;
		}
		CUresult res = cuCtxSetCurrent(rt->ctx);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuCtxSetCurrent", res);
			return 1;
		}
		res = cuMemcpyDtoD(dst, src, bytes);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuMemcpyDtoD", res);
			return 1;
		}
		return 0;
	}

	static int eosDecHostAlloc(EosCudaRuntime* rt, size_t bytes, void** outPtr, char** err) {
		if (bytes == 0) {
			*outPtr = NULL;
			return 0;
		}
		if (rt == NULL || rt->ctx == NULL) {
			*err = strdup("eosDecHostAlloc: nil runtime");
			return 1;
		}
		CUresult res = cuCtxSetCurrent(rt->ctx);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuCtxSetCurrent", res);
			return 1;
		}
		void* p = NULL;
		res = cuMemHostAlloc(&p, bytes, 0);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuMemHostAlloc", res);
			return 1;
		}
		*outPtr = p;
		return 0;
	}

	static void eosDecHostFree(EosCudaRuntime* rt, void* ptr) {
		if (ptr == NULL) return;
		if (rt != NULL && rt->ctx != NULL) {
			cuCtxSetCurrent(rt->ctx);
		}
		cuMemFreeHost(ptr);
	}

	static int eosDecUploadAsync(EosCudaRuntime* rt, CUdeviceptr dst, const void* src, size_t bytes, uintptr_t streamHandle, char** err) {
		if (bytes == 0) return 0;
		if (rt == NULL || rt->ctx == NULL) {
			*err = strdup("eosDecUploadAsync: nil runtime");
			return 1;
		}
		CUresult res = cuCtxSetCurrent(rt->ctx);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuCtxSetCurrent", res);
			return 1;
		}
		res = cuMemcpyHtoDAsync(dst, src, bytes, (CUstream)streamHandle);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuMemcpyHtoDAsync", res);
			return 1;
		}
		return 0;
	}

	static int eosDecDownloadAsync(EosCudaRuntime* rt, void* dst, CUdeviceptr src, size_t bytes, uintptr_t streamHandle, char** err) {
		if (bytes == 0) return 0;
		if (rt == NULL || rt->ctx == NULL) {
			*err = strdup("eosDecDownloadAsync: nil runtime");
			return 1;
		}
		CUresult res = cuCtxSetCurrent(rt->ctx);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuCtxSetCurrent", res);
			return 1;
		}
		res = cuMemcpyDtoHAsync(dst, src, bytes, (CUstream)streamHandle);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuMemcpyDtoHAsync", res);
			return 1;
		}
		return 0;
	}

	static int eosDecStreamSync(EosCudaRuntime* rt, uintptr_t streamHandle, char** err) {
		if (rt == NULL || rt->ctx == NULL) {
			*err = strdup("eosDecStreamSync: nil runtime");
			return 1;
		}
		CUresult res = cuCtxSetCurrent(rt->ctx);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuCtxSetCurrent", res);
			return 1;
		}
		res = cuStreamSynchronize((CUstream)streamHandle);
		if (res != CUDA_SUCCESS) {
			*err = eosDecDupCuError("cuStreamSynchronize", res);
			return 1;
		}
		return 0;
	}
	*/
	"C"
)

const decoderInferKernelSource = `
extern "C" __global__ void eos_dec_add_bias_f32(
    float* x,
    const float* bias,
    int rows,
    int cols
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = rows * cols;
    if (idx >= total) return;
    int col = idx % cols;
    x[idx] += bias[col];
}

extern "C" __global__ void eos_dec_gemv_f32(
    const float* W,
    const float* x,
    const float* bias,
    float* out,
    int rows,
    int cols
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warpId;
    if (r >= rows) return;

    const float* row = W + (size_t)r * (size_t)cols;
    float sum = 0.0f;
    if ((cols & 3) == 0 && ((((unsigned long long)row) & 15ULL) == 0ULL) && ((((unsigned long long)x) & 15ULL) == 0ULL)) {
        const float4* row4 = (const float4*)row;
        const float4* x4 = (const float4*)x;
        int cols4 = cols >> 2;
        for (int i = lane; i < cols4; i += 32) {
            float4 a = row4[i];
            float4 b = x4[i];
            sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            sum += row[c] * x[c];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0) {
        if (bias != NULL) {
            sum += bias[r];
        }
        out[r] = sum;
    }
}

extern "C" __global__ void eos_dec_kv_append_f32(
    float* kCache,
    float* vCache,
    const float* kIn,
    const float* vIn,
    int startPos,
    int seqLen,
    int kvDim
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = seqLen * kvDim;
    if (idx >= total) return;
    size_t dstIdx = (size_t)startPos * (size_t)kvDim + (size_t)idx;
    kCache[dstIdx] = kIn[idx];
    vCache[dstIdx] = vIn[idx];
}

extern "C" __global__ void eos_dec_rope_pos_f32(
    const float* in,
    float* out,
    const float* cosTable,
    const float* sinTable,
    const int* posPtr,
    int numHeads,
    int headDim
) {
    int halfDim = headDim >> 1;
    int totalPairs = numHeads * halfDim;
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= totalPairs) return;
    int i = idx % halfDim;
    int headRow = idx / halfDim;
    int pos = posPtr[0];
    int base = headRow * headDim;
    int tblIdx = pos * halfDim + i;
    float c = cosTable[tblIdx];
    float s = sinTable[tblIdx];
    float x0 = in[base + i];
    float x1 = in[base + i + halfDim];
    out[base + i] = x0 * c - x1 * s;
    out[base + i + halfDim] = x0 * s + x1 * c;
}

extern "C" __global__ void eos_dec_kv_append_pos_f32(
    float* kCache,
    float* vCache,
    const float* kIn,
    const float* vIn,
    const int* posPtr,
    int kvDim
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= kvDim) return;
    size_t dstIdx = (size_t)posPtr[0] * (size_t)kvDim + (size_t)idx;
    kCache[dstIdx] = kIn[idx];
    vCache[dstIdx] = vIn[idx];
}

// 1 block of 128 threads (4 warps) per (qi, qh) pair; supports headDim <= 512.
extern "C" __global__ void eos_dec_attn_prefill_f32(
    const float* Q,
    const float* kCache,
    const float* vCache,
    float* Out,
    int startPos,
    int T,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float scale,
    int window
) {
    int blockIdx1D = (int)blockIdx.x;
    int qi = blockIdx1D / numQHeads;
    int qh = blockIdx1D - qi * numQHeads;
    if (qi >= T) return;

    int headsPerKV = numQHeads / numKVHeads;
    int kvh = qh / headsPerKV;
    int qPos = startPos + qi;
    int kMin = (window > 0 && qPos + 1 > window) ? (qPos + 1 - window) : 0;

    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    int dIters = (headDim + 31) >> 5;
    if (dIters > 16) dIters = 16;

    float qReg[16];
    float oReg[16];
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        qReg[it] = 0.0f;
        oReg[it] = 0.0f;
    }

    size_t qBase = ((size_t)qi * (size_t)numQHeads + (size_t)qh) * (size_t)headDim;
    for (int it = 0; it < dIters; ++it) {
        int d = lane + (it << 5);
        if (d < headDim) {
            qReg[it] = Q[qBase + d];
        }
    }

    float m_w = -1e30f;
    float l_w = 0.0f;

    for (int t = kMin + warpId; t <= qPos; t += 4) {
        size_t kvBase = ((size_t)t * (size_t)numKVHeads + (size_t)kvh) * (size_t)headDim;
        float part = 0.0f;
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            if (d < headDim) {
                part += qReg[it] * kCache[kvBase + d];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            part += __shfl_xor_sync(0xFFFFFFFFu, part, off);
        }
        float s = part * scale;
        float m_new = fmaxf(m_w, s);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(s - m_new);
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            float vVal = (d < headDim) ? vCache[kvBase + d] : 0.0f;
            oReg[it] = oReg[it] * alpha + p * vVal;
        }
        m_w = m_new;
        l_w = l_w * alpha + p;
    }

    __shared__ float smemM[4];
    __shared__ float smemL[4];
    __shared__ float smemO[4 * 512];

    if (lane == 0) {
        smemM[warpId] = m_w;
        smemL[warpId] = l_w;
    }
    for (int it = 0; it < dIters; ++it) {
        int d = lane + (it << 5);
        if (d < headDim) {
            smemO[warpId * headDim + d] = oReg[it];
        }
    }
    __syncthreads();

    float m_global = -1e30f;
    for (int ww = 0; ww < 4; ++ww) {
        if (smemL[ww] > 0.0f) {
            m_global = fmaxf(m_global, smemM[ww]);
        }
    }
    float l_global = 0.0f;
    float wScale[4];
    for (int ww = 0; ww < 4; ++ww) {
        if (smemL[ww] > 0.0f) {
            float sc = expf(smemM[ww] - m_global);
            wScale[ww] = sc;
            l_global += smemL[ww] * sc;
        } else {
            wScale[ww] = 0.0f;
        }
    }
    float invL = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    for (int d = tid; d < headDim; d += (int)blockDim.x) {
        float acc = 0.0f;
        for (int ww = 0; ww < 4; ++ww) {
            if (wScale[ww] > 0.0f) {
                acc += wScale[ww] * smemO[ww * headDim + d];
            }
        }
        Out[qBase + d] = acc * invL;
    }
}

// 1 block of 256 threads (8 warps) per qHead for T == 1 decode; supports headDim <= 512.
extern "C" __global__ void eos_dec_attn_decode_f32(
    const float* Q,
    const float* kCache,
    const float* vCache,
    float* Out,
    int cacheLen,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float scale,
    int window
) {
    int qh = (int)blockIdx.x;
    if (qh >= numQHeads) return;

    int headsPerKV = numQHeads / numKVHeads;
    int kvh = qh / headsPerKV;
    int kMin = (window > 0 && cacheLen > window) ? (cacheLen - window) : 0;

    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    int dIters = (headDim + 31) >> 5;
    if (dIters > 16) dIters = 16;

    float qReg[16];
    float oReg[16];
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        qReg[it] = 0.0f;
        oReg[it] = 0.0f;
    }

    size_t qBase = (size_t)qh * (size_t)headDim;
    for (int it = 0; it < dIters; ++it) {
        int d = lane + (it << 5);
        if (d < headDim) {
            qReg[it] = Q[qBase + d];
        }
    }

    float m_w = -1e30f;
    float l_w = 0.0f;

    for (int t = kMin + warpId; t < cacheLen; t += 8) {
        size_t kvBase = ((size_t)t * (size_t)numKVHeads + (size_t)kvh) * (size_t)headDim;
        float part = 0.0f;
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            if (d < headDim) {
                part += qReg[it] * kCache[kvBase + d];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            part += __shfl_xor_sync(0xFFFFFFFFu, part, off);
        }
        float s = part * scale;
        float m_new = fmaxf(m_w, s);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(s - m_new);
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            float vVal = (d < headDim) ? vCache[kvBase + d] : 0.0f;
            oReg[it] = oReg[it] * alpha + p * vVal;
        }
        m_w = m_new;
        l_w = l_w * alpha + p;
    }

    __shared__ float smemM[8];
    __shared__ float smemL[8];
    __shared__ float smemO[8 * 512];

    if (lane == 0) {
        smemM[warpId] = m_w;
        smemL[warpId] = l_w;
    }
    for (int it = 0; it < dIters; ++it) {
        int d = lane + (it << 5);
        if (d < headDim) {
            smemO[warpId * headDim + d] = oReg[it];
        }
    }
    __syncthreads();

    float m_global = -1e30f;
    for (int ww = 0; ww < 8; ++ww) {
        if (smemL[ww] > 0.0f) {
            m_global = fmaxf(m_global, smemM[ww]);
        }
    }
    float l_global = 0.0f;
    float wScale[8];
    for (int ww = 0; ww < 8; ++ww) {
        if (smemL[ww] > 0.0f) {
            float sc = expf(smemM[ww] - m_global);
            wScale[ww] = sc;
            l_global += smemL[ww] * sc;
        } else {
            wScale[ww] = 0.0f;
        }
    }
    float invL = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    for (int d = tid; d < headDim; d += (int)blockDim.x) {
        float acc = 0.0f;
        for (int ww = 0; ww < 8; ++ww) {
            if (wScale[ww] > 0.0f) {
                acc += wScale[ww] * smemO[ww * headDim + d];
            }
        }
        Out[qBase + d] = acc * invL;
    }
}

extern "C" __global__ void eos_dec_attn_decode_pos_f32(
    const float* Q,
    const float* kCache,
    const float* vCache,
    float* Out,
    const int* posPtr,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float scale,
    int window
) {
    int qh = (int)blockIdx.x;
    if (qh >= numQHeads) return;

    int cacheLen = posPtr[0] + 1;
    int headsPerKV = numQHeads / numKVHeads;
    int kvh = qh / headsPerKV;
    int kMin = (window > 0 && cacheLen > window) ? (cacheLen - window) : 0;

    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    int dIters = (headDim + 31) >> 5;
    if (dIters > 16) dIters = 16;

    float qReg[16];
    float oReg[16];
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        qReg[it] = 0.0f;
        oReg[it] = 0.0f;
    }

    size_t qBase = (size_t)qh * (size_t)headDim;
    for (int it = 0; it < dIters; ++it) {
        int d = lane + (it << 5);
        if (d < headDim) {
            qReg[it] = Q[qBase + d];
        }
    }

    float m_w = -1e30f;
    float l_w = 0.0f;

    for (int t = kMin + warpId; t < cacheLen; t += 8) {
        size_t kvBase = ((size_t)t * (size_t)numKVHeads + (size_t)kvh) * (size_t)headDim;
        float part = 0.0f;
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            if (d < headDim) {
                part += qReg[it] * kCache[kvBase + d];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            part += __shfl_xor_sync(0xFFFFFFFFu, part, off);
        }
        float s = part * scale;
        float m_new = fmaxf(m_w, s);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(s - m_new);
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            float vVal = (d < headDim) ? vCache[kvBase + d] : 0.0f;
            oReg[it] = oReg[it] * alpha + p * vVal;
        }
        m_w = m_new;
        l_w = l_w * alpha + p;
    }

    __shared__ float smemM[8];
    __shared__ float smemL[8];
    __shared__ float smemO[8 * 512];

    if (lane == 0) {
        smemM[warpId] = m_w;
        smemL[warpId] = l_w;
    }
    for (int it = 0; it < dIters; ++it) {
        int d = lane + (it << 5);
        if (d < headDim) {
            smemO[warpId * headDim + d] = oReg[it];
        }
    }
    __syncthreads();

    float m_global = -1e30f;
    for (int ww = 0; ww < 8; ++ww) {
        if (smemL[ww] > 0.0f) {
            m_global = fmaxf(m_global, smemM[ww]);
        }
    }
    float l_global = 0.0f;
    float wScale[8];
    for (int ww = 0; ww < 8; ++ww) {
        if (smemL[ww] > 0.0f) {
            float sc = expf(smemM[ww] - m_global);
            wScale[ww] = sc;
            l_global += smemL[ww] * sc;
        } else {
            wScale[ww] = 0.0f;
        }
    }
    float invL = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    for (int d = tid; d < headDim; d += (int)blockDim.x) {
        float acc = 0.0f;
        for (int ww = 0; ww < 8; ++ww) {
            if (wScale[ww] > 0.0f) {
                acc += wScale[ww] * smemO[ww * headDim + d];
            }
        }
        Out[qBase + d] = acc * invL;
    }
}

extern "C" __global__ void eos_dec_softcap_f32(float* logits, int n, float cap) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) return;
    logits[idx] = cap * tanhf(logits[idx] / cap);
}

extern "C" __global__ void eos_dec_gemv_q8(
    const signed char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int rows,
    int cols,
    int groupSize
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warpId;
    if (r >= rows) return;

    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    const signed char* row = W + (size_t)r * (size_t)cols;
    const float* rowScales = scales + (size_t)r * (size_t)groupsPerRow;
    float sum = 0.0f;
    if (groupSize >= 16 && (cols & 15) == 0 && (groupSize & 15) == 0 && ((groupSize & (groupSize - 1)) == 0) &&
        ((((unsigned long long)row) & 15ULL) == 0ULL) && ((((unsigned long long)x) & 15ULL) == 0ULL)) {
        const uint4* row16 = (const uint4*)row;
        const float4* x4 = (const float4*)x;
        int cols16 = cols >> 4;
        int gShift = __ffs(groupSize) - 5;
        for (int i = lane; i < cols16; i += 32) {
            uint4 p = __ldg(row16 + i);
            float s = __ldg(rowScales + (i >> gShift));
            int xb = i << 2;
            float4 b0 = __ldg(x4 + xb + 0);
            float4 b1 = __ldg(x4 + xb + 1);
            float4 b2 = __ldg(x4 + xb + 2);
            float4 b3 = __ldg(x4 + xb + 3);
            float acc = (float)(signed char)(p.x & 0xFFu) * b0.x;
            acc = fmaf((float)(signed char)((p.x >> 8) & 0xFFu), b0.y, acc);
            acc = fmaf((float)(signed char)((p.x >> 16) & 0xFFu), b0.z, acc);
            acc = fmaf((float)(signed char)((p.x >> 24) & 0xFFu), b0.w, acc);
            acc = fmaf((float)(signed char)(p.y & 0xFFu), b1.x, acc);
            acc = fmaf((float)(signed char)((p.y >> 8) & 0xFFu), b1.y, acc);
            acc = fmaf((float)(signed char)((p.y >> 16) & 0xFFu), b1.z, acc);
            acc = fmaf((float)(signed char)((p.y >> 24) & 0xFFu), b1.w, acc);
            acc = fmaf((float)(signed char)(p.z & 0xFFu), b2.x, acc);
            acc = fmaf((float)(signed char)((p.z >> 8) & 0xFFu), b2.y, acc);
            acc = fmaf((float)(signed char)((p.z >> 16) & 0xFFu), b2.z, acc);
            acc = fmaf((float)(signed char)((p.z >> 24) & 0xFFu), b2.w, acc);
            acc = fmaf((float)(signed char)(p.w & 0xFFu), b3.x, acc);
            acc = fmaf((float)(signed char)((p.w >> 8) & 0xFFu), b3.y, acc);
            acc = fmaf((float)(signed char)((p.w >> 16) & 0xFFu), b3.z, acc);
            acc = fmaf((float)(signed char)((p.w >> 24) & 0xFFu), b3.w, acc);
            sum = fmaf(acc, s, sum);
        }
    } else if ((cols & 3) == 0 && (groupSize & 3) == 0 && ((((unsigned long long)row) & 3ULL) == 0ULL) && ((((unsigned long long)x) & 15ULL) == 0ULL)) {
        const unsigned int* row4 = (const unsigned int*)row;
        const float4* x4 = (const float4*)x;
        int cols4 = cols >> 2;
        for (int i = lane; i < cols4; i += 32) {
            unsigned int packed = __ldg(row4 + i);
            float4 b = __ldg(x4 + i);
            float s = __ldg(rowScales + (i << 2) / groupSize);
            float q0 = (float)(signed char)(packed & 0xFFu);
            float q1 = (float)(signed char)((packed >> 8) & 0xFFu);
            float q2 = (float)(signed char)((packed >> 16) & 0xFFu);
            float q3 = (float)(signed char)((packed >> 24) & 0xFFu);
            sum = fmaf(q0 * b.x + q1 * b.y + q2 * b.z + q3 * b.w, s, sum);
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float s = __ldg(rowScales + c / groupSize);
            sum = fmaf((float)__ldg(row + c) * s, __ldg(x + c), sum);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0) {
        if (bias != NULL) {
            sum += __ldg(bias + r);
        }
        out[r] = sum;
    }
}

// 2-rows-per-warp Q8 GEMV reusing x in registers for large output projections
// (e.g. gate/up MLP and LM head). Caller guarantees cols%16==0, power-of-2
// groupSize>=16, and 16-byte alignment of W and x.
static __device__ __forceinline__ float eos_dec_q8_dot4(unsigned int p, float4 b) {
    float acc = (float)(signed char)(p & 0xFFu) * b.x;
    acc = fmaf((float)(signed char)((p >> 8) & 0xFFu), b.y, acc);
    acc = fmaf((float)(signed char)((p >> 16) & 0xFFu), b.z, acc);
    acc = fmaf((float)(signed char)((p >> 24) & 0xFFu), b.w, acc);
    return acc;
}

extern "C" __global__ void eos_dec_gemv_q8_2row(
    const signed char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int rows,
    int cols,
    int groupSize
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r0 = (int)blockIdx.x * 8 + warpId * 2;
    if (r0 >= rows) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);

    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    const uint4* row0 = (const uint4*)(W + (size_t)r0 * (size_t)cols);
    const uint4* row1 = has1 ? (const uint4*)(W + (size_t)r1 * (size_t)cols) : row0;
    const float* sc0 = scales + (size_t)r0 * (size_t)groupsPerRow;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)groupsPerRow) : sc0;
    const float4* x4 = (const float4*)x;
    int cols16 = cols >> 4;
    int gShift = __ffs(groupSize) - 5;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int i = lane; i < cols16; i += 32) {
        int xb = i << 2;
        int g = i >> gShift;
        uint4 p0 = __ldg(row0 + i);
        float s0 = __ldg(sc0 + g);
        float acc0 = eos_dec_q8_dot4(p0.x, __ldg(x4 + xb + 0))
                   + eos_dec_q8_dot4(p0.y, __ldg(x4 + xb + 1))
                   + eos_dec_q8_dot4(p0.z, __ldg(x4 + xb + 2))
                   + eos_dec_q8_dot4(p0.w, __ldg(x4 + xb + 3));
        sum0 = fmaf(acc0, s0, sum0);

        if (has1) {
            uint4 p1 = __ldg(row1 + i);
            float s1 = __ldg(sc1 + g);
            float acc1 = eos_dec_q8_dot4(p1.x, __ldg(x4 + xb + 0))
                       + eos_dec_q8_dot4(p1.y, __ldg(x4 + xb + 1))
                       + eos_dec_q8_dot4(p1.z, __ldg(x4 + xb + 2))
                       + eos_dec_q8_dot4(p1.w, __ldg(x4 + xb + 3));
            sum1 = fmaf(acc1, s1, sum1);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, off);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, off);
    }
    if (lane == 0) {
        if (bias != NULL) {
            sum0 += __ldg(bias + r0);
            if (has1) sum1 += __ldg(bias + r1);
        }
        out[r0] = sum0;
        if (has1) out[r1] = sum1;
    }
}

extern "C" __global__ void eos_dec_gemv_q4(
    const unsigned char* W,
    const float* scales,
    const float* x,
    const float* bias,
    float* out,
    int rows,
    int cols,
    int groupSize
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warpId;
    if (r >= rows) return;

    int bytesPerRow = (cols + 1) >> 1;
    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    const unsigned char* row = W + (size_t)r * (size_t)bytesPerRow;
    const float* rowScales = scales + (size_t)r * (size_t)groupsPerRow;
    float sum = 0.0f;
    if ((cols & 7) == 0 && (groupSize & 7) == 0 && ((((unsigned long long)row) & 3ULL) == 0ULL) && ((((unsigned long long)x) & 15ULL) == 0ULL)) {
        const unsigned int* rowU32 = (const unsigned int*)row;
        const float4* x4 = (const float4*)x;
        int chunks = cols >> 3;
        for (int i = lane; i < chunks; i += 32) {
            unsigned int packed = rowU32[i];
            float s = rowScales[(i << 3) / groupSize];
            float4 xa = x4[i * 2];
            float4 xb = x4[i * 2 + 1];
            float q0 = (float)((int)(packed & 0x0Fu) - 8);
            float q1 = (float)((int)((packed >> 4) & 0x0Fu) - 8);
            float q2 = (float)((int)((packed >> 8) & 0x0Fu) - 8);
            float q3 = (float)((int)((packed >> 12) & 0x0Fu) - 8);
            float q4 = (float)((int)((packed >> 16) & 0x0Fu) - 8);
            float q5 = (float)((int)((packed >> 20) & 0x0Fu) - 8);
            float q6 = (float)((int)((packed >> 24) & 0x0Fu) - 8);
            float q7 = (float)((int)((packed >> 28) & 0x0Fu) - 8);
            sum += (q0 * xa.x + q1 * xa.y + q2 * xa.z + q3 * xa.w +
                    q4 * xb.x + q5 * xb.y + q6 * xb.z + q7 * xb.w) * s;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            unsigned char b = row[c >> 1];
            int nib = ((c & 1) == 0) ? (b & 0x0F) : (b >> 4);
            float s = rowScales[c / groupSize];
            sum += (float)(nib - 8) * s * x[c];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0) {
        if (bias != NULL) {
            sum += bias[r];
        }
        out[r] = sum;
    }
}

// 2-rows-per-warp Q4 GEMV reusing x in registers for large output projections
// (e.g. k/v/q/gate/up/LM head). Caller guarantees cols%16==0, power-of-2
// groupSize>=16, 4-byte alignment of W, and 16-byte alignment of x.
// Uses uint4 (32 cols/iter) when cols%32==0, groupSize>=32, and W is 16-byte aligned;
// otherwise uses uint2 (16 cols/iter) when 8-byte aligned or 2x uint32 loads.
static __device__ __forceinline__ float eos_dec_q4_dot8(unsigned int packed, float4 xa, float4 xb) {
    float acc = (float)((int)(packed & 0x0Fu) - 8) * xa.x;
    acc = fmaf((float)((int)((packed >> 4) & 0x0Fu) - 8), xa.y, acc);
    acc = fmaf((float)((int)((packed >> 8) & 0x0Fu) - 8), xa.z, acc);
    acc = fmaf((float)((int)((packed >> 12) & 0x0Fu) - 8), xa.w, acc);
    acc = fmaf((float)((int)((packed >> 16) & 0x0Fu) - 8), xb.x, acc);
    acc = fmaf((float)((int)((packed >> 20) & 0x0Fu) - 8), xb.y, acc);
    acc = fmaf((float)((int)((packed >> 24) & 0x0Fu) - 8), xb.z, acc);
    acc = fmaf((float)((int)((packed >> 28) & 0x0Fu) - 8), xb.w, acc);
    return acc;
}

extern "C" __global__ void eos_dec_gemv_q4_2row(
    const unsigned char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int rows,
    int cols,
    int groupSize
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r0 = (int)blockIdx.x * 8 + warpId * 2;
    if (r0 >= rows) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);

    int bytesPerRow = (cols + 1) >> 1;
    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    const unsigned char* rptr0 = W + (size_t)r0 * (size_t)bytesPerRow;
    const unsigned char* rptr1 = has1 ? (W + (size_t)r1 * (size_t)bytesPerRow) : rptr0;
    const float* sc0 = scales + (size_t)r0 * (size_t)groupsPerRow;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)groupsPerRow) : sc0;
    const float4* x4 = (const float4*)x;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if ((cols & 31) == 0 && groupSize >= 32 && ((((unsigned long long)W) & 15ULL) == 0ULL)) {
        const uint4* row0 = (const uint4*)rptr0;
        const uint4* row1 = (const uint4*)rptr1;
        int cols32 = cols >> 5;
        int gShift = __ffs(groupSize) - 6;
        for (int i = lane; i < cols32; i += 32) {
            int xb = i << 3;
            int g = i >> gShift;

            uint4 p0 = __ldg(row0 + i);
            float s0 = __ldg(sc0 + g);
            float acc0 = eos_dec_q4_dot8(p0.x, __ldg(x4 + xb + 0), __ldg(x4 + xb + 1)) +
                         eos_dec_q4_dot8(p0.y, __ldg(x4 + xb + 2), __ldg(x4 + xb + 3)) +
                         eos_dec_q4_dot8(p0.z, __ldg(x4 + xb + 4), __ldg(x4 + xb + 5)) +
                         eos_dec_q4_dot8(p0.w, __ldg(x4 + xb + 6), __ldg(x4 + xb + 7));
            sum0 = fmaf(acc0, s0, sum0);

            if (has1) {
                uint4 p1 = __ldg(row1 + i);
                float s1 = __ldg(sc1 + g);
                float acc1 = eos_dec_q4_dot8(p1.x, __ldg(x4 + xb + 0), __ldg(x4 + xb + 1)) +
                             eos_dec_q4_dot8(p1.y, __ldg(x4 + xb + 2), __ldg(x4 + xb + 3)) +
                             eos_dec_q4_dot8(p1.z, __ldg(x4 + xb + 4), __ldg(x4 + xb + 5)) +
                             eos_dec_q4_dot8(p1.w, __ldg(x4 + xb + 6), __ldg(x4 + xb + 7));
                sum1 = fmaf(acc1, s1, sum1);
            }
        }
    } else {
        int cols16 = cols >> 4;
        int gShift = __ffs(groupSize) - 5;
        bool align8 = ((((unsigned long long)W) & 7ULL) == 0ULL);
        const uint2* row0u2 = (const uint2*)rptr0;
        const uint2* row1u2 = (const uint2*)rptr1;
        const unsigned int* row0u32 = (const unsigned int*)rptr0;
        const unsigned int* row1u32 = (const unsigned int*)rptr1;
        for (int i = lane; i < cols16; i += 32) {
            int xb = i << 2;
            float4 b0 = __ldg(x4 + xb + 0);
            float4 b1 = __ldg(x4 + xb + 1);
            float4 b2 = __ldg(x4 + xb + 2);
            float4 b3 = __ldg(x4 + xb + 3);
            int g = i >> gShift;

            unsigned int p0x, p0y;
            if (align8) {
                uint2 p0 = __ldg(row0u2 + i);
                p0x = p0.x;
                p0y = p0.y;
            } else {
                p0x = __ldg(row0u32 + (i << 1));
                p0y = __ldg(row0u32 + (i << 1) + 1);
            }
            float s0 = __ldg(sc0 + g);
            float acc0 = eos_dec_q4_dot8(p0x, b0, b1) + eos_dec_q4_dot8(p0y, b2, b3);
            sum0 = fmaf(acc0, s0, sum0);

            if (has1) {
                unsigned int p1x, p1y;
                if (align8) {
                    uint2 p1 = __ldg(row1u2 + i);
                    p1x = p1.x;
                    p1y = p1.y;
                } else {
                    p1x = __ldg(row1u32 + (i << 1));
                    p1y = __ldg(row1u32 + (i << 1) + 1);
                }
                float s1 = __ldg(sc1 + g);
                float acc1 = eos_dec_q4_dot8(p1x, b0, b1) + eos_dec_q4_dot8(p1y, b2, b3);
                sum1 = fmaf(acc1, s1, sum1);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, off);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, off);
    }
    if (lane == 0) {
        if (bias != NULL) {
            sum0 += __ldg(bias + r0);
            if (has1) sum1 += __ldg(bias + r1);
        }
        out[r0] = sum0;
        if (has1) out[r1] = sum1;
    }
}

static __device__ __forceinline__ float eos_dec_q8_dot16(uint4 p, float4 b0, float4 b1, float4 b2, float4 b3) {
    float acc = (float)(signed char)(p.x & 0xFFu) * b0.x;
    acc = fmaf((float)(signed char)((p.x >> 8) & 0xFFu), b0.y, acc);
    acc = fmaf((float)(signed char)((p.x >> 16) & 0xFFu), b0.z, acc);
    acc = fmaf((float)(signed char)((p.x >> 24) & 0xFFu), b0.w, acc);
    acc = fmaf((float)(signed char)(p.y & 0xFFu), b1.x, acc);
    acc = fmaf((float)(signed char)((p.y >> 8) & 0xFFu), b1.y, acc);
    acc = fmaf((float)(signed char)((p.y >> 16) & 0xFFu), b1.z, acc);
    acc = fmaf((float)(signed char)((p.y >> 24) & 0xFFu), b1.w, acc);
    acc = fmaf((float)(signed char)(p.z & 0xFFu), b2.x, acc);
    acc = fmaf((float)(signed char)((p.z >> 8) & 0xFFu), b2.y, acc);
    acc = fmaf((float)(signed char)((p.z >> 16) & 0xFFu), b2.z, acc);
    acc = fmaf((float)(signed char)((p.z >> 24) & 0xFFu), b2.w, acc);
    acc = fmaf((float)(signed char)(p.w & 0xFFu), b3.x, acc);
    acc = fmaf((float)(signed char)((p.w >> 8) & 0xFFu), b3.y, acc);
    acc = fmaf((float)(signed char)((p.w >> 16) & 0xFFu), b3.z, acc);
    acc = fmaf((float)(signed char)((p.w >> 24) & 0xFFu), b3.w, acc);
    return acc;
}

static __device__ __forceinline__ float eos_dec_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Fused Gate+Up+SwiGLU 2-row Q8 GEMV: reads x once per group for both Gate and Up,
// computes silu(gate)*up in registers, and writes directly to out.
extern "C" __global__ void eos_dec_gemv_gate_up_swiglu_q8_2row(
    const signed char* __restrict__ wGate,
    const float* __restrict__ sGate,
    const signed char* __restrict__ wUp,
    const float* __restrict__ sUp,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols,
    int groupSize
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r0 = (int)blockIdx.x * 8 + warpId * 2;
    if (r0 >= rows) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);

    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    size_t rowOff0 = (size_t)r0 * (size_t)cols;
    size_t rowOff1 = has1 ? ((size_t)r1 * (size_t)cols) : rowOff0;
    size_t scOff0 = (size_t)r0 * (size_t)groupsPerRow;
    size_t scOff1 = has1 ? ((size_t)r1 * (size_t)groupsPerRow) : scOff0;

    const uint4* gRow0 = (const uint4*)(wGate + rowOff0);
    const uint4* gRow1 = (const uint4*)(wGate + rowOff1);
    const uint4* uRow0 = (const uint4*)(wUp + rowOff0);
    const uint4* uRow1 = (const uint4*)(wUp + rowOff1);
    const float* gSc0 = sGate + scOff0;
    const float* gSc1 = sGate + scOff1;
    const float* uSc0 = sUp + scOff0;
    const float* uSc1 = sUp + scOff1;
    const float4* x4 = (const float4*)x;
    int cols16 = cols >> 4;
    int gShift = __ffs(groupSize) - 5;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int i = lane; i < cols16; i += 32) {
        int xb = i << 2;
        float4 b0 = __ldg(x4 + xb + 0);
        float4 b1 = __ldg(x4 + xb + 1);
        float4 b2 = __ldg(x4 + xb + 2);
        float4 b3 = __ldg(x4 + xb + 3);
        int g = i >> gShift;
        g0 = fmaf(eos_dec_q8_dot16(__ldg(gRow0 + i), b0, b1, b2, b3), __ldg(gSc0 + g), g0);
        u0 = fmaf(eos_dec_q8_dot16(__ldg(uRow0 + i), b0, b1, b2, b3), __ldg(uSc0 + g), u0);
        if (has1) {
            g1 = fmaf(eos_dec_q8_dot16(__ldg(gRow1 + i), b0, b1, b2, b3), __ldg(gSc1 + g), g1);
            u1 = fmaf(eos_dec_q8_dot16(__ldg(uRow1 + i), b0, b1, b2, b3), __ldg(uSc1 + g), u1);
        }
    }
    g0 = eos_dec_warp_sum(g0);
    u0 = eos_dec_warp_sum(u0);
    g1 = eos_dec_warp_sum(g1);
    u1 = eos_dec_warp_sum(u1);
    if (lane == 0) {
        out[r0] = (g0 / (1.0f + expf(-g0))) * u0;
        if (has1) out[r1] = (g1 / (1.0f + expf(-g1))) * u1;
    }
}

// Fused Gate+Up+SwiGLU 2-row Q4 GEMV.
extern "C" __global__ void eos_dec_gemv_gate_up_swiglu_q4_2row(
    const unsigned char* __restrict__ wGate,
    const float* __restrict__ sGate,
    const unsigned char* __restrict__ wUp,
    const float* __restrict__ sUp,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols,
    int groupSize
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r0 = (int)blockIdx.x * 8 + warpId * 2;
    if (r0 >= rows) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);

    int bytesPerRow = (cols + 1) >> 1;
    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    size_t rowOff0 = (size_t)r0 * (size_t)bytesPerRow;
    size_t rowOff1 = has1 ? ((size_t)r1 * (size_t)bytesPerRow) : rowOff0;
    size_t scOff0 = (size_t)r0 * (size_t)groupsPerRow;
    size_t scOff1 = has1 ? ((size_t)r1 * (size_t)groupsPerRow) : scOff0;

    const unsigned char* gPtr0 = wGate + rowOff0;
    const unsigned char* gPtr1 = wGate + rowOff1;
    const unsigned char* uPtr0 = wUp + rowOff0;
    const unsigned char* uPtr1 = wUp + rowOff1;
    const float* gSc0 = sGate + scOff0;
    const float* gSc1 = sGate + scOff1;
    const float* uSc0 = sUp + scOff0;
    const float* uSc1 = sUp + scOff1;
    const float4* x4 = (const float4*)x;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    if ((cols & 31) == 0 && groupSize >= 32 && ((((unsigned long long)wGate | (unsigned long long)wUp) & 15ULL) == 0ULL)) {
        const uint4* gRow0 = (const uint4*)gPtr0;
        const uint4* gRow1 = (const uint4*)gPtr1;
        const uint4* uRow0 = (const uint4*)uPtr0;
        const uint4* uRow1 = (const uint4*)uPtr1;
        int cols32 = cols >> 5;
        int gShift = __ffs(groupSize) - 6;
        for (int i = lane; i < cols32; i += 32) {
            int xb = i << 3;
            float4 b0 = __ldg(x4 + xb + 0);
            float4 b1 = __ldg(x4 + xb + 1);
            float4 b2 = __ldg(x4 + xb + 2);
            float4 b3 = __ldg(x4 + xb + 3);
            float4 b4 = __ldg(x4 + xb + 4);
            float4 b5 = __ldg(x4 + xb + 5);
            float4 b6 = __ldg(x4 + xb + 6);
            float4 b7 = __ldg(x4 + xb + 7);
            int g = i >> gShift;
            {
                uint4 p = __ldg(gRow0 + i);
                float acc = eos_dec_q4_dot8(p.x, b0, b1) + eos_dec_q4_dot8(p.y, b2, b3) +
                            eos_dec_q4_dot8(p.z, b4, b5) + eos_dec_q4_dot8(p.w, b6, b7);
                g0 = fmaf(acc, __ldg(gSc0 + g), g0);
            }
            {
                uint4 p = __ldg(uRow0 + i);
                float acc = eos_dec_q4_dot8(p.x, b0, b1) + eos_dec_q4_dot8(p.y, b2, b3) +
                            eos_dec_q4_dot8(p.z, b4, b5) + eos_dec_q4_dot8(p.w, b6, b7);
                u0 = fmaf(acc, __ldg(uSc0 + g), u0);
            }
            if (has1) {
                {
                    uint4 p = __ldg(gRow1 + i);
                    float acc = eos_dec_q4_dot8(p.x, b0, b1) + eos_dec_q4_dot8(p.y, b2, b3) +
                                eos_dec_q4_dot8(p.z, b4, b5) + eos_dec_q4_dot8(p.w, b6, b7);
                    g1 = fmaf(acc, __ldg(gSc1 + g), g1);
                }
                {
                    uint4 p = __ldg(uRow1 + i);
                    float acc = eos_dec_q4_dot8(p.x, b0, b1) + eos_dec_q4_dot8(p.y, b2, b3) +
                                eos_dec_q4_dot8(p.z, b4, b5) + eos_dec_q4_dot8(p.w, b6, b7);
                    u1 = fmaf(acc, __ldg(uSc1 + g), u1);
                }
            }
        }
    } else {
        int cols16 = cols >> 4;
        int gShift = __ffs(groupSize) - 5;
        bool align8 = ((((unsigned long long)wGate | (unsigned long long)wUp) & 7ULL) == 0ULL);
        for (int i = lane; i < cols16; i += 32) {
            int xb = i << 2;
            float4 b0 = __ldg(x4 + xb + 0);
            float4 b1 = __ldg(x4 + xb + 1);
            float4 b2 = __ldg(x4 + xb + 2);
            float4 b3 = __ldg(x4 + xb + 3);
            int g = i >> gShift;
            unsigned int px, py;
            if (align8) {
                uint2 p = __ldg(((const uint2*)gPtr0) + i); px = p.x; py = p.y;
            } else {
                const unsigned int* p = (const unsigned int*)gPtr0;
                px = __ldg(p + (i << 1)); py = __ldg(p + (i << 1) + 1);
            }
            g0 = fmaf(eos_dec_q4_dot8(px, b0, b1) + eos_dec_q4_dot8(py, b2, b3), __ldg(gSc0 + g), g0);
            if (align8) {
                uint2 p = __ldg(((const uint2*)uPtr0) + i); px = p.x; py = p.y;
            } else {
                const unsigned int* p = (const unsigned int*)uPtr0;
                px = __ldg(p + (i << 1)); py = __ldg(p + (i << 1) + 1);
            }
            u0 = fmaf(eos_dec_q4_dot8(px, b0, b1) + eos_dec_q4_dot8(py, b2, b3), __ldg(uSc0 + g), u0);
            if (has1) {
                if (align8) {
                    uint2 p = __ldg(((const uint2*)gPtr1) + i); px = p.x; py = p.y;
                } else {
                    const unsigned int* p = (const unsigned int*)gPtr1;
                    px = __ldg(p + (i << 1)); py = __ldg(p + (i << 1) + 1);
                }
                g1 = fmaf(eos_dec_q4_dot8(px, b0, b1) + eos_dec_q4_dot8(py, b2, b3), __ldg(gSc1 + g), g1);
                if (align8) {
                    uint2 p = __ldg(((const uint2*)uPtr1) + i); px = p.x; py = p.y;
                } else {
                    const unsigned int* p = (const unsigned int*)uPtr1;
                    px = __ldg(p + (i << 1)); py = __ldg(p + (i << 1) + 1);
                }
                u1 = fmaf(eos_dec_q4_dot8(px, b0, b1) + eos_dec_q4_dot8(py, b2, b3), __ldg(uSc1 + g), u1);
            }
        }
    }
    g0 = eos_dec_warp_sum(g0);
    u0 = eos_dec_warp_sum(u0);
    g1 = eos_dec_warp_sum(g1);
    u1 = eos_dec_warp_sum(u1);
    if (lane == 0) {
        out[r0] = (g0 / (1.0f + expf(-g0))) * u0;
        if (has1) out[r1] = (g1 / (1.0f + expf(-g1))) * u1;
    }
}

// Fused QKV 3-matrix 2-row Q8 GEMV spanning qDim + 2*kvDim.
// Caller guarantees qDim and kvDim are even so no warp pair straddles a matrix boundary.
extern "C" __global__ void eos_dec_gemv_qkv_q8_2row(
    const signed char* __restrict__ wQ,
    const float* __restrict__ sQ,
    const float* __restrict__ bQ,
    const signed char* __restrict__ wK,
    const float* __restrict__ sK,
    const float* __restrict__ bK,
    const signed char* __restrict__ wV,
    const float* __restrict__ sV,
    const float* __restrict__ bV,
    const float* __restrict__ x,
    float* __restrict__ outQ,
    float* __restrict__ outK,
    float* __restrict__ outV,
    int qDim,
    int kvDim,
    int cols,
    int groupSize
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int gr0 = (int)blockIdx.x * 8 + warpId * 2;
    int totalRows = qDim + 2 * kvDim;
    if (gr0 >= totalRows) return;

    const signed char* W;
    const float* scales;
    const float* bias;
    float* out;
    int r0, rows;
    if (gr0 < qDim) {
        W = wQ; scales = sQ; bias = bQ; out = outQ; r0 = gr0; rows = qDim;
    } else if (gr0 < qDim + kvDim) {
        W = wK; scales = sK; bias = bK; out = outK; r0 = gr0 - qDim; rows = kvDim;
    } else {
        W = wV; scales = sV; bias = bV; out = outV; r0 = gr0 - qDim - kvDim; rows = kvDim;
    }
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);

    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    const uint4* row0 = (const uint4*)(W + (size_t)r0 * (size_t)cols);
    const uint4* row1 = has1 ? (const uint4*)(W + (size_t)r1 * (size_t)cols) : row0;
    const float* sc0 = scales + (size_t)r0 * (size_t)groupsPerRow;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)groupsPerRow) : sc0;
    const float4* x4 = (const float4*)x;
    int cols16 = cols >> 4;
    int gShift = __ffs(groupSize) - 5;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int i = lane; i < cols16; i += 32) {
        int xb = i << 2;
        float4 b0 = __ldg(x4 + xb + 0);
        float4 b1 = __ldg(x4 + xb + 1);
        float4 b2 = __ldg(x4 + xb + 2);
        float4 b3 = __ldg(x4 + xb + 3);
        int g = i >> gShift;
        sum0 = fmaf(eos_dec_q8_dot16(__ldg(row0 + i), b0, b1, b2, b3), __ldg(sc0 + g), sum0);
        if (has1) {
            sum1 = fmaf(eos_dec_q8_dot16(__ldg(row1 + i), b0, b1, b2, b3), __ldg(sc1 + g), sum1);
        }
    }
    sum0 = eos_dec_warp_sum(sum0);
    sum1 = eos_dec_warp_sum(sum1);
    if (lane == 0) {
        if (bias != NULL) {
            sum0 += __ldg(bias + r0);
            if (has1) sum1 += __ldg(bias + r1);
        }
        out[r0] = sum0;
        if (has1) out[r1] = sum1;
    }
}

// Fused QKV 3-matrix 2-row Q4 GEMV spanning qDim + 2*kvDim.
extern "C" __global__ void eos_dec_gemv_qkv_q4_2row(
    const unsigned char* __restrict__ wQ,
    const float* __restrict__ sQ,
    const float* __restrict__ bQ,
    const unsigned char* __restrict__ wK,
    const float* __restrict__ sK,
    const float* __restrict__ bK,
    const unsigned char* __restrict__ wV,
    const float* __restrict__ sV,
    const float* __restrict__ bV,
    const float* __restrict__ x,
    float* __restrict__ outQ,
    float* __restrict__ outK,
    float* __restrict__ outV,
    int qDim,
    int kvDim,
    int cols,
    int groupSize
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int gr0 = (int)blockIdx.x * 8 + warpId * 2;
    int totalRows = qDim + 2 * kvDim;
    if (gr0 >= totalRows) return;

    const unsigned char* W;
    const float* scales;
    const float* bias;
    float* out;
    int r0, rows;
    if (gr0 < qDim) {
        W = wQ; scales = sQ; bias = bQ; out = outQ; r0 = gr0; rows = qDim;
    } else if (gr0 < qDim + kvDim) {
        W = wK; scales = sK; bias = bK; out = outK; r0 = gr0 - qDim; rows = kvDim;
    } else {
        W = wV; scales = sV; bias = bV; out = outV; r0 = gr0 - qDim - kvDim; rows = kvDim;
    }
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);

    int bytesPerRow = (cols + 1) >> 1;
    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    const unsigned char* rptr0 = W + (size_t)r0 * (size_t)bytesPerRow;
    const unsigned char* rptr1 = has1 ? (W + (size_t)r1 * (size_t)bytesPerRow) : rptr0;
    const float* sc0 = scales + (size_t)r0 * (size_t)groupsPerRow;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)groupsPerRow) : sc0;
    const float4* x4 = (const float4*)x;

    float sum0 = 0.0f, sum1 = 0.0f;
    if ((cols & 31) == 0 && groupSize >= 32 && ((((unsigned long long)W) & 15ULL) == 0ULL)) {
        const uint4* row0 = (const uint4*)rptr0;
        const uint4* row1 = (const uint4*)rptr1;
        int cols32 = cols >> 5;
        int gShift = __ffs(groupSize) - 6;
        for (int i = lane; i < cols32; i += 32) {
            int xb = i << 3;
            int g = i >> gShift;
            uint4 p0 = __ldg(row0 + i);
            float acc0 = eos_dec_q4_dot8(p0.x, __ldg(x4 + xb + 0), __ldg(x4 + xb + 1)) +
                         eos_dec_q4_dot8(p0.y, __ldg(x4 + xb + 2), __ldg(x4 + xb + 3)) +
                         eos_dec_q4_dot8(p0.z, __ldg(x4 + xb + 4), __ldg(x4 + xb + 5)) +
                         eos_dec_q4_dot8(p0.w, __ldg(x4 + xb + 6), __ldg(x4 + xb + 7));
            sum0 = fmaf(acc0, __ldg(sc0 + g), sum0);
            if (has1) {
                uint4 p1 = __ldg(row1 + i);
                float acc1 = eos_dec_q4_dot8(p1.x, __ldg(x4 + xb + 0), __ldg(x4 + xb + 1)) +
                             eos_dec_q4_dot8(p1.y, __ldg(x4 + xb + 2), __ldg(x4 + xb + 3)) +
                             eos_dec_q4_dot8(p1.z, __ldg(x4 + xb + 4), __ldg(x4 + xb + 5)) +
                             eos_dec_q4_dot8(p1.w, __ldg(x4 + xb + 6), __ldg(x4 + xb + 7));
                sum1 = fmaf(acc1, __ldg(sc1 + g), sum1);
            }
        }
    } else {
        int cols16 = cols >> 4;
        int gShift = __ffs(groupSize) - 5;
        bool align8 = ((((unsigned long long)W) & 7ULL) == 0ULL);
        for (int i = lane; i < cols16; i += 32) {
            int xb = i << 2;
            float4 b0 = __ldg(x4 + xb + 0);
            float4 b1 = __ldg(x4 + xb + 1);
            float4 b2 = __ldg(x4 + xb + 2);
            float4 b3 = __ldg(x4 + xb + 3);
            int g = i >> gShift;
            unsigned int px, py;
            if (align8) {
                uint2 p = __ldg(((const uint2*)rptr0) + i); px = p.x; py = p.y;
            } else {
                const unsigned int* p = (const unsigned int*)rptr0;
                px = __ldg(p + (i << 1)); py = __ldg(p + (i << 1) + 1);
            }
            sum0 = fmaf(eos_dec_q4_dot8(px, b0, b1) + eos_dec_q4_dot8(py, b2, b3), __ldg(sc0 + g), sum0);
            if (has1) {
                if (align8) {
                    uint2 p = __ldg(((const uint2*)rptr1) + i); px = p.x; py = p.y;
                } else {
                    const unsigned int* p = (const unsigned int*)rptr1;
                    px = __ldg(p + (i << 1)); py = __ldg(p + (i << 1) + 1);
                }
                sum1 = fmaf(eos_dec_q4_dot8(px, b0, b1) + eos_dec_q4_dot8(py, b2, b3), __ldg(sc1 + g), sum1);
            }
        }
    }
    sum0 = eos_dec_warp_sum(sum0);
    sum1 = eos_dec_warp_sum(sum1);
    if (lane == 0) {
        if (bias != NULL) {
            sum0 += __ldg(bias + r0);
            if (has1) sum1 += __ldg(bias + r1);
        }
        out[r0] = sum0;
        if (has1) out[r1] = sum1;
    }
}

// Single-block fused residual add + RMSNorm for T=1 decode:
// x[i] += delta[i]; outNorm[i] = x[i] * rsqrt(mean(x^2) + eps) * normW[i].
extern "C" __global__ void eos_dec_add_rmsnorm_f32(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ normW,
    float* __restrict__ outNorm,
    int C,
    float eps
) {
    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    float vsum = 0.0f;
    bool vec4 = ((C & 3) == 0) &&
                ((((unsigned long long)x | (unsigned long long)delta | (unsigned long long)normW | (unsigned long long)outNorm) & 15ULL) == 0ULL);
    if (vec4) {
        float4* x4 = (float4*)x;
        const float4* d4 = (const float4*)delta;
        int C4 = C >> 2;
        for (int i = tid; i < C4; i += 256) {
            float4 xv = x4[i];
            float4 dv = __ldg(d4 + i);
            float4 s;
            s.x = xv.x + dv.x;
            s.y = xv.y + dv.y;
            s.z = xv.z + dv.z;
            s.w = xv.w + dv.w;
            x4[i] = s;
            vsum = fmaf(s.x, s.x, vsum);
            vsum = fmaf(s.y, s.y, vsum);
            vsum = fmaf(s.z, s.z, vsum);
            vsum = fmaf(s.w, s.w, vsum);
        }
    } else {
        for (int c = tid; c < C; c += 256) {
            float v = x[c] + delta[c];
            x[c] = v;
            vsum = fmaf(v, v, vsum);
        }
    }
    vsum = eos_dec_warp_sum(vsum);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[warpId] = vsum;
    __syncthreads();
    if (warpId == 0) {
        float val = (lane < 8) ? sWarp[lane] : 0.0f;
        val = eos_dec_warp_sum(val);
        if (lane == 0) sWarp[0] = rsqrtf(val / (float)C + eps);
    }
    __syncthreads();
    float invRms = sWarp[0];
    if (vec4) {
        const float4* x4 = (const float4*)x;
        const float4* w4 = (const float4*)normW;
        float4* o4 = (float4*)outNorm;
        int C4 = C >> 2;
        for (int i = tid; i < C4; i += 256) {
            float4 v = x4[i];
            float4 g = __ldg(w4 + i);
            float4 r;
            r.x = v.x * invRms * g.x;
            r.y = v.y * invRms * g.y;
            r.z = v.z * invRms * g.z;
            r.w = v.w * invRms * g.w;
            o4[i] = r;
        }
    } else {
        for (int c = tid; c < C; c += 256) {
            outNorm[c] = x[c] * invRms * __ldg(normW + c);
        }
    }
}

// Warp-level Q4 activation quantizer: 1 warp per group of 64 floats.
// Splits even/odd indices into signed int8 xe/xo so Q4 nibbles multiply with 2 masks + __dp4a.
static __device__ __forceinline__ void eos_dec_quant_group64_q4(
    const float* __restrict__ src,
    signed char* __restrict__ xe,
    signed char* __restrict__ xo,
    float* __restrict__ xs,
    float* __restrict__ xsum32,
    int g,
    int lane
) {
    int base = (g << 6) + (lane << 1);
    float2 v = __ldg((const float2*)(src + base));
    float av = fmaxf(fabsf(v.x), fabsf(v.y));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
    }
    float s = av * (1.0f / 127.0f);
    float invS = (s > 0.0f) ? (1.0f / s) : 0.0f;
    float sv = v.x + v.y;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sv += __shfl_xor_sync(0xFFFFFFFFu, sv, off);
    }
    if ((lane & 15) == 0) {
        xsum32[(g << 1) + (lane >> 4)] = 8.0f * sv;
    }
    if (lane == 0) {
        xs[g] = s;
    }
    int qe = __float2int_rn(v.x * invS);
    int qo = __float2int_rn(v.y * invS);
    if (qe > 127) qe = 127; else if (qe < -127) qe = -127;
    if (qo > 127) qo = 127; else if (qo < -127) qo = -127;
    xe[(g << 5) + lane] = (signed char)qe;
    xo[(g << 5) + lane] = (signed char)qo;
}

extern "C" __global__ void eos_dec_quant_x_q4_64(
    const float* __restrict__ x,
    signed char* __restrict__ xe,
    signed char* __restrict__ xo,
    float* __restrict__ xs,
    float* __restrict__ xsum32,
    int cols
) {
    int g = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    if ((g << 6) >= cols) return;
    eos_dec_quant_group64_q4(x, xe, xo, xs, xsum32, g, (int)(threadIdx.x & 31));
}

extern "C" __global__ void eos_dec_add_rmsnorm_q4_f32(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ normW,
    float* __restrict__ outNorm,
    signed char* __restrict__ xe,
    signed char* __restrict__ xo,
    float* __restrict__ xs,
    float* __restrict__ xsum32,
    int C,
    float eps
) {
    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    float vsum = 0.0f;
    float4* x4 = (float4*)x;
    const float4* d4 = (const float4*)delta;
    int C4 = C >> 2;
    for (int i = tid; i < C4; i += 256) {
        float4 xv = x4[i];
        float4 dv = __ldg(d4 + i);
        float4 s;
        s.x = xv.x + dv.x;
        s.y = xv.y + dv.y;
        s.z = xv.z + dv.z;
        s.w = xv.w + dv.w;
        x4[i] = s;
        vsum = fmaf(s.x, s.x, vsum);
        vsum = fmaf(s.y, s.y, vsum);
        vsum = fmaf(s.z, s.z, vsum);
        vsum = fmaf(s.w, s.w, vsum);
    }
    vsum = eos_dec_warp_sum(vsum);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[warpId] = vsum;
    __syncthreads();
    if (warpId == 0) {
        float val = (lane < 8) ? sWarp[lane] : 0.0f;
        val = eos_dec_warp_sum(val);
        if (lane == 0) sWarp[0] = rsqrtf(val / (float)C + eps);
    }
    __syncthreads();
    float invRms = sWarp[0];
    const float4* w4 = (const float4*)normW;
    float4* o4 = (float4*)outNorm;
    for (int i = tid; i < C4; i += 256) {
        float4 v = x4[i];
        float4 g = __ldg(w4 + i);
        float4 r;
        r.x = v.x * invRms * g.x;
        r.y = v.y * invRms * g.y;
        r.z = v.z * invRms * g.z;
        r.w = v.w * invRms * g.w;
        o4[i] = r;
    }
    __syncthreads();
    int nGroups = C >> 6;
    for (int g = warpId; g < nGroups; g += 8) {
        eos_dec_quant_group64_q4(outNorm, xe, xo, xs, xsum32, g, lane);
    }
}

static __device__ __forceinline__ int eos_dec_q4_dp4a_32(uint4 p, int4 ev, int4 ov) {
    int acc = __dp4a((int)(p.x & 0x0F0F0F0Fu), ev.x, 0);
    acc = __dp4a((int)((p.x >> 4) & 0x0F0F0F0Fu), ov.x, acc);
    acc = __dp4a((int)(p.y & 0x0F0F0F0Fu), ev.y, acc);
    acc = __dp4a((int)((p.y >> 4) & 0x0F0F0F0Fu), ov.y, acc);
    acc = __dp4a((int)(p.z & 0x0F0F0F0Fu), ev.z, acc);
    acc = __dp4a((int)((p.z >> 4) & 0x0F0F0F0Fu), ov.z, acc);
    acc = __dp4a((int)(p.w & 0x0F0F0F0Fu), ev.w, acc);
    acc = __dp4a((int)((p.w >> 4) & 0x0F0F0F0Fu), ov.w, acc);
    return acc;
}

// 1-row-per-warp Q4 DP4A GEMV (gs == 64, cols % 64 == 0, 128 threads/block = 4 rows/block).
extern "C" __global__ void eos_dec_gemv_q4_dp4a(
    const unsigned char* __restrict__ W,
    const float* __restrict__ scales,
    const int* __restrict__ xe,
    const int* __restrict__ xo,
    const float* __restrict__ xs,
    const float* __restrict__ xsum32,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warpId;
    if (r >= rows) return;

    int bpr = cols >> 1;
    int gpr = cols >> 6;
    const uint4* row = (const uint4*)(W + (size_t)r * (size_t)bpr);
    const float* sc = scales + (size_t)r * (size_t)gpr;
    const int4* xe4 = (const int4*)xe;
    const int4* xo4 = (const int4*)xo;
    int cols32 = cols >> 5;

    float sum = 0.0f;
    for (int i = lane; i < cols32; i += 32) {
        int4 ev = __ldg(xe4 + i);
        int4 ov = __ldg(xo4 + i);
        int g = i >> 1;
        int acc = eos_dec_q4_dp4a_32(__ldg(row + i), ev, ov);
        sum = fmaf(fmaf((float)acc, __ldg(xs + g), -__ldg(xsum32 + i)), __ldg(sc + g), sum);
    }
    sum = eos_dec_warp_sum(sum);
    if (lane == 0) {
        if (bias != NULL) sum += __ldg(bias + r);
        out[r] = sum;
    }
}

// Fused QKV 2-row-per-warp Q4 DP4A GEMV (gs == 64, cols % 64 == 0, even qDim & kvDim).
extern "C" __global__ void eos_dec_gemv_qkv_q4_dp4a(
    const unsigned char* __restrict__ wQ,
    const float* __restrict__ sQ,
    const float* __restrict__ bQ,
    const unsigned char* __restrict__ wK,
    const float* __restrict__ sK,
    const float* __restrict__ bK,
    const unsigned char* __restrict__ wV,
    const float* __restrict__ sV,
    const float* __restrict__ bV,
    const int* __restrict__ xe,
    const int* __restrict__ xo,
    const float* __restrict__ xs,
    const float* __restrict__ xsum32,
    float* __restrict__ outQ,
    float* __restrict__ outK,
    float* __restrict__ outV,
    int qDim,
    int kvDim,
    int cols
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int gr0 = (int)blockIdx.x * 8 + warpId * 2;
    int totalRows = qDim + 2 * kvDim;
    if (gr0 >= totalRows) return;

    const unsigned char* W;
    const float* scales;
    const float* bias;
    float* out;
    int r0, rows;
    if (gr0 < qDim) {
        W = wQ; scales = sQ; bias = bQ; out = outQ; r0 = gr0; rows = qDim;
    } else if (gr0 < qDim + kvDim) {
        W = wK; scales = sK; bias = bK; out = outK; r0 = gr0 - qDim; rows = kvDim;
    } else {
        W = wV; scales = sV; bias = bV; out = outV; r0 = gr0 - qDim - kvDim; rows = kvDim;
    }
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);
    int bpr = cols >> 1;
    int gpr = cols >> 6;
    const uint4* row0 = (const uint4*)(W + (size_t)r0 * (size_t)bpr);
    const uint4* row1 = has1 ? (const uint4*)(W + (size_t)r1 * (size_t)bpr) : row0;
    const float* sc0 = scales + (size_t)r0 * (size_t)gpr;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)gpr) : sc0;
    const int4* xe4 = (const int4*)xe;
    const int4* xo4 = (const int4*)xo;
    int cols32 = cols >> 5;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int i = lane; i < cols32; i += 32) {
        int4 ev = __ldg(xe4 + i);
        int4 ov = __ldg(xo4 + i);
        int g = i >> 1;
        float xsc = __ldg(xs + g);
        float xb = __ldg(xsum32 + i);
        float d0 = fmaf((float)eos_dec_q4_dp4a_32(__ldg(row0 + i), ev, ov), xsc, -xb);
        sum0 = fmaf(d0, __ldg(sc0 + g), sum0);
        if (has1) {
            float d1 = fmaf((float)eos_dec_q4_dp4a_32(__ldg(row1 + i), ev, ov), xsc, -xb);
            sum1 = fmaf(d1, __ldg(sc1 + g), sum1);
        }
    }
    sum0 = eos_dec_warp_sum(sum0);
    sum1 = eos_dec_warp_sum(sum1);
    if (lane == 0) {
        if (bias != NULL) {
            sum0 += __ldg(bias + r0);
            if (has1) sum1 += __ldg(bias + r1);
        }
        out[r0] = sum0;
        if (has1) out[r1] = sum1;
    }
}

// Fused Gate+Up+SwiGLU 2-row-per-warp Q4 DP4A GEMV (gs == 64, cols % 64 == 0).
extern "C" __global__ void eos_dec_gemv_gate_up_swiglu_q4_dp4a(
    const unsigned char* __restrict__ wGate,
    const float* __restrict__ sGate,
    const unsigned char* __restrict__ wUp,
    const float* __restrict__ sUp,
    const int* __restrict__ xe,
    const int* __restrict__ xo,
    const float* __restrict__ xs,
    const float* __restrict__ xsum32,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r0 = (int)blockIdx.x * 8 + warpId * 2;
    if (r0 >= rows) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);
    int bpr = cols >> 1;
    int gpr = cols >> 6;
    size_t rowOff0 = (size_t)r0 * (size_t)bpr;
    size_t rowOff1 = has1 ? ((size_t)r1 * (size_t)bpr) : rowOff0;
    size_t scOff0 = (size_t)r0 * (size_t)gpr;
    size_t scOff1 = has1 ? ((size_t)r1 * (size_t)gpr) : scOff0;
    const uint4* gRow0 = (const uint4*)(wGate + rowOff0);
    const uint4* gRow1 = (const uint4*)(wGate + rowOff1);
    const uint4* uRow0 = (const uint4*)(wUp + rowOff0);
    const uint4* uRow1 = (const uint4*)(wUp + rowOff1);
    const float* gSc0 = sGate + scOff0;
    const float* gSc1 = sGate + scOff1;
    const float* uSc0 = sUp + scOff0;
    const float* uSc1 = sUp + scOff1;
    const int4* xe4 = (const int4*)xe;
    const int4* xo4 = (const int4*)xo;
    int cols32 = cols >> 5;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int i = lane; i < cols32; i += 32) {
        int4 ev = __ldg(xe4 + i);
        int4 ov = __ldg(xo4 + i);
        int g = i >> 1;
        float xsc = __ldg(xs + g);
        float xb = __ldg(xsum32 + i);
        g0 = fmaf(fmaf((float)eos_dec_q4_dp4a_32(__ldg(gRow0 + i), ev, ov), xsc, -xb), __ldg(gSc0 + g), g0);
        u0 = fmaf(fmaf((float)eos_dec_q4_dp4a_32(__ldg(uRow0 + i), ev, ov), xsc, -xb), __ldg(uSc0 + g), u0);
        if (has1) {
            g1 = fmaf(fmaf((float)eos_dec_q4_dp4a_32(__ldg(gRow1 + i), ev, ov), xsc, -xb), __ldg(gSc1 + g), g1);
            u1 = fmaf(fmaf((float)eos_dec_q4_dp4a_32(__ldg(uRow1 + i), ev, ov), xsc, -xb), __ldg(uSc1 + g), u1);
        }
    }
    g0 = eos_dec_warp_sum(g0);
    u0 = eos_dec_warp_sum(u0);
    g1 = eos_dec_warp_sum(g1);
    u1 = eos_dec_warp_sum(u1);
    if (lane == 0) {
        out[r0] = (g0 / (1.0f + expf(-g0))) * u0;
        if (has1) out[r1] = (g1 / (1.0f + expf(-g1))) * u1;
    }
}

// Warp-level Q8 activation quantizer: 1 warp per group of 64 floats.
// Quantizes symmetric int8 qx[i] = clamp(round(x[i] / xs[g]), -127, 127) for dp4a.s32.s32.
static __device__ __forceinline__ void eos_dec_quant_group64_q8(
    const float* __restrict__ src,
    signed char* __restrict__ qx,
    float* __restrict__ xs,
    int g,
    int lane
) {
    int base = (g << 6) + (lane << 1);
    float2 v = __ldg((const float2*)(src + base));
    float av = fmaxf(fabsf(v.x), fabsf(v.y));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
    }
    float s = av * (1.0f / 127.0f);
    float invS = (s > 0.0f) ? (1.0f / s) : 0.0f;
    if (lane == 0) {
        xs[g] = s;
    }
    int q0 = __float2int_rn(v.x * invS);
    int q1 = __float2int_rn(v.y * invS);
    if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
    if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
    char2 out2;
    out2.x = (signed char)q0;
    out2.y = (signed char)q1;
    ((char2*)qx)[(g << 5) + lane] = out2;
}

extern "C" __global__ void eos_dec_quant_x_q8_64(
    const float* __restrict__ x,
    signed char* __restrict__ qx,
    float* __restrict__ xs,
    int cols
) {
    int g = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    if ((g << 6) >= cols) return;
    eos_dec_quant_group64_q8(x, qx, xs, g, (int)(threadIdx.x & 31));
}

extern "C" __global__ void eos_dec_add_rmsnorm_q8_f32(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ normW,
    float* __restrict__ outNorm,
    signed char* __restrict__ qx,
    float* __restrict__ xs,
    int C,
    float eps
) {
    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    float vsum = 0.0f;
    float4* x4 = (float4*)x;
    const float4* d4 = (const float4*)delta;
    int C4 = C >> 2;
    for (int i = tid; i < C4; i += 256) {
        float4 xv = x4[i];
        float4 dv = __ldg(d4 + i);
        float4 s;
        s.x = xv.x + dv.x;
        s.y = xv.y + dv.y;
        s.z = xv.z + dv.z;
        s.w = xv.w + dv.w;
        x4[i] = s;
        vsum = fmaf(s.x, s.x, vsum);
        vsum = fmaf(s.y, s.y, vsum);
        vsum = fmaf(s.z, s.z, vsum);
        vsum = fmaf(s.w, s.w, vsum);
    }
    vsum = eos_dec_warp_sum(vsum);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[warpId] = vsum;
    __syncthreads();
    if (warpId == 0) {
        float val = (lane < 8) ? sWarp[lane] : 0.0f;
        val = eos_dec_warp_sum(val);
        if (lane == 0) sWarp[0] = rsqrtf(val / (float)C + eps);
    }
    __syncthreads();
    float invRms = sWarp[0];
    const float4* w4 = (const float4*)normW;
    float4* o4 = (float4*)outNorm;
    for (int i = tid; i < C4; i += 256) {
        float4 v = x4[i];
        float4 g = __ldg(w4 + i);
        float4 r;
        r.x = v.x * invRms * g.x;
        r.y = v.y * invRms * g.y;
        r.z = v.z * invRms * g.z;
        r.w = v.w * invRms * g.w;
        o4[i] = r;
    }
    __syncthreads();
    int nGroups = C >> 6;
    for (int g = warpId; g < nGroups; g += 8) {
        eos_dec_quant_group64_q8(outNorm, qx, xs, g, lane);
    }
}

static __device__ __forceinline__ int eos_dec_q8_dp4a_16(uint4 w, int4 x) {
    int acc = __dp4a((int)w.x, x.x, 0);
    acc = __dp4a((int)w.y, x.y, acc);
    acc = __dp4a((int)w.z, x.z, acc);
    acc = __dp4a((int)w.w, x.w, acc);
    return acc;
}

// 1-row-per-warp Q8 DP4A GEMV (gs == 64, cols % 64 == 0, 128 threads/block = 4 rows/block).
extern "C" __global__ void eos_dec_gemv_q8_dp4a(
    const signed char* __restrict__ W,
    const float* __restrict__ scales,
    const int* __restrict__ qx,
    const float* __restrict__ xs,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warpId;
    if (r >= rows) return;

    int gpr = cols >> 6;
    const uint4* row = (const uint4*)(W + (size_t)r * (size_t)cols);
    const float* sc = scales + (size_t)r * (size_t)gpr;
    const int4* qx4 = (const int4*)qx;
    int cols16 = cols >> 4;

    float sum = 0.0f;
    for (int i = lane; i < cols16; i += 32) {
        int4 xv = __ldg(qx4 + i);
        int g = i >> 2;
        sum = fmaf((float)eos_dec_q8_dp4a_16(__ldg(row + i), xv), __ldg(xs + g) * __ldg(sc + g), sum);
    }
    sum = eos_dec_warp_sum(sum);
    if (lane == 0) {
        if (bias != NULL) sum += __ldg(bias + r);
        out[r] = sum;
    }
}

// Fused T=1 Decode Attention + per-group-64 symmetric int8 quantization for headDim=128.
// Uses compact 4 KiB shared memory (instead of 16 KiB) and eliminates quant_x_q8 before o_proj.
extern "C" __global__ void eos_dec_attn_decode_pos_q8_f32(
    const float* __restrict__ Q,
    const float* __restrict__ kCache,
    const float* __restrict__ vCache,
    float* __restrict__ Out,
    signed char* __restrict__ qx,
    float* __restrict__ xs,
    const int* __restrict__ posPtr,
    int numQHeads,
    int numKVHeads,
    float scale,
    int window
) {
    int qh = (int)blockIdx.x;
    if (qh >= numQHeads) return;

    int cacheLen = posPtr[0] + 1;
    int headsPerKV = numQHeads / numKVHeads;
    int kvh = qh / headsPerKV;
    int kMin = (window > 0 && cacheLen > window) ? (cacheLen - window) : 0;

    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    size_t qBase = (size_t)qh * 128;
    float q0 = __ldg(Q + qBase + lane);
    float q1 = __ldg(Q + qBase + lane + 32);
    float q2 = __ldg(Q + qBase + lane + 64);
    float q3 = __ldg(Q + qBase + lane + 96);
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    float m_w = -1e30f;
    float l_w = 0.0f;

    for (int t = kMin + warpId; t < cacheLen; t += 8) {
        size_t kvBase = ((size_t)t * (size_t)numKVHeads + (size_t)kvh) * 128;
        float part = fmaf(q0, __ldg(kCache + kvBase + lane),
                     fmaf(q1, __ldg(kCache + kvBase + lane + 32),
                     fmaf(q2, __ldg(kCache + kvBase + lane + 64),
                          q3 * __ldg(kCache + kvBase + lane + 96))));
        part = eos_dec_warp_sum(part);
        float s = part * scale;
        float m_new = fmaxf(m_w, s);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(s - m_new);
        o0 = fmaf(p, __ldg(vCache + kvBase + lane), o0 * alpha);
        o1 = fmaf(p, __ldg(vCache + kvBase + lane + 32), o1 * alpha);
        o2 = fmaf(p, __ldg(vCache + kvBase + lane + 64), o2 * alpha);
        o3 = fmaf(p, __ldg(vCache + kvBase + lane + 96), o3 * alpha);
        m_w = m_new;
        l_w = l_w * alpha + p;
    }

    __shared__ float smemM[8];
    __shared__ float smemL[8];
    __shared__ float smemO[8 * 128];

    if (lane == 0) {
        smemM[warpId] = m_w;
        smemL[warpId] = l_w;
    }
    smemO[warpId * 128 + lane] = o0;
    smemO[warpId * 128 + lane + 32] = o1;
    smemO[warpId * 128 + lane + 64] = o2;
    smemO[warpId * 128 + lane + 96] = o3;
    __syncthreads();

    if (warpId < 2) {
        float m_global = -1e30f;
        #pragma unroll
        for (int ww = 0; ww < 8; ++ww) {
            if (smemL[ww] > 0.0f) m_global = fmaxf(m_global, smemM[ww]);
        }
        float l_global = 0.0f;
        float wScale[8];
        #pragma unroll
        for (int ww = 0; ww < 8; ++ww) {
            if (smemL[ww] > 0.0f) {
                float sc = expf(smemM[ww] - m_global);
                wScale[ww] = sc;
                l_global += smemL[ww] * sc;
            } else {
                wScale[ww] = 0.0f;
            }
        }
        float invL = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        int d0 = warpId * 64 + lane;
        int d1 = d0 + 32;
        float v0 = 0.0f, v1 = 0.0f;
        #pragma unroll
        for (int ww = 0; ww < 8; ++ww) {
            if (wScale[ww] > 0.0f) {
                v0 = fmaf(wScale[ww], smemO[ww * 128 + d0], v0);
                v1 = fmaf(wScale[ww], smemO[ww * 128 + d1], v1);
            }
        }
        v0 *= invL;
        v1 *= invL;
        Out[qBase + d0] = v0;
        Out[qBase + d1] = v1;

        int g = (qh << 1) + warpId;
        float av = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
        }
        float s = av * (1.0f / 127.0f);
        float invS = (s > 0.0f) ? (1.0f / s) : 0.0f;
        if (lane == 0) xs[g] = s;
        int a0 = isfinite(invS) ? __float2int_rn(v0 * invS) : (s > 0.0f ? __float2int_rn(v0 / s) : 0);
        int a1 = isfinite(invS) ? __float2int_rn(v1 * invS) : (s > 0.0f ? __float2int_rn(v1 / s) : 0);
        if (a0 > 127) a0 = 127; else if (a0 < -127) a0 = -127;
        if (a1 > 127) a1 = 127; else if (a1 < -127) a1 = -127;
        qx[(g << 6) + lane] = (signed char)a0;
        qx[(g << 6) + lane + 32] = (signed char)a1;
    }
}

// Fused QKV 2-row-per-warp Q8 DP4A GEMV (gs == 64, cols % 64 == 0, even qDim & kvDim).
extern "C" __global__ void eos_dec_gemv_qkv_q8_dp4a(
    const signed char* __restrict__ wQ,
    const float* __restrict__ sQ,
    const float* __restrict__ bQ,
    const signed char* __restrict__ wK,
    const float* __restrict__ sK,
    const float* __restrict__ bK,
    const signed char* __restrict__ wV,
    const float* __restrict__ sV,
    const float* __restrict__ bV,
    const int* __restrict__ qx,
    const float* __restrict__ xs,
    float* __restrict__ outQ,
    float* __restrict__ outK,
    float* __restrict__ outV,
    int qDim,
    int kvDim,
    int cols
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int gr0 = (int)blockIdx.x * 8 + warpId * 2;
    int totalRows = qDim + 2 * kvDim;
    if (gr0 >= totalRows) return;

    const signed char* W;
    const float* scales;
    const float* bias;
    float* out;
    int r0, rows;
    if (gr0 < qDim) {
        W = wQ; scales = sQ; bias = bQ; out = outQ; r0 = gr0; rows = qDim;
    } else if (gr0 < qDim + kvDim) {
        W = wK; scales = sK; bias = bK; out = outK; r0 = gr0 - qDim; rows = kvDim;
    } else {
        W = wV; scales = sV; bias = bV; out = outV; r0 = gr0 - qDim - kvDim; rows = kvDim;
    }
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);
    int gpr = cols >> 6;
    const uint4* row0 = (const uint4*)(W + (size_t)r0 * (size_t)cols);
    const uint4* row1 = has1 ? (const uint4*)(W + (size_t)r1 * (size_t)cols) : row0;
    const float* sc0 = scales + (size_t)r0 * (size_t)gpr;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)gpr) : sc0;
    const int4* qx4 = (const int4*)qx;
    int cols16 = cols >> 4;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int i = lane; i < cols16; i += 32) {
        int4 xv = __ldg(qx4 + i);
        int g = i >> 2;
        float xsc = __ldg(xs + g);
        int a0 = eos_dec_q8_dp4a_16(__ldg(row0 + i), xv);
        sum0 = fmaf((float)a0, xsc * __ldg(sc0 + g), sum0);
        if (has1) {
            int a1 = eos_dec_q8_dp4a_16(__ldg(row1 + i), xv);
            sum1 = fmaf((float)a1, xsc * __ldg(sc1 + g), sum1);
        }
    }
    sum0 = eos_dec_warp_sum(sum0);
    sum1 = eos_dec_warp_sum(sum1);
    if (lane == 0) {
        if (bias != NULL) {
            sum0 += __ldg(bias + r0);
            if (has1) sum1 += __ldg(bias + r1);
        }
        out[r0] = sum0;
        if (has1) out[r1] = sum1;
    }
}

// Fused Gate+Up+SwiGLU 2-row-per-warp Q8 DP4A GEMV (gs == 64, cols % 64 == 0).
extern "C" __global__ void eos_dec_gemv_gate_up_swiglu_q8_dp4a(
    const signed char* __restrict__ wGate,
    const float* __restrict__ sGate,
    const signed char* __restrict__ wUp,
    const float* __restrict__ sUp,
    const int* __restrict__ qx,
    const float* __restrict__ xs,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r0 = (int)blockIdx.x * 8 + warpId * 2;
    if (r0 >= rows) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);
    int gpr = cols >> 6;
    size_t rowOff0 = (size_t)r0 * (size_t)cols;
    size_t rowOff1 = has1 ? ((size_t)r1 * (size_t)cols) : rowOff0;
    size_t scOff0 = (size_t)r0 * (size_t)gpr;
    size_t scOff1 = has1 ? ((size_t)r1 * (size_t)gpr) : scOff0;
    const uint4* gRow0 = (const uint4*)(wGate + rowOff0);
    const uint4* gRow1 = (const uint4*)(wGate + rowOff1);
    const uint4* uRow0 = (const uint4*)(wUp + rowOff0);
    const uint4* uRow1 = (const uint4*)(wUp + rowOff1);
    const float* gSc0 = sGate + scOff0;
    const float* gSc1 = sGate + scOff1;
    const float* uSc0 = sUp + scOff0;
    const float* uSc1 = sUp + scOff1;
    const int4* qx4 = (const int4*)qx;
    int cols16 = cols >> 4;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int i = lane; i < cols16; i += 32) {
        int4 xv = __ldg(qx4 + i);
        int g = i >> 2;
        float xsc = __ldg(xs + g);
        g0 = fmaf((float)eos_dec_q8_dp4a_16(__ldg(gRow0 + i), xv), xsc * __ldg(gSc0 + g), g0);
        u0 = fmaf((float)eos_dec_q8_dp4a_16(__ldg(uRow0 + i), xv), xsc * __ldg(uSc0 + g), u0);
        if (has1) {
            g1 = fmaf((float)eos_dec_q8_dp4a_16(__ldg(gRow1 + i), xv), xsc * __ldg(gSc1 + g), g1);
            u1 = fmaf((float)eos_dec_q8_dp4a_16(__ldg(uRow1 + i), xv), xsc * __ldg(uSc1 + g), u1);
        }
    }
    g0 = eos_dec_warp_sum(g0);
    u0 = eos_dec_warp_sum(u0);
    g1 = eos_dec_warp_sum(g1);
    u1 = eos_dec_warp_sum(u1);
    if (lane == 0) {
        out[r0] = (g0 / (1.0f + expf(-g0))) * u0;
        if (has1) out[r1] = (g1 / (1.0f + expf(-g1))) * u1;
    }
}

// Fused per-head optional Q/K RMSNorm + NeoX RoPE at *posPtr + KV cache append for T=1 decode.
// Grid: (numQHeads + numKVHeads + 3)/4, block: 128 (4 warps, 1 head/warp).
// Supports even headDim <= 512.
extern "C" __global__ void eos_dec_qknorm_rope_kv_f32(
    float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ kCache,
    float* __restrict__ vCache,
    const float* __restrict__ qNorm,
    const float* __restrict__ kNorm,
    const float* __restrict__ cosTable,
    const float* __restrict__ sinTable,
    const int* __restrict__ posPtr,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float eps
) {
    __shared__ float sBuf[4][512];
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int h = (int)blockIdx.x * 4 + warpId;
    if (h >= numQHeads + numKVHeads) return;

    int pos = posPtr[0];
    int half = headDim >> 1;
    const float* cs = cosTable + (size_t)pos * (size_t)half;
    const float* sn = sinTable + (size_t)pos * (size_t)half;

    if (h < numQHeads) {
        float* qh = Q + (size_t)h * (size_t)headDim;
        if (qNorm != NULL) {
            float vsum = 0.0f;
            for (int d = lane; d < headDim; d += 32) {
                float v = qh[d];
                vsum = fmaf(v, v, vsum);
                sBuf[warpId][d] = v;
            }
            vsum = eos_dec_warp_sum(vsum);
            float invRms = rsqrtf(vsum / (float)headDim + eps);
            for (int d = lane; d < headDim; d += 32) {
                sBuf[warpId][d] *= invRms * __ldg(qNorm + d);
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
            qh[i + half] = x0 * s + x1 * c;
        }
    } else {
        int kh = h - numQHeads;
        int kvDim = numKVHeads * headDim;
        const float* kIn = K + (size_t)kh * (size_t)headDim;
        const float* vIn = V + (size_t)kh * (size_t)headDim;
        float* kDst = kCache + (size_t)pos * (size_t)kvDim + (size_t)kh * (size_t)headDim;
        float* vDst = vCache + (size_t)pos * (size_t)kvDim + (size_t)kh * (size_t)headDim;
        if (kNorm != NULL) {
            float vsum = 0.0f;
            for (int d = lane; d < headDim; d += 32) {
                float v = kIn[d];
                vsum = fmaf(v, v, vsum);
                sBuf[warpId][d] = v;
                vDst[d] = vIn[d];
            }
            vsum = eos_dec_warp_sum(vsum);
            float invRms = rsqrtf(vsum / (float)headDim + eps);
            for (int d = lane; d < headDim; d += 32) {
                sBuf[warpId][d] *= invRms * __ldg(kNorm + d);
            }
        } else {
            for (int d = lane; d < headDim; d += 32) {
                sBuf[warpId][d] = kIn[d];
                vDst[d] = vIn[d];
            }
        }
        __syncwarp();
        for (int i = lane; i < half; i += 32) {
            float x0 = sBuf[warpId][i];
            float x1 = sBuf[warpId][i + half];
            float c = __ldg(cs + i);
            float s = __ldg(sn + i);
            kDst[i] = x0 * c - x1 * s;
            kDst[i + half] = x0 * s + x1 * c;
        }
    }
}

extern "C" __global__ void eos_dec_dequant_q8_f32(
    const signed char* W,
    const float* scales,
    float* out,
    int rows,
    int cols,
    int groupSize
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)rows * (size_t)cols;
    if (idx >= total) return;
    int r = (int)(idx / (size_t)cols);
    int c = (int)(idx - (size_t)r * (size_t)cols);
    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    float s = scales[(size_t)r * (size_t)groupsPerRow + (size_t)(c / groupSize)];
    out[idx] = (float)W[idx] * s;
}

extern "C" __global__ void eos_dec_dequant_q4_f32(
    const unsigned char* W,
    const float* scales,
    float* out,
    int rows,
    int cols,
    int groupSize
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)rows * (size_t)cols;
    if (idx >= total) return;
    int r = (int)(idx / (size_t)cols);
    int c = (int)(idx - (size_t)r * (size_t)cols);
    int bytesPerRow = (cols + 1) >> 1;
    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    unsigned char b = W[(size_t)r * (size_t)bytesPerRow + (size_t)(c >> 1)];
    int nib = ((c & 1) == 0) ? (b & 0x0F) : (b >> 4);
    float s = scales[(size_t)r * (size_t)groupsPerRow + (size_t)(c / groupSize)];
    out[idx] = (float)(nib - 8) * s;
}

extern "C" __global__ void eos_dec_embed_gather_q8(
    const int* tokens,
    const signed char* table,
    const float* scales,
    float* out,
    int totalTokens,
    int D,
    int vocabSize,
    int groupSize
) {
    int row = (int)blockIdx.x;
    if (row >= totalTokens) return;
    int tok = tokens[row];
    size_t outBase = (size_t)row * (size_t)D;
    if (tok >= 0 && tok < vocabSize) {
        int groupsPerRow = (D + groupSize - 1) / groupSize;
        size_t tblBase = (size_t)tok * (size_t)D;
        size_t scaleBase = (size_t)tok * (size_t)groupsPerRow;
        for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
            float s = scales[scaleBase + (size_t)(d / groupSize)];
            out[outBase + (size_t)d] = (float)table[tblBase + (size_t)d] * s;
        }
    } else {
        for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
            out[outBase + (size_t)d] = 0.0f;
        }
    }
}

extern "C" __global__ void eos_dec_embed_gather_q4(
    const int* tokens,
    const unsigned char* table,
    const float* scales,
    float* out,
    int totalTokens,
    int D,
    int vocabSize,
    int groupSize
) {
    int row = (int)blockIdx.x;
    if (row >= totalTokens) return;
    int tok = tokens[row];
    size_t outBase = (size_t)row * (size_t)D;
    if (tok >= 0 && tok < vocabSize) {
        int bytesPerRow = (D + 1) >> 1;
        int groupsPerRow = (D + groupSize - 1) / groupSize;
        size_t tblBase = (size_t)tok * (size_t)bytesPerRow;
        size_t scaleBase = (size_t)tok * (size_t)groupsPerRow;
        for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
            unsigned char b = table[tblBase + (size_t)(d >> 1)];
            int nib = ((d & 1) == 0) ? (b & 0x0F) : (b >> 4);
            float s = scales[scaleBase + (size_t)(d / groupSize)];
            out[outBase + (size_t)d] = (float)(nib - 8) * s;
        }
    } else {
        for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
            out[outBase + (size_t)d] = 0.0f;
        }
    }
}

extern "C" __global__ void eos_dec_lora_gemv_a_f32(
    const float* A,
    const float* x,
    float* tmp,
    int rank,
    int inDim
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warpId;
    if (r >= rank) return;

    const float* row = A + (size_t)r * (size_t)inDim;
    float sum = 0.0f;
    if ((inDim & 3) == 0 && ((((unsigned long long)row) & 15ULL) == 0ULL) && ((((unsigned long long)x) & 15ULL) == 0ULL)) {
        const float4* row4 = (const float4*)row;
        const float4* x4 = (const float4*)x;
        int cols4 = inDim >> 2;
        for (int i = lane; i < cols4; i += 32) {
            float4 a = row4[i];
            float4 b = x4[i];
            sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (int c = lane; c < inDim; c += 32) {
            sum += row[c] * x[c];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0) {
        tmp[r] = sum;
    }
}

extern "C" __global__ void eos_dec_lora_gemv_b_add_f32(
    const float* B,
    const float* tmp,
    float* out,
    float scale,
    int outDim,
    int rank
) {
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= outDim) return;
    const float* bRow = B + (size_t)row * (size_t)rank;
    float sum = 0.0f;
    for (int r = 0; r < rank; ++r) {
        sum += bRow[r] * tmp[r];
    }
    out[row] += scale * sum;
}

extern "C" __global__ void eos_dec_lora_gemv_a_q4(
    const unsigned char* A,
    const float* aScales,
    const float* x,
    float* tmp,
    int T,
    int rank,
    int inDim,
    int groupSize
) {
    int blocksPerTok = (rank + 3) >> 2;
    if (blocksPerTok <= 0) return;
    int blockIdx1D = (int)blockIdx.x;
    int tokIdx = blockIdx1D / blocksPerTok;
    if (tokIdx >= T) return;
    int remBlock = blockIdx1D - tokIdx * blocksPerTok;
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = remBlock * 4 + warpId;
    if (r >= rank) return;

    int bytesPerRow = (inDim + 1) >> 1;
    int groupsPerRow = (inDim + groupSize - 1) / groupSize;
    const unsigned char* row = A + (size_t)r * (size_t)bytesPerRow;
    const float* rowScales = aScales + (size_t)r * (size_t)groupsPerRow;
    const float* xTok = x + (size_t)tokIdx * (size_t)inDim;

    float sum = 0.0f;
    if ((inDim & 7) == 0 && (groupSize & 7) == 0 && ((((unsigned long long)row) & 3ULL) == 0ULL) && ((((unsigned long long)xTok) & 15ULL) == 0ULL)) {
        const unsigned int* rowU32 = (const unsigned int*)row;
        const float4* x4 = (const float4*)xTok;
        int chunks = inDim >> 3;
        for (int i = lane; i < chunks; i += 32) {
            unsigned int packed = rowU32[i];
            float s = rowScales[(i << 3) / groupSize];
            float4 xa = x4[i * 2];
            float4 xb = x4[i * 2 + 1];
            float q0 = (float)((int)(packed & 0x0Fu) - 8);
            float q1 = (float)((int)((packed >> 4) & 0x0Fu) - 8);
            float q2 = (float)((int)((packed >> 8) & 0x0Fu) - 8);
            float q3 = (float)((int)((packed >> 12) & 0x0Fu) - 8);
            float q4 = (float)((int)((packed >> 16) & 0x0Fu) - 8);
            float q5 = (float)((int)((packed >> 20) & 0x0Fu) - 8);
            float q6 = (float)((int)((packed >> 24) & 0x0Fu) - 8);
            float q7 = (float)((int)((packed >> 28) & 0x0Fu) - 8);
            sum += (q0 * xa.x + q1 * xa.y + q2 * xa.z + q3 * xa.w +
                    q4 * xb.x + q5 * xb.y + q6 * xb.z + q7 * xb.w) * s;
        }
    } else {
        for (int c = lane; c < inDim; c += 32) {
            unsigned char b = row[c >> 1];
            int nib = ((c & 1) == 0) ? (b & 0x0F) : (b >> 4);
            float s = rowScales[c / groupSize];
            sum += (float)(nib - 8) * s * xTok[c];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0) {
        tmp[(size_t)tokIdx * (size_t)rank + (size_t)r] = sum;
    }
}

extern "C" __global__ void eos_dec_lora_gemv_b_add_q4(
    const unsigned char* B,
    const float* bScales,
    const float* tmp,
    float* out,
    float scale,
    int T,
    int outDim,
    int rank,
    int groupSize
) {
    int blocksPerTok = (outDim + 255) >> 8;
    if (blocksPerTok <= 0) return;
    int blockIdx1D = (int)blockIdx.x;
    int tokIdx = blockIdx1D / blocksPerTok;
    if (tokIdx >= T) return;
    int remBlock = blockIdx1D - tokIdx * blocksPerTok;
    int row = remBlock * 256 + (int)threadIdx.x;
    if (row >= outDim) return;

    int bytesPerRow = (rank + 1) >> 1;
    int groupsPerRow = (rank + groupSize - 1) / groupSize;
    const unsigned char* bRow = B + (size_t)row * (size_t)bytesPerRow;
    const float* rowScales = bScales + (size_t)row * (size_t)groupsPerRow;
    const float* tmpTok = tmp + (size_t)tokIdx * (size_t)rank;

    float sum = 0.0f;
    for (int g = 0; g < groupsPerRow; ++g) {
        float s = rowScales[g];
        if (s == 0.0f) continue;
        int start = g * groupSize;
        int end = start + groupSize;
        if (end > rank) end = rank;
        float gSum = 0.0f;
        int c = start;
        if (c < end && (c & 1) == 1) {
            int nib = (int)(bRow[c >> 1] >> 4) - 8;
            gSum += (float)nib * tmpTok[c];
            ++c;
        }
        while (c + 1 < end) {
            unsigned char b = bRow[c >> 1];
            int lo = (int)(b & 0x0Fu) - 8;
            int hi = (int)(b >> 4) - 8;
            gSum += (float)lo * tmpTok[c] + (float)hi * tmpTok[c + 1];
            c += 2;
        }
        if (c < end) {
            int nib = (int)(bRow[c >> 1] & 0x0Fu) - 8;
            gSum += (float)nib * tmpTok[c];
        }
        sum += gSum * s;
    }
    out[(size_t)tokIdx * (size_t)outDim + (size_t)row] += scale * sum;
}

__device__ __forceinline__ void eos_dec_fwht_round(
    float* smemA,
    float* smemB,
    const short* perm,
    const float* signsGather,
    const float* signsScatter,
    int headDim,
    int tid,
    int blockThreads
) {
    for (int i = tid; i < headDim; i += blockThreads) {
        int p = (int)perm[i];
        smemB[i] = smemA[p] * signsGather[i];
    }
    __syncthreads();

    int bOff = 0;
    int rem = headDim;
    while (rem > 0) {
        int bSize = 1;
        while ((bSize << 1) <= rem) bSize <<= 1;
        int half = bSize >> 1;
        for (int step = 1; step < bSize; step <<= 1) {
            int mask = step - 1;
            for (int pairIdx = tid; pairIdx < half; pairIdx += blockThreads) {
                int j = bOff + ((pairIdx & ~mask) << 1) + (pairIdx & mask);
                float a = smemB[j];
                float b = smemB[j + step];
                smemB[j] = a + b;
                smemB[j + step] = a - b;
            }
            __syncthreads();
        }
        float invSqrt = rsqrtf((float)bSize);
        for (int i = tid; i < bSize; i += blockThreads) {
            smemB[bOff + i] *= invSqrt;
        }
        __syncthreads();
        bOff += bSize;
        rem -= bSize;
    }

    for (int i = tid; i < headDim; i += blockThreads) {
        int p = (int)perm[i];
        smemA[p] = smemB[i] * signsScatter[i];
    }
    __syncthreads();
}

__device__ __forceinline__ void eos_dec_fwht_3rounds_fwd(
    float* smemA,
    float* smemB,
    const short* perm3,
    const float* signs1_3,
    const float* signs2_3,
    int headDim,
    int tid,
    int blockThreads
) {
    for (int r = 0; r < 3; ++r) {
        int off = r * headDim;
        eos_dec_fwht_round(smemA, smemB, perm3 + off, signs1_3 + off, signs2_3 + off, headDim, tid, blockThreads);
    }
}

__device__ __forceinline__ void eos_dec_fwht_3rounds_inv(
    float* smemA,
    float* smemB,
    const short* perm3,
    const float* signs1_3,
    const float* signs2_3,
    int headDim,
    int tid,
    int blockThreads
) {
    for (int r = 2; r >= 0; --r) {
        int off = r * headDim;
        eos_dec_fwht_round(smemA, smemB, perm3 + off, signs2_3 + off, signs1_3 + off, headDim, tid, blockThreads);
    }
}

__device__ __forceinline__ float eos_dec_block_sum_128(float val, float* smemWarp, int tid) {
    int warpId = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    }
    if (lane == 0) {
        smemWarp[warpId] = val;
    }
    __syncthreads();
    float total = smemWarp[0] + smemWarp[1] + smemWarp[2] + smemWarp[3];
    __syncthreads();
    return total;
}

// 1 block of 128 threads per (ti, kvh); quantizes K (MSE + QJL) and V (MSE) in-place onto GPU TQ KV slabs.
extern "C" __global__ void eos_dec_tq_kv_append(
    unsigned char* kMSE,
    unsigned char* kSigns,
    float* kNorms,
    float* kResNorms,
    unsigned char* vPacked,
    float* vNorms,
    const float* kIn,
    const float* vIn,
    const short* kPermLayer,
    const float* kSigns1Layer,
    const float* kSigns2Layer,
    const float* sTildeLayer,
    const short* vPermLayer,
    const float* vSigns1Layer,
    const float* vSigns2Layer,
    const float* cK,
    const float* cV,
    int startPos,
    int T,
    int numKVHeads,
    int headDim,
    int tqBits,
    int kMSEStride,
    int kSignStride,
    int vPackedStride
) {
    int blockIdx1D = (int)blockIdx.x;
    int ti = blockIdx1D / numKVHeads;
    int kvh = blockIdx1D - ti * numKVHeads;
    if (ti >= T) return;

    int tid = (int)threadIdx.x;
    size_t inBase = ((size_t)ti * (size_t)numKVHeads + (size_t)kvh) * (size_t)headDim;
    size_t slot = (size_t)(startPos + ti) * (size_t)numKVHeads + (size_t)kvh;

    int rotOff = kvh * 3 * headDim;
    const short* kPerm = kPermLayer + rotOff;
    const float* kS1 = kSigns1Layer + rotOff;
    const float* kS2 = kSigns2Layer + rotOff;
    const float* sTilde = sTildeLayer + (size_t)kvh * (size_t)headDim * (size_t)headDim;
    const short* vPerm = vPermLayer + rotOff;
    const float* vS1 = vSigns1Layer + rotOff;
    const float* vS2 = vSigns2Layer + rotOff;

    __shared__ float smemA[512];
    __shared__ float smemB[512];
    __shared__ int smemIdx[512];
    __shared__ float smemRed[4];

    // 1. Quantize Key: unit-normalize -> 3-round FWHT -> MSE codebook -> rotated residual -> QJL signs
    float sqK = 0.0f;
    for (int d = tid; d < headDim; d += 128) {
        float kv = kIn[inBase + d];
        smemB[d] = kv;
        sqK += kv * kv;
    }
    float kNorm = sqrtf(eos_dec_block_sum_128(sqK, smemRed, tid));
    float invKNorm = (kNorm > 1e-12f) ? (1.0f / kNorm) : 1.0f;
    for (int d = tid; d < headDim; d += 128) {
        smemA[d] = smemB[d] * invKNorm;
    }
    __syncthreads();

    eos_dec_fwht_3rounds_fwd(smemA, smemB, kPerm, kS1, kS2, headDim, tid, 128);

    int mseBits = tqBits - 1;
    int numKCent = 1 << mseBits;
    float sqRes = 0.0f;
    for (int d = tid; d < headDim; d += 128) {
        float val = smemA[d];
        int lo = 0, hi = numKCent - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            float bound = 0.5f * (cK[mid] + cK[mid + 1]);
            if (bound > val) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        smemIdx[d] = lo;
        float diff = val - cK[lo];
        smemB[d] = diff;
        sqRes += diff * diff;
    }
    float resNorm = sqrtf(eos_dec_block_sum_128(sqRes, smemRed, tid));

    unsigned char* kMSESlot = kMSE + slot * (size_t)kMSEStride;
    int totalKBits = headDim * mseBits;
    for (int bIdx = tid; bIdx < kMSEStride; bIdx += 128) {
        unsigned char outB = 0;
        int baseBit = bIdx << 3;
        if (baseBit < totalKBits) {
            for (int bit = 0; bit < 8; ++bit) {
                int gBit = baseBit + bit;
                if (gBit >= totalKBits) break;
                int coord = gBit / mseBits;
                int subBit = gBit - coord * mseBits;
                if ((smemIdx[coord] >> subBit) & 1) {
                    outB |= (unsigned char)(1u << bit);
                }
            }
        }
        kMSESlot[bIdx] = outB;
    }
    __syncthreads();

    for (int j = tid; j < headDim; j += 128) {
        const float* sRow = sTilde + (size_t)j * (size_t)headDim;
        float dot = 0.0f;
        for (int d = 0; d < headDim; ++d) {
            dot += sRow[d] * smemB[d];
        }
        smemIdx[j] = (dot >= 0.0f) ? 1 : 0;
    }
    __syncthreads();

    unsigned char* kSignSlot = kSigns + slot * (size_t)kSignStride;
    for (int bIdx = tid; bIdx < kSignStride; bIdx += 128) {
        unsigned char outS = 0;
        int base = bIdx << 3;
        if (base < headDim) {
            for (int bit = 0; bit < 8; ++bit) {
                if (base + bit < headDim && smemIdx[base + bit] != 0) {
                    outS |= (unsigned char)(1u << bit);
                }
            }
        }
        kSignSlot[bIdx] = outS;
    }
    if (tid == 0) {
        kNorms[slot] = kNorm;
        kResNorms[slot] = resNorm;
    }
    __syncthreads();

    // 2. Quantize Value: unit-normalize -> 3-round FWHT -> MSE codebook -> pack 4-bit/8-bit
    float sqV = 0.0f;
    for (int d = tid; d < headDim; d += 128) {
        float vv = vIn[inBase + d];
        smemB[d] = vv;
        sqV += vv * vv;
    }
    float vNorm = sqrtf(eos_dec_block_sum_128(sqV, smemRed, tid));
    float invVNorm = (vNorm > 1e-12f) ? (1.0f / vNorm) : 1.0f;
    for (int d = tid; d < headDim; d += 128) {
        smemA[d] = smemB[d] * invVNorm;
    }
    __syncthreads();

    eos_dec_fwht_3rounds_fwd(smemA, smemB, vPerm, vS1, vS2, headDim, tid, 128);

    int numVCent = 1 << tqBits;
    for (int d = tid; d < headDim; d += 128) {
        float val = smemA[d];
        int lo = 0, hi = numVCent - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            float bound = 0.5f * (cV[mid] + cV[mid + 1]);
            if (bound > val) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        smemIdx[d] = lo;
    }
    __syncthreads();

    unsigned char* vSlot = vPacked + slot * (size_t)vPackedStride;
    if (tqBits == 4) {
        int rawVBytes = (headDim + 1) >> 1;
        for (int bIdx = tid; bIdx < vPackedStride; bIdx += 128) {
            unsigned char outV = 0;
            if (bIdx < rawVBytes) {
                int c0 = bIdx << 1;
                outV = (unsigned char)(smemIdx[c0] & 0xFu);
                if (c0 + 1 < headDim) {
                    outV |= (unsigned char)((smemIdx[c0 + 1] & 0xFu) << 4);
                }
            }
            vSlot[bIdx] = outV;
        }
    } else {
        for (int bIdx = tid; bIdx < vPackedStride; bIdx += 128) {
            vSlot[bIdx] = (bIdx < headDim) ? (unsigned char)(smemIdx[bIdx] & 0xFFu) : 0;
        }
    }
    if (tid == 0) {
        vNorms[slot] = vNorm;
    }
}

// 1 block of 128 threads per (qi, qh); rotates Q once into MSE domain and computes QJL query vector.
extern "C" __global__ void eos_dec_tq_prepare_q(
    const float* Q,
    float* qRotOut,
    float* qQJLOut,
    const short* kPermLayer,
    const float* kSigns1Layer,
    const float* kSigns2Layer,
    const float* sTildeLayer,
    int T,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float attnScale
) {
    int blockIdx1D = (int)blockIdx.x;
    int qi = blockIdx1D / numQHeads;
    int qh = blockIdx1D - qi * numQHeads;
    if (qi >= T) return;

    int headsPerKV = numQHeads / numKVHeads;
    int kvh = qh / headsPerKV;
    int tid = (int)threadIdx.x;

    int rotOff = kvh * 3 * headDim;
    const short* kPerm = kPermLayer + rotOff;
    const float* kS1 = kSigns1Layer + rotOff;
    const float* kS2 = kSigns2Layer + rotOff;
    const float* sTilde = sTildeLayer + (size_t)kvh * (size_t)headDim * (size_t)headDim;

    __shared__ float smemA[512];
    __shared__ float smemB[512];

    size_t qBase = ((size_t)qi * (size_t)numQHeads + (size_t)qh) * (size_t)headDim;
    for (int d = tid; d < headDim; d += 128) {
        smemA[d] = Q[qBase + d] * attnScale;
    }
    __syncthreads();

    eos_dec_fwht_3rounds_fwd(smemA, smemB, kPerm, kS1, kS2, headDim, tid, 128);

    for (int d = tid; d < headDim; d += 128) {
        qRotOut[qBase + d] = smemA[d];
    }

    float qjlFactor = 1.2533141373155001f / (float)headDim;
    for (int j = tid; j < headDim; j += 128) {
        const float* sRow = sTilde + (size_t)j * (size_t)headDim;
        float dot = 0.0f;
        for (int d = 0; d < headDim; ++d) {
            dot += sRow[d] * smemA[d];
        }
        qQJLOut[qBase + j] = qjlFactor * dot;
    }
}

// 1 block of 128 threads (4 warps) per (qi, qh) for batched TQ prefill; scores packed K, accumulates V in rotated space, applies single inverse FWHT.
extern "C" __global__ void eos_dec_attn_prefill_tq(
    const float* qRot,
    const float* qQJL,
    const unsigned char* kMSE,
    const unsigned char* kSigns,
    const float* kNorms,
    const float* kResNorms,
    const unsigned char* vPacked,
    const float* vNorms,
    const short* vPermLayer,
    const float* vSigns1Layer,
    const float* vSigns2Layer,
    const float* cK,
    const float* cV,
    float* Out,
    int startPos,
    int T,
    int numQHeads,
    int numKVHeads,
    int headDim,
    int tqBits,
    int kMSEStride,
    int kSignStride,
    int vPackedStride,
    int window
) {
    int blockIdx1D = (int)blockIdx.x;
    int qi = blockIdx1D / numQHeads;
    int qh = blockIdx1D - qi * numQHeads;
    if (qi >= T) return;

    int headsPerKV = numQHeads / numKVHeads;
    int kvh = qh / headsPerKV;
    int qPos = startPos + qi;
    int kMin = (window > 0 && qPos + 1 > window) ? (qPos + 1 - window) : 0;

    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    __shared__ float smemCK[128];
    __shared__ float smemCV[256];
    __shared__ float smemM[4];
    __shared__ float smemL[4];
    __shared__ float smemO[4 * 512];
    __shared__ float smemWork[512];

    int numKCent = 1 << (tqBits - 1);
    int numVCent = 1 << tqBits;
    for (int i = tid; i < numKCent; i += 128) smemCK[i] = cK[i];
    for (int i = tid; i < numVCent; i += 128) smemCV[i] = cV[i];
    __syncthreads();

    int dIters = (headDim + 31) >> 5;
    if (dIters > 16) dIters = 16;

    float qRotReg[16];
    float qQJLReg[16];
    float oRotReg[16];
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        qRotReg[it] = 0.0f;
        qQJLReg[it] = 0.0f;
        oRotReg[it] = 0.0f;
    }

    size_t qBase = ((size_t)qi * (size_t)numQHeads + (size_t)qh) * (size_t)headDim;
    for (int it = 0; it < dIters; ++it) {
        int d = lane + (it << 5);
        if (d < headDim) {
            qRotReg[it] = qRot[qBase + d];
            qQJLReg[it] = qQJL[qBase + d];
        }
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    int mseBits = tqBits - 1;
    unsigned int mseMask = (1u << mseBits) - 1u;

    for (int t = kMin + warpId; t <= qPos; t += 4) {
        size_t slot = (size_t)t * (size_t)numKVHeads + (size_t)kvh;
        const unsigned char* kMSESlot = kMSE + slot * (size_t)kMSEStride;
        const unsigned char* kSignSlot = kSigns + slot * (size_t)kSignStride;
        const unsigned char* vSlot = vPacked + slot * (size_t)vPackedStride;

        float msePart = 0.0f;
        float qjlPart = 0.0f;
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            if (d < headDim) {
                int bitPos = d * mseBits;
                int bIdx = bitPos >> 3;
                int shift = bitPos & 7;
                unsigned int twoB = (unsigned int)kMSESlot[bIdx] | ((unsigned int)kMSESlot[bIdx + 1] << 8);
                int kIdx = (int)((twoB >> shift) & mseMask);
                int sBit = (kSignSlot[d >> 3] >> (d & 7)) & 1;
                msePart += qRotReg[it] * smemCK[kIdx];
                qjlPart += qQJLReg[it] * (sBit ? 1.0f : -1.0f);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            msePart += __shfl_xor_sync(0xFFFFFFFFu, msePart, off);
            qjlPart += __shfl_xor_sync(0xFFFFFFFFu, qjlPart, off);
        }
        float s = kNorms[slot] * (msePart + kResNorms[slot] * qjlPart);
        float m_new = fmaxf(m_w, s);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(s - m_new);
        float pv = p * vNorms[slot];

        if (tqBits == 4) {
            for (int it = 0; it < dIters; ++it) {
                int d = lane + (it << 5);
                float vVal = 0.0f;
                if (d < headDim) {
                    int vIdx = (vSlot[d >> 1] >> ((d & 1) << 2)) & 0xFu;
                    vVal = smemCV[vIdx];
                }
                oRotReg[it] = oRotReg[it] * alpha + pv * vVal;
            }
        } else {
            for (int it = 0; it < dIters; ++it) {
                int d = lane + (it << 5);
                float vVal = (d < headDim) ? smemCV[vSlot[d]] : 0.0f;
                oRotReg[it] = oRotReg[it] * alpha + pv * vVal;
            }
        }
        m_w = m_new;
        l_w = l_w * alpha + p;
    }

    if (lane == 0) {
        smemM[warpId] = m_w;
        smemL[warpId] = l_w;
    }
    for (int it = 0; it < dIters; ++it) {
        int d = lane + (it << 5);
        if (d < headDim) {
            smemO[warpId * headDim + d] = oRotReg[it];
        }
    }
    __syncthreads();

    float m_global = -1e30f;
    for (int ww = 0; ww < 4; ++ww) {
        if (smemL[ww] > 0.0f) {
            m_global = fmaxf(m_global, smemM[ww]);
        }
    }
    float l_global = 0.0f;
    float wScale[4];
    for (int ww = 0; ww < 4; ++ww) {
        if (smemL[ww] > 0.0f) {
            float sc = expf(smemM[ww] - m_global);
            wScale[ww] = sc;
            l_global += smemL[ww] * sc;
        } else {
            wScale[ww] = 0.0f;
        }
    }
    if (l_global <= 0.0f) {
        for (int d = tid; d < headDim; d += 128) {
            Out[qBase + d] = 0.0f;
        }
        return;
    }
    float invL = 1.0f / l_global;
    for (int d = tid; d < headDim; d += 128) {
        float acc = 0.0f;
        for (int ww = 0; ww < 4; ++ww) {
            if (wScale[ww] > 0.0f) {
                acc += wScale[ww] * smemO[ww * headDim + d];
            }
        }
        smemWork[d] = acc * invL;
    }
    __syncthreads();

    int rotOff = kvh * 3 * headDim;
    eos_dec_fwht_3rounds_inv(
        smemWork, smemO,
        vPermLayer + rotOff, vSigns1Layer + rotOff, vSigns2Layer + rotOff,
        headDim, tid, 128
    );
    for (int d = tid; d < headDim; d += 128) {
        Out[qBase + d] = smemWork[d];
    }
}

// 1 block of 256 threads (8 warps) per qHead for T == 1 FlashDecoding TQ attention.
extern "C" __global__ void eos_dec_attn_decode_tq(
    const float* qRot,
    const float* qQJL,
    const unsigned char* kMSE,
    const unsigned char* kSigns,
    const float* kNorms,
    const float* kResNorms,
    const unsigned char* vPacked,
    const float* vNorms,
    const short* vPermLayer,
    const float* vSigns1Layer,
    const float* vSigns2Layer,
    const float* cK,
    const float* cV,
    float* Out,
    int cacheLen,
    int numQHeads,
    int numKVHeads,
    int headDim,
    int tqBits,
    int kMSEStride,
    int kSignStride,
    int vPackedStride,
    int window
) {
    int qh = (int)blockIdx.x;
    if (qh >= numQHeads) return;

    int headsPerKV = numQHeads / numKVHeads;
    int kvh = qh / headsPerKV;
    int kMin = (window > 0 && cacheLen > window) ? (cacheLen - window) : 0;

    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    __shared__ float smemCK[128];
    __shared__ float smemCV[256];
    __shared__ float smemM[8];
    __shared__ float smemL[8];
    __shared__ float smemO[8 * 512];
    __shared__ float smemWork[512];

    int numKCent = 1 << (tqBits - 1);
    int numVCent = 1 << tqBits;
    for (int i = tid; i < numKCent; i += 256) smemCK[i] = cK[i];
    for (int i = tid; i < numVCent; i += 256) smemCV[i] = cV[i];
    __syncthreads();

    int dIters = (headDim + 31) >> 5;
    if (dIters > 16) dIters = 16;

    float qRotReg[16];
    float qQJLReg[16];
    float oRotReg[16];
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        qRotReg[it] = 0.0f;
        qQJLReg[it] = 0.0f;
        oRotReg[it] = 0.0f;
    }

    size_t qBase = (size_t)qh * (size_t)headDim;
    for (int it = 0; it < dIters; ++it) {
        int d = lane + (it << 5);
        if (d < headDim) {
            qRotReg[it] = qRot[qBase + d];
            qQJLReg[it] = qQJL[qBase + d];
        }
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    int mseBits = tqBits - 1;
    unsigned int mseMask = (1u << mseBits) - 1u;

    for (int t = kMin + warpId; t < cacheLen; t += 8) {
        size_t slot = (size_t)t * (size_t)numKVHeads + (size_t)kvh;
        const unsigned char* kMSESlot = kMSE + slot * (size_t)kMSEStride;
        const unsigned char* kSignSlot = kSigns + slot * (size_t)kSignStride;
        const unsigned char* vSlot = vPacked + slot * (size_t)vPackedStride;

        float msePart = 0.0f;
        float qjlPart = 0.0f;
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            if (d < headDim) {
                int bitPos = d * mseBits;
                int bIdx = bitPos >> 3;
                int shift = bitPos & 7;
                unsigned int twoB = (unsigned int)kMSESlot[bIdx] | ((unsigned int)kMSESlot[bIdx + 1] << 8);
                int kIdx = (int)((twoB >> shift) & mseMask);
                int sBit = (kSignSlot[d >> 3] >> (d & 7)) & 1;
                msePart += qRotReg[it] * smemCK[kIdx];
                qjlPart += qQJLReg[it] * (sBit ? 1.0f : -1.0f);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            msePart += __shfl_xor_sync(0xFFFFFFFFu, msePart, off);
            qjlPart += __shfl_xor_sync(0xFFFFFFFFu, qjlPart, off);
        }
        float s = kNorms[slot] * (msePart + kResNorms[slot] * qjlPart);
        float m_new = fmaxf(m_w, s);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(s - m_new);
        float pv = p * vNorms[slot];

        if (tqBits == 4) {
            for (int it = 0; it < dIters; ++it) {
                int d = lane + (it << 5);
                float vVal = 0.0f;
                if (d < headDim) {
                    int vIdx = (vSlot[d >> 1] >> ((d & 1) << 2)) & 0xFu;
                    vVal = smemCV[vIdx];
                }
                oRotReg[it] = oRotReg[it] * alpha + pv * vVal;
            }
        } else {
            for (int it = 0; it < dIters; ++it) {
                int d = lane + (it << 5);
                float vVal = (d < headDim) ? smemCV[vSlot[d]] : 0.0f;
                oRotReg[it] = oRotReg[it] * alpha + pv * vVal;
            }
        }
        m_w = m_new;
        l_w = l_w * alpha + p;
    }

    if (lane == 0) {
        smemM[warpId] = m_w;
        smemL[warpId] = l_w;
    }
    for (int it = 0; it < dIters; ++it) {
        int d = lane + (it << 5);
        if (d < headDim) {
            smemO[warpId * headDim + d] = oRotReg[it];
        }
    }
    __syncthreads();

    float m_global = -1e30f;
    for (int ww = 0; ww < 8; ++ww) {
        if (smemL[ww] > 0.0f) {
            m_global = fmaxf(m_global, smemM[ww]);
        }
    }
    float l_global = 0.0f;
    float wScale[8];
    for (int ww = 0; ww < 8; ++ww) {
        if (smemL[ww] > 0.0f) {
            float sc = expf(smemM[ww] - m_global);
            wScale[ww] = sc;
            l_global += smemL[ww] * sc;
        } else {
            wScale[ww] = 0.0f;
        }
    }
    if (l_global <= 0.0f) {
        for (int d = tid; d < headDim; d += 256) {
            Out[qBase + d] = 0.0f;
        }
        return;
    }
    float invL = 1.0f / l_global;
    for (int d = tid; d < headDim; d += 256) {
        float acc = 0.0f;
        for (int ww = 0; ww < 8; ++ww) {
            if (wScale[ww] > 0.0f) {
                acc += wScale[ww] * smemO[ww * headDim + d];
            }
        }
        smemWork[d] = acc * invL;
    }
    __syncthreads();

    int rotOff = kvh * 3 * headDim;
    eos_dec_fwht_3rounds_inv(
        smemWork, smemO,
        vPermLayer + rotOff, vSigns1Layer + rotOff, vSigns2Layer + rotOff,
        headDim, tid, 256
    );
    for (int d = tid; d < headDim; d += 256) {
        Out[qBase + d] = smemWork[d];
    }
}
`

type decInferKernelKind int

const (
	dikAddBiasF32 decInferKernelKind = iota
	dikGemvF32
	dikKVAppendF32
	dikAttnPrefillF32
	dikAttnDecodeF32
	dikSoftcapF32
	dikGemvQ8
	dikGemvQ8TwoRow
	dikGemvQ4
	dikGemvQ4TwoRow
	dikDequantQ8F32
	dikDequantQ4F32
	dikEmbedGatherQ8
	dikEmbedGatherQ4
	dikLoRAGemvAF32
	dikLoRAGemvBAddF32
	dikLoRAGemvAQ4
	dikLoRAGemvBAddQ4
	dikTQKVAppend
	dikTQPrepareQ
	dikAttnPrefillTQ
	dikAttnDecodeTQ
	dikRoPEPosF32
	dikKVAppendPosF32
	dikAttnDecodePosF32
	dikGemvGateUpSwiGLUQ8TwoRow
	dikGemvGateUpSwiGLUQ4TwoRow
	dikGemvQKVQ8TwoRow
	dikGemvQKVQ4TwoRow
	dikAddRMSNormF32
	dikQKNormRoPEKVF32
	dikQuantXQ464
	dikAddRMSNormQ4F32
	dikGemvQ4DP4A
	dikGemvQKVQ4DP4A
	dikGemvGateUpSwiGLUQ4DP4A
	dikQuantXQ864
	dikAddRMSNormQ8F32
	dikGemvQ8DP4A
	dikGemvQKVQ8DP4A
	dikGemvGateUpSwiGLUQ8DP4A
	dikAttnDecodePosQ8F32
	dikCount
)

var decInferKernelNames = []string{
	dikAddBiasF32:                "eos_dec_add_bias_f32",
	dikGemvF32:                   "eos_dec_gemv_f32",
	dikKVAppendF32:               "eos_dec_kv_append_f32",
	dikAttnPrefillF32:            "eos_dec_attn_prefill_f32",
	dikAttnDecodeF32:             "eos_dec_attn_decode_f32",
	dikSoftcapF32:                "eos_dec_softcap_f32",
	dikGemvQ8:                    "eos_dec_gemv_q8",
	dikGemvQ8TwoRow:              "eos_dec_gemv_q8_2row",
	dikGemvQ4:                    "eos_dec_gemv_q4",
	dikGemvQ4TwoRow:              "eos_dec_gemv_q4_2row",
	dikDequantQ8F32:              "eos_dec_dequant_q8_f32",
	dikDequantQ4F32:              "eos_dec_dequant_q4_f32",
	dikEmbedGatherQ8:             "eos_dec_embed_gather_q8",
	dikEmbedGatherQ4:             "eos_dec_embed_gather_q4",
	dikLoRAGemvAF32:              "eos_dec_lora_gemv_a_f32",
	dikLoRAGemvBAddF32:           "eos_dec_lora_gemv_b_add_f32",
	dikLoRAGemvAQ4:               "eos_dec_lora_gemv_a_q4",
	dikLoRAGemvBAddQ4:            "eos_dec_lora_gemv_b_add_q4",
	dikTQKVAppend:                "eos_dec_tq_kv_append",
	dikTQPrepareQ:                "eos_dec_tq_prepare_q",
	dikAttnPrefillTQ:             "eos_dec_attn_prefill_tq",
	dikAttnDecodeTQ:              "eos_dec_attn_decode_tq",
	dikRoPEPosF32:                "eos_dec_rope_pos_f32",
	dikKVAppendPosF32:            "eos_dec_kv_append_pos_f32",
	dikAttnDecodePosF32:          "eos_dec_attn_decode_pos_f32",
	dikGemvGateUpSwiGLUQ8TwoRow:  "eos_dec_gemv_gate_up_swiglu_q8_2row",
	dikGemvGateUpSwiGLUQ4TwoRow:  "eos_dec_gemv_gate_up_swiglu_q4_2row",
	dikGemvQKVQ8TwoRow:           "eos_dec_gemv_qkv_q8_2row",
	dikGemvQKVQ4TwoRow:           "eos_dec_gemv_qkv_q4_2row",
	dikAddRMSNormF32:             "eos_dec_add_rmsnorm_f32",
	dikQKNormRoPEKVF32:           "eos_dec_qknorm_rope_kv_f32",
	dikQuantXQ464:                "eos_dec_quant_x_q4_64",
	dikAddRMSNormQ4F32:           "eos_dec_add_rmsnorm_q4_f32",
	dikGemvQ4DP4A:                "eos_dec_gemv_q4_dp4a",
	dikGemvQKVQ4DP4A:             "eos_dec_gemv_qkv_q4_dp4a",
	dikGemvGateUpSwiGLUQ4DP4A:    "eos_dec_gemv_gate_up_swiglu_q4_dp4a",
	dikQuantXQ864:                "eos_dec_quant_x_q8_64",
	dikAddRMSNormQ8F32:           "eos_dec_add_rmsnorm_q8_f32",
	dikGemvQ8DP4A:                "eos_dec_gemv_q8_dp4a",
	dikGemvQKVQ8DP4A:             "eos_dec_gemv_qkv_q8_dp4a",
	dikGemvGateUpSwiGLUQ8DP4A:    "eos_dec_gemv_gate_up_swiglu_q8_dp4a",
	dikAttnDecodePosQ8F32:        "eos_dec_attn_decode_pos_q8_f32",
}

// FastDecoderConfig configures GPU inference for Llama / Qwen2 / Qwen3 / Looped-SWA decoders.
type FastDecoderConfig struct {
	VocabSize             int
	HiddenSize            int
	IntermediateSize      int
	NumHiddenLayers       int
	NumAttentionHeads     int
	NumKeyValueHeads      int
	HeadDim               int
	MaxPositionEmbeddings int
	RMSNormEps            float32
	RopeTheta             float64
	TieWordEmbeddings     bool
	LoopStart             int
	LoopEnd               int
	LoopPasses            int
	SlidingWindowSize     int
	GlobalLayerStride     int
	FinalLogitSoftcap     float64
}

func (c FastDecoderConfig) LogicalLayers() int {
	if c.LoopPasses <= 1 || c.LoopEnd <= c.LoopStart || c.LoopStart < 0 || c.LoopEnd > c.NumHiddenLayers {
		return c.NumHiddenLayers
	}
	return c.LoopStart + (c.LoopEnd-c.LoopStart)*c.LoopPasses + (c.NumHiddenLayers - c.LoopEnd)
}

func (c FastDecoderConfig) LogicalPhysicalLayer(logicalIdx int) int {
	if logicalIdx < 0 {
		return 0
	}
	if c.LoopPasses <= 1 || c.LoopEnd <= c.LoopStart || c.LoopStart < 0 || c.LoopEnd > c.NumHiddenLayers {
		return logicalIdx
	}
	if logicalIdx < c.LoopStart {
		return logicalIdx
	}
	loopLen := c.LoopEnd - c.LoopStart
	loopTotal := loopLen * c.LoopPasses
	if logicalIdx < c.LoopStart+loopTotal {
		return c.LoopStart + (logicalIdx-c.LoopStart)%loopLen
	}
	return c.LoopEnd + (logicalIdx - (c.LoopStart + loopTotal))
}

func (c FastDecoderConfig) WindowForLayer(logicalIdx int) int {
	if c.SlidingWindowSize <= 0 {
		return 0
	}
	if c.GlobalLayerStride > 0 && (logicalIdx+1)%c.GlobalLayerStride == 0 {
		return 0
	}
	return c.SlidingWindowSize
}

// FastDecoderLinearWeight holds host weight data in f32, q8, or q4 format for a [Rows, Cols] matrix.
type FastDecoderLinearWeight struct {
	Rows      int
	Cols      int
	Format    string
	GroupSize int
	F32       []float32
	Q8        []int8
	Q4        []byte
	Scales    []float32
}

// FastDecoderLayerWeights holds host weight data for one physical decoder layer.
type FastDecoderLayerWeights struct {
	InputLayernorm         []float32
	QProj                  FastDecoderLinearWeight
	QBias                  []float32
	KProj                  FastDecoderLinearWeight
	KBias                  []float32
	VProj                  FastDecoderLinearWeight
	VBias                  []float32
	OProj                  FastDecoderLinearWeight
	OBias                  []float32
	QNorm                  []float32
	KNorm                  []float32
	PostAttentionLayernorm []float32
	GateProj               FastDecoderLinearWeight
	UpProj                 FastDecoderLinearWeight
	DownProj               FastDecoderLinearWeight
}

// FastDecoderLoRAMatrix holds host LoRA low-rank matrices A [Rank, InDim] and B [OutDim, Rank].
type FastDecoderLoRAMatrix struct {
	Rank      int
	InDim     int
	OutDim    int
	Format    string
	GroupSize int
	A         []float32 // [Rank, InDim] row-major
	B         []float32 // [OutDim, Rank] row-major
	AQ4       []byte
	AScales   []float32
	BQ4       []byte
	BScales   []float32
}

// FastDecoderLoRALayer holds optional LoRA projection updates for one physical decoder layer.
type FastDecoderLoRALayer struct {
	QProj, KProj, VProj, OProj *FastDecoderLoRAMatrix
	GateProj, UpProj, DownProj *FastDecoderLoRAMatrix
}

// FastDecoderLoRAAdapter holds a named LoRA adapter with effective scale across physical layers.
type FastDecoderLoRAAdapter struct {
	ID     string
	Scale  float32
	Layers []FastDecoderLoRALayer
}

type fastDecoderLoRAMatrixGPU struct {
	rank       int
	inDim      int
	outDim     int
	format     string
	groupSize  int
	aPtr       uint64
	aScalesPtr uint64
	bPtr       uint64
	bScalesPtr uint64
}

type fastDecoderLoRALayerGPU struct {
	qProj, kProj, vProj, oProj *fastDecoderLoRAMatrixGPU
	gateProj, upProj, downProj *fastDecoderLoRAMatrixGPU
}

type fastDecoderLoRAAdapterGPU struct {
	id     string
	scale  float32
	layers []fastDecoderLoRALayerGPU
}

type fastDecoderWeightGPU struct {
	rows      int
	cols      int
	format    string
	groupSize int
	dataPtr   uint64
	scalesPtr uint64
	vramBytes uint64
}

type fastDecoderLayerGPU struct {
	norm1W uint64
	wq     fastDecoderWeightGPU
	bq     uint64
	wk     fastDecoderWeightGPU
	bk     uint64
	wv     fastDecoderWeightGPU
	bv     uint64
	wo     fastDecoderWeightGPU
	bo     uint64
	tqGain uint64
	qNorm  uint64
	kNorm  uint64
	norm2W uint64
	wGate  fastDecoderWeightGPU
	wUp    fastDecoderWeightGPU
	wDown  fastDecoderWeightGPU
}

// FastDecoderKVCache holds device-resident dense FP32 or TurboQuant KV tensors for all logical layers.
type FastDecoderKVCache struct {
	mu            sync.Mutex
	parent        *FastDecoderCUDA
	kernels       *FastKernels
	logicalLayers int
	numKVHeads    int
	headDim       int
	maxSeqLen     int
	kvDim         int
	seqLens       []int
	kCache        uint64
	vCache        uint64

	tqEnabled      bool
	tqKuda         bool
	tqBits         int
	kMSEStride     int
	kSignStride    int
	vPackedStride  int
	tqKMSE         uint64
	tqKSigns       uint64
	tqKNorms       uint64
	tqKResNorms    uint64
	tqPrefixK      uint64
	tqPrefixV      uint64
	tqIncomplete   bool // a failed write may have overwritten recent positions
	tqVPacked      uint64
	tqVNorms       uint64
	tqKPerm        uint64
	tqKS1          uint64
	tqKS2          uint64
	tqSTilde       uint64
	tqVPerm        uint64
	tqVS1          uint64
	tqVS2          uint64
	tqCK           uint64
	tqCV           uint64
	tqStorageBytes uint64

	decodeGraph              C.CUgraph
	decodeGraphExec          C.CUgraphExec
	decodeGraphLoRAGen       uint64
	decodeGraphLogitRangeGen uint64
	decodeGraphScratchCap    int
	decodeGraphRoPEMax       int
	decodeGraphLogits        bool
	decodeGraphEmbedInput    bool
}

// Reset clears sequence lengths while keeping GPU buffers allocated.
func (c *FastDecoderKVCache) Reset() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.tqIncomplete = false
	for i := range c.seqLens {
		c.seqLens[i] = 0
	}
}

// Close releases GPU KV buffers.
func (c *FastDecoderKVCache) Close() {
	if c == nil {
		return
	}
	c.mu.Lock()
	ptrs := []uint64{
		c.kCache, c.vCache,
		c.tqKMSE, c.tqKSigns, c.tqKNorms, c.tqKResNorms,
		c.tqVPacked, c.tqVNorms, c.tqPrefixK, c.tqPrefixV,
		c.tqKPerm, c.tqKS1, c.tqKS2, c.tqSTilde,
		c.tqVPerm, c.tqVS1, c.tqVS2, c.tqCK, c.tqCV,
	}
	krn := c.kernels
	c.kCache = 0
	c.vCache = 0
	c.tqKMSE = 0
	c.tqKSigns = 0
	c.tqKNorms = 0
	c.tqKResNorms = 0
	c.tqPrefixK, c.tqPrefixV = 0, 0
	c.tqVPacked = 0
	c.tqVNorms = 0
	c.tqKPerm = 0
	c.tqKS1 = 0
	c.tqKS2 = 0
	c.tqSTilde = 0
	c.tqVPerm = 0
	c.tqVS1 = 0
	c.tqVS2 = 0
	c.tqCK = 0
	c.tqCV = 0
	c.tqStorageBytes = 0
	g, exec := c.decodeGraph, c.decodeGraphExec
	c.decodeGraph = nil
	c.decodeGraphExec = nil
	parent := c.parent
	c.mu.Unlock()
	if (g != nil || exec != nil) && parent != nil && parent.rt != nil && parent.rt.ptr != nil {
		C.eosDecDestroyGraph(parent.rt.ptr, g, exec)
	}
	if krn != nil {
		for _, p := range ptrs {
			if p != 0 {
				krn.Free(p)
			}
		}
	}
}

// StorageBytes returns total GPU bytes allocated for K and V caches.
func (c *FastDecoderKVCache) StorageBytes() uint64 {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.tqEnabled {
		return c.tqStorageBytes
	}
	return uint64(c.logicalLayers) * uint64(c.maxSeqLen) * uint64(c.kvDim) * 2 * 4
}

// SeqLen returns the current cached sequence length for logical layer l.
func (c *FastDecoderKVCache) SeqLen(layer int) int {
	if c == nil || layer < 0 || layer >= len(c.seqLens) {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.seqLens[layer]
}

// FastDecoderKVSnapshot holds a compact device-resident copy of active KV slots
// [0..seqLen) per logical layer, avoiding full maxSeqLen allocations on prefix hits.
type FastDecoderKVSnapshot struct {
	mu            sync.Mutex
	parent        *FastDecoderCUDA
	kernels       *FastKernels
	logicalLayers int
	numKVHeads    int
	headDim       int
	kvDim         int
	maxActive     int
	seqLens       []int
	kSnap         uint64
	vSnap         uint64
}

// StorageBytes returns total GPU bytes held by the compact snapshot.
func (s *FastDecoderKVSnapshot) StorageBytes() uint64 {
	if s == nil {
		return 0
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.kSnap == 0 || s.vSnap == 0 {
		return 0
	}
	return uint64(s.logicalLayers) * uint64(s.maxActive) * uint64(s.kvDim) * 2 * 4
}

// Close releases device buffers owned by the compact snapshot.
func (s *FastDecoderKVSnapshot) Close() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	kPtr, vPtr := s.kSnap, s.vSnap
	krn := s.kernels
	s.kSnap = 0
	s.vSnap = 0
	s.mu.Unlock()
	if krn != nil {
		if kPtr != 0 {
			krn.Free(kPtr)
		}
		if vPtr != 0 {
			krn.Free(vPtr)
		}
	}
	return nil
}

// SnapshotCompact allocates compact device buffers sized to max(seqLens) and
// copies only the active [0..seqLen) KV slots per logical layer.
func (c *FastDecoderKVCache) SnapshotCompact() (*FastDecoderKVSnapshot, error) {
	if c == nil {
		return nil, fmt.Errorf("nil FastDecoderKVCache")
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.tqEnabled {
		return nil, fmt.Errorf("FastDecoderKVCache.SnapshotCompact does not support TurboQuant caches")
	}
	if c.kCache == 0 || c.vCache == 0 || c.kernels == nil || c.parent == nil || c.parent.rt == nil || c.parent.rt.ptr == nil {
		return nil, fmt.Errorf("FastDecoderKVCache is closed")
	}
	seqLensCopy := make([]int, len(c.seqLens))
	copy(seqLensCopy, c.seqLens)
	maxActive := 0
	for _, sl := range seqLensCopy {
		if sl > maxActive {
			maxActive = sl
		}
	}
	if maxActive <= 0 {
		return &FastDecoderKVSnapshot{
			parent:        c.parent,
			kernels:       c.kernels,
			logicalLayers: c.logicalLayers,
			numKVHeads:    c.numKVHeads,
			headDim:       c.headDim,
			kvDim:         c.kvDim,
			maxActive:     0,
			seqLens:       seqLensCopy,
		}, nil
	}
	totalElems := c.logicalLayers * maxActive * c.kvDim
	kPtr, err := c.kernels.AllocF32(totalElems)
	if err != nil {
		return nil, fmt.Errorf("alloc compact snapshot kSnap (%d floats): %w", totalElems, err)
	}
	vPtr, err := c.kernels.AllocF32(totalElems)
	if err != nil {
		c.kernels.Free(kPtr)
		return nil, fmt.Errorf("alloc compact snapshot vSnap (%d floats): %w", totalElems, err)
	}
	srcLayerBytes := uint64(c.maxSeqLen) * uint64(c.kvDim) * 4
	dstLayerBytes := uint64(maxActive) * uint64(c.kvDim) * 4
	for l := 0; l < c.logicalLayers; l++ {
		active := seqLensCopy[l]
		if active <= 0 {
			continue
		}
		activeBytes := C.size_t(uint64(active) * uint64(c.kvDim) * 4)
		srcOff := uint64(l) * srcLayerBytes
		dstOff := uint64(l) * dstLayerBytes
		var cErr *C.char
		if C.eosDecMemcpyDtoD(c.parent.rt.ptr, C.CUdeviceptr(kPtr+dstOff), C.CUdeviceptr(c.kCache+srcOff), activeBytes, &cErr) != 0 {
			msg := C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
			c.kernels.Free(kPtr)
			c.kernels.Free(vPtr)
			return nil, fmt.Errorf("snapshot kCache layer %d: %s", l, msg)
		}
		if C.eosDecMemcpyDtoD(c.parent.rt.ptr, C.CUdeviceptr(vPtr+dstOff), C.CUdeviceptr(c.vCache+srcOff), activeBytes, &cErr) != 0 {
			msg := C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
			c.kernels.Free(kPtr)
			c.kernels.Free(vPtr)
			return nil, fmt.Errorf("snapshot vCache layer %d: %s", l, msg)
		}
	}
	return &FastDecoderKVSnapshot{
		parent:        c.parent,
		kernels:       c.kernels,
		logicalLayers: c.logicalLayers,
		numKVHeads:    c.numKVHeads,
		headDim:       c.headDim,
		kvDim:         c.kvDim,
		maxActive:     maxActive,
		seqLens:       seqLensCopy,
		kSnap:         kPtr,
		vSnap:         vPtr,
	}, nil
}

// RestoreCompact copies active KV slots from a compact snapshot into this cache
// in-place with zero GPU allocations.
func (c *FastDecoderKVCache) RestoreCompact(snap *FastDecoderKVSnapshot) error {
	if c == nil {
		return fmt.Errorf("nil FastDecoderKVCache")
	}
	if snap == nil {
		return fmt.Errorf("nil FastDecoderKVSnapshot")
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	snap.mu.Lock()
	defer snap.mu.Unlock()
	if c.tqEnabled {
		return fmt.Errorf("FastDecoderKVCache.RestoreCompact does not support TurboQuant caches")
	}
	if c.kCache == 0 || c.vCache == 0 || c.kernels == nil || c.parent == nil || c.parent.rt == nil || c.parent.rt.ptr == nil {
		return fmt.Errorf("FastDecoderKVCache is closed")
	}
	if snap.logicalLayers != c.logicalLayers || snap.kvDim != c.kvDim {
		return fmt.Errorf("snapshot geometry mismatch (layers=%d kvDim=%d vs cache layers=%d kvDim=%d)",
			snap.logicalLayers, snap.kvDim, c.logicalLayers, c.kvDim)
	}
	if snap.maxActive > c.maxSeqLen {
		return fmt.Errorf("snapshot maxActive (%d) exceeds cache maxSeqLen (%d)", snap.maxActive, c.maxSeqLen)
	}
	if snap.maxActive <= 0 {
		for i := range c.seqLens {
			c.seqLens[i] = 0
		}
		return nil
	}
	if snap.kSnap == 0 || snap.vSnap == 0 {
		return fmt.Errorf("FastDecoderKVSnapshot is closed")
	}
	srcLayerBytes := uint64(snap.maxActive) * uint64(snap.kvDim) * 4
	dstLayerBytes := uint64(c.maxSeqLen) * uint64(c.kvDim) * 4
	for l := 0; l < c.logicalLayers; l++ {
		active := snap.seqLens[l]
		if active <= 0 {
			continue
		}
		activeBytes := C.size_t(uint64(active) * uint64(c.kvDim) * 4)
		srcOff := uint64(l) * srcLayerBytes
		dstOff := uint64(l) * dstLayerBytes
		var cErr *C.char
		if C.eosDecMemcpyDtoD(c.parent.rt.ptr, C.CUdeviceptr(c.kCache+dstOff), C.CUdeviceptr(snap.kSnap+srcOff), activeBytes, &cErr) != 0 {
			msg := C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
			return fmt.Errorf("restore kCache layer %d: %s", l, msg)
		}
		if C.eosDecMemcpyDtoD(c.parent.rt.ptr, C.CUdeviceptr(c.vCache+dstOff), C.CUdeviceptr(snap.vSnap+srcOff), activeBytes, &cErr) != 0 {
			msg := C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
			return fmt.Errorf("restore vCache layer %d: %s", l, msg)
		}
	}
	copy(c.seqLens, snap.seqLens)
	return nil
}

// Clone allocates a new dense KV cache with the same geometry and copies the
// active KV slots [0..seqLen) per layer using device-to-device memcpy.
func (c *FastDecoderKVCache) Clone() (*FastDecoderKVCache, error) {
	if c == nil {
		return nil, fmt.Errorf("nil FastDecoderKVCache")
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.tqEnabled {
		return nil, fmt.Errorf("FastDecoderKVCache.Clone does not support TurboQuant caches")
	}
	if c.kCache == 0 || c.vCache == 0 || c.kernels == nil || c.parent == nil || c.parent.rt == nil || c.parent.rt.ptr == nil {
		return nil, fmt.Errorf("FastDecoderKVCache is closed")
	}
	totalElems := c.logicalLayers * c.maxSeqLen * c.kvDim
	kPtr, err := c.kernels.AllocF32(totalElems)
	if err != nil {
		return nil, fmt.Errorf("alloc cloned GPU kCache (%d floats): %w", totalElems, err)
	}
	vPtr, err := c.kernels.AllocF32(totalElems)
	if err != nil {
		c.kernels.Free(kPtr)
		return nil, fmt.Errorf("alloc cloned GPU vCache (%d floats): %w", totalElems, err)
	}
	layerKVBytes := uint64(c.maxSeqLen) * uint64(c.kvDim) * 4
	seqLensCopy := make([]int, len(c.seqLens))
	copy(seqLensCopy, c.seqLens)
	for l := 0; l < c.logicalLayers; l++ {
		active := seqLensCopy[l]
		if active <= 0 {
			continue
		}
		activeBytes := C.size_t(uint64(active) * uint64(c.kvDim) * 4)
		off := uint64(l) * layerKVBytes
		var cErr *C.char
		if C.eosDecMemcpyDtoD(c.parent.rt.ptr, C.CUdeviceptr(kPtr+off), C.CUdeviceptr(c.kCache+off), activeBytes, &cErr) != 0 {
			msg := C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
			c.kernels.Free(kPtr)
			c.kernels.Free(vPtr)
			return nil, fmt.Errorf("clone kCache layer %d: %s", l, msg)
		}
		if C.eosDecMemcpyDtoD(c.parent.rt.ptr, C.CUdeviceptr(vPtr+off), C.CUdeviceptr(c.vCache+off), activeBytes, &cErr) != 0 {
			msg := C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
			c.kernels.Free(kPtr)
			c.kernels.Free(vPtr)
			return nil, fmt.Errorf("clone vCache layer %d: %s", l, msg)
		}
	}
	return &FastDecoderKVCache{
		parent:        c.parent,
		kernels:       c.kernels,
		logicalLayers: c.logicalLayers,
		numKVHeads:    c.numKVHeads,
		headDim:       c.headDim,
		maxSeqLen:     c.maxSeqLen,
		kvDim:         c.kvDim,
		seqLens:       seqLensCopy,
		kCache:        kPtr,
		vCache:        vPtr,
	}, nil
}

type tqHostRound struct {
	perm   []int16
	signs1 []float32
	signs2 []float32
}

func drawTQHost3Rounds(dim int, seed int64) [3]tqHostRound {
	rng := mrand.New(mrand.NewSource(seed))
	var out [3]tqHostRound
	for r := 0; r < 3; r++ {
		p := rng.Perm(dim)
		perm16 := make([]int16, dim)
		for i, v := range p {
			perm16[i] = int16(v)
		}
		s1 := make([]float32, dim)
		s2 := make([]float32, dim)
		for i := 0; i < dim; i++ {
			if rng.Intn(2) == 0 {
				s1[i] = -1
			} else {
				s1[i] = 1
			}
			if rng.Intn(2) == 0 {
				s2[i] = -1
			} else {
				s2[i] = 1
			}
		}
		out[r] = tqHostRound{perm: perm16, signs1: s1, signs2: s2}
	}
	return out
}

func fwhtHostBlockInPlace(vals []float32) {
	n := len(vals)
	if n <= 1 {
		return
	}
	for step := 1; step < n; step <<= 1 {
		for start := 0; start < n; start += step << 1 {
			for j := start; j < start+step; j++ {
				a := vals[j]
				b := vals[j+step]
				vals[j] = a + b
				vals[j+step] = a - b
			}
		}
	}
	inv := float32(1.0 / math.Sqrt(float64(n)))
	for i := range vals {
		vals[i] *= inv
	}
}

func applyTQHost3RoundsFwd(dst, src, work []float32, rounds [3]tqHostRound) {
	dim := len(src)
	copy(dst, src)
	for r := 0; r < 3; r++ {
		rd := rounds[r]
		for i, p := range rd.perm {
			work[i] = dst[p] * rd.signs1[i]
		}
		off := 0
		rem := dim
		for rem > 0 {
			bSize := 1
			for (bSize << 1) <= rem {
				bSize <<= 1
			}
			fwhtHostBlockInPlace(work[off : off+bSize])
			off += bSize
			rem -= bSize
		}
		for i, p := range rd.perm {
			dst[p] = work[i] * rd.signs2[i]
		}
	}
}

func extractTQCentroids(dim, bitWidth int) []float32 {
	q := turboquant.NewHadamardWithSeed(dim, bitWidth, 1)
	rounds := drawTQHost3Rounds(dim, 1)
	numCent := 1 << bitWidth
	out := make([]float32, numCent)
	packedBytes := turboquant.PackedSize(dim, bitWidth)
	packed := make([]byte, packedBytes)
	deq := make([]float32, dim)
	rot := make([]float32, dim)
	work := make([]float32, dim)
	for idx := 0; idx < numCent; idx++ {
		for i := range packed {
			packed[i] = 0
		}
		bitPos := 0
		for d := 0; d < dim; d++ {
			v := idx
			for b := 0; b < bitWidth; b++ {
				if v&1 != 0 {
					packed[bitPos>>3] |= 1 << uint(bitPos&7)
				}
				v >>= 1
				bitPos++
			}
		}
		q.DequantizeTo(deq, packed)
		applyTQHost3RoundsFwd(rot, deq, work, rounds)
		var sum float64
		for _, val := range rot {
			sum += float64(val)
		}
		out[idx] = float32(sum / float64(dim))
	}
	return out
}

// EnableTurboQuant switches a newly created FastDecoderKVCache from dense FP32 storage
// to device-resident TurboQuant KV storage. By default each key uses one bit
// for residual signs. Kuda MSE uses the full bit width for key centroids.
func (c *FastDecoderKVCache) EnableTurboQuant(bits int, seed int64, layerWindows []int) error {
	if c == nil || c.parent == nil {
		return fmt.Errorf("nil FastDecoderKVCache")
	}
	if bits == 0 {
		bits = 4
	}
	if bits != 4 && bits != 8 {
		return fmt.Errorf("CUDA TurboQuant KV cache bits must be 4 or 8, got %d", bits)
	}
	if seed == 0 {
		seed = 0x454f535f4b5643
	}
	_ = layerWindows

	d := c.parent
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return fmt.Errorf("FastDecoderCUDA is closed")
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.tqEnabled {
		return nil
	}
	if c.headDim < 2 || c.headDim > 512 {
		return fmt.Errorf("CUDA TurboQuant KV cache requires head_dim in [2, 512], got %d", c.headDim)
	}

	useKuda := d.kudaTQEnabled && d.cfg.kudaTurboQuant(c.maxSeqLen)
	mse := useKuda && d.kudaTQMSE
	if useKuda {
		if err := d.loadKudaTurboQuant(); err != nil {
			return err
		}
	}
	rawKMSEBytes, rawKSignBytes := turboquant.IPQuantizedSizes(c.headDim, bits)
	rawVBytes := turboquant.PackedSize(c.headDim, bits)
	// Pad kMSEStride by at least +1 byte (and 4-byte align) so 16-bit unaligned reads never cross buffer end.
	kMSEStride := ((rawKMSEBytes + 1) + 3) &^ 3
	kSignStride := (rawKSignBytes + 3) &^ 3
	vPackedStride := (rawVBytes + 3) &^ 3
	// Validate the request before multiplying dimensions or allocating tables.
	// Both CUDA and Kuda use signed 32-bit positions.
	bytesPerSlot := kMSEStride + kSignStride + vPackedStride + 12
	if mse {
		// Each code fits in one byte. Only the K and V norms remain.
		kMSEStride, kSignStride = vPackedStride, 0
		bytesPerSlot = kMSEStride + vPackedStride + 8
	}
	if c.maxSeqLen <= 0 || c.maxSeqLen > math.MaxInt32 || c.logicalLayers <= 0 || c.numKVHeads <= 0 ||
		c.maxSeqLen > math.MaxInt/bytesPerSlot/c.logicalLayers/c.numKVHeads {
		return fmt.Errorf("invalid CUDA TurboQuant cache capacity %d", c.maxSeqLen)
	}

	totalHeads := c.logicalLayers * c.numKVHeads
	var prefixBytes int
	if mse && d.kudaTQMixed4 && bits == 4 {
		if totalHeads > math.MaxInt/c.tqSideBytes() {
			return fmt.Errorf("CUDA TurboQuant prefix buffer too large")
		}
		prefixBytes = totalHeads * c.tqSideBytes()
	}
	rotElems := totalHeads * 3 * c.headDim
	kPermHost := make([]int16, rotElems)
	kS1Host := make([]float32, rotElems)
	kS2Host := make([]float32, rotElems)
	vPermHost := make([]int16, rotElems)
	vS1Host := make([]float32, rotElems)
	vS2Host := make([]float32, rotElems)
	cVHost := extractTQCentroids(c.headDim, bits)
	cKHost := cVHost
	var sTildeHost []float32
	if !mse {
		sTildeHost = make([]float32, totalHeads*c.headDim*c.headDim)
		cKHost = extractTQCentroids(c.headDim, bits-1)
	}

	rowOrig := make([]float32, c.headDim)
	rowRot := make([]float32, c.headDim)
	work := make([]float32, c.headDim)
	twoScale := 2.0 * math.Sqrt(math.Pi/2.0) / float64(c.headDim)

	for l := 0; l < c.logicalLayers; l++ {
		for h := 0; h < c.numKVHeads; h++ {
			headIdx := l*c.numKVHeads + h
			headSeed := seed ^ int64(uint64(l+1)*0x9e3779b97f4a7c15) ^ int64(uint64(h+1)*0xbf58476d1ce4e5b9)
			valSeed := headSeed ^ 0x6b765f76616c7565

			kRounds := drawTQHost3Rounds(c.headDim, headSeed)
			vRounds := drawTQHost3Rounds(c.headDim, valSeed)
			for r := 0; r < 3; r++ {
				dstOff := (headIdx*3 + r) * c.headDim
				copy(kPermHost[dstOff:dstOff+c.headDim], kRounds[r].perm)
				copy(kS1Host[dstOff:dstOff+c.headDim], kRounds[r].signs1)
				copy(kS2Host[dstOff:dstOff+c.headDim], kRounds[r].signs2)
				copy(vPermHost[dstOff:dstOff+c.headDim], vRounds[r].perm)
				copy(vS1Host[dstOff:dstOff+c.headDim], vRounds[r].signs1)
				copy(vS2Host[dstOff:dstOff+c.headDim], vRounds[r].signs2)
			}

			if mse {
				continue
			}
			keyQ := turboquant.NewIPHadamardWithSeed(c.headDim, bits, headSeed)
			qx := turboquant.IPQuantized{
				MSE:     make([]byte, rawKMSEBytes),
				Signs:   make([]byte, rawKSignBytes),
				ResNorm: 1,
				Norm:    1,
			}
			baseVec := keyQ.Dequantize(qx)
			sBase := headIdx * c.headDim * c.headDim
			for j := 0; j < c.headDim; j++ {
				qx.Signs[j>>3] |= 1 << uint(j&7)
				vecJ := keyQ.Dequantize(qx)
				qx.Signs[j>>3] &^= 1 << uint(j&7)
				for i := 0; i < c.headDim; i++ {
					rowOrig[i] = float32(float64(vecJ[i]-baseVec[i]) / twoScale)
				}
				applyTQHost3RoundsFwd(rowRot, rowOrig, work, kRounds)
				if useKuda {
					// Lanes project adjacent outputs j at the same input i.
					for i, value := range rowRot {
						sTildeHost[sBase+i*c.headDim+j] = value
					}
				} else {
					copy(sTildeHost[sBase+j*c.headDim:sBase+(j+1)*c.headDim], rowRot)
				}
			}
		}
	}

	var allocated []uint64
	cleanup := func(err error) error {
		for _, p := range allocated {
			if p != 0 {
				c.kernels.Free(p)
			}
		}
		return err
	}
	allocBytes := func(numBytes int) (uint64, error) {
		floats := (numBytes + 3) / 4
		if floats < 1 {
			floats = 1
		}
		p, err := c.kernels.AllocF32(floats)
		if err == nil {
			allocated = append(allocated, p)
		}
		return p, err
	}
	uploadF32 := func(vals []float32) (uint64, error) {
		p, err := c.kernels.UploadF32(vals)
		if err == nil {
			allocated = append(allocated, p)
		}
		return p, err
	}
	uploadI16 := func(vals []int16) (uint64, error) {
		p, err := uploadRawBytesCUDA(d.rt, unsafe.Pointer(&vals[0]), len(vals)*2)
		if err == nil {
			allocated = append(allocated, p)
		}
		return p, err
	}

	totalSlots := c.logicalLayers * c.maxSeqLen * c.numKVHeads
	var err error
	tqKMSE, err := allocBytes(totalSlots * kMSEStride)
	if err != nil {
		return cleanup(err)
	}
	var tqKSigns uint64
	if !mse {
		tqKSigns, err = allocBytes(totalSlots * kSignStride)
		if err != nil {
			return cleanup(err)
		}
	}
	tqKNorms, err := c.kernels.AllocF32(max(1, totalSlots))
	if err != nil {
		return cleanup(err)
	}
	allocated = append(allocated, tqKNorms)
	var tqKResNorms uint64
	if !mse {
		tqKResNorms, err = c.kernels.AllocF32(max(1, totalSlots))
		if err != nil {
			return cleanup(err)
		}
		allocated = append(allocated, tqKResNorms)
	}
	var prefixK, prefixV uint64
	if prefixBytes != 0 {
		prefixK, err = allocBytes(prefixBytes)
		if err != nil {
			return cleanup(err)
		}
		prefixV, err = allocBytes(prefixBytes)
		if err != nil {
			return cleanup(err)
		}
	}
	tqVPacked, err := allocBytes(totalSlots * vPackedStride)
	if err != nil {
		return cleanup(err)
	}
	tqVNorms, err := c.kernels.AllocF32(max(1, totalSlots))
	if err != nil {
		return cleanup(err)
	}
	allocated = append(allocated, tqVNorms)

	tqKPerm, err := uploadI16(kPermHost)
	if err != nil {
		return cleanup(err)
	}
	tqKS1, err := uploadF32(kS1Host)
	if err != nil {
		return cleanup(err)
	}
	tqKS2, err := uploadF32(kS2Host)
	if err != nil {
		return cleanup(err)
	}
	var tqSTilde uint64
	if !mse {
		tqSTilde, err = uploadF32(sTildeHost)
		if err != nil {
			return cleanup(err)
		}
	}
	tqVPerm, err := uploadI16(vPermHost)
	if err != nil {
		return cleanup(err)
	}
	tqVS1, err := uploadF32(vS1Host)
	if err != nil {
		return cleanup(err)
	}
	tqVS2, err := uploadF32(vS2Host)
	if err != nil {
		return cleanup(err)
	}
	tqCK, err := uploadF32(cKHost)
	if err != nil {
		return cleanup(err)
	}
	tqCV, err := uploadF32(cVHost)
	if err != nil {
		return cleanup(err)
	}

	// Release dense FP32 KV slabs now that TQ slabs are ready.
	if c.kCache != 0 {
		c.kernels.Free(c.kCache)
		c.kCache = 0
	}
	if c.vCache != 0 {
		c.kernels.Free(c.vCache)
		c.vCache = 0
	}

	c.tqKuda = useKuda
	c.tqEnabled = true
	c.tqBits = bits
	c.kMSEStride = kMSEStride
	c.kSignStride = kSignStride
	c.vPackedStride = vPackedStride
	c.tqKMSE = tqKMSE
	c.tqKSigns = tqKSigns
	c.tqKNorms = tqKNorms
	c.tqKResNorms = tqKResNorms
	c.tqPrefixK, c.tqPrefixV = prefixK, prefixV
	c.tqVPacked = tqVPacked
	c.tqVNorms = tqVNorms
	c.tqKPerm = tqKPerm
	c.tqKS1 = tqKS1
	c.tqKS2 = tqKS2
	c.tqSTilde = tqSTilde
	c.tqVPerm = tqVPerm
	c.tqVS1 = tqVS1
	c.tqVS2 = tqVS2
	c.tqCK = tqCK
	c.tqCV = tqCV
	c.tqStorageBytes = uint64(totalSlots)*uint64(bytesPerSlot) + 2*uint64(prefixBytes)
	return nil
}

// SetParentLoRAQuantized forwards quantized (Q4) and F32 LoRA adapter state to the parent FastDecoderCUDA.
func (c *FastDecoderKVCache) SetParentLoRAQuantized(
	ids []string,
	scales []float32,
	numLayers int,
	ranks, inDims, outDims []int,
	formats []string,
	groupSizes []int,
	aF32 [][]float32,
	aQ4 [][]byte,
	aScales [][]float32,
	bF32 [][]float32,
	bQ4 [][]byte,
	bScales [][]float32,
) error {
	if c == nil || c.parent == nil {
		return fmt.Errorf("nil FastDecoderKVCache")
	}
	nA := len(ids)
	if len(scales) != nA {
		return fmt.Errorf("SetParentLoRAQuantized: scales len %d != ids len %d", len(scales), nA)
	}
	if nA == 0 {
		c.parent.ClearLoRA()
		return nil
	}
	adapters := make([]FastDecoderLoRAAdapter, nA)
	for ai := 0; ai < nA; ai++ {
		layers := make([]FastDecoderLoRALayer, numLayers)
		for li := 0; li < numLayers; li++ {
			base := (ai*numLayers + li) * 7
			buildMat := func(pi int) *FastDecoderLoRAMatrix {
				slot := base + pi
				if slot >= len(ranks) || ranks[slot] <= 0 {
					return nil
				}
				return &FastDecoderLoRAMatrix{
					Rank:      ranks[slot],
					InDim:     inDims[slot],
					OutDim:    outDims[slot],
					Format:    formats[slot],
					GroupSize: groupSizes[slot],
					A:         aF32[slot],
					AQ4:       aQ4[slot],
					AScales:   aScales[slot],
					B:         bF32[slot],
					BQ4:       bQ4[slot],
					BScales:   bScales[slot],
				}
			}
			layers[li] = FastDecoderLoRALayer{
				QProj:    buildMat(0),
				KProj:    buildMat(1),
				VProj:    buildMat(2),
				OProj:    buildMat(3),
				GateProj: buildMat(4),
				UpProj:   buildMat(5),
				DownProj: buildMat(6),
			}
		}
		adapters[ai] = FastDecoderLoRAAdapter{
			ID:     ids[ai],
			Scale:  scales[ai],
			Layers: layers,
		}
	}
	return c.parent.SetLoRA(adapters)
}

// UploadLayerKV copies host K/V [seqLen, kvDim] into GPU cache slot [0..seqLen) for a logical layer.
func (c *FastDecoderKVCache) UploadLayerKV(layer int, keys, values []float32, seqLen int) error {
	if c == nil {
		return fmt.Errorf("nil FastDecoderKVCache")
	}
	if c.parent != nil {
		c.parent.mu.Lock()
		defer c.parent.mu.Unlock()
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if (!c.tqEnabled && (c.kCache == 0 || c.vCache == 0)) || (c.tqEnabled && c.tqKMSE == 0) {
		return fmt.Errorf("FastDecoderKVCache is closed")
	}
	if layer < 0 || layer >= c.logicalLayers {
		return fmt.Errorf("layer %d out of range [0, %d)", layer, c.logicalLayers)
	}
	if c.tqIncomplete {
		return fmt.Errorf("mixed4 KV write failed, call Reset before reuse")
	}
	if seqLen < 0 || seqLen > c.maxSeqLen {
		return fmt.Errorf("seqLen %d out of range [0, %d]", seqLen, c.maxSeqLen)
	}
	if seqLen > 0 {
		need := seqLen * c.kvDim
		if len(keys) < need || len(values) < need {
			return fmt.Errorf("UploadLayerKV: host slice too small (%d/%d < %d)", len(keys), len(values), need)
		}
		if c.tqEnabled {
			if c.parent == nil || c.parent.closed {
				return fmt.Errorf("FastDecoderCUDA is closed")
			}
			kTmp, err := c.kernels.UploadF32(keys[:need])
			if err != nil {
				return err
			}
			defer c.kernels.Free(kTmp)
			vTmp, err := c.kernels.UploadF32(values[:need])
			if err != nil {
				return err
			}
			defer c.kernels.Free(vTmp)

			slotsPerLayer := uint64(c.maxSeqLen) * uint64(c.numKVHeads)
			rotElemsPerLayer := uint64(c.numKVHeads * 3 * c.headDim)
			signs, residual, matrix := c.tqCorrection(layer)
			stream := c.kernels.Stream()
			c.tqIncomplete = c.tqPrefixK != 0
			if err := c.launchTQ(stream, dikTQKVAppend, uint32(seqLen*c.numKVHeads), 128, []fastTypedArg{
				fastPtrArg(c.tqKMSE + uint64(layer)*slotsPerLayer*uint64(c.kMSEStride)),
				fastPtrArg(signs),
				fastPtrArg(c.tqKNorms + uint64(layer)*slotsPerLayer*4),
				fastPtrArg(residual),
				fastPtrArg(c.tqVPacked + uint64(layer)*slotsPerLayer*uint64(c.vPackedStride)),
				fastPtrArg(c.tqVNorms + uint64(layer)*slotsPerLayer*4),
				fastPtrArg(kTmp),
				fastPtrArg(vTmp),
				fastPtrArg(c.tqKPerm + uint64(layer)*rotElemsPerLayer*2),
				fastPtrArg(c.tqKS1 + uint64(layer)*rotElemsPerLayer*4),
				fastPtrArg(c.tqKS2 + uint64(layer)*rotElemsPerLayer*4),
				fastPtrArg(matrix),
				fastPtrArg(c.tqVPerm + uint64(layer)*rotElemsPerLayer*2),
				fastPtrArg(c.tqVS1 + uint64(layer)*rotElemsPerLayer*4),
				fastPtrArg(c.tqVS2 + uint64(layer)*rotElemsPerLayer*4),
				fastPtrArg(c.tqCK),
				fastPtrArg(c.tqCV),
				fastIntArg(0),
				fastIntArg(seqLen),
				fastIntArg(c.numKVHeads),
				fastIntArg(c.headDim),
				fastIntArg(c.tqBits),
				fastIntArg(c.kMSEStride),
				fastIntArg(c.kSignStride),
				fastIntArg(c.vPackedStride),
			}); err != nil {
				return err
			}
			if err := c.kernels.Sync(); err != nil {
				return err
			}
		} else {
			layerBytes := uint64(layer) * uint64(c.maxSeqLen) * uint64(c.kvDim) * 4
			if err := c.kernels.CopyF32(c.kCache+layerBytes, keys[:need]); err != nil {
				return err
			}
			if err := c.kernels.CopyF32(c.vCache+layerBytes, values[:need]); err != nil {
				return err
			}
		}
	}
	c.seqLens[layer] = seqLen
	c.tqIncomplete = false
	return nil
}

// FastDecoderCUDA executes autoregressive Llama / Qwen2 / Qwen3 / Looped-SWA inference on CUDA.
type FastDecoderCUDA struct {
	mu      sync.Mutex
	cfg     FastDecoderConfig
	qDim    int
	kvDim   int
	closed  bool

	rt      *deviceRuntime
	lt      *FastCublasLt
	kernels *FastKernels
	mod     *fastCustomModule

	kudaOps       *fastCustomModule
	kudaAttn      *fastCustomModule
	kudaTC        *fastCustomModule
	kudaQ8        *fastCustomModule
	kudaTQ        *fastCustomModule
	kudaTQEnabled bool
	kudaTQBalanced bool
	kudaTQMixed4   bool
	kudaTQMSE     bool
	kudaQ4        *fastCustomModule
	kudaRows      *fastCustomModule
	kudaSubmitted uint64

	embedTokens        fastDecoderWeightGPU
	lmHead             fastDecoderWeightGPU
	tiedHead           bool
	logitRowStart      int
	logitRowCount      int
	logitRangeGen      uint64
	finalNormW         uint64
	layers             []fastDecoderLayerGPU
	weightVRAMBytes    uint64
	maxQuantLayerElems int

	cosTable uint64
	sinTable uint64
	ropeMax  int

	// Reusable activation scratch buffers sized to scratchCap tokens.
	scratchCap     int
	dTokens        uint64
	dPos           uint64
	dX             uint64
	dXNorm         uint64
	dQ             uint64
	dQRot          uint64
	dQQJL          uint64
	dK             uint64
	dV             uint64
	dAttnOut       uint64
	dOOut          uint64
	dGate          uint64
	dUp            uint64
	dDown          uint64
	dLastNorm      uint64
	dLogits        uint64
	dWScratch      uint64
	dWScratchElems int
	dwScratchAlloc func(int) (uint64, error)
	tokI32Buf      []int32

	// Scratch buffers for Q4 DP4A quantized activations (gs == 64).
	dQXE   uint64
	dQXO   uint64
	dQX8   uint64
	dQXS   uint64
	dQXSum uint64
	dQXCap int

	q8DP4AWeights    bool
	prefillTQEnabled bool
	mixedPrefill     bool

	// Pinned host staging buffers for genuinely async HtoD/DtoH DMA.
	hEmbeds      unsafe.Pointer
	hEmbedsBytes int
	hPos         unsafe.Pointer
	hLogits      unsafe.Pointer
	hLogitsBytes int
	hHidden      unsafe.Pointer
	hHiddenBytes int

	activeLoRAs   []fastDecoderLoRAAdapterGPU
	loraGen       uint64
	loraSlabPtr   uint64
	loraVRAMBytes uint64
	loraHostBytes []byte
	maxActiveRank int
	dLoRATmp      uint64
	dLoRATmpElems int

	b2tc *decB2TCState
}

func uploadRawBytesCUDA(rt *deviceRuntime, src unsafe.Pointer, numBytes int) (uint64, error) {
	if numBytes <= 0 {
		return 0, fmt.Errorf("uploadRawBytesCUDA: non-positive byte count %d", numBytes)
	}
	var ptr C.CUdeviceptr
	var errStr *C.char
	if C.eosDecUploadBytes(rt.ptr, src, C.size_t(numBytes), &ptr, &errStr) != 0 {
		return 0, cStringError(errStr)
	}
	return uint64(ptr), nil
}

func uploadLinearWeightCUDA(rt *deviceRuntime, kernels *FastKernels, w FastDecoderLinearWeight, wantRows, wantCols int) (fastDecoderWeightGPU, error) {
	if (w.Rows != 0 || w.Cols != 0) && (w.Rows != wantRows || w.Cols != wantCols) {
		return fastDecoderWeightGPU{}, fmt.Errorf("linear weight shape [%d, %d] != expected [%d, %d]", w.Rows, w.Cols, wantRows, wantCols)
	}
	format := strings.ToLower(strings.TrimSpace(w.Format))
	if format == "" {
		format = "f32"
	}
	gs := w.GroupSize
	if gs <= 0 {
		gs = 64
	}
	switch format {
	case "f32":
		want := wantRows * wantCols
		if len(w.F32) != want {
			return fastDecoderWeightGPU{}, fmt.Errorf("f32 weight len = %d, want %d*%d=%d", len(w.F32), wantRows, wantCols, want)
		}
		ptr, err := kernels.UploadF32(w.F32)
		if err != nil {
			return fastDecoderWeightGPU{}, err
		}
		return fastDecoderWeightGPU{
			rows:      wantRows,
			cols:      wantCols,
			format:    "f32",
			groupSize: gs,
			dataPtr:   ptr,
			vramBytes: uint64(want) * 4,
		}, nil
	case "q8":
		wantQ := wantRows * wantCols
		groupsPerRow := (wantCols + gs - 1) / gs
		wantScales := wantRows * groupsPerRow
		if len(w.Q8) != wantQ {
			return fastDecoderWeightGPU{}, fmt.Errorf("q8 weight len = %d, want %d", len(w.Q8), wantQ)
		}
		if len(w.Scales) != wantScales {
			return fastDecoderWeightGPU{}, fmt.Errorf("q8 scales len = %d, want %d", len(w.Scales), wantScales)
		}
		dataPtr, err := uploadRawBytesCUDA(rt, unsafe.Pointer(&w.Q8[0]), len(w.Q8))
		if err != nil {
			return fastDecoderWeightGPU{}, err
		}
		scalesPtr, err := kernels.UploadF32(w.Scales)
		if err != nil {
			kernels.Free(dataPtr)
			return fastDecoderWeightGPU{}, err
		}
		return fastDecoderWeightGPU{
			rows:      wantRows,
			cols:      wantCols,
			format:    "q8",
			groupSize: gs,
			dataPtr:   dataPtr,
			scalesPtr: scalesPtr,
			vramBytes: uint64(len(w.Q8)) + uint64(len(w.Scales))*4,
		}, nil
	case "q4":
		bytesPerRow := (wantCols + 1) / 2
		wantQ := wantRows * bytesPerRow
		groupsPerRow := (wantCols + gs - 1) / gs
		wantScales := wantRows * groupsPerRow
		if len(w.Q4) != wantQ {
			return fastDecoderWeightGPU{}, fmt.Errorf("q4 weight len = %d, want %d", len(w.Q4), wantQ)
		}
		if len(w.Scales) != wantScales {
			return fastDecoderWeightGPU{}, fmt.Errorf("q4 scales len = %d, want %d", len(w.Scales), wantScales)
		}
		dataPtr, err := uploadRawBytesCUDA(rt, unsafe.Pointer(&w.Q4[0]), len(w.Q4))
		if err != nil {
			return fastDecoderWeightGPU{}, err
		}
		scalesPtr, err := kernels.UploadF32(w.Scales)
		if err != nil {
			kernels.Free(dataPtr)
			return fastDecoderWeightGPU{}, err
		}
		return fastDecoderWeightGPU{
			rows:      wantRows,
			cols:      wantCols,
			format:    "q4",
			groupSize: gs,
			dataPtr:   dataPtr,
			scalesPtr: scalesPtr,
			vramBytes: uint64(len(w.Q4)) + uint64(len(w.Scales))*4,
		}, nil
	default:
		return fastDecoderWeightGPU{}, fmt.Errorf("unsupported linear weight format %q", w.Format)
	}
}

func isEmptyLinearWeight(w FastDecoderLinearWeight) bool {
	return w.Rows == 0 && w.Cols == 0 && len(w.F32) == 0 && len(w.Q8) == 0 && len(w.Q4) == 0
}

// NewFastDecoderCUDA uploads decoder weights to GPU and compiles inference kernels.
// embedTokens and/or lmHead may be empty when running in embedding-input mode via
// ForwardEmbeddings.
func NewFastDecoderCUDA(
	cfg FastDecoderConfig,
	embedTokens FastDecoderLinearWeight,
	layers []FastDecoderLayerWeights,
	finalNorm []float32,
	lmHead FastDecoderLinearWeight,
) (*FastDecoderCUDA, error) {
	hasEmbed := !isEmptyLinearWeight(embedTokens)
	hasLMHead := !isEmptyLinearWeight(lmHead)
	if cfg.HiddenSize <= 0 || cfg.IntermediateSize <= 0 || cfg.NumHiddenLayers <= 0 || cfg.NumAttentionHeads <= 0 {
		return nil, fmt.Errorf("invalid FastDecoderConfig dimensions")
	}
	if (hasEmbed || hasLMHead) && cfg.VocabSize <= 0 {
		return nil, fmt.Errorf("invalid FastDecoderConfig VocabSize=%d", cfg.VocabSize)
	}
	if cfg.TieWordEmbeddings && !hasEmbed {
		return nil, fmt.Errorf("TieWordEmbeddings requires non-empty embedTokens")
	}
	if cfg.NumKeyValueHeads <= 0 {
		cfg.NumKeyValueHeads = cfg.NumAttentionHeads
	}
	if cfg.NumAttentionHeads%cfg.NumKeyValueHeads != 0 {
		return nil, fmt.Errorf("FastDecoderCUDA requires NumAttentionHeads (%d) divisible by NumKeyValueHeads (%d)", cfg.NumAttentionHeads, cfg.NumKeyValueHeads)
	}
	if cfg.HeadDim <= 0 {
		cfg.HeadDim = cfg.HiddenSize / cfg.NumAttentionHeads
	}
	if cfg.HeadDim <= 0 || cfg.HeadDim > 512 || cfg.HeadDim%2 != 0 {
		return nil, fmt.Errorf("FastDecoderCUDA requires even HeadDim in [2, 512], got %d", cfg.HeadDim)
	}
	if cfg.NumAttentionHeads > math.MaxInt32/cfg.HeadDim {
		return nil, fmt.Errorf("FastDecoderCUDA qDim overflows int32 (%d * %d)", cfg.NumAttentionHeads, cfg.HeadDim)
	}
	if cfg.MaxPositionEmbeddings <= 0 {
		cfg.MaxPositionEmbeddings = 2048
	}
	if cfg.RMSNormEps <= 0 {
		cfg.RMSNormEps = 1e-6
	}
	if cfg.RopeTheta <= 0 {
		cfg.RopeTheta = 10000.0
	}
	if len(layers) != cfg.NumHiddenLayers {
		return nil, fmt.Errorf("layers len = %d, want %d", len(layers), cfg.NumHiddenLayers)
	}
	// Both packed projections and the FP32 bias pass read one value per
	// output row. Validate direct callers before allocating device memory.
	qDim, kvDim := cfg.NumAttentionHeads*cfg.HeadDim, cfg.NumKeyValueHeads*cfg.HeadDim
	for i := range layers {
		l := &layers[i]
		for _, b := range [...]struct {
			name string
			data []float32
			rows int
		}{
			{"Q", l.QBias, qDim}, {"K", l.KBias, kvDim},
			{"V", l.VBias, kvDim}, {"O", l.OBias, cfg.HiddenSize},
		} {
			if n := len(b.data); n != 0 && n < b.rows {
				return nil, fmt.Errorf("layer %d: %s bias has %d values, want at least %d", i, b.name, n, b.rows)
			}
		}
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
	mod, err := compileFastCustomModule(rt, decoderInferKernelSource, decInferKernelNames)
	if err != nil {
		kernels.Close()
		lt.Close()
		rt.close()
		return nil, err
	}

	d := &FastDecoderCUDA{
		cfg:       cfg,
		qDim:      qDim,
		kvDim:     kvDim,
		rt:        rt,
		lt:        lt,
		kernels:   kernels,
		mod:       mod,
		layers:    make([]fastDecoderLayerGPU, cfg.NumHiddenLayers),
		tokI32Buf: make([]int32, 1),
	}

	cleanupOnErr := func(err error) (*FastDecoderCUDA, error) {
		d.Close()
		return nil, err
	}

	if hasEmbed {
		d.embedTokens, err = uploadLinearWeightCUDA(rt, kernels, embedTokens, cfg.VocabSize, cfg.HiddenSize)
		if err != nil {
			return cleanupOnErr(err)
		}
		d.weightVRAMBytes += d.embedTokens.vramBytes
	}

	if cfg.TieWordEmbeddings || (!hasLMHead && hasEmbed) {
		d.lmHead = d.embedTokens
		d.tiedHead = true
	} else if hasLMHead {
		d.lmHead, err = uploadLinearWeightCUDA(rt, kernels, lmHead, cfg.VocabSize, cfg.HiddenSize)
		if err != nil {
			return cleanupOnErr(err)
		}
		d.weightVRAMBytes += d.lmHead.vramBytes
	}

	uploadOpt := func(data []float32) (uint64, error) {
		if len(data) == 0 {
			return 0, nil
		}
		ptr, err := kernels.UploadF32(data)
		if err == nil {
			d.weightVRAMBytes += uint64(len(data)) * 4
		}
		return ptr, err
	}

	// Standalone CUDA RMSNorm treats a missing scale as ones. Fused
	// residual and Kuda kernels require a readable scale vector. Keep
	// Q/K norms optional because nil there disables normalization.
	var ones []float32
	uploadNorm := func(data []float32) (uint64, error) {
		if len(data) == 0 {
			if ones == nil {
				ones = make([]float32, cfg.HiddenSize)
				for i := range ones {
					ones[i] = 1
				}
			}
			data = ones
		}
		if len(data) < cfg.HiddenSize {
			return 0, fmt.Errorf("RMSNorm weight has %d values, want at least %d", len(data), cfg.HiddenSize)
		}
		return uploadOpt(data)
	}
	d.finalNormW, err = uploadNorm(finalNorm)
	if err != nil {
		return cleanupOnErr(err)
	}

	var layerQ4, layerQ8 bool
	trackLayerWeight := func(gw fastDecoderWeightGPU) {
		layerQ4 = layerQ4 || gw.format == "q4"
		layerQ8 = layerQ8 || gw.format == "q8"
		d.weightVRAMBytes += gw.vramBytes
		if gw.format != "f32" {
			elems := gw.rows * gw.cols
			if elems > d.maxQuantLayerElems {
				d.maxQuantLayerElems = elems
			}
		}
	}

	for i, lw := range layers {
		gl := &d.layers[i]
		if gl.norm1W, err = uploadNorm(lw.InputLayernorm); err != nil {
			return cleanupOnErr(err)
		}
		if gl.wq, err = uploadLinearWeightCUDA(rt, kernels, lw.QProj, d.qDim, cfg.HiddenSize); err != nil {
			return cleanupOnErr(err)
		}
		trackLayerWeight(gl.wq)
		if gl.bq, err = uploadOpt(lw.QBias); err != nil {
			return cleanupOnErr(err)
		}
		if gl.wk, err = uploadLinearWeightCUDA(rt, kernels, lw.KProj, d.kvDim, cfg.HiddenSize); err != nil {
			return cleanupOnErr(err)
		}
		trackLayerWeight(gl.wk)
		if gl.bk, err = uploadOpt(lw.KBias); err != nil {
			return cleanupOnErr(err)
		}
		if gl.wv, err = uploadLinearWeightCUDA(rt, kernels, lw.VProj, d.kvDim, cfg.HiddenSize); err != nil {
			return cleanupOnErr(err)
		}
		trackLayerWeight(gl.wv)
		if gl.bv, err = uploadOpt(lw.VBias); err != nil {
			return cleanupOnErr(err)
		}
		if gl.wo, err = uploadLinearWeightCUDA(rt, kernels, lw.OProj, cfg.HiddenSize, d.qDim); err != nil {
			return cleanupOnErr(err)
		}
		trackLayerWeight(gl.wo)
		if gl.bo, err = uploadOpt(lw.OBias); err != nil {
			return cleanupOnErr(err)
		}
		if (len(lw.QNorm) > 0 && len(lw.QNorm) < cfg.HeadDim) || (len(lw.KNorm) > 0 && len(lw.KNorm) < cfg.HeadDim) {
			return cleanupOnErr(fmt.Errorf("layer %d: Q/K norm weights shorter than head dimension %d", i, cfg.HeadDim))
		}
		if gl.qNorm, err = uploadOpt(lw.QNorm); err != nil {
			return cleanupOnErr(err)
		}
		if gl.kNorm, err = uploadOpt(lw.KNorm); err != nil {
			return cleanupOnErr(err)
		}
		if gl.norm2W, err = uploadNorm(lw.PostAttentionLayernorm); err != nil {
			return cleanupOnErr(err)
		}
		if gl.wGate, err = uploadLinearWeightCUDA(rt, kernels, lw.GateProj, cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return cleanupOnErr(err)
		}
		trackLayerWeight(gl.wGate)
		if gl.wUp, err = uploadLinearWeightCUDA(rt, kernels, lw.UpProj, cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return cleanupOnErr(err)
		}
		trackLayerWeight(gl.wUp)
		if gl.wDown, err = uploadLinearWeightCUDA(rt, kernels, lw.DownProj, cfg.HiddenSize, cfg.IntermediateSize); err != nil {
			return cleanupOnErr(err)
		}
		trackLayerWeight(gl.wDown)
	}

	initRopeMax := cfg.MaxPositionEmbeddings
	if initRopeMax < 256 {
		initRopeMax = 256
	}
	if err := d.ensureRoPETables(initRopeMax); err != nil {
		return cleanupOnErr(err)
	}
	if err := d.ensureScratch(64); err != nil {
		return cleanupOnErr(err)
	}
	if d.dLastNorm, err = kernels.AllocF32(cfg.HiddenSize); err != nil {
		return cleanupOnErr(err)
	}
	qxCap := max(cfg.HiddenSize, max(d.qDim, cfg.IntermediateSize))
	qxCap = (qxCap + 63) &^ 63
	if d.dQXE, err = kernels.AllocF32((qxCap/2 + 3) / 4); err != nil {
		return cleanupOnErr(err)
	}
	if d.dQXO, err = kernels.AllocF32((qxCap/2 + 3) / 4); err != nil {
		return cleanupOnErr(err)
	}
	if d.dQX8, err = kernels.AllocF32((qxCap + 3) / 4); err != nil {
		return cleanupOnErr(err)
	}
	if d.dQXS, err = kernels.AllocF32(qxCap / 64); err != nil {
		return cleanupOnErr(err)
	}
	if d.dQXSum, err = kernels.AllocF32(qxCap / 32); err != nil {
		return cleanupOnErr(err)
	}
	d.dQXCap = qxCap
	d.q8DP4AWeights = d.supportsQ8DP4A()
	d.mixedPrefill = layerQ4 && layerQ8
	if err := d.loadKudaDecoder(); err != nil {
		return cleanupOnErr(err)
	}
	if d.kudaTQBalanced && cfg.kudaHeads() {
		for i, lw := range layers {
			gain := tqPairGains(lw.QNorm, lw.KNorm, cfg.HeadDim)
			if d.layers[i].tqGain, err = uploadOpt(gain); err != nil {
				return cleanupOnErr(err)
			}
		}
	}
	return d, nil
}

// WeightVRAMBytes returns the total GPU VRAM bytes allocated for model weights.
func (d *FastDecoderCUDA) WeightVRAMBytes() uint64 {
	if d == nil {
		return 0
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return 0
	}
	return d.weightVRAMBytes
}

// Close releases all GPU weights, scratch buffers, kernels, and CUDA context references.
func (d *FastDecoderCUDA) Close() {
	if d == nil {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return
	}
	d.closed = true

	free := func(p *uint64) {
		if *p != 0 && d.kernels != nil {
			d.kernels.Free(*p)
			*p = 0
		}
	}
	freeWeight := func(w *fastDecoderWeightGPU) {
		free(&w.dataPtr)
		free(&w.scalesPtr)
	}
	for i := range d.layers {
		gl := &d.layers[i]
		free(&gl.norm1W)
		freeWeight(&gl.wq)
		free(&gl.bq)
		freeWeight(&gl.wk)
		free(&gl.bk)
		freeWeight(&gl.wv)
		free(&gl.bv)
		freeWeight(&gl.wo)
		free(&gl.bo)
		free(&gl.qNorm)
		free(&gl.kNorm)
		free(&gl.tqGain)
		free(&gl.norm2W)
		freeWeight(&gl.wGate)
		freeWeight(&gl.wUp)
		freeWeight(&gl.wDown)
	}
	if !d.tiedHead {
		freeWeight(&d.lmHead)
	} else {
		d.lmHead = fastDecoderWeightGPU{}
	}
	freeWeight(&d.embedTokens)
	free(&d.finalNormW)
	free(&d.cosTable)
	free(&d.sinTable)
	d.freeScratchLocked()
	d.freeActiveLoRALocked()
	d.closeB2TCLocked()
	free(&d.dLoRATmp)
	d.dLoRATmpElems = 0
	free(&d.dWScratch)
	d.dWScratchElems = 0
	free(&d.dLastNorm)
	free(&d.dLogits)
	free(&d.dPos)
	free(&d.dQXE)
	free(&d.dQXO)
	free(&d.dQX8)
	free(&d.dQXS)
	free(&d.dQXSum)
	d.dQXCap = 0

	if d.rt != nil {
		C.eosDecHostFree(d.rt.ptr, d.hEmbeds)
		C.eosDecHostFree(d.rt.ptr, d.hPos)
		C.eosDecHostFree(d.rt.ptr, d.hLogits)
		C.eosDecHostFree(d.rt.ptr, d.hHidden)
	}
	d.hEmbeds, d.hEmbedsBytes = nil, 0
	d.hPos = nil
	d.hLogits, d.hLogitsBytes = nil, 0
	d.hHidden, d.hHiddenBytes = nil, 0

	d.kudaQ4.Close()
	d.kudaQ4 = nil
	d.kudaRows.Close()
	d.kudaRows = nil
	d.kudaTQ.Close()
	d.kudaTQ = nil
	d.kudaTC.Close()
	d.kudaTC = nil
	d.kudaQ8.Close()
	d.kudaQ8 = nil
	d.kudaAttn.Close()
	d.kudaAttn = nil
	d.kudaOps.Close()
	d.kudaOps = nil
	if d.mod != nil {
		d.mod.Close()
		d.mod = nil
	}
	if d.kernels != nil {
		d.kernels.Close()
		d.kernels = nil
	}
	if d.lt != nil {
		d.lt.Close()
		d.lt = nil
	}
	if d.rt != nil {
		d.rt.close()
		d.rt = nil
	}
}

func (d *FastDecoderCUDA) freeScratchLocked() {
	free := func(p *uint64) {
		if *p != 0 && d.kernels != nil {
			d.kernels.Free(*p)
			*p = 0
		}
	}
	free(&d.dTokens)
	free(&d.dX)
	free(&d.dXNorm)
	free(&d.dQ)
	free(&d.dQRot)
	free(&d.dQQJL)
	free(&d.dK)
	free(&d.dV)
	free(&d.dAttnOut)
	free(&d.dOOut)
	free(&d.dGate)
	free(&d.dUp)
	free(&d.dDown)
	d.scratchCap = 0
}

func (d *FastDecoderCUDA) ensureScratch(tokens int) error {
	if tokens <= d.scratchCap {
		return nil
	}
	d.freeScratchLocked()
	capTok := tokens
	if capTok < 64 {
		capTok = 64
	}
	hidden := d.cfg.HiddenSize
	inter := d.cfg.IntermediateSize
	var err error
	if d.dTokens, err = d.kernels.AllocI32(capTok); err != nil {
		return err
	}
	if d.dX, err = d.kernels.AllocF32(capTok * hidden); err != nil {
		return err
	}
	if d.dXNorm, err = d.kernels.AllocF32(capTok * hidden); err != nil {
		return err
	}
	if d.dQ, err = d.kernels.AllocF32(capTok * d.qDim); err != nil {
		return err
	}
	if d.dQRot, err = d.kernels.AllocF32(capTok * d.qDim); err != nil {
		return err
	}
	if d.dQQJL, err = d.kernels.AllocF32(capTok * d.qDim); err != nil {
		return err
	}
	if d.dK, err = d.kernels.AllocF32(capTok * d.kvDim); err != nil {
		return err
	}
	if d.dV, err = d.kernels.AllocF32(capTok * d.kvDim); err != nil {
		return err
	}
	if d.dAttnOut, err = d.kernels.AllocF32(capTok * d.qDim); err != nil {
		return err
	}
	if d.dOOut, err = d.kernels.AllocF32(capTok * hidden); err != nil {
		return err
	}
	if d.dGate, err = d.kernels.AllocF32(capTok * inter); err != nil {
		return err
	}
	if d.dUp, err = d.kernels.AllocF32(capTok * inter); err != nil {
		return err
	}
	if d.dDown, err = d.kernels.AllocF32(capTok * hidden); err != nil {
		return err
	}
	d.scratchCap = capTok
	return nil
}

func (d *FastDecoderCUDA) ensureRoPETables(needPositions int) error {
	if needPositions <= d.ropeMax && d.cosTable != 0 && d.sinTable != 0 {
		return nil
	}
	newMax := needPositions
	if d.ropeMax > 0 && newMax < d.ropeMax*2 {
		newMax = d.ropeMax * 2
	}
	half := d.cfg.HeadDim / 2
	invFreq := make([]float64, half)
	for i := 0; i < half; i++ {
		invFreq[i] = 1.0 / math.Pow(d.cfg.RopeTheta, float64(2*i)/float64(d.cfg.HeadDim))
	}
	cosHost := make([]float32, newMax*half)
	sinHost := make([]float32, newMax*half)
	for pos := 0; pos < newMax; pos++ {
		base := pos * half
		for i := 0; i < half; i++ {
			angle := float64(pos) * invFreq[i]
			cosHost[base+i] = float32(math.Cos(angle))
			sinHost[base+i] = float32(math.Sin(angle))
		}
	}
	cosPtr, err := d.kernels.UploadF32(cosHost)
	if err != nil {
		return err
	}
	sinPtr, err := d.kernels.UploadF32(sinHost)
	if err != nil {
		d.kernels.Free(cosPtr)
		return err
	}
	if d.cosTable != 0 {
		d.kernels.Free(d.cosTable)
	}
	if d.sinTable != 0 {
		d.kernels.Free(d.sinTable)
	}
	d.cosTable = cosPtr
	d.sinTable = sinPtr
	d.ropeMax = newMax
	return nil
}

// NewKVCache allocates a GPU-resident dense KV cache sized to the logical depth of the decoder.
func (d *FastDecoderCUDA) NewKVCache(maxSeqLen int) (*FastDecoderKVCache, error) {
	return d.newKVCache(maxSeqLen, true)
}

// A compressed cache needs the same geometry and ownership as a dense
// cache. Do not reserve two temporary FP32 slabs while allocating it.
func (d *FastDecoderCUDA) newTurboQuantKVCache(maxSeqLen, bits int, seed int64, windows []int) (*FastDecoderKVCache, error) {
	c, err := d.newKVCache(maxSeqLen, false)
	if err != nil {
		return nil, err
	}
	if err := c.EnableTurboQuant(bits, seed, windows); err != nil {
		c.Close()
		return nil, err
	}
	return c, nil
}

func (d *FastDecoderCUDA) newKVCache(maxSeqLen int, dense bool) (*FastDecoderKVCache, error) {
	if d == nil {
		return nil, fmt.Errorf("nil FastDecoderCUDA")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return nil, fmt.Errorf("FastDecoderCUDA is closed")
	}
	if maxSeqLen <= 0 {
		maxSeqLen = d.cfg.MaxPositionEmbeddings
	}
	logical := d.cfg.LogicalLayers()
	c := &FastDecoderKVCache{
		parent:        d,
		kernels:       d.kernels,
		logicalLayers: logical,
		numKVHeads:    d.cfg.NumKeyValueHeads,
		headDim:       d.cfg.HeadDim,
		maxSeqLen:     maxSeqLen,
		kvDim:         d.kvDim,
		seqLens:       make([]int, logical),
	}
	if !dense {
		return c, nil
	}
	totalElems := logical * maxSeqLen * d.kvDim
	var err error
	c.kCache, err = d.kernels.AllocF32(totalElems)
	if err != nil {
		return nil, fmt.Errorf("alloc GPU kCache (%d floats): %w", totalElems, err)
	}
	c.vCache, err = d.kernels.AllocF32(totalElems)
	if err != nil {
		d.kernels.Free(c.kCache)
		return nil, fmt.Errorf("alloc GPU vCache (%d floats): %w", totalElems, err)
	}
	return c, nil
}

// The weight layout is fixed for the decoder lifetime. Use the same test
// for prefill precision and graph decode, even with repeated logical layers.
func (d *FastDecoderCUDA) supportsQ8DP4A() bool {
	hidden, inter := d.cfg.HiddenSize, d.cfg.IntermediateSize
	if d.dQXCap == 0 || hidden < 1024 || d.qDim < 1024 || d.kvDim < 1024 || inter < 1024 ||
		(hidden|d.qDim|inter)&63 != 0 || len(d.layers) == 0 {
		return false
	}
	for i := range d.layers {
		gl := &d.layers[i]
		for _, w := range [...]*fastDecoderWeightGPU{&gl.wq, &gl.wk, &gl.wv, &gl.wo, &gl.wGate, &gl.wUp, &gl.wDown} {
			if w.format != "q8" || w.groupSize != 64 || w.dataPtr&15 != 0 {
				return false
			}
		}
	}
	return true
}

func (d *FastDecoderCUDA) ensureDWScratch(elems int) error {
	if elems <= d.dWScratchElems && d.dWScratch != 0 {
		return nil
	}
	if d.dWScratch != 0 && d.kernels != nil {
		d.kernels.Free(d.dWScratch)
		d.dWScratch = 0
		d.dWScratchElems = 0
	}
	alloc := d.kernels.AllocF32
	if d.dwScratchAlloc != nil {
		alloc = d.dwScratchAlloc
	}
	ptr, err := alloc(elems)
	if err != nil {
		return err
	}
	d.dWScratch = ptr
	d.dWScratchElems = elems
	return nil
}

func (d *FastDecoderCUDA) linearProject(stream uintptr, x uint64, w fastDecoderWeightGPU, bias, out uint64, t, outDim, inDim int) error {
	if w.rows != outDim || w.cols != inDim {
		return fmt.Errorf("linearProject dim mismatch: weight [%d, %d], want [%d, %d]", w.rows, w.cols, outDim, inDim)
	}
	if t == 1 {
		if d.canKudaQ4FP32(w, x, bias, out) {
			entry := kdMV
			if w.rows < 1024 {
				entry = kdQ4Narrow
			}
			return d.launchKuda(stream, d.kudaQ4, entry, uint32((w.rows+3)/4), 128, []fastTypedArg{
				fastPtrArg(w.dataPtr), fastPtrArg(w.scalesPtr), fastPtrArg(x), fastPtrArg(bias),
				fastPtrArg(out), fastIntArg(w.rows), fastIntArg(w.cols),
			})
		}
		if d.kudaRows != nil && !d.canKudaQ4(w, x, bias, out) && !d.canKudaQ8(w, x) {
			return d.kudaProject(stream, x, w, bias, out, t)
		}
		gx := uint32((outDim + 3) / 4)
		switch w.format {
		case "f32":
			return d.mod.LaunchTyped1D(stream, int(dikGemvF32), gx, 128, []fastTypedArg{
				fastPtrArg(w.dataPtr),
				fastPtrArg(x),
				fastPtrArg(bias),
				fastPtrArg(out),
				fastIntArg(outDim),
				fastIntArg(inDim),
			})
		case "q8":
			if outDim >= 1024 && (inDim&15) == 0 && w.groupSize >= 16 && (w.groupSize&(w.groupSize-1)) == 0 &&
				(w.dataPtr&15) == 0 && (x&15) == 0 {
				gx2 := uint32((outDim + 7) / 8)
				return d.launchQ8(stream, dikGemvQ8TwoRow, gx2, 128, w.groupSize == 64 && inDim%64 == 0, []fastTypedArg{
					fastPtrArg(w.dataPtr),
					fastPtrArg(w.scalesPtr),
					fastPtrArg(x),
					fastPtrArg(bias),
					fastPtrArg(out),
					fastIntArg(outDim),
					fastIntArg(inDim),
					fastIntArg(w.groupSize),
				})
			}
			return d.launchQ8(stream, dikGemvQ8, gx, 128, w.groupSize == 64 && inDim%64 == 0 && (w.dataPtr|x)&15 == 0, []fastTypedArg{
				fastPtrArg(w.dataPtr),
				fastPtrArg(w.scalesPtr),
				fastPtrArg(x),
				fastPtrArg(bias),
				fastPtrArg(out),
				fastIntArg(outDim),
				fastIntArg(inDim),
				fastIntArg(w.groupSize),
			})
		case "q4":
			if d.canKudaQ4(w, x, bias, out) {
				return d.kudaMatvec(stream, w, x, out)
			}
			if outDim >= 1024 && (inDim&15) == 0 && w.groupSize >= 16 && (w.groupSize&(w.groupSize-1)) == 0 &&
				(w.dataPtr&3) == 0 && (x&15) == 0 {
				gx2 := uint32((outDim + 7) / 8)
				return d.mod.LaunchTyped1D(stream, int(dikGemvQ4TwoRow), gx2, 128, []fastTypedArg{
					fastPtrArg(w.dataPtr),
					fastPtrArg(w.scalesPtr),
					fastPtrArg(x),
					fastPtrArg(bias),
					fastPtrArg(out),
					fastIntArg(outDim),
					fastIntArg(inDim),
					fastIntArg(w.groupSize),
				})
			}
			return d.mod.LaunchTyped1D(stream, int(dikGemvQ4), gx, 128, []fastTypedArg{
				fastPtrArg(w.dataPtr),
				fastPtrArg(w.scalesPtr),
				fastPtrArg(x),
				fastPtrArg(bias),
				fastPtrArg(out),
				fastIntArg(outDim),
				fastIntArg(inDim),
				fastIntArg(w.groupSize),
			})
		default:
			return fmt.Errorf("unsupported weight format %q", w.format)
		}
	}

	if handled, err := d.tryTCPrefill(stream, x, w, bias, out, t, outDim, inDim); handled {
		return err
	}

	if d.kudaRows != nil {
		if d.canExpandPrefill(w, t) {
			return d.projectExpandedPrefill(stream, x, w, bias, out, t)
		}
		return d.kudaProject(stream, x, w, bias, out, t)
	}
	wF32Ptr := w.dataPtr
	if w.format != "f32" {
		needElems := outDim * inDim
		allocElems := needElems
		if d.maxQuantLayerElems > allocElems {
			allocElems = d.maxQuantLayerElems
		}
		if err := d.ensureDWScratch(allocElems); err != nil {
			return err
		}
		gx := uint32((needElems + 255) / 256)
		var dequantKind decInferKernelKind
		switch w.format {
		case "q8":
			dequantKind = dikDequantQ8F32
		case "q4":
			dequantKind = dikDequantQ4F32
		default:
			return fmt.Errorf("unsupported weight format %q", w.format)
		}
		if err := d.mod.LaunchTyped1D(stream, int(dequantKind), gx, 256, []fastTypedArg{
			fastPtrArg(w.dataPtr),
			fastPtrArg(w.scalesPtr),
			fastPtrArg(d.dWScratch),
			fastIntArg(outDim),
			fastIntArg(inDim),
			fastIntArg(w.groupSize),
		}); err != nil {
			return err
		}
		wF32Ptr = d.dWScratch
	}

	if err := d.lt.MatMulF32Pedantic(stream, x, wF32Ptr, out, t, outDim, inDim, false, true, 1.0, 0.0); err != nil {
		return err
	}
	if bias != 0 {
		total := t * outDim
		gx := uint32((total + 255) / 256)
		return d.mod.LaunchTyped1D(stream, int(dikAddBiasF32), gx, 256, []fastTypedArg{
			fastPtrArg(out),
			fastPtrArg(bias),
			fastIntArg(t),
			fastIntArg(outDim),
		})
	}
	return nil
}

// SetLogitRowRange restricts LM-head projection and logit downloads to the
// contiguous row slice [start, start+count). Passing count <= 0 resets to
// the full vocabulary [0, VocabSize).
func (d *FastDecoderCUDA) SetLogitRowRange(start, count int) error {
	if d == nil {
		return fmt.Errorf("nil FastDecoderCUDA")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return fmt.Errorf("FastDecoderCUDA is closed")
	}
	if count <= 0 {
		start, count = 0, 0
	} else {
		if start < 0 || start+count > d.cfg.VocabSize {
			return fmt.Errorf("logit row range [%d, %d) out of vocab [0, %d)", start, start+count, d.cfg.VocabSize)
		}
		if start == 0 && count == d.cfg.VocabSize {
			count = 0
		}
	}
	if d.logitRowStart != start || d.logitRowCount != count {
		d.logitRowStart = start
		d.logitRowCount = count
		d.logitRangeGen++
	}
	return nil
}

func (d *FastDecoderCUDA) activeLMHeadLocked() (fastDecoderWeightGPU, int) {
	if d.logitRowCount <= 0 {
		return d.lmHead, d.cfg.VocabSize
	}
	w := d.lmHead
	w.rows = d.logitRowCount
	rowStart := uint64(d.logitRowStart)
	switch w.format {
	case "f32":
		w.dataPtr += rowStart * uint64(w.cols) * 4
	case "q8":
		groupsPerRow := uint64((w.cols + w.groupSize - 1) / w.groupSize)
		w.dataPtr += rowStart * uint64(w.cols)
		w.scalesPtr += rowStart * groupsPerRow * 4
	case "q4":
		bytesPerRow := uint64((w.cols + 1) / 2)
		groupsPerRow := uint64((w.cols + w.groupSize - 1) / w.groupSize)
		w.dataPtr += rowStart * bytesPerRow
		w.scalesPtr += rowStart * groupsPerRow * 4
	}
	return w, d.logitRowCount
}

// Forward runs batched prefill or single-token decode on GPU and returns the
// next-token logits [VocabSize] (or the configured logit row slice) for the
// last token in tokens.
func (d *FastDecoderCUDA) Forward(tokens []int32, cache *FastDecoderKVCache) ([]float32, error) {
	return d.forward(tokens, cache, true, nil)
}

// ForwardInto runs batched prefill or single-token decode on GPU and writes the
// next-token logits into dst (reusing its backing array when cap(dst) suffices).
func (d *FastDecoderCUDA) ForwardInto(tokens []int32, cache *FastDecoderKVCache, dst []float32) ([]float32, error) {
	return d.forward(tokens, cache, true, dst)
}

// ForwardLastHidden returns the final RMS-normalized hidden state of the last
// token without projecting it through the LM head.
func (d *FastDecoderCUDA) ForwardLastHidden(tokens []int32, cache *FastDecoderKVCache) ([]float32, error) {
	return d.forward(tokens, cache, false, nil)
}

// ForwardEmbeddings runs batched prefill or single-step decode directly from
// input embeddings [T * HiddenSize], returning the post-final-RMSNorm hidden
// state [HiddenSize] and, when computeLogits is true, the LM head logits.
func (d *FastDecoderCUDA) ForwardEmbeddings(embeds []float32, cache *FastDecoderKVCache, computeLogits bool) (logits []float32, lastHidden []float32, err error) {
	return d.forwardCore(nil, embeds, cache, computeLogits, true, nil)
}

func (a *fastDecoderCUDAAdapter) ForwardLastHidden(tokens []int32, cache backend.FastDecoderKVCache) ([]float32, error) {
	c, ok := cache.(*FastDecoderKVCache)
	if !ok || c == nil {
		return nil, fmt.Errorf("invalid CUDA decoder KV cache type %T", cache)
	}
	return a.inner.ForwardLastHidden(tokens, c)
}

func (d *FastDecoderCUDA) forward(tokens []int32, cache *FastDecoderKVCache, computeLogits bool, dst []float32) ([]float32, error) {
	logits, lastHidden, err := d.forwardCore(tokens, nil, cache, computeLogits, false, dst)
	if err != nil {
		return nil, err
	}
	if computeLogits {
		return logits, nil
	}
	return lastHidden, nil
}

func (d *FastDecoderCUDA) forwardCore(tokens []int32, embeds []float32, cache *FastDecoderKVCache, computeLogits bool, wantHidden bool, dst []float32) ([]float32, []float32, error) {
	if d == nil {
		return nil, nil, fmt.Errorf("nil FastDecoderCUDA")
	}
	useEmbedInput := embeds != nil
	if !useEmbedInput && len(tokens) == 0 {
		return nil, nil, fmt.Errorf("Forward requires at least one token")
	}
	if useEmbedInput && len(embeds) == 0 {
		return nil, nil, fmt.Errorf("ForwardEmbeddings requires non-empty embeddings")
	}
	if cache == nil {
		return nil, nil, fmt.Errorf("Forward requires non-nil FastDecoderKVCache")
	}

	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return nil, nil, fmt.Errorf("FastDecoderCUDA is closed")
	}
	if !useEmbedInput && d.embedTokens.dataPtr == 0 {
		return nil, nil, fmt.Errorf("FastDecoderCUDA has no embed_tokens weights; use ForwardEmbeddings")
	}
	if computeLogits && d.lmHead.dataPtr == 0 {
		return nil, nil, fmt.Errorf("FastDecoderCUDA has no lm_head weights")
	}

	cache.mu.Lock()
	defer cache.mu.Unlock()
	// Graphs and TurboQuant modules capture pointers owned by the decoder
	// that created this cache. Reject caches from another decoder.
	if cache.parent != d {
		if cache.tqEnabled {
			return nil, nil, fmt.Errorf("TurboQuant KV cache belongs to another decoder")
		}
		return nil, nil, fmt.Errorf("KV cache belongs to another decoder")
	}
	if (!cache.tqEnabled && (cache.kCache == 0 || cache.vCache == 0)) || (cache.tqEnabled && cache.tqKMSE == 0) {
		return nil, nil, fmt.Errorf("FastDecoderKVCache is closed")
	}
	logical := d.cfg.LogicalLayers()
	if cache.tqIncomplete {
		return nil, nil, fmt.Errorf("mixed4 KV write failed, call Reset before reuse")
	}
	if cache.logicalLayers != logical || cache.numKVHeads != d.cfg.NumKeyValueHeads || cache.headDim != d.cfg.HeadDim {
		return nil, nil, fmt.Errorf("FastDecoderKVCache geometry mismatch")
	}

	hidden := d.cfg.HiddenSize
	var T int
	if useEmbedInput {
		if len(embeds)%hidden != 0 {
			return nil, nil, fmt.Errorf("ForwardEmbeddings len=%d not divisible by HiddenSize=%d", len(embeds), hidden)
		}
		T = len(embeds) / hidden
	} else {
		T = len(tokens)
	}
	startPos := cache.seqLens[0]
	for l := 1; l < logical; l++ {
		if cache.seqLens[l] != startPos {
			return nil, nil, fmt.Errorf("FastDecoderKVCache layer %d seqLen=%d != layer 0 seqLen=%d", l, cache.seqLens[l], startPos)
		}
	}
	if cache.maxSeqLen > 0 && startPos+T > cache.maxSeqLen {
		return nil, nil, fmt.Errorf("FastDecoderKVCache exceeded max_seq_len %d (pos=%d + %d)", cache.maxSeqLen, startPos, T)
	}
	if !useEmbedInput {
		for i, tok := range tokens {
			if tok < 0 || int(tok) >= d.cfg.VocabSize {
				return nil, nil, fmt.Errorf("token[%d]=%d out of vocab range [0, %d)", i, tok, d.cfg.VocabSize)
			}
		}
	}

	if err := d.ensureScratch(T); err != nil {
		return nil, nil, err
	}
	prevTQ := d.prefillTQEnabled
	d.prefillTQEnabled = cache.tqEnabled
	defer func() { d.prefillTQEnabled = prevTQ }()
	ropeNeed := startPos + T
	useDecodeGraph := T == 1 && !cache.tqEnabled && d.rt != nil && d.rt.ptr != nil && d.kernels.Stream() != 0
	if useDecodeGraph && cache.maxSeqLen > ropeNeed {
		ropeNeed = cache.maxSeqLen
	}
	if err := d.ensureRoPETables(ropeNeed); err != nil {
		return nil, nil, err
	}

	if computeLogits && d.dLogits == 0 {
		var err error
		if d.dLogits, err = d.kernels.AllocF32(d.cfg.VocabSize); err != nil {
			return nil, nil, err
		}
	}

	if d.maxActiveRank > 0 {
		if err := d.ensureLoRATmp(T * d.maxActiveRank); err != nil {
			return nil, nil, err
		}
	}

	stream := d.kernels.Stream()
	cuStream := C.uintptr_t(stream)
	if useEmbedInput {
		needBytes := len(embeds) * 4
		if needBytes > d.hEmbedsBytes {
			if d.hEmbeds != nil {
				C.eosDecHostFree(d.rt.ptr, d.hEmbeds)
				d.hEmbeds = nil
				d.hEmbedsBytes = 0
			}
			allocBytes := needBytes
			if allocBytes < 64*hidden*4 {
				allocBytes = 64 * hidden * 4
			}
			var cErr *C.char
			if C.eosDecHostAlloc(d.rt.ptr, C.size_t(allocBytes), &d.hEmbeds, &cErr) != 0 {
				return nil, nil, cStringError(cErr)
			}
			d.hEmbedsBytes = allocBytes
		}
		copy(unsafe.Slice((*float32)(d.hEmbeds), len(embeds)), embeds)
		var cErr *C.char
		if C.eosDecUploadAsync(d.rt.ptr, C.CUdeviceptr(d.dX), d.hEmbeds, C.size_t(needBytes), cuStream, &cErr) != 0 {
			return nil, nil, cStringError(cErr)
		}
	} else {
		if err := d.rt.copyInt32ToBuffer(C.CUdeviceptr(d.dTokens), tokens); err != nil {
			return nil, nil, err
		}
	}

	inter := d.cfg.IntermediateSize
	eps := d.cfg.RMSNormEps
	attnScale := float32(1.0 / math.Sqrt(float64(d.cfg.HeadDim)))

	if useDecodeGraph {
		if d.dPos == 0 {
			var err error
			if d.dPos, err = d.kernels.AllocI32(1); err != nil {
				return nil, nil, err
			}
		}
		if d.hPos == nil {
			var cErr *C.char
			if C.eosDecHostAlloc(d.rt.ptr, 4, &d.hPos, &cErr) != 0 {
				return nil, nil, cStringError(cErr)
			}
		}
		*(*int32)(d.hPos) = int32(startPos)
		{
			var cErr *C.char
			if C.eosDecUploadAsync(d.rt.ptr, C.CUdeviceptr(d.dPos), d.hPos, 4, cuStream, &cErr) != 0 {
				return nil, nil, cStringError(cErr)
			}
		}
		if cache.decodeGraphExec == nil || cache.decodeGraphLoRAGen != d.loraGen ||
			cache.decodeGraphLogitRangeGen != d.logitRangeGen ||
			cache.decodeGraphScratchCap != d.scratchCap || cache.decodeGraphRoPEMax != d.ropeMax ||
			cache.decodeGraphLogits != computeLogits || cache.decodeGraphEmbedInput != useEmbedInput {
			if cache.decodeGraph != nil || cache.decodeGraphExec != nil {
				C.eosDecDestroyGraph(d.rt.ptr, cache.decodeGraph, cache.decodeGraphExec)
				cache.decodeGraph = nil
				cache.decodeGraphExec = nil
			}
			var cErr *C.char
			var g C.CUgraph
			var exec C.CUgraphExec
			enqErr, endErr := func() (error, error) {
				runtime.LockOSThread()
				defer runtime.UnlockOSThread()
				if C.eosDecBeginCapture(d.rt.ptr, cuStream, &cErr) != 0 {
					msg := C.GoString(cErr)
					C.free(unsafe.Pointer(cErr))
					return fmt.Errorf("begin decoder CUDA graph capture: %s", msg), nil
				}
				eErr := d.enqueueDenseDecodeGraphStep(stream, cache, computeLogits, useEmbedInput)
				var fErr error
				if C.eosDecEndCapture(d.rt.ptr, cuStream, &g, &exec, &cErr) != 0 {
					msg := C.GoString(cErr)
					C.free(unsafe.Pointer(cErr))
					fErr = fmt.Errorf("end decoder CUDA graph capture: %s", msg)
				}
				return eErr, fErr
			}()
			if enqErr != nil {
				if g != nil || exec != nil {
					C.eosDecDestroyGraph(d.rt.ptr, g, exec)
				}
				return nil, nil, enqErr
			}
			if endErr != nil {
				return nil, nil, endErr
			}
			cache.decodeGraph = g
			cache.decodeGraphExec = exec
			cache.decodeGraphLoRAGen = d.loraGen
			cache.decodeGraphLogitRangeGen = d.logitRangeGen
			cache.decodeGraphScratchCap = d.scratchCap
			cache.decodeGraphRoPEMax = d.ropeMax
			cache.decodeGraphLogits = computeLogits
			cache.decodeGraphEmbedInput = useEmbedInput
		}
		var cErr *C.char
		if C.eosDecLaunchGraph(d.rt.ptr, cache.decodeGraphExec, cuStream, &cErr) != 0 {
			msg := C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
			return nil, nil, fmt.Errorf("launch decoder CUDA graph: %s", msg)
		}
		var outLogits, outHidden []float32
		var outWidth int
		wantOutHidden := wantHidden || !computeLogits
		if computeLogits {
			_, outWidth = d.activeLMHeadLocked()
			if outWidth > 0 {
				needBytes := outWidth * 4
				if needBytes > d.hLogitsBytes {
					if d.hLogits != nil {
						C.eosDecHostFree(d.rt.ptr, d.hLogits)
						d.hLogits = nil
						d.hLogitsBytes = 0
					}
					if C.eosDecHostAlloc(d.rt.ptr, C.size_t(needBytes), &d.hLogits, &cErr) != 0 {
						return nil, nil, cStringError(cErr)
					}
					d.hLogitsBytes = needBytes
				}
				if C.eosDecDownloadAsync(d.rt.ptr, d.hLogits, C.CUdeviceptr(d.dLogits), C.size_t(needBytes), cuStream, &cErr) != 0 {
					msg := C.GoString(cErr)
					C.free(unsafe.Pointer(cErr))
					return nil, nil, fmt.Errorf("async download decoder logits: %s", msg)
				}
			}
		}
		if wantOutHidden && hidden > 0 {
			needBytes := hidden * 4
			if needBytes > d.hHiddenBytes {
				if d.hHidden != nil {
					C.eosDecHostFree(d.rt.ptr, d.hHidden)
					d.hHidden = nil
					d.hHiddenBytes = 0
				}
				if C.eosDecHostAlloc(d.rt.ptr, C.size_t(needBytes), &d.hHidden, &cErr) != 0 {
					return nil, nil, cStringError(cErr)
				}
				d.hHiddenBytes = needBytes
			}
			if C.eosDecDownloadAsync(d.rt.ptr, d.hHidden, C.CUdeviceptr(d.dLastNorm), C.size_t(needBytes), cuStream, &cErr) != 0 {
				msg := C.GoString(cErr)
				C.free(unsafe.Pointer(cErr))
				return nil, nil, fmt.Errorf("async download decoder hidden: %s", msg)
			}
		}
		if C.eosDecStreamSync(d.rt.ptr, cuStream, &cErr) != 0 {
			msg := C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
			return nil, nil, fmt.Errorf("sync decoder stream: %s", msg)
		}
		if computeLogits {
			if cap(dst) >= outWidth {
				outLogits = dst[:outWidth]
			} else {
				outLogits = make([]float32, outWidth)
			}
			if outWidth > 0 {
				copy(outLogits, unsafe.Slice((*float32)(d.hLogits), outWidth))
			}
		}
		if wantOutHidden {
			if !computeLogits && cap(dst) >= hidden {
				outHidden = dst[:hidden]
			} else {
				outHidden = make([]float32, hidden)
			}
			if hidden > 0 {
				copy(outHidden, unsafe.Slice((*float32)(d.hHidden), hidden))
			}
		}
		for l := 0; l < logical; l++ {
			cache.seqLens[l]++
		}
		return outLogits, outHidden, nil
	}

	if !useEmbedInput {
		switch d.embedTokens.format {
		case "f32":
			if err := d.kernels.EmbedGatherFwd(stream, d.dTokens, d.embedTokens.dataPtr, d.dX, T, hidden, d.cfg.VocabSize, false); err != nil {
				return nil, nil, err
			}
		case "q8":
			if err := d.mod.LaunchTyped1D(stream, int(dikEmbedGatherQ8), uint32(T), 256, []fastTypedArg{
				fastPtrArg(d.dTokens),
				fastPtrArg(d.embedTokens.dataPtr),
				fastPtrArg(d.embedTokens.scalesPtr),
				fastPtrArg(d.dX),
				fastIntArg(T),
				fastIntArg(hidden),
				fastIntArg(d.cfg.VocabSize),
				fastIntArg(d.embedTokens.groupSize),
			}); err != nil {
				return nil, nil, err
			}
		case "q4":
			if err := d.mod.LaunchTyped1D(stream, int(dikEmbedGatherQ4), uint32(T), 256, []fastTypedArg{
				fastPtrArg(d.dTokens),
				fastPtrArg(d.embedTokens.dataPtr),
				fastPtrArg(d.embedTokens.scalesPtr),
				fastPtrArg(d.dX),
				fastIntArg(T),
				fastIntArg(hidden),
				fastIntArg(d.cfg.VocabSize),
				fastIntArg(d.embedTokens.groupSize),
			}); err != nil {
				return nil, nil, err
			}
		default:
			return nil, nil, fmt.Errorf("unsupported embed_tokens format %q", d.embedTokens.format)
		}
	}

	layerKVBytes := uint64(cache.maxSeqLen) * uint64(d.kvDim) * 4
	var kudaGrid uint32
	if d.kudaAttn != nil && !cache.tqEnabled {
		kudaGrid = d.cfg.kudaPrefillGrid(startPos, T, cache.maxSeqLen)
	}
	tqSlotsPerLayer := uint64(cache.maxSeqLen) * uint64(d.cfg.NumKeyValueHeads)
	tqRotElemsPerLayer := uint64(d.cfg.NumKeyValueHeads * 3 * d.cfg.HeadDim)

	for l := 0; l < logical; l++ {
		physIdx := d.cfg.LogicalPhysicalLayer(l)
		layer := &d.layers[physIdx]
		window := d.cfg.WindowForLayer(l)

		// After the first layer the fused down-projection residual has
		// already prepared this layer's input, including shared layers.
		if l == 0 || d.kernels.maps == nil {
			if err := d.kernels.RMSNormFwd(stream, d.dX, layer.norm1W, d.dXNorm, 0, T, hidden, eps, false); err != nil {
				return nil, nil, err
			}
		}
		if grouped, err := d.projectKudaQ4Group(stream, T,
			kudaWideOutput{&layer.wq, d.qDim, layer.bq, d.dQ},
			kudaWideOutput{&layer.wk, d.kvDim, layer.bk, d.dK},
			kudaWideOutput{&layer.wv, d.kvDim, layer.bv, d.dV},
		); err != nil {
			return nil, nil, err
		} else if !grouped {
			if err := d.linearProject(stream, d.dXNorm, layer.wq, layer.bq, d.dQ, T, d.qDim, hidden); err != nil {
				return nil, nil, err
			}
			for i := range d.activeLoRAs {
				ad := &d.activeLoRAs[i]
				if err := d.applyLoRAGPU(stream, d.dXNorm, d.dQ, ad.layers[physIdx].qProj, ad.scale, T, d.qDim, hidden); err != nil {
					return nil, nil, err
				}
			}
			if err := d.linearProject(stream, d.dXNorm, layer.wk, layer.bk, d.dK, T, d.kvDim, hidden); err != nil {
				return nil, nil, err
			}
			for i := range d.activeLoRAs {
				ad := &d.activeLoRAs[i]
				if err := d.applyLoRAGPU(stream, d.dXNorm, d.dK, ad.layers[physIdx].kProj, ad.scale, T, d.kvDim, hidden); err != nil {
					return nil, nil, err
				}
			}
			if err := d.linearProject(stream, d.dXNorm, layer.wv, layer.bv, d.dV, T, d.kvDim, hidden); err != nil {
				return nil, nil, err
			}
			for i := range d.activeLoRAs {
				ad := &d.activeLoRAs[i]
				if err := d.applyLoRAGPU(stream, d.dXNorm, d.dV, ad.layers[physIdx].vProj, ad.scale, T, d.kvDim, hidden); err != nil {
					return nil, nil, err
				}
			}
		}

		if kudaGrid == 0 {
			if layer.qNorm != 0 {
				if err := d.kernels.RMSNormFwd(stream, d.dQ, layer.qNorm, d.dQ, 0, T*d.cfg.NumAttentionHeads, d.cfg.HeadDim, eps, false); err != nil {
					return nil, nil, err
				}
			}
			if layer.kNorm != 0 {
				if err := d.kernels.RMSNormFwd(stream, d.dK, layer.kNorm, d.dK, 0, T*d.cfg.NumKeyValueHeads, d.cfg.HeadDim, eps, false); err != nil {
					return nil, nil, err
				}
			}

			if err := d.kernels.RoPEFwd(stream, d.dQ, d.dQ, d.cosTable, d.sinTable, 1, T, d.cfg.NumAttentionHeads, d.cfg.HeadDim, startPos, false); err != nil {
				return nil, nil, err
			}
			if err := d.kernels.RoPEFwd(stream, d.dK, d.dK, d.cosTable, d.sinTable, 1, T, d.cfg.NumKeyValueHeads, d.cfg.HeadDim, startPos, false); err != nil {
				return nil, nil, err
			}
		}

		if cache.tqEnabled {
			kMSELayer := cache.tqKMSE + uint64(l)*tqSlotsPerLayer*uint64(cache.kMSEStride)
			kSignsLayer, kResNormsLayer, sTildeLayer := cache.tqCorrection(l)
			kNormsLayer := cache.tqKNorms + uint64(l)*tqSlotsPerLayer*4
			vPackedLayer := cache.tqVPacked + uint64(l)*tqSlotsPerLayer*uint64(cache.vPackedStride)
			vNormsLayer := cache.tqVNorms + uint64(l)*tqSlotsPerLayer*4
			kPermLayer := cache.tqKPerm + uint64(l)*tqRotElemsPerLayer*2
			kS1Layer := cache.tqKS1 + uint64(l)*tqRotElemsPerLayer*4
			kS2Layer := cache.tqKS2 + uint64(l)*tqRotElemsPerLayer*4
			vPermLayer := cache.tqVPerm + uint64(l)*tqRotElemsPerLayer*2
			vS1Layer := cache.tqVS1 + uint64(l)*tqRotElemsPerLayer*4
			vS2Layer := cache.tqVS2 + uint64(l)*tqRotElemsPerLayer*4

			const appendArgs = 25
			params := [appendArgs + 4]fastTypedArg{
				fastPtrArg(kMSELayer),
				fastPtrArg(kSignsLayer),
				fastPtrArg(kNormsLayer),
				fastPtrArg(kResNormsLayer),
				fastPtrArg(vPackedLayer),
				fastPtrArg(vNormsLayer),
				fastPtrArg(d.dK),
				fastPtrArg(d.dV),
				fastPtrArg(kPermLayer),
				fastPtrArg(kS1Layer),
				fastPtrArg(kS2Layer),
				fastPtrArg(sTildeLayer),
				fastPtrArg(vPermLayer),
				fastPtrArg(vS1Layer),
				fastPtrArg(vS2Layer),
				fastPtrArg(cache.tqCK),
				fastPtrArg(cache.tqCV),
				fastIntArg(startPos),
				fastIntArg(T),
				fastIntArg(d.cfg.NumKeyValueHeads),
				fastIntArg(d.cfg.HeadDim),
				fastIntArg(cache.tqBits),
				fastIntArg(cache.kMSEStride),
				fastIntArg(cache.kSignStride),
				fastIntArg(cache.vPackedStride),
			}
			// The first prompt already has uncompressed Q/K/V. Append to
			// the packed cache for future steps, but avoid re-reading it
			// for this chunk. Later chunks need the earlier cached keys.
			fresh := uint32(0)
			if layer.tqGain != 0 && cache.tqKuda && cache.tqBits == 4 && d.kudaAttn != nil && startPos == 0 {
				fresh = d.cfg.kudaPrefillGrid(startPos, T, cache.maxSeqLen)
			}
			qjl := d.dQQJL
			// A ring write can replace earlier positions before the whole
			// forward succeeds. A shorter retry would then read future K/V.
			// Only a complete forward or Reset makes that state usable again.
			cache.tqIncomplete = cache.tqPrefixK != 0
			if fresh != 0 {
				if err := cache.launchTQ(stream, dikTQKVAppend, uint32(T*d.cfg.NumKeyValueHeads), 128, params[:appendArgs]); err != nil {
					return nil, nil, err
				}
			} else if cache.kSignStride == 0 {
				// MSE shares one grid between the KV and query blocks.
				// kudaTurboQuant bounds T*nq by MaxUint32 / headDim.
				qjl = 0
				params[appendArgs] = fastPtrArg(d.dQ)
				params[appendArgs+1] = fastPtrArg(d.dQRot)
				params[appendArgs+2] = fastIntArg(d.cfg.NumAttentionHeads)
				params[appendArgs+3] = fastFloatArg(attnScale)
				grid := uint32(T * (d.cfg.NumKeyValueHeads + d.cfg.NumAttentionHeads))
				if err := d.launchKuda(stream, d.kudaTQ, kdTQCombined, grid, uint32(cache.headDim), params[:]); err != nil {
					return nil, nil, err
				}
			} else {
				if err := cache.launchTQ(stream, dikTQKVAppend, uint32(T*d.cfg.NumKeyValueHeads), 128, params[:appendArgs]); err != nil {
					return nil, nil, err
				}
				if err := cache.launchTQ(stream, dikTQPrepareQ, uint32(T*d.cfg.NumAttentionHeads), 128, []fastTypedArg{
					fastPtrArg(d.dQ),
					fastPtrArg(d.dQRot),
					fastPtrArg(qjl),
					fastPtrArg(kPermLayer),
					fastPtrArg(kS1Layer),
					fastPtrArg(kS2Layer),
					fastPtrArg(sTildeLayer),
					fastIntArg(T),
					fastIntArg(d.cfg.NumAttentionHeads),
					fastIntArg(d.cfg.NumKeyValueHeads),
					fastIntArg(d.cfg.HeadDim),
					fastFloatArg(attnScale),
				}); err != nil {
					return nil, nil, err
				}
			}

			if fresh != 0 {
				if err := d.kudaPrefill(stream, fresh, d.dK, d.dV, startPos, T, cache.maxSeqLen, window, attnScale); err != nil {
					return nil, nil, err
				}
			} else if T == 1 && !cache.tqKuda {
				if err := d.mod.LaunchTyped1D(stream, int(dikAttnDecodeTQ), uint32(d.cfg.NumAttentionHeads), 256, []fastTypedArg{
					fastPtrArg(d.dQRot),
					fastPtrArg(qjl),
					fastPtrArg(kMSELayer),
					fastPtrArg(kSignsLayer),
					fastPtrArg(kNormsLayer),
					fastPtrArg(kResNormsLayer),
					fastPtrArg(vPackedLayer),
					fastPtrArg(vNormsLayer),
					fastPtrArg(vPermLayer),
					fastPtrArg(vS1Layer),
					fastPtrArg(vS2Layer),
					fastPtrArg(cache.tqCK),
					fastPtrArg(cache.tqCV),
					fastPtrArg(d.dAttnOut),
					fastIntArg(startPos + 1),
					fastIntArg(d.cfg.NumAttentionHeads),
					fastIntArg(d.cfg.NumKeyValueHeads),
					fastIntArg(d.cfg.HeadDim),
					fastIntArg(cache.tqBits),
					fastIntArg(cache.kMSEStride),
					fastIntArg(cache.kSignStride),
					fastIntArg(cache.vPackedStride),
					fastIntArg(window),
				}); err != nil {
					return nil, nil, err
				}
			} else {
				// Kuda uses the prefill ABI for both prompt chunks and decode.
				threads := uint32(128)
				if T == 1 {
					threads = cache.tqDecodeThreads(startPos+1, window)
				}
				if err := cache.launchTQ(stream, dikAttnPrefillTQ, uint32(T*d.cfg.NumAttentionHeads), threads, []fastTypedArg{
					fastPtrArg(d.dQRot),
					fastPtrArg(qjl),
					fastPtrArg(kMSELayer),
					fastPtrArg(kSignsLayer),
					fastPtrArg(kNormsLayer),
					fastPtrArg(kResNormsLayer),
					fastPtrArg(vPackedLayer),
					fastPtrArg(vNormsLayer),
					fastPtrArg(vPermLayer),
					fastPtrArg(vS1Layer),
					fastPtrArg(vS2Layer),
					fastPtrArg(cache.tqCK),
					fastPtrArg(cache.tqCV),
					fastPtrArg(d.dAttnOut),
					fastIntArg(startPos),
					fastIntArg(T),
					fastIntArg(d.cfg.NumAttentionHeads),
					fastIntArg(d.cfg.NumKeyValueHeads),
					fastIntArg(d.cfg.HeadDim),
					fastIntArg(cache.tqBits),
					fastIntArg(cache.kMSEStride),
					fastIntArg(cache.kSignStride),
					fastIntArg(cache.vPackedStride),
					fastIntArg(window),
				}); err != nil {
					return nil, nil, err
				}
			}
		} else {
			kLayerPtr := cache.kCache + uint64(l)*layerKVBytes
			vLayerPtr := cache.vCache + uint64(l)*layerKVBytes
			if kudaGrid != 0 {
				if err := d.kudaAppendPrompt(stream, layer, kLayerPtr, vLayerPtr, startPos, T, cache.maxSeqLen); err != nil {
					return nil, nil, err
				}
			} else {
				kvTotal := T * d.kvDim
				kvAppendGrid := uint32((kvTotal + 255) / 256)
				if err := d.mod.LaunchTyped1D(stream, int(dikKVAppendF32), kvAppendGrid, 256, []fastTypedArg{
					fastPtrArg(kLayerPtr),
					fastPtrArg(vLayerPtr),
					fastPtrArg(d.dK),
					fastPtrArg(d.dV),
					fastIntArg(startPos),
					fastIntArg(T),
					fastIntArg(d.kvDim),
				}); err != nil {
					return nil, nil, err
				}
			}

			if T == 1 {
				if err := d.mod.LaunchTyped1D(stream, int(dikAttnDecodeF32), uint32(d.cfg.NumAttentionHeads), 256, []fastTypedArg{
					fastPtrArg(d.dQ),
					fastPtrArg(kLayerPtr),
					fastPtrArg(vLayerPtr),
					fastPtrArg(d.dAttnOut),
					fastIntArg(startPos + 1),
					fastIntArg(d.cfg.NumAttentionHeads),
					fastIntArg(d.cfg.NumKeyValueHeads),
					fastIntArg(d.cfg.HeadDim),
					fastFloatArg(attnScale),
					fastIntArg(window),
				}); err != nil {
					return nil, nil, err
				}
			} else if kudaGrid != 0 {
				if err := d.kudaPrefill(stream, kudaGrid, kLayerPtr, vLayerPtr, startPos, T, cache.maxSeqLen, window, attnScale); err != nil {
					return nil, nil, err
				}
			} else {
				gx := uint32(T * d.cfg.NumAttentionHeads)
				if err := d.mod.LaunchTyped1D(stream, int(dikAttnPrefillF32), gx, 128, []fastTypedArg{
					fastPtrArg(d.dQ),
					fastPtrArg(kLayerPtr),
					fastPtrArg(vLayerPtr),
					fastPtrArg(d.dAttnOut),
					fastIntArg(startPos),
					fastIntArg(T),
					fastIntArg(d.cfg.NumAttentionHeads),
					fastIntArg(d.cfg.NumKeyValueHeads),
					fastIntArg(d.cfg.HeadDim),
					fastFloatArg(attnScale),
					fastIntArg(window),
				}); err != nil {
					return nil, nil, err
				}
			}
		}

		if err := d.linearProject(stream, d.dAttnOut, layer.wo, layer.bo, d.dOOut, T, hidden, d.qDim); err != nil {
			return nil, nil, err
		}
		for i := range d.activeLoRAs {
			ad := &d.activeLoRAs[i]
			if err := d.applyLoRAGPU(stream, d.dAttnOut, d.dOOut, ad.layers[physIdx].oProj, ad.scale, T, hidden, d.qDim); err != nil {
				return nil, nil, err
			}
		}
		// SwiGLU MLP
		if d.kernels.maps != nil {
			if err := d.kernels.ResidualRMSNormFwd(stream, d.dX, d.dOOut, layer.norm2W, d.dX, d.dXNorm, 0, T, hidden, eps, false); err != nil {
				return nil, nil, err
			}
		} else {
			if err := d.kernels.AddInplace(stream, d.dX, d.dOOut, T*hidden, false); err != nil {
				return nil, nil, err
			}
			if err := d.kernels.RMSNormFwd(stream, d.dX, layer.norm2W, d.dXNorm, 0, T, hidden, eps, false); err != nil {
				return nil, nil, err
			}
		}
		if grouped, err := d.projectKudaQ4Group(stream, T,
			kudaWideOutput{&layer.wGate, inter, 0, d.dGate},
			kudaWideOutput{&layer.wUp, inter, 0, d.dUp},
		); err != nil {
			return nil, nil, err
		} else if !grouped {
			if err := d.linearProject(stream, d.dXNorm, layer.wGate, 0, d.dGate, T, inter, hidden); err != nil {
				return nil, nil, err
			}
			for i := range d.activeLoRAs {
				ad := &d.activeLoRAs[i]
				if err := d.applyLoRAGPU(stream, d.dXNorm, d.dGate, ad.layers[physIdx].gateProj, ad.scale, T, inter, hidden); err != nil {
					return nil, nil, err
				}
			}
			if err := d.linearProject(stream, d.dXNorm, layer.wUp, 0, d.dUp, T, inter, hidden); err != nil {
				return nil, nil, err
			}
			for i := range d.activeLoRAs {
				ad := &d.activeLoRAs[i]
				if err := d.applyLoRAGPU(stream, d.dXNorm, d.dUp, ad.layers[physIdx].upProj, ad.scale, T, inter, hidden); err != nil {
					return nil, nil, err
				}
			}
		}
		if err := d.kernels.SwiGLUFwd(stream, d.dGate, d.dUp, d.dGate, T, inter, inter, false); err != nil {
			return nil, nil, err
		}
		if err := d.linearProject(stream, d.dGate, layer.wDown, 0, d.dDown, T, hidden, inter); err != nil {
			return nil, nil, err
		}
		for i := range d.activeLoRAs {
			ad := &d.activeLoRAs[i]
			if err := d.applyLoRAGPU(stream, d.dGate, d.dDown, ad.layers[physIdx].downProj, ad.scale, T, hidden, inter); err != nil {
				return nil, nil, err
			}
		}
		if d.kernels.maps != nil && l+1 < logical {
			next := &d.layers[d.cfg.LogicalPhysicalLayer(l+1)]
			if err := d.kernels.ResidualRMSNormFwd(stream, d.dX, d.dDown, next.norm1W, d.dX, d.dXNorm, 0, T, hidden, eps, false); err != nil {
				return nil, nil, err
			}
		} else if err := d.kernels.AddInplace(stream, d.dX, d.dDown, T*hidden, false); err != nil {
			return nil, nil, err
		}
	}

	lastRowX := d.dX + uint64((T-1)*hidden*4)
	if err := d.kernels.RMSNormFwd(stream, lastRowX, d.finalNormW, d.dLastNorm, 0, 1, hidden, eps, false); err != nil {
		return nil, nil, err
	}
	if computeLogits {
		lmHead, wOut := d.activeLMHeadLocked()
		if err := d.linearProject(stream, d.dLastNorm, lmHead, 0, d.dLogits, 1, wOut, hidden); err != nil {
			return nil, nil, err
		}
		if d.cfg.FinalLogitSoftcap > 0 {
			gx := uint32((wOut + 255) / 256)
			if err := d.mod.LaunchTyped1D(stream, int(dikSoftcapF32), gx, 256, []fastTypedArg{
				fastPtrArg(d.dLogits),
				fastIntArg(wOut),
				fastFloatArg(float32(d.cfg.FinalLogitSoftcap)),
			}); err != nil {
				return nil, nil, err
			}
		}
	}

	if err := d.kernels.Sync(); err != nil {
		return nil, nil, err
	}
	var outLogits, outHidden []float32
	if computeLogits {
		_, wOut := d.activeLMHeadLocked()
		if cap(dst) >= wOut {
			outLogits = dst[:wOut]
		} else {
			outLogits = make([]float32, wOut)
		}
		if err := d.kernels.DownloadF32(outLogits, d.dLogits); err != nil {
			return nil, nil, err
		}
	}
	if wantHidden || !computeLogits {
		if !computeLogits && cap(dst) >= hidden {
			outHidden = dst[:hidden]
		} else {
			outHidden = make([]float32, hidden)
		}
		if err := d.kernels.DownloadF32(outHidden, d.dLastNorm); err != nil {
			return nil, nil, err
		}
	}
	for l := 0; l < logical; l++ {
		cache.seqLens[l] += T
	}
	cache.tqIncomplete = false
	return outLogits, outHidden, nil
}

func (d *FastDecoderCUDA) enqueueDenseDecodeGraphStep(stream uintptr, cache *FastDecoderKVCache, computeLogits bool, useEmbedInput bool) error {
	logical := d.cfg.LogicalLayers()
	hidden := d.cfg.HiddenSize
	inter := d.cfg.IntermediateSize
	eps := d.cfg.RMSNormEps
	attnScale := float32(1.0 / math.Sqrt(float64(d.cfg.HeadDim)))
	const T = 1

	if !useEmbedInput {
		switch d.embedTokens.format {
		case "f32":
			if err := d.kernels.EmbedGatherFwd(stream, d.dTokens, d.embedTokens.dataPtr, d.dX, T, hidden, d.cfg.VocabSize, false); err != nil {
				return err
			}
		case "q8":
			if err := d.mod.LaunchTyped1D(stream, int(dikEmbedGatherQ8), 1, 256, []fastTypedArg{
				fastPtrArg(d.dTokens),
				fastPtrArg(d.embedTokens.dataPtr),
				fastPtrArg(d.embedTokens.scalesPtr),
				fastPtrArg(d.dX),
				fastIntArg(T),
				fastIntArg(hidden),
				fastIntArg(d.cfg.VocabSize),
				fastIntArg(d.embedTokens.groupSize),
			}); err != nil {
				return err
			}
		case "q4":
			if err := d.mod.LaunchTyped1D(stream, int(dikEmbedGatherQ4), 1, 256, []fastTypedArg{
				fastPtrArg(d.dTokens),
				fastPtrArg(d.embedTokens.dataPtr),
				fastPtrArg(d.embedTokens.scalesPtr),
				fastPtrArg(d.dX),
				fastIntArg(T),
				fastIntArg(hidden),
				fastIntArg(d.cfg.VocabSize),
				fastIntArg(d.embedTokens.groupSize),
			}); err != nil {
				return err
			}
		default:
			return fmt.Errorf("unsupported embed_tokens format %q", d.embedTokens.format)
		}
	}

	layerKVBytes := uint64(cache.maxSeqLen) * uint64(d.kvDim) * 4
	qRopeGrid := uint32((d.cfg.NumAttentionHeads*(d.cfg.HeadDim>>1) + 255) / 256)
	kRopeGrid := uint32((d.cfg.NumKeyValueHeads*(d.cfg.HeadDim>>1) + 255) / 256)
	kvAppendGrid := uint32((d.kvDim + 255) / 256)
	qkFusedGrid := uint32((d.cfg.NumAttentionHeads + d.cfg.NumKeyValueHeads + 3) / 4)
	canFuseQKRoPEKV := (d.cfg.HeadDim&1) == 0 && d.cfg.HeadDim <= 512
	noLoRA := len(d.activeLoRAs) == 0
	qkvGrid2 := uint32((d.qDim + 2*d.kvDim + 7) / 8)
	mlpGrid2 := uint32((inter + 7) / 8)
	// Keep fused normalization and activation quantization paired
	// with the DP4A projections for both graph backends.
	useKudaAttention := d.kudaAttn != nil && cache.maxSeqLen > 0 && cache.maxSeqLen <= math.MaxInt32
	useQ4DP4A := noLoRA && d.dQXCap > 0 && hidden >= 1024 && (hidden&63) == 0 && (d.qDim&63) == 0 && (inter&63) == 0 &&
		d.qDim >= 1024 && d.kvDim >= 1024 && inter >= 1024 &&
		d.layers[0].wq.format == "q4" && d.layers[0].wq.groupSize == 64 &&
		((d.layers[0].wq.dataPtr | d.layers[0].wk.dataPtr | d.layers[0].wv.dataPtr) & 15) == 0
	if useQ4DP4A {
		for l := 0; l < logical; l++ {
			gl := &d.layers[d.cfg.LogicalPhysicalLayer(l)]
			if gl.wq.format != "q4" || gl.wk.format != "q4" || gl.wv.format != "q4" ||
				gl.wo.format != "q4" || gl.wGate.format != "q4" || gl.wUp.format != "q4" || gl.wDown.format != "q4" ||
				gl.wq.groupSize != 64 || gl.wk.groupSize != 64 || gl.wv.groupSize != 64 ||
				gl.wo.groupSize != 64 || gl.wGate.groupSize != 64 || gl.wUp.groupSize != 64 || gl.wDown.groupSize != 64 ||
				((gl.wq.dataPtr|gl.wk.dataPtr|gl.wv.dataPtr|gl.wo.dataPtr|gl.wGate.dataPtr|gl.wUp.dataPtr|gl.wDown.dataPtr)&15) != 0 {
				useQ4DP4A = false
				break
			}
		}
	}
	useQ8DP4A := noLoRA && !useQ4DP4A && d.q8DP4AWeights
	quantQ4X := func(src uint64, cols int) error {
		gx := uint32(((cols >> 6) + 3) / 4)
		return d.launchQ4(stream, dikQuantXQ464, gx, 128, []fastTypedArg{
			fastPtrArg(src), fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
			fastIntArg(cols),
		})
	}
	quantQ8X := func(src uint64, cols int) error {
		gx := uint32(((cols >> 6) + 3) / 4)
		return d.launchQ8(stream, dikQuantXQ864, gx, 128, true, []fastTypedArg{
			fastPtrArg(src), fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
			fastIntArg(cols),
		})
	}

	// Input norm for layer 0 is standalone; subsequent layers fuse prev down AddInplace + next norm1.
	fusedPrevAddNorm := false
	for l := 0; l < logical; l++ {
		physIdx := d.cfg.LogicalPhysicalLayer(l)
		layer := &d.layers[physIdx]
		window := d.cfg.WindowForLayer(l)

		if !fusedPrevAddNorm {
			// The Q8 quantizer can amplify a one-ulp change in the input
			// norm. Use the same lane order as the reference. RMSNormFwd
			// resolves to Kuda's row kernel when EOS_KUDA=all.
			if useQ8DP4A {
				if err := d.kernels.RMSNormFwd(stream, d.dX, layer.norm1W, d.dXNorm, 0, 1, hidden, eps, false); err != nil {
					return err
				}
			} else if err := d.decodeNorm(stream, 0, layer.norm1W, d.dXNorm); err != nil {
				return err
			}
			if useQ4DP4A {
				if err := quantQ4X(d.dXNorm, hidden); err != nil {
					return err
				}
			} else if useQ8DP4A {
				if err := quantQ8X(d.dXNorm, hidden); err != nil {
					return err
				}
			}
		}
		fusedQKV := false
		if useQ4DP4A {
			if err := d.launchQ4(stream, dikGemvQKVQ4DP4A, qkvGrid2, 128, []fastTypedArg{
				fastPtrArg(layer.wq.dataPtr), fastPtrArg(layer.wq.scalesPtr), fastPtrArg(layer.bq),
				fastPtrArg(layer.wk.dataPtr), fastPtrArg(layer.wk.scalesPtr), fastPtrArg(layer.bk),
				fastPtrArg(layer.wv.dataPtr), fastPtrArg(layer.wv.scalesPtr), fastPtrArg(layer.bv),
				fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
				fastPtrArg(d.dQ), fastPtrArg(d.dK), fastPtrArg(d.dV),
				fastIntArg(d.qDim), fastIntArg(d.kvDim), fastIntArg(hidden),
			}); err != nil {
				return err
			}
			fusedQKV = true
		} else if useQ8DP4A {
			if err := d.launchQ8(stream, dikGemvQKVQ8DP4A, qkvGrid2, 128, true, []fastTypedArg{
				fastPtrArg(layer.wq.dataPtr), fastPtrArg(layer.wq.scalesPtr), fastPtrArg(layer.bq),
				fastPtrArg(layer.wk.dataPtr), fastPtrArg(layer.wk.scalesPtr), fastPtrArg(layer.bk),
				fastPtrArg(layer.wv.dataPtr), fastPtrArg(layer.wv.scalesPtr), fastPtrArg(layer.bv),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
				fastPtrArg(d.dQ), fastPtrArg(d.dK), fastPtrArg(d.dV),
				fastIntArg(d.qDim), fastIntArg(d.kvDim), fastIntArg(hidden),
			}); err != nil {
				return err
			}
			fusedQKV = true
		} else if noLoRA && (d.kudaRows == nil || d.canKudaQ8(layer.wq, d.dXNorm)) &&
			(d.qDim&1) == 0 && (d.kvDim&1) == 0 && (hidden&15) == 0 && (d.dXNorm&15) == 0 &&
			layer.wq.rows == d.qDim && layer.wk.rows == d.kvDim && layer.wv.rows == d.kvDim &&
			layer.wq.cols == hidden && layer.wk.cols == hidden && layer.wv.cols == hidden &&
			layer.wq.format == layer.wk.format && layer.wq.format == layer.wv.format &&
			layer.wq.groupSize == layer.wk.groupSize && layer.wq.groupSize == layer.wv.groupSize &&
			layer.wq.groupSize >= 16 && (layer.wq.groupSize&(layer.wq.groupSize-1)) == 0 {
			switch layer.wq.format {
			case "q8":
				if ((layer.wq.dataPtr | layer.wk.dataPtr | layer.wv.dataPtr) & 15) == 0 {
					if err := d.launchQ8(stream, dikGemvQKVQ8TwoRow, qkvGrid2, 128, layer.wq.groupSize == 64 && hidden%64 == 0, []fastTypedArg{
						fastPtrArg(layer.wq.dataPtr), fastPtrArg(layer.wq.scalesPtr), fastPtrArg(layer.bq),
						fastPtrArg(layer.wk.dataPtr), fastPtrArg(layer.wk.scalesPtr), fastPtrArg(layer.bk),
						fastPtrArg(layer.wv.dataPtr), fastPtrArg(layer.wv.scalesPtr), fastPtrArg(layer.bv),
						fastPtrArg(d.dXNorm), fastPtrArg(d.dQ), fastPtrArg(d.dK), fastPtrArg(d.dV),
						fastIntArg(d.qDim), fastIntArg(d.kvDim), fastIntArg(hidden), fastIntArg(layer.wq.groupSize),
					}); err != nil {
						return err
					}
					fusedQKV = true
				}
			case "q4":
				if ((layer.wq.dataPtr | layer.wk.dataPtr | layer.wv.dataPtr) & 3) == 0 {
					if err := d.mod.LaunchTyped1D(stream, int(dikGemvQKVQ4TwoRow), qkvGrid2, 128, []fastTypedArg{
						fastPtrArg(layer.wq.dataPtr), fastPtrArg(layer.wq.scalesPtr), fastPtrArg(layer.bq),
						fastPtrArg(layer.wk.dataPtr), fastPtrArg(layer.wk.scalesPtr), fastPtrArg(layer.bk),
						fastPtrArg(layer.wv.dataPtr), fastPtrArg(layer.wv.scalesPtr), fastPtrArg(layer.bv),
						fastPtrArg(d.dXNorm), fastPtrArg(d.dQ), fastPtrArg(d.dK), fastPtrArg(d.dV),
						fastIntArg(d.qDim), fastIntArg(d.kvDim), fastIntArg(hidden), fastIntArg(layer.wq.groupSize),
					}); err != nil {
						return err
					}
					fusedQKV = true
				}
			}
		}
		if !fusedQKV {
			if err := d.linearProject(stream, d.dXNorm, layer.wq, layer.bq, d.dQ, T, d.qDim, hidden); err != nil {
				return err
			}
			for i := range d.activeLoRAs {
				ad := &d.activeLoRAs[i]
				if err := d.applyLoRAGPU(stream, d.dXNorm, d.dQ, ad.layers[physIdx].qProj, ad.scale, T, d.qDim, hidden); err != nil {
					return err
				}
			}
			if err := d.linearProject(stream, d.dXNorm, layer.wk, layer.bk, d.dK, T, d.kvDim, hidden); err != nil {
				return err
			}
			for i := range d.activeLoRAs {
				ad := &d.activeLoRAs[i]
				if err := d.applyLoRAGPU(stream, d.dXNorm, d.dK, ad.layers[physIdx].kProj, ad.scale, T, d.kvDim, hidden); err != nil {
					return err
				}
			}
			if err := d.linearProject(stream, d.dXNorm, layer.wv, layer.bv, d.dV, T, d.kvDim, hidden); err != nil {
				return err
			}
			for i := range d.activeLoRAs {
				ad := &d.activeLoRAs[i]
				if err := d.applyLoRAGPU(stream, d.dXNorm, d.dV, ad.layers[physIdx].vProj, ad.scale, T, d.kvDim, hidden); err != nil {
					return err
				}
			}
		}

		kLayerPtr := cache.kCache + uint64(l)*layerKVBytes
		vLayerPtr := cache.vCache + uint64(l)*layerKVBytes
		if useKudaAttention {
			if err := d.kudaAppend(stream, layer, kLayerPtr, vLayerPtr, cache.maxSeqLen); err != nil {
				return err
			}
		} else if canFuseQKRoPEKV && noLoRA {
			if err := d.mod.LaunchTyped1D(stream, int(dikQKNormRoPEKVF32), qkFusedGrid, 128, []fastTypedArg{
				fastPtrArg(d.dQ), fastPtrArg(d.dK), fastPtrArg(d.dV),
				fastPtrArg(kLayerPtr), fastPtrArg(vLayerPtr),
				fastPtrArg(layer.qNorm), fastPtrArg(layer.kNorm),
				fastPtrArg(d.cosTable), fastPtrArg(d.sinTable), fastPtrArg(d.dPos),
				fastIntArg(d.cfg.NumAttentionHeads), fastIntArg(d.cfg.NumKeyValueHeads),
				fastIntArg(d.cfg.HeadDim), fastFloatArg(eps),
			}); err != nil {
				return err
			}
		} else {
			if layer.qNorm != 0 {
				if err := d.kernels.RMSNormFwd(stream, d.dQ, layer.qNorm, d.dQ, 0, d.cfg.NumAttentionHeads, d.cfg.HeadDim, eps, false); err != nil {
					return err
				}
			}
			if layer.kNorm != 0 {
				if err := d.kernels.RMSNormFwd(stream, d.dK, layer.kNorm, d.dK, 0, d.cfg.NumKeyValueHeads, d.cfg.HeadDim, eps, false); err != nil {
					return err
				}
			}
			if err := d.mod.LaunchTyped1D(stream, int(dikRoPEPosF32), qRopeGrid, 256, []fastTypedArg{
				fastPtrArg(d.dQ), fastPtrArg(d.dQ), fastPtrArg(d.cosTable), fastPtrArg(d.sinTable),
				fastPtrArg(d.dPos), fastIntArg(d.cfg.NumAttentionHeads), fastIntArg(d.cfg.HeadDim),
			}); err != nil {
				return err
			}
			if err := d.mod.LaunchTyped1D(stream, int(dikRoPEPosF32), kRopeGrid, 256, []fastTypedArg{
				fastPtrArg(d.dK), fastPtrArg(d.dK), fastPtrArg(d.cosTable), fastPtrArg(d.sinTable),
				fastPtrArg(d.dPos), fastIntArg(d.cfg.NumKeyValueHeads), fastIntArg(d.cfg.HeadDim),
			}); err != nil {
				return err
			}
			if err := d.mod.LaunchTyped1D(stream, int(dikKVAppendPosF32), kvAppendGrid, 256, []fastTypedArg{
				fastPtrArg(kLayerPtr), fastPtrArg(vLayerPtr), fastPtrArg(d.dK), fastPtrArg(d.dV),
				fastPtrArg(d.dPos), fastIntArg(d.kvDim),
			}); err != nil {
				return err
			}
		}

		// Both fused kernels produce the packed input for the output projection.
		attnQuantized := useQ8DP4A && d.cfg.HeadDim == 128
		if useKudaAttention && attnQuantized {
			if err := d.kudaAttendQ8(stream, kLayerPtr, vLayerPtr, cache.maxSeqLen, window, attnScale); err != nil {
				return err
			}
		} else if useKudaAttention {
			if err := d.kudaAttend(stream, kLayerPtr, vLayerPtr, cache.maxSeqLen, window, attnScale); err != nil {
				return err
			}
		} else if attnQuantized {
			if err := d.mod.LaunchTyped1D(stream, int(dikAttnDecodePosQ8F32), uint32(d.cfg.NumAttentionHeads), 256, []fastTypedArg{
				fastPtrArg(d.dQ), fastPtrArg(kLayerPtr), fastPtrArg(vLayerPtr), fastPtrArg(d.dAttnOut),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
				fastPtrArg(d.dPos), fastIntArg(d.cfg.NumAttentionHeads), fastIntArg(d.cfg.NumKeyValueHeads),
				fastFloatArg(attnScale), fastIntArg(window),
			}); err != nil {
				return err
			}
		} else {
			if err := d.mod.LaunchTyped1D(stream, int(dikAttnDecodePosF32), uint32(d.cfg.NumAttentionHeads), 256, []fastTypedArg{
				fastPtrArg(d.dQ), fastPtrArg(kLayerPtr), fastPtrArg(vLayerPtr), fastPtrArg(d.dAttnOut),
				fastPtrArg(d.dPos), fastIntArg(d.cfg.NumAttentionHeads), fastIntArg(d.cfg.NumKeyValueHeads),
				fastIntArg(d.cfg.HeadDim), fastFloatArg(attnScale), fastIntArg(window),
			}); err != nil {
				return err
			}
		}
		if useQ4DP4A {
			if err := quantQ4X(d.dAttnOut, d.qDim); err != nil {
				return err
			}
			gxO := uint32((hidden + 3) / 4)
			if err := d.launchQ4(stream, dikGemvQ4DP4A, gxO, 128, []fastTypedArg{
				fastPtrArg(layer.wo.dataPtr), fastPtrArg(layer.wo.scalesPtr),
				fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
				fastPtrArg(layer.bo), fastPtrArg(d.dOOut),
				fastIntArg(hidden), fastIntArg(d.qDim),
			}); err != nil {
				return err
			}
		} else if useQ8DP4A {
			if !attnQuantized {
				if err := quantQ8X(d.dAttnOut, d.qDim); err != nil {
					return err
				}
			}
			gxO := uint32((hidden + 3) / 4)
			if err := d.launchQ8(stream, dikGemvQ8DP4A, gxO, 128, true, []fastTypedArg{
				fastPtrArg(layer.wo.dataPtr), fastPtrArg(layer.wo.scalesPtr),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
				fastPtrArg(layer.bo), fastPtrArg(d.dOOut),
				fastIntArg(hidden), fastIntArg(d.qDim),
			}); err != nil {
				return err
			}
		} else {
			if err := d.linearProject(stream, d.dAttnOut, layer.wo, layer.bo, d.dOOut, T, hidden, d.qDim); err != nil {
				return err
			}
			for i := range d.activeLoRAs {
				ad := &d.activeLoRAs[i]
				if err := d.applyLoRAGPU(stream, d.dAttnOut, d.dOOut, ad.layers[physIdx].oProj, ad.scale, T, hidden, d.qDim); err != nil {
					return err
				}
			}
		}
		if useQ4DP4A {
			if err := d.launchQ4(stream, dikAddRMSNormQ4F32, 1, 256, []fastTypedArg{
				fastPtrArg(d.dX), fastPtrArg(d.dOOut), fastPtrArg(layer.norm2W), fastPtrArg(d.dXNorm),
				fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
				fastIntArg(hidden), fastFloatArg(eps),
			}); err != nil {
				return err
			}
		} else if useQ8DP4A {
			if err := d.launchQ8(stream, dikAddRMSNormQ8F32, 1, 256, true, []fastTypedArg{
				fastPtrArg(d.dX), fastPtrArg(d.dOOut), fastPtrArg(layer.norm2W), fastPtrArg(d.dXNorm),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
				fastIntArg(hidden), fastFloatArg(eps),
			}); err != nil {
				return err
			}
		} else if noLoRA {
			if err := d.decodeNorm(stream, d.dOOut, layer.norm2W, d.dXNorm); err != nil {
				return err
			}
		} else {
			if err := d.kernels.AddInplace(stream, d.dX, d.dOOut, hidden, false); err != nil {
				return err
			}
			if err := d.decodeNorm(stream, 0, layer.norm2W, d.dXNorm); err != nil {
				return err
			}
		}

		fusedMLP := false
		if !useQ4DP4A && noLoRA && d.canKudaQ4(layer.wGate, d.dXNorm, 0, d.dGate) &&
			layer.wUp.kudaQ4Weight() && layer.wGate.rows == layer.wUp.rows && layer.wGate.cols == layer.wUp.cols {
			if err := d.kudaSwiGLU(stream, layer.wGate, layer.wUp); err != nil {
				return err
			}
			fusedMLP = true
		} else if useQ4DP4A {
			if err := d.launchQ4(stream, dikGemvGateUpSwiGLUQ4DP4A, mlpGrid2, 128, []fastTypedArg{
				fastPtrArg(layer.wGate.dataPtr), fastPtrArg(layer.wGate.scalesPtr),
				fastPtrArg(layer.wUp.dataPtr), fastPtrArg(layer.wUp.scalesPtr),
				fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
				fastPtrArg(d.dGate), fastIntArg(inter), fastIntArg(hidden),
			}); err != nil {
				return err
			}
			fusedMLP = true
		} else if useQ8DP4A {
			if err := d.launchQ8(stream, dikGemvGateUpSwiGLUQ8DP4A, mlpGrid2, 128, true, []fastTypedArg{
				fastPtrArg(layer.wGate.dataPtr), fastPtrArg(layer.wGate.scalesPtr),
				fastPtrArg(layer.wUp.dataPtr), fastPtrArg(layer.wUp.scalesPtr),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
				fastPtrArg(d.dGate), fastIntArg(inter), fastIntArg(hidden),
			}); err != nil {
				return err
			}
			fusedMLP = true
		} else if noLoRA && (d.kudaRows == nil || d.canKudaQ8(layer.wGate, d.dXNorm)) && (hidden&15) == 0 && (d.dXNorm&15) == 0 &&
			layer.wGate.rows == inter && layer.wUp.rows == inter &&
			layer.wGate.cols == hidden && layer.wUp.cols == hidden &&
			layer.wGate.format == layer.wUp.format && layer.wGate.groupSize == layer.wUp.groupSize &&
			layer.wGate.groupSize >= 16 && (layer.wGate.groupSize&(layer.wGate.groupSize-1)) == 0 {
			switch layer.wGate.format {
			case "q8":
				if ((layer.wGate.dataPtr | layer.wUp.dataPtr) & 15) == 0 {
					if err := d.launchQ8(stream, dikGemvGateUpSwiGLUQ8TwoRow, mlpGrid2, 128, layer.wGate.groupSize == 64 && hidden%64 == 0, []fastTypedArg{
						fastPtrArg(layer.wGate.dataPtr), fastPtrArg(layer.wGate.scalesPtr),
						fastPtrArg(layer.wUp.dataPtr), fastPtrArg(layer.wUp.scalesPtr),
						fastPtrArg(d.dXNorm), fastPtrArg(d.dGate),
						fastIntArg(inter), fastIntArg(hidden), fastIntArg(layer.wGate.groupSize),
					}); err != nil {
						return err
					}
					fusedMLP = true
				}
			case "q4":
				if ((layer.wGate.dataPtr | layer.wUp.dataPtr) & 3) == 0 {
					if err := d.mod.LaunchTyped1D(stream, int(dikGemvGateUpSwiGLUQ4TwoRow), mlpGrid2, 128, []fastTypedArg{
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
		}
		if !fusedMLP {
			if err := d.linearProject(stream, d.dXNorm, layer.wGate, 0, d.dGate, T, inter, hidden); err != nil {
				return err
			}
			for i := range d.activeLoRAs {
				ad := &d.activeLoRAs[i]
				if err := d.applyLoRAGPU(stream, d.dXNorm, d.dGate, ad.layers[physIdx].gateProj, ad.scale, T, inter, hidden); err != nil {
					return err
				}
			}
			if err := d.linearProject(stream, d.dXNorm, layer.wUp, 0, d.dUp, T, inter, hidden); err != nil {
				return err
			}
			for i := range d.activeLoRAs {
				ad := &d.activeLoRAs[i]
				if err := d.applyLoRAGPU(stream, d.dXNorm, d.dUp, ad.layers[physIdx].upProj, ad.scale, T, inter, hidden); err != nil {
					return err
				}
			}
			if err := d.kernels.SwiGLUFwd(stream, d.dGate, d.dUp, d.dGate, T, inter, inter, false); err != nil {
				return err
			}
		}

		if useQ4DP4A {
			if err := quantQ4X(d.dGate, inter); err != nil {
				return err
			}
			gxD := uint32((hidden + 3) / 4)
			if err := d.launchQ4(stream, dikGemvQ4DP4A, gxD, 128, []fastTypedArg{
				fastPtrArg(layer.wDown.dataPtr), fastPtrArg(layer.wDown.scalesPtr),
				fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
				fastPtrArg(0), fastPtrArg(d.dDown),
				fastIntArg(hidden), fastIntArg(inter),
			}); err != nil {
				return err
			}
		} else if useQ8DP4A {
			if err := quantQ8X(d.dGate, inter); err != nil {
				return err
			}
			gxD := uint32((hidden + 3) / 4)
			if err := d.launchQ8(stream, dikGemvQ8DP4A, gxD, 128, true, []fastTypedArg{
				fastPtrArg(layer.wDown.dataPtr), fastPtrArg(layer.wDown.scalesPtr),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
				fastPtrArg(0), fastPtrArg(d.dDown),
				fastIntArg(hidden), fastIntArg(inter),
			}); err != nil {
				return err
			}
		} else {
			if err := d.linearProject(stream, d.dGate, layer.wDown, 0, d.dDown, T, hidden, inter); err != nil {
				return err
			}
			for i := range d.activeLoRAs {
				ad := &d.activeLoRAs[i]
				if err := d.applyLoRAGPU(stream, d.dGate, d.dDown, ad.layers[physIdx].downProj, ad.scale, T, hidden, inter); err != nil {
					return err
				}
			}
		}
		if useQ4DP4A {
			if l+1 < logical {
				nextLayer := &d.layers[d.cfg.LogicalPhysicalLayer(l+1)]
				if err := d.launchQ4(stream, dikAddRMSNormQ4F32, 1, 256, []fastTypedArg{
					fastPtrArg(d.dX), fastPtrArg(d.dDown), fastPtrArg(nextLayer.norm1W), fastPtrArg(d.dXNorm),
					fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
					fastIntArg(hidden), fastFloatArg(eps),
				}); err != nil {
					return err
				}
				fusedPrevAddNorm = true
			} else {
				if err := d.launchQ4(stream, dikAddRMSNormQ4F32, 1, 256, []fastTypedArg{
					fastPtrArg(d.dX), fastPtrArg(d.dDown), fastPtrArg(d.finalNormW), fastPtrArg(d.dLastNorm),
					fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
					fastIntArg(hidden), fastFloatArg(eps),
				}); err != nil {
					return err
				}
				fusedPrevAddNorm = true
			}
		} else if useQ8DP4A {
			if l+1 < logical {
				nextLayer := &d.layers[d.cfg.LogicalPhysicalLayer(l+1)]
				if err := d.launchQ8(stream, dikAddRMSNormQ8F32, 1, 256, true, []fastTypedArg{
					fastPtrArg(d.dX), fastPtrArg(d.dDown), fastPtrArg(nextLayer.norm1W), fastPtrArg(d.dXNorm),
					fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
					fastIntArg(hidden), fastFloatArg(eps),
				}); err != nil {
					return err
				}
				fusedPrevAddNorm = true
			} else {
				if err := d.launchQ8(stream, dikAddRMSNormQ8F32, 1, 256, true, []fastTypedArg{
					fastPtrArg(d.dX), fastPtrArg(d.dDown), fastPtrArg(d.finalNormW), fastPtrArg(d.dLastNorm),
					fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
					fastIntArg(hidden), fastFloatArg(eps),
				}); err != nil {
					return err
				}
				fusedPrevAddNorm = true
			}
		} else if noLoRA {
			weight, dst := d.finalNormW, d.dLastNorm
			if l+1 < logical {
				weight = d.layers[d.cfg.LogicalPhysicalLayer(l+1)].norm1W
				dst = d.dXNorm
			}
			if err := d.decodeNorm(stream, d.dDown, weight, dst); err != nil {
				return err
			}
			fusedPrevAddNorm = true
		} else {
			if err := d.kernels.AddInplace(stream, d.dX, d.dDown, hidden, false); err != nil {
				return err
			}
			fusedPrevAddNorm = false
		}
	}

	if !fusedPrevAddNorm {
		if err := d.decodeNorm(stream, 0, d.finalNormW, d.dLastNorm); err != nil {
			return err
		}
	}
	if computeLogits {
		lmHead, outWidth := d.activeLMHeadLocked()
		if useQ4DP4A && lmHead.format == "q4" && lmHead.groupSize == 64 && (lmHead.dataPtr&15) == 0 && (lmHead.cols&63) == 0 {
			gxL := uint32((outWidth + 3) / 4)
			if err := d.launchQ4(stream, dikGemvQ4DP4A, gxL, 128, []fastTypedArg{
				fastPtrArg(lmHead.dataPtr), fastPtrArg(lmHead.scalesPtr),
				fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
				fastPtrArg(0), fastPtrArg(d.dLogits),
				fastIntArg(outWidth), fastIntArg(hidden),
			}); err != nil {
				return err
			}
		} else if useQ8DP4A && lmHead.format == "q8" && lmHead.groupSize == 64 && (lmHead.dataPtr&15) == 0 && (lmHead.cols&63) == 0 {
			gxL := uint32((outWidth + 3) / 4)
			if err := d.launchQ8(stream, dikGemvQ8DP4A, gxL, 128, true, []fastTypedArg{
				fastPtrArg(lmHead.dataPtr), fastPtrArg(lmHead.scalesPtr),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
				fastPtrArg(0), fastPtrArg(d.dLogits),
				fastIntArg(outWidth), fastIntArg(hidden),
			}); err != nil {
				return err
			}
		} else {
			if err := d.linearProject(stream, d.dLastNorm, lmHead, 0, d.dLogits, 1, outWidth, hidden); err != nil {
				return err
			}
		}
		if d.cfg.FinalLogitSoftcap > 0 {
			gx := uint32((outWidth + 255) / 256)
			if err := d.mod.LaunchTyped1D(stream, int(dikSoftcapF32), gx, 256, []fastTypedArg{
				fastPtrArg(d.dLogits), fastIntArg(outWidth), fastFloatArg(float32(d.cfg.FinalLogitSoftcap)),
			}); err != nil {
				return err
			}
		}
	}
	return nil
}

func (d *FastDecoderCUDA) freeActiveLoRALocked() {
	if d.loraSlabPtr != 0 && d.kernels != nil {
		d.kernels.Free(d.loraSlabPtr)
		d.loraSlabPtr = 0
	}
	d.activeLoRAs = nil
	d.loraGen++
	d.loraVRAMBytes = 0
	d.maxActiveRank = 0
}

func (d *FastDecoderCUDA) ensureLoRATmp(elems int) error {
	if elems <= d.dLoRATmpElems && d.dLoRATmp != 0 {
		return nil
	}
	if d.dLoRATmp != 0 && d.kernels != nil {
		d.kernels.Free(d.dLoRATmp)
		d.dLoRATmp = 0
		d.dLoRATmpElems = 0
	}
	ptr, err := d.kernels.AllocF32(elems)
	if err != nil {
		return err
	}
	d.dLoRATmp = ptr
	d.dLoRATmpElems = elems
	return nil
}

func normalizeLoRAFormat(format string) string {
	f := strings.ToLower(strings.TrimSpace(format))
	if f == "" {
		return "f32"
	}
	return f
}

func validateCUDALoRAMatrix(name string, m *FastDecoderLoRAMatrix, wantIn, wantOut int) error {
	if m == nil {
		return nil
	}
	if m.Rank <= 0 {
		return fmt.Errorf("%s: LoRA rank must be > 0, got %d", name, m.Rank)
	}
	if m.InDim != wantIn || m.OutDim != wantOut {
		return fmt.Errorf("%s: LoRA dims [%d -> %d], want [%d -> %d]", name, m.InDim, m.OutDim, wantIn, wantOut)
	}
	switch normalizeLoRAFormat(m.Format) {
	case "f32":
		if len(m.A) != m.Rank*m.InDim {
			return fmt.Errorf("%s: LoRA A len = %d, want %d*%d=%d", name, len(m.A), m.Rank, m.InDim, m.Rank*m.InDim)
		}
		if len(m.B) != m.OutDim*m.Rank {
			return fmt.Errorf("%s: LoRA B len = %d, want %d*%d=%d", name, len(m.B), m.OutDim, m.Rank, m.OutDim*m.Rank)
		}
	case "q4":
		gs := m.GroupSize
		if gs <= 0 {
			gs = 64
		}
		wantAQ := m.Rank * ((m.InDim + 1) / 2)
		wantAS := m.Rank * ((m.InDim + gs - 1) / gs)
		wantBQ := m.OutDim * ((m.Rank + 1) / 2)
		wantBS := m.OutDim * ((m.Rank + gs - 1) / gs)
		if len(m.AQ4) != wantAQ || len(m.AScales) != wantAS {
			return fmt.Errorf("%s: Q4 LoRA A len = %d/%d, want %d/%d", name, len(m.AQ4), len(m.AScales), wantAQ, wantAS)
		}
		if len(m.BQ4) != wantBQ || len(m.BScales) != wantBS {
			return fmt.Errorf("%s: Q4 LoRA B len = %d/%d, want %d/%d", name, len(m.BQ4), len(m.BScales), wantBQ, wantBS)
		}
	default:
		return fmt.Errorf("%s: unsupported LoRA format %q", name, m.Format)
	}
	return nil
}

// SetLoRA replaces all active GPU LoRA adapters atomically, freeing previous LoRA VRAM buffers.
func (d *FastDecoderCUDA) SetLoRA(adapters []FastDecoderLoRAAdapter) error {
	if d == nil {
		return fmt.Errorf("nil FastDecoderCUDA")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return fmt.Errorf("FastDecoderCUDA is closed")
	}

	hidden := d.cfg.HiddenSize
	inter := d.cfg.IntermediateSize
	for ai, ad := range adapters {
		if len(ad.Layers) != d.cfg.NumHiddenLayers {
			return fmt.Errorf("lora adapter[%d] (%s) layer count = %d, want %d", ai, ad.ID, len(ad.Layers), d.cfg.NumHiddenLayers)
		}
		for li, lay := range ad.Layers {
			prefix := fmt.Sprintf("adapter[%d].layer[%d]", ai, li)
			if err := validateCUDALoRAMatrix(prefix+".q_proj", lay.QProj, hidden, d.qDim); err != nil {
				return err
			}
			if err := validateCUDALoRAMatrix(prefix+".k_proj", lay.KProj, hidden, d.kvDim); err != nil {
				return err
			}
			if err := validateCUDALoRAMatrix(prefix+".v_proj", lay.VProj, hidden, d.kvDim); err != nil {
				return err
			}
			if err := validateCUDALoRAMatrix(prefix+".o_proj", lay.OProj, d.qDim, hidden); err != nil {
				return err
			}
			if err := validateCUDALoRAMatrix(prefix+".gate_proj", lay.GateProj, hidden, inter); err != nil {
				return err
			}
			if err := validateCUDALoRAMatrix(prefix+".up_proj", lay.UpProj, hidden, inter); err != nil {
				return err
			}
			if err := validateCUDALoRAMatrix(prefix+".down_proj", lay.DownProj, inter, hidden); err != nil {
				return err
			}
		}
	}

	d.freeActiveLoRALocked()
	if len(adapters) == 0 {
		return nil
	}

	align16 := func(n int) int { return (n + 15) &^ 15 }
	totalBytes := 0
	maxRank := 0
	countBytes := func(m *FastDecoderLoRAMatrix) {
		if m == nil {
			return
		}
		if normalizeLoRAFormat(m.Format) == "q4" {
			totalBytes += align16(len(m.AQ4))
			totalBytes += align16(len(m.AScales) * 4)
			totalBytes += align16(len(m.BQ4))
			totalBytes += align16(len(m.BScales) * 4)
		} else {
			totalBytes += align16(len(m.A) * 4)
			totalBytes += align16(len(m.B) * 4)
		}
		if m.Rank > maxRank {
			maxRank = m.Rank
		}
	}
	for _, ad := range adapters {
		for _, lay := range ad.Layers {
			countBytes(lay.QProj)
			countBytes(lay.KProj)
			countBytes(lay.VProj)
			countBytes(lay.OProj)
			countBytes(lay.GateProj)
			countBytes(lay.UpProj)
			countBytes(lay.DownProj)
		}
	}
	if totalBytes == 0 {
		return nil
	}

	if cap(d.loraHostBytes) < totalBytes {
		d.loraHostBytes = make([]byte, totalBytes)
	} else {
		d.loraHostBytes = d.loraHostBytes[:totalBytes]
		clear(d.loraHostBytes)
	}
	hostSlab := d.loraHostBytes
	putF32Slice := func(off int, vals []float32) {
		for i, v := range vals {
			binary.LittleEndian.PutUint32(hostSlab[off+i*4:], math.Float32bits(v))
		}
	}

	gpuAdapters := make([]fastDecoderLoRAAdapterGPU, len(adapters))
	cursor := 0
	packMat := func(src *FastDecoderLoRAMatrix) *fastDecoderLoRAMatrixGPU {
		if src == nil {
			return nil
		}
		fmtStr := normalizeLoRAFormat(src.Format)
		if fmtStr == "q4" {
			gs := src.GroupSize
			if gs <= 0 {
				gs = 64
			}
			aOff := cursor
			copy(hostSlab[aOff:], src.AQ4)
			cursor += align16(len(src.AQ4))
			asOff := cursor
			putF32Slice(asOff, src.AScales)
			cursor += align16(len(src.AScales) * 4)
			bOff := cursor
			copy(hostSlab[bOff:], src.BQ4)
			cursor += align16(len(src.BQ4))
			bsOff := cursor
			putF32Slice(bsOff, src.BScales)
			cursor += align16(len(src.BScales) * 4)
			return &fastDecoderLoRAMatrixGPU{
				rank:       src.Rank,
				inDim:      src.InDim,
				outDim:     src.OutDim,
				format:     "q4",
				groupSize:  gs,
				aPtr:       uint64(aOff),
				aScalesPtr: uint64(asOff),
				bPtr:       uint64(bOff),
				bScalesPtr: uint64(bsOff),
			}
		}
		aOff := cursor
		putF32Slice(aOff, src.A)
		cursor += align16(len(src.A) * 4)
		bOff := cursor
		putF32Slice(bOff, src.B)
		cursor += align16(len(src.B) * 4)
		return &fastDecoderLoRAMatrixGPU{
			rank:   src.Rank,
			inDim:  src.InDim,
			outDim: src.OutDim,
			format: "f32",
			aPtr:   uint64(aOff),
			bPtr:   uint64(bOff),
		}
	}

	for ai, ad := range adapters {
		gpuAdapters[ai] = fastDecoderLoRAAdapterGPU{
			id:     ad.ID,
			scale:  ad.Scale,
			layers: make([]fastDecoderLoRALayerGPU, len(ad.Layers)),
		}
		for li, lay := range ad.Layers {
			gpuAdapters[ai].layers[li] = fastDecoderLoRALayerGPU{
				qProj:    packMat(lay.QProj),
				kProj:    packMat(lay.KProj),
				vProj:    packMat(lay.VProj),
				oProj:    packMat(lay.OProj),
				gateProj: packMat(lay.GateProj),
				upProj:   packMat(lay.UpProj),
				downProj: packMat(lay.DownProj),
			}
		}
	}

	slabBytes := len(hostSlab)
	slabPtr, err := uploadRawBytesCUDA(d.rt, unsafe.Pointer(&hostSlab[0]), slabBytes)
	if err != nil {
		return err
	}
	rebase := func(m *fastDecoderLoRAMatrixGPU) {
		if m != nil {
			m.aPtr += slabPtr
			m.bPtr += slabPtr
			if m.format == "q4" {
				m.aScalesPtr += slabPtr
				m.bScalesPtr += slabPtr
			}
		}
	}
	for ai := range gpuAdapters {
		for li := range gpuAdapters[ai].layers {
			gl := &gpuAdapters[ai].layers[li]
			rebase(gl.qProj)
			rebase(gl.kProj)
			rebase(gl.vProj)
			rebase(gl.oProj)
			rebase(gl.gateProj)
			rebase(gl.upProj)
			rebase(gl.downProj)
		}
	}

	d.loraSlabPtr = slabPtr
	d.activeLoRAs = gpuAdapters
	d.loraVRAMBytes = uint64(slabBytes)
	d.maxActiveRank = maxRank
	return nil
}

// ClearLoRA frees all active GPU LoRA adapter buffers.
func (d *FastDecoderCUDA) ClearLoRA() {
	if d == nil {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.freeActiveLoRALocked()
}

// LoRAVRAMBytes returns the total GPU VRAM bytes allocated for active LoRA adapters.
func (d *FastDecoderCUDA) LoRAVRAMBytes() uint64 {
	if d == nil {
		return 0
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return 0
	}
	return d.loraVRAMBytes
}

func (d *FastDecoderCUDA) applyLoRAGPU(
	stream uintptr,
	x, out uint64,
	m *fastDecoderLoRAMatrixGPU,
	scale float32,
	t, outDim, inDim int,
) error {
	if m == nil || m.rank <= 0 || scale == 0 {
		return nil
	}
	if m.inDim != inDim || m.outDim != outDim {
		return fmt.Errorf("applyLoRAGPU dim mismatch: matrix [%d -> %d], want [%d -> %d]", m.inDim, m.outDim, inDim, outDim)
	}
	if m.format == "q4" {
		gxA := uint32(t * ((m.rank + 3) / 4))
		if err := d.mod.LaunchTyped1D(stream, int(dikLoRAGemvAQ4), gxA, 128, []fastTypedArg{
			fastPtrArg(m.aPtr),
			fastPtrArg(m.aScalesPtr),
			fastPtrArg(x),
			fastPtrArg(d.dLoRATmp),
			fastIntArg(t),
			fastIntArg(m.rank),
			fastIntArg(inDim),
			fastIntArg(m.groupSize),
		}); err != nil {
			return err
		}
		gxB := uint32(t * ((outDim + 255) / 256))
		return d.mod.LaunchTyped1D(stream, int(dikLoRAGemvBAddQ4), gxB, 256, []fastTypedArg{
			fastPtrArg(m.bPtr),
			fastPtrArg(m.bScalesPtr),
			fastPtrArg(d.dLoRATmp),
			fastPtrArg(out),
			fastFloatArg(scale),
			fastIntArg(t),
			fastIntArg(outDim),
			fastIntArg(m.rank),
			fastIntArg(m.groupSize),
		})
	}
	if t == 1 {
		gxA := uint32((m.rank + 3) / 4)
		if err := d.mod.LaunchTyped1D(stream, int(dikLoRAGemvAF32), gxA, 128, []fastTypedArg{
			fastPtrArg(m.aPtr),
			fastPtrArg(x),
			fastPtrArg(d.dLoRATmp),
			fastIntArg(m.rank),
			fastIntArg(inDim),
		}); err != nil {
			return err
		}
		gxB := uint32((outDim + 255) / 256)
		return d.mod.LaunchTyped1D(stream, int(dikLoRAGemvBAddF32), gxB, 256, []fastTypedArg{
			fastPtrArg(m.bPtr),
			fastPtrArg(d.dLoRATmp),
			fastPtrArg(out),
			fastFloatArg(scale),
			fastIntArg(outDim),
			fastIntArg(m.rank),
		})
	}
	if err := d.lt.MatMulF32Pedantic(stream, x, m.aPtr, d.dLoRATmp, t, m.rank, inDim, false, true, 1.0, 0.0); err != nil {
		return err
	}
	return d.lt.MatMulF32Pedantic(stream, d.dLoRATmp, m.bPtr, out, t, outDim, m.rank, false, true, scale, 1.0)
}
