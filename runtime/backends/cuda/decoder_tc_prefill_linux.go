//go:build linux && cgo

package cuda

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"unsafe"

	/*
	#cgo CFLAGS: -I/usr/local/cuda/include -I${SRCDIR}
	#include <stdlib.h>
	#include <stdio.h>
	#include <string.h>
	#include <cuda.h>
	#include "eos_cuda_abi.h"

	static char* eosB2DupCuErr(const char* prefix, CUresult res) {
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

	static int eosDecGetSM(EosCudaRuntime* rt, int* major, int* minor) {
		if (rt == NULL) return 1;
		*major = rt->major;
		*minor = rt->minor;
		return 0;
	}

	static int eosB2HostAlloc(EosCudaRuntime* rt, size_t bytes, void** outPtr, char** err) {
		if (!rt || !rt->ctx) { *err = strdup("eosB2HostAlloc: nil runtime"); return 1; }
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosB2DupCuErr("cuCtxSetCurrent", r); return 1; }
		r = cuMemHostAlloc(outPtr, bytes, CU_MEMHOSTALLOC_PORTABLE);
		if (r != CUDA_SUCCESS) { *err = eosB2DupCuErr("cuMemHostAlloc", r); return 1; }
		return 0;
	}

	static void eosB2HostFree(EosCudaRuntime* rt, void* ptr) {
		if (!ptr) return;
		if (rt && rt->ctx) cuCtxSetCurrent(rt->ctx);
		cuMemFreeHost(ptr);
	}

	static int eosB2UploadAsync(EosCudaRuntime* rt, CUdeviceptr dst, const void* src, size_t bytes, uintptr_t streamHandle, char** err) {
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosB2DupCuErr("cuCtxSetCurrent", r); return 1; }
		r = cuMemcpyHtoDAsync(dst, src, bytes, (CUstream)streamHandle);
		if (r != CUDA_SUCCESS) { *err = eosB2DupCuErr("cuMemcpyHtoDAsync", r); return 1; }
		return 0;
	}

	static int eosB2DownloadAsync(EosCudaRuntime* rt, void* dst, CUdeviceptr src, size_t bytes, uintptr_t streamHandle, char** err) {
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosB2DupCuErr("cuCtxSetCurrent", r); return 1; }
		r = cuMemcpyDtoHAsync(dst, src, bytes, (CUstream)streamHandle);
		if (r != CUDA_SUCCESS) { *err = eosB2DupCuErr("cuMemcpyDtoHAsync", r); return 1; }
		return 0;
	}

	static int eosB2StreamSync(EosCudaRuntime* rt, uintptr_t streamHandle, char** err) {
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosB2DupCuErr("cuCtxSetCurrent", r); return 1; }
		r = cuStreamSynchronize((CUstream)streamHandle);
		if (r != CUDA_SUCCESS) { *err = eosB2DupCuErr("cuStreamSynchronize", r); return 1; }
		return 0;
	}

	static int eosB2BeginCapture(EosCudaRuntime* rt, uintptr_t streamHandle, char** err) {
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosB2DupCuErr("cuCtxSetCurrent", r); return 1; }
		r = cuStreamBeginCapture((CUstream)streamHandle, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
		if (r != CUDA_SUCCESS) { *err = eosB2DupCuErr("cuStreamBeginCapture", r); return 1; }
		return 0;
	}

	static int eosB2EndCapture(EosCudaRuntime* rt, uintptr_t streamHandle, CUgraph* outGraph, CUgraphExec* outExec, char** err) {
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosB2DupCuErr("cuCtxSetCurrent", r); return 1; }
		CUgraph g = NULL;
		r = cuStreamEndCapture((CUstream)streamHandle, &g);
		if (r != CUDA_SUCCESS) { *err = eosB2DupCuErr("cuStreamEndCapture", r); return 1; }
		CUgraphExec exec = NULL;
		r = cuGraphInstantiate(&exec, g, 0);
		if (r != CUDA_SUCCESS) {
			cuGraphDestroy(g);
			*err = eosB2DupCuErr("cuGraphInstantiate", r);
			return 1;
		}
		*outGraph = g;
		*outExec = exec;
		return 0;
	}

	static int eosB2LaunchGraph(EosCudaRuntime* rt, CUgraphExec exec, uintptr_t streamHandle, char** err) {
		CUresult r = cuCtxSetCurrent(rt->ctx);
		if (r != CUDA_SUCCESS) { *err = eosB2DupCuErr("cuCtxSetCurrent", r); return 1; }
		r = cuGraphLaunch(exec, (CUstream)streamHandle);
		if (r != CUDA_SUCCESS) { *err = eosB2DupCuErr("cuGraphLaunch", r); return 1; }
		return 0;
	}

	static void eosB2DestroyGraph(EosCudaRuntime* rt, CUgraph g, CUgraphExec exec) {
		if (rt && rt->ctx) cuCtxSetCurrent(rt->ctx);
		if (exec) cuGraphExecDestroy(exec);
		if (g) cuGraphDestroy(g);
	}
	*/
	"C"
)

const decoderB2TCSource = `
#ifndef NULL
#define NULL 0
#endif

static __device__ __forceinline__ float b2_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ int b2_q4_dp4a_32(uint4 p, int4 ev, int4 ov) {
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

static __device__ __forceinline__ int b2_q8_dp4a_16(uint4 w, int4 x) {
    int acc = __dp4a((int)w.x, x.x, 0);
    acc = __dp4a((int)w.y, x.y, acc);
    acc = __dp4a((int)w.z, x.z, acc);
    acc = __dp4a((int)w.w, x.w, acc);
    return acc;
}

static __device__ __forceinline__ void b2_quant_group64_q4(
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

static __device__ __forceinline__ void b2_quant_group64_q8(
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

extern "C" __global__ void eos_dec_rmsnorm_f32_b2(
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ normW,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int C,
    float eps
) {
    int b = (int)blockIdx.x;
    const float* x = (b == 0) ? x0 : x1;
    float* out = (b == 0) ? out0 : out1;
    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;
    bool vec4 = ((C & 3) == 0) && ((((size_t)x | (size_t)out | (size_t)normW) & 15) == 0);
    float vsum = 0.0f;
    if (vec4) {
        const float4* x4 = (const float4*)x;
        int C4 = C >> 2;
        for (int i = tid; i < C4; i += 256) {
            float4 v = x4[i];
            vsum = fmaf(v.x, v.x, vsum);
            vsum = fmaf(v.y, v.y, vsum);
            vsum = fmaf(v.z, v.z, vsum);
            vsum = fmaf(v.w, v.w, vsum);
        }
    } else {
        for (int c = tid; c < C; c += 256) {
            float v = x[c];
            vsum = fmaf(v, v, vsum);
        }
    }
    vsum = b2_warp_sum(vsum);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[warpId] = vsum;
    __syncthreads();
    if (warpId == 0) {
        float val = (lane < 8) ? sWarp[lane] : 0.0f;
        val = b2_warp_sum(val);
        if (lane == 0) sWarp[0] = rsqrtf(val / (float)C + eps);
    }
    __syncthreads();
    float invRms = sWarp[0];
    if (vec4) {
        const float4* x4 = (const float4*)x;
        const float4* w4 = (const float4*)normW;
        float4* o4 = (float4*)out;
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
            out[c] = x[c] * invRms * __ldg(normW + c);
        }
    }
}

extern "C" __global__ void eos_dec_add_rmsnorm_f32_b2(
    float* __restrict__ x0,
    const float* __restrict__ delta0,
    float* __restrict__ x1,
    const float* __restrict__ delta1,
    const float* __restrict__ normW,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int C,
    float eps
) {
    int b = (int)blockIdx.x;
    float* x = (b == 0) ? x0 : x1;
    const float* delta = (b == 0) ? delta0 : delta1;
    float* out = (b == 0) ? out0 : out1;
    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;
    bool vec4 = ((C & 3) == 0) && ((((size_t)x | (size_t)delta | (size_t)out | (size_t)normW) & 15) == 0);
    float vsum = 0.0f;
    if (vec4) {
        float4* x4 = (float4*)x;
        const float4* d4 = (const float4*)delta;
        int C4 = C >> 2;
        for (int i = tid; i < C4; i += 256) {
            float4 xv = x4[i];
            float4 dv = __ldg(d4 + i);
            float4 s;
            s.x = xv.x + dv.x; s.y = xv.y + dv.y; s.z = xv.z + dv.z; s.w = xv.w + dv.w;
            x4[i] = s;
            vsum = fmaf(s.x, s.x, vsum);
            vsum = fmaf(s.y, s.y, vsum);
            vsum = fmaf(s.z, s.z, vsum);
            vsum = fmaf(s.w, s.w, vsum);
        }
    } else {
        for (int c = tid; c < C; c += 256) {
            float s = x[c] + __ldg(delta + c);
            x[c] = s;
            vsum = fmaf(s, s, vsum);
        }
    }
    vsum = b2_warp_sum(vsum);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[warpId] = vsum;
    __syncthreads();
    if (warpId == 0) {
        float val = (lane < 8) ? sWarp[lane] : 0.0f;
        val = b2_warp_sum(val);
        if (lane == 0) sWarp[0] = rsqrtf(val / (float)C + eps);
    }
    __syncthreads();
    float invRms = sWarp[0];
    if (vec4) {
        const float4* x4 = (const float4*)x;
        const float4* w4 = (const float4*)normW;
        float4* o4 = (float4*)out;
        int C4 = C >> 2;
        for (int i = tid; i < C4; i += 256) {
            float4 v = x4[i];
            float4 g = __ldg(w4 + i);
            float4 r;
            r.x = v.x * invRms * g.x; r.y = v.y * invRms * g.y;
            r.z = v.z * invRms * g.z; r.w = v.w * invRms * g.w;
            o4[i] = r;
        }
    } else {
        for (int c = tid; c < C; c += 256) {
            out[c] = x[c] * invRms * __ldg(normW + c);
        }
    }
}

extern "C" __global__ void eos_dec_add_rmsnorm_q4_f32_b2(
    float* __restrict__ x0,
    const float* __restrict__ delta0,
    float* __restrict__ x1,
    const float* __restrict__ delta1,
    const float* __restrict__ normW,
    float* __restrict__ out0,
    float* __restrict__ out1,
    signed char* __restrict__ xe0,
    signed char* __restrict__ xo0,
    float* __restrict__ xs0,
    float* __restrict__ xsum0,
    signed char* __restrict__ xe1,
    signed char* __restrict__ xo1,
    float* __restrict__ xs1,
    float* __restrict__ xsum1,
    int C,
    float eps
) {
    int b = (int)blockIdx.x;
    float* x = (b == 0) ? x0 : x1;
    const float* delta = (b == 0) ? delta0 : delta1;
    float* out = (b == 0) ? out0 : out1;
    signed char* xe = (b == 0) ? xe0 : xe1;
    signed char* xo = (b == 0) ? xo0 : xo1;
    float* xs = (b == 0) ? xs0 : xs1;
    float* xsum = (b == 0) ? xsum0 : xsum1;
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
        s.x = xv.x + dv.x; s.y = xv.y + dv.y; s.z = xv.z + dv.z; s.w = xv.w + dv.w;
        x4[i] = s;
        vsum = fmaf(s.x, s.x, vsum);
        vsum = fmaf(s.y, s.y, vsum);
        vsum = fmaf(s.z, s.z, vsum);
        vsum = fmaf(s.w, s.w, vsum);
    }
    vsum = b2_warp_sum(vsum);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[warpId] = vsum;
    __syncthreads();
    if (warpId == 0) {
        float val = (lane < 8) ? sWarp[lane] : 0.0f;
        val = b2_warp_sum(val);
        if (lane == 0) sWarp[0] = rsqrtf(val / (float)C + eps);
    }
    __syncthreads();
    float invRms = sWarp[0];
    const float4* w4 = (const float4*)normW;
    float4* o4 = (float4*)out;
    for (int i = tid; i < C4; i += 256) {
        float4 v = x4[i];
        float4 g = __ldg(w4 + i);
        float4 r;
        r.x = v.x * invRms * g.x; r.y = v.y * invRms * g.y;
        r.z = v.z * invRms * g.z; r.w = v.w * invRms * g.w;
        o4[i] = r;
    }
    __syncthreads();
    int nGroups = C >> 6;
    for (int g = warpId; g < nGroups; g += 8) {
        b2_quant_group64_q4(out, xe, xo, xs, xsum, g, lane);
    }
}

extern "C" __global__ void eos_dec_add_rmsnorm_q8_f32_b2(
    float* __restrict__ x0,
    const float* __restrict__ delta0,
    float* __restrict__ x1,
    const float* __restrict__ delta1,
    const float* __restrict__ normW,
    float* __restrict__ out0,
    float* __restrict__ out1,
    signed char* __restrict__ qx0,
    float* __restrict__ xs0,
    signed char* __restrict__ qx1,
    float* __restrict__ xs1,
    int C,
    float eps
) {
    int b = (int)blockIdx.x;
    float* x = (b == 0) ? x0 : x1;
    const float* delta = (b == 0) ? delta0 : delta1;
    float* out = (b == 0) ? out0 : out1;
    signed char* qx = (b == 0) ? qx0 : qx1;
    float* xs = (b == 0) ? xs0 : xs1;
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
        s.x = xv.x + dv.x; s.y = xv.y + dv.y; s.z = xv.z + dv.z; s.w = xv.w + dv.w;
        x4[i] = s;
        vsum = fmaf(s.x, s.x, vsum);
        vsum = fmaf(s.y, s.y, vsum);
        vsum = fmaf(s.z, s.z, vsum);
        vsum = fmaf(s.w, s.w, vsum);
    }
    vsum = b2_warp_sum(vsum);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[warpId] = vsum;
    __syncthreads();
    if (warpId == 0) {
        float val = (lane < 8) ? sWarp[lane] : 0.0f;
        val = b2_warp_sum(val);
        if (lane == 0) sWarp[0] = rsqrtf(val / (float)C + eps);
    }
    __syncthreads();
    float invRms = sWarp[0];
    const float4* w4 = (const float4*)normW;
    float4* o4 = (float4*)out;
    for (int i = tid; i < C4; i += 256) {
        float4 v = x4[i];
        float4 g = __ldg(w4 + i);
        float4 r;
        r.x = v.x * invRms * g.x; r.y = v.y * invRms * g.y;
        r.z = v.z * invRms * g.z; r.w = v.w * invRms * g.w;
        o4[i] = r;
    }
    __syncthreads();
    int nGroups = C >> 6;
    for (int g = warpId; g < nGroups; g += 8) {
        b2_quant_group64_q8(out, qx, xs, g, lane);
    }
}

extern "C" __global__ void eos_dec_quant_x_q4_64_b2(
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    signed char* __restrict__ xe0,
    signed char* __restrict__ xo0,
    float* __restrict__ xs0,
    float* __restrict__ xsum0,
    signed char* __restrict__ xe1,
    signed char* __restrict__ xo1,
    float* __restrict__ xs1,
    float* __restrict__ xsum1,
    int cols
) {
    int nGroups = cols >> 6;
    int idx = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    if (idx >= nGroups * 2) return;
    int lane = (int)(threadIdx.x & 31);
    if (idx < nGroups) {
        b2_quant_group64_q4(x0, xe0, xo0, xs0, xsum0, idx, lane);
    } else {
        b2_quant_group64_q4(x1, xe1, xo1, xs1, xsum1, idx - nGroups, lane);
    }
}

extern "C" __global__ void eos_dec_quant_x_q8_64_b2(
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    signed char* __restrict__ qx0,
    float* __restrict__ xs0,
    signed char* __restrict__ qx1,
    float* __restrict__ xs1,
    int cols
) {
    int nGroups = cols >> 6;
    int idx = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    if (idx >= nGroups * 2) return;
    int lane = (int)(threadIdx.x & 31);
    if (idx < nGroups) {
        b2_quant_group64_q8(x0, qx0, xs0, idx, lane);
    } else {
        b2_quant_group64_q8(x1, qx1, xs1, idx - nGroups, lane);
    }
}

// ---------- Fused B=2 GEMV Kernels (read each weight matrix ONCE for both branches) ----------

extern "C" __global__ void eos_dec_gemv_f32_b2(
    const float* __restrict__ W,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ bias,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int rows,
    int cols
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r0 = (int)blockIdx.x * 8 + warpId * 2;
    if (r0 >= rows) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);
    const float* w0 = W + (size_t)r0 * (size_t)cols;
    const float* w1 = has1 ? (W + (size_t)r1 * (size_t)cols) : w0;
    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    bool vec4 = ((cols & 3) == 0) && ((((size_t)w0 | (size_t)w1 | (size_t)x0 | (size_t)x1) & 15) == 0);
    if (vec4) {
        const float4* w0v = (const float4*)w0;
        const float4* w1v = (const float4*)w1;
        const float4* x0v = (const float4*)x0;
        const float4* x1v = (const float4*)x1;
        int cols4 = cols >> 2;
        for (int i = lane; i < cols4; i += 32) {
            float4 a = __ldg(w0v + i);
            float4 xv0 = __ldg(x0v + i);
            float4 xv1 = __ldg(x1v + i);
            s00 = fmaf(a.x, xv0.x, fmaf(a.y, xv0.y, fmaf(a.z, xv0.z, fmaf(a.w, xv0.w, s00))));
            s01 = fmaf(a.x, xv1.x, fmaf(a.y, xv1.y, fmaf(a.z, xv1.z, fmaf(a.w, xv1.w, s01))));
            if (has1) {
                float4 b = __ldg(w1v + i);
                s10 = fmaf(b.x, xv0.x, fmaf(b.y, xv0.y, fmaf(b.z, xv0.z, fmaf(b.w, xv0.w, s10))));
                s11 = fmaf(b.x, xv1.x, fmaf(b.y, xv1.y, fmaf(b.z, xv1.z, fmaf(b.w, xv1.w, s11))));
            }
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float a = __ldg(w0 + c);
            float xv0 = __ldg(x0 + c);
            float xv1 = __ldg(x1 + c);
            s00 = fmaf(a, xv0, s00);
            s01 = fmaf(a, xv1, s01);
            if (has1) {
                float b = __ldg(w1 + c);
                s10 = fmaf(b, xv0, s10);
                s11 = fmaf(b, xv1, s11);
            }
        }
    }
    s00 = b2_warp_sum(s00);
    s01 = b2_warp_sum(s01);
    if (has1) { s10 = b2_warp_sum(s10); s11 = b2_warp_sum(s11); }
    if (lane == 0) {
        float b0 = (bias != NULL) ? __ldg(bias + r0) : 0.0f;
        out0[r0] = s00 + b0;
        out1[r0] = s01 + b0;
        if (has1) {
            float b1 = (bias != NULL) ? __ldg(bias + r1) : 0.0f;
            out0[r1] = s10 + b1;
            out1[r1] = s11 + b1;
        }
    }
}

extern "C" __global__ void eos_dec_gemv_q8_b2(
    const signed char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ bias,
    float* __restrict__ out0,
    float* __restrict__ out1,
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
    int gpr = (cols + groupSize - 1) / groupSize;
    const signed char* w0 = W + (size_t)r0 * (size_t)cols;
    const signed char* w1 = has1 ? (W + (size_t)r1 * (size_t)cols) : w0;
    const float* sc0 = scales + (size_t)r0 * (size_t)gpr;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)gpr) : sc0;
    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    bool perRow = (gpr == 1);
    for (int c = lane; c < cols; c += 32) {
        int g = perRow ? 0 : (c / groupSize);
        float a = (float)__ldg(w0 + c) * __ldg(sc0 + g);
        float xv0 = __ldg(x0 + c);
        float xv1 = __ldg(x1 + c);
        s00 = fmaf(a, xv0, s00);
        s01 = fmaf(a, xv1, s01);
        if (has1) {
            float b = (float)__ldg(w1 + c) * __ldg(sc1 + g);
            s10 = fmaf(b, xv0, s10);
            s11 = fmaf(b, xv1, s11);
        }
    }
    s00 = b2_warp_sum(s00);
    s01 = b2_warp_sum(s01);
    if (has1) { s10 = b2_warp_sum(s10); s11 = b2_warp_sum(s11); }
    if (lane == 0) {
        float b0 = (bias != NULL) ? __ldg(bias + r0) : 0.0f;
        out0[r0] = s00 + b0;
        out1[r0] = s01 + b0;
        if (has1) {
            float b1 = (bias != NULL) ? __ldg(bias + r1) : 0.0f;
            out0[r1] = s10 + b1;
            out1[r1] = s11 + b1;
        }
    }
}

extern "C" __global__ void eos_dec_gemv_q4_b2(
    const unsigned char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ bias,
    float* __restrict__ out0,
    float* __restrict__ out1,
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
    int bpr = (cols + 1) >> 1;
    int gpr = (cols + groupSize - 1) / groupSize;
    const unsigned char* w0 = W + (size_t)r0 * (size_t)bpr;
    const unsigned char* w1 = has1 ? (W + (size_t)r1 * (size_t)bpr) : w0;
    const float* sc0 = scales + (size_t)r0 * (size_t)gpr;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)gpr) : sc0;
    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    bool perRow = (gpr == 1);
    for (int c = lane; c < cols; c += 32) {
        int g = perRow ? 0 : (c / groupSize);
        unsigned char p0 = __ldg(w0 + (c >> 1));
        int nib0 = ((c & 1) == 0) ? (p0 & 0x0F) : (p0 >> 4);
        float a = (float)(nib0 - 8) * __ldg(sc0 + g);
        float xv0 = __ldg(x0 + c);
        float xv1 = __ldg(x1 + c);
        s00 = fmaf(a, xv0, s00);
        s01 = fmaf(a, xv1, s01);
        if (has1) {
            unsigned char p1 = __ldg(w1 + (c >> 1));
            int nib1 = ((c & 1) == 0) ? (p1 & 0x0F) : (p1 >> 4);
            float b = (float)(nib1 - 8) * __ldg(sc1 + g);
            s10 = fmaf(b, xv0, s10);
            s11 = fmaf(b, xv1, s11);
        }
    }
    s00 = b2_warp_sum(s00);
    s01 = b2_warp_sum(s01);
    if (has1) { s10 = b2_warp_sum(s10); s11 = b2_warp_sum(s11); }
    if (lane == 0) {
        float b0 = (bias != NULL) ? __ldg(bias + r0) : 0.0f;
        out0[r0] = s00 + b0;
        out1[r0] = s01 + b0;
        if (has1) {
            float b1 = (bias != NULL) ? __ldg(bias + r1) : 0.0f;
            out0[r1] = s10 + b1;
            out1[r1] = s11 + b1;
        }
    }
}

extern "C" __global__ void eos_dec_gemv_q4_dp4a_b2(
    const unsigned char* __restrict__ W,
    const float* __restrict__ scales,
    const int* __restrict__ xe0,
    const int* __restrict__ xo0,
    const float* __restrict__ xs0,
    const float* __restrict__ xsum0,
    const int* __restrict__ xe1,
    const int* __restrict__ xo1,
    const float* __restrict__ xs1,
    const float* __restrict__ xsum1,
    const float* __restrict__ bias,
    float* __restrict__ out0,
    float* __restrict__ out1,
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
    const uint4* row0 = (const uint4*)(W + (size_t)r0 * (size_t)bpr);
    const uint4* row1 = has1 ? (const uint4*)(W + (size_t)r1 * (size_t)bpr) : row0;
    const float* sc0 = scales + (size_t)r0 * (size_t)gpr;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)gpr) : sc0;
    const int4* xe0v = (const int4*)xe0;
    const int4* xo0v = (const int4*)xo0;
    const int4* xe1v = (const int4*)xe1;
    const int4* xo1v = (const int4*)xo1;
    int cols32 = cols >> 5;
    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    for (int i = lane; i < cols32; i += 32) {
        int4 ev0 = __ldg(xe0v + i);
        int4 ov0 = __ldg(xo0v + i);
        int4 ev1 = __ldg(xe1v + i);
        int4 ov1 = __ldg(xo1v + i);
        int g = i >> 1;
        float xsc0 = __ldg(xs0 + g);
        float xb0 = __ldg(xsum0 + i);
        float xsc1 = __ldg(xs1 + g);
        float xb1 = __ldg(xsum1 + i);
        uint4 p0 = __ldg(row0 + i);
        float ws0 = __ldg(sc0 + g);
        s00 = fmaf(fmaf((float)b2_q4_dp4a_32(p0, ev0, ov0), xsc0, -xb0), ws0, s00);
        s01 = fmaf(fmaf((float)b2_q4_dp4a_32(p0, ev1, ov1), xsc1, -xb1), ws0, s01);
        if (has1) {
            uint4 p1 = __ldg(row1 + i);
            float ws1 = __ldg(sc1 + g);
            s10 = fmaf(fmaf((float)b2_q4_dp4a_32(p1, ev0, ov0), xsc0, -xb0), ws1, s10);
            s11 = fmaf(fmaf((float)b2_q4_dp4a_32(p1, ev1, ov1), xsc1, -xb1), ws1, s11);
        }
    }
    s00 = b2_warp_sum(s00);
    s01 = b2_warp_sum(s01);
    if (has1) { s10 = b2_warp_sum(s10); s11 = b2_warp_sum(s11); }
    if (lane == 0) {
        float b0 = (bias != NULL) ? __ldg(bias + r0) : 0.0f;
        out0[r0] = s00 + b0;
        out1[r0] = s01 + b0;
        if (has1) {
            float b1 = (bias != NULL) ? __ldg(bias + r1) : 0.0f;
            out0[r1] = s10 + b1;
            out1[r1] = s11 + b1;
        }
    }
}

extern "C" __global__ void eos_dec_gemv_qkv_q4_dp4a_b2(
    const unsigned char* __restrict__ wQ,
    const float* __restrict__ sQ,
    const float* __restrict__ bQ,
    const unsigned char* __restrict__ wK,
    const float* __restrict__ sK,
    const float* __restrict__ bK,
    const unsigned char* __restrict__ wV,
    const float* __restrict__ sV,
    const float* __restrict__ bV,
    const int* __restrict__ xe0,
    const int* __restrict__ xo0,
    const float* __restrict__ xs0,
    const float* __restrict__ xsum0,
    const int* __restrict__ xe1,
    const int* __restrict__ xo1,
    const float* __restrict__ xs1,
    const float* __restrict__ xsum1,
    float* __restrict__ outQ0,
    float* __restrict__ outK0,
    float* __restrict__ outV0,
    float* __restrict__ outQ1,
    float* __restrict__ outK1,
    float* __restrict__ outV1,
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
    float* out0;
    float* out1;
    int r0, rows;
    if (gr0 < qDim) {
        W = wQ; scales = sQ; bias = bQ; out0 = outQ0; out1 = outQ1; r0 = gr0; rows = qDim;
    } else if (gr0 < qDim + kvDim) {
        W = wK; scales = sK; bias = bK; out0 = outK0; out1 = outK1; r0 = gr0 - qDim; rows = kvDim;
    } else {
        W = wV; scales = sV; bias = bV; out0 = outV0; out1 = outV1; r0 = gr0 - qDim - kvDim; rows = kvDim;
    }
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);
    int bpr = cols >> 1;
    int gpr = cols >> 6;
    const uint4* row0 = (const uint4*)(W + (size_t)r0 * (size_t)bpr);
    const uint4* row1 = has1 ? (const uint4*)(W + (size_t)r1 * (size_t)bpr) : row0;
    const float* sc0 = scales + (size_t)r0 * (size_t)gpr;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)gpr) : sc0;
    const int4* xe0v = (const int4*)xe0;
    const int4* xo0v = (const int4*)xo0;
    const int4* xe1v = (const int4*)xe1;
    const int4* xo1v = (const int4*)xo1;
    int cols32 = cols >> 5;
    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    for (int i = lane; i < cols32; i += 32) {
        int4 ev0 = __ldg(xe0v + i);
        int4 ov0 = __ldg(xo0v + i);
        int4 ev1 = __ldg(xe1v + i);
        int4 ov1 = __ldg(xo1v + i);
        int g = i >> 1;
        float xsc0 = __ldg(xs0 + g);
        float xb0 = __ldg(xsum0 + i);
        float xsc1 = __ldg(xs1 + g);
        float xb1 = __ldg(xsum1 + i);
        uint4 p0 = __ldg(row0 + i);
        float ws0 = __ldg(sc0 + g);
        s00 = fmaf(fmaf((float)b2_q4_dp4a_32(p0, ev0, ov0), xsc0, -xb0), ws0, s00);
        s01 = fmaf(fmaf((float)b2_q4_dp4a_32(p0, ev1, ov1), xsc1, -xb1), ws0, s01);
        if (has1) {
            uint4 p1 = __ldg(row1 + i);
            float ws1 = __ldg(sc1 + g);
            s10 = fmaf(fmaf((float)b2_q4_dp4a_32(p1, ev0, ov0), xsc0, -xb0), ws1, s10);
            s11 = fmaf(fmaf((float)b2_q4_dp4a_32(p1, ev1, ov1), xsc1, -xb1), ws1, s11);
        }
    }
    s00 = b2_warp_sum(s00);
    s01 = b2_warp_sum(s01);
    if (has1) { s10 = b2_warp_sum(s10); s11 = b2_warp_sum(s11); }
    if (lane == 0) {
        float b0 = (bias != NULL) ? __ldg(bias + r0) : 0.0f;
        out0[r0] = s00 + b0;
        out1[r0] = s01 + b0;
        if (has1) {
            float b1 = (bias != NULL) ? __ldg(bias + r1) : 0.0f;
            out0[r1] = s10 + b1;
            out1[r1] = s11 + b1;
        }
    }
}

extern "C" __global__ void eos_dec_gemv_gate_up_swiglu_q4_dp4a_b2(
    const unsigned char* __restrict__ wGate,
    const float* __restrict__ sGate,
    const unsigned char* __restrict__ wUp,
    const float* __restrict__ sUp,
    const int* __restrict__ xe0,
    const int* __restrict__ xo0,
    const float* __restrict__ xs0,
    const float* __restrict__ xsum0,
    const int* __restrict__ xe1,
    const int* __restrict__ xo1,
    const float* __restrict__ xs1,
    const float* __restrict__ xsum1,
    float* __restrict__ out0,
    float* __restrict__ out1,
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
    const int4* xe0v = (const int4*)xe0;
    const int4* xo0v = (const int4*)xo0;
    const int4* xe1v = (const int4*)xe1;
    const int4* xo1v = (const int4*)xo1;
    int cols32 = cols >> 5;
    float g00 = 0.0f, g01 = 0.0f, u00 = 0.0f, u01 = 0.0f;
    float g10 = 0.0f, g11 = 0.0f, u10 = 0.0f, u11 = 0.0f;
    for (int i = lane; i < cols32; i += 32) {
        int4 ev0 = __ldg(xe0v + i);
        int4 ov0 = __ldg(xo0v + i);
        int4 ev1 = __ldg(xe1v + i);
        int4 ov1 = __ldg(xo1v + i);
        int g = i >> 1;
        float xsc0 = __ldg(xs0 + g);
        float xb0 = __ldg(xsum0 + i);
        float xsc1 = __ldg(xs1 + g);
        float xb1 = __ldg(xsum1 + i);
        uint4 gp0 = __ldg(gRow0 + i);
        uint4 up0 = __ldg(uRow0 + i);
        float gs0 = __ldg(gSc0 + g);
        float us0 = __ldg(uSc0 + g);
        g00 = fmaf(fmaf((float)b2_q4_dp4a_32(gp0, ev0, ov0), xsc0, -xb0), gs0, g00);
        g01 = fmaf(fmaf((float)b2_q4_dp4a_32(gp0, ev1, ov1), xsc1, -xb1), gs0, g01);
        u00 = fmaf(fmaf((float)b2_q4_dp4a_32(up0, ev0, ov0), xsc0, -xb0), us0, u00);
        u01 = fmaf(fmaf((float)b2_q4_dp4a_32(up0, ev1, ov1), xsc1, -xb1), us0, u01);
        if (has1) {
            uint4 gp1 = __ldg(gRow1 + i);
            uint4 up1 = __ldg(uRow1 + i);
            float gs1 = __ldg(gSc1 + g);
            float us1 = __ldg(uSc1 + g);
            g10 = fmaf(fmaf((float)b2_q4_dp4a_32(gp1, ev0, ov0), xsc0, -xb0), gs1, g10);
            g11 = fmaf(fmaf((float)b2_q4_dp4a_32(gp1, ev1, ov1), xsc1, -xb1), gs1, g11);
            u10 = fmaf(fmaf((float)b2_q4_dp4a_32(up1, ev0, ov0), xsc0, -xb0), us1, u10);
            u11 = fmaf(fmaf((float)b2_q4_dp4a_32(up1, ev1, ov1), xsc1, -xb1), us1, u11);
        }
    }
    g00 = b2_warp_sum(g00); g01 = b2_warp_sum(g01);
    u00 = b2_warp_sum(u00); u01 = b2_warp_sum(u01);
    if (has1) {
        g10 = b2_warp_sum(g10); g11 = b2_warp_sum(g11);
        u10 = b2_warp_sum(u10); u11 = b2_warp_sum(u11);
    }
    if (lane == 0) {
        out0[r0] = (g00 / (1.0f + expf(-g00))) * u00;
        out1[r0] = (g01 / (1.0f + expf(-g01))) * u01;
        if (has1) {
            out0[r1] = (g10 / (1.0f + expf(-g10))) * u10;
            out1[r1] = (g11 / (1.0f + expf(-g11))) * u11;
        }
    }
}

extern "C" __global__ void eos_dec_gemv_q8_dp4a_b2(
    const signed char* __restrict__ W,
    const float* __restrict__ scales,
    const int* __restrict__ qx0,
    const float* __restrict__ xs0,
    const int* __restrict__ qx1,
    const float* __restrict__ xs1,
    const float* __restrict__ bias,
    float* __restrict__ out0,
    float* __restrict__ out1,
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
    const uint4* row0 = (const uint4*)(W + (size_t)r0 * (size_t)cols);
    const uint4* row1 = has1 ? (const uint4*)(W + (size_t)r1 * (size_t)cols) : row0;
    const float* sc0 = scales + (size_t)r0 * (size_t)gpr;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)gpr) : sc0;
    const int4* qx0v = (const int4*)qx0;
    const int4* qx1v = (const int4*)qx1;
    int cols16 = cols >> 4;
    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    for (int i = lane; i < cols16; i += 32) {
        int4 xv0 = __ldg(qx0v + i);
        int4 xv1 = __ldg(qx1v + i);
        int g = i >> 2;
        float xsc0 = __ldg(xs0 + g);
        float xsc1 = __ldg(xs1 + g);
        uint4 p0 = __ldg(row0 + i);
        float ws0 = __ldg(sc0 + g);
        s00 = fmaf((float)b2_q8_dp4a_16(p0, xv0), xsc0 * ws0, s00);
        s01 = fmaf((float)b2_q8_dp4a_16(p0, xv1), xsc1 * ws0, s01);
        if (has1) {
            uint4 p1 = __ldg(row1 + i);
            float ws1 = __ldg(sc1 + g);
            s10 = fmaf((float)b2_q8_dp4a_16(p1, xv0), xsc0 * ws1, s10);
            s11 = fmaf((float)b2_q8_dp4a_16(p1, xv1), xsc1 * ws1, s11);
        }
    }
    s00 = b2_warp_sum(s00);
    s01 = b2_warp_sum(s01);
    if (has1) { s10 = b2_warp_sum(s10); s11 = b2_warp_sum(s11); }
    if (lane == 0) {
        float b0 = (bias != NULL) ? __ldg(bias + r0) : 0.0f;
        out0[r0] = s00 + b0;
        out1[r0] = s01 + b0;
        if (has1) {
            float b1 = (bias != NULL) ? __ldg(bias + r1) : 0.0f;
            out0[r1] = s10 + b1;
            out1[r1] = s11 + b1;
        }
    }
}

extern "C" __global__ void eos_dec_gemv_qkv_q8_dp4a_b2(
    const signed char* __restrict__ wQ,
    const float* __restrict__ sQ,
    const float* __restrict__ bQ,
    const signed char* __restrict__ wK,
    const float* __restrict__ sK,
    const float* __restrict__ bK,
    const signed char* __restrict__ wV,
    const float* __restrict__ sV,
    const float* __restrict__ bV,
    const int* __restrict__ qx0,
    const float* __restrict__ xs0,
    const int* __restrict__ qx1,
    const float* __restrict__ xs1,
    float* __restrict__ outQ0,
    float* __restrict__ outK0,
    float* __restrict__ outV0,
    float* __restrict__ outQ1,
    float* __restrict__ outK1,
    float* __restrict__ outV1,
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
    float* out0;
    float* out1;
    int r0, rows;
    if (gr0 < qDim) {
        W = wQ; scales = sQ; bias = bQ; out0 = outQ0; out1 = outQ1; r0 = gr0; rows = qDim;
    } else if (gr0 < qDim + kvDim) {
        W = wK; scales = sK; bias = bK; out0 = outK0; out1 = outK1; r0 = gr0 - qDim; rows = kvDim;
    } else {
        W = wV; scales = sV; bias = bV; out0 = outV0; out1 = outV1; r0 = gr0 - qDim - kvDim; rows = kvDim;
    }
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);
    int gpr = cols >> 6;
    const uint4* row0 = (const uint4*)(W + (size_t)r0 * (size_t)cols);
    const uint4* row1 = has1 ? (const uint4*)(W + (size_t)r1 * (size_t)cols) : row0;
    const float* sc0 = scales + (size_t)r0 * (size_t)gpr;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)gpr) : sc0;
    const int4* qx0v = (const int4*)qx0;
    const int4* qx1v = (const int4*)qx1;
    int cols16 = cols >> 4;
    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    for (int i = lane; i < cols16; i += 32) {
        int4 xv0 = __ldg(qx0v + i);
        int4 xv1 = __ldg(qx1v + i);
        int g = i >> 2;
        float xsc0 = __ldg(xs0 + g);
        float xsc1 = __ldg(xs1 + g);
        uint4 p0 = __ldg(row0 + i);
        float ws0 = __ldg(sc0 + g);
        s00 = fmaf((float)b2_q8_dp4a_16(p0, xv0), xsc0 * ws0, s00);
        s01 = fmaf((float)b2_q8_dp4a_16(p0, xv1), xsc1 * ws0, s01);
        if (has1) {
            uint4 p1 = __ldg(row1 + i);
            float ws1 = __ldg(sc1 + g);
            s10 = fmaf((float)b2_q8_dp4a_16(p1, xv0), xsc0 * ws1, s10);
            s11 = fmaf((float)b2_q8_dp4a_16(p1, xv1), xsc1 * ws1, s11);
        }
    }
    s00 = b2_warp_sum(s00);
    s01 = b2_warp_sum(s01);
    if (has1) { s10 = b2_warp_sum(s10); s11 = b2_warp_sum(s11); }
    if (lane == 0) {
        float b0 = (bias != NULL) ? __ldg(bias + r0) : 0.0f;
        out0[r0] = s00 + b0;
        out1[r0] = s01 + b0;
        if (has1) {
            float b1 = (bias != NULL) ? __ldg(bias + r1) : 0.0f;
            out0[r1] = s10 + b1;
            out1[r1] = s11 + b1;
        }
    }
}

extern "C" __global__ void eos_dec_gemv_gate_up_swiglu_q8_dp4a_b2(
    const signed char* __restrict__ wGate,
    const float* __restrict__ sGate,
    const signed char* __restrict__ wUp,
    const float* __restrict__ sUp,
    const int* __restrict__ qx0,
    const float* __restrict__ xs0,
    const int* __restrict__ qx1,
    const float* __restrict__ xs1,
    float* __restrict__ out0,
    float* __restrict__ out1,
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
    const int4* qx0v = (const int4*)qx0;
    const int4* qx1v = (const int4*)qx1;
    int cols16 = cols >> 4;
    float g00 = 0.0f, g01 = 0.0f, u00 = 0.0f, u01 = 0.0f;
    float g10 = 0.0f, g11 = 0.0f, u10 = 0.0f, u11 = 0.0f;
    for (int i = lane; i < cols16; i += 32) {
        int4 xv0 = __ldg(qx0v + i);
        int4 xv1 = __ldg(qx1v + i);
        int g = i >> 2;
        float xsc0 = __ldg(xs0 + g);
        float xsc1 = __ldg(xs1 + g);
        uint4 gp0 = __ldg(gRow0 + i);
        uint4 up0 = __ldg(uRow0 + i);
        float gs0 = __ldg(gSc0 + g);
        float us0 = __ldg(uSc0 + g);
        g00 = fmaf((float)b2_q8_dp4a_16(gp0, xv0), xsc0 * gs0, g00);
        g01 = fmaf((float)b2_q8_dp4a_16(gp0, xv1), xsc1 * gs0, g01);
        u00 = fmaf((float)b2_q8_dp4a_16(up0, xv0), xsc0 * us0, u00);
        u01 = fmaf((float)b2_q8_dp4a_16(up0, xv1), xsc1 * us0, u01);
        if (has1) {
            uint4 gp1 = __ldg(gRow1 + i);
            uint4 up1 = __ldg(uRow1 + i);
            float gs1 = __ldg(gSc1 + g);
            float us1 = __ldg(uSc1 + g);
            g10 = fmaf((float)b2_q8_dp4a_16(gp1, xv0), xsc0 * gs1, g10);
            g11 = fmaf((float)b2_q8_dp4a_16(gp1, xv1), xsc1 * gs1, g11);
            u10 = fmaf((float)b2_q8_dp4a_16(up1, xv0), xsc0 * us1, u10);
            u11 = fmaf((float)b2_q8_dp4a_16(up1, xv1), xsc1 * us1, u11);
        }
    }
    g00 = b2_warp_sum(g00); g01 = b2_warp_sum(g01);
    u00 = b2_warp_sum(u00); u01 = b2_warp_sum(u01);
    if (has1) {
        g10 = b2_warp_sum(g10); g11 = b2_warp_sum(g11);
        u10 = b2_warp_sum(u10); u11 = b2_warp_sum(u11);
    }
    if (lane == 0) {
        out0[r0] = (g00 / (1.0f + expf(-g00))) * u00;
        out1[r0] = (g01 / (1.0f + expf(-g01))) * u01;
        if (has1) {
            out0[r1] = (g10 / (1.0f + expf(-g10))) * u10;
            out1[r1] = (g11 / (1.0f + expf(-g11))) * u11;
        }
    }
}

extern "C" __global__ void eos_dec_swiglu_f32_b2(
    float* __restrict__ g0,
    const float* __restrict__ u0,
    float* __restrict__ g1,
    const float* __restrict__ u1,
    int n
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) return;
    float a = g0[idx];
    g0[idx] = (a / (1.0f + expf(-a))) * u0[idx];
    float b = g1[idx];
    g1[idx] = (b / (1.0f + expf(-b))) * u1[idx];
}

extern "C" __global__ void eos_dec_softcap_f32_b2(
    float* __restrict__ x0,
    float* __restrict__ x1,
    int n,
    float cap
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) return;
    float invCap = 1.0f / cap;
    x0[idx] = tanhf(x0[idx] * invCap) * cap;
    x1[idx] = tanhf(x1[idx] * invCap) * cap;
}

extern "C" __global__ void eos_dec_qknorm_rope_kv_f32_b2(
    float* __restrict__ Q0,
    const float* __restrict__ K0,
    const float* __restrict__ V0,
    float* __restrict__ kCache0,
    float* __restrict__ vCache0,
    float* __restrict__ Q1,
    const float* __restrict__ K1,
    const float* __restrict__ V1,
    float* __restrict__ kCache1,
    float* __restrict__ vCache1,
    const float* __restrict__ qNorm,
    const float* __restrict__ kNorm,
    const float* __restrict__ cosTable,
    const float* __restrict__ sinTable,
    const int* __restrict__ pos0Ptr,
    const int* __restrict__ pos1Ptr,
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
    if (gh >= totalHeads * 2) return;
    int b = (gh < totalHeads) ? 0 : 1;
    int h = (b == 0) ? gh : (gh - totalHeads);

    float* Q = (b == 0) ? Q0 : Q1;
    const float* K = (b == 0) ? K0 : K1;
    const float* V = (b == 0) ? V0 : V1;
    float* kCache = (b == 0) ? kCache0 : kCache1;
    float* vCache = (b == 0) ? vCache0 : vCache1;
    int pos = (b == 0) ? pos0Ptr[0] : pos1Ptr[0];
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
            vsum = b2_warp_sum(vsum);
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
            qh[i + half] = x1 * c + x0 * s;
        }
    } else {
        int kh = h - numQHeads;
        int kvDim = numKVHeads * headDim;
        const float* srcK = K + (size_t)kh * (size_t)headDim;
        const float* srcV = V + (size_t)kh * (size_t)headDim;
        float* dstK = kCache + (size_t)pos * (size_t)kvDim + (size_t)kh * (size_t)headDim;
        float* dstV = vCache + (size_t)pos * (size_t)kvDim + (size_t)kh * (size_t)headDim;
        if (kNorm != NULL) {
            float vsum = 0.0f;
            for (int d = lane; d < headDim; d += 32) {
                float v = srcK[d];
                vsum = fmaf(v, v, vsum);
                sBuf[warpId][d] = v;
            }
            vsum = b2_warp_sum(vsum);
            float invRms = rsqrtf(vsum / (float)headDim + eps);
            for (int d = lane; d < headDim; d += 32) {
                sBuf[warpId][d] *= invRms * __ldg(kNorm + d);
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

extern "C" __global__ void eos_dec_attn_decode_pos_f32_b2(
    const float* __restrict__ Q0,
    const float* __restrict__ kCache0,
    const float* __restrict__ vCache0,
    float* __restrict__ Out0,
    const int* __restrict__ pos0Ptr,
    const float* __restrict__ Q1,
    const float* __restrict__ kCache1,
    const float* __restrict__ vCache1,
    float* __restrict__ Out1,
    const int* __restrict__ pos1Ptr,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float scale,
    int window
) {
    int bid = (int)blockIdx.x;
    int b = (bid < numQHeads) ? 0 : 1;
    int qh = (b == 0) ? bid : (bid - numQHeads);
    if (qh >= numQHeads) return;

    const float* Q = (b == 0) ? Q0 : Q1;
    const float* kCache = (b == 0) ? kCache0 : kCache1;
    const float* vCache = (b == 0) ? vCache0 : vCache1;
    float* Out = (b == 0) ? Out0 : Out1;
    int cacheLen = ((b == 0) ? pos0Ptr[0] : pos1Ptr[0]) + 1;
    int headsPerKV = numQHeads / numKVHeads;
    int kvh = qh / headsPerKV;
    int kMin = (window > 0 && cacheLen > window) ? (cacheLen - window) : 0;

    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    size_t qBase = (size_t)qh * (size_t)headDim;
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
            part = fmaf(__ldg(Q + qBase + d), __ldg(kCache + kvBase + d), part);
        }
        part = b2_warp_sum(part);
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
    if (warpId == 0) {
        float m_global = -1e30f;
        for (int ww = 0; ww < 8; ++ww) {
            if (smemL[ww] > 0.0f) m_global = fmaxf(m_global, smemM[ww]);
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
        for (int d = lane; d < headDim; d += 32) {
            float acc = 0.0f;
            for (int ww = 0; ww < 8; ++ww) {
                if (wScale[ww] > 0.0f) acc = fmaf(wScale[ww], smemO[ww * 256 + d], acc);
            }
            Out[qBase + d] = acc * invL;
        }
    }
}

extern "C" __global__ void eos_dec_attn_decode_pos_q8_f32_b2(
    const float* __restrict__ Q0,
    const float* __restrict__ kCache0,
    const float* __restrict__ vCache0,
    float* __restrict__ Out0,
    signed char* __restrict__ qx0,
    float* __restrict__ xs0,
    const int* __restrict__ pos0Ptr,
    const float* __restrict__ Q1,
    const float* __restrict__ kCache1,
    const float* __restrict__ vCache1,
    float* __restrict__ Out1,
    signed char* __restrict__ qx1,
    float* __restrict__ xs1,
    const int* __restrict__ pos1Ptr,
    int numQHeads,
    int numKVHeads,
    float scale,
    int window
) {
    int bid = (int)blockIdx.x;
    int b = (bid < numQHeads) ? 0 : 1;
    int qh = (b == 0) ? bid : (bid - numQHeads);
    if (qh >= numQHeads) return;

    const float* Q = (b == 0) ? Q0 : Q1;
    const float* kCache = (b == 0) ? kCache0 : kCache1;
    const float* vCache = (b == 0) ? vCache0 : vCache1;
    float* Out = (b == 0) ? Out0 : Out1;
    signed char* qx = (b == 0) ? qx0 : qx1;
    float* xs = (b == 0) ? xs0 : xs1;
    int cacheLen = ((b == 0) ? pos0Ptr[0] : pos1Ptr[0]) + 1;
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
        part = b2_warp_sum(part);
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
        int qv0 = __float2int_rn(v0 * invS);
        int qv1 = __float2int_rn(v1 * invS);
        if (qv0 > 127) qv0 = 127; else if (qv0 < -127) qv0 = -127;
        if (qv1 > 127) qv1 = 127; else if (qv1 < -127) qv1 = -127;
        qx[(g << 6) + lane] = (signed char)qv0;
        qx[(g << 6) + lane + 32] = (signed char)qv1;
    }
}

// ---------- sm_80+ Tensor Core Prefill (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32) ----------
// 32x32 output tile, BK=32, 4 warps (128 threads), each warp computes a 16x16 tile (2x m16n8k16).
// Smaller 32x32 tile yields 4x more CTAs at T=64/128 to saturate RTX 5070 Ti (70 SMs).

#if __CUDA_ARCH__ >= 800
static __device__ __forceinline__ unsigned short tc_f32_to_f16_bits(float x) {
    unsigned short h;
    asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

static __device__ __forceinline__ unsigned int tc_pack_f16x2(float a, float b) {
    return ((unsigned int)tc_f32_to_f16_bits(b) << 16) | (unsigned int)tc_f32_to_f16_bits(a);
}

static __device__ __forceinline__ void tc_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
#endif

static __device__ __forceinline__ void tc_store_tile_32(
    float acc[2][4],
    const float* __restrict__ bias,
    float* __restrict__ out,
    int mBase, int nBase, int T, int outDim,
    int warpId, int lane
) {
    int warpM = warpId >> 1; // 0..1
    int warpN = warpId & 1;  // 0..1
    int gid = lane >> 2;
    int tidg = lane & 3;
    int m0 = mBase + warpM * 16 + gid;
    int m1 = m0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int n0 = nBase + warpN * 16 + nt * 8 + tidg * 2;
        int n1 = n0 + 1;
        float b0 = (bias != NULL && n0 < outDim) ? __ldg(bias + n0) : 0.0f;
        float b1 = (bias != NULL && n1 < outDim) ? __ldg(bias + n1) : 0.0f;
        if (m0 < T) {
            if (n0 < outDim) out[(size_t)m0 * (size_t)outDim + (size_t)n0] = acc[nt][0] + b0;
            if (n1 < outDim) out[(size_t)m0 * (size_t)outDim + (size_t)n1] = acc[nt][1] + b1;
        }
        if (m1 < T) {
            if (n0 < outDim) out[(size_t)m1 * (size_t)outDim + (size_t)n0] = acc[nt][2] + b0;
            if (n1 < outDim) out[(size_t)m1 * (size_t)outDim + (size_t)n1] = acc[nt][3] + b1;
        }
    }
}

extern "C" __global__ void eos_dec_tc_gemm_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int T,
    int outDim,
    int inDim
) {
#if __CUDA_ARCH__ >= 800
    __shared__ unsigned short sA[32][40];
    __shared__ unsigned short sB[32][40];
    int tilesN = (outDim + 31) >> 5;
    int bx = (int)blockIdx.x;
    int nBase = (bx % tilesN) << 5;
    int mBase = (bx / tilesN) << 5;
    int tid = (int)threadIdx.x; // 0..127
    int warpId = tid >> 5;      // 0..3
    int lane = tid & 31;
    int rLoad = tid >> 2;       // 0..31
    int cLoad = (tid & 3) << 3; // 0, 8, 16, 24
    int mOff = (warpId >> 1) * 16;
    int nOff = (warpId & 1) * 16;
    int gid = lane >> 2;
    int tidg = lane & 3;

    float acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        acc[i][0] = 0.0f; acc[i][1] = 0.0f; acc[i][2] = 0.0f; acc[i][3] = 0.0f;
    }

    for (int k0 = 0; k0 < inDim; k0 += 32) {
        unsigned int* dstA = (unsigned int*)&sA[rLoad][cLoad];
        if (mBase + rLoad < T) {
            const float* xp = X + (size_t)(mBase + rLoad) * (size_t)inDim + (size_t)(k0 + cLoad);
            float4 x0 = __ldg((const float4*)xp);
            float4 x1 = __ldg((const float4*)(xp + 4));
            dstA[0] = tc_pack_f16x2(x0.x, x0.y);
            dstA[1] = tc_pack_f16x2(x0.z, x0.w);
            dstA[2] = tc_pack_f16x2(x1.x, x1.y);
            dstA[3] = tc_pack_f16x2(x1.z, x1.w);
        } else {
            dstA[0] = 0u; dstA[1] = 0u; dstA[2] = 0u; dstA[3] = 0u;
        }
        unsigned int* dstB = (unsigned int*)&sB[rLoad][cLoad];
        if (nBase + rLoad < outDim) {
            const float* wp = W + (size_t)(nBase + rLoad) * (size_t)inDim + (size_t)(k0 + cLoad);
            float4 w0 = __ldg((const float4*)wp);
            float4 w1 = __ldg((const float4*)(wp + 4));
            dstB[0] = tc_pack_f16x2(w0.x, w0.y);
            dstB[1] = tc_pack_f16x2(w0.z, w0.w);
            dstB[2] = tc_pack_f16x2(w1.x, w1.y);
            dstB[3] = tc_pack_f16x2(w1.z, w1.w);
        } else {
            dstB[0] = 0u; dstB[1] = 0u; dstB[2] = 0u; dstB[3] = 0u;
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            unsigned int a0 = *(const unsigned int*)&sA[mOff + gid][ks + tidg * 2];
            unsigned int a1 = *(const unsigned int*)&sA[mOff + gid + 8][ks + tidg * 2];
            unsigned int a2 = *(const unsigned int*)&sA[mOff + gid][ks + tidg * 2 + 8];
            unsigned int a3 = *(const unsigned int*)&sA[mOff + gid + 8][ks + tidg * 2 + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int nr = nOff + nt * 8 + gid;
                unsigned int b0 = *(const unsigned int*)&sB[nr][ks + tidg * 2];
                unsigned int b1 = *(const unsigned int*)&sB[nr][ks + tidg * 2 + 8];
                tc_mma_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
    tc_store_tile_32(acc, bias, out, mBase, nBase, T, outDim, warpId, lane);
#endif
}

extern "C" __global__ void eos_dec_tc_gemm_q8(
    const float* __restrict__ X,
    const signed char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int T,
    int outDim,
    int inDim,
    int groupSize
) {
#if __CUDA_ARCH__ >= 800
    __shared__ unsigned short sA[32][40];
    __shared__ unsigned short sB[32][40];
    int tilesN = (outDim + 31) >> 5;
    int bx = (int)blockIdx.x;
    int nBase = (bx % tilesN) << 5;
    int mBase = (bx / tilesN) << 5;
    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;
    int rLoad = tid >> 2;
    int cLoad = (tid & 3) << 3;
    int mOff = (warpId >> 1) * 16;
    int nOff = (warpId & 1) * 16;
    int gid = lane >> 2;
    int tidg = lane & 3;
    int gpr = (inDim + groupSize - 1) / groupSize;
    bool alignedGS = (groupSize >= 8) && ((groupSize & 7) == 0);

    float acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        acc[i][0] = 0.0f; acc[i][1] = 0.0f; acc[i][2] = 0.0f; acc[i][3] = 0.0f;
    }

    for (int k0 = 0; k0 < inDim; k0 += 32) {
        unsigned int* dstA = (unsigned int*)&sA[rLoad][cLoad];
        if (mBase + rLoad < T) {
            const float* xp = X + (size_t)(mBase + rLoad) * (size_t)inDim + (size_t)(k0 + cLoad);
            float4 x0 = __ldg((const float4*)xp);
            float4 x1 = __ldg((const float4*)(xp + 4));
            dstA[0] = tc_pack_f16x2(x0.x, x0.y);
            dstA[1] = tc_pack_f16x2(x0.z, x0.w);
            dstA[2] = tc_pack_f16x2(x1.x, x1.y);
            dstA[3] = tc_pack_f16x2(x1.z, x1.w);
        } else {
            dstA[0] = 0u; dstA[1] = 0u; dstA[2] = 0u; dstA[3] = 0u;
        }
        unsigned int* dstB = (unsigned int*)&sB[rLoad][cLoad];
        int nr = nBase + rLoad;
        if (nr < outDim) {
            int kc = k0 + cLoad;
            const signed char* wp = W + (size_t)nr * (size_t)inDim + (size_t)kc;
            const float* scp = scales + (size_t)nr * (size_t)gpr;
            if (alignedGS) {
                float s = __ldg(scp + (kc / groupSize));
                char4 q0 = __ldg((const char4*)wp);
                char4 q1 = __ldg((const char4*)(wp + 4));
                dstB[0] = tc_pack_f16x2((float)q0.x * s, (float)q0.y * s);
                dstB[1] = tc_pack_f16x2((float)q0.z * s, (float)q0.w * s);
                dstB[2] = tc_pack_f16x2((float)q1.x * s, (float)q1.y * s);
                dstB[3] = tc_pack_f16x2((float)q1.z * s, (float)q1.w * s);
            } else {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    int kIdx = kc + p * 2;
                    float s0 = __ldg(scp + (kIdx / groupSize));
                    float s1 = __ldg(scp + ((kIdx + 1) / groupSize));
                    dstB[p] = tc_pack_f16x2((float)__ldg(wp + p * 2) * s0, (float)__ldg(wp + p * 2 + 1) * s1);
                }
            }
        } else {
            dstB[0] = 0u; dstB[1] = 0u; dstB[2] = 0u; dstB[3] = 0u;
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            unsigned int a0 = *(const unsigned int*)&sA[mOff + gid][ks + tidg * 2];
            unsigned int a1 = *(const unsigned int*)&sA[mOff + gid + 8][ks + tidg * 2];
            unsigned int a2 = *(const unsigned int*)&sA[mOff + gid][ks + tidg * 2 + 8];
            unsigned int a3 = *(const unsigned int*)&sA[mOff + gid + 8][ks + tidg * 2 + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int nrB = nOff + nt * 8 + gid;
                unsigned int b0 = *(const unsigned int*)&sB[nrB][ks + tidg * 2];
                unsigned int b1 = *(const unsigned int*)&sB[nrB][ks + tidg * 2 + 8];
                tc_mma_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
    tc_store_tile_32(acc, bias, out, mBase, nBase, T, outDim, warpId, lane);
#endif
}

extern "C" __global__ void eos_dec_tc_gemm_q4(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int T,
    int outDim,
    int inDim,
    int groupSize
) {
#if __CUDA_ARCH__ >= 800
    __shared__ unsigned short sA[32][40];
    __shared__ unsigned short sB[32][40];
    int tilesN = (outDim + 31) >> 5;
    int bx = (int)blockIdx.x;
    int nBase = (bx % tilesN) << 5;
    int mBase = (bx / tilesN) << 5;
    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;
    int rLoad = tid >> 2;
    int cLoad = (tid & 3) << 3;
    int mOff = (warpId >> 1) * 16;
    int nOff = (warpId & 1) * 16;
    int gid = lane >> 2;
    int tidg = lane & 3;
    int bpr = inDim >> 1;
    int gpr = (inDim + groupSize - 1) / groupSize;
    bool alignedGS = (groupSize >= 8) && ((groupSize & 7) == 0);

    float acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        acc[i][0] = 0.0f; acc[i][1] = 0.0f; acc[i][2] = 0.0f; acc[i][3] = 0.0f;
    }

    for (int k0 = 0; k0 < inDim; k0 += 32) {
        unsigned int* dstA = (unsigned int*)&sA[rLoad][cLoad];
        if (mBase + rLoad < T) {
            const float* xp = X + (size_t)(mBase + rLoad) * (size_t)inDim + (size_t)(k0 + cLoad);
            float4 x0 = __ldg((const float4*)xp);
            float4 x1 = __ldg((const float4*)(xp + 4));
            dstA[0] = tc_pack_f16x2(x0.x, x0.y);
            dstA[1] = tc_pack_f16x2(x0.z, x0.w);
            dstA[2] = tc_pack_f16x2(x1.x, x1.y);
            dstA[3] = tc_pack_f16x2(x1.z, x1.w);
        } else {
            dstA[0] = 0u; dstA[1] = 0u; dstA[2] = 0u; dstA[3] = 0u;
        }
        unsigned int* dstB = (unsigned int*)&sB[rLoad][cLoad];
        int nr = nBase + rLoad;
        if (nr < outDim) {
            int kc = k0 + cLoad;
            unsigned int packed = __ldg((const unsigned int*)(W + (size_t)nr * (size_t)bpr + (size_t)(kc >> 1)));
            const float* scp = scales + (size_t)nr * (size_t)gpr;
            if (alignedGS) {
                float s = __ldg(scp + (kc / groupSize));
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    unsigned int byteVal = (packed >> (p * 8)) & 0xFFu;
                    float w0 = (float)((int)(byteVal & 0x0Fu) - 8) * s;
                    float w1 = (float)((int)(byteVal >> 4) - 8) * s;
                    dstB[p] = tc_pack_f16x2(w0, w1);
                }
            } else {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    unsigned int byteVal = (packed >> (p * 8)) & 0xFFu;
                    int kIdx = kc + p * 2;
                    float s0 = __ldg(scp + (kIdx / groupSize));
                    float s1 = __ldg(scp + ((kIdx + 1) / groupSize));
                    float w0 = (float)((int)(byteVal & 0x0Fu) - 8) * s0;
                    float w1 = (float)((int)(byteVal >> 4) - 8) * s1;
                    dstB[p] = tc_pack_f16x2(w0, w1);
                }
            }
        } else {
            dstB[0] = 0u; dstB[1] = 0u; dstB[2] = 0u; dstB[3] = 0u;
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            unsigned int a0 = *(const unsigned int*)&sA[mOff + gid][ks + tidg * 2];
            unsigned int a1 = *(const unsigned int*)&sA[mOff + gid + 8][ks + tidg * 2];
            unsigned int a2 = *(const unsigned int*)&sA[mOff + gid][ks + tidg * 2 + 8];
            unsigned int a3 = *(const unsigned int*)&sA[mOff + gid + 8][ks + tidg * 2 + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int nrB = nOff + nt * 8 + gid;
                unsigned int b0 = *(const unsigned int*)&sB[nrB][ks + tidg * 2];
                unsigned int b1 = *(const unsigned int*)&sB[nrB][ks + tidg * 2 + 8];
                tc_mma_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
    tc_store_tile_32(acc, bias, out, mBase, nBase, T, outDim, warpId, lane);
#endif
}
`

type decB2TCKernelKind int

const (
	db2RMSNormF32 decB2TCKernelKind = iota
	db2AddRMSNormF32
	db2AddRMSNormQ4F32
	db2AddRMSNormQ8F32
	db2QuantXQ464
	db2QuantXQ864
	db2GemvF32
	db2GemvQ8
	db2GemvQ4
	db2GemvQ4DP4A
	db2GemvQKVQ4DP4A
	db2GemvGateUpQ4DP4A
	db2GemvQ8DP4A
	db2GemvQKVQ8DP4A
	db2GemvGateUpQ8DP4A
	db2SwiGLUF32
	db2SoftcapF32
	db2QKNormRoPEKV
	db2AttnDecodePosF32
	db2AttnDecodePosQ8F32
	db2TCGemmF32
	db2TCGemmQ8
	db2TCGemmQ4
	db2Count
)

var decB2TCKernelNames = []string{
	db2RMSNormF32:         "eos_dec_rmsnorm_f32_b2",
	db2AddRMSNormF32:      "eos_dec_add_rmsnorm_f32_b2",
	db2AddRMSNormQ4F32:    "eos_dec_add_rmsnorm_q4_f32_b2",
	db2AddRMSNormQ8F32:    "eos_dec_add_rmsnorm_q8_f32_b2",
	db2QuantXQ464:         "eos_dec_quant_x_q4_64_b2",
	db2QuantXQ864:         "eos_dec_quant_x_q8_64_b2",
	db2GemvF32:            "eos_dec_gemv_f32_b2",
	db2GemvQ8:             "eos_dec_gemv_q8_b2",
	db2GemvQ4:             "eos_dec_gemv_q4_b2",
	db2GemvQ4DP4A:         "eos_dec_gemv_q4_dp4a_b2",
	db2GemvQKVQ4DP4A:      "eos_dec_gemv_qkv_q4_dp4a_b2",
	db2GemvGateUpQ4DP4A:   "eos_dec_gemv_gate_up_swiglu_q4_dp4a_b2",
	db2GemvQ8DP4A:         "eos_dec_gemv_q8_dp4a_b2",
	db2GemvQKVQ8DP4A:      "eos_dec_gemv_qkv_q8_dp4a_b2",
	db2GemvGateUpQ8DP4A:   "eos_dec_gemv_gate_up_swiglu_q8_dp4a_b2",
	db2SwiGLUF32:          "eos_dec_swiglu_f32_b2",
	db2SoftcapF32:         "eos_dec_softcap_f32_b2",
	db2QKNormRoPEKV:       "eos_dec_qknorm_rope_kv_f32_b2",
	db2AttnDecodePosF32:   "eos_dec_attn_decode_pos_f32_b2",
	db2AttnDecodePosQ8F32: "eos_dec_attn_decode_pos_q8_f32_b2",
	db2TCGemmF32:          "eos_dec_tc_gemm_f32",
	db2TCGemmQ8:           "eos_dec_tc_gemm_q8",
	db2TCGemmQ4:           "eos_dec_tc_gemm_q4",
}

type decB2TCState struct {
	mod       *fastCustomModule
	smMajor   int
	smMinor   int
	dPos1     uint64
	dLastNorm1 uint64
	dLogits1  uint64
	dQXE1     uint64
	dQXO1     uint64
	dQX81     uint64
	dQXS1     uint64
	dQXSum1   uint64
	hPos1     unsafe.Pointer
	hEmbeds1  unsafe.Pointer
	hLogits1  unsafe.Pointer
	hHidden1  unsafe.Pointer

	graph          C.CUgraph
	graphExec      C.CUgraphExec
	graphCache0    *FastDecoderKVCache
	graphCache1    *FastDecoderKVCache
	graphLogits    bool
	graphLoRAGen   uint64
	graphLogitGen  uint64
	graphScratch   int
	graphRoPEMax   int
}

func (d *FastDecoderCUDA) ensureB2TCLocked() (*decB2TCState, error) {
	if d.b2tc != nil {
		return d.b2tc, nil
	}
	var major, minor C.int
	if C.eosDecGetSM(d.rt.ptr, &major, &minor) != 0 {
		return nil, fmt.Errorf("eosDecGetSM failed")
	}
	mod, err := compileFastCustomModule(d.rt, decoderB2TCSource, decB2TCKernelNames)
	if err != nil {
		return nil, fmt.Errorf("compile decoder B=2/TC kernels: %w", err)
	}
	st := &decB2TCState{
		mod:     mod,
		smMajor: int(major),
		smMinor: int(minor),
	}
	d.b2tc = st
	return st, nil
}

func (d *FastDecoderCUDA) closeB2TCLocked() {
	if d.b2tc == nil {
		return
	}
	st := d.b2tc
	free := func(p *uint64) {
		if *p != 0 && d.kernels != nil {
			d.kernels.Free(*p)
			*p = 0
		}
	}
	free(&st.dPos1)
	free(&st.dLastNorm1)
	free(&st.dLogits1)
	free(&st.dQXE1)
	free(&st.dQXO1)
	free(&st.dQX81)
	free(&st.dQXS1)
	free(&st.dQXSum1)
	if d.rt != nil {
		if st.graph != nil || st.graphExec != nil {
			C.eosB2DestroyGraph(d.rt.ptr, st.graph, st.graphExec)
			st.graph = nil
			st.graphExec = nil
		}
		if st.hPos1 != nil {
			C.eosB2HostFree(d.rt.ptr, st.hPos1)
		}
		if st.hEmbeds1 != nil {
			C.eosB2HostFree(d.rt.ptr, st.hEmbeds1)
		}
		if st.hLogits1 != nil {
			C.eosB2HostFree(d.rt.ptr, st.hLogits1)
		}
		if st.hHidden1 != nil {
			C.eosB2HostFree(d.rt.ptr, st.hHidden1)
		}
	}
	if st.mod != nil {
		st.mod.Close()
	}
	d.b2tc = nil
}

func (d *FastDecoderCUDA) tryTCPrefill(stream uintptr, x uint64, w fastDecoderWeightGPU, bias, out uint64, t, outDim, inDim int) (bool, error) {
	if t < 16 || (outDim&15) != 0 || (inDim&63) != 0 {
		return false, nil
	}
	if os.Getenv("EOS_DEC_NO_TC_PREFILL") == "1" {
		return false, nil
	}
	if d.kudaTC != nil {
		if entry, grid, threads := w.kudaTile(x, bias, out, t); grid != 0 {
			return true, d.launchKuda(stream, d.kudaTC, entry, grid, threads, []fastTypedArg{
				fastPtrArg(x), fastPtrArg(w.dataPtr), fastPtrArg(w.scalesPtr), fastPtrArg(bias), fastPtrArg(out),
				fastIntArg(t), fastIntArg(outDim), fastIntArg(inDim),
			})
		}
	}
	if d.kudaRows != nil {
		return false, nil // linearProject will read the original packed weights.
	}
	var major, minor C.int
	if C.eosDecGetSM(d.rt.ptr, &major, &minor) != 0 || int(major) < 8 {
		return false, nil
	}
	if w.format != "f32" && w.format != "q8" && w.format != "q4" {
		return false, nil
	}
	if w.format != "f32" && w.groupSize <= 0 {
		return false, nil
	}
	st, err := d.ensureB2TCLocked()
	if err != nil {
		return false, nil // graceful fallback to scalar/cuBLASLt
	}
	tilesM := (t + 31) / 32
	tilesN := (outDim + 31) / 32
	gx := uint32(tilesM * tilesN)
	switch w.format {
	case "f32":
		return true, st.mod.LaunchTyped1D(stream, int(db2TCGemmF32), gx, 128, []fastTypedArg{
			fastPtrArg(x), fastPtrArg(w.dataPtr), fastPtrArg(bias), fastPtrArg(out),
			fastIntArg(t), fastIntArg(outDim), fastIntArg(inDim),
		})
	case "q8":
		return true, st.mod.LaunchTyped1D(stream, int(db2TCGemmQ8), gx, 128, []fastTypedArg{
			fastPtrArg(x), fastPtrArg(w.dataPtr), fastPtrArg(w.scalesPtr), fastPtrArg(bias), fastPtrArg(out),
			fastIntArg(t), fastIntArg(outDim), fastIntArg(inDim), fastIntArg(w.groupSize),
		})
	case "q4":
		return true, st.mod.LaunchTyped1D(stream, int(db2TCGemmQ4), gx, 128, []fastTypedArg{
			fastPtrArg(x), fastPtrArg(w.dataPtr), fastPtrArg(w.scalesPtr), fastPtrArg(bias), fastPtrArg(out),
			fastIntArg(t), fastIntArg(outDim), fastIntArg(inDim), fastIntArg(w.groupSize),
		})
	}
	return false, nil
}

// ForwardEmbeddingsDual executes a single fused B=2 decode step across two
// independent KV caches (for Classifier-Free Guidance), reading every weight
// matrix ONCE for both branches.
func (d *FastDecoderCUDA) ForwardEmbeddingsDual(
	embed0, embed1 []float32,
	cache0, cache1 *FastDecoderKVCache,
	computeLogits bool,
) (logits0, hidden0, logits1, hidden1 []float32, err error) {
	if d == nil {
		return nil, nil, nil, nil, fmt.Errorf("nil FastDecoderCUDA")
	}
	if cache0 == nil || cache1 == nil {
		return nil, nil, nil, nil, fmt.Errorf("ForwardEmbeddingsDual requires non-nil cache0 and cache1")
	}
	if cache0 == cache1 {
		return nil, nil, nil, nil, fmt.Errorf("ForwardEmbeddingsDual requires distinct cache0 and cache1")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return nil, nil, nil, nil, fmt.Errorf("FastDecoderCUDA is closed")
	}
	if computeLogits && d.lmHead.dataPtr == 0 {
		return nil, nil, nil, nil, fmt.Errorf("FastDecoderCUDA has no lm_head weights")
	}
	hidden := d.cfg.HiddenSize
	if len(embed0) != hidden || len(embed1) != hidden {
		return nil, nil, nil, nil, fmt.Errorf("ForwardEmbeddingsDual expects len=%d for both branches, got %d and %d", hidden, len(embed0), len(embed1))
	}

	cache0.mu.Lock()
	defer cache0.mu.Unlock()
	cache1.mu.Lock()
	defer cache1.mu.Unlock()
	if cache0.tqEnabled || cache1.tqEnabled {
		return nil, nil, nil, nil, fmt.Errorf("ForwardEmbeddingsDual does not support TurboQuant KV caches")
	}
	if cache0.kCache == 0 || cache0.vCache == 0 || cache1.kCache == 0 || cache1.vCache == 0 {
		return nil, nil, nil, nil, fmt.Errorf("FastDecoderKVCache is closed")
	}
	logical := d.cfg.LogicalLayers()
	if cache0.logicalLayers != logical || cache1.logicalLayers != logical ||
		cache0.numKVHeads != d.cfg.NumKeyValueHeads || cache1.numKVHeads != d.cfg.NumKeyValueHeads ||
		cache0.headDim != d.cfg.HeadDim || cache1.headDim != d.cfg.HeadDim {
		return nil, nil, nil, nil, fmt.Errorf("FastDecoderKVCache geometry mismatch")
	}
	pos0 := cache0.seqLens[0]
	pos1 := cache1.seqLens[0]
	if (cache0.maxSeqLen > 0 && pos0+1 > cache0.maxSeqLen) || (cache1.maxSeqLen > 0 && pos1+1 > cache1.maxSeqLen) {
		return nil, nil, nil, nil, fmt.Errorf("FastDecoderKVCache exceeded max_seq_len (pos0=%d, pos1=%d)", pos0, pos1)
	}
	if err := d.ensureScratch(2); err != nil {
		return nil, nil, nil, nil, err
	}
	ropeNeed := pos0 + 1
	if pos1+1 > ropeNeed {
		ropeNeed = pos1 + 1
	}
	if err := d.ensureRoPETables(ropeNeed); err != nil {
		return nil, nil, nil, nil, err
	}
	st, err := d.ensureB2TCLocked()
	if err != nil {
		return nil, nil, nil, nil, err
	}

	inter := d.cfg.IntermediateSize
	eps := d.cfg.RMSNormEps
	attnScale := float32(1.0 / math.Sqrt(float64(d.cfg.HeadDim)))

	// Allocate dual branch output & staging buffers lazily.
	if d.dPos == 0 {
		if d.dPos, err = d.kernels.AllocI32(1); err != nil {
			return nil, nil, nil, nil, err
		}
	}
	if st.dPos1 == 0 {
		if st.dPos1, err = d.kernels.AllocI32(1); err != nil {
			return nil, nil, nil, nil, err
		}
	}
	if d.hPos == nil {
		var cErr *C.char
		if C.eosB2HostAlloc(d.rt.ptr, 4, &d.hPos, &cErr) != 0 {
			return nil, nil, nil, nil, cStringError(cErr)
		}
	}
	if st.hPos1 == nil {
		var cErr *C.char
		if C.eosB2HostAlloc(d.rt.ptr, 4, &st.hPos1, &cErr) != 0 {
			return nil, nil, nil, nil, cStringError(cErr)
		}
	}
	if d.hEmbedsBytes < hidden*4 {
		if d.hEmbeds != nil {
			C.eosB2HostFree(d.rt.ptr, d.hEmbeds)
			d.hEmbeds = nil
			d.hEmbedsBytes = 0
		}
		allocBytes := 64 * hidden * 4
		var cErr *C.char
		if C.eosB2HostAlloc(d.rt.ptr, C.size_t(allocBytes), &d.hEmbeds, &cErr) != 0 {
			return nil, nil, nil, nil, cStringError(cErr)
		}
		d.hEmbedsBytes = allocBytes
	}
	if st.hEmbeds1 == nil {
		var cErr *C.char
		if C.eosB2HostAlloc(d.rt.ptr, C.size_t(hidden*4), &st.hEmbeds1, &cErr) != 0 {
			return nil, nil, nil, nil, cStringError(cErr)
		}
	}
	if st.dLastNorm1 == 0 {
		if st.dLastNorm1, err = d.kernels.AllocF32(hidden); err != nil {
			return nil, nil, nil, nil, err
		}
	}
	if d.hHiddenBytes < hidden*4 {
		if d.hHidden != nil {
			C.eosB2HostFree(d.rt.ptr, d.hHidden)
			d.hHidden = nil
			d.hHiddenBytes = 0
		}
		var cErr *C.char
		if C.eosB2HostAlloc(d.rt.ptr, C.size_t(hidden*4), &d.hHidden, &cErr) != 0 {
			return nil, nil, nil, nil, cStringError(cErr)
		}
		d.hHiddenBytes = hidden * 4
	}
	if st.hHidden1 == nil {
		var cErr *C.char
		if C.eosB2HostAlloc(d.rt.ptr, C.size_t(hidden*4), &st.hHidden1, &cErr) != 0 {
			return nil, nil, nil, nil, cStringError(cErr)
		}
	}
	lmHead, outWidth := d.activeLMHeadLocked()
	if computeLogits {
		if d.dLogits == 0 {
			if d.dLogits, err = d.kernels.AllocF32(d.cfg.VocabSize); err != nil {
				return nil, nil, nil, nil, err
			}
		}
		if st.dLogits1 == 0 {
			if st.dLogits1, err = d.kernels.AllocF32(d.cfg.VocabSize); err != nil {
				return nil, nil, nil, nil, err
			}
		}
		if d.hLogitsBytes < outWidth*4 {
			if d.hLogits != nil {
				C.eosB2HostFree(d.rt.ptr, d.hLogits)
				d.hLogits = nil
				d.hLogitsBytes = 0
			}
			var cErr *C.char
			if C.eosB2HostAlloc(d.rt.ptr, C.size_t(outWidth*4), &d.hLogits, &cErr) != 0 {
				return nil, nil, nil, nil, cStringError(cErr)
			}
			d.hLogitsBytes = outWidth * 4
		}
		if st.hLogits1 == nil {
			var cErr *C.char
			if C.eosB2HostAlloc(d.rt.ptr, C.size_t(d.cfg.VocabSize*4), &st.hLogits1, &cErr) != 0 {
				return nil, nil, nil, nil, cStringError(cErr)
			}
		}
	}

	// Ensure branch 1 DP4A scratch when branch 0 has DP4A scratch.
	if d.dQXCap > 0 && st.dQXE1 == 0 {
		capCols := d.dQXCap
		if st.dQXE1, err = d.kernels.AllocF32((capCols/2 + 3) / 4); err != nil {
			return nil, nil, nil, nil, err
		}
		if st.dQXO1, err = d.kernels.AllocF32((capCols/2 + 3) / 4); err != nil {
			return nil, nil, nil, nil, err
		}
		if st.dQX81, err = d.kernels.AllocF32((capCols + 3) / 4); err != nil {
			return nil, nil, nil, nil, err
		}
		if st.dQXS1, err = d.kernels.AllocF32(capCols / 64); err != nil {
			return nil, nil, nil, nil, err
		}
		if st.dQXSum1, err = d.kernels.AllocF32(capCols / 32); err != nil {
			return nil, nil, nil, nil, err
		}
	}

	// Branch 0 lives at offset 0 of existing scratch buffers; branch 1 lives at offset 1*dim*4.
	x0 := d.dX
	x1 := d.dX + uint64(hidden*4)
	xn0 := d.dXNorm
	xn1 := d.dXNorm + uint64(hidden*4)
	q0 := d.dQ
	q1 := d.dQ + uint64(d.qDim*4)
	k0 := d.dK
	k1 := d.dK + uint64(d.kvDim*4)
	v0 := d.dV
	v1 := d.dV + uint64(d.kvDim*4)
	ao0 := d.dAttnOut
	ao1 := d.dAttnOut + uint64(d.qDim*4)
	oo0 := d.dOOut
	oo1 := d.dOOut + uint64(hidden*4)
	g0 := d.dGate
	g1 := d.dGate + uint64(inter*4)
	u0 := d.dUp
	u1 := d.dUp + uint64(inter*4)
	dn0 := d.dDown
	dn1 := d.dDown + uint64(hidden*4)

	stream := d.kernels.Stream()
	cuStream := C.uintptr_t(stream)
	copy(unsafe.Slice((*float32)(d.hEmbeds), hidden), embed0)
	copy(unsafe.Slice((*float32)(st.hEmbeds1), hidden), embed1)
	*(*int32)(d.hPos) = int32(pos0)
	*(*int32)(st.hPos1) = int32(pos1)

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var cErr *C.char
	if C.eosB2UploadAsync(d.rt.ptr, C.CUdeviceptr(x0), d.hEmbeds, C.size_t(hidden*4), cuStream, &cErr) != 0 {
		return nil, nil, nil, nil, cStringError(cErr)
	}
	if C.eosB2UploadAsync(d.rt.ptr, C.CUdeviceptr(x1), st.hEmbeds1, C.size_t(hidden*4), cuStream, &cErr) != 0 {
		return nil, nil, nil, nil, cStringError(cErr)
	}
	if C.eosB2UploadAsync(d.rt.ptr, C.CUdeviceptr(d.dPos), d.hPos, 4, cuStream, &cErr) != 0 {
		return nil, nil, nil, nil, cStringError(cErr)
	}
	if C.eosB2UploadAsync(d.rt.ptr, C.CUdeviceptr(st.dPos1), st.hPos1, 4, cuStream, &cErr) != 0 {
		return nil, nil, nil, nil, cStringError(cErr)
	}

	// Capture/replay the entire B=2 forward step as a single CUDA graph so it pays
	// 1 launch instead of ~7*L per-layer CGo launches (apples-to-apples vs B=1 graph).
	enqueueB2Step := func() error {
		noLoRA := len(d.activeLoRAs) == 0
	useQ4DP4A := noLoRA && d.dQXCap > 0 && st.dQXE1 != 0 && (hidden&63) == 0 && (d.qDim&63) == 0 && (inter&63) == 0 &&
		d.qDim >= 64 && d.kvDim >= 64 && inter >= 64 &&
		d.layers[0].wq.format == "q4" && d.layers[0].wq.groupSize == 64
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
	useQ8DP4A := noLoRA && !useQ4DP4A && d.dQXCap > 0 && st.dQX81 != 0 && (hidden&63) == 0 && (d.qDim&63) == 0 && (inter&63) == 0 &&
		d.qDim >= 64 && d.kvDim >= 64 && inter >= 64 &&
		d.layers[0].wq.format == "q8" && d.layers[0].wq.groupSize == 64
	if useQ8DP4A {
		for l := 0; l < logical; l++ {
			gl := &d.layers[d.cfg.LogicalPhysicalLayer(l)]
			if gl.wq.format != "q8" || gl.wk.format != "q8" || gl.wv.format != "q8" ||
				gl.wo.format != "q8" || gl.wGate.format != "q8" || gl.wUp.format != "q8" || gl.wDown.format != "q8" ||
				gl.wq.groupSize != 64 || gl.wk.groupSize != 64 || gl.wv.groupSize != 64 ||
				gl.wo.groupSize != 64 || gl.wGate.groupSize != 64 || gl.wUp.groupSize != 64 || gl.wDown.groupSize != 64 ||
				((gl.wq.dataPtr|gl.wk.dataPtr|gl.wv.dataPtr|gl.wo.dataPtr|gl.wGate.dataPtr|gl.wUp.dataPtr|gl.wDown.dataPtr)&15) != 0 {
				useQ8DP4A = false
				break
			}
		}
	}

	// Generic B=2 linear helper (reads weights ONCE for both branches).
	launchGemvB2 := func(in0, in1 uint64, w fastDecoderWeightGPU, bias, o0, o1 uint64, outDim, inDim int) error {
		if d.kudaRows != nil {
			// Per-layer scratch is contiguous. The two final logit buffers
			// are separate allocations, so project those independently.
			if in1 == in0+uint64(4*inDim) && o1 == o0+uint64(4*outDim) {
				return d.kudaProject(stream, in0, w, bias, o0, 2)
			}
			if err := d.linearProject(stream, in0, w, bias, o0, 1, outDim, inDim); err != nil {
				return err
			}
			return d.linearProject(stream, in1, w, bias, o1, 1, outDim, inDim)
		}
		gx := uint32((outDim + 7) / 8)
		switch w.format {
		case "f32":
			return st.mod.LaunchTyped1D(stream, int(db2GemvF32), gx, 128, []fastTypedArg{
				fastPtrArg(w.dataPtr), fastPtrArg(in0), fastPtrArg(in1), fastPtrArg(bias),
				fastPtrArg(o0), fastPtrArg(o1), fastIntArg(outDim), fastIntArg(inDim),
			})
		case "q8":
			return st.mod.LaunchTyped1D(stream, int(db2GemvQ8), gx, 128, []fastTypedArg{
				fastPtrArg(w.dataPtr), fastPtrArg(w.scalesPtr), fastPtrArg(in0), fastPtrArg(in1), fastPtrArg(bias),
				fastPtrArg(o0), fastPtrArg(o1), fastIntArg(outDim), fastIntArg(inDim), fastIntArg(w.groupSize),
			})
		case "q4":
			return st.mod.LaunchTyped1D(stream, int(db2GemvQ4), gx, 128, []fastTypedArg{
				fastPtrArg(w.dataPtr), fastPtrArg(w.scalesPtr), fastPtrArg(in0), fastPtrArg(in1), fastPtrArg(bias),
				fastPtrArg(o0), fastPtrArg(o1), fastIntArg(outDim), fastIntArg(inDim), fastIntArg(w.groupSize),
			})
		default:
			return fmt.Errorf("unsupported weight format %q in ForwardEmbeddingsDual", w.format)
		}
	}

	quantQ4B2 := func(src0, src1 uint64, cols int) error {
		gx := uint32(((cols >> 6) * 2 + 3) / 4)
		return d.launchDualDot(st, stream, db2QuantXQ464, gx, 128, []fastTypedArg{
			fastPtrArg(src0), fastPtrArg(src1),
			fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
			fastPtrArg(st.dQXE1), fastPtrArg(st.dQXO1), fastPtrArg(st.dQXS1), fastPtrArg(st.dQXSum1),
			fastIntArg(cols),
		})
	}
	quantQ8B2 := func(src0, src1 uint64, cols int) error {
		gx := uint32(((cols >> 6) * 2 + 3) / 4)
		return d.launchDualDot(st, stream, db2QuantXQ864, gx, 128, []fastTypedArg{
			fastPtrArg(src0), fastPtrArg(src1),
			fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
			fastPtrArg(st.dQX81), fastPtrArg(st.dQXS1),
			fastIntArg(cols),
		})
	}

	layerKVBytes0 := uint64(cache0.maxSeqLen) * uint64(d.kvDim) * 4
	layerKVBytes1 := uint64(cache1.maxSeqLen) * uint64(d.kvDim) * 4
	qkGrid := uint32((2*(d.cfg.NumAttentionHeads+d.cfg.NumKeyValueHeads) + 3) / 4)
	qkvGrid := uint32((d.qDim + 2*d.kvDim + 7) / 8)
	mlpGrid := uint32((inter + 7) / 8)
	hGrid := uint32((hidden + 7) / 8)

	fusedPrevAddNorm := false
	for l := 0; l < logical; l++ {
		physIdx := d.cfg.LogicalPhysicalLayer(l)
		layer := &d.layers[physIdx]
		window := d.cfg.WindowForLayer(l)

		if !fusedPrevAddNorm {
			if d.kudaOps != nil && hidden%4 == 0 && eps > 0 {
				for branch, src := range []uint64{x0,x1} {
					if err := d.launchKuda(stream, d.kudaOps, kdNorm, 1, 256, []fastTypedArg{
						fastPtrArg(src), fastPtrArg(layer.norm1W), fastPtrArg(xn0+uint64(branch*hidden*4)),
						fastFloatArg(float32(hidden)), fastFloatArg(eps), fastIntArg(hidden/4),
					}); err != nil {
						return err
					}
				}
			} else if err := st.mod.LaunchTyped1D(stream, int(db2RMSNormF32), 2, 256, []fastTypedArg{
				fastPtrArg(x0), fastPtrArg(x1), fastPtrArg(layer.norm1W),
				fastPtrArg(xn0), fastPtrArg(xn1), fastIntArg(hidden), fastFloatArg(eps),
			}); err != nil {
				return err
			}
			if useQ4DP4A {
				if err := quantQ4B2(xn0, xn1, hidden); err != nil {
					return err
				}
			} else if useQ8DP4A {
				if err := quantQ8B2(xn0, xn1, hidden); err != nil {
					return err
				}
			}
		}

		if useQ4DP4A {
			if err := d.launchDualDot(st, stream, db2GemvQKVQ4DP4A, qkvGrid, 128, []fastTypedArg{
				fastPtrArg(layer.wq.dataPtr), fastPtrArg(layer.wq.scalesPtr), fastPtrArg(layer.bq),
				fastPtrArg(layer.wk.dataPtr), fastPtrArg(layer.wk.scalesPtr), fastPtrArg(layer.bk),
				fastPtrArg(layer.wv.dataPtr), fastPtrArg(layer.wv.scalesPtr), fastPtrArg(layer.bv),
				fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
				fastPtrArg(st.dQXE1), fastPtrArg(st.dQXO1), fastPtrArg(st.dQXS1), fastPtrArg(st.dQXSum1),
				fastPtrArg(q0), fastPtrArg(k0), fastPtrArg(v0),
				fastPtrArg(q1), fastPtrArg(k1), fastPtrArg(v1),
				fastIntArg(d.qDim), fastIntArg(d.kvDim), fastIntArg(hidden),
			}); err != nil {
				return err
			}
		} else if useQ8DP4A {
			if err := d.launchDualDot(st, stream, db2GemvQKVQ8DP4A, qkvGrid, 128, []fastTypedArg{
				fastPtrArg(layer.wq.dataPtr), fastPtrArg(layer.wq.scalesPtr), fastPtrArg(layer.bq),
				fastPtrArg(layer.wk.dataPtr), fastPtrArg(layer.wk.scalesPtr), fastPtrArg(layer.bk),
				fastPtrArg(layer.wv.dataPtr), fastPtrArg(layer.wv.scalesPtr), fastPtrArg(layer.bv),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
				fastPtrArg(st.dQX81), fastPtrArg(st.dQXS1),
				fastPtrArg(q0), fastPtrArg(k0), fastPtrArg(v0),
				fastPtrArg(q1), fastPtrArg(k1), fastPtrArg(v1),
				fastIntArg(d.qDim), fastIntArg(d.kvDim), fastIntArg(hidden),
			}); err != nil {
				return err
			}
		} else {
			if err := launchGemvB2(xn0, xn1, layer.wq, layer.bq, q0, q1, d.qDim, hidden); err != nil {
				return err
			}
			if err := launchGemvB2(xn0, xn1, layer.wk, layer.bk, k0, k1, d.kvDim, hidden); err != nil {
				return err
			}
			if err := launchGemvB2(xn0, xn1, layer.wv, layer.bv, v0, v1, d.kvDim, hidden); err != nil {
				return err
			}
		}

		kLayer0 := cache0.kCache + uint64(l)*layerKVBytes0
		vLayer0 := cache0.vCache + uint64(l)*layerKVBytes0
		kLayer1 := cache1.kCache + uint64(l)*layerKVBytes1
		vLayer1 := cache1.vCache + uint64(l)*layerKVBytes1

		useKudaAttention := d.kudaAttn != nil && cache0.maxSeqLen <= math.MaxInt32 && cache1.maxSeqLen <= math.MaxInt32
		if useKudaAttention {
			if err := d.kudaAppendAt(stream, layer, q0, k0, v0, d.dPos, kLayer0, vLayer0, cache0.maxSeqLen); err != nil {
				return err
			}
			if err := d.kudaAppendAt(stream, layer, q1, k1, v1, st.dPos1, kLayer1, vLayer1, cache1.maxSeqLen); err != nil {
				return err
			}
		} else if err := st.mod.LaunchTyped1D(stream, int(db2QKNormRoPEKV), qkGrid, 128, []fastTypedArg{
			fastPtrArg(q0), fastPtrArg(k0), fastPtrArg(v0), fastPtrArg(kLayer0), fastPtrArg(vLayer0),
			fastPtrArg(q1), fastPtrArg(k1), fastPtrArg(v1), fastPtrArg(kLayer1), fastPtrArg(vLayer1),
			fastPtrArg(layer.qNorm), fastPtrArg(layer.kNorm),
			fastPtrArg(d.cosTable), fastPtrArg(d.sinTable), fastPtrArg(d.dPos), fastPtrArg(st.dPos1),
			fastIntArg(d.cfg.NumAttentionHeads), fastIntArg(d.cfg.NumKeyValueHeads),
			fastIntArg(d.cfg.HeadDim), fastFloatArg(eps),
		}); err != nil {
			return err
		}

		attnQuantized := !useKudaAttention && useQ8DP4A && d.cfg.HeadDim == 128
		if useKudaAttention {
			if err := d.kudaAttendAt(stream, q0, ao0, d.dPos, kLayer0, vLayer0, cache0.maxSeqLen, window, attnScale); err != nil {
				return err
			}
			if err := d.kudaAttendAt(stream, q1, ao1, st.dPos1, kLayer1, vLayer1, cache1.maxSeqLen, window, attnScale); err != nil {
				return err
			}
		} else if attnQuantized {
			if err := st.mod.LaunchTyped1D(stream, int(db2AttnDecodePosQ8F32), uint32(2*d.cfg.NumAttentionHeads), 256, []fastTypedArg{
				fastPtrArg(q0), fastPtrArg(kLayer0), fastPtrArg(vLayer0), fastPtrArg(ao0),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS), fastPtrArg(d.dPos),
				fastPtrArg(q1), fastPtrArg(kLayer1), fastPtrArg(vLayer1), fastPtrArg(ao1),
				fastPtrArg(st.dQX81), fastPtrArg(st.dQXS1), fastPtrArg(st.dPos1),
				fastIntArg(d.cfg.NumAttentionHeads), fastIntArg(d.cfg.NumKeyValueHeads),
				fastFloatArg(attnScale), fastIntArg(window),
			}); err != nil {
				return err
			}
		} else {
			if err := st.mod.LaunchTyped1D(stream, int(db2AttnDecodePosF32), uint32(2*d.cfg.NumAttentionHeads), 256, []fastTypedArg{
				fastPtrArg(q0), fastPtrArg(kLayer0), fastPtrArg(vLayer0), fastPtrArg(ao0), fastPtrArg(d.dPos),
				fastPtrArg(q1), fastPtrArg(kLayer1), fastPtrArg(vLayer1), fastPtrArg(ao1), fastPtrArg(st.dPos1),
				fastIntArg(d.cfg.NumAttentionHeads), fastIntArg(d.cfg.NumKeyValueHeads),
				fastIntArg(d.cfg.HeadDim), fastFloatArg(attnScale), fastIntArg(window),
			}); err != nil {
				return err
			}
		}

		if useQ4DP4A {
			if err := quantQ4B2(ao0, ao1, d.qDim); err != nil {
				return err
			}
			if err := d.launchDualDot(st, stream, db2GemvQ4DP4A, hGrid, 128, []fastTypedArg{
				fastPtrArg(layer.wo.dataPtr), fastPtrArg(layer.wo.scalesPtr),
				fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
				fastPtrArg(st.dQXE1), fastPtrArg(st.dQXO1), fastPtrArg(st.dQXS1), fastPtrArg(st.dQXSum1),
				fastPtrArg(layer.bo), fastPtrArg(oo0), fastPtrArg(oo1),
				fastIntArg(hidden), fastIntArg(d.qDim),
			}); err != nil {
				return err
			}
			if err := d.launchDualDot(st, stream, db2AddRMSNormQ4F32, 2, 256, []fastTypedArg{
				fastPtrArg(x0), fastPtrArg(oo0), fastPtrArg(x1), fastPtrArg(oo1),
				fastPtrArg(layer.norm2W), fastPtrArg(xn0), fastPtrArg(xn1),
				fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
				fastPtrArg(st.dQXE1), fastPtrArg(st.dQXO1), fastPtrArg(st.dQXS1), fastPtrArg(st.dQXSum1),
				fastIntArg(hidden), fastFloatArg(eps),
			}); err != nil {
				return err
			}
		} else if useQ8DP4A {
			if !attnQuantized {
				if err := quantQ8B2(ao0, ao1, d.qDim); err != nil {
					return err
				}
			}
			if err := d.launchDualDot(st, stream, db2GemvQ8DP4A, hGrid, 128, []fastTypedArg{
				fastPtrArg(layer.wo.dataPtr), fastPtrArg(layer.wo.scalesPtr),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
				fastPtrArg(st.dQX81), fastPtrArg(st.dQXS1),
				fastPtrArg(layer.bo), fastPtrArg(oo0), fastPtrArg(oo1),
				fastIntArg(hidden), fastIntArg(d.qDim),
			}); err != nil {
				return err
			}
			if err := d.launchDualDot(st, stream, db2AddRMSNormQ8F32, 2, 256, []fastTypedArg{
				fastPtrArg(x0), fastPtrArg(oo0), fastPtrArg(x1), fastPtrArg(oo1),
				fastPtrArg(layer.norm2W), fastPtrArg(xn0), fastPtrArg(xn1),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
				fastPtrArg(st.dQX81), fastPtrArg(st.dQXS1),
				fastIntArg(hidden), fastFloatArg(eps),
			}); err != nil {
				return err
			}
		} else {
			if err := launchGemvB2(ao0, ao1, layer.wo, layer.bo, oo0, oo1, hidden, d.qDim); err != nil {
				return err
			}
			if err := st.mod.LaunchTyped1D(stream, int(db2AddRMSNormF32), 2, 256, []fastTypedArg{
				fastPtrArg(x0), fastPtrArg(oo0), fastPtrArg(x1), fastPtrArg(oo1),
				fastPtrArg(layer.norm2W), fastPtrArg(xn0), fastPtrArg(xn1),
				fastIntArg(hidden), fastFloatArg(eps),
			}); err != nil {
				return err
			}
		}

		// MLP
		if useQ4DP4A {
			if err := d.launchDualDot(st, stream, db2GemvGateUpQ4DP4A, mlpGrid, 128, []fastTypedArg{
				fastPtrArg(layer.wGate.dataPtr), fastPtrArg(layer.wGate.scalesPtr),
				fastPtrArg(layer.wUp.dataPtr), fastPtrArg(layer.wUp.scalesPtr),
				fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
				fastPtrArg(st.dQXE1), fastPtrArg(st.dQXO1), fastPtrArg(st.dQXS1), fastPtrArg(st.dQXSum1),
				fastPtrArg(g0), fastPtrArg(g1),
				fastIntArg(inter), fastIntArg(hidden),
			}); err != nil {
				return err
			}
			if err := quantQ4B2(g0, g1, inter); err != nil {
				return err
			}
			if err := d.launchDualDot(st, stream, db2GemvQ4DP4A, hGrid, 128, []fastTypedArg{
				fastPtrArg(layer.wDown.dataPtr), fastPtrArg(layer.wDown.scalesPtr),
				fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
				fastPtrArg(st.dQXE1), fastPtrArg(st.dQXO1), fastPtrArg(st.dQXS1), fastPtrArg(st.dQXSum1),
				fastPtrArg(0), fastPtrArg(dn0), fastPtrArg(dn1),
				fastIntArg(hidden), fastIntArg(inter),
			}); err != nil {
				return err
			}
		} else if useQ8DP4A {
			if err := d.launchDualDot(st, stream, db2GemvGateUpQ8DP4A, mlpGrid, 128, []fastTypedArg{
				fastPtrArg(layer.wGate.dataPtr), fastPtrArg(layer.wGate.scalesPtr),
				fastPtrArg(layer.wUp.dataPtr), fastPtrArg(layer.wUp.scalesPtr),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
				fastPtrArg(st.dQX81), fastPtrArg(st.dQXS1),
				fastPtrArg(g0), fastPtrArg(g1),
				fastIntArg(inter), fastIntArg(hidden),
			}); err != nil {
				return err
			}
			if err := quantQ8B2(g0, g1, inter); err != nil {
				return err
			}
			if err := d.launchDualDot(st, stream, db2GemvQ8DP4A, hGrid, 128, []fastTypedArg{
				fastPtrArg(layer.wDown.dataPtr), fastPtrArg(layer.wDown.scalesPtr),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
				fastPtrArg(st.dQX81), fastPtrArg(st.dQXS1),
				fastPtrArg(0), fastPtrArg(dn0), fastPtrArg(dn1),
				fastIntArg(hidden), fastIntArg(inter),
			}); err != nil {
				return err
			}
		} else {
			if err := launchGemvB2(xn0, xn1, layer.wGate, 0, g0, g1, inter, hidden); err != nil {
				return err
			}
			if err := launchGemvB2(xn0, xn1, layer.wUp, 0, u0, u1, inter, hidden); err != nil {
				return err
			}
			swGrid := uint32((inter + 255) / 256)
			if err := st.mod.LaunchTyped1D(stream, int(db2SwiGLUF32), swGrid, 256, []fastTypedArg{
				fastPtrArg(g0), fastPtrArg(u0), fastPtrArg(g1), fastPtrArg(u1), fastIntArg(inter),
			}); err != nil {
				return err
			}
			if err := launchGemvB2(g0, g1, layer.wDown, 0, dn0, dn1, hidden, inter); err != nil {
				return err
			}
		}

		// Fuse residual add + next norm1 (or finalNorm on last layer).
		var nextNorm, dst0, dst1 uint64
		if l+1 < logical {
			nextNorm = d.layers[d.cfg.LogicalPhysicalLayer(l+1)].norm1W
			dst0, dst1 = xn0, xn1
		} else {
			nextNorm = d.finalNormW
			dst0, dst1 = d.dLastNorm, st.dLastNorm1
		}
		if useQ4DP4A {
			if err := d.launchDualDot(st, stream, db2AddRMSNormQ4F32, 2, 256, []fastTypedArg{
				fastPtrArg(x0), fastPtrArg(dn0), fastPtrArg(x1), fastPtrArg(dn1),
				fastPtrArg(nextNorm), fastPtrArg(dst0), fastPtrArg(dst1),
				fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
				fastPtrArg(st.dQXE1), fastPtrArg(st.dQXO1), fastPtrArg(st.dQXS1), fastPtrArg(st.dQXSum1),
				fastIntArg(hidden), fastFloatArg(eps),
			}); err != nil {
				return err
			}
		} else if useQ8DP4A {
			if err := d.launchDualDot(st, stream, db2AddRMSNormQ8F32, 2, 256, []fastTypedArg{
				fastPtrArg(x0), fastPtrArg(dn0), fastPtrArg(x1), fastPtrArg(dn1),
				fastPtrArg(nextNorm), fastPtrArg(dst0), fastPtrArg(dst1),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
				fastPtrArg(st.dQX81), fastPtrArg(st.dQXS1),
				fastIntArg(hidden), fastFloatArg(eps),
			}); err != nil {
				return err
			}
		} else {
			if err := st.mod.LaunchTyped1D(stream, int(db2AddRMSNormF32), 2, 256, []fastTypedArg{
				fastPtrArg(x0), fastPtrArg(dn0), fastPtrArg(x1), fastPtrArg(dn1),
				fastPtrArg(nextNorm), fastPtrArg(dst0), fastPtrArg(dst1),
				fastIntArg(hidden), fastFloatArg(eps),
			}); err != nil {
				return err
			}
		}
		fusedPrevAddNorm = true
	}

	if computeLogits {
		if useQ4DP4A && lmHead.format == "q4" && lmHead.groupSize == 64 && (lmHead.dataPtr&15) == 0 && (lmHead.cols&63) == 0 {
			gxL := uint32((outWidth + 7) / 8)
			if err := d.launchDualDot(st, stream, db2GemvQ4DP4A, gxL, 128, []fastTypedArg{
				fastPtrArg(lmHead.dataPtr), fastPtrArg(lmHead.scalesPtr),
				fastPtrArg(d.dQXE), fastPtrArg(d.dQXO), fastPtrArg(d.dQXS), fastPtrArg(d.dQXSum),
				fastPtrArg(st.dQXE1), fastPtrArg(st.dQXO1), fastPtrArg(st.dQXS1), fastPtrArg(st.dQXSum1),
				fastPtrArg(0), fastPtrArg(d.dLogits), fastPtrArg(st.dLogits1),
				fastIntArg(outWidth), fastIntArg(hidden),
			}); err != nil {
				return err
			}
		} else if useQ8DP4A && lmHead.format == "q8" && lmHead.groupSize == 64 && (lmHead.dataPtr&15) == 0 && (lmHead.cols&63) == 0 {
			gxL := uint32((outWidth + 7) / 8)
			if err := d.launchDualDot(st, stream, db2GemvQ8DP4A, gxL, 128, []fastTypedArg{
				fastPtrArg(lmHead.dataPtr), fastPtrArg(lmHead.scalesPtr),
				fastPtrArg(d.dQX8), fastPtrArg(d.dQXS),
				fastPtrArg(st.dQX81), fastPtrArg(st.dQXS1),
				fastPtrArg(0), fastPtrArg(d.dLogits), fastPtrArg(st.dLogits1),
				fastIntArg(outWidth), fastIntArg(hidden),
			}); err != nil {
				return err
			}
		} else {
			if err := launchGemvB2(d.dLastNorm, st.dLastNorm1, lmHead, 0, d.dLogits, st.dLogits1, outWidth, hidden); err != nil {
				return err
			}
		}
		if d.cfg.FinalLogitSoftcap > 0 {
			gx := uint32((outWidth + 255) / 256)
			if err := st.mod.LaunchTyped1D(stream, int(db2SoftcapF32), gx, 256, []fastTypedArg{
				fastPtrArg(d.dLogits), fastPtrArg(st.dLogits1), fastIntArg(outWidth), fastFloatArg(float32(d.cfg.FinalLogitSoftcap)),
			}); err != nil {
				return err
			}
		}
	}
		return nil
	}

	needCapture := st.graphExec == nil ||
		st.graphCache0 != cache0 || st.graphCache1 != cache1 ||
		st.graphLogits != computeLogits || st.graphLoRAGen != d.loraGen ||
		st.graphLogitGen != d.logitRangeGen || st.graphScratch != d.scratchCap ||
		st.graphRoPEMax != d.ropeMax
	if needCapture {
		if st.graph != nil || st.graphExec != nil {
			C.eosB2DestroyGraph(d.rt.ptr, st.graph, st.graphExec)
			st.graph = nil
			st.graphExec = nil
		}
		if C.eosB2BeginCapture(d.rt.ptr, cuStream, &cErr) != 0 {
			return nil, nil, nil, nil, cStringError(cErr)
		}
		enqErr := enqueueB2Step()
		var g C.CUgraph
		var exec C.CUgraphExec
		var endErr error
		if C.eosB2EndCapture(d.rt.ptr, cuStream, &g, &exec, &cErr) != 0 {
			endErr = cStringError(cErr)
		}
		if enqErr != nil {
			if g != nil || exec != nil {
				C.eosB2DestroyGraph(d.rt.ptr, g, exec)
			}
			return nil, nil, nil, nil, enqErr
		}
		if endErr != nil {
			return nil, nil, nil, nil, endErr
		}
		st.graph = g
		st.graphExec = exec
		st.graphCache0 = cache0
		st.graphCache1 = cache1
		st.graphLogits = computeLogits
		st.graphLoRAGen = d.loraGen
		st.graphLogitGen = d.logitRangeGen
		st.graphScratch = d.scratchCap
		st.graphRoPEMax = d.ropeMax
	}
	if C.eosB2LaunchGraph(d.rt.ptr, st.graphExec, cuStream, &cErr) != 0 {
		return nil, nil, nil, nil, cStringError(cErr)
	}
	if computeLogits {
		if C.eosB2DownloadAsync(d.rt.ptr, d.hLogits, C.CUdeviceptr(d.dLogits), C.size_t(outWidth*4), cuStream, &cErr) != 0 {
			return nil, nil, nil, nil, cStringError(cErr)
		}
		if C.eosB2DownloadAsync(d.rt.ptr, st.hLogits1, C.CUdeviceptr(st.dLogits1), C.size_t(outWidth*4), cuStream, &cErr) != 0 {
			return nil, nil, nil, nil, cStringError(cErr)
		}
	}
	if C.eosB2DownloadAsync(d.rt.ptr, d.hHidden, C.CUdeviceptr(d.dLastNorm), C.size_t(hidden*4), cuStream, &cErr) != 0 {
		return nil, nil, nil, nil, cStringError(cErr)
	}
	if C.eosB2DownloadAsync(d.rt.ptr, st.hHidden1, C.CUdeviceptr(st.dLastNorm1), C.size_t(hidden*4), cuStream, &cErr) != 0 {
		return nil, nil, nil, nil, cStringError(cErr)
	}
	if C.eosB2StreamSync(d.rt.ptr, cuStream, &cErr) != 0 {
		return nil, nil, nil, nil, cStringError(cErr)
	}

	hidden0 = make([]float32, hidden)
	hidden1 = make([]float32, hidden)
	copy(hidden0, unsafe.Slice((*float32)(d.hHidden), hidden))
	copy(hidden1, unsafe.Slice((*float32)(st.hHidden1), hidden))
	if computeLogits {
		logits0 = make([]float32, outWidth)
		logits1 = make([]float32, outWidth)
		copy(logits0, unsafe.Slice((*float32)(d.hLogits), outWidth))
		copy(logits1, unsafe.Slice((*float32)(st.hLogits1), outWidth))
	}
	for l := 0; l < logical; l++ {
		cache0.seqLens[l]++
		cache1.seqLens[l]++
	}
	return logits0, hidden0, logits1, hidden1, nil
}
