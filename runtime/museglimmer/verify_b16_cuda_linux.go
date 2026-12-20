//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"runtime"
	"unsafe"
)

const verifyB16CUDASrc = `
__constant__ float c_e2m1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ unsigned short f32_to_f16(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ uint2 ld_cg_u2(const void* p) {
    uint2 v;
    asm("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ unsigned char ld_cg_u8(const unsigned char* p) {
    unsigned int v;
    asm("ld.global.cg.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return (unsigned char)v;
}

__device__ __forceinline__ float glimmer_decode_ue4m3(unsigned char raw) {
    unsigned int b = (unsigned int)(raw & 0x7fu);
    if (b == 0x7fu) return 0.0f;
    unsigned int e = b >> 3;
    if (e == 0u) return (float)b * (1.0f / 512.0f);
    unsigned int bits = ((e + 120u) << 23) | ((b & 7u) << 20);
    return __uint_as_float(bits);
}

__device__ __forceinline__ void glimmer_decode_e2m1x2(unsigned int byteVal, float& f0, float& f1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned int h2;
    asm("{\n\t"
        ".reg .b8 _b;\n\t"
        "cvt.u8.u32 _b, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, _b;\n\t"
        "}" : "=r"(h2) : "r"(byteVal));
    unsigned short h0 = (unsigned short)(h2 & 0xffffu);
    unsigned short h1 = (unsigned short)(h2 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(h1));
#else
    f0 = c_e2m1[byteVal & 0x0fu];
    f1 = c_e2m1[(byteVal >> 4) & 0x0fu];
#endif
}

__device__ __forceinline__ float glimmer_dot_e2m1_group(uint2 c, const float4& x0, const float4& x1, const float4& x2, const float4& x3) {
    float s = 0.0f;
    float w0, w1;
    glimmer_decode_e2m1x2(c.x & 0xffu, w0, w1);
    s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
    glimmer_decode_e2m1x2((c.x >> 8) & 0xffu, w0, w1);
    s = fmaf(w0, x0.z, s); s = fmaf(w1, x0.w, s);
    glimmer_decode_e2m1x2((c.x >> 16) & 0xffu, w0, w1);
    s = fmaf(w0, x1.x, s); s = fmaf(w1, x1.y, s);
    glimmer_decode_e2m1x2((c.x >> 24) & 0xffu, w0, w1);
    s = fmaf(w0, x1.z, s); s = fmaf(w1, x1.w, s);
    glimmer_decode_e2m1x2(c.y & 0xffu, w0, w1);
    s = fmaf(w0, x2.x, s); s = fmaf(w1, x2.y, s);
    glimmer_decode_e2m1x2((c.y >> 8) & 0xffu, w0, w1);
    s = fmaf(w0, x2.z, s); s = fmaf(w1, x2.w, s);
    glimmer_decode_e2m1x2((c.y >> 16) & 0xffu, w0, w1);
    s = fmaf(w0, x3.x, s); s = fmaf(w1, x3.y, s);
    glimmer_decode_e2m1x2((c.y >> 24) & 0xffu, w0, w1);
    s = fmaf(w0, x3.z, s); s = fmaf(w1, x3.w, s);
    return s;
}

__device__ __forceinline__ float glimmer_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float4 glimmer_q4_unpack4(unsigned short pk, unsigned short scH) {
    float sc = f16_to_f32(scH);
    float4 o;
    o.x = ((float)(pk & 0x0fu) - 8.0f) * sc;
    o.y = ((float)((pk >> 4) & 0x0fu) - 8.0f) * sc;
    o.z = ((float)((pk >> 8) & 0x0fu) - 8.0f) * sc;
    o.w = ((float)((pk >> 12) & 0x0fu) - 8.0f) * sc;
    return o;
}

__device__ __forceinline__ float glimmer_block_sum_hd(float val, int tid, int headDim, float* wSum) {
    int warp = tid >> 5;
    int lane = tid & 31;
    int nWarps = (headDim + 31) >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    if (lane == 0) wSum[warp] = val;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < nWarps; ++i) tot += wSum[i];
    return tot;
}

// Single-weight-read B<=16 NVFP4 GEMV matching glimmer_nvfp4_gemv_batch exact FMA & warp-reduction order.
// Grid: ((rows + 3) / 4, (batch + 15) / 16), Block: 128 (4 warps, 1 warp/row).
extern "C" __global__ __launch_bounds__(128, 4) void glimmer_nvfp4_gemv_b16(
    const unsigned char* __restrict__ wCodes,
    const unsigned char* __restrict__ wScales,
    float wGlobalScale,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols,
    int batch
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int bBase = blockIdx.y * 16;
    if (row >= rows || bBase >= batch) return;
    int validB = batch - bBase;
    if (validB > 16) validB = 16;

    int groups = cols >> 4;
    const unsigned char* rowC = wCodes + (size_t)row * (cols >> 1);
    const unsigned char* rowS = wScales + (size_t)row * groups;
    const float4* x4Base = reinterpret_cast<const float4*>(x + (size_t)bBase * cols);
    int stride4 = cols >> 2;

    float acc[16];
    #pragma unroll
    for (int b = 0; b < 16; ++b) acc[b] = 0.0f;

    for (int g = lane; g < groups; g += 32) {
        uint2 c = ld_cg_u2(rowC + (g << 3));
        unsigned char sb = ld_cg_u8(rowS + g);
        float sc = glimmer_decode_ue4m3(sb);
        int base4 = g << 2;
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            if (b < validB) {
                const float4* x4 = x4Base + (size_t)b * stride4 + base4;
                float4 x0 = __ldg(x4);
                float4 x1 = __ldg(x4 + 1);
                float4 x2 = __ldg(x4 + 2);
                float4 x3 = __ldg(x4 + 3);
                acc[b] = fmaf(glimmer_dot_e2m1_group(c, x0, x1, x2, x3), sc, acc[b]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < 16; ++b) {
        if (b < validB) {
            float s = acc[b];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_down_sync(0xffffffffu, s, off);
            }
            if (lane == 0) out[(size_t)(bBase + b) * rows + row] = s * wGlobalScale;
        }
    }
}

// Batched FP16/sliding GQA decode gate matching glimmer_gqa_decode_gate EXACTLY
// (same KV layout, same block=headDim glimmer_block_sum_hd reduction, same online softmax, same sigmoid gate).
// Grid: (nQ, batch), Block: headDim (128).
extern "C" __global__ void glimmer_gqa_decode_gate_batch128(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    float* __restrict__ out,
    int nQ,
    int nKV,
    int headDim,
    int basePos,
    int maxSlots,
    int isSliding,
    int slidingWindow,
    float attnScale
) {
    __shared__ float wSum[8];
    int qh = blockIdx.x;
    int row = blockIdx.y;
    int d = threadIdx.x;
    if (d >= headDim) return;

    int kvh = qh / (nQ / nKV);
    int qDim = nQ * headDim;
    int qOff = row * qDim + qh * headDim;
    int kvDim = nKV * headDim;
    int kvOff = kvh * headDim;
    float qd = q[qOff + d];

    int seqLen = basePos + row + 1;
    int cap = isSliding ? slidingWindow : maxSlots;
    int activeLen = seqLen < cap ? seqLen : cap;
    int startPos = seqLen > cap ? (seqLen - cap) : 0;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int i = 0; i < activeLen; ++i) {
        int pos = startPos + i;
        int slot = pos % cap;
        int base = slot * kvDim + kvOff;
        float dot = glimmer_block_sum_hd(qd * f16_to_f32(kCache[base + d]), d, headDim, wSum);
        float sc = dot * attnScale;
        float newM = sc > m ? sc : m;
        float alpha = __expf(m - newM);
        float beta = __expf(sc - newM);
        l = l * alpha + beta;
        acc = acc * alpha + beta * f16_to_f32(vCache[base + d]);
        m = newM;
    }

    float a = (l > 0.0f) ? (acc / l) : 0.0f;
    float g = gate[qOff + d];
    float sig = 1.0f / (1.0f + __expf(-g));
    out[qOff + d] = a * sig;
}

// Fused batched Q+K+V+Gate NVFP4 GEMV matching glimmer_nvfp4_gemv_batch exact FMA & warp-reduction order.
// Grid: ((2*qDim + 2*kvDim + 3) / 4, (batch + 7) / 8), Block: 128 (4 warps, 1 warp/row).
extern "C" __global__ __launch_bounds__(128, 4) void glimmer_nvfp4_qkv_gate_gemv_batch(
    const unsigned char* __restrict__ qC, const unsigned char* __restrict__ qS, float qScale,
    const unsigned char* __restrict__ kC, const unsigned char* __restrict__ kS, float kScale,
    const unsigned char* __restrict__ vC, const unsigned char* __restrict__ vS, float vScale,
    const unsigned char* __restrict__ gC, const unsigned char* __restrict__ gS, float gScale,
    const float* __restrict__ x,
    float* __restrict__ outQ,
    float* __restrict__ outK,
    float* __restrict__ outV,
    float* __restrict__ outGate,
    int qDim,
    int kvDim,
    int cols,
    int batch
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = blockIdx.x * 4 + warp;
    int total = 2 * qDim + 2 * kvDim;
    int bBase = blockIdx.y * 8;
    if (gid >= total || bBase >= batch) return;
    int validB = batch - bBase;
    if (validB > 8) validB = 8;

    const unsigned char* wCodes;
    const unsigned char* wScales;
    float wGlobalScale;
    float* dst;
    int row;
    int outStride;
    if (gid < qDim) {
        wCodes = qC; wScales = qS; wGlobalScale = qScale; dst = outQ; row = gid; outStride = qDim;
    } else if (gid < qDim + kvDim) {
        wCodes = kC; wScales = kS; wGlobalScale = kScale; dst = outK; row = gid - qDim; outStride = kvDim;
    } else if (gid < qDim + 2 * kvDim) {
        wCodes = vC; wScales = vS; wGlobalScale = vScale; dst = outV; row = gid - (qDim + kvDim); outStride = kvDim;
    } else {
        wCodes = gC; wScales = gS; wGlobalScale = gScale; dst = outGate; row = gid - (qDim + 2 * kvDim); outStride = qDim;
    }

    int groups = cols >> 4;
    const unsigned char* rowC = wCodes + (size_t)row * (cols >> 1);
    const unsigned char* rowS = wScales + (size_t)row * groups;
    const float4* x4Base = reinterpret_cast<const float4*>(x + (size_t)bBase * cols);
    int stride4 = cols >> 2;

    float acc[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;

    for (int g = lane; g < groups; g += 32) {
        uint2 c = ld_cg_u2(rowC + (g << 3));
        unsigned char sb = ld_cg_u8(rowS + g);
        float sc = glimmer_decode_ue4m3(sb);
        int base4 = g << 2;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < validB) {
                const float4* x4 = x4Base + (size_t)b * stride4 + base4;
                float4 x0 = __ldg(x4);
                float4 x1 = __ldg(x4 + 1);
                float4 x2 = __ldg(x4 + 2);
                float4 x3 = __ldg(x4 + 3);
                acc[b] = fmaf(glimmer_dot_e2m1_group(c, x0, x1, x2, x3), sc, acc[b]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b < validB) {
            float s = acc[b];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_down_sync(0xffffffffu, s, off);
            }
            if (lane == 0) dst[(size_t)(bBase + b) * outStride + row] = s * wGlobalScale;
        }
    }
}

// Device-position variant of glimmer_gqa_decode_gate_batch128 for CUDA Graph capture.
// Grid: (nQ, batch), Block: headDim (128). Skips dummy rows row >= dVerifyState[1].
extern "C" __global__ void glimmer_gqa_decode_gate_batch128_dev(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    float* __restrict__ out,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dVerifyState,
    int maxSlots,
    int isSliding,
    int slidingWindow,
    float attnScale
) {
    __shared__ float wSum[8];
    int qh = blockIdx.x;
    int row = blockIdx.y;
    int d = threadIdx.x;
    if (d >= headDim) return;
    int basePos = dVerifyState[0];
    int validB = dVerifyState[1];
    if (row >= validB) return;

    int kvh = qh / (nQ / nKV);
    int qDim = nQ * headDim;
    int qOff = row * qDim + qh * headDim;
    int kvDim = nKV * headDim;
    int kvOff = kvh * headDim;
    float qd = q[qOff + d];

    int seqLen = basePos + row + 1;
    int cap = isSliding ? slidingWindow : maxSlots;
    int activeLen = seqLen < cap ? seqLen : cap;
    int startPos = seqLen > cap ? (seqLen - cap) : 0;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int i = 0; i < activeLen; ++i) {
        int pos = startPos + i;
        int slot = pos % cap;
        int base = slot * kvDim + kvOff;
        float dot = glimmer_block_sum_hd(qd * f16_to_f32(kCache[base + d]), d, headDim, wSum);
        float sc = dot * attnScale;
        float newM = sc > m ? sc : m;
        float alpha = __expf(m - newM);
        float beta = __expf(sc - newM);
        l = l * alpha + beta;
        acc = acc * alpha + beta * f16_to_f32(vCache[base + d]);
        m = newM;
    }

    float a = (l > 0.0f) ? (acc / l) : 0.0f;
    float g = gate[qOff + d];
    float sig = 1.0f / (1.0f + __expf(-g));
    out[qOff + d] = a * sig;
}

// Device-position variant of glimmer_gqa_prefill_batch_q4 for CUDA Graph capture.
// Grid: (nQ, batch), Block: 32. Skips dummy rows b >= dVerifyState[1].
extern "C" __global__ void glimmer_gqa_prefill_batch_q4_dev(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned char* __restrict__ kCodes,
    const unsigned short* __restrict__ kScales,
    const unsigned char* __restrict__ vCodes,
    const unsigned short* __restrict__ vScales,
    float* __restrict__ out,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dVerifyState,
    int maxSlots,
    float attnScale
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    int basePos = dVerifyState[0];
    int validB = dVerifyState[1];
    if (b >= validB) return;

    int kvh = qh / (nQ / nKV);
    int qDim = nQ * headDim;
    int dBase = lane << 2;
    int grp = lane >> 2;
    int codeStride = nKV * 64;
    int scaleStride = nKV * 8;
    int kcOff = kvh * 64 + (lane << 1);
    int ksOff = kvh * 8 + grp;
    size_t qOff = (size_t)b * qDim + qh * headDim + dBase;
    float4 qv = *reinterpret_cast<const float4*>(q + qOff);
    qv.x *= attnScale; qv.y *= attnScale; qv.z *= attnScale; qv.w *= attnScale;

    int seqLen = basePos + b + 1;
    int activeLen = seqLen < maxSlots ? seqLen : maxSlots;
    int startPos = seqLen > maxSlots ? (seqLen - maxSlots) : 0;

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int i = 0; i < activeLen; ++i) {
        int slot = (startPos + i) % maxSlots;
        size_t cb = (size_t)slot * codeStride + kcOff;
        size_t sb = (size_t)slot * scaleStride + ksOff;
        unsigned short pkK = *reinterpret_cast<const unsigned short*>(kCodes + cb);
        float4 kf = glimmer_q4_unpack4(pkK, kScales[sb]);
        float dot = qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w;
        float sc = glimmer_warp_sum_f32(dot);
        float newM = sc > m ? sc : m;
        float alpha = __expf(m - newM);
        float beta = __expf(sc - newM);
        unsigned short pkV = *reinterpret_cast<const unsigned short*>(vCodes + cb);
        float4 vf = glimmer_q4_unpack4(pkV, vScales[sb]);
        l = l * alpha + beta;
        a0 = a0 * alpha + beta * vf.x;
        a1 = a1 * alpha + beta * vf.y;
        a2 = a2 * alpha + beta * vf.z;
        a3 = a3 * alpha + beta * vf.w;
        m = newM;
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float4 gv = *reinterpret_cast<const float4*>(gate + qOff);
    float4 res;
    res.x = (a0 * invL) / (1.0f + __expf(-gv.x));
    res.y = (a1 * invL) / (1.0f + __expf(-gv.y));
    res.z = (a2 * invL) / (1.0f + __expf(-gv.z));
    res.w = (a3 * invL) / (1.0f + __expf(-gv.w));
    *reinterpret_cast<float4*>(out + qOff) = res;
}

// Device-position twin of glimmer_qk_norm_rope_kv_append_batch matching its exact
// block=headDim reduction and cosf/sinf order for bit-exact CUDA Graph prefix capture.
// Grid: (nQ + nKV, batch), Block: headDim (128). Skips dummy rows b >= dVerifyState[1].
extern "C" __global__ void glimmer_qk_norm_rope_kv_append_batch_dev128(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned short* __restrict__ kCache,
    unsigned short* __restrict__ vCache,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dVerifyState,
    int maxSlots,
    int isSliding,
    int slidingWindow,
    float ropeTheta,
    float qkScale,
    float eps
) {
    int b = blockIdx.y;
    int validB = dVerifyState[1];
    if (b >= validB) return;
    int pos = dVerifyState[0] + b;
    __shared__ float wSum[8];
    __shared__ float vec[256];
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int isQ = (bid < nQ);
    int head = isQ ? bid : (bid - nQ);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int off = head * headDim;
    size_t rowOff = isQ ? ((size_t)b * qDim + off) : ((size_t)b * kvDim + off);

    float val = (tid < headDim) ? (isQ ? q[rowOff + tid] : k[rowOff + tid]) : 0.0f;
    float tot = glimmer_block_sum_hd(val * val, tid, headDim, wSum);
    float inv = rsqrtf(tot / (float)headDim + eps);
    if (tid < headDim) {
        vec[tid] = val * inv;
    }
    __syncthreads();

    int half = headDim >> 1;
    if (ropeTheta > 0.0f && tid < half) {
        float freq = (float)pos / powf(ropeTheta, (float)(2 * tid) / (float)headDim);
        float c = cosf(freq);
        float s = sinf(freq);
        float x0 = vec[tid];
        float x1 = vec[tid + half];
        vec[tid] = x0 * c - x1 * s;
        vec[tid + half] = x0 * s + x1 * c;
    }
    __syncthreads();
    if (tid < headDim) {
        float outVal = vec[tid];
        if (isQ) {
            q[rowOff + tid] = outVal * qkScale;
        } else {
            int slot = isSliding ? (pos % slidingWindow) : (pos % maxSlots);
            int cOff = slot * kvDim + off + tid;
            kCache[cOff] = f32_to_f16(outVal);
            vCache[cOff] = f32_to_f16(v[rowOff + tid]);
        }
    }
}
`

type verifyB16Ops struct {
	mod                        uintptr
	kGEMVB16                   uintptr
	kGQADecodeGateBatch128     uintptr
	kQKVGateBatch              uintptr
	kGQADecodeGateBatch128Dev  uintptr
	kGQAPrefillBatchQ4Dev      uintptr
	kQKNormRoPEBatchDev128     uintptr
}

func openVerifyB16Ops(d nvfp4Driver, info CUDAHardwareInfo) (*verifyB16Ops, error) {
	ptx, err := compileNVRTCSourceToPTX(verifyB16CUDASrc, "verify_b16.cu", info.SMMajor, info.SMMinor)
	if err != nil {
		return nil, err
	}
	var mod uintptr
	if err = cudaErr("cuModuleLoadData(verify_b16)", d.load(&mod, unsafe.Pointer(&ptx[0]))); err != nil {
		return nil, err
	}
	runtime.KeepAlive(ptx)
	v := &verifyB16Ops{mod: mod}
	for _, s := range []struct {
		name string
		dst  *uintptr
	}{
		{"glimmer_nvfp4_gemv_b16", &v.kGEMVB16},
		{"glimmer_gqa_decode_gate_batch128", &v.kGQADecodeGateBatch128},
		{"glimmer_nvfp4_qkv_gate_gemv_batch", &v.kQKVGateBatch},
		{"glimmer_gqa_decode_gate_batch128_dev", &v.kGQADecodeGateBatch128Dev},
		{"glimmer_gqa_prefill_batch_q4_dev", &v.kGQAPrefillBatchQ4Dev},
		{"glimmer_qk_norm_rope_kv_append_batch_dev128", &v.kQKNormRoPEBatchDev128},
	} {
		n := append([]byte(s.name), 0)
		if err = cudaErr("cuModuleGetFunction("+s.name+")", d.fn(s.dst, mod, &n[0])); err != nil {
			v.Close(d)
			return nil, err
		}
		runtime.KeepAlive(n)
	}
	return v, nil
}

func (v *verifyB16Ops) Close(d nvfp4Driver) {
	if v != nil && v.mod != 0 {
		_ = d.unload(v.mod)
		v.mod = 0
	}
}
