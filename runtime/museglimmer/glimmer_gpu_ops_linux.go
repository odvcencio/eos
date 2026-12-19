//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"runtime"
	"strconv"
	"unsafe"

	"github.com/ebitengine/purego"
)

// glimmerOpsCUDASource contains self-contained (zero #include!) CUDA kernels
// for 100% GPU-resident Muse Glimmer 1.5 decode, batched prefill, and
// speculative verification on Blackwell SM 12.0 GPUs.
const glimmerOpsCUDASource = `
__constant__ float c_e2m1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ unsigned short f32_to_f16(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

// L1-bypassing streaming global loads for single-use NVFP4 weight matrices so
// 14.9 GB of weights never thrash the hot 26 KB / 78 KB activation vector in L1.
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

// Exact IEEE/NVIDIA FP8 E4M3FN decode matching recurrent_moe_nvfp4_sm120.cu.
// Branchless integer ALU avoids constant-memory serialization across lanes.
__device__ __forceinline__ float glimmer_decode_ue4m3(unsigned char raw) {
    unsigned int b = (unsigned int)(raw & 0x7fu);
    if (b == 0x7fu) return 0.0f;
    unsigned int e = b >> 3;
    if (e == 0u) return (float)b * (1.0f / 512.0f);
    unsigned int bits = ((e + 120u) << 23) | ((b & 7u) << 20);
    return __uint_as_float(bits);
}

// Decode two packed E2M1 nibbles (low nibble = even, high nibble = odd) to float32.
// Uses Blackwell/Hopper hardware cvt.rn.f16x2.e2m1x2 when compiled for sm_100+.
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

__device__ __forceinline__ float nvfp4_gemv_row_warp(
    const unsigned char* __restrict__ wCodes,
    const unsigned char* __restrict__ wScales,
    float wGlobalScale,
    const float* __restrict__ x,
    int row,
    int cols
) {
    int lane = threadIdx.x & 31;
    int groups = cols >> 4;
    const unsigned char* rowC = wCodes + (size_t)row * (cols >> 1);
    const unsigned char* rowS = wScales + (size_t)row * groups;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (int g = lane; g < groups; g += 32) {
        uint2 c = ld_cg_u2(rowC + (g << 3));
        unsigned char sb = ld_cg_u8(rowS + g);
        float sc = glimmer_decode_ue4m3(sb);
        int base4 = g << 2;
        float4 x0 = __ldg(x4 + base4);
        float4 x1 = __ldg(x4 + base4 + 1);
        float4 x2 = __ldg(x4 + base4 + 2);
        float4 x3 = __ldg(x4 + base4 + 3);
        acc = fmaf(glimmer_dot_e2m1_group(c, x0, x1, x2, x3), sc, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    return acc * wGlobalScale;
}

// Grid: (rows + 3) / 4, Block: 128 (4 warps, 1 warp per output row).
extern "C" __global__ __launch_bounds__(128, 8) void glimmer_nvfp4_gemv(
    const unsigned char* __restrict__ wCodes,
    const unsigned char* __restrict__ wScales,
    float wGlobalScale,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    float v = nvfp4_gemv_row_warp(wCodes, wScales, wGlobalScale, x, row, cols);
    if (lane == 0) out[row] = v;
}

// Fused Q + K + V + Gate GEMV in a single grid launch.
// Grid: (2*qDim + 2*kvDim + 3) / 4, Block: 128 (4 warps).
extern "C" __global__ __launch_bounds__(128, 8) void glimmer_nvfp4_qkv_gate_gemv(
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
    int cols
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = blockIdx.x * 4 + warp;
    int total = 2 * qDim + 2 * kvDim;
    if (gid >= total) return;

    const unsigned char* wC;
    const unsigned char* wS;
    float ws;
    float* dst;
    int row;
    if (gid < qDim) {
        wC = qC; wS = qS; ws = qScale; dst = outQ; row = gid;
    } else if (gid < qDim + kvDim) {
        wC = kC; wS = kS; ws = kScale; dst = outK; row = gid - qDim;
    } else if (gid < qDim + 2 * kvDim) {
        wC = vC; wS = vS; ws = vScale; dst = outV; row = gid - (qDim + kvDim);
    } else {
        wC = gC; wS = gS; ws = gScale; dst = outGate; row = gid - (qDim + 2 * kvDim);
    }
    float v = nvfp4_gemv_row_warp(wC, wS, ws, x, row, cols);
    if (lane == 0) dst[row] = v;
}

// Fused MLP Gate + Up + SiLU(g)*u GEMV reading x ONCE per output row.
// Grid: (inter + 3) / 4, Block: 128 (4 warps).
extern "C" __global__ __launch_bounds__(128, 8) void glimmer_nvfp4_gate_up_swiglu_gemv(
    const unsigned char* __restrict__ gC, const unsigned char* __restrict__ gS, float gScale,
    const unsigned char* __restrict__ uC, const unsigned char* __restrict__ uS, float uScale,
    const float* __restrict__ x,
    float* __restrict__ out,
    int inter,
    int cols
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= inter) return;

    int groups = cols >> 4;
    size_t cOff = (size_t)row * (cols >> 1);
    size_t sOff = (size_t)row * groups;
    const unsigned char* grC = gC + cOff;
    const unsigned char* grS = gS + sOff;
    const unsigned char* urC = uC + cOff;
    const unsigned char* urS = uS + sOff;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float accG = 0.0f;
    float accU = 0.0f;
    for (int g = lane; g < groups; g += 32) {
        uint2 cg = ld_cg_u2(grC + (g << 3));
        unsigned char sg = ld_cg_u8(grS + g);
        uint2 cu = ld_cg_u2(urC + (g << 3));
        unsigned char su = ld_cg_u8(urS + g);
        int base4 = g << 2;
        float4 x0 = __ldg(x4 + base4);
        float4 x1 = __ldg(x4 + base4 + 1);
        float4 x2 = __ldg(x4 + base4 + 2);
        float4 x3 = __ldg(x4 + base4 + 3);
        accG = fmaf(glimmer_dot_e2m1_group(cg, x0, x1, x2, x3), glimmer_decode_ue4m3(sg), accG);
        accU = fmaf(glimmer_dot_e2m1_group(cu, x0, x1, x2, x3), glimmer_decode_ue4m3(su), accU);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        accG += __shfl_down_sync(0xffffffffu, accG, off);
        accU += __shfl_down_sync(0xffffffffu, accU, off);
    }
    if (lane == 0) {
        float gv = accG * gScale;
        float uv = accU * uScale;
        out[row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

// 2-stage fused lm_head + greedy argmax comparing RAW logits (strictly monotone
// under positive outMult * softcap * tanh(v / softcap)), eliminating 202,048 tanhf calls
// and the 808 KB logits write/read!
// Stage 1 Grid: 512, Block: 128 (4 warps).
extern "C" __global__ __launch_bounds__(128, 8) void glimmer_nvfp4_lmhead_argmax_stage1(
    const unsigned char* __restrict__ wCodes,
    const unsigned char* __restrict__ wScales,
    float wGlobalScale,
    const float* __restrict__ x,
    int vocab,
    int cols,
    float* __restrict__ blockBestVal,
    int* __restrict__ blockBestIdx
) {
    __shared__ float sVal[4];
    __shared__ int sIdx[4];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int stride = gridDim.x * 4;
    float bestV = -1e30f;
    int bestI = 0x7fffffff;

    for (int row = blockIdx.x * 4 + warp; row < vocab; row += stride) {
        float v = nvfp4_gemv_row_warp(wCodes, wScales, wGlobalScale, x, row, cols);
        if (lane == 0) {
            if (v > bestV || (v == bestV && row < bestI)) {
                bestV = v;
                bestI = row;
            }
        }
    }
    if (lane == 0) {
        sVal[warp] = bestV;
        sIdx[warp] = bestI;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sVal[0];
        int bi = sIdx[0];
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (sVal[i] > bv || (sVal[i] == bv && sIdx[i] < bi)) {
                bv = sVal[i];
                bi = sIdx[i];
            }
        }
        blockBestVal[blockIdx.x] = bv;
        blockBestIdx[blockIdx.x] = bi;
    }
}

// Stage 2 Grid: 1, Block: 512.
extern "C" __global__ void glimmer_nvfp4_lmhead_argmax_stage2(
    const float* __restrict__ blockBestVal,
    const int* __restrict__ blockBestIdx,
    int numBlocks,
    float outMult,
    float softcap,
    int* __restrict__ outBestID,
    float* __restrict__ outBestVal
) {
    __shared__ float sVal[512];
    __shared__ int sIdx[512];
    int tid = threadIdx.x;
    float bv = -1e30f;
    int bi = 0x7fffffff;
    for (int i = tid; i < numBlocks; i += blockDim.x) {
        float rv = blockBestVal[i];
        int ri = blockBestIdx[i];
        if (rv > bv || (rv == bv && ri < bi)) {
            bv = rv;
            bi = ri;
        }
    }
    sVal[tid] = bv;
    sIdx[tid] = bi;
    __syncthreads();
    for (int s = 256; s > 0; s >>= 1) {
        if (tid < s) {
            float rv = sVal[tid + s];
            int ri = sIdx[tid + s];
            if (rv > sVal[tid] || (rv == sVal[tid] && ri < sIdx[tid])) {
                sVal[tid] = rv;
                sIdx[tid] = ri;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        float v = sVal[0] * outMult;
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
        }
        outBestID[0] = (sIdx[0] == 0x7fffffff) ? 0 : sIdx[0];
        outBestVal[0] = v;
    }
}

extern "C" __global__ void glimmer_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n,
    float eps,
    int has_w,
    int add_one
) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) {
        float scale = 1.0f;
        if (has_w) {
            scale = add_one ? (1.0f + w[i]) : w[i];
        }
        out[i] = x[i] * inv * scale;
    }
}

// Fused weightless embed RMSNorm (in-place on x) + layer 0 GemmaRMSNorm(1+wNext) into out.
extern "C" __global__ void glimmer_embed_norm_prenorm_f32(
    float* __restrict__ x,
    const float* __restrict__ wNext,
    float* __restrict__ out,
    int n,
    float eps
) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv1 = rsqrtf(smem[0] / (float)n + eps);
    float sum2 = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i] * inv1;
        x[i] = v;
        sum2 += v * v;
    }
    smem[tid] = sum2;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv2 = rsqrtf(smem[0] / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = x[i] * inv2 * (1.0f + wNext[i]);
    }
}

// Fused post-norm (1+wPost, postEps) + residual add into residual + next pre-norm into out.
extern "C" __global__ void glimmer_postnorm_add_prenorm_f32(
    const float* __restrict__ in,
    const float* __restrict__ wPost,
    float* __restrict__ residual,
    const float* __restrict__ wNext,
    float* __restrict__ out,
    int n,
    float postEps,
    float preEps,
    int addOneNext
) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = in[i];
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float invPost = rsqrtf(smem[0] / (float)n + postEps);
    float sumNext = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float r = residual[i] + in[i] * invPost * (1.0f + wPost[i]);
        residual[i] = r;
        sumNext += r * r;
    }
    smem[tid] = sumNext;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float invPre = rsqrtf(smem[0] / (float)n + preEps);
    for (int i = tid; i < n; i += blockDim.x) {
        float sc = addOneNext ? (1.0f + wNext[i]) : wNext[i];
        out[i] = residual[i] * invPre * sc;
    }
}

extern "C" __global__ void glimmer_postnorm_res_add_f32(
    const float* __restrict__ in,
    const float* __restrict__ w,
    float* __restrict__ residual,
    int n,
    float eps
) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = in[i];
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) {
        residual[i] += in[i] * inv * (1.0f + w[i]);
    }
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

// Grid: (nQ + nKV), Block: headDim (assumed <= 256, Muse Glimmer uses 128).
extern "C" __global__ void glimmer_qk_norm_rope_kv_append(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned short* __restrict__ kCache,
    unsigned short* __restrict__ vCache,
    int nQ,
    int nKV,
    int headDim,
    int pos,
    int maxSlots,
    int isSliding,
    int slidingWindow,
    float ropeTheta,
    float qkScale,
    float eps
) {
    __shared__ float wSum[8];
    __shared__ float vec[256];
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int isQ = (bid < nQ);
    int head = isQ ? bid : (bid - nQ);
    int off = head * headDim;
    float val = (tid < headDim) ? (isQ ? q[off + tid] : k[off + tid]) : 0.0f;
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
            q[off + tid] = outVal * qkScale;
        } else {
            int kvDim = nKV * headDim;
            int slot = isSliding ? (pos % slidingWindow) : (pos % maxSlots);
            int cOff = slot * kvDim + off + tid;
            kCache[cOff] = f32_to_f16(outVal);
            vCache[cOff] = f32_to_f16(v[off + tid]);
        }
    }
}

// Device-state variant for CUDA Graph capture (reads pos = dState[0]).
extern "C" __global__ void glimmer_qk_norm_rope_kv_append_dev(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned short* __restrict__ kCache,
    unsigned short* __restrict__ vCache,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dState,
    int maxSlots,
    int isSliding,
    int slidingWindow,
    float ropeTheta,
    float qkScale,
    float eps
) {
    __shared__ float wSum[8];
    __shared__ float vec[256];
    int pos = dState[0];
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int isQ = (bid < nQ);
    int head = isQ ? bid : (bid - nQ);
    int off = head * headDim;
    float val = (tid < headDim) ? (isQ ? q[off + tid] : k[off + tid]) : 0.0f;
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
            q[off + tid] = outVal * qkScale;
        } else {
            int kvDim = nKV * headDim;
            int slot = isSliding ? (pos % slidingWindow) : (pos % maxSlots);
            int cOff = slot * kvDim + off + tid;
            kCache[cOff] = f32_to_f16(outVal);
            vCache[cOff] = f32_to_f16(v[off + tid]);
        }
    }
}

// Grid: nQ (32), Block: headDim (128).
// Online streaming softmax over FP16 KV cache using warp shuffles (1 sync/tok!).
extern "C" __global__ void glimmer_gqa_decode_gate(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    float* __restrict__ out,
    int nQ,
    int nKV,
    int headDim,
    int seqLen,
    int maxSlots,
    int isSliding,
    int slidingWindow,
    float attnScale
) {
    __shared__ float wSum[8];
    int qh = blockIdx.x;
    int d = threadIdx.x;
    int kvh = qh / (nQ / nKV);
    int qOff = qh * headDim;
    int kvDim = nKV * headDim;
    int kvOff = kvh * headDim;
    float qd = q[qOff + d];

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

// Device-state variant for CUDA Graph capture (reads seqLen = dState[1]).
extern "C" __global__ void glimmer_gqa_decode_gate_dev(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    float* __restrict__ out,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dState,
    int maxSlots,
    int isSliding,
    int slidingWindow,
    float attnScale
) {
    __shared__ float wSum[8];
    int seqLen = dState[1];
    int qh = blockIdx.x;
    int d = threadIdx.x;
    int kvh = qh / (nQ / nKV);
    int qOff = qh * headDim;
    int kvDim = nKV * headDim;
    int kvOff = kvh * headDim;
    float qd = q[qOff + d];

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

// Batched prefill/verify kernels (Grid Y = batch token index b in [0, B)).
extern "C" __global__ void glimmer_rmsnorm_batch_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n,
    float eps,
    int has_w,
    int add_one
) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    size_t rowOff = (size_t)blockIdx.y * n;
    const float* xr = x + rowOff;
    float* outr = out + rowOff;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = xr[i];
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) {
        float scale = 1.0f;
        if (has_w) {
            scale = add_one ? (1.0f + w[i]) : w[i];
        }
        outr[i] = xr[i] * inv * scale;
    }
}

extern "C" __global__ void glimmer_postnorm_res_add_batch_f32(
    const float* __restrict__ in,
    const float* __restrict__ w,
    float* __restrict__ residual,
    int n,
    float eps
) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    size_t rowOff = (size_t)blockIdx.y * n;
    const float* inr = in + rowOff;
    float* resr = residual + rowOff;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = inr[i];
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) {
        resr[i] += inr[i] * inv * (1.0f + w[i]);
    }
}

// Grid: (nQ + nKV, B), Block: headDim.
extern "C" __global__ void glimmer_qk_norm_rope_kv_append_batch(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned short* __restrict__ kCache,
    unsigned short* __restrict__ vCache,
    int nQ,
    int nKV,
    int headDim,
    int basePos,
    int maxSlots,
    int isSliding,
    int slidingWindow,
    float ropeTheta,
    float qkScale,
    float eps
) {
    __shared__ float wSum[8];
    __shared__ float vec[256];
    int bid = blockIdx.x;
    int b = blockIdx.y;
    int pos = basePos + b;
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

// Grid: (nQ, B), Block: headDim. Causal attention for prefill/verify batch.
extern "C" __global__ void glimmer_gqa_prefill_gate_batch(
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
    int b = blockIdx.y;
    int d = threadIdx.x;
    int kvh = qh / (nQ / nKV);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    size_t qOff = (size_t)b * qDim + qh * headDim;
    int kvOff = kvh * headDim;
    float qd = q[qOff + d];

    int seqLen = basePos + b + 1;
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

// Grid: (1, B), Block: 256. Argmax per token row over RAW logits.
extern "C" __global__ void glimmer_argmax_batch(
    const float* __restrict__ logits,
    int vocab,
    int* __restrict__ outBestIDs
) {
    __shared__ float sVal[256];
    __shared__ int sIdx[256];
    int tid = threadIdx.x;
    const float* row = logits + (size_t)blockIdx.y * vocab;
    float bestV = -1e30f;
    int bestI = 0x7fffffff;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = row[i];
        if (v > bestV || (v == bestV && i < bestI)) {
            bestV = v;
            bestI = i;
        }
    }
    sVal[tid] = bestV;
    sIdx[tid] = bestI;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float rv = sVal[tid + s];
            int ri = sIdx[tid + s];
            if (rv > sVal[tid] || (rv == sVal[tid] && ri < sIdx[tid])) {
                sVal[tid] = rv;
                sIdx[tid] = ri;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        outBestIDs[blockIdx.y] = (sIdx[0] == 0x7fffffff) ? 0 : sIdx[0];
    }
}

extern "C" __global__ void glimmer_softcap_argmax(
    const float* __restrict__ logits,
    int vocab,
    float outMult,
    float softcap,
    int* __restrict__ outBestID,
    float* __restrict__ outBestVal
) {
    __shared__ float sVal[256];
    __shared__ int sIdx[256];
    int tid = threadIdx.x;
    float bestV = -1e30f;
    int bestI = 0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = logits[i] * outMult;
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
        }
        if (v > bestV) {
            bestV = v;
            bestI = i;
        }
    }
    sVal[tid] = bestV;
    sIdx[tid] = bestI;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float rv = sVal[tid + s];
            int ri = sIdx[tid + s];
            if (rv > sVal[tid] || (rv == sVal[tid] && ri < sIdx[tid])) {
                sVal[tid] = rv;
                sIdx[tid] = ri;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        outBestID[0] = sIdx[0];
        outBestVal[0] = sVal[0];
    }
}
`

type glimmerOps struct {
	nvrtcLib          uintptr
	module            uintptr
	kRMSNorm          uintptr
	kPostAdd          uintptr
	kQKNormRoPE       uintptr
	kGQAGate          uintptr
	kArgmax           uintptr
	kGEMV             uintptr
	kQKVGateGEMV      uintptr
	kGateUpSwiGLUGEMV uintptr
	kLMHeadArgmax1    uintptr
	kLMHeadArgmax2    uintptr
	kEmbedNormPrenorm uintptr
	kPostAddPrenorm   uintptr
	kQKNormRoPEDev    uintptr
	kGQAGateDev       uintptr
	kRMSNormBatch     uintptr
	kPostAddBatch     uintptr
	kQKNormRoPEBatch  uintptr
	kGQAPrefillBatch  uintptr
	kArgmaxBatch      uintptr
}

type nvrtcOpsAPI struct {
	create  func(*uintptr, *byte, *byte, int32, **byte, **byte) int32
	compile func(uintptr, int32, **byte) int32
	ptxSize func(uintptr, *uintptr) int32
	ptx     func(uintptr, *byte) int32
	logSize func(uintptr, *uintptr) int32
	log     func(uintptr, *byte) int32
	destroy func(*uintptr) int32
}

func compileGlimmerOps(d nvfp4Driver, smMajor, smMinor int) (*glimmerOps, error) {
	var nvLib uintptr
	var err error
	for _, name := range []string{
		"libnvrtc.so",
		"libnvrtc.so.13",
		"libnvrtc.so.12",
		"/usr/local/cuda/lib64/libnvrtc.so",
		"/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
	} {
		nvLib, err = purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err == nil {
			break
		}
	}
	if nvLib == 0 {
		return nil, fmt.Errorf("%w: libnvrtc not found: %v", ErrCUDAUnavailable, err)
	}
	var nv nvrtcOpsAPI
	for _, s := range []struct {
		n string
		p any
	}{
		{"nvrtcCreateProgram", &nv.create},
		{"nvrtcCompileProgram", &nv.compile},
		{"nvrtcGetPTXSize", &nv.ptxSize},
		{"nvrtcGetPTX", &nv.ptx},
		{"nvrtcGetProgramLogSize", &nv.logSize},
		{"nvrtcGetProgramLog", &nv.log},
		{"nvrtcDestroyProgram", &nv.destroy},
	} {
		addr, e := purego.Dlsym(nvLib, s.n)
		if e != nil {
			_ = purego.Dlclose(nvLib)
			return nil, fmt.Errorf("%w: missing %s: %v", ErrCUDAUnavailable, s.n, e)
		}
		purego.RegisterFunc(s.p, addr)
	}

	src := append([]byte(glimmerOpsCUDASource), 0)
	fname := []byte("glimmer_ops.cu\x00")
	var prog uintptr
	if rc := nv.create(&prog, &src[0], &fname[0], 0, nil, nil); rc != 0 {
		_ = purego.Dlclose(nvLib)
		return nil, fmt.Errorf("nvrtcCreateProgram failed: %d", rc)
	}
	archStr := "--gpu-architecture=compute_" + strconv.Itoa(smMajor) + strconv.Itoa(smMinor)
	if smMajor >= 12 {
		// Blackwell architecture-specific target enables native cvt.rn.f16x2.e2m1x2.
		archStr += "a"
	}
	arch := []byte(archStr + "\x00")
	opts := []*byte{&arch[0]}
	rc := nv.compile(prog, 1, &opts[0])
	if rc != 0 && smMajor >= 12 {
		archFallback := []byte("--gpu-architecture=compute_" + strconv.Itoa(smMajor) + strconv.Itoa(smMinor) + "\x00")
		optsFB := []*byte{&archFallback[0]}
		rc = nv.compile(prog, 1, &optsFB[0])
		runtime.KeepAlive(archFallback)
		runtime.KeepAlive(optsFB)
	}
	runtime.KeepAlive(src)
	runtime.KeepAlive(fname)
	runtime.KeepAlive(arch)
	runtime.KeepAlive(opts)
	if rc != 0 {
		rc = nv.compile(prog, 0, nil)
	}
	if rc != 0 {
		var lsz uintptr
		_ = nv.logSize(prog, &lsz)
		logBuf := make([]byte, lsz)
		if lsz > 0 {
			_ = nv.log(prog, &logBuf[0])
		}
		_ = nv.destroy(&prog)
		_ = purego.Dlclose(nvLib)
		return nil, fmt.Errorf("glimmer_ops NVRTC compile error (%d): %s", rc, string(logBuf))
	}
	var psz uintptr
	if rc := nv.ptxSize(prog, &psz); rc != 0 || psz == 0 {
		_ = nv.destroy(&prog)
		_ = purego.Dlclose(nvLib)
		return nil, fmt.Errorf("nvrtcGetPTXSize failed: %d", rc)
	}
	ptx := make([]byte, psz)
	if rc := nv.ptx(prog, &ptx[0]); rc != 0 {
		_ = nv.destroy(&prog)
		_ = purego.Dlclose(nvLib)
		return nil, fmt.Errorf("nvrtcGetPTX failed: %d", rc)
	}
	_ = nv.destroy(&prog)

	ops := &glimmerOps{nvrtcLib: nvLib}
	if err := cudaErr("cuModuleLoadData(glimmer_ops)", d.load(&ops.module, unsafe.Pointer(&ptx[0]))); err != nil {
		_ = purego.Dlclose(nvLib)
		return nil, err
	}
	runtime.KeepAlive(ptx)

	for _, s := range []struct {
		n   string
		dst *uintptr
	}{
		{"glimmer_rmsnorm_f32", &ops.kRMSNorm},
		{"glimmer_postnorm_res_add_f32", &ops.kPostAdd},
		{"glimmer_qk_norm_rope_kv_append", &ops.kQKNormRoPE},
		{"glimmer_gqa_decode_gate", &ops.kGQAGate},
		{"glimmer_softcap_argmax", &ops.kArgmax},
		{"glimmer_nvfp4_gemv", &ops.kGEMV},
		{"glimmer_nvfp4_qkv_gate_gemv", &ops.kQKVGateGEMV},
		{"glimmer_nvfp4_gate_up_swiglu_gemv", &ops.kGateUpSwiGLUGEMV},
		{"glimmer_nvfp4_lmhead_argmax_stage1", &ops.kLMHeadArgmax1},
		{"glimmer_nvfp4_lmhead_argmax_stage2", &ops.kLMHeadArgmax2},
		{"glimmer_embed_norm_prenorm_f32", &ops.kEmbedNormPrenorm},
		{"glimmer_postnorm_add_prenorm_f32", &ops.kPostAddPrenorm},
		{"glimmer_qk_norm_rope_kv_append_dev", &ops.kQKNormRoPEDev},
		{"glimmer_gqa_decode_gate_dev", &ops.kGQAGateDev},
		{"glimmer_rmsnorm_batch_f32", &ops.kRMSNormBatch},
		{"glimmer_postnorm_res_add_batch_f32", &ops.kPostAddBatch},
		{"glimmer_qk_norm_rope_kv_append_batch", &ops.kQKNormRoPEBatch},
		{"glimmer_gqa_prefill_gate_batch", &ops.kGQAPrefillBatch},
		{"glimmer_argmax_batch", &ops.kArgmaxBatch},
	} {
		cn := append([]byte(s.n), 0)
		e := cudaErr("cuModuleGetFunction("+s.n+")", d.fn(s.dst, ops.module, &cn[0]))
		runtime.KeepAlive(cn)
		if e != nil {
			_ = d.unload(ops.module)
			_ = purego.Dlclose(nvLib)
			return nil, e
		}
	}
	return ops, nil
}

func (o *glimmerOps) close(d nvfp4Driver) {
	if o == nil {
		return
	}
	if o.module != 0 {
		_ = d.unload(o.module)
		o.module = 0
	}
	if o.nvrtcLib != 0 {
		_ = purego.Dlclose(o.nvrtcLib)
		o.nvrtcLib = 0
	}
}
