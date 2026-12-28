//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"runtime"
	"strconv"
	"unsafe"

	"github.com/ebitengine/purego"
	"m31labs.dev/eos/internal/nvrtcguard"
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

// Grid: ((rows + 3) / 4, batch), Block: 128 (1 warp per output row).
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
    float v = nvfp4_gemv_row_warp(wCodes, wScales, wGlobalScale, x + blockIdx.y * cols, row, cols);
    if (lane == 0) out[blockIdx.y * rows + row] = v;
}

// Bit-exact batched NVFP4 GEMV (1 <= batch <= 16 via gridDim.y = ceil(batch/8)):
// reads each weight group ONCE per 8-row tile while preserving the exact per-row
// lane/group FMA order of glimmer_nvfp4_gemv.
extern "C" __global__ __launch_bounds__(128, 4) void glimmer_nvfp4_gemv_batch(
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
    int bBase = blockIdx.y * 8;
    if (row >= rows || bBase >= batch) return;
    int validB = batch - bBase;
    if (validB > 8) validB = 8;

    int groups = cols >> 4;
    const unsigned char* rowC = wCodes + (size_t)row * (cols >> 1);
    const unsigned char* rowS = wScales + (size_t)row * groups;
    const float4* x4Base = reinterpret_cast<const float4*>(x + (size_t)bBase * cols);
    int stride4 = cols >> 2;

    float acc[8];
    #pragma unroll
    for (int b = 0; b < 8; b++) acc[b] = 0.0f;

    for (int g = lane; g < groups; g += 32) {
        uint2 c = ld_cg_u2(rowC + (g << 3));
        unsigned char sb = ld_cg_u8(rowS + g);
        float sc = glimmer_decode_ue4m3(sb);
        int base4 = g << 2;
        #pragma unroll
        for (int b = 0; b < 8; b++) {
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
    for (int b = 0; b < 8; b++) {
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

__device__ __forceinline__ float4 glimmer_half4_to_f4(uint2 h) {
    float4 out;
    out.x = f16_to_f32((unsigned short)(h.x & 0xffffu));
    out.y = f16_to_f32((unsigned short)(h.x >> 16));
    out.z = f16_to_f32((unsigned short)(h.y & 0xffffu));
    out.w = f16_to_f32((unsigned short)(h.y >> 16));
    return out;
}

__device__ __forceinline__ float glimmer_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Fused post-norm (1+wPost, postEps) + residual add into residual + next pre-norm into out.
// Register-resident fast path for blockDim.x == 512 and n <= 512*14 (Muse Glimmer: 6656 = 512*13 exact!).
extern "C" __global__ __launch_bounds__(512, 2) void glimmer_postnorm_add_prenorm_f32(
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
    __shared__ float wSum[16];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    if (blockDim.x == 512 && n <= 512 * 14) {
        float inR[14];
        float resR[14];
        float sum = 0.0f;
        int cnt = 0;
        #pragma unroll
        for (int i = tid; i < n; i += 512) {
            float v = __ldg(in + i);
            inR[cnt] = v;
            resR[cnt] = residual[i];
            sum = fmaf(v, v, sum);
            cnt++;
        }
        sum = glimmer_warp_sum_f32(sum);
        if (lane == 0) wSum[warp] = sum;
        __syncthreads();
        float tot = 0.0f;
        if (warp == 0) {
            float wv = (lane < 16) ? wSum[lane] : 0.0f;
            wv = glimmer_warp_sum_f32(wv);
            if (lane == 0) wSum[0] = wv;
        }
        __syncthreads();
        tot = wSum[0];
        float invPost = rsqrtf(tot / (float)n + postEps);

        float sumNext = 0.0f;
        int k = 0;
        #pragma unroll
        for (int i = tid; i < n; i += 512) {
            float r = resR[k] + inR[k] * invPost * (1.0f + __ldg(wPost + i));
            residual[i] = r;
            resR[k] = r;
            sumNext = fmaf(r, r, sumNext);
            k++;
        }
        sumNext = glimmer_warp_sum_f32(sumNext);
        if (lane == 0) wSum[warp] = sumNext;
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 16) ? wSum[lane] : 0.0f;
            wv = glimmer_warp_sum_f32(wv);
            if (lane == 0) wSum[0] = wv;
        }
        __syncthreads();
        float invPre = rsqrtf(wSum[0] / (float)n + preEps);

        k = 0;
        #pragma unroll
        for (int i = tid; i < n; i += 512) {
            float wn = __ldg(wNext + i);
            float sc = addOneNext ? (1.0f + wn) : wn;
            out[i] = resR[k] * invPre * sc;
            k++;
        }
        return;
    }

    // Generic fallback for arbitrary n / blockDim.
    int nWarps = (blockDim.x + 31) >> 5;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = in[i];
        sum += v * v;
    }
    sum = glimmer_warp_sum_f32(sum);
    if (lane == 0) wSum[warp] = sum;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < nWarps; ++w) tot += wSum[w];
    float invPost = rsqrtf(tot / (float)n + postEps);
    float sumNext = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float r = residual[i] + in[i] * invPost * (1.0f + wPost[i]);
        residual[i] = r;
        sumNext += r * r;
    }
    sumNext = glimmer_warp_sum_f32(sumNext);
    if (lane == 0) wSum[warp] = sumNext;
    __syncthreads();
    tot = 0.0f;
    for (int w = 0; w < nWarps; ++w) tot += wSum[w];
    float invPre = rsqrtf(tot / (float)n + preEps);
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

// Zero-barrier 1-warp-per-head QK-norm + half-split RoPE (precomputed FP32 cos/sin table) + KV append.
// Grid: (nQ + nKV), Block: 32 (for headDim == 128; lane owns pairs (2*lane, 2*lane+64) and (2*lane+1, 2*lane+65)).
extern "C" __global__ void glimmer_qk_norm_rope_kv_append_dev(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned short* __restrict__ kCache,
    unsigned short* __restrict__ vCache,
    const float2* __restrict__ ropeTable,
    int maxRoPEPos,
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
    int pos = dState[0];
    int bid = blockIdx.x;
    int lane = threadIdx.x;
    int isQ = (bid < nQ);
    int head = isQ ? bid : (bid - nQ);
    int off = head * headDim;
    int i0 = lane << 1;
    int i1 = i0 + 1;
    int j0 = i0 + 64;
    int j1 = i1 + 64;

    float* src = isQ ? (q + off) : (k + off);
    float2 lo = *reinterpret_cast<const float2*>(src + i0);
    float2 hi = *reinterpret_cast<const float2*>(src + j0);
    float ss = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
    ss = glimmer_warp_sum_f32(ss);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float x0 = lo.x * inv, x1 = lo.y * inv;
    float y0 = hi.x * inv, y1 = hi.y * inv;

    if (ropeTheta > 0.0f) {
        float2 cs0, cs1;
        if (ropeTable != nullptr && pos < maxRoPEPos) {
            const float2* rp = ropeTable + (size_t)pos * 64;
            cs0 = __ldg(rp + i0);
            cs1 = __ldg(rp + i1);
        } else {
            float f0 = (float)pos / powf(ropeTheta, (float)(2 * i0) * (1.0f / 128.0f));
            float f1 = (float)pos / powf(ropeTheta, (float)(2 * i1) * (1.0f / 128.0f));
            cs0 = make_float2(cosf(f0), sinf(f0));
            cs1 = make_float2(cosf(f1), sinf(f1));
        }
        float nx0 = x0 * cs0.x - y0 * cs0.y;
        float ny0 = x0 * cs0.y + y0 * cs0.x;
        float nx1 = x1 * cs1.x - y1 * cs1.y;
        float ny1 = x1 * cs1.y + y1 * cs1.x;
        x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
    }

    if (isQ) {
        *reinterpret_cast<float2*>(q + off + i0) = make_float2(x0 * qkScale, x1 * qkScale);
        *reinterpret_cast<float2*>(q + off + j0) = make_float2(y0 * qkScale, y1 * qkScale);
    } else {
        int kvDim = nKV * headDim;
        int slot = isSliding ? (pos % slidingWindow) : (pos % maxSlots);
        int cBase = slot * kvDim + off;
        unsigned int kh0 = (unsigned int)f32_to_f16(x0) | ((unsigned int)f32_to_f16(x1) << 16);
        unsigned int kh1 = (unsigned int)f32_to_f16(y0) | ((unsigned int)f32_to_f16(y1) << 16);
        *reinterpret_cast<unsigned int*>(kCache + cBase + i0) = kh0;
        *reinterpret_cast<unsigned int*>(kCache + cBase + j0) = kh1;
        float2 vlo = *reinterpret_cast<const float2*>(v + off + i0);
        float2 vhi = *reinterpret_cast<const float2*>(v + off + j0);
        unsigned int vh0 = (unsigned int)f32_to_f16(vlo.x) | ((unsigned int)f32_to_f16(vlo.y) << 16);
        unsigned int vh1 = (unsigned int)f32_to_f16(vhi.x) | ((unsigned int)f32_to_f16(vhi.y) << 16);
        *reinterpret_cast<unsigned int*>(vCache + cBase + i0) = vh0;
        *reinterpret_cast<unsigned int*>(vCache + cBase + j0) = vh1;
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

// Split-KV, 4-Q-Heads-per-CTA Flash-Decoding (U1). ZERO __syncthreads() in KV loop!
// Grid: (numSplits, nQ / 4) -> e.g. (32, 8) = 256 CTAs (3.66 CTAs/SM on 70 SMs!).
// Block: 128 (4 warps, 1 warp per Q head, 4 contiguous headDim elems per lane via float4/uint2).
extern "C" __global__ __launch_bounds__(128, 4) void glimmer_gqa_decode_split_dev(
    const float* __restrict__ q,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    float* __restrict__ partialM,
    float* __restrict__ partialL,
    float* __restrict__ partialO,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dState,
    int numSplits,
    int maxSlots,
    int isSliding,
    int slidingWindow,
    float attnScale
) {
    int split = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qh = blockIdx.y * 4 + warp;
    if (qh >= nQ) return;

    int seqLen = dState[1];
    int cap = isSliding ? slidingWindow : maxSlots;
    int activeLen = seqLen < cap ? seqLen : cap;
    int startPos = seqLen > cap ? (seqLen - cap) : 0;

    int perSplit = (activeLen + numSplits - 1) / numSplits;
    int sStart = split * perSplit;
    int sEnd = sStart + perSplit;
    if (sEnd > activeLen) sEnd = activeLen;

    int pIdx = qh * numSplits + split;
    if (sStart >= sEnd) {
        if (lane == 0) {
            partialM[pIdx] = -1e30f;
            partialL[pIdx] = 0.0f;
        }
        return;
    }

    int kvh = qh / (nQ / nKV);
    int dBase = lane << 2;
    int kvDim = nKV * headDim;
    int kvOff = kvh * headDim + dBase;
    float4 qv = *reinterpret_cast<const float4*>(q + qh * headDim + dBase);
    qv.x *= attnScale; qv.y *= attnScale; qv.z *= attnScale; qv.w *= attnScale;

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int i = sStart; i < sEnd; ++i) {
        int pos = startPos + i;
        int slot = pos % cap;
        int base = slot * kvDim + kvOff;
        uint2 kh = *reinterpret_cast<const uint2*>(kCache + base);
        float4 kf = glimmer_half4_to_f4(kh);
        float dot = qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w;
        float sc = glimmer_warp_sum_f32(dot);

        float newM = sc > m ? sc : m;
        float alpha = __expf(m - newM);
        float beta = __expf(sc - newM);
        uint2 vh = *reinterpret_cast<const uint2*>(vCache + base);
        float4 vf = glimmer_half4_to_f4(vh);
        l = l * alpha + beta;
        a0 = a0 * alpha + beta * vf.x;
        a1 = a1 * alpha + beta * vf.y;
        a2 = a2 * alpha + beta * vf.z;
        a3 = a3 * alpha + beta * vf.w;
        m = newM;
    }

    if (lane == 0) {
        partialM[pIdx] = m;
        partialL[pIdx] = l;
    }
    *reinterpret_cast<float4*>(partialO + (size_t)pIdx * headDim + dBase) = make_float4(a0, a1, a2, a3);
}

// Numerically stable split-KV merge + sigmoid output gate.
// Grid: nQ (32), Block: headDim (128).
extern "C" __global__ void glimmer_gqa_decode_merge_gate_dev(
    const float* __restrict__ partialM,
    const float* __restrict__ partialL,
    const float* __restrict__ partialO,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int headDim,
    int numSplits
) {
    int qh = blockIdx.x;
    int d = threadIdx.x;
    int baseS = qh * numSplits;

    float mMax = -1e30f;
    for (int s = 0; s < numSplits; ++s) {
        float ls = partialL[baseS + s];
        if (ls > 0.0f) {
            float ms = partialM[baseS + s];
            if (ms > mMax) mMax = ms;
        }
    }
    float lTot = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < numSplits; ++s) {
        float ls = partialL[baseS + s];
        if (ls > 0.0f) {
            float w = __expf(partialM[baseS + s] - mMax);
            lTot += ls * w;
            acc += partialO[(size_t)(baseS + s) * headDim + d] * w;
        }
    }
    float a = (lTot > 0.0f) ? (acc / lTot) : 0.0f;
    int qOff = qh * headDim + d;
    float g = gate[qOff];
    float sig = 1.0f / (1.0f + __expf(-g));
    out[qOff] = a * sig;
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

// Device-state batched QK-norm + RoPE + KV append for fixed B=8 CUDA Graph verifier.
// Dummy padded rows (b >= validB) exit immediately without touching KV cache!
// Grid: (nQ + nKV, 8), Block: 32.
extern "C" __global__ void glimmer_qk_norm_rope_kv_append_batch_dev(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned short* __restrict__ kCache,
    unsigned short* __restrict__ vCache,
    const float2* __restrict__ ropeTable,
    int maxRoPEPos,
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
    int bid = blockIdx.x;
    int lane = threadIdx.x;
    int isQ = (bid < nQ);
    int head = isQ ? bid : (bid - nQ);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int off = head * headDim;
    size_t rowOff = isQ ? ((size_t)b * qDim + off) : ((size_t)b * kvDim + off);
    int i0 = lane << 1;
    int i1 = i0 + 1;
    int j0 = i0 + 64;

    float* src = isQ ? (q + rowOff) : (k + rowOff);
    float2 lo = *reinterpret_cast<const float2*>(src + i0);
    float2 hi = *reinterpret_cast<const float2*>(src + j0);
    float ss = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
    ss = glimmer_warp_sum_f32(ss);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float x0 = lo.x * inv, x1 = lo.y * inv;
    float y0 = hi.x * inv, y1 = hi.y * inv;

    if (ropeTheta > 0.0f) {
        float2 cs0, cs1;
        if (ropeTable != nullptr && pos < maxRoPEPos) {
            const float2* rp = ropeTable + (size_t)pos * 64;
            cs0 = __ldg(rp + i0);
            cs1 = __ldg(rp + i1);
        } else {
            float f0 = (float)pos / powf(ropeTheta, (float)(2 * i0) * (1.0f / 128.0f));
            float f1 = (float)pos / powf(ropeTheta, (float)(2 * i1) * (1.0f / 128.0f));
            cs0 = make_float2(cosf(f0), sinf(f0));
            cs1 = make_float2(cosf(f1), sinf(f1));
        }
        float nx0 = x0 * cs0.x - y0 * cs0.y;
        float ny0 = x0 * cs0.y + y0 * cs0.x;
        float nx1 = x1 * cs1.x - y1 * cs1.y;
        float ny1 = x1 * cs1.y + y1 * cs1.x;
        x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
    }

    if (isQ) {
        *reinterpret_cast<float2*>(q + rowOff + i0) = make_float2(x0 * qkScale, x1 * qkScale);
        *reinterpret_cast<float2*>(q + rowOff + j0) = make_float2(y0 * qkScale, y1 * qkScale);
    } else {
        int slot = isSliding ? (pos % slidingWindow) : (pos % maxSlots);
        int cBase = slot * kvDim + off;
        unsigned int kh0 = (unsigned int)f32_to_f16(x0) | ((unsigned int)f32_to_f16(x1) << 16);
        unsigned int kh1 = (unsigned int)f32_to_f16(y0) | ((unsigned int)f32_to_f16(y1) << 16);
        *reinterpret_cast<unsigned int*>(kCache + cBase + i0) = kh0;
        *reinterpret_cast<unsigned int*>(kCache + cBase + j0) = kh1;
        float2 vlo = *reinterpret_cast<const float2*>(v + rowOff + i0);
        float2 vhi = *reinterpret_cast<const float2*>(v + rowOff + j0);
        unsigned int vh0 = (unsigned int)f32_to_f16(vlo.x) | ((unsigned int)f32_to_f16(vlo.y) << 16);
        unsigned int vh1 = (unsigned int)f32_to_f16(vhi.x) | ((unsigned int)f32_to_f16(vhi.y) << 16);
        *reinterpret_cast<unsigned int*>(vCache + cBase + i0) = vh0;
        *reinterpret_cast<unsigned int*>(vCache + cBase + j0) = vh1;
    }
}

// Grid: (nQ, B), Block: 32 (1 warp per Q head, zero __syncthreads() in KV loop!).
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
    int windowRows,
    float attnScale
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    int kvh = qh / (nQ / nKV);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int dBase = lane << 2;
    size_t qOff = (size_t)b * qDim + qh * headDim + dBase;
    int kvOff = kvh * headDim + dBase;
    float4 qv = *reinterpret_cast<const float4*>(q + qOff);
    qv.x *= attnScale; qv.y *= attnScale; qv.z *= attnScale; qv.w *= attnScale;

    int seqLen = basePos + b + 1;
    // The physical ring includes scratch rows so a whole tile can
    // append its keys before the first query reads its history.
    int cap = isSliding ? slidingWindow : maxSlots;
    int stride = isSliding ? windowRows : maxSlots;
    int activeLen = seqLen < cap ? seqLen : cap;
    int startPos = seqLen > cap ? (seqLen - cap) : 0;

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int i = 0; i < activeLen; ++i) {
        int pos = startPos + i;
        int slot = pos % stride;
        int base = slot * kvDim + kvOff;
        uint2 kh = *reinterpret_cast<const uint2*>(kCache + base);
        float4 kf = glimmer_half4_to_f4(kh);
        float dot = qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w;
        float sc = glimmer_warp_sum_f32(dot);
        float newM = sc > m ? sc : m;
        float alpha = __expf(m - newM);
        float beta = __expf(sc - newM);
        uint2 vh = *reinterpret_cast<const uint2*>(vCache + base);
        float4 vf = glimmer_half4_to_f4(vh);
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

// Device-state variant for fixed B=8 CUDA Graph verifier (skips b >= validB).
extern "C" __global__ void glimmer_gqa_prefill_gate_batch_dev(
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
    int b = blockIdx.y;
    int validB = dVerifyState[1];
    if (b >= validB) return;
    int basePos = dVerifyState[0];
    int qh = blockIdx.x;
    int lane = threadIdx.x;
    int kvh = qh / (nQ / nKV);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int dBase = lane << 2;
    size_t qOff = (size_t)b * qDim + qh * headDim + dBase;
    int kvOff = kvh * headDim + dBase;
    float4 qv = *reinterpret_cast<const float4*>(q + qOff);
    qv.x *= attnScale; qv.y *= attnScale; qv.z *= attnScale; qv.w *= attnScale;

    int seqLen = basePos + b + 1;
    int cap = isSliding ? slidingWindow : maxSlots;
    int activeLen = seqLen < cap ? seqLen : cap;
    int startPos = seqLen > cap ? (seqLen - cap) : 0;

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int i = 0; i < activeLen; ++i) {
        int pos = startPos + i;
        int slot = pos % cap;
        int base = slot * kvDim + kvOff;
        uint2 kh = *reinterpret_cast<const uint2*>(kCache + base);
        float4 kf = glimmer_half4_to_f4(kh);
        float dot = qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w;
        float sc = glimmer_warp_sum_f32(dot);
        float newM = sc > m ? sc : m;
        float alpha = __expf(m - newM);
        float beta = __expf(sc - newM);
        uint2 vh = *reinterpret_cast<const uint2*>(vCache + base);
        float4 vf = glimmer_half4_to_f4(vh);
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

// Split-KV batched verify attention for fixed B=8 CUDA Graph (skips b >= dVerifyState[1]).
// Grid: (numSplits, nQ / 4, 8), Block: 128 (4 warps, 1 warp/Q head, ZERO __syncthreads()!).
extern "C" __global__ __launch_bounds__(128, 4) void glimmer_gqa_verify_split_dev(
    const float* __restrict__ q,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    float* __restrict__ partialM,
    float* __restrict__ partialL,
    float* __restrict__ partialO,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dVerifyState,
    int numSplits,
    int maxSlots,
    int isSliding,
    int slidingWindow,
    float attnScale
) {
    int b = blockIdx.z;
    if (b >= dVerifyState[1]) return;
    int split = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qh = blockIdx.y * 4 + warp;
    if (qh >= nQ) return;

    int seqLen = dVerifyState[0] + b + 1;
    int cap = isSliding ? slidingWindow : maxSlots;
    int activeLen = seqLen < cap ? seqLen : cap;
    int startPos = seqLen > cap ? (seqLen - cap) : 0;

    int perSplit = (activeLen + numSplits - 1) / numSplits;
    int sStart = split * perSplit;
    int sEnd = sStart + perSplit;
    if (sEnd > activeLen) sEnd = activeLen;

    int pIdx = (b * nQ + qh) * numSplits + split;
    if (sStart >= sEnd) {
        if (lane == 0) {
            partialM[pIdx] = -1e30f;
            partialL[pIdx] = 0.0f;
        }
        return;
    }

    int kvh = qh / (nQ / nKV);
    int dBase = lane << 2;
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    size_t qOff = (size_t)b * qDim + qh * headDim + dBase;
    int kvOff = kvh * headDim + dBase;
    float4 qv = *reinterpret_cast<const float4*>(q + qOff);
    qv.x *= attnScale; qv.y *= attnScale; qv.z *= attnScale; qv.w *= attnScale;

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int i = sStart; i < sEnd; ++i) {
        int pos = startPos + i;
        int slot = pos % cap;
        int base = slot * kvDim + kvOff;
        uint2 kh = *reinterpret_cast<const uint2*>(kCache + base);
        float4 kf = glimmer_half4_to_f4(kh);
        float dot = qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w;
        float sc = glimmer_warp_sum_f32(dot);
        float newM = sc > m ? sc : m;
        float alpha = __expf(m - newM);
        float beta = __expf(sc - newM);
        uint2 vh = *reinterpret_cast<const uint2*>(vCache + base);
        float4 vf = glimmer_half4_to_f4(vh);
        l = l * alpha + beta;
        a0 = a0 * alpha + beta * vf.x;
        a1 = a1 * alpha + beta * vf.y;
        a2 = a2 * alpha + beta * vf.z;
        a3 = a3 * alpha + beta * vf.w;
        m = newM;
    }

    if (lane == 0) {
        partialM[pIdx] = m;
        partialL[pIdx] = l;
    }
    *reinterpret_cast<float4*>(partialO + (size_t)pIdx * headDim + dBase) = make_float4(a0, a1, a2, a3);
}

// Grid: (nQ, 8), Block: headDim (128).
extern "C" __global__ void glimmer_gqa_verify_merge_gate_dev(
    const float* __restrict__ partialM,
    const float* __restrict__ partialL,
    const float* __restrict__ partialO,
    const float* __restrict__ gate,
    float* __restrict__ out,
    const int* __restrict__ dVerifyState,
    int nQ,
    int headDim,
    int numSplits
) {
    int b = blockIdx.y;
    if (b >= dVerifyState[1]) return;
    int qh = blockIdx.x;
    int d = threadIdx.x;
    int baseS = (b * nQ + qh) * numSplits;

    float mMax = -1e30f;
    for (int s = 0; s < numSplits; ++s) {
        if (partialL[baseS + s] > 0.0f) {
            float ms = partialM[baseS + s];
            if (ms > mMax) mMax = ms;
        }
    }
    float lTot = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < numSplits; ++s) {
        float ls = partialL[baseS + s];
        if (ls > 0.0f) {
            float w = __expf(partialM[baseS + s] - mMax);
            lTot += ls * w;
            acc += partialO[(size_t)(baseS + s) * headDim + d] * w;
        }
    }
    float a = (lTot > 0.0f) ? (acc / lTot) : 0.0f;
    size_t qOff = (size_t)b * (nQ * headDim) + qh * headDim + d;
    float g = gate[qOff];
    out[qOff] = a / (1.0f + __expf(-g));
}

// 2-stage multi-block batch argmax (512 CTAs across 70 SMs!).
// Stage 1 Grid: (64, B), Block: 256.
extern "C" __global__ void glimmer_argmax_batch_s1(
    const float* __restrict__ logits,
    int vocab,
    float* __restrict__ blockBestVal,
    int* __restrict__ blockBestIdx
) {
    __shared__ float sVal[256];
    __shared__ int sIdx[256];
    int tid = threadIdx.x;
    int b = blockIdx.y;
    const float* row = logits + (size_t)b * vocab;
    float bestV = -1e30f;
    int bestI = 0x7fffffff;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < vocab; i += stride) {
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
        size_t o = (size_t)b * gridDim.x + blockIdx.x;
        blockBestVal[o] = sVal[0];
        blockBestIdx[o] = sIdx[0];
    }
}

// Stage 2 Grid: (1, B), Block: 64.
extern "C" __global__ void glimmer_argmax_batch_s2(
    const float* __restrict__ blockBestVal,
    const int* __restrict__ blockBestIdx,
    int numBlocks,
    int* __restrict__ outBestIDs
) {
    __shared__ float sVal[64];
    __shared__ int sIdx[64];
    int tid = threadIdx.x;
    int b = blockIdx.y;
    size_t base = (size_t)b * numBlocks;
    float bestV = -1e30f;
    int bestI = 0x7fffffff;
    for (int i = tid; i < numBlocks; i += blockDim.x) {
        float rv = blockBestVal[base + i];
        int ri = blockBestIdx[base + i];
        if (rv > bestV || (rv == bestV && ri < bestI)) {
            bestV = rv;
            bestI = ri;
        }
    }
    sVal[tid] = bestV;
    sIdx[tid] = bestI;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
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
        outBestIDs[b] = (sIdx[0] == 0x7fffffff) ? 0 : sIdx[0];
    }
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

// ============================================================================
// Wave W: GPU Symmetric Q4 Full-Attention KV Cache (16-elem group, FP16 scale)
// 13 full layers x 32K slots = 117.0 MiB total (vs 26 MiB FP16 @ 2K slots).
// Encoding per 16 elems: uint8[8] packed nibbles (q+8, q in [-7..+7]) + uint16 FP16 scale.
// ============================================================================

__device__ __forceinline__ unsigned short glimmer_q4_pack4(
    float v0, float v1, float v2, float v3,
    unsigned short* scaleOut,
    int lane
) {
    float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    float scale = (m > 0.0f) ? (m * (1.0f / 7.0f)) : 0.0f;
    float invScale = (m > 0.0f) ? (7.0f / m) : 0.0f;
    int q0 = (int)rintf(v0 * invScale); if (q0 < -7) q0 = -7; if (q0 > 7) q0 = 7;
    int q1 = (int)rintf(v1 * invScale); if (q1 < -7) q1 = -7; if (q1 > 7) q1 = 7;
    int q2 = (int)rintf(v2 * invScale); if (q2 < -7) q2 = -7; if (q2 > 7) q2 = 7;
    int q3 = (int)rintf(v3 * invScale); if (q3 < -7) q3 = -7; if (q3 > 7) q3 = 7;
    q0 += 8; q1 += 8; q2 += 8; q3 += 8;
    if ((lane & 3) == 0) {
        *scaleOut = f32_to_f16(scale);
    }
    return (unsigned short)((q0 | (q1 << 4)) | ((q2 | (q3 << 4)) << 8));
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

__device__ __forceinline__ void glimmer_q4_write_kv_warp(
    int head,
    int nKV,
    int slot,
    const float* sK,
    const float* sV,
    unsigned char* __restrict__ kCodes,
    unsigned short* __restrict__ kScales,
    unsigned char* __restrict__ vCodes,
    unsigned short* __restrict__ vScales,
    int lane
) {
    int dBase = lane << 2;
    int grp = lane >> 2;
    int codeStride = nKV * 64;
    int scaleStride = nKV * 8;
    size_t cBase = (size_t)slot * codeStride + head * 64 + (lane << 1);
    size_t sBase = (size_t)slot * scaleStride + head * 8 + grp;

    float4 kv = *reinterpret_cast<const float4*>(sK + dBase);
    float4 vv = *reinterpret_cast<const float4*>(sV + dBase);
    unsigned short ksOut = 0, vsOut = 0;
    unsigned short pkK = glimmer_q4_pack4(kv.x, kv.y, kv.z, kv.w, &ksOut, lane);
    unsigned short pkV = glimmer_q4_pack4(vv.x, vv.y, vv.z, vv.w, &vsOut, lane);
    *reinterpret_cast<unsigned short*>(kCodes + cBase) = pkK;
    *reinterpret_cast<unsigned short*>(vCodes + cBase) = pkV;
    if ((lane & 3) == 0) {
        kScales[sBase] = ksOut;
        vScales[sBase] = vsOut;
    }
}

// Shared helper for QK-norm + half-split RoPE + Q4 KV append (1 warp per head, headDim=128).
__device__ __forceinline__ void glimmer_qk_norm_rope_q4_body(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned char* __restrict__ kCodes,
    unsigned short* __restrict__ kScales,
    unsigned char* __restrict__ vCodes,
    unsigned short* __restrict__ vScales,
    const float2* __restrict__ ropeTable,
    int maxRoPEPos,
    int nQ,
    int nKV,
    int headDim,
    int bid,
    int b,
    int pos,
    int slot,
    float ropeTheta,
    float qkScale,
    float eps,
    float* sK,
    float* sV
) {
    int lane = threadIdx.x;
    int isQ = (bid < nQ);
    int head = isQ ? bid : (bid - nQ);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int off = head * headDim;
    size_t rowOff = isQ ? ((size_t)b * qDim + off) : ((size_t)b * kvDim + off);
    int i0 = lane << 1;
    int i1 = i0 + 1;
    int j0 = i0 + 64;

    float* src = isQ ? (q + rowOff) : (k + rowOff);
    float2 lo = *reinterpret_cast<const float2*>(src + i0);
    float2 hi = *reinterpret_cast<const float2*>(src + j0);
    float ss = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
    ss = glimmer_warp_sum_f32(ss);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float x0 = lo.x * inv, x1 = lo.y * inv;
    float y0 = hi.x * inv, y1 = hi.y * inv;

    if (ropeTheta > 0.0f) {
        float2 cs0, cs1;
        if (ropeTable != nullptr && pos < maxRoPEPos) {
            const float2* rp = ropeTable + (size_t)pos * 64;
            cs0 = __ldg(rp + i0);
            cs1 = __ldg(rp + i1);
        } else {
            float f0 = (float)pos / powf(ropeTheta, (float)(2 * i0) * (1.0f / 128.0f));
            float f1 = (float)pos / powf(ropeTheta, (float)(2 * i1) * (1.0f / 128.0f));
            cs0 = make_float2(cosf(f0), sinf(f0));
            cs1 = make_float2(cosf(f1), sinf(f1));
        }
        float nx0 = x0 * cs0.x - y0 * cs0.y;
        float ny0 = x0 * cs0.y + y0 * cs0.x;
        float nx1 = x1 * cs1.x - y1 * cs1.y;
        float ny1 = x1 * cs1.y + y1 * cs1.x;
        x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
    }

    if (isQ) {
        *reinterpret_cast<float2*>(q + rowOff + i0) = make_float2(x0 * qkScale, x1 * qkScale);
        *reinterpret_cast<float2*>(q + rowOff + j0) = make_float2(y0 * qkScale, y1 * qkScale);
    } else {
        *reinterpret_cast<float2*>(sK + i0) = make_float2(x0, x1);
        *reinterpret_cast<float2*>(sK + j0) = make_float2(y0, y1);
        float2 vlo = *reinterpret_cast<const float2*>(v + rowOff + i0);
        float2 vhi = *reinterpret_cast<const float2*>(v + rowOff + j0);
        *reinterpret_cast<float2*>(sV + i0) = vlo;
        *reinterpret_cast<float2*>(sV + j0) = vhi;
        __syncwarp();
        glimmer_q4_write_kv_warp(head, nKV, slot, sK, sV, kCodes, kScales, vCodes, vScales, lane);
    }
}

// Grid: (nQ + nKV), Block: 32.
extern "C" __global__ void glimmer_qk_norm_rope_kv_append_q4_dev(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned char* __restrict__ kCodes,
    unsigned short* __restrict__ kScales,
    unsigned char* __restrict__ vCodes,
    unsigned short* __restrict__ vScales,
    const float2* __restrict__ ropeTable,
    int maxRoPEPos,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dState,
    int maxSlots,
    float ropeTheta,
    float qkScale,
    float eps
) {
    __shared__ float sK[128];
    __shared__ float sV[128];
    int pos = dState[0];
    int slot = pos % maxSlots;
    glimmer_qk_norm_rope_q4_body(
        q, k, v, kCodes, kScales, vCodes, vScales,
        ropeTable, maxRoPEPos, nQ, nKV, headDim,
        blockIdx.x, 0, pos, slot, ropeTheta, qkScale, eps, sK, sV);
}

// Grid: (nQ + nKV, B), Block: 32.
extern "C" __global__ void glimmer_qk_norm_rope_kv_append_q4_batch(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned char* __restrict__ kCodes,
    unsigned short* __restrict__ kScales,
    unsigned char* __restrict__ vCodes,
    unsigned short* __restrict__ vScales,
    const float2* __restrict__ ropeTable,
    int maxRoPEPos,
    int nQ,
    int nKV,
    int headDim,
    int basePos,
    int maxSlots,
    float ropeTheta,
    float qkScale,
    float eps
) {
    __shared__ float sK[128];
    __shared__ float sV[128];
    int b = blockIdx.y;
    int pos = basePos + b;
    int slot = pos % maxSlots;
    glimmer_qk_norm_rope_q4_body(
        q, k, v, kCodes, kScales, vCodes, vScales,
        ropeTable, maxRoPEPos, nQ, nKV, headDim,
        blockIdx.x, b, pos, slot, ropeTheta, qkScale, eps, sK, sV);
}

// Grid: (nQ + nKV, 8), Block: 32. Skips dummy rows b >= dVerifyState[1].
extern "C" __global__ void glimmer_qk_norm_rope_kv_append_q4_batch_dev(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned char* __restrict__ kCodes,
    unsigned short* __restrict__ kScales,
    unsigned char* __restrict__ vCodes,
    unsigned short* __restrict__ vScales,
    const float2* __restrict__ ropeTable,
    int maxRoPEPos,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dVerifyState,
    int maxSlots,
    float ropeTheta,
    float qkScale,
    float eps
) {
    int b = blockIdx.y;
    if (b >= dVerifyState[1]) return;
    __shared__ float sK[128];
    __shared__ float sV[128];
    int pos = dVerifyState[0] + b;
    int slot = pos % maxSlots;
    glimmer_qk_norm_rope_q4_body(
        q, k, v, kCodes, kScales, vCodes, vScales,
        ropeTable, maxRoPEPos, nQ, nKV, headDim,
        blockIdx.x, b, pos, slot, ropeTheta, qkScale, eps, sK, sV);
}

// Split-KV Flash-Decoding reading Q4 full-attention KV cache.
// Grid: (numSplits, nQ / 4), Block: 128 (4 warps, 1 warp/Q head, zero __syncthreads()!).
extern "C" __global__ __launch_bounds__(128, 4) void glimmer_gqa_decode_split_q4_dev(
    const float* __restrict__ q,
    const unsigned char* __restrict__ kCodes,
    const unsigned short* __restrict__ kScales,
    const unsigned char* __restrict__ vCodes,
    const unsigned short* __restrict__ vScales,
    float* __restrict__ partialM,
    float* __restrict__ partialL,
    float* __restrict__ partialO,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dState,
    int numSplits,
    int maxSlots,
    float attnScale
) {
    int split = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qh = blockIdx.y * 4 + warp;
    if (qh >= nQ) return;

    int seqLen = dState[1];
    int activeLen = seqLen < maxSlots ? seqLen : maxSlots;
    int startPos = seqLen > maxSlots ? (seqLen - maxSlots) : 0;

    int perSplit = (activeLen + numSplits - 1) / numSplits;
    int sStart = split * perSplit;
    int sEnd = sStart + perSplit;
    if (sEnd > activeLen) sEnd = activeLen;

    int pIdx = qh * numSplits + split;
    if (sStart >= sEnd) {
        if (lane == 0) {
            partialM[pIdx] = -1e30f;
            partialL[pIdx] = 0.0f;
        }
        return;
    }

    int kvh = qh / (nQ / nKV);
    int dBase = lane << 2;
    int grp = lane >> 2;
    int codeStride = nKV * 64;
    int scaleStride = nKV * 8;
    int kcOff = kvh * 64 + (lane << 1);
    int ksOff = kvh * 8 + grp;

    float4 qv = *reinterpret_cast<const float4*>(q + qh * headDim + dBase);
    qv.x *= attnScale; qv.y *= attnScale; qv.z *= attnScale; qv.w *= attnScale;

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int i = sStart; i < sEnd; ++i) {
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

    if (lane == 0) {
        partialM[pIdx] = m;
        partialL[pIdx] = l;
    }
    *reinterpret_cast<float4*>(partialO + (size_t)pIdx * headDim + dBase) = make_float4(a0, a1, a2, a3);
}

// Causal batched prefill attention reading Q4 full-attention KV cache.
// Grid: (nQ, B), Block: 32.
extern "C" __global__ void glimmer_gqa_prefill_batch_q4(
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
    int basePos,
    int maxSlots,
    float attnScale
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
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

// Split-KV batched verify attention reading Q4 full-attention KV cache.
// Grid: (numSplits, nQ / 4, 8), Block: 128.
extern "C" __global__ __launch_bounds__(128, 4) void glimmer_gqa_verify_split_q4_dev(
    const float* __restrict__ q,
    const unsigned char* __restrict__ kCodes,
    const unsigned short* __restrict__ kScales,
    const unsigned char* __restrict__ vCodes,
    const unsigned short* __restrict__ vScales,
    float* __restrict__ partialM,
    float* __restrict__ partialL,
    float* __restrict__ partialO,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dVerifyState,
    int numSplits,
    int maxSlots,
    float attnScale
) {
    int b = blockIdx.z;
    if (b >= dVerifyState[1]) return;
    int split = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qh = blockIdx.y * 4 + warp;
    if (qh >= nQ) return;

    int seqLen = dVerifyState[0] + b + 1;
    int activeLen = seqLen < maxSlots ? seqLen : maxSlots;
    int startPos = seqLen > maxSlots ? (seqLen - maxSlots) : 0;

    int perSplit = (activeLen + numSplits - 1) / numSplits;
    int sStart = split * perSplit;
    int sEnd = sStart + perSplit;
    if (sEnd > activeLen) sEnd = activeLen;

    int pIdx = (b * nQ + qh) * numSplits + split;
    if (sStart >= sEnd) {
        if (lane == 0) {
            partialM[pIdx] = -1e30f;
            partialL[pIdx] = 0.0f;
        }
        return;
    }

    int kvh = qh / (nQ / nKV);
    int dBase = lane << 2;
    int grp = lane >> 2;
    int qDim = nQ * headDim;
    int codeStride = nKV * 64;
    int scaleStride = nKV * 8;
    int kcOff = kvh * 64 + (lane << 1);
    int ksOff = kvh * 8 + grp;
    size_t qOff = (size_t)b * qDim + qh * headDim + dBase;
    float4 qv = *reinterpret_cast<const float4*>(q + qOff);
    qv.x *= attnScale; qv.y *= attnScale; qv.z *= attnScale; qv.w *= attnScale;

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int i = sStart; i < sEnd; ++i) {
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

    if (lane == 0) {
        partialM[pIdx] = m;
        partialL[pIdx] = l;
    }
    *reinterpret_cast<float4*>(partialO + (size_t)pIdx * headDim + dBase) = make_float4(a0, a1, a2, a3);
}

// ============================================================================
// Wave W5: Multi-Slot Continuous Batching Kernels (disjoint KV slot partitions)
// dSlotMeta[2*b + 0] = slotBase (multiple of slotCap)
// dSlotMeta[2*b + 1] = pos (token position inside sequence b)
// ============================================================================

// FP16 sliding/full multi-slot QK-norm + RoPE + KV append.
// Grid: (nQ + nKV, activeB), Block: 32.
extern "C" __global__ void glimmer_qk_norm_rope_kv_append_multislot(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned short* __restrict__ kCache,
    unsigned short* __restrict__ vCache,
    const float2* __restrict__ ropeTable,
    int maxRoPEPos,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dSlotMeta,
    int slotCap,
    float ropeTheta,
    float qkScale,
    float eps
) {
    int b = blockIdx.y;
    int slotBase = dSlotMeta[b * 2];
    int pos = dSlotMeta[b * 2 + 1];
    int bid = blockIdx.x;
    int lane = threadIdx.x;
    int isQ = (bid < nQ);
    int head = isQ ? bid : (bid - nQ);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int off = head * headDim;
    size_t rowOff = isQ ? ((size_t)b * qDim + off) : ((size_t)b * kvDim + off);
    int i0 = lane << 1;
    int i1 = i0 + 1;
    int j0 = i0 + 64;

    float* src = isQ ? (q + rowOff) : (k + rowOff);
    float2 lo = *reinterpret_cast<const float2*>(src + i0);
    float2 hi = *reinterpret_cast<const float2*>(src + j0);
    float ss = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
    ss = glimmer_warp_sum_f32(ss);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float x0 = lo.x * inv, x1 = lo.y * inv;
    float y0 = hi.x * inv, y1 = hi.y * inv;

    if (ropeTheta > 0.0f) {
        float2 cs0, cs1;
        if (ropeTable != nullptr && pos < maxRoPEPos) {
            const float2* rp = ropeTable + (size_t)pos * 64;
            cs0 = __ldg(rp + i0);
            cs1 = __ldg(rp + i1);
        } else {
            float f0 = (float)pos / powf(ropeTheta, (float)(2 * i0) * (1.0f / 128.0f));
            float f1 = (float)pos / powf(ropeTheta, (float)(2 * i1) * (1.0f / 128.0f));
            cs0 = make_float2(cosf(f0), sinf(f0));
            cs1 = make_float2(cosf(f1), sinf(f1));
        }
        float nx0 = x0 * cs0.x - y0 * cs0.y;
        float ny0 = x0 * cs0.y + y0 * cs0.x;
        float nx1 = x1 * cs1.x - y1 * cs1.y;
        float ny1 = x1 * cs1.y + y1 * cs1.x;
        x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
    }

    if (isQ) {
        *reinterpret_cast<float2*>(q + rowOff + i0) = make_float2(x0 * qkScale, x1 * qkScale);
        *reinterpret_cast<float2*>(q + rowOff + j0) = make_float2(y0 * qkScale, y1 * qkScale);
    } else {
        int slot = slotBase + (pos % slotCap);
        size_t cBase = (size_t)slot * kvDim + off;
        unsigned int kh0 = (unsigned int)f32_to_f16(x0) | ((unsigned int)f32_to_f16(x1) << 16);
        unsigned int kh1 = (unsigned int)f32_to_f16(y0) | ((unsigned int)f32_to_f16(y1) << 16);
        *reinterpret_cast<unsigned int*>(kCache + cBase + i0) = kh0;
        *reinterpret_cast<unsigned int*>(kCache + cBase + j0) = kh1;
        float2 vlo = *reinterpret_cast<const float2*>(v + rowOff + i0);
        float2 vhi = *reinterpret_cast<const float2*>(v + rowOff + j0);
        unsigned int vh0 = (unsigned int)f32_to_f16(vlo.x) | ((unsigned int)f32_to_f16(vlo.y) << 16);
        unsigned int vh1 = (unsigned int)f32_to_f16(vhi.x) | ((unsigned int)f32_to_f16(vhi.y) << 16);
        *reinterpret_cast<unsigned int*>(vCache + cBase + i0) = vh0;
        *reinterpret_cast<unsigned int*>(vCache + cBase + j0) = vh1;
    }
}

// Q4 full-attention multi-slot QK-norm + RoPE + KV append.
// Grid: (nQ + nKV, activeB), Block: 32.
extern "C" __global__ void glimmer_qk_norm_rope_kv_append_q4_multislot(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned char* __restrict__ kCodes,
    unsigned short* __restrict__ kScales,
    unsigned char* __restrict__ vCodes,
    unsigned short* __restrict__ vScales,
    const float2* __restrict__ ropeTable,
    int maxRoPEPos,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dSlotMeta,
    int slotCap,
    float ropeTheta,
    float qkScale,
    float eps
) {
    __shared__ float sK[128];
    __shared__ float sV[128];
    int b = blockIdx.y;
    int slotBase = dSlotMeta[b * 2];
    int pos = dSlotMeta[b * 2 + 1];
    int slot = slotBase + (pos % slotCap);
    glimmer_qk_norm_rope_q4_body(
        q, k, v, kCodes, kScales, vCodes, vScales,
        ropeTable, maxRoPEPos, nQ, nKV, headDim,
        blockIdx.x, b, pos, slot, ropeTheta, qkScale, eps, sK, sV);
}

// FP16 multi-slot decode attention. Grid: (nQ, activeB), Block: 32.
extern "C" __global__ void glimmer_gqa_decode_multislot(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    float* __restrict__ out,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dSlotMeta,
    int slotCap,
    int window,
    float attnScale
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    int slotBase = dSlotMeta[b * 2];
    int seqLen = dSlotMeta[b * 2 + 1] + 1;
    int activeLen = seqLen < window ? seqLen : window;
    int startPos = seqLen - activeLen;

    int kvh = qh / (nQ / nKV);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int dBase = lane << 2;
    size_t qOff = (size_t)b * qDim + qh * headDim + dBase;
    int kvOff = kvh * headDim + dBase;
    float4 qv = *reinterpret_cast<const float4*>(q + qOff);
    qv.x *= attnScale; qv.y *= attnScale; qv.z *= attnScale; qv.w *= attnScale;

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int i = 0; i < activeLen; ++i) {
        int slot = slotBase + ((startPos + i) % slotCap);
        size_t base = (size_t)slot * kvDim + kvOff;
        uint2 kh = *reinterpret_cast<const uint2*>(kCache + base);
        float4 kf = glimmer_half4_to_f4(kh);
        float dot = qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w;
        float sc = glimmer_warp_sum_f32(dot);
        float newM = sc > m ? sc : m;
        float alpha = __expf(m - newM);
        float beta = __expf(sc - newM);
        uint2 vh = *reinterpret_cast<const uint2*>(vCache + base);
        float4 vf = glimmer_half4_to_f4(vh);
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

// Q4 multi-slot decode attention. Grid: (nQ, activeB), Block: 32.
extern "C" __global__ void glimmer_gqa_decode_q4_multislot(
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
    const int* __restrict__ dSlotMeta,
    int slotCap,
    float attnScale
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    int slotBase = dSlotMeta[b * 2];
    int seqLen = dSlotMeta[b * 2 + 1] + 1;
    int activeLen = seqLen < slotCap ? seqLen : slotCap;
    int startPos = seqLen > slotCap ? (seqLen - slotCap) : 0;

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

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int i = 0; i < activeLen; ++i) {
        int slot = slotBase + ((startPos + i) % slotCap);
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
` + glimmerW4A16Source

type glimmerOps struct {
	nvrtcLib               uintptr
	module                 uintptr
	kRMSNorm               uintptr
	kPostAdd               uintptr
	kQKNormRoPE            uintptr
	kGQAGate               uintptr
	kArgmax                uintptr
	kGEMV                  uintptr
	kGEMVBatch             uintptr
	kGEMMA16               uintptr
	kQKVGateGEMV           uintptr
	kGateUpSwiGLUGEMV      uintptr
	kLMHeadArgmax1         uintptr
	kLMHeadArgmax2         uintptr
	kEmbedNormPrenorm      uintptr
	kPostAddPrenorm        uintptr
	kQKNormRoPEDev         uintptr
	kQKNormRoPEBatchDev    uintptr
	kQKNormRoPEQ4Dev       uintptr
	kQKNormRoPEQ4Batch     uintptr
	kQKNormRoPEQ4BatchDev  uintptr
	kQKNormRoPEMultislot   uintptr
	kQKNormRoPEQ4Multislot uintptr
	kGQAGateDev            uintptr
	kGQASplitDev           uintptr
	kGQASplitQ4Dev         uintptr
	kGQAMergeGateDev       uintptr
	kRMSNormBatch          uintptr
	kPostAddBatch          uintptr
	kQKNormRoPEBatch       uintptr
	kGQAPrefillBatch       uintptr
	kGQAPrefillBatchQ4     uintptr
	kGQAPrefillBatchDev    uintptr
	kGQAVerifySplitDev     uintptr
	kGQAVerifySplitQ4Dev   uintptr
	kGQAVerifyMergeDev     uintptr
	kGQADecodeMultislot    uintptr
	kGQADecodeQ4Multislot  uintptr
	kArgmaxBatch           uintptr
	kArgmaxBatchS1         uintptr
	kArgmaxBatchS2         uintptr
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
	nv.compile = nvrtcguard.Wrap(nv.compile)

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
		{"glimmer_nvfp4_gemv_batch", &ops.kGEMVBatch},
		{"glimmer_nvfp4_gemm_a16", &ops.kGEMMA16},
		{"glimmer_nvfp4_qkv_gate_gemv", &ops.kQKVGateGEMV},
		{"glimmer_nvfp4_gate_up_swiglu_gemv", &ops.kGateUpSwiGLUGEMV},
		{"glimmer_nvfp4_lmhead_argmax_stage1", &ops.kLMHeadArgmax1},
		{"glimmer_nvfp4_lmhead_argmax_stage2", &ops.kLMHeadArgmax2},
		{"glimmer_embed_norm_prenorm_f32", &ops.kEmbedNormPrenorm},
		{"glimmer_postnorm_add_prenorm_f32", &ops.kPostAddPrenorm},
		{"glimmer_qk_norm_rope_kv_append_dev", &ops.kQKNormRoPEDev},
		{"glimmer_qk_norm_rope_kv_append_batch_dev", &ops.kQKNormRoPEBatchDev},
		{"glimmer_qk_norm_rope_kv_append_q4_dev", &ops.kQKNormRoPEQ4Dev},
		{"glimmer_qk_norm_rope_kv_append_q4_batch", &ops.kQKNormRoPEQ4Batch},
		{"glimmer_qk_norm_rope_kv_append_q4_batch_dev", &ops.kQKNormRoPEQ4BatchDev},
		{"glimmer_qk_norm_rope_kv_append_multislot", &ops.kQKNormRoPEMultislot},
		{"glimmer_qk_norm_rope_kv_append_q4_multislot", &ops.kQKNormRoPEQ4Multislot},
		{"glimmer_gqa_decode_gate_dev", &ops.kGQAGateDev},
		{"glimmer_gqa_decode_split_dev", &ops.kGQASplitDev},
		{"glimmer_gqa_decode_split_q4_dev", &ops.kGQASplitQ4Dev},
		{"glimmer_gqa_decode_merge_gate_dev", &ops.kGQAMergeGateDev},
		{"glimmer_rmsnorm_batch_f32", &ops.kRMSNormBatch},
		{"glimmer_postnorm_res_add_batch_f32", &ops.kPostAddBatch},
		{"glimmer_qk_norm_rope_kv_append_batch", &ops.kQKNormRoPEBatch},
		{"glimmer_gqa_prefill_gate_batch", &ops.kGQAPrefillBatch},
		{"glimmer_gqa_prefill_batch_q4", &ops.kGQAPrefillBatchQ4},
		{"glimmer_gqa_prefill_gate_batch_dev", &ops.kGQAPrefillBatchDev},
		{"glimmer_gqa_verify_split_dev", &ops.kGQAVerifySplitDev},
		{"glimmer_gqa_verify_split_q4_dev", &ops.kGQAVerifySplitQ4Dev},
		{"glimmer_gqa_verify_merge_gate_dev", &ops.kGQAVerifyMergeDev},
		{"glimmer_gqa_decode_multislot", &ops.kGQADecodeMultislot},
		{"glimmer_gqa_decode_q4_multislot", &ops.kGQADecodeQ4Multislot},
		{"glimmer_argmax_batch", &ops.kArgmaxBatch},
		{"glimmer_argmax_batch_s1", &ops.kArgmaxBatchS1},
		{"glimmer_argmax_batch_s2", &ops.kArgmaxBatchS2},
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
