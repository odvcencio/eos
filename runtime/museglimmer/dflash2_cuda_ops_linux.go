//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"runtime"
	"strconv"
	"unsafe"

	"github.com/ebitengine/purego"
)

const dflash2CUDASource = `
__device__ __forceinline__ float df_e2m1(unsigned int n) {
    // Branchless, zero-memory-load E2M1 -> FP32 decode (0 constant-mem serialization).
    const unsigned int sign = (n & 8u) << 28;
    const unsigned int e = (n >> 1) & 3u;
    const unsigned int m = n & 1u;
    const unsigned int bits = (e == 0u) ? (m * 0x3f000000u) : (((e + 126u) << 23) | (m << 22));
    return __uint_as_float(bits | sign);
}

#define DF_E2M1(n) df_e2m1(n)

__device__ __forceinline__ float df_ue4m3(unsigned char b) {
    // Exact UE4M3 scale matching DecodeFP8E4M3:
    // 0x00 -> 0, 0x01..0x07 (subnormal) -> m * 2^-9, normal -> (1+m/8)*2^(e-7), >=127 -> 0.
    const unsigned int u = (unsigned int)(b & 0x7fu);
    if (u == 0u || u >= 127u) return 0.0f;
    const unsigned int e = u >> 3;
    const unsigned int m = u & 7u;
    if (e == 0u) return (float)m * (1.0f / 512.0f);
    return (1.0f + (float)m * 0.125f) * __uint_as_float((e + 120u) << 23);
}

__device__ __forceinline__ float df_bf16_to_f32(unsigned short u) {
    return __uint_as_float(((unsigned int)u) << 16);
}

__device__ __forceinline__ float df_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// One warp per output row (4 warps/block). Reads each BF16 weight once and reuses
// it across all batch tokens (batch <= 16).
template<int MAX_B>
__device__ __forceinline__ void df_bf16_gemm_impl(
    const unsigned short* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows, int cols, int batch)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;

    const unsigned short* wRow = w + (size_t)r * cols;
    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; b++) acc[b] = 0.0f;

    const bool aligned = ((((size_t)wRow) & 7u) == 0u) && ((cols & 3) == 0) && ((((size_t)x) & 15u) == 0u);
    if (aligned) {
        const ushort4* w4 = (const ushort4*)wRow;
        const int n4 = cols >> 2;
        for (int c4 = lane; c4 < n4; c4 += 32) {
            const ushort4 q = w4[c4];
            const float w0 = df_bf16_to_f32(q.x);
            const float w1 = df_bf16_to_f32(q.y);
            const float w2 = df_bf16_to_f32(q.z);
            const float w3 = df_bf16_to_f32(q.w);
            const int base = c4 << 2;
            #pragma unroll
            for (int b = 0; b < MAX_B; b++) {
                if (b < batch) {
                    const float4 xv = *(const float4*)(x + (size_t)b * cols + base);
                    acc[b] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[b]))));
                }
            }
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            const float wv = df_bf16_to_f32(wRow[c]);
            #pragma unroll
            for (int b = 0; b < MAX_B; b++) {
                if (b < batch) acc[b] = fmaf(wv, x[(size_t)b * cols + c], acc[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < MAX_B; b++) {
        if (b < batch) {
            float s = df_warp_sum(acc[b]);
            if (lane == 0) out[(size_t)b * rows + r] = s;
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void dflash_bf16_gemm_f32(
    const unsigned short* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows, int cols, int batch)
{
    if (batch <= 0) return;
    if (batch == 1) {
        df_bf16_gemm_impl<1>(w, x, out, rows, cols, 1);
    } else if (batch <= 8) {
        df_bf16_gemm_impl<8>(w, x, out, rows, cols, batch);
    } else {
        if (batch > 16) batch = 16;
        df_bf16_gemm_impl<16>(w, x, out, rows, cols, batch);
    }
}

// One warp per output row (4 warps/block). Zero-spill templated NVFP4 GEMM:
// reads each uint2 weight group (16 E2M1 values) ONCE, accumulates across all
// B tokens using registers (no w[16] local-memory spill!).
template<int MAX_B>
__device__ __forceinline__ void df_nvfp4_gemm_impl(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    float scale2,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows, int cols, int batch)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;

    const int rowBytes = (cols + 1) >> 1;
    const int nGroups = (cols + 15) >> 4;
    const unsigned char* cRow = codes + (size_t)r * rowBytes;
    const unsigned char* sRow = scales + (size_t)r * nGroups;

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; b++) acc[b] = 0.0f;

    const int fullGroups = cols >> 4;
    const bool aligned = ((((size_t)cRow) & 7u) == 0u) && ((cols & 15) == 0) && ((((size_t)x) & 15u) == 0u);
    if (aligned) {
        const uint2* c8 = (const uint2*)cRow;
        for (int g = lane; g < fullGroups; g += 32) {
            const float sc = df_ue4m3(sRow[g]);
            if (sc == 0.0f) continue;
            const uint2 p = c8[g];
            const int base = g << 4;
            const float e0  = df_e2m1((p.x) & 0xfu);
            const float e1  = df_e2m1((p.x >> 4) & 0xfu);
            const float e2  = df_e2m1((p.x >> 8) & 0xfu);
            const float e3  = df_e2m1((p.x >> 12) & 0xfu);
            const float e4  = df_e2m1((p.x >> 16) & 0xfu);
            const float e5  = df_e2m1((p.x >> 20) & 0xfu);
            const float e6  = df_e2m1((p.x >> 24) & 0xfu);
            const float e7  = df_e2m1((p.x >> 28) & 0xfu);
            const float e8  = df_e2m1((p.y) & 0xfu);
            const float e9  = df_e2m1((p.y >> 4) & 0xfu);
            const float e10 = df_e2m1((p.y >> 8) & 0xfu);
            const float e11 = df_e2m1((p.y >> 12) & 0xfu);
            const float e12 = df_e2m1((p.y >> 16) & 0xfu);
            const float e13 = df_e2m1((p.y >> 20) & 0xfu);
            const float e14 = df_e2m1((p.y >> 24) & 0xfu);
            const float e15 = df_e2m1((p.y >> 28) & 0xfu);

            #pragma unroll
            for (int b = 0; b < MAX_B; b++) {
                if (b < batch) {
                    const float4* xb4 = (const float4*)(x + (size_t)b * cols + base);
                    const float4 v0 = xb4[0];
                    const float4 v1 = xb4[1];
                    const float4 v2 = xb4[2];
                    const float4 v3 = xb4[3];
                    float gs = fmaf(e0, v0.x, fmaf(e1, v0.y, fmaf(e2, v0.z, e3 * v0.w)));
                    gs = fmaf(e4, v1.x, fmaf(e5, v1.y, fmaf(e6, v1.z, fmaf(e7, v1.w, gs))));
                    gs = fmaf(e8, v2.x, fmaf(e9, v2.y, fmaf(e10, v2.z, fmaf(e11, v2.w, gs))));
                    gs = fmaf(e12, v3.x, fmaf(e13, v3.y, fmaf(e14, v3.z, fmaf(e15, v3.w, gs))));
                    acc[b] = fmaf(gs, sc, acc[b]);
                }
            }
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            const unsigned char bytev = cRow[c >> 1];
            const unsigned int nib = (c & 1) ? (bytev >> 4) : (bytev & 0xfu);
            const float wv = df_e2m1(nib) * df_ue4m3(sRow[c >> 4]);
            #pragma unroll
            for (int b = 0; b < MAX_B; b++) {
                if (b < batch) acc[b] = fmaf(wv, x[(size_t)b * cols + c], acc[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < MAX_B; b++) {
        if (b < batch) {
            float s = df_warp_sum(acc[b]);
            if (lane == 0) out[(size_t)b * rows + r] = s * scale2;
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void dflash_nvfp4_gemm_f32(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    float scale2,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows, int cols, int batch)
{
    if (batch <= 0) return;
    if (batch == 1) {
        df_nvfp4_gemm_impl<1>(codes, scales, scale2, x, out, rows, cols, 1);
    } else if (batch <= 8) {
        df_nvfp4_gemm_impl<8>(codes, scales, scale2, x, out, rows, cols, batch);
    } else {
        if (batch > 16) batch = 16;
        df_nvfp4_gemm_impl<16>(codes, scales, scale2, x, out, rows, cols, batch);
    }
}

// Standard RMSNorm matching text_model.go norm(): out = x * rsqrt(mean(x^2)+eps) * w.
extern "C" __global__ __launch_bounds__(256) void dflash_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int hidden, float eps, int batch)
{
    const int b = blockIdx.x;
    if (b >= batch) return;
    const int t = threadIdx.x;
    const float* xb = x + (size_t)b * hidden;
    float* ob = out + (size_t)b * hidden;

    float sum = 0.0f;
    for (int i = t; i < hidden; i += 256) {
        const float v = xb[i];
        sum = fmaf(v, v, sum);
    }
    __shared__ float sm[256];
    sm[t] = sum;
    __syncthreads();
    #pragma unroll
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) sm[t] += sm[t + s];
        __syncthreads();
    }
    const float inv = rsqrtf(sm[0] / (float)hidden + eps);
    for (int i = t; i < hidden; i += 256) {
        ob[i] = xb[i] * inv * w[i];
    }
}

// Dynamic grouped causal convolution matching draftConv.filter (dflash2_block.go:94-109).
extern "C" __global__ void dflash_dynamic_conv_f32(
    const float* __restrict__ x,
    const float* __restrict__ base,
    const float* __restrict__ delta,
    float* __restrict__ out,
    int hidden, int groupSize, int kernelSize, int side, int batch)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = hidden * batch;
    if (i >= n) return;
    const int pos = i / hidden;
    const int ch = i % hidden;
    const int nGroups = hidden / groupSize;
    const int deltaStride = 2 * kernelSize * nGroups;
    const int grp = ch / groupSize;
    float acc = 0.0f;
    for (int lag = 0; lag < kernelSize && lag <= pos; lag++) {
        const int tap = side * kernelSize + lag;
        const float coeff = base[(size_t)tap * hidden + ch] + delta[(size_t)pos * deltaStride + tap * nGroups + grp];
        acc = fmaf(x[(size_t)(pos - lag) * hidden + ch], coeff, acc);
    }
    out[i] = acc;
}

extern "C" __global__ void dflash_res_add_f32(float* __restrict__ x, const float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

extern "C" __global__ void dflash_swiglu_f32(float* __restrict__ gate, const float* __restrict__ up, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

extern "C" __global__ void dflash_copy_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// Non-causal GQA matching draftLayer.attentionRows (dflash2_block.go:145-189).
// grid=(nQ, batch, 1), block=(128). Supports headDim <= 256 (even), batch <= 16.
// k and v have (batch+1) rows: row 0 = target context, rows 1..batch = draft block.
// Per-head qNorm/kNorm + split-half RoPE (pos = kr for K, pos = qr+1 for Q) are applied
// into shared memory without mutating global k/q buffers.
extern "C" __global__ __launch_bounds__(128) void dflash_noncausal_gqa_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ qNorm,
    const float* __restrict__ kNorm,
    float* __restrict__ out,
    int nQ, int nKV, int headDim, float eps, float ropeTheta, int batch)
{
    const int head = blockIdx.x;
    const int qRow = blockIdx.y;
    if (head >= nQ || qRow >= batch || batch <= 0 || batch > 16 || headDim <= 0 || headDim > 256) return;

    const int group = nQ / nKV;
    const int kvHead = head / group;
    const int half = headDim >> 1;
    const int t = threadIdx.x;
    const float scale = rsqrtf((float)headDim);

    __shared__ float smQ[256];
    __shared__ float smK[256];
    __shared__ float smRed[128];
    __shared__ float smScore[17];
    __shared__ float smMax;
    __shared__ float smSum;

    // 1. Load, RMSNorm, and split-half RoPE Q[qRow, head] at pos = qRow + 1.
    const float* qSrc = q + ((size_t)qRow * nQ + head) * headDim;
    float qSq = 0.0f;
    for (int i = t; i < headDim; i += 128) {
        const float val = qSrc[i];
        qSq = fmaf(val, val, qSq);
    }
    smRed[t] = qSq;
    __syncthreads();
    #pragma unroll
    for (int s = 64; s > 0; s >>= 1) {
        if (t < s) smRed[t] += smRed[t + s];
        __syncthreads();
    }
    const float qInv = rsqrtf(smRed[0] / (float)headDim + eps);
    for (int i = t; i < headDim; i += 128) {
        smQ[i] = qSrc[i] * qInv * qNorm[i];
    }
    __syncthreads();
    for (int i = t; i < half; i += 128) {
        const float ang = (float)(qRow + 1) * powf(ropeTheta, -(float)i / (float)half);
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float u = smQ[i];
        const float w = smQ[i + half];
        smQ[i] = cs * u - sn * w;
        smQ[i + half] = sn * u + cs * w;
    }
    __syncthreads();

    // 2. For each key row 0..batch: RMSNorm + RoPE K[kr, kvHead] at pos = kr, dot with smQ.
    const int nKeys = batch + 1;
    for (int kr = 0; kr < nKeys; kr++) {
        const float* kSrc = k + ((size_t)kr * nKV + kvHead) * headDim;
        float kSq = 0.0f;
        for (int i = t; i < headDim; i += 128) {
            const float val = kSrc[i];
            kSq = fmaf(val, val, kSq);
        }
        smRed[t] = kSq;
        __syncthreads();
        #pragma unroll
        for (int s = 64; s > 0; s >>= 1) {
            if (t < s) smRed[t] += smRed[t + s];
            __syncthreads();
        }
        const float kInv = rsqrtf(smRed[0] / (float)headDim + eps);
        for (int i = t; i < headDim; i += 128) {
            smK[i] = kSrc[i] * kInv * kNorm[i];
        }
        __syncthreads();
        float dot = 0.0f;
        for (int i = t; i < half; i += 128) {
            const float ang = (float)kr * powf(ropeTheta, -(float)i / (float)half);
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            const float u = smK[i];
            const float w = smK[i + half];
            const float r0 = cs * u - sn * w;
            const float r1 = sn * u + cs * w;
            dot = fmaf(smQ[i], r0, fmaf(smQ[i + half], r1, dot));
        }
        smRed[t] = dot;
        __syncthreads();
        #pragma unroll
        for (int s = 64; s > 0; s >>= 1) {
            if (t < s) smRed[t] += smRed[t + s];
            __syncthreads();
        }
        if (t == 0) smScore[kr] = smRed[0] * scale;
        __syncthreads();
    }

    // 3. Softmax over all nKeys = batch+1 rows.
    if (t == 0) {
        float mx = smScore[0];
        for (int kr = 1; kr < nKeys; kr++) if (smScore[kr] > mx) mx = smScore[kr];
        float denom = 0.0f;
        for (int kr = 0; kr < nKeys; kr++) {
            float e = expf(smScore[kr] - mx);
            smScore[kr] = e;
            denom += e;
        }
        smMax = mx;
        smSum = 1.0f / denom;
    }
    __syncthreads();
    (void)smMax;

    // 4. Weighted sum of V[0..batch, kvHead].
    float* dst = out + ((size_t)qRow * nQ + head) * headDim;
    for (int d = t; d < headDim; d += 128) {
        float acc = 0.0f;
        for (int kr = 0; kr < nKeys; kr++) {
            acc = fmaf(smScore[kr] * smSum, v[((size_t)kr * nKV + kvHead) * headDim + d], acc);
        }
        dst[d] = acc;
    }
}

__device__ __forceinline__ void df_topk_insert(float* vals, int* ids, int k, float v, int id) {
    if (k <= 0) return;
    const float lastV = vals[k - 1];
    const int lastID = ids[k - 1];
    if (v < lastV || (v == lastV && id >= lastID)) return;
    int pos = k - 1;
    while (pos > 0) {
        const float pv = vals[pos - 1];
        const int pi = ids[pos - 1];
        if (v > pv || (v == pv && id < pi)) {
            vals[pos] = pv;
            ids[pos] = pi;
            pos--;
        } else {
            break;
        }
    }
    vals[pos] = v;
    ids[pos] = id;
}

// Single-pass batched NVFP4 LM-head top-K stage 1.
// Reads each vocab row ONCE across all batch <= 15 rows, keeps per-warp top-K in
// registers, then warp-0 merges the 4 warps' top-K lists per batch row into:
//   outVals[(b * gridDim.x + blockIdx.x) * k + j]
//   outIDs [(b * gridDim.x + blockIdx.x) * k + j]
template<int MAX_B>
__device__ __forceinline__ void df_lmhead_topk_s1_impl(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    float scale2,
    const float* __restrict__ h,
    float* __restrict__ outVals,
    int* __restrict__ outIDs,
    int vocab, int hidden, int batch, int k)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * 4;
    const int rowStart = blockIdx.x * 4 + warp;
    const int rowBytes = (hidden + 1) >> 1;
    const int nGroups = (hidden + 15) >> 4;
    const bool aligned = ((hidden & 15) == 0) && ((rowBytes & 7) == 0) && ((((size_t)codes) & 7u) == 0u);
    const float negInf = -3.402823466e+38f;

    __shared__ float smV[4][MAX_B][16];
    __shared__ int smI[4][MAX_B][16];
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < MAX_B; b++) {
            if (b < batch) {
                for (int j = 0; j < k; j++) {
                    smV[warp][b][j] = negInf;
                    smI[warp][b][j] = 0x7fffffff;
                }
            }
        }
    }
    __syncwarp();

    for (int r = rowStart; r < vocab; r += stride) {
        const unsigned char* cRow = codes + (size_t)r * rowBytes;
        const unsigned char* sRow = scales + (size_t)r * nGroups;
        float acc[MAX_B];
        #pragma unroll
        for (int b = 0; b < MAX_B; b++) acc[b] = 0.0f;

        if (aligned && ((((size_t)h) & 15u) == 0u)) {
            const uint2* c8 = (const uint2*)cRow;
            const int fullGroups = hidden >> 4;
            for (int g = lane; g < fullGroups; g += 32) {
                const float sc = df_ue4m3(sRow[g]);
                if (sc == 0.0f) continue;
                const uint2 p = c8[g];
                const int base = g << 4;
                const float e0  = df_e2m1((p.x) & 0xfu);
                const float e1  = df_e2m1((p.x >> 4) & 0xfu);
                const float e2  = df_e2m1((p.x >> 8) & 0xfu);
                const float e3  = df_e2m1((p.x >> 12) & 0xfu);
                const float e4  = df_e2m1((p.x >> 16) & 0xfu);
                const float e5  = df_e2m1((p.x >> 20) & 0xfu);
                const float e6  = df_e2m1((p.x >> 24) & 0xfu);
                const float e7  = df_e2m1((p.x >> 28) & 0xfu);
                const float e8  = df_e2m1((p.y) & 0xfu);
                const float e9  = df_e2m1((p.y >> 4) & 0xfu);
                const float e10 = df_e2m1((p.y >> 8) & 0xfu);
                const float e11 = df_e2m1((p.y >> 12) & 0xfu);
                const float e12 = df_e2m1((p.y >> 16) & 0xfu);
                const float e13 = df_e2m1((p.y >> 20) & 0xfu);
                const float e14 = df_e2m1((p.y >> 24) & 0xfu);
                const float e15 = df_e2m1((p.y >> 28) & 0xfu);
                #pragma unroll
                for (int b = 0; b < MAX_B; b++) {
                    if (b < batch) {
                        const float4* hb4 = (const float4*)(h + (size_t)b * hidden + base);
                        const float4 v0 = hb4[0];
                        const float4 v1 = hb4[1];
                        const float4 v2 = hb4[2];
                        const float4 v3 = hb4[3];
                        float gsum = fmaf(e0, v0.x, fmaf(e1, v0.y, fmaf(e2, v0.z, e3 * v0.w)));
                        gsum = fmaf(e4, v1.x, fmaf(e5, v1.y, fmaf(e6, v1.z, fmaf(e7, v1.w, gsum))));
                        gsum = fmaf(e8, v2.x, fmaf(e9, v2.y, fmaf(e10, v2.z, fmaf(e11, v2.w, gsum))));
                        gsum = fmaf(e12, v3.x, fmaf(e13, v3.y, fmaf(e14, v3.z, fmaf(e15, v3.w, gsum))));
                        acc[b] = fmaf(gsum, sc, acc[b]);
                    }
                }
            }
        } else {
            for (int c = lane; c < hidden; c += 32) {
                const unsigned char bv = cRow[c >> 1];
                const unsigned int nib = (c & 1) ? (bv >> 4) : (bv & 0xfu);
                const float wv = df_e2m1(nib) * df_ue4m3(sRow[c >> 4]);
                #pragma unroll
                for (int b = 0; b < MAX_B; b++) {
                    if (b < batch) acc[b] = fmaf(wv, h[(size_t)b * hidden + c], acc[b]);
                }
            }
        }

        #pragma unroll
        for (int b = 0; b < MAX_B; b++) {
            if (b < batch) {
                float logit = df_warp_sum(acc[b]) * scale2;
                if (lane == 0) {
                    df_topk_insert(smV[warp][b], smI[warp][b], k, logit, r);
                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < batch) {
        const int b = threadIdx.x;
        float bestV[16];
        int bestI[16];
        for (int j = 0; j < k; j++) {
            bestV[j] = negInf;
            bestI[j] = 0x7fffffff;
        }
        for (int w = 0; w < 4; w++) {
            for (int j = 0; j < k; j++) {
                const int cid = smI[w][b][j];
                if (cid < 0x7fffffff) {
                    df_topk_insert(bestV, bestI, k, smV[w][b][j], cid);
                }
            }
        }
        const size_t outOff = ((size_t)b * gridDim.x + blockIdx.x) * k;
        for (int j = 0; j < k; j++) {
            outVals[outOff + j] = bestV[j];
            outIDs[outOff + j] = bestI[j];
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void dflash_lmhead_topk_s1(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    float scale2,
    const float* __restrict__ h,
    float* __restrict__ outVals,
    int* __restrict__ outIDs,
    int vocab, int hidden, int batch, int k)
{
    if (batch <= 0 || k <= 0) return;
    if (k > 16) k = 16;
    if (batch <= 7) {
        df_lmhead_topk_s1_impl<7>(codes, scales, scale2, h, outVals, outIDs, vocab, hidden, batch, k);
    } else {
        if (batch > 15) batch = 15;
        df_lmhead_topk_s1_impl<15>(codes, scales, scale2, h, outVals, outIDs, vocab, hidden, batch, k);
    }
}

// Reduces numBlocks * k candidates per batch row down to exact descending top-k.
// grid=(batch, 1, 1), block=(128). Lower ID breaks ties.
extern "C" __global__ __launch_bounds__(128) void dflash_lmhead_topk_s2(
    const float* __restrict__ inVals,
    const int* __restrict__ inIDs,
    float* __restrict__ outVals,
    int* __restrict__ outIDs,
    int numBlocks, int batch, int k)
{
    const int b = blockIdx.x;
    if (b >= batch || k <= 0) return;
    if (k > 16) k = 16;
    if (threadIdx.x != 0) return;

    const float negInf = -3.402823466e+38f;
    float bestV[16];
    int bestI[16];
    for (int j = 0; j < k; j++) {
        bestV[j] = negInf;
        bestI[j] = 0x7fffffff;
    }
    const int total = numBlocks * k;
    const size_t inOff = (size_t)b * total;
    for (int i = 0; i < total; i++) {
        const int cid = inIDs[inOff + i];
        if (cid >= 0 && cid < 0x7fffffff) {
            df_topk_insert(bestV, bestI, k, inVals[inOff + i], cid);
        }
    }
    const size_t outOff = (size_t)b * k;
    for (int j = 0; j < k; j++) {
        outVals[outOff + j] = bestV[j];
        outIDs[outOff + j] = bestI[j];
    }
}

__device__ __forceinline__ unsigned short df_f32_to_f16(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float df_f16_to_f32(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ unsigned int df_bf16_pair(float lo, float hi) {
    unsigned int v;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(hi), "f"(lo));
    return v;
}

__device__ __forceinline__ void df_e2m1x2(unsigned int byteVal, float& f0, float& f1) {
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
    f0 = df_e2m1(byteVal & 0x0fu);
    f1 = df_e2m1((byteVal >> 4) & 0x0fu);
#endif
}

__device__ __forceinline__ uint2 df_ld_cg_u2(const void* p) {
    uint2 v;
    asm("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ unsigned char df_ld_cg_u8(const unsigned char* p) {
    unsigned int v;
    asm("ld.global.cg.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return (unsigned char)v;
}

template<int N_TILES>
__device__ __forceinline__ void df_nvfp4_mma_tile(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    const float* __restrict__ x,
    int tileRow, int warp, int lane, int token0,
    int maxRows, int cols, int batch, float acc[N_TILES][4])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int laneRow = lane >> 2;
    const int gLocal = lane & 3;
    const int laneBase = lane & ~3;
    const int pair = gLocal * 2;
    const int colGroups = cols >> 4;
    const int rowBytes = cols >> 1;
    const int row0 = tileRow + warp * 16 + laneRow;

    if ((cols & 63) == 0) {
        for (int k0 = 0; k0 < cols; k0 += 64) {
            uint2 wp[2] = {};
            float sVal[2] = {};
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                const int row = row0 + i * 8;
                if (row < maxRows) {
                    wp[i] = df_ld_cg_u2(codes + (size_t)row * rowBytes + (k0 >> 1) + (gLocal << 3));
                    sVal[i] = df_ue4m3(df_ld_cg_u8(scales + (size_t)row * colGroups + (k0 >> 4) + gLocal));
                }
            }
            const int shift = gLocal << 3;
            #pragma unroll
            for (int step = 0; step < 4; step++) {
                unsigned int a[4] = {};
                const int srcLane = laneBase + step;
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    const unsigned int px = __shfl_sync(0xffffffffu, wp[i].x, srcLane);
                    const unsigned int py = __shfl_sync(0xffffffffu, wp[i].y, srcLane);
                    const float s = __shfl_sync(0xffffffffu, sVal[i], srcLane);
                    float lo0, hi0, lo1, hi1;
                    df_e2m1x2((px >> shift) & 0xffu, lo0, hi0);
                    df_e2m1x2((py >> shift) & 0xffu, lo1, hi1);
                    a[i]     = df_bf16_pair(lo0 * s, hi0 * s);
                    a[i + 2] = df_bf16_pair(lo1 * s, hi1 * s);
                }
                const int kOff = k0 + (step << 4) + pair;
                #pragma unroll
                for (int n = 0; n < N_TILES; n++) {
                    const int token = token0 + 8 * n + laneRow;
                    unsigned int b[2] = {};
                    if (token < batch) {
                        const float* v = x + (size_t)token * cols + kOff;
                        const float2 v0 = *(const float2*)v;
                        const float2 v1 = *(const float2*)(v + 8);
                        b[0] = df_bf16_pair(v0.x, v0.y);
                        b[1] = df_bf16_pair(v1.x, v1.y);
                    }
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
                }
            }
        }
        return;
    }

    for (int k0 = 0; k0 < cols; k0 += 16) {
        unsigned int a[4] = {};
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            const int row = row0 + i * 8;
            if (row < maxRows) {
                const float s = df_ue4m3(scales[(size_t)row * colGroups + (k0 >> 4)]);
                const unsigned char* w = codes + (size_t)row * rowBytes + ((k0 + pair) >> 1);
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    float lo, hi;
                    df_e2m1x2(w[j * 4], lo, hi);
                    a[i + 2 * j] = df_bf16_pair(lo * s, hi * s);
                }
            }
        }
        #pragma unroll
        for (int n = 0; n < N_TILES; n++) {
            const int token = token0 + 8 * n + laneRow;
            unsigned int b[2] = {};
            if (token < batch) {
                const float* v = x + (size_t)token * cols + k0 + pair;
                b[0] = df_bf16_pair(v[0], v[1]);
                b[1] = df_bf16_pair(v[8], v[9]);
            }
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        }
    }
#else
    (void)codes; (void)scales; (void)x; (void)tileRow; (void)warp; (void)lane; (void)token0;
    (void)maxRows; (void)cols; (void)batch; (void)acc;
#endif
}

// SM80+/SM120 BF16 Tensor Core NVFP4 GEMM: 64 rows x 16 tokens per 128-thread block.
// Fast coalesced uint2 + .cg + __shfl_sync path for cols % 64 == 0; skips empty n=1 half for B<=8.
extern "C" __global__ __launch_bounds__(128) void dflash_nvfp4_gemm_a16(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    float scale2,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows, int cols, int batch)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tileRow = blockIdx.x * 64;
    const int row0 = tileRow + warp * 16 + (lane >> 2);
    const int token0 = blockIdx.y * 16;
    const int pair = (lane & 3) * 2;

    if (token0 + 8 >= batch) {
        float acc[1][4] = {};
        df_nvfp4_mma_tile<1>(codes, scales, x, tileRow, warp, lane, token0, rows, cols, batch, acc);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int token = token0 + pair + (j & 1);
            const int row = row0 + (j >> 1) * 8;
            if (row < rows && token < batch) out[(size_t)token * rows + row] = acc[0][j] * scale2;
        }
    } else {
        float acc[2][4] = {};
        df_nvfp4_mma_tile<2>(codes, scales, x, tileRow, warp, lane, token0, rows, cols, batch, acc);
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int token = token0 + 8 * n + pair + (j & 1);
                const int row = row0 + (j >> 1) * 8;
                if (row < rows && token < batch) out[(size_t)token * rows + row] = acc[n][j] * scale2;
            }
        }
    }
#else
    (void)codes; (void)scales; (void)scale2; (void)x; (void)out; (void)rows; (void)cols; (void)batch;
#endif
}

// Persistent-grid SM80+/SM120 BF16 Tensor Core LM-head top-K stage 1.
// Reads each 64-row vocab tile ONCE across up to 16 draft positions.
extern "C" __global__ __launch_bounds__(128) void dflash_lmhead_topk_s1_a16(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    float scale2,
    const float* __restrict__ x,
    float* __restrict__ outVals,
    int* __restrict__ outIDs,
    int vocab, int cols, int batch, int k)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (batch <= 0 || k <= 0) return;
    if (batch > 16) batch = 16;
    if (k > 16) k = 16;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int laneRow = lane >> 2;
    const int pair = (lane & 3) * 2;
    const float negInf = -3.402823466e+38f;

    __shared__ float smLogits[16][64];
    __shared__ float smV[16][16];
    __shared__ int smI[16][16];

    for (int b = threadIdx.x; b < batch; b += 128) {
        for (int j = 0; j < k; j++) {
            smV[b][j] = negInf;
            smI[b][j] = 0x7fffffff;
        }
    }
    __syncthreads();

    const int stride = gridDim.x * 64;
    for (int tileRow = blockIdx.x * 64; tileRow < vocab; tileRow += stride) {
        if (batch <= 8) {
            float acc[1][4] = {};
            df_nvfp4_mma_tile<1>(codes, scales, x, tileRow, warp, lane, 0, vocab, cols, batch, acc);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int token = pair + (j & 1);
                const int lr = warp * 16 + laneRow + (j >> 1) * 8;
                if (token < batch) smLogits[token][lr] = acc[0][j] * scale2;
            }
        } else {
            float acc[2][4] = {};
            df_nvfp4_mma_tile<2>(codes, scales, x, tileRow, warp, lane, 0, vocab, cols, batch, acc);
            #pragma unroll
            for (int n = 0; n < 2; n++) {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int token = 8 * n + pair + (j & 1);
                    const int lr = warp * 16 + laneRow + (j >> 1) * 8;
                    if (token < batch) smLogits[token][lr] = acc[n][j] * scale2;
                }
            }
        }
        __syncthreads();
        const int validRows = min(64, vocab - tileRow);
        for (int b = threadIdx.x; b < batch; b += 128) {
            for (int lr = 0; lr < validRows; lr++) {
                df_topk_insert(smV[b], smI[b], k, smLogits[b][lr], tileRow + lr);
            }
        }
        __syncthreads();
    }

    for (int b = threadIdx.x; b < batch; b += 128) {
        const size_t outOff = ((size_t)b * gridDim.x + blockIdx.x) * k;
        for (int j = 0; j < k; j++) {
            outVals[outOff + j] = smV[b][j];
            outIDs[outOff + j] = smI[b][j];
        }
    }
#else
    (void)codes; (void)scales; (void)scale2; (void)x; (void)outVals; (void)outIDs; (void)vocab; (void)cols; (void)batch; (void)k;
#endif
}

// Normalizes + applies split-half RoPE to nNew context K rows at pos = ctxStart + row,
// then writes K and V as FP16 into sliding-window ring slot (ctxStart + row) % window.
// grid=(nKV, nNew, 1), block=(128).
extern "C" __global__ __launch_bounds__(128) void dflash_k_norm_rope_cache_f16(
    const float* __restrict__ kIn,
    const float* __restrict__ vIn,
    const float* __restrict__ kNorm,
    unsigned short* __restrict__ kCache,
    unsigned short* __restrict__ vCache,
    int nKV, int headDim, float eps, float ropeTheta,
    int ctxStart, int nNew, int window)
{
    const int kvh = blockIdx.x;
    const int row = blockIdx.y;
    if (kvh >= nKV || row >= nNew || headDim <= 0 || headDim > 256 || window <= 0) return;
    if (row + window < nNew) return; // avoid concurrent write race; newer row owns this ring slot

    const int t = threadIdx.x;
    const int half = headDim >> 1;
    const int pos = ctxStart + row;
    const int slot = pos % window;
    const size_t inOff = ((size_t)row * nKV + kvh) * headDim;
    const size_t outOff = ((size_t)slot * nKV + kvh) * headDim;
    const float* kSrc = kIn + inOff;
    const float* vSrc = vIn + inOff;
    unsigned short* kDst = kCache + outOff;
    unsigned short* vDst = vCache + outOff;

    __shared__ float smK[256];
    __shared__ float smRed[128];

    float sq = 0.0f;
    for (int i = t; i < headDim; i += 128) {
        const float val = kSrc[i];
        sq = fmaf(val, val, sq);
    }
    smRed[t] = sq;
    __syncthreads();
    #pragma unroll
    for (int s = 64; s > 0; s >>= 1) {
        if (t < s) smRed[t] += smRed[t + s];
        __syncthreads();
    }
    const float inv = rsqrtf(smRed[0] / (float)headDim + eps);
    for (int i = t; i < headDim; i += 128) {
        smK[i] = kSrc[i] * inv * kNorm[i];
    }
    __syncthreads();
    for (int i = t; i < half; i += 128) {
        const float ang = (float)pos * powf(ropeTheta, -(float)i / (float)half);
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float u = smK[i];
        const float w = smK[i + half];
        kDst[i] = df_f32_to_f16(cs * u - sn * w);
        kDst[i + half] = df_f32_to_f16(sn * u + cs * w);
    }
    for (int i = t; i < headDim; i += 128) {
        vDst[i] = df_f32_to_f16(vSrc[i]);
    }
}

// Normalizes + applies split-half RoPE in-place to fresh block K rows at pos = totalCtx + row.
// grid=(nKV, batch, 1), block=(128).
extern "C" __global__ __launch_bounds__(128) void dflash_k_norm_rope_blk_f32(
    float* __restrict__ kBlk,
    const float* __restrict__ kNorm,
    int nKV, int headDim, float eps, float ropeTheta,
    int totalCtx, int batch)
{
    const int kvh = blockIdx.x;
    const int row = blockIdx.y;
    if (kvh >= nKV || row >= batch || headDim <= 0 || headDim > 256) return;

    const int t = threadIdx.x;
    const int half = headDim >> 1;
    const int pos = totalCtx + row;
    float* kp = kBlk + ((size_t)row * nKV + kvh) * headDim;

    __shared__ float smK[256];
    __shared__ float smRed[128];

    float sq = 0.0f;
    for (int i = t; i < headDim; i += 128) {
        const float val = kp[i];
        sq = fmaf(val, val, sq);
    }
    smRed[t] = sq;
    __syncthreads();
    #pragma unroll
    for (int s = 64; s > 0; s >>= 1) {
        if (t < s) smRed[t] += smRed[t + s];
        __syncthreads();
    }
    const float inv = rsqrtf(smRed[0] / (float)headDim + eps);
    for (int i = t; i < headDim; i += 128) {
        smK[i] = kp[i] * inv * kNorm[i];
    }
    __syncthreads();
    for (int i = t; i < half; i += 128) {
        const float ang = (float)pos * powf(ropeTheta, -(float)i / (float)half);
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float u = smK[i];
        const float w = smK[i + half];
        kp[i] = cs * u - sn * w;
        kp[i + half] = sn * u + cs * w;
    }
}

// Flash-style online-softmax non-causal GQA over FP16 sliding-window context KV
// plus pre-normalized/RoPE'd FP32 block K/V.
// Zero smScore[window] shared memory; supports arbitrary window size.
// grid=(nQ, batch, 1), block=(128).
extern "C" __global__ __launch_bounds__(128) void dflash_noncausal_gqa_ctx_f32(
    const float* __restrict__ q,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    const float* __restrict__ kBlk,
    const float* __restrict__ vBlk,
    const float* __restrict__ qNorm,
    float* __restrict__ out,
    int nQ, int nKV, int headDim, float eps, float ropeTheta,
    int totalCtx, int window, int batch)
{
    const int head = blockIdx.x;
    const int qRow = blockIdx.y;
    if (head >= nQ || qRow >= batch || batch <= 0 || batch > 16 || headDim <= 0 || headDim > 256 || window <= 0) return;

    const int group = nQ / nKV;
    const int kvHead = head / group;
    const int half = headDim >> 1;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int qPos = totalCtx + qRow;
    const float scale = rsqrtf((float)headDim);

    __shared__ float smQ[256];
    __shared__ float smRed[4];

    const float* qSrc = q + ((size_t)qRow * nQ + head) * headDim;
    float qSq = 0.0f;
    for (int i = t; i < headDim; i += 128) {
        const float val = qSrc[i];
        qSq = fmaf(val, val, qSq);
    }
    qSq = df_warp_sum(qSq);
    if (lane == 0) smRed[warp] = qSq;
    __syncthreads();
    if (t == 0) smRed[0] = rsqrtf((smRed[0] + smRed[1] + smRed[2] + smRed[3]) / (float)headDim + eps);
    __syncthreads();
    const float qInv = smRed[0];
    for (int i = t; i < headDim; i += 128) {
        smQ[i] = qSrc[i] * qInv * qNorm[i];
    }
    __syncthreads();
    for (int i = t; i < half; i += 128) {
        const float ang = (float)qPos * powf(ropeTheta, -(float)i / (float)half);
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float u = smQ[i];
        const float w = smQ[i + half];
        smQ[i] = cs * u - sn * w;
        smQ[i + half] = sn * u + cs * w;
    }
    __syncthreads();

    float m = -3.402823466e+38f;
    float l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    const bool has0 = (t < headDim);
    const bool has1 = (t + 128 < headDim);

    // 1. Stream over visible cached context positions in the sliding window.
    const int activeCtx = min(totalCtx, window);
    const int startPos = totalCtx - activeCtx;
    for (int p = startPos; p < totalCtx; p++) {
        if (qPos - p >= window) continue;
        const int slot = p % window;
        const size_t kvOff = ((size_t)slot * nKV + kvHead) * headDim;
        const unsigned short* kPtr = kCache + kvOff;
        const unsigned short* vPtr = vCache + kvOff;
        float dot = 0.0f;
        if (has0) dot = fmaf(smQ[t], df_f16_to_f32(kPtr[t]), dot);
        if (has1) dot = fmaf(smQ[t + 128], df_f16_to_f32(kPtr[t + 128]), dot);
        dot = df_warp_sum(dot);
        if (lane == 0) smRed[warp] = dot;
        __syncthreads();
        const float sc = (smRed[0] + smRed[1] + smRed[2] + smRed[3]) * scale;
        const float newM = fmaxf(m, sc);
        const float alpha = expf(m - newM);
        const float beta = expf(sc - newM);
        l = l * alpha + beta;
        if (has0) acc0 = fmaf(acc0, alpha, beta * df_f16_to_f32(vPtr[t]));
        if (has1) acc1 = fmaf(acc1, alpha, beta * df_f16_to_f32(vPtr[t + 128]));
        m = newM;
        __syncthreads();
    }

    // 2. Stream over fresh block K/V (already kNorm + RoPE'd at totalCtx + kb).
    for (int kb = 0; kb < batch; kb++) {
        const size_t kvOff = ((size_t)kb * nKV + kvHead) * headDim;
        const float* kPtr = kBlk + kvOff;
        const float* vPtr = vBlk + kvOff;
        float dot = 0.0f;
        if (has0) dot = fmaf(smQ[t], kPtr[t], dot);
        if (has1) dot = fmaf(smQ[t + 128], kPtr[t + 128], dot);
        dot = df_warp_sum(dot);
        if (lane == 0) smRed[warp] = dot;
        __syncthreads();
        const float sc = (smRed[0] + smRed[1] + smRed[2] + smRed[3]) * scale;
        const float newM = fmaxf(m, sc);
        const float alpha = expf(m - newM);
        const float beta = expf(sc - newM);
        l = l * alpha + beta;
        if (has0) acc0 = fmaf(acc0, alpha, beta * vPtr[t]);
        if (has1) acc1 = fmaf(acc1, alpha, beta * vPtr[t + 128]);
        m = newM;
        __syncthreads();
    }

    const float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* dst = out + ((size_t)qRow * nQ + head) * headDim;
    if (has0) dst[t] = acc0 * invL;
    if (has1) dst[t + 128] = acc1 * invL;
}
`

type dflash2CUDAOps struct {
	lib, module                                                               uintptr
	bf16, nvfp4, nvfp4A16, rmsnorm, conv, residual, swiglu, copy              uintptr
	attention, attentionCtx, kCacheF16, kNormRoPEBlk, topk1, topk1A16, topk2  uintptr
	smMajor                                                                   int
}

func (o *dflash2CUDAOps) close(d nvfp4Driver) {
	if o == nil {
		return
	}
	if o.module != 0 && d.unload != nil {
		_ = d.unload(o.module)
		o.module = 0
	}
	if o.lib != 0 {
		_ = purego.Dlclose(o.lib)
		o.lib = 0
	}
}

func compileDFlash2CUDAOps(d nvfp4Driver, info CUDAHardwareInfo) (*dflash2CUDAOps, error) {
	var lib uintptr
	var err error
	for _, n := range []string{
		"libnvrtc.so",
		"libnvrtc.so.13",
		"libnvrtc.so.12",
		"/usr/local/cuda/lib64/libnvrtc.so",
		"/usr/local/cuda-13.0/lib64/libnvrtc.so",
		"/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
	} {
		lib, err = purego.Dlopen(n, purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err == nil {
			break
		}
	}
	if lib == 0 {
		return nil, fmt.Errorf("%w: libnvrtc not found: %v", ErrCUDAUnavailable, err)
	}
	var create func(*uintptr, *byte, *byte, int32, **byte, **byte) int32
	var compile func(uintptr, int32, **byte) int32
	var logSize func(uintptr, *uintptr) int32
	var getLog func(uintptr, *byte) int32
	var ptxSize func(uintptr, *uintptr) int32
	var getPTX func(uintptr, *byte) int32
	var destroy func(*uintptr) int32
	for _, s := range []struct {
		n string
		p any
	}{
		{"nvrtcCreateProgram", &create},
		{"nvrtcCompileProgram", &compile},
		{"nvrtcGetProgramLogSize", &logSize},
		{"nvrtcGetProgramLog", &getLog},
		{"nvrtcGetPTXSize", &ptxSize},
		{"nvrtcGetPTX", &getPTX},
		{"nvrtcDestroyProgram", &destroy},
	} {
		a, e := purego.Dlsym(lib, s.n)
		if e != nil {
			_ = purego.Dlclose(lib)
			return nil, fmt.Errorf("missing NVRTC symbol %s: %w", s.n, e)
		}
		purego.RegisterFunc(s.p, a)
	}

	src := append([]byte(dflash2CUDASource), 0)
	name := []byte("dflash2.cu\x00")
	var prog uintptr
	if rc := create(&prog, &src[0], &name[0], 0, nil, nil); rc != 0 {
		_ = purego.Dlclose(lib)
		return nil, fmt.Errorf("nvrtcCreateProgram returned %d", rc)
	}
	archStr := "--gpu-architecture=compute_" + strconv.Itoa(info.SMMajor) + strconv.Itoa(info.SMMinor)
	if info.SMMajor >= 12 {
		archStr += "a"
	}
	arch := []byte(archStr + "\x00")
	args := []*byte{&arch[0]}
	rc := compile(prog, 1, &args[0])
	if rc != 0 && info.SMMajor >= 12 {
		archFB := []byte("--gpu-architecture=compute_" + strconv.Itoa(info.SMMajor) + strconv.Itoa(info.SMMinor) + "\x00")
		argsFB := []*byte{&archFB[0]}
		rc = compile(prog, 1, &argsFB[0])
		runtime.KeepAlive(archFB)
		runtime.KeepAlive(argsFB)
	}
	if rc != 0 {
		var lsz uintptr
		_ = logSize(prog, &lsz)
		var msg string
		if lsz > 0 {
			buf := make([]byte, lsz)
			_ = getLog(prog, &buf[0])
			msg = string(buf)
		}
		_ = destroy(&prog)
		_ = purego.Dlclose(lib)
		return nil, fmt.Errorf("NVRTC compile dflash2.cu failed (%d): %s", rc, msg)
	}
	runtime.KeepAlive(src)
	runtime.KeepAlive(name)
	runtime.KeepAlive(arch)
	runtime.KeepAlive(args)
	var sz uintptr
	if rc := ptxSize(prog, &sz); rc != 0 || sz == 0 {
		_ = destroy(&prog)
		_ = purego.Dlclose(lib)
		return nil, fmt.Errorf("nvrtcGetPTXSize failed (%d)", rc)
	}
	ptx := make([]byte, sz)
	if rc := getPTX(prog, &ptx[0]); rc != 0 {
		_ = destroy(&prog)
		_ = purego.Dlclose(lib)
		return nil, fmt.Errorf("nvrtcGetPTX failed (%d)", rc)
	}
	_ = destroy(&prog)

	o := &dflash2CUDAOps{lib: lib, smMajor: info.SMMajor}
	if e := cudaErr("cuModuleLoadData(dflash2)", d.load(&o.module, unsafe.Pointer(&ptx[0]))); e != nil {
		_ = purego.Dlclose(lib)
		return nil, e
	}
	runtime.KeepAlive(ptx)
	for _, spec := range []struct {
		n string
		p *uintptr
	}{
		{"dflash_bf16_gemm_f32", &o.bf16},
		{"dflash_nvfp4_gemm_f32", &o.nvfp4},
		{"dflash_nvfp4_gemm_a16", &o.nvfp4A16},
		{"dflash_rmsnorm_f32", &o.rmsnorm},
		{"dflash_dynamic_conv_f32", &o.conv},
		{"dflash_res_add_f32", &o.residual},
		{"dflash_swiglu_f32", &o.swiglu},
		{"dflash_copy_f32", &o.copy},
		{"dflash_noncausal_gqa_f32", &o.attention},
		{"dflash_noncausal_gqa_ctx_f32", &o.attentionCtx},
		{"dflash_k_norm_rope_cache_f16", &o.kCacheF16},
		{"dflash_k_norm_rope_blk_f32", &o.kNormRoPEBlk},
		{"dflash_lmhead_topk_s1", &o.topk1},
		{"dflash_lmhead_topk_s1_a16", &o.topk1A16},
		{"dflash_lmhead_topk_s2", &o.topk2},
	} {
		n := append([]byte(spec.n), 0)
		if e := cudaErr("cuModuleGetFunction("+spec.n+")", d.fn(spec.p, o.module, &n[0])); e != nil {
			o.close(d)
			return nil, e
		}
		runtime.KeepAlive(n)
	}
	return o, nil
}
