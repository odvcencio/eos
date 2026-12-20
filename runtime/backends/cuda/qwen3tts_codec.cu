#include <math.h>
#include <stdint.h>

// RVQ decode: gathers codebooks [K][codebookSize, vqDim] for codes[t * K + q]
// and sums into out[q, t] (actually sums rvq_first and rvq_rest separately via two launches
// or fused sum: here we sum quantizers qStart..qEnd-1 into dst[vqDim, T]).
// Note: codes is row-major [frames, numQuantizers], so code = codes[t * numQuantizers + q].
extern "C" __global__ void q3t_rvq_gather_sum_f32(
    const int* __restrict__ codes,
    const float* __restrict__ codebooks,
    float* __restrict__ out,
    int frames,
    int numQuantizers,
    int qStart,
    int qCount,
    int codebookSize,
    int vqDim
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = vqDim * frames;
    if (idx >= total) return;
    int t = idx % frames;
    int d = idx / frames;
    int codeBase = t * numQuantizers;
    size_t cbStride = (size_t)codebookSize * (size_t)vqDim;
    float acc = 0.0f;
    for (int i = 0; i < qCount; ++i) {
        int q = qStart + i;
        int code = codes[codeBase + q];
        if (code < 0) code = 0;
        if (code >= codebookSize) code = codebookSize - 1;
        acc += codebooks[(size_t)i * cbStride + (size_t)code * (size_t)vqDim + (size_t)d];
    }
    out[idx] = acc;
}

// 1x1 Conv / Matrix Multiply in channel-first layout:
// out[oc, t] = (accumulate ? out[oc, t] : 0) + bias[oc] + sum_{ic} W[oc, ic] * x[ic, t]
// W: [outCh, inCh], x: [inCh, T], out: [outCh, T]
// Tiled 32x32 with shared memory tile BM=32, BN=32, BK=16 (block 16x16, each thread computes 2x2).
extern "C" __global__ void q3t_conv1d_k1_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int inCh,
    int outCh,
    int T,
    int accumulate
) {
    __shared__ float As[32][17];
    __shared__ float Bs[16][33];

    int tx = (int)threadIdx.x; // 0..15
    int ty = (int)threadIdx.y; // 0..15
    int tid = ty * 16 + tx;    // 0..255

    int rowBase = (int)blockIdx.y * 32;
    int colBase = (int)blockIdx.x * 32;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    for (int k0 = 0; k0 < inCh; k0 += 16) {
        // Load As[32][16] (512 floats, 2 per thread)
        int a0 = tid;
        int a1 = tid + 256;
        int ar0 = a0 >> 4, ac0 = a0 & 15;
        int ar1 = a1 >> 4, ac1 = a1 & 15;
        As[ar0][ac0] = (rowBase + ar0 < outCh && k0 + ac0 < inCh) ? w[(size_t)(rowBase + ar0) * (size_t)inCh + (size_t)(k0 + ac0)] : 0.0f;
        As[ar1][ac1] = (rowBase + ar1 < outCh && k0 + ac1 < inCh) ? w[(size_t)(rowBase + ar1) * (size_t)inCh + (size_t)(k0 + ac1)] : 0.0f;

        // Load Bs[16][32] (512 floats, 2 per thread)
        int br0 = a0 >> 5, bc0 = a0 & 31;
        int br1 = a1 >> 5, bc1 = a1 & 31;
        Bs[br0][bc0] = (k0 + br0 < inCh && colBase + bc0 < T) ? x[(size_t)(k0 + br0) * (size_t)T + (size_t)(colBase + bc0)] : 0.0f;
        Bs[br1][bc1] = (k0 + br1 < inCh && colBase + bc1 < T) ? x[(size_t)(k0 + br1) * (size_t)T + (size_t)(colBase + bc1)] : 0.0f;

        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float av0 = As[ty * 2 + 0][k];
            float av1 = As[ty * 2 + 1][k];
            float bv0 = Bs[k][tx * 2 + 0];
            float bv1 = Bs[k][tx * 2 + 1];
            c00 = fmaf(av0, bv0, c00);
            c01 = fmaf(av0, bv1, c01);
            c10 = fmaf(av1, bv0, c10);
            c11 = fmaf(av1, bv1, c11);
        }
        __syncthreads();
    }

    int r0 = rowBase + ty * 2;
    int r1 = r0 + 1;
    int t0 = colBase + tx * 2;
    int t1 = t0 + 1;

    float b0 = (bias != nullptr && r0 < outCh) ? bias[r0] : 0.0f;
    float b1 = (bias != nullptr && r1 < outCh) ? bias[r1] : 0.0f;

    if (r0 < outCh && t0 < T) {
        size_t idx = (size_t)r0 * (size_t)T + (size_t)t0;
        out[idx] = (accumulate ? out[idx] : 0.0f) + c00 + b0;
    }
    if (r0 < outCh && t1 < T) {
        size_t idx = (size_t)r0 * (size_t)T + (size_t)t1;
        out[idx] = (accumulate ? out[idx] : 0.0f) + c01 + b0;
    }
    if (r1 < outCh && t0 < T) {
        size_t idx = (size_t)r1 * (size_t)T + (size_t)t0;
        out[idx] = (accumulate ? out[idx] : 0.0f) + c10 + b1;
    }
    if (r1 < outCh && t1 < T) {
        size_t idx = (size_t)r1 * (size_t)T + (size_t)t1;
        out[idx] = (accumulate ? out[idx] : 0.0f) + c11 + b1;
    }
}

// General Causal Conv1d (groups == 1, stride == 1, any kernelSize & dilation).
// x: [inCh, T], w: [outCh, inCh, kernelSize], bias: [outCh] (optional), out: [outCh, T].
// Optional clamp to [-1, 1] when clampOut != 0.
// Optional residual add when addResidual != 0 (out[oc, t] = acc + bias + out[oc, t]).
// 16x16 block computing 2x2 output tile per thread; streams x through shared memory.
extern "C" __global__ void q3t_causal_conv1d_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int inCh,
    int outCh,
    int T,
    int kernelSize,
    int dilation,
    int addResidual,
    int clampOut
) {
    __shared__ float As[32][17];
    __shared__ float Bs[16][33];

    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int tid = ty * 16 + tx;

    int rowBase = (int)blockIdx.y * 32;
    int colBase = (int)blockIdx.x * 32;
    int padLeft = (kernelSize - 1) * dilation;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    for (int tap = 0; tap < kernelSize; ++tap) {
        int shift = tap * dilation - padLeft;
        for (int ic0 = 0; ic0 < inCh; ic0 += 16) {
            int a0 = tid;
            int a1 = tid + 256;
            int ar0 = a0 >> 4, ac0 = a0 & 15;
            int ar1 = a1 >> 4, ac1 = a1 & 15;
            As[ar0][ac0] = (rowBase + ar0 < outCh && ic0 + ac0 < inCh)
                ? w[((size_t)(rowBase + ar0) * (size_t)inCh + (size_t)(ic0 + ac0)) * (size_t)kernelSize + (size_t)tap]
                : 0.0f;
            As[ar1][ac1] = (rowBase + ar1 < outCh && ic0 + ac1 < inCh)
                ? w[((size_t)(rowBase + ar1) * (size_t)inCh + (size_t)(ic0 + ac1)) * (size_t)kernelSize + (size_t)tap]
                : 0.0f;

            int br0 = a0 >> 5, bc0 = a0 & 31;
            int br1 = a1 >> 5, bc1 = a1 & 31;
            int inT0 = colBase + bc0 + shift;
            int inT1 = colBase + bc1 + shift;
            Bs[br0][bc0] = (ic0 + br0 < inCh && inT0 >= 0 && inT0 < T)
                ? x[(size_t)(ic0 + br0) * (size_t)T + (size_t)inT0]
                : 0.0f;
            Bs[br1][bc1] = (ic0 + br1 < inCh && inT1 >= 0 && inT1 < T)
                ? x[(size_t)(ic0 + br1) * (size_t)T + (size_t)inT1]
                : 0.0f;

            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float av0 = As[ty * 2 + 0][k];
                float av1 = As[ty * 2 + 1][k];
                float bv0 = Bs[k][tx * 2 + 0];
                float bv1 = Bs[k][tx * 2 + 1];
                c00 = fmaf(av0, bv0, c00);
                c01 = fmaf(av0, bv1, c01);
                c10 = fmaf(av1, bv0, c10);
                c11 = fmaf(av1, bv1, c11);
            }
            __syncthreads();
        }
    }

    int r0 = rowBase + ty * 2;
    int r1 = r0 + 1;
    int t0 = colBase + tx * 2;
    int t1 = t0 + 1;
    float b0 = (bias != nullptr && r0 < outCh) ? bias[r0] : 0.0f;
    float b1 = (bias != nullptr && r1 < outCh) ? bias[r1] : 0.0f;

    if (r0 < outCh && t0 < T) {
        size_t idx = (size_t)r0 * (size_t)T + (size_t)t0;
        float v = c00 + b0 + (addResidual ? out[idx] : 0.0f);
        if (clampOut) v = fminf(1.0f, fmaxf(-1.0f, v));
        out[idx] = v;
    }
    if (r0 < outCh && t1 < T) {
        size_t idx = (size_t)r0 * (size_t)T + (size_t)t1;
        float v = c01 + b0 + (addResidual ? out[idx] : 0.0f);
        if (clampOut) v = fminf(1.0f, fmaxf(-1.0f, v));
        out[idx] = v;
    }
    if (r1 < outCh && t0 < T) {
        size_t idx = (size_t)r1 * (size_t)T + (size_t)t0;
        float v = c10 + b1 + (addResidual ? out[idx] : 0.0f);
        if (clampOut) v = fminf(1.0f, fmaxf(-1.0f, v));
        out[idx] = v;
    }
    if (r1 < outCh && t1 < T) {
        size_t idx = (size_t)r1 * (size_t)T + (size_t)t1;
        float v = c11 + b1 + (addResidual ? out[idx] : 0.0f);
        if (clampOut) v = fminf(1.0f, fmaxf(-1.0f, v));
        out[idx] = v;
    }
}

// Depthwise Causal Conv1d (groups == channels, stride == 1, dilation == 1).
// x: [C, T], w: [C, kernelSize], bias: [C] (optional), out: [C, T].
extern "C" __global__ void q3t_causal_dwconv1d_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int C,
    int T,
    int kernelSize
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = C * T;
    if (idx >= total) return;
    int t = idx % T;
    int c = idx / T;
    int padLeft = kernelSize - 1;
    const float* wc = w + (size_t)c * (size_t)kernelSize;
    const float* xc = x + (size_t)c * (size_t)T;
    float acc = (bias != nullptr) ? bias[c] : 0.0f;
    for (int k = 0; k < kernelSize; ++k) {
        int inT = t - padLeft + k;
        if (inT >= 0 && inT < T) {
            acc = fmaf(wc[k], xc[inT], acc);
        }
    }
    out[idx] = acc;
}

// Causal ConvTranspose1d (gather-only, zero atomics):
// PyTorch weight layout: [inCh, outCh, kernelSize], bias: [outCh] (optional).
// right_pad = kernelSize - stride, so outT = inT * stride (for 0 <= out_t < outT).
// For each phase p = out_t % stride, launch a 2D grid over (out_inT_tile, oc_tile) with phase in blockIdx.z.
// Each block handles 32 output channels and 32 input-frame positions at fixed phase p.
extern "C" __global__ void q3t_causal_conv_transpose1d_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int inCh,
    int outCh,
    int inT,
    int kernelSize,
    int stride
) {
    __shared__ float As[32][17];
    __shared__ float Bs[16][33];

    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int tid = ty * 16 + tx;

    int ocBase = (int)blockIdx.y * 32;
    int tinBase = (int)blockIdx.x * 32;
    int phase = (int)blockIdx.z;
    int outT = inT * stride;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    // All taps k such that k % stride == phase
    for (int k = phase; k < kernelSize; k += stride) {
        int tinOff = -(k / stride);
        for (int ic0 = 0; ic0 < inCh; ic0 += 16) {
            int a0 = tid;
            int a1 = tid + 256;
            // As[oc_local][ic_local] = w[ic, oc, k]
            int ar0 = a0 >> 4, ac0 = a0 & 15;
            int ar1 = a1 >> 4, ac1 = a1 & 15;
            As[ar0][ac0] = (ocBase + ar0 < outCh && ic0 + ac0 < inCh)
                ? w[((size_t)(ic0 + ac0) * (size_t)outCh + (size_t)(ocBase + ar0)) * (size_t)kernelSize + (size_t)k]
                : 0.0f;
            As[ar1][ac1] = (ocBase + ar1 < outCh && ic0 + ac1 < inCh)
                ? w[((size_t)(ic0 + ac1) * (size_t)outCh + (size_t)(ocBase + ar1)) * (size_t)kernelSize + (size_t)k]
                : 0.0f;

            // Bs[ic_local][tin_local] = x[ic, tin + tinOff]
            int br0 = a0 >> 5, bc0 = a0 & 31;
            int br1 = a1 >> 5, bc1 = a1 & 31;
            int s0 = tinBase + bc0 + tinOff;
            int s1 = tinBase + bc1 + tinOff;
            Bs[br0][bc0] = (ic0 + br0 < inCh && s0 >= 0 && s0 < inT)
                ? x[(size_t)(ic0 + br0) * (size_t)inT + (size_t)s0]
                : 0.0f;
            Bs[br1][bc1] = (ic0 + br1 < inCh && s1 >= 0 && s1 < inT)
                ? x[(size_t)(ic0 + br1) * (size_t)inT + (size_t)s1]
                : 0.0f;

            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                float av0 = As[ty * 2 + 0][kk];
                float av1 = As[ty * 2 + 1][kk];
                float bv0 = Bs[kk][tx * 2 + 0];
                float bv1 = Bs[kk][tx * 2 + 1];
                c00 = fmaf(av0, bv0, c00);
                c01 = fmaf(av0, bv1, c01);
                c10 = fmaf(av1, bv0, c10);
                c11 = fmaf(av1, bv1, c11);
            }
            __syncthreads();
        }
    }

    int oc0 = ocBase + ty * 2;
    int oc1 = oc0 + 1;
    int ti0 = tinBase + tx * 2;
    int ti1 = ti0 + 1;
    int ot0 = ti0 * stride + phase;
    int ot1 = ti1 * stride + phase;
    float b0 = (bias != nullptr && oc0 < outCh) ? bias[oc0] : 0.0f;
    float b1 = (bias != nullptr && oc1 < outCh) ? bias[oc1] : 0.0f;

    if (oc0 < outCh && ot0 < outT) out[(size_t)oc0 * (size_t)outT + (size_t)ot0] = c00 + b0;
    if (oc0 < outCh && ot1 < outT) out[(size_t)oc0 * (size_t)outT + (size_t)ot1] = c01 + b0;
    if (oc1 < outCh && ot0 < outT) out[(size_t)oc1 * (size_t)outT + (size_t)ot0] = c10 + b1;
    if (oc1 < outCh && ot1 < outT) out[(size_t)oc1 * (size_t)outT + (size_t)ot1] = c11 + b1;
}

// SnakeBeta activation using precomputed expAlpha = exp(alpha) and
// invExpBeta = 1 / (exp(beta) + 1e-9).
// Safe for both in-place (out == x) and out-of-place (out != x).
// Uses float4 fast path when T is divisible by 4 and x/out are 16-byte aligned.
extern "C" __global__ void q3t_snake_beta_f32(
    const float* __restrict__ x,
    const float* __restrict__ expAlpha,
    const float* __restrict__ invExpBeta,
    float* __restrict__ out,
    int C,
    int T
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if ((T & 3) == 0 &&
        ((((unsigned long long)x) & 15ULL) == 0ULL) &&
        ((((unsigned long long)out) & 15ULL) == 0ULL)) {
        int T4 = T >> 2;
        int total4 = C * T4;
        if (idx >= total4) return;
        int c = idx / T4;
        float a = __ldg(expAlpha + c);
        float invB = __ldg(invExpBeta + c);
        float4 v = ((const float4*)x)[idx];
        float s0 = sinf(v.x * a);
        float s1 = sinf(v.y * a);
        float s2 = sinf(v.z * a);
        float s3 = sinf(v.w * a);
        float4 r;
        r.x = fmaf(invB, s0 * s0, v.x);
        r.y = fmaf(invB, s1 * s1, v.y);
        r.z = fmaf(invB, s2 * s2, v.z);
        r.w = fmaf(invB, s3 * s3, v.w);
        ((float4*)out)[idx] = r;
        return;
    }
    int total = C * T;
    if (idx >= total) return;
    int c = idx / T;
    float a = __ldg(expAlpha + c);
    float invB = __ldg(invExpBeta + c);
    float v = x[idx];
    float s = sinf(v * a);
    out[idx] = fmaf(invB, s * s, v);
}

// Transpose [C, T] -> [T, C] or [T, C] -> [C, T]: pass srcRows=C, srcCols=T.
extern "C" __global__ void q3t_transpose_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int srcRows,
    int srcCols
) {
    __shared__ float tile[32][33];
    int x = (int)blockIdx.x * 32 + (int)threadIdx.x;
    int y = (int)blockIdx.y * 32 + (int)threadIdx.y;
    for (int j = 0; j < 32; j += 8) {
        if (x < srcCols && (y + j) < srcRows) {
            tile[(int)threadIdx.y + j][(int)threadIdx.x] = src[(size_t)(y + j) * (size_t)srcCols + (size_t)x];
        }
    }
    __syncthreads();
    int tx = (int)blockIdx.y * 32 + (int)threadIdx.x;
    int ty = (int)blockIdx.x * 32 + (int)threadIdx.y;
    for (int j = 0; j < 32; j += 8) {
        if (tx < srcRows && (ty + j) < srcCols) {
            dst[(size_t)(ty + j) * (size_t)srcRows + (size_t)tx] = tile[(int)threadIdx.x][(int)threadIdx.y + j];
        }
    }
}

// LayerNorm over C dimension on row-major [T, C] tensor, eps = 1e-6.
// 1 block of 256 threads per row t.
extern "C" __global__ void q3t_layernorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int T,
    int C,
    float eps
) {
    int t = (int)blockIdx.x;
    if (t >= T) return;
    int tid = (int)threadIdx.x;
    const float* row = x + (size_t)t * (size_t)C;
    float* dst = out + (size_t)t * (size_t)C;

    float sum = 0.0f;
    for (int c = tid; c < C; c += (int)blockDim.x) {
        sum += row[c];
    }
    __shared__ float smem[256];
    smem[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float mean = smem[0] / (float)C;
    __syncthreads();

    float vsum = 0.0f;
    for (int c = tid; c < C; c += (int)blockDim.x) {
        float d = row[c] - mean;
        vsum += d * d;
    }
    smem[tid] = vsum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float invStd = rsqrtf(smem[0] / (float)C + eps);
    for (int c = tid; c < C; c += (int)blockDim.x) {
        float gamma = (w != nullptr) ? w[c] : 1.0f;
        float beta = (b != nullptr) ? b[c] : 0.0f;
        dst[c] = (row[c] - mean) * invStd * gamma + beta;
    }
}

// Exact GELU using erff (matches PyTorch nn.GELU(approximate='none')).
extern "C" __global__ void q3t_gelu_f32(float* x, int n) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) return;
    float v = x[idx];
    x[idx] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
}

// Residual add with per-channel gamma on row-major [T, C]:
// out[t, c] = residual[t, c] + gamma[c] * x[t, c]
extern "C" __global__ void q3t_scaled_residual_f32(
    float* __restrict__ residual,
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    int T,
    int C
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = T * C;
    if (idx >= total) return;
    int c = idx % C;
    float g = (gamma != nullptr) ? gamma[c] : 1.0f;
    residual[idx] = fmaf(g, x[idx], residual[idx]);
}

// Row-major Linear: out[t, oc] = bias[oc] + sum_{ic} x[t, ic] * w[oc, ic]
// x: [T, inDim], w: [outDim, inDim], bias: [outDim] (optional), out: [T, outDim].
// Block 16x16 computes 32x32 tile of out[T, outDim].
extern "C" __global__ void q3t_linear_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int T,
    int inDim,
    int outDim
) {
    __shared__ float As[32][17]; // x tile [t, ic]
    __shared__ float Bs[16][33]; // w^T tile [ic, oc]

    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int tid = ty * 16 + tx;

    int rowBase = (int)blockIdx.y * 32; // t
    int colBase = (int)blockIdx.x * 32; // oc

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    for (int k0 = 0; k0 < inDim; k0 += 16) {
        int a0 = tid;
        int a1 = tid + 256;
        int ar0 = a0 >> 4, ac0 = a0 & 15;
        int ar1 = a1 >> 4, ac1 = a1 & 15;
        As[ar0][ac0] = (rowBase + ar0 < T && k0 + ac0 < inDim)
            ? x[(size_t)(rowBase + ar0) * (size_t)inDim + (size_t)(k0 + ac0)]
            : 0.0f;
        As[ar1][ac1] = (rowBase + ar1 < T && k0 + ac1 < inDim)
            ? x[(size_t)(rowBase + ar1) * (size_t)inDim + (size_t)(k0 + ac1)]
            : 0.0f;

        // Bs[ic_local][oc_local] = w[ocBase + oc_local, k0 + ic_local]
        int br0 = a0 >> 5, bc0 = a0 & 31;
        int br1 = a1 >> 5, bc1 = a1 & 31;
        Bs[br0][bc0] = (colBase + bc0 < outDim && k0 + br0 < inDim)
            ? w[(size_t)(colBase + bc0) * (size_t)inDim + (size_t)(k0 + br0)]
            : 0.0f;
        Bs[br1][bc1] = (colBase + bc1 < outDim && k0 + br1 < inDim)
            ? w[(size_t)(colBase + bc1) * (size_t)inDim + (size_t)(k0 + br1)]
            : 0.0f;

        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float av0 = As[ty * 2 + 0][k];
            float av1 = As[ty * 2 + 1][k];
            float bv0 = Bs[k][tx * 2 + 0];
            float bv1 = Bs[k][tx * 2 + 1];
            c00 = fmaf(av0, bv0, c00);
            c01 = fmaf(av0, bv1, c01);
            c10 = fmaf(av1, bv0, c10);
            c11 = fmaf(av1, bv1, c11);
        }
        __syncthreads();
    }

    int t0 = rowBase + ty * 2;
    int t1 = t0 + 1;
    int o0 = colBase + tx * 2;
    int o1 = o0 + 1;
    float b0 = (bias != nullptr && o0 < outDim) ? bias[o0] : 0.0f;
    float b1 = (bias != nullptr && o1 < outDim) ? bias[o1] : 0.0f;

    if (t0 < T && o0 < outDim) out[(size_t)t0 * (size_t)outDim + (size_t)o0] = c00 + b0;
    if (t0 < T && o1 < outDim) out[(size_t)t0 * (size_t)outDim + (size_t)o1] = c01 + b1;
    if (t1 < T && o0 < outDim) out[(size_t)t1 * (size_t)outDim + (size_t)o0] = c10 + b0;
    if (t1 < T && o1 < outDim) out[(size_t)t1 * (size_t)outDim + (size_t)o1] = c11 + b1;
}

// RMSNorm on row-major [T, C]
extern "C" __global__ void q3t_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int T,
    int C,
    float eps
) {
    int t = (int)blockIdx.x;
    if (t >= T) return;
    int tid = (int)threadIdx.x;
    const float* row = x + (size_t)t * (size_t)C;
    float* dst = out + (size_t)t * (size_t)C;

    float vsum = 0.0f;
    for (int c = tid; c < C; c += (int)blockDim.x) {
        float v = row[c];
        vsum += v * v;
    }
    __shared__ float smem[256];
    smem[tid] = vsum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float invRms = rsqrtf(smem[0] / (float)C + eps);
    for (int c = tid; c < C; c += (int)blockDim.x) {
        float gamma = (w != nullptr) ? w[c] : 1.0f;
        dst[c] = row[c] * invRms * gamma;
    }
}

// RoPE in-place on [T, numHeads, headDim].
extern "C" __global__ void q3t_rope_f32(
    float* __restrict__ x,
    int T,
    int numHeads,
    int headDim,
    float invThetaLog
) {
    int half = headDim >> 1;
    int total = T * numHeads * half;
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total) return;
    int i = idx % half;
    int tmp = idx / half;
    int h = tmp % numHeads;
    int t = tmp / numHeads;
    float invFreq = expf(-((float)(2 * i) / (float)headDim) * invThetaLog);
    float angle = (float)t * invFreq;
    float c = cosf(angle);
    float s = sinf(angle);
    size_t base = ((size_t)t * (size_t)numHeads + (size_t)h) * (size_t)headDim;
    float x0 = x[base + i];
    float x1 = x[base + i + half];
    x[base + i] = x0 * c - x1 * s;
    x[base + i + half] = x0 * s + x1 * c;
}

// Causal sliding-window GQA attention on [T, numQHeads, headDim] / [T, numKVHeads, headDim].
// 1 block of 128 threads (4 warps) per (t, qh). Supports headDim <= 256.
extern "C" __global__ void q3t_sliding_attn_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ Out,
    int T,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float scale,
    int window
) {
    int bid = (int)blockIdx.x;
    int qi = bid / numQHeads;
    int qh = bid - qi * numQHeads;
    if (qi >= T) return;

    int headsPerKV = numQHeads / numKVHeads;
    int kvh = qh / headsPerKV;
    int kMin = (window > 0 && qi + 1 > window) ? (qi + 1 - window) : 0;

    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;
    int dIters = (headDim + 31) >> 5;
    if (dIters > 8) dIters = 8;

    float qReg[8];
    float oReg[8];
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        qReg[it] = 0.0f;
        oReg[it] = 0.0f;
    }

    size_t qBase = ((size_t)qi * (size_t)numQHeads + (size_t)qh) * (size_t)headDim;
    for (int it = 0; it < dIters; ++it) {
        int d = lane + (it << 5);
        if (d < headDim) qReg[it] = Q[qBase + d];
    }

    float m_w = -1e30f;
    float l_w = 0.0f;

    for (int s = kMin + warpId; s <= qi; s += 4) {
        size_t kvBase = ((size_t)s * (size_t)numKVHeads + (size_t)kvh) * (size_t)headDim;
        float part = 0.0f;
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            if (d < headDim) part = fmaf(qReg[it], K[kvBase + d], part);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            part += __shfl_xor_sync(0xFFFFFFFFu, part, off);
        }
        float score = part * scale;
        float m_new = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(score - m_new);
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            float vVal = (d < headDim) ? V[kvBase + d] : 0.0f;
            oReg[it] = fmaf(p, vVal, oReg[it] * alpha);
        }
        m_w = m_new;
        l_w = l_w * alpha + p;
    }

    __shared__ float smemM[4];
    __shared__ float smemL[4];
    __shared__ float smemO[4 * 256];

    if (lane == 0) {
        smemM[warpId] = m_w;
        smemL[warpId] = l_w;
    }
    for (int it = 0; it < dIters; ++it) {
        int d = lane + (it << 5);
        if (d < headDim) smemO[warpId * headDim + d] = oReg[it];
    }
    __syncthreads();

    float m_global = -1e30f;
    for (int ww = 0; ww < 4; ++ww) {
        if (smemL[ww] > 0.0f) m_global = fmaxf(m_global, smemM[ww]);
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
            if (wScale[ww] > 0.0f) acc = fmaf(wScale[ww], smemO[ww * headDim + d], acc);
        }
        Out[qBase + d] = acc * invL;
    }
}

// SwiGLU in-place into gate: gate[i] = silu(gate[i]) * up[i]
extern "C" __global__ void q3t_swiglu_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) return;
    float g = gate[idx];
    float silu = g / (1.0f + expf(-g));
    gate[idx] = silu * up[idx];
}
