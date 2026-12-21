//go:build linux && (amd64 || arm64)

package nemotronh

import (
	"fmt"
	"math"
	"runtime"
	"strconv"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

const nemotronhCUDASrc = `
__device__ __forceinline__ float nh_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float nh_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float nh_clamp(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float nh_half_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int exp  = (h >> 10) & 31u;
    unsigned int frac = h & 1023u;
    unsigned int bits;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            int e = -14;
            while ((frac & 0x400u) == 0u) { frac <<= 1; e--; }
            frac &= 0x3ffu;
            bits = sign | ((unsigned int)(e + 127) << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ float nh_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// =========================================================================
// 1. MambaRMSNormGated (norm_before_gate = false)
// Grid: (seqLen, nGroups), Block: 256
// =========================================================================
extern "C" __global__ void mamba_rmsnorm_gated_f32(
    const float* __restrict__ x,
    const float* __restrict__ z,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int interSize, int groupSize, float eps, int hasZ)
{
    __shared__ float sWarp[8];
    __shared__ float sInv;
    int t = blockIdx.x;
    int g = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int base = t * interSize + g * groupSize;
    int wBase = g * groupSize;

    float sumSq = 0.0f;
    for (int i = tid; i < groupSize; i += blockDim.x) {
        float v = x[base + i];
        if (hasZ) v *= nh_silu(z[base + i]);
        out[base + i] = v;
        sumSq = fmaf(v, v, sumSq);
    }
    sumSq = nh_warp_sum(sumSq);
    if (lane == 0) sWarp[warp] = sumSq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sWarp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sInv = rsqrtf(v / (float)groupSize + eps);
    }
    __syncthreads();
    float inv = sInv;
    for (int i = tid; i < groupSize; i += blockDim.x) {
        out[base + i] = out[base + i] * inv * weight[wBase + i];
    }
}

// =========================================================================
// 2. Mamba-2 selective_state_update single-step decode
// Grid: (numHeads, headDim/4), Block: 128 (4 warps, 1 warp per d)
// Supports SSMStateSize <= 256 (up to 8 elements per lane).
// =========================================================================
extern "C" __global__ void mamba2_selective_state_update_f32(
    float* __restrict__ ssmState,
    const float* __restrict__ x,
    const float* __restrict__ B,
    const float* __restrict__ C,
    const float* __restrict__ dtRaw,
    const float* __restrict__ dtBias,
    const float* __restrict__ ALog,
    const float* __restrict__ D,
    float* __restrict__ y,
    int numHeads, int headDim, int stateSize, int nGroups,
    float dtMin, float dtMax)
{
    int h = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.y * 4 + warp;
    if (d >= headDim) return;

    int headsPerGroup = numHeads / nGroups;
    int g = h / headsPerGroup;
    int hd = h * headDim + d;

    float aVal = -expf(ALog[h]);
    float dt = nh_clamp(nh_softplus(dtRaw[h] + dtBias[h]), dtMin, dtMax);
    float dA = expf(dt * aVal);
    float xhd = x[hd];
    float dtx = dt * xhd;

    float* sRow = ssmState + (size_t)hd * stateSize;
    const float* bVec = B + (size_t)g * stateSize;
    const float* cVec = C + (size_t)g * stateSize;

    float acc = 0.0f;
    for (int n = lane; n < stateSize; n += 32) {
        float nv = fmaf(sRow[n], dA, dtx * bVec[n]);
        sRow[n] = nv;
        acc = fmaf(nv, cVec[n], acc);
    }
    acc = nh_warp_sum(acc);
    if (lane == 0) {
        y[hd] = fmaf(D[h], xhd, acc);
    }
}

// =========================================================================
// 3. Mamba-2 sequential scan baseline (for SSD speedup benchmark)
// Grid: (numHeads, headDim/4), Block: 128 (4 warps, 1 warp per d)
// Holds state in registers (specialized up to stateSize=128 -> 4 regs/lane).
// =========================================================================
extern "C" __global__ void mamba2_seq_scan_f32(
    const float* __restrict__ x,
    const float* __restrict__ B,
    const float* __restrict__ C,
    const float* __restrict__ dtRaw,
    const float* __restrict__ dtBias,
    const float* __restrict__ ALog,
    const float* __restrict__ D,
    float* __restrict__ ssmState,
    float* __restrict__ y,
    int seqLen, int numHeads, int headDim, int stateSize, int nGroups,
    float dtMin, float dtMax)
{
    int h = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.y * 4 + warp;
    if (d >= headDim) return;

    int headsPerGroup = numHeads / nGroups;
    int g = h / headsPerGroup;
    float aVal = -expf(ALog[h]);
    float dtB = dtBias[h];
    float dSkip = D[h];
    int nStride = nGroups * stateSize;
    int hStride = numHeads * headDim;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int t = 0; t < seqLen; ++t) {
        float dt = nh_clamp(nh_softplus(dtRaw[(size_t)t * numHeads + h] + dtB), dtMin, dtMax);
        float dA = expf(dt * aVal);
        float xhd = x[(size_t)t * hStride + h * headDim + d];
        float dtx = dt * xhd;
        const float* bVec = B + (size_t)t * nStride + g * stateSize;
        const float* cVec = C + (size_t)t * nStride + g * stateSize;
        float acc = 0.0f;
        if (lane + 0  < stateSize) { s0 = fmaf(s0, dA, dtx * bVec[lane + 0]);  acc = fmaf(s0, cVec[lane + 0], acc); }
        if (lane + 32 < stateSize) { s1 = fmaf(s1, dA, dtx * bVec[lane + 32]); acc = fmaf(s1, cVec[lane + 32], acc); }
        if (lane + 64 < stateSize) { s2 = fmaf(s2, dA, dtx * bVec[lane + 64]); acc = fmaf(s2, cVec[lane + 64], acc); }
        if (lane + 96 < stateSize) { s3 = fmaf(s3, dA, dtx * bVec[lane + 96]); acc = fmaf(s3, cVec[lane + 96], acc); }
        acc = nh_warp_sum(acc);
        if (lane == 0) {
            y[(size_t)t * hStride + h * headDim + d] = fmaf(dSkip, xhd, acc);
        }
    }
    float* sRow = ssmState + (size_t)(h * headDim + d) * stateSize;
    if (lane + 0  < stateSize) sRow[lane + 0]  = s0;
    if (lane + 32 < stateSize) sRow[lane + 32] = s1;
    if (lane + 64 < stateSize) sRow[lane + 64] = s2;
    if (lane + 96 < stateSize) sRow[lane + 96] = s3;
}

// =========================================================================
// 4. Mamba-2 SSD chunk-128 matrix-multiply prefill pipeline
// =========================================================================

// Stage A: compute per-(head, chunk) dt, A_cum, state_decay_out, decay_states, chunk_decay.
// Grid: (nChunks, numHeads), Block: 128 (supports chunkSize <= 128)
extern "C" __global__ void mamba2_ssd_prep_f32(
    const float* __restrict__ dtRaw,
    const float* __restrict__ dtBias,
    const float* __restrict__ ALog,
    float* __restrict__ dtPad,          // [nChunks, numHeads, Q]
    float* __restrict__ aCum,           // [nChunks, numHeads, Q]
    float* __restrict__ stateDecayOut,  // [nChunks, numHeads, Q] = exp(aCum[l])
    float* __restrict__ decayStates,    // [nChunks, numHeads, Q] = exp(aEnd - aCum[s])
    float* __restrict__ chunkDecay,     // [nChunks, numHeads] = exp(aEnd)
    int seqLen, int numHeads, int Q, float dtMin, float dtMax)
{
    __shared__ float sVal[128];
    int c = blockIdx.x;
    int h = blockIdx.y;
    int l = threadIdx.x;
    int t = c * Q + l;
    float dt = 0.0f;
    float aDt = 0.0f;
    if (l < Q && t < seqLen) {
        dt = nh_clamp(nh_softplus(dtRaw[(size_t)t * numHeads + h] + dtBias[h]), dtMin, dtMax);
        float aH = -expf(ALog[h]);
        aDt = aH * dt;
    }
    sVal[l] = aDt;
    __syncthreads();
    // Hillis-Steele inclusive scan across Q <= 128.
    for (int off = 1; off < 128; off <<= 1) {
        float prev = (l >= off) ? sVal[l - off] : 0.0f;
        __syncthreads();
        if (l >= off) sVal[l] += prev;
        __syncthreads();
    }
    int base = (c * numHeads + h) * Q;
    if (l < Q) {
        float aEnd = sVal[Q - 1];
        float ac = sVal[l];
        dtPad[base + l] = dt;
        aCum[base + l] = ac;
        stateDecayOut[base + l] = (t < seqLen) ? expf(ac) : 0.0f;
        decayStates[base + l] = (t < seqLen) ? expf(aEnd - ac) : 0.0f;
        if (l == Q - 1) {
            chunkDecay[c * numHeads + h] = expf(aEnd);
        }
    }
}

// Stage B: Fused intra-chunk M = tril(C @ B^T) * exp(aCum[l] - aCum[s]) AND
// compute B_decay = B * decayStates into shared or global? Separate gram -> y_diag uses
// fast register-tiled shared-memory GEMM across all (chunk, head) in parallel!
// Grid: ((Q+31)/32, (Q+31)/32, nChunks * numHeads), Block: 256 (16x16 threads, 2x2 output tile/thread)
extern "C" __global__ void mamba2_ssd_gram_cb_f32(
    const float* __restrict__ B,
    const float* __restrict__ C,
    const float* __restrict__ aCum,
    float* __restrict__ M, // [nChunks * numHeads, Q, Q]
    int seqLen, int numHeads, int nGroups, int stateSize, int Q)
{
    int hc = blockIdx.z;
    int c = hc / numHeads;
    int h = hc - c * numHeads;
    int g = h / (numHeads / nGroups);

    int rowBase = blockIdx.y * 32;
    int colBase = blockIdx.x * 32;
    // Skip strictly upper-triangular 32x32 tiles!
    if (colBase > rowBase + 31) return;

    __shared__ float sC[32][33];
    __shared__ float sB[32][33];

    int ty = threadIdx.x >> 4; // 0..15
    int tx = threadIdx.x & 15; // 0..15
    int r0 = rowBase + ty * 2;
    int c0 = colBase + tx * 2;

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    int nStride = nGroups * stateSize;
    int tStart = c * Q;

    for (int k0 = 0; k0 < stateSize; k0 += 32) {
        for (int i = 0; i < 4; ++i) {
            int idx = threadIdx.x + i * 256;
            int lr = idx >> 5;
            int lk = idx & 31;
            int tr = tStart + rowBase + lr;
            int tc = tStart + colBase + lr;
            int kk = k0 + lk;
            sC[lr][lk] = (rowBase + lr < Q && tr < seqLen && kk < stateSize)
                ? C[(size_t)tr * nStride + g * stateSize + kk] : 0.0f;
            sB[lr][lk] = (colBase + lr < Q && tc < seqLen && kk < stateSize)
                ? B[(size_t)tc * nStride + g * stateSize + kk] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float cv0 = sC[ty * 2 + 0][k];
            float cv1 = sC[ty * 2 + 1][k];
            float bv0 = sB[tx * 2 + 0][k];
            float bv1 = sB[tx * 2 + 1][k];
            acc00 = fmaf(cv0, bv0, acc00);
            acc01 = fmaf(cv0, bv1, acc01);
            acc10 = fmaf(cv1, bv0, acc10);
            acc11 = fmaf(cv1, bv1, acc11);
        }
        __syncthreads();
    }

    const float* ac = aCum + (size_t)hc * Q;
    float* mBase = M + (size_t)hc * Q * Q;
    if (r0 < Q && c0 < Q) {
        mBase[r0 * Q + c0] = (c0 <= r0 && tStart + r0 < seqLen && tStart + c0 < seqLen)
            ? acc00 * expf(ac[r0] - ac[c0]) : 0.0f;
    }
    if (r0 < Q && c0 + 1 < Q) {
        mBase[r0 * Q + c0 + 1] = (c0 + 1 <= r0 && tStart + r0 < seqLen && tStart + c0 + 1 < seqLen)
            ? acc01 * expf(ac[r0] - ac[c0 + 1]) : 0.0f;
    }
    if (r0 + 1 < Q && c0 < Q) {
        mBase[(r0 + 1) * Q + c0] = (c0 <= r0 + 1 && tStart + r0 + 1 < seqLen && tStart + c0 < seqLen)
            ? acc10 * expf(ac[r0 + 1] - ac[c0]) : 0.0f;
    }
    if (r0 + 1 < Q && c0 + 1 < Q) {
        mBase[(r0 + 1) * Q + c0 + 1] = (c0 + 1 <= r0 + 1 && tStart + r0 + 1 < seqLen && tStart + c0 + 1 < seqLen)
            ? acc11 * expf(ac[r0 + 1] - ac[c0 + 1]) : 0.0f;
    }
}

// Stage C: Compute localState[hc, d, n] = sum_s (x[t,h,d] * dt[t,h]) * (B[t,g,n] * decayStates[hc,s])
// Grid: ((N+31)/32, (D+31)/32, nChunks * numHeads), Block: 256 (16x16 threads, 2x2 output tile/thread)
extern "C" __global__ void mamba2_ssd_chunk_states_f32(
    const float* __restrict__ x,
    const float* __restrict__ B,
    const float* __restrict__ dtPad,
    const float* __restrict__ decayStates,
    float* __restrict__ localStates, // [nChunks, numHeads, D, N]
    int seqLen, int numHeads, int headDim, int nGroups, int stateSize, int Q)
{
    __shared__ float sX[32][33];
    __shared__ float sB[32][33];

    int hc = blockIdx.z;
    int c = hc / numHeads;
    int h = hc - c * numHeads;
    int g = h / (numHeads / nGroups);

    int dBase = blockIdx.y * 32;
    int nBase = blockIdx.x * 32;
    int ty = threadIdx.x >> 4;
    int tx = threadIdx.x & 15;
    int d0 = dBase + ty * 2;
    int n0 = nBase + tx * 2;

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    int hStride = numHeads * headDim;
    int nStride = nGroups * stateSize;
    int tStart = c * Q;
    const float* dtPtr = dtPad + (size_t)hc * Q;
    const float* dsPtr = decayStates + (size_t)hc * Q;

    for (int s0 = 0; s0 < Q; s0 += 32) {
        for (int i = 0; i < 4; ++i) {
            int idx = threadIdx.x + i * 256;
            int ls = idx >> 5;
            int lc = idx & 31;
            int s = s0 + ls;
            int t = tStart + s;
            float dtv = (s < Q && t < seqLen) ? dtPtr[s] : 0.0f;
            float dsv = (s < Q && t < seqLen) ? dsPtr[s] : 0.0f;
            int dd = dBase + lc;
            int nn = nBase + lc;
            sX[ls][lc] = (t < seqLen && dd < headDim)
                ? x[(size_t)t * hStride + h * headDim + dd] * dtv : 0.0f;
            sB[ls][lc] = (t < seqLen && nn < stateSize)
                ? B[(size_t)t * nStride + g * stateSize + nn] * dsv : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int s = 0; s < 32; ++s) {
            float xv0 = sX[s][ty * 2 + 0];
            float xv1 = sX[s][ty * 2 + 1];
            float bv0 = sB[s][tx * 2 + 0];
            float bv1 = sB[s][tx * 2 + 1];
            acc00 = fmaf(xv0, bv0, acc00);
            acc01 = fmaf(xv0, bv1, acc01);
            acc10 = fmaf(xv1, bv0, acc10);
            acc11 = fmaf(xv1, bv1, acc11);
        }
        __syncthreads();
    }

    float* out = localStates + (size_t)hc * headDim * stateSize;
    if (d0 < headDim && n0 < stateSize)         out[d0 * stateSize + n0] = acc00;
    if (d0 < headDim && n0 + 1 < stateSize)     out[d0 * stateSize + n0 + 1] = acc01;
    if (d0 + 1 < headDim && n0 < stateSize)     out[(d0 + 1) * stateSize + n0] = acc10;
    if (d0 + 1 < headDim && n0 + 1 < stateSize) out[(d0 + 1) * stateSize + n0 + 1] = acc11;
}

// Stage D: Tiny inter-chunk recurrence (only nChunks iterations, e.g. 4 for seq=512).
// Writes stateIn[c, h, d, n] and finalState[h, d, n].
// Grid: (numHeads, (D*N+255)/256), Block: 256
extern "C" __global__ void mamba2_ssd_inter_chunk_f32(
    const float* __restrict__ localStates,
    const float* __restrict__ chunkDecay,
    float* __restrict__ stateIn,
    float* __restrict__ finalState,
    int nChunks, int numHeads, int headDim, int stateSize)
{
    int h = blockIdx.x;
    int dn = blockIdx.y * blockDim.x + threadIdx.x;
    int DN = headDim * stateSize;
    if (dn >= DN) return;

    float s = 0.0f;
    for (int c = 0; c < nChunks; ++c) {
        size_t off = (size_t)(c * numHeads + h) * DN + dn;
        stateIn[off] = s;
        float dec = chunkDecay[c * numHeads + h];
        s = fmaf(s, dec, localStates[off]);
    }
    finalState[(size_t)h * DN + dn] = s;
}

// Stage E: Fused Y = M @ x_scaled + stateDecayOut * (C @ stateIn^T) + D * x
// Grid: ((D+31)/32, (Q+31)/32, nChunks * numHeads), Block: 256 (16x16 threads, 2x2 output tile/thread)
extern "C" __global__ void mamba2_ssd_output_f32(
    const float* __restrict__ M,
    const float* __restrict__ x,
    const float* __restrict__ C,
    const float* __restrict__ stateIn,
    const float* __restrict__ dtPad,
    const float* __restrict__ stateDecayOut,
    const float* __restrict__ D,
    float* __restrict__ y,
    int seqLen, int numHeads, int headDim, int nGroups, int stateSize, int Q)
{
    __shared__ float sA[32][33];
    __shared__ float sB[32][33];

    int hc = blockIdx.z;
    int c = hc / numHeads;
    int h = hc - c * numHeads;
    int g = h / (numHeads / nGroups);

    int lBase = blockIdx.y * 32;
    int dBase = blockIdx.x * 32;
    int ty = threadIdx.x >> 4;
    int tx = threadIdx.x & 15;
    int l0 = lBase + ty * 2;
    int d0 = dBase + tx * 2;

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    int hStride = numHeads * headDim;
    int nStride = nGroups * stateSize;
    int tStart = c * Q;
    const float* mBase = M + (size_t)hc * Q * Q;
    const float* dtPtr = dtPad + (size_t)hc * Q;

    // 1. Intra-chunk Y_diag = M @ x_scaled
    for (int s0 = 0; s0 < Q; s0 += 32) {
        for (int i = 0; i < 4; ++i) {
            int idx = threadIdx.x + i * 256;
            int lr = idx >> 5;
            int lc = idx & 31;
            int s = s0 + lc;
            int ls = s0 + lr;
            int ll = lBase + lr;
            int dd = dBase + lc;
            sA[lr][lc] = (ll < Q && s < Q) ? mBase[ll * Q + s] : 0.0f;
            int ts = tStart + ls;
            float dtv = (ls < Q && ts < seqLen) ? dtPtr[ls] : 0.0f;
            sB[lr][lc] = (ts < seqLen && dd < headDim)
                ? x[(size_t)ts * hStride + h * headDim + dd] * dtv : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float av0 = sA[ty * 2 + 0][k];
            float av1 = sA[ty * 2 + 1][k];
            float bv0 = sB[k][tx * 2 + 0];
            float bv1 = sB[k][tx * 2 + 1];
            acc00 = fmaf(av0, bv0, acc00);
            acc01 = fmaf(av0, bv1, acc01);
            acc10 = fmaf(av1, bv0, acc10);
            acc11 = fmaf(av1, bv1, acc11);
        }
        __syncthreads();
    }

    // 2. Inter-chunk Y_off = stateDecayOut[l] * (C @ stateIn^T)
    float off00 = 0.0f, off01 = 0.0f, off10 = 0.0f, off11 = 0.0f;
    const float* stPtr = stateIn + (size_t)hc * headDim * stateSize;
    for (int n0 = 0; n0 < stateSize; n0 += 32) {
        for (int i = 0; i < 4; ++i) {
            int idx = threadIdx.x + i * 256;
            int lr = idx >> 5;
            int lc = idx & 31;
            int tl = tStart + lBase + lr;
            int nn = n0 + lc;
            int dd = dBase + lr;
            sA[lr][lc] = (lBase + lr < Q && tl < seqLen && nn < stateSize)
                ? C[(size_t)tl * nStride + g * stateSize + nn] : 0.0f;
            sB[lr][lc] = (dd < headDim && nn < stateSize)
                ? stPtr[dd * stateSize + nn] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float cv0 = sA[ty * 2 + 0][k];
            float cv1 = sA[ty * 2 + 1][k];
            float sv0 = sB[tx * 2 + 0][k];
            float sv1 = sB[tx * 2 + 1][k];
            off00 = fmaf(cv0, sv0, off00);
            off01 = fmaf(cv0, sv1, off01);
            off10 = fmaf(cv1, sv0, off10);
            off11 = fmaf(cv1, sv1, off11);
        }
        __syncthreads();
    }

    const float* sdo = stateDecayOut + (size_t)hc * Q;
    float dH = D[h];
    if (l0 < Q && tStart + l0 < seqLen) {
        float sd = sdo[l0];
        size_t yb = (size_t)(tStart + l0) * hStride + h * headDim;
        if (d0 < headDim)     y[yb + d0]     = fmaf(sd, off00, fmaf(dH, x[yb + d0], acc00));
        if (d0 + 1 < headDim) y[yb + d0 + 1] = fmaf(sd, off01, fmaf(dH, x[yb + d0 + 1], acc01));
    }
    if (l0 + 1 < Q && tStart + l0 + 1 < seqLen) {
        float sd = sdo[l0 + 1];
        size_t yb = (size_t)(tStart + l0 + 1) * hStride + h * headDim;
        if (d0 < headDim)     y[yb + d0]     = fmaf(sd, off10, fmaf(dH, x[yb + d0], acc10));
        if (d0 + 1 < headDim) y[yb + d0 + 1] = fmaf(sd, off11, fmaf(dH, x[yb + d0 + 1], acc11));
    }
}

// =========================================================================
// 5. Fused ReLU^2 activation-sparse down_proj MoE kernels
// Uses column-major down_proj W_down_T[inter, hidden] so skipping zero
// intermediate channels skips entire contiguous hidden-float rows!
// =========================================================================

// Compact non-zero ReLU^2 activations for each routed expert slot e in [0..topk-1].
// Grid: (topk), Block: 256
extern "C" __global__ void moe_relu2_compact_f32(
    const float* __restrict__ upOut,  // [topk, inter]
    int* __restrict__ nzIdx,          // [topk, inter]
    float* __restrict__ nzVal,        // [topk, inter]
    int* __restrict__ nzCount,        // [topk]
    int inter)
{
    __shared__ int sCount;
    int e = blockIdx.x;
    int tid = threadIdx.x;
    if (tid == 0) sCount = 0;
    __syncthreads();

    const float* u = upOut + (size_t)e * inter;
    int* idxOut = nzIdx + (size_t)e * inter;
    float* valOut = nzVal + (size_t)e * inter;

    for (int j = tid; j < inter; j += blockDim.x) {
        float v = u[j];
        float r = (v > 0.0f) ? (v * v) : 0.0f;
        if (r != 0.0f) {
            int pos = atomicAdd(&sCount, 1);
            idxOut[pos] = j;
            valOut[pos] = r;
        }
    }
    __syncthreads();
    if (tid == 0) nzCount[e] = sCount;
}

// Dense ReLU^2 down_proj baseline: accumulates ALL inter channels for each expert.
// W_down_T: [topk, inter, hidden] (contiguous row per channel j for apples-to-apples bandwidth).
// Grid: ((hidden+255)/256, topk), Block: 256
extern "C" __global__ void moe_relu2_dense_down_f32(
    const float* __restrict__ upOut,     // [topk, inter]
    const float* __restrict__ wDownT,    // [topk, inter, hidden]
    const float* __restrict__ weights,   // [topk]
    float* __restrict__ out,             // [topk, hidden]
    int hidden, int inter)
{
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    int e = blockIdx.y;
    if (h >= hidden) return;
    const float* u = upOut + (size_t)e * inter;
    const float* w = wDownT + (size_t)e * inter * hidden + h;
    float acc = 0.0f;
    for (int j = 0; j < inter; ++j) {
        float v = u[j];
        float r = (v > 0.0f) ? (v * v) : 0.0f;
        acc = fmaf(r, w[(size_t)j * hidden], acc);
    }
    out[(size_t)e * hidden + h] = acc * weights[e];
}

// Activation-sparse ReLU^2 down_proj: iterates ONLY compacted non-zero channels!
// Grid: ((hidden+255)/256, topk), Block: 256
extern "C" __global__ void moe_relu2_sparse_down_f32(
    const int* __restrict__ nzIdx,       // [topk, inter]
    const float* __restrict__ nzVal,     // [topk, inter]
    const int* __restrict__ nzCount,     // [topk]
    const float* __restrict__ wDownT,    // [topk, inter, hidden]
    const float* __restrict__ weights,   // [topk]
    float* __restrict__ out,             // [topk, hidden]
    int hidden, int inter)
{
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    int e = blockIdx.y;
    if (h >= hidden) return;
    int cnt = nzCount[e];
    const int* idxPtr = nzIdx + (size_t)e * inter;
    const float* valPtr = nzVal + (size_t)e * inter;
    const float* wBase = wDownT + (size_t)e * inter * hidden + h;
    float acc = 0.0f;
    for (int p = 0; p < cnt; ++p) {
        int j = idxPtr[p];
        acc = fmaf(valPtr[p], wBase[(size_t)j * hidden], acc);
    }
    out[(size_t)e * hidden + h] = acc * weights[e];
}

// =========================================================================
// 6. NoPE GQA Q4 KV Decode (symmetric group=16, EOSKV1/EOSKV2 layout)
// Grid: (numQHeads), Block: 128 (4 warps)
// =========================================================================
extern "C" __global__ void nope_gqa_decode_q4_f32(
    const float* __restrict__ q,          // [numQHeads, headDim]
    const unsigned char* __restrict__ kC, // [seqLen, numKV, headDim/2]
    const unsigned short* __restrict__ kS,// [seqLen, numKV, headDim/16]
    const unsigned char* __restrict__ vC, // [seqLen, numKV, headDim/2]
    const unsigned short* __restrict__ vS,// [seqLen, numKV, headDim/16]
    float* __restrict__ out,              // [numQHeads, headDim]
    int seqLen, int numQHeads, int numKV, int headDim, float scale)
{
    __shared__ float sScores[128];
    int h = blockIdx.x;
    int kvh = h / (numQHeads / numKV);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const float* qVec = q + (size_t)h * headDim;
    int codeRow = numKV * (headDim >> 1);
    int scaleRow = numKV * (headDim >> 4);
    int cHeadOff = kvh * (headDim >> 1);
    int sHeadOff = kvh * (headDim >> 4);

    // Online softmax per token tile of 128 using single-pass warp cooperation over headDim=128.
    float maxS = -1e30f;
    float sumE = 0.0f;
    float oAcc = 0.0f; // lane/tid handles dimension tid when headDim == 128
    int myDim = tid;
    int myByte = myDim >> 1;
    int myHigh = myDim & 1;
    int myGrp = myDim >> 4;

    for (int t0 = 0; t0 < seqLen; t0 += 128) {
        int lim = min(128, seqLen - t0);
        // Each warp computes dot(q, k[t]) for its assigned tokens.
        for (int ti = warp; ti < lim; ti += 4) {
            int t = t0 + ti;
            const unsigned char* kp = kC + (size_t)t * codeRow + cHeadOff;
            const unsigned short* ks = kS + (size_t)t * scaleRow + sHeadOff;
            float dot = 0.0f;
            for (int d = lane; d < headDim; d += 32) {
                unsigned char b = kp[d >> 1];
                int qn = (d & 1) ? ((int)(b >> 4) - 8) : ((int)(b & 0x0f) - 8);
                float kv = (float)qn * nh_half_to_f32(ks[d >> 4]);
                dot = fmaf(qVec[d], kv, dot);
            }
            dot = nh_warp_sum(dot) * scale;
            if (lane == 0) sScores[ti] = dot;
        }
        __syncthreads();
        if (myDim < headDim) {
            for (int ti = 0; ti < lim; ++ti) {
                float sc = sScores[ti];
                float newM = fmaxf(maxS, sc);
                float alpha = expf(maxS - newM);
                float p = expf(sc - newM);
                int t = t0 + ti;
                unsigned char vb = vC[(size_t)t * codeRow + cHeadOff + myByte];
                int vq = myHigh ? ((int)(vb >> 4) - 8) : ((int)(vb & 0x0f) - 8);
                float vv = (float)vq * nh_half_to_f32(vS[(size_t)t * scaleRow + sHeadOff + myGrp]);
                oAcc = fmaf(p, vv, oAcc * alpha);
                sumE = sumE * alpha + p;
                maxS = newM;
            }
        }
        __syncthreads();
    }
    if (myDim < headDim) {
        out[(size_t)h * headDim + myDim] = oAcc / sumE;
    }
}

// =========================================================================
// 7. Q4_0 GEMV & TQ3 Hadamard GEMV (block size 32)
// Grid: ((rows+3)/4), Block: 128 (4 warps, 1 warp per output row)
// =========================================================================
extern "C" __global__ void q4_0_gemv_f32(
    const unsigned char* __restrict__ codes,
    const unsigned short* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows, int cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int blocksPerRow = (cols + 31) >> 5;
    float acc = 0.0f;
    for (int b = 0; b < blocksPerRow; ++b) {
        int bi = r * blocksPerRow + b;
        float sc = nh_half_to_f32(scales[bi]);
        int col = b * 32 + lane;
        if (col < cols) {
            unsigned char byte = codes[bi * 16 + (lane >> 1)];
            int q = (lane & 1) ? ((int)(byte >> 4) - 8) : ((int)(byte & 0x0f) - 8);
            acc = fmaf((float)q * sc, x[col], acc);
        }
    }
    acc = nh_warp_sum(acc);
    if (lane == 0) out[r] = acc;
}

extern "C" __global__ void tq3_hadamard_gemv_f32(
    const unsigned char* __restrict__ codes,
    const unsigned short* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows, int cols, int hadamard)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int blocksPerRow = (cols + 31) >> 5;
    float acc = 0.0f;
    const float invSqrt32 = 0.17677669529663687f;

    for (int b = 0; b < blocksPerRow; ++b) {
        int col = b * 32 + lane;
        float xv = (col < cols) ? x[col] : 0.0f;
        if (hadamard) {
            #pragma unroll
            for (int h = 1; h < 32; h <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, xv, h);
                xv = (lane & h) ? (other - xv) : (xv + other);
            }
            xv *= invSqrt32;
        }
        int bi = r * blocksPerRow + b;
        float sc = nh_half_to_f32(scales[bi]);
        int elem = bi * 32 + lane;
        int bit = elem * 3;
        int v = 0;
        #pragma unroll
        for (int bp = 0; bp < 3; ++bp) {
            int biPos = bit + bp;
            v |= ((int)((codes[biPos >> 3] >> (biPos & 7)) & 1u)) << bp;
        }
        if (v & 4) v -= 8;
        acc = fmaf((float)v * sc, xv, acc);
    }
    acc = nh_warp_sum(acc);
    if (lane == 0) out[r] = acc;
}
`

type cudaDriver struct {
	init    func(uint32) int32
	device  func(*int32, int32) int32
	attr    func(*int32, int32, int32) int32
	name    func(*byte, int32, int32) int32
	retain  func(*uintptr, int32) int32
	release func(int32) int32
	push    func(uintptr) int32
	pop     func(*uintptr) int32
	alloc   func(*uint64, uintptr) int32
	free    func(uint64) int32
	htoD    func(uint64, unsafe.Pointer, uintptr) int32
	dtoH    func(unsafe.Pointer, uint64, uintptr) int32
	load    func(*uintptr, unsafe.Pointer) int32
	fn      func(*uintptr, uintptr, *byte) int32
	unload  func(uintptr) int32
	launch  func(uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, uintptr, *unsafe.Pointer, uintptr) int32
	sync    func() int32
	evCre   func(*uintptr, uint32) int32
	evDes   func(uintptr) int32
	evRec   func(uintptr, uintptr) int32
	evSync  func(uintptr) int32
	evElap  func(*float32, uintptr, uintptr) int32
}

type nvrtcAPI struct {
	create  func(*uintptr, *byte, *byte, int32, **byte, **byte) int32
	compile func(uintptr, int32, **byte) int32
	ptxSize func(uintptr, *uintptr) int32
	ptx     func(uintptr, *byte) int32
	logSize func(uintptr, *uintptr) int32
	log     func(uintptr, *byte) int32
	destroy func(*uintptr) int32
}

func checkCU(op string, rc int32) error {
	if rc != 0 {
		return fmt.Errorf("nemotronh cuda %s failed: %d", op, rc)
	}
	return nil
}

func compileNVRTC(srcText, name string, smMajor, smMinor int) ([]byte, error) {
	var lib uintptr
	var err error
	for _, path := range []string{
		"libnvrtc.so",
		"libnvrtc.so.13",
		"libnvrtc.so.12",
		"/usr/local/cuda-13.0/targets/x86_64-linux/lib/libnvrtc.so",
		"/usr/local/cuda/lib64/libnvrtc.so",
	} {
		lib, err = purego.Dlopen(path, purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err == nil {
			break
		}
	}
	if lib == 0 {
		return nil, fmt.Errorf("libnvrtc unavailable: %v", err)
	}
	defer purego.Dlclose(lib)
	var nv nvrtcAPI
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
		addr, e := purego.Dlsym(lib, s.n)
		if e != nil {
			return nil, fmt.Errorf("nvrtc missing %s: %v", s.n, e)
		}
		purego.RegisterFunc(s.p, addr)
	}
	src := append([]byte(srcText), 0)
	fname := append([]byte(name), 0)
	var prog uintptr
	if rc := nv.create(&prog, &src[0], &fname[0], 0, nil, nil); rc != 0 {
		return nil, fmt.Errorf("nvrtcCreateProgram: %d", rc)
	}
	defer nv.destroy(&prog)
	archStr := "--gpu-architecture=compute_" + strconv.Itoa(smMajor) + strconv.Itoa(smMinor)
	if smMajor >= 12 {
		archStr += "a"
	}
	arch := append([]byte(archStr), 0)
	opts := []*byte{&arch[0]}
	rc := nv.compile(prog, 1, &opts[0])
	if rc != 0 && smMajor >= 12 {
		fb := append([]byte("--gpu-architecture=compute_"+strconv.Itoa(smMajor)+strconv.Itoa(smMinor)), 0)
		optsFB := []*byte{&fb[0]}
		rc = nv.compile(prog, 1, &optsFB[0])
		runtime.KeepAlive(fb)
		runtime.KeepAlive(optsFB)
	}
	runtime.KeepAlive(src)
	runtime.KeepAlive(fname)
	runtime.KeepAlive(arch)
	runtime.KeepAlive(opts)
	if rc != 0 {
		var lsz uintptr
		_ = nv.logSize(prog, &lsz)
		buf := make([]byte, lsz)
		if lsz > 0 {
			_ = nv.log(prog, &buf[0])
		}
		return nil, fmt.Errorf("nvrtc compile (%d): %s", rc, string(buf))
	}
	var psz uintptr
	if rc := nv.ptxSize(prog, &psz); rc != 0 || psz == 0 {
		return nil, fmt.Errorf("nvrtcGetPTXSize: %d", rc)
	}
	ptx := make([]byte, psz)
	if rc := nv.ptx(prog, &ptx[0]); rc != 0 {
		return nil, fmt.Errorf("nvrtcGetPTX: %d", rc)
	}
	return ptx, nil
}

// CUDAEngine runs NemotronH / Cascade-3 kernels on NVIDIA GPUs via pure-Go NVRTC (zero cgo).
type CUDAEngine struct {
	mu         sync.Mutex
	d          cudaDriver
	lib        uintptr
	ctx        uintptr
	dev        int32
	mod        uintptr
	DeviceName string
	SMMajor    int
	SMMinor    int

	kRMSNormGated uintptr
	kStateUpdate  uintptr
	kSeqScan      uintptr
	kSSDPrep      uintptr
	kSSDGramCB    uintptr
	kSSDChunkSt   uintptr
	kSSDInterCh   uintptr
	kSSDOutput    uintptr
	kMoECompact   uintptr
	kMoEDenseDown uintptr
	kMoESparseDn  uintptr
	kNoPEGQAQ4    uintptr
	kQ4GEMV       uintptr
	kTQ3GEMV      uintptr
}

func NewCUDAEngine(device int) (*CUDAEngine, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var lib uintptr
	var err error
	for _, path := range []string{"libcuda.so.1", "libcuda.so"} {
		lib, err = purego.Dlopen(path, purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err == nil {
			break
		}
	}
	if lib == 0 {
		return nil, fmt.Errorf("libcuda unavailable: %v", err)
	}
	var d cudaDriver
	for _, s := range []struct {
		n string
		p any
	}{
		{"cuInit", &d.init},
		{"cuDeviceGet", &d.device},
		{"cuDeviceGetAttribute", &d.attr},
		{"cuDeviceGetName", &d.name},
		{"cuDevicePrimaryCtxRetain", &d.retain},
		{"cuDevicePrimaryCtxRelease_v2", &d.release},
		{"cuCtxPushCurrent_v2", &d.push},
		{"cuCtxPopCurrent_v2", &d.pop},
		{"cuMemAlloc_v2", &d.alloc},
		{"cuMemFree_v2", &d.free},
		{"cuMemcpyHtoD_v2", &d.htoD},
		{"cuMemcpyDtoH_v2", &d.dtoH},
		{"cuModuleLoadData", &d.load},
		{"cuModuleGetFunction", &d.fn},
		{"cuModuleUnload", &d.unload},
		{"cuLaunchKernel", &d.launch},
		{"cuCtxSynchronize", &d.sync},
		{"cuEventCreate", &d.evCre},
		{"cuEventDestroy_v2", &d.evDes},
		{"cuEventRecord", &d.evRec},
		{"cuEventSynchronize", &d.evSync},
		{"cuEventElapsedTime", &d.evElap},
	} {
		addr, e := purego.Dlsym(lib, s.n)
		if e != nil {
			_ = purego.Dlclose(lib)
			return nil, fmt.Errorf("libcuda missing %s: %v", s.n, e)
		}
		purego.RegisterFunc(s.p, addr)
	}
	if err := checkCU("cuInit", d.init(0)); err != nil {
		_ = purego.Dlclose(lib)
		return nil, err
	}
	var dev int32
	if err := checkCU("cuDeviceGet", d.device(&dev, int32(device))); err != nil {
		_ = purego.Dlclose(lib)
		return nil, err
	}
	var maj, min int32
	_ = d.attr(&maj, 75, dev) // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
	_ = d.attr(&min, 76, dev) // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
	var nameBuf [256]byte
	_ = d.name(&nameBuf[0], 256, dev)
	devName := string(nameBuf[:])
	for i, b := range nameBuf {
		if b == 0 {
			devName = string(nameBuf[:i])
			break
		}
	}
	var ctx uintptr
	if err := checkCU("cuDevicePrimaryCtxRetain", d.retain(&ctx, dev)); err != nil {
		_ = purego.Dlclose(lib)
		return nil, err
	}
	if err := checkCU("cuCtxPushCurrent", d.push(ctx)); err != nil {
		_ = d.release(dev)
		_ = purego.Dlclose(lib)
		return nil, err
	}
	var prev uintptr
	defer d.pop(&prev)

	ptx, err := compileNVRTC(nemotronhCUDASrc, "nemotronh_kernels.cu", int(maj), int(min))
	if err != nil {
		_ = d.release(dev)
		_ = purego.Dlclose(lib)
		return nil, err
	}
	ptxZ := append(ptx, 0)
	var mod uintptr
	if err := checkCU("cuModuleLoadData", d.load(&mod, unsafe.Pointer(&ptxZ[0]))); err != nil {
		_ = d.release(dev)
		_ = purego.Dlclose(lib)
		return nil, err
	}
	runtime.KeepAlive(ptxZ)

	e := &CUDAEngine{
		d:          d,
		lib:        lib,
		ctx:        ctx,
		dev:        dev,
		mod:        mod,
		DeviceName: devName,
		SMMajor:    int(maj),
		SMMinor:    int(min),
	}
	load := func(name string) (uintptr, error) {
		nz := append([]byte(name), 0)
		var fn uintptr
		err := checkCU("cuModuleGetFunction("+name+")", d.fn(&fn, mod, &nz[0]))
		runtime.KeepAlive(nz)
		return fn, err
	}
	var lerr error
	if e.kRMSNormGated, lerr = load("mamba_rmsnorm_gated_f32"); lerr != nil {
		e.Close()
		return nil, lerr
	}
	if e.kStateUpdate, lerr = load("mamba2_selective_state_update_f32"); lerr != nil {
		e.Close()
		return nil, lerr
	}
	if e.kSeqScan, lerr = load("mamba2_seq_scan_f32"); lerr != nil {
		e.Close()
		return nil, lerr
	}
	if e.kSSDPrep, lerr = load("mamba2_ssd_prep_f32"); lerr != nil {
		e.Close()
		return nil, lerr
	}
	if e.kSSDGramCB, lerr = load("mamba2_ssd_gram_cb_f32"); lerr != nil {
		e.Close()
		return nil, lerr
	}
	if e.kSSDChunkSt, lerr = load("mamba2_ssd_chunk_states_f32"); lerr != nil {
		e.Close()
		return nil, lerr
	}
	if e.kSSDInterCh, lerr = load("mamba2_ssd_inter_chunk_f32"); lerr != nil {
		e.Close()
		return nil, lerr
	}
	if e.kSSDOutput, lerr = load("mamba2_ssd_output_f32"); lerr != nil {
		e.Close()
		return nil, lerr
	}
	if e.kMoECompact, lerr = load("moe_relu2_compact_f32"); lerr != nil {
		e.Close()
		return nil, lerr
	}
	if e.kMoEDenseDown, lerr = load("moe_relu2_dense_down_f32"); lerr != nil {
		e.Close()
		return nil, lerr
	}
	if e.kMoESparseDn, lerr = load("moe_relu2_sparse_down_f32"); lerr != nil {
		e.Close()
		return nil, lerr
	}
	if e.kNoPEGQAQ4, lerr = load("nope_gqa_decode_q4_f32"); lerr != nil {
		e.Close()
		return nil, lerr
	}
	if e.kQ4GEMV, lerr = load("q4_0_gemv_f32"); lerr != nil {
		e.Close()
		return nil, lerr
	}
	if e.kTQ3GEMV, lerr = load("tq3_hadamard_gemv_f32"); lerr != nil {
		e.Close()
		return nil, lerr
	}
	return e, nil
}

func (e *CUDAEngine) Close() {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ctx != 0 {
		if e.d.push(e.ctx) == 0 {
			var prev uintptr
			if e.mod != 0 {
				_ = e.d.unload(e.mod)
				e.mod = 0
			}
			_ = e.d.pop(&prev)
		}
		_ = e.d.release(e.dev)
		e.ctx = 0
	}
	if e.lib != 0 {
		_ = purego.Dlclose(e.lib)
		e.lib = 0
	}
}

func (e *CUDAEngine) withCtx(fn func() error) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := checkCU("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
		return err
	}
	var prev uintptr
	defer e.d.pop(&prev)
	return fn()
}

func (e *CUDAEngine) alloc(bytes uintptr) (uint64, error) {
	var ptr uint64
	if bytes == 0 {
		bytes = 4
	}
	if err := checkCU("cuMemAlloc", e.d.alloc(&ptr, bytes)); err != nil {
		return 0, err
	}
	return ptr, nil
}

func (e *CUDAEngine) uploadF32(src []float32) (uint64, error) {
	ptr, err := e.alloc(uintptr(len(src)) * 4)
	if err != nil {
		return 0, err
	}
	if len(src) > 0 {
		if err := checkCU("cuMemcpyHtoD", e.d.htoD(ptr, unsafe.Pointer(&src[0]), uintptr(len(src))*4)); err != nil {
			_ = e.d.free(ptr)
			return 0, err
		}
		runtime.KeepAlive(src)
	}
	return ptr, nil
}

func (e *CUDAEngine) uploadBytes(src []byte) (uint64, error) {
	ptr, err := e.alloc(uintptr(len(src)))
	if err != nil {
		return 0, err
	}
	if len(src) > 0 {
		if err := checkCU("cuMemcpyHtoD", e.d.htoD(ptr, unsafe.Pointer(&src[0]), uintptr(len(src)))); err != nil {
			_ = e.d.free(ptr)
			return 0, err
		}
		runtime.KeepAlive(src)
	}
	return ptr, nil
}

func (e *CUDAEngine) downloadF32(ptr uint64, dst []float32) error {
	if len(dst) == 0 {
		return nil
	}
	err := checkCU("cuMemcpyDtoH", e.d.dtoH(unsafe.Pointer(&dst[0]), ptr, uintptr(len(dst))*4))
	runtime.KeepAlive(dst)
	return err
}

func (e *CUDAEngine) launch(fn uintptr, gx, gy, gz, bx, by, bz uint32, params ...unsafe.Pointer) error {
	var p *unsafe.Pointer
	if len(params) > 0 {
		p = &params[0]
	}
	err := checkCU("cuLaunchKernel", e.d.launch(fn, gx, gy, gz, bx, by, bz, 0, 0, p, 0))
	runtime.KeepAlive(params)
	return err
}

func (e *CUDAEngine) timeEvents(iters int, fn func() error) (float64, error) {
	// Warmup
	for i := 0; i < 3; i++ {
		if err := fn(); err != nil {
			return 0, err
		}
	}
	_ = e.d.sync()
	var s, ev uintptr
	_ = e.d.evCre(&s, 0)
	_ = e.d.evCre(&ev, 0)
	defer e.d.evDes(s)
	defer e.d.evDes(ev)
	_ = e.d.evRec(s, 0)
	for i := 0; i < iters; i++ {
		if err := fn(); err != nil {
			return 0, err
		}
	}
	_ = e.d.evRec(ev, 0)
	if err := checkCU("cuEventSynchronize", e.d.evSync(ev)); err != nil {
		return 0, err
	}
	var ms float32
	if err := checkCU("cuEventElapsedTime", e.d.evElap(&ms, s, ev)); err != nil {
		return 0, err
	}
	return float64(ms) / float64(iters), nil
}

// RunMambaRMSNormGated executes gated per-group RMSNorm on GPU.
func (e *CUDAEngine) RunMambaRMSNormGated(x, z, weight []float32, seqLen, interSize, groupSize int, eps float32) ([]float32, error) {
	out := make([]float32, len(x))
	err := e.withCtx(func() error {
		dx, err := e.uploadF32(x)
		if err != nil {
			return err
		}
		defer e.d.free(dx)
		var dz uint64
		hasZ := int32(0)
		if z != nil {
			dz, err = e.uploadF32(z)
			if err != nil {
				return err
			}
			defer e.d.free(dz)
			hasZ = 1
		}
		dw, err := e.uploadF32(weight)
		if err != nil {
			return err
		}
		defer e.d.free(dw)
		dout, err := e.alloc(uintptr(len(out)) * 4)
		if err != nil {
			return err
		}
		defer e.d.free(dout)
		i32, g32 := int32(interSize), int32(groupSize)
		if err := e.launch(e.kRMSNormGated, uint32(seqLen), uint32(interSize/groupSize), 1, 256, 1, 1,
			unsafe.Pointer(&dx), unsafe.Pointer(&dz), unsafe.Pointer(&dw), unsafe.Pointer(&dout),
			unsafe.Pointer(&i32), unsafe.Pointer(&g32), unsafe.Pointer(&eps), unsafe.Pointer(&hasZ)); err != nil {
			return err
		}
		if err := checkCU("cuCtxSynchronize", e.d.sync()); err != nil {
			return err
		}
		return e.downloadF32(dout, out)
	})
	return out, err
}

// RunMamba2Step executes single-step Mamba-2 selective_state_update on GPU.
func (e *CUDAEngine) RunMamba2Step(ssmState, x, B, C, dtRaw, dtBias, ALog, D []float32,
	numHeads, headDim, stateSize, nGroups int, dtMin, dtMax float32) ([]float32, []float32, error) {
	y := make([]float32, numHeads*headDim)
	outState := make([]float32, len(ssmState))
	err := e.withCtx(func() error {
		dS, err := e.uploadF32(ssmState)
		if err != nil {
			return err
		}
		defer e.d.free(dS)
		dX, _ := e.uploadF32(x)
		defer e.d.free(dX)
		dB, _ := e.uploadF32(B)
		defer e.d.free(dB)
		dC, _ := e.uploadF32(C)
		defer e.d.free(dC)
		dDT, _ := e.uploadF32(dtRaw)
		defer e.d.free(dDT)
		dDTB, _ := e.uploadF32(dtBias)
		defer e.d.free(dDTB)
		dA, _ := e.uploadF32(ALog)
		defer e.d.free(dA)
		dD, _ := e.uploadF32(D)
		defer e.d.free(dD)
		dY, _ := e.alloc(uintptr(len(y)) * 4)
		defer e.d.free(dY)
		nh, hd, ns, ng := int32(numHeads), int32(headDim), int32(stateSize), int32(nGroups)
		if err := e.launch(e.kStateUpdate, uint32(numHeads), uint32((headDim+3)/4), 1, 128, 1, 1,
			unsafe.Pointer(&dS), unsafe.Pointer(&dX), unsafe.Pointer(&dB), unsafe.Pointer(&dC),
			unsafe.Pointer(&dDT), unsafe.Pointer(&dDTB), unsafe.Pointer(&dA), unsafe.Pointer(&dD),
			unsafe.Pointer(&dY),
			unsafe.Pointer(&nh), unsafe.Pointer(&hd), unsafe.Pointer(&ns), unsafe.Pointer(&ng),
			unsafe.Pointer(&dtMin), unsafe.Pointer(&dtMax)); err != nil {
			return err
		}
		if err := checkCU("cuCtxSynchronize", e.d.sync()); err != nil {
			return err
		}
		if err := e.downloadF32(dY, y); err != nil {
			return err
		}
		return e.downloadF32(dS, outState)
	})
	return y, outState, err
}

// BenchMamba2SSDvsScan runs both chunk-128 SSD prefill and sequential scan on GPU,
// returning outputs, final states, and per-call kernel timings (ms).
func (e *CUDAEngine) BenchMamba2SSDvsScan(x, B, C, dtRaw, dtBias, ALog, D []float32,
	seqLen, numHeads, headDim, stateSize, nGroups, chunkSize int,
	dtMin, dtMax float32, iters int) (ssdY, ssdState, scanY, scanState []float32, ssdMS, scanMS float64, err error) {
	if chunkSize <= 0 {
		chunkSize = 128
	}
	nChunks := (seqLen + chunkSize - 1) / chunkSize
	inter := numHeads * headDim
	ssdY = make([]float32, seqLen*inter)
	scanY = make([]float32, seqLen*inter)
	ssdState = make([]float32, inter*stateSize)
	scanState = make([]float32, inter*stateSize)

	err = e.withCtx(func() error {
		dX, e1 := e.uploadF32(x)
		if e1 != nil {
			return e1
		}
		defer e.d.free(dX)
		dB, _ := e.uploadF32(B)
		defer e.d.free(dB)
		dC, _ := e.uploadF32(C)
		defer e.d.free(dC)
		dDT, _ := e.uploadF32(dtRaw)
		defer e.d.free(dDT)
		dDTB, _ := e.uploadF32(dtBias)
		defer e.d.free(dDTB)
		dA, _ := e.uploadF32(ALog)
		defer e.d.free(dA)
		dD, _ := e.uploadF32(D)
		defer e.d.free(dD)

		dYSSD, _ := e.alloc(uintptr(len(ssdY)) * 4)
		defer e.d.free(dYSSD)
		dYScan, _ := e.alloc(uintptr(len(scanY)) * 4)
		defer e.d.free(dYScan)
		dSSSD, _ := e.alloc(uintptr(len(ssdState)) * 4)
		defer e.d.free(dSSSD)
		dSScan, _ := e.alloc(uintptr(len(scanState)) * 4)
		defer e.d.free(dSScan)

		hc := nChunks * numHeads
		dDTPad, _ := e.alloc(uintptr(hc*chunkSize) * 4)
		defer e.d.free(dDTPad)
		dACum, _ := e.alloc(uintptr(hc*chunkSize) * 4)
		defer e.d.free(dACum)
		dSDO, _ := e.alloc(uintptr(hc*chunkSize) * 4)
		defer e.d.free(dSDO)
		dDS, _ := e.alloc(uintptr(hc*chunkSize) * 4)
		defer e.d.free(dDS)
		dCD, _ := e.alloc(uintptr(hc) * 4)
		defer e.d.free(dCD)
		dM, _ := e.alloc(uintptr(hc*chunkSize*chunkSize) * 4)
		defer e.d.free(dM)
		dLocS, _ := e.alloc(uintptr(hc*headDim*stateSize) * 4)
		defer e.d.free(dLocS)
		dStIn, _ := e.alloc(uintptr(hc*headDim*stateSize) * 4)
		defer e.d.free(dStIn)

		sl32, nh32, hd32, ns32, ng32, q32, nc32 := int32(seqLen), int32(numHeads), int32(headDim), int32(stateSize), int32(nGroups), int32(chunkSize), int32(nChunks)
		runSSD := func() error {
			if err := e.launch(e.kSSDPrep, uint32(nChunks), uint32(numHeads), 1, 128, 1, 1,
				unsafe.Pointer(&dDT), unsafe.Pointer(&dDTB), unsafe.Pointer(&dA),
				unsafe.Pointer(&dDTPad), unsafe.Pointer(&dACum), unsafe.Pointer(&dSDO),
				unsafe.Pointer(&dDS), unsafe.Pointer(&dCD),
				unsafe.Pointer(&sl32), unsafe.Pointer(&nh32), unsafe.Pointer(&q32),
				unsafe.Pointer(&dtMin), unsafe.Pointer(&dtMax)); err != nil {
				return err
			}
			gQ := uint32((chunkSize + 31) / 32)
			gD := uint32((headDim + 31) / 32)
			gN := uint32((stateSize + 31) / 32)
			if err := e.launch(e.kSSDGramCB, gQ, gQ, uint32(hc), 256, 1, 1,
				unsafe.Pointer(&dB), unsafe.Pointer(&dC), unsafe.Pointer(&dACum), unsafe.Pointer(&dM),
				unsafe.Pointer(&sl32), unsafe.Pointer(&nh32), unsafe.Pointer(&ng32),
				unsafe.Pointer(&ns32), unsafe.Pointer(&q32)); err != nil {
				return err
			}
			if err := e.launch(e.kSSDChunkSt, gN, gD, uint32(hc), 256, 1, 1,
				unsafe.Pointer(&dX), unsafe.Pointer(&dB), unsafe.Pointer(&dDTPad), unsafe.Pointer(&dDS),
				unsafe.Pointer(&dLocS),
				unsafe.Pointer(&sl32), unsafe.Pointer(&nh32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&ng32), unsafe.Pointer(&ns32), unsafe.Pointer(&q32)); err != nil {
				return err
			}
			if err := e.launch(e.kSSDInterCh, uint32(numHeads), uint32((headDim*stateSize+255)/256), 1, 256, 1, 1,
				unsafe.Pointer(&dLocS), unsafe.Pointer(&dCD), unsafe.Pointer(&dStIn), unsafe.Pointer(&dSSSD),
				unsafe.Pointer(&nc32), unsafe.Pointer(&nh32), unsafe.Pointer(&hd32), unsafe.Pointer(&ns32)); err != nil {
				return err
			}
			return e.launch(e.kSSDOutput, gD, gQ, uint32(hc), 256, 1, 1,
				unsafe.Pointer(&dM), unsafe.Pointer(&dX), unsafe.Pointer(&dC), unsafe.Pointer(&dStIn),
				unsafe.Pointer(&dDTPad), unsafe.Pointer(&dSDO), unsafe.Pointer(&dD), unsafe.Pointer(&dYSSD),
				unsafe.Pointer(&sl32), unsafe.Pointer(&nh32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&ng32), unsafe.Pointer(&ns32), unsafe.Pointer(&q32))
		}
		runScan := func() error {
			return e.launch(e.kSeqScan, uint32(numHeads), uint32((headDim+3)/4), 1, 128, 1, 1,
				unsafe.Pointer(&dX), unsafe.Pointer(&dB), unsafe.Pointer(&dC),
				unsafe.Pointer(&dDT), unsafe.Pointer(&dDTB), unsafe.Pointer(&dA), unsafe.Pointer(&dD),
				unsafe.Pointer(&dSScan), unsafe.Pointer(&dYScan),
				unsafe.Pointer(&sl32), unsafe.Pointer(&nh32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&ns32), unsafe.Pointer(&ng32),
				unsafe.Pointer(&dtMin), unsafe.Pointer(&dtMax))
		}
		if iters <= 0 {
			iters = 10
		}
		if ssdMS, err = e.timeEvents(iters, runSSD); err != nil {
			return err
		}
		if scanMS, err = e.timeEvents(iters, runScan); err != nil {
			return err
		}
		if err := e.downloadF32(dYSSD, ssdY); err != nil {
			return err
		}
		if err := e.downloadF32(dSSSD, ssdState); err != nil {
			return err
		}
		if err := e.downloadF32(dYScan, scanY); err != nil {
			return err
		}
		return e.downloadF32(dSScan, scanState)
	})
	return
}

// BenchMoESparseReLU2 benchmarks fused ReLU^2 activation-sparse down_proj vs dense
// across `topk` routed experts using column-major W_down_T[topk, inter, hidden].
func (e *CUDAEngine) BenchMoESparseReLU2(upOut, wDownT, weights []float32,
	hidden, inter, topk, iters int) (sparseOut, denseOut []float32, sparseMS, denseMS float64, err error) {
	sparseOut = make([]float32, topk*hidden)
	denseOut = make([]float32, topk*hidden)
	err = e.withCtx(func() error {
		dUp, e1 := e.uploadF32(upOut)
		if e1 != nil {
			return e1
		}
		defer e.d.free(dUp)
		dW, e2 := e.uploadF32(wDownT)
		if e2 != nil {
			return e2
		}
		defer e.d.free(dW)
		dWt, _ := e.uploadF32(weights)
		defer e.d.free(dWt)
		dOutS, _ := e.alloc(uintptr(len(sparseOut)) * 4)
		defer e.d.free(dOutS)
		dOutD, _ := e.alloc(uintptr(len(denseOut)) * 4)
		defer e.d.free(dOutD)
		dIdx, _ := e.alloc(uintptr(topk*inter) * 4)
		defer e.d.free(dIdx)
		dVal, _ := e.alloc(uintptr(topk*inter) * 4)
		defer e.d.free(dVal)
		dCnt, _ := e.alloc(uintptr(topk) * 4)
		defer e.d.free(dCnt)

		h32, i32 := int32(hidden), int32(inter)
		gx := uint32((hidden + 255) / 256)
		runDense := func() error {
			return e.launch(e.kMoEDenseDown, gx, uint32(topk), 1, 256, 1, 1,
				unsafe.Pointer(&dUp), unsafe.Pointer(&dW), unsafe.Pointer(&dWt), unsafe.Pointer(&dOutD),
				unsafe.Pointer(&h32), unsafe.Pointer(&i32))
		}
		runSparse := func() error {
			if err := e.launch(e.kMoECompact, uint32(topk), 1, 1, 256, 1, 1,
				unsafe.Pointer(&dUp), unsafe.Pointer(&dIdx), unsafe.Pointer(&dVal), unsafe.Pointer(&dCnt),
				unsafe.Pointer(&i32)); err != nil {
				return err
			}
			return e.launch(e.kMoESparseDn, gx, uint32(topk), 1, 256, 1, 1,
				unsafe.Pointer(&dIdx), unsafe.Pointer(&dVal), unsafe.Pointer(&dCnt),
				unsafe.Pointer(&dW), unsafe.Pointer(&dWt), unsafe.Pointer(&dOutS),
				unsafe.Pointer(&h32), unsafe.Pointer(&i32))
		}
		if iters <= 0 {
			iters = 20
		}
		if denseMS, err = e.timeEvents(iters, runDense); err != nil {
			return err
		}
		if sparseMS, err = e.timeEvents(iters, runSparse); err != nil {
			return err
		}
		if err := e.downloadF32(dOutD, denseOut); err != nil {
			return err
		}
		return e.downloadF32(dOutS, sparseOut)
	})
	return
}

// RunNoPEGQADecodeQ4 executes single-token NoPE GQA decode over a Q4 KV cache.
func (e *CUDAEngine) RunNoPEGQADecodeQ4(q []float32, cache *AttnLayerKVCache, numQHeads int) ([]float32, error) {
	out := make([]float32, numQHeads*cache.HeadDim)
	scale := float32(1.0 / math.Sqrt(float64(cache.HeadDim)))
	kSB := u16SliceToBytes(cache.KScales)
	vSB := u16SliceToBytes(cache.VScales)
	err := e.withCtx(func() error {
		dq, _ := e.uploadF32(q)
		defer e.d.free(dq)
		dkc, _ := e.uploadBytes(cache.KCodes)
		defer e.d.free(dkc)
		dks, _ := e.uploadBytes(kSB)
		defer e.d.free(dks)
		dvc, _ := e.uploadBytes(cache.VCodes)
		defer e.d.free(dvc)
		dvs, _ := e.uploadBytes(vSB)
		defer e.d.free(dvs)
		dout, _ := e.alloc(uintptr(len(out)) * 4)
		defer e.d.free(dout)
		sl, nq, nk, hd := int32(cache.SeqLen), int32(numQHeads), int32(cache.NumKV), int32(cache.HeadDim)
		if err := e.launch(e.kNoPEGQAQ4, uint32(numQHeads), 1, 1, 128, 1, 1,
			unsafe.Pointer(&dq), unsafe.Pointer(&dkc), unsafe.Pointer(&dks),
			unsafe.Pointer(&dvc), unsafe.Pointer(&dvs), unsafe.Pointer(&dout),
			unsafe.Pointer(&sl), unsafe.Pointer(&nq), unsafe.Pointer(&nk), unsafe.Pointer(&hd),
			unsafe.Pointer(&scale)); err != nil {
			return err
		}
		if err := checkCU("cuCtxSynchronize", e.d.sync()); err != nil {
			return err
		}
		return e.downloadF32(dout, out)
	})
	return out, err
}

// RunQ4GEMV executes Q4_0 matrix-vector multiply on GPU.
func (e *CUDAEngine) RunQ4GEMV(m Q4Matrix, x []float32) ([]float32, error) {
	out := make([]float32, m.Rows)
	sBytes := u16SliceToBytes(m.Scales)
	err := e.withCtx(func() error {
		dc, _ := e.uploadBytes(m.Codes)
		defer e.d.free(dc)
		ds, _ := e.uploadBytes(sBytes)
		defer e.d.free(ds)
		dx, _ := e.uploadF32(x)
		defer e.d.free(dx)
		dout, _ := e.alloc(uintptr(len(out)) * 4)
		defer e.d.free(dout)
		r32, c32 := int32(m.Rows), int32(m.Cols)
		if err := e.launch(e.kQ4GEMV, uint32((m.Rows+3)/4), 1, 1, 128, 1, 1,
			unsafe.Pointer(&dc), unsafe.Pointer(&ds), unsafe.Pointer(&dx), unsafe.Pointer(&dout),
			unsafe.Pointer(&r32), unsafe.Pointer(&c32)); err != nil {
			return err
		}
		if err := checkCU("cuCtxSynchronize", e.d.sync()); err != nil {
			return err
		}
		return e.downloadF32(dout, out)
	})
	return out, err
}

// RunTQ3GEMV executes TQ3 (with optional FWHT Hadamard) matrix-vector multiply on GPU.
func (e *CUDAEngine) RunTQ3GEMV(m TQ3Matrix, x []float32) ([]float32, error) {
	out := make([]float32, m.Rows)
	sBytes := u16SliceToBytes(m.Scales)
	var had int32
	if m.Hadamard {
		had = 1
	}
	err := e.withCtx(func() error {
		dc, _ := e.uploadBytes(m.Codes)
		defer e.d.free(dc)
		ds, _ := e.uploadBytes(sBytes)
		defer e.d.free(ds)
		dx, _ := e.uploadF32(x)
		defer e.d.free(dx)
		dout, _ := e.alloc(uintptr(len(out)) * 4)
		defer e.d.free(dout)
		r32, c32 := int32(m.Rows), int32(m.Cols)
		if err := e.launch(e.kTQ3GEMV, uint32((m.Rows+3)/4), 1, 1, 128, 1, 1,
			unsafe.Pointer(&dc), unsafe.Pointer(&ds), unsafe.Pointer(&dx), unsafe.Pointer(&dout),
			unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&had)); err != nil {
			return err
		}
		if err := checkCU("cuCtxSynchronize", e.d.sync()); err != nil {
			return err
		}
		return e.downloadF32(dout, out)
	})
	return out, err
}
