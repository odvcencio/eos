//go:build linux && (amd64 || arm64)

package nemotronh

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
)

// ResidentCUDAOptions configures the zero-CGo Cascade-3 CUDA engine for <= 16 GB consumer GPUs.
type ResidentCUDAOptions struct {
	Device        int
	VRAMCapGiB    float64 // 0 uses live free VRAM minus 1.0 GiB safety headroom
	HostRAMCapGiB float64 // max host RAM for cold-expert LRU cache (default 4.0; disk-backed via ReadAt when exceeded)
	MaxCtx        int
	KVBits        int    // 4 (default, Q4 group=16) or 16 (FP16)
	ExpertQuant   string // "mlx4" (exact 4-bit + hot-expert LRU cache) or "tq3" (100% resident 3-bit Hadamard)
	TQ3Cache      string // optional cache file path for packed TQ3 experts
	SlotsCap      int    // optional override for LRU expert slots per layer (used in tests)
}

// ResidentCUDAStats summarizes memory usage and expert-cache behavior.
type ResidentCUDAStats struct {
	DeviceName         string  `json:"device_name"`
	VRAMUsedMiB        float64 `json:"vram_used_mib"`
	VRAMBudgetMiB      float64 `json:"vram_budget_mib"`
	ExpertQuant        string  `json:"expert_quant"`
	KVBits             int     `json:"kv_bits"`
	MaxCtx             int     `json:"max_ctx"`
	SlotsPerLayer      int     `json:"slots_per_layer"`
	TotalExperts       int     `json:"total_experts"`
	ExpertsAllResident bool    `json:"experts_all_resident"`
	DiskBackedLRU      bool    `json:"disk_backed_lru,omitempty"`
	ExpertCacheHits    int64   `json:"expert_cache_hits"`
	ExpertCacheMisses  int64   `json:"expert_cache_misses"`
	ExpertHitRate      float64 `json:"expert_hit_rate"`
	LoadMS             float64 `json:"load_ms"`
}

const residentCUDASrc = `
extern "C" {

__device__ __forceinline__ float nh_bf16_to_f32(unsigned short u) {
    return __uint_as_float(((unsigned int)u) << 16);
}

__device__ __forceinline__ float nh_half_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int exp  = (unsigned int)((h >> 10) & 31u);
    unsigned int frac = (unsigned int)(h & 1023u);
    unsigned int bits;
    if (exp == 0u) {
        if (frac == 0u) bits = sign;
        else {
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

__device__ __forceinline__ unsigned short nh_f32_to_half(float f) {
    unsigned int bits = __float_as_uint(f);
    unsigned short sign = (unsigned short)((bits >> 16) & 0x8000u);
    int exp = (int)((bits >> 23) & 0xffu) - 127 + 15;
    unsigned int mant = bits & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x800000u;
        unsigned int shift = (unsigned int)(14 - exp);
        unsigned int half = mant >> shift;
        unsigned int rem = mant & ((1u << shift) - 1u);
        unsigned int mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half & 1u))) half++;
        return (unsigned short)(sign | half);
    }
    if (exp >= 31) {
        if ((bits & 0x7f800000u) == 0x7f800000u) return (unsigned short)(sign | (mant ? 0x7e00u : 0x7c00u));
        return (unsigned short)(sign | 0x7c00u);
    }
    mant += 0x1000u;
    if (mant & 0x800000u) {
        mant = 0;
        exp++;
        if (exp >= 31) return (unsigned short)(sign | 0x7c00u);
    }
    return (unsigned short)(sign | ((unsigned int)exp << 10) | (mant >> 13));
}

__device__ __forceinline__ float nh_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float nh_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

__device__ __forceinline__ float nh_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float nh_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float nh_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// 1) RMSNorm (1 block, 256 threads)
__global__ void nh_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n, float eps)
{
    __shared__ float sWarp[8];
    __shared__ float sInv;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        sum = fmaf(v, v, sum);
    }
    sum = nh_warp_sum(sum);
    if (lane == 0) sWarp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float v = (lane < nw) ? sWarp[lane] : 0.0f;
        v = nh_warp_sum(v);
        if (lane == 0) sInv = rsqrtf(v / (float)n + eps);
    }
    __syncthreads();
    float inv = sInv;
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = x[i] * inv * w[i];
    }
}

__global__ void nh_rmsnorm_batch(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n, int batch, float eps)
{
    int b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float sWarp[8];
    __shared__ float sInv;
    const float* xb = x + (size_t)b * n;
    float* ob = out + (size_t)b * n;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = xb[i];
        sum = fmaf(v, v, sum);
    }
    sum = nh_warp_sum(sum);
    if (lane == 0) sWarp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float v = (lane < nw) ? sWarp[lane] : 0.0f;
        v = nh_warp_sum(v);
        if (lane == 0) sInv = rsqrtf(v / (float)n + eps);
    }
    __syncthreads();
    float inv = sInv;
    for (int i = tid; i < n; i += blockDim.x) ob[i] = xb[i] * inv * w[i];
}

__device__ __forceinline__ float nh_mlx4_dot_row(
    const unsigned int* __restrict__ wRow,
    const unsigned short* __restrict__ sRow,
    const unsigned short* __restrict__ bRow,
    const float* __restrict__ x,
    int cols, int gs, int lane, int sparseX)
{
    float acc = 0.0f;
    if (gs == 64 && (cols & 63) == 0) {
        int groups = cols >> 6;
        for (int g = lane >> 3; g < groups; g += 4) {
            int wi = g * 8 + (lane & 7);
            int col = wi << 3;
            float4 x0 = *reinterpret_cast<const float4*>(x + col);
            float4 x1 = *reinterpret_cast<const float4*>(x + col + 4);
            float xSum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            if (sparseX && xSum == 0.0f) continue;
            unsigned int word = wRow[wi];
            float sc = nh_bf16_to_f32(sRow[g]);
            float bi = nh_bf16_to_f32(bRow[g]);
            float qSum = 0.0f;
            if (!sparseX || x0.x != 0.0f) qSum = fmaf((float)((word >>  0) & 0xfu), x0.x, qSum);
            if (!sparseX || x0.y != 0.0f) qSum = fmaf((float)((word >>  4) & 0xfu), x0.y, qSum);
            if (!sparseX || x0.z != 0.0f) qSum = fmaf((float)((word >>  8) & 0xfu), x0.z, qSum);
            if (!sparseX || x0.w != 0.0f) qSum = fmaf((float)((word >> 12) & 0xfu), x0.w, qSum);
            if (!sparseX || x1.x != 0.0f) qSum = fmaf((float)((word >> 16) & 0xfu), x1.x, qSum);
            if (!sparseX || x1.y != 0.0f) qSum = fmaf((float)((word >> 20) & 0xfu), x1.y, qSum);
            if (!sparseX || x1.z != 0.0f) qSum = fmaf((float)((word >> 24) & 0xfu), x1.z, qSum);
            if (!sparseX || x1.w != 0.0f) qSum = fmaf((float)((word >> 28) & 0xfu), x1.w, qSum);
            acc = fmaf(qSum, sc, fmaf(xSum, bi, acc));
        }
        return nh_warp_sum(acc);
    }
    int words = cols >> 3;
    for (int wi = lane; wi < words; wi += 32) {
        int col = wi << 3;
        float xSum = 0.0f, qSum = 0.0f;
        for (int j = 0; j < 8; ++j) xSum += x[col + j];
        if (sparseX && xSum == 0.0f) continue;
        unsigned int word = wRow[wi];
        int g = col / gs;
        float sc = nh_bf16_to_f32(sRow[g]);
        float bi = nh_bf16_to_f32(bRow[g]);
        for (int j = 0; j < 8; ++j) {
            float xv = x[col + j];
            if (!sparseX || xv != 0.0f) qSum = fmaf((float)((word >> (j << 2)) & 0xfu), xv, qSum);
        }
        acc = fmaf(qSum, sc, fmaf(xSum, bi, acc));
    }
    return nh_warp_sum(acc);
}

// 2) MLX4 affine GEMV: 4 rows/block (1 warp/row). flags: bit0=relu2, bit1=add, bit2=sparse_x.
__global__ void nh_mlx4_gemv(
    const unsigned int* __restrict__ w,
    const unsigned short* __restrict__ scales,
    const unsigned short* __restrict__ biases,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows, int cols, int gs, int flags)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int wordsPerRow = cols >> 3;
    int groupsPerRow = cols / gs;
    float v = nh_mlx4_dot_row(
        w + (size_t)r * wordsPerRow,
        scales + (size_t)r * groupsPerRow,
        biases + (size_t)r * groupsPerRow,
        x, cols, gs, lane, (flags & 4) != 0);
    if (lane == 0) {
        if (flags & 1) v = (v > 0.0f) ? (v * v) : 0.0f;
        if (flags & 2) out[r] += v;
        else out[r] = v;
    }
}

// 2b) Batched MLX4 GEMM (16-token register tile, loads each weight word ONCE per 16 tokens).
__global__ void nh_mlx4_gemm_batch(
    const unsigned int* __restrict__ w,
    const unsigned short* __restrict__ scales,
    const unsigned short* __restrict__ biases,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows, int cols, int gs, int batch, int flags)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int bStart = blockIdx.y * 16;
    int bCount = batch - bStart;
    if (bCount > 16) bCount = 16;
    if (bCount <= 0) return;

    int wordsPerRow = cols >> 3;
    int groupsPerRow = cols / gs;
    const unsigned int* wRow = w + (size_t)r * wordsPerRow;
    const unsigned short* sRow = scales + (size_t)r * groupsPerRow;
    const unsigned short* bRow = biases + (size_t)r * groupsPerRow;

    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

    if (gs == 64 && (cols & 63) == 0) {
        int groups = cols >> 6;
        for (int g = lane >> 3; g < groups; g += 4) {
            int wi = g * 8 + (lane & 7);
            unsigned int word = wRow[wi];
            int col = wi << 3;
            float sc = nh_bf16_to_f32(sRow[g]);
            float bi = nh_bf16_to_f32(bRow[g]);
            float q0 = (float)((word >>  0) & 0xfu);
            float q1 = (float)((word >>  4) & 0xfu);
            float q2 = (float)((word >>  8) & 0xfu);
            float q3 = (float)((word >> 12) & 0xfu);
            float q4 = (float)((word >> 16) & 0xfu);
            float q5 = (float)((word >> 20) & 0xfu);
            float q6 = (float)((word >> 24) & 0xfu);
            float q7 = (float)((word >> 28) & 0xfu);
            for (int t = 0; t < bCount; ++t) {
                const float* xt = x + (size_t)(bStart + t) * cols + col;
                float4 x0 = *reinterpret_cast<const float4*>(xt);
                float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
                float qSum = fmaf(q0, x0.x, fmaf(q1, x0.y, fmaf(q2, x0.z, fmaf(q3, x0.w,
                             fmaf(q4, x1.x, fmaf(q5, x1.y, fmaf(q6, x1.z, q7 * x1.w)))))));
                float xSum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
                acc[t] = fmaf(qSum, sc, fmaf(xSum, bi, acc[t]));
            }
        }
    } else {
        for (int wi = lane; wi < wordsPerRow; wi += 32) {
            unsigned int word = wRow[wi];
            int col = wi << 3;
            int g = col / gs;
            float sc = nh_bf16_to_f32(sRow[g]);
            float bi = nh_bf16_to_f32(bRow[g]);
            for (int t = 0; t < bCount; ++t) {
                const float* xt = x + (size_t)(bStart + t) * cols + col;
                float qSum = 0.0f, xSum = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    float xv = xt[j];
                    qSum = fmaf((float)((word >> (j << 2)) & 0xfu), xv, qSum);
                    xSum += xv;
                }
                acc[t] = fmaf(qSum, sc, fmaf(xSum, bi, acc[t]));
            }
        }
    }
    for (int t = 0; t < bCount; ++t) {
        float v = nh_warp_sum(acc[t]);
        if (lane == 0) {
            if (flags & 1) v = (v > 0.0f) ? (v * v) : 0.0f;
            size_t idx = (size_t)(bStart + t) * rows + r;
            if (flags & 2) out[idx] += v;
            else out[idx] = v;
        }
    }
}

// 3) Causal depthwise conv1d + bias + SiLU (single & batch).
__global__ void nh_conv1d_batch_silu(
    float* __restrict__ convState,
    const float* __restrict__ inProjB,
    const float* __restrict__ convW,
    const float* __restrict__ convB,
    float* __restrict__ outB,
    int convDim, int kSize, int inProjOff, int inProjStride, int batch)
{
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= convDim) return;
    float* st = convState + (size_t)ch * kSize;
    const float* wt = convW + (size_t)ch * kSize;
    float bias = convB[ch];
    float sBuf[8], wBuf[8];
    for (int k = 0; k < kSize; ++k) { sBuf[k] = st[k]; wBuf[k] = wt[k]; }
    for (int b = 0; b < batch; ++b) {
        float acc = bias;
        for (int k = 0; k < kSize - 1; ++k) {
            float sv = sBuf[k + 1];
            sBuf[k] = sv;
            acc = fmaf(sv, wBuf[k], acc);
        }
        float cur = inProjB[(size_t)b * inProjStride + inProjOff + ch];
        sBuf[kSize - 1] = cur;
        acc = fmaf(cur, wBuf[kSize - 1], acc);
        outB[(size_t)b * convDim + ch] = nh_silu(acc);
    }
    for (int k = 0; k < kSize; ++k) st[k] = sBuf[k];
}

// 4) Mamba-2 selective state scan keeping ssmState[128] in registers s0..s3 across batch.
__global__ void nh_mamba2_batch_f32(
    float* __restrict__ ssmState,
    const float* __restrict__ convOutB,
    const float* __restrict__ inProjB,
    const float* __restrict__ dtBias,
    const float* __restrict__ aLog,
    const float* __restrict__ D,
    float* __restrict__ outYB,
    int numHeads, int headDim, int stateSize, int nGroups,
    int inter, int convDim, int inProjStride, int batch, float dtMin, float dtMax)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x;
    int d = blockIdx.y * 4 + warp;
    if (h >= numHeads || d >= headDim) return;
    float A = -expf(aLog[h]);
    float dtB = dtBias[h];
    float dSkip = D[h];
    int g = h / (numHeads / nGroups);
    float* sRow = ssmState + (size_t)(h * headDim + d) * stateSize;
    if (stateSize <= 128) {
        float s0 = (lane + 0  < stateSize) ? sRow[lane + 0]  : 0.0f;
        float s1 = (lane + 32 < stateSize) ? sRow[lane + 32] : 0.0f;
        float s2 = (lane + 64 < stateSize) ? sRow[lane + 64] : 0.0f;
        float s3 = (lane + 96 < stateSize) ? sRow[lane + 96] : 0.0f;
        for (int b = 0; b < batch; ++b) {
            const float* ip = inProjB + (size_t)b * inProjStride;
            const float* co = convOutB + (size_t)b * convDim;
            float dt = nh_softplus(ip[inter + convDim + h] + dtB);
            if (dt < dtMin) dt = dtMin;
            if (dt > dtMax) dt = dtMax;
            float dA = expf(dt * A);
            float xv = co[h * headDim + d];
            float dtx = dt * xv;
            const float* Bp = co + inter + g * stateSize;
            const float* Cp = co + inter + nGroups * stateSize + g * stateSize;
            float yDot = 0.0f;
            if (lane + 0  < stateSize) { s0 = fmaf(s0, dA, dtx * Bp[lane + 0]);  yDot = fmaf(s0, Cp[lane + 0],  yDot); }
            if (lane + 32 < stateSize) { s1 = fmaf(s1, dA, dtx * Bp[lane + 32]); yDot = fmaf(s1, Cp[lane + 32], yDot); }
            if (lane + 64 < stateSize) { s2 = fmaf(s2, dA, dtx * Bp[lane + 64]); yDot = fmaf(s2, Cp[lane + 64], yDot); }
            if (lane + 96 < stateSize) { s3 = fmaf(s3, dA, dtx * Bp[lane + 96]); yDot = fmaf(s3, Cp[lane + 96], yDot); }
            yDot = nh_warp_sum(yDot);
            if (lane == 0) outYB[(size_t)b * inter + h * headDim + d] = fmaf(dSkip, xv, yDot);
        }
        if (lane + 0  < stateSize) sRow[lane + 0]  = s0;
        if (lane + 32 < stateSize) sRow[lane + 32] = s1;
        if (lane + 64 < stateSize) sRow[lane + 64] = s2;
        if (lane + 96 < stateSize) sRow[lane + 96] = s3;
        return;
    }
    for (int b = 0; b < batch; ++b) {
        const float* ip = inProjB + (size_t)b * inProjStride;
        const float* co = convOutB + (size_t)b * convDim;
        float dt = nh_softplus(ip[inter + convDim + h] + dtB);
        if (dt < dtMin) dt = dtMin;
        if (dt > dtMax) dt = dtMax;
        float dA = expf(dt * A);
        float xv = co[h * headDim + d];
        const float* Bp = co + inter + g * stateSize;
        const float* Cp = co + inter + nGroups * stateSize + g * stateSize;
        float yDot = 0.0f;
        for (int n = lane; n < stateSize; n += 32) {
            float s = sRow[n] * dA + dt * Bp[n] * xv;
            sRow[n] = s;
            yDot = fmaf(s, Cp[n], yDot);
        }
        yDot = nh_warp_sum(yDot);
        if (lane == 0) outYB[(size_t)b * inter + h * headDim + d] = fmaf(dSkip, xv, yDot);
    }
}

// 5) MambaRMSNormGated (norm_before_gate=false): grid (nGroups, batch), block 256.
__global__ void nh_mamba_rmsnorm_gated_batch(
    const float* __restrict__ yB,
    const float* __restrict__ inProjB,
    const float* __restrict__ w,
    float* __restrict__ outB,
    int inter, int groupSize, int inProjStride, int batch, float eps)
{
    int g = blockIdx.x;
    int b = blockIdx.y;
    if (b >= batch) return;
    __shared__ float sWarp[8];
    __shared__ float sInv;
    int base = g * groupSize;
    const float* yb = yB + (size_t)b * inter + base;
    const float* zb = inProjB + (size_t)b * inProjStride + base;
    float* ob = outB + (size_t)b * inter + base;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float sum = 0.0f;
    for (int i = tid; i < groupSize; i += blockDim.x) {
        float v = yb[i] * nh_silu(zb[i]);
        sum = fmaf(v, v, sum);
    }
    sum = nh_warp_sum(sum);
    if (lane == 0) sWarp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float v = (lane < nw) ? sWarp[lane] : 0.0f;
        v = nh_warp_sum(v);
        if (lane == 0) sInv = rsqrtf(v / (float)groupSize + eps);
    }
    __syncthreads();
    float inv = sInv;
    for (int i = tid; i < groupSize; i += blockDim.x) {
        float v = yb[i] * nh_silu(zb[i]);
        ob[i] = v * inv * w[base + i];
    }
}

// 6) Coalesced Sigmoid Top-K router: grid (1), block 256 (8 warps).
__global__ void nh_router_topk_f32(
    const unsigned short* __restrict__ gateWBF16,
    const float* __restrict__ eBias,
    const float* __restrict__ xNorm,
    int* __restrict__ topIdx,
    float* __restrict__ topW,
    int numExperts, int hidden, int topK, int normTopk, float routedScale)
{
    __shared__ float sScore[256];
    __shared__ float sChoice[256];
    __shared__ float sRedV[256];
    __shared__ int   sRedI[256];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nWarps = blockDim.x >> 5;
    for (int e = warp; e < numExperts; e += nWarps) {
        const unsigned short* row = gateWBF16 + (size_t)e * hidden;
        float acc = 0.0f;
        for (int c = lane; c < hidden; c += 32) acc = fmaf(nh_bf16_to_f32(row[c]), xNorm[c], acc);
        acc = nh_warp_sum(acc);
        if (lane == 0) {
            float sc = nh_sigmoid(acc);
            sScore[e] = sc;
            sChoice[e] = sc + eBias[e];
        }
    }
    __syncthreads();
    float wSum = 0.0f;
    for (int k = 0; k < topK; ++k) {
        float bv = (tid < numExperts) ? sChoice[tid] : -1e30f;
        int bi = (tid < numExperts) ? tid : 0;
        sRedV[tid] = bv;
        sRedI[tid] = bi;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float ov = sRedV[tid + stride];
                int oi = sRedI[tid + stride];
                if (ov > sRedV[tid] || (ov == sRedV[tid] && oi < sRedI[tid])) {
                    sRedV[tid] = ov;
                    sRedI[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int picked = sRedI[0];
            float pw = sScore[picked];
            topIdx[k] = picked;
            topW[k] = pw;
            wSum += pw;
            sChoice[picked] = -1e30f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float scale = routedScale;
        if (normTopk) scale /= (wSum + 1e-20f);
        for (int k = 0; k < topK; ++k) topW[k] *= scale;
    }
}

// 7) Single-expert MLX4 fc1 + ReLU^2 (takes direct expert slab base ptrs -> works identically for resident & LRU cache!).
// Grid: ((inter+3)/4), block 128.
__global__ void nh_mlx4_single_fc1_relu2(
    const unsigned int* __restrict__ w,
    const unsigned short* __restrict__ scales,
    const unsigned short* __restrict__ biases,
    const float* __restrict__ xNorm,
    float* __restrict__ actOut,
    int inter, int hidden, int gs)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= inter) return;
    int wordsPerRow = hidden >> 3;
    int groupsPerRow = hidden / gs;
    float v = nh_mlx4_dot_row(
        w + (size_t)r * wordsPerRow,
        scales + (size_t)r * groupsPerRow,
        biases + (size_t)r * groupsPerRow,
        xNorm, hidden, gs, lane, 0);
    if (lane == 0) actOut[r] = (v > 0.0f) ? (v * v) : 0.0f;
}

// 7b) Single-expert MLX4 fc2 sparse ReLU^2 + weighted accumulate into out[r].
__global__ void nh_mlx4_single_fc2_sparse_accum(
    const unsigned int* __restrict__ w,
    const unsigned short* __restrict__ scales,
    const unsigned short* __restrict__ biases,
    const float* __restrict__ act,
    float* __restrict__ out,
    int hidden, int inter, int gs, float weight)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= hidden) return;
    int wordsPerRow = inter >> 3;
    int groupsPerRow = inter / gs;
    float v = nh_mlx4_dot_row(
        w + (size_t)r * wordsPerRow,
        scales + (size_t)r * groupsPerRow,
        biases + (size_t)r * groupsPerRow,
        act, inter, gs, lane, 1);
    if (lane == 0) out[r] += weight * v;
}

// 8) Single-expert TQ3 Hadamard (gs=64, 32-pt WHT per 32 elems, 1 FP16 scale per 64 weights)
// Storage: codes = rows * (cols * 3 / 8) bytes, scales = rows * (cols / 64) uint16.
__device__ __forceinline__ float nh_tq3_dot_row_gs64(
    const unsigned char* __restrict__ cRow,
    const unsigned short* __restrict__ sRow,
    const float* __restrict__ x,
    int cols, int lane, int sparseX)
{
    const float invSqrt32 = 0.17677669529663687f;
    int nBlocks32 = cols >> 5;
    float acc = 0.0f;
    for (int b32 = 0; b32 < nBlocks32; ++b32) {
        int col = (b32 << 5) + lane;
        float xv = x[col];
        if (sparseX) {
            unsigned int nz = __ballot_sync(0xffffffffu, xv != 0.0f);
            if (nz == 0u) continue;
        }
        // In-warp 32-pt Walsh-Hadamard transform (exact orthogonal transform).
        #pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, xv, h);
            xv = (lane & h) ? (other - xv) : (xv + other);
        }
        xv *= invSqrt32;
        float sc = nh_half_to_f32(sRow[b32 >> 1]);
        int elem = (b32 << 5) + lane;
        int bit = elem * 3;
        int v = 0;
        #pragma unroll
        for (int bp = 0; bp < 3; ++bp) {
            int p = bit + bp;
            v |= ((int)((cRow[p >> 3] >> (p & 7)) & 1u)) << bp;
        }
        if (v & 4) v -= 8;
        acc = fmaf((float)v * sc, xv, acc);
    }
    return nh_warp_sum(acc);
}

__global__ void nh_tq3_single_fc1_relu2(
    const unsigned char* __restrict__ codes,
    const unsigned short* __restrict__ scales,
    const float* __restrict__ xNorm,
    float* __restrict__ actOut,
    int inter, int hidden)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= inter) return;
    size_t cStride = ((size_t)hidden * 3u) >> 3;
    size_t sStride = (size_t)hidden >> 6;
    float v = nh_tq3_dot_row_gs64(codes + (size_t)r * cStride, scales + (size_t)r * sStride, xNorm, hidden, lane, 0);
    if (lane == 0) actOut[r] = (v > 0.0f) ? (v * v) : 0.0f;
}

__global__ void nh_tq3_single_fc2_sparse_accum(
    const unsigned char* __restrict__ codes,
    const unsigned short* __restrict__ scales,
    const float* __restrict__ act,
    float* __restrict__ out,
    int hidden, int inter, float weight)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= hidden) return;
    size_t cStride = ((size_t)inter * 3u) >> 3;
    size_t sStride = (size_t)inter >> 6;
    float v = nh_tq3_dot_row_gs64(codes + (size_t)r * cStride, scales + (size_t)r * sStride, act, inter, lane, 1);
    if (lane == 0) out[r] += weight * v;
}

// 9) NoPE GQA KV append + FlashDecoding Split-KV (both Q4 group=16 and FP16!).
__global__ void nh_kv_append_fp16(
    const float* __restrict__ kIn,
    const float* __restrict__ vIn,
    unsigned short* __restrict__ kCache,
    unsigned short* __restrict__ vCache,
    int pos, int kvDim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kvDim) return;
    size_t off = (size_t)pos * kvDim + i;
    kCache[off] = nh_f32_to_half(kIn[i]);
    vCache[off] = nh_f32_to_half(vIn[i]);
}

// Symmetric Q4 KV group=16 append: grid (numKVHeads * (headDim/16)), block 16 (1 thread/group).
__global__ void nh_kv_append_q4(
    const float* __restrict__ kIn,
    const float* __restrict__ vIn,
    unsigned char* __restrict__ kCodes,
    unsigned short* __restrict__ kScales,
    unsigned char* __restrict__ vCodes,
    unsigned short* __restrict__ vScales,
    int pos, int numKVHeads, int headDim)
{
    int gIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int nGroupsPerTok = (numKVHeads * headDim) >> 4;
    if (gIdx >= nGroupsPerTok) return;
    int base = gIdx << 4;
    float kMax = 0.0f, vMax = 0.0f;
    float kv[16], vv[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        kv[j] = kIn[base + j];
        vv[j] = vIn[base + j];
        kMax = fmaxf(kMax, fabsf(kv[j]));
        vMax = fmaxf(vMax, fabsf(vv[j]));
    }
    float kSc = (kMax > 0.0f) ? (kMax / 7.0f) : 1.0f;
    float vSc = (vMax > 0.0f) ? (vMax / 7.0f) : 1.0f;
    unsigned short kSh = nh_f32_to_half(kSc);
    unsigned short vSh = nh_f32_to_half(vSc);
    float kEff = nh_half_to_f32(kSh);
    float vEff = nh_half_to_f32(vSh);
    float kInv = (kEff > 0.0f) ? (1.0f / kEff) : 0.0f;
    float vInv = (vEff > 0.0f) ? (1.0f / vEff) : 0.0f;
    size_t sOff = (size_t)pos * nGroupsPerTok + gIdx;
    size_t cOff = sOff << 3;
    kScales[sOff] = kSh;
    vScales[sOff] = vSh;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int qk0 = __float2int_rn(kv[2 * j] * kInv);
        int qk1 = __float2int_rn(kv[2 * j + 1] * kInv);
        if (qk0 < -7) qk0 = -7; if (qk0 > 7) qk0 = 7;
        if (qk1 < -7) qk1 = -7; if (qk1 > 7) qk1 = 7;
        kCodes[cOff + j] = (unsigned char)((qk0 + 8) | ((qk1 + 8) << 4));
        int qv0 = __float2int_rn(vv[2 * j] * vInv);
        int qv1 = __float2int_rn(vv[2 * j + 1] * vInv);
        if (qv0 < -7) qv0 = -7; if (qv0 > 7) qv0 = 7;
        if (qv1 < -7) qv1 = -7; if (qv1 > 7) qv1 = 7;
        vCodes[cOff + j] = (unsigned char)((qv0 + 8) | ((qv1 + 8) << 4));
    }
}

// FlashDecoding Split-KV stage 1 (FP16 KV). Grid: ((numQHeads+3)/4, numSplits), block 128.
__global__ void nh_nope_gqa_split_fp16(
    const float* __restrict__ q,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    float* __restrict__ splitM,
    float* __restrict__ splitL,
    float* __restrict__ splitO,
    int pos, int numQHeads, int numKVHeads, int headDim, float scale, int numSplits)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * 4 + warp;
    int sp = blockIdx.y;
    if (h >= numQHeads || sp >= numSplits) return;
    int kvh = h / (numQHeads / numKVHeads);
    int kvDim = numKVHeads * headDim;
    int seqLen = pos + 1;
    int per = (seqLen + numSplits - 1) / numSplits;
    int tStart = sp * per;
    int tEnd = tStart + per;
    if (tEnd > seqLen) tEnd = seqLen;
    size_t mIdx = (size_t)h * numSplits + sp;
    size_t oBase = mIdx * headDim;
    if (tStart >= tEnd) {
        if (lane == 0) { splitM[mIdx] = -1e30f; splitL[mIdx] = 0.0f; }
        return;
    }
    float q0 = (lane + 0  < headDim) ? q[h * headDim + lane + 0]  : 0.0f;
    float q1 = (lane + 32 < headDim) ? q[h * headDim + lane + 32] : 0.0f;
    float q2 = (lane + 64 < headDim) ? q[h * headDim + lane + 64] : 0.0f;
    float q3 = (lane + 96 < headDim) ? q[h * headDim + lane + 96] : 0.0f;
    float maxS = -1e30f, sumE = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int t = tStart; t < tEnd; ++t) {
        size_t base = (size_t)t * kvDim + kvh * headDim;
        float dot = 0.0f;
        if (lane + 0  < headDim) dot = fmaf(q0, nh_half_to_f32(kCache[base + lane + 0]),  dot);
        if (lane + 32 < headDim) dot = fmaf(q1, nh_half_to_f32(kCache[base + lane + 32]), dot);
        if (lane + 64 < headDim) dot = fmaf(q2, nh_half_to_f32(kCache[base + lane + 64]), dot);
        if (lane + 96 < headDim) dot = fmaf(q3, nh_half_to_f32(kCache[base + lane + 96]), dot);
        float score = nh_warp_sum(dot) * scale;
        float newM = fmaxf(maxS, score);
        float corr = (t == tStart) ? 0.0f : expf(maxS - newM);
        float e = expf(score - newM);
        sumE = fmaf(sumE, corr, e);
        if (lane + 0  < headDim) o0 = fmaf(o0, corr, e * nh_half_to_f32(vCache[base + lane + 0]));
        if (lane + 32 < headDim) o1 = fmaf(o1, corr, e * nh_half_to_f32(vCache[base + lane + 32]));
        if (lane + 64 < headDim) o2 = fmaf(o2, corr, e * nh_half_to_f32(vCache[base + lane + 64]));
        if (lane + 96 < headDim) o3 = fmaf(o3, corr, e * nh_half_to_f32(vCache[base + lane + 96]));
        maxS = newM;
    }
    if (lane == 0) { splitM[mIdx] = maxS; splitL[mIdx] = sumE; }
    if (lane + 0  < headDim) splitO[oBase + lane + 0]  = o0;
    if (lane + 32 < headDim) splitO[oBase + lane + 32] = o1;
    if (lane + 64 < headDim) splitO[oBase + lane + 64] = o2;
    if (lane + 96 < headDim) splitO[oBase + lane + 96] = o3;
}

// FlashDecoding Split-KV stage 1 (Q4 group=16 KV). Grid: ((numQHeads+3)/4, numSplits), block 128.
__global__ void nh_nope_gqa_split_q4(
    const float* __restrict__ q,
    const unsigned char* __restrict__ kCodes,
    const unsigned short* __restrict__ kScales,
    const unsigned char* __restrict__ vCodes,
    const unsigned short* __restrict__ vScales,
    float* __restrict__ splitM,
    float* __restrict__ splitL,
    float* __restrict__ splitO,
    int pos, int numQHeads, int numKVHeads, int headDim, float scale, int numSplits)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * 4 + warp;
    int sp = blockIdx.y;
    if (h >= numQHeads || sp >= numSplits) return;
    int kvh = h / (numQHeads / numKVHeads);
    int seqLen = pos + 1;
    int per = (seqLen + numSplits - 1) / numSplits;
    int tStart = sp * per;
    int tEnd = tStart + per;
    if (tEnd > seqLen) tEnd = seqLen;
    size_t mIdx = (size_t)h * numSplits + sp;
    size_t oBase = mIdx * headDim;
    if (tStart >= tEnd) {
        if (lane == 0) { splitM[mIdx] = -1e30f; splitL[mIdx] = 0.0f; }
        return;
    }
    int nGrpTok = (numKVHeads * headDim) >> 4;
    int grpHead = headDim >> 4;
    int cRowBytes = numKVHeads * (headDim >> 1);
    float q0 = (lane + 0  < headDim) ? q[h * headDim + lane + 0]  : 0.0f;
    float q1 = (lane + 32 < headDim) ? q[h * headDim + lane + 32] : 0.0f;
    float q2 = (lane + 64 < headDim) ? q[h * headDim + lane + 64] : 0.0f;
    float q3 = (lane + 96 < headDim) ? q[h * headDim + lane + 96] : 0.0f;
    float maxS = -1e30f, sumE = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int t = tStart; t < tEnd; ++t) {
        size_t sBase = (size_t)t * nGrpTok + kvh * grpHead;
        size_t cBase = (size_t)t * cRowBytes + kvh * (headDim >> 1);
        float dot = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            int d = lane + chunk * 32;
            if (d < headDim) {
                int g = d >> 4;
                unsigned char kb = kCodes[cBase + (d >> 1)];
                unsigned char vb = vCodes[cBase + (d >> 1)];
                int qk = (d & 1) ? ((int)(kb >> 4) - 8) : ((int)(kb & 0xf) - 8);
                int qv = (d & 1) ? ((int)(vb >> 4) - 8) : ((int)(vb & 0xf) - 8);
                float kf = (float)qk * nh_half_to_f32(kScales[sBase + g]);
                float vf = (float)qv * nh_half_to_f32(vScales[sBase + g]);
                if (chunk == 0) { dot = fmaf(q0, kf, dot); v0 = vf; }
                else if (chunk == 1) { dot = fmaf(q1, kf, dot); v1 = vf; }
                else if (chunk == 2) { dot = fmaf(q2, kf, dot); v2 = vf; }
                else { dot = fmaf(q3, kf, dot); v3 = vf; }
            }
        }
        float score = nh_warp_sum(dot) * scale;
        float newM = fmaxf(maxS, score);
        float corr = (t == tStart) ? 0.0f : expf(maxS - newM);
        float e = expf(score - newM);
        sumE = fmaf(sumE, corr, e);
        o0 = fmaf(o0, corr, e * v0);
        o1 = fmaf(o1, corr, e * v1);
        o2 = fmaf(o2, corr, e * v2);
        o3 = fmaf(o3, corr, e * v3);
        maxS = newM;
    }
    if (lane == 0) { splitM[mIdx] = maxS; splitL[mIdx] = sumE; }
    if (lane + 0  < headDim) splitO[oBase + lane + 0]  = o0;
    if (lane + 32 < headDim) splitO[oBase + lane + 32] = o1;
    if (lane + 64 < headDim) splitO[oBase + lane + 64] = o2;
    if (lane + 96 < headDim) splitO[oBase + lane + 96] = o3;
}

__global__ void nh_nope_gqa_split_combine(
    const float* __restrict__ splitM,
    const float* __restrict__ splitL,
    const float* __restrict__ splitO,
    float* __restrict__ out,
    int numQHeads, int headDim, int numSplits)
{
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= numQHeads || d >= headDim) return;
    size_t mBase = (size_t)h * numSplits;
    float gMax = -1e30f;
    for (int sp = 0; sp < numSplits; ++sp) {
        if (splitL[mBase + sp] > 0.0f) gMax = fmaxf(gMax, splitM[mBase + sp]);
    }
    float gSum = 0.0f, oAcc = 0.0f;
    for (int sp = 0; sp < numSplits; ++sp) {
        float l = splitL[mBase + sp];
        if (l <= 0.0f) continue;
        float w = expf(splitM[mBase + sp] - gMax);
        gSum = fmaf(l, w, gSum);
        oAcc = fmaf(splitO[(mBase + sp) * headDim + d], w, oAcc);
    }
    out[h * headDim + d] = oAcc / fmaxf(gSum, 1e-20f);
}

// 10) LM head + online stage-1/stage-2 argmax.
__global__ void nh_mlx4_lmhead_s1(
    const unsigned int* __restrict__ w,
    const unsigned short* __restrict__ scales,
    const unsigned short* __restrict__ biases,
    const float* __restrict__ x,
    float* __restrict__ outLogits,
    float* __restrict__ argVals,
    int* __restrict__ argIdx,
    int vocab, int cols, int gs, int writeLogits)
{
    __shared__ float sV[4];
    __shared__ int   sI[4];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wordsPerRow = cols >> 3;
    int groupsPerRow = cols / gs;
    float bestV = -1e30f;
    int bestI = 0;
    for (int r = blockIdx.x * 4 + warp; r < vocab; r += gridDim.x * 4) {
        float v = nh_mlx4_dot_row(
            w + (size_t)r * wordsPerRow,
            scales + (size_t)r * groupsPerRow,
            biases + (size_t)r * groupsPerRow,
            x, cols, gs, lane, 0);
        if (lane == 0) {
            if (writeLogits) outLogits[r] = v;
            if (v > bestV || (v == bestV && r < bestI)) { bestV = v; bestI = r; }
        }
    }
    if (lane == 0) { sV[warp] = bestV; sI[warp] = bestI; }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float mv = sV[0]; int mi = sI[0];
        for (int i = 1; i < 4; ++i) {
            if (sV[i] > mv || (sV[i] == mv && sI[i] < mi)) { mv = sV[i]; mi = sI[i]; }
        }
        argVals[blockIdx.x] = mv;
        argIdx[blockIdx.x] = mi;
    }
}

__global__ void nh_argmax_s2(
    const float* __restrict__ argVals,
    const int* __restrict__ argIdx,
    int* __restrict__ outToken,
    int count)
{
    __shared__ float sV[256];
    __shared__ int   sI[256];
    int tid = threadIdx.x;
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < count; i += 256) {
        float v = argVals[i];
        int idx = argIdx[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    sV[tid] = bv; sI[tid] = bi;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sV[tid + stride];
            int oi = sI[tid + stride];
            if (ov > sV[tid] || (ov == sV[tid] && oi < sI[tid])) { sV[tid] = ov; sI[tid] = oi; }
        }
        __syncthreads();
    }
    if (tid == 0) outToken[0] = sI[0];
}

} // extern "C"
`

type nhCUDADrv struct {
	init       func(uint32) int32
	device     func(*int32, int32) int32
	attr       func(*int32, int32, int32) int32
	name       func(*byte, int32, int32) int32
	retain     func(*uintptr, int32) int32
	release    func(int32) int32
	push       func(uintptr) int32
	pop        func(*uintptr) int32
	memInfo    func(*uintptr, *uintptr) int32
	alloc      func(*uint64, uintptr) int32
	free       func(uint64) int32
	hostAlloc  func(*unsafe.Pointer, uintptr, uint32) int32
	hostFree   func(unsafe.Pointer) int32
	htoD       func(uint64, unsafe.Pointer, uintptr) int32
	dtoH       func(unsafe.Pointer, uint64, uintptr) int32
	htoDAsync  func(uint64, unsafe.Pointer, uintptr, uintptr) int32
	dtoHAsync  func(unsafe.Pointer, uint64, uintptr, uintptr) int32
	streamCre  func(*uintptr, uint32) int32
	streamDes  func(uintptr) int32
	streamSync func(uintptr) int32
	streamWait func(uintptr, uintptr, uint32) int32
	evCre      func(*uintptr, uint32) int32
	evDes      func(uintptr) int32
	evRec      func(uintptr, uintptr) int32
	load       func(*uintptr, unsafe.Pointer) int32
	fn         func(*uintptr, uintptr, *byte) int32
	unload     func(uintptr) int32
	launch     func(uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, uintptr, *unsafe.Pointer, uintptr) int32
	sync       func() int32
}

type nhDevMLX4 struct {
	w, s, b          uint64
	rows, cols, gs   int32
}

// Host-side contiguous expert payload:
//   MLX4: [fc1.w | fc1.s | fc1.b | fc2.w | fc2.s | fc2.b]
//   TQ3 : [fc1.codes | fc1.scales | fc2.codes | fc2.scales]
type nhExpertLayout struct {
	fc1WOff, fc1SOff, fc1BOff uint64
	fc2WOff, fc2SOff, fc2BOff uint64
	expertBytes               uint64
	isTQ3                     bool
}

type nhExpertLRU struct {
	slots      int
	slotToExp  []int
	expToSlot  []int
	prev, next []int
	head, tail int // head = MRU, tail = LRU
}

func newExpertLRU(nExperts, slots int) *nhExpertLRU {
	l := &nhExpertLRU{
		slots:     slots,
		slotToExp: make([]int, slots),
		expToSlot: make([]int, nExperts),
		prev:      make([]int, slots),
		next:      make([]int, slots),
		head:      0,
		tail:      slots - 1,
	}
	for i := range l.expToSlot {
		l.expToSlot[i] = -1
	}
	for s := 0; s < slots; s++ {
		l.slotToExp[s] = -1
		l.prev[s] = s - 1
		l.next[s] = s + 1
		if s == slots-1 {
			l.next[s] = -1
		}
	}
	return l
}

func (l *nhExpertLRU) touch(s int) {
	if s == l.head {
		return
	}
	p, n := l.prev[s], l.next[s]
	if p >= 0 {
		l.next[p] = n
	}
	if n >= 0 {
		l.prev[n] = p
	}
	if s == l.tail {
		l.tail = p
	}
	l.prev[s] = -1
	l.next[s] = l.head
	if l.head >= 0 {
		l.prev[l.head] = s
	}
	l.head = s
	if l.tail < 0 {
		l.tail = s
	}
}

func (l *nhExpertLRU) lookupHit(exp int) int {
	s := l.expToSlot[exp]
	if s >= 0 {
		l.touch(s)
	}
	return s
}

func (l *nhExpertLRU) evictAndInsert(exp int, protected map[int]bool) int {
	s := l.tail
	for s >= 0 {
		cur := l.slotToExp[s]
		if cur < 0 || !protected[cur] {
			break
		}
		s = l.prev[s]
	}
	if s < 0 {
		s = l.tail
	}
	if old := l.slotToExp[s]; old >= 0 {
		l.expToSlot[old] = -1
	}
	l.slotToExp[s] = exp
	l.expToSlot[exp] = s
	l.touch(s)
	return s
}

type nhCUDALayer struct {
	kind   int // 0=mamba, 1=moe, 2=attn
	normW  uint64
	// Mamba-2
	inProj, outProj                                 nhDevMLX4
	convW, convB, aLog, D, dtBias, mNormW           uint64
	convState, ssmState                             uint64
	// MoE
	gateWBF16, eBias uint64
	shUp, shDown     nhDevMLX4
	expertSlab       uint64 // [slotsPerLayer * expertBytes]
	hostExperts      []byte // pinned or normal host RAM [nExperts * expertBytes] (nil when disk-backed)
	hostPinned       bool
	diskMeta         [6]TensorMeta // fc1.{w,s,b}, fc2.{w,s,b} when disk-backed
	f1WS, f1SBS      int64
	f2WS, f2SBS      int64
	lru              *nhExpertLRU
	// Attention
	qProj, kProj, vProj, oProj nhDevMLX4
	kCache, vCache             uint64 // FP16
	kCodes, kScales            uint64 // Q4
	vCodes, vScales            uint64 // Q4
}

// ResidentCUDAModel runs real 52-layer NemotronH / Cascade-3-30B-A3B on <= 16 GB consumer GPUs
// with zero CGo using purego CUDA + NVRTC.
type ResidentCUDAModel struct {
	mu           sync.Mutex
	d            nhCUDADrv
	lib, ctx     uintptr
	mod          uintptr
	computeSt    uintptr
	copySt       uintptr
	copyEvents   [16]uintptr
	dev          int32
	devName      string
	cfg          NemotronHConfig
	maxCtx       int
	kvBits       int
	expertQuant  string
	slotsPerL    int
	allResident  bool
	diskBacked   bool
	reader       *SafetensorsReader // kept open when diskBacked == true
	missStagePin unsafe.Pointer     // single reusable pinned staging buffer for disk misses
	missStageBuf []byte
	layout       nhExpertLayout
	seqLen       int
	gs           int
	mInter       int
	mConvDim     int
	mInProj      int
	usedBytes    uint64
	budgetBytes  uint64
	loadMS       float64
	cacheHits    int64
	cacheMisses  int64

	// Kernels
	kRMS, kRMSB, kGEMV, kGEMMB, kConvB, kMambaB, kGatedNormB uintptr
	kRouter                                                   uintptr
	kMLX4FC1, kMLX4FC2, kTQ3FC1, kTQ3FC2                      uintptr
	kKVAppFP16, kKVAppQ4, kGQASplitFP16, kGQASplitQ4, kGQAComb uintptr
	kLMS1, kArgS2                                             uintptr

	// Host-resident embedding table (0 MiB VRAM!)
	embedMatrix MLX4Matrix
	embedRowF32 []float32
	embedPinPtr unsafe.Pointer
	topIdxPin   unsafe.Pointer

	lmHead nhDevMLX4
	normFW uint64
	layers []nhCUDALayer

	// Device scratch
	dX, dNorm, dInProj, dConvOut, dMambaY, dMambaOut uint64
	dTopIdx, dTopW, dMoEAct, dShAct                  uint64
	dQ, dK, dV, dAttnOut                             uint64
	dSplitM, dSplitL, dSplitO                        uint64
	dLogits, dArgVals, dArgIdx, dOutTok              uint64
	lmTGs, maxSplits                                 int
	closed                                           bool
}

func (m *ResidentCUDAModel) Config() NemotronHConfig { return m.cfg }
func (m *ResidentCUDAModel) SeqLen() int             { return m.seqLen }
func (m *ResidentCUDAModel) UsedBytes() uint64       { return m.usedBytes }

func (m *ResidentCUDAModel) Stats() ResidentCUDAStats {
	hits := atomic.LoadInt64(&m.cacheHits)
	miss := atomic.LoadInt64(&m.cacheMisses)
	hr := 0.0
	if hits+miss > 0 {
		hr = float64(hits) / float64(hits+miss)
	}
	return ResidentCUDAStats{
		DeviceName:         m.devName,
		VRAMUsedMiB:        float64(m.usedBytes) / (1 << 20),
		VRAMBudgetMiB:      float64(m.budgetBytes) / (1 << 20),
		ExpertQuant:        m.expertQuant,
		KVBits:             m.kvBits,
		MaxCtx:             m.maxCtx,
		SlotsPerLayer:      m.slotsPerL,
		TotalExperts:       m.cfg.NRoutedExperts,
		ExpertsAllResident: m.allResident,
		DiskBackedLRU:      m.diskBacked,
		ExpertCacheHits:    hits,
		ExpertCacheMisses:  miss,
		ExpertHitRate:      hr,
		LoadMS:             m.loadMS,
	}
}

func alignUp256(n uint64) uint64 { return (n + 255) &^ 255 }

func computeExpertLayout(hidden, inter, gs int, isTQ3 bool) nhExpertLayout {
	var l nhExpertLayout
	l.isTQ3 = isTQ3
	if isTQ3 {
		fc1C := uint64(inter) * uint64(hidden*3/8)
		fc1S := uint64(inter) * uint64(hidden/64) * 2
		fc2C := uint64(hidden) * uint64(inter*3/8)
		fc2S := uint64(hidden) * uint64(inter/64) * 2
		off := uint64(0)
		l.fc1WOff = off
		off = alignUp256(off + fc1C)
		l.fc1SOff = off
		off = alignUp256(off + fc1S)
		l.fc2WOff = off
		off = alignUp256(off + fc2C)
		l.fc2SOff = off
		off = alignUp256(off + fc2S)
		l.expertBytes = off
		return l
	}
	fc1W := uint64(inter) * uint64(hidden/8) * 4
	fc1SB := uint64(inter) * uint64(hidden/gs) * 2
	fc2W := uint64(hidden) * uint64(inter/8) * 4
	fc2SB := uint64(hidden) * uint64(inter/gs) * 2
	off := uint64(0)
	l.fc1WOff = off
	off = alignUp256(off + fc1W)
	l.fc1SOff = off
	off = alignUp256(off + fc1SB)
	l.fc1BOff = off
	off = alignUp256(off + fc1SB)
	l.fc2WOff = off
	off = alignUp256(off + fc2W)
	l.fc2SOff = off
	off = alignUp256(off + fc2SB)
	l.fc2BOff = off
	off = alignUp256(off + fc2SB)
	l.expertBytes = off
	return l
}

// PackTQ3HadamardGS64 packs a row-major float32 matrix [rows, cols] into 3-bit signed
// Walsh-Hadamard format with 32-point WHT per sub-block and 1 FP16 scale per 64 elements.
func PackTQ3HadamardGS64(w []float32, rows, cols int) (codes []byte, scales []byte, err error) {
	if rows <= 0 || cols <= 0 || cols%64 != 0 || len(w) != rows*cols {
		return nil, nil, fmt.Errorf("tq3 gs64: invalid shape %dx%d", rows, cols)
	}
	cStride := cols * 3 / 8
	sStride := (cols / 64) * 2
	codes = make([]byte, rows*cStride)
	scales = make([]byte, rows*sStride)
	const invSqrt32 = float32(0.17677669529663687)
	var buf [64]float32

	for r := 0; r < rows; r++ {
		row := w[r*cols : (r+1)*cols]
		cRow := codes[r*cStride : (r+1)*cStride]
		sRow := scales[r*sStride : (r+1)*sStride]
		for g := 0; g < cols/64; g++ {
			base := g * 64
			copy(buf[:], row[base:base+64])
			// 32-point WHT on each half of the 64-elem group.
			for half := 0; half < 2; half++ {
				h := buf[half*32 : (half+1)*32]
				for step := 1; step < 32; step <<= 1 {
					for i := 0; i < 32; i += step << 1 {
						for j := 0; j < step; j++ {
							a, b := h[i+j], h[i+j+step]
							h[i+j] = a + b
							h[i+j+step] = a - b
						}
					}
				}
				for i := 0; i < 32; i++ {
					h[i] *= invSqrt32
				}
			}
			maxAbs := float32(0)
			for i := 0; i < 64; i++ {
				if a := float32(math.Abs(float64(buf[i]))); a > maxAbs {
					maxAbs = a
				}
			}
			// Pick per-group MSE-optimal clipping divisor for asymmetric signed 3-bit [-4, 3].
			bestSc := float32(1)
			if maxAbs > 0 {
				bestErr := float32(math.MaxFloat32)
				for _, div := range [6]float32{3.0, 3.4, 3.8, 4.3, 4.9, 5.6} {
					cand := maxAbs / div
					inv := float32(1.0) / cand
					var sse float32
					for i := 0; i < 64; i++ {
						q := int(math.Round(float64(buf[i] * inv)))
						if q < -4 {
							q = -4
						} else if q > 3 {
							q = 3
						}
						d := buf[i] - float32(q)*cand
						sse += d * d
					}
					if sse < bestErr {
						bestErr = sse
						bestSc = cand
					}
				}
			}
			sh := Float32ToHalf(bestSc)
			binary.LittleEndian.PutUint16(sRow[g*2:], sh)
			scEff := HalfToFloat32(sh)
			invSc := float32(0)
			if scEff > 0 {
				invSc = 1.0 / scEff
			}
			for i := 0; i < 64; i++ {
				q := int(math.Round(float64(buf[i] * invSc)))
				if q < -4 {
					q = -4
				} else if q > 3 {
					q = 3
				}
				v := uint32(q) & 7
				bit := (base + i) * 3
				cRow[bit>>3] |= byte(v&1) << uint(bit&7)
				cRow[(bit+1)>>3] |= byte((v>>1)&1) << uint((bit+1)&7)
				cRow[(bit+2)>>3] |= byte((v>>2)&1) << uint((bit+2)&7)
			}
		}
	}
	return codes, scales, nil
}

func dequantMLX4AndPackTQ3Expert(fc1W, fc1S, fc1B, fc2W, fc2S, fc2B []byte, hidden, inter, gs int, lay nhExpertLayout, dst []byte) error {
	rowBuf := make([]float32, hidden)
	fc1F := make([]float32, inter*hidden)
	fc1M := MLX4Matrix{Rows: inter, Cols: hidden, GroupSize: gs, Weights: fc1W, Scales: fc1S, Biases: fc1B}
	for r := 0; r < inter; r++ {
		if err := MLX4AffineDequantRow(fc1M, r, rowBuf); err != nil {
			return err
		}
		copy(fc1F[r*hidden:], rowBuf)
	}
	c1, s1, err := PackTQ3HadamardGS64(fc1F, inter, hidden)
	if err != nil {
		return err
	}
	copy(dst[lay.fc1WOff:], c1)
	copy(dst[lay.fc1SOff:], s1)

	rowBuf2 := make([]float32, inter)
	fc2F := make([]float32, hidden*inter)
	fc2M := MLX4Matrix{Rows: hidden, Cols: inter, GroupSize: gs, Weights: fc2W, Scales: fc2S, Biases: fc2B}
	for r := 0; r < hidden; r++ {
		if err := MLX4AffineDequantRow(fc2M, r, rowBuf2); err != nil {
			return err
		}
		copy(fc2F[r*inter:], rowBuf2)
	}
	c2, s2, err := PackTQ3HadamardGS64(fc2F, hidden, inter)
	if err != nil {
		return err
	}
	copy(dst[lay.fc2WOff:], c2)
	copy(dst[lay.fc2SOff:], s2)
	return nil
}

func (m *ResidentCUDAModel) withCtx(fn func() error) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if m.ctx == 0 {
		return fmt.Errorf("nemotronh cuda: model is closed")
	}
	if err := checkCU("cuCtxPushCurrent", m.d.push(m.ctx)); err != nil {
		return err
	}
	var prev uintptr
	defer m.d.pop(&prev)
	return fn()
}

func (m *ResidentCUDAModel) alloc(bytes uint64) (uint64, error) {
	if bytes == 0 {
		bytes = 4
	}
	var ptr uint64
	if err := checkCU(fmt.Sprintf("cuMemAlloc(%d)", bytes), m.d.alloc(&ptr, uintptr(bytes))); err != nil {
		return 0, err
	}
	m.usedBytes += bytes
	return ptr, nil
}

func (m *ResidentCUDAModel) uploadBytes(src []byte) (uint64, error) {
	ptr, err := m.alloc(uint64(len(src)))
	if err != nil {
		return 0, err
	}
	if len(src) > 0 {
		if err := checkCU("cuMemcpyHtoD", m.d.htoD(ptr, unsafe.Pointer(&src[0]), uintptr(len(src)))); err != nil {
			_ = m.d.free(ptr)
			return 0, err
		}
		runtime.KeepAlive(src)
	}
	return ptr, nil
}

func (m *ResidentCUDAModel) uploadF32(src []float32) (uint64, error) {
	bytes := uint64(len(src)) * 4
	ptr, err := m.alloc(bytes)
	if err != nil {
		return 0, err
	}
	if len(src) > 0 {
		if err := checkCU("cuMemcpyHtoD", m.d.htoD(ptr, unsafe.Pointer(&src[0]), uintptr(bytes))); err != nil {
			_ = m.d.free(ptr)
			return 0, err
		}
		runtime.KeepAlive(src)
	}
	return ptr, nil
}

func (m *ResidentCUDAModel) zeroDevice(ptr uint64, bytes uint64) error {
	z := make([]byte, bytes)
	return checkCU("zero HtoD", m.d.htoD(ptr, unsafe.Pointer(&z[0]), uintptr(bytes)))
}

func (m *ResidentCUDAModel) loadMLX4(r *SafetensorsReader, prefix string, rows, cols, gs int) (nhDevMLX4, error) {
	var out nhDevMLX4
	w, _, err := nhCUDAReadRaw(r, prefix+".weight")
	if err != nil {
		return out, fmt.Errorf("read %s.weight: %w", prefix, err)
	}
	s, _, err := nhCUDAReadRaw(r, prefix+".scales")
	if err != nil {
		return out, fmt.Errorf("read %s.scales: %w", prefix, err)
	}
	b, _, err := nhCUDAReadRaw(r, prefix+".biases")
	if err != nil {
		return out, fmt.Errorf("read %s.biases: %w", prefix, err)
	}
	if out.w, err = m.uploadBytes(w); err != nil {
		return out, err
	}
	if out.s, err = m.uploadBytes(s); err != nil {
		return out, err
	}
	if out.b, err = m.uploadBytes(b); err != nil {
		return out, err
	}
	out.rows = int32(rows)
	out.cols = int32(cols)
	out.gs = int32(gs)
	return out, nil
}

func nhCUDAReadRaw(r *SafetensorsReader, name string) ([]byte, []int, error) {
	tm, ok := r.Info(name)
	if !ok {
		return nil, nil, fmt.Errorf("tensor %q not found", name)
	}
	out := make([]byte, 0, tm.ByteLen)
	err := r.StreamTensor(name, 8<<20, func(chunk []byte, _ int64) error {
		out = append(out, chunk...)
		return nil
	})
	return out, metaShape(tm), err
}

func metaShape(tm TensorMeta) []int { return tm.Shape }

func nhCUDAReadBF16(r *SafetensorsReader, name string) ([]byte, error) {
	raw, _, err := nhCUDAReadRaw(r, name)
	if err != nil {
		return nil, err
	}
	if info, ok := r.Info(name); ok && info.DType == "F32" {
		n := len(raw) / 4
		out := make([]byte, n*2)
		for i := 0; i < n; i++ {
			fv := math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
			binary.LittleEndian.PutUint16(out[i*2:], MLX4F32ToBF16(fv))
		}
		return out, nil
	}
	return raw, nil
}

func (m *ResidentCUDAModel) launchOn(fn uintptr, st uintptr, gx, gy, gz, bx, by, bz uint32, params ...unsafe.Pointer) error {
	return checkCU("cuLaunchKernel", m.d.launch(fn, gx, gy, gz, bx, by, bz, 0, st, &params[0], 0))
}

func (m *ResidentCUDAModel) allocHostExperts(totalBytes uint64, wantPinned bool) ([]byte, bool) {
	if wantPinned && m.d.hostAlloc != nil {
		var p unsafe.Pointer
		if rc := m.d.hostAlloc(&p, uintptr(totalBytes), 0); rc == 0 && p != nil {
			return unsafe.Slice((*byte)(p), totalBytes), true
		}
	}
	return make([]byte, totalBytes), false
}

// OpenResidentMLX4CUDA loads a real Cascade-3 / NemotronH MLX-4bit checkpoint onto CUDA (zero CGo).
func OpenResidentMLX4CUDA(modelDir string, opts ResidentCUDAOptions) (*ResidentCUDAModel, error) {
	t0 := time.Now()
	if opts.MaxCtx <= 0 {
		opts.MaxCtx = 32768
	}
	if opts.KVBits == 0 {
		opts.KVBits = 4
	}
	if opts.KVBits != 4 && opts.KVBits != 16 {
		return nil, fmt.Errorf("nemotronh cuda: kv_bits must be 4 or 16, got %d", opts.KVBits)
	}
	if opts.ExpertQuant == "" {
		opts.ExpertQuant = "mlx4"
	}
	if opts.ExpertQuant != "mlx4" && opts.ExpertQuant != "tq3" {
		return nil, fmt.Errorf("nemotronh cuda: expert_quant must be mlx4 or tq3, got %q", opts.ExpertQuant)
	}

	cfg, err := LoadConfigFile(filepath.Join(modelDir, "config.json"))
	if err != nil {
		return nil, err
	}
	gs := 64
	if cfg.Quantization != nil && cfg.Quantization.GroupSize > 0 {
		gs = cfg.Quantization.GroupSize
	}
	if opts.ExpertQuant == "tq3" && (cfg.HiddenSize%64 != 0 || cfg.MoeIntermediateSize%64 != 0) {
		return nil, fmt.Errorf("nemotronh cuda: tq3 gs=64 requires hidden(%d) and moe_inter(%d) divisible by 64",
			cfg.HiddenSize, cfg.MoeIntermediateSize)
	}

	reader, err := OpenSafetensors(modelDir)
	if err != nil {
		return nil, err
	}
	keepReader := false
	defer func() {
		if !keepReader {
			_ = reader.Close()
		}
	}()

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	var lib uintptr
	for _, path := range []string{"libcuda.so.1", "libcuda.so"} {
		lib, err = purego.Dlopen(path, purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err == nil {
			break
		}
	}
	if lib == 0 {
		return nil, fmt.Errorf("libcuda unavailable: %v", err)
	}
	var d nhCUDADrv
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
		{"cuMemGetInfo_v2", &d.memInfo},
		{"cuMemAlloc_v2", &d.alloc},
		{"cuMemFree_v2", &d.free},
		{"cuMemHostAlloc", &d.hostAlloc},
		{"cuMemFreeHost", &d.hostFree},
		{"cuMemcpyHtoD_v2", &d.htoD},
		{"cuMemcpyDtoH_v2", &d.dtoH},
		{"cuMemcpyHtoDAsync_v2", &d.htoDAsync},
		{"cuMemcpyDtoHAsync_v2", &d.dtoHAsync},
		{"cuStreamCreate", &d.streamCre},
		{"cuStreamDestroy_v2", &d.streamDes},
		{"cuStreamSynchronize", &d.streamSync},
		{"cuStreamWaitEvent", &d.streamWait},
		{"cuEventCreate", &d.evCre},
		{"cuEventDestroy_v2", &d.evDes},
		{"cuEventRecord", &d.evRec},
		{"cuModuleLoadData", &d.load},
		{"cuModuleGetFunction", &d.fn},
		{"cuModuleUnload", &d.unload},
		{"cuLaunchKernel", &d.launch},
		{"cuCtxSynchronize", &d.sync},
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
	if err := checkCU("cuDeviceGet", d.device(&dev, int32(opts.Device))); err != nil {
		_ = purego.Dlclose(lib)
		return nil, err
	}
	var maj, min int32
	_ = d.attr(&maj, 75, dev)
	_ = d.attr(&min, 76, dev)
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

	var freeB, totalB uintptr
	_ = d.memInfo(&freeB, &totalB)
	budgetB := uint64(freeB)
	if budgetB > 1<<30 {
		budgetB -= 1 << 30 // 1 GiB safety headroom
	}
	if opts.VRAMCapGiB > 0 {
		req := uint64(opts.VRAMCapGiB * float64(1<<30))
		if req < budgetB || opts.VRAMCapGiB < float64(freeB)/float64(1<<30) {
			budgetB = req
		}
	}

	ptx, err := compileNVRTC(residentCUDASrc, "nemotronh_resident.cu", int(maj), int(min))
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

	m := &ResidentCUDAModel{
		d:           d,
		lib:         lib,
		ctx:         ctx,
		mod:         mod,
		dev:         dev,
		devName:     devName,
		cfg:         cfg,
		maxCtx:      opts.MaxCtx,
		kvBits:      opts.KVBits,
		expertQuant: opts.ExpertQuant,
		gs:          gs,
		mInter:      cfg.MambaIntermediateSize(),
		mConvDim:    cfg.MambaConvDim(),
		mInProj:     cfg.MambaInProjDim(),
		budgetBytes: budgetB,
		lmTGs:       512,
		maxSplits:   32,
	}
	cleanup := true
	defer func() {
		if cleanup {
			m.closeLocked()
		}
	}()

	loadFn := func(name string) (uintptr, error) {
		nz := append([]byte(name), 0)
		var fn uintptr
		e := checkCU("cuModuleGetFunction("+name+")", d.fn(&fn, mod, &nz[0]))
		runtime.KeepAlive(nz)
		return fn, e
	}
	if m.kRMS, err = loadFn("nh_rmsnorm_f32"); err != nil { return nil, err }
	if m.kRMSB, err = loadFn("nh_rmsnorm_batch"); err != nil { return nil, err }
	if m.kGEMV, err = loadFn("nh_mlx4_gemv"); err != nil { return nil, err }
	if m.kGEMMB, err = loadFn("nh_mlx4_gemm_batch"); err != nil { return nil, err }
	if m.kConvB, err = loadFn("nh_conv1d_batch_silu"); err != nil { return nil, err }
	if m.kMambaB, err = loadFn("nh_mamba2_batch_f32"); err != nil { return nil, err }
	if m.kGatedNormB, err = loadFn("nh_mamba_rmsnorm_gated_batch"); err != nil { return nil, err }
	if m.kRouter, err = loadFn("nh_router_topk_f32"); err != nil { return nil, err }
	if m.kMLX4FC1, err = loadFn("nh_mlx4_single_fc1_relu2"); err != nil { return nil, err }
	if m.kMLX4FC2, err = loadFn("nh_mlx4_single_fc2_sparse_accum"); err != nil { return nil, err }
	if m.kTQ3FC1, err = loadFn("nh_tq3_single_fc1_relu2"); err != nil { return nil, err }
	if m.kTQ3FC2, err = loadFn("nh_tq3_single_fc2_sparse_accum"); err != nil { return nil, err }
	if m.kKVAppFP16, err = loadFn("nh_kv_append_fp16"); err != nil { return nil, err }
	if m.kKVAppQ4, err = loadFn("nh_kv_append_q4"); err != nil { return nil, err }
	if m.kGQASplitFP16, err = loadFn("nh_nope_gqa_split_fp16"); err != nil { return nil, err }
	if m.kGQASplitQ4, err = loadFn("nh_nope_gqa_split_q4"); err != nil { return nil, err }
	if m.kGQAComb, err = loadFn("nh_nope_gqa_split_combine"); err != nil { return nil, err }
	if m.kLMS1, err = loadFn("nh_mlx4_lmhead_s1"); err != nil { return nil, err }
	if m.kArgS2, err = loadFn("nh_argmax_s2"); err != nil { return nil, err }

	if err := checkCU("streamCreate compute", d.streamCre(&m.computeSt, 1)); err != nil { return nil, err }
	if err := checkCU("streamCreate copy", d.streamCre(&m.copySt, 1)); err != nil { return nil, err }
	for i := range m.copyEvents {
		if err := checkCU("eventCreate", d.evCre(&m.copyEvents[i], 2)); err != nil { return nil, err }
	}

	H := cfg.HiddenSize
	// Keep embeddings in host RAM (0 MiB VRAM!).
	ew, _, err := nhCUDAReadRaw(reader, "backbone.embeddings.weight")
	if err != nil { return nil, err }
	es, _, err := nhCUDAReadRaw(reader, "backbone.embeddings.scales")
	if err != nil { return nil, err }
	eb, _, err := nhCUDAReadRaw(reader, "backbone.embeddings.biases")
	if err != nil { return nil, err }
	m.embedMatrix = MLX4Matrix{Rows: cfg.VocabSize, Cols: H, GroupSize: gs, Weights: ew, Scales: es, Biases: eb}
	if err := checkCU("hostAlloc embedRow", d.hostAlloc(&m.embedPinPtr, uintptr(H*4), 0)); err != nil { return nil, err }
	m.embedRowF32 = unsafe.Slice((*float32)(m.embedPinPtr), H)
	topK := cfg.NumExpertsPerTok
	if topK <= 0 { topK = 1 }
	if err := checkCU("hostAlloc topIdx", d.hostAlloc(&m.topIdxPin, uintptr(topK*4), 0)); err != nil { return nil, err }

	// Load pinned core weights (lm_head, norm_f, all Mamba-2, MoE gate + shared, NoPE GQA).
	if m.lmHead, err = m.loadMLX4(reader, "lm_head", cfg.VocabSize, H, gs); err != nil { return nil, err }
	normF, _, err := reader.ReadFloat32("backbone.norm_f.weight")
	if err != nil { return nil, err }
	if m.normFW, err = m.uploadF32(normF); err != nil { return nil, err }

	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	m.dX, err = m.alloc(uint64(H * 4)); if err != nil { return nil, err }
	m.dNorm, err = m.alloc(uint64(H * 4)); if err != nil { return nil, err }
	m.dInProj, err = m.alloc(uint64(maxInt(m.mInProj, 1) * 4)); if err != nil { return nil, err }
	m.dConvOut, err = m.alloc(uint64(maxInt(m.mConvDim, 1) * 4)); if err != nil { return nil, err }
	m.dMambaY, err = m.alloc(uint64(maxInt(m.mInter, 1) * 4)); if err != nil { return nil, err }
	m.dMambaOut, err = m.alloc(uint64(maxInt(m.mInter, 1) * 4)); if err != nil { return nil, err }
	m.dTopIdx, err = m.alloc(uint64(topK * 4)); if err != nil { return nil, err }
	m.dTopW, err = m.alloc(uint64(topK * 4)); if err != nil { return nil, err }
	m.dMoEAct, err = m.alloc(uint64(maxInt(cfg.MoeIntermediateSize, 1) * 4)); if err != nil { return nil, err }
	m.dShAct, err = m.alloc(uint64(maxInt(cfg.MoeSharedExpertIntermediateSize, 1) * 4)); if err != nil { return nil, err }
	m.dQ, err = m.alloc(uint64(maxInt(qDim, 1) * 4)); if err != nil { return nil, err }
	m.dK, err = m.alloc(uint64(maxInt(kvDim, 1) * 4)); if err != nil { return nil, err }
	m.dV, err = m.alloc(uint64(maxInt(kvDim, 1) * 4)); if err != nil { return nil, err }
	m.dAttnOut, err = m.alloc(uint64(maxInt(qDim, 1) * 4)); if err != nil { return nil, err }
	m.dSplitM, err = m.alloc(uint64(maxInt(cfg.NumAttentionHeads*m.maxSplits, 1) * 4)); if err != nil { return nil, err }
	m.dSplitL, err = m.alloc(uint64(maxInt(cfg.NumAttentionHeads*m.maxSplits, 1) * 4)); if err != nil { return nil, err }
	m.dSplitO, err = m.alloc(uint64(maxInt(qDim*m.maxSplits, 1) * 4)); if err != nil { return nil, err }
	m.dLogits, err = m.alloc(uint64(cfg.VocabSize * 4)); if err != nil { return nil, err }
	m.dArgVals, err = m.alloc(uint64(m.lmTGs * 4)); if err != nil { return nil, err }
	m.dArgIdx, err = m.alloc(uint64(m.lmTGs * 4)); if err != nil { return nil, err }
	m.dOutTok, err = m.alloc(4); if err != nil { return nil, err }

	m.layers = make([]nhCUDALayer, cfg.NumHiddenLayers)
	nMoELayers := 0
	for li := 0; li < cfg.NumHiddenLayers; li++ {
		ly := &m.layers[li]
		pfx := fmt.Sprintf("backbone.layers.%d", li)
		nw, _, err := reader.ReadFloat32(pfx + ".norm.weight")
		if err != nil { return nil, fmt.Errorf("layer %d norm: %w", li, err) }
		if ly.normW, err = m.uploadF32(nw); err != nil { return nil, err }

		switch cfg.LayersBlockType[li] {
		case LayerMamba:
			ly.kind = 0
			mp := pfx + ".mixer"
			if ly.inProj, err = m.loadMLX4(reader, mp+".in_proj", m.mInProj, H, gs); err != nil { return nil, err }
			if ly.outProj, err = m.loadMLX4(reader, mp+".out_proj", H, m.mInter, gs); err != nil { return nil, err }
			cw, _, err := reader.ReadFloat32(mp + ".conv1d.weight"); if err != nil { return nil, err }
			cb, _, err := reader.ReadFloat32(mp + ".conv1d.bias"); if err != nil { return nil, err }
			al, _, err := reader.ReadFloat32(mp + ".A_log"); if err != nil { return nil, err }
			dv, _, err := reader.ReadFloat32(mp + ".D"); if err != nil { return nil, err }
			dtb, _, err := reader.ReadFloat32(mp + ".dt_bias"); if err != nil { return nil, err }
			mnw, _, err := reader.ReadFloat32(mp + ".norm.weight"); if err != nil { return nil, err }
			if ly.convW, err = m.uploadF32(cw); err != nil { return nil, err }
			if ly.convB, err = m.uploadF32(cb); err != nil { return nil, err }
			if ly.aLog, err = m.uploadF32(al); err != nil { return nil, err }
			if ly.D, err = m.uploadF32(dv); err != nil { return nil, err }
			if ly.dtBias, err = m.uploadF32(dtb); err != nil { return nil, err }
			if ly.mNormW, err = m.uploadF32(mnw); err != nil { return nil, err }
			cBytes := uint64(m.mConvDim * cfg.ConvKernel * 4)
			sBytes := uint64(m.mInter * cfg.SSMStateSize * 4)
			if ly.convState, err = m.alloc(cBytes); err != nil { return nil, err }
			if ly.ssmState, err = m.alloc(sBytes); err != nil { return nil, err }
			if err := m.zeroDevice(ly.convState, cBytes); err != nil { return nil, err }
			if err := m.zeroDevice(ly.ssmState, sBytes); err != nil { return nil, err }

		case LayerMoE:
			ly.kind = 1
			nMoELayers++
			mp := pfx + ".mixer"
			gwB, err := nhCUDAReadBF16(reader, mp+".gate.weight"); if err != nil { return nil, err }
			if ly.gateWBF16, err = m.uploadBytes(gwB); err != nil { return nil, err }
			eb, _, err := reader.ReadFloat32(mp + ".gate.e_score_correction_bias"); if err != nil { return nil, err }
			if ly.eBias, err = m.uploadF32(eb); err != nil { return nil, err }
			if ly.shUp, err = m.loadMLX4(reader, mp+".shared_experts.up_proj", cfg.MoeSharedExpertIntermediateSize, H, gs); err != nil { return nil, err }
			if ly.shDown, err = m.loadMLX4(reader, mp+".shared_experts.down_proj", H, cfg.MoeSharedExpertIntermediateSize, gs); err != nil { return nil, err }

		case LayerAttention:
			ly.kind = 2
			mp := pfx + ".mixer"
			if ly.qProj, err = m.loadMLX4(reader, mp+".q_proj", qDim, H, gs); err != nil { return nil, err }
			if ly.kProj, err = m.loadMLX4(reader, mp+".k_proj", kvDim, H, gs); err != nil { return nil, err }
			if ly.vProj, err = m.loadMLX4(reader, mp+".v_proj", kvDim, H, gs); err != nil { return nil, err }
			if ly.oProj, err = m.loadMLX4(reader, mp+".o_proj", H, qDim, gs); err != nil { return nil, err }
			if m.kvBits == 4 {
				cBytes := uint64(opts.MaxCtx) * uint64(kvDim/2)
				sBytes := uint64(opts.MaxCtx) * uint64(kvDim/16) * 2
				if ly.kCodes, err = m.alloc(cBytes); err != nil { return nil, err }
				if ly.kScales, err = m.alloc(sBytes); err != nil { return nil, err }
				if ly.vCodes, err = m.alloc(cBytes); err != nil { return nil, err }
				if ly.vScales, err = m.alloc(sBytes); err != nil { return nil, err }
			} else {
				kvBytes := uint64(opts.MaxCtx) * uint64(kvDim) * 2
				if ly.kCache, err = m.alloc(kvBytes); err != nil { return nil, err }
				if ly.vCache, err = m.alloc(kvBytes); err != nil { return nil, err }
			}
		default:
			return nil, fmt.Errorf("nemotronh cuda: unsupported layer %q at %d", cfg.LayersBlockType[li], li)
		}
	}

	// Compute expert slab capacity from remaining VRAM budget.
	isTQ3 := opts.ExpertQuant == "tq3"
	m.layout = computeExpertLayout(H, cfg.MoeIntermediateSize, gs, isTQ3)
	nExp := cfg.NRoutedExperts
	if nMoELayers > 0 {
		rem := uint64(0)
		if m.budgetBytes > m.usedBytes {
			rem = m.budgetBytes - m.usedBytes
		}
		slots := int(rem / (uint64(nMoELayers) * m.layout.expertBytes))
		if opts.SlotsCap > 0 && opts.SlotsCap < slots {
			slots = opts.SlotsCap
		}
		if opts.SlotsCap > 0 && slots == 0 {
			slots = opts.SlotsCap
		}
		if slots > nExp {
			slots = nExp
		}
		if slots < topK {
			return nil, fmt.Errorf("nemotronh cuda: VRAM budget %.2f GiB too small for %d MoE layers (core=%.2f GiB, min %d slots/layer needs %.2f GiB)",
				float64(m.budgetBytes)/(1<<30), nMoELayers, float64(m.usedBytes)/(1<<30), topK,
				float64(m.usedBytes+uint64(nMoELayers*topK)*m.layout.expertBytes)/(1<<30))
		}
		m.slotsPerL = slots
		m.allResident = (slots >= nExp)
	}

	// Decide between in-RAM pinned expert LRU vs zero-swap disk-backed expert LRU.
	totalExpBytesAll := uint64(nMoELayers) * uint64(nExp) * m.layout.expertBytes
	hostRAMCap := opts.HostRAMCapGiB
	if hostRAMCap == 0 {
		hostRAMCap = 4.0
	}
	if !isTQ3 && !m.allResident && totalExpBytesAll > uint64(hostRAMCap*float64(1<<30)) {
		m.diskBacked = true
		m.reader = reader
		keepReader = true
		if err := checkCU("hostAlloc missStage", d.hostAlloc(&m.missStagePin, uintptr(m.layout.expertBytes), 0)); err != nil {
			return nil, err
		}
		m.missStageBuf = unsafe.Slice((*byte)(m.missStagePin), m.layout.expertBytes)
	}

	// Optional TQ3 cache file (load if exists and matches exact size).
	var cacheFile *os.File
	cacheValid := false
	if isTQ3 && opts.TQ3Cache != "" {
		if fi, statErr := os.Stat(opts.TQ3Cache); statErr == nil && uint64(fi.Size()) == totalExpBytesAll {
			if cf, oerr := os.Open(opts.TQ3Cache); oerr == nil {
				cacheFile = cf
				cacheValid = true
			}
		}
	}
	var cacheWriter *os.File
	var cacheBW *bufio.Writer
	if isTQ3 && opts.TQ3Cache != "" && !cacheValid {
		if err := os.MkdirAll(filepath.Dir(opts.TQ3Cache), 0o755); err == nil {
			if cf, cerr := os.Create(opts.TQ3Cache + ".tmp"); cerr == nil {
				cacheWriter = cf
				cacheBW = bufio.NewWriterSize(cf, 8<<20)
			}
		}
	}

	for li := 0; li < cfg.NumHiddenLayers; li++ {
		if m.layers[li].kind != 1 {
			continue
		}
		ly := &m.layers[li]
		slabBytes := uint64(m.slotsPerL) * m.layout.expertBytes
		if ly.expertSlab, err = m.alloc(slabBytes); err != nil {
			if cacheFile != nil { _ = cacheFile.Close() }
			if cacheWriter != nil { _ = cacheWriter.Close(); _ = os.Remove(opts.TQ3Cache + ".tmp") }
			return nil, err
		}

		if m.diskBacked {
			mp := fmt.Sprintf("backbone.layers.%d.mixer.switch_mlp", li)
			names := [6]string{mp + ".fc1.weight", mp + ".fc1.scales", mp + ".fc1.biases", mp + ".fc2.weight", mp + ".fc2.scales", mp + ".fc2.biases"}
			for idx, nm := range names {
				tm, ok := reader.Info(nm)
				if !ok {
					return nil, fmt.Errorf("missing tensor %q", nm)
				}
				ly.diskMeta[idx] = tm
			}
			inter := cfg.MoeIntermediateSize
			ly.f1WS = int64((inter * H / 8) * 4)
			ly.f1SBS = int64((inter * H / gs) * 2)
			ly.f2WS = int64((H * inter / 8) * 4)
			ly.f2SBS = int64((H * inter / gs) * 2)
			ly.lru = newExpertLRU(nExp, m.slotsPerL)
			// Pre-warm first slotsPerL experts using the single 5.25 MiB staging buffer.
			for e := 0; e < m.slotsPerL; e++ {
				if err := m.readExpertFromDisk(ly, e, m.missStageBuf); err != nil {
					return nil, err
				}
				dst := ly.expertSlab + uint64(e)*m.layout.expertBytes
				if err := checkCU("prewarm disk expert", d.htoD(dst, m.missStagePin, uintptr(m.layout.expertBytes))); err != nil {
					return nil, err
				}
				ly.lru.slotToExp[e] = e
				ly.lru.expToSlot[e] = e
			}
			continue
		}

		layerExpBytes := uint64(nExp) * m.layout.expertBytes
		wantPinned := !m.allResident
		var buf []byte
		if m.allResident {
			buf = make([]byte, layerExpBytes)
		} else {
			buf, ly.hostPinned = m.allocHostExperts(layerExpBytes, wantPinned)
		}

		if cacheValid {
			if _, err := io.ReadFull(cacheFile, buf); err != nil {
				_ = cacheFile.Close()
				return nil, fmt.Errorf("read tq3 cache layer %d: %w", li, err)
			}
		} else {
			mp := fmt.Sprintf("backbone.layers.%d.mixer.switch_mlp", li)
			fc1W, _, err := nhCUDAReadRaw(reader, mp+".fc1.weight"); if err != nil { return nil, err }
			fc1S, _, err := nhCUDAReadRaw(reader, mp+".fc1.scales"); if err != nil { return nil, err }
			fc1B, _, err := nhCUDAReadRaw(reader, mp+".fc1.biases"); if err != nil { return nil, err }
			fc2W, _, err := nhCUDAReadRaw(reader, mp+".fc2.weight"); if err != nil { return nil, err }
			fc2S, _, err := nhCUDAReadRaw(reader, mp+".fc2.scales"); if err != nil { return nil, err }
			fc2B, _, err := nhCUDAReadRaw(reader, mp+".fc2.biases"); if err != nil { return nil, err }

			inter := cfg.MoeIntermediateSize
			f1WS := (inter * H / 8) * 4
			f1SBS := (inter * H / gs) * 2
			f2WS := (H * inter / 8) * 4
			f2SBS := (H * inter / gs) * 2

			if isTQ3 {
				nWorkers := runtime.NumCPU()
				if nWorkers > 12 { nWorkers = 12 }
				if nWorkers < 1 { nWorkers = 1 }
				var wg sync.WaitGroup
				var firstErr atomic.Value
				jobs := make(chan int, nExp)
				for e := 0; e < nExp; e++ { jobs <- e }
				close(jobs)
				for w := 0; w < nWorkers; w++ {
					wg.Add(1)
					go func() {
						defer wg.Done()
						for e := range jobs {
							dst := buf[uint64(e)*m.layout.expertBytes : uint64(e+1)*m.layout.expertBytes]
							err := dequantMLX4AndPackTQ3Expert(
								fc1W[e*f1WS:(e+1)*f1WS], fc1S[e*f1SBS:(e+1)*f1SBS], fc1B[e*f1SBS:(e+1)*f1SBS],
								fc2W[e*f2WS:(e+1)*f2WS], fc2S[e*f2SBS:(e+1)*f2SBS], fc2B[e*f2SBS:(e+1)*f2SBS],
								H, inter, gs, m.layout, dst)
							if err != nil {
								firstErr.CompareAndSwap(nil, err)
							}
						}
					}()
				}
				wg.Wait()
				if v := firstErr.Load(); v != nil {
					if cacheWriter != nil { _ = cacheWriter.Close(); _ = os.Remove(opts.TQ3Cache + ".tmp") }
					return nil, v.(error)
				}
				if cacheBW != nil {
					if _, werr := cacheBW.Write(buf); werr == nil {
						_ = cacheBW.Flush()
						_ = cacheWriter.Sync()
					}
				}
			} else {
				for e := 0; e < nExp; e++ {
					dst := buf[uint64(e)*m.layout.expertBytes : uint64(e+1)*m.layout.expertBytes]
					copy(dst[m.layout.fc1WOff:], fc1W[e*f1WS:(e+1)*f1WS])
					copy(dst[m.layout.fc1SOff:], fc1S[e*f1SBS:(e+1)*f1SBS])
					copy(dst[m.layout.fc1BOff:], fc1B[e*f1SBS:(e+1)*f1SBS])
					copy(dst[m.layout.fc2WOff:], fc2W[e*f2WS:(e+1)*f2WS])
					copy(dst[m.layout.fc2SOff:], fc2S[e*f2SBS:(e+1)*f2SBS])
					copy(dst[m.layout.fc2BOff:], fc2B[e*f2SBS:(e+1)*f2SBS])
				}
			}
		}

		if m.allResident {
			if err := checkCU("upload full expert slab", d.htoD(ly.expertSlab, unsafe.Pointer(&buf[0]), uintptr(layerExpBytes))); err != nil {
				return nil, err
			}
			runtime.KeepAlive(buf)
		} else {
			ly.hostExperts = buf
			ly.lru = newExpertLRU(nExp, m.slotsPerL)
			// Pre-warm first slotsPerL experts into VRAM slab.
			if err := checkCU("prewarm expert slab", d.htoD(ly.expertSlab, unsafe.Pointer(&buf[0]), uintptr(slabBytes))); err != nil {
				return nil, err
			}
			for e := 0; e < m.slotsPerL; e++ {
				ly.lru.slotToExp[e] = e
				ly.lru.expToSlot[e] = e
			}
		}
	}

	if cacheFile != nil { _ = cacheFile.Close() }
	if cacheWriter != nil {
		if err := cacheBW.Flush(); err == nil {
			_ = cacheWriter.Close()
			_ = os.Rename(opts.TQ3Cache+".tmp", opts.TQ3Cache)
		} else {
			_ = cacheWriter.Close()
			_ = os.Remove(opts.TQ3Cache + ".tmp")
		}
	}

	m.loadMS = float64(time.Since(t0).Microseconds()) / 1000.0
	cleanup = false
	return m, nil
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func (m *ResidentCUDAModel) readExpertFromDisk(ly *nhCUDALayer, e int, dst []byte) error {
	if m.reader == nil {
		return fmt.Errorf("nemotronh cuda: disk reader closed")
	}
	offs := [6]uint64{m.layout.fc1WOff, m.layout.fc1SOff, m.layout.fc1BOff, m.layout.fc2WOff, m.layout.fc2SOff, m.layout.fc2BOff}
	strides := [6]int64{ly.f1WS, ly.f1SBS, ly.f1SBS, ly.f2WS, ly.f2SBS, ly.f2SBS}
	for i := 0; i < 6; i++ {
		tm := ly.diskMeta[i]
		f := m.reader.files[tm.Shard]
		if f == nil {
			return fmt.Errorf("nemotronh cuda: shard %q not open", tm.Shard)
		}
		n := strides[i]
		fileOff := tm.DataOffset + int64(e)*n
		buf := dst[offs[i] : offs[i]+uint64(n)]
		if _, err := f.ReadAt(buf, fileOff); err != nil && err != io.EOF {
			return fmt.Errorf("read expert %d tensor %s: %w", e, tm.Name, err)
		}
	}
	return nil
}

func (m *ResidentCUDAModel) closeLocked() {
	if m.closed {
		return
	}
	m.closed = true
	if m.ctx != 0 {
		if m.d.push(m.ctx) == 0 {
			var prev uintptr
			for i := range m.layers {
				ly := &m.layers[i]
				if ly.hostPinned && len(ly.hostExperts) > 0 && m.d.hostFree != nil {
					_ = m.d.hostFree(unsafe.Pointer(&ly.hostExperts[0]))
				}
				ly.hostExperts = nil
				for _, p := range []uint64{
					ly.normW, ly.inProj.w, ly.inProj.s, ly.inProj.b, ly.outProj.w, ly.outProj.s, ly.outProj.b,
					ly.convW, ly.convB, ly.aLog, ly.D, ly.dtBias, ly.mNormW, ly.convState, ly.ssmState,
					ly.gateWBF16, ly.eBias, ly.shUp.w, ly.shUp.s, ly.shUp.b, ly.shDown.w, ly.shDown.s, ly.shDown.b,
					ly.expertSlab, ly.qProj.w, ly.qProj.s, ly.qProj.b, ly.kProj.w, ly.kProj.s, ly.kProj.b,
					ly.vProj.w, ly.vProj.s, ly.vProj.b, ly.oProj.w, ly.oProj.s, ly.oProj.b,
					ly.kCache, ly.vCache, ly.kCodes, ly.kScales, ly.vCodes, ly.vScales,
				} {
					if p != 0 {
						_ = m.d.free(p)
					}
				}
			}
			for _, p := range []uint64{
				m.lmHead.w, m.lmHead.s, m.lmHead.b, m.normFW,
				m.dX, m.dNorm, m.dInProj, m.dConvOut, m.dMambaY, m.dMambaOut,
				m.dTopIdx, m.dTopW, m.dMoEAct, m.dShAct,
				m.dQ, m.dK, m.dV, m.dAttnOut, m.dSplitM, m.dSplitL, m.dSplitO,
				m.dLogits, m.dArgVals, m.dArgIdx, m.dOutTok,
			} {
				if p != 0 {
					_ = m.d.free(p)
				}
			}
			if m.embedPinPtr != nil {
				_ = m.d.hostFree(m.embedPinPtr)
				m.embedPinPtr = nil
			}
			if m.topIdxPin != nil {
				_ = m.d.hostFree(m.topIdxPin)
				m.topIdxPin = nil
			}
			if m.missStagePin != nil {
				_ = m.d.hostFree(m.missStagePin)
				m.missStagePin = nil
				m.missStageBuf = nil
			}
			if m.reader != nil {
				_ = m.reader.Close()
				m.reader = nil
			}
			for _, ev := range m.copyEvents {
				if ev != 0 { _ = m.d.evDes(ev) }
			}
			if m.copySt != 0 { _ = m.d.streamDes(m.copySt) }
			if m.computeSt != 0 { _ = m.d.streamDes(m.computeSt) }
			if m.mod != 0 { _ = m.d.unload(m.mod); m.mod = 0 }
			_ = m.d.pop(&prev)
		}
		_ = m.d.release(m.dev)
		m.ctx = 0
	}
	if m.lib != 0 {
		_ = purego.Dlclose(m.lib)
		m.lib = 0
	}
}

func (m *ResidentCUDAModel) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	m.closeLocked()
	return nil
}

func (m *ResidentCUDAModel) Reset() {
	_ = m.withCtx(func() error {
		cBytes := uint64(m.mConvDim * m.cfg.ConvKernel * 4)
		sBytes := uint64(m.mInter * m.cfg.SSMStateSize * 4)
		for i := range m.layers {
			if m.layers[i].kind == 0 {
				_ = m.zeroDevice(m.layers[i].convState, cBytes)
				_ = m.zeroDevice(m.layers[i].ssmState, sBytes)
			}
		}
		m.seqLen = 0
		return nil
	})
}

func (m *ResidentCUDAModel) encGEMV(mat nhDevMLX4, x, out uint64, flags int32) error {
	rows, cols, gs := mat.rows, mat.cols, mat.gs
	gx := uint32((rows + 3) / 4)
	return m.launchOn(m.kGEMV, m.computeSt, gx, 1, 1, 128, 1, 1,
		unsafe.Pointer(&mat.w), unsafe.Pointer(&mat.s), unsafe.Pointer(&mat.b),
		unsafe.Pointer(&x), unsafe.Pointer(&out),
		unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&gs), unsafe.Pointer(&flags))
}

func (m *ResidentCUDAModel) encExpert(slotPtr uint64, wVal float32, inter, hidden, gs int32) error {
	gx1 := uint32((inter + 3) / 4)
	gx2 := uint32((hidden + 3) / 4)
	if m.layout.isTQ3 {
		c1 := slotPtr + m.layout.fc1WOff
		s1 := slotPtr + m.layout.fc1SOff
		c2 := slotPtr + m.layout.fc2WOff
		s2 := slotPtr + m.layout.fc2SOff
		if err := m.launchOn(m.kTQ3FC1, m.computeSt, gx1, 1, 1, 128, 1, 1,
			unsafe.Pointer(&c1), unsafe.Pointer(&s1), unsafe.Pointer(&m.dNorm), unsafe.Pointer(&m.dMoEAct),
			unsafe.Pointer(&inter), unsafe.Pointer(&hidden)); err != nil {
			return err
		}
		return m.launchOn(m.kTQ3FC2, m.computeSt, gx2, 1, 1, 128, 1, 1,
			unsafe.Pointer(&c2), unsafe.Pointer(&s2), unsafe.Pointer(&m.dMoEAct), unsafe.Pointer(&m.dX),
			unsafe.Pointer(&hidden), unsafe.Pointer(&inter), unsafe.Pointer(&wVal))
	}
	w1 := slotPtr + m.layout.fc1WOff
	s1 := slotPtr + m.layout.fc1SOff
	b1 := slotPtr + m.layout.fc1BOff
	w2 := slotPtr + m.layout.fc2WOff
	s2 := slotPtr + m.layout.fc2SOff
	b2 := slotPtr + m.layout.fc2BOff
	if err := m.launchOn(m.kMLX4FC1, m.computeSt, gx1, 1, 1, 128, 1, 1,
		unsafe.Pointer(&w1), unsafe.Pointer(&s1), unsafe.Pointer(&b1),
		unsafe.Pointer(&m.dNorm), unsafe.Pointer(&m.dMoEAct),
		unsafe.Pointer(&inter), unsafe.Pointer(&hidden), unsafe.Pointer(&gs)); err != nil {
		return err
	}
	return m.launchOn(m.kMLX4FC2, m.computeSt, gx2, 1, 1, 128, 1, 1,
		unsafe.Pointer(&w2), unsafe.Pointer(&s2), unsafe.Pointer(&b2),
		unsafe.Pointer(&m.dMoEAct), unsafe.Pointer(&m.dX),
		unsafe.Pointer(&hidden), unsafe.Pointer(&inter), unsafe.Pointer(&gs), unsafe.Pointer(&wVal))
}

func (m *ResidentCUDAModel) forwardOneLocked(tokID int, pos int, runHead, wantLogits bool) (int, []float32, error) {
	H := int32(m.cfg.HiddenSize)
	eps := m.cfg.EffectiveRMSNormEps()
	dtMin, dtMax := m.cfg.EffectiveTimeStepLimit()
	if math.IsInf(float64(dtMax), 1) || math.IsNaN(float64(dtMax)) {
		dtMax = 1e30
	}
	gs := int32(m.gs)

	// Host embedding lookup -> pinned H2D (~10.5 KiB).
	if err := MLX4AffineDequantRow(m.embedMatrix, tokID, m.embedRowF32); err != nil {
		return 0, nil, err
	}
	if err := checkCU("embed HtoDAsync", m.d.htoDAsync(m.dX, m.embedPinPtr, uintptr(m.cfg.HiddenSize*4), m.computeSt)); err != nil {
		return 0, nil, err
	}

	one := int32(1)
	topK := m.cfg.NumExpertsPerTok
	topWHost := make([]float32, topK)
	topIdxSlice := unsafe.Slice((*int32)(m.topIdxPin), topK)

	for li := 0; li < m.cfg.NumHiddenLayers; li++ {
		ly := &m.layers[li]
		if err := m.launchOn(m.kRMS, m.computeSt, 1, 1, 1, 256, 1, 1,
			unsafe.Pointer(&m.dX), unsafe.Pointer(&ly.normW), unsafe.Pointer(&m.dNorm),
			unsafe.Pointer(&H), unsafe.Pointer(&eps)); err != nil {
			return 0, nil, err
		}
		if ly.kind == 0 {
			if err := m.encGEMV(ly.inProj, m.dNorm, m.dInProj, 0); err != nil { return 0, nil, err }
			convDim := int32(m.mConvDim)
			convK := int32(m.cfg.ConvKernel)
			inter := int32(m.mInter)
			inStride := int32(m.mInProj)
			if err := m.launchOn(m.kConvB, m.computeSt, uint32((m.mConvDim+127)/128), 1, 1, 128, 1, 1,
				unsafe.Pointer(&ly.convState), unsafe.Pointer(&m.dInProj),
				unsafe.Pointer(&ly.convW), unsafe.Pointer(&ly.convB), unsafe.Pointer(&m.dConvOut),
				unsafe.Pointer(&convDim), unsafe.Pointer(&convK), unsafe.Pointer(&inter),
				unsafe.Pointer(&inStride), unsafe.Pointer(&one)); err != nil { return 0, nil, err }
			mHeads := int32(m.cfg.MambaNumHeads)
			mHD := int32(m.cfg.MambaHeadDim)
			mSt := int32(m.cfg.SSMStateSize)
			mGrp := int32(m.cfg.NGroups)
			if err := m.launchOn(m.kMambaB, m.computeSt, uint32(mHeads), uint32((mHD+3)/4), 1, 128, 1, 1,
				unsafe.Pointer(&ly.ssmState), unsafe.Pointer(&m.dConvOut), unsafe.Pointer(&m.dInProj),
				unsafe.Pointer(&ly.dtBias), unsafe.Pointer(&ly.aLog), unsafe.Pointer(&ly.D), unsafe.Pointer(&m.dMambaY),
				unsafe.Pointer(&mHeads), unsafe.Pointer(&mHD), unsafe.Pointer(&mSt), unsafe.Pointer(&mGrp),
				unsafe.Pointer(&inter), unsafe.Pointer(&convDim), unsafe.Pointer(&inStride), unsafe.Pointer(&one),
				unsafe.Pointer(&dtMin), unsafe.Pointer(&dtMax)); err != nil { return 0, nil, err }
			gSz := int32(m.mInter / m.cfg.NGroups)
			if err := m.launchOn(m.kGatedNormB, m.computeSt, uint32(mGrp), 1, 1, 256, 1, 1,
				unsafe.Pointer(&m.dMambaY), unsafe.Pointer(&m.dInProj), unsafe.Pointer(&ly.mNormW), unsafe.Pointer(&m.dMambaOut),
				unsafe.Pointer(&inter), unsafe.Pointer(&gSz), unsafe.Pointer(&inStride), unsafe.Pointer(&one), unsafe.Pointer(&eps)); err != nil {
				return 0, nil, err
			}
			if err := m.encGEMV(ly.outProj, m.dMambaOut, m.dX, 2); err != nil { return 0, nil, err }
		} else if ly.kind == 1 {
			nExp := int32(m.cfg.NRoutedExperts)
			tk := int32(topK)
			normTk := int32(0)
			if m.cfg.NormTopkProb { normTk = 1 }
			rScale := float32(m.cfg.RoutedScalingFactor)
			if err := m.launchOn(m.kRouter, m.computeSt, 1, 1, 1, 256, 1, 1,
				unsafe.Pointer(&ly.gateWBF16), unsafe.Pointer(&ly.eBias), unsafe.Pointer(&m.dNorm),
				unsafe.Pointer(&m.dTopIdx), unsafe.Pointer(&m.dTopW),
				unsafe.Pointer(&nExp), unsafe.Pointer(&H), unsafe.Pointer(&tk), unsafe.Pointer(&normTk), unsafe.Pointer(&rScale)); err != nil {
				return 0, nil, err
			}
			if err := checkCU("dtoH topIdx", m.d.dtoHAsync(m.topIdxPin, m.dTopIdx, uintptr(topK*4), m.computeSt)); err != nil { return 0, nil, err }
			if err := checkCU("dtoH topW", m.d.dtoHAsync(unsafe.Pointer(&topWHost[0]), m.dTopW, uintptr(topK*4), m.computeSt)); err != nil { return 0, nil, err }
			if err := checkCU("sync router", m.d.streamSync(m.computeSt)); err != nil { return 0, nil, err }

			inter := int32(m.cfg.MoeIntermediateSize)
			if m.allResident {
				// Zero-miss path: run shared + all Top-K experts directly.
				if err := m.encGEMV(ly.shUp, m.dNorm, m.dShAct, 1); err != nil { return 0, nil, err }
				if err := m.encGEMV(ly.shDown, m.dShAct, m.dX, 6); err != nil { return 0, nil, err }
				for k := 0; k < topK; k++ {
					e := int(topIdxSlice[k])
					slotPtr := ly.expertSlab + uint64(e)*m.layout.expertBytes
					if err := m.encExpert(slotPtr, topWHost[k], inter, H, gs); err != nil { return 0, nil, err }
				}
			} else {
				// LRU cache + async H2D overlap!
				type item struct {
					slot int
					w    float32
					ev   uintptr
				}
				protected := make(map[int]bool, topK)
				for k := 0; k < topK; k++ {
					protected[int(topIdxSlice[k])] = true
				}
				hits := make([]item, 0, topK)
				misses := make([]item, 0, topK)
				for k := 0; k < topK; k++ {
					e := int(topIdxSlice[k])
					if s := ly.lru.lookupHit(e); s >= 0 {
						atomic.AddInt64(&m.cacheHits, 1)
						hits = append(hits, item{slot: s, w: topWHost[k]})
					} else {
						atomic.AddInt64(&m.cacheMisses, 1)
						s = ly.lru.evictAndInsert(e, protected)
						ev := m.copyEvents[len(misses)%len(m.copyEvents)]
						dst := ly.expertSlab + uint64(s)*m.layout.expertBytes
						if m.diskBacked {
							// Ensure prior async H2D from missStagePin has completed before overwriting.
							if len(misses) > 0 {
								if err := checkCU("sync copyStage", m.d.streamSync(m.copySt)); err != nil {
									return 0, nil, err
								}
							}
							if err := m.readExpertFromDisk(ly, e, m.missStageBuf); err != nil {
								return 0, nil, err
							}
							if err := checkCU("disk expert H2DAsync", m.d.htoDAsync(dst, m.missStagePin, uintptr(m.layout.expertBytes), m.copySt)); err != nil {
								return 0, nil, err
							}
						} else {
							src := unsafe.Pointer(&ly.hostExperts[uint64(e)*m.layout.expertBytes])
							if err := checkCU("expert H2DAsync", m.d.htoDAsync(dst, src, uintptr(m.layout.expertBytes), m.copySt)); err != nil {
								return 0, nil, err
							}
						}
						if err := checkCU("eventRecord", m.d.evRec(ev, m.copySt)); err != nil { return 0, nil, err }
						misses = append(misses, item{slot: s, w: topWHost[k], ev: ev})
					}
				}
				// Overlap shared expert + hits on computeStream while copyStream fetches misses!
				if err := m.encGEMV(ly.shUp, m.dNorm, m.dShAct, 1); err != nil { return 0, nil, err }
				if err := m.encGEMV(ly.shDown, m.dShAct, m.dX, 6); err != nil { return 0, nil, err }
				for _, it := range hits {
					slotPtr := ly.expertSlab + uint64(it.slot)*m.layout.expertBytes
					if err := m.encExpert(slotPtr, it.w, inter, H, gs); err != nil { return 0, nil, err }
				}
				for _, it := range misses {
					if err := checkCU("streamWaitEvent", m.d.streamWait(m.computeSt, it.ev, 0)); err != nil { return 0, nil, err }
					slotPtr := ly.expertSlab + uint64(it.slot)*m.layout.expertBytes
					if err := m.encExpert(slotPtr, it.w, inter, H, gs); err != nil { return 0, nil, err }
				}
			}
		} else {
			if err := m.encGEMV(ly.qProj, m.dNorm, m.dQ, 0); err != nil { return 0, nil, err }
			if err := m.encGEMV(ly.kProj, m.dNorm, m.dK, 0); err != nil { return 0, nil, err }
			if err := m.encGEMV(ly.vProj, m.dNorm, m.dV, 0); err != nil { return 0, nil, err }

			posI := int32(pos)
			nQ := int32(m.cfg.NumAttentionHeads)
			nKV := int32(m.cfg.NumKeyValueHeads)
			hd := int32(m.cfg.HeadDim)
			kvDim := int32(m.cfg.NumKeyValueHeads * m.cfg.HeadDim)
			scale := float32(1.0 / math.Sqrt(float64(m.cfg.HeadDim)))
			seqLen := pos + 1
			nSplits := int32(1)
			if seqLen >= 128 {
				nSplits = int32((seqLen + 63) / 64)
				if nSplits > int32(m.maxSplits) { nSplits = int32(m.maxSplits) }
			}
			if m.kvBits == 4 {
				nGrpTok := (m.cfg.NumKeyValueHeads * m.cfg.HeadDim) / 16
				if err := m.launchOn(m.kKVAppQ4, m.computeSt, uint32((nGrpTok+15)/16), 1, 1, 16, 1, 1,
					unsafe.Pointer(&m.dK), unsafe.Pointer(&m.dV),
					unsafe.Pointer(&ly.kCodes), unsafe.Pointer(&ly.kScales),
					unsafe.Pointer(&ly.vCodes), unsafe.Pointer(&ly.vScales),
					unsafe.Pointer(&posI), unsafe.Pointer(&nKV), unsafe.Pointer(&hd)); err != nil { return 0, nil, err }
				if err := m.launchOn(m.kGQASplitQ4, m.computeSt, uint32((nQ+3)/4), uint32(nSplits), 1, 128, 1, 1,
					unsafe.Pointer(&m.dQ),
					unsafe.Pointer(&ly.kCodes), unsafe.Pointer(&ly.kScales),
					unsafe.Pointer(&ly.vCodes), unsafe.Pointer(&ly.vScales),
					unsafe.Pointer(&m.dSplitM), unsafe.Pointer(&m.dSplitL), unsafe.Pointer(&m.dSplitO),
					unsafe.Pointer(&posI), unsafe.Pointer(&nQ), unsafe.Pointer(&nKV), unsafe.Pointer(&hd),
					unsafe.Pointer(&scale), unsafe.Pointer(&nSplits)); err != nil { return 0, nil, err }
			} else {
				if err := m.launchOn(m.kKVAppFP16, m.computeSt, uint32((kvDim+127)/128), 1, 1, 128, 1, 1,
					unsafe.Pointer(&m.dK), unsafe.Pointer(&m.dV),
					unsafe.Pointer(&ly.kCache), unsafe.Pointer(&ly.vCache),
					unsafe.Pointer(&posI), unsafe.Pointer(&kvDim)); err != nil { return 0, nil, err }
				if err := m.launchOn(m.kGQASplitFP16, m.computeSt, uint32((nQ+3)/4), uint32(nSplits), 1, 128, 1, 1,
					unsafe.Pointer(&m.dQ), unsafe.Pointer(&ly.kCache), unsafe.Pointer(&ly.vCache),
					unsafe.Pointer(&m.dSplitM), unsafe.Pointer(&m.dSplitL), unsafe.Pointer(&m.dSplitO),
					unsafe.Pointer(&posI), unsafe.Pointer(&nQ), unsafe.Pointer(&nKV), unsafe.Pointer(&hd),
					unsafe.Pointer(&scale), unsafe.Pointer(&nSplits)); err != nil { return 0, nil, err }
			}
			if err := m.launchOn(m.kGQAComb, m.computeSt, uint32(nQ), 1, 1, uint32(hd), 1, 1,
				unsafe.Pointer(&m.dSplitM), unsafe.Pointer(&m.dSplitL), unsafe.Pointer(&m.dSplitO),
				unsafe.Pointer(&m.dAttnOut),
				unsafe.Pointer(&nQ), unsafe.Pointer(&hd), unsafe.Pointer(&nSplits)); err != nil { return 0, nil, err }
			if err := m.encGEMV(ly.oProj, m.dAttnOut, m.dX, 2); err != nil { return 0, nil, err }
		}
	}

	if !runHead {
		if err := checkCU("streamSync", m.d.streamSync(m.computeSt)); err != nil {
			return 0, nil, err
		}
		return 0, nil, nil
	}

	if err := m.launchOn(m.kRMS, m.computeSt, 1, 1, 1, 256, 1, 1,
		unsafe.Pointer(&m.dX), unsafe.Pointer(&m.normFW), unsafe.Pointer(&m.dNorm),
		unsafe.Pointer(&H), unsafe.Pointer(&eps)); err != nil {
		return 0, nil, err
	}
	vocab := int32(m.cfg.VocabSize)
	wl := int32(0)
	if wantLogits { wl = 1 }
	if err := m.launchOn(m.kLMS1, m.computeSt, uint32(m.lmTGs), 1, 1, 128, 1, 1,
		unsafe.Pointer(&m.lmHead.w), unsafe.Pointer(&m.lmHead.s), unsafe.Pointer(&m.lmHead.b),
		unsafe.Pointer(&m.dNorm), unsafe.Pointer(&m.dLogits), unsafe.Pointer(&m.dArgVals), unsafe.Pointer(&m.dArgIdx),
		unsafe.Pointer(&vocab), unsafe.Pointer(&H), unsafe.Pointer(&gs), unsafe.Pointer(&wl)); err != nil {
		return 0, nil, err
	}
	cnt := int32(m.lmTGs)
	if err := m.launchOn(m.kArgS2, m.computeSt, 1, 1, 1, 256, 1, 1,
		unsafe.Pointer(&m.dArgVals), unsafe.Pointer(&m.dArgIdx), unsafe.Pointer(&m.dOutTok), unsafe.Pointer(&cnt)); err != nil {
		return 0, nil, err
	}
	var outTok int32
	if err := checkCU("dtoH outTok", m.d.dtoHAsync(unsafe.Pointer(&outTok), m.dOutTok, 4, m.computeSt)); err != nil {
		return 0, nil, err
	}
	var logits []float32
	if wantLogits {
		logits = make([]float32, m.cfg.VocabSize)
		if err := checkCU("dtoH logits", m.d.dtoHAsync(unsafe.Pointer(&logits[0]), m.dLogits, uintptr(m.cfg.VocabSize*4), m.computeSt)); err != nil {
			return 0, nil, err
		}
	}
	if err := checkCU("streamSync final", m.d.streamSync(m.computeSt)); err != nil {
		return 0, nil, err
	}
	return int(outTok), logits, nil
}

// StepToken executes one full 52-layer forward pass on CUDA.
func (m *ResidentCUDAModel) StepToken(tokID int, wantLogits bool) (int, []float32, error) {
	if tokID < 0 || tokID >= m.cfg.VocabSize {
		return 0, nil, fmt.Errorf("nemotronh cuda: token %d out of [0,%d)", tokID, m.cfg.VocabSize)
	}
	var outTok int
	var logits []float32
	err := m.withCtx(func() error {
		if m.seqLen >= m.maxCtx {
			return fmt.Errorf("nemotronh cuda: context full (%d >= %d)", m.seqLen, m.maxCtx)
		}
		var ferr error
		outTok, logits, ferr = m.forwardOneLocked(tokID, m.seqLen, true, wantLogits)
		if ferr == nil {
			m.seqLen++
		}
		return ferr
	})
	return outTok, logits, err
}

// PrefillTokens runs all prompt tokens skipping norm_f + lm_head on non-final tokens.
func (m *ResidentCUDAModel) PrefillTokens(tokIDs []int, wantLogits bool) (int, []float32, error) {
	if len(tokIDs) == 0 {
		return 0, nil, fmt.Errorf("nemotronh cuda: empty prefill tokens")
	}
	var outTok int
	var logits []float32
	err := m.withCtx(func() error {
		if m.seqLen+len(tokIDs) > m.maxCtx {
			return fmt.Errorf("nemotronh cuda: context full (%d+%d > %d)", m.seqLen, len(tokIDs), m.maxCtx)
		}
		for i, id := range tokIDs {
			if id < 0 || id >= m.cfg.VocabSize {
				return fmt.Errorf("nemotronh cuda: token %d out of [0,%d)", id, m.cfg.VocabSize)
			}
			isLast := (i == len(tokIDs)-1)
			t, l, ferr := m.forwardOneLocked(id, m.seqLen, isLast, isLast && wantLogits)
			if ferr != nil {
				return ferr
			}
			m.seqLen++
			if isLast {
				outTok = t
				logits = l
			}
		}
		return nil
	})
	return outTok, logits, err
}
