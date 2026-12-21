//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

const (
	visionMinResidentFreeVRAM = uint64(2560) << 20 // 2.5 GiB
	visionAlignBytes          = uint64(256)
)

const visionCUDASrc = `
__device__ __forceinline__ float vis_bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ float vis_decode_ue8m0(unsigned char b) {
    if (b == 0xffu) return 0.0f;
    return __uint_as_float(((unsigned int)b) << 23);
}

__device__ __forceinline__ float vis_decode_fp8_e4m3(unsigned char raw) {
    unsigned int mag = (unsigned int)(raw & 0x7fu);
    if (mag == 0x7fu) return 0.0f;
    unsigned int e = (mag >> 3) & 0x0fu;
    unsigned int m = mag & 0x07u;
    if (e == 0u) {
        if (m == 0u) return 0.0f;
        float v = (float)m * (1.0f / 512.0f);
        return (raw & 0x80u) ? -v : v;
    }
    unsigned int s = ((unsigned int)(raw & 0x80u)) << 24;
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ float vis_decode_ue4m3(unsigned char raw) {
    unsigned int b = (unsigned int)(raw & 0x7fu);
    if (b == 0x7fu) return 0.0f;
    unsigned int e = b >> 3;
    if (e == 0u) return (float)b * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23) | ((b & 7u) << 20));
}

__device__ __forceinline__ float vis_decode_e2m1(unsigned int n) {
    const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[n & 15u];
}

__device__ __forceinline__ float vis_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

extern "C" __global__ void vision_add_pos_f32(
    float* __restrict__ x,
    const float* __restrict__ posTable,
    int gridH, int gridW, int peH, int peW, int H)
{
    int p = blockIdx.x;
    int row = p / gridH;
    int col = p % gridH;
    float srcY = (float(row) + 0.5f) * float(peH) / float(gridW) - 0.5f;
    float srcX = (float(col) + 0.5f) * float(peW) / float(gridH) - 0.5f;
    float fy = floorf(srcY);
    float fx = floorf(srcX);
    float wy1 = srcY - fy;
    float wy0 = 1.0f - wy1;
    float wx1 = srcX - fx;
    float wx0 = 1.0f - wx1;
    int iy0 = (int)fy;
    int ix0 = (int)fx;
    float* dst = x + (size_t)p * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float acc = 0.0f;
        for (int dy = 0; dy < 2; ++dy) {
            int iy = iy0 + dy;
            if (iy < 0 || iy >= peH) continue;
            float wy = (dy == 0) ? wy0 : wy1;
            for (int dx = 0; dx < 2; ++dx) {
                int ix = ix0 + dx;
                if (ix < 0 || ix >= peW) continue;
                float wx = (dx == 0) ? wx0 : wx1;
                acc = fmaf(posTable[(size_t)(iy * peW + ix) * H + d], wy * wx, acc);
            }
        }
        dst[d] += acc;
    }
}

extern "C" __global__ void vision_rope_2d_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    int gridH, int gridW, int nHeads, int headDim, float theta)
{
    int p = blockIdx.x;
    int h = blockIdx.y;
    int i = threadIdx.x;
    int halfHD = headDim >> 1;
    if (i >= halfHD) return;
    int qtrHD = headDim >> 2;
    int gy = p / gridW;
    int gx = p - gy * gridW;
    float pos = (i < qtrHD) ? float(gx + 1) : float(gy + 1);
    int fi = (i < qtrHD) ? i : (i - qtrHD);
    float invF = 1.0f / powf(theta, float(2 * fi) / float(halfHD));
    float angle = pos * invF;
    float c = cosf(angle);
    float s = sinf(angle);
    size_t base = ((size_t)p * nHeads + h) * headDim;
    float q0 = q[base + i], q1 = q[base + i + halfHD];
    q[base + i] = q0 * c - q1 * s;
    q[base + i + halfHD] = q1 * c + q0 * s;
    float k0 = k[base + i], k1 = k[base + i + halfHD];
    k[base + i] = k0 * c - k1 * s;
    k[base + i + halfHD] = k1 * c + k0 * s;
}

extern "C" __global__ void vision_rmsnorm_unit_f32(
    float* __restrict__ x,
    int H, float eps)
{
    __shared__ float sWarp[8];
    __shared__ float sInv;
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float* xr = x + (size_t)row * H;

    float sum = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = xr[i];
        sum = fmaf(v, v, sum);
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane == 0) sWarp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sWarp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sInv = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    float inv = sInv;
    for (int i = tid; i < H; i += blockDim.x) xr[i] *= inv;
}

extern "C" __global__ void vision_layernorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int H, float eps)
{
    __shared__ float sWarp[8];
    __shared__ float sMean;
    __shared__ float sInv;
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const float* xr = x + (size_t)row * H;
    float* orow = out + (size_t)row * H;

    float sum = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) sum += xr[i];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane == 0) sWarp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sWarp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sMean = v / (float)H;
    }
    __syncthreads();
    float mean = sMean;

    float var = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float d = xr[i] - mean;
        var = fmaf(d, d, var);
    }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
    if (lane == 0) sWarp[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sWarp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sInv = 1.0f / sqrtf(v / (float)H + eps);
    }
    __syncthreads();
    float inv = sInv;

    for (int i = tid; i < H; i += blockDim.x) {
        orow[i] = fmaf((xr[i] - mean) * inv, w[i], b[i]);
    }
}

extern "C" __global__ void vision_add_f32(float* __restrict__ x, const float* __restrict__ delta, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += delta[i];
}

extern "C" __global__ void vision_merge_2d_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int gridH, int gridW, int ms, int H)
{
    int mW = gridW / ms;
    int mergedIdx = blockIdx.x;
    int my = mergedIdx / mW;
    int mx = mergedIdx - my * mW;
    int mergeFactor = ms * ms;
    int mergeDim = mergeFactor * H;
    float* dst = out + (size_t)mergedIdx * mergeDim;
    for (int dy = 0; dy < ms; ++dy) {
        for (int dx = 0; dx < ms; ++dx) {
            int sub = dy * ms + dx;
            const float* src = x + (size_t)((my * ms + dy) * gridW + (mx * ms + dx)) * H;
            for (int d = threadIdx.x; d < H; d += blockDim.x) {
                dst[d * mergeFactor + sub] = src[d];
            }
        }
    }
}

extern "C" __global__ void vision_bf16_gemm_f32(
    const float* __restrict__ x,
    const unsigned short* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int B, int N, int K, int hasBias, int applyGelu)
{
    __shared__ float As[16][65];
    __shared__ float Bs[16][65];
    int tid = threadIdx.x;
    int ty = tid >> 4;
    int tx = tid & 15;
    int bm = blockIdx.y * 64;
    int bn = blockIdx.x * 64;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int idx = tid + t * 256;
            int row = idx >> 4;
            int kl = idx & 15;
            int m = bm + row;
            int n = bn + row;
            int k = k0 + kl;
            As[kl][row] = (m < B && k < K) ? x[(size_t)m * K + k] : 0.0f;
            Bs[kl][row] = (n < N && k < K) ? vis_bf16_to_f32(w[(size_t)n * K + k]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kl = 0; kl < 16; ++kl) {
            float a0 = As[kl][ty * 4 + 0];
            float a1 = As[kl][ty * 4 + 1];
            float a2 = As[kl][ty * 4 + 2];
            float a3 = As[kl][ty * 4 + 3];
            float b0 = Bs[kl][tx * 4 + 0];
            float b1 = Bs[kl][tx * 4 + 1];
            float b2 = Bs[kl][tx * 4 + 2];
            float b3 = Bs[kl][tx * 4 + 3];
            acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
            acc[2][0] = fmaf(a2, b0, acc[2][0]); acc[2][1] = fmaf(a2, b1, acc[2][1]);
            acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a2, b3, acc[2][3]);
            acc[3][0] = fmaf(a3, b0, acc[3][0]); acc[3][1] = fmaf(a3, b1, acc[3][1]);
            acc[3][2] = fmaf(a3, b2, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m = bm + ty * 4 + i;
        if (m >= B) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int n = bn + tx * 4 + j;
            if (n >= N) continue;
            float v = acc[i][j];
            if (hasBias) v += bias[n];
            if (applyGelu) v = vis_gelu(v);
            out[(size_t)m * N + n] = v;
        }
    }
}

extern "C" __global__ void vision_mxfp8_gemm_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int B, int N, int K, int hasBias, int applyGelu)
{
    __shared__ float As[32][65];
    __shared__ float Bs[32][65];
    int tid = threadIdx.x;
    int ty = tid >> 4;
    int tx = tid & 15;
    int bm = blockIdx.y * 64;
    int bn = blockIdx.x * 64;
    int nGroups = K >> 5;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    int nlB = tid >> 2;
    int subB = tid & 3;
    int kl0B = subB << 3;
    int nB = bn + nlB;

    for (int k0 = 0; k0 < K; k0 += 32) {
        int g = k0 >> 5;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int idx = tid + t * 256;
            int ml = idx >> 5;
            int kl = idx & 31;
            int m = bm + ml;
            int k = k0 + kl;
            As[kl][ml] = (m < B && k < K) ? x[(size_t)m * K + k] : 0.0f;
        }

        if (nB < N) {
            float sc = (g < nGroups) ? vis_decode_ue8m0(scales[(size_t)nB * nGroups + g]) : 0.0f;
            const unsigned char* wp = w + (size_t)nB * K + k0 + kl0B;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int k = k0 + kl0B + j;
                Bs[kl0B + j][nlB] = (k < K) ? vis_decode_fp8_e4m3(wp[j]) * sc : 0.0f;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) Bs[kl0B + j][nlB] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kl = 0; kl < 32; ++kl) {
            float a0 = As[kl][ty * 4 + 0];
            float a1 = As[kl][ty * 4 + 1];
            float a2 = As[kl][ty * 4 + 2];
            float a3 = As[kl][ty * 4 + 3];
            float b0 = Bs[kl][tx * 4 + 0];
            float b1 = Bs[kl][tx * 4 + 1];
            float b2 = Bs[kl][tx * 4 + 2];
            float b3 = Bs[kl][tx * 4 + 3];
            acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
            acc[2][0] = fmaf(a2, b0, acc[2][0]); acc[2][1] = fmaf(a2, b1, acc[2][1]);
            acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a2, b3, acc[2][3]);
            acc[3][0] = fmaf(a3, b0, acc[3][0]); acc[3][1] = fmaf(a3, b1, acc[3][1]);
            acc[3][2] = fmaf(a3, b2, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m = bm + ty * 4 + i;
        if (m >= B) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int n = bn + tx * 4 + j;
            if (n >= N) continue;
            float v = acc[i][j];
            if (hasBias) v += bias[n];
            if (applyGelu) v = vis_gelu(v);
            out[(size_t)m * N + n] = v;
        }
    }
}

extern "C" __global__ void vision_nvfp4_gemm_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w,
    const unsigned char* __restrict__ scales,
    float scale2,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int B, int N, int K, int hasBias, int applyGelu)
{
    __shared__ float As[32][65];
    __shared__ float Bs[32][65];
    int tid = threadIdx.x;
    int ty = tid >> 4;
    int tx = tid & 15;
    int bm = blockIdx.y * 64;
    int bn = blockIdx.x * 64;
    int nGroups = K >> 4;
    int bpr = K >> 1;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    int nlB = tid >> 2;
    int subB = tid & 3;
    int kl0B = subB << 3;
    int nB = bn + nlB;

    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int idx = tid + t * 256;
            int ml = idx >> 5;
            int kl = idx & 31;
            int m = bm + ml;
            int k = k0 + kl;
            As[kl][ml] = (m < B && k < K) ? x[(size_t)m * K + k] : 0.0f;
        }

        if (nB < N) {
            int g = (k0 + kl0B) >> 4;
            float sc = (g < nGroups) ? vis_decode_ue4m3(scales[(size_t)nB * nGroups + g]) * scale2 : 0.0f;
            const unsigned char* wp = w + (size_t)nB * bpr + ((k0 + kl0B) >> 1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int k = k0 + kl0B + j * 2;
                if (k < K) {
                    unsigned char bv = wp[j];
                    Bs[kl0B + j * 2 + 0][nlB] = vis_decode_e2m1(bv & 0x0fu) * sc;
                    Bs[kl0B + j * 2 + 1][nlB] = (k + 1 < K) ? vis_decode_e2m1(bv >> 4) * sc : 0.0f;
                } else {
                    Bs[kl0B + j * 2 + 0][nlB] = 0.0f;
                    Bs[kl0B + j * 2 + 1][nlB] = 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) Bs[kl0B + j][nlB] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kl = 0; kl < 32; ++kl) {
            float a0 = As[kl][ty * 4 + 0];
            float a1 = As[kl][ty * 4 + 1];
            float a2 = As[kl][ty * 4 + 2];
            float a3 = As[kl][ty * 4 + 3];
            float b0 = Bs[kl][tx * 4 + 0];
            float b1 = Bs[kl][tx * 4 + 1];
            float b2 = Bs[kl][tx * 4 + 2];
            float b3 = Bs[kl][tx * 4 + 3];
            acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
            acc[2][0] = fmaf(a2, b0, acc[2][0]); acc[2][1] = fmaf(a2, b1, acc[2][1]);
            acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a2, b3, acc[2][3]);
            acc[3][0] = fmaf(a3, b0, acc[3][0]); acc[3][1] = fmaf(a3, b1, acc[3][1]);
            acc[3][2] = fmaf(a3, b2, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m = bm + ty * 4 + i;
        if (m >= B) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int n = bn + tx * 4 + j;
            if (n >= N) continue;
            float v = acc[i][j];
            if (hasBias) v += bias[n];
            if (applyGelu) v = vis_gelu(v);
            out[(size_t)m * N + n] = v;
        }
    }
}

extern "C" __global__ void vision_mha_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int nP, int nHeads, int headDim, float scale, int BC)
{
    extern __shared__ float smem[];
    float* sK = smem;
    float* sV = sK + (size_t)BC * headDim;
    float* sQ = sV + (size_t)BC * headDim;
    float* sO = sQ + (size_t)4 * headDim;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int qIdx = blockIdx.x * 4 + warp;
    int h = blockIdx.y;
    int H = nHeads * headDim;
    int hOff = h * headDim;
    int validQ = (qIdx < nP);

    if (validQ) {
        const float* qp = q + (size_t)qIdx * H + hOff;
        float* sq = sQ + (size_t)warp * headDim;
        float* so = sO + (size_t)warp * headDim;
        for (int d = lane; d < headDim; d += 32) {
            sq[d] = qp[d];
            so[d] = 0.0f;
        }
    }
    __syncthreads();

    float m = -1e30f;
    float l = 0.0f;

    for (int j0 = 0; j0 < nP; j0 += BC) {
        int kCount = nP - j0;
        if (kCount > BC) kCount = BC;
        int totalKV = kCount * headDim;
        for (int idx = tid; idx < totalKV; idx += 128) {
            int bc = idx / headDim;
            int d = idx - bc * headDim;
            size_t gOff = (size_t)(j0 + bc) * H + hOff + d;
            sK[idx] = k[gOff];
            sV[idx] = v[gOff];
        }
        __syncthreads();

        if (validQ) {
            float* sq = sQ + (size_t)warp * headDim;
            float* so = sO + (size_t)warp * headDim;
            float myScore = -1e30f;
            float tileMax = -1e30f;
            for (int bc = 0; bc < kCount; ++bc) {
                const float* sk = sK + (size_t)bc * headDim;
                float dot = 0.0f;
                for (int dBase = 0; dBase < headDim; dBase += 32) {
                    int d = dBase + lane;
                    float prod = (d < headDim) ? sq[d] * sk[d] : 0.0f;
                    for (int off = 16; off > 0; off >>= 1)
                        prod += __shfl_xor_sync(0xffffffffu, prod, off);
                    dot += prod;
                }
                float sc = dot * scale;
                if (lane == bc) myScore = sc;
                if (sc > tileMax) tileMax = sc;
            }
            float mNew = (j0 == 0) ? tileMax : fmaxf(m, tileMax);
            float alpha = (j0 == 0) ? 0.0f : expf(m - mNew);
            float myP = (lane < kCount) ? expf(myScore - mNew) : 0.0f;
            float tileSum = myP;
            for (int off = 16; off > 0; off >>= 1)
                tileSum += __shfl_xor_sync(0xffffffffu, tileSum, off);
            l = l * alpha + tileSum;
            m = mNew;

            for (int dBase = 0; dBase < headDim; dBase += 32) {
                int d = dBase + lane;
                float ov = (d < headDim) ? so[d] * alpha : 0.0f;
                for (int bc = 0; bc < kCount; ++bc) {
                    float p = __shfl_sync(0xffffffffu, myP, bc);
                    if (d < headDim) ov = fmaf(p, sV[(size_t)bc * headDim + d], ov);
                }
                if (d < headDim) so[d] = ov;
            }
        }
        __syncthreads();
    }

    if (validQ) {
        float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* so = sO + (size_t)warp * headDim;
        float* op = out + (size_t)qIdx * H + hOff;
        for (int d = lane; d < headDim; d += 32) {
            op[d] = so[d] * invL;
        }
    }
}
`

func init() {
	initVisionAccel = func(v *RealVisionTower) (visionAccelerator, error) {
		return newVisionCUDAAccel(v, false)
	}
}

type visCUDALinear struct {
	kind    string
	rows    int
	cols    int
	scale2  float32
	hasBias bool
	wDev    uint64
	scDev   uint64
	bDev    uint64
	owned   bool // true if wDev/scDev/bDev were individually allocated
}

type visCUDALayer struct {
	norm1W, norm1B uint64
	norm2W, norm2B uint64
	q, k, v, proj  visCUDALinear
	fc1, fc2       visCUDALinear
	baseDev        uint64
}

type visionCUDAAccel struct {
	mu      sync.Mutex
	v       *RealVisionTower
	d       nvfp4Driver
	lib     uintptr
	ctx     uintptr
	dev     int32
	module  uintptr
	info    CUDAHardwareInfo
	kAddPos      uintptr
	kRoPE2D      uintptr
	kLN          uintptr
	kRMSNormUnit uintptr
	kAdd         uintptr
	kMerge  uintptr
	kBF16   uintptr
	kMXFP8  uintptr
	kNVFP4  uintptr
	kMHA    uintptr

	// Non-layer resident tensors
	patchW     visCUDALinear
	posDev     uint64
	lnPreW     uint64
	lnPreB     uint64
	lnPostW    uint64
	lnPostB    uint64
	adapterFC1 visCUDALinear
	adapterFC2 visCUDALinear
	projection visCUDALinear
	peH, peW   int

	// Layer storage: either all 50 resident or 1 reusable staging buffer
	streaming bool
	layers    []visCUDALayer
	stageDev  uint64
	stageSize uint64
	hostStage []byte

	// Dynamic activation scratch
	capNP     int
	capMerged int
	dPatches  uint64
	dX        uint64
	dNorm     uint64
	dQ        uint64
	dK        uint64
	dV        uint64
	dAttn     uint64
	dProj     uint64
	dMLPMid   uint64
	dMerged   uint64
	dA1       uint64
	dA2       uint64
	dOut      uint64

	vramBytes uint64
}

func alignUpU64(n, align uint64) uint64 {
	return (n + align - 1) & ^(align - 1)
}

func biasToBytes(bias []float32) []byte {
	if len(bias) == 0 {
		return nil
	}
	b := make([]byte, len(bias)*4)
	for i, fv := range bias {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(fv))
	}
	return b
}

func (a *visionCUDAAccel) allocCopy(src []byte) (uint64, error) {
	if len(src) == 0 {
		return 0, nil
	}
	var ptr uint64
	if e := cudaErr("cuMemAlloc", a.d.alloc(&ptr, uintptr(len(src)))); e != nil {
		return 0, e
	}
	if e := cudaErr("cuMemcpyHtoD", a.d.htoD(ptr, unsafe.Pointer(&src[0]), uintptr(len(src)))); e != nil {
		_ = a.d.free(ptr)
		return 0, e
	}
	runtime.KeepAlive(src)
	a.vramBytes += uint64(len(src))
	return ptr, nil
}

func (a *visionCUDAAccel) uploadLinear(l *realLinear) (visCUDALinear, error) {
	vl := visCUDALinear{
		kind:    l.kind,
		rows:    l.rows,
		cols:    l.cols,
		scale2:  l.scale2,
		hasBias: len(l.bias) > 0,
		owned:   true,
	}
	var err error
	if vl.wDev, err = a.allocCopy(l.data); err != nil {
		return vl, err
	}
	if len(l.scales) > 0 {
		if vl.scDev, err = a.allocCopy(l.scales); err != nil {
			a.freeLinear(&vl)
			return visCUDALinear{}, err
		}
	}
	if len(l.bias) > 0 {
		if vl.bDev, err = a.allocCopy(biasToBytes(l.bias)); err != nil {
			a.freeLinear(&vl)
			return visCUDALinear{}, err
		}
	}
	return vl, nil
}

func (a *visionCUDAAccel) freeLinear(l *visCUDALinear) {
	if !l.owned {
		return
	}
	if l.wDev != 0 {
		_ = a.d.free(l.wDev)
		l.wDev = 0
	}
	if l.scDev != 0 {
		_ = a.d.free(l.scDev)
		l.scDev = 0
	}
	if l.bDev != 0 {
		_ = a.d.free(l.bDev)
		l.bDev = 0
	}
}

func packLayerInto(ly *realVisionLayer, dst []byte) (visCUDALayer, uint64) {
	var off uint64
	put := func(b []byte) uint64 {
		if len(b) == 0 {
			return 0
		}
		o := alignUpU64(off, visionAlignBytes)
		if dst != nil {
			copy(dst[o:o+uint64(len(b))], b)
		}
		off = o + uint64(len(b))
		return o + 1 // 1-based sentinel so offset 0 is distinguishable from empty
	}
	putF32 := func(f []float32) uint64 {
		return put(biasToBytes(f))
	}
	packLin := func(l *realLinear) visCUDALinear {
		return visCUDALinear{
			kind:    l.kind,
			rows:    l.rows,
			cols:    l.cols,
			scale2:  l.scale2,
			hasBias: len(l.bias) > 0,
			wDev:    put(l.data),
			scDev:   put(l.scales),
			bDev:    putF32(l.bias),
		}
	}
	var out visCUDALayer
	out.norm1W = putF32(ly.norm1W)
	out.norm1B = putF32(ly.norm1B)
	out.norm2W = putF32(ly.norm2W)
	out.norm2B = putF32(ly.norm2B)
	out.q = packLin(&ly.q)
	out.k = packLin(&ly.k)
	out.v = packLin(&ly.v)
	out.proj = packLin(&ly.proj)
	out.fc1 = packLin(&ly.fc1)
	out.fc2 = packLin(&ly.fc2)
	return out, alignUpU64(off, visionAlignBytes)
}

func rebaseLayer(ly *visCUDALayer, base uint64) {
	add := func(p *uint64) {
		if *p != 0 {
			*p = base + (*p - 1)
		}
	}
	add(&ly.norm1W)
	add(&ly.norm1B)
	add(&ly.norm2W)
	add(&ly.norm2B)
	for _, lp := range []*visCUDALinear{&ly.q, &ly.k, &ly.v, &ly.proj, &ly.fc1, &ly.fc2} {
		add(&lp.wDev)
		add(&lp.scDev)
		if lp.hasBias {
			add(&lp.bDev)
		}
	}
	ly.baseDev = base
}

func newVisionCUDAAccel(v *RealVisionTower, forceStream bool) (*visionCUDAAccel, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	lib, d, dev, info, err := openDriver(0)
	if err != nil {
		return nil, err
	}
	var ctx uintptr
	if e := cudaErr("cuDevicePrimaryCtxRetain", d.retain(&ctx, dev)); e != nil {
		_ = purego.Dlclose(lib)
		return nil, e
	}
	if e := cudaErr("cuCtxPushCurrent", d.push(ctx)); e != nil {
		_ = d.release(dev)
		_ = purego.Dlclose(lib)
		return nil, e
	}
	var prev uintptr
	defer d.pop(&prev)

	var freeMem, totalMem uintptr
	if e := cudaErr("cuMemGetInfo", d.memInfo(&freeMem, &totalMem)); e != nil {
		_ = d.release(dev)
		_ = purego.Dlclose(lib)
		return nil, e
	}
	info.FreeVRAMBytes = uint64(freeMem)
	info.TotalVRAMBytes = uint64(totalMem)

	ptx, err := compileNVRTCSourceToPTX(visionCUDASrc, "muse_glimmer_vision.cu", info.SMMajor, info.SMMinor)
	if err != nil {
		_ = d.release(dev)
		_ = purego.Dlclose(lib)
		return nil, err
	}
	ptxZ := append(ptx, 0)
	var mod uintptr
	if e := cudaErr("cuModuleLoadData", d.load(&mod, unsafe.Pointer(&ptxZ[0]))); e != nil {
		_ = d.release(dev)
		_ = purego.Dlclose(lib)
		return nil, e
	}
	runtime.KeepAlive(ptxZ)

	a := &visionCUDAAccel{
		v:         v,
		d:         d,
		lib:       lib,
		ctx:       ctx,
		dev:       dev,
		module:    mod,
		info:      info,
		streaming: forceStream || uint64(freeMem) < visionMinResidentFreeVRAM,
	}
	cleanup := true
	defer func() {
		if cleanup {
			a.closeLocked()
		}
	}()

	loadFn := func(name string) (uintptr, error) {
		nz := append([]byte(name), 0)
		var fn uintptr
		e := cudaErr("cuModuleGetFunction("+name+")", d.fn(&fn, mod, &nz[0]))
		runtime.KeepAlive(nz)
		return fn, e
	}
	if a.kAddPos, err = loadFn("vision_add_pos_f32"); err != nil {
		return nil, err
	}
	if a.kRoPE2D, err = loadFn("vision_rope_2d_f32"); err != nil {
		return nil, err
	}
	if a.kLN, err = loadFn("vision_layernorm_f32"); err != nil {
		return nil, err
	}
	if a.kRMSNormUnit, err = loadFn("vision_rmsnorm_unit_f32"); err != nil {
		return nil, err
	}
	if a.kAdd, err = loadFn("vision_add_f32"); err != nil {
		return nil, err
	}
	if a.kMerge, err = loadFn("vision_merge_2d_f32"); err != nil {
		return nil, err
	}
	if a.kBF16, err = loadFn("vision_bf16_gemm_f32"); err != nil {
		return nil, err
	}
	if a.kMXFP8, err = loadFn("vision_mxfp8_gemm_f32"); err != nil {
		return nil, err
	}
	if a.kNVFP4, err = loadFn("vision_nvfp4_gemm_f32"); err != nil {
		return nil, err
	}
	if a.kMHA, err = loadFn("vision_mha_f32"); err != nil {
		return nil, err
	}

	// Upload non-layer weights.
	if a.patchW, err = a.uploadLinear(&v.patchW); err != nil {
		return nil, err
	}
	peH := v.Config.VisionConfig.PosEmbHeight
	peW := v.Config.VisionConfig.PosEmbWidth
	if peH <= 0 || peW <= 0 || len(v.posTable) != peH*peW*v.hidden {
		peH, peW = 32, 32
	}
	if len(v.posTable) == peH*peW*v.hidden {
		a.peH, a.peW = peH, peW
		if a.posDev, err = a.allocCopy(biasToBytes(v.posTable)); err != nil {
			return nil, err
		}
	}
	if a.lnPreW, err = a.allocCopy(biasToBytes(v.lnPreW)); err != nil {
		return nil, err
	}
	if a.lnPreB, err = a.allocCopy(biasToBytes(v.lnPreB)); err != nil {
		return nil, err
	}
	if a.lnPostW, err = a.allocCopy(biasToBytes(v.lnPostW)); err != nil {
		return nil, err
	}
	if a.lnPostB, err = a.allocCopy(biasToBytes(v.lnPostB)); err != nil {
		return nil, err
	}
	if a.adapterFC1, err = a.uploadLinear(&v.adapterFC1); err != nil {
		return nil, err
	}
	if a.adapterFC2, err = a.uploadLinear(&v.adapterFC2); err != nil {
		return nil, err
	}
	if a.projection, err = a.uploadLinear(&v.projection); err != nil {
		return nil, err
	}

	// Compute packed sizes per layer.
	var maxLayerBytes uint64
	for i := range v.layers {
		_, sz := packLayerInto(&v.layers[i], nil)
		if sz > maxLayerBytes {
			maxLayerBytes = sz
		}
	}
	if a.streaming {
		a.stageSize = maxLayerBytes
		a.hostStage = make([]byte, maxLayerBytes)
		var ptr uint64
		if e := cudaErr("cuMemAlloc(stage)", a.d.alloc(&ptr, uintptr(maxLayerBytes))); e != nil {
			return nil, e
		}
		a.stageDev = ptr
		a.vramBytes += maxLayerBytes
	} else {
		a.layers = make([]visCUDALayer, len(v.layers))
		var hostBuf []byte
		for i := range v.layers {
			lyLayout, sz := packLayerInto(&v.layers[i], nil)
			if uint64(len(hostBuf)) < sz {
				hostBuf = make([]byte, sz)
			}
			lyLayout, sz = packLayerInto(&v.layers[i], hostBuf[:sz])
			var ptr uint64
			if e := cudaErr("cuMemAlloc(layer)", a.d.alloc(&ptr, uintptr(sz))); e != nil {
				return nil, e
			}
			if e := cudaErr("cuMemcpyHtoD(layer)", a.d.htoD(ptr, unsafe.Pointer(&hostBuf[0]), uintptr(sz))); e != nil {
				_ = a.d.free(ptr)
				return nil, e
			}
			runtime.KeepAlive(hostBuf)
			rebaseLayer(&lyLayout, ptr)
			a.layers[i] = lyLayout
			a.vramBytes += sz
		}
	}

	cleanup = false
	return a, nil
}

func (a *visionCUDAAccel) name() string { return "cuda" }

func (a *visionCUDAAccel) freeScratch() {
	for _, p := range []*uint64{
		&a.dPatches, &a.dX, &a.dNorm, &a.dQ, &a.dK, &a.dV,
		&a.dAttn, &a.dProj, &a.dMLPMid, &a.dMerged, &a.dA1, &a.dA2, &a.dOut,
	} {
		if *p != 0 {
			_ = a.d.free(*p)
			*p = 0
		}
	}
	a.capNP = 0
	a.capMerged = 0
}

func (a *visionCUDAAccel) ensureScratch(nP, nMerged, ms int) error {
	if nP <= a.capNP && nMerged <= a.capMerged {
		return nil
	}
	a.freeScratch()
	H := a.v.hidden
	I := a.v.inter
	allocF32 := func(elems int) (uint64, error) {
		var ptr uint64
		bytes := uintptr(elems) * 4
		if e := cudaErr("cuMemAlloc(scratch)", a.d.alloc(&ptr, bytes)); e != nil {
			return 0, e
		}
		a.vramBytes += uint64(bytes)
		return ptr, nil
	}
	var err error
	if a.dPatches, err = allocF32(nP * a.v.patchW.cols); err != nil {
		return err
	}
	if a.dX, err = allocF32(nP * H); err != nil {
		return err
	}
	if a.dNorm, err = allocF32(nP * H); err != nil {
		return err
	}
	if a.dQ, err = allocF32(nP * H); err != nil {
		return err
	}
	if a.dK, err = allocF32(nP * H); err != nil {
		return err
	}
	if a.dV, err = allocF32(nP * H); err != nil {
		return err
	}
	if a.dAttn, err = allocF32(nP * H); err != nil {
		return err
	}
	if a.dProj, err = allocF32(nP * H); err != nil {
		return err
	}
	if a.dMLPMid, err = allocF32(nP * I); err != nil {
		return err
	}
	if a.dMerged, err = allocF32(nMerged * ms * ms * H); err != nil {
		return err
	}
	if a.dA1, err = allocF32(nMerged * a.v.adapterFC1.rows); err != nil {
		return err
	}
	if a.dA2, err = allocF32(nMerged * a.v.adapterFC2.rows); err != nil {
		return err
	}
	if a.dOut, err = allocF32(nMerged * a.v.projection.rows); err != nil {
		return err
	}
	a.capNP = nP
	a.capMerged = nMerged
	return nil
}

func (a *visionCUDAAccel) launch(fn uintptr, gx, gy, gz, bx, by, bz, smem uint32, params ...unsafe.Pointer) error {
	var pPtr *unsafe.Pointer
	if len(params) > 0 {
		pPtr = &params[0]
	}
	err := cudaErr("cuLaunchKernel", a.d.launch(fn, gx, gy, gz, bx, by, bz, smem, 0, pPtr, 0))
	runtime.KeepAlive(params)
	return err
}

func (a *visionCUDAAccel) launchLinear(l *visCUDALinear, xDev, outDev uint64, B int, applyGelu bool) error {
	n := int32(l.rows)
	k := int32(l.cols)
	b32 := int32(B)
	var hasBias int32
	if l.hasBias {
		hasBias = 1
	}
	var gelu int32
	if applyGelu {
		gelu = 1
	}
	gx := uint32((l.rows + 63) / 64)
	gy := uint32((B + 63) / 64)
	bPtr := l.bDev
	switch l.kind {
	case "BF16":
		return a.launch(a.kBF16, gx, gy, 1, 256, 1, 1, 0,
			unsafe.Pointer(&xDev), unsafe.Pointer(&l.wDev), unsafe.Pointer(&bPtr), unsafe.Pointer(&outDev),
			unsafe.Pointer(&b32), unsafe.Pointer(&n), unsafe.Pointer(&k),
			unsafe.Pointer(&hasBias), unsafe.Pointer(&gelu))
	case "MXFP8":
		scPtr := l.scDev
		return a.launch(a.kMXFP8, gx, gy, 1, 256, 1, 1, 0,
			unsafe.Pointer(&xDev), unsafe.Pointer(&l.wDev), unsafe.Pointer(&scPtr), unsafe.Pointer(&bPtr), unsafe.Pointer(&outDev),
			unsafe.Pointer(&b32), unsafe.Pointer(&n), unsafe.Pointer(&k),
			unsafe.Pointer(&hasBias), unsafe.Pointer(&gelu))
	case "NVFP4":
		scPtr := l.scDev
		s2 := l.scale2
		return a.launch(a.kNVFP4, gx, gy, 1, 256, 1, 1, 0,
			unsafe.Pointer(&xDev), unsafe.Pointer(&l.wDev), unsafe.Pointer(&scPtr), unsafe.Pointer(&s2),
			unsafe.Pointer(&bPtr), unsafe.Pointer(&outDev),
			unsafe.Pointer(&b32), unsafe.Pointer(&n), unsafe.Pointer(&k),
			unsafe.Pointer(&hasBias), unsafe.Pointer(&gelu))
	default:
		return fmt.Errorf("vision_cuda: unsupported linear kind %q", l.kind)
	}
}

func (a *visionCUDAAccel) encodeImage(patches []float32, gridH, gridW int) ([][]float32, error) {
	nP := gridH * gridW
	if nP <= 0 || len(patches) != nP*a.v.patchW.cols {
		return nil, fmt.Errorf("invalid patches len=%d for grid %dx%d (patchDim=%d)", len(patches), gridH, gridW, a.v.patchW.cols)
	}
	ms := a.v.Config.VisionConfig.MergeSize
	if ms <= 0 {
		ms = 2
	}
	if gridH%ms != 0 || gridW%ms != 0 {
		return nil, fmt.Errorf("grid %dx%d must be divisible by merge_size=%d", gridH, gridW, ms)
	}
	mH := gridH / ms
	mW := gridW / ms
	nMerged := mH * mW

	a.mu.Lock()
	defer a.mu.Unlock()
	if a.ctx == 0 {
		return nil, fmt.Errorf("vision_cuda: accelerator closed")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if e := cudaErr("cuCtxPushCurrent", a.d.push(a.ctx)); e != nil {
		return nil, e
	}
	var prev uintptr
	defer a.d.pop(&prev)

	if err := a.ensureScratch(nP, nMerged, ms); err != nil {
		return nil, err
	}

	// Upload patches.
	patchBytes := uintptr(len(patches)) * 4
	if e := cudaErr("cuMemcpyHtoD(patches)", a.d.htoD(a.dPatches, unsafe.Pointer(&patches[0]), patchBytes)); e != nil {
		return nil, e
	}
	runtime.KeepAlive(patches)

	// Patch embedding.
	if err := a.launchLinear(&a.patchW, a.dPatches, a.dX, nP, false); err != nil {
		return nil, err
	}

	H32 := int32(a.v.hidden)
	eps := a.v.layerNormEp
	// Add 2D position embedding.
	if a.posDev != 0 {
		gh32, gw32 := int32(gridH), int32(gridW)
		peH32, peW32 := int32(a.peH), int32(a.peW)
		if err := a.launch(a.kAddPos, uint32(nP), 1, 1, 256, 1, 1, 0,
			unsafe.Pointer(&a.dX), unsafe.Pointer(&a.posDev),
			unsafe.Pointer(&gh32), unsafe.Pointer(&gw32),
			unsafe.Pointer(&peH32), unsafe.Pointer(&peW32), unsafe.Pointer(&H32)); err != nil {
			return nil, err
		}
	}

	// ln_pre in-place.
	if err := a.launch(a.kLN, uint32(nP), 1, 1, 256, 1, 1, 0,
		unsafe.Pointer(&a.dX), unsafe.Pointer(&a.lnPreW), unsafe.Pointer(&a.lnPreB), unsafe.Pointer(&a.dX),
		unsafe.Pointer(&H32), unsafe.Pointer(&eps)); err != nil {
		return nil, err
	}

	nPH := int32(nP * a.v.hidden)
	addBlocks := uint32((int(nPH) + 255) / 256)
	nP32 := int32(nP)
	nHeads32 := int32(a.v.nHeads)
	hd32 := int32(a.v.headDim)
	scale := float32(1.0 / math.Sqrt(float64(a.v.headDim)))
	bc := 32
	if a.v.headDim > 96 {
		bc = 16
	}
	if a.v.headDim > 192 {
		bc = 8
	}
	if a.v.headDim > 384 {
		bc = 1
	}
	bc32 := int32(bc)
	mhaSmem := uint32((2*bc + 8) * a.v.headDim * 4)
	mhaGridX := uint32((nP + 3) / 4)

	for i := range a.v.layers {
		var ly visCUDALayer
		if a.streaming {
			lyLayout, sz := packLayerInto(&a.v.layers[i], a.hostStage)
			if e := cudaErr("cuMemcpyHtoD(stage)", a.d.htoD(a.stageDev, unsafe.Pointer(&a.hostStage[0]), uintptr(sz))); e != nil {
				return nil, e
			}
			runtime.KeepAlive(a.hostStage)
			rebaseLayer(&lyLayout, a.stageDev)
			ly = lyLayout
		} else {
			ly = a.layers[i]
		}

		if err := a.launch(a.kLN, uint32(nP), 1, 1, 256, 1, 1, 0,
			unsafe.Pointer(&a.dX), unsafe.Pointer(&ly.norm1W), unsafe.Pointer(&ly.norm1B), unsafe.Pointer(&a.dNorm),
			unsafe.Pointer(&H32), unsafe.Pointer(&eps)); err != nil {
			return nil, err
		}
		if err := a.launchLinear(&ly.q, a.dNorm, a.dQ, nP, false); err != nil {
			return nil, err
		}
		if err := a.launchLinear(&ly.k, a.dNorm, a.dK, nP, false); err != nil {
			return nil, err
		}
		gh32R, gw32R := int32(gridH), int32(gridW)
		ropeTheta := a.v.ropeTheta
		if ropeTheta <= 0 {
			ropeTheta = 10000.0
		}
		if err := a.launch(a.kRoPE2D, uint32(nP), uint32(a.v.nHeads), 1, uint32(a.v.headDim/2), 1, 1, 0,
			unsafe.Pointer(&a.dQ), unsafe.Pointer(&a.dK),
			unsafe.Pointer(&gh32R), unsafe.Pointer(&gw32R),
			unsafe.Pointer(&nHeads32), unsafe.Pointer(&hd32), unsafe.Pointer(&ropeTheta)); err != nil {
			return nil, err
		}
		if err := a.launchLinear(&ly.v, a.dNorm, a.dV, nP, false); err != nil {
			return nil, err
		}
		if err := a.launch(a.kMHA, mhaGridX, uint32(a.v.nHeads), 1, 128, 1, 1, mhaSmem,
			unsafe.Pointer(&a.dQ), unsafe.Pointer(&a.dK), unsafe.Pointer(&a.dV), unsafe.Pointer(&a.dAttn),
			unsafe.Pointer(&nP32), unsafe.Pointer(&nHeads32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&scale), unsafe.Pointer(&bc32)); err != nil {
			return nil, err
		}
		if err := a.launchLinear(&ly.proj, a.dAttn, a.dProj, nP, false); err != nil {
			return nil, err
		}
		if err := a.launch(a.kAdd, addBlocks, 1, 1, 256, 1, 1, 0,
			unsafe.Pointer(&a.dX), unsafe.Pointer(&a.dProj), unsafe.Pointer(&nPH)); err != nil {
			return nil, err
		}
		if err := a.launch(a.kLN, uint32(nP), 1, 1, 256, 1, 1, 0,
			unsafe.Pointer(&a.dX), unsafe.Pointer(&ly.norm2W), unsafe.Pointer(&ly.norm2B), unsafe.Pointer(&a.dNorm),
			unsafe.Pointer(&H32), unsafe.Pointer(&eps)); err != nil {
			return nil, err
		}
		if err := a.launchLinear(&ly.fc1, a.dNorm, a.dMLPMid, nP, true); err != nil {
			return nil, err
		}
		if err := a.launchLinear(&ly.fc2, a.dMLPMid, a.dProj, nP, false); err != nil {
			return nil, err
		}
		if err := a.launch(a.kAdd, addBlocks, 1, 1, 256, 1, 1, 0,
			unsafe.Pointer(&a.dX), unsafe.Pointer(&a.dProj), unsafe.Pointer(&nPH)); err != nil {
			return nil, err
		}
	}

	// ln_post in-place.
	if err := a.launch(a.kLN, uint32(nP), 1, 1, 256, 1, 1, 0,
		unsafe.Pointer(&a.dX), unsafe.Pointer(&a.lnPostW), unsafe.Pointer(&a.lnPostB), unsafe.Pointer(&a.dX),
		unsafe.Pointer(&H32), unsafe.Pointer(&eps)); err != nil {
		return nil, err
	}

	// 2x2 spatial patch merge.
	gh32, gw32, ms32 := int32(gridH), int32(gridW), int32(ms)
	if err := a.launch(a.kMerge, uint32(nMerged), 1, 1, 256, 1, 1, 0,
		unsafe.Pointer(&a.dX), unsafe.Pointer(&a.dMerged),
		unsafe.Pointer(&gh32), unsafe.Pointer(&gw32), unsafe.Pointer(&ms32), unsafe.Pointer(&H32)); err != nil {
		return nil, err
	}

	// adapterFC1 -> GELU -> adapterFC2 -> GELU -> projection.
	if err := a.launchLinear(&a.adapterFC1, a.dMerged, a.dA1, nMerged, true); err != nil {
		return nil, err
	}
	if err := a.launchLinear(&a.adapterFC2, a.dA1, a.dA2, nMerged, true); err != nil {
		return nil, err
	}
	if err := a.launchLinear(&a.projection, a.dA2, a.dOut, nMerged, false); err != nil {
		return nil, err
	}
	outH32 := int32(a.v.projection.rows)
	rmsEps := a.v.rmsNormEps
	if rmsEps <= 0 {
		rmsEps = 1e-5
	}
	if err := a.launch(a.kRMSNormUnit, uint32(nMerged), 1, 1, 256, 1, 1, 0,
		unsafe.Pointer(&a.dOut), unsafe.Pointer(&outH32), unsafe.Pointer(&rmsEps)); err != nil {
		return nil, err
	}

	if e := cudaErr("cuCtxSynchronize", a.d.sync()); e != nil {
		return nil, e
	}

	outRows := a.v.projection.rows
	flat := make([]float32, nMerged*outRows)
	if e := cudaErr("cuMemcpyDtoH(out)", a.d.dtoH(unsafe.Pointer(&flat[0]), a.dOut, uintptr(len(flat))*4)); e != nil {
		return nil, e
	}
	runtime.KeepAlive(flat)

	out := make([][]float32, nMerged)
	for i := 0; i < nMerged; i++ {
		out[i] = flat[i*outRows : (i+1)*outRows]
	}
	return out, nil
}

func (a *visionCUDAAccel) close() {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	a.mu.Lock()
	defer a.mu.Unlock()
	a.closeLocked()
}

func (a *visionCUDAAccel) closeLocked() {
	if a.ctx != 0 {
		if a.d.push(a.ctx) == 0 {
			var prev uintptr
			a.freeScratch()
			a.freeLinear(&a.patchW)
			a.freeLinear(&a.adapterFC1)
			a.freeLinear(&a.adapterFC2)
			a.freeLinear(&a.projection)
			for _, p := range []*uint64{&a.posDev, &a.lnPreW, &a.lnPreB, &a.lnPostW, &a.lnPostB, &a.stageDev} {
				if *p != 0 {
					_ = a.d.free(*p)
					*p = 0
				}
			}
			for i := range a.layers {
				if a.layers[i].baseDev != 0 {
					_ = a.d.free(a.layers[i].baseDev)
					a.layers[i].baseDev = 0
				}
			}
			a.layers = nil
			if a.module != 0 {
				_ = a.d.unload(a.module)
				a.module = 0
			}
			_ = a.d.pop(&prev)
		}
		_ = a.d.release(a.dev)
		a.ctx = 0
	}
	if a.lib != 0 {
		_ = purego.Dlclose(a.lib)
		a.lib = 0
	}
}
