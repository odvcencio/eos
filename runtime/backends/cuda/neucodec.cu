#include <math.h>

static __device__ __forceinline__ float codec_silu(float x) {
    return x / (1.0f + expf(-x));
}

extern "C" __global__ void eos_neucodec_unpack_codes(
        const unsigned short* __restrict__ codes, float* __restrict__ levels, int frames) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= frames * 8) return;
    const int frame = idx >> 3;
    const int bit = (idx & 7) << 1;
    const unsigned int code = (unsigned int)codes[frame];
    levels[idx] = ((float)((code >> bit) & 3u) - 2.0f) * 0.5f;
}

extern "C" __global__ void eos_neucodec_im2col(
        const float* __restrict__ input, float* __restrict__ columns, int frames, int channels, int taps) {
    const int frame = blockIdx.x;
    const int ch = blockIdx.y * blockDim.x + threadIdx.x;
    if (frame >= frames || ch >= channels) return;
    const int half = taps >> 1;
    const int stride = channels * taps;
    float* dst = columns + (size_t)frame * stride + ch * taps;
    for (int tap = 0; tap < taps; ++tap) {
        const int src = frame + tap - half;
        dst[tap] = (src >= 0 && src < frames) ? input[(size_t)src * channels + ch] : 0.0f;
    }
}

// Exact FP32 tiled GEMM: dst[N, M] = input[N, K] * weight[M, K]^T + bias[M]
// Supports fused SiLU activation and fused residual addition (dst += val).
// Tile: BM=64 (M), BN=32 (N), BK=32 (K), 128 threads (16x8, 4x4 outputs/thread).
// Uses coalesced 128-bit float4 global loads when K%4==0 and bank-conflict-free strided smem reads.
extern "C" __global__ void eos_neucodec_gemm_f32(
        const float* __restrict__ weight, const float* __restrict__ input, const float* __restrict__ bias,
        float* __restrict__ dst, int M, int N, int K, int silu, int addDst) {
    const int tid = threadIdx.x; // 0..127
    const int tx = tid & 15;     // 0..15 -> M rows: tx + i*16 (bank-conflict-free!)
    const int ty = tid >> 4;     // 0..7  -> N cols: ty + j*8
    const int firstM = blockIdx.x * 64;
    const int firstN = blockIdx.y * 32;

    __shared__ float wSmem[32][65];
    __shared__ float xSmem[32][33];

    float acc[4][4] = {};

    // 128 threads = 16 rows x 8 float4 chunks (32 floats = 128 bytes per row).
    const int vecK = tid & 7;      // 0..7 -> k offset vecK*4
    const int rowBase = tid >> 3;  // 0..15
    const bool vecAligned = ((K & 3) == 0) && ((((size_t)weight | (size_t)input) & 15u) == 0);

    for (int k0 = 0; k0 < K; k0 += 32) {
        const int gk4 = k0 + vecK * 4;
        if (vecAligned && gk4 + 3 < K) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int lm = rowBase + p * 16;
                const int gm = firstM + lm;
                float4 v = (gm < M) ? __ldg(reinterpret_cast<const float4*>(weight + (size_t)gm * K + gk4))
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                wSmem[vecK * 4 + 0][lm] = v.x;
                wSmem[vecK * 4 + 1][lm] = v.y;
                wSmem[vecK * 4 + 2][lm] = v.z;
                wSmem[vecK * 4 + 3][lm] = v.w;
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int ln = rowBase + p * 16;
                const int gn = firstN + ln;
                float4 v = (gn < N) ? __ldg(reinterpret_cast<const float4*>(input + (size_t)gn * K + gk4))
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                xSmem[vecK * 4 + 0][ln] = v.x;
                xSmem[vecK * 4 + 1][ln] = v.y;
                xSmem[vecK * 4 + 2][ln] = v.z;
                xSmem[vecK * 4 + 3][ln] = v.w;
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int lm = rowBase + p * 16;
                const int gm = firstM + lm;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int gk = gk4 + c;
                    wSmem[vecK * 4 + c][lm] = (gm < M && gk < K) ? __ldg(weight + (size_t)gm * K + gk) : 0.0f;
                }
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int ln = rowBase + p * 16;
                const int gn = firstN + ln;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int gk = gk4 + c;
                    xSmem[vecK * 4 + c][ln] = (gn < N && gk < K) ? __ldg(input + (size_t)gn * K + gk) : 0.0f;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float wv[4], xv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) wv[i] = wSmem[k][tx + i * 16];
            #pragma unroll
            for (int j = 0; j < 4; ++j) xv[j] = xSmem[k][ty + j * 8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[j][i] = fmaf(wv[i], xv[j], acc[j][i]);
                }
            }
        }
        __syncthreads();
    }

    float b[4] = {};
    if (bias != nullptr) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gm = firstM + tx + i * 16;
            if (gm < M) b[i] = __ldg(bias + gm);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gn = firstN + ty + j * 8;
        if (gn >= N) continue;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gm = firstM + tx + i * 16;
            if (gm >= M) continue;
            float val = acc[j][i] + b[i];
            if (silu) val = codec_silu(val);
            const size_t outIdx = (size_t)gn * M + gm;
            if (addDst) dst[outIdx] += val;
            else dst[outIdx] = val;
        }
    }
}

extern "C" __global__ void eos_neucodec_group_norm_silu(
        const float* __restrict__ src, float* __restrict__ dst,
        const float* __restrict__ weight, const float* __restrict__ bias,
        int frames, int width, int groups) {
    const int group = blockIdx.x;
    if (group >= groups) return;
    const int channels = width / groups;
    const int first = group * channels;
    const int total = frames * channels;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;

    double sum = 0.0, sq = 0.0;
    for (int idx = tid; idx < total; idx += blockDim.x) {
        const int f = idx / channels;
        const int c = idx % channels;
        const double v = (double)src[(size_t)f * width + first + c];
        sum += v;
        sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
        sq += __shfl_down_sync(0xffffffffu, sq, off);
    }
    __shared__ double sSum[8], sSq[8];
    __shared__ float sMean, sInv;
    if (lane == 0) {
        sSum[warp] = sum;
        sSq[warp] = sq;
    }
    __syncthreads();
    if (tid == 0) {
        double totSum = 0.0, totSq = 0.0;
        const int warps = blockDim.x >> 5;
        for (int w = 0; w < warps; ++w) {
            totSum += sSum[w];
            totSq += sSq[w];
        }
        const double mean = totSum / (double)total;
        const double var = fmax(totSq / (double)total - mean * mean, 0.0);
        sMean = (float)mean;
        sInv = (float)(1.0 / sqrt(var + 1e-6));
    }
    __syncthreads();
    const float mean = sMean, inv = sInv;
    for (int idx = tid; idx < total; idx += blockDim.x) {
        const int f = idx / channels;
        const int c = idx % channels;
        const int col = first + c;
        const float x = (src[(size_t)f * width + col] - mean) * inv * weight[col] + bias[col];
        dst[(size_t)f * width + col] = codec_silu(x);
    }
}

extern "C" __global__ void eos_neucodec_layer_norm(
        const float* __restrict__ src, float* __restrict__ dst,
        const float* __restrict__ weight, const float* __restrict__ bias,
        int frames, int width, int rms) {
    const int frame = blockIdx.x;
    if (frame >= frames) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float* row = src + (size_t)frame * width;
    float* out = dst + (size_t)frame * width;

    __shared__ double sWarp[8], sMeanD;
    __shared__ float sMean, sInv;

    double mean = 0.0;
    if (!rms) {
        double sum = 0.0;
        for (int j = tid; j < width; j += blockDim.x) sum += (double)row[j];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) sWarp[warp] = sum;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            const int warps = blockDim.x >> 5;
            for (int w = 0; w < warps; ++w) tot += sWarp[w];
            sMeanD = tot / (double)width;
            sMean = (float)sMeanD;
        }
        __syncthreads();
        mean = sMeanD;
    } else if (tid == 0) {
        sMeanD = 0.0;
        sMean = 0.0f;
    }

    double var = 0.0;
    for (int j = tid; j < width; j += blockDim.x) {
        const double centered = (double)row[j] - mean;
        var += centered * centered;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xffffffffu, var, off);
    if (lane == 0) sWarp[warp] = var;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        const int warps = blockDim.x >> 5;
        for (int w = 0; w < warps; ++w) tot += sWarp[w];
        sInv = (float)(1.0 / sqrt(tot / (double)width + 1e-6));
    }
    __syncthreads();
    const float meanF = sMean, inv = sInv;
    for (int j = tid; j < width; j += blockDim.x) {
        float val = (row[j] - meanF) * inv * weight[j];
        if (!rms && bias != nullptr) val += bias[j];
        out[j] = val;
    }
}

// Bidirectional multi-head attention for NeuCodec (16 heads, headDim=64, frames <= 128).
// Grid: (heads=16, frames), Block: 64 threads (1 thread per head dimension).
extern "C" __global__ void eos_neucodec_attention(
        const float* __restrict__ qkv, float* __restrict__ dst, int frames, int width, int heads) {
    const int head = blockIdx.x;
    const int frame = blockIdx.y;
    const int col = threadIdx.x; // 0..63
    const int headDim = width / heads; // 64
    if (head >= heads || frame >= frames || col >= headDim) return;

    const int stride = 3 * width;
    const int channel = head * headDim;
    const float qVal = __ldg(qkv + (size_t)frame * stride + channel + col);

    const int lane = col & 31, warp = col >> 5;
    __shared__ float sWarp[2];
    __shared__ float sScores[128];

    float peak = -3.402823466e+38f;
    for (int i = 0; i < frames; ++i) {
        const float kVal = __ldg(qkv + (size_t)i * stride + width + channel + col);
        float prod = qVal * kVal;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffffu, prod, off);
        if (lane == 0) sWarp[warp] = prod;
        __syncthreads();
        const float score = (sWarp[0] + sWarp[1]) * 0.125f;
        if (col == 0) sScores[i] = score;
        if (score > peak) peak = score;
        __syncthreads();
    }

    // Softmax weights in sScores[0..frames-1]
    float expVal = (col < frames) ? expf(sScores[col] - peak) : 0.0f;
    float expVal2 = (col + 64 < frames) ? expf(sScores[col + 64] - peak) : 0.0f;
    if (col < frames) sScores[col] = expVal;
    if (col + 64 < frames) sScores[col + 64] = expVal2;
    float sum = expVal + expVal2;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) sWarp[warp] = sum;
    __syncthreads();
    const float invSum = 1.0f / (sWarp[0] + sWarp[1]);

    float out = 0.0f;
    for (int i = 0; i < frames; ++i) {
        const float w = sScores[i] * invSum;
        out = fmaf(w, __ldg(qkv + (size_t)i * stride + 2 * width + channel + col), out);
    }
    dst[(size_t)frame * width + channel + col] = out;
}

// 1920-point inverse STFT via 15 x 128 radix-2 factorization.
// Grid: (frames, 1, 1), Block: 480 threads (15 warps, 1 warp per residue group).
extern "C" __global__ void eos_neucodec_istft(
        const float* __restrict__ spectrum,
        const float2* __restrict__ roots,
        float* __restrict__ istftFrames,
        int frames) {
    const int frame = blockIdx.x;
    if (frame >= frames) return;
    const int tid = threadIdx.x;

    constexpr int kFFT = 1920;
    constexpr int kBins = 961;
    constexpr int kGroups = 15;
    constexpr int kRadix2 = 128;

    __shared__ float sBinsRe[kBins];
    __shared__ float sBinsIm[kBins];
    __shared__ float sGrpRe[kGroups][kRadix2 + 1];
    __shared__ float sGrpIm[kGroups][kRadix2 + 1];

    const float* logMag = spectrum + (size_t)frame * (2 * kBins);
    const float* phase = logMag + kBins;

    for (int k = tid; k < kBins; k += 480) {
        const float mag = fminf(expf(__ldg(logMag + k)), 100.0f);
        float s, c;
        sincosf(__ldg(phase + k), &s, &c);
        sBinsRe[k] = mag * c;
        sBinsIm[k] = mag * s;
    }
    __syncthreads();

    const int r = tid >> 5;
    const int lane = tid & 31;
    float* gRe = sGrpRe[r];
    float* gIm = sGrpIm[r];

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int i = lane + (p << 5);
        const int k = kGroups * i + r;
        float re, im;
        if (k == 0 || k == (kFFT >> 1)) {
            re = sBinsRe[k];
            im = 0.0f;
        } else if (k < kBins) {
            re = sBinsRe[k];
            im = sBinsIm[k];
        } else {
            const int conjK = kFFT - k;
            re = sBinsRe[conjK];
            im = -sBinsIm[conjK];
        }
        const int rev = __brev((unsigned int)i) >> 25;
        gRe[rev] = re;
        gIm[rev] = im;
    }
    __syncwarp();

    #pragma unroll
    for (int stage = 0; stage < 7; ++stage) {
        const int half = 1 << stage;
        const int width = half << 1;
        const int stride = kFFT >> (stage + 1);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int b = lane + (p << 5);
            const int blk = b >> stage;
            const int off = b & (half - 1);
            const int idx0 = blk * width + off;
            const int idx1 = idx0 + half;
            const float2 tw = __ldg(roots + off * stride);
            const float eRe = gRe[idx0];
            const float eIm = gIm[idx0];
            const float oRe0 = gRe[idx1];
            const float oIm0 = gIm[idx1];
            const float oRe = oRe0 * tw.x - oIm0 * tw.y;
            const float oIm = oRe0 * tw.y + oIm0 * tw.x;
            gRe[idx0] = eRe + oRe;
            gIm[idx0] = eIm + oIm;
            gRe[idx1] = eRe - oRe;
            gIm[idx1] = eIm - oIm;
        }
        __syncwarp();
    }
    __syncthreads();

    float* outRow = istftFrames + (size_t)frame * kFFT;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int n = tid + p * 480;
        const int m = n & 127;
        float sum = 0.0f;
        int rootIdx = 0;
        #pragma unroll
        for (int grp = 0; grp < kGroups; ++grp) {
            const float2 tw = __ldg(roots + rootIdx);
            sum = fmaf(sGrpRe[grp][m], tw.x, sum);
            sum = fmaf(-sGrpIm[grp][m], tw.y, sum);
            rootIdx += n;
            if (rootIdx >= kFFT) rootIdx -= kFFT;
        }
        outRow[n] = sum / (float)kFFT;
    }
}

// Gather-based periodic Hann window overlap-add with exact envelope normalization.
// Produces frames * 480 mono samples directly with zero atomics.
extern "C" __global__ void eos_neucodec_overlap_add(
        const float* __restrict__ istftFrames,
        const float* __restrict__ window,
        float* __restrict__ waveform,
        int frames) {
    const int outIdx = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int kHop = 480;
    constexpr int kFFT = 1920;
    constexpr int kPad = (kFFT - kHop) / 2;
    const int total = frames * kHop;
    if (outIdx >= total) return;

    const int pos = outIdx + kPad;
    const int q = pos / kHop;
    const int rem = pos - q * kHop;

    float num = 0.0f;
    float den = 0.0f;
    #pragma unroll
    for (int d = 3; d >= 0; --d) {
        const int f = q - d;
        if (f >= 0 && f < frames) {
            const int k = rem + d * kHop;
            const float w = __ldg(window + k);
            num = fmaf(__ldg(istftFrames + (size_t)f * kFFT + k), w, num);
            den = fmaf(w, w, den);
        }
    }
    waveform[outIdx] = num / den;
}
