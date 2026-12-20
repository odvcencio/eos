#include <math.h>
#include <stdint.h>

struct Q3CPParams {
    int32_t code0;
    int32_t doSample;
    float temperature;
    int32_t topK;
    float topP;
    int32_t pad;
    uint64_t seed;
};

static __device__ __forceinline__ float q3cp_q4_dot8(unsigned int packed, float4 xa, float4 xb) {
    float acc = (float)((int)(packed & 0x0Fu) - 8) * xa.x;
    acc = fmaf((float)((int)((packed >> 4) & 0x0Fu) - 8), xa.y, acc);
    acc = fmaf((float)((int)((packed >> 8) & 0x0Fu) - 8), xa.z, acc);
    acc = fmaf((float)((int)((packed >> 12) & 0x0Fu) - 8), xa.w, acc);
    acc = fmaf((float)((int)((packed >> 16) & 0x0Fu) - 8), xb.x, acc);
    acc = fmaf((float)((int)((packed >> 20) & 0x0Fu) - 8), xb.y, acc);
    acc = fmaf((float)((int)((packed >> 24) & 0x0Fu) - 8), xb.z, acc);
    acc = fmaf((float)((int)((packed >> 28) & 0x0Fu) - 8), xb.w, acc);
    return acc;
}

static __device__ __forceinline__ float q3cp_q8_dot4(unsigned int p, float4 b) {
    float acc = (float)(signed char)(p & 0xFFu) * b.x;
    acc = fmaf((float)(signed char)((p >> 8) & 0xFFu), b.y, acc);
    acc = fmaf((float)(signed char)((p >> 16) & 0xFFu), b.z, acc);
    acc = fmaf((float)(signed char)((p >> 24) & 0xFFu), b.w, acc);
    return acc;
}

static __device__ __forceinline__ float q3cp_q8_dot16(uint4 p, float4 b0, float4 b1, float4 b2, float4 b3) {
    float acc = (float)(signed char)(p.x & 0xFFu) * b0.x;
    acc = fmaf((float)(signed char)((p.x >> 8) & 0xFFu), b0.y, acc);
    acc = fmaf((float)(signed char)((p.x >> 16) & 0xFFu), b0.z, acc);
    acc = fmaf((float)(signed char)((p.x >> 24) & 0xFFu), b0.w, acc);
    acc = fmaf((float)(signed char)(p.y & 0xFFu), b1.x, acc);
    acc = fmaf((float)(signed char)((p.y >> 8) & 0xFFu), b1.y, acc);
    acc = fmaf((float)(signed char)((p.y >> 16) & 0xFFu), b1.z, acc);
    acc = fmaf((float)(signed char)((p.y >> 24) & 0xFFu), b1.w, acc);
    acc = fmaf((float)(signed char)(p.z & 0xFFu), b2.x, acc);
    acc = fmaf((float)(signed char)((p.z >> 8) & 0xFFu), b2.y, acc);
    acc = fmaf((float)(signed char)((p.z >> 16) & 0xFFu), b2.z, acc);
    acc = fmaf((float)(signed char)((p.z >> 24) & 0xFFu), b2.w, acc);
    acc = fmaf((float)(signed char)(p.w & 0xFFu), b3.x, acc);
    acc = fmaf((float)(signed char)((p.w >> 8) & 0xFFu), b3.y, acc);
    acc = fmaf((float)(signed char)((p.w >> 16) & 0xFFu), b3.z, acc);
    acc = fmaf((float)(signed char)((p.w >> 24) & 0xFFu), b3.w, acc);
    return acc;
}

static __device__ __forceinline__ float q3cp_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ double q3cp_splitmix64_unit(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return (double)(x >> 11) * (1.0 / 9007199254740992.0);
}

// =========================================================================
// Init-time GPU pre-projection kernels: [V, inDim] x [outDim, inDim]^T -> [V, outDim]
// Grid: ((outDim + 3)/4, V), block: 128 (4 warps, 1 output element per warp).
// =========================================================================

extern "C" __global__ void q3cp_project_table_f32(
    const float* __restrict__ table,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int V,
    int inDim,
    int outDim
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int o = (int)blockIdx.x * 4 + warpId;
    int v = (int)blockIdx.y;
    if (v >= V || o >= outDim) return;

    const float* x = table + (size_t)v * (size_t)inDim;
    const float* row = W + (size_t)o * (size_t)inDim;
    float sum = 0.0f;
    if ((inDim & 3) == 0 && ((((unsigned long long)x) & 15ULL) == 0ULL) && ((((unsigned long long)row) & 15ULL) == 0ULL)) {
        const float4* x4 = (const float4*)x;
        const float4* r4 = (const float4*)row;
        int n4 = inDim >> 2;
        for (int i = lane; i < n4; i += 32) {
            float4 a = __ldg(r4 + i);
            float4 b = __ldg(x4 + i);
            sum = fmaf(a.x, b.x, sum);
            sum = fmaf(a.y, b.y, sum);
            sum = fmaf(a.z, b.z, sum);
            sum = fmaf(a.w, b.w, sum);
        }
    } else {
        for (int c = lane; c < inDim; c += 32) {
            sum = fmaf(__ldg(row + c), __ldg(x + c), sum);
        }
    }
    sum = q3cp_warp_sum(sum);
    if (lane == 0) {
        if (bias != nullptr) sum += __ldg(bias + o);
        out[(size_t)v * (size_t)outDim + (size_t)o] = sum;
    }
}

extern "C" __global__ void q3cp_project_table_q8(
    const float* __restrict__ table,
    const signed char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int V,
    int inDim,
    int outDim,
    int groupSize
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int o = (int)blockIdx.x * 4 + warpId;
    int v = (int)blockIdx.y;
    if (v >= V || o >= outDim) return;

    int groupsPerRow = (inDim + groupSize - 1) / groupSize;
    const float* x = table + (size_t)v * (size_t)inDim;
    const signed char* row = W + (size_t)o * (size_t)inDim;
    const float* rowScales = scales + (size_t)o * (size_t)groupsPerRow;
    float sum = 0.0f;
    if (groupSize >= 16 && (inDim & 15) == 0 && (groupSize & (groupSize - 1)) == 0 &&
        ((((unsigned long long)row) & 15ULL) == 0ULL) && ((((unsigned long long)x) & 15ULL) == 0ULL)) {
        const uint4* r16 = (const uint4*)row;
        const float4* x4 = (const float4*)x;
        int n16 = inDim >> 4;
        int gShift = __ffs(groupSize) - 5;
        for (int i = lane; i < n16; i += 32) {
            uint4 p = __ldg(r16 + i);
            float s = __ldg(rowScales + (i >> gShift));
            int xb = i << 2;
            float acc = q3cp_q8_dot16(p, __ldg(x4 + xb), __ldg(x4 + xb + 1), __ldg(x4 + xb + 2), __ldg(x4 + xb + 3));
            sum = fmaf(acc, s, sum);
        }
    } else {
        for (int c = lane; c < inDim; c += 32) {
            sum = fmaf((float)__ldg(row + c) * __ldg(rowScales + c / groupSize), __ldg(x + c), sum);
        }
    }
    sum = q3cp_warp_sum(sum);
    if (lane == 0) {
        if (bias != nullptr) sum += __ldg(bias + o);
        out[(size_t)v * (size_t)outDim + (size_t)o] = sum;
    }
}

extern "C" __global__ void q3cp_project_table_q4(
    const float* __restrict__ table,
    const unsigned char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int V,
    int inDim,
    int outDim,
    int groupSize
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int o = (int)blockIdx.x * 4 + warpId;
    int v = (int)blockIdx.y;
    if (v >= V || o >= outDim) return;

    int bytesPerRow = (inDim + 1) >> 1;
    int groupsPerRow = (inDim + groupSize - 1) / groupSize;
    const float* x = table + (size_t)v * (size_t)inDim;
    const unsigned char* row = W + (size_t)o * (size_t)bytesPerRow;
    const float* rowScales = scales + (size_t)o * (size_t)groupsPerRow;
    float sum = 0.0f;
    if ((inDim & 7) == 0 && (groupSize & 7) == 0 &&
        ((((unsigned long long)row) & 3ULL) == 0ULL) && ((((unsigned long long)x) & 15ULL) == 0ULL)) {
        const unsigned int* r32 = (const unsigned int*)row;
        const float4* x4 = (const float4*)x;
        int n8 = inDim >> 3;
        for (int i = lane; i < n8; i += 32) {
            unsigned int p = __ldg(r32 + i);
            float s = __ldg(rowScales + (i << 3) / groupSize);
            sum = fmaf(q3cp_q4_dot8(p, __ldg(x4 + i * 2), __ldg(x4 + i * 2 + 1)), s, sum);
        }
    } else {
        for (int c = lane; c < inDim; c += 32) {
            unsigned char b = __ldg(row + (c >> 1));
            int nib = ((c & 1) == 0) ? (b & 0x0F) : (b >> 4);
            sum = fmaf((float)(nib - 8) * __ldg(rowScales + c / groupSize), __ldg(x + c), sum);
        }
    }
    sum = q3cp_warp_sum(sum);
    if (lane == 0) {
        if (bias != nullptr) sum += __ldg(bias + o);
        out[(size_t)v * (size_t)outDim + (size_t)o] = sum;
    }
}

// =========================================================================
// Embedding gather & sumEmbed accumulation (reads token ID from device ptr)
// =========================================================================

extern "C" __global__ void q3cp_gather_embed_f32(
    const int32_t* __restrict__ tokenPtr,
    const float* __restrict__ embRaw,
    const float* __restrict__ embProj,
    float* __restrict__ dstHidden,
    float* __restrict__ sumEmbed,
    int vocabSize,
    int talkerH,
    int cpH,
    int accumSum
) {
    int tok = tokenPtr[0];
    if (tok < 0) tok = 0;
    if (tok >= vocabSize) tok = vocabSize - 1;

    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < cpH) {
        dstHidden[idx] = __ldg(embProj + (size_t)tok * (size_t)cpH + (size_t)idx);
    }
    if (sumEmbed != nullptr && idx < talkerH) {
        float v = __ldg(embRaw + (size_t)tok * (size_t)talkerH + (size_t)idx);
        sumEmbed[idx] = accumSum ? (sumEmbed[idx] + v) : v;
    }
}

extern "C" __global__ void q3cp_accum_embed_f32(
    const int32_t* __restrict__ tokenPtr,
    const float* __restrict__ embRaw,
    float* __restrict__ sumEmbed,
    int vocabSize,
    int talkerH
) {
    int tok = tokenPtr[0];
    if (tok < 0) tok = 0;
    if (tok >= vocabSize) tok = vocabSize - 1;

    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < talkerH) {
        sumEmbed[idx] += __ldg(embRaw + (size_t)tok * (size_t)talkerH + (size_t)idx);
    }
}

// =========================================================================
// RMSNorm: [T, C] -> [T, C], grid = T, block = 256
// =========================================================================

extern "C" __global__ void q3cp_rmsnorm_f32(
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
    int warpId = tid >> 5;
    int lane = tid & 31;

    const float* row = x + (size_t)t * (size_t)C;
    float* dst = out + (size_t)t * (size_t)C;

    float vsum = 0.0f;
    if ((C & 3) == 0 && ((((unsigned long long)row) & 15ULL) == 0ULL)) {
        const float4* r4 = (const float4*)row;
        int C4 = C >> 2;
        for (int i = tid; i < C4; i += 256) {
            float4 v = __ldg(r4 + i);
            vsum = fmaf(v.x, v.x, vsum);
            vsum = fmaf(v.y, v.y, vsum);
            vsum = fmaf(v.z, v.z, vsum);
            vsum = fmaf(v.w, v.w, vsum);
        }
    } else {
        for (int c = tid; c < C; c += 256) {
            float v = row[c];
            vsum = fmaf(v, v, vsum);
        }
    }
    vsum = q3cp_warp_sum(vsum);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[warpId] = vsum;
    __syncthreads();
    if (warpId == 0) {
        float val = (lane < 8) ? sWarp[lane] : 0.0f;
        val = q3cp_warp_sum(val);
        if (lane == 0) sWarp[0] = rsqrtf(val / (float)C + eps);
    }
    __syncthreads();
    float invRms = sWarp[0];

    if ((C & 3) == 0 && ((((unsigned long long)row) & 15ULL) == 0ULL) &&
        ((((unsigned long long)dst) & 15ULL) == 0ULL) && ((((unsigned long long)w) & 15ULL) == 0ULL)) {
        const float4* r4 = (const float4*)row;
        const float4* w4 = (const float4*)w;
        float4* d4 = (float4*)dst;
        int C4 = C >> 2;
        for (int i = tid; i < C4; i += 256) {
            float4 v = __ldg(r4 + i);
            float4 g = __ldg(w4 + i);
            float4 r;
            r.x = v.x * invRms * g.x;
            r.y = v.y * invRms * g.y;
            r.z = v.z * invRms * g.z;
            r.w = v.w * invRms * g.w;
            d4[i] = r;
        }
    } else {
        for (int c = tid; c < C; c += 256) {
            dst[c] = row[c] * invRms * __ldg(w + c);
        }
    }
}

// =========================================================================
// Fused AddResidual + RMSNorm for T=1 decode:
// x[i] += delta[i]; outNorm[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i].
// Grid: 1, block: 256.
// =========================================================================

extern "C" __global__ void q3cp_add_rmsnorm_f32(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ w,
    float* __restrict__ out,
    int C,
    float eps
) {
    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    float vsum = 0.0f;
    bool vec4 = ((C & 3) == 0) &&
                ((((unsigned long long)x | (unsigned long long)delta | (unsigned long long)w | (unsigned long long)out) & 15ULL) == 0ULL);
    if (vec4) {
        float4* x4 = (float4*)x;
        const float4* d4 = (const float4*)delta;
        int C4 = C >> 2;
        for (int i = tid; i < C4; i += 256) {
            float4 xv = x4[i];
            float4 dv = __ldg(d4 + i);
            float4 s;
            s.x = xv.x + dv.x;
            s.y = xv.y + dv.y;
            s.z = xv.z + dv.z;
            s.w = xv.w + dv.w;
            x4[i] = s;
            vsum = fmaf(s.x, s.x, vsum);
            vsum = fmaf(s.y, s.y, vsum);
            vsum = fmaf(s.z, s.z, vsum);
            vsum = fmaf(s.w, s.w, vsum);
        }
    } else {
        for (int c = tid; c < C; c += 256) {
            float v = x[c] + delta[c];
            x[c] = v;
            vsum = fmaf(v, v, vsum);
        }
    }
    vsum = q3cp_warp_sum(vsum);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[warpId] = vsum;
    __syncthreads();
    if (warpId == 0) {
        float val = (lane < 8) ? sWarp[lane] : 0.0f;
        val = q3cp_warp_sum(val);
        if (lane == 0) sWarp[0] = rsqrtf(val / (float)C + eps);
    }
    __syncthreads();
    float invRms = sWarp[0];

    if (vec4) {
        const float4* x4 = (const float4*)x;
        const float4* w4 = (const float4*)w;
        float4* d4 = (float4*)out;
        int C4 = C >> 2;
        for (int i = tid; i < C4; i += 256) {
            float4 v = x4[i];
            float4 g = __ldg(w4 + i);
            float4 r;
            r.x = v.x * invRms * g.x;
            r.y = v.y * invRms * g.y;
            r.z = v.z * invRms * g.z;
            r.w = v.w * invRms * g.w;
            d4[i] = r;
        }
    } else {
        for (int c = tid; c < C; c += 256) {
            out[c] = x[c] * invRms * __ldg(w + c);
        }
    }
}

// =========================================================================
// Warp-level Q4 activation quantizer + DP4A GEMV kernels (gs == 64, cols % 64 == 0)
// =========================================================================

static __device__ __forceinline__ void q3cp_quant_group64_q4(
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

extern "C" __global__ void q3cp_quant_x_q4_64(
    const float* __restrict__ x,
    signed char* __restrict__ xe,
    signed char* __restrict__ xo,
    float* __restrict__ xs,
    float* __restrict__ xsum32,
    int cols
) {
    int g = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    if ((g << 6) >= cols) return;
    q3cp_quant_group64_q4(x, xe, xo, xs, xsum32, g, (int)(threadIdx.x & 31));
}

extern "C" __global__ void q3cp_add_rmsnorm_q4_f32(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ w,
    float* __restrict__ out,
    signed char* __restrict__ xe,
    signed char* __restrict__ xo,
    float* __restrict__ xs,
    float* __restrict__ xsum32,
    int C,
    float eps
) {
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
        s.x = xv.x + dv.x;
        s.y = xv.y + dv.y;
        s.z = xv.z + dv.z;
        s.w = xv.w + dv.w;
        x4[i] = s;
        vsum = fmaf(s.x, s.x, vsum);
        vsum = fmaf(s.y, s.y, vsum);
        vsum = fmaf(s.z, s.z, vsum);
        vsum = fmaf(s.w, s.w, vsum);
    }
    vsum = q3cp_warp_sum(vsum);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[warpId] = vsum;
    __syncthreads();
    if (warpId == 0) {
        float val = (lane < 8) ? sWarp[lane] : 0.0f;
        val = q3cp_warp_sum(val);
        if (lane == 0) sWarp[0] = rsqrtf(val / (float)C + eps);
    }
    __syncthreads();
    float invRms = sWarp[0];
    const float4* w4 = (const float4*)w;
    float4* o4 = (float4*)out;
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
    __syncthreads();
    int nGroups = C >> 6;
    for (int g = warpId; g < nGroups; g += 8) {
        q3cp_quant_group64_q4(out, xe, xo, xs, xsum32, g, lane);
    }
}

static __device__ __forceinline__ int q3cp_q4_dp4a_32(uint4 p, int4 ev, int4 ov) {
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

extern "C" __global__ void q3cp_gemv_q4_dp4a(
    const unsigned char* __restrict__ W,
    const float* __restrict__ scales,
    const int* __restrict__ xe,
    const int* __restrict__ xo,
    const float* __restrict__ xs,
    const float* __restrict__ xsum32,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warpId;
    if (r >= rows) return;

    int bpr = cols >> 1;
    int gpr = cols >> 6;
    const uint4* row = (const uint4*)(W + (size_t)r * (size_t)bpr);
    const float* sc = scales + (size_t)r * (size_t)gpr;
    const int4* xe4 = (const int4*)xe;
    const int4* xo4 = (const int4*)xo;
    int cols32 = cols >> 5;

    float sum = 0.0f;
    for (int i = lane; i < cols32; i += 32) {
        int4 ev = __ldg(xe4 + i);
        int4 ov = __ldg(xo4 + i);
        int g = i >> 1;
        sum = fmaf(fmaf((float)q3cp_q4_dp4a_32(__ldg(row + i), ev, ov), __ldg(xs + g), -__ldg(xsum32 + i)), __ldg(sc + g), sum);
    }
    sum = q3cp_warp_sum(sum);
    if (lane == 0) {
        if (bias != nullptr) sum += __ldg(bias + r);
        out[r] = sum;
    }
}

extern "C" __global__ void q3cp_gemv_gate_up_swiglu_q4_dp4a(
    const unsigned char* __restrict__ wGate,
    const float* __restrict__ sGate,
    const unsigned char* __restrict__ wUp,
    const float* __restrict__ sUp,
    const int* __restrict__ xe,
    const int* __restrict__ xo,
    const float* __restrict__ xs,
    const float* __restrict__ xsum32,
    float* __restrict__ out,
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
    const int4* xe4 = (const int4*)xe;
    const int4* xo4 = (const int4*)xo;
    int cols32 = cols >> 5;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int i = lane; i < cols32; i += 32) {
        int4 ev = __ldg(xe4 + i);
        int4 ov = __ldg(xo4 + i);
        int g = i >> 1;
        float xsc = __ldg(xs + g);
        float xb = __ldg(xsum32 + i);
        g0 = fmaf(fmaf((float)q3cp_q4_dp4a_32(__ldg(gRow0 + i), ev, ov), xsc, -xb), __ldg(gSc0 + g), g0);
        u0 = fmaf(fmaf((float)q3cp_q4_dp4a_32(__ldg(uRow0 + i), ev, ov), xsc, -xb), __ldg(uSc0 + g), u0);
        if (has1) {
            g1 = fmaf(fmaf((float)q3cp_q4_dp4a_32(__ldg(gRow1 + i), ev, ov), xsc, -xb), __ldg(gSc1 + g), g1);
            u1 = fmaf(fmaf((float)q3cp_q4_dp4a_32(__ldg(uRow1 + i), ev, ov), xsc, -xb), __ldg(uSc1 + g), u1);
        }
    }
    g0 = q3cp_warp_sum(g0);
    u0 = q3cp_warp_sum(u0);
    g1 = q3cp_warp_sum(g1);
    u1 = q3cp_warp_sum(u1);
    if (lane == 0) {
        out[r0] = (g0 / (1.0f + expf(-g0))) * u0;
        if (has1) out[r1] = (g1 / (1.0f + expf(-g1))) * u1;
    }
}

extern "C" __global__ void q3cp_gemv_qkv_q4_dp4a(
    const unsigned char* __restrict__ wQ,
    const float* __restrict__ sQ,
    const float* __restrict__ bQ,
    const unsigned char* __restrict__ wK,
    const float* __restrict__ sK,
    const float* __restrict__ bK,
    const unsigned char* __restrict__ wV,
    const float* __restrict__ sV,
    const float* __restrict__ bV,
    const int* __restrict__ xe,
    const int* __restrict__ xo,
    const float* __restrict__ xs,
    const float* __restrict__ xsum32,
    float* __restrict__ outQ,
    float* __restrict__ outK,
    float* __restrict__ outV,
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
    float* out;
    int r0, rows;
    if (gr0 < qDim) {
        W = wQ; scales = sQ; bias = bQ; out = outQ; r0 = gr0; rows = qDim;
    } else if (gr0 < qDim + kvDim) {
        W = wK; scales = sK; bias = bK; out = outK; r0 = gr0 - qDim; rows = kvDim;
    } else {
        W = wV; scales = sV; bias = bV; out = outV; r0 = gr0 - qDim - kvDim; rows = kvDim;
    }
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);
    int bpr = cols >> 1;
    int gpr = cols >> 6;
    const uint4* row0 = (const uint4*)(W + (size_t)r0 * (size_t)bpr);
    const uint4* row1 = has1 ? (const uint4*)(W + (size_t)r1 * (size_t)bpr) : row0;
    const float* sc0 = scales + (size_t)r0 * (size_t)gpr;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)gpr) : sc0;
    const int4* xe4 = (const int4*)xe;
    const int4* xo4 = (const int4*)xo;
    int cols32 = cols >> 5;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int i = lane; i < cols32; i += 32) {
        int4 ev = __ldg(xe4 + i);
        int4 ov = __ldg(xo4 + i);
        int g = i >> 1;
        float xsc = __ldg(xs + g);
        float xb = __ldg(xsum32 + i);
        sum0 = fmaf(fmaf((float)q3cp_q4_dp4a_32(__ldg(row0 + i), ev, ov), xsc, -xb), __ldg(sc0 + g), sum0);
        if (has1) {
            sum1 = fmaf(fmaf((float)q3cp_q4_dp4a_32(__ldg(row1 + i), ev, ov), xsc, -xb), __ldg(sc1 + g), sum1);
        }
    }
    sum0 = q3cp_warp_sum(sum0);
    sum1 = q3cp_warp_sum(sum1);
    if (lane == 0) {
        if (bias != nullptr) {
            sum0 += __ldg(bias + r0);
            if (has1) sum1 += __ldg(bias + r1);
        }
        out[r0] = sum0;
        if (has1) out[r1] = sum1;
    }
}

// =========================================================================
// Warp-level Q8 activation quantizer + DP4A GEMV kernels (gs == 64, cols % 64 == 0)
// =========================================================================

static __device__ __forceinline__ void q3cp_quant_group64_q8(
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

extern "C" __global__ void q3cp_quant_x_q8_64(
    const float* __restrict__ x,
    signed char* __restrict__ qx,
    float* __restrict__ xs,
    int cols
) {
    int g = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    if ((g << 6) >= cols) return;
    q3cp_quant_group64_q8(x, qx, xs, g, (int)(threadIdx.x & 31));
}

extern "C" __global__ void q3cp_add_rmsnorm_q8_f32(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ w,
    float* __restrict__ out,
    signed char* __restrict__ qx,
    float* __restrict__ xs,
    int C,
    float eps
) {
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
        s.x = xv.x + dv.x;
        s.y = xv.y + dv.y;
        s.z = xv.z + dv.z;
        s.w = xv.w + dv.w;
        x4[i] = s;
        vsum = fmaf(s.x, s.x, vsum);
        vsum = fmaf(s.y, s.y, vsum);
        vsum = fmaf(s.z, s.z, vsum);
        vsum = fmaf(s.w, s.w, vsum);
    }
    vsum = q3cp_warp_sum(vsum);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[warpId] = vsum;
    __syncthreads();
    if (warpId == 0) {
        float val = (lane < 8) ? sWarp[lane] : 0.0f;
        val = q3cp_warp_sum(val);
        if (lane == 0) sWarp[0] = rsqrtf(val / (float)C + eps);
    }
    __syncthreads();
    float invRms = sWarp[0];
    const float4* w4 = (const float4*)w;
    float4* o4 = (float4*)out;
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
    __syncthreads();
    int nGroups = C >> 6;
    for (int g = warpId; g < nGroups; g += 8) {
        q3cp_quant_group64_q8(out, qx, xs, g, lane);
    }
}

static __device__ __forceinline__ int q3cp_q8_dp4a_16(uint4 w, int4 x) {
    int acc = __dp4a((int)w.x, x.x, 0);
    acc = __dp4a((int)w.y, x.y, acc);
    acc = __dp4a((int)w.z, x.z, acc);
    acc = __dp4a((int)w.w, x.w, acc);
    return acc;
}

extern "C" __global__ void q3cp_gemv_q8_dp4a(
    const signed char* __restrict__ W,
    const float* __restrict__ scales,
    const int* __restrict__ qx,
    const float* __restrict__ xs,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warpId;
    if (r >= rows) return;

    int gpr = cols >> 6;
    const uint4* row = (const uint4*)(W + (size_t)r * (size_t)cols);
    const float* sc = scales + (size_t)r * (size_t)gpr;
    const int4* qx4 = (const int4*)qx;
    int cols16 = cols >> 4;

    float sum = 0.0f;
    for (int i = lane; i < cols16; i += 32) {
        int4 xv = __ldg(qx4 + i);
        int g = i >> 2;
        sum = fmaf((float)q3cp_q8_dp4a_16(__ldg(row + i), xv), __ldg(xs + g) * __ldg(sc + g), sum);
    }
    sum = q3cp_warp_sum(sum);
    if (lane == 0) {
        if (bias != nullptr) sum += __ldg(bias + r);
        out[r] = sum;
    }
}

extern "C" __global__ void q3cp_gemv_qkv_q8_dp4a(
    const signed char* __restrict__ wQ,
    const float* __restrict__ sQ,
    const float* __restrict__ bQ,
    const signed char* __restrict__ wK,
    const float* __restrict__ sK,
    const float* __restrict__ bK,
    const signed char* __restrict__ wV,
    const float* __restrict__ sV,
    const float* __restrict__ bV,
    const int* __restrict__ qx,
    const float* __restrict__ xs,
    float* __restrict__ outQ,
    float* __restrict__ outK,
    float* __restrict__ outV,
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
    float* out;
    int r0, rows;
    if (gr0 < qDim) {
        W = wQ; scales = sQ; bias = bQ; out = outQ; r0 = gr0; rows = qDim;
    } else if (gr0 < qDim + kvDim) {
        W = wK; scales = sK; bias = bK; out = outK; r0 = gr0 - qDim; rows = kvDim;
    } else {
        W = wV; scales = sV; bias = bV; out = outV; r0 = gr0 - qDim - kvDim; rows = kvDim;
    }
    int r1 = r0 + 1;
    bool has1 = (r1 < rows);
    int gpr = cols >> 6;
    const uint4* row0 = (const uint4*)(W + (size_t)r0 * (size_t)cols);
    const uint4* row1 = has1 ? (const uint4*)(W + (size_t)r1 * (size_t)cols) : row0;
    const float* sc0 = scales + (size_t)r0 * (size_t)gpr;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)gpr) : sc0;
    const int4* qx4 = (const int4*)qx;
    int cols16 = cols >> 4;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int i = lane; i < cols16; i += 32) {
        int4 xv = __ldg(qx4 + i);
        int g = i >> 2;
        float xsc = __ldg(xs + g);
        sum0 = fmaf((float)q3cp_q8_dp4a_16(__ldg(row0 + i), xv), xsc * __ldg(sc0 + g), sum0);
        if (has1) {
            sum1 = fmaf((float)q3cp_q8_dp4a_16(__ldg(row1 + i), xv), xsc * __ldg(sc1 + g), sum1);
        }
    }
    sum0 = q3cp_warp_sum(sum0);
    sum1 = q3cp_warp_sum(sum1);
    if (lane == 0) {
        if (bias != nullptr) {
            sum0 += __ldg(bias + r0);
            if (has1) sum1 += __ldg(bias + r1);
        }
        out[r0] = sum0;
        if (has1) out[r1] = sum1;
    }
}

extern "C" __global__ void q3cp_gemv_gate_up_swiglu_q8_dp4a(
    const signed char* __restrict__ wGate,
    const float* __restrict__ sGate,
    const signed char* __restrict__ wUp,
    const float* __restrict__ sUp,
    const int* __restrict__ qx,
    const float* __restrict__ xs,
    float* __restrict__ out,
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
    const int4* qx4 = (const int4*)qx;
    int cols16 = cols >> 4;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int i = lane; i < cols16; i += 32) {
        int4 xv = __ldg(qx4 + i);
        int g = i >> 2;
        float xsc = __ldg(xs + g);
        g0 = fmaf((float)q3cp_q8_dp4a_16(__ldg(gRow0 + i), xv), xsc * __ldg(gSc0 + g), g0);
        u0 = fmaf((float)q3cp_q8_dp4a_16(__ldg(uRow0 + i), xv), xsc * __ldg(uSc0 + g), u0);
        if (has1) {
            g1 = fmaf((float)q3cp_q8_dp4a_16(__ldg(gRow1 + i), xv), xsc * __ldg(gSc1 + g), g1);
            u1 = fmaf((float)q3cp_q8_dp4a_16(__ldg(uRow1 + i), xv), xsc * __ldg(uSc1 + g), u1);
        }
    }
    g0 = q3cp_warp_sum(g0);
    u0 = q3cp_warp_sum(u0);
    g1 = q3cp_warp_sum(g1);
    u1 = q3cp_warp_sum(u1);
    if (lane == 0) {
        out[r0] = (g0 / (1.0f + expf(-g0))) * u0;
        if (has1) out[r1] = (g1 / (1.0f + expf(-g1))) * u1;
    }
}

// =========================================================================
// Fused Gate+Up+SwiGLU 2-row GEMV kernels for T=1 (no bias)
// =========================================================================

extern "C" __global__ void q3cp_gemv_gate_up_swiglu_q8_2row(
    const signed char* __restrict__ wGate,
    const float* __restrict__ sGate,
    const signed char* __restrict__ wUp,
    const float* __restrict__ sUp,
    const float* __restrict__ x,
    float* __restrict__ out,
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

    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    size_t rowOff0 = (size_t)r0 * (size_t)cols;
    size_t rowOff1 = has1 ? ((size_t)r1 * (size_t)cols) : rowOff0;
    size_t scOff0 = (size_t)r0 * (size_t)groupsPerRow;
    size_t scOff1 = has1 ? ((size_t)r1 * (size_t)groupsPerRow) : scOff0;

    const uint4* gRow0 = (const uint4*)(wGate + rowOff0);
    const uint4* gRow1 = (const uint4*)(wGate + rowOff1);
    const uint4* uRow0 = (const uint4*)(wUp + rowOff0);
    const uint4* uRow1 = (const uint4*)(wUp + rowOff1);
    const float* gSc0 = sGate + scOff0;
    const float* gSc1 = sGate + scOff1;
    const float* uSc0 = sUp + scOff0;
    const float* uSc1 = sUp + scOff1;
    const float4* x4 = (const float4*)x;
    int cols16 = cols >> 4;
    int gShift = __ffs(groupSize) - 5;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int i = lane; i < cols16; i += 32) {
        int xb = i << 2;
        float4 b0 = __ldg(x4 + xb + 0);
        float4 b1 = __ldg(x4 + xb + 1);
        float4 b2 = __ldg(x4 + xb + 2);
        float4 b3 = __ldg(x4 + xb + 3);
        int g = i >> gShift;
        g0 = fmaf(q3cp_q8_dot16(__ldg(gRow0 + i), b0, b1, b2, b3), __ldg(gSc0 + g), g0);
        u0 = fmaf(q3cp_q8_dot16(__ldg(uRow0 + i), b0, b1, b2, b3), __ldg(uSc0 + g), u0);
        if (has1) {
            g1 = fmaf(q3cp_q8_dot16(__ldg(gRow1 + i), b0, b1, b2, b3), __ldg(gSc1 + g), g1);
            u1 = fmaf(q3cp_q8_dot16(__ldg(uRow1 + i), b0, b1, b2, b3), __ldg(uSc1 + g), u1);
        }
    }
    g0 = q3cp_warp_sum(g0);
    u0 = q3cp_warp_sum(u0);
    g1 = q3cp_warp_sum(g1);
    u1 = q3cp_warp_sum(u1);
    if (lane == 0) {
        out[r0] = (g0 / (1.0f + expf(-g0))) * u0;
        if (has1) out[r1] = (g1 / (1.0f + expf(-g1))) * u1;
    }
}

extern "C" __global__ void q3cp_gemv_gate_up_swiglu_q4_2row(
    const unsigned char* __restrict__ wGate,
    const float* __restrict__ sGate,
    const unsigned char* __restrict__ wUp,
    const float* __restrict__ sUp,
    const float* __restrict__ x,
    float* __restrict__ out,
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

    int bytesPerRow = (cols + 1) >> 1;
    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    size_t rowOff0 = (size_t)r0 * (size_t)bytesPerRow;
    size_t rowOff1 = has1 ? ((size_t)r1 * (size_t)bytesPerRow) : rowOff0;
    size_t scOff0 = (size_t)r0 * (size_t)groupsPerRow;
    size_t scOff1 = has1 ? ((size_t)r1 * (size_t)groupsPerRow) : scOff0;

    const unsigned char* gPtr0 = wGate + rowOff0;
    const unsigned char* gPtr1 = wGate + rowOff1;
    const unsigned char* uPtr0 = wUp + rowOff0;
    const unsigned char* uPtr1 = wUp + rowOff1;
    const float* gSc0 = sGate + scOff0;
    const float* gSc1 = sGate + scOff1;
    const float* uSc0 = sUp + scOff0;
    const float* uSc1 = sUp + scOff1;
    const float4* x4 = (const float4*)x;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    if ((cols & 31) == 0 && groupSize >= 32 && ((((unsigned long long)wGate | (unsigned long long)wUp) & 15ULL) == 0ULL)) {
        const uint4* gRow0 = (const uint4*)gPtr0;
        const uint4* gRow1 = (const uint4*)gPtr1;
        const uint4* uRow0 = (const uint4*)uPtr0;
        const uint4* uRow1 = (const uint4*)uPtr1;
        int cols32 = cols >> 5;
        int gShift = __ffs(groupSize) - 6;
        for (int i = lane; i < cols32; i += 32) {
            int xb = i << 3;
            float4 b0 = __ldg(x4 + xb + 0);
            float4 b1 = __ldg(x4 + xb + 1);
            float4 b2 = __ldg(x4 + xb + 2);
            float4 b3 = __ldg(x4 + xb + 3);
            float4 b4 = __ldg(x4 + xb + 4);
            float4 b5 = __ldg(x4 + xb + 5);
            float4 b6 = __ldg(x4 + xb + 6);
            float4 b7 = __ldg(x4 + xb + 7);
            int g = i >> gShift;
            {
                uint4 p = __ldg(gRow0 + i);
                float acc = q3cp_q4_dot8(p.x, b0, b1) + q3cp_q4_dot8(p.y, b2, b3) +
                            q3cp_q4_dot8(p.z, b4, b5) + q3cp_q4_dot8(p.w, b6, b7);
                g0 = fmaf(acc, __ldg(gSc0 + g), g0);
            }
            {
                uint4 p = __ldg(uRow0 + i);
                float acc = q3cp_q4_dot8(p.x, b0, b1) + q3cp_q4_dot8(p.y, b2, b3) +
                            q3cp_q4_dot8(p.z, b4, b5) + q3cp_q4_dot8(p.w, b6, b7);
                u0 = fmaf(acc, __ldg(uSc0 + g), u0);
            }
            if (has1) {
                {
                    uint4 p = __ldg(gRow1 + i);
                    float acc = q3cp_q4_dot8(p.x, b0, b1) + q3cp_q4_dot8(p.y, b2, b3) +
                                q3cp_q4_dot8(p.z, b4, b5) + q3cp_q4_dot8(p.w, b6, b7);
                    g1 = fmaf(acc, __ldg(gSc1 + g), g1);
                }
                {
                    uint4 p = __ldg(uRow1 + i);
                    float acc = q3cp_q4_dot8(p.x, b0, b1) + q3cp_q4_dot8(p.y, b2, b3) +
                                q3cp_q4_dot8(p.z, b4, b5) + q3cp_q4_dot8(p.w, b6, b7);
                    u1 = fmaf(acc, __ldg(uSc1 + g), u1);
                }
            }
        }
    } else {
        int cols16 = cols >> 4;
        int gShift = __ffs(groupSize) - 5;
        bool align8 = ((((unsigned long long)wGate | (unsigned long long)wUp) & 7ULL) == 0ULL);
        for (int i = lane; i < cols16; i += 32) {
            int xb = i << 2;
            float4 b0 = __ldg(x4 + xb + 0);
            float4 b1 = __ldg(x4 + xb + 1);
            float4 b2 = __ldg(x4 + xb + 2);
            float4 b3 = __ldg(x4 + xb + 3);
            int g = i >> gShift;
            unsigned int px, py;
            if (align8) {
                uint2 p = __ldg(((const uint2*)gPtr0) + i); px = p.x; py = p.y;
            } else {
                const unsigned int* p = (const unsigned int*)gPtr0;
                px = __ldg(p + (i << 1)); py = __ldg(p + (i << 1) + 1);
            }
            g0 = fmaf(q3cp_q4_dot8(px, b0, b1) + q3cp_q4_dot8(py, b2, b3), __ldg(gSc0 + g), g0);
            if (align8) {
                uint2 p = __ldg(((const uint2*)uPtr0) + i); px = p.x; py = p.y;
            } else {
                const unsigned int* p = (const unsigned int*)uPtr0;
                px = __ldg(p + (i << 1)); py = __ldg(p + (i << 1) + 1);
            }
            u0 = fmaf(q3cp_q4_dot8(px, b0, b1) + q3cp_q4_dot8(py, b2, b3), __ldg(uSc0 + g), u0);
            if (has1) {
                if (align8) {
                    uint2 p = __ldg(((const uint2*)gPtr1) + i); px = p.x; py = p.y;
                } else {
                    const unsigned int* p = (const unsigned int*)gPtr1;
                    px = __ldg(p + (i << 1)); py = __ldg(p + (i << 1) + 1);
                }
                g1 = fmaf(q3cp_q4_dot8(px, b0, b1) + q3cp_q4_dot8(py, b2, b3), __ldg(gSc1 + g), g1);
                if (align8) {
                    uint2 p = __ldg(((const uint2*)uPtr1) + i); px = p.x; py = p.y;
                } else {
                    const unsigned int* p = (const unsigned int*)uPtr1;
                    px = __ldg(p + (i << 1)); py = __ldg(p + (i << 1) + 1);
                }
                u1 = fmaf(q3cp_q4_dot8(px, b0, b1) + q3cp_q4_dot8(py, b2, b3), __ldg(uSc1 + g), u1);
            }
        }
    }
    g0 = q3cp_warp_sum(g0);
    u0 = q3cp_warp_sum(u0);
    g1 = q3cp_warp_sum(g1);
    u1 = q3cp_warp_sum(u1);
    if (lane == 0) {
        out[r0] = (g0 / (1.0f + expf(-g0))) * u0;
        if (has1) out[r1] = (g1 / (1.0f + expf(-g1))) * u1;
    }
}

// =========================================================================
// T=1 GEMV kernels (optional bias and optional residual add)
// =========================================================================

extern "C" __global__ void q3cp_gemv_f32(
    const float* __restrict__ W,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warpId;
    if (r >= rows) return;

    const float* row = W + (size_t)r * (size_t)cols;
    float sum = 0.0f;
    if ((cols & 3) == 0 && ((((unsigned long long)row) & 15ULL) == 0ULL) && ((((unsigned long long)x) & 15ULL) == 0ULL)) {
        const float4* r4 = (const float4*)row;
        const float4* x4 = (const float4*)x;
        int n4 = cols >> 2;
        for (int i = lane; i < n4; i += 32) {
            float4 a = __ldg(r4 + i);
            float4 b = __ldg(x4 + i);
            sum = fmaf(a.x, b.x, sum);
            sum = fmaf(a.y, b.y, sum);
            sum = fmaf(a.z, b.z, sum);
            sum = fmaf(a.w, b.w, sum);
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            sum = fmaf(__ldg(row + c), __ldg(x + c), sum);
        }
    }
    sum = q3cp_warp_sum(sum);
    if (lane == 0) {
        if (bias != nullptr) sum += __ldg(bias + r);
        if (residual != nullptr) sum += residual[r];
        out[r] = sum;
    }
}

extern "C" __global__ void q3cp_gemv_q8(
    const signed char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int rows,
    int cols,
    int groupSize
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warpId;
    if (r >= rows) return;

    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    const signed char* row = W + (size_t)r * (size_t)cols;
    const float* rowScales = scales + (size_t)r * (size_t)groupsPerRow;
    float sum = 0.0f;
    if (groupSize >= 16 && (cols & 15) == 0 && (groupSize & (groupSize - 1)) == 0 &&
        ((((unsigned long long)row) & 15ULL) == 0ULL) && ((((unsigned long long)x) & 15ULL) == 0ULL)) {
        const uint4* r16 = (const uint4*)row;
        const float4* x4 = (const float4*)x;
        int n16 = cols >> 4;
        int gShift = __ffs(groupSize) - 5;
        for (int i = lane; i < n16; i += 32) {
            uint4 p = __ldg(r16 + i);
            float s = __ldg(rowScales + (i >> gShift));
            int xb = i << 2;
            float acc = q3cp_q8_dot16(p, __ldg(x4 + xb), __ldg(x4 + xb + 1), __ldg(x4 + xb + 2), __ldg(x4 + xb + 3));
            sum = fmaf(acc, s, sum);
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            sum = fmaf((float)__ldg(row + c) * __ldg(rowScales + c / groupSize), __ldg(x + c), sum);
        }
    }
    sum = q3cp_warp_sum(sum);
    if (lane == 0) {
        if (bias != nullptr) sum += __ldg(bias + r);
        if (residual != nullptr) sum += residual[r];
        out[r] = sum;
    }
}

extern "C" __global__ void q3cp_gemv_q8_2row(
    const signed char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ out,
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

    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    const uint4* row0 = (const uint4*)(W + (size_t)r0 * (size_t)cols);
    const uint4* row1 = has1 ? (const uint4*)(W + (size_t)r1 * (size_t)cols) : row0;
    const float* sc0 = scales + (size_t)r0 * (size_t)groupsPerRow;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)groupsPerRow) : sc0;
    const float4* x4 = (const float4*)x;
    int cols16 = cols >> 4;
    int gShift = __ffs(groupSize) - 5;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int i = lane; i < cols16; i += 32) {
        int xb = i << 2;
        int g = i >> gShift;
        uint4 p0 = __ldg(row0 + i);
        float acc0 = q3cp_q8_dot4(p0.x, __ldg(x4 + xb + 0))
                   + q3cp_q8_dot4(p0.y, __ldg(x4 + xb + 1))
                   + q3cp_q8_dot4(p0.z, __ldg(x4 + xb + 2))
                   + q3cp_q8_dot4(p0.w, __ldg(x4 + xb + 3));
        sum0 = fmaf(acc0, __ldg(sc0 + g), sum0);
        if (has1) {
            uint4 p1 = __ldg(row1 + i);
            float acc1 = q3cp_q8_dot4(p1.x, __ldg(x4 + xb + 0))
                       + q3cp_q8_dot4(p1.y, __ldg(x4 + xb + 1))
                       + q3cp_q8_dot4(p1.z, __ldg(x4 + xb + 2))
                       + q3cp_q8_dot4(p1.w, __ldg(x4 + xb + 3));
            sum1 = fmaf(acc1, __ldg(sc1 + g), sum1);
        }
    }
    sum0 = q3cp_warp_sum(sum0);
    sum1 = q3cp_warp_sum(sum1);
    if (lane == 0) {
        if (bias != nullptr) {
            sum0 += __ldg(bias + r0);
            if (has1) sum1 += __ldg(bias + r1);
        }
        if (residual != nullptr) {
            sum0 += residual[r0];
            if (has1) sum1 += residual[r1];
        }
        out[r0] = sum0;
        if (has1) out[r1] = sum1;
    }
}

extern "C" __global__ void q3cp_gemv_q4(
    const unsigned char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int rows,
    int cols,
    int groupSize
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warpId;
    if (r >= rows) return;

    int bytesPerRow = (cols + 1) >> 1;
    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    const unsigned char* row = W + (size_t)r * (size_t)bytesPerRow;
    const float* rowScales = scales + (size_t)r * (size_t)groupsPerRow;
    float sum = 0.0f;
    if ((cols & 7) == 0 && (groupSize & 7) == 0 &&
        ((((unsigned long long)row) & 3ULL) == 0ULL) && ((((unsigned long long)x) & 15ULL) == 0ULL)) {
        const unsigned int* r32 = (const unsigned int*)row;
        const float4* x4 = (const float4*)x;
        int chunks = cols >> 3;
        for (int i = lane; i < chunks; i += 32) {
            unsigned int p = __ldg(r32 + i);
            float s = __ldg(rowScales + (i << 3) / groupSize);
            sum = fmaf(q3cp_q4_dot8(p, __ldg(x4 + i * 2), __ldg(x4 + i * 2 + 1)), s, sum);
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            unsigned char b = __ldg(row + (c >> 1));
            int nib = ((c & 1) == 0) ? (b & 0x0F) : (b >> 4);
            sum = fmaf((float)(nib - 8) * __ldg(rowScales + c / groupSize), __ldg(x + c), sum);
        }
    }
    sum = q3cp_warp_sum(sum);
    if (lane == 0) {
        if (bias != nullptr) sum += __ldg(bias + r);
        if (residual != nullptr) sum += residual[r];
        out[r] = sum;
    }
}

extern "C" __global__ void q3cp_gemv_q4_2row(
    const unsigned char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ out,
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

    int bytesPerRow = (cols + 1) >> 1;
    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    const unsigned char* rptr0 = W + (size_t)r0 * (size_t)bytesPerRow;
    const unsigned char* rptr1 = has1 ? (W + (size_t)r1 * (size_t)bytesPerRow) : rptr0;
    const float* sc0 = scales + (size_t)r0 * (size_t)groupsPerRow;
    const float* sc1 = has1 ? (scales + (size_t)r1 * (size_t)groupsPerRow) : sc0;
    const float4* x4 = (const float4*)x;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if ((cols & 31) == 0 && groupSize >= 32 && ((((unsigned long long)W) & 15ULL) == 0ULL)) {
        const uint4* row0 = (const uint4*)rptr0;
        const uint4* row1 = (const uint4*)rptr1;
        int cols32 = cols >> 5;
        int gShift = __ffs(groupSize) - 6;
        for (int i = lane; i < cols32; i += 32) {
            int xb = i << 3;
            int g = i >> gShift;

            uint4 p0 = __ldg(row0 + i);
            float acc0 = q3cp_q4_dot8(p0.x, __ldg(x4 + xb + 0), __ldg(x4 + xb + 1)) +
                         q3cp_q4_dot8(p0.y, __ldg(x4 + xb + 2), __ldg(x4 + xb + 3)) +
                         q3cp_q4_dot8(p0.z, __ldg(x4 + xb + 4), __ldg(x4 + xb + 5)) +
                         q3cp_q4_dot8(p0.w, __ldg(x4 + xb + 6), __ldg(x4 + xb + 7));
            sum0 = fmaf(acc0, __ldg(sc0 + g), sum0);

            if (has1) {
                uint4 p1 = __ldg(row1 + i);
                float acc1 = q3cp_q4_dot8(p1.x, __ldg(x4 + xb + 0), __ldg(x4 + xb + 1)) +
                             q3cp_q4_dot8(p1.y, __ldg(x4 + xb + 2), __ldg(x4 + xb + 3)) +
                             q3cp_q4_dot8(p1.z, __ldg(x4 + xb + 4), __ldg(x4 + xb + 5)) +
                             q3cp_q4_dot8(p1.w, __ldg(x4 + xb + 6), __ldg(x4 + xb + 7));
                sum1 = fmaf(acc1, __ldg(sc1 + g), sum1);
            }
        }
    } else {
        int cols16 = cols >> 4;
        int gShift = __ffs(groupSize) - 5;
        bool align8 = ((((unsigned long long)W) & 7ULL) == 0ULL);
        const uint2* row0u2 = (const uint2*)rptr0;
        const uint2* row1u2 = (const uint2*)rptr1;
        const unsigned int* row0u32 = (const unsigned int*)rptr0;
        const unsigned int* row1u32 = (const unsigned int*)rptr1;
        for (int i = lane; i < cols16; i += 32) {
            int xb = i << 2;
            float4 b0 = __ldg(x4 + xb + 0);
            float4 b1 = __ldg(x4 + xb + 1);
            float4 b2 = __ldg(x4 + xb + 2);
            float4 b3 = __ldg(x4 + xb + 3);
            int g = i >> gShift;
            unsigned int p0x = align8 ? __ldg(row0u2 + i).x : __ldg(row0u32 + (i << 1));
            unsigned int p0y = align8 ? __ldg(row0u2 + i).y : __ldg(row0u32 + (i << 1) + 1);
            sum0 = fmaf(q3cp_q4_dot8(p0x, b0, b1) + q3cp_q4_dot8(p0y, b2, b3), __ldg(sc0 + g), sum0);
            if (has1) {
                unsigned int p1x = align8 ? __ldg(row1u2 + i).x : __ldg(row1u32 + (i << 1));
                unsigned int p1y = align8 ? __ldg(row1u2 + i).y : __ldg(row1u32 + (i << 1) + 1);
                sum1 = fmaf(q3cp_q4_dot8(p1x, b0, b1) + q3cp_q4_dot8(p1y, b2, b3), __ldg(sc1 + g), sum1);
            }
        }
    }
    sum0 = q3cp_warp_sum(sum0);
    sum1 = q3cp_warp_sum(sum1);
    if (lane == 0) {
        if (bias != nullptr) {
            sum0 += __ldg(bias + r0);
            if (has1) sum1 += __ldg(bias + r1);
        }
        if (residual != nullptr) {
            sum0 += residual[r0];
            if (has1) sum1 += residual[r1];
        }
        out[r0] = sum0;
        if (has1) out[r1] = sum1;
    }
}

// =========================================================================
// T=2 Prefill GEMM kernels: read each weight once for BOTH tokens 0 and 1!
// =========================================================================

extern "C" __global__ void q3cp_gemm_t2_f32(
    const float* __restrict__ W,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warpId;
    if (r >= rows) return;

    const float* row = W + (size_t)r * (size_t)cols;
    const float* x0 = x;
    const float* x1 = x + cols;
    float sum0 = 0.0f, sum1 = 0.0f;
    if ((cols & 3) == 0 && ((((unsigned long long)row) & 15ULL) == 0ULL) && ((((unsigned long long)x) & 15ULL) == 0ULL)) {
        const float4* r4 = (const float4*)row;
        const float4* x04 = (const float4*)x0;
        const float4* x14 = (const float4*)x1;
        int n4 = cols >> 2;
        for (int i = lane; i < n4; i += 32) {
            float4 wv = __ldg(r4 + i);
            float4 a = __ldg(x04 + i);
            float4 b = __ldg(x14 + i);
            sum0 = fmaf(wv.x, a.x, fmaf(wv.y, a.y, fmaf(wv.z, a.z, fmaf(wv.w, a.w, sum0))));
            sum1 = fmaf(wv.x, b.x, fmaf(wv.y, b.y, fmaf(wv.z, b.z, fmaf(wv.w, b.w, sum1))));
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float wv = __ldg(row + c);
            sum0 = fmaf(wv, __ldg(x0 + c), sum0);
            sum1 = fmaf(wv, __ldg(x1 + c), sum1);
        }
    }
    sum0 = q3cp_warp_sum(sum0);
    sum1 = q3cp_warp_sum(sum1);
    if (lane == 0) {
        float bv = (bias != nullptr) ? __ldg(bias + r) : 0.0f;
        sum0 += bv;
        sum1 += bv;
        if (residual != nullptr) {
            sum0 += residual[r];
            sum1 += residual[rows + r];
        }
        out[r] = sum0;
        out[rows + r] = sum1;
    }
}

extern "C" __global__ void q3cp_gemm_t2_q8(
    const signed char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int rows,
    int cols,
    int groupSize
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warpId;
    if (r >= rows) return;

    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    const signed char* row = W + (size_t)r * (size_t)cols;
    const float* rowScales = scales + (size_t)r * (size_t)groupsPerRow;
    const float* x0 = x;
    const float* x1 = x + cols;
    float sum0 = 0.0f, sum1 = 0.0f;
    if (groupSize >= 16 && (cols & 15) == 0 && (groupSize & (groupSize - 1)) == 0 &&
        ((((unsigned long long)row) & 15ULL) == 0ULL) && ((((unsigned long long)x) & 15ULL) == 0ULL)) {
        const uint4* r16 = (const uint4*)row;
        const float4* x04 = (const float4*)x0;
        const float4* x14 = (const float4*)x1;
        int n16 = cols >> 4;
        int gShift = __ffs(groupSize) - 5;
        for (int i = lane; i < n16; i += 32) {
            uint4 p = __ldg(r16 + i);
            float s = __ldg(rowScales + (i >> gShift));
            int xb = i << 2;
            sum0 = fmaf(q3cp_q8_dot16(p, __ldg(x04 + xb), __ldg(x04 + xb + 1), __ldg(x04 + xb + 2), __ldg(x04 + xb + 3)), s, sum0);
            sum1 = fmaf(q3cp_q8_dot16(p, __ldg(x14 + xb), __ldg(x14 + xb + 1), __ldg(x14 + xb + 2), __ldg(x14 + xb + 3)), s, sum1);
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float wv = (float)__ldg(row + c) * __ldg(rowScales + c / groupSize);
            sum0 = fmaf(wv, __ldg(x0 + c), sum0);
            sum1 = fmaf(wv, __ldg(x1 + c), sum1);
        }
    }
    sum0 = q3cp_warp_sum(sum0);
    sum1 = q3cp_warp_sum(sum1);
    if (lane == 0) {
        float bv = (bias != nullptr) ? __ldg(bias + r) : 0.0f;
        sum0 += bv;
        sum1 += bv;
        if (residual != nullptr) {
            sum0 += residual[r];
            sum1 += residual[rows + r];
        }
        out[r] = sum0;
        out[rows + r] = sum1;
    }
}

extern "C" __global__ void q3cp_gemm_t2_q4(
    const unsigned char* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int rows,
    int cols,
    int groupSize
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warpId;
    if (r >= rows) return;

    int bytesPerRow = (cols + 1) >> 1;
    int groupsPerRow = (cols + groupSize - 1) / groupSize;
    const unsigned char* row = W + (size_t)r * (size_t)bytesPerRow;
    const float* rowScales = scales + (size_t)r * (size_t)groupsPerRow;
    const float* x0 = x;
    const float* x1 = x + cols;
    float sum0 = 0.0f, sum1 = 0.0f;
    if ((cols & 7) == 0 && (groupSize & 7) == 0 &&
        ((((unsigned long long)row) & 3ULL) == 0ULL) && ((((unsigned long long)x) & 15ULL) == 0ULL)) {
        const unsigned int* r32 = (const unsigned int*)row;
        const float4* x04 = (const float4*)x0;
        const float4* x14 = (const float4*)x1;
        int chunks = cols >> 3;
        for (int i = lane; i < chunks; i += 32) {
            unsigned int p = __ldg(r32 + i);
            float s = __ldg(rowScales + (i << 3) / groupSize);
            sum0 = fmaf(q3cp_q4_dot8(p, __ldg(x04 + i * 2), __ldg(x04 + i * 2 + 1)), s, sum0);
            sum1 = fmaf(q3cp_q4_dot8(p, __ldg(x14 + i * 2), __ldg(x14 + i * 2 + 1)), s, sum1);
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            unsigned char b = __ldg(row + (c >> 1));
            int nib = ((c & 1) == 0) ? (b & 0x0F) : (b >> 4);
            float wv = (float)(nib - 8) * __ldg(rowScales + c / groupSize);
            sum0 = fmaf(wv, __ldg(x0 + c), sum0);
            sum1 = fmaf(wv, __ldg(x1 + c), sum1);
        }
    }
    sum0 = q3cp_warp_sum(sum0);
    sum1 = q3cp_warp_sum(sum1);
    if (lane == 0) {
        float bv = (bias != nullptr) ? __ldg(bias + r) : 0.0f;
        sum0 += bv;
        sum1 += bv;
        if (residual != nullptr) {
            sum0 += residual[r];
            sum1 += residual[rows + r];
        }
        out[r] = sum0;
        out[rows + r] = sum1;
    }
}

// =========================================================================
// Fused per-head Q/K RMSNorm + NeoX RoPE + KV cache append
// Grid: (T*(numQHeads+numKVHeads) + 3)/4, block: 128 (4 warps, 1 head/warp)
// Supports even headDim <= 256.
// =========================================================================

extern "C" __global__ void q3cp_qknorm_rope_kv_f32(
    float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ kCache,
    float* __restrict__ vCache,
    const float* __restrict__ qNorm,
    const float* __restrict__ kNorm,
    const float* __restrict__ cosTable,
    const float* __restrict__ sinTable,
    int startPos,
    int T,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float eps
) {
    __shared__ float sBuf[4][256];
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int headsPerTok = numQHeads + numKVHeads;
    int pair = (int)blockIdx.x * 4 + warpId;
    if (pair >= T * headsPerTok) return;

    int t = pair / headsPerTok;
    int h = pair - t * headsPerTok;
    int pos = startPos + t;
    int half = headDim >> 1;
    const float* cs = cosTable + (size_t)pos * (size_t)half;
    const float* sn = sinTable + (size_t)pos * (size_t)half;

    if (h < numQHeads) {
        float* qh = Q + ((size_t)t * (size_t)numQHeads + (size_t)h) * (size_t)headDim;
        float vsum = 0.0f;
        for (int d = lane; d < headDim; d += 32) {
            float v = qh[d];
            vsum = fmaf(v, v, vsum);
            sBuf[warpId][d] = v;
        }
        vsum = q3cp_warp_sum(vsum);
        float invRms = rsqrtf(vsum / (float)headDim + eps);
        for (int d = lane; d < headDim; d += 32) {
            sBuf[warpId][d] *= invRms * __ldg(qNorm + d);
        }
        __syncwarp();
        for (int i = lane; i < half; i += 32) {
            float x0 = sBuf[warpId][i];
            float x1 = sBuf[warpId][i + half];
            float c = __ldg(cs + i);
            float s = __ldg(sn + i);
            qh[i] = x0 * c - x1 * s;
            qh[i + half] = x0 * s + x1 * c;
        }
    } else {
        int kh = h - numQHeads;
        int kvDim = numKVHeads * headDim;
        const float* kIn = K + ((size_t)t * (size_t)numKVHeads + (size_t)kh) * (size_t)headDim;
        const float* vIn = V + ((size_t)t * (size_t)numKVHeads + (size_t)kh) * (size_t)headDim;
        float* kDst = kCache + (size_t)pos * (size_t)kvDim + (size_t)kh * (size_t)headDim;
        float* vDst = vCache + (size_t)pos * (size_t)kvDim + (size_t)kh * (size_t)headDim;
        float vsum = 0.0f;
        for (int d = lane; d < headDim; d += 32) {
            float v = kIn[d];
            vsum = fmaf(v, v, vsum);
            sBuf[warpId][d] = v;
            vDst[d] = vIn[d];
        }
        vsum = q3cp_warp_sum(vsum);
        float invRms = rsqrtf(vsum / (float)headDim + eps);
        for (int d = lane; d < headDim; d += 32) {
            sBuf[warpId][d] *= invRms * __ldg(kNorm + d);
        }
        __syncwarp();
        for (int i = lane; i < half; i += 32) {
            float x0 = sBuf[warpId][i];
            float x1 = sBuf[warpId][i + half];
            float c = __ldg(cs + i);
            float s = __ldg(sn + i);
            kDst[i] = x0 * c - x1 * s;
            kDst[i + half] = x0 * s + x1 * c;
        }
    }
}

// =========================================================================
// Causal GQA Attention over KV cache [0..startPos+t]
// Grid: (T*numQHeads + 3)/4, block: 128 (4 warps, 1 (t, qh) per warp).
// Supports headDim <= 256.
// =========================================================================

extern "C" __global__ void q3cp_attn_f32(
    const float* __restrict__ Q,
    const float* __restrict__ kCache,
    const float* __restrict__ vCache,
    float* __restrict__ Out,
    int startPos,
    int T,
    int numQHeads,
    int numKVHeads,
    int headDim,
    float scale
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int qPair = (int)blockIdx.x * 4 + warpId;
    if (qPair >= T * numQHeads) return;

    int t = qPair / numQHeads;
    int qh = qPair - t * numQHeads;
    int headsPerKV = numQHeads / numKVHeads;
    int kvh = qh / headsPerKV;
    int kvDim = numKVHeads * headDim;
    int qLen = startPos + t + 1;

    int dIters = (headDim + 31) >> 5;
    if (dIters > 8) dIters = 8;
    float qReg[8];
    float oReg[8];
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        qReg[it] = 0.0f;
        oReg[it] = 0.0f;
    }

    const float* qPtr = Q + ((size_t)t * (size_t)numQHeads + (size_t)qh) * (size_t)headDim;
    for (int it = 0; it < dIters; ++it) {
        int d = lane + (it << 5);
        if (d < headDim) qReg[it] = __ldg(qPtr + d);
    }

    float m = -1e30f;
    float l = 0.0f;
    for (int s = 0; s < qLen; ++s) {
        const float* kPtr = kCache + (size_t)s * (size_t)kvDim + (size_t)kvh * (size_t)headDim;
        const float* vPtr = vCache + (size_t)s * (size_t)kvDim + (size_t)kvh * (size_t)headDim;
        float dot = 0.0f;
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            if (d < headDim) dot = fmaf(qReg[it], __ldg(kPtr + d), dot);
        }
        dot = q3cp_warp_sum(dot) * scale;
        float mNew = fmaxf(m, dot);
        float alpha = (l > 0.0f) ? expf(m - mNew) : 0.0f;
        float p = expf(dot - mNew);
        for (int it = 0; it < dIters; ++it) {
            int d = lane + (it << 5);
            if (d < headDim) oReg[it] = fmaf(p, __ldg(vPtr + d), oReg[it] * alpha);
        }
        m = mNew;
        l = l * alpha + p;
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* oPtr = Out + ((size_t)t * (size_t)numQHeads + (size_t)qh) * (size_t)headDim;
    for (int it = 0; it < dIters; ++it) {
        int d = lane + (it << 5);
        if (d < headDim) oPtr[d] = oReg[it] * invL;
    }
}

// Fused T=1 Causal GQA Attention + per-group-64 symmetric int8 quantization for headDim=128.
// Eliminates the separate q3cp_quant_x_q8_64 launch before o_proj (70 launches/frame!).
extern "C" __global__ void q3cp_attn_q8_f32(
    const float* __restrict__ Q,
    const float* __restrict__ kCache,
    const float* __restrict__ vCache,
    float* __restrict__ Out,
    signed char* __restrict__ qx,
    float* __restrict__ xs,
    int startPos,
    int numQHeads,
    int numKVHeads,
    float scale
) {
    int warpId = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int qh = (int)blockIdx.x * 4 + warpId;
    if (qh >= numQHeads) return;

    int headsPerKV = numQHeads / numKVHeads;
    int kvh = qh / headsPerKV;
    int kvDim = numKVHeads * 128;
    int qLen = startPos + 1;

    const float* qPtr = Q + (size_t)qh * 128;
    float q0 = __ldg(qPtr + lane);
    float q1 = __ldg(qPtr + lane + 32);
    float q2 = __ldg(qPtr + lane + 64);
    float q3 = __ldg(qPtr + lane + 96);
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    for (int s = 0; s < qLen; ++s) {
        const float* kPtr = kCache + (size_t)s * (size_t)kvDim + (size_t)kvh * 128;
        const float* vPtr = vCache + (size_t)s * (size_t)kvDim + (size_t)kvh * 128;
        float dot = fmaf(q0, __ldg(kPtr + lane),
                    fmaf(q1, __ldg(kPtr + lane + 32),
                    fmaf(q2, __ldg(kPtr + lane + 64),
                         q3 * __ldg(kPtr + lane + 96))));
        dot = q3cp_warp_sum(dot) * scale;
        float mNew = fmaxf(m, dot);
        float alpha = (l > 0.0f) ? expf(m - mNew) : 0.0f;
        float p = expf(dot - mNew);
        o0 = fmaf(p, __ldg(vPtr + lane), o0 * alpha);
        o1 = fmaf(p, __ldg(vPtr + lane + 32), o1 * alpha);
        o2 = fmaf(p, __ldg(vPtr + lane + 64), o2 * alpha);
        o3 = fmaf(p, __ldg(vPtr + lane + 96), o3 * alpha);
        m = mNew;
        l = l * alpha + p;
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    o0 *= invL; o1 *= invL; o2 *= invL; o3 *= invL;
    float* oPtr = Out + (size_t)qh * 128;
    oPtr[lane] = o0;
    oPtr[lane + 32] = o1;
    oPtr[lane + 64] = o2;
    oPtr[lane + 96] = o3;

    // Quantize group g0 = 2*qh (elements 0..63) and g1 = 2*qh+1 (elements 64..127) in registers.
    int g0 = qh << 1;
    float av0 = fmaxf(fabsf(o0), fabsf(o1));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av0 = fmaxf(av0, __shfl_xor_sync(0xFFFFFFFFu, av0, off));
    }
    float s0 = av0 * (1.0f / 127.0f);
    float inv0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
    if (lane == 0) xs[g0] = s0;
    int a0 = __float2int_rn(o0 * inv0);
    int a1 = __float2int_rn(o1 * inv0);
    if (a0 > 127) a0 = 127; else if (a0 < -127) a0 = -127;
    if (a1 > 127) a1 = 127; else if (a1 < -127) a1 = -127;
    qx[(g0 << 6) + lane] = (signed char)a0;
    qx[(g0 << 6) + lane + 32] = (signed char)a1;

    int g1 = g0 + 1;
    float av1 = fmaxf(fabsf(o2), fabsf(o3));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av1 = fmaxf(av1, __shfl_xor_sync(0xFFFFFFFFu, av1, off));
    }
    float s1 = av1 * (1.0f / 127.0f);
    float inv1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
    if (lane == 0) xs[g1] = s1;
    int b0 = __float2int_rn(o2 * inv1);
    int b1 = __float2int_rn(o3 * inv1);
    if (b0 > 127) b0 = 127; else if (b0 < -127) b0 = -127;
    if (b1 > 127) b1 = 127; else if (b1 < -127) b1 = -127;
    qx[(g1 << 6) + lane] = (signed char)b0;
    qx[(g1 << 6) + lane + 32] = (signed char)b1;
}

// =========================================================================
// SwiGLU in-place into gate: gate[i] = silu(gate[i]) * up[i]
// =========================================================================

extern "C" __global__ void q3cp_swiglu_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) return;
    float g = gate[idx];
    gate[idx] = (g / (1.0f + expf(-g))) * up[idx];
}

// =========================================================================
// Single-block GPU sampler: greedy argmax or Top-K + Top-P sampling
// Uses SplitMix64 PRNG seeded with params->seed ^ (step * golden).
// Scratch buffers (len >= vocabSize): workLogits [vocab], topVal [vocab], topIdx [vocab].
// Grid: 1, block: 256.
// =========================================================================

static __device__ __forceinline__ bool q3cp_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

extern "C" __global__ void q3cp_sample_f32(
    const float* __restrict__ logits,
    const Q3CPParams* __restrict__ params,
    float* __restrict__ workLogits,
    float* __restrict__ topVal,
    int32_t* __restrict__ topIdx,
    int32_t* __restrict__ outToken,
    int vocabSize,
    int step
) {
    __shared__ float sVal[8];
    __shared__ int32_t sIdx[8];
    __shared__ int32_t sTid[8];

    int tid = (int)threadIdx.x;
    int warpId = tid >> 5;
    int lane = tid & 31;

    int32_t doSample = params->doSample;
    float temp = params->temperature;
    int32_t topK = params->topK;
    float topP = params->topP;

    // Greedy argmax path (matches Go sampleLogits: lowest index on tie).
    if (!doSample || temp <= 0.0f) {
        float bestV = -3.402823466e+38f;
        int32_t bestI = 0;
        for (int i = tid; i < vocabSize; i += 256) {
            float v = logits[i];
            if (i == tid || q3cp_better(v, i, bestV, bestI)) {
                bestV = v;
                bestI = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bestV, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bestI, off);
            if (q3cp_better(ov, oi, bestV, bestI)) {
                bestV = ov;
                bestI = oi;
            }
        }
        if (lane == 0) {
            sVal[warpId] = bestV;
            sIdx[warpId] = bestI;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = sVal[0];
            int32_t gi = sIdx[0];
            for (int w = 1; w < 8; ++w) {
                if (q3cp_better(sVal[w], sIdx[w], gv, gi)) {
                    gv = sVal[w];
                    gi = sIdx[w];
                }
            }
            outToken[0] = gi;
        }
        return;
    }

    // Sampling path: copy scaled logits into workLogits, masking NaN/-Inf.
    float invT = 1.0f / temp;
    float myV = -INFINITY;
    int32_t myI = 0x7FFFFFFF;
    for (int i = tid; i < vocabSize; i += 256) {
        float v = logits[i];
        if (isnan(v) || isinf(v) && v < 0.0f) {
            workLogits[i] = -INFINITY;
            continue;
        }
        float sv = v * invT;
        workLogits[i] = sv;
        if (q3cp_better(sv, i, myV, myI)) {
            myV = sv;
            myI = i;
        }
    }
    __syncthreads();

    int limit = (topK > 0 && topK < vocabSize) ? topK : vocabSize;
    // Fast path when no topK and no topP filtering: 2-pass exact softmax CDF.
    if (limit == vocabSize && (topP <= 0.0f || topP >= 1.0f)) {
        // Reduce max.
        float wv = myV;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wv = fmaxf(wv, __shfl_xor_sync(0xFFFFFFFFu, wv, off));
        }
        if (lane == 0) sVal[warpId] = wv;
        __syncthreads();
        if (tid == 0) {
            float gm = sVal[0];
            for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sVal[w]);
            sVal[0] = gm;
        }
        __syncthreads();
        float maxL = sVal[0];
        if (isinf(maxL) && maxL < 0.0f) {
            if (tid == 0) outToken[0] = 0;
            return;
        }
        float lsum = 0.0f;
        for (int i = tid; i < vocabSize; i += 256) {
            float sv = workLogits[i];
            lsum += (sv > -INFINITY) ? expf(sv - maxL) : 0.0f;
        }
        lsum = q3cp_warp_sum(lsum);
        if (lane == 0) sVal[warpId] = lsum;
        __syncthreads();
        if (tid == 0) {
            double total = 0.0;
            for (int w = 0; w < 8; ++w) total += (double)sVal[w];
            uint64_t seed = params->seed ^ ((uint64_t)(step + 1) * 0xD1B54A32D192ED03ULL);
            double target = q3cp_splitmix64_unit(seed) * total;
            double cum = 0.0;
            int32_t chosen = 0;
            for (int i = 0; i < vocabSize; ++i) {
                float sv = workLogits[i];
                if (sv > -INFINITY) {
                    cum += exp((double)(sv - maxL));
                    chosen = i;
                    if (cum >= target) break;
                }
            }
            outToken[0] = chosen;
        }
        return;
    }

    // General exact Top-K descending extraction via lazy per-thread max refresh.
    // Only the winning thread rescans its stride each round.
    int count = 0;
    for (int r = 0; r < limit; ++r) {
        float wv = myV;
        int32_t wi = myI;
        int32_t wt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, wt, off);
            if (q3cp_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
                wt = ot;
            }
        }
        if (lane == 0) {
            sVal[warpId] = wv;
            sIdx[warpId] = wi;
            sTid[warpId] = wt;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = sVal[0];
            int32_t gi = sIdx[0];
            int32_t gt = sTid[0];
            for (int w = 1; w < 8; ++w) {
                if (q3cp_better(sVal[w], sIdx[w], gv, gi)) {
                    gv = sVal[w];
                    gi = sIdx[w];
                    gt = sTid[w];
                }
            }
            sVal[0] = gv;
            sIdx[0] = gi;
            sTid[0] = gt;
        }
        __syncthreads();
        float bv = sVal[0];
        int32_t bi = sIdx[0];
        int32_t bt = sTid[0];
        if (isinf(bv) && bv < 0.0f) {
            break;
        }
        if (tid == 0) {
            topVal[r] = bv;
            topIdx[r] = bi;
            workLogits[bi] = -INFINITY;
        }
        count = r + 1;
        __syncthreads();
        if (tid == bt) {
            myV = -INFINITY;
            myI = 0x7FFFFFFF;
            for (int i = tid; i < vocabSize; i += 256) {
                float sv = workLogits[i];
                if (sv > -INFINITY && q3cp_better(sv, i, myV, myI)) {
                    myV = sv;
                    myI = i;
                }
            }
        }
    }

    if (tid == 0) {
        if (count <= 0) {
            outToken[0] = 0;
            return;
        }
        if (count == 1) {
            outToken[0] = topIdx[0];
            return;
        }
        double maxL = (double)topVal[0];
        double sum = 0.0;
        for (int i = 0; i < count; ++i) {
            double p = exp((double)topVal[i] - maxL);
            topVal[i] = (float)p;
            sum += p;
        }
        double invSum = 1.0 / sum;
        int keep = count;
        if (topP > 0.0f && topP < 1.0f) {
            double cum = 0.0;
            for (int i = 0; i < count; ++i) {
                cum += (double)topVal[i] * invSum;
                if (cum >= (double)topP) {
                    keep = i + 1;
                    break;
                }
            }
        }
        double keptSum = 0.0;
        for (int i = 0; i < keep; ++i) {
            keptSum += (double)topVal[i];
        }
        uint64_t seed = params->seed ^ ((uint64_t)(step + 1) * 0xD1B54A32D192ED03ULL);
        double target = q3cp_splitmix64_unit(seed) * keptSum;
        double cum = 0.0;
        int32_t chosen = topIdx[keep - 1];
        for (int i = 0; i < keep; ++i) {
            cum += (double)topVal[i];
            if (cum >= target) {
                chosen = topIdx[i];
                break;
            }
        }
        outToken[0] = chosen;
    }
}
