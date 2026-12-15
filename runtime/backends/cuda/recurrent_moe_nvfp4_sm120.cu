#include <cuda_fp8.h>
#include <cuda_fp4.h>

// Decode UE4M3 (0x00..0x7e) to float32, matching Go DecodeUE4M3 bit-for-bit.
static __device__ __forceinline__ float nvfp4_decode_ue4m3(unsigned char b) {
    const int i = b & 0x7f;
    if (i == 0x7f) return 0.0f;
    const int exp = (i >> 3) & 15;
    const int mant = i & 7;
    if (exp == 0) return ldexpf((float)mant * 0.125f, -6);
    return ldexpf(1.0f + (float)mant * 0.125f, exp - 7);
}

static __device__ __forceinline__ unsigned char nvfp4_encode_ue4m3(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 448.0f) return 0x7e;
    unsigned short raw2 = 0;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(raw2) : "f"(0.0f), "f"(v));
    unsigned char b = (unsigned char)(raw2 & 0x7fu);
    if (b == 0x7f) b = 0x7e;
    return b;
}

static __device__ __forceinline__ unsigned char nvfp4_encode_e2m1x2(float x0, float x1) {
    unsigned short storage = 0;
    asm("{ .reg .b8 __$tmp_fp4;                           \n"
        " cvt.rn.satfinite.e2m1x2.f32 __$tmp_fp4, %2, %1; \n"
        " mov.b16 %0, {__$tmp_fp4, 0};                   }\n"
        : "=h"(storage) : "f"(x0), "f"(x1));
    return (unsigned char)(storage & 0xffu);
}

// Quantize [tokens, cols] float32 activations into Blackwell NVFP4:
// - outCodes: [tokens, cols/2] u8 (low nibble even, high nibble odd)
// - outScales: [tokens, cols/16] ue4m3
// - outGlobalScale: [tokens] f32
// Grid: (1, tokens, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4) void eos_nvfp4_quantize_input(
        const float* __restrict__ input,
        unsigned char* __restrict__ outCodes,
        unsigned char* __restrict__ outScales,
        float* __restrict__ outGlobalScale,
        int cols) {
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* x = input + (size_t)tok * cols;

    float localMax = 0.0f;
    const int cols4 = cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = tid; i < cols4; i += 256) {
        const float4 v = __ldg(x4 + i);
        localMax = fmaxf(localMax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        localMax = fmaxf(localMax, __shfl_xor_sync(0xffffffffu, localMax, off));
    }
    __shared__ float shWarpMax[8];
    __shared__ float shGlobalScale;
    if (lane == 0) shWarpMax[warp] = localMax;
    __syncthreads();
    if (warp == 0) {
        float wmax = lane < 8 ? shWarpMax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
        }
        if (lane == 0) {
            const float gs = (wmax > 0.0f) ? (wmax / 2688.0f) : 1.0f;
            shGlobalScale = gs;
            outGlobalScale[tok] = gs;
        }
    }
    __syncthreads();

    const float globalScale = shGlobalScale;
    const float invGS = __fdiv_rn(1.0f, 6.0f * globalScale);
    const int groups = cols >> 4;
    const int grpInWarp = lane >> 3;
    const int grpLane = lane & 7;
    unsigned char* dstC = outCodes + (size_t)tok * (cols >> 1);
    unsigned char* dstS = outScales + (size_t)tok * groups;

    // 256 threads = 32 sub-warps of 8 threads; each sub-warp quantizes one 16-elem group.
    for (int baseG = 0; baseG < groups; baseG += 32) {
        const int g = baseG + warp * 4 + grpInWarp;
        if (g < groups) {
            const float2 v = __ldg(reinterpret_cast<const float2*>(x + g * 16 + grpLane * 2));
            float mx = fmaxf(fabsf(v.x), fabsf(v.y));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1, 8));
            const unsigned char sb = nvfp4_encode_ue4m3(mx * invGS);
            const float dec = nvfp4_decode_ue4m3(sb);
            const float inv = (dec > 0.0f) ? __fdiv_rn(1.0f, globalScale * dec) : 0.0f;
            dstC[g * 8 + grpLane] = nvfp4_encode_e2m1x2(v.x * inv, v.y * inv);
            if (grpLane == 0) dstS[g] = sb;
        }
    }
}

static __device__ __forceinline__ void nvfp4_mma_m16n8k64(
        unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
        unsigned int b0, unsigned int b1,
        unsigned int sa, unsigned int sb,
        float& d0, float& d1, float& d2, float& d3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
    (void)d0; (void)d1; (void)d2; (void)d3;
#endif
}

// 4-warp Split-K 16x8 Blackwell NVFP4 tile accumulator.
// Weight layout: wCodes [rows, cols/2], wScales [rows, cols/16].
// Activation layout: xCodes [tokens, cols/2], xScales [tokens, cols/16].
// Caller multiplies final d0..d3 by wGlobalScale * xGlobalScale[tok].
static __device__ __forceinline__ void nvfp4_tc_tile16x8_accum(
        const unsigned char* __restrict__ wCodes,
        const unsigned char* __restrict__ wScales,
        const unsigned char* __restrict__ xCodes,
        const unsigned char* __restrict__ xScales,
        float4* smem,
        int firstRow, int rows, int cols, int tileTok,
        float& o0, float& o1, float& o2, float& o3) {
    const int kBlocks64 = cols >> 6;
    const int rowCodeU32 = cols >> 3;   // (cols / 2) / 4 bytes per u32
    const int rowScaleU32 = cols >> 6;  // (cols / 16) / 4 bytes per u32

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tidInGrp = lane & 3;

    const int r0 = firstRow + groupID;
    const int r1 = r0 + 8;
    const bool validR0 = r0 < rows;
    const bool validR1 = r1 < rows;
    const bool validX = groupID < tileTok;

    const unsigned int* wCodePtr = reinterpret_cast<const unsigned int*>(wCodes);
    const unsigned int* wScalePtr = reinterpret_cast<const unsigned int*>(wScales);
    const unsigned int* xCodePtr = reinterpret_cast<const unsigned int*>(xCodes);
    const unsigned int* xScalePtr = reinterpret_cast<const unsigned int*>(xScales);

    const unsigned int* w0Base = validR0 ? (wCodePtr + (size_t)r0 * rowCodeU32 + tidInGrp) : nullptr;
    const unsigned int* w1Base = validR1 ? (wCodePtr + (size_t)r1 * rowCodeU32 + tidInGrp) : nullptr;
    const unsigned int* xBase = validX ? (xCodePtr + (size_t)groupID * rowCodeU32 + tidInGrp) : nullptr;

    // A scale: 16 threads ((lane & 3) == 0 -> row r0, (lane & 3) == 1 -> row r1).
    // B scale: 8 threads ((lane & 3) == 0 -> col groupID).
    const bool loadSFA0 = validR0 && (tidInGrp == 0);
    const bool loadSFA1 = validR1 && (tidInGrp == 1);
    const bool loadSFB = validX && (tidInGrp == 0);
    const unsigned int* ws0Base = loadSFA0 ? (wScalePtr + (size_t)r0 * rowScaleU32) : nullptr;
    const unsigned int* ws1Base = loadSFA1 ? (wScalePtr + (size_t)r1 * rowScaleU32) : nullptr;
    const unsigned int* xsBase = loadSFB ? (xScalePtr + (size_t)groupID * rowScaleU32) : nullptr;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int kb = warp; kb < kBlocks64; kb += 4) {
        const int u32Off = kb * 8;
        const unsigned int a0 = validR0 ? __ldg(w0Base + u32Off) : 0u;
        const unsigned int a2 = validR0 ? __ldg(w0Base + u32Off + 4) : 0u;
        const unsigned int a1 = validR1 ? __ldg(w1Base + u32Off) : 0u;
        const unsigned int a3 = validR1 ? __ldg(w1Base + u32Off + 4) : 0u;
        const unsigned int b0 = validX ? __ldg(xBase + u32Off) : 0u;
        const unsigned int b1 = validX ? __ldg(xBase + u32Off + 4) : 0u;

        unsigned int sa = 0u;
        if (tidInGrp == 0 && validR0) sa = __ldg(ws0Base + kb);
        else if (tidInGrp == 1 && validR1) sa = __ldg(ws1Base + kb);
        const unsigned int sb = loadSFB ? __ldg(xsBase + kb) : 0u;

        nvfp4_mma_m16n8k64(a0, a1, a2, a3, b0, b1, sa, sb, d0, d1, d2, d3);
    }

    if (warp > 0) {
        smem[(warp - 1) * 32 + lane] = make_float4(d0, d1, d2, d3);
    }
    __syncthreads();
    if (warp == 0) {
        const float4 s1 = smem[0 * 32 + lane];
        const float4 s2 = smem[1 * 32 + lane];
        const float4 s3 = smem[2 * 32 + lane];
        o0 = (d0 + s2.x) + (s1.x + s3.x);
        o1 = (d1 + s2.y) + (s1.y + s3.y);
        o2 = (d2 + s2.z) + (s1.z + s3.z);
        o3 = (d3 + s2.w) + (s1.w + s3.w);
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void eos_nvfp4_gemm_b8(
        const unsigned char* __restrict__ wCodes,
        const unsigned char* __restrict__ wScales,
        float wGlobalScale,
        const unsigned char* __restrict__ xCodes,
        const unsigned char* __restrict__ xScales,
        const float* __restrict__ xGlobalScale,
        float* __restrict__ output,
        int rows, int cols, int tokens) {
    __shared__ __align__(16) float4 smem[3 * 32];
    const int firstRow = blockIdx.x * 16;
    const int tokBase = blockIdx.y * 8;
    const int remTok = tokens - tokBase;
    if (remTok <= 0 || firstRow >= rows) return;
    const int tileTok = remTok < 8 ? remTok : 8;

    xCodes += (size_t)tokBase * (cols >> 1);
    xScales += (size_t)tokBase * (cols >> 4);
    xGlobalScale += tokBase;
    output += (size_t)tokBase * rows;

    float o0, o1, o2, o3;
    nvfp4_tc_tile16x8_accum(wCodes, wScales, xCodes, xScales, smem, firstRow, rows, cols, tileTok, o0, o1, o2, o3);
    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int r0 = firstRow + (lane >> 2);
        const int r1 = r0 + 8;
        const int t0 = (lane & 3) * 2;
        const int t1 = t0 + 1;
        const float s0 = (t0 < tileTok) ? (wGlobalScale * xGlobalScale[t0]) : 0.0f;
        const float s1 = (t1 < tileTok) ? (wGlobalScale * xGlobalScale[t1]) : 0.0f;
        if (r0 < rows) {
            if (t0 < tileTok) output[(size_t)t0 * rows + r0] = o0 * s0;
            if (t1 < tileTok) output[(size_t)t1 * rows + r0] = o1 * s1;
        }
        if (r1 < rows) {
            if (t0 < tileTok) output[(size_t)t0 * rows + r1] = o2 * s0;
            if (t1 < tileTok) output[(size_t)t1 * rows + r1] = o3 * s1;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void eos_nvfp4_qkv_b8(
        const unsigned char* __restrict__ qCodes, const unsigned char* __restrict__ qScales, float qGlobal,
        const unsigned char* __restrict__ kCodes, const unsigned char* __restrict__ kScales, float kGlobal,
        const unsigned char* __restrict__ vCodes, const unsigned char* __restrict__ vScales, float vGlobal,
        const unsigned char* __restrict__ xCodes, const unsigned char* __restrict__ xScales, const float* __restrict__ xGlobalScale,
        float* __restrict__ qOut, float* __restrict__ kOut, float* __restrict__ vOut,
        int qRows, int kvRows, int cols, int tokens) {
    __shared__ __align__(16) float4 smem[3 * 32];
    const int qBlocks = (qRows + 15) >> 4;
    const int kvBlocks = (kvRows + 15) >> 4;
    int tile = blockIdx.x;
    const unsigned char* wCodes;
    const unsigned char* wScales;
    float wGlobal;
    float* dst;
    int rows;
    if (tile < qBlocks) {
        wCodes = qCodes; wScales = qScales; wGlobal = qGlobal; dst = qOut; rows = qRows;
    } else if ((tile -= qBlocks) < kvBlocks) {
        wCodes = kCodes; wScales = kScales; wGlobal = kGlobal; dst = kOut; rows = kvRows;
    } else {
        tile -= kvBlocks;
        wCodes = vCodes; wScales = vScales; wGlobal = vGlobal; dst = vOut; rows = kvRows;
    }
    const int firstRow = tile * 16;
    const int tokBase = blockIdx.y * 8;
    const int remTok = tokens - tokBase;
    if (remTok <= 0 || firstRow >= rows) return;
    const int tileTok = remTok < 8 ? remTok : 8;

    xCodes += (size_t)tokBase * (cols >> 1);
    xScales += (size_t)tokBase * (cols >> 4);
    xGlobalScale += tokBase;
    dst += (size_t)tokBase * rows;

    float o0, o1, o2, o3;
    nvfp4_tc_tile16x8_accum(wCodes, wScales, xCodes, xScales, smem, firstRow, rows, cols, tileTok, o0, o1, o2, o3);
    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int r0 = firstRow + (lane >> 2);
        const int r1 = r0 + 8;
        const int t0 = (lane & 3) * 2;
        const int t1 = t0 + 1;
        const float s0 = (t0 < tileTok) ? (wGlobal * xGlobalScale[t0]) : 0.0f;
        const float s1 = (t1 < tileTok) ? (wGlobal * xGlobalScale[t1]) : 0.0f;
        if (r0 < rows) {
            if (t0 < tileTok) dst[(size_t)t0 * rows + r0] = o0 * s0;
            if (t1 < tileTok) dst[(size_t)t1 * rows + r0] = o1 * s1;
        }
        if (r1 < rows) {
            if (t0 < tileTok) dst[(size_t)t0 * rows + r1] = o2 * s0;
            if (t1 < tileTok) dst[(size_t)t1 * rows + r1] = o3 * s1;
        }
    }
}

static __device__ __forceinline__ float nvfp4_swiglu(float g, float u) {
    return (g / (1.0f + __expf(-g))) * u;
}

extern "C" __global__ __launch_bounds__(128, 8) void eos_nvfp4_gate_up_swiglu_b8(
        const unsigned char* __restrict__ gateCodes, const unsigned char* __restrict__ gateScales, float gateGlobal,
        const unsigned char* __restrict__ upCodes, const unsigned char* __restrict__ upScales, float upGlobal,
        const unsigned char* __restrict__ xCodes, const unsigned char* __restrict__ xScales, const float* __restrict__ xGlobalScale,
        float* __restrict__ actOut,
        int rows, int cols, int tokens) {
    __shared__ __align__(16) float4 smem[3 * 32];
    const int firstRow = blockIdx.x * 16;
    const int tokBase = blockIdx.y * 8;
    const int remTok = tokens - tokBase;
    if (remTok <= 0 || firstRow >= rows) return;
    const int tileTok = remTok < 8 ? remTok : 8;

    xCodes += (size_t)tokBase * (cols >> 1);
    xScales += (size_t)tokBase * (cols >> 4);
    xGlobalScale += tokBase;
    actOut += (size_t)tokBase * rows;

    float g0, g1, g2, g3;
    nvfp4_tc_tile16x8_accum(gateCodes, gateScales, xCodes, xScales, smem, firstRow, rows, cols, tileTok, g0, g1, g2, g3);
    __syncthreads();
    float u0, u1, u2, u3;
    nvfp4_tc_tile16x8_accum(upCodes, upScales, xCodes, xScales, smem, firstRow, rows, cols, tileTok, u0, u1, u2, u3);

    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int r0 = firstRow + (lane >> 2);
        const int r1 = r0 + 8;
        const int t0 = (lane & 3) * 2;
        const int t1 = t0 + 1;
        const float gs0 = (t0 < tileTok) ? (gateGlobal * xGlobalScale[t0]) : 0.0f;
        const float gs1 = (t1 < tileTok) ? (gateGlobal * xGlobalScale[t1]) : 0.0f;
        const float us0 = (t0 < tileTok) ? (upGlobal * xGlobalScale[t0]) : 0.0f;
        const float us1 = (t1 < tileTok) ? (upGlobal * xGlobalScale[t1]) : 0.0f;
        if (r0 < rows) {
            if (t0 < tileTok) actOut[(size_t)t0 * rows + r0] = nvfp4_swiglu(g0 * gs0, u0 * us0);
            if (t1 < tileTok) actOut[(size_t)t1 * rows + r0] = nvfp4_swiglu(g1 * gs1, u1 * us1);
        }
        if (r1 < rows) {
            if (t0 < tileTok) actOut[(size_t)t0 * rows + r1] = nvfp4_swiglu(g2 * gs0, u2 * us0);
            if (t1 < tileTok) actOut[(size_t)t1 * rows + r1] = nvfp4_swiglu(g3 * gs1, u3 * us1);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void eos_nvfp4_down_add_b8(
        const unsigned char* __restrict__ wCodes,
        const unsigned char* __restrict__ wScales,
        float wGlobalScale,
        const unsigned char* __restrict__ xCodes,
        const unsigned char* __restrict__ xScales,
        const float* __restrict__ xGlobalScale,
        const float* __restrict__ coefficient,
        float* __restrict__ output,
        int rows, int cols, int tokens, int overwrite) {
    __shared__ __align__(16) float4 smem[3 * 32];
    const int firstRow = blockIdx.x * 16;
    const int tokBase = blockIdx.y * 8;
    const int remTok = tokens - tokBase;
    if (remTok <= 0 || firstRow >= rows) return;
    const int tileTok = remTok < 8 ? remTok : 8;

    xCodes += (size_t)tokBase * (cols >> 1);
    xScales += (size_t)tokBase * (cols >> 4);
    xGlobalScale += tokBase;
    coefficient += tokBase;
    output += (size_t)tokBase * rows;

    float o0, o1, o2, o3;
    nvfp4_tc_tile16x8_accum(wCodes, wScales, xCodes, xScales, smem, firstRow, rows, cols, tileTok, o0, o1, o2, o3);
    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int r0 = firstRow + (lane >> 2);
        const int r1 = r0 + 8;
        const int t0 = (lane & 3) * 2;
        const int t1 = t0 + 1;
        const float s0 = (t0 < tileTok) ? (wGlobalScale * xGlobalScale[t0] * coefficient[t0]) : 0.0f;
        const float s1 = (t1 < tileTok) ? (wGlobalScale * xGlobalScale[t1] * coefficient[t1]) : 0.0f;
        if (r0 < rows) {
            if (t0 < tileTok) {
                const float v = o0 * s0;
                if (overwrite) output[(size_t)t0 * rows + r0] = v;
                else output[(size_t)t0 * rows + r0] += v;
            }
            if (t1 < tileTok) {
                const float v = o1 * s1;
                if (overwrite) output[(size_t)t1 * rows + r0] = v;
                else output[(size_t)t1 * rows + r0] += v;
            }
        }
        if (r1 < rows) {
            if (t0 < tileTok) {
                const float v = o2 * s0;
                if (overwrite) output[(size_t)t0 * rows + r1] = v;
                else output[(size_t)t0 * rows + r1] += v;
            }
            if (t1 < tileTok) {
                const float v = o3 * s1;
                if (overwrite) output[(size_t)t1 * rows + r1] = v;
                else output[(size_t)t1 * rows + r1] += v;
            }
        }
    }
}
