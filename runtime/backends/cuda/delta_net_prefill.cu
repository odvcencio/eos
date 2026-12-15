#include <mma.h>
#include <cuda_fp16.h>

static __device__ __forceinline__ float sigmoid(float x) {
    return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

static __device__ __forceinline__ signed char activation_code(float value, float inverse) {
    return (signed char)max(-127, min(127, (int)roundf(value * inverse)));
}

// One warp (32 lanes, 2 floats/lane) quantizes a 64-element group with zero __syncthreads.
static __device__ __forceinline__ float rmoe_activation_scale_warp(float a, float b) {
    float largest = fmaxf(fabsf(a), fabsf(b));
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
    }
    return __fdiv_rn(largest, 127.0f);
}

extern "C" __global__ void eos_delta_quantize(const float* __restrict__ input, signed char* __restrict__ output, float* __restrict__ scales, int cols) {
    const int lane = threadIdx.x;
    const int base = blockIdx.y * cols + blockIdx.x * 64 + lane * 2;
    const float2 v = *reinterpret_cast<const float2*>(input + base);
    const float scale = rmoe_activation_scale_warp(v.x, v.y);
    if (lane == 0) scales[blockIdx.y * (cols / 64) + blockIdx.x] = scale;
    unsigned short packed = 0;
    if (scale != 0.0f) {
        const float inv = __fdiv_rn(1.0f, scale);
        const unsigned char c0 = (unsigned char)activation_code(v.x, inv);
        const unsigned char c1 = (unsigned char)activation_code(v.y, inv);
        packed = (unsigned short)c0 | ((unsigned short)c1 << 8);
    }
    *reinterpret_cast<unsigned short*>(output + base) = packed;
}

// The existing vocabulary projection consumes float32. Match the host path
// by applying its signed activation codes and dequantization on device.
extern "C" __global__ void eos_rmoe_vocab_round_input(const float* __restrict__ input, float* __restrict__ output) {
    const int lane = threadIdx.x;
    const int base = (blockIdx.y * gridDim.x + blockIdx.x) * 64 + lane * 2;
    const float2 v = *reinterpret_cast<const float2*>(input + base);
    const float scale = rmoe_activation_scale_warp(v.x, v.y);
    float2 out = {0.0f, 0.0f};
    if (scale != 0.0f) {
        const float inv = __fdiv_rn(1.0f, scale);
        out.x = (float)activation_code(v.x, inv) * scale;
        out.y = (float)activation_code(v.y, inv) * scale;
    }
    *reinterpret_cast<float2*>(output + base) = out;
}

// Each warp computes 16 output rows for 16 tokens. Keep a separate exact
// integer dot for each 64-column group, then apply the CPU's FP32 scale and
// FMA in group order. The four K tiles start at 32-byte-aligned addresses.
extern "C" __global__ void eos_delta_q4_project(const unsigned char* packed,
        const signed char* input, const float* inputScales, float* output, int rows, int cols, int tokens) {
    using namespace nvcuda::wmma;
    const int lane = threadIdx.x;
    const int firstRow = blockIdx.x * 16, firstToken = blockIdx.y * 16;
    const int groups = cols / 64;
    const float* scales = reinterpret_cast<const float*>(packed + rows * (cols / 2));
    __shared__ __align__(32) signed char weightTile[4][16][32], inputTile[4][16][32];
    __shared__ __align__(32) int dots[16 * 16];
    float result[8] = {};

    for (int group = 0; group < groups; ++group) {
        // One lane loads one packed byte for each row. The input tile uses
        // token-major columns in the tensor core's column-major operand.
        const int part = lane / 8, pair = (lane % 8) * 2;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int row = firstRow + i, token = firstToken + i;
            const unsigned int code = row < rows ? packed[row * (cols / 2) + group * 32 + lane] : 0x88;
            weightTile[part][i][pair] = (signed char)((int)(code & 15) - 8);
            weightTile[part][i][pair + 1] = (signed char)((int)(code >> 4) - 8);
            const int index = token * cols + group * 64 + lane * 2;
            inputTile[part][i][pair] = token < tokens ? input[index] : 0;
            inputTile[part][i][pair + 1] = token < tokens ? input[index + 1] : 0;
        }
        __syncwarp();

        fragment<accumulator, 16, 16, 16, int> sum;
        fill_fragment(sum, 0);
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            fragment<matrix_a, 16, 16, 16, signed char, row_major> a;
            fragment<matrix_b, 16, 16, 16, signed char, col_major> b;
            load_matrix_sync(a, &weightTile[tile][0][0], 32);
            load_matrix_sync(b, &inputTile[tile][0][0], 32);
            mma_sync(sum, a, b, sum);
        }
        store_matrix_sync(dots, sum, 16, mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int offset = lane + i * 32;
            const int row = firstRow + offset / 16, token = firstToken + offset % 16;
            if (row < rows && token < tokens) {
                const float scale = scales[row * groups + group] * inputScales[token * groups + group];
                result[i] = __fmaf_rn((float)dots[offset], scale, result[i]);
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int offset = lane + i * 32;
        const int row = firstRow + offset / 16, token = firstToken + offset % 16;
        if (row < rows && token < tokens) output[token * rows + row] = result[i];
    }
}

static __device__ __forceinline__ int signed_q4x4(unsigned int packed) {
    const unsigned int nibbles = (packed & 0xf) | ((packed & 0xf0) << 4)
        | ((packed & 0xf00) << 8) | ((packed & 0xf000) << 12);
    return (int)__vsub4(nibbles, 0x08080808u);
}

// 64x64 register-resident m16n8k32/m8n8k16 Q4 GEMM (8 warps = 4 row-warps x 2 token-warps, 4 blocks/SM on sm_120).
extern "C" __global__ __launch_bounds__(256, 4) void eos_delta_q4_project_wide(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ input, const float* __restrict__ inputScales, float* __restrict__ output, int rows, int cols, int tokens) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int warpRow = warp >> 1, warpTok = warp & 1; // 4 row-warps (16 rows each) x 2 tok-warps (32 tokens each)
    const int firstRow = blockIdx.x * 64, firstToken = blockIdx.y * 64;
    const int groups = cols / 64;
    const int rowWords = cols / 8;
    const int colWords = cols / 4;
    const unsigned int* packedU32 = reinterpret_cast<const unsigned int*>(packed);
    const float* scales = reinterpret_cast<const float*>(packed + (size_t)rows * (cols / 2));
    const int* inputI32 = reinterpret_cast<const int*>(input);

    // Pad row stride to 20 ints (80 B = 20 banks -> 0 bank conflicts on LDS.32 while preserving 16-byte int4 STS.128 alignment).
    __shared__ __align__(16) int wSmem[64][20];
    __shared__ __align__(16) int xSmem[64][20];
    __shared__ float wsSmem[64];
    __shared__ float isSmem[64];

    float acc[2][4][2] = {};
    const int rBase = warpRow * 16;
    const int tBase = warpTok * 32;
    const int laneRow = lane >> 2;
    const int laneCol = lane & 3;
    const int r0 = firstRow + rBase + laneRow;
    const int r1 = r0 + 8;

    for (int group = 0; group < groups; ++group) {
        // Cooperatively load 64 rows x 8 uint32 words = 512 packed words (2 words/thread).
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 256 + tid;
            const int r = idx >> 3;
            const int w = idx & 7;
            const int row = firstRow + r;
            const unsigned int word = row < rows ? __ldg(packedU32 + (size_t)row * rowWords + group * 8 + w) : 0x88888888u;
            wSmem[r][w * 2] = signed_q4x4(word);
            wSmem[r][w * 2 + 1] = signed_q4x4(word >> 16);
        }
        // Cooperatively load 64 tokens x 16 int32 words = 256 int4 vectors (1 int4/thread).
        {
            const int t = tid >> 2;
            const int c = (tid & 3) * 4;
            const int token = firstToken + t;
            const int4 vx = token < tokens
                ? __ldg(reinterpret_cast<const int4*>(inputI32 + (size_t)token * colWords + group * 16 + c))
                : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&xSmem[t][c]) = vx;
        }
        if (tid < 64) {
            const int r = firstRow + tid;
            wsSmem[tid] = r < rows ? __ldg(scales + (size_t)r * groups + group) : 0.0f;
        } else if (tid < 128) {
            const int t = firstToken + (tid - 64);
            isSmem[tid - 64] = t < tokens ? __ldg(inputScales + (size_t)t * groups + group) : 0.0f;
        }
        __syncthreads();

        int d[2][4][2] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // Native sm_80+ m16n8k32 INT8 Tensor Core: 4x fewer MMA instructions & 2x peak throughput!
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int kOff0 = part * 8 + laneCol;
            const int kOff1 = kOff0 + 4;
            const int a0 = wSmem[rBase + laneRow][kOff0];
            const int a1 = wSmem[rBase + 8 + laneRow][kOff0];
            const int a2 = wSmem[rBase + laneRow][kOff1];
            const int a3 = wSmem[rBase + 8 + laneRow][kOff1];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int b0 = xSmem[tBase + nt * 8 + laneRow][kOff0];
                const int b1 = xSmem[tBase + nt * 8 + laneRow][kOff1];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(d[0][nt][0]), "+r"(d[0][nt][1]), "+r"(d[1][nt][0]), "+r"(d[1][nt][1])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
#else
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int kOff = part * 4 + laneCol;
            const int a0 = wSmem[rBase + laneRow][kOff];
            const int a1 = wSmem[rBase + 8 + laneRow][kOff];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int b = xSmem[tBase + nt * 8 + laneRow][kOff];
                asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32.satfinite "
                    "{%0, %1}, {%2}, {%3}, {%0, %1};"
                    : "+r"(d[0][nt][0]), "+r"(d[0][nt][1]) : "r"(a0), "r"(b));
                asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32.satfinite "
                    "{%0, %1}, {%2}, {%3}, {%0, %1};"
                    : "+r"(d[1][nt][0]), "+r"(d[1][nt][1]) : "r"(a1), "r"(b));
            }
        }
#endif
        const float ws0 = wsSmem[rBase + laneRow];
        const float ws1 = wsSmem[rBase + 8 + laneRow];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int tLocal = tBase + nt * 8 + laneCol * 2;
            const float is0 = isSmem[tLocal];
            const float is1 = isSmem[tLocal + 1];
            acc[0][nt][0] = __fmaf_rn((float)d[0][nt][0], ws0 * is0, acc[0][nt][0]);
            acc[0][nt][1] = __fmaf_rn((float)d[0][nt][1], ws0 * is1, acc[0][nt][1]);
            acc[1][nt][0] = __fmaf_rn((float)d[1][nt][0], ws1 * is0, acc[1][nt][0]);
            acc[1][nt][1] = __fmaf_rn((float)d[1][nt][1], ws1 * is1, acc[1][nt][1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int t0 = firstToken + tBase + nt * 8 + laneCol * 2;
        const int t1 = t0 + 1;
        if (r0 < rows) {
            if (t0 < tokens) output[(size_t)t0 * rows + r0] = acc[0][nt][0];
            if (t1 < tokens) output[(size_t)t1 * rows + r0] = acc[0][nt][1];
        }
        if (r1 < rows) {
            if (t0 < tokens) output[(size_t)t0 * rows + r1] = acc[1][nt][0];
            if (t1 < tokens) output[(size_t)t1 * rows + r1] = acc[1][nt][1];
        }
    }
}

// A larger row tile reuses the quantized inputs across 128 output rows.
template <int RowWarps, int TokenWarps, int NTiles>
static __device__ __forceinline__ void delta_q4_project_tiled(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ input, const float* __restrict__ inputScales, float* __restrict__ output, int rows, int cols, int tokens) {
    constexpr int TileRows = 16 * RowWarps;
    constexpr int WarpTokens = 8 * NTiles;
    constexpr int TileTokens = WarpTokens * TokenWarps;
    constexpr int Threads = 32 * RowWarps * TokenWarps;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int warpRow = warp / TokenWarps, warpTok = warp % TokenWarps;
    const int firstRow = blockIdx.x * TileRows, firstToken = blockIdx.y * TileTokens;
    const int groups = cols / 64;
    const int rowWords = cols / 8;
    const int colWords = cols / 4;
    const unsigned int* packedU32 = reinterpret_cast<const unsigned int*>(packed);
    const float* scales = reinterpret_cast<const float*>(packed + (size_t)rows * (cols / 2));
    const int* inputI32 = reinterpret_cast<const int*>(input);

    // Pad row stride to 20 ints (80 B = 20 banks -> 0 bank conflicts on LDS.32 while preserving 16-byte int4 STS.128 alignment).
    __shared__ __align__(16) int wSmem[TileRows][20];
    __shared__ __align__(16) int xSmem[TileTokens][20];
    __shared__ float wsSmem[TileRows];
    __shared__ float isSmem[TileTokens];

    float acc[2][NTiles][2] = {};
    const int rBase = warpRow * 16;
    const int tBase = warpTok * WarpTokens;
    const int laneRow = lane >> 2;
    const int laneCol = lane & 3;
    const int r0 = firstRow + rBase + laneRow;
    const int r1 = r0 + 8;

    constexpr int NextWCount = (TileRows * 8 + Threads - 1) / Threads;
    constexpr int NextXCount = (TileTokens * 4 + Threads - 1) / Threads;
    unsigned int nextW[NextWCount];
    int4 nextX[NextXCount];
    auto loadGroup = [&](int group) {
        // Load eight packed Q4 words per output row.
        #pragma unroll
        for (int i = 0; i < NextWCount; ++i) {
            const int idx = tid + i * Threads;
            const int r = idx >> 3;
            const int w = idx & 7;
            const int row = firstRow + r;
            nextW[i] = row < rows ? __ldg(packedU32 + (size_t)row * rowWords + group * 8 + w) : 0x88888888u;
        }
        // Load sixteen int32 words of quantized input per token.
        #pragma unroll
        for (int i = 0; i < NextXCount; ++i) {
            const int idx = tid + i * Threads;
            const int t = idx >> 2;
            const int c = (idx & 3) * 4;
            const int token = firstToken + t;
            nextX[i] = token < tokens
                ? __ldg(reinterpret_cast<const int4*>(inputI32 + (size_t)token * colWords + group * 16 + c))
                : make_int4(0, 0, 0, 0);
        }
    };
    if (groups > 0) {
        loadGroup(0);
    }

    for (int group = 0; group < groups; ++group) {
        // Consume the prefetched packed Q4 words for this group.
        #pragma unroll
        for (int i = 0; i < NextWCount; ++i) {
            const int idx = tid + i * Threads;
            const int r = idx >> 3;
            const int w = idx & 7;
            const unsigned int word = nextW[i];
            wSmem[r][w * 2] = signed_q4x4(word);
            wSmem[r][w * 2 + 1] = signed_q4x4(word >> 16);
        }
        // Consume the prefetched quantized input words for this group.
        #pragma unroll
        for (int i = 0; i < NextXCount; ++i) {
            const int idx = tid + i * Threads;
            const int t = idx >> 2;
            const int c = (idx & 3) * 4;
            *reinterpret_cast<int4*>(&xSmem[t][c]) = nextX[i];
        }
        for (int i = tid; i < TileRows; i += Threads) {
            const int r = firstRow + i;
            wsSmem[i] = r < rows ? __ldg(scales + (size_t)r * groups + group) : 0.0f;
        }
        for (int i = tid - TileRows; i < TileTokens; i += Threads) {
            if (i >= 0) {
                const int t = firstToken + i;
                isSmem[i] = t < tokens ? __ldg(inputScales + (size_t)t * groups + group) : 0.0f;
            }
        }
        if (group + 1 < groups) {
            loadGroup(group + 1);
        }
        __syncthreads();

        int d[2][NTiles][2] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // Native sm_80+ m16n8k32 INT8 Tensor Core: 4x fewer MMA instructions & 2x peak throughput!
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int kOff0 = part * 8 + laneCol;
            const int kOff1 = kOff0 + 4;
            const int a0 = wSmem[rBase + laneRow][kOff0];
            const int a1 = wSmem[rBase + 8 + laneRow][kOff0];
            const int a2 = wSmem[rBase + laneRow][kOff1];
            const int a3 = wSmem[rBase + 8 + laneRow][kOff1];
            #pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                const int b0 = xSmem[tBase + nt * 8 + laneRow][kOff0];
                const int b1 = xSmem[tBase + nt * 8 + laneRow][kOff1];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(d[0][nt][0]), "+r"(d[0][nt][1]), "+r"(d[1][nt][0]), "+r"(d[1][nt][1])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
#else
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int kOff = part * 4 + laneCol;
            const int a0 = wSmem[rBase + laneRow][kOff];
            const int a1 = wSmem[rBase + 8 + laneRow][kOff];
            #pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                const int b = xSmem[tBase + nt * 8 + laneRow][kOff];
                asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32.satfinite "
                    "{%0, %1}, {%2}, {%3}, {%0, %1};"
                    : "+r"(d[0][nt][0]), "+r"(d[0][nt][1]) : "r"(a0), "r"(b));
                asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32.satfinite "
                    "{%0, %1}, {%2}, {%3}, {%0, %1};"
                    : "+r"(d[1][nt][0]), "+r"(d[1][nt][1]) : "r"(a1), "r"(b));
            }
        }
#endif
        const float ws0 = wsSmem[rBase + laneRow];
        const float ws1 = wsSmem[rBase + 8 + laneRow];
        #pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            const int tLocal = tBase + nt * 8 + laneCol * 2;
            const float is0 = isSmem[tLocal];
            const float is1 = isSmem[tLocal + 1];
            acc[0][nt][0] = __fmaf_rn((float)d[0][nt][0], ws0 * is0, acc[0][nt][0]);
            acc[0][nt][1] = __fmaf_rn((float)d[0][nt][1], ws0 * is1, acc[0][nt][1]);
            acc[1][nt][0] = __fmaf_rn((float)d[1][nt][0], ws1 * is0, acc[1][nt][0]);
            acc[1][nt][1] = __fmaf_rn((float)d[1][nt][1], ws1 * is1, acc[1][nt][1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        const int t0 = firstToken + tBase + nt * 8 + laneCol * 2;
        const int t1 = t0 + 1;
        if (r0 < rows) {
            if (t0 < tokens) output[(size_t)t0 * rows + r0] = acc[0][nt][0];
            if (t1 < tokens) output[(size_t)t1 * rows + r0] = acc[0][nt][1];
        }
        if (r1 < rows) {
            if (t0 < tokens) output[(size_t)t0 * rows + r1] = acc[1][nt][0];
            if (t1 < tokens) output[(size_t)t1 * rows + r1] = acc[1][nt][1];
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void eos_delta_q4_project_rows128(
        const unsigned char* packed, const signed char* input, const float* inputScales,
        float* output, int rows, int cols, int tokens) {
    delta_q4_project_tiled<8, 1, 8>(packed, input, inputScales, output, rows, cols, tokens);
}

// 8 lanes compute 1 row across 2 tokens simultaneously using coalesced 32-bit weight loads + __dp4a,
// eliminating the 75%-idle m8n8k16 overhead for two-position MTP verification.
static __device__ __forceinline__ float2 q4_pair_row(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ input, const float* __restrict__ inputScales,
        int row, int rows, int cols, int lane, unsigned int live) {
    const int groups = cols / 64;
    const unsigned int* weight = reinterpret_cast<const unsigned int*>(packed) + row * (cols / 8);
    const float* scales = reinterpret_cast<const float*>(packed + rows * (cols / 2)) + row * groups;
    const int* x0 = reinterpret_cast<const int*>(input);
    const int* x1 = x0 + cols / 4;
    const float* s1 = inputScales + groups;
    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll 2
    for (int group = 0; group < groups; ++group) {
        const unsigned int word = __ldg(weight + group * 8 + lane);
        const int lo = signed_q4x4(word);
        const int hi = signed_q4x4(word >> 16);
        const int off = group * 16 + lane * 2;
        const int2 v0 = *reinterpret_cast<const int2*>(x0 + off);
        const int2 v1 = *reinterpret_cast<const int2*>(x1 + off);
        int d0 = __dp4a(lo, v0.x, 0);
        d0 = __dp4a(hi, v0.y, d0);
        int d1 = __dp4a(lo, v1.x, 0);
        d1 = __dp4a(hi, v1.y, d1);
        d0 += __shfl_xor_sync(live, d0, 4, 8);
        d1 += __shfl_xor_sync(live, d1, 4, 8);
        d0 += __shfl_xor_sync(live, d0, 2, 8);
        d1 += __shfl_xor_sync(live, d1, 2, 8);
        d0 += __shfl_xor_sync(live, d0, 1, 8);
        d1 += __shfl_xor_sync(live, d1, 1, 8);
        if (lane == 0) {
            const float ws = __ldg(scales + group);
            sum0 = __fmaf_rn((float)d0, ws * inputScales[group], sum0);
            sum1 = __fmaf_rn((float)d1, ws * s1[group], sum1);
        }
    }
    return make_float2(sum0, sum1);
}

// 8 lanes compute 1 row across 3 tokens simultaneously using coalesced 32-bit weight loads + __dp4a.
static __device__ __forceinline__ float3 q4_triple_row(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ input, const float* __restrict__ inputScales,
        int row, int rows, int cols, int lane, unsigned int live) {
    const int groups = cols / 64;
    const unsigned int* weight = reinterpret_cast<const unsigned int*>(packed) + row * (cols / 8);
    const float* scales = reinterpret_cast<const float*>(packed + rows * (cols / 2)) + row * groups;
    const int* x0 = reinterpret_cast<const int*>(input);
    const int* x1 = x0 + cols / 4;
    const int* x2 = x1 + cols / 4;
    const float* s1 = inputScales + groups;
    const float* s2 = s1 + groups;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f;
    #pragma unroll 2
    for (int group = 0; group < groups; ++group) {
        const unsigned int word = __ldg(weight + group * 8 + lane);
        const int lo = signed_q4x4(word);
        const int hi = signed_q4x4(word >> 16);
        const int off = group * 16 + lane * 2;
        const int2 v0 = *reinterpret_cast<const int2*>(x0 + off);
        const int2 v1 = *reinterpret_cast<const int2*>(x1 + off);
        const int2 v2 = *reinterpret_cast<const int2*>(x2 + off);
        int d0 = __dp4a(hi, v0.y, __dp4a(lo, v0.x, 0));
        int d1 = __dp4a(hi, v1.y, __dp4a(lo, v1.x, 0));
        int d2 = __dp4a(hi, v2.y, __dp4a(lo, v2.x, 0));
        d0 += __shfl_xor_sync(live, d0, 4, 8);
        d1 += __shfl_xor_sync(live, d1, 4, 8);
        d2 += __shfl_xor_sync(live, d2, 4, 8);
        d0 += __shfl_xor_sync(live, d0, 2, 8);
        d1 += __shfl_xor_sync(live, d1, 2, 8);
        d2 += __shfl_xor_sync(live, d2, 2, 8);
        d0 += __shfl_xor_sync(live, d0, 1, 8);
        d1 += __shfl_xor_sync(live, d1, 1, 8);
        d2 += __shfl_xor_sync(live, d2, 1, 8);
        if (lane == 0) {
            const float ws = __ldg(scales + group);
            sum0 = __fmaf_rn((float)d0, ws * inputScales[group], sum0);
            sum1 = __fmaf_rn((float)d1, ws * s1[group], sum1);
            sum2 = __fmaf_rn((float)d2, ws * s2[group], sum2);
        }
    }
    return make_float3(sum0, sum1, sum2);
}

// Coalesced 1-warp-per-row Q4 matvec across Tokens (1, 2, or 3):
// 32 lanes = 4 sub-warps read 128 contiguous weight bytes (4 groups) in ONE LDG.32
// warp transaction, 2x preloaded MLP when groups%8==0, 4x higher SM occupancy on
// 2048-row projections, and end-of-row 2-shuffle reduction (zero inner cross-subwarp shuffles!).
template <int MaxTokens, bool Exact = true>
static __device__ __forceinline__ void q4_warp_row(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ input, const float* __restrict__ inputScales,
        float* __restrict__ output, int row, int rows, int cols, int lane, int tokens = MaxTokens) {
    const int groups = cols / 64;
    const int subWarp = lane >> 3; // 0..3
    const int subLane = lane & 7;  // 0..7
    const unsigned int* weight = reinterpret_cast<const unsigned int*>(packed) + (size_t)row * (cols / 8);
    const float* scales = reinterpret_cast<const float*>(packed + (size_t)rows * (cols / 2)) + (size_t)row * groups;
    const int* xBase = reinterpret_cast<const int*>(input);
    const int tokStride = cols / 4;
    float sum[MaxTokens] = {};

    if (MaxTokens <= 8 && (groups & 7) == 0) {
        for (int baseG = 0; baseG < groups; baseG += 8) {
            const int g0 = baseG + subWarp;
            const int g1 = baseG + 4 + subWarp;
            const unsigned int word0 = __ldg(weight + baseG * 8 + lane);
            const unsigned int word1 = __ldg(weight + (baseG + 4) * 8 + lane);
            const float ws0 = (subLane == 0) ? __ldg(scales + g0) : 0.0f;
            const float ws1 = (subLane == 0) ? __ldg(scales + g1) : 0.0f;
            const int lo0 = signed_q4x4(word0), hi0 = signed_q4x4(word0 >> 16);
            const int lo1 = signed_q4x4(word1), hi1 = signed_q4x4(word1 >> 16);
            const int off0 = baseG * 16 + lane * 2;
            const int off1 = (baseG + 4) * 16 + lane * 2;
            #pragma unroll
            for (int t = 0; t < MaxTokens; ++t) {
                if (!Exact && t >= tokens) continue;
                const int2 v0 = __ldg(reinterpret_cast<const int2*>(xBase + (size_t)t * tokStride + off0));
                const int2 v1 = __ldg(reinterpret_cast<const int2*>(xBase + (size_t)t * tokStride + off1));
                int d0 = __dp4a(hi0, v0.y, __dp4a(lo0, v0.x, 0));
                int d1 = __dp4a(hi1, v1.y, __dp4a(lo1, v1.x, 0));
                d0 += __shfl_xor_sync(0xffffffffu, d0, 4, 8);
                d1 += __shfl_xor_sync(0xffffffffu, d1, 4, 8);
                d0 += __shfl_xor_sync(0xffffffffu, d0, 2, 8);
                d1 += __shfl_xor_sync(0xffffffffu, d1, 2, 8);
                d0 += __shfl_xor_sync(0xffffffffu, d0, 1, 8);
                d1 += __shfl_xor_sync(0xffffffffu, d1, 1, 8);
                if (subLane == 0) {
                    sum[t] = __fmaf_rn((float)d0, ws0 * __ldg(inputScales + (size_t)t * groups + g0), sum[t]);
                    sum[t] = __fmaf_rn((float)d1, ws1 * __ldg(inputScales + (size_t)t * groups + g1), sum[t]);
                }
            }
        }
    } else {
        for (int baseG = 0; baseG < groups; baseG += 4) {
            const int g = baseG + subWarp;
            const bool active = g < groups;
            const unsigned int word = active ? __ldg(weight + baseG * 8 + lane) : 0x88888888u;
            const float ws = (active && subLane == 0) ? __ldg(scales + g) : 0.0f;
            const int lo = signed_q4x4(word), hi = signed_q4x4(word >> 16);
            const int off = baseG * 16 + lane * 2;
            #pragma unroll
            for (int t = 0; t < MaxTokens; ++t) {
                if (!Exact && t >= tokens) continue;
                const int2 v = active ? __ldg(reinterpret_cast<const int2*>(xBase + (size_t)t * tokStride + off)) : make_int2(0, 0);
                int d = __dp4a(hi, v.y, __dp4a(lo, v.x, 0));
                d += __shfl_xor_sync(0xffffffffu, d, 4, 8);
                d += __shfl_xor_sync(0xffffffffu, d, 2, 8);
                d += __shfl_xor_sync(0xffffffffu, d, 1, 8);
                if (active && subLane == 0) {
                    sum[t] = __fmaf_rn((float)d, ws * __ldg(inputScales + (size_t)t * groups + g), sum[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MaxTokens; ++t) {
        if (!Exact && t >= tokens) continue;
        sum[t] += __shfl_down_sync(0xffffffffu, sum[t], 16);
        sum[t] += __shfl_down_sync(0xffffffffu, sum[t], 8);
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < MaxTokens; ++t) {
            if (!Exact && t >= tokens) continue;
            output[(size_t)t * rows + row] = sum[t];
        }
    }
}

static __device__ __forceinline__ void q4_tc_mma_group(
        uint2 w0, uint2 w1, int4 vx, float ws0, float ws1, float is0, float is1,
        float& acc0, float& acc1, float& acc2, float& acc3) {
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    {
        const int a0 = signed_q4x4(w0.x);
        const int a1 = signed_q4x4(w1.x);
        const int a2 = signed_q4x4(w0.x >> 16);
        const int a3 = signed_q4x4(w1.x >> 16);
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(vx.x), "r"(vx.y));
    }
    {
        const int a0 = signed_q4x4(w0.y);
        const int a1 = signed_q4x4(w1.y);
        const int a2 = signed_q4x4(w0.y >> 16);
        const int a3 = signed_q4x4(w1.y >> 16);
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(vx.z), "r"(vx.w));
    }
#else
    {
        const int a00 = signed_q4x4(w0.x), a01 = signed_q4x4(w0.x >> 16);
        const int a02 = signed_q4x4(w0.y), a03 = signed_q4x4(w0.y >> 16);
        const int a10 = signed_q4x4(w1.x), a11 = signed_q4x4(w1.x >> 16);
        const int a12 = signed_q4x4(w1.y), a13 = signed_q4x4(w1.y >> 16);
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32.satfinite {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(d0), "+r"(d1) : "r"(a00), "r"(vx.x));
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32.satfinite {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(d0), "+r"(d1) : "r"(a01), "r"(vx.y));
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32.satfinite {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(d0), "+r"(d1) : "r"(a02), "r"(vx.z));
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32.satfinite {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(d0), "+r"(d1) : "r"(a03), "r"(vx.w));
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32.satfinite {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(d2), "+r"(d3) : "r"(a10), "r"(vx.x));
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32.satfinite {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(d2), "+r"(d3) : "r"(a11), "r"(vx.y));
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32.satfinite {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(d2), "+r"(d3) : "r"(a12), "r"(vx.z));
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32.satfinite {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(d2), "+r"(d3) : "r"(a13), "r"(vx.w));
    }
#endif
    acc0 = __fmaf_rn((float)d0, ws0 * is0, acc0);
    acc1 = __fmaf_rn((float)d1, ws0 * is1, acc1);
    acc2 = __fmaf_rn((float)d2, ws1 * is0, acc2);
    acc3 = __fmaf_rn((float)d3, ws1 * is1, acc3);
}

// 4-warp split-K register-loaded m16n8k32 INT8 Tensor Core Q4 projection (16 rows x <=8 tokens per CTA):
// Zero shared memory for weights, zero inner-loop syncs/shuffles, coalesced 32B LDG.64 weight sectors
// + 64B LDG.128 activations, and bit-for-bit identical FP32 group-reduction order to q4_warp_row!
static __device__ __forceinline__ void q4_tc_tile16x8_accum(
        const unsigned char* __restrict__ packed, const signed char* __restrict__ input,
        const float* __restrict__ inputScales, float4* smem, int firstRow, int rows, int cols, int tileTok,
        float& o0, float& o1, float& o2, float& o3) {
    const int groups = cols >> 6;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int laneRow = lane >> 2;
    const int laneCol = lane & 3;
    const int r0 = firstRow + laneRow;
    const int r1 = r0 + 8;
    const int t0 = laneCol * 2;
    const int t1 = t0 + 1;
    const int rowWords = cols >> 3;
    const int colWords = cols >> 2;
    const unsigned int* packedU32 = reinterpret_cast<const unsigned int*>(packed);
    const float* scales = reinterpret_cast<const float*>(packed + (size_t)rows * (cols >> 1));
    const int* inputI32 = reinterpret_cast<const int*>(input);

    const bool validR0 = r0 < rows;
    const bool validR1 = r1 < rows;
    const bool validB = laneRow < tileTok;
    const bool validT0 = t0 < tileTok;
    const bool validT1 = t1 < tileTok;

    const unsigned int* w0Base = validR0 ? (packedU32 + (size_t)r0 * rowWords + laneCol * 2) : nullptr;
    const unsigned int* w1Base = validR1 ? (packedU32 + (size_t)r1 * rowWords + laneCol * 2) : nullptr;
    const float* ws0Base = validR0 ? (scales + (size_t)r0 * groups) : nullptr;
    const float* ws1Base = validR1 ? (scales + (size_t)r1 * groups) : nullptr;
    const int* xBase = validB ? (inputI32 + (size_t)laneRow * colWords + laneCol * 4) : nullptr;
    const float* is0Base = validT0 ? (inputScales + (size_t)t0 * groups) : nullptr;
    const float* is1Base = validT1 ? (inputScales + (size_t)t1 * groups) : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if ((groups & 7) == 0) {
        for (int baseG = 0; baseG < groups; baseG += 8) {
            const int g0 = baseG + warp;
            const int g1 = baseG + 4 + warp;
            const uint2 w0a = validR0 ? __ldg(reinterpret_cast<const uint2*>(w0Base + g0 * 8)) : make_uint2(0x88888888u, 0x88888888u);
            const uint2 w1a = validR1 ? __ldg(reinterpret_cast<const uint2*>(w1Base + g0 * 8)) : make_uint2(0x88888888u, 0x88888888u);
            const uint2 w0b = validR0 ? __ldg(reinterpret_cast<const uint2*>(w0Base + g1 * 8)) : make_uint2(0x88888888u, 0x88888888u);
            const uint2 w1b = validR1 ? __ldg(reinterpret_cast<const uint2*>(w1Base + g1 * 8)) : make_uint2(0x88888888u, 0x88888888u);
            const int4 vxa = validB ? __ldg(reinterpret_cast<const int4*>(xBase + g0 * 16)) : make_int4(0, 0, 0, 0);
            const int4 vxb = validB ? __ldg(reinterpret_cast<const int4*>(xBase + g1 * 16)) : make_int4(0, 0, 0, 0);
            const float ws0a = validR0 ? __ldg(ws0Base + g0) : 0.0f;
            const float ws1a = validR1 ? __ldg(ws1Base + g0) : 0.0f;
            const float ws0b = validR0 ? __ldg(ws0Base + g1) : 0.0f;
            const float ws1b = validR1 ? __ldg(ws1Base + g1) : 0.0f;
            const float is0a = validT0 ? __ldg(is0Base + g0) : 0.0f;
            const float is1a = validT1 ? __ldg(is1Base + g0) : 0.0f;
            const float is0b = validT0 ? __ldg(is0Base + g1) : 0.0f;
            const float is1b = validT1 ? __ldg(is1Base + g1) : 0.0f;
            q4_tc_mma_group(w0a, w1a, vxa, ws0a, ws1a, is0a, is1a, acc0, acc1, acc2, acc3);
            q4_tc_mma_group(w0b, w1b, vxb, ws0b, ws1b, is0b, is1b, acc0, acc1, acc2, acc3);
        }
    } else {
        for (int g = warp; g < groups; g += 4) {
            const uint2 w0 = validR0 ? __ldg(reinterpret_cast<const uint2*>(w0Base + g * 8)) : make_uint2(0x88888888u, 0x88888888u);
            const uint2 w1 = validR1 ? __ldg(reinterpret_cast<const uint2*>(w1Base + g * 8)) : make_uint2(0x88888888u, 0x88888888u);
            const int4 vx = validB ? __ldg(reinterpret_cast<const int4*>(xBase + g * 16)) : make_int4(0, 0, 0, 0);
            const float ws0 = validR0 ? __ldg(ws0Base + g) : 0.0f;
            const float ws1 = validR1 ? __ldg(ws1Base + g) : 0.0f;
            const float is0 = validT0 ? __ldg(is0Base + g) : 0.0f;
            const float is1 = validT1 ? __ldg(is1Base + g) : 0.0f;
            q4_tc_mma_group(w0, w1, vx, ws0, ws1, is0, is1, acc0, acc1, acc2, acc3);
        }
    }
    if (warp > 0) {
        smem[(warp - 1) * 32 + lane] = make_float4(acc0, acc1, acc2, acc3);
    }
    __syncthreads();
    if (warp == 0) {
        const float4 s1 = smem[0 * 32 + lane];
        const float4 s2 = smem[1 * 32 + lane];
        const float4 s3 = smem[2 * 32 + lane];
        o0 = (acc0 + s2.x) + (s1.x + s3.x);
        o1 = (acc1 + s2.y) + (s1.y + s3.y);
        o2 = (acc2 + s2.z) + (s1.z + s3.z);
        o3 = (acc3 + s2.w) + (s1.w + s3.w);
    }
}

static __device__ __forceinline__ void q4_tc_tile16x8_splitk(
        const unsigned char* __restrict__ packed, const signed char* __restrict__ input,
        const float* __restrict__ inputScales, float* __restrict__ output,
        float4* smem, int firstRow, int rows, int cols, int tokens) {
    const int tokBase = blockIdx.y * 8;
    const int remTok = tokens - tokBase;
    if (remTok <= 0) return;
    const int tileTok = remTok < 8 ? remTok : 8;
    const int groups = cols >> 6;
    input += (size_t)tokBase * cols;
    inputScales += (size_t)tokBase * groups;
    output += (size_t)tokBase * rows;

    float o0, o1, o2, o3;
    q4_tc_tile16x8_accum(packed, input, inputScales, smem, firstRow, rows, cols, tileTok, o0, o1, o2, o3);
    const int warp = threadIdx.x >> 5;
    if (warp == 0) {
        const int lane = threadIdx.x & 31;
        const int laneRow = lane >> 2;
        const int laneCol = lane & 3;
        const int r0 = firstRow + laneRow;
        const int r1 = r0 + 8;
        const int t0 = laneCol * 2;
        const int t1 = t0 + 1;
        const bool validT0 = t0 < tileTok;
        const bool validT1 = t1 < tileTok;
        if (r0 < rows) {
            if (validT0) output[(size_t)t0 * rows + r0] = o0;
            if (validT1) output[(size_t)t1 * rows + r0] = o1;
        }
        if (r1 < rows) {
            if (validT0) output[(size_t)t0 * rows + r1] = o2;
            if (validT1) output[(size_t)t1 * rows + r1] = o3;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void eos_delta_q4_project_tc8(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ input, const float* __restrict__ inputScales,
        float* __restrict__ output, int rows, int cols, int tokens) {
    __shared__ __align__(16) float4 smem[3 * 32];
    q4_tc_tile16x8_splitk(packed, input, inputScales, output, smem, blockIdx.x * 16, rows, cols, tokens);
}

extern "C" __global__ void eos_delta_q4_project_batch(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ input, const float* __restrict__ inputScales,
        float* __restrict__ output, int rows, int cols, int tokens) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    if (tokens == 4) {
        q4_warp_row<4, true>(packed, input, inputScales, output, row, rows, cols, lane, 4);
        return;
    }
    if (tokens == 6) {
        q4_warp_row<6, true>(packed, input, inputScales, output, row, rows, cols, lane, 6);
        return;
    }
    if (tokens == 8) {
        q4_warp_row<8, true>(packed, input, inputScales, output, row, rows, cols, lane, 8);
        return;
    }
    q4_warp_row<8, false>(packed, input, inputScales, output, row, rows, cols, lane, tokens);
}

extern "C" __global__ void eos_delta_q4_project_triple(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ input, const float* __restrict__ inputScales,
        float* __restrict__ output, int rows, int cols) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    q4_warp_row<3>(packed, input, inputScales, output, row, rows, cols, threadIdx.x & 31);
}

extern "C" __global__ void eos_delta_q4_project_pair(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ input, const float* __restrict__ inputScales,
        float* __restrict__ output, int rows, int cols) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    q4_warp_row<2>(packed, input, inputScales, output, row, rows, cols, threadIdx.x & 31);
}

static __device__ __forceinline__ int q4_group_dot(const unsigned int* __restrict__ weight, const int* __restrict__ input, int group, int lane, unsigned int live) {
    const unsigned int word = __ldg(weight + group * 8 + lane);
    const int2 v = *reinterpret_cast<const int2*>(input + group * 16 + lane * 2);
    int dot = __dp4a(signed_q4x4(word), v.x, 0);
    dot = __dp4a(signed_q4x4(word >> 16), v.y, dot);
    dot += __shfl_xor_sync(live, dot, 4, 8);
    dot += __shfl_xor_sync(live, dot, 2, 8);
    return dot + __shfl_xor_sync(live, dot, 1, 8);
}

// A warp computes eight rows at up to eight token positions. The four
// integer MMA instructions keep one exact dot per Q4 scale group.
static __device__ __forceinline__ void q4_project_short_tile(const unsigned char* packed,
        const signed char* input, const float* inputScales, float* output,
        int rows, int cols, int tokens, int tile) {
    const int lane = threadIdx.x & 31;
    const int row = (tile * (blockDim.x / 32) + threadIdx.x / 32) * 8 + lane / 4;
    const int token = lane / 4, pair = 2 * (lane & 3);
    const int groups = cols / 64;
    const unsigned short* weight = reinterpret_cast<const unsigned short*>(packed) + row * (cols / 4);
    const float* scales = reinterpret_cast<const float*>(packed + rows * (cols / 2)) + row * groups;
    const int* values = reinterpret_cast<const int*>(input) + token * (cols / 4);
    float first = 0, second = 0;
    for (int group = 0; group < groups; ++group) {
        int dot0 = 0, dot1 = 0;
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int index = 16 * group + 4 * part + (lane & 3);
            const int a = row < rows ? signed_q4x4(weight[index]) : 0;
            const int b = token < tokens ? values[index] : 0;
            asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32.satfinite "
                "{%0, %1}, {%2}, {%3}, {%0, %1};"
                : "+r"(dot0), "+r"(dot1) : "r"(a), "r"(b));
        }
        if (row < rows) {
            if (pair < tokens) first = __fmaf_rn((float)dot0, scales[group] * inputScales[pair * groups + group], first);
            if (pair + 1 < tokens) second = __fmaf_rn((float)dot1, scales[group] * inputScales[(pair + 1) * groups + group], second);
        }
    }
    if (row < rows) {
        if (pair < tokens) output[pair * rows + row] = first;
        if (pair + 1 < tokens) output[(pair + 1) * rows + row] = second;
    }
}

extern "C" __global__ void eos_delta_q4_project_short(const unsigned char* packed,
        const signed char* input, const float* inputScales, float* output,
        int rows, int cols, int tokens) {
    q4_project_short_tile(packed, input, inputScales, output, rows, cols, tokens, blockIdx.x);
}

// Low-rank down projections run their scale groups in parallel and precompute
// shared groupScales so each token sums strictly from shared memory in exact order.
static __device__ __forceinline__ float q4_short_down_value(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ input, const float* __restrict__ inputScales, int* dots, int row, int rows, int cols, int tokens) {
    const int lane = threadIdx.x & 7;
    const int groups = cols / 64;
    const unsigned int* weight = reinterpret_cast<const unsigned int*>(packed) + (size_t)row * (cols / 8);
    const float* scales = reinterpret_cast<const float*>(packed + (size_t)rows * (cols / 2)) + (size_t)row * groups;
    const int* values = reinterpret_cast<const int*>(input);
    float* groupScales = reinterpret_cast<float*>(dots + tokens * groups);
    const int tokStride = cols / 4;
    if (tokens == 2) {
        for (int group = threadIdx.x / 8; group < groups; group += blockDim.x / 8) {
            const unsigned int code = __ldg(weight + group * 8 + lane);
            const int low = signed_q4x4(code), high = signed_q4x4(code >> 16);
            const int offset = group * 16 + lane * 2;
            const int2 v0 = __ldg(reinterpret_cast<const int2*>(values + offset));
            const int2 v1 = __ldg(reinterpret_cast<const int2*>(values + tokStride + offset));
            int d0 = __dp4a(high, v0.y, __dp4a(low, v0.x, 0));
            int d1 = __dp4a(high, v1.y, __dp4a(low, v1.x, 0));
            const unsigned int live = __activemask();
            d0 += __shfl_xor_sync(live, d0, 4, 8);
            d1 += __shfl_xor_sync(live, d1, 4, 8);
            d0 += __shfl_xor_sync(live, d0, 2, 8);
            d1 += __shfl_xor_sync(live, d1, 2, 8);
            d0 += __shfl_xor_sync(live, d0, 1, 8);
            d1 += __shfl_xor_sync(live, d1, 1, 8);
            if (lane == 0) {
                const float ws = __ldg(scales + group);
                dots[group] = d0;
                dots[groups + group] = d1;
                groupScales[group] = ws * __ldg(inputScales + group);
                groupScales[groups + group] = ws * __ldg(inputScales + groups + group);
            }
        }
    } else if (tokens == 3) {
        for (int group = threadIdx.x / 8; group < groups; group += blockDim.x / 8) {
            const unsigned int code = __ldg(weight + group * 8 + lane);
            const int low = signed_q4x4(code), high = signed_q4x4(code >> 16);
            const int offset = group * 16 + lane * 2;
            const int2 v0 = __ldg(reinterpret_cast<const int2*>(values + offset));
            const int2 v1 = __ldg(reinterpret_cast<const int2*>(values + tokStride + offset));
            const int2 v2 = __ldg(reinterpret_cast<const int2*>(values + 2 * tokStride + offset));
            int d0 = __dp4a(high, v0.y, __dp4a(low, v0.x, 0));
            int d1 = __dp4a(high, v1.y, __dp4a(low, v1.x, 0));
            int d2 = __dp4a(high, v2.y, __dp4a(low, v2.x, 0));
            const unsigned int live = __activemask();
            d0 += __shfl_xor_sync(live, d0, 4, 8);
            d1 += __shfl_xor_sync(live, d1, 4, 8);
            d2 += __shfl_xor_sync(live, d2, 4, 8);
            d0 += __shfl_xor_sync(live, d0, 2, 8);
            d1 += __shfl_xor_sync(live, d1, 2, 8);
            d2 += __shfl_xor_sync(live, d2, 2, 8);
            d0 += __shfl_xor_sync(live, d0, 1, 8);
            d1 += __shfl_xor_sync(live, d1, 1, 8);
            d2 += __shfl_xor_sync(live, d2, 1, 8);
            if (lane == 0) {
                const float ws = __ldg(scales + group);
                dots[group] = d0;
                dots[groups + group] = d1;
                dots[2 * groups + group] = d2;
                groupScales[group] = ws * __ldg(inputScales + group);
                groupScales[groups + group] = ws * __ldg(inputScales + groups + group);
                groupScales[2 * groups + group] = ws * __ldg(inputScales + 2 * groups + group);
            }
        }
    } else {
        for (int group = threadIdx.x / 8; group < groups; group += blockDim.x / 8) {
            const unsigned int code = __ldg(weight + group * 8 + lane);
            const int low = signed_q4x4(code), high = signed_q4x4(code >> 16);
            const int offset = group * 16 + lane * 2;
            const unsigned int live = __activemask();
            const float ws = lane == 0 ? __ldg(scales + group) : 0.0f;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t >= tokens) continue;
                const int2 xv = __ldg(reinterpret_cast<const int2*>(values + t * tokStride + offset));
                int dot = __dp4a(high, xv.y, __dp4a(low, xv.x, 0));
                dot += __shfl_xor_sync(live, dot, 4, 8);
                dot += __shfl_xor_sync(live, dot, 2, 8);
                dot += __shfl_xor_sync(live, dot, 1, 8);
                if (lane == 0) {
                    dots[t * groups + group] = dot;
                    groupScales[t * groups + group] = ws * __ldg(inputScales + t * groups + group);
                }
            }
        }
    }
    __syncthreads();
    const int t = threadIdx.x;
    float sum = 0.0f;
    if (t < tokens) {
        const int start = t * groups;
        #pragma unroll 4
        for (int group = 0; group < groups; ++group) {
            sum = __fmaf_rn((float)dots[start + group], groupScales[start + group], sum);
        }
    }
    return sum;
}

extern "C" __global__ void eos_delta_q4_project_short_down(const unsigned char* packed,
        const signed char* input, const float* inputScales, float* output, int rows, int cols, int tokens) {
    extern __shared__ int dots[];
    const float sum = q4_short_down_value(packed, input, inputScales, dots, blockIdx.x, rows, cols, tokens);
    if (threadIdx.x < tokens) output[threadIdx.x * rows + blockIdx.x] = sum;
}

static __device__ __forceinline__ float q4_one_row(const unsigned char* __restrict__ packed, const signed char* __restrict__ input,
        const float* __restrict__ inputScales, int row, int rows, int cols, int lane, unsigned int live) {
    const int groups = cols / 64;
    const unsigned int* weight = reinterpret_cast<const unsigned int*>(packed) + (size_t)row * (cols / 8);
    const float* scales = reinterpret_cast<const float*>(packed + (size_t)rows * (cols / 2)) + (size_t)row * groups;
    const int* x = reinterpret_cast<const int*>(input);
    float sum = 0.0f;
    #pragma unroll 2
    for (int group = 0; group < groups; ++group) {
        const int dot = q4_group_dot(weight, x, group, lane, live);
        if (lane == 0) sum = __fmaf_rn((float)dot, __ldg(scales + group) * inputScales[group], sum);
    }
    return sum;
}

extern "C" __global__ void eos_delta_q4_project_one(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ input, const float* __restrict__ inputScales, float* __restrict__ output, int rows, int cols) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    q4_warp_row<1>(packed, input, inputScales, output, row, rows, cols, threadIdx.x & 31);
}

struct Q4ProjectionTile {
    const unsigned char* packed;
    float* output;
    int rows, block;
};

template<int Tokens>
static __device__ __forceinline__ void q4_project_short_tile(Q4ProjectionTile tile,
        const signed char* __restrict__ input, const float* __restrict__ inputScales, int cols) {
    const int row = tile.block * 4 + (threadIdx.x >> 5);
    if (row >= tile.rows) return;
    q4_warp_row<Tokens>(tile.packed, input, inputScales, tile.output, row, tile.rows, cols, threadIdx.x & 31);
}

static __device__ __forceinline__ Q4ProjectionTile delta_input_tile(
        const unsigned char* qkv, const unsigned char* z, const unsigned char* a, const unsigned char* b,
        float* qkvOut, float* zOut, float* aOut, float* bOut, int qkvRows, int zRows, int heads) {
    constexpr int rowsPerBlock = 4;
    const int qkvBlocks = (qkvRows + rowsPerBlock - 1) / rowsPerBlock;
    const int zBlocks = (zRows + rowsPerBlock - 1) / rowsPerBlock;
    const int headBlocks = (heads + rowsPerBlock - 1) / rowsPerBlock;
    int tile = blockIdx.x;
    if (tile < qkvBlocks) return {qkv, qkvOut, qkvRows, tile};
    tile -= qkvBlocks;
    if (tile < zBlocks) return {z, zOut, zRows, tile};
    tile -= zBlocks;
    if (tile < headBlocks) return {a, aOut, heads, tile};
    return {b, bOut, heads, tile - headBlocks};
}

// QKV, Z, A and B share one quantized input and one launch.
extern "C" __global__ void eos_delta_q4_project_inputs_one(const signed char* input, const float* inputScales,
        const unsigned char* qkv, const unsigned char* z, const unsigned char* a, const unsigned char* b,
        float* qkvOut, float* zOut, float* aOut, float* bOut, int qkvRows, int zRows, int heads, int cols) {
    q4_project_short_tile<1>(delta_input_tile(qkv, z, a, b, qkvOut, zOut, aOut, bOut, qkvRows, zRows, heads), input, inputScales, cols);
}

extern "C" __global__ void eos_delta_q4_project_inputs_pair(const signed char* __restrict__ input, const float* __restrict__ inputScales,
        const unsigned char* __restrict__ qkv, const unsigned char* __restrict__ z, const unsigned char* __restrict__ a, const unsigned char* __restrict__ b,
        float* __restrict__ qkvOut, float* __restrict__ zOut, float* __restrict__ aOut, float* __restrict__ bOut, int qkvRows, int zRows, int heads, int cols) {
    q4_project_short_tile<2>(delta_input_tile(qkv, z, a, b, qkvOut, zOut, aOut, bOut, qkvRows, zRows, heads), input, inputScales, cols);
}

extern "C" __global__ void eos_delta_q4_project_inputs_triple(const signed char* input, const float* inputScales,
        const unsigned char* qkv, const unsigned char* z, const unsigned char* a, const unsigned char* b,
        float* qkvOut, float* zOut, float* aOut, float* bOut, int qkvRows, int zRows, int heads, int cols) {
    q4_project_short_tile<3>(delta_input_tile(qkv, z, a, b, qkvOut, zOut, aOut, bOut, qkvRows, zRows, heads), input, inputScales, cols);
}

extern "C" __global__ void eos_delta_q4_project_inputs_batch(const signed char* __restrict__ input, const float* __restrict__ inputScales,
        const unsigned char* __restrict__ qkv, const unsigned char* __restrict__ z, const unsigned char* __restrict__ a, const unsigned char* __restrict__ b,
        float* __restrict__ qkvOut, float* __restrict__ zOut, float* __restrict__ aOut, float* __restrict__ bOut,
        int qkvRows, int zRows, int heads, int cols, int tokens) {
    const Q4ProjectionTile tile = delta_input_tile(qkv, z, a, b, qkvOut, zOut, aOut, bOut, qkvRows, zRows, heads);
    const int row = tile.block * 4 + (threadIdx.x >> 5);
    if (row >= tile.rows) return;
    const int lane = threadIdx.x & 31;
    if (tokens == 4) {
        q4_warp_row<4, true>(tile.packed, input, inputScales, tile.output, row, tile.rows, cols, lane, 4);
        return;
    }
    if (tokens == 6) {
        q4_warp_row<6, true>(tile.packed, input, inputScales, tile.output, row, tile.rows, cols, lane, 6);
        return;
    }
    if (tokens == 8) {
        q4_warp_row<8, true>(tile.packed, input, inputScales, tile.output, row, tile.rows, cols, lane, 8);
        return;
    }
    q4_warp_row<8, false>(tile.packed, input, inputScales, tile.output, row, tile.rows, cols, lane, tokens);
}

extern "C" __global__ __launch_bounds__(128, 8) void eos_delta_q4_project_inputs_tc8(
        const signed char* __restrict__ input, const float* __restrict__ inputScales,
        const unsigned char* __restrict__ qkv, const unsigned char* __restrict__ z, const unsigned char* __restrict__ a, const unsigned char* __restrict__ b,
        float* __restrict__ qkvOut, float* __restrict__ zOut, float* __restrict__ aOut, float* __restrict__ bOut,
        int qkvRows, int zRows, int heads, int cols, int tokens) {
    __shared__ __align__(16) float4 smem[3 * 32];
    const int qkvBlocks = (qkvRows + 15) >> 4;
    const int zBlocks = (zRows + 15) >> 4;
    const int headBlocks = (heads + 15) >> 4;
    int tile = blockIdx.x;
    const unsigned char* packed;
    float* output;
    int rows;
    if (tile < qkvBlocks) {
        packed = qkv; output = qkvOut; rows = qkvRows;
    } else if ((tile -= qkvBlocks) < zBlocks) {
        packed = z; output = zOut; rows = zRows;
    } else if ((tile -= zBlocks) < headBlocks) {
        packed = a; output = aOut; rows = heads;
    } else {
        tile -= headBlocks;
        packed = b; output = bOut; rows = heads;
    }
    q4_tc_tile16x8_splitk(packed, input, inputScales, output, smem, tile * 16, rows, cols, tokens);
}

extern "C" __global__ void eos_delta_conv(const float* qkv, const float* history, const float* weights,
                                          float* output, int rows) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= rows) return;
    const int token = blockIdx.y;
    const float* filter = weights + channel * 4;
    float sum = qkv[token * rows + channel] * filter[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int previous = token + i - 3;
        const float value = previous >= 0 ? qkv[previous * rows + channel] : history[channel * 3 + previous + 3];
        sum += value * filter[i];
    }
    output[token * rows + channel] = sum * sigmoid(sum);
}

// Update history only after every convolution output has read the old state.
extern "C" __global__ void eos_delta_history(const float* qkv, float* history, int rows, int tokens) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= rows) return;
    float* tail = history + channel * 3;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int token = tokens + i - 3;
        tail[i] = token >= 0 ? qkv[token * rows + channel] : tail[token + 3];
    }
}

// Shadow-bank conv for n=2..8 zero-copy verify: reads src = bank?hist1:hist0 untouched,
// writes convOut[0..tokens-1] + final 3-tap tail into dst = bank?hist0:hist1.
extern "C" __global__ void eos_delta_conv_shadow(
        const float* __restrict__ qkv,
        float* __restrict__ history0,
        float* __restrict__ history1,
        const int* __restrict__ bankFlag,
        const float* __restrict__ weights,
        float* __restrict__ output,
        int rows, int tokens) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= rows) return;
    const int bank = *bankFlag;
    const float* tailSrc = (bank ? history1 : history0) + channel * 3;
    float* tailDst = (bank ? history0 : history1) + channel * 3;
    const float* filter = weights + channel * 4;
    float h0 = tailSrc[0], h1 = tailSrc[1], h2 = tailSrc[2];
    const float f0 = filter[0], f1 = filter[1], f2 = filter[2], f3 = filter[3];
    for (int token = 0; token < tokens; ++token) {
        const float x = qkv[(size_t)token * rows + channel];
        float sum = x * f3;
        sum += h0 * f0;
        sum += h1 * f1;
        sum += h2 * f2;
        output[(size_t)token * rows + channel] = sum * sigmoid(sum);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    tailDst[0] = h0;
    tailDst[1] = h1;
    tailDst[2] = h2;
}

extern "C" __global__ void eos_delta_conv_tree(
        const float* __restrict__ qkv,
        const float* __restrict__ history0,
        const float* __restrict__ history1,
        const int* __restrict__ bankFlag,
        const float* __restrict__ weights,
        float* __restrict__ output,
        int rows, int tokens, int forkPos, int bStart) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= rows) return;
    const int bank = *bankFlag;
    const float* tailSrc = (bank ? history1 : history0) + channel * 3;
    const float* filter = weights + channel * 4;
    float h0 = tailSrc[0], h1 = tailSrc[1], h2 = tailSrc[2];
    float fh0 = h0, fh1 = h1, fh2 = h2;
    const float f0 = filter[0], f1 = filter[1], f2 = filter[2], f3 = filter[3];
    for (int token = 0; token < tokens; ++token) {
        if (bStart < tokens && token == bStart) {
            h0 = fh0; h1 = fh1; h2 = fh2;
        }
        const float x = qkv[(size_t)token * rows + channel];
        float sum = x * f3;
        sum += h0 * f0;
        sum += h1 * f1;
        sum += h2 * f2;
        output[(size_t)token * rows + channel] = sum * sigmoid(sum);
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (bStart < tokens && token == forkPos) {
            fh0 = h0; fh1 = h1; fh2 = h2;
        }
    }
}

// Updates active bank's 3-tap history in-place along packed node indices (0..committed-1).
extern "C" __global__ void eos_delta_history_bank_path(
        const float* __restrict__ qkv,
        float* __restrict__ history0,
        float* __restrict__ history1,
        const int* __restrict__ bankFlag,
        unsigned long long packedNodes,
        int rows, int committed) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= rows) return;
    float* tail = ((*bankFlag) ? history1 : history0) + channel * 3;
    float out[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int idx = committed + i - 3;
        if (idx >= 0) {
            const int node = (int)((packedNodes >> (idx * 8)) & 0xffULL);
            out[i] = qkv[(size_t)node * rows + channel];
        } else {
            out[i] = tail[idx + 3];
        }
    }
    tail[0] = out[0];
    tail[1] = out[1];
    tail[2] = out[2];
}

extern "C" __global__ void eos_delta_conv_one(const float* qkv, float* history, const float* weights,
        float* output, int rows) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= rows) return;
    float* tail = history + channel * 3;
    const float* filter = weights + channel * 4;
    const float current = qkv[channel];
    float sum = current * filter[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) sum += tail[i] * filter[i];
    output[channel] = sum * sigmoid(sum);
    tail[0] = tail[1];
    tail[1] = tail[2];
    tail[2] = current;
}

template<int Tokens>
static __device__ __forceinline__ void delta_conv_short(const float* qkv, float* history,
        const float* weights, float* output, int rows) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= rows) return;
    float* tail = history + channel * 3;
    const float* filter = weights + channel * 4;
    float input[3 + Tokens];
    #pragma unroll
    for (int i = 0; i < 3; ++i) input[i] = tail[i];
    #pragma unroll
    for (int token = 0; token < Tokens; ++token) input[token + 3] = qkv[token * rows + channel];
    #pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        float sum = input[token + 3] * filter[3];
        #pragma unroll
        for (int i = 0; i < 3; ++i) sum += input[token + i] * filter[i];
        output[token * rows + channel] = sum * sigmoid(sum);
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i) tail[i] = input[Tokens + i];
}

extern "C" __global__ void eos_delta_conv_pair(const float* qkv, float* history, const float* weights,
        float* output, int rows) {
    delta_conv_short<2>(qkv, history, weights, output, rows);
}

// Pair-split causal conv for single-graph zero-copy ping-pong MTP1 verify:
// bankFlag selects which bank is live (0 -> bank0->bank1, 1 -> bank1->bank0),
// writing t=0 updated history to src (committed=1) and t=1 to dst (committed=2).
extern "C" __global__ void eos_delta_conv_pair_split(const float* __restrict__ qkv,
        float* __restrict__ history0, float* __restrict__ history1, const int* __restrict__ bankFlag,
        const float* __restrict__ weights, float* __restrict__ output, int rows) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= rows) return;
    const int bank = *bankFlag;
    float* tailSrc = (bank ? history1 : history0) + channel * 3;
    float* tailDst = (bank ? history0 : history1) + channel * 3;
    const float* filter = weights + channel * 4;
    float input[5];
    #pragma unroll
    for (int i = 0; i < 3; ++i) input[i] = tailSrc[i];
    input[3] = qkv[channel];
    input[4] = qkv[rows + channel];
    #pragma unroll
    for (int token = 0; token < 2; ++token) {
        float sum = input[token + 3] * filter[3];
        #pragma unroll
        for (int i = 0; i < 3; ++i) sum += input[token + i] * filter[i];
        output[token * rows + channel] = sum * sigmoid(sum);
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        tailSrc[i] = input[1 + i];
        tailDst[i] = input[2 + i];
    }
}

extern "C" __global__ void eos_delta_conv_triple(const float* qkv, float* history, const float* weights,
        float* output, int rows) {
    delta_conv_short<3>(qkv, history, weights, output, rows);
}

extern "C" __global__ void eos_delta_query_key(float* convolved, float* queryKey,
                                               int keyHeads, int rows, int tokens) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= tokens * keyHeads) return;
    const int token = index / keyHeads, head = index % keyHeads;
    float* q = convolved + token * rows + head * 128;
    float* k = q + keyHeads * 128;
    double qSquared = 0, kSquared = 0;
    for (int i = 0; i < 128; ++i) {
        const double qi = q[i], ki = k[i];
        qSquared += qi * qi;
        kSquared += ki * ki;
    }
    const float qScale = (float)((1.0 / sqrt(128.0)) / sqrt(qSquared + 1e-6));
    const float kScale = (float)(1.0 / sqrt(kSquared + 1e-6));
    float dot = 0;
    for (int i = 0; i < 128; ++i) {
        const float qi = q[i] * qScale, ki = k[i] * kScale;
        q[i] = qi;
        k[i] = ki;
        dot += qi * ki;
    }
    queryKey[index] = dot;
}

// Coalesced parallel reduction for Q/K norms (FP64-accurate) and dot product.
static __device__ __forceinline__ void delta_query_key_coalesced(float* q, float* k, float* queryKey) {
    const int col = threadIdx.x;
    const int lane = col & 31, warp = col >> 5;
    const float qValue = q[col], kValue = k[col];
    double qSq = (double)qValue * (double)qValue, kSq = (double)kValue * (double)kValue;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qSq += __shfl_down_sync(0xffffffffu, qSq, off);
        kSq += __shfl_down_sync(0xffffffffu, kSq, off);
    }
    __shared__ double warpQ[4], warpK[4];
    __shared__ float warpDot[4], qScale, kScale;
    if (lane == 0) {
        warpQ[warp] = qSq;
        warpK[warp] = kSq;
    }
    __syncthreads();
    if (col == 0) {
        const double qTot = (warpQ[0] + warpQ[1]) + (warpQ[2] + warpQ[3]);
        const double kTot = (warpK[0] + warpK[1]) + (warpK[2] + warpK[3]);
        qScale = (float)((1.0 / sqrt(128.0)) / sqrt(qTot + 1e-6));
        kScale = (float)(1.0 / sqrt(kTot + 1e-6));
    }
    __syncthreads();
    const float qi = qValue * qScale, ki = kValue * kScale;
    q[col] = qi;
    k[col] = ki;
    float dot = qi * ki;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) warpDot[warp] = dot;
    __syncthreads();
    if (col == 0) *queryKey = ((warpDot[0] + warpDot[1]) + warpDot[2]) + warpDot[3];
}

static __device__ __forceinline__ float delta_decay(float a, float bias, float logDecay) {
    const double x = (double)(a + bias);
    return (float)exp(-exp((double)logDecay) * (fmax(0.0, x) + log1p(exp(-fabs(x)))));
}

extern "C" __global__ void eos_delta_query_key_gates(float* convolved, float* queryKey,
        const float* a, const float* b, const float* aLog, const float* bias, float* decay, float* beta,
        int keyHeads, int heads, int rows) {
    const int keyHead = blockIdx.x, token = blockIdx.y;
    float* q = convolved + token * rows + keyHead * 128;
    delta_query_key_coalesced(q, q + keyHeads * 128, queryKey + token * keyHeads + keyHead);
    const int headsPerKey = heads / keyHeads;
    for (int i = threadIdx.x; i < headsPerKey; i += blockDim.x) {
        const int head = keyHead * headsPerKey + i;
        const int offset = token * heads + head;
        decay[offset] = delta_decay(a[offset], bias[head], aLog[head]);
        beta[offset] = sigmoid(b[offset]);
    }
}

// Fused causal conv + L2-norm Q/K + Q.K dot + decay/beta gates for short decode/verify batches.
// Eliminates 30 kernel launches and 30 Q/K HBM round-trips per forward pass with bit-exact FP64/FP32 math.
template<int Tokens, bool PairSplit>
static __device__ __forceinline__ void delta_conv_qk_gates(
        const float* __restrict__ qkv, float* __restrict__ history0, float* __restrict__ history1,
        const int* __restrict__ bankFlag, const float* __restrict__ weights, float* __restrict__ convOut,
        float* __restrict__ queryKey, const float* __restrict__ a, const float* __restrict__ b,
        const float* __restrict__ aLog, const float* __restrict__ bias, float* __restrict__ decay,
        float* __restrict__ beta, int keyHeads, int heads, int rows) {
    const int col = threadIdx.x;
    const int blk = blockIdx.x;
    const int bank = PairSplit ? *bankFlag : 0;
    float* histSrc = PairSplit ? (bank ? history1 : history0) : history0;
    float* histDst = PairSplit ? (bank ? history0 : history1) : history0;

    if (blk >= keyHeads) {
        const int channel = (2 * keyHeads + (blk - keyHeads)) * 128 + col;
        float* tailSrc = histSrc + channel * 3;
        const float* filter = weights + channel * 4;
        float input[3 + Tokens];
        #pragma unroll
        for (int i = 0; i < 3; ++i) input[i] = tailSrc[i];
        #pragma unroll
        for (int token = 0; token < Tokens; ++token) input[token + 3] = qkv[token * rows + channel];
        #pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            float sum = input[token + 3] * filter[3];
            #pragma unroll
            for (int i = 0; i < 3; ++i) sum += input[token + i] * filter[i];
            convOut[token * rows + channel] = sum * sigmoid(sum);
        }
        if (PairSplit) {
            float* tailDst = histDst + channel * 3;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                tailSrc[i] = input[1 + i];
                tailDst[i] = input[2 + i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 3; ++i) tailSrc[i] = input[Tokens + i];
        }
        return;
    }

    const int keyHead = blk;
    const int qChan = keyHead * 128 + col;
    const int kChan = (keyHeads + keyHead) * 128 + col;
    float qConv[Tokens], kConv[Tokens];
    {
        float* tailSrc = histSrc + qChan * 3;
        const float* filter = weights + qChan * 4;
        float input[3 + Tokens];
        #pragma unroll
        for (int i = 0; i < 3; ++i) input[i] = tailSrc[i];
        #pragma unroll
        for (int token = 0; token < Tokens; ++token) input[token + 3] = qkv[token * rows + qChan];
        #pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            float sum = input[token + 3] * filter[3];
            #pragma unroll
            for (int i = 0; i < 3; ++i) sum += input[token + i] * filter[i];
            qConv[token] = sum * sigmoid(sum);
        }
        if (PairSplit) {
            float* tailDst = histDst + qChan * 3;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                tailSrc[i] = input[1 + i];
                tailDst[i] = input[2 + i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 3; ++i) tailSrc[i] = input[Tokens + i];
        }
    }
    {
        float* tailSrc = histSrc + kChan * 3;
        const float* filter = weights + kChan * 4;
        float input[3 + Tokens];
        #pragma unroll
        for (int i = 0; i < 3; ++i) input[i] = tailSrc[i];
        #pragma unroll
        for (int token = 0; token < Tokens; ++token) input[token + 3] = qkv[token * rows + kChan];
        #pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            float sum = input[token + 3] * filter[3];
            #pragma unroll
            for (int i = 0; i < 3; ++i) sum += input[token + i] * filter[i];
            kConv[token] = sum * sigmoid(sum);
        }
        if (PairSplit) {
            float* tailDst = histDst + kChan * 3;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                tailSrc[i] = input[1 + i];
                tailDst[i] = input[2 + i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 3; ++i) tailSrc[i] = input[Tokens + i];
        }
    }

    const int lane = col & 31, warp = col >> 5;
    const int headsPerKey = heads / keyHeads;
    __shared__ double warpQ[Tokens][4], warpK[Tokens][4];
    __shared__ float warpDot[Tokens][4], qScale[Tokens], kScale[Tokens];
    #pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        const float qValue = qConv[token], kValue = kConv[token];
        double qSq = (double)qValue * (double)qValue, kSq = (double)kValue * (double)kValue;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qSq += __shfl_down_sync(0xffffffffu, qSq, off);
            kSq += __shfl_down_sync(0xffffffffu, kSq, off);
        }
        if (lane == 0) {
            warpQ[token][warp] = qSq;
            warpK[token][warp] = kSq;
        }
    }
    __syncthreads();
    if (col < Tokens) {
        const double qTot = (warpQ[col][0] + warpQ[col][1]) + (warpQ[col][2] + warpQ[col][3]);
        const double kTot = (warpK[col][0] + warpK[col][1]) + (warpK[col][2] + warpK[col][3]);
        qScale[col] = (float)((1.0 / sqrt(128.0)) / sqrt(qTot + 1e-6));
        kScale[col] = (float)(1.0 / sqrt(kTot + 1e-6));
    }
    __syncthreads();
    #pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        const float qi = qConv[token] * qScale[token], ki = kConv[token] * kScale[token];
        convOut[token * rows + qChan] = qi;
        convOut[token * rows + kChan] = ki;
        float dot = qi * ki;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) warpDot[token][warp] = dot;
    }
    __syncthreads();
    if (col < Tokens) {
        queryKey[col * keyHeads + keyHead] = ((warpDot[col][0] + warpDot[col][1]) + warpDot[col][2]) + warpDot[col][3];
    }
    #pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        for (int i = col; i < headsPerKey; i += 128) {
            const int head = keyHead * headsPerKey + i;
            const int offset = token * heads + head;
            decay[offset] = delta_decay(a[offset], bias[head], aLog[head]);
            beta[offset] = sigmoid(b[offset]);
        }
    }
}

extern "C" __global__ void eos_delta_conv_qk_gates_one(
        const float* __restrict__ qkv, float* __restrict__ history, const float* __restrict__ weights,
        float* __restrict__ convOut, float* __restrict__ queryKey, const float* __restrict__ a, const float* __restrict__ b,
        const float* __restrict__ aLog, const float* __restrict__ bias, float* __restrict__ decay, float* __restrict__ beta,
        int keyHeads, int heads, int rows) {
    delta_conv_qk_gates<1, false>(qkv, history, nullptr, nullptr, weights, convOut, queryKey,
                                  a, b, aLog, bias, decay, beta, keyHeads, heads, rows);
}

extern "C" __global__ void eos_delta_conv_qk_gates_pair(
        const float* __restrict__ qkv, float* __restrict__ history, const float* __restrict__ weights,
        float* __restrict__ convOut, float* __restrict__ queryKey, const float* __restrict__ a, const float* __restrict__ b,
        const float* __restrict__ aLog, const float* __restrict__ bias, float* __restrict__ decay, float* __restrict__ beta,
        int keyHeads, int heads, int rows) {
    delta_conv_qk_gates<2, false>(qkv, history, nullptr, nullptr, weights, convOut, queryKey,
                                  a, b, aLog, bias, decay, beta, keyHeads, heads, rows);
}

extern "C" __global__ void eos_delta_conv_qk_gates_pair_split(
        const float* __restrict__ qkv, float* __restrict__ history0, float* __restrict__ history1,
        const int* __restrict__ bankFlag, const float* __restrict__ weights,
        float* __restrict__ convOut, float* __restrict__ queryKey, const float* __restrict__ a, const float* __restrict__ b,
        const float* __restrict__ aLog, const float* __restrict__ bias, float* __restrict__ decay, float* __restrict__ beta,
        int keyHeads, int heads, int rows) {
    delta_conv_qk_gates<2, true>(qkv, history0, history1, bankFlag, weights, convOut, queryKey,
                                 a, b, aLog, bias, decay, beta, keyHeads, heads, rows);
}

extern "C" __global__ void eos_delta_conv_qk_gates_triple(
        const float* __restrict__ qkv, float* __restrict__ history, const float* __restrict__ weights,
        float* __restrict__ convOut, float* __restrict__ queryKey, const float* __restrict__ a, const float* __restrict__ b,
        const float* __restrict__ aLog, const float* __restrict__ bias, float* __restrict__ decay, float* __restrict__ beta,
        int keyHeads, int heads, int rows) {
    delta_conv_qk_gates<3, false>(qkv, history, nullptr, nullptr, weights, convOut, queryKey,
                                  a, b, aLog, bias, decay, beta, keyHeads, heads, rows);
}

// Batched single-token-per-sequence DeltaNet conv + QK normalize/dot + decay/beta gates:
// Grid: (keyHeads + heads, batch), Block: 128. Bit-exact with eos_delta_conv_qk_gates_one.
extern "C" __global__ void eos_delta_conv_qk_gates_batch(
        const float* __restrict__ qkv, const unsigned long long* __restrict__ historyPtrs, const float* __restrict__ weights,
        float* __restrict__ convOut, float* __restrict__ queryKey, const float* __restrict__ a, const float* __restrict__ b,
        const float* __restrict__ aLog, const float* __restrict__ bias, float* __restrict__ decay, float* __restrict__ beta,
        int keyHeads, int heads, int rows) {
    const int seq = blockIdx.y;
    float* history = reinterpret_cast<float*>(historyPtrs[seq]);
    delta_conv_qk_gates<1, false>(
        qkv + (size_t)seq * rows, history, nullptr, nullptr, weights,
        convOut + (size_t)seq * rows, queryKey + (size_t)seq * keyHeads,
        a + (size_t)seq * heads, b + (size_t)seq * heads, aLog, bias,
        decay + (size_t)seq * heads, beta + (size_t)seq * heads,
        keyHeads, heads, rows);
}

extern "C" __global__ void eos_delta_gates(const float* a, const float* b, const float* aLog,
                                           const float* bias, float* decay, float* beta, int heads, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * heads) return;
    const int head = i % heads;
    decay[i] = delta_decay(a[i], bias[head], aLog[head]);
    beta[i] = sigmoid(b[i]);
}

static __device__ __forceinline__ float delta_state_load(const float* p) { return *p; }
static __device__ __forceinline__ float delta_state_load(const __half* p) { return __half2float(__ldg(p)); }
static __device__ __forceinline__ void delta_state_store(float* p, float v) { *p = v; }
static __device__ __forceinline__ void delta_state_store(__half* p, float v) { *p = __float2half_rn(v); }

// 2-warp (64-thread) DeltaNet recurrence: warp 0 holds rows 0..63, warp 1 holds rows 64..127.
// The two warps exchange partial sums and the prediction error once per token.
template <typename StateT>
static __device__ __forceinline__ void delta_recurrence_impl(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        StateT* __restrict__ recurrent, float* __restrict__ output,
        int keyHeads, int heads, int rows, int tokens) {
    const int head = blockIdx.x >> 2;
    const int warp = threadIdx.x >> 5; // 0 or 1
    const int lane = threadIdx.x & 31;
    const int col = (blockIdx.x & 3) * 32 + lane;
    const int qHead = head / (heads / keyHeads);
    const int rowBase = warp * 64;
    StateT* matrix = recurrent + (size_t)head * 128 * 128 + rowBase * 128 + col;
    float state[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) state[i] = delta_state_load(matrix + i * 128);

    __shared__ __align__(8) float qShared[128], kShared[128];
    __shared__ float predHalf[32], projHalf[32], errShared[32];
    float* const qStage = qShared + rowBase;
    const volatile float* const vq = qStage;
    float2 qNext;
    float2 kNext;
    float decayNext = 0.0f;
    if (tokens > 0) {
        const float* q = convolved + qHead * 128 + rowBase;
        const float* k = q + keyHeads * 128;
        qNext = reinterpret_cast<const float2*>(q)[lane];
        kNext = reinterpret_cast<const float2*>(k)[lane];
        decayNext = __ldg(decay + head);
    }
    for (int token = 0; token < tokens; ++token) {
        float* const kStage = kShared + rowBase;
        const volatile float* const vk = kStage;

        // Each warp stages and reads only its 64 rows of Q and K.
        reinterpret_cast<float2*>(qStage)[lane] = qNext;
        reinterpret_cast<float2*>(kStage)[lane] = kNext;
        __syncwarp();
        const int weight = token * heads + head;
        const float decayValue = decayNext;
        float value = 0.0f;
        float betaValue = 0.0f;
        float queryKeyValue = 0.0f;
        if (warp == 0) {
            value = __ldg(convolved + token * rows + 2 * keyHeads * 128 + head * 128 + col);
            betaValue = __ldg(beta + weight);
            queryKeyValue = __ldg(queryKey + token * keyHeads + qHead);
        }
        if (token + 1 < tokens) {
            const float* q = convolved + (token + 1) * rows + qHead * 128 + rowBase;
            const float* k = q + keyHeads * 128;
            qNext = reinterpret_cast<const float2*>(q)[lane];
            kNext = reinterpret_cast<const float2*>(k)[lane];
            decayNext = __ldg(decay + (token + 1) * heads + head);
        }
        float pred = 0.0f, proj = 0.0f;
        // The update reuses K after the error exchange. Keep it in registers
        // so the next token can reuse the warp's shared memory directly.
        float key[64];
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            const float s = state[i] * decayValue;
            state[i] = s;
            key[i] = vk[i];
            pred += key[i] * s;
            proj += vq[i] * s;
        }
        if (warp == 1) {
            predHalf[lane] = pred;
            projHalf[lane] = proj;
        }
        __syncthreads();
        float error;
        if (warp == 0) {
            const float prediction = pred + predHalf[lane];
            const float projected = proj + projHalf[lane];
            error = (value - prediction) * betaValue;
            output[weight * 128 + col] = projected + queryKeyValue * error;
            errShared[lane] = error;
        }
        __syncthreads();
        // The next partial-sum barrier orders these reads before reuse of errShared.
        if (warp == 1) error = errShared[lane];
        #pragma unroll
        for (int i = 0; i < 64; ++i) state[i] += key[i] * error;
    }
    #pragma unroll
    for (int i = 0; i < 64; ++i) delta_state_store(matrix + i * 128, state[i]);
}

extern "C" __global__ __launch_bounds__(64) void eos_delta_recurrence(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        float* __restrict__ recurrent, float* __restrict__ output,
        int keyHeads, int heads, int rows, int tokens) {
    delta_recurrence_impl<float>(convolved, queryKey, decay, beta, recurrent, output, keyHeads, heads, rows, tokens);
}

extern "C" __global__ __launch_bounds__(64) void eos_delta_recurrence_fp16(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        __half* __restrict__ recurrent, float* __restrict__ output,
        int keyHeads, int heads, int rows, int tokens) {
    delta_recurrence_impl<__half>(convolved, queryKey, decay, beta, recurrent, output, keyHeads, heads, rows, tokens);
}

// 2-token pair-split DeltaNet recurrence for single-graph zero-copy ping-pong MTP1 verify:
// reads bankFlag to pick src/dst bank, writes t=0 state to src (committed=1)
// and t=1 state directly from registers to dst (committed=2) in ONE shared CUDA graph!
template <typename StateT>
static __device__ __forceinline__ void delta_recurrence_pair_split_impl(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        StateT* __restrict__ recurrent0, StateT* __restrict__ recurrent1, const int* __restrict__ bankFlag,
        float* __restrict__ output, int keyHeads, int heads, int rows) {
    const int head = blockIdx.x >> 2;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = (blockIdx.x & 3) * 32 + lane;
    const int qHead = head / (heads / keyHeads);
    const int rowBase = warp * 64;
    const int matOff = head * 128 * 128 + rowBase * 128 + col;
    const int bank = *bankFlag;
    StateT* matSrc = (bank ? recurrent1 : recurrent0) + matOff;
    StateT* matDst = (bank ? recurrent0 : recurrent1) + matOff;
    float state[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) state[i] = delta_state_load(matSrc + i * 128);

    __shared__ float qShared[128], kShared[128];
    __shared__ float predHalf[32], projHalf[32], errShared[32];
    volatile float* vq = qShared + rowBase;
    volatile float* vk = kShared + rowBase;
    #pragma unroll 1
    for (int token = 0; token < 2; ++token) {
        const float* q = convolved + token * rows + qHead * 128;
        const float* k = q + keyHeads * 128;
        if (warp == 0) {
            reinterpret_cast<float4*>(qShared)[lane] = reinterpret_cast<const float4*>(q)[lane];
        } else {
            reinterpret_cast<float4*>(kShared)[lane] = reinterpret_cast<const float4*>(k)[lane];
        }
        __syncthreads();
        const int weight = token * heads + head;
        const float decayValue = decay[weight];
        float pred = 0.0f, proj = 0.0f;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            const float s = state[i] * decayValue;
            state[i] = s;
            pred += vk[i] * s;
            proj += vq[i] * s;
        }
        if (warp == 1) {
            predHalf[lane] = pred;
            projHalf[lane] = proj;
        }
        __syncthreads();
        float error;
        if (warp == 0) {
            const float prediction = pred + predHalf[lane];
            const float projected = proj + projHalf[lane];
            const float value = convolved[token * rows + 2 * keyHeads * 128 + head * 128 + col];
            error = (value - prediction) * beta[weight];
            output[weight * 128 + col] = projected + queryKey[token * keyHeads + qHead] * error;
            errShared[lane] = error;
        }
        __syncthreads();
        if (warp == 1) error = errShared[lane];
        StateT* dstMat = token == 0 ? matSrc : matDst;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            const float next = state[i] + vk[i] * error;
            state[i] = next;
            delta_state_store(dstMat + i * 128, next);
        }
        if (token == 0) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(64) void eos_delta_recurrence_pair_split(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        float* __restrict__ recurrent0, float* __restrict__ recurrent1, const int* __restrict__ bankFlag,
        float* __restrict__ output, int keyHeads, int heads, int rows) {
    delta_recurrence_pair_split_impl<float>(convolved, queryKey, decay, beta, recurrent0, recurrent1, bankFlag, output, keyHeads, heads, rows);
}

extern "C" __global__ __launch_bounds__(64) void eos_delta_recurrence_pair_split_fp16(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        __half* __restrict__ recurrent0, __half* __restrict__ recurrent1, const int* __restrict__ bankFlag,
        float* __restrict__ output, int keyHeads, int heads, int rows) {
    delta_recurrence_pair_split_impl<__half>(convolved, queryKey, decay, beta, recurrent0, recurrent1, bankFlag, output, keyHeads, heads, rows);
}

// Shadow-bank recurrence for n=2..8 zero-copy verify: reads srcRec untouched, writes final state to dstRec.
template <typename StateT>
static __device__ __forceinline__ void delta_recurrence_shadow_impl(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        const StateT* __restrict__ recurrent0, const StateT* __restrict__ recurrent1, const int* __restrict__ bankFlag,
        float* __restrict__ output, int keyHeads, int heads, int rows, int tokens, StateT* dstBase0, StateT* dstBase1) {
    const int head = blockIdx.x >> 2;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = (blockIdx.x & 3) * 32 + lane;
    const int qHead = head / (heads / keyHeads);
    const int rowBase = warp * 64;
    const int matOff = head * 128 * 128 + rowBase * 128 + col;
    const int bank = *bankFlag;
    const StateT* matSrc = (bank ? recurrent1 : recurrent0) + matOff;
    StateT* matDst = (bank ? dstBase0 : dstBase1) + matOff;
    float state[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) state[i] = delta_state_load(matSrc + i * 128);

    __shared__ float qShared[128], kShared[128];
    __shared__ float predHalf[32], projHalf[32], errShared[32];
    volatile float* vq = qShared + rowBase;
    volatile float* vk = kShared + rowBase;
    for (int token = 0; token < tokens; ++token) {
        const float* q = convolved + token * rows + qHead * 128;
        const float* k = q + keyHeads * 128;
        if (warp == 0) {
            reinterpret_cast<float4*>(qShared)[lane] = reinterpret_cast<const float4*>(q)[lane];
        } else {
            reinterpret_cast<float4*>(kShared)[lane] = reinterpret_cast<const float4*>(k)[lane];
        }
        __syncthreads();
        const int weight = token * heads + head;
        const float decayValue = decay[weight];
        float pred = 0.0f, proj = 0.0f;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            const float s = state[i] * decayValue;
            state[i] = s;
            pred += vk[i] * s;
            proj += vq[i] * s;
        }
        if (warp == 1) {
            predHalf[lane] = pred;
            projHalf[lane] = proj;
        }
        __syncthreads();
        float error;
        if (warp == 0) {
            const float prediction = pred + predHalf[lane];
            const float projected = proj + projHalf[lane];
            const float value = convolved[token * rows + 2 * keyHeads * 128 + head * 128 + col];
            error = (value - prediction) * beta[weight];
            output[weight * 128 + col] = projected + queryKey[token * keyHeads + qHead] * error;
            errShared[lane] = error;
        }
        __syncthreads();
        if (warp == 1) error = errShared[lane];
        #pragma unroll
        for (int i = 0; i < 64; ++i) state[i] += vk[i] * error;
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 64; ++i) delta_state_store(matDst + i * 128, state[i]);
}

extern "C" __global__ __launch_bounds__(64) void eos_delta_recurrence_shadow(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        float* __restrict__ recurrent0, float* __restrict__ recurrent1, const int* __restrict__ bankFlag,
        float* __restrict__ output, int keyHeads, int heads, int rows, int tokens) {
    delta_recurrence_shadow_impl<float>(convolved, queryKey, decay, beta, recurrent0, recurrent1, bankFlag, output, keyHeads, heads, rows, tokens, recurrent0, recurrent1);
}

extern "C" __global__ __launch_bounds__(64) void eos_delta_recurrence_shadow_fp16(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        __half* __restrict__ recurrent0, __half* __restrict__ recurrent1, const int* __restrict__ bankFlag,
        float* __restrict__ output, int keyHeads, int heads, int rows, int tokens) {
    delta_recurrence_shadow_impl<__half>(convolved, queryKey, decay, beta, recurrent0, recurrent1, bankFlag, output, keyHeads, heads, rows, tokens, recurrent0, recurrent1);
}

// Updates active bank's recurrent state in-place along packed node indices (0..committed-1).
template <typename StateT>
static __device__ __forceinline__ void delta_recurrence_bank_path_impl(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        StateT* __restrict__ recurrent0, StateT* __restrict__ recurrent1, const int* __restrict__ bankFlag,
        unsigned long long packedNodes, float* __restrict__ output, int keyHeads, int heads, int rows, int committed) {
    const int head = blockIdx.x >> 2;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = (blockIdx.x & 3) * 32 + lane;
    const int qHead = head / (heads / keyHeads);
    const int rowBase = warp * 64;
    const int matOff = head * 128 * 128 + rowBase * 128 + col;
    StateT* matrix = ((*bankFlag) ? recurrent1 : recurrent0) + matOff;
    float state[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) state[i] = delta_state_load(matrix + i * 128);

    __shared__ float qShared[128], kShared[128];
    __shared__ float predHalf[32], projHalf[32], errShared[32];
    volatile float* vq = qShared + rowBase;
    volatile float* vk = kShared + rowBase;
    for (int step = 0; step < committed; ++step) {
        const int token = (int)((packedNodes >> (step * 8)) & 0xffULL);
        const float* q = convolved + token * rows + qHead * 128;
        const float* k = q + keyHeads * 128;
        if (warp == 0) {
            reinterpret_cast<float4*>(qShared)[lane] = reinterpret_cast<const float4*>(q)[lane];
        } else {
            reinterpret_cast<float4*>(kShared)[lane] = reinterpret_cast<const float4*>(k)[lane];
        }
        __syncthreads();
        const int weight = token * heads + head;
        const float decayValue = decay[weight];
        float pred = 0.0f, proj = 0.0f;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            const float s = state[i] * decayValue;
            state[i] = s;
            pred += vk[i] * s;
            proj += vq[i] * s;
        }
        if (warp == 1) {
            predHalf[lane] = pred;
            projHalf[lane] = proj;
        }
        __syncthreads();
        float error;
        if (warp == 0) {
            const float prediction = pred + predHalf[lane];
            const float projected = proj + projHalf[lane];
            const float value = convolved[token * rows + 2 * keyHeads * 128 + head * 128 + col];
            error = (value - prediction) * beta[weight];
            output[weight * 128 + col] = projected + queryKey[token * keyHeads + qHead] * error;
            errShared[lane] = error;
        }
        __syncthreads();
        if (warp == 1) error = errShared[lane];
        #pragma unroll
        for (int i = 0; i < 64; ++i) state[i] += vk[i] * error;
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 64; ++i) delta_state_store(matrix + i * 128, state[i]);
}

extern "C" __global__ __launch_bounds__(64) void eos_delta_recurrence_bank_path(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        float* __restrict__ recurrent0, float* __restrict__ recurrent1, const int* __restrict__ bankFlag,
        unsigned long long packedNodes, float* __restrict__ output, int keyHeads, int heads, int rows, int committed) {
    delta_recurrence_bank_path_impl<float>(convolved, queryKey, decay, beta, recurrent0, recurrent1, bankFlag, packedNodes, output, keyHeads, heads, rows, committed);
}

extern "C" __global__ __launch_bounds__(64) void eos_delta_recurrence_bank_path_fp16(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        __half* __restrict__ recurrent0, __half* __restrict__ recurrent1, const int* __restrict__ bankFlag,
        unsigned long long packedNodes, float* __restrict__ output, int keyHeads, int heads, int rows, int committed) {
    delta_recurrence_bank_path_impl<__half>(convolved, queryKey, decay, beta, recurrent0, recurrent1, bankFlag, packedNodes, output, keyHeads, heads, rows, committed);
}

// Speculative 1-fork / 2-branch DeltaNet recurrence without touching active bank:
// reads active bank, checkpoints state at forkPos into inactive bank matDst, and reloads at bStart.
template <typename StateT>
static __device__ __forceinline__ void delta_recurrence_tree_impl(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        const StateT* __restrict__ recurrent0, const StateT* __restrict__ recurrent1, const int* __restrict__ bankFlag,
        float* __restrict__ output, int keyHeads, int heads, int rows, int tokens, int forkPos, int bStart,
        StateT* dstBase0, StateT* dstBase1) {
    const int head = blockIdx.x >> 2;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = (blockIdx.x & 3) * 32 + lane;
    const int qHead = head / (heads / keyHeads);
    const int rowBase = warp * 64;
    const int matOff = head * 128 * 128 + rowBase * 128 + col;
    const int bank = *bankFlag;
    const StateT* matSrc = (bank ? recurrent1 : recurrent0) + matOff;
    StateT* matDst = (bank ? dstBase0 : dstBase1) + matOff;
    float state[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) state[i] = delta_state_load(matSrc + i * 128);

    __shared__ float qShared[128], kShared[128];
    __shared__ float predHalf[32], projHalf[32], errShared[32];
    volatile float* vq = qShared + rowBase;
    volatile float* vk = kShared + rowBase;
    for (int token = 0; token < tokens; ++token) {
        if (bStart < tokens && token == bStart) {
            #pragma unroll
            for (int i = 0; i < 64; ++i) state[i] = delta_state_load(matDst + i * 128);
        }
        const float* q = convolved + token * rows + qHead * 128;
        const float* k = q + keyHeads * 128;
        if (warp == 0) {
            reinterpret_cast<float4*>(qShared)[lane] = reinterpret_cast<const float4*>(q)[lane];
        } else {
            reinterpret_cast<float4*>(kShared)[lane] = reinterpret_cast<const float4*>(k)[lane];
        }
        __syncthreads();
        const int weight = token * heads + head;
        const float decayValue = decay[weight];
        float pred = 0.0f, proj = 0.0f;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            const float s = state[i] * decayValue;
            state[i] = s;
            pred += vk[i] * s;
            proj += vq[i] * s;
        }
        if (warp == 1) {
            predHalf[lane] = pred;
            projHalf[lane] = proj;
        }
        __syncthreads();
        float error;
        if (warp == 0) {
            const float prediction = pred + predHalf[lane];
            const float projected = proj + projHalf[lane];
            const float value = convolved[token * rows + 2 * keyHeads * 128 + head * 128 + col];
            error = (value - prediction) * beta[weight];
            output[weight * 128 + col] = projected + queryKey[token * keyHeads + qHead] * error;
            errShared[lane] = error;
        }
        __syncthreads();
        if (warp == 1) error = errShared[lane];
        #pragma unroll
        for (int i = 0; i < 64; ++i) state[i] += vk[i] * error;
        if (bStart < tokens && token == forkPos) {
            #pragma unroll
            for (int i = 0; i < 64; ++i) delta_state_store(matDst + i * 128, state[i]);
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(64) void eos_delta_recurrence_tree(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        float* __restrict__ recurrent0, float* __restrict__ recurrent1, const int* __restrict__ bankFlag,
        float* __restrict__ output, int keyHeads, int heads, int rows, int tokens, int forkPos, int bStart) {
    delta_recurrence_tree_impl<float>(convolved, queryKey, decay, beta, recurrent0, recurrent1, bankFlag, output, keyHeads, heads, rows, tokens, forkPos, bStart, recurrent0, recurrent1);
}

extern "C" __global__ __launch_bounds__(64) void eos_delta_recurrence_tree_fp16(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        __half* __restrict__ recurrent0, __half* __restrict__ recurrent1, const int* __restrict__ bankFlag,
        float* __restrict__ output, int keyHeads, int heads, int rows, int tokens, int forkPos, int bStart) {
    delta_recurrence_tree_impl<__half>(convolved, queryKey, decay, beta, recurrent0, recurrent1, bankFlag, output, keyHeads, heads, rows, tokens, forkPos, bStart, recurrent0, recurrent1);
}

// Batched single-token-per-sequence DeltaNet recurrence:
// Grid: (heads * 4, batch), Block: 64. All sequences execute in parallel, bit-exact with tokens=1.
template <typename StateT>
static __device__ __forceinline__ void delta_recurrence_batch_impl(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        const unsigned long long* __restrict__ recurrentPtrs, float* __restrict__ output,
        int keyHeads, int heads, int rows) {
    const int seq = blockIdx.y;
    const int head = blockIdx.x >> 2;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = (blockIdx.x & 3) * 32 + lane;
    const int qHead = head / (heads / keyHeads);
    const int rowBase = warp * 64;
    StateT* recurrent = reinterpret_cast<StateT*>(recurrentPtrs[seq]);
    StateT* matrix = recurrent + (size_t)head * 128 * 128 + rowBase * 128 + col;
    float state[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) state[i] = delta_state_load(matrix + i * 128);

    __shared__ float qShared[128], kShared[128];
    __shared__ float predHalf[32], projHalf[32], errShared[32];
    volatile float* vq = qShared + rowBase;
    volatile float* vk = kShared + rowBase;
    const float* q = convolved + (size_t)seq * rows + qHead * 128;
    const float* k = q + keyHeads * 128;
    if (warp == 0) {
        reinterpret_cast<float4*>(qShared)[lane] = reinterpret_cast<const float4*>(q)[lane];
    } else {
        reinterpret_cast<float4*>(kShared)[lane] = reinterpret_cast<const float4*>(k)[lane];
    }
    __syncthreads();
    const int weight = seq * heads + head;
    const float decayValue = decay[weight];
    float pred = 0.0f, proj = 0.0f;
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        const float s = state[i] * decayValue;
        state[i] = s;
        pred += vk[i] * s;
        proj += vq[i] * s;
    }
    if (warp == 1) {
        predHalf[lane] = pred;
        projHalf[lane] = proj;
    }
    __syncthreads();
    float error;
    if (warp == 0) {
        const float prediction = pred + predHalf[lane];
        const float projected = proj + projHalf[lane];
        const float value = convolved[(size_t)seq * rows + 2 * keyHeads * 128 + head * 128 + col];
        error = (value - prediction) * beta[weight];
        output[(size_t)weight * 128 + col] = projected + queryKey[seq * keyHeads + qHead] * error;
        errShared[lane] = error;
    }
    __syncthreads();
    if (warp == 1) error = errShared[lane];
    #pragma unroll
    for (int i = 0; i < 64; ++i) delta_state_store(matrix + i * 128, state[i] + vk[i] * error);
}

extern "C" __global__ __launch_bounds__(64) void eos_delta_recurrence_batch(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        const unsigned long long* __restrict__ recurrentPtrs, float* __restrict__ output,
        int keyHeads, int heads, int rows) {
    delta_recurrence_batch_impl<float>(convolved, queryKey, decay, beta, recurrentPtrs, output, keyHeads, heads, rows);
}

extern "C" __global__ __launch_bounds__(64) void eos_delta_recurrence_batch_fp16(
        const float* __restrict__ convolved, const float* __restrict__ queryKey,
        const float* __restrict__ decay, const float* __restrict__ beta,
        const unsigned long long* __restrict__ recurrentPtrs, float* __restrict__ output,
        int keyHeads, int heads, int rows) {
    delta_recurrence_batch_impl<__half>(convolved, queryKey, decay, beta, recurrentPtrs, output, keyHeads, heads, rows);
}

// Fused DeltaNet output RMSNorm + gate + group-64 int8 quantization:
// eliminates 30 eos_delta_quantize launches and 30 HBM round-trips of d.gated per forward pass!
extern "C" __global__ void eos_delta_output_gate(float* __restrict__ output, const float* __restrict__ z,
                                                 const float* __restrict__ norm, signed char* __restrict__ quantized,
                                                 float* __restrict__ scales, float epsilon, int silu, int heads) {
    const int offset = (blockIdx.y * heads + blockIdx.x) * 128;
    const int col = threadIdx.x;
    const int lane = col & 31, warp = col >> 5;
    const float x = output[offset + col];
    float sq = x * x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    __shared__ float partial[4], inverse;
    if (lane == 0) partial[warp] = sq;
    __syncthreads();
    if (col == 0) {
        const double total = (double)partial[0] + (double)partial[1] + (double)partial[2] + (double)partial[3];
        inverse = (float)(1.0 / sqrt(total / 128.0 + (double)epsilon));
    }
    __syncthreads();
    const float zValue = z[offset + col];
    float gate = sigmoid(zValue);
    if (silu) gate *= zValue;
    const float val = ((x * inverse) * norm[col]) * gate;
    if (quantized) {
        // Warps 0+1 = first 64-element group, warps 2+3 = second 64-element group.
        float largest = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, off));
        if (lane == 0) partial[warp] = largest;
        __syncthreads();
        const int half = warp >> 1; // 0 or 1
        const float groupMax = fmaxf(partial[half * 2], partial[half * 2 + 1]);
        const float scale = __fdiv_rn(groupMax, 127.0f);
        if ((col & 63) == 0) scales[(offset >> 6) + half] = scale;
        signed char code = 0;
        if (scale != 0.0f) {
            code = activation_code(val, __fdiv_rn(1.0f, scale));
        }
        quantized[offset + col] = code;
    } else {
        output[offset + col] = val;
    }
}

#include "recurrent_moe_prefill_ops.cuh"
#include "recurrent_moe_sparse_kv.cuh"
#include "recurrent_moe_shared_expert.cuh"
#include "recurrent_moe_router.cuh"
#include "recurrent_moe_decode_ple.cuh"
#include "recurrent_moe_vocab_greedy.cuh"
#include "recurrent_moe_draft_work.cuh"
#include "recurrent_moe_lora.cuh"

extern "C" __global__ void eos_rmoe_mtp_add_embedding(float* streams, const float* embedding, int hidden, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) streams[blockIdx.y * width + i] += embedding[blockIdx.y * hidden + i % hidden];
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Full-block RecurrentMoE up projection and residual mix. Each warp handles
// 16 hidden columns and eight tokens across all four streams. The gate
// values stay in registers, avoiding a 32 MiB write and read per mix.
extern "C" __global__ __launch_bounds__(256, 3) void eos_rmoe_residual_warp4(const unsigned char* __restrict__ packed,
        const signed char* __restrict__ input, const float* __restrict__ inputScales, const float* __restrict__ normed, float* __restrict__ mixed) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int firstCol = blockIdx.x * 16, firstToken = blockIdx.y * 64;
    const int groups = 4;
    const int rowWords = 32;
    const int colWords = 64;
    const unsigned int* packedU32 = reinterpret_cast<const unsigned int*>(packed);
    const float* scales = reinterpret_cast<const float*>(packed + (size_t)8192 * (256 / 2));
    const int* inputI32 = reinterpret_cast<const int*>(input);

    __shared__ __align__(16) int wSmem[64][20];
    __shared__ __align__(16) int xSmem[64][20];
    __shared__ float wsSmem[64];
    __shared__ float isSmem[64];

    float acc[4][4] = {};
    const int tBase = warp * 8;
    const int laneRow = lane >> 2;
    const int laneCol = lane & 3;

    for (int group = 0; group < groups; ++group) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 256 + tid;
            const int r = idx >> 3;
            const int w = idx & 7;
            const int row = (r >> 4) * 2048 + blockIdx.x * 16 + (r & 15);
            const unsigned int word = __ldg(packedU32 + (size_t)row * rowWords + group * 8 + w);
            wSmem[r][w * 2] = signed_q4x4(word);
            wSmem[r][w * 2 + 1] = signed_q4x4(word >> 16);
        }
        {
            const int t = tid >> 2;
            const int c = (tid & 3) * 4;
            const int token = firstToken + t;
            const int4 vx = __ldg(reinterpret_cast<const int4*>(inputI32 + (size_t)token * colWords + group * 16 + c));
            *reinterpret_cast<int4*>(&xSmem[t][c]) = vx;
        }
        if (tid < 64) {
            const int r = tid;
            const int row = (r >> 4) * 2048 + blockIdx.x * 16 + (r & 15);
            wsSmem[tid] = __ldg(scales + (size_t)row * groups + group);
        } else if (tid < 128) {
            const int t = firstToken + (tid - 64);
            isSmem[tid - 64] = __ldg(inputScales + (size_t)t * groups + group);
        }
        __syncthreads();

        int d[4][4] = {};
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int kOff0 = part * 8 + laneCol;
            const int kOff1 = kOff0 + 4;
            #pragma unroll
            for (int stream = 0; stream < 4; ++stream) {
                const int rBase = stream * 16;
                const int a0 = wSmem[rBase + laneRow][kOff0];
                const int a1 = wSmem[rBase + 8 + laneRow][kOff0];
                const int a2 = wSmem[rBase + laneRow][kOff1];
                const int a3 = wSmem[rBase + 8 + laneRow][kOff1];
                const int b0 = xSmem[tBase + laneRow][kOff0];
                const int b1 = xSmem[tBase + laneRow][kOff1];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(d[stream][0]), "+r"(d[stream][1]), "+r"(d[stream][2]), "+r"(d[stream][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        const float is0 = isSmem[tBase + laneCol * 2];
        const float is1 = isSmem[tBase + laneCol * 2 + 1];
        #pragma unroll
        for (int stream = 0; stream < 4; ++stream) {
            const int rBase = stream * 16;
            const float ws0 = wsSmem[rBase + laneRow];
            const float ws1 = wsSmem[rBase + 8 + laneRow];
            acc[stream][0] = __fmaf_rn((float)d[stream][0], ws0 * is0, acc[stream][0]);
            acc[stream][1] = __fmaf_rn((float)d[stream][1], ws0 * is1, acc[stream][1]);
            acc[stream][2] = __fmaf_rn((float)d[stream][2], ws1 * is0, acc[stream][2]);
            acc[stream][3] = __fmaf_rn((float)d[stream][3], ws1 * is1, acc[stream][3]);
        }
        if (group + 1 < groups) __syncthreads();
    }

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int rowOff = laneRow + ((sub >> 1) & 1) * 8;
        const int tokOff = laneCol * 2 + (sub & 1);
        const int column = firstCol + rowOff;
        const int token = firstToken + tBase + tokOff;
        float sum = 0.0f;
        #pragma unroll
        for (int stream = 0; stream < 4; ++stream) {
            const int index = (token * 4 + stream) * 2048 + column;
            sum += sigmoid(acc[stream][sub]) * normed[index];
        }
        mixed[token * 2048 + column] = sum * 0.25f;
    }
}
#endif
