//go:build linux && (amd64 || arm64)

package museglimmer

// The attention and output projections keep BF16 activations. Each 128-thread
// block produces 64 rows by 16 tokens. NVFP4 groups contain exactly 16 columns.
const glimmerW4A16Source = `
__device__ __forceinline__ unsigned int glimmer_bf16_pair(float lo, float hi) {
    unsigned int v;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(hi), "f"(lo));
    return v;
}

extern "C" __global__ __launch_bounds__(128) void glimmer_nvfp4_gemm_a16(
    const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
    float globalScale, const float* __restrict__ x, float* __restrict__ out,
    int rows, int cols, int batch) {
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 64 + (threadIdx.x >> 5) * 16 + lane / 4;
    const int token0 = blockIdx.y * 16;
    const int pair = (lane & 3) * 2;

    float acc[2][4] = {};
    for (int k0 = 0; k0 < cols; k0 += 16) {
        // Each lane holds two K pairs for each of rows r and r+8.
        unsigned int a[4] = {};
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            const int row = row0 + i * 8;
            if (row < rows) {
                const float s = glimmer_decode_ue4m3(scales[(size_t)row * (cols / 16) + k0 / 16]);
                const unsigned char* w = codes + (size_t)row * (cols / 2) + (k0 + pair) / 2;
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    float lo, hi;
                    glimmer_decode_e2m1x2(w[j * 4], lo, hi);
                    a[i + 2 * j] = glimmer_bf16_pair(lo * s, hi * s);
                }
            }
        }
        // B is column-major [K, tokens], stored as contiguous token vectors.
        // Reuse the same A fragment for both halves of the 16-token tile.
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            const int token = token0 + 8 * n + lane / 4;
            unsigned int b[2] = {};
            if (token < batch) {
                const float* v = x + (size_t)token * cols + k0 + pair;
                b[0] = glimmer_bf16_pair(v[0], v[1]);
                b[1] = glimmer_bf16_pair(v[8], v[9]);
            }
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        }
    }
    #pragma unroll
    for (int n = 0; n < 2; n++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int token = token0 + 8 * n + pair + j % 2;
            const int row = row0 + (j / 2) * 8;
            if (row < rows && token < batch)
                out[(size_t)token * rows + row] = acc[n][j] * globalScale;
        }
    }
}
`
