#include <cuda_fp16.h>
#include "mistral_state.cuh"

// One warp per row. Dense and packed formats keep the original activation
// precision. Inputs for grouped matrices are independent (MLA heads).
__device__ __forceinline__ float e2m1(int n) {
    int e = (n >> 1) & 3;
    float a = e ? (1.0f + (n & 1)*.5f) * (1 << (e-1)) : (n & 1)*.5f;
    return n & 8 ? -a : a;
}
__device__ __forceinline__ float block_scale(unsigned s, int format) {
    if (format == 3) {
        if (s >= 127) return __uint_as_float(0x7fc00000u);
        unsigned e = s >> 3;
        return e ? (1.f + (s & 7)*.125f)*__uint_as_float((e+120)<<23) : (s & 7)*0.001953125f;
    }
    if (s == 255) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(s ? s << 23 : 0x00400000u);
}
extern "C" __global__ void eos_mistral_matvec(const unsigned char *w, const float *x, float *y,
        int format, int rows, int cols, int groups, float multiplier) {
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + threadIdx.x / 32;
    if (r >= rows) return;
    int row = blockIdx.y * rows + r;
    x += blockIdx.y * cols;
    float sum = 0;
    if (format < 3) {
        for (int c = lane; c < cols; c += 32) {
            int i = row * cols + c;
            float a;
            if (format == 0) a = reinterpret_cast<const float *>(w)[i];
            else if (format == 1) a = __uint_as_float(unsigned(reinterpret_cast<const unsigned short *>(w)[i]) << 16);
            else a = __half2float(reinterpret_cast<const __half *>(w)[i]);
            sum = fmaf(a, x[c], sum);
        }
    } else {
        int stride = (cols+1)/2, shift = format == 3 ? 4 : 5;
        const unsigned char *codes = w + row * stride;
        const unsigned char *scales = w + groups*rows*stride + row*(1+((cols-1)>>shift));
        for (int c = 2*lane; c < cols; c += 64) {
            int pair = codes[c/2];
            float s = block_scale(scales[c>>shift], format);
            sum = fmaf(e2m1(pair & 15)*s*multiplier, x[c], sum);
            if (c+1 < cols) sum = fmaf(e2m1(pair >> 4)*s*multiplier, x[c+1], sum);
        }
    }
    for (int i=16; i; i/=2) sum += __shfl_down_sync(0xffffffff, sum, i);
    if (!lane) y[row] = sum;
}
