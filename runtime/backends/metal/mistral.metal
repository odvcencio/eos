#include <metal_stdlib>
using namespace metal;

// One SIMD group owns one output row. The host binds all packed weights first,
// followed by scales; activations are always FP32.
kernel void mistral_project(device const uchar* weights [[buffer(0)]],
                            device const float* x [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant uint& rows [[buffer(3)]],
                            constant uint& cols [[buffer(4)]],
                            constant uint& groups [[buffer(5)]],
                            constant uint& format [[buffer(6)]],
                            constant float& multiplier [[buffer(7)]],
                            uint2 gid [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint row = gid.x;
    uint group = gid.y;
    if (row >= rows || group >= groups) return;
    uint bytesPerRow = (cols + 1) / 2;
    uint block = format == 3 ? 16 : 32;
    uint scaleStride = (cols + block - 1) / block;
    uint weightsGroupBytes = rows * bytesPerRow;
    uint scalesGroupBytes = rows * scaleStride;
    device const uchar* w = weights + group * weightsGroupBytes + row * bytesPerRow;
    device const uchar* s = weights + weightsGroupBytes * groups + group * scalesGroupBytes + row * scaleStride;
    float sum = 0.0f;
    for (uint c = lane; c < cols; c += 32) {
        float v = 0.0f;
        if (format <= 2) {
            uint width = format == 0 ? 4 : 2;
            device const uchar* p = weights + (group * rows + row) * cols * width + c * width;
            if (format == 0) v = *((device const float*)p);
            else if (format == 1) v = as_type<float>(uint(*((device const ushort*)p)) << 16) ;
            else v = float(*((device const half*)p));
        } else {
            uchar q = w[c >> 1]; uint n = (c & 1) ? q >> 4 : q & 15;
            int e = (n >> 1) & 3; float a = e == 0 ? float(n & 1) * .5f : (1.f + float(n & 1) * .5f) * float(1 << (e - 1));
            if (n & 8) a = -a;
            uchar sc = s[c / block];
            if (format == 3) {
                if (sc >= 127) a = NAN;
                uint se = sc >> 3, sm = sc & 7;
                float scale = se == 0 ? float(sm) * exp2(-9.f) : (1.f + float(sm)/8.f) * exp2(float(se)-7.f);
                a = (a * scale) * multiplier;
            } else {
                if (sc == 255) a = NAN;
                a *= exp2(float(sc)-127.f);
            }
            v = a;
        }
        sum += v * x[group * cols + c];
    }
    sum = simd_sum(sum);
    if (lane == 0) y[group * rows + row] = sum;
}
