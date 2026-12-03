#include <metal_stdlib>
using namespace metal;

// Row-wise launch ABI. One thread normalizes one contiguous row.
kernel void eos_layernorm(device const float *x [[buffer(0)]],
                          device float *out [[buffer(1)]],
                          constant uint &rows [[buffer(2)]],
                          constant uint &cols [[buffer(3)]],
                          uint row [[thread_position_in_grid]]) {
    if (row >= rows || cols == 0) return;
    size_t base = size_t(row) * cols;
    float mean = 0.0f;
    for (uint c = 0; c < cols; ++c) mean += x[base + c];
    mean /= float(cols);
    float variance = 0.0f;
    for (uint c = 0; c < cols; ++c) {
        float delta = x[base + c] - mean;
        variance += delta * delta;
    }
    float inv = rsqrt(variance / float(cols) + 1e-5f);
    for (uint c = 0; c < cols; ++c) out[base + c] = (x[base + c] - mean) * inv;
}

kernel void eos_rmsnorm(device const float *x [[buffer(0)]],
                        device float *out [[buffer(1)]],
                        constant uint &rows [[buffer(2)]],
                        constant uint &cols [[buffer(3)]],
                        uint row [[thread_position_in_grid]]) {
    if (row >= rows || cols == 0) return;
    size_t base = size_t(row) * cols;
    float squares = 0.0f;
    for (uint c = 0; c < cols; ++c) squares += x[base + c] * x[base + c];
    float inv = rsqrt(squares / float(cols) + 1e-5f);
    for (uint c = 0; c < cols; ++c) out[base + c] = x[base + c] * inv;
}

kernel void eos_gelu(device const float *x [[buffer(0)]],
                     device float *out [[buffer(1)]],
                     constant uint &count [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    float v = x[i];
    out[i] = 0.5f * v * (1.0f + tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
}

// Dispatch one sequence at a time. Row is the position within that sequence.
kernel void eos_rope(device const float *x [[buffer(0)]],
                     device float *out [[buffer(1)]],
                     constant uint &rows [[buffer(2)]],
                     constant uint &cols [[buffer(3)]],
                     uint row [[thread_position_in_grid]]) {
    if (row >= rows) return;
    size_t base = size_t(row) * cols;
    for (uint pair = 0; pair < cols / 2; ++pair) {
        uint c = 2 * pair;
        float angle = float(row) * pow(10000.0f, -float(c) / float(cols));
        float s = sin(angle), k = cos(angle);
        float even = x[base + c], odd = x[base + c + 1];
        out[base + c] = even * k - odd * s;
        out[base + c + 1] = even * s + odd * k;
    }
    if (cols % 2) out[base + cols - 1] = x[base + cols - 1];
}

// GEMV uses backend.MatVecQ8/Q4 row-major packing and per-row group scales.
// dims contains three uint32 values: rows, cols, and positive group size.
struct GemvDims { uint rows, cols, groupSize; };

inline int quant_value(device const char *weights, uint col) {
    return int(weights[col]);
}

inline int quant_value(device const uchar *weights, uint col) {
    uchar packed = weights[col / 2];
    return int(col % 2 == 0 ? packed & 15 : packed >> 4) - 8;
}

template<typename T>
inline float gemv_row(device const T *weights, device const float *scales,
                      device const float *x, constant GemvDims &dims, uint row) {
    uint groups = dims.cols / dims.groupSize + uint(dims.cols % dims.groupSize != 0);
    scales += size_t(row) * groups;
    float sum = 0.0f;
    for (uint g = 0; g < groups; ++g) {
        uint first = g * dims.groupSize;
        uint end = first + min(dims.groupSize, dims.cols - first);
        float dotProduct = 0.0f;
        for (uint c = first; c < end; ++c) dotProduct += float(quant_value(weights, c)) * x[c];
        sum += dotProduct * scales[g];
    }
    return sum;
}

kernel void eos_q8_gemv(device const char *weights [[buffer(0)]],
                        device const float *scales [[buffer(1)]],
                        device const float *x [[buffer(2)]],
                        device float *out [[buffer(3)]],
                        constant GemvDims &dims [[buffer(4)]],
                        uint row [[thread_position_in_grid]]) {
    if (row >= dims.rows || !dims.groupSize) return;
    out[row] = gemv_row(weights + size_t(row) * dims.cols, scales, x, dims, row);
}

kernel void eos_q4_gemv(device const uchar *weights [[buffer(0)]],
                        device const float *scales [[buffer(1)]],
                        device const float *x [[buffer(2)]],
                        device float *out [[buffer(3)]],
                        constant GemvDims &dims [[buffer(4)]],
                        uint row [[thread_position_in_grid]]) {
    if (row >= dims.rows || !dims.groupSize) return;
    uint stride = dims.cols / 2 + dims.cols % 2;
    out[row] = gemv_row(weights + size_t(row) * stride, scales, x, dims, row);
}
