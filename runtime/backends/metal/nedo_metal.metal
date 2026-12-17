#include <metal_stdlib>
using namespace metal;

// One thread computes the RMS normalization factor for a contiguous vector.
kernel void nedo_rms_reduce(device const float *x [[buffer(0)]],
                            device float *rms [[buffer(1)]],
                            constant uint &count [[buffer(2)]],
                            constant float &epsilon [[buffer(3)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid != 0 || count == 0) return;
    float sum = 0.0f;
    for (uint i = 0; i < count; ++i) sum += x[i] * x[i];
    rms[0] = sqrt(sum / float(count)) + epsilon;
}

// CSR row aggregation; one thread computes one row/feature pair.
kernel void nedo_csr_aggregate(device const float *values [[buffer(0)]],
                               device const uint *rowPtr [[buffer(1)]],
                               device const uint *colIdx [[buffer(2)]],
                               device float *out [[buffer(3)]],
                               constant uint &rows [[buffer(4)]],
                               constant uint &width [[buffer(5)]],
                               uint tid [[thread_position_in_grid]]) {
    uint row = tid / width, col = tid % width;
    if (row >= rows || width == 0) return;
    uint first = rowPtr[row], end = rowPtr[row + 1];
    float sum = 0.0f;
    for (uint e = first; e < end; ++e) sum += values[size_t(colIdx[e]) * width + col];
    out[size_t(row) * width + col] = end > first ? sum / float(end - first) : 0.0f;
}

// ReLU elementwise activation.
kernel void nedo_mlp_relu(device const float *x [[buffer(0)]],
                          device float *out [[buffer(1)]],
                          constant uint &count [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    if (i < count) out[i] = max(x[i], 0.0f);
}

// Scale an elementwise direction tensor.
kernel void nedo_direction_scale(device const float *direction [[buffer(0)]],
                                 device float *out [[buffer(1)]],
                                 constant uint &count [[buffer(2)]],
                                 constant float &scale [[buffer(3)]],
                                 uint i [[thread_position_in_grid]]) {
    if (i < count) out[i] = direction[i] * scale;
}
}
