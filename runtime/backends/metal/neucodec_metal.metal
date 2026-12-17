#include <metal_stdlib>
using namespace metal;

// Valid convolution over [inputLength, inChannels], weights [kernel, in, out].
kernel void neucodec_conv1d(device const float *input [[buffer(0)]],
                            device const float *weights [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device float *output [[buffer(3)]],
                            constant uint &inputLength [[buffer(4)]],
                            constant uint &inChannels [[buffer(5)]],
                            constant uint &outChannels [[buffer(6)]],
                            constant uint &kernelSize [[buffer(7)]],
                            uint tid [[thread_position_in_grid]]) {
    uint outLength = inputLength >= kernelSize ? inputLength - kernelSize + 1 : 0;
    uint pos = tid / outChannels, oc = tid % outChannels;
    if (pos >= outLength || outChannels == 0) return;
    float sum = bias[oc];
    for (uint k = 0; k < kernelSize; ++k)
        for (uint ic = 0; ic < inChannels; ++ic)
            sum += input[size_t(pos + k) * inChannels + ic] * weights[(size_t(k) * inChannels + ic) * outChannels + oc];
    output[size_t(pos) * outChannels + oc] = sum;
}

// Snake activation: x + sin(alpha*x)^2 / alpha.
kernel void neucodec_snake_act(device const float *x [[buffer(0)]],
                               device const float *alpha [[buffer(1)]],
                               device float *out [[buffer(2)]],
                               constant uint &count [[buffer(3)]],
                               constant uint &channels [[buffer(4)]],
                               uint i [[thread_position_in_grid]]) {
    if (i >= count || channels == 0) return;
    float a = alpha[i % channels];
    out[i] = a == 0.0f ? x[i] : x[i] + sin(a * x[i]) * sin(a * x[i]) / a;
}

// Add inverse-FFT frames with a Hann window into an overlap-add waveform.
kernel void neucodec_istft_overlap_add(device const float *frames [[buffer(0)]],
                                       device float *output [[buffer(1)]],
                                       device const float *window [[buffer(2)]],
                                       constant uint &frameSize [[buffer(3)]],
                                       constant uint &hop [[buffer(4)]],
                                       constant uint &frameCount [[buffer(5)]],
                                       uint tid [[thread_position_in_grid]]) {
    uint total = frameCount == 0 ? 0 : (frameCount - 1) * hop + frameSize;
    if (tid >= total || hop == 0) return;
    uint first = tid >= frameSize ? (tid - frameSize) / hop + 1 : 0;
    uint last = min(frameCount, tid / hop + 1);
    float sum = 0.0f;
    for (uint f = first; f < last; ++f) {
        uint offset = tid - f * hop;
        if (offset < frameSize) sum += frames[size_t(f) * frameSize + offset] * window[offset];
    }
    output[tid] += sum;
}
}
