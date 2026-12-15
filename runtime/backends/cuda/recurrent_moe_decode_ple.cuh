extern "C" __global__ void eos_rmoe_decode_ple_norm(float* keys, const float* streams, float* queries,
        const float* keyNorm, const float* queryNorm, int hidden, int streamCount, float eps) {
    const bool query = blockIdx.x >= streamCount;
    const int start = (blockIdx.x % streamCount) * hidden;
    const int offset = blockIdx.y * streamCount * hidden + start;
    const float* source = (query ? streams : keys) + offset;
    float* target = (query ? queries : keys) + offset;
    const float* weights = (query ? queryNorm : keyNorm) + start;
    const float scale = residual_rms_scale(source, hidden, eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) target[i] = (source[i] * scale) * weights[i];
}

// After the token-local dot, the key workspace can hold the normalized gate
// vectors that the causal convolution will read across the prompt block.
extern "C" __global__ void eos_rmoe_prefill_ple_gate(float* streams, float* keys, const float* queries,
        const float* value, const float* norm, int hidden, float invSqrt, float eps, int avx) {
    const int start = blockIdx.x * hidden;
    const int offset = blockIdx.y * gridDim.x * hidden + start;
    __shared__ float coefficient;
    if (threadIdx.x < 8) {
        const float dot = recurrentMoE_dot(keys + offset, queries + offset, hidden, threadIdx.x, avx, 0xffu);
        if (threadIdx.x == 0) {
            const float score = dot * invSqrt;
            const float gate = score == 0 ? 0 : (float)copysign(sqrt(fmax(1e-6, fabs((double)score))), (double)score);
            coefficient = sigmoid(gate);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = value[blockIdx.y * hidden + i] * coefficient;
        streams[offset + i] += v;
        keys[offset + i] = v;
    }
    __syncthreads();
    const float scale = residual_rms_scale(keys + offset, hidden, eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) keys[offset + i] = (keys[offset + i] * scale) * norm[start + i];
}

extern "C" __global__ void eos_rmoe_prefill_ple_conv(float* streams, const float* gated,
        const float* weights, const float* history, int width, int ngram, int kernel) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const int token = blockIdx.y, historyWidth = (kernel - 1) * ngram;
    const float* filter = weights + col * kernel;
    float sum = 0;
    for (int j = 0; j < kernel - 1; ++j) {
        const int previous = token - historyWidth + j * ngram;
        const float v = previous >= 0 ? gated[previous * width + col] : history[col * historyWidth + previous + historyWidth];
        sum += v * filter[j];
    }
    const int dst = token * width + col;
    sum += gated[dst] * filter[kernel - 1];
    streams[dst] += sum * sigmoid(sum);
}

extern "C" __global__ void eos_rmoe_prefill_ple_history(const float* gated, float* history,
        int width, int historyWidth, int tokens) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    float* tail = history + col * historyWidth;
    for (int j = 0; j < historyWidth; ++j) {
        const int previous = tokens - historyWidth + j;
        tail[j] = previous >= 0 ? gated[previous * width + col] : tail[previous + historyWidth];
    }
}

extern "C" __global__ void eos_rmoe_prefill_ple_conv_tree(float* streams, const float* gated,
        const float* weights, const float* history, unsigned long long treeParents, int width, int ngram, int kernel) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const int token = blockIdx.y, historyWidth = (kernel - 1) * ngram;
    const float* filter = weights + col * kernel;
    float sum = 0;
    for (int j = 0; j < kernel - 1; ++j) {
        const int steps = historyWidth - j * ngram;
        int cur = token;
        int histBack = 0;
        for (int s = 0; s < steps; ++s) {
            if (cur >= 0) {
                cur = (int)((treeParents >> (cur * 8)) & 0xffULL) - 1;
            } else {
                histBack++;
            }
        }
        const float v = cur >= 0 ? gated[cur * width + col] : history[col * historyWidth + (historyWidth - 1 - histBack)];
        sum += v * filter[j];
    }
    const int dst = token * width + col;
    sum += gated[dst] * filter[kernel - 1];
    streams[dst] += sum * sigmoid(sum);
}

extern "C" __global__ void eos_rmoe_prefill_ple_history_path(const float* gated, float* history,
        unsigned long long packedNodes, int width, int historyWidth, int committed) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    float* tail = history + col * historyWidth;
    for (int j = 0; j < historyWidth; ++j) {
        const int previous = committed - historyWidth + j;
        if (previous >= 0) {
            const int node = (int)((packedNodes >> (previous * 8)) & 0xffULL);
            tail[j] = gated[node * width + col];
        } else {
            tail[j] = tail[previous + historyWidth];
        }
    }
}

extern "C" __global__ void eos_rmoe_decode_ple_update(float* streams, const float* keys, const float* queries,
        const float* value, float* gated, const float* norm, const float* conv, float* history,
        int hidden, int ngram, int kernel, float invSqrt, float eps, int avx) {
    const int start = blockIdx.x * hidden;
    __shared__ float coefficient;
    if (threadIdx.x < 8) {
        const float dot = recurrentMoE_dot(keys + start, queries + start, hidden, threadIdx.x, avx, 0xffu);
        if (threadIdx.x == 0) {
            const float score = dot * invSqrt;
            const float gate = score == 0 ? 0 : (float)copysign(sqrt(fmax(1e-6, fabs((double)score))), (double)score);
            coefficient = sigmoid(gate);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = value[i] * coefficient;
        streams[start + i] += v;
        gated[start + i] = v;
    }
    __syncthreads();
    const float scale = residual_rms_scale(gated + start, hidden, eps);
    const int historyWidth = (kernel - 1) * ngram;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const int row = start + i;
        const float current = (gated[row] * scale) * norm[row];
        const float* weights = conv + row * kernel;
        float* tail = historyWidth ? history + row * historyWidth : nullptr;
        float sum = 0;
        for (int j = 0; j < kernel - 1; ++j) sum += tail[j * ngram] * weights[j];
        sum += current * weights[kernel - 1];
        streams[row] += sum * sigmoid(sum);
        for (int j = 1; j < historyWidth; ++j) tail[j - 1] = tail[j];
        if (historyWidth) tail[historyWidth - 1] = current;
    }
}

extern "C" __global__ void eos_rmoe_batch_ple_update(float* streams, const float* keys, const float* queries,
        const float* value, float* gated, const float* norm, const float* conv,
        const unsigned long long* historyPtrs,
        int hidden, int ngram, int kernel, float invSqrt, float eps, int avx) {
    const int seq = blockIdx.y;
    const int width = gridDim.x * hidden;
    const int start = blockIdx.x * hidden;
    float* seqStreams = streams + (size_t)seq * width;
    const float* seqKeys = keys + (size_t)seq * width;
    const float* seqQueries = queries + (size_t)seq * width;
    const float* seqValue = value + (size_t)seq * hidden;
    float* seqGated = gated + (size_t)seq * width;
    float* history = reinterpret_cast<float*>(historyPtrs[seq]);
    __shared__ float coefficient;
    if (threadIdx.x < 8) {
        const float dot = recurrentMoE_dot(seqKeys + start, seqQueries + start, hidden, threadIdx.x, avx, 0xffu);
        if (threadIdx.x == 0) {
            const float score = dot * invSqrt;
            const float gate = score == 0 ? 0 : (float)copysign(sqrt(fmax(1e-6, fabs((double)score))), (double)score);
            coefficient = sigmoid(gate);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = seqValue[i] * coefficient;
        seqStreams[start + i] += v;
        seqGated[start + i] = v;
    }
    __syncthreads();
    const float scale = residual_rms_scale(seqGated + start, hidden, eps);
    const int historyWidth = (kernel - 1) * ngram;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const int row = start + i;
        const float current = (seqGated[row] * scale) * norm[row];
        const float* weights = conv + row * kernel;
        float* tail = historyWidth ? history + row * historyWidth : nullptr;
        float sum = 0;
        for (int j = 0; j < kernel - 1; ++j) sum += tail[j * ngram] * weights[j];
        sum += current * weights[kernel - 1];
        seqStreams[row] += sum * sigmoid(sum);
        for (int j = 1; j < historyWidth; ++j) tail[j - 1] = tail[j];
        if (historyWidth) tail[historyWidth - 1] = current;
    }
}
