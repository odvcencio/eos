// Save the inputs that update the recurrent boundary. A rejected draft can
// replay just those updates without recomputing the transformer's 40 layers.
extern "C" __global__ void eos_qwen4_save_draft_delta(const float* raw, const float* convolved,
        const float* queryKey, const float* decay, const float* beta, float* output,
        int matrixWords, int keyWords, int headWords) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < matrixWords) output[i] = raw[i];
    else if (i < 2 * matrixWords) output[i] = convolved[i - matrixWords];
    else if (i < 2 * matrixWords + keyWords) output[i] = queryKey[i - 2 * matrixWords];
    else if (i < 2 * matrixWords + keyWords + headWords) output[i] = decay[i - 2 * matrixWords - keyWords];
    else if (i < 2 * matrixWords + keyWords + 2 * headWords) output[i] = beta[i - 2 * matrixWords - keyWords - headWords];
}

extern "C" __global__ void eos_qwen4_save_draft_ple(const float* gated, float* saved, int words) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) saved[i] = gated[i];
}
