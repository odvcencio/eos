// Multi-LoRA BF16 inference kernels for RecurrentMoE-35B-A3B (restricted Path A:
// 30x DeltaNet linear_attn.out_proj, 10x IndexedAttention self_attn.o_proj,
// 40x SharedExpert mlp.shared_expert.down_proj).
//
// Zero CUDA-graph recapture: slotTables points to a fixed device staging array
// of per-slot descriptor table pointers (0 = pure base slot). All null/rank
// predicates are block-uniform so mixed base+LoRA batches never diverge across
// block barriers.

struct RecurrentMoELoRALayerDesc {
    unsigned long long aPtr; // BF16 A[rank, inDim] row-major (coalesced along inDim)
    unsigned long long bPtr; // BF16 B_T[rank, outDim] transposed (coalesced along outDim)
    float scale;             // alpha / rank
    int rank;                // 1..16 (0 = inactive)
};

static __device__ __forceinline__ float recurrent_moe_lora_bf16(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

static __device__ __forceinline__ void recurrent_moe_lora_reduce_write(float acc, float mult, float* dst) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    __shared__ float warpSum[8];
    if (lane == 0) warpSum[warp] = acc;
    __syncthreads();
    if (tid < 8) {
        float total = warpSum[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffu, total, off);
        }
        if (tid == 0) *dst = total * mult;
    }
}

extern "C" __global__ void eos_rmoe_lora_down_q8(
        const signed char* __restrict__ xQuant,
        const float* __restrict__ xScales,
        const unsigned long long* __restrict__ slotTables,
        float* __restrict__ mid,
        int targetIdx,
        int inDim) {
    const int slot = blockIdx.y;
    const int r = blockIdx.x;
    const unsigned long long tableAddr = slotTables[slot];
    if (tableAddr == 0ull) return;
    const RecurrentMoELoRALayerDesc* table = reinterpret_cast<const RecurrentMoELoRALayerDesc*>(tableAddr);
    const RecurrentMoELoRALayerDesc desc = table[targetIdx];
    if (r >= desc.rank || desc.aPtr == 0ull || desc.bPtr == 0ull || desc.scale == 0.0f) return;

    const unsigned short* aRow = reinterpret_cast<const unsigned short*>(desc.aPtr) + (size_t)r * inDim;
    const signed char* xRow = xQuant + (size_t)slot * inDim;
    const float* sRow = xScales + (size_t)slot * (inDim >> 6);
    float acc = 0.0f;
    for (int c = threadIdx.x; c < inDim; c += 256) {
        const float a = recurrent_moe_lora_bf16(__ldg(aRow + c));
        const float x = (float)__ldg(xRow + c) * __ldg(sRow + (c >> 6));
        acc = __fmaf_rn(a, x, acc);
    }
    recurrent_moe_lora_reduce_write(acc, desc.scale, mid + slot * 16 + r);
}

extern "C" __global__ void eos_rmoe_lora_down_f32(
        const float* __restrict__ x,
        const float* __restrict__ tokGate,
        const unsigned long long* __restrict__ slotTables,
        float* __restrict__ mid,
        int targetIdx,
        int inDim) {
    const int slot = blockIdx.y;
    const int r = blockIdx.x;
    const unsigned long long tableAddr = slotTables[slot];
    if (tableAddr == 0ull) return;
    const RecurrentMoELoRALayerDesc* table = reinterpret_cast<const RecurrentMoELoRALayerDesc*>(tableAddr);
    const RecurrentMoELoRALayerDesc desc = table[targetIdx];
    if (r >= desc.rank || desc.aPtr == 0ull || desc.bPtr == 0ull || desc.scale == 0.0f) return;

    const unsigned short* aRow = reinterpret_cast<const unsigned short*>(desc.aPtr) + (size_t)r * inDim;
    const float* xRow = x + (size_t)slot * inDim;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < inDim; c += 256) {
        const float a = recurrent_moe_lora_bf16(__ldg(aRow + c));
        acc = __fmaf_rn(a, __ldg(xRow + c), acc);
    }
    const float gate = tokGate ? __ldg(tokGate + slot) : 1.0f;
    recurrent_moe_lora_reduce_write(acc, desc.scale * gate, mid + slot * 16 + r);
}

extern "C" __global__ void eos_rmoe_lora_up_bf16(
        const float* __restrict__ mid,
        const unsigned long long* __restrict__ slotTables,
        float* __restrict__ output,
        int targetIdx,
        int outDim) {
    const int slot = blockIdx.y;
    const int tid = threadIdx.x;
    const unsigned long long tableAddr = slotTables[slot];
    if (tableAddr == 0ull) return;
    const RecurrentMoELoRALayerDesc* table = reinterpret_cast<const RecurrentMoELoRALayerDesc*>(tableAddr);
    const RecurrentMoELoRALayerDesc desc = table[targetIdx];
    const int rank = desc.rank;
    if (rank <= 0 || desc.aPtr == 0ull || desc.bPtr == 0ull || desc.scale == 0.0f) return;

    __shared__ float shMid[16];
    if (tid < rank) shMid[tid] = mid[slot * 16 + tid];
    __syncthreads();

    const int o = blockIdx.x * 256 + tid;
    if (o >= outDim) return;
    const unsigned short* bT = reinterpret_cast<const unsigned short*>(desc.bPtr);
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        const float b = recurrent_moe_lora_bf16(__ldg(bT + (size_t)r * outDim + o));
        acc = __fmaf_rn(b, shMid[r], acc);
    }
    output[(size_t)slot * outDim + o] += acc;
}
