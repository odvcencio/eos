#include <metal_stdlib>
using namespace metal;

inline float nhx_bf16_to_f32(ushort u) {
    return as_type<float>(uint(u) << 16);
}

inline float nhx_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float nhx_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float nhx_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// 1) MLX affine 4-bit embedding row lookup (group_size = 64, U32 packed nibbles, BF16 scales/biases).
kernel void nh_mlx4_embed_lookup(
    device const uint* w        [[buffer(0)]],
    device const ushort* scales [[buffer(1)]],
    device const ushort* biases [[buffer(2)]],
    device const int* tokID     [[buffer(3)]],
    device float* out           [[buffer(4)]],
    constant int& cols          [[buffer(5)]],
    constant int& gs            [[buffer(6)]],
    uint gid                    [[thread_position_in_grid]])
{
    int c = int(gid);
    if (c >= cols) return;
    uint row = uint(tokID[0]);
    int wordsPerRow = cols >> 3;
    int groupsPerRow = cols / gs;
    uint word = w[(ulong)row * uint(wordsPerRow) + uint(c >> 3)];
    uint q = (word >> uint((c & 7) << 2)) & 0xfu;
    int g = c / gs;
    ulong sb = (ulong)row * uint(groupsPerRow) + uint(g);
    float sc = nhx_bf16_to_f32(scales[sb]);
    float bi = nhx_bf16_to_f32(biases[sb]);
    out[c] = fma(float(q), sc, bi);
}

// 2) NemotronH RMSNorm: out = x * rsqrt(mean(x^2) + eps) * w (F32).
kernel void nh_rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant int& n       [[buffer(3)]],
    constant float& eps   [[buffer(4)]],
    uint tid              [[thread_index_in_threadgroup]],
    uint lane             [[thread_index_in_simdgroup]],
    uint sg               [[simdgroup_index_in_threadgroup]],
    uint nthr             [[threads_per_threadgroup]])
{
    threadgroup float sWarp[8];
    threadgroup float sInv;
    float sum = 0.0f;
    for (int i = int(tid); i < n; i += int(nthr)) {
        float v = x[i];
        sum = fma(v, v, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) sWarp[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint nw = nthr >> 5;
        float v = (lane < nw) ? sWarp[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) sInv = rsqrt(v / float(n) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sInv;
    for (int i = int(tid); i < n; i += int(nthr)) {
        out[i] = x[i] * inv * w[i];
    }
}

kernel void nh_res_add_f32(
    device float* dst       [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant int& n         [[buffer(2)]],
    uint gid                [[thread_position_in_grid]])
{
    if (int(gid) < n) dst[gid] += src[gid];
}

// Helper: dot product of one MLX affine 4-bit row with float vector x (1 simdgroup = 32 lanes).
// Assumes group_size = 64 (8 uint32 words per group).
inline float nhx_mlx4_row_dot_gs64(
    device const uint* wRow,
    device const ushort* sRow,
    device const ushort* bRow,
    device const float* x,
    int cols,
    uint lane)
{
    int groups = cols >> 6; // cols / 64
    float acc = 0.0f;
    for (int g = int(lane >> 3); g < groups; g += 4) {
        int wi = g * 8 + int(lane & 7u);
        uint word = wRow[wi];
        int col = wi << 3;
        float sc = nhx_bf16_to_f32(sRow[g]);
        float bi = nhx_bf16_to_f32(bRow[g]);
        float4 x0 = *reinterpret_cast<device const float4*>(x + col);
        float4 x1 = *reinterpret_cast<device const float4*>(x + col + 4);
        float qSum = 0.0f, xSum = 0.0f;
        qSum = fma(float((word >>  0) & 0xfu), x0.x, qSum);
        qSum = fma(float((word >>  4) & 0xfu), x0.y, qSum);
        qSum = fma(float((word >>  8) & 0xfu), x0.z, qSum);
        qSum = fma(float((word >> 12) & 0xfu), x0.w, qSum);
        qSum = fma(float((word >> 16) & 0xfu), x1.x, qSum);
        qSum = fma(float((word >> 20) & 0xfu), x1.y, qSum);
        qSum = fma(float((word >> 24) & 0xfu), x1.z, qSum);
        qSum = fma(float((word >> 28) & 0xfu), x1.w, qSum);
        xSum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        acc = fma(qSum, sc, fma(xSum, bi, acc));
    }
    return simd_sum(acc);
}

// General MLX4 row dot supporting arbitrary group_size divisible by 8.
inline float nhx_mlx4_row_dot_any(
    device const uint* wRow,
    device const ushort* sRow,
    device const ushort* bRow,
    device const float* x,
    int cols,
    int gs,
    uint lane)
{
    if (gs == 64 && (cols & 63) == 0) {
        return nhx_mlx4_row_dot_gs64(wRow, sRow, bRow, x, cols, lane);
    }
    int words = cols >> 3;
    float acc = 0.0f;
    for (int wi = int(lane); wi < words; wi += 32) {
        uint word = wRow[wi];
        int col = wi << 3;
        int g = col / gs;
        float sc = nhx_bf16_to_f32(sRow[g]);
        float bi = nhx_bf16_to_f32(bRow[g]);
        float qSum = 0.0f, xSum = 0.0f;
        for (int j = 0; j < 8; ++j) {
            float xv = x[col + j];
            qSum = fma(float((word >> uint(j << 2)) & 0xfu), xv, qSum);
            xSum += xv;
        }
        acc = fma(qSum, sc, fma(xSum, bi, acc));
    }
    return simd_sum(acc);
}

struct NHMLX4GEMVParams {
    int rows;
    int cols;
    int gs;
    int flags; // bit0: relu2, bit1: add_to_out
};

// 3) MLX4 affine GEMV: 4 rows per threadgroup (1 simdgroup per row).
kernel void nh_mlx4_gemv(
    device const uint* w        [[buffer(0)]],
    device const ushort* scales [[buffer(1)]],
    device const ushort* biases [[buffer(2)]],
    device const float* x       [[buffer(3)]],
    device float* out           [[buffer(4)]],
    constant NHMLX4GEMVParams& p [[buffer(5)]],
    uint tg                     [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]])
{
    int r = int(tg) * 4 + int(sg);
    if (r >= p.rows) return;
    int wordsPerRow = p.cols >> 3;
    int groupsPerRow = p.cols / p.gs;
    float v = nhx_mlx4_row_dot_any(
        w + (ulong)r * uint(wordsPerRow),
        scales + (ulong)r * uint(groupsPerRow),
        biases + (ulong)r * uint(groupsPerRow),
        x, p.cols, p.gs, lane);
    if (lane == 0) {
        if (p.flags & 1) v = (v > 0.0f) ? (v * v) : 0.0f;
        if (p.flags & 2) out[r] += v;
        else out[r] = v;
    }
}

struct NHConvParams {
    int convDim;
    int kSize;
    int inProjOff;
};

// 4) Depthwise causal conv1d single-step update + bias + SiLU.
kernel void nh_conv1d_step_silu(
    device float* convState      [[buffer(0)]], // [convDim, kSize]
    device const float* inProj   [[buffer(1)]],
    device const float* convW    [[buffer(2)]], // [convDim, kSize]
    device const float* convB    [[buffer(3)]], // [convDim]
    device float* out            [[buffer(4)]], // [convDim]
    constant NHConvParams& p     [[buffer(5)]],
    uint gid                     [[thread_position_in_grid]])
{
    int ch = int(gid);
    if (ch >= p.convDim) return;
    device float* st = convState + (ulong)ch * uint(p.kSize);
    device const float* wt = convW + (ulong)ch * uint(p.kSize);
    float acc = convB[ch];
    for (int k = 0; k < p.kSize - 1; ++k) {
        float sv = st[k + 1];
        st[k] = sv;
        acc = fma(sv, wt[k], acc);
    }
    float cur = inProj[p.inProjOff + ch];
    st[p.kSize - 1] = cur;
    acc = fma(cur, wt[p.kSize - 1], acc);
    out[ch] = nhx_silu(acc);
}

struct NHMambaStepParams {
    int numHeads;
    int headDim;
    int stateSize;
    int nGroups;
    int inter;
    int convDim;
    float dtMin;
    float dtMax;
};

// 5) Mamba-2 selective_state_update: grid (numHeads, headDim/4, 1), TG (128, 1, 1) -> 1 d row per simdgroup.
kernel void nh_mamba2_step_f32(
    device float* ssmState      [[buffer(0)]], // [numHeads, headDim, stateSize]
    device const float* convOut [[buffer(1)]], // [inter + 2*nGroups*stateSize]
    device const float* inProj  [[buffer(2)]], // [inter + convDim + numHeads]
    device const float* dtBias  [[buffer(3)]], // [numHeads]
    device const float* aLog    [[buffer(4)]], // [numHeads]
    device const float* D       [[buffer(5)]], // [numHeads]
    device float* outY          [[buffer(6)]], // [inter]
    constant NHMambaStepParams& p [[buffer(7)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint2 tidv                  [[thread_position_in_threadgroup]])
{
    uint tid = tidv.x;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int h = int(tg.x);
    int d = int(tg.y) * 4 + int(sg);
    if (h >= p.numHeads || d >= p.headDim) return;

    float dt = nhx_softplus(inProj[p.inter + p.convDim + h] + dtBias[h]);
    dt = clamp(dt, p.dtMin, p.dtMax);
    float A = -exp(aLog[h]);
    float dA = exp(dt * A);
    float xv = convOut[h * p.headDim + d];
    int g = h / (p.numHeads / p.nGroups);
    device const float* Bptr = convOut + p.inter + g * p.stateSize;
    device const float* Cptr = convOut + p.inter + p.nGroups * p.stateSize + g * p.stateSize;
    device float* sRow = ssmState + (ulong)(h * p.headDim + d) * uint(p.stateSize);

    float yDot = 0.0f;
    for (int n = int(lane); n < p.stateSize; n += 32) {
        float s = sRow[n] * dA + dt * Bptr[n] * xv;
        sRow[n] = s;
        yDot = fma(s, Cptr[n], yDot);
    }
    yDot = simd_sum(yDot);
    if (lane == 0) {
        outY[h * p.headDim + d] = fma(D[h], xv, yDot);
    }
}

struct NHGatedNormParams {
    int inter;
    int groupSize;
    float eps;
};

// 5b) MambaRMSNormGated (norm_before_gate=False): out = rmsnorm_group(y * silu(gate)) * w.
kernel void nh_mamba_rmsnorm_gated_f32(
    device const float* y      [[buffer(0)]],
    device const float* inProj [[buffer(1)]], // gate starts at offset 0
    device const float* w      [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant NHGatedNormParams& p [[buffer(4)]],
    uint tg                    [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint nthr                  [[threads_per_threadgroup]])
{
    threadgroup float sWarp[8];
    threadgroup float sInv;
    int base = int(tg) * p.groupSize;
    float sum = 0.0f;
    for (int i = int(tid); i < p.groupSize; i += int(nthr)) {
        int idx = base + i;
        float v = y[idx] * nhx_silu(inProj[idx]);
        sum = fma(v, v, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) sWarp[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint nw = nthr >> 5;
        float v = (lane < nw) ? sWarp[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) sInv = rsqrt(v / float(p.groupSize) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sInv;
    for (int i = int(tid); i < p.groupSize; i += int(nthr)) {
        int idx = base + i;
        float v = y[idx] * nhx_silu(inProj[idx]);
        out[idx] = v * inv * w[idx];
    }
}

struct NHRouterParams {
    int numExperts;
    int hidden;
    int topK;
    int normTopk;
    float routedScale;
};

// 6) Sigmoid Top-K router with e_score_correction_bias (1 TG, 256 threads = 8 simdgroups, coalesced reads).
kernel void nh_router_topk_f32(
    device const ushort* gateWBF16 [[buffer(0)]], // [E, hidden] BF16
    device const float* eBias      [[buffer(1)]], // [E] F32
    device const float* xNorm      [[buffer(2)]], // [hidden] F32
    device int* topIdx             [[buffer(3)]], // [topK]
    device float* topW             [[buffer(4)]], // [topK]
    constant NHRouterParams& p     [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint nthr                      [[threads_per_threadgroup]])
{
    threadgroup float sScore[256];
    threadgroup float sChoice[256];
    threadgroup float sRedV[256];
    threadgroup int   sRedI[256];

    uint nSG = nthr >> 5;
    for (int e = int(sg); e < p.numExperts; e += int(nSG)) {
        device const ushort* row = gateWBF16 + (ulong)e * uint(p.hidden);
        float acc = 0.0f;
        for (int c = int(lane); c < p.hidden; c += 32) {
            acc = fma(nhx_bf16_to_f32(row[c]), xNorm[c], acc);
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            float sc = nhx_sigmoid(acc);
            sScore[e] = sc;
            sChoice[e] = sc + eBias[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float wSum = 0.0f;
    for (int k = 0; k < p.topK; ++k) {
        float bv = -1e30f;
        int bi = 0;
        if (int(tid) < p.numExperts) {
            bv = sChoice[tid];
            bi = int(tid);
        }
        sRedV[tid] = bv;
        sRedI[tid] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = (nthr >> 1); stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                float ov = sRedV[tid + stride];
                int oi = sRedI[tid + stride];
                if (ov > sRedV[tid] || (ov == sRedV[tid] && oi < sRedI[tid])) {
                    sRedV[tid] = ov;
                    sRedI[tid] = oi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            int picked = sRedI[0];
            float pw = sScore[picked];
            topIdx[k] = picked;
            topW[k] = pw;
            wSum += pw;
            sChoice[picked] = -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float scale = p.routedScale;
        if (p.normTopk != 0) scale /= (wSum + 1e-20f);
        for (int k = 0; k < p.topK; ++k) topW[k] *= scale;
    }
}

struct NHMoEParams {
    int hidden;
    int inter;
    int topK;
    int gs;
};

// 7) Stacked switch_mlp.fc1 MLX4 GEMV for topK experts + fused ReLU^2.
// Grid: ((inter+3)/4, topK, 1), TG: (128, 1, 1).
kernel void nh_mlx4_moe_fc1_relu2(
    device const uint* fc1W      [[buffer(0)]], // [E, inter, hidden/8]
    device const ushort* fc1S    [[buffer(1)]], // [E, inter, hidden/gs]
    device const ushort* fc1B    [[buffer(2)]],
    device const float* xNorm    [[buffer(3)]], // [hidden]
    device const int* topIdx     [[buffer(4)]], // [topK]
    device float* moeAct         [[buffer(5)]], // [topK, inter]
    constant NHMoEParams& p      [[buffer(6)]],
    uint2 tg                     [[threadgroup_position_in_grid]],
    uint2 tidv                   [[thread_position_in_threadgroup]])
{
    uint tid = tidv.x;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int r = int(tg.x) * 4 + int(sg);
    int k = int(tg.y);
    if (r >= p.inter || k >= p.topK) return;
    int e = topIdx[k];
    int wordsPerRow = p.hidden >> 3;
    int groupsPerRow = p.hidden / p.gs;
    ulong rowIdx = (ulong)e * uint(p.inter) + uint(r);
    float v = nhx_mlx4_row_dot_any(
        fc1W + rowIdx * uint(wordsPerRow),
        fc1S + rowIdx * uint(groupsPerRow),
        fc1B + rowIdx * uint(groupsPerRow),
        xNorm, p.hidden, p.gs, lane);
    if (lane == 0) {
        moeAct[k * p.inter + r] = (v > 0.0f) ? (v * v) : 0.0f;
    }
}

// 8) Stacked switch_mlp.fc2 MLX4 GEMV with bit-exact ReLU^2 zero-channel skipping + weighted accumulate into out[r].
// Grid: ((hidden+3)/4, 1, 1), TG: (128, 1, 1).
kernel void nh_mlx4_moe_fc2_sparse_accum(
    device const uint* fc2W      [[buffer(0)]], // [E, hidden, inter/8]
    device const ushort* fc2S    [[buffer(1)]], // [E, hidden, inter/gs]
    device const ushort* fc2B    [[buffer(2)]],
    device const float* moeAct   [[buffer(3)]], // [topK, inter]
    device const int* topIdx     [[buffer(4)]], // [topK]
    device const float* topW     [[buffer(5)]], // [topK]
    device float* out            [[buffer(6)]], // [hidden] (accumulated in place!)
    constant NHMoEParams& p      [[buffer(7)]],
    uint tg                      [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]])
{
    int r = int(tg) * 4 + int(sg);
    if (r >= p.hidden) return;
    int wordsPerRow = p.inter >> 3;
    int groupsPerRow = p.inter / p.gs;
    float total = 0.0f;
    for (int k = 0; k < p.topK; ++k) {
        int e = topIdx[k];
        float ew = topW[k];
        device const float* act = moeAct + k * p.inter;
        ulong rowIdx = (ulong)e * uint(p.hidden) + uint(r);
        device const uint* wRow = fc2W + rowIdx * uint(wordsPerRow);
        device const ushort* sRow = fc2S + rowIdx * uint(groupsPerRow);
        device const ushort* bRow = fc2B + rowIdx * uint(groupsPerRow);
        float acc = 0.0f;
        for (int wi = int(lane); wi < wordsPerRow; wi += 32) {
            int col = wi << 3;
            // Skip entire 8-weight word read from global memory if all 8 ReLU^2 activations are exact zero!
            float a0 = act[col + 0], a1 = act[col + 1], a2 = act[col + 2], a3 = act[col + 3];
            float a4 = act[col + 4], a5 = act[col + 5], a6 = act[col + 6], a7 = act[col + 7];
            float sSum = (a0 + a1 + a2 + a3) + (a4 + a5 + a6 + a7);
            if (sSum == 0.0f) continue; // exact since ReLU^2 >= 0!
            uint word = wRow[wi];
            int g = col / p.gs;
            float sc = nhx_bf16_to_f32(sRow[g]);
            float bi = nhx_bf16_to_f32(bRow[g]);
            float qSum = 0.0f;
            if (a0 != 0.0f) qSum = fma(float((word >>  0) & 0xfu), a0, qSum);
            if (a1 != 0.0f) qSum = fma(float((word >>  4) & 0xfu), a1, qSum);
            if (a2 != 0.0f) qSum = fma(float((word >>  8) & 0xfu), a2, qSum);
            if (a3 != 0.0f) qSum = fma(float((word >> 12) & 0xfu), a3, qSum);
            if (a4 != 0.0f) qSum = fma(float((word >> 16) & 0xfu), a4, qSum);
            if (a5 != 0.0f) qSum = fma(float((word >> 20) & 0xfu), a5, qSum);
            if (a6 != 0.0f) qSum = fma(float((word >> 24) & 0xfu), a6, qSum);
            if (a7 != 0.0f) qSum = fma(float((word >> 28) & 0xfu), a7, qSum);
            acc = fma(qSum, sc, fma(sSum, bi, acc));
        }
        total = fma(ew, simd_sum(acc), total);
    }
    if (lane == 0) out[r] += total;
}

struct NHNoPEGQAParams {
    int pos;
    int numQHeads;
    int numKVHeads;
    int headDim;
    float scale;
};

// 9a) Append current token K/V into FP16 KV cache.
kernel void nh_kv_append_fp16(
    device const float* kIn [[buffer(0)]],
    device const float* vIn [[buffer(1)]],
    device half* kCache     [[buffer(2)]],
    device half* vCache     [[buffer(3)]],
    constant NHNoPEGQAParams& p [[buffer(4)]],
    uint gid                [[thread_position_in_grid]])
{
    int kvDim = p.numKVHeads * p.headDim;
    int i = int(gid);
    if (i >= kvDim) return;
    ulong off = (ulong)p.pos * uint(kvDim) + uint(i);
    kCache[off] = half(kIn[i]);
    vCache[off] = half(vIn[i]);
}

// 9b) NoPE GQA FP16 decode attention (1 TG per Q head, 128 threads for headDim=128).
kernel void nh_nope_gqa_decode_fp16(
    device const float* q   [[buffer(0)]],
    device const half* kCache [[buffer(1)]],
    device const half* vCache [[buffer(2)]],
    device float* out       [[buffer(3)]],
    constant NHNoPEGQAParams& p [[buffer(4)]],
    uint tg                 [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]],
    uint sg                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sWarp[4];
    threadgroup float sDot;
    int h = int(tg);
    if (h >= p.numQHeads) return;
    int kvh = h / (p.numQHeads / p.numKVHeads);
    int kvDim = p.numKVHeads * p.headDim;
    int d = int(tid);
    float qd = (d < p.headDim) ? q[h * p.headDim + d] : 0.0f;

    float maxS = -1e30f;
    float sumE = 0.0f;
    float oAcc = 0.0f;
    int seqLen = p.pos + 1;
    for (int t = 0; t < seqLen; ++t) {
        ulong base = (ulong)t * uint(kvDim) + uint(kvh * p.headDim);
        float prod = (d < p.headDim) ? (qd * float(kCache[base + uint(d)])) : 0.0f;
        float ps = simd_sum(prod);
        if (lane == 0) sWarp[sg] = ps;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float v = (lane < 4u) ? sWarp[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0) sDot = v * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = sDot;
        float newM = max(maxS, score);
        float corr = (t == 0) ? 0.0f : exp(maxS - newM);
        float e = exp(score - newM);
        sumE = fma(sumE, corr, e);
        if (d < p.headDim) oAcc = fma(oAcc, corr, e * float(vCache[base + uint(d)]));
        maxS = newM;
    }
    if (d < p.headDim) {
        out[h * p.headDim + d] = oAcc / max(sumE, 1e-20f);
    }
}

struct NHLMHeadParams {
    int vocab;
    int cols;
    int gs;
    int writeLogits;
};

// 10a) Fused MLX4 lm_head + stage-1 argmax (grid: 512 TGs, TG: 128 thr = 4 rows/step).
kernel void nh_mlx4_lmhead_s1(
    device const uint* w         [[buffer(0)]],
    device const ushort* scales  [[buffer(1)]],
    device const ushort* biases  [[buffer(2)]],
    device const float* x        [[buffer(3)]],
    device float* outLogits      [[buffer(4)]], // optional when writeLogits != 0
    device float* argVals        [[buffer(5)]], // [numTG]
    device int* argIdx           [[buffer(6)]], // [numTG]
    constant NHLMHeadParams& p   [[buffer(7)]],
    uint tg                      [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint numTG                   [[threadgroups_per_grid]])
{
    threadgroup float sBestV[4];
    threadgroup int   sBestI[4];
    int wordsPerRow = p.cols >> 3;
    int groupsPerRow = p.cols / p.gs;
    float bestV = -1e30f;
    int bestI = 0;
    for (int r = int(tg) * 4 + int(sg); r < p.vocab; r += int(numTG) * 4) {
        float v = nhx_mlx4_row_dot_any(
            w + (ulong)r * uint(wordsPerRow),
            scales + (ulong)r * uint(groupsPerRow),
            biases + (ulong)r * uint(groupsPerRow),
            x, p.cols, p.gs, lane);
        if (lane == 0) {
            if (p.writeLogits != 0) outLogits[r] = v;
            if (v > bestV || (v == bestV && r < bestI)) {
                bestV = v;
                bestI = r;
            }
        }
    }
    if (lane == 0) {
        sBestV[sg] = bestV;
        sBestI[sg] = bestI;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float mv = sBestV[0];
        int mi = sBestI[0];
        for (int i = 1; i < 4; ++i) {
            if (sBestV[i] > mv || (sBestV[i] == mv && sBestI[i] < mi)) {
                mv = sBestV[i];
                mi = sBestI[i];
            }
        }
        argVals[tg] = mv;
        argIdx[tg] = mi;
    }
}

// 10b) Stage-2 argmax reduction (1 TG, 256 threads).
kernel void nh_argmax_s2(
    device const float* argVals [[buffer(0)]],
    device const int* argIdx    [[buffer(1)]],
    device int* outToken        [[buffer(2)]],
    constant int& count         [[buffer(3)]],
    uint tid                    [[thread_index_in_threadgroup]])
{
    threadgroup float sV[256];
    threadgroup int   sI[256];
    float bv = -1e30f;
    int bi = 0;
    for (int i = int(tid); i < count; i += 256) {
        float v = argVals[i];
        int idx = argIdx[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    sV[tid] = bv;
    sI[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float ov = sV[tid + stride];
            int oi = sI[tid + stride];
            if (ov > sV[tid] || (ov == sV[tid] && oi < sI[tid])) {
                sV[tid] = ov;
                sI[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) outToken[0] = sI[0];
}
