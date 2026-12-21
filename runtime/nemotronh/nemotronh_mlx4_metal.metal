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

// =========================================================================
// Decode kernels (B = 1)
// =========================================================================

// 1) MLX affine 4-bit embedding row lookup (group_size = 64, U32 packed nibbles, BF16 scales/biases).
kernel void nh_mlx4_embed_lookup(
    device const uint* w        [[buffer(0)]],
    device const ushort* scales [[buffer(1)]],
    device const ushort* biases [[buffer(2)]],
    constant int& tokID         [[buffer(3)]],
    device float* out           [[buffer(4)]],
    constant int& cols          [[buffer(5)]],
    constant int& gs            [[buffer(6)]],
    uint gid                    [[thread_position_in_grid]])
{
    int c = int(gid);
    if (c >= cols) return;
    uint row = uint(tokID);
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

// Sparse-x variant for non-negative ReLU^2 activations: skips weight/scale/bias reads when all 8 x == 0.
inline float nhx_mlx4_row_dot_gs64_sparse(
    device const uint* wRow,
    device const ushort* sRow,
    device const ushort* bRow,
    device const float* x,
    int cols,
    uint lane)
{
    int groups = cols >> 6;
    float acc = 0.0f;
    for (int g = int(lane >> 3); g < groups; g += 4) {
        int wi = g * 8 + int(lane & 7u);
        int col = wi << 3;
        float4 x0 = *reinterpret_cast<device const float4*>(x + col);
        float4 x1 = *reinterpret_cast<device const float4*>(x + col + 4);
        float xSum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        if (xSum == 0.0f) continue; // bit-exact since ReLU^2 >= 0!
        uint word = wRow[wi];
        float sc = nhx_bf16_to_f32(sRow[g]);
        float bi = nhx_bf16_to_f32(bRow[g]);
        float qSum = 0.0f;
        if (x0.x != 0.0f) qSum = fma(float((word >>  0) & 0xfu), x0.x, qSum);
        if (x0.y != 0.0f) qSum = fma(float((word >>  4) & 0xfu), x0.y, qSum);
        if (x0.z != 0.0f) qSum = fma(float((word >>  8) & 0xfu), x0.z, qSum);
        if (x0.w != 0.0f) qSum = fma(float((word >> 12) & 0xfu), x0.w, qSum);
        if (x1.x != 0.0f) qSum = fma(float((word >> 16) & 0xfu), x1.x, qSum);
        if (x1.y != 0.0f) qSum = fma(float((word >> 20) & 0xfu), x1.y, qSum);
        if (x1.z != 0.0f) qSum = fma(float((word >> 24) & 0xfu), x1.z, qSum);
        if (x1.w != 0.0f) qSum = fma(float((word >> 28) & 0xfu), x1.w, qSum);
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
    int flags; // bit0: relu2, bit1: add_to_out, bit2: sparse_x (non-negative ReLU^2 input)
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
    device const uint* wRow = w + (ulong)r * uint(wordsPerRow);
    device const ushort* sRow = scales + (ulong)r * uint(groupsPerRow);
    device const ushort* bRow = biases + (ulong)r * uint(groupsPerRow);
    float v;
    if ((p.flags & 4) && p.gs == 64 && (p.cols & 63) == 0) {
        v = nhx_mlx4_row_dot_gs64_sparse(wRow, sRow, bRow, x, p.cols, lane);
    } else {
        v = nhx_mlx4_row_dot_any(wRow, sRow, bRow, x, p.cols, p.gs, lane);
    }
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

// 8) Stacked switch_mlp.fc2 MLX4 GEMV with float4 vectorized sparse ReLU^2 skip + hoisted gs=64 scale/bias.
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
    bool isGS64 = (p.gs == 64 && (p.inter & 63) == 0);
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
        if (isGS64) {
            int groups = p.inter >> 6;
            for (int g = int(lane >> 3); g < groups; g += 4) {
                int wi = g * 8 + int(lane & 7u);
                int col = wi << 3;
                float4 a0 = *reinterpret_cast<device const float4*>(act + col);
                float4 a1 = *reinterpret_cast<device const float4*>(act + col + 4);
                float sSum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                if (sSum == 0.0f) continue; // exact since ReLU^2 >= 0!
                uint word = wRow[wi];
                float sc = nhx_bf16_to_f32(sRow[g]);
                float bi = nhx_bf16_to_f32(bRow[g]);
                float qSum = 0.0f;
                if (a0.x != 0.0f) qSum = fma(float((word >>  0) & 0xfu), a0.x, qSum);
                if (a0.y != 0.0f) qSum = fma(float((word >>  4) & 0xfu), a0.y, qSum);
                if (a0.z != 0.0f) qSum = fma(float((word >>  8) & 0xfu), a0.z, qSum);
                if (a0.w != 0.0f) qSum = fma(float((word >> 12) & 0xfu), a0.w, qSum);
                if (a1.x != 0.0f) qSum = fma(float((word >> 16) & 0xfu), a1.x, qSum);
                if (a1.y != 0.0f) qSum = fma(float((word >> 20) & 0xfu), a1.y, qSum);
                if (a1.z != 0.0f) qSum = fma(float((word >> 24) & 0xfu), a1.z, qSum);
                if (a1.w != 0.0f) qSum = fma(float((word >> 28) & 0xfu), a1.w, qSum);
                acc = fma(qSum, sc, fma(sSum, bi, acc));
            }
        } else {
            for (int wi = int(lane); wi < wordsPerRow; wi += 32) {
                int col = wi << 3;
                float4 a0 = *reinterpret_cast<device const float4*>(act + col);
                float4 a1 = *reinterpret_cast<device const float4*>(act + col + 4);
                float sSum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                if (sSum == 0.0f) continue;
                uint word = wRow[wi];
                int g = col / p.gs;
                float sc = nhx_bf16_to_f32(sRow[g]);
                float bi = nhx_bf16_to_f32(bRow[g]);
                float qSum = 0.0f;
                if (a0.x != 0.0f) qSum = fma(float((word >>  0) & 0xfu), a0.x, qSum);
                if (a0.y != 0.0f) qSum = fma(float((word >>  4) & 0xfu), a0.y, qSum);
                if (a0.z != 0.0f) qSum = fma(float((word >>  8) & 0xfu), a0.z, qSum);
                if (a0.w != 0.0f) qSum = fma(float((word >> 12) & 0xfu), a0.w, qSum);
                if (a1.x != 0.0f) qSum = fma(float((word >> 16) & 0xfu), a1.x, qSum);
                if (a1.y != 0.0f) qSum = fma(float((word >> 20) & 0xfu), a1.y, qSum);
                if (a1.z != 0.0f) qSum = fma(float((word >> 24) & 0xfu), a1.z, qSum);
                if (a1.w != 0.0f) qSum = fma(float((word >> 28) & 0xfu), a1.w, qSum);
                acc = fma(qSum, sc, fma(sSum, bi, acc));
            }
        }
        total = fma(ew, simd_sum(acc), total);
    }
    if (lane == 0) out[r] += total;
}

// =========================================================================
// NoPE GQA FP16 KV + FlashDecoding Split-KV (16:1 GQA head sharing)
// =========================================================================

struct NHNoPEGQAParams {
    int pos;
    int numQHeads;
    int numKVHeads;
    int headDim;
    float scale;
    int numSplits;
    int batch;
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

// 9b) Barrier-free short-context NoPE GQA FP16 decode (seqLen < 128).
// Uses float4/half4 per lane (4 elements * 32 lanes = headDim 128), zero threadgroup_barrier!
// Grid: (numQHeads, 1, 1), TG: (32, 1, 1) (fallback scalar loop when headDim != 128).
kernel void nh_nope_gqa_decode_fp16(
    device const float* q   [[buffer(0)]],
    device const half* kCache [[buffer(1)]],
    device const half* vCache [[buffer(2)]],
    device float* out       [[buffer(3)]],
    constant NHNoPEGQAParams& p [[buffer(4)]],
    uint tg                 [[threadgroup_position_in_grid]],
    uint lane               [[thread_index_in_simdgroup]])
{
    int h = int(tg);
    if (h >= p.numQHeads) return;
    int kvh = h / (p.numQHeads / p.numKVHeads);
    int kvDim = p.numKVHeads * p.headDim;
    int seqLen = p.pos + 1;

    if (p.headDim == 128) {
        int d4 = int(lane) << 2;
        float4 q4 = *reinterpret_cast<device const float4*>(q + h * 128 + d4);
        float maxS = -1e30f;
        float sumE = 0.0f;
        float4 oAcc = float4(0.0f);
        for (int t = 0; t < seqLen; ++t) {
            ulong base = (ulong)t * uint(kvDim) + uint(kvh * 128 + d4);
            float4 k4 = float4(*reinterpret_cast<device const half4*>(kCache + base));
            float4 v4 = float4(*reinterpret_cast<device const half4*>(vCache + base));
            float dot = simd_sum(q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w);
            float score = dot * p.scale;
            float newM = max(maxS, score);
            float corr = (t == 0) ? 0.0f : exp(maxS - newM);
            float e = exp(score - newM);
            sumE = fma(sumE, corr, e);
            oAcc = oAcc * corr + e * v4;
            maxS = newM;
        }
        float invSum = 1.0f / max(sumE, 1e-20f);
        *reinterpret_cast<device float4*>(out + h * 128 + d4) = oAcc * invSum;
        return;
    }

    // Generic headDim <= 128 path (1 lane handles up to 4 elems).
    float maxS = -1e30f;
    float sumE = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    int d0 = int(lane);
    float q0 = (d0 + 0  < p.headDim) ? q[h * p.headDim + d0 + 0]  : 0.0f;
    float q1 = (d0 + 32 < p.headDim) ? q[h * p.headDim + d0 + 32] : 0.0f;
    float q2 = (d0 + 64 < p.headDim) ? q[h * p.headDim + d0 + 64] : 0.0f;
    float q3 = (d0 + 96 < p.headDim) ? q[h * p.headDim + d0 + 96] : 0.0f;
    for (int t = 0; t < seqLen; ++t) {
        ulong base = (ulong)t * uint(kvDim) + uint(kvh * p.headDim);
        float pDot = 0.0f;
        if (d0 + 0  < p.headDim) pDot = fma(q0, float(kCache[base + uint(d0 + 0)]),  pDot);
        if (d0 + 32 < p.headDim) pDot = fma(q1, float(kCache[base + uint(d0 + 32)]), pDot);
        if (d0 + 64 < p.headDim) pDot = fma(q2, float(kCache[base + uint(d0 + 64)]), pDot);
        if (d0 + 96 < p.headDim) pDot = fma(q3, float(kCache[base + uint(d0 + 96)]), pDot);
        float score = simd_sum(pDot) * p.scale;
        float newM = max(maxS, score);
        float corr = (t == 0) ? 0.0f : exp(maxS - newM);
        float e = exp(score - newM);
        sumE = fma(sumE, corr, e);
        if (d0 + 0  < p.headDim) o0 = fma(o0, corr, e * float(vCache[base + uint(d0 + 0)]));
        if (d0 + 32 < p.headDim) o1 = fma(o1, corr, e * float(vCache[base + uint(d0 + 32)]));
        if (d0 + 64 < p.headDim) o2 = fma(o2, corr, e * float(vCache[base + uint(d0 + 64)]));
        if (d0 + 96 < p.headDim) o3 = fma(o3, corr, e * float(vCache[base + uint(d0 + 96)]));
        maxS = newM;
    }
    float invSum = 1.0f / max(sumE, 1e-20f);
    if (d0 + 0  < p.headDim) out[h * p.headDim + d0 + 0]  = o0 * invSum;
    if (d0 + 32 < p.headDim) out[h * p.headDim + d0 + 32] = o1 * invSum;
    if (d0 + 64 < p.headDim) out[h * p.headDim + d0 + 64] = o2 * invSum;
    if (d0 + 96 < p.headDim) out[h * p.headDim + d0 + 96] = o3 * invSum;
}

// 9c) FlashDecoding Split-KV stage 1 (seqLen >= 128).
// Grid: ((numQHeads + 3)/4, numSplits, 1), TG: (128, 1, 1) -> 4 Q heads per TG, 1 simdgroup per Q head.
// Zero threadgroup_barrier inside loop; uses float4/half4 for headDim=128.
kernel void nh_nope_gqa_split_fp16(
    device const float* q   [[buffer(0)]],
    device const half* kCache [[buffer(1)]],
    device const half* vCache [[buffer(2)]],
    device float* splitM    [[buffer(3)]], // [numQHeads, numSplits]
    device float* splitL    [[buffer(4)]], // [numQHeads, numSplits]
    device float* splitO    [[buffer(5)]], // [numQHeads, numSplits, headDim]
    constant NHNoPEGQAParams& p [[buffer(6)]],
    uint2 tg                [[threadgroup_position_in_grid]],
    uint lane               [[thread_index_in_simdgroup]],
    uint sg                 [[simdgroup_index_in_threadgroup]])
{
    int h = int(tg.x) * 4 + int(sg);
    int sp = int(tg.y);
    if (h >= p.numQHeads || sp >= p.numSplits) return;
    int kvh = h / (p.numQHeads / p.numKVHeads);
    int kvDim = p.numKVHeads * p.headDim;
    int seqLen = p.pos + 1;
    int per = (seqLen + p.numSplits - 1) / p.numSplits;
    int tStart = sp * per;
    int tEnd = min(tStart + per, seqLen);

    ulong metaIdx = (ulong)h * uint(p.numSplits) + uint(sp);
    ulong outBase = metaIdx * uint(p.headDim);

    if (tStart >= tEnd) {
        if (lane == 0) {
            splitM[metaIdx] = -1e30f;
            splitL[metaIdx] = 0.0f;
        }
        return;
    }

    if (p.headDim == 128) {
        int d4 = int(lane) << 2;
        float4 q4 = *reinterpret_cast<device const float4*>(q + h * 128 + d4);
        float maxS = -1e30f;
        float sumE = 0.0f;
        float4 oAcc = float4(0.0f);
        for (int t = tStart; t < tEnd; ++t) {
            ulong base = (ulong)t * uint(kvDim) + uint(kvh * 128 + d4);
            float4 k4 = float4(*reinterpret_cast<device const half4*>(kCache + base));
            float4 v4 = float4(*reinterpret_cast<device const half4*>(vCache + base));
            float dot = simd_sum(q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w);
            float score = dot * p.scale;
            float newM = max(maxS, score);
            float corr = (t == tStart) ? 0.0f : exp(maxS - newM);
            float e = exp(score - newM);
            sumE = fma(sumE, corr, e);
            oAcc = oAcc * corr + e * v4;
            maxS = newM;
        }
        if (lane == 0) {
            splitM[metaIdx] = maxS;
            splitL[metaIdx] = sumE;
        }
        *reinterpret_cast<device float4*>(splitO + outBase + uint(d4)) = oAcc;
        return;
    }

    int d0 = int(lane);
    float q0 = (d0 + 0  < p.headDim) ? q[h * p.headDim + d0 + 0]  : 0.0f;
    float q1 = (d0 + 32 < p.headDim) ? q[h * p.headDim + d0 + 32] : 0.0f;
    float q2 = (d0 + 64 < p.headDim) ? q[h * p.headDim + d0 + 64] : 0.0f;
    float q3 = (d0 + 96 < p.headDim) ? q[h * p.headDim + d0 + 96] : 0.0f;
    float maxS = -1e30f;
    float sumE = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int t = tStart; t < tEnd; ++t) {
        ulong base = (ulong)t * uint(kvDim) + uint(kvh * p.headDim);
        float pDot = 0.0f;
        if (d0 + 0  < p.headDim) pDot = fma(q0, float(kCache[base + uint(d0 + 0)]),  pDot);
        if (d0 + 32 < p.headDim) pDot = fma(q1, float(kCache[base + uint(d0 + 32)]), pDot);
        if (d0 + 64 < p.headDim) pDot = fma(q2, float(kCache[base + uint(d0 + 64)]), pDot);
        if (d0 + 96 < p.headDim) pDot = fma(q3, float(kCache[base + uint(d0 + 96)]), pDot);
        float score = simd_sum(pDot) * p.scale;
        float newM = max(maxS, score);
        float corr = (t == tStart) ? 0.0f : exp(maxS - newM);
        float e = exp(score - newM);
        sumE = fma(sumE, corr, e);
        if (d0 + 0  < p.headDim) o0 = fma(o0, corr, e * float(vCache[base + uint(d0 + 0)]));
        if (d0 + 32 < p.headDim) o1 = fma(o1, corr, e * float(vCache[base + uint(d0 + 32)]));
        if (d0 + 64 < p.headDim) o2 = fma(o2, corr, e * float(vCache[base + uint(d0 + 64)]));
        if (d0 + 96 < p.headDim) o3 = fma(o3, corr, e * float(vCache[base + uint(d0 + 96)]));
        maxS = newM;
    }
    if (lane == 0) {
        splitM[metaIdx] = maxS;
        splitL[metaIdx] = sumE;
    }
    if (d0 + 0  < p.headDim) splitO[outBase + uint(d0 + 0)]  = o0;
    if (d0 + 32 < p.headDim) splitO[outBase + uint(d0 + 32)] = o1;
    if (d0 + 64 < p.headDim) splitO[outBase + uint(d0 + 64)] = o2;
    if (d0 + 96 < p.headDim) splitO[outBase + uint(d0 + 96)] = o3;
}

// 9d) FlashDecoding Split-KV stage 2 log-sum-exp combine.
// Grid: (numQHeads, 1, 1), TG: (128, 1, 1).
kernel void nh_nope_gqa_split_combine(
    device const float* splitM [[buffer(0)]],
    device const float* splitL [[buffer(1)]],
    device const float* splitO [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant NHNoPEGQAParams& p [[buffer(4)]],
    uint tg                    [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]])
{
    int h = int(tg);
    int d = int(tid);
    if (h >= p.numQHeads || d >= p.headDim) return;
    ulong mBase = (ulong)h * uint(p.numSplits);
    float gMax = -1e30f;
    for (int sp = 0; sp < p.numSplits; ++sp) {
        if (splitL[mBase + uint(sp)] > 0.0f) {
            gMax = max(gMax, splitM[mBase + uint(sp)]);
        }
    }
    float gSum = 0.0f;
    float oAcc = 0.0f;
    for (int sp = 0; sp < p.numSplits; ++sp) {
        float l = splitL[mBase + uint(sp)];
        if (l <= 0.0f) continue;
        float w = exp(splitM[mBase + uint(sp)] - gMax);
        gSum = fma(l, w, gSum);
        ulong oIdx = (mBase + uint(sp)) * uint(p.headDim) + uint(d);
        oAcc = fma(splitO[oIdx], w, oAcc);
    }
    out[h * p.headDim + d] = oAcc / max(gSum, 1e-20f);
}

// =========================================================================
// LM head + argmax
// =========================================================================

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

// =========================================================================
// Batched Prefill Kernels (B <= 32, weight-reusing GEMM + grouped MoE)
// =========================================================================

struct NHBatchParams {
    int rows;
    int cols;
    int gs;
    int batch;
    int flags; // bit0: relu2, bit1: add_to_out
};

// 11) Batched MLX4 embedding lookup: grid ((cols+127)/128, B, 1), TG (128, 1, 1).
kernel void nh_mlx4_embed_batch(
    device const uint* w        [[buffer(0)]],
    device const ushort* scales [[buffer(1)]],
    device const ushort* biases [[buffer(2)]],
    device const int* tokIDs    [[buffer(3)]], // [B]
    device float* out           [[buffer(4)]], // [B, cols]
    constant NHBatchParams& p   [[buffer(5)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int b = int(gid.y);
    if (c >= p.cols || b >= p.batch) return;
    uint row = uint(tokIDs[b]);
    int wordsPerRow = p.cols >> 3;
    int groupsPerRow = p.cols / p.gs;
    uint word = w[(ulong)row * uint(wordsPerRow) + uint(c >> 3)];
    uint q = (word >> uint((c & 7) << 2)) & 0xfu;
    int g = c / p.gs;
    ulong sb = (ulong)row * uint(groupsPerRow) + uint(g);
    float sc = nhx_bf16_to_f32(scales[sb]);
    float bi = nhx_bf16_to_f32(biases[sb]);
    out[(ulong)b * uint(p.cols) + uint(c)] = fma(float(q), sc, bi);
}

struct NHRMSBatchParams {
    int n;
    int batch;
    float eps;
};

// 12) Batched RMSNorm: grid (B, 1, 1), TG (256, 1, 1).
kernel void nh_rmsnorm_batch(
    device const float* x       [[buffer(0)]], // [B, n]
    device const float* w       [[buffer(1)]], // [n]
    device float* out           [[buffer(2)]], // [B, n]
    constant NHRMSBatchParams& p [[buffer(3)]],
    uint tg                     [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint nthr                   [[threads_per_threadgroup]])
{
    int b = int(tg);
    if (b >= p.batch) return;
    threadgroup float sWarp[8];
    threadgroup float sInv;
    device const float* xb = x + (ulong)b * uint(p.n);
    device float* ob = out + (ulong)b * uint(p.n);
    float sum = 0.0f;
    for (int i = int(tid); i < p.n; i += int(nthr)) {
        float v = xb[i];
        sum = fma(v, v, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) sWarp[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint nw = nthr >> 5;
        float v = (lane < nw) ? sWarp[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) sInv = rsqrt(v / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sInv;
    for (int i = int(tid); i < p.n; i += int(nthr)) {
        ob[i] = xb[i] * inv * w[i];
    }
}

// 13) Weight-reusing batched MLX4 GEMM (16-token register tile per TG!).
// Loads each 4-bit weight word ONCE across up to 16 tokens in FP32 accumulation.
// Grid: ((rows+3)/4, (B+15)/16, 1), TG: (128, 1, 1) (4 rows per TG, 1 simdgroup per row).
kernel void nh_mlx4_gemm_batch(
    device const uint* w        [[buffer(0)]],
    device const ushort* scales [[buffer(1)]],
    device const ushort* biases [[buffer(2)]],
    device const float* x       [[buffer(3)]], // [B, cols]
    device float* out           [[buffer(4)]], // [B, rows]
    constant NHBatchParams& p   [[buffer(5)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]])
{
    int r = int(tg.x) * 4 + int(sg);
    if (r >= p.rows) return;
    int bStart = int(tg.y) * 16;
    int bCount = min(16, p.batch - bStart);
    if (bCount <= 0) return;

    int wordsPerRow = p.cols >> 3;
    int groupsPerRow = p.cols / p.gs;
    device const uint* wRow = w + (ulong)r * uint(wordsPerRow);
    device const ushort* sRow = scales + (ulong)r * uint(groupsPerRow);
    device const ushort* bRow = biases + (ulong)r * uint(groupsPerRow);

    float acc[16];
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

    bool isGS64 = (p.gs == 64 && (p.cols & 63) == 0);
    if (isGS64) {
        int groups = p.cols >> 6;
        for (int g = int(lane >> 3); g < groups; g += 4) {
            int wi = g * 8 + int(lane & 7u);
            uint word = wRow[wi];
            int col = wi << 3;
            float sc = nhx_bf16_to_f32(sRow[g]);
            float bi = nhx_bf16_to_f32(bRow[g]);
            float q0 = float((word >>  0) & 0xfu);
            float q1 = float((word >>  4) & 0xfu);
            float q2 = float((word >>  8) & 0xfu);
            float q3 = float((word >> 12) & 0xfu);
            float q4 = float((word >> 16) & 0xfu);
            float q5 = float((word >> 20) & 0xfu);
            float q6 = float((word >> 24) & 0xfu);
            float q7 = float((word >> 28) & 0xfu);
            for (int t = 0; t < bCount; ++t) {
                device const float* xt = x + (ulong)(bStart + t) * uint(p.cols) + uint(col);
                float4 x0 = *reinterpret_cast<device const float4*>(xt);
                float4 x1 = *reinterpret_cast<device const float4*>(xt + 4);
                float qSum = fma(q0, x0.x, fma(q1, x0.y, fma(q2, x0.z, fma(q3, x0.w,
                             fma(q4, x1.x, fma(q5, x1.y, fma(q6, x1.z, q7 * x1.w)))))));
                float xSum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
                acc[t] = fma(qSum, sc, fma(xSum, bi, acc[t]));
            }
        }
    } else {
        for (int wi = int(lane); wi < wordsPerRow; wi += 32) {
            uint word = wRow[wi];
            int col = wi << 3;
            int g = col / p.gs;
            float sc = nhx_bf16_to_f32(sRow[g]);
            float bi = nhx_bf16_to_f32(bRow[g]);
            float wv[8];
            for (int j = 0; j < 8; ++j) wv[j] = fma(float((word >> uint(j << 2)) & 0xfu), sc, bi);
            for (int t = 0; t < bCount; ++t) {
                device const float* xt = x + (ulong)(bStart + t) * uint(p.cols) + uint(col);
                float dot = 0.0f;
                for (int j = 0; j < 8; ++j) dot = fma(wv[j], xt[j], dot);
                acc[t] += dot;
            }
        }
    }

    for (int t = 0; t < bCount; ++t) {
        float v = simd_sum(acc[t]);
        if (lane == 0) {
            if (p.flags & 1) v = (v > 0.0f) ? (v * v) : 0.0f;
            ulong oIdx = (ulong)(bStart + t) * uint(p.rows) + uint(r);
            if (p.flags & 2) out[oIdx] += v;
            else out[oIdx] = v;
        }
    }
}

struct NHConvBatchParams {
    int convDim;
    int kSize;
    int inProjOff;
    int inProjStride;
    int batch;
};

// 14) Batched causal depthwise conv1d + bias + SiLU + state update.
// Grid: ((convDim+127)/128, 1, 1), TG: (128, 1, 1).
kernel void nh_conv1d_batch_silu(
    device float* convState       [[buffer(0)]], // [convDim, kSize]
    device const float* inProjB   [[buffer(1)]], // [B, inProjStride]
    device const float* convW     [[buffer(2)]], // [convDim, kSize]
    device const float* convB     [[buffer(3)]], // [convDim]
    device float* outB            [[buffer(4)]], // [B, convDim]
    constant NHConvBatchParams& p [[buffer(5)]],
    uint gid                      [[thread_position_in_grid]])
{
    int ch = int(gid);
    if (ch >= p.convDim) return;
    device float* st = convState + (ulong)ch * uint(p.kSize);
    device const float* wt = convW + (ulong)ch * uint(p.kSize);
    float bias = convB[ch];
    float sBuf[8];
    float wBuf[8];
    for (int k = 0; k < p.kSize; ++k) {
        sBuf[k] = st[k];
        wBuf[k] = wt[k];
    }
    for (int b = 0; b < p.batch; ++b) {
        float acc = bias;
        for (int k = 0; k < p.kSize - 1; ++k) {
            float sv = sBuf[k + 1];
            sBuf[k] = sv;
            acc = fma(sv, wBuf[k], acc);
        }
        float cur = inProjB[(ulong)b * uint(p.inProjStride) + uint(p.inProjOff + ch)];
        sBuf[p.kSize - 1] = cur;
        acc = fma(cur, wBuf[p.kSize - 1], acc);
        outB[(ulong)b * uint(p.convDim) + uint(ch)] = nhx_silu(acc);
    }
    for (int k = 0; k < p.kSize; ++k) st[k] = sBuf[k];
}

struct NHMambaBatchParams {
    int numHeads;
    int headDim;
    int stateSize;
    int nGroups;
    int inter;
    int convDim;
    int inProjStride;
    int batch;
    float dtMin;
    float dtMax;
};

// 15) Batched Mamba-2 selective state scan keeping ssmState[128] in registers s0..s3 across B tokens!
// 1 DRAM load at start, 1 DRAM store at end. Grid: (numHeads, (headDim+3)/4, 1), TG: (128, 1, 1).
kernel void nh_mamba2_batch_f32(
    device float* ssmState         [[buffer(0)]], // [numHeads, headDim, stateSize]
    device const float* convOutB   [[buffer(1)]], // [B, convDim]
    device const float* inProjB    [[buffer(2)]], // [B, inProjStride]
    device const float* dtBias     [[buffer(3)]], // [numHeads]
    device const float* aLog       [[buffer(4)]], // [numHeads]
    device const float* D          [[buffer(5)]], // [numHeads]
    device float* outYB            [[buffer(6)]], // [B, inter]
    constant NHMambaBatchParams& p [[buffer(7)]],
    uint2 tg                       [[threadgroup_position_in_grid]],
    uint2 tidv                     [[thread_position_in_threadgroup]])
{
    uint tid = tidv.x;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int h = int(tg.x);
    int d = int(tg.y) * 4 + int(sg);
    if (h >= p.numHeads || d >= p.headDim) return;

    float A = -exp(aLog[h]);
    float dtB = dtBias[h];
    float dSkip = D[h];
    int g = h / (p.numHeads / p.nGroups);
    device float* sRow = ssmState + (ulong)(h * p.headDim + d) * uint(p.stateSize);

    if (p.stateSize <= 128) {
        int l = int(lane);
        float s0 = (l + 0  < p.stateSize) ? sRow[l + 0]  : 0.0f;
        float s1 = (l + 32 < p.stateSize) ? sRow[l + 32] : 0.0f;
        float s2 = (l + 64 < p.stateSize) ? sRow[l + 64] : 0.0f;
        float s3 = (l + 96 < p.stateSize) ? sRow[l + 96] : 0.0f;
        for (int b = 0; b < p.batch; ++b) {
            device const float* ip = inProjB + (ulong)b * uint(p.inProjStride);
            device const float* co = convOutB + (ulong)b * uint(p.convDim);
            float dt = clamp(nhx_softplus(ip[p.inter + p.convDim + h] + dtB), p.dtMin, p.dtMax);
            float dA = exp(dt * A);
            float xv = co[h * p.headDim + d];
            float dtx = dt * xv;
            device const float* Bp = co + p.inter + g * p.stateSize;
            device const float* Cp = co + p.inter + p.nGroups * p.stateSize + g * p.stateSize;
            float yDot = 0.0f;
            if (l + 0  < p.stateSize) { s0 = fma(s0, dA, dtx * Bp[l + 0]);  yDot = fma(s0, Cp[l + 0],  yDot); }
            if (l + 32 < p.stateSize) { s1 = fma(s1, dA, dtx * Bp[l + 32]); yDot = fma(s1, Cp[l + 32], yDot); }
            if (l + 64 < p.stateSize) { s2 = fma(s2, dA, dtx * Bp[l + 64]); yDot = fma(s2, Cp[l + 64], yDot); }
            if (l + 96 < p.stateSize) { s3 = fma(s3, dA, dtx * Bp[l + 96]); yDot = fma(s3, Cp[l + 96], yDot); }
            yDot = simd_sum(yDot);
            if (lane == 0) outYB[(ulong)b * uint(p.inter) + uint(h * p.headDim + d)] = fma(dSkip, xv, yDot);
        }
        if (l + 0  < p.stateSize) sRow[l + 0]  = s0;
        if (l + 32 < p.stateSize) sRow[l + 32] = s1;
        if (l + 64 < p.stateSize) sRow[l + 64] = s2;
        if (l + 96 < p.stateSize) sRow[l + 96] = s3;
        return;
    }

    for (int b = 0; b < p.batch; ++b) {
        device const float* ip = inProjB + (ulong)b * uint(p.inProjStride);
        device const float* co = convOutB + (ulong)b * uint(p.convDim);
        float dt = clamp(nhx_softplus(ip[p.inter + p.convDim + h] + dtB), p.dtMin, p.dtMax);
        float dA = exp(dt * A);
        float xv = co[h * p.headDim + d];
        device const float* Bp = co + p.inter + g * p.stateSize;
        device const float* Cp = co + p.inter + p.nGroups * p.stateSize + g * p.stateSize;
        float yDot = 0.0f;
        for (int n = int(lane); n < p.stateSize; n += 32) {
            float s = sRow[n] * dA + dt * Bp[n] * xv;
            sRow[n] = s;
            yDot = fma(s, Cp[n], yDot);
        }
        yDot = simd_sum(yDot);
        if (lane == 0) outYB[(ulong)b * uint(p.inter) + uint(h * p.headDim + d)] = fma(dSkip, xv, yDot);
    }
}

struct NHGatedNormBatchParams {
    int inter;
    int groupSize;
    int inProjStride;
    int batch;
    float eps;
};

// 16) Batched MambaRMSNormGated: grid (nGroups, B, 1), TG (256, 1, 1).
kernel void nh_mamba_rmsnorm_gated_batch(
    device const float* yB      [[buffer(0)]], // [B, inter]
    device const float* inProjB [[buffer(1)]], // [B, inProjStride]
    device const float* w       [[buffer(2)]], // [inter]
    device float* outB          [[buffer(3)]], // [B, inter]
    constant NHGatedNormBatchParams& p [[buffer(4)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint2 nthr2                 [[threads_per_threadgroup]])
{
    uint nthr = nthr2.x;
    int g = int(tg.x);
    int b = int(tg.y);
    if (b >= p.batch) return;
    threadgroup float sWarp[8];
    threadgroup float sInv;
    int base = g * p.groupSize;
    device const float* yb = yB + (ulong)b * uint(p.inter) + uint(base);
    device const float* zb = inProjB + (ulong)b * uint(p.inProjStride) + uint(base);
    device float* ob = outB + (ulong)b * uint(p.inter) + uint(base);
    float sum = 0.0f;
    for (int i = int(tid); i < p.groupSize; i += int(nthr)) {
        float v = yb[i] * nhx_silu(zb[i]);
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
        float v = yb[i] * nhx_silu(zb[i]);
        ob[i] = v * inv * w[base + i];
    }
}

struct NHRouterBatchParams {
    int numExperts;
    int hidden;
    int topK;
    int normTopk;
    int batch;
    float routedScale;
};

// 17) Batched Sigmoid Top-K router: grid (B, 1, 1), TG (256, 1, 1).
kernel void nh_router_topk_batch_f32(
    device const ushort* gateWBF16 [[buffer(0)]],
    device const float* eBias      [[buffer(1)]],
    device const float* xNormB     [[buffer(2)]], // [B, hidden]
    device int* topIdxB            [[buffer(3)]], // [B, topK]
    device float* topWB            [[buffer(4)]], // [B, topK]
    constant NHRouterBatchParams& p [[buffer(5)]],
    uint tg                        [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint nthr                      [[threads_per_threadgroup]])
{
    int b = int(tg);
    if (b >= p.batch) return;
    device const float* xNorm = xNormB + (ulong)b * uint(p.hidden);
    device int* topIdx = topIdxB + b * p.topK;
    device float* topW = topWB + b * p.topK;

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

struct NHMoEBatchParams {
    int hidden;
    int inter;
    int numExperts;
    int topK;
    int batch;
    int gs;
};

// 18a) Deterministic zero-atomic expert-grouping for a batch (1 TG, 1 thread serial over <=192 entries).
kernel void nh_moe_build_groups(
    device const int* topIdxB   [[buffer(0)]], // [B * topK]
    device const float* topWB   [[buffer(1)]], // [B * topK]
    device int* grpOff          [[buffer(2)]], // [numExperts]
    device int* grpLen          [[buffer(3)]], // [numExperts]
    device int* grpTok          [[buffer(4)]], // [B * topK] token index b
    device int* grpSlot         [[buffer(5)]], // [B * topK] flat slot (b*topK + k)
    device float* grpW          [[buffer(6)]], // [B * topK] routing weight
    constant NHMoEBatchParams& p [[buffer(7)]],
    uint tid                    [[thread_index_in_threadgroup]])
{
    if (tid != 0) return;
    int total = p.batch * p.topK;
    for (int e = 0; e < p.numExperts; ++e) grpLen[e] = 0;
    for (int i = 0; i < total; ++i) {
        int e = topIdxB[i];
        grpLen[e]++;
    }
    int run = 0;
    for (int e = 0; e < p.numExperts; ++e) {
        grpOff[e] = run;
        run += grpLen[e];
        grpLen[e] = 0;
    }
    for (int i = 0; i < total; ++i) {
        int e = topIdxB[i];
        int pos = grpOff[e] + grpLen[e];
        grpLen[e]++;
        grpTok[pos] = i / p.topK;
        grpSlot[pos] = i;
        grpW[pos] = topWB[i];
    }
}

// 18b) Expert-grouped switch_mlp.fc1 + ReLU^2: loads each active expert's row ONCE across all tokens in batch!
// Grid: ((inter+3)/4, numExperts, 1), TG: (128, 1, 1).
kernel void nh_mlx4_moe_fc1_grouped_relu2(
    device const uint* fc1W     [[buffer(0)]],
    device const ushort* fc1S   [[buffer(1)]],
    device const ushort* fc1B   [[buffer(2)]],
    device const float* xNormB  [[buffer(3)]], // [B, hidden]
    device const int* grpOff    [[buffer(4)]],
    device const int* grpLen    [[buffer(5)]],
    device const int* grpTok    [[buffer(6)]],
    device const int* grpSlot   [[buffer(7)]],
    device float* moeActB       [[buffer(8)]], // [B * topK, inter]
    constant NHMoEBatchParams& p [[buffer(9)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint2 tidv                  [[thread_position_in_threadgroup]])
{
    int e = int(tg.y);
    if (e >= p.numExperts) return;
    int gLen = grpLen[e];
    if (gLen == 0) return;

    uint tid = tidv.x;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int r = int(tg.x) * 4 + int(sg);
    if (r >= p.inter) return;

    int gStart = grpOff[e];
    int wordsPerRow = p.hidden >> 3;
    int groupsPerRow = p.hidden / p.gs;
    ulong rowIdx = (ulong)e * uint(p.inter) + uint(r);
    device const uint* wRow = fc1W + rowIdx * uint(wordsPerRow);
    device const ushort* sRow = fc1S + rowIdx * uint(groupsPerRow);
    device const ushort* bRow = fc1B + rowIdx * uint(groupsPerRow);

    bool isGS64 = (p.gs == 64 && (p.hidden & 63) == 0);
    for (int base = 0; base < gLen; base += 16) {
        int cnt = min(16, gLen - base);
        float acc[16];
        for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
        if (isGS64) {
            int groups = p.hidden >> 6;
            for (int g = int(lane >> 3); g < groups; g += 4) {
                int wi = g * 8 + int(lane & 7u);
                uint word = wRow[wi];
                int col = wi << 3;
                float sc = nhx_bf16_to_f32(sRow[g]);
                float bi = nhx_bf16_to_f32(bRow[g]);
                float q0 = float((word >>  0) & 0xfu);
                float q1 = float((word >>  4) & 0xfu);
                float q2 = float((word >>  8) & 0xfu);
                float q3 = float((word >> 12) & 0xfu);
                float q4 = float((word >> 16) & 0xfu);
                float q5 = float((word >> 20) & 0xfu);
                float q6 = float((word >> 24) & 0xfu);
                float q7 = float((word >> 28) & 0xfu);
                for (int t = 0; t < cnt; ++t) {
                    int b = grpTok[gStart + base + t];
                    device const float* xt = xNormB + (ulong)b * uint(p.hidden) + uint(col);
                    float4 x0 = *reinterpret_cast<device const float4*>(xt);
                    float4 x1 = *reinterpret_cast<device const float4*>(xt + 4);
                    float qSum = fma(q0, x0.x, fma(q1, x0.y, fma(q2, x0.z, fma(q3, x0.w,
                                 fma(q4, x1.x, fma(q5, x1.y, fma(q6, x1.z, q7 * x1.w)))))));
                    float xSum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
                    acc[t] = fma(qSum, sc, fma(xSum, bi, acc[t]));
                }
            }
        } else {
            for (int wi = int(lane); wi < wordsPerRow; wi += 32) {
                uint word = wRow[wi];
                int col = wi << 3;
                int g = col / p.gs;
                float sc = nhx_bf16_to_f32(sRow[g]);
                float bi = nhx_bf16_to_f32(bRow[g]);
                for (int t = 0; t < cnt; ++t) {
                    int b = grpTok[gStart + base + t];
                    device const float* xt = xNormB + (ulong)b * uint(p.hidden) + uint(col);
                    float qSum = 0.0f, xSum = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        float xv = xt[j];
                        qSum = fma(float((word >> uint(j << 2)) & 0xfu), xv, qSum);
                        xSum += xv;
                    }
                    acc[t] = fma(qSum, sc, fma(xSum, bi, acc[t]));
                }
            }
        }
        for (int t = 0; t < cnt; ++t) {
            float v = simd_sum(acc[t]);
            if (lane == 0) {
                int slot = grpSlot[gStart + base + t];
                moeActB[(ulong)slot * uint(p.inter) + uint(r)] = (v > 0.0f) ? (v * v) : 0.0f;
            }
        }
    }
}

// 18c) Expert-grouped switch_mlp.fc2 with joint zero-word skip + weight reuse across tokens!
// Writes deterministically into moePartialB[slot, hidden] (no atomics).
// Grid: ((hidden+3)/4, numExperts, 1), TG: (128, 1, 1).
kernel void nh_mlx4_moe_fc2_grouped_sparse(
    device const uint* fc2W     [[buffer(0)]],
    device const ushort* fc2S   [[buffer(1)]],
    device const ushort* fc2B   [[buffer(2)]],
    device const float* moeActB [[buffer(3)]], // [B * topK, inter]
    device const int* grpOff    [[buffer(4)]],
    device const int* grpLen    [[buffer(5)]],
    device const int* grpSlot   [[buffer(6)]],
    device const float* grpW    [[buffer(7)]],
    device float* moePartialB   [[buffer(8)]], // [B * topK, hidden]
    constant NHMoEBatchParams& p [[buffer(9)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint2 tidv                  [[thread_position_in_threadgroup]])
{
    int e = int(tg.y);
    if (e >= p.numExperts) return;
    int gLen = grpLen[e];
    if (gLen == 0) return;

    uint tid = tidv.x;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int r = int(tg.x) * 4 + int(sg);
    if (r >= p.hidden) return;

    int gStart = grpOff[e];
    int wordsPerRow = p.inter >> 3;
    int groupsPerRow = p.inter / p.gs;
    ulong rowIdx = (ulong)e * uint(p.hidden) + uint(r);
    device const uint* wRow = fc2W + rowIdx * uint(wordsPerRow);
    device const ushort* sRow = fc2S + rowIdx * uint(groupsPerRow);
    device const ushort* bRow = fc2B + rowIdx * uint(groupsPerRow);

    bool isGS64 = (p.gs == 64 && (p.inter & 63) == 0);
    for (int base = 0; base < gLen; base += 16) {
        int cnt = min(16, gLen - base);
        float acc[16];
        for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
        if (isGS64) {
            int groups = p.inter >> 6;
            for (int g = int(lane >> 3); g < groups; g += 4) {
                int wi = g * 8 + int(lane & 7u);
                int col = wi << 3;
                float anyNZ = 0.0f;
                for (int t = 0; t < cnt; ++t) {
                    int slot = grpSlot[gStart + base + t];
                    device const float* at = moeActB + (ulong)slot * uint(p.inter) + uint(col);
                    float4 a0 = *reinterpret_cast<device const float4*>(at);
                    float4 a1 = *reinterpret_cast<device const float4*>(at + 4);
                    anyNZ += (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                }
                if (anyNZ == 0.0f) continue; // bit-exact since ReLU^2 >= 0!
                uint word = wRow[wi];
                float sc = nhx_bf16_to_f32(sRow[g]);
                float bi = nhx_bf16_to_f32(bRow[g]);
                float q0 = float((word >>  0) & 0xfu);
                float q1 = float((word >>  4) & 0xfu);
                float q2 = float((word >>  8) & 0xfu);
                float q3 = float((word >> 12) & 0xfu);
                float q4 = float((word >> 16) & 0xfu);
                float q5 = float((word >> 20) & 0xfu);
                float q6 = float((word >> 24) & 0xfu);
                float q7 = float((word >> 28) & 0xfu);
                for (int t = 0; t < cnt; ++t) {
                    int slot = grpSlot[gStart + base + t];
                    device const float* at = moeActB + (ulong)slot * uint(p.inter) + uint(col);
                    float4 a0 = *reinterpret_cast<device const float4*>(at);
                    float4 a1 = *reinterpret_cast<device const float4*>(at + 4);
                    float sSum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                    if (sSum == 0.0f) continue;
                    float qSum = fma(q0, a0.x, fma(q1, a0.y, fma(q2, a0.z, fma(q3, a0.w,
                                 fma(q4, a1.x, fma(q5, a1.y, fma(q6, a1.z, q7 * a1.w)))))));
                    acc[t] = fma(qSum, sc, fma(sSum, bi, acc[t]));
                }
            }
        } else {
            for (int wi = int(lane); wi < wordsPerRow; wi += 32) {
                uint word = wRow[wi];
                int col = wi << 3;
                int g = col / p.gs;
                float sc = nhx_bf16_to_f32(sRow[g]);
                float bi = nhx_bf16_to_f32(bRow[g]);
                for (int t = 0; t < cnt; ++t) {
                    int slot = grpSlot[gStart + base + t];
                    device const float* at = moeActB + (ulong)slot * uint(p.inter) + uint(col);
                    float qSum = 0.0f, sSum = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        float av = at[j];
                        qSum = fma(float((word >> uint(j << 2)) & 0xfu), av, qSum);
                        sSum += av;
                    }
                    acc[t] = fma(qSum, sc, fma(sSum, bi, acc[t]));
                }
            }
        }
        for (int t = 0; t < cnt; ++t) {
            float v = simd_sum(acc[t]);
            if (lane == 0) {
                int slot = grpSlot[gStart + base + t];
                float ew = grpW[gStart + base + t];
                moePartialB[(ulong)slot * uint(p.hidden) + uint(r)] = ew * v;
            }
        }
    }
}

// 18d) Deterministic MoE partial reduction into residual dXB: grid ((hidden+127)/128, B, 1), TG (128, 1, 1).
kernel void nh_moe_reduce_batch(
    device const float* moePartialB [[buffer(0)]], // [B * topK, hidden]
    device float* xB                [[buffer(1)]], // [B, hidden]
    constant NHMoEBatchParams& p    [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    int r = int(gid.x);
    int b = int(gid.y);
    if (r >= p.hidden || b >= p.batch) return;
    float acc = 0.0f;
    for (int k = 0; k < p.topK; ++k) {
        acc += moePartialB[(ulong)(b * p.topK + k) * uint(p.hidden) + uint(r)];
    }
    xB[(ulong)b * uint(p.hidden) + uint(r)] += acc;
}

// 19a) Batched KV cache append (FP16): grid ((kvDim+127)/128, B, 1), TG (128, 1, 1).
kernel void nh_kv_append_batch_fp16(
    device const float* kB  [[buffer(0)]], // [B, kvDim]
    device const float* vB  [[buffer(1)]], // [B, kvDim]
    device half* kCache     [[buffer(2)]],
    device half* vCache     [[buffer(3)]],
    constant NHNoPEGQAParams& p [[buffer(4)]],
    uint2 gid               [[thread_position_in_grid]])
{
    int kvDim = p.numKVHeads * p.headDim;
    int i = int(gid.x);
    int b = int(gid.y);
    if (i >= kvDim || b >= p.batch) return;
    ulong src = (ulong)b * uint(kvDim) + uint(i);
    ulong dst = (ulong)(p.pos + b) * uint(kvDim) + uint(i);
    kCache[dst] = half(kB[src]);
    vCache[dst] = half(vB[src]);
}

// 19b) Batched causal NoPE GQA prefill (barrier-free float4/half4 per simdgroup!).
// Grid: ((numQHeads+3)/4, B, 1), TG: (128, 1, 1) -> 4 Q heads per TG, 1 simdgroup per (b, h).
kernel void nh_nope_gqa_prefill_batch_fp16(
    device const float* qB  [[buffer(0)]], // [B, qDim]
    device const half* kCache [[buffer(1)]],
    device const half* vCache [[buffer(2)]],
    device float* outB      [[buffer(3)]], // [B, qDim]
    constant NHNoPEGQAParams& p [[buffer(4)]],
    uint2 tg                [[threadgroup_position_in_grid]],
    uint lane               [[thread_index_in_simdgroup]],
    uint sg                 [[simdgroup_index_in_threadgroup]])
{
    int h = int(tg.x) * 4 + int(sg);
    int b = int(tg.y);
    if (h >= p.numQHeads || b >= p.batch) return;
    int kvh = h / (p.numQHeads / p.numKVHeads);
    int qDim = p.numQHeads * p.headDim;
    int kvDim = p.numKVHeads * p.headDim;
    int seqLen = p.pos + b + 1;

    if (p.headDim == 128) {
        int d4 = int(lane) << 2;
        float4 q4 = *reinterpret_cast<device const float4*>(qB + (ulong)b * uint(qDim) + uint(h * 128 + d4));
        float maxS = -1e30f;
        float sumE = 0.0f;
        float4 oAcc = float4(0.0f);
        for (int t = 0; t < seqLen; ++t) {
            ulong base = (ulong)t * uint(kvDim) + uint(kvh * 128 + d4);
            float4 k4 = float4(*reinterpret_cast<device const half4*>(kCache + base));
            float4 v4 = float4(*reinterpret_cast<device const half4*>(vCache + base));
            float dot = simd_sum(q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w);
            float score = dot * p.scale;
            float newM = max(maxS, score);
            float corr = (t == 0) ? 0.0f : exp(maxS - newM);
            float e = exp(score - newM);
            sumE = fma(sumE, corr, e);
            oAcc = oAcc * corr + e * v4;
            maxS = newM;
        }
        float invSum = 1.0f / max(sumE, 1e-20f);
        *reinterpret_cast<device float4*>(outB + (ulong)b * uint(qDim) + uint(h * 128 + d4)) = oAcc * invSum;
        return;
    }

    int d0 = int(lane);
    device const float* qRow = qB + (ulong)b * uint(qDim) + uint(h * p.headDim);
    float q0 = (d0 + 0  < p.headDim) ? qRow[d0 + 0]  : 0.0f;
    float q1 = (d0 + 32 < p.headDim) ? qRow[d0 + 32] : 0.0f;
    float q2 = (d0 + 64 < p.headDim) ? qRow[d0 + 64] : 0.0f;
    float q3 = (d0 + 96 < p.headDim) ? qRow[d0 + 96] : 0.0f;
    float maxS = -1e30f;
    float sumE = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int t = 0; t < seqLen; ++t) {
        ulong base = (ulong)t * uint(kvDim) + uint(kvh * p.headDim);
        float pDot = 0.0f;
        if (d0 + 0  < p.headDim) pDot = fma(q0, float(kCache[base + uint(d0 + 0)]),  pDot);
        if (d0 + 32 < p.headDim) pDot = fma(q1, float(kCache[base + uint(d0 + 32)]), pDot);
        if (d0 + 64 < p.headDim) pDot = fma(q2, float(kCache[base + uint(d0 + 64)]), pDot);
        if (d0 + 96 < p.headDim) pDot = fma(q3, float(kCache[base + uint(d0 + 96)]), pDot);
        float score = simd_sum(pDot) * p.scale;
        float newM = max(maxS, score);
        float corr = (t == 0) ? 0.0f : exp(maxS - newM);
        float e = exp(score - newM);
        sumE = fma(sumE, corr, e);
        if (d0 + 0  < p.headDim) o0 = fma(o0, corr, e * float(vCache[base + uint(d0 + 0)]));
        if (d0 + 32 < p.headDim) o1 = fma(o1, corr, e * float(vCache[base + uint(d0 + 32)]));
        if (d0 + 64 < p.headDim) o2 = fma(o2, corr, e * float(vCache[base + uint(d0 + 64)]));
        if (d0 + 96 < p.headDim) o3 = fma(o3, corr, e * float(vCache[base + uint(d0 + 96)]));
        maxS = newM;
    }
    float invSum = 1.0f / max(sumE, 1e-20f);
    device float* oRow = outB + (ulong)b * uint(qDim) + uint(h * p.headDim);
    if (d0 + 0  < p.headDim) oRow[d0 + 0]  = o0 * invSum;
    if (d0 + 32 < p.headDim) oRow[d0 + 32] = o1 * invSum;
    if (d0 + 64 < p.headDim) oRow[d0 + 64] = o2 * invSum;
    if (d0 + 96 < p.headDim) oRow[d0 + 96] = o3 * invSum;
}
