#include <metal_stdlib>
using namespace metal;

inline float nh_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float nh_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

inline float nh_clamp(float x, float lo, float hi) {
    return clamp(x, lo, hi);
}

inline float nh_half_to_f32(ushort h) {
    return float(as_type<half>(h));
}

// =========================================================================
// 1. MambaRMSNormGated (norm_before_gate = false)
// Grid: (seqLen, nGroups, 1), Threadgroup: (256, 1, 1)
// =========================================================================
struct RMSNormGatedParams {
    int interSize;
    int groupSize;
    float eps;
    int hasZ;
};

kernel void mamba_rmsnorm_gated_f32(
    device const float* x [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RMSNormGatedParams& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]],
    uint2 tgSize2 [[threads_per_threadgroup]])
{
    threadgroup float sWarp[8];
    threadgroup float sInv;

    uint tgSize = tgSize2.x;
    uint t = gid.x;
    uint g = gid.y;
    uint base = t * uint(p.interSize) + g * uint(p.groupSize);
    uint wBase = g * uint(p.groupSize);

    float sumSq = 0.0f;
    for (uint i = tid; i < uint(p.groupSize); i += tgSize) {
        float v = x[base + i];
        if (p.hasZ != 0) {
            v *= nh_silu(z[base + i]);
        }
        out[base + i] = v;
        sumSq = fma(v, v, sumSq);
    }
    sumSq = simd_sum(sumSq);
    if (simdLane == 0) {
        sWarp[simdId] = sumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdId == 0) {
        uint nWarps = tgSize >> 5;
        float v = (simdLane < nWarps) ? sWarp[simdLane] : 0.0f;
        v = simd_sum(v);
        if (simdLane == 0) {
            sInv = rsqrt(v / float(p.groupSize) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sInv;
    for (uint i = tid; i < uint(p.groupSize); i += tgSize) {
        out[base + i] = out[base + i] * inv * weight[wBase + i];
    }
}

// =========================================================================
// 2. Mamba-2 selective_state_update single-step decode
// Grid: (numHeads, headDim/4, 1), Threadgroup: (128, 1, 1) (4 simdgroups)
// =========================================================================
struct MambaStepParams {
    int seqLen;
    int numHeads;
    int headDim;
    int stateSize;
    int nGroups;
    int chunkSize;
    int nChunks;
    float dtMin;
    float dtMax;
};

kernel void mamba2_selective_state_update_f32(
    device float* ssmState [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* B [[buffer(2)]],
    device const float* C [[buffer(3)]],
    device const float* dtRaw [[buffer(4)]],
    device const float* dtBias [[buffer(5)]],
    device const float* ALog [[buffer(6)]],
    device const float* D [[buffer(7)]],
    device float* y [[buffer(8)]],
    constant MambaStepParams& p [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid.x);
    int d = int(gid.y) * 4 + int(simdId);
    if (d >= p.headDim) return;

    int g = h / (p.numHeads / p.nGroups);
    int hd = h * p.headDim + d;

    float aVal = -exp(ALog[h]);
    float dt = nh_clamp(nh_softplus(dtRaw[h] + dtBias[h]), p.dtMin, p.dtMax);
    float dA = exp(dt * aVal);
    float xhd = x[hd];
    float dtx = dt * xhd;

    device float* sRow = ssmState + uint(hd) * uint(p.stateSize);
    device const float* bVec = B + uint(g) * uint(p.stateSize);
    device const float* cVec = C + uint(g) * uint(p.stateSize);

    float acc = 0.0f;
    for (int n = int(simdLane); n < p.stateSize; n += 32) {
        float nv = fma(sRow[n], dA, dtx * bVec[n]);
        sRow[n] = nv;
        acc = fma(nv, cVec[n], acc);
    }
    acc = simd_sum(acc);
    if (simdLane == 0) {
        y[hd] = fma(D[h], xhd, acc);
    }
}

// =========================================================================
// 3. Mamba-2 sequential scan baseline (register-resident state <= 128)
// Grid: (numHeads, headDim/4, 1), Threadgroup: (128, 1, 1)
// =========================================================================
kernel void mamba2_seq_scan_f32(
    device const float* x [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device const float* C [[buffer(2)]],
    device const float* dtRaw [[buffer(3)]],
    device const float* dtBias [[buffer(4)]],
    device const float* ALog [[buffer(5)]],
    device const float* D [[buffer(6)]],
    device float* ssmState [[buffer(7)]],
    device float* y [[buffer(8)]],
    constant MambaStepParams& p [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid.x);
    int d = int(gid.y) * 4 + int(simdId);
    if (d >= p.headDim) return;

    int g = h / (p.numHeads / p.nGroups);
    float aVal = -exp(ALog[h]);
    float dtB = dtBias[h];
    float dSkip = D[h];
    uint nStride = uint(p.nGroups * p.stateSize);
    uint hStride = uint(p.numHeads * p.headDim);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int lane = int(simdLane);
    for (int t = 0; t < p.seqLen; ++t) {
        float dt = nh_clamp(nh_softplus(dtRaw[uint(t) * uint(p.numHeads) + uint(h)] + dtB), p.dtMin, p.dtMax);
        float dA = exp(dt * aVal);
        float xhd = x[uint(t) * hStride + uint(h * p.headDim + d)];
        float dtx = dt * xhd;
        device const float* bVec = B + uint(t) * nStride + uint(g * p.stateSize);
        device const float* cVec = C + uint(t) * nStride + uint(g * p.stateSize);
        float acc = 0.0f;
        if (lane + 0  < p.stateSize) { s0 = fma(s0, dA, dtx * bVec[lane + 0]);  acc = fma(s0, cVec[lane + 0], acc); }
        if (lane + 32 < p.stateSize) { s1 = fma(s1, dA, dtx * bVec[lane + 32]); acc = fma(s1, cVec[lane + 32], acc); }
        if (lane + 64 < p.stateSize) { s2 = fma(s2, dA, dtx * bVec[lane + 64]); acc = fma(s2, cVec[lane + 64], acc); }
        if (lane + 96 < p.stateSize) { s3 = fma(s3, dA, dtx * bVec[lane + 96]); acc = fma(s3, cVec[lane + 96], acc); }
        acc = simd_sum(acc);
        if (lane == 0) {
            y[uint(t) * hStride + uint(h * p.headDim + d)] = fma(dSkip, xhd, acc);
        }
    }
    device float* sRow = ssmState + uint(h * p.headDim + d) * uint(p.stateSize);
    if (lane + 0  < p.stateSize) sRow[lane + 0]  = s0;
    if (lane + 32 < p.stateSize) sRow[lane + 32] = s1;
    if (lane + 64 < p.stateSize) sRow[lane + 64] = s2;
    if (lane + 96 < p.stateSize) sRow[lane + 96] = s3;
}

// =========================================================================
// 4. Mamba-2 SSD chunk-128 prefill using Metal simdgroup_matrix (8x8 MMA)
// =========================================================================

kernel void mamba2_ssd_prep_f32(
    device const float* dtRaw [[buffer(0)]],
    device const float* dtBias [[buffer(1)]],
    device const float* ALog [[buffer(2)]],
    device float* dtPad [[buffer(3)]],
    device float* aCum [[buffer(4)]],
    device float* stateDecayOut [[buffer(5)]],
    device float* decayStates [[buffer(6)]],
    device float* chunkDecay [[buffer(7)]],
    constant MambaStepParams& p [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float sVal[128];
    int c = int(gid.x);
    int h = int(gid.y);
    int l = int(tid);
    int Q = p.chunkSize;
    int t = c * Q + l;

    float dt = 0.0f;
    float aDt = 0.0f;
    if (l < Q && t < p.seqLen) {
        dt = nh_clamp(nh_softplus(dtRaw[uint(t) * uint(p.numHeads) + uint(h)] + dtBias[h]), p.dtMin, p.dtMax);
        float aH = -exp(ALog[h]);
        aDt = aH * dt;
    }
    sVal[l] = aDt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = 1; off < 128; off <<= 1) {
        float prev = (l >= off) ? sVal[l - off] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (l >= off) sVal[l] += prev;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint base = uint(c * p.numHeads + h) * uint(Q);
    if (l < Q) {
        float aEnd = sVal[Q - 1];
        float ac = sVal[l];
        dtPad[base + uint(l)] = dt;
        aCum[base + uint(l)] = ac;
        stateDecayOut[base + uint(l)] = (t < p.seqLen) ? exp(ac) : 0.0f;
        decayStates[base + uint(l)] = (t < p.seqLen) ? exp(aEnd - ac) : 0.0f;
        if (l == Q - 1) {
            chunkDecay[c * p.numHeads + h] = exp(aEnd);
        }
    }
}

// Intra-chunk M = tril(C @ B^T) * exp(aCum[l] - aCum[s]) via simdgroup_float8x8
// Grid: ((Q+15)/16, (Q+15)/16, nChunks * numHeads), Threadgroup: (128, 1, 1) (4 simdgroups = 2x2 of 8x8)
kernel void mamba2_ssd_gram_cb_mma(
    device const float* B [[buffer(0)]],
    device const float* C [[buffer(1)]],
    device const float* aCum [[buffer(2)]],
    device float* M [[buffer(3)]],
    constant MambaStepParams& p [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]])
{
    int hc = int(gid.z);
    int c = hc / p.numHeads;
    int h = hc - c * p.numHeads;
    int g = h / (p.numHeads / p.nGroups);
    int Q = p.chunkSize;
    int rowBase = int(gid.y) * 16;
    int colBase = int(gid.x) * 16;
    if (colBase > rowBase + 15) return;

    threadgroup float sC[16 * 16];
    threadgroup float sB[16 * 16]; // stored transposed [16(k), 16(col)] for simdgroup_multiply_accumulate
    threadgroup float sOut[16 * 16];

    uint sgR = (simdId >> 1) * 8u;
    uint sgC = (simdId & 1u) * 8u;
    simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);

    uint nStride = uint(p.nGroups * p.stateSize);
    int tStart = c * Q;

    for (int k0 = 0; k0 < p.stateSize; k0 += 16) {
        for (uint i = tid; i < 256u; i += 128u) {
            uint lr = i >> 4;
            uint lk = i & 15u;
            int tr = tStart + rowBase + int(lr);
            int tc = tStart + colBase + int(lr);
            int kk = k0 + int(lk);
            sC[lr * 16u + lk] = (rowBase + int(lr) < Q && tr < p.seqLen && kk < p.stateSize)
                ? C[uint(tr) * nStride + uint(g * p.stateSize + kk)] : 0.0f;
            sB[lk * 16u + lr] = (colBase + int(lr) < Q && tc < p.seqLen && kk < p.stateSize)
                ? B[uint(tc) * nStride + uint(g * p.stateSize + kk)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 aMat, bMat;
        simdgroup_load(aMat, &sC[sgR * 16u], 16u);
        simdgroup_load(bMat, &sB[sgC], 16u);
        simdgroup_multiply_accumulate(acc, aMat, bMat, acc);
        simdgroup_load(aMat, &sC[sgR * 16u + 8u], 16u);
        simdgroup_load(bMat, &sB[8u * 16u + sgC], 16u);
        simdgroup_multiply_accumulate(acc, aMat, bMat, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sOut[sgR * 16u + sgC], 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* ac = aCum + uint(hc) * uint(Q);
    device float* mBase = M + uint(hc) * uint(Q) * uint(Q);
    for (uint i = tid; i < 256u; i += 128u) {
        int lr = int(i >> 4);
        int lc = int(i & 15u);
        int r = rowBase + lr;
        int col = colBase + lc;
        if (r < Q && col < Q) {
            float v = 0.0f;
            if (col <= r && tStart + r < p.seqLen && tStart + col < p.seqLen) {
                v = sOut[i] * exp(ac[r] - ac[col]);
            }
            mBase[uint(r * Q + col)] = v;
        }
    }
}

// Local chunk state: localStates[hc, d, n] = (x_scaled^T @ B_decay) via simdgroup_float8x8
// Grid: ((N+15)/16, (D+15)/16, nChunks * numHeads), Threadgroup: (128, 1, 1)
kernel void mamba2_ssd_chunk_states_mma(
    device const float* x [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device const float* dtPad [[buffer(2)]],
    device const float* decayStates [[buffer(3)]],
    device float* localStates [[buffer(4)]],
    constant MambaStepParams& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]])
{
    int hc = int(gid.z);
    int c = hc / p.numHeads;
    int h = hc - c * p.numHeads;
    int g = h / (p.numHeads / p.nGroups);
    int Q = p.chunkSize;
    int dBase = int(gid.y) * 16;
    int nBase = int(gid.x) * 16;

    threadgroup float sX[16 * 16]; // [d(16), s(16)]
    threadgroup float sB[16 * 16]; // [s(16), n(16)]
    threadgroup float sOut[16 * 16];

    uint sgR = (simdId >> 1) * 8u;
    uint sgC = (simdId & 1u) * 8u;
    simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);

    uint hStride = uint(p.numHeads * p.headDim);
    uint nStride = uint(p.nGroups * p.stateSize);
    int tStart = c * Q;
    device const float* dtPtr = dtPad + uint(hc) * uint(Q);
    device const float* dsPtr = decayStates + uint(hc) * uint(Q);

    for (int s0 = 0; s0 < Q; s0 += 16) {
        for (uint i = tid; i < 256u; i += 128u) {
            uint ls = i >> 4;
            uint lc = i & 15u;
            int s = s0 + int(ls);
            int t = tStart + s;
            float dtv = (s < Q && t < p.seqLen) ? dtPtr[s] : 0.0f;
            float dsv = (s < Q && t < p.seqLen) ? dsPtr[s] : 0.0f;
            int dd = dBase + int(lc);
            int nn = nBase + int(lc);
            sX[lc * 16u + ls] = (t < p.seqLen && dd < p.headDim)
                ? x[uint(t) * hStride + uint(h * p.headDim + dd)] * dtv : 0.0f;
            sB[ls * 16u + lc] = (t < p.seqLen && nn < p.stateSize)
                ? B[uint(t) * nStride + uint(g * p.stateSize + nn)] * dsv : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 aMat, bMat;
        simdgroup_load(aMat, &sX[sgR * 16u], 16u);
        simdgroup_load(bMat, &sB[sgC], 16u);
        simdgroup_multiply_accumulate(acc, aMat, bMat, acc);
        simdgroup_load(aMat, &sX[sgR * 16u + 8u], 16u);
        simdgroup_load(bMat, &sB[8u * 16u + sgC], 16u);
        simdgroup_multiply_accumulate(acc, aMat, bMat, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sOut[sgR * 16u + sgC], 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out = localStates + uint(hc) * uint(p.headDim * p.stateSize);
    for (uint i = tid; i < 256u; i += 128u) {
        int dd = dBase + int(i >> 4);
        int nn = nBase + int(i & 15u);
        if (dd < p.headDim && nn < p.stateSize) {
            out[uint(dd * p.stateSize + nn)] = sOut[i];
        }
    }
}

// Inter-chunk recurrence across nChunks.
// Grid: (numHeads, (D*N+255)/256, 1), Threadgroup: (256, 1, 1)
kernel void mamba2_ssd_inter_chunk_f32(
    device const float* localStates [[buffer(0)]],
    device const float* chunkDecay [[buffer(1)]],
    device float* stateIn [[buffer(2)]],
    device float* finalState [[buffer(3)]],
    constant MambaStepParams& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int h = int(gid.x);
    int dn = int(gid.y) * 256 + int(tid);
    int DN = p.headDim * p.stateSize;
    if (dn >= DN) return;

    float s = 0.0f;
    for (int c = 0; c < p.nChunks; ++c) {
        uint off = uint(c * p.numHeads + h) * uint(DN) + uint(dn);
        stateIn[off] = s;
        s = fma(s, chunkDecay[c * p.numHeads + h], localStates[off]);
    }
    finalState[uint(h * DN + dn)] = s;
}

// Fused Y = M @ x_scaled + stateDecayOut * (C @ stateIn^T) + D * x via simdgroup_float8x8
// Grid: ((D+15)/16, (Q+15)/16, nChunks * numHeads), Threadgroup: (128, 1, 1)
kernel void mamba2_ssd_output_mma(
    device const float* M [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* C [[buffer(2)]],
    device const float* stateIn [[buffer(3)]],
    device const float* dtPad [[buffer(4)]],
    device const float* stateDecayOut [[buffer(5)]],
    device const float* D [[buffer(6)]],
    device float* y [[buffer(7)]],
    constant MambaStepParams& p [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]])
{
    int hc = int(gid.z);
    int c = hc / p.numHeads;
    int h = hc - c * p.numHeads;
    int g = h / (p.numHeads / p.nGroups);
    int Q = p.chunkSize;
    int lBase = int(gid.y) * 16;
    int dBase = int(gid.x) * 16;

    threadgroup float sA[16 * 16];
    threadgroup float sB[16 * 16];
    threadgroup float sOutD[16 * 16];
    threadgroup float sOutO[16 * 16];

    uint sgR = (simdId >> 1) * 8u;
    uint sgC = (simdId & 1u) * 8u;
    simdgroup_float8x8 accD = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 accO = simdgroup_float8x8(0.0f);

    uint hStride = uint(p.numHeads * p.headDim);
    uint nStride = uint(p.nGroups * p.stateSize);
    int tStart = c * Q;
    device const float* mBase = M + uint(hc) * uint(Q) * uint(Q);
    device const float* dtPtr = dtPad + uint(hc) * uint(Q);

    for (int s0 = 0; s0 < Q; s0 += 16) {
        for (uint i = tid; i < 256u; i += 128u) {
            uint lr = i >> 4;
            uint lc = i & 15u;
            int ll = lBase + int(lr);
            int ss = s0 + int(lc);
            int ls = s0 + int(lr);
            int dd = dBase + int(lc);
            sA[i] = (ll < Q && ss < Q) ? mBase[uint(ll * Q + ss)] : 0.0f;
            int ts = tStart + ls;
            float dtv = (ls < Q && ts < p.seqLen) ? dtPtr[ls] : 0.0f;
            sB[i] = (ts < p.seqLen && dd < p.headDim)
                ? x[uint(ts) * hStride + uint(h * p.headDim + dd)] * dtv : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 aMat, bMat;
        simdgroup_load(aMat, &sA[sgR * 16u], 16u);
        simdgroup_load(bMat, &sB[sgC], 16u);
        simdgroup_multiply_accumulate(accD, aMat, bMat, accD);
        simdgroup_load(aMat, &sA[sgR * 16u + 8u], 16u);
        simdgroup_load(bMat, &sB[8u * 16u + sgC], 16u);
        simdgroup_multiply_accumulate(accD, aMat, bMat, accD);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* stPtr = stateIn + uint(hc) * uint(p.headDim * p.stateSize);
    for (int n0 = 0; n0 < p.stateSize; n0 += 16) {
        for (uint i = tid; i < 256u; i += 128u) {
            uint lr = i >> 4;
            uint lc = i & 15u;
            int tl = tStart + lBase + int(lr);
            int nn = n0 + int(lc);
            int dd = dBase + int(lr);
            sA[i] = (lBase + int(lr) < Q && tl < p.seqLen && nn < p.stateSize)
                ? C[uint(tl) * nStride + uint(g * p.stateSize + nn)] : 0.0f;
            sB[lc * 16u + lr] = (dd < p.headDim && nn < p.stateSize)
                ? stPtr[uint(dd * p.stateSize + nn)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 aMat, bMat;
        simdgroup_load(aMat, &sA[sgR * 16u], 16u);
        simdgroup_load(bMat, &sB[sgC], 16u);
        simdgroup_multiply_accumulate(accO, aMat, bMat, accO);
        simdgroup_load(aMat, &sA[sgR * 16u + 8u], 16u);
        simdgroup_load(bMat, &sB[8u * 16u + sgC], 16u);
        simdgroup_multiply_accumulate(accO, aMat, bMat, accO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(accD, &sOutD[sgR * 16u + sgC], 16u);
    simdgroup_store(accO, &sOutO[sgR * 16u + sgC], 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* sdo = stateDecayOut + uint(hc) * uint(Q);
    float dH = D[h];
    for (uint i = tid; i < 256u; i += 128u) {
        int l = lBase + int(i >> 4);
        int d = dBase + int(i & 15u);
        int t = tStart + l;
        if (l < Q && t < p.seqLen && d < p.headDim) {
            uint yb = uint(t) * hStride + uint(h * p.headDim + d);
            y[yb] = fma(sdo[l], sOutO[i], fma(dH, x[yb], sOutD[i]));
        }
    }
}

// =========================================================================
// 5. Fused ReLU^2 activation-sparse down_proj MoE kernels
// =========================================================================
struct MoEParams {
    int hidden;
    int inter;
};

kernel void moe_relu2_compact_f32(
    device const float* upOut [[buffer(0)]],
    device int* nzIdx [[buffer(1)]],
    device float* nzVal [[buffer(2)]],
    device int* nzCount [[buffer(3)]],
    constant MoEParams& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]])
{
    threadgroup atomic_int sCount;
    if (tid == 0) atomic_store_explicit(&sCount, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e = gid;
    device const float* u = upOut + e * uint(p.inter);
    device int* idxOut = nzIdx + e * uint(p.inter);
    device float* valOut = nzVal + e * uint(p.inter);

    for (uint j = tid; j < uint(p.inter); j += tgSize) {
        float v = u[j];
        float r = (v > 0.0f) ? (v * v) : 0.0f;
        if (r != 0.0f) {
            int pos = atomic_fetch_add_explicit(&sCount, 1, memory_order_relaxed);
            idxOut[pos] = int(j);
            valOut[pos] = r;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) nzCount[e] = atomic_load_explicit(&sCount, memory_order_relaxed);
}

kernel void moe_relu2_dense_down_f32(
    device const float* upOut [[buffer(0)]],
    device const float* wDownT [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MoEParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int h = int(gid.x);
    int e = int(gid.y);
    if (h >= p.hidden) return;
    device const float* u = upOut + uint(e) * uint(p.inter);
    device const float* w = wDownT + uint(e) * uint(p.inter) * uint(p.hidden) + uint(h);
    float acc = 0.0f;
    for (int j = 0; j < p.inter; ++j) {
        float v = u[j];
        float r = (v > 0.0f) ? (v * v) : 0.0f;
        acc = fma(r, w[uint(j) * uint(p.hidden)], acc);
    }
    out[uint(e) * uint(p.hidden) + uint(h)] = acc * weights[e];
}

kernel void moe_relu2_sparse_down_f32(
    device const int* nzIdx [[buffer(0)]],
    device const float* nzVal [[buffer(1)]],
    device const int* nzCount [[buffer(2)]],
    device const float* wDownT [[buffer(3)]],
    device const float* weights [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant MoEParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    int h = int(gid.x);
    int e = int(gid.y);
    if (h >= p.hidden) return;
    int cnt = nzCount[e];
    device const int* idxPtr = nzIdx + uint(e) * uint(p.inter);
    device const float* valPtr = nzVal + uint(e) * uint(p.inter);
    device const float* wBase = wDownT + uint(e) * uint(p.inter) * uint(p.hidden) + uint(h);
    float acc = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        int j = idxPtr[k];
        acc = fma(valPtr[k], wBase[uint(j) * uint(p.hidden)], acc);
    }
    out[uint(e) * uint(p.hidden) + uint(h)] = acc * weights[e];
}

// =========================================================================
// 6. NoPE GQA Q4 KV Decode
// Grid: (numQHeads, 1, 1), Threadgroup: (128, 1, 1)
// =========================================================================
struct GQAParams {
    int seqLen;
    int numQHeads;
    int numKV;
    int headDim;
    float scale;
};

kernel void nope_gqa_decode_q4_f32(
    device const float* q [[buffer(0)]],
    device const uchar* kC [[buffer(1)]],
    device const ushort* kS [[buffer(2)]],
    device const uchar* vC [[buffer(3)]],
    device const ushort* vS [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant GQAParams& p [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sScores[128];
    int h = int(gid);
    int kvh = h / (p.numQHeads / p.numKV);
    device const float* qVec = q + uint(h * p.headDim);
    uint codeRow = uint(p.numKV * (p.headDim >> 1));
    uint scaleRow = uint(p.numKV * (p.headDim >> 4));
    uint cHeadOff = uint(kvh * (p.headDim >> 1));
    uint sHeadOff = uint(kvh * (p.headDim >> 4));

    float maxS = -1e30f;
    float sumE = 0.0f;
    float oAcc = 0.0f;
    int myDim = int(tid);
    uint myByte = uint(myDim >> 1);
    int myHigh = myDim & 1;
    uint myGrp = uint(myDim >> 4);

    for (int t0 = 0; t0 < p.seqLen; t0 += 128) {
        int lim = min(128, p.seqLen - t0);
        for (int ti = int(simdId); ti < lim; ti += 4) {
            uint t = uint(t0 + ti);
            device const uchar* kp = kC + t * codeRow + cHeadOff;
            device const ushort* ks = kS + t * scaleRow + sHeadOff;
            float dot = 0.0f;
            for (int d = int(simdLane); d < p.headDim; d += 32) {
                uchar b = kp[d >> 1];
                int qn = (d & 1) ? (int(b >> 4) - 8) : (int(b & 0x0f) - 8);
                float kv = float(qn) * nh_half_to_f32(ks[d >> 4]);
                dot = fma(qVec[d], kv, dot);
            }
            dot = simd_sum(dot) * p.scale;
            if (simdLane == 0) sScores[ti] = dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (myDim < p.headDim) {
            for (int ti = 0; ti < lim; ++ti) {
                float sc = sScores[ti];
                float newM = max(maxS, sc);
                float alpha = exp(maxS - newM);
                float pr = exp(sc - newM);
                uint t = uint(t0 + ti);
                uchar vb = vC[t * codeRow + cHeadOff + myByte];
                int vq = myHigh ? (int(vb >> 4) - 8) : (int(vb & 0x0f) - 8);
                float vv = float(vq) * nh_half_to_f32(vS[t * scaleRow + sHeadOff + myGrp]);
                oAcc = fma(pr, vv, oAcc * alpha);
                sumE = sumE * alpha + pr;
                maxS = newM;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (myDim < p.headDim) {
        out[uint(h * p.headDim + myDim)] = oAcc / sumE;
    }
}

// =========================================================================
// 7. Q4_0 & TQ3 Hadamard GEMV
// Grid: ((rows+3)/4, 1, 1), Threadgroup: (128, 1, 1) (4 simdgroups)
// =========================================================================
struct GEMVParams {
    int rows;
    int cols;
    int hadamard;
};

kernel void q4_0_gemv_f32(
    device const uchar* codes [[buffer(0)]],
    device const ushort* scales [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GEMVParams& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]])
{
    int r = int(gid) * 4 + int(simdId);
    if (r >= p.rows) return;
    int blocksPerRow = (p.cols + 31) >> 5;
    float acc = 0.0f;
    for (int b = 0; b < blocksPerRow; ++b) {
        int bi = r * blocksPerRow + b;
        float sc = nh_half_to_f32(scales[bi]);
        int col = b * 32 + int(simdLane);
        if (col < p.cols) {
            uchar byte = codes[bi * 16 + int(simdLane >> 1)];
            int q = (simdLane & 1u) ? (int(byte >> 4) - 8) : (int(byte & 0x0f) - 8);
            acc = fma(float(q) * sc, x[col], acc);
        }
    }
    acc = simd_sum(acc);
    if (simdLane == 0) out[r] = acc;
}

kernel void tq3_hadamard_gemv_f32(
    device const uchar* codes [[buffer(0)]],
    device const ushort* scales [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GEMVParams& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]])
{
    int r = int(gid) * 4 + int(simdId);
    if (r >= p.rows) return;
    int blocksPerRow = (p.cols + 31) >> 5;
    float acc = 0.0f;
    const float invSqrt32 = 0.17677669529663687f;

    for (int b = 0; b < blocksPerRow; ++b) {
        int col = b * 32 + int(simdLane);
        float xv = (col < p.cols) ? x[col] : 0.0f;
        if (p.hadamard != 0) {
            for (uint h = 1; h < 32; h <<= 1) {
                float other = simd_shuffle_xor(xv, h);
                xv = (simdLane & h) ? (other - xv) : (xv + other);
            }
            xv *= invSqrt32;
        }
        int bi = r * blocksPerRow + b;
        float sc = nh_half_to_f32(scales[bi]);
        int elem = bi * 32 + int(simdLane);
        int bit = elem * 3;
        int v = 0;
        for (int bp = 0; bp < 3; ++bp) {
            int biPos = bit + bp;
            v |= int((codes[biPos >> 3] >> (biPos & 7)) & 1u) << bp;
        }
        if (v & 4) v -= 8;
        acc = fma(float(v) * sc, xv, acc);
    }
    acc = simd_sum(acc);
    if (simdLane == 0) out[r] = acc;
}
