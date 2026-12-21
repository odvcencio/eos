#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float q4_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float q4_softcap(float x, float cap) {
    return (cap > 0.0f) ? cap * tanh(x / cap) : x;
}

inline float q4_swiglu_softcap(float g, float u, float gateCap, float upCap) {
    float gc = q4_softcap(g, gateCap);
    float uc = q4_softcap(u, upCap);
    return (gc * q4_sigmoid(gc)) * uc;
}

inline float q4_bf16(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// ---------------------------------------------------------------------------
// 6. BF16 Router + Top-K Selection & BF16 Shared Expert
// ---------------------------------------------------------------------------

struct RouterParams {
    uint hidden;
    uint numExperts;
    uint topK;
    uint tokens;
    uint normalize;
    uint layer;
};

inline void bf16_unpack8(uint4 aw, thread float4 &a0, thread float4 &a1) {
    a0 = as_type<float4>(uint4(aw.x << 16, aw.x & 0xffff0000u, aw.y << 16, aw.y & 0xffff0000u));
    a1 = as_type<float4>(uint4(aw.z << 16, aw.z & 0xffff0000u, aw.w << 16, aw.w & 0xffff0000u));
}

inline void bf16_unpack8_h(uint4 aw, thread half4 &a0, thread half4 &a1) {
    a0 = half4(as_type<float4>(uint4(aw.x << 16, aw.x & 0xffff0000u, aw.y << 16, aw.y & 0xffff0000u)));
    a1 = half4(as_type<float4>(uint4(aw.z << 16, aw.z & 0xffff0000u, aw.w << 16, aw.w & 0xffff0000u)));
}

// B=1 specialized: 2 rows per simdgroup (8 rows/tg -> 32 tgs, shares input cleanly alongside concurrent shared_gate_up!)
kernel void eos_rmoe_router_bf16_b1(
        device const ushort *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *scoresOut [[buffer(2)]],
        constant RouterParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint lane = tid & 31;
    uint row0 = tgid.x * 8u + 2u * (tid >> 5);
    if (row0 >= p.numExperts) return;
    bool valid1 = (row0 + 1u) < p.numExperts;
    uint row1 = valid1 ? (row0 + 1u) : row0;
    device const uint4 *w0 = reinterpret_cast<device const uint4 *>(weight + size_t(row0) * p.hidden);
    device const uint4 *w1 = reinterpret_cast<device const uint4 *>(weight + size_t(row1) * p.hidden);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(input);
    uint vecCols = p.hidden >> 3;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint i = lane; i < vecCols; i += 32u) {
        float4 x0 = x4[2u * i], x1 = x4[2u * i + 1u];
        float4 a0, a1;
        bf16_unpack8(w0[i], a0, a1);
        s0 += dot(a0, x0) + dot(a1, x1);
        if (valid1) {
            bf16_unpack8(w1[i], a0, a1);
            s1 += dot(a0, x0) + dot(a1, x1);
        }
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1);
    if (lane == 0u) {
        scoresOut[row0] = s0;
        if (valid1) scoresOut[row1] = s1;
    }
}

// Register-only zero-barrier B=2..4 BF16 Router MatVec: 1 expert row/warp (4/tg).
// Grid: ((numExperts+3)/4, 1, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_router_bf16_b2_b4(
        device const ushort *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *scoresOut [[buffer(2)]],
        constant RouterParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint lane = tid & 31;
    uint row = tgid.x * 4u + (tid >> 5);
    if (row >= p.numExperts) return;
    uint toks = p.tokens;
    device const uint4 *wv = reinterpret_cast<device const uint4 *>(weight + size_t(row) * p.hidden);
    uint stride4 = p.hidden >> 2;
    device const float4 *x0 = reinterpret_cast<device const float4 *>(input);
    device const float4 *x1 = x0 + stride4;
    device const float4 *x2 = (toks > 2u) ? (x0 + 2u * stride4) : x0;
    device const float4 *x3 = (toks > 3u) ? (x0 + 3u * stride4) : x0;
    uint vecCols = p.hidden >> 3;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint i = lane; i < vecCols; i += 32u) {
        float4 a0, a1;
        bf16_unpack8(wv[i], a0, a1);
        uint xo = 2u * i;
        s0 += dot(a0, x0[xo]) + dot(a1, x0[xo + 1u]);
        s1 += dot(a0, x1[xo]) + dot(a1, x1[xo + 1u]);
        if (toks > 2u) s2 += dot(a0, x2[xo]) + dot(a1, x2[xo + 1u]);
        if (toks > 3u) s3 += dot(a0, x3[xo]) + dot(a1, x3[xo + 1u]);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1);
    if (toks > 2u) s2 = simd_sum(s2);
    if (toks > 3u) s3 = simd_sum(s3);
    if (lane == 0u) {
        scoresOut[size_t(0u) * p.numExperts + row] = s0;
        scoresOut[size_t(1u) * p.numExperts + row] = s1;
        if (toks > 2u) scoresOut[size_t(2u) * p.numExperts + row] = s2;
        if (toks > 3u) scoresOut[size_t(3u) * p.numExperts + row] = s3;
    }
}

// 4-warp Split-K mixed-precision simdgroup_half8x8->float8x8 BF16 Router GEMM!
// 8 rows/tg -> 32 threadgroups for 256 experts (4x higher occupancy vs 8 tgs!), ZERO loop barriers!
// Grid: ((numExperts+7)/8, 1, 1), Threadgroup: (128, 1, 1)
template <uint BN>
inline void router_bf16_mm_impl(
        device const ushort *weight,
        device const float *input,
        device float *scoresOut,
        constant RouterParams &p,
        threadgroup half *shXAll,
        threadgroup half *shWAll,
        uint tid,
        uint2 tgid) {
    uint warp = tid >> 5, lane = tid & 31;
    uint tokBase = tgid.y * BN;
    uint rowBase = tgid.x * 8u;
    uint rLocal = lane >> 2, cWord = lane & 3;
    uint row = rowBase + rLocal;
    bool validRow = row < p.numExperts;
    device const uint4 *wRow = reinterpret_cast<device const uint4 *>(weight + size_t(validRow ? row : 0u) * p.hidden);
    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(input);
    uint stride4 = p.hidden >> 2;

    threadgroup half *shX = shXAll + warp * (BN * 32u);
    threadgroup half *shW = shWAll + warp * 256u;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint v4 = lane & 7, tBase = lane >> 3;
    uint kv = v4 << 2;
    for (uint k = warp * 32u; k < p.hidden; k += 128u) {
        uint k4 = k >> 2;
        #pragma unroll
        for (uint step = 0u; step < BN; step += 4u) {
            uint t = step + tBase;
            uint gt = tokBase + t;
            half4 xv = (gt < p.tokens) ? half4(xBase4[size_t(gt) * stride4 + k4 + v4]) : half4(0.0h);
            shX[(kv + 0u) * BN + t] = xv.x;
            shX[(kv + 1u) * BN + t] = xv.y;
            shX[(kv + 2u) * BN + t] = xv.z;
            shX[(kv + 3u) * BN + t] = xv.w;
        }
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if (validRow) bf16_unpack8_h(wRow[(k >> 3) + cWord], a0, a1);
        threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(shW + rLocal * 32u + cWord * 8u);
        dstW4[0] = a0; dstW4[1] = a1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mW, mX0;
            simdgroup_load(mW, shW + kk, 32);
            simdgroup_load(mX0, shX + kk * BN, BN);
            simdgroup_multiply_accumulate(acc0, mW, mX0, acc0);
            if (BN == 16u) {
                simdgroup_half8x8 mX1;
                simdgroup_load(mX1, shX + kk * BN + 8u, BN);
                simdgroup_multiply_accumulate(acc1, mW, mX1, acc1);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *shOutAll = reinterpret_cast<threadgroup float *>(shWAll);
    threadgroup float *myOut = shOutAll + warp * 128u;
    simdgroup_store(acc0, myOut, BN);
    if (BN == 16u) simdgroup_store(acc1, myOut + 8u, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        for (uint idx = lane; idx < 8u * BN; idx += 32u) {
            uint r = idx & 7u, t = idx >> 3;
            uint outRow = rowBase + r;
            uint gt = tokBase + t;
            if (outRow < p.numExperts && gt < p.tokens) {
                uint sIdx = r * BN + t;
                scoresOut[size_t(gt) * p.numExperts + outRow] =
                    shOutAll[0 * 128u + sIdx] + shOutAll[1 * 128u + sIdx] +
                    shOutAll[2 * 128u + sIdx] + shOutAll[3 * 128u + sIdx];
            }
        }
    }
}

kernel void eos_rmoe_router_bf16_b4(
        device const ushort *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *scoresOut [[buffer(2)]],
        constant RouterParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[4 * 8 * 32];
    threadgroup half shW[4 * 256];
    router_bf16_mm_impl<8u>(weight, input, scoresOut, p, shX, shW, tid, tgid);
}

kernel void eos_rmoe_router_bf16_b8(
        device const ushort *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *scoresOut [[buffer(2)]],
        constant RouterParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[4 * 16 * 32];
    threadgroup half shW[4 * 256];
    router_bf16_mm_impl<16u>(weight, input, scoresOut, p, shX, shW, tid, tgid);
}

// Grid: (tokens, 1, 1), Threadgroup: (256, 1, 1)
// Parallel 8-simdgroup softmax + Top-K expert selection matching CUDA's recurrent_moe_router.cuh!
kernel void eos_rmoe_route_select(
        device const float *scores [[buffer(0)]],
        device int *idsOut [[buffer(1)]],
        device float *weightsOut [[buffer(2)]],
        device atomic_int *status [[buffer(3)]],
        constant RouterParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint tgid [[threadgroup_position_in_grid]]) {
    uint tok = tgid;
    uint warp = tid >> 5;
    uint lane = tid & 31;
    device const float *row = scores + size_t(tok) * p.numExperts;

    float v = -INFINITY;
    if (tid < p.numExperts) {
        v = row[tid];
        if (!isfinite(v)) {
            atomic_fetch_min_explicit(status, int(p.layer * p.numExperts + tid), memory_order_relaxed);
            v = -INFINITY;
        }
    }

    threadgroup float shWarp[8];
    threadgroup int shIdx[8];
    threadgroup float shScalar;
    threadgroup int shPicked;

    // 1. Parallel max across 256 experts
    float wm = simd_max(v);
    if (lane == 0) shWarp[warp] = wm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = -INFINITY;
        for (uint w = 0; w < 8; ++w) m = max(m, shWarp[w]);
        shScalar = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mVal = shScalar;

    // 2. Parallel exp + sum
    float prob = (tid < p.numExperts) ? exp(v - mVal) : 0.0f;
    float ws = simd_sum(prob);
    if (lane == 0) shWarp[warp] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint w = 0; w < 8; ++w) s += shWarp[w];
        shScalar = 1.0f / s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invSum = shScalar;

    float cur = (tid < p.numExperts) ? prob : -2.0f;
    threadgroup float shTopV[64];
    threadgroup int shTopI[64];
    uint kMax = min(p.topK, 8u);
    if (p.topK <= 8u) {
        // Phase A: each of the 8 warps extracts its local top-K in registers (ZERO threadgroup barriers!).
        for (uint k = 0u; k < kMax; ++k) {
            float bv = cur;
            int bi = int(tid);
            #pragma unroll
            for (ushort off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(bv, off);
                int oi = simd_shuffle_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            int winIdx = simd_broadcast_first(bi);
            if (lane == 0u) {
                shTopV[warp * kMax + k] = bv;
                shTopI[warp * kMax + k] = bi;
            }
            if (int(tid) == winIdx) cur = -2.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Phase B: warp 0 merges all 8*K <= 64 candidates in registers (ZERO additional barriers!).
        if (warp == 0u) {
            uint total = 8u * kMax;
            float vA = (lane < total) ? shTopV[lane] : -2.0f;
            int   iA = (lane < total) ? shTopI[lane] : 0x7fffffff;
            float vB = (lane + 32u < total) ? shTopV[lane + 32u] : -2.0f;
            int   iB = (lane + 32u < total) ? shTopI[lane + 32u] : 0x7fffffff;
            float pickedSum = 0.0f;
            float outW[8];
            int   outI[8];
            for (uint k = 0u; k < kMax; ++k) {
                bool pickB = (vB > vA || (vB == vA && iB < iA));
                float bv = pickB ? vB : vA;
                int   bi = pickB ? iB : iA;
                #pragma unroll
                for (ushort off = 16; off > 0; off >>= 1) {
                    float ov = simd_shuffle_down(bv, off);
                    int   oi = simd_shuffle_down(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                int winIdx = simd_broadcast_first(bi);
                if (lane == 0u) {
                    float pOut = bv * invSum;
                    outI[k] = bi;
                    outW[k] = pOut;
                    pickedSum += pOut;
                }
                if (iA == winIdx) vA = -2.0f;
                if (iB == winIdx) vB = -2.0f;
            }
            if (lane == 0u) {
                float scale = (p.normalize != 0u && pickedSum > 0.0f) ? (1.0f / pickedSum) : 1.0f;
                for (uint k = 0u; k < kMax; ++k) {
                    idsOut[tok * p.topK + k] = outI[k];
                    weightsOut[tok * p.topK + k] = outW[k] * scale;
                }
            }
        }
        return;
    }
    float pickedSum = 0.0f;
    for (uint k = 0; k < p.topK; ++k) {
        float bv = cur;
        int bi = int(tid);
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            int oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            shWarp[warp] = bv;
            shIdx[warp] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float best = -1.0f;
            int bestIdx = 0;
            for (uint w = 0; w < 8; ++w) {
                if (shWarp[w] > best || (shWarp[w] == best && shIdx[w] < bestIdx)) {
                    best = shWarp[w];
                    bestIdx = shIdx[w];
                }
            }
            float pOut = best * invSum;
            idsOut[tok * p.topK + k] = bestIdx;
            weightsOut[tok * p.topK + k] = pOut;
            pickedSum += pOut;
            shPicked = bestIdx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == shPicked) cur = -2.0f;
    }
    if (tid == 0 && p.normalize != 0 && pickedSum > 0.0f) {
        float invP = 1.0f / pickedSum;
        for (uint k = 0; k < p.topK; ++k) weightsOut[tok * p.topK + k] *= invP;
    }
}

struct SharedExpertParams {
    uint hidden;
    uint width;
    uint tokens;
    uint overwrite;
    float gateSoftcap;
    float upSoftcap;
};

kernel void eos_rmoe_shared_gate_up_bf16_b1(
        device const ushort *gateW [[buffer(0)]],
        device const ushort *upW [[buffer(1)]],
        device const ushort *scoreW [[buffer(2)]],
        device const float *input [[buffer(3)]],
        device float *actOut [[buffer(4)]],
        device float *coeffOut [[buffer(5)]],
        constant SharedExpertParams &p [[buffer(6)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint lane = tid & 31;
    uint row = tgid.x * 4 + (tid >> 5);
    if (row > p.width) return;
    uint vecCols = p.hidden >> 3;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(input);
    if (row == p.width) {
        device const uint4 *sVec = reinterpret_cast<device const uint4 *>(scoreW);
        float s = 0.0f;
        for (uint i = lane; i < vecCols; i += 32) {
            float4 a0, a1;
            bf16_unpack8(sVec[i], a0, a1);
            s += dot(a0, x4[2 * i]) + dot(a1, x4[2 * i + 1]);
        }
        s = simd_sum(s);
        if (lane == 0) coeffOut[0] = q4_sigmoid(s);
        return;
    }
    device const uint4 *gVec = reinterpret_cast<device const uint4 *>(gateW + size_t(row) * p.hidden);
    device const uint4 *uVec = reinterpret_cast<device const uint4 *>(upW + size_t(row) * p.hidden);
    float gs = 0.0f, us = 0.0f;
    for (uint i = lane; i < vecCols; i += 32) {
        float4 x0 = x4[2 * i], x1 = x4[2 * i + 1];
        float4 a0, a1, b0, b1;
        bf16_unpack8(gVec[i], a0, a1);
        bf16_unpack8(uVec[i], b0, b1);
        gs += dot(a0, x0) + dot(a1, x1);
        us += dot(b0, x0) + dot(b1, x1);
    }
    gs = simd_sum(gs); us = simd_sum(us);
    if (lane == 0) actOut[row] = q4_swiglu_softcap(gs, us, p.gateSoftcap, p.upSoftcap);
}

// Register-only zero-barrier B=2..4 BF16 Shared Gate+Up+Score: 1 row/warp (4/tg).
// Grid: ((width+1+3)/4, 1, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_shared_gate_up_bf16_b2_b4(
        device const ushort *gateW [[buffer(0)]],
        device const ushort *upW [[buffer(1)]],
        device const ushort *scoreW [[buffer(2)]],
        device const float *input [[buffer(3)]],
        device float *actOut [[buffer(4)]],
        device float *coeffOut [[buffer(5)]],
        constant SharedExpertParams &p [[buffer(6)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint lane = tid & 31;
    uint row = tgid.x * 4u + (tid >> 5);
    if (row > p.width) return;
    uint toks = p.tokens;
    uint vecCols = p.hidden >> 3;
    uint stride4 = p.hidden >> 2;
    device const float4 *x0 = reinterpret_cast<device const float4 *>(input);
    device const float4 *x1 = x0 + stride4;
    device const float4 *x2 = (toks > 2u) ? (x0 + 2u * stride4) : x0;
    device const float4 *x3 = (toks > 3u) ? (x0 + 3u * stride4) : x0;

    if (row == p.width) {
        device const uint4 *sVec = reinterpret_cast<device const uint4 *>(scoreW);
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        for (uint i = lane; i < vecCols; i += 32u) {
            float4 a0, a1;
            bf16_unpack8(sVec[i], a0, a1);
            uint xo = 2u * i;
            c0 += dot(a0, x0[xo]) + dot(a1, x0[xo + 1u]);
            c1 += dot(a0, x1[xo]) + dot(a1, x1[xo + 1u]);
            if (toks > 2u) c2 += dot(a0, x2[xo]) + dot(a1, x2[xo + 1u]);
            if (toks > 3u) c3 += dot(a0, x3[xo]) + dot(a1, x3[xo + 1u]);
        }
        c0 = simd_sum(c0); c1 = simd_sum(c1);
        if (toks > 2u) c2 = simd_sum(c2);
        if (toks > 3u) c3 = simd_sum(c3);
        if (lane == 0u) {
            coeffOut[0] = q4_sigmoid(c0);
            coeffOut[1] = q4_sigmoid(c1);
            if (toks > 2u) coeffOut[2] = q4_sigmoid(c2);
            if (toks > 3u) coeffOut[3] = q4_sigmoid(c3);
        }
        return;
    }
    device const uint4 *gVec = reinterpret_cast<device const uint4 *>(gateW + size_t(row) * p.hidden);
    device const uint4 *uVec = reinterpret_cast<device const uint4 *>(upW + size_t(row) * p.hidden);
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (uint i = lane; i < vecCols; i += 32u) {
        float4 a0, a1, b0, b1;
        bf16_unpack8(gVec[i], a0, a1);
        bf16_unpack8(uVec[i], b0, b1);
        uint xo = 2u * i;
        float4 v0 = x0[xo], v1 = x0[xo + 1u];
        g0 += dot(a0, v0) + dot(a1, v1); u0 += dot(b0, v0) + dot(b1, v1);
        v0 = x1[xo]; v1 = x1[xo + 1u];
        g1 += dot(a0, v0) + dot(a1, v1); u1 += dot(b0, v0) + dot(b1, v1);
        if (toks > 2u) {
            v0 = x2[xo]; v1 = x2[xo + 1u];
            g2 += dot(a0, v0) + dot(a1, v1); u2 += dot(b0, v0) + dot(b1, v1);
        }
        if (toks > 3u) {
            v0 = x3[xo]; v1 = x3[xo + 1u];
            g3 += dot(a0, v0) + dot(a1, v1); u3 += dot(b0, v0) + dot(b1, v1);
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (toks > 2u) { g2 = simd_sum(g2); u2 = simd_sum(u2); }
    if (toks > 3u) { g3 = simd_sum(g3); u3 = simd_sum(u3); }
    if (lane == 0u) {
        actOut[size_t(0u) * p.width + row] = q4_swiglu_softcap(g0, u0, p.gateSoftcap, p.upSoftcap);
        actOut[size_t(1u) * p.width + row] = q4_swiglu_softcap(g1, u1, p.gateSoftcap, p.upSoftcap);
        if (toks > 2u) actOut[size_t(2u) * p.width + row] = q4_swiglu_softcap(g2, u2, p.gateSoftcap, p.upSoftcap);
        if (toks > 3u) actOut[size_t(3u) * p.width + row] = q4_swiglu_softcap(g3, u3, p.gateSoftcap, p.upSoftcap);
    }
}

// 4-warp Split-K mixed-precision simdgroup_half8x8->float8x8 Shared Gate+Up BF16 GEMM!
// 8 rows/tg -> 65 threadgroups for width=512 (4x higher occupancy vs 17 tgs!), ZERO loop barriers!
// Grid: ((width+7)/8 + 1, 1, 1), Threadgroup: (128, 1, 1)
template <uint BN>
inline void shared_gate_up_mm_impl(
        device const ushort *gateW,
        device const ushort *upW,
        device const ushort *scoreW,
        device const float *input,
        device float *actOut,
        device float *coeffOut,
        constant SharedExpertParams &p,
        threadgroup half *shXAll,
        threadgroup half *shWAll,
        uint tid,
        uint2 tgid) {
    uint warp = tid >> 5, lane = tid & 31;
    uint tokBase = tgid.y * BN;
    uint rowBase = tgid.x * 8u;
    if (rowBase >= p.width) {
        if (tgid.y != 0u) return;
        uint vecCols = p.hidden >> 3;
        device const uint4 *sVec = reinterpret_cast<device const uint4 *>(scoreW);
        for (uint t = warp; t < p.tokens; t += 4u) {
            device const float4 *x4 = reinterpret_cast<device const float4 *>(input + size_t(t) * p.hidden);
            float s = 0.0f;
            for (uint i = lane; i < vecCols; i += 32u) {
                float4 a0, a1;
                bf16_unpack8(sVec[i], a0, a1);
                s += dot(a0, x4[2 * i]) + dot(a1, x4[2 * i + 1]);
            }
            s = simd_sum(s);
            if (lane == 0u) coeffOut[t] = q4_sigmoid(s);
        }
        return;
    }

    uint rLocal = lane >> 2, cWord = lane & 3;
    uint row = rowBase + rLocal;
    bool validRow = row < p.width;
    device const uint4 *gRow = reinterpret_cast<device const uint4 *>(gateW + size_t(validRow ? row : 0u) * p.hidden);
    device const uint4 *uRow = reinterpret_cast<device const uint4 *>(upW + size_t(validRow ? row : 0u) * p.hidden);
    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(input);
    uint stride4 = p.hidden >> 2;

    threadgroup half *shX = shXAll + warp * (BN * 32u);
    threadgroup half *shW = shWAll + warp * 256u;

    simdgroup_float8x8 gAcc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 gAcc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 uAcc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 uAcc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint v4 = lane & 7, tBase = lane >> 3;
    uint kv = v4 << 2;
    for (uint k = warp * 32u; k < p.hidden; k += 128u) {
        uint k4 = k >> 2;
        #pragma unroll
        for (uint step = 0u; step < BN; step += 4u) {
            uint t = step + tBase;
            uint gt = tokBase + t;
            half4 xv = (gt < p.tokens) ? half4(xBase4[size_t(gt) * stride4 + k4 + v4]) : half4(0.0h);
            shX[(kv + 0u) * BN + t] = xv.x;
            shX[(kv + 1u) * BN + t] = xv.y;
            shX[(kv + 2u) * BN + t] = xv.z;
            shX[(kv + 3u) * BN + t] = xv.w;
        }
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if (validRow) bf16_unpack8_h(gRow[(k >> 3) + cWord], a0, a1);
        threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(shW + rLocal * 32u + cWord * 8u);
        dstW4[0] = a0; dstW4[1] = a1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mW, mX0;
            simdgroup_load(mW, shW + kk, 32);
            simdgroup_load(mX0, shX + kk * BN, BN);
            simdgroup_multiply_accumulate(gAcc0, mW, mX0, gAcc0);
            if (BN == 16u) {
                simdgroup_half8x8 mX1;
                simdgroup_load(mX1, shX + kk * BN + 8u, BN);
                simdgroup_multiply_accumulate(gAcc1, mW, mX1, gAcc1);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (validRow) bf16_unpack8_h(uRow[(k >> 3) + cWord], a0, a1);
        dstW4[0] = a0; dstW4[1] = a1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mW, mX0;
            simdgroup_load(mW, shW + kk, 32);
            simdgroup_load(mX0, shX + kk * BN, BN);
            simdgroup_multiply_accumulate(uAcc0, mW, mX0, uAcc0);
            if (BN == 16u) {
                simdgroup_half8x8 mX1;
                simdgroup_load(mX1, shX + kk * BN + 8u, BN);
                simdgroup_multiply_accumulate(uAcc1, mW, mX1, uAcc1);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *shOutAll = reinterpret_cast<threadgroup float *>(shWAll);
    threadgroup float *myOut = shOutAll + warp * 128u;
    simdgroup_store(gAcc0, myOut, BN);
    if (BN == 16u) simdgroup_store(gAcc1, myOut + 8u, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    uint r0 = lane & 7u, t0 = lane >> 3;
    uint r1 = (lane + 32u) & 7u, t1 = (lane + 32u) >> 3;
    uint r2 = (lane + 64u) & 7u, t2 = (lane + 64u) >> 3;
    uint r3 = (lane + 96u) & 7u, t3 = (lane + 96u) >> 3;
    uint s0 = r0 * BN + t0, s1 = r1 * BN + t1, s2 = r2 * BN + t2, s3 = r3 * BN + t3;
    if (warp == 0u) {
        g0 = shOutAll[s0] + shOutAll[128u + s0] + shOutAll[256u + s0] + shOutAll[384u + s0];
        g1 = shOutAll[s1] + shOutAll[128u + s1] + shOutAll[256u + s1] + shOutAll[384u + s1];
        if (BN == 16u) {
            g2 = shOutAll[s2] + shOutAll[128u + s2] + shOutAll[256u + s2] + shOutAll[384u + s2];
            g3 = shOutAll[s3] + shOutAll[128u + s3] + shOutAll[256u + s3] + shOutAll[384u + s3];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(uAcc0, myOut, BN);
    if (BN == 16u) simdgroup_store(uAcc1, myOut + 8u, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        if (rowBase + r0 < p.width && (tokBase + t0) < p.tokens) {
            float u0 = shOutAll[s0] + shOutAll[128u + s0] + shOutAll[256u + s0] + shOutAll[384u + s0];
            actOut[size_t(tokBase + t0) * p.width + rowBase + r0] = q4_swiglu_softcap(g0, u0, p.gateSoftcap, p.upSoftcap);
        }
        if (rowBase + r1 < p.width && (tokBase + t1) < p.tokens) {
            float u1 = shOutAll[s1] + shOutAll[128u + s1] + shOutAll[256u + s1] + shOutAll[384u + s1];
            actOut[size_t(tokBase + t1) * p.width + rowBase + r1] = q4_swiglu_softcap(g1, u1, p.gateSoftcap, p.upSoftcap);
        }
        if (BN == 16u) {
            if (rowBase + r2 < p.width && (tokBase + t2) < p.tokens) {
                float u2 = shOutAll[s2] + shOutAll[128u + s2] + shOutAll[256u + s2] + shOutAll[384u + s2];
                actOut[size_t(tokBase + t2) * p.width + rowBase + r2] = q4_swiglu_softcap(g2, u2, p.gateSoftcap, p.upSoftcap);
            }
            if (rowBase + r3 < p.width && (tokBase + t3) < p.tokens) {
                float u3 = shOutAll[s3] + shOutAll[128u + s3] + shOutAll[256u + s3] + shOutAll[384u + s3];
                actOut[size_t(tokBase + t3) * p.width + rowBase + r3] = q4_swiglu_softcap(g3, u3, p.gateSoftcap, p.upSoftcap);
            }
        }
    }
}

kernel void eos_rmoe_shared_gate_up_bf16_b4(
        device const ushort *gateW [[buffer(0)]],
        device const ushort *upW [[buffer(1)]],
        device const ushort *scoreW [[buffer(2)]],
        device const float *input [[buffer(3)]],
        device float *actOut [[buffer(4)]],
        device float *coeffOut [[buffer(5)]],
        constant SharedExpertParams &p [[buffer(6)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[4 * 8 * 32];
    threadgroup half shW[4 * 256];
    shared_gate_up_mm_impl<8u>(gateW, upW, scoreW, input, actOut, coeffOut, p, shX, shW, tid, tgid);
}

kernel void eos_rmoe_shared_gate_up_bf16_b8(
        device const ushort *gateW [[buffer(0)]],
        device const ushort *upW [[buffer(1)]],
        device const ushort *scoreW [[buffer(2)]],
        device const float *input [[buffer(3)]],
        device float *actOut [[buffer(4)]],
        device float *coeffOut [[buffer(5)]],
        constant SharedExpertParams &p [[buffer(6)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[4 * 16 * 32];
    threadgroup half shW[4 * 256];
    shared_gate_up_mm_impl<16u>(gateW, upW, scoreW, input, actOut, coeffOut, p, shX, shW, tid, tgid);
}

// B=1 specialized: 2 rows per simdgroup (8 rows/tg), zero arrays!
kernel void eos_rmoe_shared_down_bf16_b1(
        device const ushort *downW [[buffer(0)]],
        device const float *actIn [[buffer(1)]],
        device const float *coeffIn [[buffer(2)]],
        device float *out [[buffer(3)]],
        constant SharedExpertParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint lane = tid & 31;
    uint row0 = tgid.x * 8 + 2 * (tid >> 5);
    if (row0 >= p.hidden) return;
    bool valid1 = (row0 + 1) < p.hidden;
    uint row1 = valid1 ? (row0 + 1) : row0;
    uint vecCols = p.width >> 3;
    device const uint4 *d0 = reinterpret_cast<device const uint4 *>(downW + size_t(row0) * p.width);
    device const uint4 *d1 = reinterpret_cast<device const uint4 *>(downW + size_t(row1) * p.width);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(actIn);
    float s0 = 0.0f, s1 = 0.0f;
    for (uint i = lane; i < vecCols; i += 32) {
        float4 x0 = x4[2 * i], x1 = x4[2 * i + 1];
        float4 a0, a1;
        bf16_unpack8(d0[i], a0, a1);
        s0 += dot(a0, x0) + dot(a1, x1);
        if (valid1) {
            bf16_unpack8(d1[i], a0, a1);
            s1 += dot(a0, x0) + dot(a1, x1);
        }
    }
    float c = coeffIn[0];
    s0 = simd_sum(s0) * c; s1 = simd_sum(s1) * c;
    if (lane == 0) {
        if (p.overwrite != 0) { out[row0] = s0; if (valid1) out[row1] = s1; }
        else { out[row0] += s0; if (valid1) out[row1] += s1; }
    }
}

// Register-only zero-barrier B=2..4 BF16 Shared Down: 1 row/warp (4/tg).
// Grid: ((hidden+3)/4, 1, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_shared_down_bf16_b2_b4(
        device const ushort *downW [[buffer(0)]],
        device const float *actIn [[buffer(1)]],
        device const float *coeffIn [[buffer(2)]],
        device float *out [[buffer(3)]],
        constant SharedExpertParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint lane = tid & 31;
    uint row = tgid.x * 4u + (tid >> 5);
    if (row >= p.hidden) return;
    uint toks = p.tokens;
    uint vecCols = p.width >> 3;
    uint stride4 = p.width >> 2;
    device const uint4 *dv = reinterpret_cast<device const uint4 *>(downW + size_t(row) * p.width);
    device const float4 *x0 = reinterpret_cast<device const float4 *>(actIn);
    device const float4 *x1 = x0 + stride4;
    device const float4 *x2 = (toks > 2u) ? (x0 + 2u * stride4) : x0;
    device const float4 *x3 = (toks > 3u) ? (x0 + 3u * stride4) : x0;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint i = lane; i < vecCols; i += 32u) {
        float4 a0, a1;
        bf16_unpack8(dv[i], a0, a1);
        uint xo = 2u * i;
        s0 += dot(a0, x0[xo]) + dot(a1, x0[xo + 1u]);
        s1 += dot(a0, x1[xo]) + dot(a1, x1[xo + 1u]);
        if (toks > 2u) s2 += dot(a0, x2[xo]) + dot(a1, x2[xo + 1u]);
        if (toks > 3u) s3 += dot(a0, x3[xo]) + dot(a1, x3[xo + 1u]);
    }
    s0 = simd_sum(s0) * coeffIn[0];
    s1 = simd_sum(s1) * coeffIn[1];
    if (toks > 2u) s2 = simd_sum(s2) * coeffIn[2];
    if (toks > 3u) s3 = simd_sum(s3) * coeffIn[3];
    if (lane == 0u) {
        if (p.overwrite != 0u) {
            out[size_t(0u) * p.hidden + row] = s0;
            out[size_t(1u) * p.hidden + row] = s1;
            if (toks > 2u) out[size_t(2u) * p.hidden + row] = s2;
            if (toks > 3u) out[size_t(3u) * p.hidden + row] = s3;
        } else {
            out[size_t(0u) * p.hidden + row] += s0;
            out[size_t(1u) * p.hidden + row] += s1;
            if (toks > 2u) out[size_t(2u) * p.hidden + row] += s2;
            if (toks > 3u) out[size_t(3u) * p.hidden + row] += s3;
        }
    }
}

// K_TILE=64 mixed-precision simdgroup_half8x8->float8x8 Shared Down BF16 GEMM!
// Coalesced float4->half4 shX[BN][64] + hardware transpose_matrix=true, 2x fewer barriers, 5-6 KiB TG!
template <uint BN>
inline void shared_down_mm_impl(
        device const ushort *downW,
        device const float *actIn,
        device const float *coeffIn,
        device float *out,
        constant SharedExpertParams &p,
        threadgroup half *shX,
        threadgroup half *shW,
        uint tid,
        uint2 tgid) {
    uint warp = tid >> 5, lane = tid & 31;
    uint tokBase = tgid.y * BN;
    uint rowBase = tgid.x * 32u + warp * 8u;
    uint rLocal = lane >> 2, cPair = lane & 3;
    uint row = rowBase + rLocal;
    bool validRow = row < p.hidden;
    device const uint4 *dRow = reinterpret_cast<device const uint4 *>(downW + size_t(validRow ? row : 0u) * p.width);
    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(actIn);
    uint stride4 = p.width >> 2;
    threadgroup half *warpW = shW + warp * 512u;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint t0 = tid >> 4, v4 = tid & 15;
    uint kv = v4 << 2;
    for (uint k = 0u; k < p.width; k += 64u) {
        uint k4 = k >> 2;
        uint g0 = tokBase + t0;
        half4 xv0 = (g0 < p.tokens) ? half4(xBase4[size_t(g0) * stride4 + k4 + v4]) : half4(0.0h);
        shX[(kv + 0u) * BN + t0] = xv0.x;
        shX[(kv + 1u) * BN + t0] = xv0.y;
        shX[(kv + 2u) * BN + t0] = xv0.z;
        shX[(kv + 3u) * BN + t0] = xv0.w;
        if (BN == 16u) {
            uint lt1 = t0 + 8u;
            uint g1 = tokBase + lt1;
            half4 xv1 = (g1 < p.tokens) ? half4(xBase4[size_t(g1) * stride4 + k4 + v4]) : half4(0.0h);
            shX[(kv + 0u) * BN + lt1] = xv1.x;
            shX[(kv + 1u) * BN + lt1] = xv1.y;
            shX[(kv + 2u) * BN + lt1] = xv1.z;
            shX[(kv + 3u) * BN + lt1] = xv1.w;
        }
        half4 a0 = half4(0.0h), a1 = half4(0.0h), b0 = half4(0.0h), b1 = half4(0.0h);
        if (validRow) {
            uint wBase = (k >> 3) + cPair * 2u;
            bf16_unpack8_h(dRow[wBase], a0, a1);
            bf16_unpack8_h(dRow[wBase + 1u], b0, b1);
        }
        threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(warpW + rLocal * 64u + cPair * 16u);
        dstW4[0] = a0; dstW4[1] = a1; dstW4[2] = b0; dstW4[3] = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mW, mX0;
            simdgroup_load(mW, warpW + kk, 64);
            simdgroup_load(mX0, shX + kk * BN, BN);
            simdgroup_multiply_accumulate(acc0, mW, mX0, acc0);
            if (BN == 16u) {
                simdgroup_half8x8 mX1;
                simdgroup_load(mX1, shX + kk * BN + 8u, BN);
                simdgroup_multiply_accumulate(acc1, mW, mX1, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *warpOut = reinterpret_cast<threadgroup float *>(warpW);
    simdgroup_store(acc0, warpOut, BN);
    if (BN == 16u) simdgroup_store(acc1, warpOut + 8u, BN);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 8u * BN; idx += 32u) {
        uint r = idx & 7u, t = idx >> 3;
        uint outRow = rowBase + r;
        uint gt = tokBase + t;
        if (outRow < p.hidden && gt < p.tokens) {
            float val = warpOut[r * BN + t] * coeffIn[gt];
            size_t oIdx = size_t(gt) * p.hidden + outRow;
            if (p.overwrite != 0) out[oIdx] = val;
            else out[oIdx] += val;
        }
    }
}

kernel void eos_rmoe_shared_down_bf16_b4(
        device const ushort *downW [[buffer(0)]],
        device const float *actIn [[buffer(1)]],
        device const float *coeffIn [[buffer(2)]],
        device float *out [[buffer(3)]],
        constant SharedExpertParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[8 * 64];
    threadgroup half shW[4 * 512];
    shared_down_mm_impl<8u>(downW, actIn, coeffIn, out, p, shX, shW, tid, tgid);
}

kernel void eos_rmoe_shared_down_bf16_b8(
        device const ushort *downW [[buffer(0)]],
        device const float *actIn [[buffer(1)]],
        device const float *coeffIn [[buffer(2)]],
        device float *out [[buffer(3)]],
        constant SharedExpertParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[16 * 64];
    threadgroup half shW[4 * 512];
    shared_down_mm_impl<16u>(downW, actIn, coeffIn, out, p, shX, shW, tid, tgid);
}

// ---------------------------------------------------------------------------
// 7. TQ3 3-Bit Hadamard Routed Experts (exact parity with CUDA routed_q4.cu!)
// ---------------------------------------------------------------------------

inline float fwht128_simd(float v, threadgroup float *work, uint lane) {
    for (uint step = 1; step < 32; step <<= 1) {
        float other = simd_shuffle_xor(v, ushort(step));
        v = (lane & step) ? (other - v) : (v + other);
    }
    work[lane] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint b0 = lane & 31;
    uint q = lane >> 5;
    float x0 = work[b0];
    float x1 = work[b0 + 32];
    float x2 = work[b0 + 64];
    float x3 = work[b0 + 96];
    float y0 = (q & 1) ? (x0 - x1) : (x0 + x1);
    float y2 = (q & 1) ? (x2 - x3) : (x2 + x3);
    return (q & 2) ? (y0 - y2) : (y0 + y2);
}

struct RotateParams {
    uint cols;
    uint rounds;
    float gateSoftcap;
    float upSoftcap;
};

// Grid: (cols/128, count, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_tq3_rotate(
        device const float *input [[buffer(0)]],
        device float *output [[buffer(1)]],
        device const int *perm [[buffer(2)]],
        device const float *signs1 [[buffer(3)]],
        device const float *signs2 [[buffer(4)]],
        constant RotateParams &p [[buffer(5)]],
        uint lane [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float work[128];
    threadgroup float rotated[128];
    size_t base = size_t(tgid.y) * p.cols + size_t(tgid.x) * 128;
    for (uint r = 0; r < p.rounds; ++r) {
        uint idx = r * 128 + lane;
        int src = perm[idx];
        float v = (r == 0 ? input[base + src] : rotated[src]) * signs1[idx];
        v = fwht128_simd(v, work, lane);
        float out = v * (signs2[idx] * 0.08838834764831845f);
        if (r + 1 == p.rounds) {
            output[base + src] = out;
        } else {
            rotated[src] = out;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Fused SwiGLU + 128-pt FWHT rotation
// Grid: (width/128, routes, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_swiglu_rotate(
        device const float *gateUp [[buffer(0)]],
        device float *output [[buffer(1)]],
        device const int *perm [[buffer(2)]],
        device const float *signs1 [[buffer(3)]],
        device const float *signs2 [[buffer(4)]],
        constant RotateParams &p [[buffer(5)]],
        uint lane [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float work[128];
    threadgroup float rotated[128];
    device const float *expert = gateUp + size_t(tgid.y) * (2 * p.cols);
    uint groupOff = tgid.x * 128;
    device float *dst = output + size_t(tgid.y) * p.cols + groupOff;
    for (uint r = 0; r < p.rounds; ++r) {
        uint idx = r * 128 + lane;
        int src = perm[idx];
        float val;
        if (r == 0) {
            float g = expert[groupOff + src];
            float u = expert[p.cols + groupOff + src];
            val = q4_swiglu_softcap(g, u, p.gateSoftcap, p.upSoftcap);
        } else {
            val = rotated[src];
        }
        float v = fwht128_simd(val * signs1[idx], work, lane);
        float out = v * (signs2[idx] * 0.08838834764831845f);
        if (r + 1 == p.rounds) {
            dst[src] = out;
        } else {
            rotated[src] = out;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct TQ3MatVecParams {
    uint rows;
    uint cols;
    uint weightStride;
    uint inputStride;
    uint topK;
    uint isTQ3; // 1 = FP32 norms, 2 = log8 norms, 0 = Q4
    uint sharedInputPerToken; // 1 for gate_up (slot/topK selects token), 0 for down (slot selects act)
};

struct TQ3GroupParams {
    uint routes;
    uint numExperts;
    uint gateSingleGX;
    uint gatePairGX;
    uint gateMultiGX;
    uint downSingleGX;
    uint downPairGX;
    uint downMultiGX;
};

struct TQ3SingleTile {
    uint expertId;
    uint slot;
};

struct TQ3PairTile {
    uint expertId;
    uint slotA;
    uint slotB;
};

struct TQ3MultiTile {
    uint expertId;
    uint count;    // 3..8
    uint slots[8]; // indices in [0..routes-1]
};

struct TQ3Multi16Tile {
    uint expertId;
    uint count;     // 9..16
    uint slots[16]; // indices in [0..routes-1]
};

// GPU-side zero-atomic 4-bucket deterministic expert route grouper for B > 1!
// Splits routes with ZERO wasted padding into:
//   - singleTiles  (rem == 1): ultra-lean 0-TG coalesced single-expert kernel
//   - pairTiles    (rem == 2): ultra-lean 0-TG zero-barrier pair-expert kernel
//   - multiTiles   (rem 3..8): lean 10 KiB TG simdgroup_half8x8 kernel (0% occupancy regression!)
//   - multi16Tiles (9..16):    12 KiB TG 2x-weight-reuse simdgroup_half8x8 kernel (cnt >= 9 only!)
// Writes 8 indirect dispatch grids (96 bytes):
//   [gateSingle, gatePair, gateMulti, gateMulti16, downSingle, downPair, downMulti, downMulti16].
// Grid: (1, 1, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_tq3_group_routes(
        device const int *routeIDs [[buffer(0)]],
        device TQ3SingleTile *singleTiles [[buffer(1)]],
        device TQ3PairTile *pairTiles [[buffer(2)]],
        device TQ3MultiTile *multiTiles [[buffer(3)]],
        device TQ3Multi16Tile *multi16Tiles [[buffer(4)]],
        device uint *indirectArgs [[buffer(5)]], // 8 x {gx, gy, gz} (96 bytes)
        constant TQ3GroupParams &p [[buffer(6)]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int shIDs[1024];
    for (uint s = tid; s < p.routes; s += 256u) shIDs[s] = routeIDs[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = 0u;
    if (tid < p.numExperts) {
        for (uint s = 0u; s < p.routes; ++s) {
            if (uint(shIDs[s]) == tid) cnt++;
        }
    }
    uint full16 = cnt >> 4;
    uint rem = cnt & 15u;
    uint myM16 = full16 + ((rem >= 9u) ? 1u : 0u);
    uint myM8  = (rem >= 3u && rem <= 8u) ? 1u : 0u;
    uint myPair = (rem == 2u) ? 1u : 0u;
    uint mySingle = (rem == 1u) ? 1u : 0u;

    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint sExcl   = simd_prefix_exclusive_sum(mySingle); uint sTot   = simd_sum(mySingle);
    uint pExcl   = simd_prefix_exclusive_sum(myPair);   uint pTot   = simd_sum(myPair);
    uint mExcl   = simd_prefix_exclusive_sum(myM8);     uint mTot   = simd_sum(myM8);
    uint m16Excl = simd_prefix_exclusive_sum(myM16);    uint m16Tot = simd_sum(myM16);

    threadgroup uint shSTot[8], shSOff[8];
    threadgroup uint shPTot[8], shPOff[8];
    threadgroup uint shMTot[8], shMOff[8];
    threadgroup uint shM16Tot[8], shM16Off[8];
    if (lane == 0u) {
        shSTot[warp] = sTot;
        shPTot[warp] = pTot;
        shMTot[warp] = mTot;
        shM16Tot[warp] = m16Tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint runS = 0u, runP = 0u, runM = 0u, runM16 = 0u;
        for (uint w = 0u; w < 8u; ++w) {
            shSOff[w] = runS;     runS += shSTot[w];
            shPOff[w] = runP;     runP += shPTot[w];
            shMOff[w] = runM;     runM += shMTot[w];
            shM16Off[w] = runM16; runM16 += shM16Tot[w];
        }
        indirectArgs[0]  = p.gateSingleGX; indirectArgs[1]  = runS;   indirectArgs[2]  = 1u;
        indirectArgs[3]  = p.gatePairGX;   indirectArgs[4]  = runP;   indirectArgs[5]  = 1u;
        indirectArgs[6]  = p.gateMultiGX;  indirectArgs[7]  = runM;   indirectArgs[8]  = 1u;
        indirectArgs[9]  = p.gateMultiGX;  indirectArgs[10] = runM16; indirectArgs[11] = 1u;
        indirectArgs[12] = p.downSingleGX; indirectArgs[13] = runS;   indirectArgs[14] = 1u;
        indirectArgs[15] = p.downPairGX;   indirectArgs[16] = runP;   indirectArgs[17] = 1u;
        indirectArgs[18] = p.downMultiGX;  indirectArgs[19] = runM;   indirectArgs[20] = 1u;
        indirectArgs[21] = p.downMultiGX;  indirectArgs[22] = runM16; indirectArgs[23] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (cnt == 0u) return;
    uint m16Base = shM16Off[warp] + m16Excl;
    for (uint t = 0u; t < myM16; ++t) {
        uint subCnt = min(16u, cnt - t * 16u);
        multi16Tiles[m16Base + t].expertId = tid;
        multi16Tiles[m16Base + t].count = subCnt;
    }
    uint m16Cap = myM16 * 16u;
    uint m8Idx = shMOff[warp] + mExcl;
    if (myM8 != 0u) {
        multiTiles[m8Idx].expertId = tid;
        multiTiles[m8Idx].count = rem;
    }
    uint pIdx = shPOff[warp] + pExcl;
    if (myPair != 0u) {
        pairTiles[pIdx].expertId = tid;
    }
    uint sIdx = shSOff[warp] + sExcl;
    if (mySingle != 0u) {
        singleTiles[sIdx].expertId = tid;
    }
    uint seen = 0u;
    for (uint s = 0u; s < p.routes; ++s) {
        if (uint(shIDs[s]) == tid) {
            if (seen < m16Cap) {
                multi16Tiles[m16Base + (seen >> 4)].slots[seen & 15u] = s;
            } else {
                uint r = seen - m16Cap;
                if (myM8 != 0u) {
                    multiTiles[m8Idx].slots[r] = s;
                } else if (myPair != 0u) {
                    if (r == 0u) pairTiles[pIdx].slotA = s;
                    else pairTiles[pIdx].slotB = s;
                } else if (mySingle != 0u) {
                    singleTiles[sIdx].slot = s;
                }
            }
            seen++;
        }
    }
}

// 256-byte L1-resident 64-entry half2 pair LUT for TQ3 dequantization!
// Every 6-bit pair (c0 | (c1 << 3)) unpacks 2 weights in ONE L1 load -> half the bit-extracts,
// ZERO dependent polynomial FMAs, ZERO constant-cache divergence, works for ANY 8 centroids!
inline half4 tq3_pair_lut4(uint p0, uint p1, constant half2 *lut64) {
    return half4(lut64[p0], lut64[p1]);
}

// Dual-row streaming 6-bit-pair-LUT TQ3 32-weight dot product: loads each float4->half4 x ONCE
// from L1 and shares it across both rows (row0 + row1) with ZERO TG memory and ZERO barriers!
inline void tq3_dot32_dual_lut_h(
        uint u0, uint u1, uint u2,
        uint v0, uint v1, uint v2,
        bool hasB, constant half2 *lut64,
        device const float4 *xp,
        thread float &d0, thread float &d1) {
    half a0 = 0.0h, a1 = 0.0h;
    half4 xv;
    xv = half4(xp[0]);
    a0 += dot(tq3_pair_lut4(u0 & 63u, extract_bits(u0, 6u, 6u), lut64), xv);
    if (hasB) a1 += dot(tq3_pair_lut4(v0 & 63u, extract_bits(v0, 6u, 6u), lut64), xv);
    xv = half4(xp[1]);
    a0 += dot(tq3_pair_lut4(extract_bits(u0, 12u, 6u), extract_bits(u0, 18u, 6u), lut64), xv);
    if (hasB) a1 += dot(tq3_pair_lut4(extract_bits(v0, 12u, 6u), extract_bits(v0, 18u, 6u), lut64), xv);
    xv = half4(xp[2]);
    a0 += dot(tq3_pair_lut4(extract_bits(u0, 24u, 6u), (u0 >> 30) | ((u1 & 15u) << 2), lut64), xv);
    if (hasB) a1 += dot(tq3_pair_lut4(extract_bits(v0, 24u, 6u), (v0 >> 30) | ((v1 & 15u) << 2), lut64), xv);
    xv = half4(xp[3]);
    a0 += dot(tq3_pair_lut4(extract_bits(u1, 4u, 6u), extract_bits(u1, 10u, 6u), lut64), xv);
    if (hasB) a1 += dot(tq3_pair_lut4(extract_bits(v1, 4u, 6u), extract_bits(v1, 10u, 6u), lut64), xv);
    xv = half4(xp[4]);
    a0 += dot(tq3_pair_lut4(extract_bits(u1, 16u, 6u), extract_bits(u1, 22u, 6u), lut64), xv);
    if (hasB) a1 += dot(tq3_pair_lut4(extract_bits(v1, 16u, 6u), extract_bits(v1, 22u, 6u), lut64), xv);
    xv = half4(xp[5]);
    a0 += dot(tq3_pair_lut4((u1 >> 28) | ((u2 & 3u) << 4), extract_bits(u2, 2u, 6u), lut64), xv);
    if (hasB) a1 += dot(tq3_pair_lut4((v1 >> 28) | ((v2 & 3u) << 4), extract_bits(v2, 2u, 6u), lut64), xv);
    xv = half4(xp[6]);
    a0 += dot(tq3_pair_lut4(extract_bits(u2, 8u, 6u), extract_bits(u2, 14u, 6u), lut64), xv);
    if (hasB) a1 += dot(tq3_pair_lut4(extract_bits(v2, 8u, 6u), extract_bits(v2, 14u, 6u), lut64), xv);
    xv = half4(xp[7]);
    a0 += dot(tq3_pair_lut4(extract_bits(u2, 20u, 6u), u2 >> 26, lut64), xv);
    if (hasB) a1 += dot(tq3_pair_lut4(extract_bits(v2, 20u, 6u), v2 >> 26, lut64), xv);
    d0 = float(a0);
    d1 = float(a1);
}

inline void tq3_single_expert_impl(
        device const uchar *bank,
        device const float *x,
        device float *out,
        uint expertId,
        uint slot,
        constant float *centroids,
        constant TQ3MatVecParams &p,
        uint tid,
        uint tgidX) {
    uint warp = tid >> 5;
    uint lane = tid & 31;

    device const uchar *weight = bank + size_t(expertId) * p.weightStride;
    uint xIdx = p.sharedInputPerToken ? (slot / p.topK) : slot;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + size_t(xIdx) * p.inputStride);

    uint groups = p.cols >> 7;
    uint subGroups = p.cols >> 5; // 4 * groups (16 for down, 64 for gate_up)
    uint rowBytes = (p.cols * 3) >> 3;
    uint rowUints = rowBytes >> 2; // 3 * subGroups
    device const uint *wU = reinterpret_cast<device const uint *>(weight);
    device const uchar *norms = weight + size_t(p.rows) * rowBytes;
    device const float *fNorms = reinterpret_cast<device const float *>(norms);
    constant float *log8LUT = centroids + 8;
    constant half2 *lut64 = reinterpret_cast<constant half2 *>(centroids + 272);
    bool log8 = (p.isTQ3 == 2u);

    if (groups == 4u) {
        uint halfId = lane >> 4;
        uint subLane = lane & 15;
        uint g = subLane >> 2;
        uint ra = tgidX * 16u + 4u * warp + halfId * 2u;
        if (ra >= p.rows) return;
        bool hasB = (ra + 1u) < p.rows;
        uint rb = hasB ? (ra + 1u) : ra;

        // 3 contiguous unit-stride planes per row: plane0[0..15], plane1[0..15], plane2[0..15]
        device const uint *pa = wU + size_t(ra) * rowUints;
        device const uint *pb = wU + size_t(rb) * rowUints;
        uint u0 = pa[subLane], u1 = pa[16u + subLane], u2 = pa[32u + subLane];
        uint v0 = hasB ? pb[subLane] : 0u, v1 = hasB ? pb[16u + subLane] : 0u, v2 = hasB ? pb[32u + subLane] : 0u;

        float da, db;
        tq3_dot32_dual_lut_h(u0, u1, u2, v0, v1, v2, hasB, lut64, x4 + subLane * 8u, da, db);

        float va = da * (log8 ? log8LUT[norms[ra * 4u + g]] : fNorms[ra * 4u + g]);
        float vb = hasB ? (db * (log8 ? log8LUT[norms[rb * 4u + g]] : fNorms[rb * 4u + g])) : 0.0f;
        va += simd_shuffle_xor(va, ushort(8)); va += simd_shuffle_xor(va, ushort(4));
        va += simd_shuffle_xor(va, ushort(2)); va += simd_shuffle_xor(va, ushort(1));
        vb += simd_shuffle_xor(vb, ushort(8)); vb += simd_shuffle_xor(vb, ushort(4));
        vb += simd_shuffle_xor(vb, ushort(2)); vb += simd_shuffle_xor(vb, ushort(1));
        if (subLane == 0u) {
            out[size_t(slot) * p.rows + ra] = va;
            if (hasB) out[size_t(slot) * p.rows + rb] = vb;
        }
        return;
    }

    uint row0 = tgidX * 8u + 2u * warp;
    if (row0 >= p.rows) return;
    bool valid1 = (row0 + 1u) < p.rows;
    uint r1 = valid1 ? (row0 + 1u) : row0;
    uint gLocal = lane >> 2;
    device const uint *rp0 = wU + size_t(row0) * rowUints;
    device const uint *rp1 = wU + size_t(r1) * rowUints;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint gBase = 0u; gBase < groups; gBase += 8u) {
        uint g = gBase + gLocal;
        bool active = (g < groups);
        uint sIdx = active ? (gBase * 4u + lane) : 0u;
        uint u0 = active ? rp0[sIdx] : 0u;
        uint u1 = active ? rp0[subGroups + sIdx] : 0u;
        uint u2 = active ? rp0[2u * subGroups + sIdx] : 0u;
        uint v0 = (active && valid1) ? rp1[sIdx] : 0u;
        uint v1 = (active && valid1) ? rp1[subGroups + sIdx] : 0u;
        uint v2 = (active && valid1) ? rp1[2u * subGroups + sIdx] : 0u;
        float da, db;
        tq3_dot32_dual_lut_h(u0, u1, u2, v0, v1, v2, active && valid1, lut64, x4 + (active ? (gBase * 32u + lane * 8u) : 0u), da, db);
        if (active) {
            sum0 = fma(da, log8 ? log8LUT[norms[row0 * groups + g]] : fNorms[row0 * groups + g], sum0);
            if (valid1) sum1 = fma(db, log8 ? log8LUT[norms[r1 * groups + g]] : fNorms[r1 * groups + g], sum1);
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (lane == 0u) {
        out[size_t(slot) * p.rows + row0] = sum0;
        if (valid1) out[size_t(slot) * p.rows + r1] = sum1;
    }
}

// B=1 ultra-lean ZERO-TG, ZERO-BARRIER, 1-cycle-LUT Coalesced Dual-Row TQ3 Expert MatVec!
// Grid: ((rows+7)/8, routes, 1) for gate_up; ((rows+15)/16, routes, 1) for down. Threads: (128, 1, 1)
kernel void eos_rmoe_tq3_expert_matvec(
        device const uchar *bank [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device float *out [[buffer(2)]],
        device const int *ids [[buffer(3)]],
        constant float *centroids [[buffer(4)]],
        constant TQ3MatVecParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint slot = tgid.y;
    uint expertId = uint(ids[slot]);
    tq3_single_expert_impl(bank, x, out, expertId, slot, centroids, p, tid, tgid.x);
}

// Indirect B > 1 single-token tiles (cnt == 1): IDENTICAL zero-TG coalesced LUT kernel!
kernel void eos_rmoe_tq3_expert_single(
        device const uchar *bank [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device float *out [[buffer(2)]],
        device const TQ3SingleTile *tiles [[buffer(3)]],
        constant float *centroids [[buffer(4)]],
        constant TQ3MatVecParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    TQ3SingleTile tile = tiles[tgid.y];
    tq3_single_expert_impl(bank, x, out, tile.expertId, tile.slot, centroids, p, tid, tgid.x);
}

// Indirect B > 1 multi-token colliding experts (cnt = 3..8): lean 10 KiB TG Apple GPU Tensor-Core
// simdgroup_half8x8 x simdgroup_half8x8 -> simdgroup_float8x8 TQ3 GEMM!
// Grid (indirect): ((rows+31)/32, nMulti, 1), Threads: (128, 1, 1)
kernel void eos_rmoe_tq3_expert_multi(
        device const uchar *bank [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device float *out [[buffer(2)]],
        device const TQ3MultiTile *tiles [[buffer(3)]],
        constant float *centroids [[buffer(4)]],
        constant TQ3MatVecParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[8 * 128];
    threadgroup half shW[4 * 8 * 128];

    TQ3MultiTile tile = tiles[tgid.y];
    uint cnt = tile.count;
    if (cnt == 0u) return;

    uint warp = tid >> 5;   // 0..3
    uint lane = tid & 31;   // 0..31
    uint rowBase = tgid.x * 32u + warp * 8u;
    uint rLocal = lane >> 2; // 0..7
    uint sub = lane & 3;     // 0..3 (32 weights/lane -> 4 lanes = 1 full 128-weight TQ3 group!)
    uint row = rowBase + rLocal;
    bool validRow = row < p.rows;

    uint groups = p.cols >> 7;
    uint subGroups = p.cols >> 5;
    uint rowBytes = (p.cols * 3) >> 3;
    uint rowUints = rowBytes >> 2;
    device const uchar *weight = bank + size_t(tile.expertId) * p.weightStride;
    device const uint *wRow = reinterpret_cast<device const uint *>(weight) + size_t(validRow ? row : 0u) * rowUints;
    device const uchar *norms = weight + size_t(p.rows) * rowBytes;
    device const float *fNorms = reinterpret_cast<device const float *>(norms);
    constant float *log8LUT = centroids + 8;
    constant half2 *lut64 = reinterpret_cast<constant half2 *>(centroids + 272);
    bool log8 = (p.isTQ3 == 2u);

    uint tA = warp;
    uint tB = warp + 4u;
    bool validA = tA < cnt;
    bool validB = tB < cnt;
    uint slA = validA ? tile.slots[tA] : 0u;
    uint slB = validB ? tile.slots[tB] : 0u;
    uint xiA = p.sharedInputPerToken ? (slA / p.topK) : slA;
    uint xiB = p.sharedInputPerToken ? (slB / p.topK) : slB;

    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(x);
    uint xStride4 = p.inputStride >> 2;
    device const float4 *xpA = xBase4 + size_t(xiA) * xStride4;
    device const float4 *xpB = xBase4 + size_t(xiB) * xStride4;

    threadgroup half *warpW = shW + warp * (8u * 128u);
    threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(warpW + rLocal * 128u + sub * 32u);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint kv = lane << 2;
    for (uint g = 0u; g < groups; ++g) {
        uint xOff = g * 32u + lane;
        half4 xvA = validA ? half4(xpA[xOff]) : half4(0.0h);
        half4 xvB = validB ? half4(xpB[xOff]) : half4(0.0h);
        shX[(kv + 0u) * 8u + tA] = xvA.x;
        shX[(kv + 1u) * 8u + tA] = xvA.y;
        shX[(kv + 2u) * 8u + tA] = xvA.z;
        shX[(kv + 3u) * 8u + tA] = xvA.w;
        shX[(kv + 0u) * 8u + tB] = xvB.x;
        shX[(kv + 1u) * 8u + tB] = xvB.y;
        shX[(kv + 2u) * 8u + tB] = xvB.z;
        shX[(kv + 3u) * 8u + tB] = xvB.w;

        uint sIdx = g * 4u + sub;
        uint u0 = validRow ? wRow[sIdx] : 0u;
        uint u1 = validRow ? wRow[subGroups + sIdx] : 0u;
        uint u2 = validRow ? wRow[2u * subGroups + sIdx] : 0u;
        half norm = validRow ? half(log8 ? log8LUT[norms[row * groups + g]] : fNorms[row * groups + g]) : 0.0h;
        dstW4[0] = tq3_pair_lut4(u0 & 63u, extract_bits(u0, 6u, 6u), lut64) * norm;
        dstW4[1] = tq3_pair_lut4(extract_bits(u0, 12u, 6u), extract_bits(u0, 18u, 6u), lut64) * norm;
        dstW4[2] = tq3_pair_lut4(extract_bits(u0, 24u, 6u), (u0 >> 30) | ((u1 & 15u) << 2), lut64) * norm;
        dstW4[3] = tq3_pair_lut4(extract_bits(u1, 4u, 6u), extract_bits(u1, 10u, 6u), lut64) * norm;
        dstW4[4] = tq3_pair_lut4(extract_bits(u1, 16u, 6u), extract_bits(u1, 22u, 6u), lut64) * norm;
        dstW4[5] = tq3_pair_lut4((u1 >> 28) | ((u2 & 3u) << 4), extract_bits(u2, 2u, 6u), lut64) * norm;
        dstW4[6] = tq3_pair_lut4(extract_bits(u2, 8u, 6u), extract_bits(u2, 14u, 6u), lut64) * norm;
        dstW4[7] = tq3_pair_lut4(extract_bits(u2, 20u, 6u), u2 >> 26, lut64) * norm;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 mW, mX;
            simdgroup_load(mW, warpW + kk, 128);
            simdgroup_load(mX, shX + kk * 8u, 8u);
            simdgroup_multiply_accumulate(acc, mW, mX, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *warpOut = reinterpret_cast<threadgroup float *>(warpW);
    simdgroup_store(acc, warpOut, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint r = idx & 7u;
        uint t = idx >> 3;
        uint outRow = rowBase + r;
        if (outRow < p.rows && t < cnt) {
            out[size_t(tile.slots[t]) * p.rows + outRow] = warpOut[r * 8u + t];
        }
    }
}

// Separate 16-slot TQ3 multi-tile kernel (cnt = 9..16 only): keeps multi8 at peak occupancy
// while reusing dequantized TQ3 weights 2x across 9..16 colliding tokens!
kernel void eos_rmoe_tq3_expert_multi16(
        device const uchar *bank [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device float *out [[buffer(2)]],
        device const TQ3Multi16Tile *tiles [[buffer(3)]],
        constant float *centroids [[buffer(4)]],
        constant TQ3MatVecParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[16 * 128];
    threadgroup half shW[4 * 8 * 128];

    TQ3Multi16Tile tile = tiles[tgid.y];
    uint cnt = tile.count;
    if (cnt == 0u) return;

    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint rowBase = tgid.x * 32u + warp * 8u;
    uint rLocal = lane >> 2;
    uint sub = lane & 3;
    uint row = rowBase + rLocal;
    bool validRow = row < p.rows;

    uint groups = p.cols >> 7;
    uint subGroups = p.cols >> 5;
    uint rowBytes = (p.cols * 3) >> 3;
    uint rowUints = rowBytes >> 2;
    device const uchar *weight = bank + size_t(tile.expertId) * p.weightStride;
    device const uint *wRow = reinterpret_cast<device const uint *>(weight) + size_t(validRow ? row : 0u) * rowUints;
    device const uchar *norms = weight + size_t(p.rows) * rowBytes;
    device const float *fNorms = reinterpret_cast<device const float *>(norms);
    constant float *log8LUT = centroids + 8;
    constant half2 *lut64 = reinterpret_cast<constant half2 *>(centroids + 272);
    bool log8 = (p.isTQ3 == 2u);

    uint tA = warp, tB = warp + 4u, tC = warp + 8u, tD = warp + 12u;
    bool validC = tC < cnt, validD = tD < cnt;
    uint slA = tile.slots[tA], slB = tile.slots[tB];
    uint slC = validC ? tile.slots[tC] : 0u, slD = validD ? tile.slots[tD] : 0u;
    uint xiA = p.sharedInputPerToken ? (slA / p.topK) : slA;
    uint xiB = p.sharedInputPerToken ? (slB / p.topK) : slB;
    uint xiC = p.sharedInputPerToken ? (slC / p.topK) : slC;
    uint xiD = p.sharedInputPerToken ? (slD / p.topK) : slD;

    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(x);
    uint xStride4 = p.inputStride >> 2;
    device const float4 *xpA = xBase4 + size_t(xiA) * xStride4;
    device const float4 *xpB = xBase4 + size_t(xiB) * xStride4;
    device const float4 *xpC = xBase4 + size_t(xiC) * xStride4;
    device const float4 *xpD = xBase4 + size_t(xiD) * xStride4;

    threadgroup half *warpW = shW + warp * (8u * 128u);
    threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(warpW + rLocal * 128u + sub * 32u);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint kv = lane << 2;
    for (uint g = 0u; g < groups; ++g) {
        uint xOff = g * 32u + lane;
        half4 xvA = half4(xpA[xOff]);
        half4 xvB = half4(xpB[xOff]);
        half4 xvC = validC ? half4(xpC[xOff]) : half4(0.0h);
        half4 xvD = validD ? half4(xpD[xOff]) : half4(0.0h);
        shX[(kv + 0u) * 16u + tA] = xvA.x; shX[(kv + 1u) * 16u + tA] = xvA.y;
        shX[(kv + 2u) * 16u + tA] = xvA.z; shX[(kv + 3u) * 16u + tA] = xvA.w;
        shX[(kv + 0u) * 16u + tB] = xvB.x; shX[(kv + 1u) * 16u + tB] = xvB.y;
        shX[(kv + 2u) * 16u + tB] = xvB.z; shX[(kv + 3u) * 16u + tB] = xvB.w;
        shX[(kv + 0u) * 16u + tC] = xvC.x; shX[(kv + 1u) * 16u + tC] = xvC.y;
        shX[(kv + 2u) * 16u + tC] = xvC.z; shX[(kv + 3u) * 16u + tC] = xvC.w;
        shX[(kv + 0u) * 16u + tD] = xvD.x; shX[(kv + 1u) * 16u + tD] = xvD.y;
        shX[(kv + 2u) * 16u + tD] = xvD.z; shX[(kv + 3u) * 16u + tD] = xvD.w;

        uint sIdx = g * 4u + sub;
        uint u0 = validRow ? wRow[sIdx] : 0u;
        uint u1 = validRow ? wRow[subGroups + sIdx] : 0u;
        uint u2 = validRow ? wRow[2u * subGroups + sIdx] : 0u;
        half norm = validRow ? half(log8 ? log8LUT[norms[row * groups + g]] : fNorms[row * groups + g]) : 0.0h;
        dstW4[0] = tq3_pair_lut4(u0 & 63u, extract_bits(u0, 6u, 6u), lut64) * norm;
        dstW4[1] = tq3_pair_lut4(extract_bits(u0, 12u, 6u), extract_bits(u0, 18u, 6u), lut64) * norm;
        dstW4[2] = tq3_pair_lut4(extract_bits(u0, 24u, 6u), (u0 >> 30) | ((u1 & 15u) << 2), lut64) * norm;
        dstW4[3] = tq3_pair_lut4(extract_bits(u1, 4u, 6u), extract_bits(u1, 10u, 6u), lut64) * norm;
        dstW4[4] = tq3_pair_lut4(extract_bits(u1, 16u, 6u), extract_bits(u1, 22u, 6u), lut64) * norm;
        dstW4[5] = tq3_pair_lut4((u1 >> 28) | ((u2 & 3u) << 4), extract_bits(u2, 2u, 6u), lut64) * norm;
        dstW4[6] = tq3_pair_lut4(extract_bits(u2, 8u, 6u), extract_bits(u2, 14u, 6u), lut64) * norm;
        dstW4[7] = tq3_pair_lut4(extract_bits(u2, 20u, 6u), u2 >> 26, lut64) * norm;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 mW, mX0, mX1;
            simdgroup_load(mW, warpW + kk, 128);
            simdgroup_load(mX0, shX + kk * 16u, 16u);
            simdgroup_multiply_accumulate(acc0, mW, mX0, acc0);
            simdgroup_load(mX1, shX + kk * 16u + 8u, 16u);
            simdgroup_multiply_accumulate(acc1, mW, mX1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *warpOut = reinterpret_cast<threadgroup float *>(warpW);
    simdgroup_store(acc0, warpOut, 16u);
    simdgroup_store(acc1, warpOut + 8u, 16u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lane; idx < 128u; idx += 32u) {
        uint r = idx & 7u;
        uint t = idx >> 3;
        uint outRow = rowBase + r;
        if (outRow < p.rows && t < cnt) {
            out[size_t(tile.slots[t]) * p.rows + outRow] = warpOut[r * 16u + t];
        }
    }
}

// Zero-TG, zero-barrier pair colliding-expert TQ3 kernel (cnt == 2, used for B=2 AND B=64 pairs!):
// Unpacks each 3-bit weight ONCE via 1-cycle simd_shuffle LUT and dots against BOTH tokens!
inline void tq3_dot32_pair_lut_h(
        uint u0, uint u1, uint u2,
        constant half2 *lut64,
        device const float4 *xpA,
        device const float4 *xpB,
        thread float &dA, thread float &dB) {
    half aA = 0.0h, aB = 0.0h;
    half4 w;
    w = tq3_pair_lut4(u0 & 63u, extract_bits(u0, 6u, 6u), lut64);
    aA += dot(w, half4(xpA[0])); aB += dot(w, half4(xpB[0]));
    w = tq3_pair_lut4(extract_bits(u0, 12u, 6u), extract_bits(u0, 18u, 6u), lut64);
    aA += dot(w, half4(xpA[1])); aB += dot(w, half4(xpB[1]));
    w = tq3_pair_lut4(extract_bits(u0, 24u, 6u), (u0 >> 30) | ((u1 & 15u) << 2), lut64);
    aA += dot(w, half4(xpA[2])); aB += dot(w, half4(xpB[2]));
    w = tq3_pair_lut4(extract_bits(u1, 4u, 6u), extract_bits(u1, 10u, 6u), lut64);
    aA += dot(w, half4(xpA[3])); aB += dot(w, half4(xpB[3]));
    w = tq3_pair_lut4(extract_bits(u1, 16u, 6u), extract_bits(u1, 22u, 6u), lut64);
    aA += dot(w, half4(xpA[4])); aB += dot(w, half4(xpB[4]));
    w = tq3_pair_lut4((u1 >> 28) | ((u2 & 3u) << 4), extract_bits(u2, 2u, 6u), lut64);
    aA += dot(w, half4(xpA[5])); aB += dot(w, half4(xpB[5]));
    w = tq3_pair_lut4(extract_bits(u2, 8u, 6u), extract_bits(u2, 14u, 6u), lut64);
    aA += dot(w, half4(xpA[6])); aB += dot(w, half4(xpB[6]));
    w = tq3_pair_lut4(extract_bits(u2, 20u, 6u), u2 >> 26, lut64);
    aA += dot(w, half4(xpA[7])); aB += dot(w, half4(xpB[7]));
    dA = float(aA);
    dB = float(aB);
}

// Grid (indirect): ((rows+7)/8, nPair, 1), Threads: (128, 1, 1) -> 8 rows/TG (2 rows/warp, 16 lanes/row).
kernel void eos_rmoe_tq3_expert_pair(
        device const uchar *bank [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device float *out [[buffer(2)]],
        device const TQ3PairTile *tiles [[buffer(3)]],
        constant float *centroids [[buffer(4)]],
        constant TQ3MatVecParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    TQ3PairTile tile = tiles[tgid.y];

    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint halfId = lane >> 4;
    uint subLane = lane & 15;
    uint row = tgid.x * 8u + warp * 2u + halfId;
    bool validRow = row < p.rows;

    uint slotA = tile.slotA;
    uint slotB = tile.slotB;
    uint xiA = p.sharedInputPerToken ? (slotA / p.topK) : slotA;
    uint xiB = p.sharedInputPerToken ? (slotB / p.topK) : slotB;

    uint groups = p.cols >> 7;
    uint subGroups = p.cols >> 5;
    uint rowBytes = (p.cols * 3) >> 3;
    uint rowUints = rowBytes >> 2;
    device const uchar *weight = bank + size_t(tile.expertId) * p.weightStride;
    device const uint *wRow = reinterpret_cast<device const uint *>(weight) + size_t(validRow ? row : 0u) * rowUints;
    device const uchar *norms = weight + size_t(p.rows) * rowBytes;
    device const float *fNorms = reinterpret_cast<device const float *>(norms);
    constant float *log8LUT = centroids + 8;
    constant half2 *lut64 = reinterpret_cast<constant half2 *>(centroids + 272);
    bool log8 = (p.isTQ3 == 2u);

    device const float4 *xA4 = reinterpret_cast<device const float4 *>(x + size_t(xiA) * p.inputStride);
    device const float4 *xB4 = reinterpret_cast<device const float4 *>(x + size_t(xiB) * p.inputStride);

    uint gInit = subLane >> 2;
    uint sub = subLane & 3u;
    float totA = 0.0f, totB = 0.0f;
    for (uint gBase = 0u; gBase < groups; gBase += 4u) {
        uint g = gBase + gInit;
        bool active = validRow && (g < groups);
        uint sIdx = active ? (g * 4u + sub) : 0u;
        uint u0 = active ? wRow[sIdx] : 0u;
        uint u1 = active ? wRow[subGroups + sIdx] : 0u;
        uint u2 = active ? wRow[2u * subGroups + sIdx] : 0u;
        float dA, dB;
        tq3_dot32_pair_lut_h(u0, u1, u2, lut64,
            xA4 + (active ? (g * 32u + sub * 8u) : 0u),
            xB4 + (active ? (g * 32u + sub * 8u) : 0u), dA, dB);
        dA += simd_shuffle_xor(dA, 1u);
        dA += simd_shuffle_xor(dA, 2u);
        dB += simd_shuffle_xor(dB, 1u);
        dB += simd_shuffle_xor(dB, 2u);
        if (active && sub == 0u) {
            float norm = log8 ? log8LUT[norms[size_t(row) * groups + g]] : fNorms[size_t(row) * groups + g];
            totA = fma(dA, norm, totA);
            totB = fma(dB, norm, totB);
        }
    }
    totA += simd_shuffle_xor(totA, 4u);
    totA += simd_shuffle_xor(totA, 8u);
    totB += simd_shuffle_xor(totB, 4u);
    totB += simd_shuffle_xor(totB, 8u);
    if (validRow && subLane == 0u) {
        out[size_t(slotA) * p.rows + row] = totA;
        out[size_t(slotB) * p.rows + row] = totB;
    }
}

// Fused TQ3 Gate + Up + SwiGLU kernels (p.rows = width, total matrix rows = 2 * width).
// Shares rotated input X across gate and up weights and writes post-SwiGLU activations [routes, width],
// halving activation DRAM writes and subsequent FWHT rotation reads on Metal 4.
inline void tq3_gate_up_single_impl(
        device const uchar *bank,
        device const float *x,
        device float *out,
        uint expertId,
        uint slot,
        constant float *centroids,
        constant TQ3MatVecParams &p,
        uint tid,
        uint tgidX) {
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint row = tgidX * 4u + warp;
    if (row >= p.rows) return;

    device const uchar *weight = bank + size_t(expertId) * p.weightStride;
    uint xIdx = p.sharedInputPerToken ? (slot / p.topK) : slot;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + size_t(xIdx) * p.inputStride);

    uint groups = p.cols >> 7;
    uint subGroups = p.cols >> 5;
    uint rowBytes = (p.cols * 3) >> 3;
    uint rowUints = rowBytes >> 2;
    uint totalRows = 2u * p.rows;
    device const uint *wU = reinterpret_cast<device const uint *>(weight);
    device const uchar *norms = weight + size_t(totalRows) * rowBytes;
    device const float *fNorms = reinterpret_cast<device const float *>(norms);
    constant float *log8LUT = centroids + 8;
    constant half2 *lut64 = reinterpret_cast<constant half2 *>(centroids + 272);
    bool log8 = (p.isTQ3 == 2u);

    uint rowG = row;
    uint rowU = p.rows + row;
    device const uint *rpG = wU + size_t(rowG) * rowUints;
    device const uint *rpU = wU + size_t(rowU) * rowUints;
    uint gLocal = lane >> 2;

    float sumG = 0.0f, sumU = 0.0f;
    for (uint gBase = 0u; gBase < groups; gBase += 8u) {
        uint g = gBase + gLocal;
        bool active = (g < groups);
        uint sIdx = active ? (gBase * 4u + lane) : 0u;
        uint u0 = active ? rpG[sIdx] : 0u;
        uint u1 = active ? rpG[subGroups + sIdx] : 0u;
        uint u2 = active ? rpG[2u * subGroups + sIdx] : 0u;
        uint v0 = active ? rpU[sIdx] : 0u;
        uint v1 = active ? rpU[subGroups + sIdx] : 0u;
        uint v2 = active ? rpU[2u * subGroups + sIdx] : 0u;
        float dg, du;
        tq3_dot32_dual_lut_h(u0, u1, u2, v0, v1, v2, active, lut64, x4 + (active ? (gBase * 32u + lane * 8u) : 0u), dg, du);
        if (active) {
            sumG = fma(dg, log8 ? log8LUT[norms[size_t(rowG) * groups + g]] : fNorms[size_t(rowG) * groups + g], sumG);
            sumU = fma(du, log8 ? log8LUT[norms[size_t(rowU) * groups + g]] : fNorms[size_t(rowU) * groups + g], sumU);
        }
    }
    sumG = simd_sum(sumG);
    sumU = simd_sum(sumU);
    if (lane == 0u) {
        out[size_t(slot) * p.rows + row] = (sumG * q4_sigmoid(sumG)) * sumU;
    }
}

kernel void eos_rmoe_tq3_gate_up_matvec(
        device const uchar *bank [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device float *out [[buffer(2)]],
        device const int *ids [[buffer(3)]],
        constant float *centroids [[buffer(4)]],
        constant TQ3MatVecParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint slot = tgid.y;
    uint expertId = uint(ids[slot]);
    tq3_gate_up_single_impl(bank, x, out, expertId, slot, centroids, p, tid, tgid.x);
}

kernel void eos_rmoe_tq3_gate_up_single(
        device const uchar *bank [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device float *out [[buffer(2)]],
        device const TQ3SingleTile *tiles [[buffer(3)]],
        constant float *centroids [[buffer(4)]],
        constant TQ3MatVecParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    TQ3SingleTile tile = tiles[tgid.y];
    tq3_gate_up_single_impl(bank, x, out, tile.expertId, tile.slot, centroids, p, tid, tgid.x);
}

inline void tq3_dot32_gate_up_pair_lut_h(
        uint gu0, uint gu1, uint gu2,
        uint uu0, uint uu1, uint uu2,
        constant half2 *lut64,
        device const float4 *xpA,
        device const float4 *xpB,
        thread float &gA, thread float &gB,
        thread float &uA, thread float &uB) {
    half agA = 0.0h, agB = 0.0h, auA = 0.0h, auB = 0.0h;
#define TQ3_GU_STEP(I, GP0, GP1, UP0, UP1) do { \
        half4 xva = half4(xpA[I]); \
        half4 xvb = half4(xpB[I]); \
        half4 wg = tq3_pair_lut4((GP0), (GP1), lut64); \
        half4 wu = tq3_pair_lut4((UP0), (UP1), lut64); \
        agA += dot(wg, xva); agB += dot(wg, xvb); \
        auA += dot(wu, xva); auB += dot(wu, xvb); \
    } while (0)
    TQ3_GU_STEP(0, gu0 & 63u, extract_bits(gu0, 6u, 6u), uu0 & 63u, extract_bits(uu0, 6u, 6u));
    TQ3_GU_STEP(1, extract_bits(gu0, 12u, 6u), extract_bits(gu0, 18u, 6u), extract_bits(uu0, 12u, 6u), extract_bits(uu0, 18u, 6u));
    TQ3_GU_STEP(2, extract_bits(gu0, 24u, 6u), (gu0 >> 30) | ((gu1 & 15u) << 2), extract_bits(uu0, 24u, 6u), (uu0 >> 30) | ((uu1 & 15u) << 2));
    TQ3_GU_STEP(3, extract_bits(gu1, 4u, 6u), extract_bits(gu1, 10u, 6u), extract_bits(uu1, 4u, 6u), extract_bits(uu1, 10u, 6u));
    TQ3_GU_STEP(4, extract_bits(gu1, 16u, 6u), extract_bits(gu1, 22u, 6u), extract_bits(uu1, 16u, 6u), extract_bits(uu1, 22u, 6u));
    TQ3_GU_STEP(5, (gu1 >> 28) | ((gu2 & 3u) << 4), extract_bits(gu2, 2u, 6u), (uu1 >> 28) | ((uu2 & 3u) << 4), extract_bits(uu2, 2u, 6u));
    TQ3_GU_STEP(6, extract_bits(gu2, 8u, 6u), extract_bits(gu2, 14u, 6u), extract_bits(uu2, 8u, 6u), extract_bits(uu2, 14u, 6u));
    TQ3_GU_STEP(7, extract_bits(gu2, 20u, 6u), gu2 >> 26, extract_bits(uu2, 20u, 6u), uu2 >> 26);
#undef TQ3_GU_STEP
    gA = float(agA); gB = float(agB);
    uA = float(auA); uB = float(auB);
}

kernel void eos_rmoe_tq3_gate_up_pair(
        device const uchar *bank [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device float *out [[buffer(2)]],
        device const TQ3PairTile *tiles [[buffer(3)]],
        constant float *centroids [[buffer(4)]],
        constant TQ3MatVecParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    TQ3PairTile tile = tiles[tgid.y];

    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint halfId = lane >> 4;
    uint subLane = lane & 15;
    uint row = tgid.x * 8u + warp * 2u + halfId;
    bool validRow = row < p.rows;

    uint slotA = tile.slotA;
    uint slotB = tile.slotB;
    uint xiA = p.sharedInputPerToken ? (slotA / p.topK) : slotA;
    uint xiB = p.sharedInputPerToken ? (slotB / p.topK) : slotB;

    uint groups = p.cols >> 7;
    uint subGroups = p.cols >> 5;
    uint rowBytes = (p.cols * 3) >> 3;
    uint rowUints = rowBytes >> 2;
    uint totalRows = 2u * p.rows;
    device const uchar *weight = bank + size_t(tile.expertId) * p.weightStride;
    device const uint *wBase = reinterpret_cast<device const uint *>(weight);
    uint rowG = validRow ? row : 0u;
    uint rowU = validRow ? (p.rows + row) : 0u;
    device const uint *wGRow = wBase + size_t(rowG) * rowUints;
    device const uint *wURow = wBase + size_t(rowU) * rowUints;
    device const uchar *norms = weight + size_t(totalRows) * rowBytes;
    device const float *fNorms = reinterpret_cast<device const float *>(norms);
    constant float *log8LUT = centroids + 8;
    constant half2 *lut64 = reinterpret_cast<constant half2 *>(centroids + 272);
    bool log8 = (p.isTQ3 == 2u);

    device const float4 *xA4 = reinterpret_cast<device const float4 *>(x + size_t(xiA) * p.inputStride);
    device const float4 *xB4 = reinterpret_cast<device const float4 *>(x + size_t(xiB) * p.inputStride);

    uint gInit = subLane >> 2;
    uint sub = subLane & 3u;
    float totGA = 0.0f, totGB = 0.0f, totUA = 0.0f, totUB = 0.0f;
    for (uint gBase = 0u; gBase < groups; gBase += 4u) {
        uint g = gBase + gInit;
        bool active = validRow && (g < groups);
        uint sIdx = active ? (g * 4u + sub) : 0u;
        uint gu0 = active ? wGRow[sIdx] : 0u;
        uint gu1 = active ? wGRow[subGroups + sIdx] : 0u;
        uint gu2 = active ? wGRow[2u * subGroups + sIdx] : 0u;
        uint uu0 = active ? wURow[sIdx] : 0u;
        uint uu1 = active ? wURow[subGroups + sIdx] : 0u;
        uint uu2 = active ? wURow[2u * subGroups + sIdx] : 0u;
        float gA, gB, uA, uB;
        tq3_dot32_gate_up_pair_lut_h(gu0, gu1, gu2, uu0, uu1, uu2, lut64,
            xA4 + (active ? (g * 32u + sub * 8u) : 0u),
            xB4 + (active ? (g * 32u + sub * 8u) : 0u), gA, gB, uA, uB);
        gA += simd_shuffle_xor(gA, 1u); gA += simd_shuffle_xor(gA, 2u);
        gB += simd_shuffle_xor(gB, 1u); gB += simd_shuffle_xor(gB, 2u);
        uA += simd_shuffle_xor(uA, 1u); uA += simd_shuffle_xor(uA, 2u);
        uB += simd_shuffle_xor(uB, 1u); uB += simd_shuffle_xor(uB, 2u);
        if (active && sub == 0u) {
            float normG = log8 ? log8LUT[norms[size_t(rowG) * groups + g]] : fNorms[size_t(rowG) * groups + g];
            float normU = log8 ? log8LUT[norms[size_t(rowU) * groups + g]] : fNorms[size_t(rowU) * groups + g];
            totGA = fma(gA, normG, totGA); totGB = fma(gB, normG, totGB);
            totUA = fma(uA, normU, totUA); totUB = fma(uB, normU, totUB);
        }
    }
    totGA += simd_shuffle_xor(totGA, 4u); totGA += simd_shuffle_xor(totGA, 8u);
    totGB += simd_shuffle_xor(totGB, 4u); totGB += simd_shuffle_xor(totGB, 8u);
    totUA += simd_shuffle_xor(totUA, 4u); totUA += simd_shuffle_xor(totUA, 8u);
    totUB += simd_shuffle_xor(totUB, 4u); totUB += simd_shuffle_xor(totUB, 8u);
    if (validRow && subLane == 0u) {
        out[size_t(slotA) * p.rows + row] = (totGA * q4_sigmoid(totGA)) * totUA;
        out[size_t(slotB) * p.rows + row] = (totGB * q4_sigmoid(totGB)) * totUB;
    }
}

kernel void eos_rmoe_tq3_gate_up_multi(
        device const uchar *bank [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device float *out [[buffer(2)]],
        device const TQ3MultiTile *tiles [[buffer(3)]],
        constant float *centroids [[buffer(4)]],
        constant TQ3MatVecParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[8 * 128];
    threadgroup half shW[4 * 8 * 128];

    TQ3MultiTile tile = tiles[tgid.y];
    uint cnt = tile.count;
    if (cnt == 0u) return;

    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint rowBase = tgid.x * 32u + warp * 8u;
    uint rLocal = lane >> 2;
    uint sub = lane & 3;
    uint row = rowBase + rLocal;
    bool validRow = row < p.rows;

    uint groups = p.cols >> 7;
    uint subGroups = p.cols >> 5;
    uint rowBytes = (p.cols * 3) >> 3;
    uint rowUints = rowBytes >> 2;
    uint totalRows = 2u * p.rows;
    device const uchar *weight = bank + size_t(tile.expertId) * p.weightStride;
    device const uint *wBase = reinterpret_cast<device const uint *>(weight);
    uint rowG = validRow ? row : 0u;
    uint rowU = validRow ? (p.rows + row) : 0u;
    device const uint *wGRow = wBase + size_t(rowG) * rowUints;
    device const uint *wURow = wBase + size_t(rowU) * rowUints;
    device const uchar *norms = weight + size_t(totalRows) * rowBytes;
    device const float *fNorms = reinterpret_cast<device const float *>(norms);
    constant float *log8LUT = centroids + 8;
    constant half2 *lut64 = reinterpret_cast<constant half2 *>(centroids + 272);
    bool log8 = (p.isTQ3 == 2u);

    uint tA = warp;
    uint tB = warp + 4u;
    bool validA = tA < cnt;
    bool validB = tB < cnt;
    uint slA = validA ? tile.slots[tA] : 0u;
    uint slB = validB ? tile.slots[tB] : 0u;
    uint xiA = p.sharedInputPerToken ? (slA / p.topK) : slA;
    uint xiB = p.sharedInputPerToken ? (slB / p.topK) : slB;

    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(x);
    uint xStride4 = p.inputStride >> 2;
    device const float4 *xpA = xBase4 + size_t(xiA) * xStride4;
    device const float4 *xpB = xBase4 + size_t(xiB) * xStride4;

    threadgroup half *warpW = shW + warp * (8u * 128u);
    threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(warpW + rLocal * 128u + sub * 32u);

    simdgroup_float8x8 gAcc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 uAcc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint kv = lane << 2;
    for (uint g = 0u; g < groups; ++g) {
        uint xOff = g * 32u + lane;
        half4 xvA = validA ? half4(xpA[xOff]) : half4(0.0h);
        half4 xvB = validB ? half4(xpB[xOff]) : half4(0.0h);
        shX[(kv + 0u) * 8u + tA] = xvA.x;
        shX[(kv + 1u) * 8u + tA] = xvA.y;
        shX[(kv + 2u) * 8u + tA] = xvA.z;
        shX[(kv + 3u) * 8u + tA] = xvA.w;
        shX[(kv + 0u) * 8u + tB] = xvB.x;
        shX[(kv + 1u) * 8u + tB] = xvB.y;
        shX[(kv + 2u) * 8u + tB] = xvB.z;
        shX[(kv + 3u) * 8u + tB] = xvB.w;

        uint sIdx = g * 4u + sub;
        uint u0 = validRow ? wGRow[sIdx] : 0u;
        uint u1 = validRow ? wGRow[subGroups + sIdx] : 0u;
        uint u2 = validRow ? wGRow[2u * subGroups + sIdx] : 0u;
        half normG = validRow ? half(log8 ? log8LUT[norms[size_t(rowG) * groups + g]] : fNorms[size_t(rowG) * groups + g]) : 0.0h;
        dstW4[0] = tq3_pair_lut4(u0 & 63u, extract_bits(u0, 6u, 6u), lut64) * normG;
        dstW4[1] = tq3_pair_lut4(extract_bits(u0, 12u, 6u), extract_bits(u0, 18u, 6u), lut64) * normG;
        dstW4[2] = tq3_pair_lut4(extract_bits(u0, 24u, 6u), (u0 >> 30) | ((u1 & 15u) << 2), lut64) * normG;
        dstW4[3] = tq3_pair_lut4(extract_bits(u1, 4u, 6u), extract_bits(u1, 10u, 6u), lut64) * normG;
        dstW4[4] = tq3_pair_lut4(extract_bits(u1, 16u, 6u), extract_bits(u1, 22u, 6u), lut64) * normG;
        dstW4[5] = tq3_pair_lut4((u1 >> 28) | ((u2 & 3u) << 4), extract_bits(u2, 2u, 6u), lut64) * normG;
        dstW4[6] = tq3_pair_lut4(extract_bits(u2, 8u, 6u), extract_bits(u2, 14u, 6u), lut64) * normG;
        dstW4[7] = tq3_pair_lut4(extract_bits(u2, 20u, 6u), u2 >> 26, lut64) * normG;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 mW, mX;
            simdgroup_load(mW, warpW + kk, 128);
            simdgroup_load(mX, shX + kk * 8u, 8u);
            simdgroup_multiply_accumulate(gAcc, mW, mX, gAcc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        u0 = validRow ? wURow[sIdx] : 0u;
        u1 = validRow ? wURow[subGroups + sIdx] : 0u;
        u2 = validRow ? wURow[2u * subGroups + sIdx] : 0u;
        half normU = validRow ? half(log8 ? log8LUT[norms[size_t(rowU) * groups + g]] : fNorms[size_t(rowU) * groups + g]) : 0.0h;
        dstW4[0] = tq3_pair_lut4(u0 & 63u, extract_bits(u0, 6u, 6u), lut64) * normU;
        dstW4[1] = tq3_pair_lut4(extract_bits(u0, 12u, 6u), extract_bits(u0, 18u, 6u), lut64) * normU;
        dstW4[2] = tq3_pair_lut4(extract_bits(u0, 24u, 6u), (u0 >> 30) | ((u1 & 15u) << 2), lut64) * normU;
        dstW4[3] = tq3_pair_lut4(extract_bits(u1, 4u, 6u), extract_bits(u1, 10u, 6u), lut64) * normU;
        dstW4[4] = tq3_pair_lut4(extract_bits(u1, 16u, 6u), extract_bits(u1, 22u, 6u), lut64) * normU;
        dstW4[5] = tq3_pair_lut4((u1 >> 28) | ((u2 & 3u) << 4), extract_bits(u2, 2u, 6u), lut64) * normU;
        dstW4[6] = tq3_pair_lut4(extract_bits(u2, 8u, 6u), extract_bits(u2, 14u, 6u), lut64) * normU;
        dstW4[7] = tq3_pair_lut4(extract_bits(u2, 20u, 6u), u2 >> 26, lut64) * normU;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 mW, mX;
            simdgroup_load(mW, warpW + kk, 128);
            simdgroup_load(mX, shX + kk * 8u, 8u);
            simdgroup_multiply_accumulate(uAcc, mW, mX, uAcc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *warpOut = reinterpret_cast<threadgroup float *>(warpW);
    simdgroup_store(gAcc, warpOut, 8u);
    simdgroup_store(uAcc, warpOut + 64u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint r = idx & 7u;
        uint t = idx >> 3;
        uint outRow = rowBase + r;
        if (outRow < p.rows && t < cnt) {
            float g = warpOut[r * 8u + t];
            float u = warpOut[64u + r * 8u + t];
            out[size_t(tile.slots[t]) * p.rows + outRow] = (g * q4_sigmoid(g)) * u;
        }
    }
}

kernel void eos_rmoe_tq3_gate_up_multi16(
        device const uchar *bank [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device float *out [[buffer(2)]],
        device const TQ3Multi16Tile *tiles [[buffer(3)]],
        constant float *centroids [[buffer(4)]],
        constant TQ3MatVecParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[16 * 128];
    threadgroup half shW[4 * 8 * 128];

    TQ3Multi16Tile tile = tiles[tgid.y];
    uint cnt = tile.count;
    if (cnt == 0u) return;

    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint rowBase = tgid.x * 32u + warp * 8u;
    uint rLocal = lane >> 2;
    uint sub = lane & 3;
    uint row = rowBase + rLocal;
    bool validRow = row < p.rows;

    uint groups = p.cols >> 7;
    uint subGroups = p.cols >> 5;
    uint rowBytes = (p.cols * 3) >> 3;
    uint rowUints = rowBytes >> 2;
    uint totalRows = 2u * p.rows;
    device const uchar *weight = bank + size_t(tile.expertId) * p.weightStride;
    device const uint *wBase = reinterpret_cast<device const uint *>(weight);
    uint rowG = validRow ? row : 0u;
    uint rowU = validRow ? (p.rows + row) : 0u;
    device const uint *wGRow = wBase + size_t(rowG) * rowUints;
    device const uint *wURow = wBase + size_t(rowU) * rowUints;
    device const uchar *norms = weight + size_t(totalRows) * rowBytes;
    device const float *fNorms = reinterpret_cast<device const float *>(norms);
    constant float *log8LUT = centroids + 8;
    constant half2 *lut64 = reinterpret_cast<constant half2 *>(centroids + 272);
    bool log8 = (p.isTQ3 == 2u);

    uint tA = warp, tB = warp + 4u, tC = warp + 8u, tD = warp + 12u;
    bool validC = tC < cnt, validD = tD < cnt;
    uint slA = tile.slots[tA], slB = tile.slots[tB];
    uint slC = validC ? tile.slots[tC] : 0u, slD = validD ? tile.slots[tD] : 0u;
    uint xiA = p.sharedInputPerToken ? (slA / p.topK) : slA;
    uint xiB = p.sharedInputPerToken ? (slB / p.topK) : slB;
    uint xiC = p.sharedInputPerToken ? (slC / p.topK) : slC;
    uint xiD = p.sharedInputPerToken ? (slD / p.topK) : slD;

    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(x);
    uint xStride4 = p.inputStride >> 2;
    device const float4 *xpA = xBase4 + size_t(xiA) * xStride4;
    device const float4 *xpB = xBase4 + size_t(xiB) * xStride4;
    device const float4 *xpC = xBase4 + size_t(xiC) * xStride4;
    device const float4 *xpD = xBase4 + size_t(xiD) * xStride4;

    threadgroup half *warpW = shW + warp * (8u * 128u);
    threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(warpW + rLocal * 128u + sub * 32u);

    simdgroup_float8x8 gAcc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 gAcc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 uAcc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 uAcc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint kv = lane << 2;
    for (uint g = 0u; g < groups; ++g) {
        uint xOff = g * 32u + lane;
        half4 xvA = half4(xpA[xOff]);
        half4 xvB = half4(xpB[xOff]);
        half4 xvC = validC ? half4(xpC[xOff]) : half4(0.0h);
        half4 xvD = validD ? half4(xpD[xOff]) : half4(0.0h);
        shX[(kv + 0u) * 16u + tA] = xvA.x; shX[(kv + 1u) * 16u + tA] = xvA.y;
        shX[(kv + 2u) * 16u + tA] = xvA.z; shX[(kv + 3u) * 16u + tA] = xvA.w;
        shX[(kv + 0u) * 16u + tB] = xvB.x; shX[(kv + 1u) * 16u + tB] = xvB.y;
        shX[(kv + 2u) * 16u + tB] = xvB.z; shX[(kv + 3u) * 16u + tB] = xvB.w;
        shX[(kv + 0u) * 16u + tC] = xvC.x; shX[(kv + 1u) * 16u + tC] = xvC.y;
        shX[(kv + 2u) * 16u + tC] = xvC.z; shX[(kv + 3u) * 16u + tC] = xvC.w;
        shX[(kv + 0u) * 16u + tD] = xvD.x; shX[(kv + 1u) * 16u + tD] = xvD.y;
        shX[(kv + 2u) * 16u + tD] = xvD.z; shX[(kv + 3u) * 16u + tD] = xvD.w;

        uint sIdx = g * 4u + sub;
        uint u0 = validRow ? wGRow[sIdx] : 0u;
        uint u1 = validRow ? wGRow[subGroups + sIdx] : 0u;
        uint u2 = validRow ? wGRow[2u * subGroups + sIdx] : 0u;
        half normG = validRow ? half(log8 ? log8LUT[norms[size_t(rowG) * groups + g]] : fNorms[size_t(rowG) * groups + g]) : 0.0h;
        dstW4[0] = tq3_pair_lut4(u0 & 63u, extract_bits(u0, 6u, 6u), lut64) * normG;
        dstW4[1] = tq3_pair_lut4(extract_bits(u0, 12u, 6u), extract_bits(u0, 18u, 6u), lut64) * normG;
        dstW4[2] = tq3_pair_lut4(extract_bits(u0, 24u, 6u), (u0 >> 30) | ((u1 & 15u) << 2), lut64) * normG;
        dstW4[3] = tq3_pair_lut4(extract_bits(u1, 4u, 6u), extract_bits(u1, 10u, 6u), lut64) * normG;
        dstW4[4] = tq3_pair_lut4(extract_bits(u1, 16u, 6u), extract_bits(u1, 22u, 6u), lut64) * normG;
        dstW4[5] = tq3_pair_lut4((u1 >> 28) | ((u2 & 3u) << 4), extract_bits(u2, 2u, 6u), lut64) * normG;
        dstW4[6] = tq3_pair_lut4(extract_bits(u2, 8u, 6u), extract_bits(u2, 14u, 6u), lut64) * normG;
        dstW4[7] = tq3_pair_lut4(extract_bits(u2, 20u, 6u), u2 >> 26, lut64) * normG;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 mW, mX0, mX1;
            simdgroup_load(mW, warpW + kk, 128);
            simdgroup_load(mX0, shX + kk * 16u, 16u);
            simdgroup_multiply_accumulate(gAcc0, mW, mX0, gAcc0);
            simdgroup_load(mX1, shX + kk * 16u + 8u, 16u);
            simdgroup_multiply_accumulate(gAcc1, mW, mX1, gAcc1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        u0 = validRow ? wURow[sIdx] : 0u;
        u1 = validRow ? wURow[subGroups + sIdx] : 0u;
        u2 = validRow ? wURow[2u * subGroups + sIdx] : 0u;
        half normU = validRow ? half(log8 ? log8LUT[norms[size_t(rowU) * groups + g]] : fNorms[size_t(rowU) * groups + g]) : 0.0h;
        dstW4[0] = tq3_pair_lut4(u0 & 63u, extract_bits(u0, 6u, 6u), lut64) * normU;
        dstW4[1] = tq3_pair_lut4(extract_bits(u0, 12u, 6u), extract_bits(u0, 18u, 6u), lut64) * normU;
        dstW4[2] = tq3_pair_lut4(extract_bits(u0, 24u, 6u), (u0 >> 30) | ((u1 & 15u) << 2), lut64) * normU;
        dstW4[3] = tq3_pair_lut4(extract_bits(u1, 4u, 6u), extract_bits(u1, 10u, 6u), lut64) * normU;
        dstW4[4] = tq3_pair_lut4(extract_bits(u1, 16u, 6u), extract_bits(u1, 22u, 6u), lut64) * normU;
        dstW4[5] = tq3_pair_lut4((u1 >> 28) | ((u2 & 3u) << 4), extract_bits(u2, 2u, 6u), lut64) * normU;
        dstW4[6] = tq3_pair_lut4(extract_bits(u2, 8u, 6u), extract_bits(u2, 14u, 6u), lut64) * normU;
        dstW4[7] = tq3_pair_lut4(extract_bits(u2, 20u, 6u), u2 >> 26, lut64) * normU;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 mW, mX0, mX1;
            simdgroup_load(mW, warpW + kk, 128);
            simdgroup_load(mX0, shX + kk * 16u, 16u);
            simdgroup_multiply_accumulate(uAcc0, mW, mX0, uAcc0);
            simdgroup_load(mX1, shX + kk * 16u + 8u, 16u);
            simdgroup_multiply_accumulate(uAcc1, mW, mX1, uAcc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *warpOut = reinterpret_cast<threadgroup float *>(warpW);
    simdgroup_store(gAcc0, warpOut, 16u);
    simdgroup_store(gAcc1, warpOut + 8u, 16u);
    simdgroup_store(uAcc0, warpOut + 128u, 16u);
    simdgroup_store(uAcc1, warpOut + 136u, 16u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lane; idx < 128u; idx += 32u) {
        uint r = idx & 7u;
        uint t = idx >> 3;
        uint outRow = rowBase + r;
        if (outRow < p.rows && t < cnt) {
            float g = warpOut[r * 16u + t];
            float u = warpOut[128u + r * 16u + t];
            out[size_t(tile.slots[t]) * p.rows + outRow] = (g * q4_sigmoid(g)) * u;
        }
    }
}

struct ReduceParams {
    uint hidden;
    uint topK;
    uint hasBias;
};

// Vectorized float4 weighted expert reduction + shared expert bias
// Grid: ((hidden/4 + 255)/256, batch, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_expert_reduce(
        device const float *partials [[buffer(0)]], // [batch * topK, hidden]
        device const float *weights [[buffer(1)]],  // [batch * topK]
        device const float *bias [[buffer(2)]],     // [batch, hidden] (shared expert output)
        device float *out [[buffer(3)]],            // [batch, hidden]
        constant ReduceParams &p [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint col4 = gid.x;
    uint tok = gid.y;
    uint hidden4 = p.hidden >> 2;
    if (col4 >= hidden4) return;
    device const float4 *p4 = reinterpret_cast<device const float4 *>(partials);
    device const float4 *b4 = reinterpret_cast<device const float4 *>(bias);
    device float4 *o4 = reinterpret_cast<device float4 *>(out);
    float4 sum = p.hasBias ? b4[size_t(tok) * hidden4 + col4] : float4(0.0f);
    uint base = tok * p.topK;
    for (uint k = 0u; k < p.topK; ++k) {
        sum = fma(p4[size_t(base + k) * hidden4 + col4], float4(weights[base + k]), sum);
    }
    o4[size_t(tok) * hidden4 + col4] = sum;
}

// ---------------------------------------------------------------------------
// 8. On-GPU Exact Top-64 + Shift-Invariant Online-Softmax + SelectedLogits + Argmax
// ---------------------------------------------------------------------------

struct RecurrentMoEVocabTopKBlock {
    float val[64];
    int idx[64];
    float maxVal;
    float sumExp;
    float sumDiffExp;
    int invalid;
};

struct RecurrentMoEVocabTopKOut {
    int idx[64];
    float val[64];
    float maxVal;
    float logZ;
    float entropy;
    int invalid;
};

struct VocabReduceParams {
    uint rows;
    uint blocks;
    uint maxSel;
    uint firstTok;
    uint outTokOffset;
};

inline bool topk_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

inline void topk_bitonic_512(threadgroup float *shVal, threadgroup int *shIdx, uint tid) {
    for (uint k = 2; k <= 512; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            uint mask = j - 1;
            uint lo = ((tid & ~mask) << 1) | (tid & mask);
            uint hi = lo + j;
            bool asc = ((lo & k) != 0);
            float vlo = shVal[lo], vhi = shVal[hi];
            int ilo = shIdx[lo], ihi = shIdx[hi];
            bool doSwap = asc ? topk_better(vlo, ilo, vhi, ihi) : topk_better(vhi, ihi, vlo, ilo);
            if (doSwap) {
                shVal[lo] = vhi; shIdx[lo] = ihi;
                shVal[hi] = vlo; shIdx[hi] = ilo;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void softmax_merge(thread float &ma, thread float &Za, thread float &Da, thread int &invA,
                          float mb, float Zb, float Db, int invB) {
    invA = min(invA, invB);
    if (Za == 0.0f) { ma = mb; Za = Zb; Da = Db; return; }
    if (Zb == 0.0f) return;
    float m = max(ma, mb);
    float sa = exp(ma - m);
    float sb = exp(mb - m);
    Da = sa * (Da + (ma - m) * Za) + sb * (Db + (mb - m) * Zb);
    Za = sa * Za + sb * Zb;
    ma = m;
}

// Grid: (blocks <= 32, chunkTokens, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_vocab_topk_partial(
        device const float *logits [[buffer(0)]],
        device RecurrentMoEVocabTopKBlock *partial [[buffer(1)]],
        constant VocabReduceParams &p [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float shVal[512];
    threadgroup int shIdx[512];
    threadgroup atomic_uint shCount;
    threadgroup float shM[256], shZ[256], shD[256];
    threadgroup int shInv[256];

    const int sentinel = 0x7fffffff;
    device const float *rowLogits = logits + size_t(tgid.y) * p.rows;
    device RecurrentMoEVocabTopKBlock *dstBlock = partial + size_t(tgid.y) * p.blocks + tgid.x;

    shVal[tid] = -INFINITY; shIdx[tid] = sentinel;
    shVal[tid + 256] = -INFINITY; shIdx[tid + 256] = sentinel;
    if (tid == 0) atomic_store_explicit(&shCount, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = -INFINITY, Z = 0.0f, D = 0.0f;
    int inv = sentinel;
    uint stride = p.blocks * 256;
    for (uint base = tgid.x * 256; base < p.rows; base += stride) {
        uint i = base + tid;
        if (i < p.rows) {
            float v = rowLogits[i];
            if (isfinite(v)) {
                if (Z == 0.0f) {
                    m = v; Z = 1.0f; D = 0.0f;
                } else if (v > m) {
                    float s = exp(m - v);
                    D = s * (D + (m - v) * Z);
                    Z = s * Z + 1.0f;
                    m = v;
                } else {
                    float d = v - m;
                    float e = exp(d);
                    Z += e;
                    D += d * e;
                }
                if (topk_better(v, int(i), shVal[63], shIdx[63])) {
                    uint slot = atomic_fetch_add_explicit(&shCount, 1u, memory_order_relaxed);
                    shVal[64 + slot] = v;
                    shIdx[64 + slot] = int(i);
                }
            } else {
                inv = min(inv, int(i));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cnt = atomic_load_explicit(&shCount, memory_order_relaxed);
        if (cnt > 192u) {
            uint used = 64u + cnt;
            if (tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
            if (tid + 256 >= used) { shVal[tid + 256] = -INFINITY; shIdx[tid + 256] = sentinel; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            topk_bitonic_512(shVal, shIdx, tid);
            if (tid == 0) atomic_store_explicit(&shCount, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    uint rem = atomic_load_explicit(&shCount, memory_order_relaxed);
    if (rem > 0u) {
        uint used = 64u + rem;
        if (tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
        if (tid + 256 >= used) { shVal[tid + 256] = -INFINITY; shIdx[tid + 256] = sentinel; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        topk_bitonic_512(shVal, shIdx, tid);
    }

    shM[tid] = m; shZ[tid] = Z; shD[tid] = D; shInv[tid] = inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ma = shM[tid], Za = shZ[tid], Da = shD[tid];
            int invA = shInv[tid];
            softmax_merge(ma, Za, Da, invA, shM[tid + off], shZ[tid + off], shD[tid + off], shInv[tid + off]);
            shM[tid] = ma; shZ[tid] = Za; shD[tid] = Da; shInv[tid] = invA;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 64) {
        dstBlock->val[tid] = shVal[tid];
        dstBlock->idx[tid] = shIdx[tid];
    }
    if (tid == 0) {
        dstBlock->maxVal = shM[0];
        dstBlock->sumExp = shZ[0];
        dstBlock->sumDiffExp = shD[0];
        dstBlock->invalid = shInv[0];
    }
}

// Grid: (1, chunkTokens, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_vocab_topk_final(
        device const RecurrentMoEVocabTopKBlock *partial [[buffer(0)]],
        device RecurrentMoEVocabTopKOut *out [[buffer(1)]],
        device int *choices [[buffer(2)]],
        constant VocabReduceParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float shVal[512];
    threadgroup int shIdx[512];
    threadgroup atomic_uint shCount;
    threadgroup float shM[64], shZ[64], shD[64];
    threadgroup int shInv[64];

    const int sentinel = 0x7fffffff;
    uint outTok = p.outTokOffset + tgid.y;
    device const RecurrentMoEVocabTopKBlock *inBlocks = partial + size_t(tgid.y) * p.blocks;
    device RecurrentMoEVocabTopKOut *dst = out + outTok;
    device int *ch = choices + outTok * 2;

    shVal[tid] = -INFINITY; shIdx[tid] = sentinel;
    shVal[tid + 256] = -INFINITY; shIdx[tid + 256] = sentinel;
    if (tid == 0) atomic_store_explicit(&shCount, 0u, memory_order_relaxed);
    if (tid < 64) {
        if (tid < p.blocks) {
            shM[tid] = inBlocks[tid].maxVal;
            shZ[tid] = inBlocks[tid].sumExp;
            shD[tid] = inBlocks[tid].sumDiffExp;
            shInv[tid] = inBlocks[tid].invalid;
        } else {
            shM[tid] = -INFINITY; shZ[tid] = 0.0f; shD[tid] = 0.0f; shInv[tid] = sentinel;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = 32; off > 0; off >>= 1) {
        if (tid < off) {
            float ma = shM[tid], Za = shZ[tid], Da = shD[tid];
            int invA = shInv[tid];
            softmax_merge(ma, Za, Da, invA, shM[tid + off], shZ[tid + off], shD[tid + off], shInv[tid + off]);
            shM[tid] = ma; shZ[tid] = Za; shD[tid] = Da; shInv[tid] = invA;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint total = p.blocks * 64;
    for (uint base = 0; base < total; base += 256) {
        uint elem = base + tid;
        if (elem < total) {
            uint b = elem >> 6;
            uint k = elem & 63;
            float v = inBlocks[b].val[k];
            int idx = inBlocks[b].idx[k];
            if (idx != sentinel && topk_better(v, idx, shVal[63], shIdx[63])) {
                uint slot = atomic_fetch_add_explicit(&shCount, 1u, memory_order_relaxed);
                shVal[64 + slot] = v;
                shIdx[64 + slot] = idx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cnt = atomic_load_explicit(&shCount, memory_order_relaxed);
        if (cnt > 192u) {
            uint used = 64u + cnt;
            if (tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
            if (tid + 256 >= used) { shVal[tid + 256] = -INFINITY; shIdx[tid + 256] = sentinel; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            topk_bitonic_512(shVal, shIdx, tid);
            if (tid == 0) atomic_store_explicit(&shCount, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    uint rem = atomic_load_explicit(&shCount, memory_order_relaxed);
    if (rem > 0u) {
        uint used = 64u + rem;
        if (tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
        if (tid + 256 >= used) { shVal[tid + 256] = -INFINITY; shIdx[tid + 256] = sentinel; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        topk_bitonic_512(shVal, shIdx, tid);
    }

    if (tid < 64) {
        int idx = shIdx[tid];
        dst->idx[tid] = (idx == sentinel) ? -1 : idx;
        dst->val[tid] = shVal[tid];
    }
    if (tid == 0) {
        float gm = shM[0], gZ = shZ[0], gD = shD[0];
        int inv = shInv[0];
        float logZ = -INFINITY, ent = 0.0f;
        if (gZ > 0.0f) {
            float lnZ = log(gZ);
            logZ = gm + lnZ;
            ent = max(0.0f, lnZ - (gD / gZ));
        }
        dst->maxVal = gm;
        dst->logZ = logZ;
        dst->entropy = ent;
        dst->invalid = inv;
        ch[0] = shIdx[0];
        ch[1] = inv;
    }
}

struct RecurrentMoEVocabTopK16Block {
    float val[16];
    int idx[16];
    int invalid;
};

struct RecurrentMoEVocabTopK16Out {
    int idx[16];
    float val[16];
    int invalid;
    int pad;
};

inline void topk_bitonic_256(threadgroup float *shVal, threadgroup int *shIdx, uint tid) {
    for (uint k = 2u; k <= 256u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            uint mask = j - 1u;
            uint lo = ((tid & ~mask) << 1) | (tid & mask);
            uint hi = lo + j;
            bool asc = ((lo & k) != 0u);
            float vlo = shVal[lo], vhi = shVal[hi];
            int ilo = shIdx[lo], ihi = shIdx[hi];
            bool doSwap = asc ? topk_better(vlo, ilo, vhi, ihi) : topk_better(vhi, ihi, vlo, ilo);
            if (doSwap) {
                shVal[lo] = vhi; shIdx[lo] = ihi;
                shVal[hi] = vlo; shIdx[hi] = ilo;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Grid: (blocks <= 128, chunkTokens, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_vocab_topk16_partial(
        device const float *logits [[buffer(0)]],
        device RecurrentMoEVocabTopK16Block *partial [[buffer(1)]],
        constant VocabReduceParams &p [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float shVal[256];
    threadgroup int shIdx[256];
    threadgroup atomic_uint shCount;
    threadgroup int shInv[128];

    const int sentinel = 0x7fffffff;
    device const float *rowLogits = logits + size_t(tgid.y) * p.rows;
    device RecurrentMoEVocabTopK16Block *dstBlock = partial + size_t(tgid.y) * p.blocks + tgid.x;

    shVal[tid] = -INFINITY; shIdx[tid] = sentinel;
    shVal[tid + 128u] = -INFINITY; shIdx[tid + 128u] = sentinel;
    if (tid == 0u) atomic_store_explicit(&shCount, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int inv = sentinel;
    uint stride = p.blocks * 128u;
    for (uint base = tgid.x * 128u; base < p.rows; base += stride) {
        uint i = base + tid;
        if (i < p.rows) {
            float v = rowLogits[i];
            if (isfinite(v)) {
                if (topk_better(v, int(i), shVal[15], shIdx[15])) {
                    uint slot = atomic_fetch_add_explicit(&shCount, 1u, memory_order_relaxed);
                    shVal[16u + slot] = v;
                    shIdx[16u + slot] = int(i);
                }
            } else {
                inv = min(inv, int(i));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cnt = atomic_load_explicit(&shCount, memory_order_relaxed);
        if (cnt > 112u) {
            uint used = 16u + cnt;
            if (tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
            if (tid + 128u >= used) { shVal[tid + 128u] = -INFINITY; shIdx[tid + 128u] = sentinel; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            topk_bitonic_256(shVal, shIdx, tid);
            if (tid == 0u) atomic_store_explicit(&shCount, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    uint rem = atomic_load_explicit(&shCount, memory_order_relaxed);
    if (rem > 0u) {
        uint used = 16u + rem;
        if (tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
        if (tid + 128u >= used) { shVal[tid + 128u] = -INFINITY; shIdx[tid + 128u] = sentinel; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        topk_bitonic_256(shVal, shIdx, tid);
    }

    shInv[tid] = inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 64u; off > 0u; off >>= 1) {
        if (tid < off) shInv[tid] = min(shInv[tid], shInv[tid + off]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 16u) {
        dstBlock->val[tid] = shVal[tid];
        dstBlock->idx[tid] = shIdx[tid];
    }
    if (tid == 0u) dstBlock->invalid = shInv[0];
}

// Grid: (1, chunkTokens, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_vocab_topk16_final(
        device const RecurrentMoEVocabTopK16Block *partial [[buffer(0)]],
        device RecurrentMoEVocabTopK16Out *out [[buffer(1)]],
        constant VocabReduceParams &p [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float shVal[256];
    threadgroup int shIdx[256];
    threadgroup atomic_uint shCount;
    threadgroup int shInv[128];

    const int sentinel = 0x7fffffff;
    uint outTok = p.outTokOffset + tgid.y;
    device const RecurrentMoEVocabTopK16Block *inBlocks = partial + size_t(tgid.y) * p.blocks;
    device RecurrentMoEVocabTopK16Out *dst = out + outTok;

    shVal[tid] = -INFINITY; shIdx[tid] = sentinel;
    shVal[tid + 128u] = -INFINITY; shIdx[tid + 128u] = sentinel;
    shInv[tid] = (tid < p.blocks) ? inBlocks[tid].invalid : sentinel;
    if (tid == 0u) atomic_store_explicit(&shCount, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = 64u; off > 0u; off >>= 1) {
        if (tid < off) shInv[tid] = min(shInv[tid], shInv[tid + off]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint total = p.blocks * 16u;
    for (uint base = 0u; base < total; base += 128u) {
        uint elem = base + tid;
        if (elem < total) {
            uint b = elem >> 4;
            uint k = elem & 15u;
            float v = inBlocks[b].val[k];
            int idx = inBlocks[b].idx[k];
            if (idx != sentinel && topk_better(v, idx, shVal[15], shIdx[15])) {
                uint slot = atomic_fetch_add_explicit(&shCount, 1u, memory_order_relaxed);
                shVal[16u + slot] = v;
                shIdx[16u + slot] = idx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cnt = atomic_load_explicit(&shCount, memory_order_relaxed);
        if (cnt > 112u) {
            uint used = 16u + cnt;
            if (tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
            if (tid + 128u >= used) { shVal[tid + 128u] = -INFINITY; shIdx[tid + 128u] = sentinel; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            topk_bitonic_256(shVal, shIdx, tid);
            if (tid == 0u) atomic_store_explicit(&shCount, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    uint rem = atomic_load_explicit(&shCount, memory_order_relaxed);
    if (rem > 0u) {
        uint used = 16u + rem;
        if (tid >= used) { shVal[tid] = -INFINITY; shIdx[tid] = sentinel; }
        if (tid + 128u >= used) { shVal[tid + 128u] = -INFINITY; shIdx[tid + 128u] = sentinel; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        topk_bitonic_256(shVal, shIdx, tid);
    }

    if (tid < 16u) {
        int idx = shIdx[tid];
        dst->idx[tid] = (idx == sentinel) ? -1 : idx;
        dst->val[tid] = shVal[tid];
    }
    if (tid == 0u) {
        dst->invalid = shInv[0];
        dst->pad = 0;
    }
}

// Fast greedy-only argmax (for pure greedy steps without Top-64 overhead)
struct VocabPick {
    float score;
    int token;
    int invalid;
};

inline VocabPick vocab_pick_merge(VocabPick a, VocabPick b) {
    int inv = min(a.invalid, b.invalid);
    if (b.score > a.score || (b.score == a.score && b.token < a.token)) a = b;
    a.invalid = inv;
    return a;
}

kernel void eos_rmoe_vocab_argmax_partial(
        device const float *logits [[buffer(0)]],
        device VocabPick *partial [[buffer(1)]],
        constant VocabReduceParams &p [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    const int sentinel = 0x7fffffff;
    device const float *row = logits + size_t(tgid.y) * p.rows;
    VocabPick pick = {-INFINITY, sentinel, sentinel};
    uint stride = p.blocks * 128;
    for (uint i = tgid.x * 128 + tid; i < p.rows; i += stride) {
        float s = row[i];
        if (isfinite(s)) pick = vocab_pick_merge(pick, {s, int(i), sentinel});
        else pick.invalid = min(pick.invalid, int(i));
    }
    threadgroup VocabPick sh[128];
    sh[tid] = pick;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = vocab_pick_merge(sh[tid], sh[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) partial[size_t(tgid.y) * p.blocks + tgid.x] = sh[0];
}

kernel void eos_rmoe_vocab_argmax_final(
        device const VocabPick *partial [[buffer(0)]],
        device int *choices [[buffer(1)]],
        constant VocabReduceParams &p [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    const int sentinel = 0x7fffffff;
    device const VocabPick *inP = partial + size_t(tgid.y) * p.blocks;
    VocabPick acc = {-INFINITY, sentinel, sentinel};
    for (uint i = tid; i < p.blocks; i += 128u) {
        acc = vocab_pick_merge(acc, inP[i]);
    }
    threadgroup VocabPick sh[128];
    sh[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = vocab_pick_merge(sh[tid], sh[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        uint outTok = p.outTokOffset + tgid.y;
        choices[outTok * 2 + 0] = sh[0].token;
        choices[outTok * 2 + 1] = sh[0].invalid;
    }
}

// Grid: (chunkTokens, 1, 1), Threadgroup: (64, 1, 1)
kernel void eos_rmoe_vocab_gather_selected(
        device const float *logits [[buffer(0)]],
        device const int *selIDs [[buffer(1)]],
        device const int *selCounts [[buffer(2)]],
        device float *outVals [[buffer(3)]],
        constant VocabReduceParams &p [[buffer(4)]],
        uint j [[thread_index_in_threadgroup]],
        uint t [[threadgroup_position_in_grid]]) {
    uint slot = p.firstTok + t;
    uint cnt = uint(selCounts[slot]);
    if (j >= cnt || j >= p.maxSel) return;
    int id = selIDs[slot * p.maxSel + j];
    outVals[slot * p.maxSel + j] = (id >= 0 && uint(id) < p.rows) ? logits[size_t(t) * p.rows + uint(id)] : -INFINITY;
}

// ---------------------------------------------------------------------------
// 9. 5.31 MiB Path A BF16 Multi-LoRA (per-slot GPU pointer table, zero recapture!)
// ---------------------------------------------------------------------------

struct RecurrentMoELoRALayerDesc {
    device const ushort *aPtr; // BF16 A[rank, inDim]
    device const ushort *bPtr; // BF16 B_T[rank, outDim]
    float scale;
    int rank;
};

struct LoRATablePtrs {
    device const RecurrentMoELoRALayerDesc *table[16];
};

struct LoRAParams {
    uint targetIdx;
    uint inDim;
    uint outDim;
    uint hasGate;
};

// Grid: (16, batch, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_lora_down_f32(
        device const float *x [[buffer(0)]],
        device const float *tokGate [[buffer(1)]],
        device const LoRATablePtrs *slotTables [[buffer(2)]],
        device float *mid [[buffer(3)]],
        constant LoRAParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint slot = tgid.y;
    uint r = tgid.x;
    device const RecurrentMoELoRALayerDesc *table = slotTables->table[slot];
    if (table == nullptr) return;
    RecurrentMoELoRALayerDesc desc = table[p.targetIdx];
    if (int(r) >= desc.rank || desc.aPtr == nullptr || desc.bPtr == nullptr || desc.scale == 0.0f) return;

    device const ushort *aRow = desc.aPtr + size_t(r) * p.inDim;
    device const float *xRow = x + size_t(slot) * p.inDim;
    float acc = 0.0f;
    for (uint c = tid; c < p.inDim; c += 256) {
        acc = fma(q4_bf16(aRow[c]), xRow[c], acc);
    }
    acc = simd_sum(acc);
    threadgroup float warpSum[8];
    if ((tid & 31) == 0) warpSum[tid >> 5] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint w = 0; w < 8; ++w) total += warpSum[w];
        float gate = p.hasGate ? tokGate[slot] : 1.0f;
        mid[slot * 16 + r] = total * (desc.scale * gate);
    }
}

// Grid: ((outDim+255)/256, batch, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_lora_up_bf16(
        device const float *mid [[buffer(0)]],
        device const LoRATablePtrs *slotTables [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant LoRAParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint slot = tgid.y;
    device const RecurrentMoELoRALayerDesc *table = slotTables->table[slot];
    if (table == nullptr) return;
    RecurrentMoELoRALayerDesc desc = table[p.targetIdx];
    int rank = desc.rank;
    if (rank <= 0 || desc.aPtr == nullptr || desc.bPtr == nullptr || desc.scale == 0.0f) return;

    threadgroup float shMid[16];
    if (int(tid) < rank) shMid[tid] = mid[slot * 16 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint o = tgid.x * 256 + tid;
    if (o >= p.outDim) return;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        acc = fma(q4_bf16(desc.bPtr[size_t(r) * p.outDim + o]), shMid[r], acc);
    }
    output[size_t(slot) * p.outDim + o] += acc;
}

// ---------------------------------------------------------------------------
// 10. Stock RecurrentMoE MTP Fusion & GPU Copy Helpers
// ---------------------------------------------------------------------------

struct MTPRMSNormParams {
    uint cols;
    float eps;
};

// Grid: (1, batch, 1), Threadgroup: (256, 1, 1)
// Global RMSNorm over p.cols floats (used by MTP pre_fc_norm_hidden [8192] & pre_fc_norm_embedding [2048]).
kernel void eos_rmoe_mtp_rmsnorm(
        device const float *src [[buffer(0)]],
        device const float *weight [[buffer(1)]],
        device float *dst [[buffer(2)]],
        constant MTPRMSNormParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint tok = tgid.y;
    size_t base = size_t(tok) * p.cols;
    float sq = 0.0f;
    for (uint i = tid; i < p.cols; i += 256u) {
        float v = src[base + i];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float warpSq[8];
    if ((tid & 31u) == 0u) warpSq[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float invRms;
    if (tid == 0u) {
        float tot = (warpSq[0] + warpSq[1]) + (warpSq[2] + warpSq[3])
                  + (warpSq[4] + warpSq[5]) + (warpSq[6] + warpSq[7]);
        invRms = rsqrt(tot / float(p.cols) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = invRms;
    for (uint i = tid; i < p.cols; i += 256u) {
        dst[base + i] = (src[base + i] * sc) * weight[i];
    }
}

struct MTPAddEmbedParams {
    uint hidden;
    uint width;
};

// Grid: ((width + 255) / 256, batch, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_mtp_add_embedding(
        device float *dst [[buffer(0)]],
        device const float *embedProj [[buffer(1)]],
        constant MTPAddEmbedParams &p [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint i = tgid.x * 256u + tid;
    if (i >= p.width) return;
    uint tok = tgid.y;
    dst[size_t(tok) * p.width + i] += embedProj[size_t(tok) * p.hidden + (i % p.hidden)];
}

struct CopyF32Params {
    uint count;
};

// Grid: ((count + 255) / 256, 1, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_copy_f32(
        device const float *src [[buffer(0)]],
        device float *dst [[buffer(1)]],
        constant CopyF32Params &p [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) {
        dst[gid] = src[gid];
    }
}

// ---------------------------------------------------------------------------
// 11. DFlash2 Block-Diffusion Speculative Drafter Kernels
// ---------------------------------------------------------------------------

struct DFlashTapParams {
    uint hidden;
    uint numTaps;
    uint tapIdx;
    uint batch;
};

// Grid: ((hidden + 255) / 256, batch, 1), Threadgroup: (256, 1, 1)
// Copies target mixedBuf [batch, hidden] into interleaved tap buffer [batch, numTaps, hidden].
kernel void eos_rmoe_dflash_tap_copy(
        device const float *src [[buffer(0)]],
        device float *dst [[buffer(1)]],
        constant DFlashTapParams &p [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint i = tgid.x * 256u + tid;
    uint tok = tgid.y;
    if (i >= p.hidden || tok >= p.batch) return;
    dst[size_t(tok) * (size_t(p.numTaps) * p.hidden) + size_t(p.tapIdx) * p.hidden + i] =
        src[size_t(tok) * p.hidden + i];
}

struct DFlashFillParams {
    uint hidden;
    uint blockSize;
};

// Grid: ((hidden + 255) / 256, blockSize, 1) (or hidden/4 when aligned), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_dflash_fill_block(
        device const float *anchor [[buffer(0)]],
        device const float *mask [[buffer(1)]],
        device float *xOut [[buffer(2)]],
        constant DFlashFillParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint t = tgid.y;
    if (t >= p.blockSize) return;
    device const float *src = (t == 0u) ? anchor : mask;
    if ((p.hidden & 3u) == 0u) {
        uint i4 = tgid.x * 256u + tid;
        uint h4 = p.hidden >> 2;
        if (i4 >= h4) return;
        device const float4 *src4 = reinterpret_cast<device const float4 *>(src);
        device float4 *dst4 = reinterpret_cast<device float4 *>(xOut + size_t(t) * p.hidden);
        dst4[i4] = src4[i4];
        return;
    }
    uint i = tgid.x * 256u + tid;
    if (i >= p.hidden) return;
    xOut[size_t(t) * p.hidden + i] = src[i];
}

struct DFlashNormParams {
    uint cols;
    uint hasAdd;
    float eps;
};

// Grid: (1, tokens, 1), Threadgroup: (256, 1, 1)
// Standard RMSNorm (no +1 offset), optionally fusing residual += add in-place.
kernel void eos_rmoe_dflash_rmsnorm(
        device float *x [[buffer(0)]],
        device const float *add [[buffer(1)]],
        device const float *weight [[buffer(2)]],
        device float *dst [[buffer(3)]],
        constant DFlashNormParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint tok = tgid.y;
    size_t base = size_t(tok) * p.cols;
    float sq = 0.0f;
    for (uint i = tid; i < p.cols; i += 256u) {
        float v = x[base + i];
        if (p.hasAdd != 0u) {
            v += add[base + i];
            x[base + i] = v;
        }
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float warpSq[8];
    if ((tid & 31u) == 0u) warpSq[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float invRms;
    if (tid == 0u) {
        float tot = (warpSq[0] + warpSq[1]) + (warpSq[2] + warpSq[3])
                  + (warpSq[4] + warpSq[5]) + (warpSq[6] + warpSq[7]);
        invRms = rsqrt(tot / float(p.cols) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = invRms;
    for (uint i = tid; i < p.cols; i += 256u) {
        dst[base + i] = (x[base + i] * sc) * weight[i];
    }
}

struct DFlashConvParams {
    uint hidden;
    uint blockSize;
    uint taps;
    uint groupSize;
    uint side;        // 0 = input conv, 1 = output conv
    uint addResidual; // 1 = accumulate into out (residual += conv(x))
};

// Grid: ((hidden + 255) / 256, blockSize, 1), Threadgroup: (256, 1, 1)
// Two-tap grouped dynamic depthwise convolution over a DFlash2 draft block.
kernel void eos_rmoe_dflash_grouped_conv(
        device const float *x [[buffer(0)]],
        device const float *delta [[buffer(1)]],
        device const float *baseKernel [[buffer(2)]],
        device float *out [[buffer(3)]],
        constant DFlashConvParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint d = tgid.x * 256u + tid;
    uint t = tgid.y;
    if (d >= p.hidden || t >= p.blockSize) return;
    uint numGroups = p.hidden / p.groupSize;
    uint g = d / p.groupSize;
    uint deltaBase = (t * 2u + p.side) * p.taps * numGroups;
    uint baseOff = p.side * p.taps * p.hidden;
    float k0 = baseKernel[baseOff + d] + delta[deltaBase + g];
    float y = k0 * x[size_t(t) * p.hidden + d];
    if (p.taps > 1u && t >= 1u) {
        float k1 = baseKernel[baseOff + p.hidden + d] + delta[deltaBase + numGroups + g];
        y = fma(k1, x[size_t(t - 1u) * p.hidden + d], y);
    }
    if (p.addResidual != 0u) {
        out[size_t(t) * p.hidden + d] += y;
    } else {
        out[size_t(t) * p.hidden + d] = y;
    }
}

struct DFlashConvNormParams {
    uint hidden;
    uint blockSize;
    uint taps;
    uint groupSize;
    float eps;
};

// Grid: (1, blockSize, 1), Threadgroup: (256, 1, 1)
// Fuses output grouped_conv(side=1, addResidual=1) into xRes + RMSNorm into dst in one pass!
kernel void eos_rmoe_dflash_conv_res_rmsnorm(
        device const float *subOut [[buffer(0)]],
        device const float *convDelta [[buffer(1)]],
        device const float *baseKernel [[buffer(2)]],
        device float *xRes [[buffer(3)]],
        device const float *normWeight [[buffer(4)]],
        device float *dst [[buffer(5)]],
        constant DFlashConvNormParams &p [[buffer(6)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint tok = tgid.y;
    if (tok >= p.blockSize) return;
    uint numGroups = p.hidden / p.groupSize;
    uint deltaBase = (tok * 2u + 1u) * p.taps * numGroups;
    uint baseOff = p.taps * p.hidden; // side == 1
    size_t rowBase = size_t(tok) * p.hidden;

    threadgroup float shVals[2048];
    float sq = 0.0f;
    if (p.hidden <= 2048u) {
        for (uint d = tid; d < p.hidden; d += 256u) {
            uint g = d / p.groupSize;
            float k0 = baseKernel[baseOff + d] + convDelta[deltaBase + g];
            float y = k0 * subOut[rowBase + d];
            if (p.taps > 1u && tok >= 1u) {
                float k1 = baseKernel[baseOff + p.hidden + d] + convDelta[deltaBase + numGroups + g];
                y = fma(k1, subOut[size_t(tok - 1u) * p.hidden + d], y);
            }
            float v = xRes[rowBase + d] + y;
            xRes[rowBase + d] = v;
            sq = fma(v, v, sq);
            shVals[d] = v;
        }
    } else {
        for (uint d = tid; d < p.hidden; d += 256u) {
            uint g = d / p.groupSize;
            float k0 = baseKernel[baseOff + d] + convDelta[deltaBase + g];
            float y = k0 * subOut[rowBase + d];
            if (p.taps > 1u && tok >= 1u) {
                float k1 = baseKernel[baseOff + p.hidden + d] + convDelta[deltaBase + numGroups + g];
                y = fma(k1, subOut[size_t(tok - 1u) * p.hidden + d], y);
            }
            float v = xRes[rowBase + d] + y;
            xRes[rowBase + d] = v;
            sq = fma(v, v, sq);
        }
    }

    sq = simd_sum(sq);
    threadgroup float warpSq[8];
    if ((tid & 31u) == 0u) warpSq[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float invRms;
    if (tid == 0u) {
        float tot = (warpSq[0] + warpSq[1]) + (warpSq[2] + warpSq[3])
                  + (warpSq[4] + warpSq[5]) + (warpSq[6] + warpSq[7]);
        invRms = rsqrt(tot / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = invRms;
    if (p.hidden <= 2048u) {
        for (uint d = tid; d < p.hidden; d += 256u) {
            dst[rowBase + d] = (shVals[d] * sc) * normWeight[d];
        }
    } else {
        for (uint d = tid; d < p.hidden; d += 256u) {
            dst[rowBase + d] = (xRes[rowBase + d] * sc) * normWeight[d];
        }
    }
}

struct DFlashKVWriteParams {
    uint kvHeads;
    uint headDim;
    uint ringCap;
    uint startPos;
    uint tokens;
    float eps;
};

// Grid: (kvHeads, tokens, 1), Threadgroup: (128, 1, 1)
// Applies per-head RMSNorm + on-GPU full NeoX RoPE to context K and writes FP16 (K, V) into sliding ring KV.
kernel void eos_rmoe_dflash_kv_write_ctx(
        device const float *kIn [[buffer(0)]],
        device const float *vIn [[buffer(1)]],
        device const float *kNorm [[buffer(2)]],
        device const float *invFreq [[buffer(3)]], // [headDim/2]
        device half *ringKV [[buffer(4)]],         // [2 * window * kvHeads * headDim]
        constant DFlashKVWriteParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.kvHeads || t >= p.tokens) return;
    uint kvDim = p.kvHeads * p.headDim;
    bool active = tid < p.headDim;
    size_t inIdx = size_t(t) * kvDim + size_t(h) * p.headDim + tid;
    float kv = active ? kIn[inIdx] : 0.0f;
    float vv = active ? vIn[inIdx] : 0.0f;

    float sq = simd_sum(kv * kv);
    threadgroup float warpSq[4];
    uint warp = tid >> 5, lane = tid & 31;
    if (lane == 0u) warpSq[warp] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float invRms;
    if (tid == 0u) {
        float tot = warpSq[0] + warpSq[1] + warpSq[2] + warpSq[3];
        invRms = rsqrt(tot / float(p.headDim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float shK[128];
    shK[tid] = active ? ((kv * invRms) * kNorm[tid]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!active) return;
    uint halfDim = p.headDim >> 1;
    uint i = (tid < halfDim) ? tid : (tid - halfDim);
    float angle = float(p.startPos + t) * invFreq[i];
    float s = sin(angle);
    float c = cos(angle);
    float kRot = (tid < halfDim) ? (shK[tid] * c - shK[tid + halfDim] * s) : (shK[tid] * c + shK[i] * s);
    uint slot = (p.startPos + t) % p.ringCap;
    size_t dstBase = size_t(slot) * kvDim + size_t(h) * p.headDim + tid;
    ringKV[dstBase] = half(kRot);
    ringKV[size_t(p.ringCap) * kvDim + dstBase] = half(vv);
}

struct DFlashQKPrepParams {
    uint numHeads;
    uint kvHeads;
    uint headDim;
    uint tokens;
    uint startPos;
    float eps;
};

// Grid: (numHeads + kvHeads, tokens, 1), Threadgroup: (128, 1, 1)
// In-place per-head Q/K RMSNorm + on-GPU full NeoX RoPE for a DFlash2 draft block.
kernel void eos_rmoe_dflash_qk_prep(
        device float *qBuf [[buffer(0)]],
        device float *kBuf [[buffer(1)]],
        device const float *qNorm [[buffer(2)]],
        device const float *kNorm [[buffer(3)]],
        device const float *invFreq [[buffer(4)]], // [headDim/2]
        constant DFlashQKPrepParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint blk = tgid.x;
    uint t = tgid.y;
    if (t >= p.tokens) return;
    bool isQ = blk < p.numHeads;
    uint h = isQ ? blk : (blk - p.numHeads);
    uint stride = (isQ ? p.numHeads : p.kvHeads) * p.headDim;
    device float *vec = (isQ ? qBuf : kBuf) + size_t(t) * stride + size_t(h) * p.headDim;
    device const float *nw = isQ ? qNorm : kNorm;

    bool active = tid < p.headDim;
    float v = active ? vec[tid] : 0.0f;
    float sq = simd_sum(v * v);
    threadgroup float warpSq[4];
    uint warp = tid >> 5, lane = tid & 31;
    if (lane == 0u) warpSq[warp] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float invRms;
    if (tid == 0u) {
        float tot = warpSq[0] + warpSq[1] + warpSq[2] + warpSq[3];
        invRms = rsqrt(tot / float(p.headDim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float shV[128];
    shV[tid] = active ? ((v * invRms) * nw[tid]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!active) return;
    uint halfDim = p.headDim >> 1;
    uint i = (tid < halfDim) ? tid : (tid - halfDim);
    float angle = float(p.startPos + t) * invFreq[i];
    float s = sin(angle);
    float c = cos(angle);
    vec[tid] = (tid < halfDim) ? (shV[tid] * c - shV[tid + halfDim] * s) : (shV[tid] * c + shV[i] * s);
}

struct DFlashAttnParams {
    uint numHeads;
    uint kvHeads;
    uint headDim; // <= 128, multiple of 4
    uint window;
    uint ringCap;
    uint startPos;
    uint blockSize;
    uint isCausal;
    float scale;
};

// Grid: (numHeads, blockSize, 1), Threadgroup: (128, 1, 1) -> 4-simdgroup Split-K per (qHead, tok)!
// Uses power-of-2 ring bitmask, exp2 with pre-scaled qv, and warp-parallel ring KV scan.
kernel void eos_rmoe_dflash_attend(
        device const float *qBuf [[buffer(0)]],
        device const half *ringKV [[buffer(1)]],
        device const float *kBlk [[buffer(2)]],
        device const float *vBlk [[buffer(3)]],
        device float *outBuf [[buffer(4)]],
        constant DFlashAttnParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint qh = tgid.x;
    uint t = tgid.y;
    if (qh >= p.numHeads || t >= p.blockSize) return;
    uint headsPerKV = p.numHeads / p.kvHeads;
    uint kh = qh / headsPerKV;
    uint qDim = p.numHeads * p.headDim;
    uint kvDim = p.kvHeads * p.headDim;
    uint d4 = p.headDim >> 2;
    bool active = lane < d4;

    device const float4 *q4 = reinterpret_cast<device const float4 *>(qBuf + size_t(t) * qDim + size_t(qh) * p.headDim);
    float4 qv = active ? (q4[lane] * (p.scale * 1.4426950408889634f)) : float4(0.0f);

    uint posQ = p.startPos + t;
    uint minPos = (posQ + 1u > p.window) ? (posQ + 1u - p.window) : 0u;
    uint maxBlk = (p.isCausal != 0u) ? t : (p.blockSize - 1u);

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    size_t vPlaneOff = size_t(p.ringCap) * kvDim;
    size_t headOff = size_t(kh) * p.headDim;
    uint slot = (minPos + warp) % p.ringCap;
    for (uint kPos = minPos + warp; kPos < p.startPos; kPos += 4u) {
        size_t rowOff = size_t(slot) * kvDim + headOff;
        device const half4 *k4 = reinterpret_cast<device const half4 *>(ringKV + rowOff);
        device const half4 *v4 = reinterpret_cast<device const half4 *>(ringKV + vPlaneOff + rowOff);
        float4 kv = active ? float4(k4[lane]) : float4(0.0f);
        float4 vv = active ? float4(v4[lane]) : float4(0.0f);
        float sc = simd_sum(dot(qv, kv));
        float mNew = max(m, sc);
        float alpha = (m == -INFINITY) ? 0.0f : exp2(m - mNew);
        float w = exp2(sc - mNew);
        l = fma(l, alpha, w);
        acc = fma(acc, float4(alpha), float4(w) * vv);
        m = mNew;
        slot += 4u;
        if (slot >= p.ringCap) slot -= p.ringCap;
    }
    if (warp == 0u) {
        for (uint j = 0u; j <= maxBlk; ++j) {
            size_t rowOff = size_t(j) * kvDim + headOff;
            device const float4 *k4 = reinterpret_cast<device const float4 *>(kBlk + rowOff);
            device const float4 *v4 = reinterpret_cast<device const float4 *>(vBlk + rowOff);
            float4 kv = active ? k4[lane] : float4(0.0f);
            float4 vv = active ? v4[lane] : float4(0.0f);
            float sc = simd_sum(dot(qv, kv));
            float mNew = max(m, sc);
            float alpha = (m == -INFINITY) ? 0.0f : exp2(m - mNew);
            float w = exp2(sc - mNew);
            l = fma(l, alpha, w);
            acc = fma(acc, float4(alpha), float4(w) * vv);
            m = mNew;
        }
    }

    threadgroup float shM[4];
    threadgroup float shL[4];
    threadgroup float4 shAcc[4][32];
    if (lane == 0u) {
        shM[warp] = m;
        shL[warp] = l;
    }
    if (active) {
        shAcc[warp][lane] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u && active) {
        float mMax = max(max(shM[0], shM[1]), max(shM[2], shM[3]));
        float totL = 0.0f;
        float4 totAcc = float4(0.0f);
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            float lk = shL[k];
            if (lk > 0.0f) {
                float sc = exp2(shM[k] - mMax);
                totL = fma(lk, sc, totL);
                totAcc = fma(shAcc[k][lane], float4(sc), totAcc);
            }
        }
        float invL = (totL > 0.0f) ? (1.0f / totL) : 0.0f;
        device float4 *o4 = reinterpret_cast<device float4 *>(outBuf + size_t(t) * qDim + size_t(qh) * p.headDim);
        o4[lane] = totAcc * invL;
    }
}

struct DFlashSwiGLUParams {
    uint count;
};

// Grid: ((count + 255) / 256, 1, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_dflash_swiglu(
        device const float *gate [[buffer(0)]],
        device const float *up [[buffer(1)]],
        device float *dst [[buffer(2)]],
        constant DFlashSwiGLUParams &p [[buffer(3)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) return;
    float g = gate[gid];
    dst[gid] = (g * q4_sigmoid(g)) * up[gid];
}

// 32-row/TG, K_TILE=64, no-split-K mixed-precision simdgroup_half8x8->float8x8 BF16 GEMM
// for DFlash2 projections (rows >= 512, cols % 64 == 0). Shares shX across all 4 warps (32 rows),
// cutting input reads 4x and loop barriers 2x vs the 8-row/TG split-K router kernel.
// Grid: ((rows+31)/32, (tokens+BN-1)/BN, 1), Threadgroup: (128, 1, 1)
template <uint BN>
inline void bf16_mm_32r_impl(
        device const ushort *weight,
        device const float *input,
        device float *out,
        constant RouterParams &p,
        threadgroup half *shX,
        threadgroup half *shW,
        uint tid,
        uint2 tgid) {
    uint warp = tid >> 5, lane = tid & 31;
    uint tokBase = tgid.y * BN;
    uint rowBase = tgid.x * 32u + warp * 8u;
    uint rLocal = lane >> 2, cPair = lane & 3;
    uint row = rowBase + rLocal;
    bool validRow = row < p.numExperts;
    device const uint4 *wRow = reinterpret_cast<device const uint4 *>(weight + size_t(validRow ? row : 0u) * p.hidden);
    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(input);
    uint stride4 = p.hidden >> 2;
    threadgroup half *warpW = shW + warp * 512u;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint t0 = tid >> 4, v4 = tid & 15;
    uint kv = v4 << 2;
    for (uint k = 0u; k < p.hidden; k += 64u) {
        uint k4 = k >> 2;
        uint g0 = tokBase + t0;
        half4 xv0 = (g0 < p.tokens) ? half4(xBase4[size_t(g0) * stride4 + k4 + v4]) : half4(0.0h);
        shX[(kv + 0u) * BN + t0] = xv0.x;
        shX[(kv + 1u) * BN + t0] = xv0.y;
        shX[(kv + 2u) * BN + t0] = xv0.z;
        shX[(kv + 3u) * BN + t0] = xv0.w;
        if (BN == 16u) {
            uint lt1 = t0 + 8u;
            uint g1 = tokBase + lt1;
            half4 xv1 = (g1 < p.tokens) ? half4(xBase4[size_t(g1) * stride4 + k4 + v4]) : half4(0.0h);
            shX[(kv + 0u) * BN + lt1] = xv1.x;
            shX[(kv + 1u) * BN + lt1] = xv1.y;
            shX[(kv + 2u) * BN + lt1] = xv1.z;
            shX[(kv + 3u) * BN + lt1] = xv1.w;
        }
        half4 a0 = half4(0.0h), a1 = half4(0.0h), b0 = half4(0.0h), b1 = half4(0.0h);
        if (validRow) {
            uint wBase = (k >> 3) + cPair * 2u;
            bf16_unpack8_h(wRow[wBase], a0, a1);
            bf16_unpack8_h(wRow[wBase + 1u], b0, b1);
        }
        threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(warpW + rLocal * 64u + cPair * 16u);
        dstW4[0] = a0; dstW4[1] = a1; dstW4[2] = b0; dstW4[3] = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mW, mX0;
            simdgroup_load(mW, warpW + kk, 64);
            simdgroup_load(mX0, shX + kk * BN, BN);
            simdgroup_multiply_accumulate(acc0, mW, mX0, acc0);
            if (BN == 16u) {
                simdgroup_half8x8 mX1;
                simdgroup_load(mX1, shX + kk * BN + 8u, BN);
                simdgroup_multiply_accumulate(acc1, mW, mX1, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *warpOut = reinterpret_cast<threadgroup float *>(warpW);
    simdgroup_store(acc0, warpOut, BN);
    if (BN == 16u) simdgroup_store(acc1, warpOut + 8u, BN);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 8u * BN; idx += 32u) {
        uint r = idx & 7u, t = idx >> 3;
        uint outRow = rowBase + r;
        uint gt = tokBase + t;
        if (outRow < p.numExperts && gt < p.tokens) {
            out[size_t(gt) * p.numExperts + outRow] = warpOut[r * BN + t];
        }
    }
}

kernel void eos_rmoe_bf16_mm_b8(
        device const ushort *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *out [[buffer(2)]],
        constant RouterParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[8 * 64];
    threadgroup half shW[4 * 512];
    bf16_mm_32r_impl<8u>(weight, input, out, p, shX, shW, tid, tgid);
}

kernel void eos_rmoe_bf16_mm_b16(
        device const ushort *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *out [[buffer(2)]],
        constant RouterParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[16 * 64];
    threadgroup half shW[4 * 512];
    bf16_mm_32r_impl<16u>(weight, input, out, p, shX, shW, tid, tgid);
}

// Fused 32-row/TG, K_TILE=64 DFlash2 BF16 Gate+Up+SwiGLU (uncapped, B=3..8).
// Reads normBuf ONCE for both Gate & Up, shares shX across 4 warps (32 rows),
// eliminates 4-warp split-K reduction and intermediate upBuf traffic.
// Grid: ((width+31)/32, 1, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_dflash_gate_up_swiglu_bf16_b8(
        device const ushort *gateW [[buffer(0)]],
        device const ushort *upW [[buffer(1)]],
        device const float *input [[buffer(2)]],
        device float *actOut [[buffer(3)]],
        constant SharedExpertParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[8 * 64];
    threadgroup half shW[4 * 512];
    uint warp = tid >> 5, lane = tid & 31;
    uint rowBase = tgid.x * 32u + warp * 8u;
    uint rLocal = lane >> 2, cPair = lane & 3;
    uint row = rowBase + rLocal;
    bool validRow = row < p.width;

    device const uint4 *gRow = reinterpret_cast<device const uint4 *>(gateW + size_t(validRow ? row : 0u) * p.hidden);
    device const uint4 *uRow = reinterpret_cast<device const uint4 *>(upW + size_t(validRow ? row : 0u) * p.hidden);
    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(input);
    uint stride4 = p.hidden >> 2;
    threadgroup half *warpW = shW + warp * 512u;
    threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(warpW + rLocal * 64u + cPair * 16u);

    simdgroup_float8x8 gAcc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 uAcc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint t0 = tid >> 4, v4 = tid & 15;
    uint kv = v4 << 2;
    for (uint k = 0u; k < p.hidden; k += 64u) {
        uint k4 = k >> 2;
        half4 xv = (t0 < p.tokens) ? half4(xBase4[size_t(t0) * stride4 + k4 + v4]) : half4(0.0h);
        shX[(kv + 0u) * 8u + t0] = xv.x;
        shX[(kv + 1u) * 8u + t0] = xv.y;
        shX[(kv + 2u) * 8u + t0] = xv.z;
        shX[(kv + 3u) * 8u + t0] = xv.w;
        half4 a0 = half4(0.0h), a1 = half4(0.0h), b0 = half4(0.0h), b1 = half4(0.0h);
        uint wBase = (k >> 3) + cPair * 2u;
        if (validRow) {
            bf16_unpack8_h(gRow[wBase], a0, a1);
            bf16_unpack8_h(gRow[wBase + 1u], b0, b1);
        }
        dstW4[0] = a0; dstW4[1] = a1; dstW4[2] = b0; dstW4[3] = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mW, mX;
            simdgroup_load(mW, warpW + kk, 64);
            simdgroup_load(mX, shX + kk * 8u, 8u);
            simdgroup_multiply_accumulate(gAcc, mW, mX, gAcc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (validRow) {
            bf16_unpack8_h(uRow[wBase], a0, a1);
            bf16_unpack8_h(uRow[wBase + 1u], b0, b1);
        }
        dstW4[0] = a0; dstW4[1] = a1; dstW4[2] = b0; dstW4[3] = b1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mW, mX;
            simdgroup_load(mW, warpW + kk, 64);
            simdgroup_load(mX, shX + kk * 8u, 8u);
            simdgroup_multiply_accumulate(uAcc, mW, mX, uAcc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *warpOut = reinterpret_cast<threadgroup float *>(warpW);
    simdgroup_store(gAcc, warpOut, 8u);
    simdgroup_store(uAcc, warpOut + 64u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint r = idx & 7u, t = idx >> 3;
        uint outRow = rowBase + r;
        if (outRow < p.width && t < p.tokens) {
            float g = warpOut[r * 8u + t];
            float u = warpOut[64u + r * 8u + t];
            actOut[size_t(t) * p.width + outRow] = (g * q4_sigmoid(g)) * u;
        }
    }
}

// ---------------------------------------------------------------------------
// NVFP4 (block-16 E2M1 + UE4M3 + global scale2) DFlash2 kernels
// Branchless ALU decoding, zero LUT, zero subnormals, FP32 scale2 epilogue.
// ---------------------------------------------------------------------------

struct NVFP4MMParams {
    uint rows;
    uint cols;
    uint tokens;
    float scale2;
};

struct NVFP4GUParams {
    uint hidden;
    uint width;
    uint tokens;
    float gateScale2;
    float upScale2;
};

inline float rmoe_nvfp4_ue4m3_f(uchar s) {
    uint b = uint(s);
    uint e = b >> 3;
    uint m = b & 7u;
    float norm = as_type<float>(((e + 120u) << 23) | (m << 20));
    float sub = float(m) * 0.001953125f;
    float v = select(sub, norm, e != 0u);
    return select(0.0f, v, b < 0x7fu);
}

inline half4 rmoe_nvfp4_unpack4_h(uint w16) {
    uint4 n = (uint4(w16) >> uint4(0u, 4u, 8u, 12u)) & 0xfu;
    uint4 sign = (n & 8u) << 12;
    uint4 mag = n & 7u;
    uint4 hbits = select((mag + 28u) << 9, mag * 0x3800u, mag < 2u);
    return as_type<half4>(ushort4(sign | hbits));
}

template <uint BN>
inline void nvfp4_mm_32r_impl(
        device const uchar *codes,
        device const uchar *scales,
        device const float *input,
        device float *out,
        constant NVFP4MMParams &p,
        threadgroup half *shX,
        threadgroup half *shW,
        uint tid,
        uint2 tgid) {
    uint warp = tid >> 5, lane = tid & 31;
    uint tokBase = tgid.y * BN;
    uint rowBase = tgid.x * 32u + warp * 8u;
    uint rLocal = lane >> 2, cPair = lane & 3u;
    uint row = rowBase + rLocal;
    bool validRow = row < p.rows;
    uint rowCodeBytes = p.cols >> 1;
    uint rowGroups = p.cols >> 4;
    device const uchar *cRow = codes + size_t(validRow ? row : 0u) * rowCodeBytes;
    device const uchar *sRow = scales + size_t(validRow ? row : 0u) * rowGroups;
    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(input);
    uint stride4 = p.cols >> 2;
    threadgroup half *warpW = shW + warp * 512u;
    threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(warpW + rLocal * 64u + cPair * 16u);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint t0 = tid >> 4, v4 = tid & 15u;
    uint kv = v4 << 2;
    for (uint k = 0u; k < p.cols; k += 64u) {
        uint k4 = k >> 2;
        uint g0 = tokBase + t0;
        half4 xv0 = (g0 < p.tokens) ? half4(xBase4[size_t(g0) * stride4 + k4 + v4]) : half4(0.0h);
        shX[(kv + 0u) * BN + t0] = xv0.x;
        shX[(kv + 1u) * BN + t0] = xv0.y;
        shX[(kv + 2u) * BN + t0] = xv0.z;
        shX[(kv + 3u) * BN + t0] = xv0.w;
        if (BN == 16u) {
            uint lt1 = t0 + 8u;
            uint g1 = tokBase + lt1;
            half4 xv1 = (g1 < p.tokens) ? half4(xBase4[size_t(g1) * stride4 + k4 + v4]) : half4(0.0h);
            shX[(kv + 0u) * BN + lt1] = xv1.x;
            shX[(kv + 1u) * BN + lt1] = xv1.y;
            shX[(kv + 2u) * BN + lt1] = xv1.z;
            shX[(kv + 3u) * BN + lt1] = xv1.w;
        }
        half4 a0 = half4(0.0h), a1 = half4(0.0h), b0 = half4(0.0h), b1 = half4(0.0h);
        if (validRow) {
            uint grp = (k >> 4) + cPair;
            uint2 pk = *reinterpret_cast<device const uint2 *>(cRow + (grp << 3));
            half sc = half(rmoe_nvfp4_ue4m3_f(sRow[grp]));
            a0 = rmoe_nvfp4_unpack4_h(pk.x) * sc;
            a1 = rmoe_nvfp4_unpack4_h(pk.x >> 16) * sc;
            b0 = rmoe_nvfp4_unpack4_h(pk.y) * sc;
            b1 = rmoe_nvfp4_unpack4_h(pk.y >> 16) * sc;
        }
        dstW4[0] = a0; dstW4[1] = a1; dstW4[2] = b0; dstW4[3] = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mW, mX0;
            simdgroup_load(mW, warpW + kk, 64);
            simdgroup_load(mX0, shX + kk * BN, BN);
            simdgroup_multiply_accumulate(acc0, mW, mX0, acc0);
            if (BN == 16u) {
                simdgroup_half8x8 mX1;
                simdgroup_load(mX1, shX + kk * BN + 8u, BN);
                simdgroup_multiply_accumulate(acc1, mW, mX1, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *warpOut = reinterpret_cast<threadgroup float *>(warpW);
    simdgroup_store(acc0, warpOut, BN);
    if (BN == 16u) simdgroup_store(acc1, warpOut + 8u, BN);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float s2 = p.scale2;
    for (uint idx = lane; idx < 8u * BN; idx += 32u) {
        uint r = idx & 7u, t = idx >> 3;
        uint outRow = rowBase + r;
        uint gt = tokBase + t;
        if (outRow < p.rows && gt < p.tokens) {
            out[size_t(gt) * p.rows + outRow] = warpOut[r * BN + t] * s2;
        }
    }
}

// Grid: ((rows+31)/32, 1, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_dflash_nvfp4_mm_b8(
        device const uchar *codes [[buffer(0)]],
        device const uchar *scales [[buffer(1)]],
        device const float *input [[buffer(2)]],
        device float *out [[buffer(3)]],
        constant NVFP4MMParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[8 * 64];
    threadgroup half shW[4 * 512];
    nvfp4_mm_32r_impl<8u>(codes, scales, input, out, p, shX, shW, tid, tgid);
}

// Grid: ((rows+31)/32, (tokens+15)/16, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_dflash_nvfp4_mm_b16(
        device const uchar *codes [[buffer(0)]],
        device const uchar *scales [[buffer(1)]],
        device const float *input [[buffer(2)]],
        device float *out [[buffer(3)]],
        constant NVFP4MMParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[16 * 64];
    threadgroup half shW[4 * 512];
    nvfp4_mm_32r_impl<16u>(codes, scales, input, out, p, shX, shW, tid, tgid);
}

// Fused 32-row/TG, K_TILE=64 DFlash2 NVFP4 Gate+Up+SwiGLU for B <= 8.
// Grid: ((width+31)/32, 1, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_dflash_nvfp4_gu_b8(
        device const uchar *gateCodes [[buffer(0)]],
        device const uchar *gateScales [[buffer(1)]],
        device const uchar *upCodes [[buffer(2)]],
        device const uchar *upScales [[buffer(3)]],
        device const float *input [[buffer(4)]],
        device float *actOut [[buffer(5)]],
        constant NVFP4GUParams &p [[buffer(6)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[8 * 64];
    threadgroup half shW[4 * 512];
    uint warp = tid >> 5, lane = tid & 31u;
    uint rowBase = tgid.x * 32u + warp * 8u;
    uint rLocal = lane >> 2, cPair = lane & 3u;
    uint row = rowBase + rLocal;
    bool validRow = row < p.width;

    uint rowCodeBytes = p.hidden >> 1;
    uint rowGroups = p.hidden >> 4;
    device const uchar *gcRow = gateCodes + size_t(validRow ? row : 0u) * rowCodeBytes;
    device const uchar *gsRow = gateScales + size_t(validRow ? row : 0u) * rowGroups;
    device const uchar *ucRow = upCodes + size_t(validRow ? row : 0u) * rowCodeBytes;
    device const uchar *usRow = upScales + size_t(validRow ? row : 0u) * rowGroups;
    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(input);
    uint stride4 = p.hidden >> 2;
    threadgroup half *warpW = shW + warp * 512u;
    threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(warpW + rLocal * 64u + cPair * 16u);

    simdgroup_float8x8 gAcc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 uAcc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint t0 = tid >> 4, v4 = tid & 15u;
    uint kv = v4 << 2;
    for (uint k = 0u; k < p.hidden; k += 64u) {
        uint k4 = k >> 2;
        half4 xv = (t0 < p.tokens) ? half4(xBase4[size_t(t0) * stride4 + k4 + v4]) : half4(0.0h);
        shX[(kv + 0u) * 8u + t0] = xv.x;
        shX[(kv + 1u) * 8u + t0] = xv.y;
        shX[(kv + 2u) * 8u + t0] = xv.z;
        shX[(kv + 3u) * 8u + t0] = xv.w;
        uint grp = (k >> 4) + cPair;
        half4 a0 = half4(0.0h), a1 = half4(0.0h), b0 = half4(0.0h), b1 = half4(0.0h);
        if (validRow) {
            uint2 pk = *reinterpret_cast<device const uint2 *>(gcRow + (grp << 3));
            half sc = half(rmoe_nvfp4_ue4m3_f(gsRow[grp]));
            a0 = rmoe_nvfp4_unpack4_h(pk.x) * sc;
            a1 = rmoe_nvfp4_unpack4_h(pk.x >> 16) * sc;
            b0 = rmoe_nvfp4_unpack4_h(pk.y) * sc;
            b1 = rmoe_nvfp4_unpack4_h(pk.y >> 16) * sc;
        }
        dstW4[0] = a0; dstW4[1] = a1; dstW4[2] = b0; dstW4[3] = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mW, mX;
            simdgroup_load(mW, warpW + kk, 64);
            simdgroup_load(mX, shX + kk * 8u, 8u);
            simdgroup_multiply_accumulate(gAcc, mW, mX, gAcc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (validRow) {
            uint2 pk = *reinterpret_cast<device const uint2 *>(ucRow + (grp << 3));
            half sc = half(rmoe_nvfp4_ue4m3_f(usRow[grp]));
            a0 = rmoe_nvfp4_unpack4_h(pk.x) * sc;
            a1 = rmoe_nvfp4_unpack4_h(pk.x >> 16) * sc;
            b0 = rmoe_nvfp4_unpack4_h(pk.y) * sc;
            b1 = rmoe_nvfp4_unpack4_h(pk.y >> 16) * sc;
        }
        dstW4[0] = a0; dstW4[1] = a1; dstW4[2] = b0; dstW4[3] = b1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mW, mX;
            simdgroup_load(mW, warpW + kk, 64);
            simdgroup_load(mX, shX + kk * 8u, 8u);
            simdgroup_multiply_accumulate(uAcc, mW, mX, uAcc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *warpOut = reinterpret_cast<threadgroup float *>(warpW);
    simdgroup_store(gAcc, warpOut, 8u);
    simdgroup_store(uAcc, warpOut + 64u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float gs2 = p.gateScale2;
    float us2 = p.upScale2;
    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint r = idx & 7u, t = idx >> 3;
        uint outRow = rowBase + r;
        if (outRow < p.width && t < p.tokens) {
            float g = warpOut[r * 8u + t] * gs2;
            float u = warpOut[64u + r * 8u + t] * us2;
            actOut[size_t(t) * p.width + outRow] = (g * q4_sigmoid(g)) * u;
        }
    }
}

struct VocabPackSubsetParams {
    uint subRows;
    uint fullRows;
    uint cols;
};

// Grid: (subRows, 1, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_vocab_pack_subset(
        device const uchar *srcPacked [[buffer(0)]],
        device uchar *dstPacked [[buffer(1)]],
        device const int *rowMap [[buffer(2)]],
        constant VocabPackSubsetParams &p [[buffer(3)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    uint subRow = tgId;
    if (subRow >= p.subRows) return;
    int srcRow = rowMap[subRow];
    if (srcRow < 0 || uint(srcRow) >= p.fullRows) return;

    uint rowCodeBytes = p.cols >> 1;
    uint rowCodeWords = rowCodeBytes >> 2;
    device const uint *srcCodes = reinterpret_cast<device const uint *>(srcPacked + size_t(srcRow) * rowCodeBytes);
    device uint *dstCodes = reinterpret_cast<device uint *>(dstPacked + size_t(subRow) * rowCodeBytes);
    for (uint i = tid; i < rowCodeWords; i += 256u) {
        dstCodes[i] = srcCodes[i];
    }

    uint groups = p.cols >> 6;
    device const float *srcScales = reinterpret_cast<device const float *>(srcPacked + size_t(p.fullRows) * rowCodeBytes) + size_t(srcRow) * groups;
    device float *dstScales = reinterpret_cast<device float *>(dstPacked + size_t(p.subRows) * rowCodeBytes) + size_t(subRow) * groups;
    for (uint g = tid; g < groups; g += 256u) {
        dstScales[g] = srcScales[g];
    }
}

struct DFlashSelectGreedyParams {
    int anchorToken;
    float minCumProb;
    int vocabSize;
    int rank;
    int topK;
    int count;
    int topKStrideWords;
    int logitOffWords;
    int invalidWordOff;
    float outputMult;
    int hasShortMap;
};

// Grid: (1, 1, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_dflash_select_greedy(
        device const uint *topKOut [[buffer(0)]],
        device const float *selProj [[buffer(1)]],
        device const ushort *predCodebook [[buffer(2)]],
        device const ushort *succCodebook [[buffer(3)]],
        device const int *shortVocabMap [[buffer(4)]],
        device int *outTokens [[buffer(5)]],
        constant DFlashSelectGreedyParams &p [[buffer(6)]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shCtx[1024];
    threadgroup int shCandID[64];
    threadgroup float shCandLogit[64];
    threadgroup float shScores[64];
    threadgroup int shPrev;
    threadgroup int shStop;
    threadgroup float shCumProb;

    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int k = (p.topK <= 64) ? p.topK : 64;

    if (tid == 0u) {
        shPrev = p.anchorToken;
        shStop = 0;
        shCumProb = 1.0f;
        outTokens[0] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int slot = 0; slot < p.count; ++slot) {
        if (shStop != 0) break;
        int prev = shPrev;
        if (prev < 0 || prev >= p.vocabSize) {
            if (tid == 0u) outTokens[0] = -2;
            return;
        }
        device const uint *slotOut = topKOut + size_t(slot) * size_t(p.topKStrideWords);
        if (tid == 0u && p.invalidWordOff >= 0) {
            if (int(slotOut[p.invalidWordOff]) != 0x7fffffff) {
                shStop = 1;
                outTokens[0] = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (shStop != 0) return;

        device const ushort *predRow = predCodebook + size_t(prev) * size_t(p.rank);
        device const float *hp = selProj + size_t(slot) * size_t(p.rank);
        for (int r = int(tid); r < p.rank && r < 1024; r += 256) {
            float pv = as_type<float>(uint(predRow[r]) << 16);
            shCtx[r] = pv * hp[r];
        }
        if (int(tid) < k) {
            int localID = int(slotOut[tid]);
            int gid = localID;
            if (p.hasShortMap != 0 && localID >= 0) {
                gid = shortVocabMap[localID];
            }
            shCandID[tid] = gid;
            shCandLogit[tid] = as_type<float>(slotOut[p.logitOffWords + int(tid)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ci = int(warp); ci < k; ci += 8) {
            int gid = shCandID[ci];
            float score = -INFINITY;
            if (gid >= 0 && gid < p.vocabSize) {
                device const ushort *succRow = succCodebook + size_t(gid) * size_t(p.rank);
                float sum = 0.0f;
                for (int r = int(lane); r < p.rank && r < 1024; r += 32) {
                    float sv = as_type<float>(uint(succRow[r]) << 16);
                    sum = fma(shCtx[r], sv, sum);
                }
                sum = simd_sum(sum);
                if (lane == 0u) {
                    score = fma(shCandLogit[ci], p.outputMult, sum);
                }
            }
            if (lane == 0u) {
                shScores[ci] = score;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            int bestIdx = 0;
            float bestScore = -INFINITY;
            for (int ci = 0; ci < k; ++ci) {
                float sc = shScores[ci];
                if (sc > bestScore) {
                    bestScore = sc;
                    bestIdx = ci;
                }
            }
            int chosen = shCandID[bestIdx];
            outTokens[1 + slot] = chosen;
            outTokens[0] = slot + 1;
            shPrev = chosen;
            if (p.minCumProb > 0.0f && isfinite(bestScore)) {
                float sumExp = 0.0f;
                for (int ci = 0; ci < k; ++ci) {
                    float sc = shScores[ci];
                    if (isfinite(sc)) {
                        sumExp += exp(sc - bestScore);
                    }
                }
                if (sumExp > 0.0f) {
                    float cp = shCumProb * (1.0f / sumExp);
                    shCumProb = cp;
                    if (slot >= 2 && cp < p.minCumProb) {
                        shStop = 1;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
