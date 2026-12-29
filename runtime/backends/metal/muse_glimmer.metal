#include <metal_stdlib>
using namespace metal;

// Exact E2M1 magnitude & sign LUT (low nibble = even index, high nibble = odd index).
constant float c_e2m1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Exact branchless IEEE/NVIDIA FP8 E4M3FN decode matching recurrent_moe_nvfp4_sm120.cu.
inline float glimmer_decode_ue4m3(uchar raw) {
    uint b = uint(raw & 0x7fu);
    if (b == 0x7fu) return 0.0f;
    uint e = b >> 3;
    if (e == 0u) return float(b) * (1.0f / 512.0f);
    return as_type<float>(((e + 120u) << 23) | ((b & 7u) << 20));
}

inline float glimmer_dot_e2m1_group(uint2 c, float4 x0, float4 x1, float4 x2, float4 x3) {
    float s = 0.0f;
    s = fma(c_e2m1[(c.x >>  0) & 0xfu], x0.x, s);
    s = fma(c_e2m1[(c.x >>  4) & 0xfu], x0.y, s);
    s = fma(c_e2m1[(c.x >>  8) & 0xfu], x0.z, s);
    s = fma(c_e2m1[(c.x >> 12) & 0xfu], x0.w, s);
    s = fma(c_e2m1[(c.x >> 16) & 0xfu], x1.x, s);
    s = fma(c_e2m1[(c.x >> 20) & 0xfu], x1.y, s);
    s = fma(c_e2m1[(c.x >> 24) & 0xfu], x1.z, s);
    s = fma(c_e2m1[(c.x >> 28) & 0xfu], x1.w, s);

    s = fma(c_e2m1[(c.y >>  0) & 0xfu], x2.x, s);
    s = fma(c_e2m1[(c.y >>  4) & 0xfu], x2.y, s);
    s = fma(c_e2m1[(c.y >>  8) & 0xfu], x2.z, s);
    s = fma(c_e2m1[(c.y >> 12) & 0xfu], x2.w, s);
    s = fma(c_e2m1[(c.y >> 16) & 0xfu], x3.x, s);
    s = fma(c_e2m1[(c.y >> 20) & 0xfu], x3.y, s);
    s = fma(c_e2m1[(c.y >> 24) & 0xfu], x3.z, s);
    s = fma(c_e2m1[(c.y >> 28) & 0xfu], x3.w, s);
    return s;
}

inline float nvfp4_gemv_row_simd(
    device const uchar* wCodes,
    device const uchar* wScales,
    float wGlobalScale,
    device const float* x,
    uint row,
    uint cols,
    uint lane
) {
    uint groups = cols >> 4;
    device const uchar* rowC = wCodes + (ulong)row * (cols >> 1);
    device const uchar* rowS = wScales + (ulong)row * groups;
    device const float4* x4 = reinterpret_cast<device const float4*>(x);

    float acc = 0.0f;
    for (uint g = lane; g < groups; g += 32u) {
        uint2 c = *reinterpret_cast<device const uint2*>(rowC + (g << 3));
        float sc = glimmer_decode_ue4m3(rowS[g]);
        uint base4 = g << 2;
        acc = fma(glimmer_dot_e2m1_group(c, x4[base4], x4[base4 + 1], x4[base4 + 2], x4[base4 + 3]), sc, acc);
    }
    return simd_sum(acc) * wGlobalScale;
}

inline float glimmer_tg_sum_512(float v, uint tid, uint tsize, uint sg, uint lane, threadgroup float* wSum) {
    v = simd_sum(v);
    if (lane == 0u) wSum[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nSG = (tsize + 31u) >> 5;
    float tot = 0.0f;
    if (sg == 0u) {
        float wv = (lane < nSG) ? wSum[lane] : 0.0f;
        wv = simd_sum(wv);
        if (lane == 0u) wSum[0] = wv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tot = wSum[0];
    return tot;
}

// EOS_KUDA_GLIMMER

// 1) Direct GPU NVFP4 embedding lookup (tokenID = dState[2]).
// Grid: ceil((cols/16) / 64) threadgroups of 64 threads.
kernel void glimmer_metal_embed_dequant(
    device const uchar* embedCodes   [[buffer(0)]],
    device const uchar* embedScales  [[buffer(1)]],
    constant float& embedScale2      [[buffer(2)]],
    device const int* dState         [[buffer(3)]],
    device float* outX               [[buffer(4)]],
    constant int& cols               [[buffer(5)]],
    uint tid                         [[thread_position_in_grid]]
) {
    uint groups = uint(cols) >> 4;
    if (tid >= groups) return;
    uint tok = uint(dState[2]);
    float s = embedScale2 * glimmer_decode_ue4m3(embedScales[(ulong)tok * groups + tid]);
    device const uchar* cb = embedCodes + (ulong)tok * (uint(cols) >> 1) + (tid << 3);
    device float* dst = outX + (tid << 4);
    for (uint j = 0; j < 8u; ++j) {
        uchar b = cb[j];
        dst[j * 2u + 0u] = c_e2m1[b & 0xfu] * s;
        dst[j * 2u + 1u] = c_e2m1[(b >> 4) & 0xfu] * s;
    }
}

// 2) Weightless embed RMSNorm (in-place on x) + layer 0 GemmaRMSNorm(1 + wNext) into out (+ optional half outH).
// Dispatch: 1 TG of 256/512 threads.
kernel void glimmer_metal_embed_norm_prenorm(
    device float* x                  [[buffer(0)]],
    device const float* wNext        [[buffer(1)]],
    device float* out                [[buffer(2)]],
    constant int& n                  [[buffer(3)]],
    constant float& eps              [[buffer(4)]],
    device half* outH                [[buffer(5)]],
    constant int& writeH             [[buffer(6)]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint tsize                       [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    // SIMD group zero may begin the next reduction before the other
    // groups have read the first result. Give each pass its own storage.
    threadgroup float wSum[16], nextSum[16];
    uint nu = uint(n);
    float sum = 0.0f;
    for (uint i = tid; i < nu; i += tsize) {
        float v = x[i];
        sum = fma(v, v, sum);
    }
    float inv1 = rsqrt(glimmer_tg_sum_512(sum, tid, tsize, sg, lane, wSum) / float(nu) + eps);
    float sum2 = 0.0f;
    for (uint i = tid; i < nu; i += tsize) {
        float v = x[i] * inv1;
        x[i] = v;
        sum2 = fma(v, v, sum2);
    }
    float inv2 = rsqrt(glimmer_tg_sum_512(sum2, tid, tsize, sg, lane, nextSum) / float(nu) + eps);
    for (uint i = tid; i < nu; i += tsize) {
        float o = x[i] * inv2 * (1.0f + wNext[i]);
        out[i] = o;
        if (writeH != 0) outH[i] = half(o);
    }
}

// 3) Fused post-norm (1+wPost, postEps) + residual add + next pre-norm (+ optional half outH).
// Register-resident fast path for tsize == 512 && n <= 512*14 (Muse Glimmer: 6656 = 512*13).
kernel void glimmer_metal_postnorm_add_prenorm(
    device const float* in           [[buffer(0)]],
    device const float* wPost        [[buffer(1)]],
    device float* residual           [[buffer(2)]],
    device const float* wNext        [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& n                  [[buffer(5)]],
    constant float& postEps          [[buffer(6)]],
    constant float& preEps           [[buffer(7)]],
    constant int& addOneNext         [[buffer(8)]],
    device half* outH                [[buffer(9)]],
    constant int& writeH             [[buffer(10)]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint tsize                       [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    // SIMD group zero may begin the next reduction before the other
    // groups have read the first result. Give each pass its own storage.
    threadgroup float wSum[16], nextSum[16];
    uint nu = uint(n);
    if (tsize == 512u && nu <= 512u * 14u) {
        float inR[14];
        float resR[14];
        float sum = 0.0f;
        uint cnt = 0u;
        for (uint i = tid; i < nu; i += 512u) {
            float v = in[i];
            inR[cnt] = v;
            resR[cnt] = residual[i];
            sum = fma(v, v, sum);
            cnt++;
        }
        float invPost = rsqrt(glimmer_tg_sum_512(sum, tid, tsize, sg, lane, wSum) / float(nu) + postEps);
        float sumNext = 0.0f;
        uint k = 0u;
        for (uint i = tid; i < nu; i += 512u) {
            float r = resR[k] + inR[k] * invPost * (1.0f + wPost[i]);
            residual[i] = r;
            resR[k] = r;
            sumNext = fma(r, r, sumNext);
            k++;
        }
        float invPre = rsqrt(glimmer_tg_sum_512(sumNext, tid, tsize, sg, lane, nextSum) / float(nu) + preEps);
        k = 0u;
        for (uint i = tid; i < nu; i += 512u) {
            float wn = wNext[i];
            float sc = (addOneNext != 0) ? (1.0f + wn) : wn;
            float o = resR[k] * invPre * sc;
            out[i] = o;
            if (writeH != 0) outH[i] = half(o);
            k++;
        }
        return;
    }

    float sum = 0.0f;
    for (uint i = tid; i < nu; i += tsize) {
        float v = in[i];
        sum = fma(v, v, sum);
    }
    float invPost = rsqrt(glimmer_tg_sum_512(sum, tid, tsize, sg, lane, wSum) / float(nu) + postEps);
    float sumNext = 0.0f;
    for (uint i = tid; i < nu; i += tsize) {
        float r = residual[i] + in[i] * invPost * (1.0f + wPost[i]);
        residual[i] = r;
        sumNext = fma(r, r, sumNext);
    }
    float invPre = rsqrt(glimmer_tg_sum_512(sumNext, tid, tsize, sg, lane, nextSum) / float(nu) + preEps);
    for (uint i = tid; i < nu; i += tsize) {
        float wn = wNext[i];
        float sc = (addOneNext != 0) ? (1.0f + wn) : wn;
        float o = residual[i] * invPre * sc;
        out[i] = o;
        if (writeH != 0) outH[i] = half(o);
    }
}

// 4) NVFP4 GEMV (tokens=1): 4 simdgroups/TG (128 threads), 1 simdgroup/row.
kernel void glimmer_metal_nvfp4_gemv(
    device const uchar* wCodes       [[buffer(0)]],
    device const uchar* wScales      [[buffer(1)]],
    constant float& wGlobalScale     [[buffer(2)]],
    device const float* x            [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& rows               [[buffer(5)]],
    constant int& cols               [[buffer(6)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint row = tg * 4u + sg;
    if (row >= uint(rows)) return;
    float v = nvfp4_gemv_row_simd(wCodes, wScales, wGlobalScale, x, row, uint(cols), lane);
    if (lane == 0u) out[row] = v;
}

// 5) Fused Q + K + V + Gate GEMV in 1 dispatch.
kernel void glimmer_metal_nvfp4_qkv_gate_gemv(
    device const uchar* qC           [[buffer(0)]],
    device const uchar* qS           [[buffer(1)]],
    constant float& qScale           [[buffer(2)]],
    device const uchar* kC           [[buffer(3)]],
    device const uchar* kS           [[buffer(4)]],
    constant float& kScale           [[buffer(5)]],
    device const uchar* vC           [[buffer(6)]],
    device const uchar* vS           [[buffer(7)]],
    constant float& vScale           [[buffer(8)]],
    device const uchar* gC           [[buffer(9)]],
    device const uchar* gS           [[buffer(10)]],
    constant float& gScale           [[buffer(11)]],
    device const float* x            [[buffer(12)]],
    device float* outQ               [[buffer(13)]],
    device float* outK               [[buffer(14)]],
    device float* outV               [[buffer(15)]],
    device float* outGate            [[buffer(16)]],
    constant int& qDim               [[buffer(17)]],
    constant int& kvDim              [[buffer(18)]],
    constant int& cols               [[buffer(19)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint gid = tg * 4u + sg;
    uint qd = uint(qDim);
    uint kvd = uint(kvDim);
    uint total = 2u * qd + 2u * kvd;
    if (gid >= total) return;

    device const uchar* wC;
    device const uchar* wS;
    float ws;
    device float* dst;
    uint row;
    if (gid < qd) {
        wC = qC; wS = qS; ws = qScale; dst = outQ; row = gid;
    } else if (gid < qd + kvd) {
        wC = kC; wS = kS; ws = kScale; dst = outK; row = gid - qd;
    } else if (gid < qd + 2u * kvd) {
        wC = vC; wS = vS; ws = vScale; dst = outV; row = gid - (qd + kvd);
    } else {
        wC = gC; wS = gS; ws = gScale; dst = outGate; row = gid - (qd + 2u * kvd);
    }
    float v = nvfp4_gemv_row_simd(wC, wS, ws, x, row, uint(cols), lane);
    if (lane == 0u) dst[row] = v;
}

// 6) Fused MLP Gate + Up + SiLU(g)*u GEMV reading x ONCE per group.
kernel void glimmer_metal_nvfp4_gate_up_swiglu_gemv(
    device const uchar* gC           [[buffer(0)]],
    device const uchar* gS           [[buffer(1)]],
    constant float& gScale           [[buffer(2)]],
    device const uchar* uC           [[buffer(3)]],
    device const uchar* uS           [[buffer(4)]],
    constant float& uScale           [[buffer(5)]],
    device const float* x            [[buffer(6)]],
    device float* out                [[buffer(7)]],
    constant int& inter              [[buffer(8)]],
    constant int& cols               [[buffer(9)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint row = tg * 4u + sg;
    if (row >= uint(inter)) return;
    uint groups = uint(cols) >> 4;
    ulong cOff = (ulong)row * (uint(cols) >> 1);
    ulong sOff = (ulong)row * groups;
    device const uchar* grC = gC + cOff;
    device const uchar* grS = gS + sOff;
    device const uchar* urC = uC + cOff;
    device const uchar* urS = uS + sOff;
    device const float4* x4 = reinterpret_cast<device const float4*>(x);

    float accG = 0.0f;
    float accU = 0.0f;
    for (uint g = lane; g < groups; g += 32u) {
        uint2 cg = *reinterpret_cast<device const uint2*>(grC + (g << 3));
        uint2 cu = *reinterpret_cast<device const uint2*>(urC + (g << 3));
        float sgv = glimmer_decode_ue4m3(grS[g]);
        float suv = glimmer_decode_ue4m3(urS[g]);
        uint base4 = g << 2;
        float4 x0 = x4[base4];
        float4 x1 = x4[base4 + 1];
        float4 x2 = x4[base4 + 2];
        float4 x3 = x4[base4 + 3];
        accG = fma(glimmer_dot_e2m1_group(cg, x0, x1, x2, x3), sgv, accG);
        accU = fma(glimmer_dot_e2m1_group(cu, x0, x1, x2, x3), suv, accU);
    }
    accG = simd_sum(accG);
    accU = simd_sum(accU);
    if (lane == 0u) {
        float gv = accG * gScale;
        float uv = accU * uScale;
        out[row] = (gv / (1.0f + exp(-gv))) * uv;
    }
}

// 7) 2-stage persistent-grid raw-logit lm_head + greedy argmax (1024 TGs x 4 simdgroups).
kernel void glimmer_metal_nvfp4_lmhead_argmax_s1(
    device const uchar* wCodes       [[buffer(0)]],
    device const uchar* wScales      [[buffer(1)]],
    constant float& wGlobalScale     [[buffer(2)]],
    device const float* x            [[buffer(3)]],
    constant int& vocab              [[buffer(4)]],
    constant int& cols               [[buffer(5)]],
    device float* blockBestVal       [[buffer(6)]],
    device int* blockBestIdx         [[buffer(7)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint ntg                         [[threadgroups_per_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup float sVal[4];
    threadgroup int sIdx[4];
    uint stride = ntg * 4u;
    uint vu = uint(vocab);
    float bestV = -1e30f;
    int bestI = 0x7fffffff;

    for (uint row = tg * 4u + sg; row < vu; row += stride) {
        float v = nvfp4_gemv_row_simd(wCodes, wScales, wGlobalScale, x, row, uint(cols), lane);
        if (lane == 0u) {
            if (v > bestV || (v == bestV && int(row) < bestI)) {
                bestV = v;
                bestI = int(row);
            }
        }
    }
    if (lane == 0u) {
        sVal[sg] = bestV;
        sIdx[sg] = bestI;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
#ifdef KD_GLIMMER_VOCAB
        kd_vocab_finish<1>(sVal, sIdx, blockBestVal, blockBestIdx, 4, 0, tg, ntg);
#else
        float bv = sVal[0];
        int bi = sIdx[0];
        for (uint i = 1u; i < 4u; ++i) {
            if (sVal[i] > bv || (sVal[i] == bv && sIdx[i] < bi)) {
                bv = sVal[i];
                bi = sIdx[i];
            }
        }
        blockBestVal[tg] = bv;
        blockBestIdx[tg] = bi;
#endif
    }
}

// 8) Stage 2 reduction (1 TG of 512 threads), applies outMult + softcap to winner only.
kernel void glimmer_metal_nvfp4_lmhead_argmax_s2(
    device const float* blockBestVal [[buffer(0)]],
    device const int* blockBestIdx   [[buffer(1)]],
    constant int& numBlocks          [[buffer(2)]],
    constant float& outMult          [[buffer(3)]],
    constant float& softcap          [[buffer(4)]],
    device int* outBestID            [[buffer(5)]],
    device float* outBestVal         [[buffer(6)]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint tsize                       [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
#ifdef KD_GLIMMER_VOCAB
    threadgroup KdWinner winners[16];
    KdWinner best = kd_glimmer_vocab<true>(blockBestVal, blockBestIdx, numBlocks,
        0, 1, winners, tid, tsize, sg, lane);
    if (tid == 0) {
        float v = best.value * outMult;
        outBestID[0] = best.id == 0x7fffffff ? 0 : best.id;
        outBestVal[0] = softcap > 0 ? softcap * tanh(v / softcap) : v;
    }
#else
    threadgroup float sVal[512];
    threadgroup int sIdx[512];
    float bv = -1e30f;
    int bi = 0x7fffffff;
    for (uint i = tid; i < uint(numBlocks); i += tsize) {
        float rv = blockBestVal[i];
        int ri = blockBestIdx[i];
        if (rv > bv || (rv == bv && ri < bi)) {
            bv = rv;
            bi = ri;
        }
    }
    sVal[tid] = bv;
    sIdx[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tsize >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            float rv = sVal[tid + s];
            int ri = sIdx[tid + s];
            if (rv > sVal[tid] || (rv == sVal[tid] && ri < sIdx[tid])) {
                sVal[tid] = rv;
                sIdx[tid] = ri;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float v = sVal[0] * outMult;
        if (softcap > 0.0f) {
            v = softcap * tanh(v / softcap);
        }
        outBestID[0] = (sIdx[0] == 0x7fffffff) ? 0 : sIdx[0];
        outBestVal[0] = v;
    }
#endif
}

// 9) Zero-barrier 1-simdgroup-per-head QK-norm + half-split RoPE + FP16 KV append.
// Grid: (nQ + nKV), Threads/TG: 32 (for headDim == 128).
kernel void glimmer_metal_qk_norm_rope_kv_append_dev(
    device float* q                  [[buffer(0)]],
    device float* k                  [[buffer(1)]],
    device const float* v            [[buffer(2)]],
    device half* kCache              [[buffer(3)]],
    device half* vCache              [[buffer(4)]],
    device const float2* ropeTable   [[buffer(5)]],
    constant int& maxRoPEPos         [[buffer(6)]],
    constant int& nQ                 [[buffer(7)]],
    constant int& nKV                [[buffer(8)]],
    constant int& headDim            [[buffer(9)]],
    device const int* dState         [[buffer(10)]],
    constant int& maxSlots           [[buffer(11)]],
    constant int& isSliding          [[buffer(12)]],
    constant int& slidingWindow      [[buffer(13)]],
    constant float& ropeTheta        [[buffer(14)]],
    constant float& qkScale          [[buffer(15)]],
    constant float& eps              [[buffer(16)]],
    uint bid                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    int pos = dState[0];
#ifdef KD_GLIMMER_CACHE
    ulong row = pos % maxSlots;
    kd_glimmer_append(KdHalfWriter{kCache, vCache}, q, k, v,
        ropeTable, maxRoPEPos, pos, row, nQ, nKV, ropeTheta, qkScale, eps, bid, lane);
#else
    bool isQ = (int(bid) < nQ);
    int head = isQ ? int(bid) : (int(bid) - nQ);
    int off = head * headDim;
    uint i0 = lane << 1;
    uint i1 = i0 + 1u;
    uint j0 = i0 + 64u;

    device float* src = isQ ? (q + off) : (k + off);
    float2 lo = *reinterpret_cast<device const float2*>(src + i0);
    float2 hi = *reinterpret_cast<device const float2*>(src + j0);
    float ss = simd_sum(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
    float inv = rsqrt(ss * (1.0f / 128.0f) + eps);
    float x0 = lo.x * inv, x1 = lo.y * inv;
    float y0 = hi.x * inv, y1 = hi.y * inv;

    if (ropeTheta > 0.0f) {
        float2 cs0, cs1;
        if (pos < maxRoPEPos) {
            device const float2* rp = ropeTable + (ulong)pos * 64u;
            cs0 = rp[i0];
            cs1 = rp[i1];
        } else {
            float f0 = float(pos) / pow(ropeTheta, float(2u * i0) * (1.0f / 128.0f));
            float f1 = float(pos) / pow(ropeTheta, float(2u * i1) * (1.0f / 128.0f));
            cs0 = float2(cos(f0), sin(f0));
            cs1 = float2(cos(f1), sin(f1));
        }
        float nx0 = x0 * cs0.x - y0 * cs0.y;
        float ny0 = x0 * cs0.y + y0 * cs0.x;
        float nx1 = x1 * cs1.x - y1 * cs1.y;
        float ny1 = x1 * cs1.y + y1 * cs1.x;
        x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
    }

    if (isQ) {
        *reinterpret_cast<device float2*>(q + off + i0) = float2(x0 * qkScale, x1 * qkScale);
        *reinterpret_cast<device float2*>(q + off + j0) = float2(y0 * qkScale, y1 * qkScale);
    } else {
        int kvDim = nKV * headDim;
        // Sliding attention uses a padded ring so later rows in a batch
        // cannot overwrite context that its first row still attends to.
        int slot = pos % maxSlots;
        int cBase = slot * kvDim + off;
        *reinterpret_cast<device half2*>(kCache + cBase + i0) = half2(half(x0), half(x1));
        *reinterpret_cast<device half2*>(kCache + cBase + j0) = half2(half(y0), half(y1));
        float2 vlo = *reinterpret_cast<device const float2*>(v + off + i0);
        float2 vhi = *reinterpret_cast<device const float2*>(v + off + j0);
        *reinterpret_cast<device half2*>(vCache + cBase + i0) = half2(half(vlo.x), half(vlo.y));
        *reinterpret_cast<device half2*>(vCache + cBase + j0) = half2(half(vhi.x), half(vhi.y));
    }
#endif
}

// 10) Split-KV, 4-Q-Heads-per-TG Flash-Decoding (ZERO threadgroup_barrier in KV loop!).
// Grid: (numSplits, nQ/4), Threads/TG: 128 (4 simdgroups, 1 per Q head).
kernel void glimmer_metal_gqa_decode_split_dev(
    device const float* q            [[buffer(0)]],
    device const half* kCache        [[buffer(1)]],
    device const half* vCache        [[buffer(2)]],
    device float* partialM           [[buffer(3)]],
    device float* partialL           [[buffer(4)]],
    device float* partialO           [[buffer(5)]],
    constant int& nQ                 [[buffer(6)]],
    constant int& nKV                [[buffer(7)]],
    constant int& headDim            [[buffer(8)]],
    device const int* dState         [[buffer(9)]],
    constant int& numSplits          [[buffer(10)]],
    constant int& maxSlots           [[buffer(11)]],
    constant int& isSliding          [[buffer(12)]],
    constant int& slidingWindow      [[buffer(13)]],
    constant float& attnScale        [[buffer(14)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    int split = int(tg.x);
    int qh = int(tg.y) * 4 + int(sg);
    if (qh >= nQ) return;

    int seqLen = dState[1];
    int cap = (isSliding != 0) ? slidingWindow : maxSlots;
    int activeLen = (seqLen < cap) ? seqLen : cap;
    int startPos = (seqLen > cap) ? (seqLen - cap) : 0;

    int perSplit = (activeLen + numSplits - 1) / numSplits;
    int sStart = split * perSplit;
    int sEnd = sStart + perSplit;
    if (sEnd > activeLen) sEnd = activeLen;

    int pIdx = qh * numSplits + split;
    if (sStart >= sEnd) {
        if (lane == 0u) {
            partialM[pIdx] = -1e30f;
            partialL[pIdx] = 0.0f;
        }
        return;
    }

    int kvh = qh / (nQ / nKV);
    int dBase = int(lane) << 2;
    int kvDim = nKV * headDim;
    int kvOff = kvh * headDim + dBase;
    float4 qv = *reinterpret_cast<device const float4*>(q + qh * headDim + dBase) * attnScale;

    float m = -1e30f;
    float l = 0.0f;
    float4 acc = float4(0.0f);

#ifdef KD_GLIMMER_ATTENTION
    KdGlimmerHalf cache = {kCache, vCache, uint(kvDim), uint(kvOff)};
    kd_glimmer_attend<false>(cache, qv, uint(startPos + sStart), uint(sEnd - sStart),
        0, uint(maxSlots), nullptr, m, l, acc);
#else
    for (int i = sStart; i < sEnd; ++i) {
        int pos = startPos + i;
        int slot = pos % maxSlots;
        int base = slot * kvDim + kvOff;
        float4 kf = float4(*reinterpret_cast<device const half4*>(kCache + base));
        float sc = simd_sum(dot(qv, kf));
        float newM = max(sc, m);
        float alpha = exp(m - newM);
        float beta = exp(sc - newM);
        float4 vf = float4(*reinterpret_cast<device const half4*>(vCache + base));
        l = l * alpha + beta;
        acc = acc * alpha + beta * vf;
        m = newM;
    }
#endif

    if (lane == 0u) {
        partialM[pIdx] = m;
        partialL[pIdx] = l;
    }
    *reinterpret_cast<device float4*>(partialO + (ulong)pIdx * headDim + dBase) = acc;
}

// 11) Split-KV merge + sigmoid output gate (+ optional half outH).
// Grid: nQ, Threads/TG: 32 with Kuda, headDim (128) with native Metal.
kernel void glimmer_metal_gqa_decode_merge_gate_dev(
    device const float* partialM     [[buffer(0)]],
    device const float* partialL     [[buffer(1)]],
    device const float* partialO     [[buffer(2)]],
    device const float* gate         [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& headDim            [[buffer(5)]],
    constant int& numSplits          [[buffer(6)]],
    device half* outH                [[buffer(7)]],
    constant int& writeH             [[buffer(8)]],
    uint qh                          [[threadgroup_position_in_grid]],
    uint d                           [[thread_position_in_threadgroup]]
) {
#ifdef KD_GLIMMER_CACHE
    kd_glimmer_merge(partialM, partialL, partialO, gate, out, outH, writeH,
        qh, numSplits, d);
#else
    int baseS = int(qh) * numSplits;
    float mMax = -1e30f;
    for (int s = 0; s < numSplits; ++s) {
        if (partialL[baseS + s] > 0.0f) {
            mMax = max(mMax, partialM[baseS + s]);
        }
    }
    float lTot = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < numSplits; ++s) {
        float ls = partialL[baseS + s];
        if (ls > 0.0f) {
            float w = exp(partialM[baseS + s] - mMax);
            lTot += ls * w;
            acc += partialO[(ulong)(baseS + s) * headDim + d] * w;
        }
    }
    float a = (lTot > 0.0f) ? (acc / lTot) : 0.0f;
    uint qOff = qh * uint(headDim) + d;
    float g = gate[qOff];
    float res = a / (1.0f + exp(-g));
    out[qOff] = res;
    if (writeH != 0) outH[qOff] = half(res);
#endif
}

// 12) Batched embed lookup (B <= 8).
kernel void glimmer_metal_embed_dequant_batch(
    device const uchar* embedCodes   [[buffer(0)]],
    device const uchar* embedScales  [[buffer(1)]],
    constant float& embedScale2      [[buffer(2)]],
    device const int* tokenIDs       [[buffer(3)]],
    device float* outBX              [[buffer(4)]],
    constant int& cols               [[buffer(5)]],
    constant int& B                  [[buffer(6)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint g = gid.x;
    uint b = gid.y;
    uint groups = uint(cols) >> 4;
    if (g >= groups || b >= uint(B)) return;
    uint tok = uint(tokenIDs[b]);
    float s = embedScale2 * glimmer_decode_ue4m3(embedScales[(ulong)tok * groups + g]);
    device const uchar* cb = embedCodes + (ulong)tok * (uint(cols) >> 1) + (g << 3);
    device float* dst = outBX + (ulong)b * uint(cols) + (g << 4);
    for (uint j = 0; j < 8u; ++j) {
        uchar bv = cb[j];
        dst[j * 2u + 0u] = c_e2m1[bv & 0xfu] * s;
        dst[j * 2u + 1u] = c_e2m1[(bv >> 4) & 0xfu] * s;
    }
}

// 13) Batched RMSNorm / GemmaRMSNorm (+ optional half outH).
kernel void glimmer_metal_rmsnorm_batch(
    device const float* x            [[buffer(0)]],
    device const float* w            [[buffer(1)]],
    device float* out                [[buffer(2)]],
    constant int& n                  [[buffer(3)]],
    constant float& eps              [[buffer(4)]],
    constant int& hasW               [[buffer(5)]],
    constant int& addOne             [[buffer(6)]],
    device half* outH                [[buffer(7)]],
    constant int& writeH             [[buffer(8)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint2 tid2                       [[thread_position_in_threadgroup]],
    uint2 tsize2                     [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint tid = tid2.x;
    uint tsize = tsize2.x;
    threadgroup float wSum[16];
    uint nu = uint(n);
    ulong rowOff = (ulong)tg.y * nu;
    device const float* xr = x + rowOff;
    device float* outr = out + rowOff;
    device half* outhr = outH + rowOff;
    float sum = 0.0f;
    for (uint i = tid; i < nu; i += tsize) {
        float v = xr[i];
        sum = fma(v, v, sum);
    }
    float inv = rsqrt(glimmer_tg_sum_512(sum, tid, tsize, sg, lane, wSum) / float(nu) + eps);
    for (uint i = tid; i < nu; i += tsize) {
        float sc = 1.0f;
        if (hasW != 0) sc = (addOne != 0) ? (1.0f + w[i]) : w[i];
        float o = xr[i] * inv * sc;
        outr[i] = o;
        if (writeH != 0) outhr[i] = half(o);
    }
}

// 14) Batched post-norm + residual add.
kernel void glimmer_metal_postnorm_res_add_batch(
    device const float* in           [[buffer(0)]],
    device const float* w            [[buffer(1)]],
    device float* residual           [[buffer(2)]],
    constant int& n                  [[buffer(3)]],
    constant float& eps              [[buffer(4)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint2 tid2                       [[thread_position_in_threadgroup]],
    uint2 tsize2                     [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint tid = tid2.x;
    uint tsize = tsize2.x;
    threadgroup float wSum[16];
    uint nu = uint(n);
    ulong rowOff = (ulong)tg.y * nu;
    device const float* inr = in + rowOff;
    device float* resr = residual + rowOff;
    float sum = 0.0f;
    for (uint i = tid; i < nu; i += tsize) {
        float v = inr[i];
        sum = fma(v, v, sum);
    }
    float inv = rsqrt(glimmer_tg_sum_512(sum, tid, tsize, sg, lane, wSum) / float(nu) + eps);
    for (uint i = tid; i < nu; i += tsize) {
        resr[i] += inr[i] * inv * (1.0f + w[i]);
    }
}

// Helper: weight-stationary B<=8 accumulation for a single output row.
inline void nvfp4_gemm_b8_row(
    device const uchar* wCodes,
    device const uchar* wScales,
    float wGlobalScale,
    device const float* x,
    uint row,
    uint cols,
    uint B,
    uint lane,
    thread float* acc
) {
    for (uint b = 0; b < 8u; ++b) acc[b] = 0.0f;
    uint groups = cols >> 4;
    device const uchar* rowC = wCodes + (ulong)row * (cols >> 1);
    device const uchar* rowS = wScales + (ulong)row * groups;
    uint cols4 = cols >> 2;
    device const float4* x4 = reinterpret_cast<device const float4*>(x);

    for (uint g = lane; g < groups; g += 32u) {
        uint2 c = *reinterpret_cast<device const uint2*>(rowC + (g << 3));
        float sc = glimmer_decode_ue4m3(rowS[g]);
        uint base4 = g << 2;
        for (uint b = 0; b < B; ++b) {
            device const float4* xb = x4 + (ulong)b * cols4 + base4;
            acc[b] = fma(glimmer_dot_e2m1_group(c, xb[0], xb[1], xb[2], xb[3]), sc, acc[b]);
        }
    }
    for (uint b = 0; b < B; ++b) {
        acc[b] = simd_sum(acc[b]) * wGlobalScale;
    }
}

// 15) Register-tiled weight-reuse B<=8 NVFP4 GEMM (reads each weight byte ONCE across all B tokens!).
kernel void glimmer_metal_nvfp4_gemm_b8(
    device const uchar* wCodes       [[buffer(0)]],
    device const uchar* wScales      [[buffer(1)]],
    constant float& wGlobalScale     [[buffer(2)]],
    device const float* x            [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& rows               [[buffer(5)]],
    constant int& cols               [[buffer(6)]],
    constant int& B                  [[buffer(7)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint row = tg * 4u + sg;
    uint ru = uint(rows);
    uint bu = min(uint(B), 8u);
    if (row >= ru) return;
    float acc[8];
    nvfp4_gemm_b8_row(wCodes, wScales, wGlobalScale, x, row, uint(cols), bu, lane, acc);
    if (lane == 0u) {
        for (uint b = 0; b < bu; ++b) {
            out[(ulong)b * ru + row] = acc[b];
        }
    }
}

// 16) Fused Q+K+V+Gate weight-reuse B<=8 GEMM.
kernel void glimmer_metal_nvfp4_qkv_gate_b8(
    device const uchar* qC           [[buffer(0)]],
    device const uchar* qS           [[buffer(1)]],
    constant float& qScale           [[buffer(2)]],
    device const uchar* kC           [[buffer(3)]],
    device const uchar* kS           [[buffer(4)]],
    constant float& kScale           [[buffer(5)]],
    device const uchar* vC           [[buffer(6)]],
    device const uchar* vS           [[buffer(7)]],
    constant float& vScale           [[buffer(8)]],
    device const uchar* gC           [[buffer(9)]],
    device const uchar* gS           [[buffer(10)]],
    constant float& gScale           [[buffer(11)]],
    device const float* x            [[buffer(12)]],
    device float* outQ               [[buffer(13)]],
    device float* outK               [[buffer(14)]],
    device float* outV               [[buffer(15)]],
    device float* outGate            [[buffer(16)]],
    constant int& qDim               [[buffer(17)]],
    constant int& kvDim              [[buffer(18)]],
    constant int& cols               [[buffer(19)]],
    constant int& B                  [[buffer(20)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint gid = tg * 4u + sg;
    uint qd = uint(qDim);
    uint kvd = uint(kvDim);
    uint bu = min(uint(B), 8u);
    if (gid >= 2u * qd + 2u * kvd) return;

    device const uchar* wC;
    device const uchar* wS;
    float ws;
    device float* dst;
    uint row;
    uint stride;
    if (gid < qd) {
        wC = qC; wS = qS; ws = qScale; dst = outQ; row = gid; stride = qd;
    } else if (gid < qd + kvd) {
        wC = kC; wS = kS; ws = kScale; dst = outK; row = gid - qd; stride = kvd;
    } else if (gid < qd + 2u * kvd) {
        wC = vC; wS = vS; ws = vScale; dst = outV; row = gid - (qd + kvd); stride = kvd;
    } else {
        wC = gC; wS = gS; ws = gScale; dst = outGate; row = gid - (qd + 2u * kvd); stride = qd;
    }
    float acc[8];
    nvfp4_gemm_b8_row(wC, wS, ws, x, row, uint(cols), bu, lane, acc);
    if (lane == 0u) {
        for (uint b = 0; b < bu; ++b) {
            dst[(ulong)b * stride + row] = acc[b];
        }
    }
}

// 17) Fused MLP Gate+Up+SwiGLU weight-reuse B<=8 GEMM.
kernel void glimmer_metal_nvfp4_gate_up_swiglu_b8(
    device const uchar* gC           [[buffer(0)]],
    device const uchar* gS           [[buffer(1)]],
    constant float& gScale           [[buffer(2)]],
    device const uchar* uC           [[buffer(3)]],
    device const uchar* uS           [[buffer(4)]],
    constant float& uScale           [[buffer(5)]],
    device const float* x            [[buffer(6)]],
    device float* out                [[buffer(7)]],
    constant int& inter              [[buffer(8)]],
    constant int& cols               [[buffer(9)]],
    constant int& B                  [[buffer(10)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint row = tg * 4u + sg;
    uint iu = uint(inter);
    uint bu = min(uint(B), 8u);
    if (row >= iu) return;

    uint groups = uint(cols) >> 4;
    ulong cOff = (ulong)row * (uint(cols) >> 1);
    ulong sOff = (ulong)row * groups;
    device const uchar* grC = gC + cOff;
    device const uchar* grS = gS + sOff;
    device const uchar* urC = uC + cOff;
    device const uchar* urS = uS + sOff;
    uint cols4 = uint(cols) >> 2;
    device const float4* x4 = reinterpret_cast<device const float4*>(x);

    float accG[8];
    float accU[8];
    for (uint b = 0; b < 8u; ++b) {
        accG[b] = 0.0f;
        accU[b] = 0.0f;
    }
    for (uint g = lane; g < groups; g += 32u) {
        uint2 cg = *reinterpret_cast<device const uint2*>(grC + (g << 3));
        uint2 cu = *reinterpret_cast<device const uint2*>(urC + (g << 3));
        float sgv = glimmer_decode_ue4m3(grS[g]);
        float suv = glimmer_decode_ue4m3(urS[g]);
        uint base4 = g << 2;
        for (uint b = 0; b < bu; ++b) {
            device const float4* xb = x4 + (ulong)b * cols4 + base4;
            float4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
            accG[b] = fma(glimmer_dot_e2m1_group(cg, x0, x1, x2, x3), sgv, accG[b]);
            accU[b] = fma(glimmer_dot_e2m1_group(cu, x0, x1, x2, x3), suv, accU[b]);
        }
    }
    for (uint b = 0; b < bu; ++b) {
        float gv = simd_sum(accG[b]) * gScale;
        float uv = simd_sum(accU[b]) * uScale;
        if (lane == 0u) {
            out[(ulong)b * iu + row] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

// 18) Batched device-state QK-norm + RoPE + KV append (skips b >= dVerifyState[1]).
kernel void glimmer_metal_qk_norm_rope_kv_append_batch_dev(
    device float* q                  [[buffer(0)]],
    device float* k                  [[buffer(1)]],
    device const float* v            [[buffer(2)]],
    device half* kCache              [[buffer(3)]],
    device half* vCache              [[buffer(4)]],
    device const float2* ropeTable   [[buffer(5)]],
    constant int& maxRoPEPos         [[buffer(6)]],
    constant int& nQ                 [[buffer(7)]],
    constant int& nKV                [[buffer(8)]],
    constant int& headDim            [[buffer(9)]],
    device const int* dVerifyState   [[buffer(10)]],
    constant int& maxSlots           [[buffer(11)]],
    constant int& isSliding          [[buffer(12)]],
    constant int& slidingWindow      [[buffer(13)]],
    constant float& ropeTheta        [[buffer(14)]],
    constant float& qkScale          [[buffer(15)]],
    constant float& eps              [[buffer(16)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    int b = int(tg.y);
    if (b >= dVerifyState[1]) return;
    int pos = dVerifyState[0] + b;
#ifdef KD_GLIMMER_CACHE
    ulong qOff = ulong(b) * nQ * headDim, kvOff = ulong(b) * nKV * headDim;
    ulong row = pos % maxSlots;
    kd_glimmer_append(KdHalfWriter{kCache, vCache}, q + qOff, k + kvOff, v + kvOff,
        ropeTable, maxRoPEPos, pos, row, nQ, nKV, ropeTheta, qkScale, eps, tg.x, lane);
#else
    int bid = int(tg.x);
    bool isQ = (bid < nQ);
    int head = isQ ? bid : (bid - nQ);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int off = head * headDim;
    ulong rowOff = isQ ? ((ulong)b * uint(qDim) + uint(off)) : ((ulong)b * uint(kvDim) + uint(off));
    uint i0 = lane << 1;
    uint i1 = i0 + 1u;
    uint j0 = i0 + 64u;

    device float* src = isQ ? (q + rowOff) : (k + rowOff);
    float2 lo = *reinterpret_cast<device const float2*>(src + i0);
    float2 hi = *reinterpret_cast<device const float2*>(src + j0);
    float ss = simd_sum(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
    float inv = rsqrt(ss * (1.0f / 128.0f) + eps);
    float x0 = lo.x * inv, x1 = lo.y * inv;
    float y0 = hi.x * inv, y1 = hi.y * inv;

    if (ropeTheta > 0.0f) {
        float2 cs0, cs1;
        if (pos < maxRoPEPos) {
            device const float2* rp = ropeTable + (ulong)pos * 64u;
            cs0 = rp[i0];
            cs1 = rp[i1];
        } else {
            float f0 = float(pos) / pow(ropeTheta, float(2u * i0) * (1.0f / 128.0f));
            float f1 = float(pos) / pow(ropeTheta, float(2u * i1) * (1.0f / 128.0f));
            cs0 = float2(cos(f0), sin(f0));
            cs1 = float2(cos(f1), sin(f1));
        }
        float nx0 = x0 * cs0.x - y0 * cs0.y;
        float ny0 = x0 * cs0.y + y0 * cs0.x;
        float nx1 = x1 * cs1.x - y1 * cs1.y;
        float ny1 = x1 * cs1.y + y1 * cs1.x;
        x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
    }

    if (isQ) {
        *reinterpret_cast<device float2*>(q + rowOff + i0) = float2(x0 * qkScale, x1 * qkScale);
        *reinterpret_cast<device float2*>(q + rowOff + j0) = float2(y0 * qkScale, y1 * qkScale);
    } else {
        int slot = pos % maxSlots;
        int cBase = slot * kvDim + off;
        *reinterpret_cast<device half2*>(kCache + cBase + i0) = half2(half(x0), half(x1));
        *reinterpret_cast<device half2*>(kCache + cBase + j0) = half2(half(y0), half(y1));
        float2 vlo = *reinterpret_cast<device const float2*>(v + rowOff + i0);
        float2 vhi = *reinterpret_cast<device const float2*>(v + rowOff + j0);
        *reinterpret_cast<device half2*>(vCache + cBase + i0) = half2(half(vlo.x), half(vlo.y));
        *reinterpret_cast<device half2*>(vCache + cBase + j0) = half2(half(vhi.x), half(vhi.y));
    }
#endif
}

// 19) Batched causal GQA + output gate (+ optional half outH, skips b >= dVerifyState[1]).
// Grid: (nQ, B), Threads/TG: 32 (1 simdgroup/Q head, zero barriers).
kernel void glimmer_metal_gqa_prefill_gate_batch_dev(
    device const float* q            [[buffer(0)]],
    device const float* gate         [[buffer(1)]],
    device const half* kCache        [[buffer(2)]],
    device const half* vCache        [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& nQ                 [[buffer(5)]],
    constant int& nKV                [[buffer(6)]],
    constant int& headDim            [[buffer(7)]],
    device const int* dVerifyState   [[buffer(8)]],
    constant int& maxSlots           [[buffer(9)]],
    constant int& isSliding          [[buffer(10)]],
    constant int& slidingWindow      [[buffer(11)]],
    constant float& attnScale        [[buffer(12)]],
    device half* outH                [[buffer(13)]],
    constant int& writeH             [[buffer(14)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    int b = int(tg.y);
    if (b >= dVerifyState[1]) return;
    int basePos = dVerifyState[0];
    int qh = int(tg.x);
    int kvh = qh / (nQ / nKV);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int dBase = int(lane) << 2;
    ulong qOff = (ulong)b * uint(qDim) + uint(qh * headDim + dBase);
    int kvOff = kvh * headDim + dBase;
    float4 qv = *reinterpret_cast<device const float4*>(q + qOff) * attnScale;

    int seqLen = basePos + b + 1;
    int cap = (isSliding != 0) ? slidingWindow : maxSlots;
    int activeLen = (seqLen < cap) ? seqLen : cap;
    int startPos = (seqLen > cap) ? (seqLen - cap) : 0;

    float m = -1e30f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
#ifdef KD_GLIMMER_ATTENTION
    KdGlimmerHalf cache = {kCache, vCache, uint(kvDim), uint(kvOff)};
    kd_glimmer_attend<false>(cache, qv, uint(startPos), uint(activeLen),
        0, uint(maxSlots), nullptr, m, l, acc);
#else
    for (int i = 0; i < activeLen; ++i) {
        int pos = startPos + i;
        int slot = pos % maxSlots;
        int base = slot * kvDim + kvOff;
        float4 kf = float4(*reinterpret_cast<device const half4*>(kCache + base));
        float sc = simd_sum(dot(qv, kf));
        float newM = max(sc, m);
        float alpha = exp(m - newM);
        float beta = exp(sc - newM);
        float4 vf = float4(*reinterpret_cast<device const half4*>(vCache + base));
        l = l * alpha + beta;
        acc = acc * alpha + beta * vf;
        m = newM;
    }
#endif

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float4 gv = *reinterpret_cast<device const float4*>(gate + qOff);
    float4 res = (acc * invL) / (1.0f + exp(-gv));
    *reinterpret_cast<device float4*>(out + qOff) = res;
    if (writeH != 0) *reinterpret_cast<device half4*>(outH + qOff) = half4(res);
}

// 20) 2-stage multi-block batch argmax stage 1. Grid: (64, B), Threads/TG: 256.
kernel void glimmer_metal_argmax_batch_s1(
    device const float* logits       [[buffer(0)]],
    constant int& vocab              [[buffer(1)]],
    device float* blockBestVal       [[buffer(2)]],
    device int* blockBestIdx         [[buffer(3)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint2 ntg                        [[threadgroups_per_grid]],
    uint2 tid2                       [[thread_position_in_threadgroup]],
    uint2 tsize2                     [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
#ifdef KD_GLIMMER_VOCAB
    threadgroup KdWinner winners[8];
    KdWinner best = kd_glimmer_vocab<false>(logits + ulong(tg.y) * vocab, nullptr, vocab,
        tg.x, ntg.x, winners, tid2.x, tsize2.x, sg, lane);
    if (tid2.x == 0) {
        ulong i = ulong(tg.y) * ntg.x + tg.x;
        blockBestVal[i] = best.value;
        blockBestIdx[i] = best.id;
    }
#else
    uint tid = tid2.x;
    uint tsize = tsize2.x;
    threadgroup float sVal[256];
    threadgroup int sIdx[256];
    uint vu = uint(vocab);
    device const float* row = logits + (ulong)tg.y * vu;
    float bestV = -1e30f;
    int bestI = 0x7fffffff;
    uint stride = ntg.x * tsize;
    for (uint i = tg.x * tsize + tid; i < vu; i += stride) {
        float v = row[i];
        if (v > bestV || (v == bestV && int(i) < bestI)) {
            bestV = v;
            bestI = int(i);
        }
    }
    sVal[tid] = bestV;
    sIdx[tid] = bestI;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tsize >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            float rv = sVal[tid + s];
            int ri = sIdx[tid + s];
            if (rv > sVal[tid] || (rv == sVal[tid] && ri < sIdx[tid])) {
                sVal[tid] = rv;
                sIdx[tid] = ri;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        ulong outOff = (ulong)tg.y * ntg.x + tg.x;
        blockBestVal[outOff] = sVal[0];
        blockBestIdx[outOff] = sIdx[0];
    }
#endif
}

// 21) 2-stage multi-block batch argmax stage 2. Grid: (B), Threads/TG: 64.
kernel void glimmer_metal_argmax_batch_s2(
    device const float* blockBestVal [[buffer(0)]],
    device const int* blockBestIdx   [[buffer(1)]],
    constant int& numBlocks          [[buffer(2)]],
    device int* outBestIDs           [[buffer(3)]],
    uint b                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint tsize                       [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
#ifdef KD_GLIMMER_VOCAB
    threadgroup KdWinner winners[2];
    ulong base = ulong(b) * numBlocks;
    KdWinner best = kd_glimmer_vocab<true>(blockBestVal + base, blockBestIdx + base,
        numBlocks, 0, 1, winners, tid, tsize, sg, lane);
    if (tid == 0) outBestIDs[b] = best.id == 0x7fffffff ? 0 : best.id;
#else
    threadgroup float sVal[64];
    threadgroup int sIdx[64];
    ulong base = (ulong)b * uint(numBlocks);
    float bestV = -1e30f;
    int bestI = 0x7fffffff;
    for (uint i = tid; i < uint(numBlocks); i += tsize) {
        float rv = blockBestVal[base + i];
        int ri = blockBestIdx[base + i];
        if (rv > bestV || (rv == bestV && ri < bestI)) {
            bestV = rv;
            bestI = ri;
        }
    }
    sVal[tid] = bestV;
    sIdx[tid] = bestI;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tsize >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            float rv = sVal[tid + s];
            int ri = sIdx[tid + s];
            if (rv > sVal[tid] || (rv == sVal[tid] && ri < sIdx[tid])) {
                sVal[tid] = rv;
                sIdx[tid] = ri;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        outBestIDs[b] = (sIdx[0] == 0x7fffffff) ? 0 : sIdx[0];
    }
#endif
}

// ============================================================================
// Wave W: Metal 3.1 Symmetric Q4 Full-Attention KV Cache (16-elem group, FP16 scale)
// ============================================================================

inline ushort glimmer_metal_q4_pack4(float4 v, thread ushort* scaleOut, uint lane) {
    float m = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
    m = max(m, simd_shuffle_xor(m, 1u));
    m = max(m, simd_shuffle_xor(m, 2u));
    float scale = (m > 0.0f) ? (m * (1.0f / 7.0f)) : 0.0f;
    float invScale = (m > 0.0f) ? (7.0f / m) : 0.0f;
    int q0 = clamp(int(rint(v.x * invScale)), -7, 7) + 8;
    int q1 = clamp(int(rint(v.y * invScale)), -7, 7) + 8;
    int q2 = clamp(int(rint(v.z * invScale)), -7, 7) + 8;
    int q3 = clamp(int(rint(v.w * invScale)), -7, 7) + 8;
    if ((lane & 3u) == 0u) {
        *scaleOut = as_type<ushort>(half(scale));
    }
    return ushort((q0 | (q1 << 4)) | ((q2 | (q3 << 4)) << 8));
}

inline float4 glimmer_metal_q4_unpack4(ushort pk, ushort scH) {
    float sc = float(as_type<half>(scH));
    return float4(
        (float(pk & 0x0fu) - 8.0f) * sc,
        (float((pk >> 4) & 0x0fu) - 8.0f) * sc,
        (float((pk >> 8) & 0x0fu) - 8.0f) * sc,
        (float((pk >> 12) & 0x0fu) - 8.0f) * sc
    );
}

// Shared by single-token decode and batched prefill. One SIMD group owns
// one 128-element head. The caller advances Q/K/V to the active token.
inline void glimmer_append_q4_head(
    device float* q, device float* k, device const float* v,
    device uchar* kCodes, device ushort* kScales,
    device uchar* vCodes, device ushort* vScales,
    device const float2* ropeTable, int maxRoPEPos,
    int nQ, int nKV, int headDim, int pos, int maxSlots,
    float ropeTheta, float qkScale, float eps,
    uint bid, uint lane, threadgroup float* sK, threadgroup float* sV
) {
#ifdef KD_GLIMMER_CACHE
    kd_glimmer_append(KdQ4Writer{kCodes, kScales, vCodes, vScales}, q, k, v,
        ropeTable, maxRoPEPos, pos, pos % maxSlots, nQ, nKV, ropeTheta, qkScale, eps, bid, lane);
#else
    bool isQ = (int(bid) < nQ);
    int head = isQ ? int(bid) : (int(bid) - nQ);
    int off = head * headDim;
    uint i0 = lane << 1;
    uint i1 = i0 + 1u;
    uint j0 = i0 + 64u;

    device float* src = isQ ? (q + off) : (k + off);
    float2 lo = *reinterpret_cast<device const float2*>(src + i0);
    float2 hi = *reinterpret_cast<device const float2*>(src + j0);
    float ss = simd_sum(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
    float inv = rsqrt(ss * (1.0f / 128.0f) + eps);
    float x0 = lo.x * inv, x1 = lo.y * inv;
    float y0 = hi.x * inv, y1 = hi.y * inv;

    if (ropeTheta > 0.0f) {
        float2 cs0, cs1;
        if (pos < maxRoPEPos) {
            device const float2* rp = ropeTable + (ulong)pos * 64ul;
            cs0 = rp[i0];
            cs1 = rp[i1];
        } else {
            float f0 = float(pos) / pow(ropeTheta, float(2u * i0) * (1.0f / 128.0f));
            float f1 = float(pos) / pow(ropeTheta, float(2u * i1) * (1.0f / 128.0f));
            cs0 = float2(cos(f0), sin(f0));
            cs1 = float2(cos(f1), sin(f1));
        }
        float nx0 = x0 * cs0.x - y0 * cs0.y;
        float ny0 = x0 * cs0.y + y0 * cs0.x;
        float nx1 = x1 * cs1.x - y1 * cs1.y;
        float ny1 = x1 * cs1.y + y1 * cs1.x;
        x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
    }

    if (isQ) {
        *reinterpret_cast<device float2*>(q + off + i0) = float2(x0 * qkScale, x1 * qkScale);
        *reinterpret_cast<device float2*>(q + off + j0) = float2(y0 * qkScale, y1 * qkScale);
    } else {
        sK[i0] = x0; sK[i1] = x1;
        sK[j0] = y0; sK[j0 + 1u] = y1;
        float2 vlo = *reinterpret_cast<device const float2*>(v + off + i0);
        float2 vhi = *reinterpret_cast<device const float2*>(v + off + j0);
        sV[i0] = vlo.x; sV[i1] = vlo.y;
        sV[j0] = vhi.x; sV[j0 + 1u] = vhi.y;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint dBase = lane << 2;
        uint grp = lane >> 2;
        int slot = pos % maxSlots;
        ulong cBase = (ulong)slot * uint(nKV * 64) + uint(head * 64) + (lane << 1);
        ulong sBase = (ulong)slot * uint(nKV * 8) + uint(head * 8) + grp;
        float4 kv = float4(sK[dBase], sK[dBase + 1u], sK[dBase + 2u], sK[dBase + 3u]);
        float4 vv = float4(sV[dBase], sV[dBase + 1u], sV[dBase + 2u], sV[dBase + 3u]);
        ushort ksOut = 0, vsOut = 0;
        ushort pkK = glimmer_metal_q4_pack4(kv, &ksOut, lane);
        ushort pkV = glimmer_metal_q4_pack4(vv, &vsOut, lane);
        *reinterpret_cast<device ushort*>(kCodes + cBase) = pkK;
        *reinterpret_cast<device ushort*>(vCodes + cBase) = pkV;
        if ((lane & 3u) == 0u) {
            kScales[sBase] = ksOut;
            vScales[sBase] = vsOut;
        }
    }
#endif
}

// 22) QK-norm + RoPE + Q4 KV append (1 simdgroup/head, zero CTA barriers).
kernel void glimmer_metal_qk_norm_rope_kv_append_q4(
    device float* q                  [[buffer(0)]],
    device float* k                  [[buffer(1)]],
    device const float* v            [[buffer(2)]],
    device uchar* kCodes             [[buffer(3)]],
    device ushort* kScales           [[buffer(4)]],
    device uchar* vCodes             [[buffer(5)]],
    device ushort* vScales           [[buffer(6)]],
    device const float2* ropeTable   [[buffer(7)]],
    constant int& maxRoPEPos         [[buffer(8)]],
    constant int& nQ                 [[buffer(9)]],
    constant int& nKV                [[buffer(10)]],
    constant int& headDim            [[buffer(11)]],
    device const int* dState         [[buffer(12)]],
    constant int& maxSlots           [[buffer(13)]],
    constant float& ropeTheta        [[buffer(14)]],
    constant float& qkScale          [[buffer(15)]],
    constant float& eps              [[buffer(16)]],
    uint bid                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup float sK[128], sV[128];
    glimmer_append_q4_head(q, k, v, kCodes, kScales, vCodes, vScales,
                           ropeTable, maxRoPEPos, nQ, nKV, headDim, dState[0], maxSlots,
                           ropeTheta, qkScale, eps, bid, lane, sK, sV);
}

// 23) Split-KV Flash-Decoding reading Q4 full-attention KV cache.
// Grid: (numSplits, nQ / 4), Threads/TG: 128 (4 simdgroups).
kernel void glimmer_metal_gqa_decode_split_q4_dev(
    device const float* q            [[buffer(0)]],
    device const uchar* kCodes       [[buffer(1)]],
    device const ushort* kScales     [[buffer(2)]],
    device const uchar* vCodes       [[buffer(3)]],
    device const ushort* vScales     [[buffer(4)]],
    device float* partialM           [[buffer(5)]],
    device float* partialL           [[buffer(6)]],
    device float* partialO           [[buffer(7)]],
    constant int& nQ                 [[buffer(8)]],
    constant int& nKV                [[buffer(9)]],
    constant int& headDim            [[buffer(10)]],
    device const int* dState         [[buffer(11)]],
    constant int& numSplits          [[buffer(12)]],
    constant int& maxSlots           [[buffer(13)]],
    constant float& attnScale        [[buffer(14)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    int split = int(tg.x);
    int qh = int(tg.y) * 4 + int(sg);
    if (qh >= nQ) return;

    int seqLen = dState[1];
    int activeLen = (seqLen < maxSlots) ? seqLen : maxSlots;
    int startPos = (seqLen > maxSlots) ? (seqLen - maxSlots) : 0;

    int perSplit = (activeLen + numSplits - 1) / numSplits;
    int sStart = split * perSplit;
    int sEnd = min(sStart + perSplit, activeLen);
    int pIdx = qh * numSplits + split;
    if (sStart >= sEnd) {
        if (lane == 0u) {
            partialM[pIdx] = -1e30f;
            partialL[pIdx] = 0.0f;
        }
        return;
    }

    int kvh = qh / (nQ / nKV);
    uint dBase = lane << 2;
    uint grp = lane >> 2;
    ulong codeStride = ulong(nKV * 64);
    ulong scaleStride = ulong(nKV * 8);
    ulong kcOff = ulong(kvh * 64) + ulong(lane << 1);
    ulong ksOff = ulong(kvh * 8) + ulong(grp);
    float4 qv = *reinterpret_cast<device const float4*>(q + ulong(qh * headDim) + dBase) * attnScale;

    float m = -1e30f;
    float l = 0.0f;
    float4 acc = float4(0.0f);

#ifdef KD_GLIMMER_ATTENTION
    KdGlimmerQ4 cache = {kCodes, kScales, vCodes, vScales, uint(nKV), uint(kvh), lane};
    kd_glimmer_attend<false>(cache, qv, uint(startPos + sStart), uint(sEnd - sStart),
        0, uint(maxSlots), nullptr, m, l, acc);
#else
    for (int i = sStart; i < sEnd; ++i) {
        int slot = (startPos + i) % maxSlots;
        ulong cb = ulong(slot) * codeStride + kcOff;
        ulong sb = ulong(slot) * scaleStride + ksOff;
        ushort pkK = *reinterpret_cast<device const ushort*>(kCodes + cb);
        float4 kf = glimmer_metal_q4_unpack4(pkK, kScales[sb]);
        float sc = simd_sum(dot(qv, kf));
        float newM = max(sc, m);
        float alpha = exp(m - newM);
        float beta = exp(sc - newM);
        ushort pkV = *reinterpret_cast<device const ushort*>(vCodes + cb);
        float4 vf = glimmer_metal_q4_unpack4(pkV, vScales[sb]);
        l = l * alpha + beta;
        acc = acc * alpha + beta * vf;
        m = newM;
    }
#endif

    if (lane == 0u) {
        partialM[pIdx] = m;
        partialL[pIdx] = l;
    }
    *reinterpret_cast<device float4*>(partialO + ulong(pIdx * headDim) + dBase) = acc;
}

// ============================================================================
// Metal 4 Tuned Path: 256-entry half2 LUT + half4 activations (B=1) and
// hardware simdgroup_half8x8 MMA K=64 tiled kernels (B<=8, 7.19x faster!).
// ============================================================================

// Exact branchless IEEE/NVIDIA FP8 E4M3FN -> FP16 decode.
inline half glimmer_decode_ue4m3_h(uchar raw) {
#ifdef KD_GLIMMER_NVFP4
    return kd_glimmer_scale(raw);
#else
    uint b = uint(raw & 0x7fu);
    half norm = as_type<half>(ushort((b << 7) + 0x2000u));
    half sub = half(b) * (1.0h / 512.0h);
    return select(select(norm, sub, b < 8u), 0.0h, b == 0x7fu);
#endif
}

inline void glimmer_store_e2m1_16_slut(threadgroup half* dst, uint2 pk, half sc, threadgroup const half2* sLut) {
#ifdef KD_GLIMMER_NVFP4
    kd_glimmer_stage(dst, pk, sc, sLut);
#else
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    d4[0] = half4(sLut[pk.x & 255u], sLut[(pk.x >> 8) & 255u]) * sc;
    d4[1] = half4(sLut[(pk.x >> 16) & 255u], sLut[pk.x >> 24]) * sc;
    d4[2] = half4(sLut[pk.y & 255u], sLut[(pk.y >> 8) & 255u]) * sc;
    d4[3] = half4(sLut[(pk.y >> 16) & 255u], sLut[pk.y >> 24]) * sc;
#endif
}

inline float glimmer_nvfp4_gemv_row_h(
    device const uchar* wCodes,
    device const uchar* wScales,
    float wGlobalScale,
    device const half* x,
    threadgroup const half2* sLut,
    uint row,
    uint cols,
    uint lane
) {
#ifdef KD_GLIMMER_NVFP4
    float tile[1];
    kd_glimmer_project<1, 1, false, true>(wCodes, wScales, wGlobalScale, nullptr, nullptr, 0.0f,
        x, sLut, row, cols, lane, tile);
    return tile[0];
#else
    uint groups = cols >> 4;
    device const uchar* rowC = wCodes + (ulong)row * (cols >> 1);
    device const uchar* rowS = wScales + (ulong)row * groups;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    float acc = 0.0f;
    for (uint g = lane; g < groups; g += 32u) {
        uint2 c = *reinterpret_cast<device const uint2*>(rowC + (g << 3));
        half sc = glimmer_decode_ue4m3_h(rowS[g]);
        uint b4 = g << 2;
        half4 a0 = half4(sLut[c.x & 255u], sLut[(c.x >> 8) & 255u]);
        half4 a1 = half4(sLut[(c.x >> 16) & 255u], sLut[c.x >> 24]);
        half4 a2 = half4(sLut[c.y & 255u], sLut[(c.y >> 8) & 255u]);
        half4 a3 = half4(sLut[(c.y >> 16) & 255u], sLut[c.y >> 24]);
        half s = dot(a0, x4[b4]) + dot(a1, x4[b4 + 1u]) + dot(a2, x4[b4 + 2u]) + dot(a3, x4[b4 + 3u]);
        acc += float(s * sc);
    }
    return simd_sum(acc) * wGlobalScale;
#endif
}

// Dual-row helper sharing each half4 x load across 2 rows of the same matrix (TG sLut[256]).
inline float2 glimmer_nvfp4_gemv_2row_h(
    device const uchar* wCodes,
    device const uchar* wScales,
    float wGlobalScale,
    device const half* x,
    threadgroup const half2* sLut,
    uint row0,
    uint row1,
    uint cols,
    uint lane
) {
#ifdef KD_GLIMMER_NVFP4
    float tile[2];
    kd_glimmer_project<1, 2, false, true>(wCodes, wScales, wGlobalScale, nullptr, nullptr, 0.0f,
        x, sLut, row0, cols, lane, tile);
    return float2(tile[0], tile[1]);
#else
    uint groups = cols >> 4;
    uint cs = cols >> 1;
    device const uchar* rC0 = wCodes + (ulong)row0 * cs;
    device const uchar* rS0 = wScales + (ulong)row0 * groups;
    device const uchar* rC1 = wCodes + (ulong)row1 * cs;
    device const uchar* rS1 = wScales + (ulong)row1 * groups;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = lane; g < groups; g += 32u) {
        uint2 c0 = *reinterpret_cast<device const uint2*>(rC0 + (g << 3));
        uint2 c1 = *reinterpret_cast<device const uint2*>(rC1 + (g << 3));
        half sc0 = glimmer_decode_ue4m3_h(rS0[g]);
        half sc1 = glimmer_decode_ue4m3_h(rS1[g]);
        uint b4 = g << 2;
        half4 x0 = x4[b4], x1 = x4[b4 + 1u], x2 = x4[b4 + 2u], x3 = x4[b4 + 3u];
        half s0 = dot(half4(sLut[c0.x & 255u], sLut[(c0.x >> 8) & 255u]), x0)
                + dot(half4(sLut[(c0.x >> 16) & 255u], sLut[c0.x >> 24]), x1)
                + dot(half4(sLut[c0.y & 255u], sLut[(c0.y >> 8) & 255u]), x2)
                + dot(half4(sLut[(c0.y >> 16) & 255u], sLut[c0.y >> 24]), x3);
        half s1 = dot(half4(sLut[c1.x & 255u], sLut[(c1.x >> 8) & 255u]), x0)
                + dot(half4(sLut[(c1.x >> 16) & 255u], sLut[c1.x >> 24]), x1)
                + dot(half4(sLut[c1.y & 255u], sLut[(c1.y >> 8) & 255u]), x2)
                + dot(half4(sLut[(c1.y >> 16) & 255u], sLut[c1.y >> 24]), x3);
        acc0 += float(s0 * sc0);
        acc1 += float(s1 * sc1);
    }
    return float2(simd_sum(acc0) * wGlobalScale, simd_sum(acc1) * wGlobalScale);
#endif
}

// 24) Fast FP32 -> FP16 activation conversion for tuned Metal 4 kernels.
kernel void glimmer_metal_f32_to_f16(
    device const float* src          [[buffer(0)]],
    device half* dst                 [[buffer(1)]],
    constant int& count              [[buffer(2)]],
    uint tid                         [[thread_position_in_grid]]
) {
    uint i = tid << 2;
    if (i + 3u < uint(count)) {
        float4 v = *reinterpret_cast<device const float4*>(src + i);
        *reinterpret_cast<device half4*>(dst + i) = half4(v);
        return;
    }
    for (uint j = i; j < uint(count) && j < i + 4u; ++j) {
        dst[j] = half(src[j]);
    }
}

// 25) Tuned B=1 GEMV (2 rows/sg, TG sLut[256], half4 x).
// Grid: ceil(rows / (2 * warps)), Threads/TG: warps * 32.
kernel void glimmer_metal_nvfp4_gemv_h(
    device const uchar* wCodes       [[buffer(0)]],
    device const uchar* wScales      [[buffer(1)]],
    constant float& wGlobalScale     [[buffer(2)]],
    device const half* x             [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& rows               [[buffer(5)]],
    constant int& cols               [[buffer(6)]],
    constant half2* lut256           [[buffer(7)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint nSG                         [[simdgroups_per_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tsize                       [[threads_per_threadgroup]]
) {
    threadgroup half2 sLut[256];
    for (uint i = tid; i < 256u; i += tsize) sLut[i] = lut256[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ru = uint(rows);
    uint r0 = (tg * nSG + sg) << 1;
    if (r0 >= ru) return;
    if (r0 + 1u < ru) {
        float2 v = glimmer_nvfp4_gemv_2row_h(wCodes, wScales, wGlobalScale, x, sLut, r0, r0 + 1u, uint(cols), lane);
        if (lane == 0u) {
            out[r0] = v.x;
            out[r0 + 1u] = v.y;
        }
    } else {
        float v = glimmer_nvfp4_gemv_row_h(wCodes, wScales, wGlobalScale, x, sLut, r0, uint(cols), lane);
        if (lane == 0u) out[r0] = v;
    }
}

// 26) Tuned B=1 fused Q+K+V+Gate GEMV (2 rows/sg, TG sLut[256]).
kernel void glimmer_metal_nvfp4_qkv_gate_gemv_h(
    device const uchar* qC           [[buffer(0)]],
    device const uchar* qS           [[buffer(1)]],
    constant float& qScale           [[buffer(2)]],
    device const uchar* kC           [[buffer(3)]],
    device const uchar* kS           [[buffer(4)]],
    constant float& kScale           [[buffer(5)]],
    device const uchar* vC           [[buffer(6)]],
    device const uchar* vS           [[buffer(7)]],
    constant float& vScale           [[buffer(8)]],
    device const uchar* gC           [[buffer(9)]],
    device const uchar* gS           [[buffer(10)]],
    constant float& gScale           [[buffer(11)]],
    device const half* x             [[buffer(12)]],
    device float* outQ               [[buffer(13)]],
    device float* outK               [[buffer(14)]],
    device float* outV               [[buffer(15)]],
    device float* outGate            [[buffer(16)]],
    constant int& qDim               [[buffer(17)]],
    constant int& kvDim              [[buffer(18)]],
    constant int& cols               [[buffer(19)]],
    constant half2* lut256           [[buffer(20)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint nSG                         [[simdgroups_per_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tsize                       [[threads_per_threadgroup]]
) {
    threadgroup half2 sLut[256];
    for (uint i = tid; i < 256u; i += tsize) sLut[i] = lut256[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gid0 = (tg * nSG + sg) << 1;
    uint qd = uint(qDim), kvd = uint(kvDim);
    uint total = 2u * qd + 2u * kvd;
    if (gid0 >= total) return;

    device const uchar* wC0;
    device const uchar* wS0;
    float ws0;
    device float* dst0;
    uint row0, limit0;
    if (gid0 < qd) { wC0 = qC; wS0 = qS; ws0 = qScale; dst0 = outQ; row0 = gid0; limit0 = qd; }
    else if (gid0 < qd + kvd) { wC0 = kC; wS0 = kS; ws0 = kScale; dst0 = outK; row0 = gid0 - qd; limit0 = kvd; }
    else if (gid0 < qd + 2u * kvd) { wC0 = vC; wS0 = vS; ws0 = vScale; dst0 = outV; row0 = gid0 - (qd + kvd); limit0 = kvd; }
    else { wC0 = gC; wS0 = gS; ws0 = gScale; dst0 = outGate; row0 = gid0 - (qd + 2u * kvd); limit0 = qd; }

    if (row0 + 1u < limit0) {
        float2 v = glimmer_nvfp4_gemv_2row_h(wC0, wS0, ws0, x, sLut, row0, row0 + 1u, uint(cols), lane);
        if (lane == 0u) { dst0[row0] = v.x; dst0[row0 + 1u] = v.y; }
        return;
    }
    float v0 = glimmer_nvfp4_gemv_row_h(wC0, wS0, ws0, x, sLut, row0, uint(cols), lane);
    if (lane == 0u) dst0[row0] = v0;
    uint gid1 = gid0 + 1u;
    if (gid1 < total) {
        device const uchar* wC1;
        device const uchar* wS1;
        float ws1;
        device float* dst1;
        uint row1;
        if (gid1 < qd) { wC1 = qC; wS1 = qS; ws1 = qScale; dst1 = outQ; row1 = gid1; }
        else if (gid1 < qd + kvd) { wC1 = kC; wS1 = kS; ws1 = kScale; dst1 = outK; row1 = gid1 - qd; }
        else if (gid1 < qd + 2u * kvd) { wC1 = vC; wS1 = vS; ws1 = vScale; dst1 = outV; row1 = gid1 - (qd + kvd); }
        else { wC1 = gC; wS1 = gS; ws1 = gScale; dst1 = outGate; row1 = gid1 - (qd + 2u * kvd); }
        float v1 = glimmer_nvfp4_gemv_row_h(wC1, wS1, ws1, x, sLut, row1, uint(cols), lane);
        if (lane == 0u) dst1[row1] = v1;
    }
}

// 27) Tuned B=1 fused MLP Gate+Up+SwiGLU GEMV (2 rows/sg, TG sLut[256], optional half outH).
kernel void glimmer_metal_nvfp4_gate_up_swiglu_gemv_h(
    device const uchar* gC           [[buffer(0)]],
    device const uchar* gS           [[buffer(1)]],
    constant float& gScale           [[buffer(2)]],
    device const uchar* uC           [[buffer(3)]],
    device const uchar* uS           [[buffer(4)]],
    constant float& uScale           [[buffer(5)]],
    device const half* x             [[buffer(6)]],
    device float* out                [[buffer(7)]],
    constant int& inter              [[buffer(8)]],
    constant int& cols               [[buffer(9)]],
    constant half2* lut256           [[buffer(10)]],
    device half* outH                [[buffer(11)]],
    constant int& writeH             [[buffer(12)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint nSG                         [[simdgroups_per_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tsize                       [[threads_per_threadgroup]]
) {
    threadgroup half2 sLut[256];
    for (uint i = tid; i < 256u; i += tsize) sLut[i] = lut256[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint iu = uint(inter);
    uint r0 = (tg * nSG + sg) << 1;
    if (r0 >= iu) return;
#ifdef KD_GLIMMER_NVFP4
    if (r0 + 1u < iu)
        kd_glimmer_swiglu<1, 2, true>(gC, gS, gScale, uC, uS, uScale,
            x, sLut, r0, uint(cols), lane, iu, out, outH, writeH);
    else
        kd_glimmer_swiglu<1, 1, true>(gC, gS, gScale, uC, uS, uScale,
            x, sLut, r0, uint(cols), lane, iu, out, outH, writeH);
#else
    uint groups = uint(cols) >> 4;
    uint cs = uint(cols) >> 1;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);

    if (r0 + 1u < iu) {
        ulong cOff0 = (ulong)r0 * cs, sOff0 = (ulong)r0 * groups;
        ulong cOff1 = cOff0 + cs, sOff1 = sOff0 + groups;
        device const uchar* grC0 = gC + cOff0;
        device const uchar* grS0 = gS + sOff0;
        device const uchar* urC0 = uC + cOff0;
        device const uchar* urS0 = uS + sOff0;
        device const uchar* grC1 = gC + cOff1;
        device const uchar* grS1 = gS + sOff1;
        device const uchar* urC1 = uC + cOff1;
        device const uchar* urS1 = uS + sOff1;
        float accG0 = 0.0f, accU0 = 0.0f, accG1 = 0.0f, accU1 = 0.0f;
        for (uint g = lane; g < groups; g += 32u) {
            uint2 cg0 = *reinterpret_cast<device const uint2*>(grC0 + (g << 3));
            uint2 cu0 = *reinterpret_cast<device const uint2*>(urC0 + (g << 3));
            uint2 cg1 = *reinterpret_cast<device const uint2*>(grC1 + (g << 3));
            uint2 cu1 = *reinterpret_cast<device const uint2*>(urC1 + (g << 3));
            half sgv0 = glimmer_decode_ue4m3_h(grS0[g]);
            half suv0 = glimmer_decode_ue4m3_h(urS0[g]);
            half sgv1 = glimmer_decode_ue4m3_h(grS1[g]);
            half suv1 = glimmer_decode_ue4m3_h(urS1[g]);
            uint b4 = g << 2;
            half4 x0 = x4[b4], x1 = x4[b4 + 1u], x2 = x4[b4 + 2u], x3 = x4[b4 + 3u];
            accG0 += float((dot(half4(sLut[cg0.x & 255u], sLut[(cg0.x >> 8) & 255u]), x0)
                          + dot(half4(sLut[(cg0.x >> 16) & 255u], sLut[cg0.x >> 24]), x1)
                          + dot(half4(sLut[cg0.y & 255u], sLut[(cg0.y >> 8) & 255u]), x2)
                          + dot(half4(sLut[(cg0.y >> 16) & 255u], sLut[cg0.y >> 24]), x3)) * sgv0);
            accU0 += float((dot(half4(sLut[cu0.x & 255u], sLut[(cu0.x >> 8) & 255u]), x0)
                          + dot(half4(sLut[(cu0.x >> 16) & 255u], sLut[cu0.x >> 24]), x1)
                          + dot(half4(sLut[cu0.y & 255u], sLut[(cu0.y >> 8) & 255u]), x2)
                          + dot(half4(sLut[(cu0.y >> 16) & 255u], sLut[cu0.y >> 24]), x3)) * suv0);
            accG1 += float((dot(half4(sLut[cg1.x & 255u], sLut[(cg1.x >> 8) & 255u]), x0)
                          + dot(half4(sLut[(cg1.x >> 16) & 255u], sLut[cg1.x >> 24]), x1)
                          + dot(half4(sLut[cg1.y & 255u], sLut[(cg1.y >> 8) & 255u]), x2)
                          + dot(half4(sLut[(cg1.y >> 16) & 255u], sLut[cg1.y >> 24]), x3)) * sgv1);
            accU1 += float((dot(half4(sLut[cu1.x & 255u], sLut[(cu1.x >> 8) & 255u]), x0)
                          + dot(half4(sLut[(cu1.x >> 16) & 255u], sLut[cu1.x >> 24]), x1)
                          + dot(half4(sLut[cu1.y & 255u], sLut[(cu1.y >> 8) & 255u]), x2)
                          + dot(half4(sLut[(cu1.y >> 16) & 255u], sLut[cu1.y >> 24]), x3)) * suv1);
        }
        accG0 = simd_sum(accG0); accU0 = simd_sum(accU0);
        accG1 = simd_sum(accG1); accU1 = simd_sum(accU1);
        if (lane == 0u) {
            float gv0 = accG0 * gScale, uv0 = accU0 * uScale;
            float gv1 = accG1 * gScale, uv1 = accU1 * uScale;
            float o0 = (gv0 / (1.0f + exp(-gv0))) * uv0;
            float o1 = (gv1 / (1.0f + exp(-gv1))) * uv1;
            out[r0] = o0;
            out[r0 + 1u] = o1;
            if (writeH != 0) {
                outH[r0] = half(o0);
                outH[r0 + 1u] = half(o1);
            }
        }
        return;
    }

    ulong cOff = (ulong)r0 * cs, sOff = (ulong)r0 * groups;
    device const uchar* grC = gC + cOff;
    device const uchar* grS = gS + sOff;
    device const uchar* urC = uC + cOff;
    device const uchar* urS = uS + sOff;
    float accG = 0.0f, accU = 0.0f;
    for (uint g = lane; g < groups; g += 32u) {
        uint2 cg = *reinterpret_cast<device const uint2*>(grC + (g << 3));
        uint2 cu = *reinterpret_cast<device const uint2*>(urC + (g << 3));
        half sgv = glimmer_decode_ue4m3_h(grS[g]);
        half suv = glimmer_decode_ue4m3_h(urS[g]);
        uint b4 = g << 2;
        half4 x0 = x4[b4], x1 = x4[b4 + 1u], x2 = x4[b4 + 2u], x3 = x4[b4 + 3u];
        accG += float((dot(half4(sLut[cg.x & 255u], sLut[(cg.x >> 8) & 255u]), x0)
                     + dot(half4(sLut[(cg.x >> 16) & 255u], sLut[cg.x >> 24]), x1)
                     + dot(half4(sLut[cg.y & 255u], sLut[(cg.y >> 8) & 255u]), x2)
                     + dot(half4(sLut[(cg.y >> 16) & 255u], sLut[cg.y >> 24]), x3)) * sgv);
        accU += float((dot(half4(sLut[cu.x & 255u], sLut[(cu.x >> 8) & 255u]), x0)
                     + dot(half4(sLut[(cu.x >> 16) & 255u], sLut[cu.x >> 24]), x1)
                     + dot(half4(sLut[cu.y & 255u], sLut[(cu.y >> 8) & 255u]), x2)
                     + dot(half4(sLut[(cu.y >> 16) & 255u], sLut[cu.y >> 24]), x3)) * suv);
    }
    accG = simd_sum(accG);
    accU = simd_sum(accU);
    if (lane == 0u) {
        float gv = accG * gScale;
        float uv = accU * uScale;
        float o = (gv / (1.0f + exp(-gv))) * uv;
        out[r0] = o;
        if (writeH != 0) outH[r0] = half(o);
    }
#endif
}

// 28) Tuned 2-stage persistent-grid lm_head + greedy argmax (2 rows/sg, TG sLut[256]).
kernel void glimmer_metal_nvfp4_lmhead_argmax_s1_h(
    device const uchar* wCodes       [[buffer(0)]],
    device const uchar* wScales      [[buffer(1)]],
    constant float& wGlobalScale     [[buffer(2)]],
    device const half* x             [[buffer(3)]],
    constant int& vocab              [[buffer(4)]],
    constant int& cols               [[buffer(5)]],
    device float* blockBestVal       [[buffer(6)]],
    device int* blockBestIdx         [[buffer(7)]],
    constant half2* lut256           [[buffer(8)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint ntg                         [[threadgroups_per_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint tsize                       [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint nSG                         [[simdgroups_per_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup half2 sLut[256];
    threadgroup float sVal[8];
    threadgroup int sIdx[8];
    for (uint i = tid; i < 256u; i += tsize) sLut[i] = lut256[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef KD_GLIMMER_VOCAB
    kd_vocab_project<1, 2, true, 1>(KdGlimmerMatrix{wCodes, wScales, wGlobalScale},
        x, vocab, cols, blockBestVal, blockBestIdx, sLut, sVal, sIdx, tg, ntg, sg, nSG, lane);
#else
    uint stride = (ntg * nSG) << 1;
    uint vu = uint(vocab);
    float bestV = -1e30f;
    int bestI = 0x7fffffff;
    for (uint r0 = (tg * nSG + sg) << 1; r0 < vu; r0 += stride) {
        if (r0 + 1u < vu) {
            float2 v = glimmer_nvfp4_gemv_2row_h(wCodes, wScales, wGlobalScale, x, sLut, r0, r0 + 1u, uint(cols), lane);
            if (lane == 0u) {
                if (v.x > bestV || (v.x == bestV && int(r0) < bestI)) { bestV = v.x; bestI = int(r0); }
                if (v.y > bestV || (v.y == bestV && int(r0 + 1u) < bestI)) { bestV = v.y; bestI = int(r0 + 1u); }
            }
        } else {
            float v = glimmer_nvfp4_gemv_row_h(wCodes, wScales, wGlobalScale, x, sLut, r0, uint(cols), lane);
            if (lane == 0u) {
                if (v > bestV || (v == bestV && int(r0) < bestI)) { bestV = v; bestI = int(r0); }
            }
        }
    }
    if (lane == 0u) { sVal[sg] = bestV; sIdx[sg] = bestI; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sVal[0]; int bi = sIdx[0];
        for (uint i = 1u; i < nSG; ++i) {
            if (sVal[i] > bv || (sVal[i] == bv && sIdx[i] < bi)) { bv = sVal[i]; bi = sIdx[i]; }
        }
        blockBestVal[tg] = bv;
        blockBestIdx[tg] = bi;
    }
#endif
}

// Exact branchless FP16 E2M1x4 ALU unpack (zero sLut TG bank conflicts, bit-exact for all 16 values!).
inline half4 glimmer_e2m1_4_h(uint nibs4, half sc) {
    ushort4 u = ushort4(nibs4 & 15u, (nibs4 >> 4) & 15u, (nibs4 >> 8) & 15u, (nibs4 >> 12) & 15u);
    ushort4 sgn = (u & 8u) << 12;
    ushort4 mag = u & 7u;
    ushort4 norm = ushort4((mag << 9) + 0x3800u);
    ushort4 bits = select(select(norm, ushort4(0x3800u), mag == 1u), ushort4(0u), mag == 0u) | sgn;
    return as_type<half4>(bits) * sc;
}

inline void glimmer_store_e2m1_16_alu(threadgroup half* dst, uint2 pk, half sc) {
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    d4[0] = glimmer_e2m1_4_h(pk.x, sc);
    d4[1] = glimmer_e2m1_4_h(pk.x >> 16, sc);
    d4[2] = glimmer_e2m1_4_h(pk.y, sc);
    d4[3] = glimmer_e2m1_4_h(pk.y >> 16, sc);
}

// Helper: 64 rows x 32 tokens hardware simdgroup_half8x8 K=32 GEMM tile (4 sg/TG, 128 thr, 16x32/sg).
// sLut[256] + coalesced row-major sX + hardware transposed simdgroup_load (7.0 KiB TG mem -> 4 TGs/core,
// 5-18% faster than ALU and 64x64/32x64 on Apple M4 Pro!).
template <uint ACTIVE_BT>
inline void glimmer_mma_b32_k32_2x4_nt_core(
    device const uchar* wCodes,
    device const uchar* wScales,
    float wGlobalScale,
    device const half* x,
    device float* out,
    uint rBase,
    uint rows,
    uint cols,
    uint validB,
    threadgroup const half2* sLut,
    threadgroup half (*sW)[16 * 32],
    threadgroup half* sX,
    uint sg, uint lane, uint tid
) {
    uint p32 = cols >> 5;
    uint cs = cols >> 1;
    uint ss = cols >> 4;
    simdgroup_float8x8 acc0[ACTIVE_BT], acc1[ACTIVE_BT];
    for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
        acc0[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint rLocal = lane >> 1;   // 0..15 -> split across 2 rows of 8
    uint gLocal = lane & 1u;   // 0..1
    uint gRow0 = min(rBase + rLocal, rows - 1u);
    device const uchar* rC0 = wCodes + (ulong)gRow0 * cs;
    device const uchar* rS0 = wScales + (ulong)gRow0 * ss;
    uint xTok = tid >> 3;        // 0..15 (+ pass*16)
    uint xK4 = (tid & 7u) << 2;  // 0,4,..,28
    for (uint kBlk = 0u; kBlk < p32; ++kBlk) {
        uint kBase = kBlk << 5;
        if (ACTIVE_BT == 4u) {
            half4 xv0 = (xTok < validB)
                ? *reinterpret_cast<device const half4*>(x + (ulong)xTok * cols + kBase + xK4)
                : half4(0.0h);
            uint tok1 = xTok + 16u;
            half4 xv1 = (tok1 < validB)
                ? *reinterpret_cast<device const half4*>(x + (ulong)tok1 * cols + kBase + xK4)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&sX[xTok * 32u + xK4]) = xv0;
            *reinterpret_cast<threadgroup half4*>(&sX[tok1 * 32u + xK4]) = xv1;
        } else {
            uint maxTok = ACTIVE_BT * 8u;
            for (uint q = tid; q < maxTok * 8u; q += 128u) {
                uint tok = q >> 3;
                uint k4 = (q & 7u) << 2;
                half4 xv = (tok < validB)
                    ? *reinterpret_cast<device const half4*>(x + (ulong)tok * cols + kBase + k4)
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&sX[tok * 32u + k4]) = xv;
            }
        }
        uint grp = (kBlk << 1) + gLocal;
        glimmer_store_e2m1_16_slut(&sW[sg][rLocal * 32u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(rC0 + (grp << 3)),
                                  glimmer_decode_ue4m3_h(rS0[grp]), sLut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB[ACTIVE_BT];
            simdgroup_load(mA0, &sW[sg][kk], 32);
            simdgroup_load(mA1, &sW[sg][8u * 32u + kk], 32);
            for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
                simdgroup_load(mB[bi], &sX[bi * 8u * 32u + kk], 32, 0, true);
            }
            for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
                simdgroup_multiply_accumulate(acc0[bi], mA0, mB[bi], acc0[bi]);
                simdgroup_multiply_accumulate(acc1[bi], mA1, mB[bi], acc1[bi]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
        simdgroup_store(acc0[bi], sO, 8);
        simdgroup_store(acc1[bi], sO + 64u, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 128u; i += 32u) {
            uint rr = rBase + (i >> 3);
            uint bb = bi * 8u + (i & 7u);
            if (rr < rows && bb < validB) out[(ulong)bb * rows + rr] = sO[i] * wGlobalScale;
        }
        if (bi + 1u < ACTIVE_BT) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Helper: 64 rows x 32 tokens hardware simdgroup_half8x8 K=32 fused Gate+Up+SwiGLU tile.
// ALU E2M1 dequant keeps TG mem at 10.0 KiB -> 3 TGs/core occupancy!
template <uint ACTIVE_BT>
inline void glimmer_mma_swiglu_b32_k32_core(
    device const uchar* gC, device const uchar* gS, float gScale,
    device const uchar* uC, device const uchar* uS, float uScale,
    device const half* x, device float* out, device half* outH, int writeH,
    uint iu, uint cols, uint validB, uint rBase,
    threadgroup half (*sWG)[16 * 32],
    threadgroup half (*sWU)[16 * 32],
    threadgroup half* sX,
    uint sg, uint lane, uint tid
) {
    uint p32 = cols >> 5, cs = cols >> 1, ss = cols >> 4;
    simdgroup_float8x8 accG[2][ACTIVE_BT], accU[2][ACTIVE_BT];
    for (uint mi = 0u; mi < 2u; ++mi) {
        for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
            accG[mi][bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            accU[mi][bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    uint rLocal = lane >> 1;  // 0..15
    uint gLocal = lane & 1u;  // 0..1
    uint gRow = min(rBase + rLocal, iu - 1u);
    device const uchar* grC = gC + (ulong)gRow * cs;
    device const uchar* grS = gS + (ulong)gRow * ss;
    device const uchar* urC = uC + (ulong)gRow * cs;
    device const uchar* urS = uS + (ulong)gRow * ss;
    uint xTok = tid >> 3;
    uint xK4 = (tid & 7u) << 2;
    for (uint kBlk = 0u; kBlk < p32; ++kBlk) {
        uint kBase = kBlk << 5;
        if (ACTIVE_BT == 4u) {
            half4 xv0 = (xTok < validB)
                ? *reinterpret_cast<device const half4*>(x + (ulong)xTok * cols + kBase + xK4)
                : half4(0.0h);
            uint tok1 = xTok + 16u;
            half4 xv1 = (tok1 < validB)
                ? *reinterpret_cast<device const half4*>(x + (ulong)tok1 * cols + kBase + xK4)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&sX[xTok * 32u + xK4]) = xv0;
            *reinterpret_cast<threadgroup half4*>(&sX[tok1 * 32u + xK4]) = xv1;
        } else {
            uint maxTok = ACTIVE_BT * 8u;
            for (uint q = tid; q < maxTok * 8u; q += 128u) {
                uint tok = q >> 3;
                uint k4 = (q & 7u) << 2;
                half4 xv = (tok < validB)
                    ? *reinterpret_cast<device const half4*>(x + (ulong)tok * cols + kBase + k4)
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&sX[tok * 32u + k4]) = xv;
            }
        }
        uint grp = (kBlk << 1) + gLocal;
        glimmer_store_e2m1_16_alu(&sWG[sg][rLocal * 32u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(grC + (grp << 3)),
                                  glimmer_decode_ue4m3_h(grS[grp]));
        glimmer_store_e2m1_16_alu(&sWU[sg][rLocal * 32u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(urC + (grp << 3)),
                                  glimmer_decode_ue4m3_h(urS[grp]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mG0, mG1, mU0, mU1, mB[ACTIVE_BT];
            simdgroup_load(mG0, &sWG[sg][kk], 32);
            simdgroup_load(mG1, &sWG[sg][8u * 32u + kk], 32);
            simdgroup_load(mU0, &sWU[sg][kk], 32);
            simdgroup_load(mU1, &sWU[sg][8u * 32u + kk], 32);
            for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
                simdgroup_load(mB[bi], &sX[bi * 8u * 32u + kk], 32, 0, true);
            }
            for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
                simdgroup_multiply_accumulate(accG[0][bi], mG0, mB[bi], accG[0][bi]);
                simdgroup_multiply_accumulate(accG[1][bi], mG1, mB[bi], accG[1][bi]);
                simdgroup_multiply_accumulate(accU[0][bi], mU0, mB[bi], accU[0][bi]);
                simdgroup_multiply_accumulate(accU[1][bi], mU1, mB[bi], accU[1][bi]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sOG = reinterpret_cast<threadgroup float*>(&sWG[sg][0]);
    threadgroup float* sOU = reinterpret_cast<threadgroup float*>(&sWU[sg][0]);
    for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
        simdgroup_store(accG[0][bi], sOG, 8);
        simdgroup_store(accG[1][bi], sOG + 64u, 8);
        simdgroup_store(accU[0][bi], sOU, 8);
        simdgroup_store(accU[1][bi], sOU + 64u, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 128u; i += 32u) {
            uint rr = rBase + (i >> 3), bb = bi * 8u + (i & 7u);
            if (rr < iu && bb < validB) {
                float gv = sOG[i] * gScale;
                float uv = sOU[i] * uScale;
                float o = (gv / (1.0f + exp(-gv))) * uv;
                ulong idx = (ulong)bb * iu + rr;
                out[idx] = o;
                if (writeH != 0) outH[idx] = half(o);
            }
        }
        if (bi + 1u < ACTIVE_BT) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Helper: 64 rows x 8 tokens hardware simdgroup_half8x8 K=64 GEMM tile (4 sg/TG, 128 thr, 16x8/sg).
// Branchless ALU E2M1 dequant + coalesced row-major sX[8*64] + HW transposed simdgroup_load (4.5 KiB TG mem!).
inline void glimmer_mma_b8_k64_alu_nt_core(
    device const uchar* wCodes,
    device const uchar* wScales,
    float wGlobalScale,
    device const half* x,
    device float* out,
    uint rBase,
    uint rows,
    uint cols,
    uint validB,
    threadgroup half (*sW)[16 * 64],
    threadgroup half* sX,
    uint sg, uint lane, uint tid
) {
    uint p64 = cols >> 6;
    uint cs = cols >> 1;
    uint ss = cols >> 4;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint rLocal = lane >> 2;
    uint gLocal = lane & 3u;
    uint gRow0 = min(rBase + rLocal, rows - 1u);
    uint gRow1 = min(rBase + 8u + rLocal, rows - 1u);
    device const uchar* rC0 = wCodes + (ulong)gRow0 * cs;
    device const uchar* rS0 = wScales + (ulong)gRow0 * ss;
    device const uchar* rC1 = wCodes + (ulong)gRow1 * cs;
    device const uchar* rS1 = wScales + (ulong)gRow1 * ss;
    uint bIdx = tid >> 4;        // 0..7
    uint kb = (tid & 15u) << 2;  // 0,4,...,60
    for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
        half4 xv = (bIdx < validB)
            ? *reinterpret_cast<device const half4*>(x + (ulong)bIdx * cols + (kBlk << 6) + kb)
            : half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(&sX[bIdx * 64u + kb]) = xv;
        uint grp = (kBlk << 2) + gLocal;
        glimmer_store_e2m1_16_alu(&sW[sg][rLocal * 64u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(rC0 + (grp << 3)),
                                  glimmer_decode_ue4m3_h(rS0[grp]));
        glimmer_store_e2m1_16_alu(&sW[sg][(rLocal + 8u) * 64u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(rC1 + (grp << 3)),
                                  glimmer_decode_ue4m3_h(rS1[grp]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB;
            simdgroup_load(mB, &sX[kk], 64, 0, true);
            simdgroup_load(mA0, &sW[sg][kk], 64);
            simdgroup_load(mA1, &sW[sg][8u * 64u + kk], 64);
            simdgroup_multiply_accumulate(acc0, mA0, mB, acc0);
            simdgroup_multiply_accumulate(acc1, mA1, mB, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    simdgroup_store(acc0, sO, 8);
    simdgroup_store(acc1, sO + 64u, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 128u; i += 32u) {
        uint rr = rBase + (i >> 3);
        uint bb = i & 7u;
        if (rr < rows && bb < validB) out[(ulong)bb * rows + rr] = sO[i] * wGlobalScale;
    }
}

// Helper: 32 rows x 64 tokens hardware simdgroup_half8x8 K=32 GEMM tile (4 sg/TG, 128 thr, 8x64/sg).
// True 64-token weight reuse with SAME 8 accumulators/sg & 6.0 KiB TG mem as 64x32!
// Total weight bytes read across grid = 1x sizeof(W) (half of 64x32's 2x!).
template <uint ACTIVE_BT1>
inline void glimmer_mma_b64_k32_1x8_nt_core(
    device const uchar* wCodes,
    device const uchar* wScales,
    float wGlobalScale,
    device const half* x,
    device float* out,
    uint rBase,
    uint rows,
    uint cols,
    uint validB,
    threadgroup half (*sW)[8 * 32],
    threadgroup half* sX,
    uint sg, uint lane, uint tid
) {
    uint p32 = cols >> 5;
    uint cs = cols >> 1;
    uint ss = cols >> 4;
    simdgroup_float8x8 accA[4];
    simdgroup_float8x8 accB[ACTIVE_BT1];
    for (uint bi = 0u; bi < 4u; ++bi) accA[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint bi = 0u; bi < ACTIVE_BT1; ++bi) accB[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    // 32 lanes cooperatively load 8 rows x 32 cols = 16 groups of 16 halfs (lane >> 2 = row 0..7, lane & 3 = 0..3 -> 2 groups/row).
    uint rLocal = lane >> 2;   // 0..7
    uint gLocal = lane & 1u;   // 0..1 (16 cols each)
    bool activeW = ((lane & 2u) == 0u);
    uint gRow = min(rBase + rLocal, rows - 1u);
    device const uchar* rC = wCodes + (ulong)gRow * cs;
    device const uchar* rS = wScales + (ulong)gRow * ss;
    uint xTok = tid >> 3;        // 0..15
    uint xK4 = (tid & 7u) << 2;  // 0,4,..,28
    uint maxTok = 32u + ACTIVE_BT1 * 8u;
    for (uint kBlk = 0u; kBlk < p32; ++kBlk) {
        uint kBase = kBlk << 5;
        *reinterpret_cast<threadgroup half4*>(&sX[xTok * 32u + xK4]) =
            *reinterpret_cast<device const half4*>(x + (ulong)xTok * cols + kBase + xK4);
        uint tok1 = xTok + 16u;
        *reinterpret_cast<threadgroup half4*>(&sX[tok1 * 32u + xK4]) =
            *reinterpret_cast<device const half4*>(x + (ulong)tok1 * cols + kBase + xK4);
        uint tok2 = xTok + 32u;
        if (tok2 < maxTok) {
            half4 xv2 = (tok2 < validB)
                ? *reinterpret_cast<device const half4*>(x + (ulong)tok2 * cols + kBase + xK4)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&sX[tok2 * 32u + xK4]) = xv2;
        }
        uint tok3 = xTok + 48u;
        if (tok3 < maxTok) {
            half4 xv3 = (tok3 < validB)
                ? *reinterpret_cast<device const half4*>(x + (ulong)tok3 * cols + kBase + xK4)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&sX[tok3 * 32u + xK4]) = xv3;
        }
        if (activeW) {
            uint grp = (kBlk << 1) + gLocal;
            glimmer_store_e2m1_16_alu(&sW[sg][rLocal * 32u + (gLocal << 4)],
                                      *reinterpret_cast<device const uint2*>(rC + (grp << 3)),
                                      glimmer_decode_ue4m3_h(rS[grp]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mA, mB0, mB1, mB2, mB3;
            simdgroup_load(mA, &sW[sg][kk], 32);
            simdgroup_load(mB0, &sX[0u * 8u * 32u + kk], 32, 0, true);
            simdgroup_load(mB1, &sX[1u * 8u * 32u + kk], 32, 0, true);
            simdgroup_load(mB2, &sX[2u * 8u * 32u + kk], 32, 0, true);
            simdgroup_load(mB3, &sX[3u * 8u * 32u + kk], 32, 0, true);
            simdgroup_multiply_accumulate(accA[0], mA, mB0, accA[0]);
            simdgroup_multiply_accumulate(accA[1], mA, mB1, accA[1]);
            simdgroup_multiply_accumulate(accA[2], mA, mB2, accA[2]);
            simdgroup_multiply_accumulate(accA[3], mA, mB3, accA[3]);
            for (uint bi = 0u; bi < ACTIVE_BT1; ++bi) {
                simdgroup_half8x8 mBt;
                simdgroup_load(mBt, &sX[(4u + bi) * 8u * 32u + kk], 32, 0, true);
                simdgroup_multiply_accumulate(accB[bi], mA, mBt, accB[bi]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    for (uint bi = 0u; bi < 4u; ++bi) {
        simdgroup_store(accA[bi], sO, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 64u; i += 32u) {
            uint rr = rBase + (i >> 3);
            uint bb = bi * 8u + (i & 7u);
            if (rr < rows && bb < validB) out[(ulong)bb * rows + rr] = sO[i] * wGlobalScale;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint bi = 0u; bi < ACTIVE_BT1; ++bi) {
        simdgroup_store(accB[bi], sO, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 64u; i += 32u) {
            uint rr = rBase + (i >> 3);
            uint bb = 32u + bi * 8u + (i & 7u);
            if (rr < rows && bb < validB) out[(ulong)bb * rows + rr] = sO[i] * wGlobalScale;
        }
        if (bi + 1u < ACTIVE_BT1) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Helper: 64 rows x 8 tokens fused Gate+Up+SwiGLU K=64 ALU + coalesced row-major sX + HW transpose (9.0 KiB TG mem!).
// Two 32-row passes per K=64 block reuse sX in TG memory -> HALF the sX loads & 3 TGs/core occupancy!
inline void glimmer_mma_swiglu_b8_k64_alu_64r(
    device const uchar* gC, device const uchar* gS, float gScale,
    device const uchar* uC, device const uchar* uS, float uScale,
    device const half* x, device float* out, device half* outH, int writeH,
    uint iu, uint cols, uint validB, uint rBase,
    threadgroup half (*sWG)[8 * 64],
    threadgroup half (*sWU)[8 * 64],
    threadgroup half* sX,
    uint sg, uint lane, uint tid
) {
    uint p64 = cols >> 6, cs = cols >> 1, ss = cols >> 4;
    simdgroup_float8x8 accG0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 accU0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 accG1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 accU1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint rLocal = lane >> 2, gLocal = lane & 3u;
    uint gRow0 = min(rBase + rLocal, iu - 1u);
    uint gRow1 = min(rBase + 8u + rLocal, iu - 1u);
    device const uchar* grC0 = gC + (ulong)gRow0 * cs;
    device const uchar* grS0 = gS + (ulong)gRow0 * ss;
    device const uchar* urC0 = uC + (ulong)gRow0 * cs;
    device const uchar* urS0 = uS + (ulong)gRow0 * ss;
    device const uchar* grC1 = gC + (ulong)gRow1 * cs;
    device const uchar* grS1 = gS + (ulong)gRow1 * ss;
    device const uchar* urC1 = uC + (ulong)gRow1 * cs;
    device const uchar* urS1 = uS + (ulong)gRow1 * ss;
    uint bIdx = tid >> 4;
    uint kb = (tid & 15u) << 2;
    for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
        half4 xv = (bIdx < validB)
            ? *reinterpret_cast<device const half4*>(x + (ulong)bIdx * cols + (kBlk << 6) + kb)
            : half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(&sX[bIdx * 64u + kb]) = xv;
        uint grp = (kBlk << 2) + gLocal;
        glimmer_store_e2m1_16_alu(&sWG[sg][rLocal * 64u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(grC0 + (grp << 3)),
                                  glimmer_decode_ue4m3_h(grS0[grp]));
        glimmer_store_e2m1_16_alu(&sWU[sg][rLocal * 64u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(urC0 + (grp << 3)),
                                  glimmer_decode_ue4m3_h(urS0[grp]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mG, mU, mB;
            simdgroup_load(mB, &sX[kk], 64, 0, true);
            simdgroup_load(mG, &sWG[sg][kk], 64);
            simdgroup_load(mU, &sWU[sg][kk], 64);
            simdgroup_multiply_accumulate(accG0, mG, mB, accG0);
            simdgroup_multiply_accumulate(accU0, mU, mB, accU0);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        glimmer_store_e2m1_16_alu(&sWG[sg][rLocal * 64u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(grC1 + (grp << 3)),
                                  glimmer_decode_ue4m3_h(grS1[grp]));
        glimmer_store_e2m1_16_alu(&sWU[sg][rLocal * 64u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(urC1 + (grp << 3)),
                                  glimmer_decode_ue4m3_h(urS1[grp]));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mG, mU, mB;
            simdgroup_load(mB, &sX[kk], 64, 0, true);
            simdgroup_load(mG, &sWG[sg][kk], 64);
            simdgroup_load(mU, &sWU[sg][kk], 64);
            simdgroup_multiply_accumulate(accG1, mG, mB, accG1);
            simdgroup_multiply_accumulate(accU1, mU, mB, accU1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sOG = reinterpret_cast<threadgroup float*>(&sWG[sg][0]);
    threadgroup float* sOU = reinterpret_cast<threadgroup float*>(&sWU[sg][0]);
    simdgroup_store(accG0, sOG, 8);
    simdgroup_store(accG1, sOG + 64u, 8);
    simdgroup_store(accU0, sOU, 8);
    simdgroup_store(accU1, sOU + 64u, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 128u; i += 32u) {
        uint rr = rBase + (i >> 3), bb = i & 7u;
        if (rr < iu && bb < validB) {
            float gv = sOG[i] * gScale;
            float uv = sOU[i] * uScale;
            float o = (gv / (1.0f + exp(-gv))) * uv;
            ulong idx = (ulong)bb * iu + rr;
            out[idx] = o;
            if (writeH != 0) outH[idx] = half(o);
        }
    }
}

// 29) Hardware simdgroup_half8x8 B<=8 GEMM (K=64 sLut[256] + coalesced row-major sX + HW transpose, 10.0 KiB TG mem).
// Grid: (ceil(rows/64)), Thr: 128.
kernel void glimmer_metal_nvfp4_gemm_b8_mma(
    device const uchar* wCodes       [[buffer(0)]],
    device const uchar* wScales      [[buffer(1)]],
    constant float& wGlobalScale     [[buffer(2)]],
    device const half* x             [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& rows               [[buffer(5)]],
    constant int& cols               [[buffer(6)]],
    constant int& B                  [[buffer(7)]],
    constant half2* lut256           [[buffer(8)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[8 * 64];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rBase = tg * 64u + sg * 16u;
#ifdef KD_GLIMMER_MMA
    KdGlimmerMatrix w = {wCodes, wScales, wGlobalScale};
    kd_glimmer_mma<64, 16, 1, 1, false, false>(w, w, x, out, nullptr, 0,
        rBase - sg * 16u, uint(rows), uint(cols), min(uint(B), 8u), sLut, sW[0], sW[0], sX, sg, lane, tid);
#else
    uint p64 = uint(cols) >> 6, cs = uint(cols) >> 1, ss = uint(cols) >> 4;
    uint validB = min(uint(B), 8u);
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint rLocal = lane >> 2, gLocal = lane & 3u;
    device const uchar* rC0 = wCodes + (ulong)min(rBase + rLocal, uint(rows) - 1u) * cs;
    device const uchar* rS0 = wScales + (ulong)min(rBase + rLocal, uint(rows) - 1u) * ss;
    device const uchar* rC1 = wCodes + (ulong)min(rBase + 8u + rLocal, uint(rows) - 1u) * cs;
    device const uchar* rS1 = wScales + (ulong)min(rBase + 8u + rLocal, uint(rows) - 1u) * ss;
    uint bIdx = tid >> 4, kb = (tid & 15u) << 2;
    for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
        half4 xv = (bIdx < validB)
            ? *reinterpret_cast<device const half4*>(x + (ulong)bIdx * uint(cols) + (kBlk << 6) + kb)
            : half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(&sX[bIdx * 64u + kb]) = xv;
        uint grp = (kBlk << 2) + gLocal;
        glimmer_store_e2m1_16_slut(&sW[sg][rLocal * 64u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(rC0 + (grp << 3)),
                                  glimmer_decode_ue4m3_h(rS0[grp]), sLut);
        glimmer_store_e2m1_16_slut(&sW[sg][(rLocal + 8u) * 64u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(rC1 + (grp << 3)),
                                  glimmer_decode_ue4m3_h(rS1[grp]), sLut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB;
            simdgroup_load(mB, &sX[kk], 64, 0, true);
            simdgroup_load(mA0, &sW[sg][kk], 64);
            simdgroup_load(mA1, &sW[sg][8u * 64u + kk], 64);
            simdgroup_multiply_accumulate(acc0, mA0, mB, acc0);
            simdgroup_multiply_accumulate(acc1, mA1, mB, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    simdgroup_store(acc0, sO, 8);
    simdgroup_store(acc1, sO + 64u, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 128u; i += 32u) {
        uint rr = rBase + (i >> 3), bb = i & 7u;
        if (rr < uint(rows) && bb < validB) out[(ulong)bb * uint(rows) + rr] = sO[i] * wGlobalScale;
    }
#endif
}

// 30) Fused Q+K+V+Gate hardware simdgroup_half8x8 B<=8 GEMM (K=64 sLut[256] + HW transpose, 10.0 KiB TG mem).
kernel void glimmer_metal_nvfp4_qkv_gate_b8_mma(
    device const uchar* qC           [[buffer(0)]],
    device const uchar* qS           [[buffer(1)]],
    constant float& qScale           [[buffer(2)]],
    device const uchar* kC           [[buffer(3)]],
    device const uchar* kS           [[buffer(4)]],
    constant float& kScale           [[buffer(5)]],
    device const uchar* vC           [[buffer(6)]],
    device const uchar* vS           [[buffer(7)]],
    constant float& vScale           [[buffer(8)]],
    device const uchar* gC           [[buffer(9)]],
    device const uchar* gS           [[buffer(10)]],
    constant float& gScale           [[buffer(11)]],
    device const half* x             [[buffer(12)]],
    device float* outQ               [[buffer(13)]],
    device float* outK               [[buffer(14)]],
    device float* outV               [[buffer(15)]],
    device float* outGate            [[buffer(16)]],
    constant int& qDim               [[buffer(17)]],
    constant int& kvDim              [[buffer(18)]],
    constant int& cols               [[buffer(19)]],
    constant int& B                  [[buffer(20)]],
    constant half2* lut256           [[buffer(21)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[8 * 64];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint qd = uint(qDim), kvd = uint(kvDim), tgRow = tg * 64u;
    device const uchar* wC;
    device const uchar* wS;
    float ws;
    device float* dst;
    uint rows, rBase;
    if (tgRow < qd) { wC = qC; wS = qS; ws = qScale; dst = outQ; rows = qd; rBase = tgRow + sg * 16u; }
    else if (tgRow < qd + kvd) { wC = kC; wS = kS; ws = kScale; dst = outK; rows = kvd; rBase = (tgRow - qd) + sg * 16u; }
    else if (tgRow < qd + 2u * kvd) { wC = vC; wS = vS; ws = vScale; dst = outV; rows = kvd; rBase = (tgRow - qd - kvd) + sg * 16u; }
    else { wC = gC; wS = gS; ws = gScale; dst = outGate; rows = qd; rBase = (tgRow - qd - 2u * kvd) + sg * 16u; }
#ifdef KD_GLIMMER_MMA
    KdGlimmerMatrix w = {wC, wS, ws};
    kd_glimmer_mma<64, 16, 1, 1, false, false>(w, w, x, dst, nullptr, 0,
        rBase - sg * 16u, uint(rows), uint(cols), min(uint(B), 8u), sLut, sW[0], sW[0], sX, sg, lane, tid);
#else
    uint p64 = uint(cols) >> 6, cs = uint(cols) >> 1, ss = uint(cols) >> 4;
    uint validB = min(uint(B), 8u);
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint rLocal = lane >> 2, gLocal = lane & 3u;
    device const uchar* rC0 = wC + (ulong)min(rBase + rLocal, rows - 1u) * cs;
    device const uchar* rS0 = wS + (ulong)min(rBase + rLocal, rows - 1u) * ss;
    device const uchar* rC1 = wC + (ulong)min(rBase + 8u + rLocal, rows - 1u) * cs;
    device const uchar* rS1 = wS + (ulong)min(rBase + 8u + rLocal, rows - 1u) * ss;
    uint bIdx = tid >> 4, kb = (tid & 15u) << 2;
    for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
        half4 xv = (bIdx < validB)
            ? *reinterpret_cast<device const half4*>(x + (ulong)bIdx * uint(cols) + (kBlk << 6) + kb)
            : half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(&sX[bIdx * 64u + kb]) = xv;
        uint grp = (kBlk << 2) + gLocal;
        glimmer_store_e2m1_16_slut(&sW[sg][rLocal * 64u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(rC0 + (grp << 3)),
                                  glimmer_decode_ue4m3_h(rS0[grp]), sLut);
        glimmer_store_e2m1_16_slut(&sW[sg][(rLocal + 8u) * 64u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(rC1 + (grp << 3)),
                                  glimmer_decode_ue4m3_h(rS1[grp]), sLut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB;
            simdgroup_load(mB, &sX[kk], 64, 0, true);
            simdgroup_load(mA0, &sW[sg][kk], 64);
            simdgroup_load(mA1, &sW[sg][8u * 64u + kk], 64);
            simdgroup_multiply_accumulate(acc0, mA0, mB, acc0);
            simdgroup_multiply_accumulate(acc1, mA1, mB, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    simdgroup_store(acc0, sO, 8);
    simdgroup_store(acc1, sO + 64u, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 128u; i += 32u) {
        uint rr = rBase + (i >> 3), bb = i & 7u;
        if (rr < rows && bb < validB) dst[(ulong)bb * rows + rr] = sO[i] * ws;
    }
#endif
}

// 31) Fused MLP Gate+Up+SwiGLU hardware simdgroup_half8x8 B<=8 GEMM (32 rows/TG single-pass, K=64 sLut[256] + HW transpose, 10.0 KiB TG mem).
kernel void glimmer_metal_nvfp4_gate_up_swiglu_b8_mma(
    device const uchar* gC           [[buffer(0)]],
    device const uchar* gS           [[buffer(1)]],
    constant float& gScale           [[buffer(2)]],
    device const uchar* uC           [[buffer(3)]],
    device const uchar* uS           [[buffer(4)]],
    constant float& uScale           [[buffer(5)]],
    device const half* x             [[buffer(6)]],
    device float* out                [[buffer(7)]],
    constant int& inter              [[buffer(8)]],
    constant int& cols               [[buffer(9)]],
    constant int& B                  [[buffer(10)]],
    constant half2* lut256           [[buffer(11)]],
    device half* outH                [[buffer(12)]],
    constant int& writeH             [[buffer(13)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half2 sLut[256];
    threadgroup half sWG[4][8 * 64];
    threadgroup half sWU[4][8 * 64];
    threadgroup half sX[8 * 64];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef KD_GLIMMER_MMA
    KdGlimmerMatrix g = {gC, gS, gScale}, u = {uC, uS, uScale};
    kd_glimmer_mma<64, 8, 1, 1, true, false>(g, u, x, out, outH, writeH,
        tg * 32u, uint(inter), uint(cols), min(uint(B), 8u), sLut, sWG[0], sWU[0], sX, sg, lane, tid);
#else
    uint iu = uint(inter), p64 = uint(cols) >> 6, cs = uint(cols) >> 1, ss = uint(cols) >> 4;
    uint validB = min(uint(B), 8u), rBase = tg * 32u + sg * 8u;
    simdgroup_float8x8 accG = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 accU = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint rLocal = lane >> 2, gLocal = lane & 3u;
    uint gRow = min(rBase + rLocal, iu - 1u);
    device const uchar* grC = gC + (ulong)gRow * cs; device const uchar* grS = gS + (ulong)gRow * ss;
    device const uchar* urC = uC + (ulong)gRow * cs; device const uchar* urS = uS + (ulong)gRow * ss;
    uint bIdx = tid >> 4, kb = (tid & 15u) << 2;
    for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
        half4 xv = (bIdx < validB)
            ? *reinterpret_cast<device const half4*>(x + (ulong)bIdx * uint(cols) + (kBlk << 6) + kb)
            : half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(&sX[bIdx * 64u + kb]) = xv;
        uint grp = (kBlk << 2) + gLocal;
        glimmer_store_e2m1_16_slut(&sWG[sg][rLocal * 64u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(grC + (grp << 3)),
                                  glimmer_decode_ue4m3_h(grS[grp]), sLut);
        glimmer_store_e2m1_16_slut(&sWU[sg][rLocal * 64u + (gLocal << 4)],
                                  *reinterpret_cast<device const uint2*>(urC + (grp << 3)),
                                  glimmer_decode_ue4m3_h(urS[grp]), sLut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mG, mU, mB;
            simdgroup_load(mB, &sX[kk], 64, 0, true);
            simdgroup_load(mG, &sWG[sg][kk], 64);
            simdgroup_load(mU, &sWU[sg][kk], 64);
            simdgroup_multiply_accumulate(accG, mG, mB, accG);
            simdgroup_multiply_accumulate(accU, mU, mB, accU);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sOG = reinterpret_cast<threadgroup float*>(&sWG[sg][0]);
    threadgroup float* sOU = reinterpret_cast<threadgroup float*>(&sWU[sg][0]);
    simdgroup_store(accG, sOG, 8);
    simdgroup_store(accU, sOU, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64u; i += 32u) {
        uint rr = rBase + (i >> 3), bb = i & 7u;
        if (rr < iu && bb < validB) {
            float gv = sOG[i] * gScale, uv = sOU[i] * uScale;
            float o = (gv / (1.0f + exp(-gv))) * uv;
            ulong idx = (ulong)bb * iu + rr;
            out[idx] = o;
            if (writeH != 0) outH[idx] = half(o);
        }
    }
#endif
}

// 32–34) Verified M4 Pro winner: 64x32 K=32 sLut[256] + coalesced row-major sX + HW transpose (7.0 KiB TG mem -> 4 TGs/core!).
// Grid GEMM/QKV: (ceil(rows/64), ceil(B/32)), Threads: 128.
kernel void glimmer_metal_nvfp4_gemm_b64_mma(
    device const uchar* wCodes       [[buffer(0)]],
    device const uchar* wScales      [[buffer(1)]],
    constant float& wGlobalScale     [[buffer(2)]],
    device const half* x             [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& rows               [[buffer(5)]],
    constant int& cols               [[buffer(6)]],
    constant int& B                  [[buffer(7)]],
    constant half2* lut256           [[buffer(8)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint bBase = tg.y * 32u;
    if (bBase >= uint(B)) return;
    uint validB = min(32u, uint(B) - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 32];
    threadgroup half sX[32 * 32];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rBase = tg.x * 64u + sg * 16u;
    device const half* xb = x + (ulong)bBase * uint(cols);
    device float* ob = out + (ulong)bBase * uint(rows);
#ifdef KD_GLIMMER_MMA
    KdGlimmerMatrix w = {wCodes, wScales, wGlobalScale};
    kd_glimmer_panel<32, 16, false>(w, w, xb, ob, nullptr, 0,
        rBase - sg * 16u, uint(rows), uint(cols), validB, sLut, sW[0], sW[0], sX, sg, lane, tid);
#else
    if (validB <= 8u) {
        glimmer_mma_b32_k32_2x4_nt_core<1u>(wCodes, wScales, wGlobalScale, xb, ob, rBase, uint(rows), uint(cols), validB, sLut, sW, sX, sg, lane, tid);
    } else if (validB <= 16u) {
        glimmer_mma_b32_k32_2x4_nt_core<2u>(wCodes, wScales, wGlobalScale, xb, ob, rBase, uint(rows), uint(cols), validB, sLut, sW, sX, sg, lane, tid);
    } else if (validB <= 24u) {
        glimmer_mma_b32_k32_2x4_nt_core<3u>(wCodes, wScales, wGlobalScale, xb, ob, rBase, uint(rows), uint(cols), validB, sLut, sW, sX, sg, lane, tid);
    } else {
        glimmer_mma_b32_k32_2x4_nt_core<4u>(wCodes, wScales, wGlobalScale, xb, ob, rBase, uint(rows), uint(cols), validB, sLut, sW, sX, sg, lane, tid);
    }
#endif
}

// Q and KV dimensions must be multiples of 64. 64 rows x 32 tokens/TG (7.0 KiB TG mem -> 4 TGs/core!).
kernel void glimmer_metal_nvfp4_qkv_gate_b64_mma(
    device const uchar* qC           [[buffer(0)]],
    device const uchar* qS           [[buffer(1)]],
    constant float& qScale           [[buffer(2)]],
    device const uchar* kC           [[buffer(3)]],
    device const uchar* kS           [[buffer(4)]],
    constant float& kScale           [[buffer(5)]],
    device const uchar* vC           [[buffer(6)]],
    device const uchar* vS           [[buffer(7)]],
    constant float& vScale           [[buffer(8)]],
    device const uchar* gC           [[buffer(9)]],
    device const uchar* gS           [[buffer(10)]],
    constant float& gScale           [[buffer(11)]],
    device const half* x             [[buffer(12)]],
    device float* outQ               [[buffer(13)]],
    device float* outK               [[buffer(14)]],
    device float* outV               [[buffer(15)]],
    device float* outGate            [[buffer(16)]],
    constant int& qDim               [[buffer(17)]],
    constant int& kvDim              [[buffer(18)]],
    constant int& cols               [[buffer(19)]],
    constant int& B                  [[buffer(20)]],
    constant half2* lut256           [[buffer(21)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint bBase = tg.y * 32u;
    if (bBase >= uint(B)) return;
    uint validB = min(32u, uint(B) - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 32];
    threadgroup half sX[32 * 32];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint qd = uint(qDim), kvd = uint(kvDim), tgRow = tg.x * 64u;
    device const uchar* wC;
    device const uchar* wS;
    float ws;
    device float* dst;
    uint rows, rBase;
    if (tgRow < qd) { wC = qC; wS = qS; ws = qScale; dst = outQ + (ulong)bBase * qd; rows = qd; rBase = tgRow + sg * 16u; }
    else if (tgRow < qd + kvd) { wC = kC; wS = kS; ws = kScale; dst = outK + (ulong)bBase * kvd; rows = kvd; rBase = (tgRow - qd) + sg * 16u; }
    else if (tgRow < qd + 2u * kvd) { wC = vC; wS = vS; ws = vScale; dst = outV + (ulong)bBase * kvd; rows = kvd; rBase = (tgRow - qd - kvd) + sg * 16u; }
    else { wC = gC; wS = gS; ws = gScale; dst = outGate + (ulong)bBase * qd; rows = qd; rBase = (tgRow - qd - 2u * kvd) + sg * 16u; }
    device const half* xb = x + (ulong)bBase * uint(cols);
#ifdef KD_GLIMMER_MMA
    KdGlimmerMatrix w = {wC, wS, ws};
    kd_glimmer_panel<32, 16, false>(w, w, xb, dst, nullptr, 0,
        rBase - sg * 16u, uint(rows), uint(cols), validB, sLut, sW[0], sW[0], sX, sg, lane, tid);
#else
    if (validB <= 8u) {
        glimmer_mma_b32_k32_2x4_nt_core<1u>(wC, wS, ws, xb, dst, rBase, rows, uint(cols), validB, sLut, sW, sX, sg, lane, tid);
    } else if (validB <= 16u) {
        glimmer_mma_b32_k32_2x4_nt_core<2u>(wC, wS, ws, xb, dst, rBase, rows, uint(cols), validB, sLut, sW, sX, sg, lane, tid);
    } else if (validB <= 24u) {
        glimmer_mma_b32_k32_2x4_nt_core<3u>(wC, wS, ws, xb, dst, rBase, rows, uint(cols), validB, sLut, sW, sX, sg, lane, tid);
    } else {
        glimmer_mma_b32_k32_2x4_nt_core<4u>(wC, wS, ws, xb, dst, rBase, rows, uint(cols), validB, sLut, sW, sX, sg, lane, tid);
    }
#endif
}

// Fused online-argmax NVFP4 lm_head for B <= 8 (K=64 sLut[256] + HW transpose, zero B x V logits allocation!).
// Grid: (bArgGrid=1024), Threads/TG: 128. Output layout matches glimmer_metal_argmax_batch_s2.
kernel void glimmer_metal_nvfp4_lmhead_argmax_b8_mma(
    device const uchar* wCodes       [[buffer(0)]],
    device const uchar* wScales      [[buffer(1)]],
    constant float& wGlobalScale     [[buffer(2)]],
    device const half* x             [[buffer(3)]],
    constant int& vocab              [[buffer(4)]],
    constant int& cols               [[buffer(5)]],
    constant int& B                  [[buffer(6)]],
    device float* blockBestVal       [[buffer(7)]],
    device int* blockBestIdx         [[buffer(8)]],
    constant half2* lut256           [[buffer(9)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint ntg                         [[threadgroups_per_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[8 * 64];
    threadgroup float sBestV[4][8];
    threadgroup int sBestI[4][8];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint vu = uint(vocab);
    uint bu = min(uint(B), 8u);
    uint p64 = uint(cols) >> 6;
    uint cs = uint(cols) >> 1;
    uint ss = uint(cols) >> 4;
    uint rLocal = lane >> 2;
    uint gLocal = lane & 3u;
    uint bIdx = tid >> 4;
    uint kb = (tid & 15u) << 2;
    uint stride = ntg * 64u;
    float bv = -1e30f;
    int bi = 0x7fffffff;

    for (uint rowTile = tg * 64u; rowTile < vu; rowTile += stride) {
        uint rBase = rowTile + sg * 16u;
#ifdef KD_GLIMMER_MMA
        KdGlimmerMatrix w = {wCodes, wScales, wGlobalScale};
        kd_glimmer_mma<64, 16, 1, 1, false, true>(w, w, x, nullptr, nullptr, 0,
            rowTile, vu, uint(cols), bu, sLut, sW[0], sW[0], sX, sg, lane, tid);
        threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
#else
        uint gRow0 = min(rBase + rLocal, vu - 1u);
        uint gRow1 = min(rBase + 8u + rLocal, vu - 1u);
        device const uchar* rC0 = wCodes + (ulong)gRow0 * cs;
        device const uchar* rS0 = wScales + (ulong)gRow0 * ss;
        device const uchar* rC1 = wCodes + (ulong)gRow1 * cs;
        device const uchar* rS1 = wScales + (ulong)gRow1 * ss;
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
            half4 xv = (bIdx < bu)
                ? *reinterpret_cast<device const half4*>(x + (ulong)bIdx * uint(cols) + (kBlk << 6) + kb)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&sX[bIdx * 64u + kb]) = xv;
            uint grp = (kBlk << 2) + gLocal;
            glimmer_store_e2m1_16_slut(&sW[sg][rLocal * 64u + (gLocal << 4)],
                                      *reinterpret_cast<device const uint2*>(rC0 + (grp << 3)),
                                      glimmer_decode_ue4m3_h(rS0[grp]), sLut);
            glimmer_store_e2m1_16_slut(&sW[sg][(rLocal + 8u) * 64u + (gLocal << 4)],
                                      *reinterpret_cast<device const uint2*>(rC1 + (grp << 3)),
                                      glimmer_decode_ue4m3_h(rS1[grp]), sLut);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mA0, mA1, mB;
                simdgroup_load(mB, &sX[kk], 64, 0, true);
                simdgroup_load(mA0, &sW[sg][kk], 64);
                simdgroup_load(mA1, &sW[sg][8u * 64u + kk], 64);
                simdgroup_multiply_accumulate(acc0, mA0, mB, acc0);
                simdgroup_multiply_accumulate(acc1, mA1, mB, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
        simdgroup_store(acc0, sO, 8);
        simdgroup_store(acc1, sO + 64u, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
        if (lane < bu) {
            for (uint r = 0u; r < 16u; ++r) {
                uint rr = rBase + r;
                if (rr < vu) {
                    float v = sO[r * 8u + lane] * wGlobalScale;
                    if (v > bv || (v == bv && int(rr) < bi)) {
                        bv = v;
                        bi = int(rr);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < bu) {
        sBestV[sg][lane] = bv;
        sBestI[sg][lane] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < bu) {
#ifdef KD_GLIMMER_VOCAB
        kd_vocab_finish<8>(sBestV[0], sBestI[0], blockBestVal, blockBestIdx, 4, lane, tg, ntg);
#else
        float fv = sBestV[0][lane];
        int fi = sBestI[0][lane];
        for (uint s = 1u; s < 4u; ++s) {
            float rv = sBestV[s][lane];
            int ri = sBestI[s][lane];
            if (rv > fv || (rv == fv && ri < fi)) {
                fv = rv;
                fi = ri;
            }
        }
        ulong outOff = (ulong)lane * ntg + tg;
        blockBestVal[outOff] = fv;
        blockBestIdx[outOff] = fi;
#endif
    }
}

// Gate+up produces 64 intermediate rows x 32 tokens per threadgroup (10.0 KiB TG mem, 2.0 MMAs/load, optional half outH).
kernel void glimmer_metal_nvfp4_gate_up_swiglu_b64_mma(
    device const uchar* gC           [[buffer(0)]],
    device const uchar* gS           [[buffer(1)]],
    constant float& gScale           [[buffer(2)]],
    device const uchar* uC           [[buffer(3)]],
    device const uchar* uS           [[buffer(4)]],
    constant float& uScale           [[buffer(5)]],
    device const half* x             [[buffer(6)]],
    device float* out                [[buffer(7)]],
    constant int& inter              [[buffer(8)]],
    constant int& cols               [[buffer(9)]],
    constant int& B                  [[buffer(10)]],
    constant half2* lut256           [[buffer(11)]],
    device half* outH                [[buffer(12)]],
    constant int& writeH             [[buffer(13)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    (void)lut256;
    uint bBase = tg.y * 32u;
    if (bBase >= uint(B)) return;
    uint validB = min(32u, uint(B) - bBase);
    threadgroup half sWG[4][16 * 32];
    threadgroup half sWU[4][16 * 32];
    threadgroup half sX[32 * 32];
    uint iu = uint(inter);
    device const half* xb = x + (ulong)bBase * uint(cols);
    device float* ob = out + (ulong)bBase * iu;
    device half* ohb = outH + (ulong)bBase * iu;
    uint rBase = tg.x * 64u + sg * 16u;
#ifdef KD_GLIMMER_MMA
    threadgroup half2 sLut[256];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    KdGlimmerMatrix g = {gC, gS, gScale}, u = {uC, uS, uScale};
    kd_glimmer_panel<32, 16, true>(g, u, xb, ob, ohb, writeH,
        tg.x * 64u, uint(inter), uint(cols), validB, sLut, sWG[0], sWU[0], sX, sg, lane, tid);
#else
    if (validB <= 8u) {
        glimmer_mma_swiglu_b32_k32_core<1u>(gC, gS, gScale, uC, uS, uScale, xb, ob, ohb, writeH, iu, uint(cols), validB, rBase, sWG, sWU, sX, sg, lane, tid);
    } else if (validB <= 16u) {
        glimmer_mma_swiglu_b32_k32_core<2u>(gC, gS, gScale, uC, uS, uScale, xb, ob, ohb, writeH, iu, uint(cols), validB, rBase, sWG, sWU, sX, sg, lane, tid);
    } else if (validB <= 24u) {
        glimmer_mma_swiglu_b32_k32_core<3u>(gC, gS, gScale, uC, uS, uScale, xb, ob, ohb, writeH, iu, uint(cols), validB, rBase, sWG, sWU, sX, sg, lane, tid);
    } else {
        glimmer_mma_swiglu_b32_k32_core<4u>(gC, gS, gScale, uC, uS, uScale, xb, ob, ohb, writeH, iu, uint(cols), validB, rBase, sWG, sWU, sX, sg, lane, tid);
    }
#endif
}

template <uint ACTIVE_BT, bool USE_SLUT>
inline void glimmer_mma_swiglu_b32_k32_1x4_core(
    device const uchar* gC, device const uchar* gS, float gScale,
    device const uchar* uC, device const uchar* uS, float uScale,
    device const half* x, device float* out, device half* outH, int writeH,
    uint iu, uint cols, uint validB, uint rBase,
    threadgroup const half2* sLut,
    threadgroup half (*sWG)[8 * 32],
    threadgroup half (*sWU)[8 * 32],
    threadgroup half* sX,
    uint sg, uint lane, uint tid
) {
    uint p32 = cols >> 5, cs = cols >> 1, ss = cols >> 4;
    simdgroup_float8x8 accG[ACTIVE_BT], accU[ACTIVE_BT];
    for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
        accG[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        accU[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint rLocal = lane >> 2, gLocal = lane & 1u;
    bool activeW = ((lane & 2u) == 0u);
    uint gRow = min(rBase + rLocal, iu - 1u);
    device const uchar* grC = gC + (ulong)gRow * cs; device const uchar* grS = gS + (ulong)gRow * ss;
    device const uchar* urC = uC + (ulong)gRow * cs; device const uchar* urS = uS + (ulong)gRow * ss;
    uint maxTok = ACTIVE_BT * 8u;
    for (uint kBlk = 0u; kBlk < p32; ++kBlk) {
        uint kBase = kBlk << 5;
        for (uint q = tid; q < maxTok * 8u; q += 128u) {
            uint tok = q >> 3;
            uint k4 = (q & 7u) << 2;
            half4 xv = (tok < validB)
                ? *reinterpret_cast<device const half4*>(x + (ulong)tok * cols + kBase + k4)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&sX[tok * 32u + k4]) = xv;
        }
        if (activeW) {
            uint grp = (kBlk << 1) + gLocal;
            if (USE_SLUT) {
                glimmer_store_e2m1_16_slut(&sWG[sg][rLocal * 32u + (gLocal << 4)],
                                          *reinterpret_cast<device const uint2*>(grC + (grp << 3)),
                                          glimmer_decode_ue4m3_h(grS[grp]), sLut);
                glimmer_store_e2m1_16_slut(&sWU[sg][rLocal * 32u + (gLocal << 4)],
                                          *reinterpret_cast<device const uint2*>(urC + (grp << 3)),
                                          glimmer_decode_ue4m3_h(urS[grp]), sLut);
            } else {
                glimmer_store_e2m1_16_alu(&sWG[sg][rLocal * 32u + (gLocal << 4)],
                                          *reinterpret_cast<device const uint2*>(grC + (grp << 3)),
                                          glimmer_decode_ue4m3_h(grS[grp]));
                glimmer_store_e2m1_16_alu(&sWU[sg][rLocal * 32u + (gLocal << 4)],
                                          *reinterpret_cast<device const uint2*>(urC + (grp << 3)),
                                          glimmer_decode_ue4m3_h(urS[grp]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mG, mU;
            simdgroup_load(mG, &sWG[sg][kk], 32);
            simdgroup_load(mU, &sWU[sg][kk], 32);
            for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
                simdgroup_half8x8 mB;
                simdgroup_load(mB, &sX[bi * 8u * 32u + kk], 32, 0, true);
                simdgroup_multiply_accumulate(accG[bi], mG, mB, accG[bi]);
                simdgroup_multiply_accumulate(accU[bi], mU, mB, accU[bi]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sOG = reinterpret_cast<threadgroup float*>(&sWG[sg][0]);
    threadgroup float* sOU = reinterpret_cast<threadgroup float*>(&sWU[sg][0]);
    for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
        simdgroup_store(accG[bi], sOG, 8);
        simdgroup_store(accU[bi], sOU, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 64u; i += 32u) {
            uint rr = rBase + (i >> 3), bb = bi * 8u + (i & 7u);
            if (rr < iu && bb < validB) {
                float gv = sOG[i] * gScale, uv = sOU[i] * uScale;
                float o = (gv / (1.0f + exp(-gv))) * uv;
                ulong idx = (ulong)bb * iu + rr;
                out[idx] = o;
                if (writeH != 0) outH[idx] = half(o);
            }
        }
        if (bi + 1u < ACTIVE_BT) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint ACTIVE_BT1, bool USE_SLUT>
inline void glimmer_mma_swiglu_b64_k32_1x8_core(
    device const uchar* gC, device const uchar* gS, float gScale,
    device const uchar* uC, device const uchar* uS, float uScale,
    device const half* x, device float* out, device half* outH, int writeH,
    uint iu, uint cols, uint validB, uint rBase,
    threadgroup const half2* sLut,
    threadgroup half (*sWG)[8 * 32],
    threadgroup half (*sWU)[8 * 32],
    threadgroup half* sX,
    uint sg, uint lane, uint tid
) {
    uint p32 = cols >> 5, cs = cols >> 1, ss = cols >> 4;
    simdgroup_float8x8 accGA[4], accUA[4], accGB[ACTIVE_BT1], accUB[ACTIVE_BT1];
    for (uint bi = 0u; bi < 4u; ++bi) {
        accGA[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        accUA[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint bi = 0u; bi < ACTIVE_BT1; ++bi) {
        accGB[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        accUB[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint rLocal = lane >> 2, gLocal = lane & 1u;
    bool activeW = ((lane & 2u) == 0u);
    uint gRow = min(rBase + rLocal, iu - 1u);
    device const uchar* grC = gC + (ulong)gRow * cs; device const uchar* grS = gS + (ulong)gRow * ss;
    device const uchar* urC = uC + (ulong)gRow * cs; device const uchar* urS = uS + (ulong)gRow * ss;
    uint xTok = tid >> 3, xK4 = (tid & 7u) << 2;
    uint maxTok = 32u + ACTIVE_BT1 * 8u;
    for (uint kBlk = 0u; kBlk < p32; ++kBlk) {
        uint kBase = kBlk << 5;
        *reinterpret_cast<threadgroup half4*>(&sX[xTok * 32u + xK4]) =
            *reinterpret_cast<device const half4*>(x + (ulong)xTok * cols + kBase + xK4);
        uint tok1 = xTok + 16u;
        *reinterpret_cast<threadgroup half4*>(&sX[tok1 * 32u + xK4]) =
            *reinterpret_cast<device const half4*>(x + (ulong)tok1 * cols + kBase + xK4);
        uint tok2 = xTok + 32u;
        if (tok2 < maxTok) {
            half4 xv2 = (tok2 < validB)
                ? *reinterpret_cast<device const half4*>(x + (ulong)tok2 * cols + kBase + xK4)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&sX[tok2 * 32u + xK4]) = xv2;
        }
        uint tok3 = xTok + 48u;
        if (tok3 < maxTok) {
            half4 xv3 = (tok3 < validB)
                ? *reinterpret_cast<device const half4*>(x + (ulong)tok3 * cols + kBase + xK4)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&sX[tok3 * 32u + xK4]) = xv3;
        }
        if (activeW) {
            uint grp = (kBlk << 1) + gLocal;
            if (USE_SLUT) {
                glimmer_store_e2m1_16_slut(&sWG[sg][rLocal * 32u + (gLocal << 4)],
                                          *reinterpret_cast<device const uint2*>(grC + (grp << 3)),
                                          glimmer_decode_ue4m3_h(grS[grp]), sLut);
                glimmer_store_e2m1_16_slut(&sWU[sg][rLocal * 32u + (gLocal << 4)],
                                          *reinterpret_cast<device const uint2*>(urC + (grp << 3)),
                                          glimmer_decode_ue4m3_h(urS[grp]), sLut);
            } else {
                glimmer_store_e2m1_16_alu(&sWG[sg][rLocal * 32u + (gLocal << 4)],
                                          *reinterpret_cast<device const uint2*>(grC + (grp << 3)),
                                          glimmer_decode_ue4m3_h(grS[grp]));
                glimmer_store_e2m1_16_alu(&sWU[sg][rLocal * 32u + (gLocal << 4)],
                                          *reinterpret_cast<device const uint2*>(urC + (grp << 3)),
                                          glimmer_decode_ue4m3_h(urS[grp]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mG, mU, mB0, mB1, mB2, mB3;
            simdgroup_load(mG, &sWG[sg][kk], 32);
            simdgroup_load(mU, &sWU[sg][kk], 32);
            simdgroup_load(mB0, &sX[0u * 8u * 32u + kk], 32, 0, true);
            simdgroup_load(mB1, &sX[1u * 8u * 32u + kk], 32, 0, true);
            simdgroup_load(mB2, &sX[2u * 8u * 32u + kk], 32, 0, true);
            simdgroup_load(mB3, &sX[3u * 8u * 32u + kk], 32, 0, true);
            simdgroup_multiply_accumulate(accGA[0], mG, mB0, accGA[0]);
            simdgroup_multiply_accumulate(accUA[0], mU, mB0, accUA[0]);
            simdgroup_multiply_accumulate(accGA[1], mG, mB1, accGA[1]);
            simdgroup_multiply_accumulate(accUA[1], mU, mB1, accUA[1]);
            simdgroup_multiply_accumulate(accGA[2], mG, mB2, accGA[2]);
            simdgroup_multiply_accumulate(accUA[2], mU, mB2, accUA[2]);
            simdgroup_multiply_accumulate(accGA[3], mG, mB3, accGA[3]);
            simdgroup_multiply_accumulate(accUA[3], mU, mB3, accUA[3]);
            for (uint bi = 0u; bi < ACTIVE_BT1; ++bi) {
                simdgroup_half8x8 mBt;
                simdgroup_load(mBt, &sX[(4u + bi) * 8u * 32u + kk], 32, 0, true);
                simdgroup_multiply_accumulate(accGB[bi], mG, mBt, accGB[bi]);
                simdgroup_multiply_accumulate(accUB[bi], mU, mBt, accUB[bi]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sOG = reinterpret_cast<threadgroup float*>(&sWG[sg][0]);
    threadgroup float* sOU = reinterpret_cast<threadgroup float*>(&sWU[sg][0]);
    for (uint bi = 0u; bi < 4u; ++bi) {
        simdgroup_store(accGA[bi], sOG, 8);
        simdgroup_store(accUA[bi], sOU, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 64u; i += 32u) {
            uint rr = rBase + (i >> 3), bb = bi * 8u + (i & 7u);
            if (rr < iu && bb < validB) {
                float gv = sOG[i] * gScale, uv = sOU[i] * uScale;
                float o = (gv / (1.0f + exp(-gv))) * uv;
                ulong idx = (ulong)bb * iu + rr;
                out[idx] = o;
                if (writeH != 0) outH[idx] = half(o);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint bi = 0u; bi < ACTIVE_BT1; ++bi) {
        simdgroup_store(accGB[bi], sOG, 8);
        simdgroup_store(accUB[bi], sOU, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 64u; i += 32u) {
            uint rr = rBase + (i >> 3), bb = 32u + bi * 8u + (i & 7u);
            if (rr < iu && bb < validB) {
                float gv = sOG[i] * gScale, uv = sOU[i] * uScale;
                float o = (gv / (1.0f + exp(-gv))) * uv;
                ulong idx = (ulong)bb * iu + rr;
                out[idx] = o;
                if (writeH != 0) outH[idx] = half(o);
            }
        }
        if (bi + 1u < ACTIVE_BT1) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <bool USE_SLUT>
inline void glimmer_mma_swiglu_32x64_dispatch(
    device const uchar* gC, device const uchar* gS, float gScale,
    device const uchar* uC, device const uchar* uS, float uScale,
    device const half* x, device float* out, device half* outH, int writeH,
    uint iu, uint cols, uint validB, uint rBase,
    threadgroup const half2* sLut,
    threadgroup half (*sWG)[8 * 32],
    threadgroup half (*sWU)[8 * 32],
    threadgroup half* sX,
    uint sg, uint lane, uint tid
) {
    if (validB <= 8u) {
        glimmer_mma_swiglu_b32_k32_1x4_core<1u, USE_SLUT>(gC, gS, gScale, uC, uS, uScale, x, out, outH, writeH, iu, cols, validB, rBase, sLut, sWG, sWU, sX, sg, lane, tid);
    } else if (validB <= 16u) {
        glimmer_mma_swiglu_b32_k32_1x4_core<2u, USE_SLUT>(gC, gS, gScale, uC, uS, uScale, x, out, outH, writeH, iu, cols, validB, rBase, sLut, sWG, sWU, sX, sg, lane, tid);
    } else if (validB <= 24u) {
        glimmer_mma_swiglu_b32_k32_1x4_core<3u, USE_SLUT>(gC, gS, gScale, uC, uS, uScale, x, out, outH, writeH, iu, cols, validB, rBase, sLut, sWG, sWU, sX, sg, lane, tid);
    } else if (validB <= 32u) {
        glimmer_mma_swiglu_b32_k32_1x4_core<4u, USE_SLUT>(gC, gS, gScale, uC, uS, uScale, x, out, outH, writeH, iu, cols, validB, rBase, sLut, sWG, sWU, sX, sg, lane, tid);
    } else if (validB <= 40u) {
        glimmer_mma_swiglu_b64_k32_1x8_core<1u, USE_SLUT>(gC, gS, gScale, uC, uS, uScale, x, out, outH, writeH, iu, cols, validB, rBase, sLut, sWG, sWU, sX, sg, lane, tid);
    } else if (validB <= 48u) {
        glimmer_mma_swiglu_b64_k32_1x8_core<2u, USE_SLUT>(gC, gS, gScale, uC, uS, uScale, x, out, outH, writeH, iu, cols, validB, rBase, sLut, sWG, sWU, sX, sg, lane, tid);
    } else if (validB <= 56u) {
        glimmer_mma_swiglu_b64_k32_1x8_core<3u, USE_SLUT>(gC, gS, gScale, uC, uS, uScale, x, out, outH, writeH, iu, cols, validB, rBase, sLut, sWG, sWU, sX, sg, lane, tid);
    } else {
        glimmer_mma_swiglu_b64_k32_1x8_core<4u, USE_SLUT>(gC, gS, gScale, uC, uS, uScale, x, out, outH, writeH, iu, cols, validB, rBase, sLut, sWG, sWU, sX, sg, lane, tid);
    }
}

kernel void glimmer_metal_nvfp4_gate_up_swiglu_b128_32x64_slut(
    device const uchar* gC           [[buffer(0)]],
    device const uchar* gS           [[buffer(1)]],
    constant float& gScale           [[buffer(2)]],
    device const uchar* uC           [[buffer(3)]],
    device const uchar* uS           [[buffer(4)]],
    constant float& uScale           [[buffer(5)]],
    device const half* x             [[buffer(6)]],
    device float* out                [[buffer(7)]],
    constant int& inter              [[buffer(8)]],
    constant int& cols               [[buffer(9)]],
    constant int& B                  [[buffer(10)]],
    constant half2* lut256           [[buffer(11)]],
    device half* outH                [[buffer(12)]],
    constant int& writeH             [[buffer(13)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint bBase = tg.y * 64u;
    if (bBase >= uint(B)) return;
    uint validB = min(64u, uint(B) - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sWG[4][8 * 32];
    threadgroup half sWU[4][8 * 32];
    threadgroup half sX[64 * 32];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint iu = uint(inter);
    device const half* xb = x + (ulong)bBase * uint(cols);
    device float* ob = out + (ulong)bBase * iu;
    device half* ohb = outH + (ulong)bBase * iu;
    uint rBase = tg.x * 32u + sg * 8u;
#ifdef KD_GLIMMER_MMA
    KdGlimmerMatrix g = {gC, gS, gScale}, u = {uC, uS, uScale};
    kd_glimmer_panel<32, 8, true>(g, u, xb, ob, ohb, writeH,
        tg.x * 32u, uint(inter), uint(cols), validB, sLut, sWG[0], sWU[0], sX, sg, lane, tid);
#else
    glimmer_mma_swiglu_32x64_dispatch<true>(gC, gS, gScale, uC, uS, uScale, xb, ob, ohb, writeH, iu, uint(cols), validB, rBase, sLut, sWG, sWU, sX, sg, lane, tid);
#endif
}

// 35–36) Wave 5 Metal 4 NVFP4 prefill kernels:
//   - glimmer_mma_b32_k64_2x4_u4_core: 64x32 K=64, 4 SGs (128 thr), uint4 16B coalesced weight loads,
//     ushort dual-scale loads, hoisted global loads, unrolled interleaved MMA (FP32 acc, 13.0 KiB TG mem).
//   - glimmer_mma_b64_k64_4x2_nt_core: 64x64 K=64, 8 SGs (256 thr), shared sW[64*64]/sX[64*64],
//     halves weight reloads vs 64x32 and halves TG barriers vs K=32 (FP32 acc, 17.0 KiB TG mem).
//   - glimmer_mma_swiglu_32x64_k64_4x2_core: 32x64 K=64, 8 SGs (256 thr), shared sWG/sWU/sX,
//     8 FP32 acc/SG, 100% lane util for weight loads, halves TG barriers vs K=32 (17.0 KiB TG mem).
inline void glimmer_store_e2m1_32_slut(threadgroup half* dst, uint4 pk, half sc0, half sc1, threadgroup const half2* sLut) {
    glimmer_store_e2m1_16_slut(dst, pk.xy, sc0, sLut);
    glimmer_store_e2m1_16_slut(dst + 16u, pk.zw, sc1, sLut);
}

inline void glimmer_mma_b32_k64_2x4_u4_core(
    device const uchar* wCodes,
    device const uchar* wScales,
    float wGlobalScale,
    device const half* x,
    device float* out,
    uint rBase,
    uint rows,
    uint cols,
    uint validB,
    threadgroup const half2* sLut,
    threadgroup half (*sW)[16 * 64],
    threadgroup half* sX,
    uint sg, uint lane, uint tid
) {
    uint p64 = cols >> 6;
    uint cs = cols >> 1;
    uint ss = cols >> 4;
    simdgroup_float8x8 acc0[4], acc1[4];
    for (uint bi = 0u; bi < 4u; ++bi) {
        acc0[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint rLocal = lane >> 1;
    uint gHalf = lane & 1u;
    uint gRow0 = min(rBase + rLocal, rows - 1u);
    device const uchar* rC0 = wCodes + (ulong)gRow0 * cs;
    device const uchar* rS0 = wScales + (ulong)gRow0 * ss;
    uint xTok = tid >> 4;
    uint xK4 = (tid & 15u) << 2;
    for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
        uint kBase = kBlk << 6;
        uint t0 = xTok, t1 = xTok + 8u, t2 = xTok + 16u, t3 = xTok + 24u;
        half4 xv0 = (t0 < validB) ? *reinterpret_cast<device const half4*>(x + (ulong)t0 * cols + kBase + xK4) : half4(0.0h);
        half4 xv1 = (t1 < validB) ? *reinterpret_cast<device const half4*>(x + (ulong)t1 * cols + kBase + xK4) : half4(0.0h);
        half4 xv2 = (t2 < validB) ? *reinterpret_cast<device const half4*>(x + (ulong)t2 * cols + kBase + xK4) : half4(0.0h);
        half4 xv3 = (t3 < validB) ? *reinterpret_cast<device const half4*>(x + (ulong)t3 * cols + kBase + xK4) : half4(0.0h);
        uint grp = (kBlk << 2) + (gHalf << 1);
        uint4 pk = *reinterpret_cast<device const uint4*>(rC0 + (grp << 3));
        ushort sc2 = *reinterpret_cast<device const ushort*>(rS0 + grp);
        *reinterpret_cast<threadgroup half4*>(&sX[t0 * 64u + xK4]) = xv0;
        *reinterpret_cast<threadgroup half4*>(&sX[t1 * 64u + xK4]) = xv1;
        *reinterpret_cast<threadgroup half4*>(&sX[t2 * 64u + xK4]) = xv2;
        *reinterpret_cast<threadgroup half4*>(&sX[t3 * 64u + xK4]) = xv3;
        glimmer_store_e2m1_32_slut(&sW[sg][rLocal * 64u + (gHalf << 5)],
                                   pk,
                                   glimmer_decode_ue4m3_h(uchar(sc2 & 0xffu)),
                                   glimmer_decode_ue4m3_h(uchar(sc2 >> 8)),
                                   sLut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB0, mB1, mB2, mB3;
            simdgroup_load(mA0, &sW[sg][kk], 64);
            simdgroup_load(mB0, &sX[0u * 8u * 64u + kk], 64, 0, true);
            simdgroup_load(mB1, &sX[1u * 8u * 64u + kk], 64, 0, true);
            simdgroup_load(mA1, &sW[sg][8u * 64u + kk], 64);
            simdgroup_load(mB2, &sX[2u * 8u * 64u + kk], 64, 0, true);
            simdgroup_load(mB3, &sX[3u * 8u * 64u + kk], 64, 0, true);
            simdgroup_multiply_accumulate(acc0[0], mA0, mB0, acc0[0]);
            simdgroup_multiply_accumulate(acc0[1], mA0, mB1, acc0[1]);
            simdgroup_multiply_accumulate(acc0[2], mA0, mB2, acc0[2]);
            simdgroup_multiply_accumulate(acc0[3], mA0, mB3, acc0[3]);
            simdgroup_multiply_accumulate(acc1[0], mA1, mB0, acc1[0]);
            simdgroup_multiply_accumulate(acc1[1], mA1, mB1, acc1[1]);
            simdgroup_multiply_accumulate(acc1[2], mA1, mB2, acc1[2]);
            simdgroup_multiply_accumulate(acc1[3], mA1, mB3, acc1[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    for (uint bi = 0u; bi < 4u; ++bi) {
        simdgroup_store(acc0[bi], sO, 8);
        simdgroup_store(acc1[bi], sO + 64u, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 128u; i += 32u) {
            uint rr = rBase + (i >> 3);
            uint bb = bi * 8u + (i & 7u);
            if (rr < rows && bb < validB) out[(ulong)bb * rows + rr] = sO[i] * wGlobalScale;
        }
        if (bi + 1u < 4u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void glimmer_mma_b64_k64_4x2_nt_core(
    device const uchar* wCodes,
    device const uchar* wScales,
    float wGlobalScale,
    device const half* x,
    device float* out,
    uint rTg,
    uint rows,
    uint cols,
    uint validB,
    threadgroup const half2* sLut,
    threadgroup half* sW,
    threadgroup half* sX,
    uint sg, uint lane, uint tid
) {
    uint sgM = sg >> 1;
    uint sgN = sg & 1u;
    uint rBase = rTg + sgM * 16u;
    uint bBase = sgN * 32u;
    uint p64 = cols >> 6;
    uint cs = cols >> 1;
    uint ss = cols >> 4;
    simdgroup_float8x8 acc0[4], acc1[4];
    for (uint bi = 0u; bi < 4u; ++bi) {
        acc0[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint wRow = tid >> 2;
    uint gLocal = tid & 3u;
    uint gRow = min(rTg + wRow, rows - 1u);
    device const uchar* rC0 = wCodes + (ulong)gRow * cs;
    device const uchar* rS0 = wScales + (ulong)gRow * ss;
    uint xTok = tid >> 4;
    uint xK4 = (tid & 15u) << 2;
    for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
        uint kBase = kBlk << 6;
        uint t0 = xTok, t1 = xTok + 16u, t2 = xTok + 32u, t3 = xTok + 48u;
        half4 xv0 = (t0 < validB) ? *reinterpret_cast<device const half4*>(x + (ulong)t0 * cols + kBase + xK4) : half4(0.0h);
        half4 xv1 = (t1 < validB) ? *reinterpret_cast<device const half4*>(x + (ulong)t1 * cols + kBase + xK4) : half4(0.0h);
        half4 xv2 = (t2 < validB) ? *reinterpret_cast<device const half4*>(x + (ulong)t2 * cols + kBase + xK4) : half4(0.0h);
        half4 xv3 = (t3 < validB) ? *reinterpret_cast<device const half4*>(x + (ulong)t3 * cols + kBase + xK4) : half4(0.0h);
        uint grp = (kBlk << 2) + gLocal;
        uint2 pk = *reinterpret_cast<device const uint2*>(rC0 + (grp << 3));
        half sc = glimmer_decode_ue4m3_h(rS0[grp]);
        *reinterpret_cast<threadgroup half4*>(&sX[t0 * 64u + xK4]) = xv0;
        *reinterpret_cast<threadgroup half4*>(&sX[t1 * 64u + xK4]) = xv1;
        *reinterpret_cast<threadgroup half4*>(&sX[t2 * 64u + xK4]) = xv2;
        *reinterpret_cast<threadgroup half4*>(&sX[t3 * 64u + xK4]) = xv3;
        glimmer_store_e2m1_16_slut(&sW[wRow * 64u + (gLocal << 4)], pk, sc, sLut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB0, mB1, mB2, mB3;
            simdgroup_load(mA0, &sW[(sgM * 16u) * 64u + kk], 64);
            simdgroup_load(mB0, &sX[(bBase + 0u) * 64u + kk], 64, 0, true);
            simdgroup_load(mB1, &sX[(bBase + 8u) * 64u + kk], 64, 0, true);
            simdgroup_load(mA1, &sW[(sgM * 16u + 8u) * 64u + kk], 64);
            simdgroup_load(mB2, &sX[(bBase + 16u) * 64u + kk], 64, 0, true);
            simdgroup_load(mB3, &sX[(bBase + 24u) * 64u + kk], 64, 0, true);
            simdgroup_multiply_accumulate(acc0[0], mA0, mB0, acc0[0]);
            simdgroup_multiply_accumulate(acc0[1], mA0, mB1, acc0[1]);
            simdgroup_multiply_accumulate(acc0[2], mA0, mB2, acc0[2]);
            simdgroup_multiply_accumulate(acc0[3], mA0, mB3, acc0[3]);
            simdgroup_multiply_accumulate(acc1[0], mA1, mB0, acc1[0]);
            simdgroup_multiply_accumulate(acc1[1], mA1, mB1, acc1[1]);
            simdgroup_multiply_accumulate(acc1[2], mA1, mB2, acc1[2]);
            simdgroup_multiply_accumulate(acc1[3], mA1, mB3, acc1[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(sW) + sg * 128u;
    for (uint bi = 0u; bi < 4u; ++bi) {
        simdgroup_store(acc0[bi], sO, 8);
        simdgroup_store(acc1[bi], sO + 64u, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 128u; i += 32u) {
            uint rr = rBase + (i >> 3);
            uint bb = bBase + bi * 8u + (i & 7u);
            if (rr < rows && bb < validB) out[(ulong)bb * rows + rr] = sO[i] * wGlobalScale;
        }
        if (bi + 1u < 4u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void glimmer_metal_nvfp4_gemm_b64_k64_mma(
    device const uchar* wCodes       [[buffer(0)]],
    device const uchar* wScales      [[buffer(1)]],
    constant float& wGlobalScale     [[buffer(2)]],
    device const half* x             [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& rows               [[buffer(5)]],
    constant int& cols               [[buffer(6)]],
    constant int& B                  [[buffer(7)]],
    constant half2* lut256           [[buffer(8)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint bBase = tg.y * 32u;
    if (bBase >= uint(B)) return;
    uint validB = min(32u, uint(B) - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[32 * 64];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rBase = tg.x * 64u + sg * 16u;
    device const half* xb = x + (ulong)bBase * uint(cols);
    device float* ob = out + (ulong)bBase * uint(rows);
#ifdef KD_GLIMMER_MMA
    KdGlimmerMatrix w = {wCodes, wScales, wGlobalScale};
    kd_glimmer_panel<64, 16, false>(w, w, xb, ob, nullptr, 0,
        rBase - sg * 16u, uint(rows), uint(cols), validB, sLut, sW[0], sW[0], sX, sg, lane, tid);
#else
    glimmer_mma_b32_k64_2x4_u4_core(wCodes, wScales, wGlobalScale, xb, ob, rBase, uint(rows), uint(cols), validB, sLut, sW, sX, sg, lane, tid);
#endif
}

kernel void glimmer_metal_nvfp4_qkv_gate_b64_k64_mma(
    device const uchar* qC           [[buffer(0)]],
    device const uchar* qS           [[buffer(1)]],
    constant float& qScale           [[buffer(2)]],
    device const uchar* kC           [[buffer(3)]],
    device const uchar* kS           [[buffer(4)]],
    constant float& kScale           [[buffer(5)]],
    device const uchar* vC           [[buffer(6)]],
    device const uchar* vS           [[buffer(7)]],
    constant float& vScale           [[buffer(8)]],
    device const uchar* gC           [[buffer(9)]],
    device const uchar* gS           [[buffer(10)]],
    constant float& gScale           [[buffer(11)]],
    device const half* x             [[buffer(12)]],
    device float* outQ               [[buffer(13)]],
    device float* outK               [[buffer(14)]],
    device float* outV               [[buffer(15)]],
    device float* outGate            [[buffer(16)]],
    constant int& qDim               [[buffer(17)]],
    constant int& kvDim              [[buffer(18)]],
    constant int& cols               [[buffer(19)]],
    constant int& B                  [[buffer(20)]],
    constant half2* lut256           [[buffer(21)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint bBase = tg.y * 32u;
    if (bBase >= uint(B)) return;
    uint validB = min(32u, uint(B) - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[32 * 64];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint qd = uint(qDim), kvd = uint(kvDim), tgRow = tg.x * 64u;
    device const uchar* wC;
    device const uchar* wS;
    float ws;
    device float* dst;
    uint rows, rBase;
    if (tgRow < qd) { wC = qC; wS = qS; ws = qScale; dst = outQ + (ulong)bBase * qd; rows = qd; rBase = tgRow + sg * 16u; }
    else if (tgRow < qd + kvd) { wC = kC; wS = kS; ws = kScale; dst = outK + (ulong)bBase * kvd; rows = kvd; rBase = (tgRow - qd) + sg * 16u; }
    else if (tgRow < qd + 2u * kvd) { wC = vC; wS = vS; ws = vScale; dst = outV + (ulong)bBase * kvd; rows = kvd; rBase = (tgRow - qd - kvd) + sg * 16u; }
    else { wC = gC; wS = gS; ws = gScale; dst = outGate + (ulong)bBase * qd; rows = qd; rBase = (tgRow - qd - 2u * kvd) + sg * 16u; }
    device const half* xb = x + (ulong)bBase * uint(cols);
#ifdef KD_GLIMMER_MMA
    KdGlimmerMatrix w = {wC, wS, ws};
    kd_glimmer_panel<64, 16, false>(w, w, xb, dst, nullptr, 0,
        rBase - sg * 16u, uint(rows), uint(cols), validB, sLut, sW[0], sW[0], sX, sg, lane, tid);
#else
    glimmer_mma_b32_k64_2x4_u4_core(wC, wS, ws, xb, dst, rBase, rows, uint(cols), validB, sLut, sW, sX, sg, lane, tid);
#endif
}

kernel void glimmer_metal_nvfp4_gemm_b64_64x64_k64_mma(
    device const uchar* wCodes       [[buffer(0)]],
    device const uchar* wScales      [[buffer(1)]],
    constant float& wGlobalScale     [[buffer(2)]],
    device const half* x             [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& rows               [[buffer(5)]],
    constant int& cols               [[buffer(6)]],
    constant int& B                  [[buffer(7)]],
    constant half2* lut256           [[buffer(8)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint bBase = tg.y * 64u;
    if (bBase >= uint(B)) return;
    uint validB = min(64u, uint(B) - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sW[64 * 64];
    threadgroup half sX[64 * 64];
    sLut[tid] = lut256[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half* xb = x + (ulong)bBase * uint(cols);
    device float* ob = out + (ulong)bBase * uint(rows);
#ifdef KD_GLIMMER_MMA
    KdGlimmerMatrix w = {wCodes, wScales, wGlobalScale};
    kd_glimmer_mma<64, 16, 4, 2, false, false>(w, w, xb, ob, nullptr, 0,
        tg.x * 64u, uint(rows), uint(cols), validB, sLut, sW, sW, sX, sg, lane, tid);
#else
    glimmer_mma_b64_k64_4x2_nt_core(wCodes, wScales, wGlobalScale, xb, ob, tg.x * 64u, uint(rows), uint(cols), validB, sLut, sW, sX, sg, lane, tid);
#endif
}

kernel void glimmer_metal_nvfp4_qkv_gate_b64_64x64_k64_mma(
    device const uchar* qC           [[buffer(0)]],
    device const uchar* qS           [[buffer(1)]],
    constant float& qScale           [[buffer(2)]],
    device const uchar* kC           [[buffer(3)]],
    device const uchar* kS           [[buffer(4)]],
    constant float& kScale           [[buffer(5)]],
    device const uchar* vC           [[buffer(6)]],
    device const uchar* vS           [[buffer(7)]],
    constant float& vScale           [[buffer(8)]],
    device const uchar* gC           [[buffer(9)]],
    device const uchar* gS           [[buffer(10)]],
    constant float& gScale           [[buffer(11)]],
    device const half* x             [[buffer(12)]],
    device float* outQ               [[buffer(13)]],
    device float* outK               [[buffer(14)]],
    device float* outV               [[buffer(15)]],
    device float* outGate            [[buffer(16)]],
    constant int& qDim               [[buffer(17)]],
    constant int& kvDim              [[buffer(18)]],
    constant int& cols               [[buffer(19)]],
    constant int& B                  [[buffer(20)]],
    constant half2* lut256           [[buffer(21)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint bBase = tg.y * 64u;
    if (bBase >= uint(B)) return;
    uint validB = min(64u, uint(B) - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sW[64 * 64];
    threadgroup half sX[64 * 64];
    sLut[tid] = lut256[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint qd = uint(qDim), kvd = uint(kvDim), tgRow = tg.x * 64u;
    device const uchar* wC;
    device const uchar* wS;
    float ws;
    device float* dst;
    uint rows, rTg;
    if (tgRow < qd) { wC = qC; wS = qS; ws = qScale; dst = outQ + (ulong)bBase * qd; rows = qd; rTg = tgRow; }
    else if (tgRow < qd + kvd) { wC = kC; wS = kS; ws = kScale; dst = outK + (ulong)bBase * kvd; rows = kvd; rTg = tgRow - qd; }
    else if (tgRow < qd + 2u * kvd) { wC = vC; wS = vS; ws = vScale; dst = outV + (ulong)bBase * kvd; rows = kvd; rTg = tgRow - qd - kvd; }
    else { wC = gC; wS = gS; ws = gScale; dst = outGate + (ulong)bBase * qd; rows = qd; rTg = tgRow - qd - 2u * kvd; }
    device const half* xb = x + (ulong)bBase * uint(cols);
#ifdef KD_GLIMMER_MMA
    KdGlimmerMatrix w = {wC, wS, ws};
    kd_glimmer_mma<64, 16, 4, 2, false, false>(w, w, xb, dst, nullptr, 0,
        rTg, uint(rows), uint(cols), validB, sLut, sW, sW, sX, sg, lane, tid);
#else
    glimmer_mma_b64_k64_4x2_nt_core(wC, wS, ws, xb, dst, rTg, rows, uint(cols), validB, sLut, sW, sX, sg, lane, tid);
#endif
}

kernel void glimmer_metal_nvfp4_gate_up_swiglu_b128_32x64_k64_mma(
    device const uchar* gC           [[buffer(0)]],
    device const uchar* gS           [[buffer(1)]],
    constant float& gScale           [[buffer(2)]],
    device const uchar* uC           [[buffer(3)]],
    device const uchar* uS           [[buffer(4)]],
    constant float& uScale           [[buffer(5)]],
    device const half* x             [[buffer(6)]],
    device float* out                [[buffer(7)]],
    constant int& inter              [[buffer(8)]],
    constant int& cols               [[buffer(9)]],
    constant int& B                  [[buffer(10)]],
    constant half2* lut256           [[buffer(11)]],
    device half* outH                [[buffer(12)]],
    constant int& writeH             [[buffer(13)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint bBase = tg.y * 64u;
    if (bBase >= uint(B)) return;
    uint validB = min(64u, uint(B) - bBase);
    uint rTg = tg.x * 32u;
    threadgroup half2 sLut[256];
    threadgroup half sWG[32 * 64];
    threadgroup half sWU[32 * 64];
    threadgroup half sX[64 * 64];
    sLut[tid] = lut256[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef KD_GLIMMER_MMA
    uint iu = uint(inter);
    device const half *xb = x + ulong(bBase) * uint(cols);
    device float *ob = out + ulong(bBase) * iu;
    device half *ohb = outH + ulong(bBase) * iu;
    KdGlimmerMatrix g = {gC, gS, gScale}, u = {uC, uS, uScale};
    kd_glimmer_mma<64, 8, 4, 2, true, false>(g, u, xb, ob, ohb, writeH,
        rTg, uint(inter), uint(cols), validB, sLut, sWG, sWU, sX, sg, lane, tid);
#else
    uint iu = uint(inter), p64 = uint(cols) >> 6, cs = uint(cols) >> 1, ss = uint(cols) >> 4;
    uint sgM = sg >> 1, sgN = sg & 1u;
    uint rBase = rTg + sgM * 8u;
    uint bSg = sgN * 32u;
    simdgroup_float8x8 accG[4], accU[4];
    for (uint bi = 0u; bi < 4u; ++bi) {
        accG[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        accU[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint isU = tid >> 7;
    uint wRow = (tid & 127u) >> 2;
    uint gLocal = tid & 3u;
    uint gRow = min(rTg + wRow, iu - 1u);
    device const uchar* rC = (isU ? uC : gC) + (ulong)gRow * cs;
    device const uchar* rS = (isU ? uS : gS) + (ulong)gRow * ss;
    threadgroup half* dstW = isU ? &sWU[wRow * 64u + (gLocal << 4)] : &sWG[wRow * 64u + (gLocal << 4)];
    device const half* xb = x + (ulong)bBase * uint(cols);
    device float* ob = out + (ulong)bBase * iu;
    device half* ohb = outH + (ulong)bBase * iu;
    uint xTok = tid >> 4;
    uint xK4 = (tid & 15u) << 2;
    for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
        uint kBase = kBlk << 6;
        uint t0 = xTok, t1 = xTok + 16u, t2 = xTok + 32u, t3 = xTok + 48u;
        half4 xv0 = (t0 < validB) ? *reinterpret_cast<device const half4*>(xb + (ulong)t0 * uint(cols) + kBase + xK4) : half4(0.0h);
        half4 xv1 = (t1 < validB) ? *reinterpret_cast<device const half4*>(xb + (ulong)t1 * uint(cols) + kBase + xK4) : half4(0.0h);
        half4 xv2 = (t2 < validB) ? *reinterpret_cast<device const half4*>(xb + (ulong)t2 * uint(cols) + kBase + xK4) : half4(0.0h);
        half4 xv3 = (t3 < validB) ? *reinterpret_cast<device const half4*>(xb + (ulong)t3 * uint(cols) + kBase + xK4) : half4(0.0h);
        uint grp = (kBlk << 2) + gLocal;
        uint2 pk = *reinterpret_cast<device const uint2*>(rC + (grp << 3));
        half sc = glimmer_decode_ue4m3_h(rS[grp]);
        *reinterpret_cast<threadgroup half4*>(&sX[t0 * 64u + xK4]) = xv0;
        *reinterpret_cast<threadgroup half4*>(&sX[t1 * 64u + xK4]) = xv1;
        *reinterpret_cast<threadgroup half4*>(&sX[t2 * 64u + xK4]) = xv2;
        *reinterpret_cast<threadgroup half4*>(&sX[t3 * 64u + xK4]) = xv3;
        glimmer_store_e2m1_16_slut(dstW, pk, sc, sLut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mG, mU, mB0, mB1, mB2, mB3;
            simdgroup_load(mG, &sWG[(sgM * 8u) * 64u + kk], 64);
            simdgroup_load(mB0, &sX[(bSg + 0u) * 64u + kk], 64, 0, true);
            simdgroup_load(mB1, &sX[(bSg + 8u) * 64u + kk], 64, 0, true);
            simdgroup_load(mU, &sWU[(sgM * 8u) * 64u + kk], 64);
            simdgroup_load(mB2, &sX[(bSg + 16u) * 64u + kk], 64, 0, true);
            simdgroup_load(mB3, &sX[(bSg + 24u) * 64u + kk], 64, 0, true);
            simdgroup_multiply_accumulate(accG[0], mG, mB0, accG[0]);
            simdgroup_multiply_accumulate(accG[1], mG, mB1, accG[1]);
            simdgroup_multiply_accumulate(accG[2], mG, mB2, accG[2]);
            simdgroup_multiply_accumulate(accG[3], mG, mB3, accG[3]);
            simdgroup_multiply_accumulate(accU[0], mU, mB0, accU[0]);
            simdgroup_multiply_accumulate(accU[1], mU, mB1, accU[1]);
            simdgroup_multiply_accumulate(accU[2], mU, mB2, accU[2]);
            simdgroup_multiply_accumulate(accU[3], mU, mB3, accU[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sOG = reinterpret_cast<threadgroup float*>(&sWG[0]) + sg * 64u;
    threadgroup float* sOU = reinterpret_cast<threadgroup float*>(&sWU[0]) + sg * 64u;
    for (uint bi = 0u; bi < 4u; ++bi) {
        simdgroup_store(accG[bi], sOG, 8);
        simdgroup_store(accU[bi], sOU, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 64u; i += 32u) {
            uint rr = rBase + (i >> 3);
            uint bb = bSg + bi * 8u + (i & 7u);
            if (rr < iu && bb < validB) {
                float gv = sOG[i] * gScale, uv = sOU[i] * uScale;
                float o = (gv / (1.0f + exp(-gv))) * uv;
                ulong idx = (ulong)bb * iu + rr;
                ob[idx] = o;
                if (writeH != 0) ohb[idx] = half(o);
            }
        }
        if (bi + 1u < 4u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

// 37) Vectorized in-encoder float4 copy (replaces blit encoder split in gm_capture_tap!).
kernel void glimmer_metal_copy_f32(
    device const float* src          [[buffer(0)]],
    device float* dst                [[buffer(1)]],
    constant uint& count             [[buffer(2)]],
    uint tid                         [[thread_position_in_grid]]
) {
    uint i = tid << 2;
    if (i + 3u < count) {
        *reinterpret_cast<device float4*>(dst + i) = *reinterpret_cast<device const float4*>(src + i);
        return;
    }
    for (uint j = i; j < count && j < i + 4u; ++j) {
        dst[j] = src[j];
    }
}

// 35–36) Batched Q4 full-attention KV. One SIMD group per (head, token).
// The host keeps full-attention batches within the allocated context.
kernel void glimmer_metal_qk_norm_rope_kv_append_q4_batch_dev(
    device float* q                  [[buffer(0)]],
    device float* k                  [[buffer(1)]],
    device const float* v            [[buffer(2)]],
    device uchar* kCodes             [[buffer(3)]],
    device ushort* kScales           [[buffer(4)]],
    device uchar* vCodes             [[buffer(5)]],
    device ushort* vScales           [[buffer(6)]],
    device const float2* ropeTable   [[buffer(7)]],
    constant int& maxRoPEPos         [[buffer(8)]],
    constant int& nQ                 [[buffer(9)]],
    constant int& nKV                [[buffer(10)]],
    constant int& headDim            [[buffer(11)]],
    device const int* dVerifyState   [[buffer(12)]],
    constant int& maxSlots           [[buffer(13)]],
    constant float& ropeTheta        [[buffer(14)]],
    constant float& qkScale          [[buffer(15)]],
    constant float& eps              [[buffer(16)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup float sK[128], sV[128];
    if (int(tg.y) >= dVerifyState[1]) return;
    int pos = dVerifyState[0] + int(tg.y);
    ulong qOff = ulong(tg.y) * uint(nQ * headDim);
    ulong kvOff = ulong(tg.y) * uint(nKV * headDim);
    glimmer_append_q4_head(q + qOff, k + kvOff, v + kvOff, kCodes, kScales, vCodes, vScales,
                           ropeTable, maxRoPEPos, nQ, nKV, headDim, pos, maxSlots,
                           ropeTheta, qkScale, eps, tg.x, lane, sK, sV);
}

kernel void glimmer_metal_gqa_prefill_gate_q4_batch_dev(
    device const float* q            [[buffer(0)]],
    device const float* gate         [[buffer(1)]],
    device const uchar* kCodes       [[buffer(2)]],
    device const ushort* kScales     [[buffer(3)]],
    device const uchar* vCodes       [[buffer(4)]],
    device const ushort* vScales     [[buffer(5)]],
    device float* out                [[buffer(6)]],
    constant int& nQ                 [[buffer(7)]],
    constant int& nKV                [[buffer(8)]],
    constant int& headDim            [[buffer(9)]],
    device const int* dVerifyState   [[buffer(10)]],
    constant int& maxSlots           [[buffer(11)]],
    constant float& attnScale        [[buffer(12)]],
    device half* outH                [[buffer(13)]],
    constant int& writeH             [[buffer(14)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (int(tg.y) >= dVerifyState[1]) return;
    int seqLen = dVerifyState[0] + int(tg.y) + 1;
    int activeLen = min(seqLen, maxSlots);
    int startPos = seqLen - activeLen;
    int kvh = int(tg.x) / (nQ / nKV);
    ulong qOff = ((ulong)tg.y * uint(nQ) + tg.x) * uint(headDim) + (lane << 2);
    float4 qv = *reinterpret_cast<device const float4*>(q + qOff) * attnScale;
    float m = -1e30f, l = 0.0f;
    float4 acc = float4(0.0f);
#ifdef KD_GLIMMER_ATTENTION
    KdGlimmerQ4 cache = {kCodes, kScales, vCodes, vScales, uint(nKV), uint(kvh), lane};
    kd_glimmer_attend<false>(cache, qv, uint(startPos), uint(activeLen),
        0, uint(maxSlots), nullptr, m, l, acc);
#else
    for (int i = 0; i < activeLen; ++i) {
        int slot = (startPos + i) % maxSlots;
        ulong kv = (ulong)slot * uint(nKV) + uint(kvh);
        ulong cb = kv * 64u + (lane << 1);
        ulong sb = kv * 8u + (lane >> 2);
        ushort pkK = *reinterpret_cast<device const ushort*>(kCodes + cb);
        float4 kf = glimmer_metal_q4_unpack4(pkK, kScales[sb]);
        float sc = simd_sum(dot(qv, kf));
        float newM = max(sc, m);
        float alpha = exp(m - newM);
        float beta = exp(sc - newM);
        ushort pkV = *reinterpret_cast<device const ushort*>(vCodes + cb);
        float4 vf = glimmer_metal_q4_unpack4(pkV, vScales[sb]);
        l = l * alpha + beta;
        acc = acc * alpha + beta * vf;
        m = newM;
    }
#endif
    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float4 gv = *reinterpret_cast<device const float4*>(gate + qOff);
    float4 res = (acc * invL) / (1.0f + exp(-gv));
    *reinterpret_cast<device float4*>(out + qOff) = res;
    if (writeH != 0) *reinterpret_cast<device half4*>(outH + qOff) = half4(res);
}

// ============================================================================

// ============================================================================
// 41-42) Tiled FlashAttention-2 Metal 4 prefill (FP16 KV and Q4 KV).
// Q[16x128] x K[32x128] in threadgroup memory with simdgroup_half8x8 MMA,
// sharing each KV tile across GQA Q-heads and query tokens (15.2 KiB TG mem -> 2 TGs/core!).
// Grid: (nKV, ceil(B * (nQ/nKV) / 16)), Threads/TG: 128 (4 simdgroups).
// ============================================================================

inline void glimmer_fa2_load_q_tile(
    device const float* q,
    threadgroup half* sQ,
    int kvh, int G, int nQ, int headDim, int qTileBase, int tileRows, float attnScale,
    uint tid
) {
    uint qDim = uint(nQ * headDim);
    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        uint r = idx >> 5;       // 0..15
        uint dLane = idx & 31u;  // 0..31 (4 elems each)
        half4 qv = half4(0.0h);
        if (int(r) < tileRows) {
            int qIdx = qTileBase + int(r);
            int b = qIdx / G;
            int qh = kvh * G + (qIdx - b * G);
            ulong qOff = (ulong)b * qDim + uint(qh * headDim) + (dLane << 2);
            qv = half4(*reinterpret_cast<device const float4*>(q + qOff) * attnScale);
        }
        *reinterpret_cast<threadgroup half4*>(&sQ[r * 128u + (dLane << 2)]) = qv;
    }
}

inline void glimmer_fa2_load_kv_fp16(
    device const half* cache,
    threadgroup half* sKV,
    int kvh, int nKV, int headDim, int maxSlots, int kvTileStart, int minStartPos, int maxEndPos,
    uint tid
) {
    uint kvDim = uint(nKV * headDim);
    for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
        uint r = idx >> 5;       // 0..31
        uint dLane = idx & 31u;  // 0..31 (4 elems each)
        int kvPos = kvTileStart + int(r);
        half4 vv = half4(0.0h);
        if (kvPos >= minStartPos && kvPos <= maxEndPos) {
            int slot = kvPos % maxSlots;
            ulong off = (ulong)slot * kvDim + uint(kvh * headDim) + (dLane << 2);
            vv = *reinterpret_cast<device const half4*>(cache + off);
        }
        *reinterpret_cast<threadgroup half4*>(&sKV[r * 128u + (dLane << 2)]) = vv;
    }
}

inline void glimmer_fa2_load_kv_q4(
    device const uchar* codes,
    device const ushort* scales,
    threadgroup half* sKV,
    int kvh, int nKV, int maxSlots, int kvTileStart, int minStartPos, int maxEndPos,
    uint tid
) {
    for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
        uint r = idx >> 5;       // 0..31
        uint dLane = idx & 31u;  // 0..31 (4 elems each)
        int kvPos = kvTileStart + int(r);
        half4 vv = half4(0.0h);
        if (kvPos >= minStartPos && kvPos <= maxEndPos) {
            int slot = kvPos % maxSlots;
            ulong kv = (ulong)slot * uint(nKV) + uint(kvh);
            ushort pk = *reinterpret_cast<device const ushort*>(codes + kv * 64u + (dLane << 1));
            vv = half4(glimmer_metal_q4_unpack4(pk, scales[kv * 8u + (dLane >> 2)]));
        }
        *reinterpret_cast<threadgroup half4*>(&sKV[r * 128u + (dLane << 2)]) = vv;
    }
}

inline void glimmer_fa2_qkt_tile(
    threadgroup const half* sQ,
    threadgroup const half* sKV,
    threadgroup float* sS,
    uint sg_m, uint sg_n
) {
    simdgroup_float8x8 sTile0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 sTile1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint qRow = sg_m * 8u;
    uint kRow0 = sg_n * 16u;
    uint kRow1 = kRow0 + 8u;
    for (uint kk = 0u; kk < 128u; kk += 8u) {
        simdgroup_half8x8 mQ, mK0, mK1;
        simdgroup_load(mQ, &sQ[qRow * 128u + kk], 128);
        simdgroup_load(mK0, &sKV[kRow0 * 128u + kk], 128, 0, true);
        simdgroup_load(mK1, &sKV[kRow1 * 128u + kk], 128, 0, true);
        simdgroup_multiply_accumulate(sTile0, mQ, mK0, sTile0);
        simdgroup_multiply_accumulate(sTile1, mQ, mK1, sTile1);
    }
    simdgroup_store(sTile0, &sS[qRow * 32u + kRow0], 32);
    simdgroup_store(sTile1, &sS[qRow * 32u + kRow1], 32);
}

inline void glimmer_fa2_online_softmax(
    threadgroup const float* sS,
    threadgroup half* sP,
    threadgroup float* sM,
    threadgroup float* sL,
    threadgroup float* sAlpha,
    int basePos, int G, int qTileBase, int tileRows, int cap, int kvTileStart,
    uint sg, uint lane
) {
    uint r = sg * 4u + (lane >> 3);  // 0..15
    uint cBase = lane & 7u;          // 0..7
    bool rowValid = (int(r) < tileRows);
    int rowPos = -1;
    int rowStart = 0;
    if (rowValid) {
        int b = (qTileBase + int(r)) / G;
        rowPos = basePos + b;
        rowStart = max(0, rowPos + 1 - cap);
    }
    int k0 = kvTileStart + int(cBase);
    int k1 = k0 + 8;
    int k2 = k0 + 16;
    int k3 = k0 + 24;
    float sc0 = (rowValid && k0 >= rowStart && k0 <= rowPos) ? sS[r * 32u + cBase +  0u] : -1e30f;
    float sc1 = (rowValid && k1 >= rowStart && k1 <= rowPos) ? sS[r * 32u + cBase +  8u] : -1e30f;
    float sc2 = (rowValid && k2 >= rowStart && k2 <= rowPos) ? sS[r * 32u + cBase + 16u] : -1e30f;
    float sc3 = (rowValid && k3 >= rowStart && k3 <= rowPos) ? sS[r * 32u + cBase + 24u] : -1e30f;
    float tm = max(max(sc0, sc1), max(sc2, sc3));
    tm = max(tm, simd_shuffle_xor(tm, 1u));
    tm = max(tm, simd_shuffle_xor(tm, 2u));
    tm = max(tm, simd_shuffle_xor(tm, 4u));
    float mOld = sM[r];
    float alpha = 1.0f;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    float mNew = mOld;
    if (tm > -1e29f) {
        mNew = max(mOld, tm);
        alpha = (mOld > -1e29f) ? exp(mOld - mNew) : 0.0f;
        if (sc0 > -1e29f) p0 = exp(sc0 - mNew);
        if (sc1 > -1e29f) p1 = exp(sc1 - mNew);
        if (sc2 > -1e29f) p2 = exp(sc2 - mNew);
        if (sc3 > -1e29f) p3 = exp(sc3 - mNew);
    }
    float rowSum = p0 + p1 + p2 + p3;
    rowSum += simd_shuffle_xor(rowSum, 1u);
    rowSum += simd_shuffle_xor(rowSum, 2u);
    rowSum += simd_shuffle_xor(rowSum, 4u);
    if ((lane & 7u) == 0u) {
        sM[r] = mNew;
        sL[r] = sL[r] * alpha + rowSum;
        sAlpha[r] = alpha;
    }
    sP[r * 32u + cBase +  0u] = half(p0);
    sP[r * 32u + cBase +  8u] = half(p1);
    sP[r * 32u + cBase + 16u] = half(p2);
    sP[r * 32u + cBase + 24u] = half(p3);
}

inline void glimmer_fa2_rescale_and_pv(
    threadgroup const half* sP,
    threadgroup const half* sKV,
    threadgroup float* sTmp,
    threadgroup const float* sAlpha,
    thread simdgroup_float8x8* accO,
    uint sg_m, uint sg_d, uint lane
) {
    bool needRescale = false;
    for (uint r = 0u; r < 8u; ++r) {
        if (sAlpha[sg_m * 8u + r] != 1.0f) needRescale = true;
    }
    if (needRescale) {
        for (uint t = 0u; t < 8u; ++t) {
            simdgroup_store(accO[t], sTmp, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lane; i < 64u; i += 32u) {
                sTmp[i] *= sAlpha[sg_m * 8u + (i >> 3)];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(accO[t], sTmp, 8);
        }
    }
    uint qRow = sg_m * 8u;
    uint dBase = sg_d * 64u;
    for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_half8x8 mP;
        simdgroup_load(mP, &sP[qRow * 32u + kk], 32);
        for (uint t = 0u; t < 8u; ++t) {
            simdgroup_half8x8 mV;
            simdgroup_load(mV, &sKV[kk * 128u + dBase + t * 8u], 128);
            simdgroup_multiply_accumulate(accO[t], mP, mV, accO[t]);
        }
    }
}

inline void glimmer_fa2_epilogue(
    thread simdgroup_float8x8* accO,
    threadgroup float* sTmp,
    threadgroup const float* sL,
    device const float* gate,
    device float* out,
    device half* outH,
    int writeH,
    int kvh, int G, int nQ, int headDim, int qTileBase, int tileRows,
    uint sg_m, uint sg_d, uint lane
) {
    uint qRow = sg_m * 8u;
    uint dBase = sg_d * 64u;
    uint qDim = uint(nQ * headDim);
    for (uint t = 0u; t < 8u; ++t) {
        simdgroup_store(accO[t], sTmp, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 64u; i += 32u) {
            uint r = qRow + (i >> 3);
            if (int(r) < tileRows) {
                int qIdx = qTileBase + int(r);
                int b = qIdx / G;
                int qh = kvh * G + (qIdx - b * G);
                uint d = dBase + t * 8u + (i & 7u);
                ulong qOff = (ulong)b * qDim + uint(qh * headDim) + d;
                float l = sL[r];
                float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
                float gVal = gate[qOff];
                float res = (sTmp[i] * invL) / (1.0f + exp(-gVal));
                out[qOff] = res;
                if (writeH != 0) outH[qOff] = half(res);
            }
        }
        if (t + 1u < 8u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void glimmer_metal_gqa_prefill_fa2_batch_dev(
    device const float* q            [[buffer(0)]],
    device const float* gate         [[buffer(1)]],
    device const half* kCache        [[buffer(2)]],
    device const half* vCache        [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& nQ                 [[buffer(5)]],
    constant int& nKV                [[buffer(6)]],
    constant int& headDim            [[buffer(7)]],
    device const int* dVerifyState   [[buffer(8)]],
    constant int& maxSlots           [[buffer(9)]],
    constant int& isSliding          [[buffer(10)]],
    constant int& slidingWindow      [[buffer(11)]],
    constant float& attnScale        [[buffer(12)]],
    device half* outH                [[buffer(13)]],
    constant int& writeH             [[buffer(14)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
#ifdef KD_GLIMMER_FLASH
    threadgroup KdFlashScratch scratch;
    KdGlimmerHalf cache = {kCache, vCache, uint(nKV * headDim), tg.x * uint(headDim)};
    kd_glimmer_flash<KdGlimmerHalf>(cache, q, gate, out, outH, writeH, scratch,
        nQ, nKV, maxSlots, isSliding != 0 ? slidingWindow : maxSlots, dVerifyState[0], dVerifyState[1],
        attnScale, tg, sg, lane);
#else
    int validB = dVerifyState[1];
    int basePos = dVerifyState[0];
    int kvh = int(tg.x);
    int G = nQ / nKV;
    int totalRows = validB * G;
    int qTileBase = int(tg.y) * 16;
    if (qTileBase >= totalRows) return;
    int tileRows = min(16, totalRows - qTileBase);

    threadgroup half sQ[16 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sS[16 * 32];
    threadgroup half sP[16 * 32];
    threadgroup float sM[16];
    threadgroup float sL[16];
    threadgroup float sAlpha[16];

    glimmer_fa2_load_q_tile(q, sQ, kvh, G, nQ, headDim, qTileBase, tileRows, attnScale, tid);
    if (tid < 16u) {
        sM[tid] = -1e30f;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    simdgroup_float8x8 accO[8];
    for (uint t = 0u; t < 8u; ++t) accO[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int firstB = qTileBase / G;
    int lastB = (qTileBase + tileRows - 1) / G;
    int cap = (isSliding != 0) ? slidingWindow : maxSlots;
    int minStartPos = max(0, basePos + firstB + 1 - cap);
    int maxEndPos = basePos + lastB;
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;
    threadgroup float* sTmp = &sS[sg * 64u];

    for (int kvTileStart = minStartPos; kvTileStart <= maxEndPos; kvTileStart += 32) {
        glimmer_fa2_load_kv_fp16(kCache, sKV, kvh, nKV, headDim, maxSlots, kvTileStart, minStartPos, maxEndPos, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        glimmer_fa2_qkt_tile(sQ, sKV, sS, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        glimmer_fa2_online_softmax(sS, sP, sM, sL, sAlpha, basePos, G, qTileBase, tileRows, cap, kvTileStart, sg, lane);
        glimmer_fa2_load_kv_fp16(vCache, sKV, kvh, nKV, headDim, maxSlots, kvTileStart, minStartPos, maxEndPos, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        glimmer_fa2_rescale_and_pv(sP, sKV, sTmp, sAlpha, accO, sg_m, sg_n, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    glimmer_fa2_epilogue(accO, sTmp, sL, gate, out, outH, writeH, kvh, G, nQ, headDim, qTileBase, tileRows, sg_m, sg_n, lane);
#endif
}

kernel void glimmer_metal_gqa_prefill_fa2_q4_batch_dev(
    device const float* q            [[buffer(0)]],
    device const float* gate         [[buffer(1)]],
    device const uchar* kCodes       [[buffer(2)]],
    device const ushort* kScales     [[buffer(3)]],
    device const uchar* vCodes       [[buffer(4)]],
    device const ushort* vScales     [[buffer(5)]],
    device float* out                [[buffer(6)]],
    constant int& nQ                 [[buffer(7)]],
    constant int& nKV                [[buffer(8)]],
    constant int& headDim            [[buffer(9)]],
    device const int* dVerifyState   [[buffer(10)]],
    constant int& maxSlots           [[buffer(11)]],
    constant float& attnScale        [[buffer(12)]],
    device half* outH                [[buffer(13)]],
    constant int& writeH             [[buffer(14)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
#ifdef KD_GLIMMER_FLASH
    threadgroup KdFlashScratch scratch;
    KdGlimmerQ4 cache = {kCodes, kScales, vCodes, vScales, uint(nKV), tg.x, lane};
    kd_glimmer_flash<KdGlimmerQ4>(cache, q, gate, out, outH, writeH, scratch,
        nQ, nKV, maxSlots, maxSlots, dVerifyState[0], dVerifyState[1],
        attnScale, tg, sg, lane);
#else
    int validB = dVerifyState[1];
    int basePos = dVerifyState[0];
    int kvh = int(tg.x);
    int G = nQ / nKV;
    int totalRows = validB * G;
    int qTileBase = int(tg.y) * 16;
    if (qTileBase >= totalRows) return;
    int tileRows = min(16, totalRows - qTileBase);

    threadgroup half sQ[16 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sS[16 * 32];
    threadgroup half sP[16 * 32];
    threadgroup float sM[16];
    threadgroup float sL[16];
    threadgroup float sAlpha[16];

    glimmer_fa2_load_q_tile(q, sQ, kvh, G, nQ, headDim, qTileBase, tileRows, attnScale, tid);
    if (tid < 16u) {
        sM[tid] = -1e30f;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    simdgroup_float8x8 accO[8];
    for (uint t = 0u; t < 8u; ++t) accO[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int firstB = qTileBase / G;
    int lastB = (qTileBase + tileRows - 1) / G;
    int cap = maxSlots;
    int minStartPos = max(0, basePos + firstB + 1 - cap);
    int maxEndPos = basePos + lastB;
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;
    threadgroup float* sTmp = &sS[sg * 64u];

    for (int kvTileStart = minStartPos; kvTileStart <= maxEndPos; kvTileStart += 32) {
        glimmer_fa2_load_kv_q4(kCodes, kScales, sKV, kvh, nKV, maxSlots, kvTileStart, minStartPos, maxEndPos, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        glimmer_fa2_qkt_tile(sQ, sKV, sS, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        glimmer_fa2_online_softmax(sS, sP, sM, sL, sAlpha, basePos, G, qTileBase, tileRows, cap, kvTileStart, sg, lane);
        glimmer_fa2_load_kv_q4(vCodes, vScales, sKV, kvh, nKV, maxSlots, kvTileStart, minStartPos, maxEndPos, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        glimmer_fa2_rescale_and_pv(sP, sKV, sTmp, sAlpha, accO, sg_m, sg_n, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    glimmer_fa2_epilogue(accO, sTmp, sL, gate, out, outH, writeH, kvh, G, nQ, headDim, qTileBase, tileRows, sg_m, sg_n, lane);
#endif
}
// Each row b reads/writes its disjoint slot partition at slotIdx * slotCap.
// ============================================================================

kernel void glimmer_metal_qk_norm_rope_kv_append_slots(
    device float* q                  [[buffer(0)]],
    device float* k                  [[buffer(1)]],
    device const float* v            [[buffer(2)]],
    device half* kCache              [[buffer(3)]],
    device half* vCache              [[buffer(4)]],
    device const float2* ropeTable   [[buffer(5)]],
    constant int& maxRoPEPos         [[buffer(6)]],
    constant int& nQ                 [[buffer(7)]],
    constant int& nKV                [[buffer(8)]],
    constant int& headDim            [[buffer(9)]],
    device const int* dSlotMeta      [[buffer(10)]],
    constant int& slotCap            [[buffer(11)]],
    constant float& ropeTheta        [[buffer(12)]],
    constant float& qkScale          [[buffer(13)]],
    constant float& eps              [[buffer(14)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    int b = int(tg.y);
    int slotIdx = dSlotMeta[b * 2 + 0];
    int pos = dSlotMeta[b * 2 + 1];
#ifdef KD_GLIMMER_CACHE
    ulong qOff = ulong(b) * nQ * headDim, kvOff = ulong(b) * nKV * headDim;
    ulong row = ulong(slotIdx) * slotCap + pos % slotCap;
    kd_glimmer_append(KdHalfWriter{kCache, vCache}, q + qOff, k + kvOff, v + kvOff,
        ropeTable, maxRoPEPos, pos, row, nQ, nKV, ropeTheta, qkScale, eps, tg.x, lane);
#else
    int bid = int(tg.x);
    bool isQ = (bid < nQ);
    int head = isQ ? bid : (bid - nQ);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int off = head * headDim;
    ulong rowOff = isQ ? ((ulong)b * uint(qDim) + uint(off)) : ((ulong)b * uint(kvDim) + uint(off));
    uint i0 = lane << 1;
    uint i1 = i0 + 1u;
    uint j0 = i0 + 64u;

    device float* src = isQ ? (q + rowOff) : (k + rowOff);
    float2 lo = *reinterpret_cast<device const float2*>(src + i0);
    float2 hi = *reinterpret_cast<device const float2*>(src + j0);
    float ss = simd_sum(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
    float inv = rsqrt(ss * (1.0f / 128.0f) + eps);
    float x0 = lo.x * inv, x1 = lo.y * inv;
    float y0 = hi.x * inv, y1 = hi.y * inv;

    if (ropeTheta > 0.0f) {
        float2 cs0, cs1;
        if (pos < maxRoPEPos) {
            device const float2* rp = ropeTable + (ulong)pos * 64u;
            cs0 = rp[i0];
            cs1 = rp[i1];
        } else {
            float f0 = float(pos) / pow(ropeTheta, float(2u * i0) * (1.0f / 128.0f));
            float f1 = float(pos) / pow(ropeTheta, float(2u * i1) * (1.0f / 128.0f));
            cs0 = float2(cos(f0), sin(f0));
            cs1 = float2(cos(f1), sin(f1));
        }
        float nx0 = x0 * cs0.x - y0 * cs0.y;
        float ny0 = x0 * cs0.y + y0 * cs0.x;
        float nx1 = x1 * cs1.x - y1 * cs1.y;
        float ny1 = x1 * cs1.y + y1 * cs1.x;
        x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
    }

    if (isQ) {
        *reinterpret_cast<device float2*>(q + rowOff + i0) = float2(x0 * qkScale, x1 * qkScale);
        *reinterpret_cast<device float2*>(q + rowOff + j0) = float2(y0 * qkScale, y1 * qkScale);
    } else {
        int slot = slotIdx * slotCap + (pos % slotCap);
        ulong cBase = (ulong)slot * uint(kvDim) + uint(off);
        *reinterpret_cast<device half2*>(kCache + cBase + i0) = half2(half(x0), half(x1));
        *reinterpret_cast<device half2*>(kCache + cBase + j0) = half2(half(y0), half(y1));
        float2 vlo = *reinterpret_cast<device const float2*>(v + rowOff + i0);
        float2 vhi = *reinterpret_cast<device const float2*>(v + rowOff + j0);
        *reinterpret_cast<device half2*>(vCache + cBase + i0) = half2(half(vlo.x), half(vlo.y));
        *reinterpret_cast<device half2*>(vCache + cBase + j0) = half2(half(vhi.x), half(vhi.y));
    }
#endif
}

kernel void glimmer_metal_gqa_decode_gate_slots(
    device const float* q            [[buffer(0)]],
    device const float* gate         [[buffer(1)]],
    device const half* kCache        [[buffer(2)]],
    device const half* vCache        [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& nQ                 [[buffer(5)]],
    constant int& nKV                [[buffer(6)]],
    constant int& headDim            [[buffer(7)]],
    device const int* dSlotMeta      [[buffer(8)]],
    constant int& slotCap            [[buffer(9)]],
    constant int& isSliding          [[buffer(10)]],
    constant int& slidingWindow      [[buffer(11)]],
    constant float& attnScale        [[buffer(12)]],
    device half* outH                [[buffer(13)]],
    constant int& writeH             [[buffer(14)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    int b = int(tg.y);
    int slotIdx = dSlotMeta[b * 2 + 0];
    int pos = dSlotMeta[b * 2 + 1];
    int qh = int(tg.x);
    int kvh = qh / (nQ / nKV);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int dBase = int(lane) << 2;
    ulong qOff = (ulong)b * uint(qDim) + uint(qh * headDim + dBase);
    int kvOff = kvh * headDim + dBase;
    float4 qv = *reinterpret_cast<device const float4*>(q + qOff) * attnScale;

    int seqLen = pos + 1;
    int cap = (isSliding != 0) ? min(slidingWindow, slotCap) : slotCap;
    int activeLen = min(seqLen, cap);
    int startPos = seqLen - activeLen;
    ulong baseSlot = (ulong)slotIdx * uint(slotCap);

    float m = -1e30f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
#ifdef KD_GLIMMER_ATTENTION
    KdGlimmerHalf cache = {kCache, vCache, uint(kvDim), uint(kvOff)};
    kd_glimmer_attend<false>(cache, qv, uint(startPos), uint(activeLen),
        baseSlot, uint(slotCap), nullptr, m, l, acc);
#else
    for (int i = 0; i < activeLen; ++i) {
        int row = (startPos + i) % slotCap;
        ulong base = (baseSlot + uint(row)) * uint(kvDim) + uint(kvOff);
        float4 kf = float4(*reinterpret_cast<device const half4*>(kCache + base));
        float sc = simd_sum(dot(qv, kf));
        float newM = max(sc, m);
        float alpha = exp(m - newM);
        float beta = exp(sc - newM);
        float4 vf = float4(*reinterpret_cast<device const half4*>(vCache + base));
        l = l * alpha + beta;
        acc = acc * alpha + beta * vf;
        m = newM;
    }
#endif

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float4 gv = *reinterpret_cast<device const float4*>(gate + qOff);
    float4 res = (acc * invL) / (1.0f + exp(-gv));
    *reinterpret_cast<device float4*>(out + qOff) = res;
    if (writeH != 0) *reinterpret_cast<device half4*>(outH + qOff) = half4(res);
}

kernel void glimmer_metal_qk_norm_rope_kv_append_q4_slots(
    device float* q                  [[buffer(0)]],
    device float* k                  [[buffer(1)]],
    device const float* v            [[buffer(2)]],
    device uchar* kCodes             [[buffer(3)]],
    device ushort* kScales           [[buffer(4)]],
    device uchar* vCodes             [[buffer(5)]],
    device ushort* vScales           [[buffer(6)]],
    device const float2* ropeTable   [[buffer(7)]],
    constant int& maxRoPEPos         [[buffer(8)]],
    constant int& nQ                 [[buffer(9)]],
    constant int& nKV                [[buffer(10)]],
    constant int& headDim            [[buffer(11)]],
    device const int* dSlotMeta      [[buffer(12)]],
    constant int& slotCap            [[buffer(13)]],
    constant float& ropeTheta        [[buffer(14)]],
    constant float& qkScale          [[buffer(15)]],
    constant float& eps              [[buffer(16)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup float sK[128], sV[128];
    int b = int(tg.y);
    int slotIdx = dSlotMeta[b * 2 + 0];
    int pos = dSlotMeta[b * 2 + 1];
    ulong qOff = (ulong)b * uint(nQ * headDim);
    ulong kvOff = (ulong)b * uint(nKV * headDim);
    ulong slotRowOff = (ulong)slotIdx * uint(slotCap);
    glimmer_append_q4_head(q + qOff, k + kvOff, v + kvOff,
                           kCodes + slotRowOff * uint(nKV * 64),
                           kScales + slotRowOff * uint(nKV * 8),
                           vCodes + slotRowOff * uint(nKV * 64),
                           vScales + slotRowOff * uint(nKV * 8),
                           ropeTable, maxRoPEPos, nQ, nKV, headDim, pos, slotCap,
                           ropeTheta, qkScale, eps, tg.x, lane, sK, sV);
}

kernel void glimmer_metal_gqa_decode_gate_q4_slots(
    device const float* q            [[buffer(0)]],
    device const float* gate         [[buffer(1)]],
    device const uchar* kCodes       [[buffer(2)]],
    device const ushort* kScales     [[buffer(3)]],
    device const uchar* vCodes       [[buffer(4)]],
    device const ushort* vScales     [[buffer(5)]],
    device float* out                [[buffer(6)]],
    constant int& nQ                 [[buffer(7)]],
    constant int& nKV                [[buffer(8)]],
    constant int& headDim            [[buffer(9)]],
    device const int* dSlotMeta      [[buffer(10)]],
    constant int& slotCap            [[buffer(11)]],
    constant float& attnScale        [[buffer(12)]],
    device half* outH                [[buffer(13)]],
    constant int& writeH             [[buffer(14)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    int b = int(tg.y);
    int slotIdx = dSlotMeta[b * 2 + 0];
    int pos = dSlotMeta[b * 2 + 1];
    int seqLen = pos + 1;
    int activeLen = min(seqLen, slotCap);
    int startPos = seqLen - activeLen;
    int kvh = int(tg.x) / (nQ / nKV);
    ulong qOff = ((ulong)b * uint(nQ) + tg.x) * uint(headDim) + (lane << 2);
    float4 qv = *reinterpret_cast<device const float4*>(q + qOff) * attnScale;
    ulong baseSlot = (ulong)slotIdx * uint(slotCap);
    float m = -1e30f, l = 0.0f;
    float4 acc = float4(0.0f);
#ifdef KD_GLIMMER_ATTENTION
    KdGlimmerQ4 cache = {kCodes, kScales, vCodes, vScales, uint(nKV), uint(kvh), lane};
    kd_glimmer_attend<false>(cache, qv, uint(startPos), uint(activeLen),
        baseSlot, uint(slotCap), nullptr, m, l, acc);
#else
    for (int i = 0; i < activeLen; ++i) {
        int row = (startPos + i) % slotCap;
        ulong kv = (baseSlot + uint(row)) * uint(nKV) + uint(kvh);
        ulong cb = kv * 64u + (lane << 1);
        ulong sb = kv * 8u + (lane >> 2);
        ushort pkK = *reinterpret_cast<device const ushort*>(kCodes + cb);
        float4 kf = glimmer_metal_q4_unpack4(pkK, kScales[sb]);
        float sc = simd_sum(dot(qv, kf));
        float newM = max(sc, m);
        float alpha = exp(m - newM);
        float beta = exp(sc - newM);
        ushort pkV = *reinterpret_cast<device const ushort*>(vCodes + cb);
        float4 vf = glimmer_metal_q4_unpack4(pkV, vScales[sb]);
        l = l * alpha + beta;
        acc = acc * alpha + beta * vf;
        m = newM;
    }
#endif
    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float4 gv = *reinterpret_cast<device const float4*>(gate + qOff);
    float4 res = (acc * invL) / (1.0f + exp(-gv));
    *reinterpret_cast<device float4*>(out + qOff) = res;
    if (writeH != 0) *reinterpret_cast<device half4*>(outH + qOff) = half4(res);
}

// Multi-slot Split-KV Flash-Decoding (FP16).
// Grid: (numSplits, ceil(nQ / 4), B), Threads/TG: 128 (4 simdgroups, 1 per Q head).
kernel void glimmer_metal_gqa_decode_split_slots(
    device const float* q            [[buffer(0)]],
    device const half* kCache        [[buffer(1)]],
    device const half* vCache        [[buffer(2)]],
    device float* partialM           [[buffer(3)]],
    device float* partialL           [[buffer(4)]],
    device float* partialO           [[buffer(5)]],
    constant int& nQ                 [[buffer(6)]],
    constant int& nKV                [[buffer(7)]],
    constant int& headDim            [[buffer(8)]],
    device const int* dSlotMeta      [[buffer(9)]],
    constant int& numSplits          [[buffer(10)]],
    constant int& slotCap            [[buffer(11)]],
    constant int& isSliding          [[buffer(12)]],
    constant int& slidingWindow      [[buffer(13)]],
    constant float& attnScale        [[buffer(14)]],
    uint3 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    int split = int(tg.x);
    int qh = int(tg.y) * 4 + int(sg);
    int b = int(tg.z);
    if (qh >= nQ) return;

    int slotIdx = dSlotMeta[b * 2 + 0];
    int pos = dSlotMeta[b * 2 + 1];
    int seqLen = pos + 1;
    int cap = (isSliding != 0) ? min(slidingWindow, slotCap) : slotCap;
    int activeLen = min(seqLen, cap);
    int startPos = seqLen - activeLen;

    int perSplit = (activeLen + numSplits - 1) / numSplits;
    int sStart = split * perSplit;
    int sEnd = min(sStart + perSplit, activeLen);
    int pIdx = (b * nQ + qh) * numSplits + split;
    if (sStart >= sEnd) {
        if (lane == 0u) {
            partialM[pIdx] = -1e30f;
            partialL[pIdx] = 0.0f;
        }
        return;
    }

    int kvh = qh / (nQ / nKV);
    int dBase = int(lane) << 2;
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    ulong qOff = (ulong)b * uint(qDim) + uint(qh * headDim + dBase);
    int kvOff = kvh * headDim + dBase;
    ulong baseSlot = (ulong)slotIdx * uint(slotCap);
    float4 qv = *reinterpret_cast<device const float4*>(q + qOff) * attnScale;

    float m = -1e30f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
#ifdef KD_GLIMMER_ATTENTION
    KdGlimmerHalf cache = {kCache, vCache, uint(kvDim), uint(kvOff)};
    kd_glimmer_attend<false>(cache, qv, uint(startPos + sStart), uint(sEnd - sStart),
        baseSlot, uint(slotCap), nullptr, m, l, acc);
#else
    for (int i = sStart; i < sEnd; ++i) {
        int row = (startPos + i) % slotCap;
        ulong base = (baseSlot + uint(row)) * uint(kvDim) + uint(kvOff);
        float4 kf = float4(*reinterpret_cast<device const half4*>(kCache + base));
        float sc = simd_sum(dot(qv, kf));
        float newM = max(sc, m);
        float alpha = exp(m - newM);
        float beta = exp(sc - newM);
        float4 vf = float4(*reinterpret_cast<device const half4*>(vCache + base));
        l = l * alpha + beta;
        acc = acc * alpha + beta * vf;
        m = newM;
    }
#endif

    if (lane == 0u) {
        partialM[pIdx] = m;
        partialL[pIdx] = l;
    }
    *reinterpret_cast<device float4*>(partialO + (ulong)pIdx * uint(headDim) + uint(dBase)) = acc;
}

// Multi-slot Split-KV Flash-Decoding reading Q4 full-attention KV cache.
// Grid: (numSplits, ceil(nQ / 4), B), Threads/TG: 128 (4 simdgroups, 1 per Q head).
kernel void glimmer_metal_gqa_decode_split_q4_slots(
    device const float* q            [[buffer(0)]],
    device const uchar* kCodes       [[buffer(1)]],
    device const ushort* kScales     [[buffer(2)]],
    device const uchar* vCodes       [[buffer(3)]],
    device const ushort* vScales     [[buffer(4)]],
    device float* partialM           [[buffer(5)]],
    device float* partialL           [[buffer(6)]],
    device float* partialO           [[buffer(7)]],
    constant int& nQ                 [[buffer(8)]],
    constant int& nKV                [[buffer(9)]],
    constant int& headDim            [[buffer(10)]],
    device const int* dSlotMeta      [[buffer(11)]],
    constant int& numSplits          [[buffer(12)]],
    constant int& slotCap            [[buffer(13)]],
    constant float& attnScale        [[buffer(14)]],
    uint3 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    int split = int(tg.x);
    int qh = int(tg.y) * 4 + int(sg);
    int b = int(tg.z);
    if (qh >= nQ) return;

    int slotIdx = dSlotMeta[b * 2 + 0];
    int pos = dSlotMeta[b * 2 + 1];
    int seqLen = pos + 1;
    int activeLen = min(seqLen, slotCap);
    int startPos = seqLen - activeLen;

    int perSplit = (activeLen + numSplits - 1) / numSplits;
    int sStart = split * perSplit;
    int sEnd = min(sStart + perSplit, activeLen);
    int pIdx = (b * nQ + qh) * numSplits + split;
    if (sStart >= sEnd) {
        if (lane == 0u) {
            partialM[pIdx] = -1e30f;
            partialL[pIdx] = 0.0f;
        }
        return;
    }

    int kvh = qh / (nQ / nKV);
    uint dBase = lane << 2;
    uint grp = lane >> 2;
    ulong codeStride = ulong(nKV * 64);
    ulong scaleStride = ulong(nKV * 8);
    ulong kcOff = ulong(kvh * 64) + ulong(lane << 1);
    ulong ksOff = ulong(kvh * 8) + ulong(grp);
    ulong qOff = ((ulong)b * uint(nQ) + uint(qh)) * uint(headDim) + dBase;
    ulong baseSlot = (ulong)slotIdx * uint(slotCap);
    float4 qv = *reinterpret_cast<device const float4*>(q + qOff) * attnScale;

    float m = -1e30f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
#ifdef KD_GLIMMER_ATTENTION
    KdGlimmerQ4 cache = {kCodes, kScales, vCodes, vScales, uint(nKV), uint(kvh), lane};
    kd_glimmer_attend<false>(cache, qv, uint(startPos + sStart), uint(sEnd - sStart),
        baseSlot, uint(slotCap), nullptr, m, l, acc);
#else
    for (int i = sStart; i < sEnd; ++i) {
        int row = (startPos + i) % slotCap;
        ulong cb = (baseSlot + uint(row)) * codeStride + kcOff;
        ulong sb = (baseSlot + uint(row)) * scaleStride + ksOff;
        ushort pkK = *reinterpret_cast<device const ushort*>(kCodes + cb);
        float4 kf = glimmer_metal_q4_unpack4(pkK, kScales[sb]);
        float sc = simd_sum(dot(qv, kf));
        float newM = max(sc, m);
        float alpha = exp(m - newM);
        float beta = exp(sc - newM);
        ushort pkV = *reinterpret_cast<device const ushort*>(vCodes + cb);
        float4 vf = glimmer_metal_q4_unpack4(pkV, vScales[sb]);
        l = l * alpha + beta;
        acc = acc * alpha + beta * vf;
        m = newM;
    }
#endif

    if (lane == 0u) {
        partialM[pIdx] = m;
        partialL[pIdx] = l;
    }
    *reinterpret_cast<device float4*>(partialO + (ulong)pIdx * uint(headDim) + dBase) = acc;
}

// Multi-slot Split-KV merge + sigmoid output gate (+ optional half outH).
// Grid: (nQ, B), Threads/TG: 32 with Kuda, headDim (128) with native Metal.
kernel void glimmer_metal_gqa_decode_merge_gate_slots(
    device const float* partialM     [[buffer(0)]],
    device const float* partialL     [[buffer(1)]],
    device const float* partialO     [[buffer(2)]],
    device const float* gate         [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& nQ                 [[buffer(5)]],
    constant int& headDim            [[buffer(6)]],
    constant int& numSplits          [[buffer(7)]],
    device half* outH                [[buffer(8)]],
    constant int& writeH             [[buffer(9)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint d                           [[thread_index_in_threadgroup]]
) {
#ifdef KD_GLIMMER_CACHE
    kd_glimmer_merge(partialM, partialL, partialO, gate, out, outH, writeH,
        ulong(tg.y) * nQ + tg.x, numSplits, d);
#else
    int qh = int(tg.x);
    int b = int(tg.y);
    int baseS = (b * nQ + qh) * numSplits;
    float mMax = -1e30f;
    for (int s = 0; s < numSplits; ++s) {
        if (partialL[baseS + s] > 0.0f) {
            mMax = max(mMax, partialM[baseS + s]);
        }
    }
    float lTot = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < numSplits; ++s) {
        float ls = partialL[baseS + s];
        if (ls > 0.0f) {
            float w = exp(partialM[baseS + s] - mMax);
            lTot += ls * w;
            acc += partialO[(ulong)(baseS + s) * uint(headDim) + d] * w;
        }
    }
    float a = (lTot > 0.0f) ? (acc / lTot) : 0.0f;
    ulong qOff = (ulong)(b * nQ + qh) * uint(headDim) + d;
    float g = gate[qOff];
    float res = a / (1.0f + exp(-g));
    out[qOff] = res;
    if (writeH != 0) outH[qOff] = half(res);
#endif
}

// =============================================================================
// Zero-sW, zero-loop-barrier register-tiled SIMD NVFP4 GEMV kernels for B=2..8.
// Uses packed uint2 weights + 16B uint4 (half8) activation loads + FP32 acc.
// Only TG memory is sLut[256] (1 KiB) loaded once before the K-loop.
// =============================================================================

template <uint EXACT_B>
inline void glimmer_nvfp4_gemv_bN_u2_1row_h(
    device const uchar* wCodes, device const uchar* wScales, float wGlobalScale,
    device const half* x, threadgroup const half2* sLut,
    uint row, uint cols, uint lane, thread float* outB
) {
#ifdef KD_GLIMMER_NVFP4
    float tile[1 * EXACT_B];
    kd_glimmer_project<EXACT_B, 1, false, false>(wCodes, wScales, wGlobalScale, nullptr, nullptr, 0.0f,
        x, sLut, row, cols, lane, tile);
    #pragma unroll
    for (uint b = 0; b < EXACT_B; ++b) {
        outB[b] = tile[b];
    }
#else
    uint groups = cols >> 4;
    uint cols8 = cols >> 3;
    device const uchar* rowC = wCodes + (ulong)row * (cols >> 1);
    device const uchar* rowS = wScales + (ulong)row * groups;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);

    float acc[EXACT_B];
    #pragma unroll
    for (uint b = 0u; b < EXACT_B; ++b) acc[b] = 0.0f;
    for (uint g = lane; g < groups; g += 32u) {
        uint2 c = *reinterpret_cast<device const uint2*>(rowC + (g << 3));
        half sc = glimmer_decode_ue4m3_h(rowS[g]);
        uint b8 = g << 1;
        {
            half4 a0 = half4(sLut[c.x & 255u], sLut[(c.x >> 8) & 255u]);
            half4 a1 = half4(sLut[(c.x >> 16) & 255u], sLut[c.x >> 24]);
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) {
                uint4 v = x8[(ulong)b * cols8 + b8];
                acc[b] += float((dot(a0, as_type<half4>(v.xy)) + dot(a1, as_type<half4>(v.zw))) * sc);
            }
        }
        {
            half4 a2 = half4(sLut[c.y & 255u], sLut[(c.y >> 8) & 255u]);
            half4 a3 = half4(sLut[(c.y >> 16) & 255u], sLut[c.y >> 24]);
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) {
                uint4 v = x8[(ulong)b * cols8 + b8 + 1u];
                acc[b] += float((dot(a2, as_type<half4>(v.xy)) + dot(a3, as_type<half4>(v.zw))) * sc);
            }
        }
    }
    #pragma unroll
    for (uint b = 0u; b < EXACT_B; ++b) outB[b] = simd_sum(acc[b]) * wGlobalScale;
#endif
}

template <uint EXACT_B>
inline void glimmer_nvfp4_gemv_bN_u2_2row_h(
    device const uchar* wCodes, device const uchar* wScales, float wGlobalScale,
    device const half* x, threadgroup const half2* sLut,
    uint row0, uint row1, uint cols, uint lane,
    thread float* outB0, thread float* outB1
) {
#ifdef KD_GLIMMER_NVFP4
    float tile[2 * EXACT_B];
    kd_glimmer_project<EXACT_B, 2, false, false>(wCodes, wScales, wGlobalScale, nullptr, nullptr, 0.0f,
        x, sLut, row0, cols, lane, tile);
    #pragma unroll
    for (uint b = 0; b < EXACT_B; ++b) {
        outB0[b] = tile[0 * EXACT_B + b];
        outB1[b] = tile[1 * EXACT_B + b];
    }
#else
    uint groups = cols >> 4;
    uint cs = cols >> 1;
    uint cols8 = cols >> 3;
    device const uchar* rC0 = wCodes + (ulong)row0 * cs;
    device const uchar* rS0 = wScales + (ulong)row0 * groups;
    device const uchar* rC1 = wCodes + (ulong)row1 * cs;
    device const uchar* rS1 = wScales + (ulong)row1 * groups;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);

    float f0[EXACT_B], f1[EXACT_B];
    #pragma unroll
    for (uint b = 0u; b < EXACT_B; ++b) { f0[b] = 0.0f; f1[b] = 0.0f; }
    for (uint g = lane; g < groups; g += 32u) {
        uint2 c0 = *reinterpret_cast<device const uint2*>(rC0 + (g << 3));
        uint2 c1 = *reinterpret_cast<device const uint2*>(rC1 + (g << 3));
        half sc0 = glimmer_decode_ue4m3_h(rS0[g]);
        half sc1 = glimmer_decode_ue4m3_h(rS1[g]);
        uint b8 = g << 1;
        {
            half4 a00 = half4(sLut[c0.x & 255u], sLut[(c0.x >> 8) & 255u]);
            half4 a01 = half4(sLut[(c0.x >> 16) & 255u], sLut[c0.x >> 24]);
            half4 a10 = half4(sLut[c1.x & 255u], sLut[(c1.x >> 8) & 255u]);
            half4 a11 = half4(sLut[(c1.x >> 16) & 255u], sLut[c1.x >> 24]);
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) {
                uint4 v = x8[(ulong)b * cols8 + b8];
                half4 x0 = as_type<half4>(v.xy);
                half4 x1 = as_type<half4>(v.zw);
                f0[b] += float((dot(a00, x0) + dot(a01, x1)) * sc0);
                f1[b] += float((dot(a10, x0) + dot(a11, x1)) * sc1);
            }
        }
        {
            half4 a02 = half4(sLut[c0.y & 255u], sLut[(c0.y >> 8) & 255u]);
            half4 a03 = half4(sLut[(c0.y >> 16) & 255u], sLut[c0.y >> 24]);
            half4 a12 = half4(sLut[c1.y & 255u], sLut[(c1.y >> 8) & 255u]);
            half4 a13 = half4(sLut[(c1.y >> 16) & 255u], sLut[c1.y >> 24]);
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) {
                uint4 v = x8[(ulong)b * cols8 + b8 + 1u];
                half4 x2 = as_type<half4>(v.xy);
                half4 x3 = as_type<half4>(v.zw);
                f0[b] += float((dot(a02, x2) + dot(a03, x3)) * sc0);
                f1[b] += float((dot(a12, x2) + dot(a13, x3)) * sc1);
            }
        }
    }
    #pragma unroll
    for (uint b = 0u; b < EXACT_B; ++b) {
        outB0[b] = simd_sum(f0[b]) * wGlobalScale;
        outB1[b] = simd_sum(f1[b]) * wGlobalScale;
    }
#endif
}

template <uint EXACT_B>
inline void glimmer_nvfp4_gemv_bN_u2_4row_h(
    device const uchar* wCodes, device const uchar* wScales, float wGlobalScale,
    device const half* x, threadgroup const half2* sLut,
    uint row0, uint cols, uint lane,
    thread float* outB0, thread float* outB1, thread float* outB2, thread float* outB3
) {
#ifdef KD_GLIMMER_NVFP4
    float tile[4 * EXACT_B];
    kd_glimmer_project<EXACT_B, 4, false, false>(wCodes, wScales, wGlobalScale, nullptr, nullptr, 0.0f,
        x, sLut, row0, cols, lane, tile);
    #pragma unroll
    for (uint b = 0; b < EXACT_B; ++b) {
        outB0[b] = tile[0 * EXACT_B + b];
        outB1[b] = tile[1 * EXACT_B + b];
        outB2[b] = tile[2 * EXACT_B + b];
        outB3[b] = tile[3 * EXACT_B + b];
    }
#else
    uint groups = cols >> 4;
    uint cs = cols >> 1;
    uint cols8 = cols >> 3;
    device const uchar* rC0 = wCodes + (ulong)row0 * cs;
    device const uchar* rS0 = wScales + (ulong)row0 * groups;
    device const uchar* rC1 = rC0 + cs; device const uchar* rS1 = rS0 + groups;
    device const uchar* rC2 = rC1 + cs; device const uchar* rS2 = rS1 + groups;
    device const uchar* rC3 = rC2 + cs; device const uchar* rS3 = rS2 + groups;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);

    float f0[EXACT_B], f1[EXACT_B], f2[EXACT_B], f3[EXACT_B];
    #pragma unroll
    for (uint b = 0u; b < EXACT_B; ++b) { f0[b] = 0.0f; f1[b] = 0.0f; f2[b] = 0.0f; f3[b] = 0.0f; }
    for (uint g = lane; g < groups; g += 32u) {
        uint2 c0 = *reinterpret_cast<device const uint2*>(rC0 + (g << 3));
        uint2 c1 = *reinterpret_cast<device const uint2*>(rC1 + (g << 3));
        uint2 c2 = *reinterpret_cast<device const uint2*>(rC2 + (g << 3));
        uint2 c3 = *reinterpret_cast<device const uint2*>(rC3 + (g << 3));
        half sc0 = glimmer_decode_ue4m3_h(rS0[g]);
        half sc1 = glimmer_decode_ue4m3_h(rS1[g]);
        half sc2 = glimmer_decode_ue4m3_h(rS2[g]);
        half sc3 = glimmer_decode_ue4m3_h(rS3[g]);
        uint b8 = g << 1;
        {
            half4 a00 = half4(sLut[c0.x & 255u], sLut[(c0.x >> 8) & 255u]);
            half4 a01 = half4(sLut[(c0.x >> 16) & 255u], sLut[c0.x >> 24]);
            half4 a10 = half4(sLut[c1.x & 255u], sLut[(c1.x >> 8) & 255u]);
            half4 a11 = half4(sLut[(c1.x >> 16) & 255u], sLut[c1.x >> 24]);
            half4 a20 = half4(sLut[c2.x & 255u], sLut[(c2.x >> 8) & 255u]);
            half4 a21 = half4(sLut[(c2.x >> 16) & 255u], sLut[c2.x >> 24]);
            half4 a30 = half4(sLut[c3.x & 255u], sLut[(c3.x >> 8) & 255u]);
            half4 a31 = half4(sLut[(c3.x >> 16) & 255u], sLut[c3.x >> 24]);
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) {
                uint4 v = x8[(ulong)b * cols8 + b8];
                half4 x0 = as_type<half4>(v.xy);
                half4 x1 = as_type<half4>(v.zw);
                f0[b] += float((dot(a00, x0) + dot(a01, x1)) * sc0);
                f1[b] += float((dot(a10, x0) + dot(a11, x1)) * sc1);
                f2[b] += float((dot(a20, x0) + dot(a21, x1)) * sc2);
                f3[b] += float((dot(a30, x0) + dot(a31, x1)) * sc3);
            }
        }
        {
            half4 a02 = half4(sLut[c0.y & 255u], sLut[(c0.y >> 8) & 255u]);
            half4 a03 = half4(sLut[(c0.y >> 16) & 255u], sLut[c0.y >> 24]);
            half4 a12 = half4(sLut[c1.y & 255u], sLut[(c1.y >> 8) & 255u]);
            half4 a13 = half4(sLut[(c1.y >> 16) & 255u], sLut[c1.y >> 24]);
            half4 a22 = half4(sLut[c2.y & 255u], sLut[(c2.y >> 8) & 255u]);
            half4 a23 = half4(sLut[(c2.y >> 16) & 255u], sLut[c2.y >> 24]);
            half4 a32 = half4(sLut[c3.y & 255u], sLut[(c3.y >> 8) & 255u]);
            half4 a33 = half4(sLut[(c3.y >> 16) & 255u], sLut[c3.y >> 24]);
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) {
                uint4 v = x8[(ulong)b * cols8 + b8 + 1u];
                half4 x2 = as_type<half4>(v.xy);
                half4 x3 = as_type<half4>(v.zw);
                f0[b] += float((dot(a02, x2) + dot(a03, x3)) * sc0);
                f1[b] += float((dot(a12, x2) + dot(a13, x3)) * sc1);
                f2[b] += float((dot(a22, x2) + dot(a23, x3)) * sc2);
                f3[b] += float((dot(a32, x2) + dot(a33, x3)) * sc3);
            }
        }
    }
    #pragma unroll
    for (uint b = 0u; b < EXACT_B; ++b) {
        outB0[b] = simd_sum(f0[b]) * wGlobalScale;
        outB1[b] = simd_sum(f1[b]) * wGlobalScale;
        outB2[b] = simd_sum(f2[b]) * wGlobalScale;
        outB3[b] = simd_sum(f3[b]) * wGlobalScale;
    }
#endif
}

template <uint EXACT_B>
inline void glimmer_nvfp4_gu_bN_u2_1row_h(
    device const uchar* gC, device const uchar* gS, float gScale,
    device const uchar* uC, device const uchar* uS, float uScale,
    device const half* x, device float* out, device half* outH, int writeH,
    threadgroup const half2* sLut, uint row, uint inter, uint cols, uint lane
) {
#ifdef KD_GLIMMER_NVFP4
    kd_glimmer_swiglu<EXACT_B, 1, false>(gC, gS, gScale, uC, uS, uScale,
        x, sLut, row, cols, lane, inter, out, outH, writeH);
#else
    uint groups = cols >> 4;
    uint cols8 = cols >> 3;
    ulong cOff = (ulong)row * (cols >> 1), sOff = (ulong)row * groups;
    device const uchar* grC = gC + cOff; device const uchar* grS = gS + sOff;
    device const uchar* urC = uC + cOff; device const uchar* urS = uS + sOff;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);

    float fg[EXACT_B], fu[EXACT_B];
    #pragma unroll
    for (uint b = 0u; b < EXACT_B; ++b) { fg[b] = 0.0f; fu[b] = 0.0f; }
    for (uint g = lane; g < groups; g += 32u) {
        uint2 cg = *reinterpret_cast<device const uint2*>(grC + (g << 3));
        uint2 cu = *reinterpret_cast<device const uint2*>(urC + (g << 3));
        half sg = glimmer_decode_ue4m3_h(grS[g]);
        half su = glimmer_decode_ue4m3_h(urS[g]);
        uint b8 = g << 1;
        {
            half4 g0 = half4(sLut[cg.x & 255u], sLut[(cg.x >> 8) & 255u]);
            half4 g1 = half4(sLut[(cg.x >> 16) & 255u], sLut[cg.x >> 24]);
            half4 u0 = half4(sLut[cu.x & 255u], sLut[(cu.x >> 8) & 255u]);
            half4 u1 = half4(sLut[(cu.x >> 16) & 255u], sLut[cu.x >> 24]);
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) {
                uint4 v = x8[(ulong)b * cols8 + b8];
                half4 x0 = as_type<half4>(v.xy);
                half4 x1 = as_type<half4>(v.zw);
                fg[b] += float((dot(g0, x0) + dot(g1, x1)) * sg);
                fu[b] += float((dot(u0, x0) + dot(u1, x1)) * su);
            }
        }
        {
            half4 g2 = half4(sLut[cg.y & 255u], sLut[(cg.y >> 8) & 255u]);
            half4 g3 = half4(sLut[(cg.y >> 16) & 255u], sLut[cg.y >> 24]);
            half4 u2 = half4(sLut[cu.y & 255u], sLut[(cu.y >> 8) & 255u]);
            half4 u3 = half4(sLut[(cu.y >> 16) & 255u], sLut[cu.y >> 24]);
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) {
                uint4 v = x8[(ulong)b * cols8 + b8 + 1u];
                half4 x2 = as_type<half4>(v.xy);
                half4 x3 = as_type<half4>(v.zw);
                fg[b] += float((dot(g2, x2) + dot(g3, x3)) * sg);
                fu[b] += float((dot(u2, x2) + dot(u3, x3)) * su);
            }
        }
    }
    #pragma unroll
    for (uint b = 0u; b < EXACT_B; ++b) {
        float gs = simd_sum(fg[b]) * gScale;
        float us = simd_sum(fu[b]) * uScale;
        if (lane == 0u) {
            float o = (gs / (1.0f + exp(-gs))) * us;
            ulong idx = (ulong)b * inter + row;
            out[idx] = o;
            if (writeH != 0) outH[idx] = half(o);
        }
    }
#endif
}

template <uint EXACT_B>
inline void glimmer_nvfp4_gu_bN_u2_2row_h(
    device const uchar* gC, device const uchar* gS, float gScale,
    device const uchar* uC, device const uchar* uS, float uScale,
    device const half* x, device float* out, device half* outH, int writeH,
    threadgroup const half2* sLut, uint row0, uint row1, uint inter, uint cols, uint lane
) {
#ifdef KD_GLIMMER_NVFP4
    kd_glimmer_swiglu<EXACT_B, 2, false>(gC, gS, gScale, uC, uS, uScale,
        x, sLut, row0, cols, lane, inter, out, outH, writeH);
#else
    uint groups = cols >> 4;
    uint cs = cols >> 1;
    uint cols8 = cols >> 3;
    ulong cOff0 = (ulong)row0 * cs, sOff0 = (ulong)row0 * groups;
    ulong cOff1 = (ulong)row1 * cs, sOff1 = (ulong)row1 * groups;
    device const uchar* grC0 = gC + cOff0; device const uchar* grS0 = gS + sOff0;
    device const uchar* urC0 = uC + cOff0; device const uchar* urS0 = uS + sOff0;
    device const uchar* grC1 = gC + cOff1; device const uchar* grS1 = gS + sOff1;
    device const uchar* urC1 = uC + cOff1; device const uchar* urS1 = uS + sOff1;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);

    float fg0[EXACT_B], fu0[EXACT_B], fg1[EXACT_B], fu1[EXACT_B];
    #pragma unroll
    for (uint b = 0u; b < EXACT_B; ++b) { fg0[b] = 0.0f; fu0[b] = 0.0f; fg1[b] = 0.0f; fu1[b] = 0.0f; }
    for (uint g = lane; g < groups; g += 32u) {
        uint2 cg0 = *reinterpret_cast<device const uint2*>(grC0 + (g << 3));
        uint2 cu0 = *reinterpret_cast<device const uint2*>(urC0 + (g << 3));
        uint2 cg1 = *reinterpret_cast<device const uint2*>(grC1 + (g << 3));
        uint2 cu1 = *reinterpret_cast<device const uint2*>(urC1 + (g << 3));
        half sg0 = glimmer_decode_ue4m3_h(grS0[g]);
        half su0 = glimmer_decode_ue4m3_h(urS0[g]);
        half sg1 = glimmer_decode_ue4m3_h(grS1[g]);
        half su1 = glimmer_decode_ue4m3_h(urS1[g]);
        uint b8 = g << 1;
        {
            half4 g00 = half4(sLut[cg0.x & 255u], sLut[(cg0.x >> 8) & 255u]);
            half4 g01 = half4(sLut[(cg0.x >> 16) & 255u], sLut[cg0.x >> 24]);
            half4 u00 = half4(sLut[cu0.x & 255u], sLut[(cu0.x >> 8) & 255u]);
            half4 u01 = half4(sLut[(cu0.x >> 16) & 255u], sLut[cu0.x >> 24]);
            half4 g10 = half4(sLut[cg1.x & 255u], sLut[(cg1.x >> 8) & 255u]);
            half4 g11 = half4(sLut[(cg1.x >> 16) & 255u], sLut[cg1.x >> 24]);
            half4 u10 = half4(sLut[cu1.x & 255u], sLut[(cu1.x >> 8) & 255u]);
            half4 u11 = half4(sLut[(cu1.x >> 16) & 255u], sLut[cu1.x >> 24]);
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) {
                uint4 v = x8[(ulong)b * cols8 + b8];
                half4 x0 = as_type<half4>(v.xy);
                half4 x1 = as_type<half4>(v.zw);
                fg0[b] += float((dot(g00, x0) + dot(g01, x1)) * sg0);
                fu0[b] += float((dot(u00, x0) + dot(u01, x1)) * su0);
                fg1[b] += float((dot(g10, x0) + dot(g11, x1)) * sg1);
                fu1[b] += float((dot(u10, x0) + dot(u11, x1)) * su1);
            }
        }
        {
            half4 g02 = half4(sLut[cg0.y & 255u], sLut[(cg0.y >> 8) & 255u]);
            half4 g03 = half4(sLut[(cg0.y >> 16) & 255u], sLut[cg0.y >> 24]);
            half4 u02 = half4(sLut[cu0.y & 255u], sLut[(cu0.y >> 8) & 255u]);
            half4 u03 = half4(sLut[(cu0.y >> 16) & 255u], sLut[cu0.y >> 24]);
            half4 g12 = half4(sLut[cg1.y & 255u], sLut[(cg1.y >> 8) & 255u]);
            half4 g13 = half4(sLut[(cg1.y >> 16) & 255u], sLut[cg1.y >> 24]);
            half4 u12 = half4(sLut[cu1.y & 255u], sLut[(cu1.y >> 8) & 255u]);
            half4 u13 = half4(sLut[(cu1.y >> 16) & 255u], sLut[cu1.y >> 24]);
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) {
                uint4 v = x8[(ulong)b * cols8 + b8 + 1u];
                half4 x2 = as_type<half4>(v.xy);
                half4 x3 = as_type<half4>(v.zw);
                fg0[b] += float((dot(g02, x2) + dot(g03, x3)) * sg0);
                fu0[b] += float((dot(u02, x2) + dot(u03, x3)) * su0);
                fg1[b] += float((dot(g12, x2) + dot(g13, x3)) * sg1);
                fu1[b] += float((dot(u12, x2) + dot(u13, x3)) * su1);
            }
        }
    }
    #pragma unroll
    for (uint b = 0u; b < EXACT_B; ++b) {
        float gs0 = simd_sum(fg0[b]) * gScale;
        float us0 = simd_sum(fu0[b]) * uScale;
        float gs1 = simd_sum(fg1[b]) * gScale;
        float us1 = simd_sum(fu1[b]) * uScale;
        if (lane == 0u) {
            float o0 = (gs0 / (1.0f + exp(-gs0))) * us0;
            float o1 = (gs1 / (1.0f + exp(-gs1))) * us1;
            ulong idx0 = (ulong)b * inter + row0;
            ulong idx1 = (ulong)b * inter + row1;
            out[idx0] = o0; out[idx1] = o1;
            if (writeH != 0) { outH[idx0] = half(o0); outH[idx1] = half(o1); }
        }
    }
#endif
}

template <uint EXACT_B>
inline void glimmer_gemm_bN_u2_2r_impl(
    device const uchar* wCodes, device const uchar* wScales, float wGlobalScale,
    device const half* x, device float* out, uint ru, uint cols,
    threadgroup const half2* sLut, uint tg, uint sg, uint nSG, uint lane
) {
    uint r0 = (tg * nSG + sg) << 1;
    if (r0 >= ru) return;
    if (r0 + 1u < ru) {
        float o0[EXACT_B], o1[EXACT_B];
        glimmer_nvfp4_gemv_bN_u2_2row_h<EXACT_B>(wCodes, wScales, wGlobalScale, x, sLut, r0, r0 + 1u, cols, lane, o0, o1);
        if (lane == 0u) {
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) { out[(ulong)b * ru + r0] = o0[b]; out[(ulong)b * ru + r0 + 1u] = o1[b]; }
        }
    } else {
        float o0[EXACT_B];
        glimmer_nvfp4_gemv_bN_u2_1row_h<EXACT_B>(wCodes, wScales, wGlobalScale, x, sLut, r0, cols, lane, o0);
        if (lane == 0u) {
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) out[(ulong)b * ru + r0] = o0[b];
        }
    }
}

template <uint EXACT_B>
inline void glimmer_gemm_bN_u2_4r_impl(
    device const uchar* wCodes, device const uchar* wScales, float wGlobalScale,
    device const half* x, device float* out, uint ru, uint cols,
    threadgroup const half2* sLut, uint tg, uint sg, uint nSG, uint lane
) {
    uint r0 = (tg * nSG + sg) << 2;
    if (r0 >= ru) return;
    if (r0 + 3u < ru) {
        float o0[EXACT_B], o1[EXACT_B], o2[EXACT_B], o3[EXACT_B];
        glimmer_nvfp4_gemv_bN_u2_4row_h<EXACT_B>(wCodes, wScales, wGlobalScale, x, sLut, r0, cols, lane, o0, o1, o2, o3);
        if (lane == 0u) {
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) {
                ulong off = (ulong)b * ru + r0;
                out[off] = o0[b]; out[off + 1u] = o1[b]; out[off + 2u] = o2[b]; out[off + 3u] = o3[b];
            }
        }
        return;
    }
    for (uint rr = r0; rr < ru && rr < r0 + 4u; ++rr) {
        float o0[EXACT_B];
        glimmer_nvfp4_gemv_bN_u2_1row_h<EXACT_B>(wCodes, wScales, wGlobalScale, x, sLut, rr, cols, lane, o0);
        if (lane == 0u) {
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) out[(ulong)b * ru + rr] = o0[b];
        }
    }
}

template <uint EXACT_B>
inline void glimmer_qkv_bN_u2_2r_impl(
    device const uchar* qC, device const uchar* qS, float qScale,
    device const uchar* kC, device const uchar* kS, float kScale,
    device const uchar* vC, device const uchar* vS, float vScale,
    device const uchar* gC, device const uchar* gS, float gScale,
    device const half* x,
    device float* outQ, device float* outK, device float* outV, device float* outGate,
    uint qd, uint kvd, uint cols,
    threadgroup const half2* sLut, uint tg, uint sg, uint nSG, uint lane
) {
    uint total = 2u * qd + 2u * kvd;
    uint gid0 = (tg * nSG + sg) << 1;
    if (gid0 >= total) return;
    device const uchar* wC0; device const uchar* wS0; float ws0; device float* dst0; uint row0, limit0;
    if (gid0 < qd) { wC0 = qC; wS0 = qS; ws0 = qScale; dst0 = outQ; row0 = gid0; limit0 = qd; }
    else if (gid0 < qd + kvd) { wC0 = kC; wS0 = kS; ws0 = kScale; dst0 = outK; row0 = gid0 - qd; limit0 = kvd; }
    else if (gid0 < qd + 2u * kvd) { wC0 = vC; wS0 = vS; ws0 = vScale; dst0 = outV; row0 = gid0 - (qd + kvd); limit0 = kvd; }
    else { wC0 = gC; wS0 = gS; ws0 = gScale; dst0 = outGate; row0 = gid0 - (qd + 2u * kvd); limit0 = qd; }
    if (row0 + 1u < limit0) {
        float o0[EXACT_B], o1[EXACT_B];
        glimmer_nvfp4_gemv_bN_u2_2row_h<EXACT_B>(wC0, wS0, ws0, x, sLut, row0, row0 + 1u, cols, lane, o0, o1);
        if (lane == 0u) {
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) { dst0[(ulong)b * limit0 + row0] = o0[b]; dst0[(ulong)b * limit0 + row0 + 1u] = o1[b]; }
        }
        return;
    }
    float o0[EXACT_B];
    glimmer_nvfp4_gemv_bN_u2_1row_h<EXACT_B>(wC0, wS0, ws0, x, sLut, row0, cols, lane, o0);
    if (lane == 0u) {
        #pragma unroll
        for (uint b = 0u; b < EXACT_B; ++b) dst0[(ulong)b * limit0 + row0] = o0[b];
    }
    uint gid1 = gid0 + 1u;
    if (gid1 < total) {
        device const uchar* wC1; device const uchar* wS1; float ws1; device float* dst1; uint row1, limit1;
        if (gid1 < qd) { wC1 = qC; wS1 = qS; ws1 = qScale; dst1 = outQ; row1 = gid1; limit1 = qd; }
        else if (gid1 < qd + kvd) { wC1 = kC; wS1 = kS; ws1 = kScale; dst1 = outK; row1 = gid1 - qd; limit1 = kvd; }
        else if (gid1 < qd + 2u * kvd) { wC1 = vC; wS1 = vS; ws1 = vScale; dst1 = outV; row1 = gid1 - (qd + kvd); limit1 = kvd; }
        else { wC1 = gC; wS1 = gS; ws1 = gScale; dst1 = outGate; row1 = gid1 - (qd + 2u * kvd); limit1 = qd; }
        float o1[EXACT_B];
        glimmer_nvfp4_gemv_bN_u2_1row_h<EXACT_B>(wC1, wS1, ws1, x, sLut, row1, cols, lane, o1);
        if (lane == 0u) {
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) dst1[(ulong)b * limit1 + row1] = o1[b];
        }
    }
}

template <uint EXACT_B>
inline void glimmer_qkv_bN_u2_4r_impl(
    device const uchar* qC, device const uchar* qS, float qScale,
    device const uchar* kC, device const uchar* kS, float kScale,
    device const uchar* vC, device const uchar* vS, float vScale,
    device const uchar* gC, device const uchar* gS, float gScale,
    device const half* x,
    device float* outQ, device float* outK, device float* outV, device float* outGate,
    uint qd, uint kvd, uint cols,
    threadgroup const half2* sLut, uint tg, uint sg, uint nSG, uint lane
) {
    uint total = 2u * qd + 2u * kvd;
    uint gid0 = (tg * nSG + sg) << 2;
    if (gid0 >= total) return;
    device const uchar* wC0; device const uchar* wS0; float ws0; device float* dst0; uint row0, limit0;
    if (gid0 < qd) { wC0 = qC; wS0 = qS; ws0 = qScale; dst0 = outQ; row0 = gid0; limit0 = qd; }
    else if (gid0 < qd + kvd) { wC0 = kC; wS0 = kS; ws0 = kScale; dst0 = outK; row0 = gid0 - qd; limit0 = kvd; }
    else if (gid0 < qd + 2u * kvd) { wC0 = vC; wS0 = vS; ws0 = vScale; dst0 = outV; row0 = gid0 - (qd + kvd); limit0 = kvd; }
    else { wC0 = gC; wS0 = gS; ws0 = gScale; dst0 = outGate; row0 = gid0 - (qd + 2u * kvd); limit0 = qd; }
    if (row0 + 3u < limit0) {
        float o0[EXACT_B], o1[EXACT_B], o2[EXACT_B], o3[EXACT_B];
        glimmer_nvfp4_gemv_bN_u2_4row_h<EXACT_B>(wC0, wS0, ws0, x, sLut, row0, cols, lane, o0, o1, o2, o3);
        if (lane == 0u) {
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) {
                ulong off = (ulong)b * limit0 + row0;
                dst0[off] = o0[b]; dst0[off + 1u] = o1[b]; dst0[off + 2u] = o2[b]; dst0[off + 3u] = o3[b];
            }
        }
        return;
    }
    for (uint k = 0u; k < 4u; ++k) {
        uint gid = gid0 + k;
        if (gid >= total) break;
        device const uchar* wC; device const uchar* wS; float ws; device float* dst; uint row, limit;
        if (gid < qd) { wC = qC; wS = qS; ws = qScale; dst = outQ; row = gid; limit = qd; }
        else if (gid < qd + kvd) { wC = kC; wS = kS; ws = kScale; dst = outK; row = gid - qd; limit = kvd; }
        else if (gid < qd + 2u * kvd) { wC = vC; wS = vS; ws = vScale; dst = outV; row = gid - (qd + kvd); limit = kvd; }
        else { wC = gC; wS = gS; ws = gScale; dst = outGate; row = gid - (qd + 2u * kvd); limit = qd; }
        float o0[EXACT_B];
        glimmer_nvfp4_gemv_bN_u2_1row_h<EXACT_B>(wC, wS, ws, x, sLut, row, cols, lane, o0);
        if (lane == 0u) {
            #pragma unroll
            for (uint b = 0u; b < EXACT_B; ++b) dst[(ulong)b * limit + row] = o0[b];
        }
    }
}

template <uint EXACT_B>
inline void glimmer_gu_bN_u2_2r_impl(
    device const uchar* gC, device const uchar* gS, float gScale,
    device const uchar* uC, device const uchar* uS, float uScale,
    device const half* x, device float* out, device half* outH, int writeH,
    uint iu, uint cols, threadgroup const half2* sLut, uint tg, uint sg, uint nSG, uint lane
) {
    uint r0 = (tg * nSG + sg) << 1;
    if (r0 >= iu) return;
    if (r0 + 1u < iu) glimmer_nvfp4_gu_bN_u2_2row_h<EXACT_B>(gC, gS, gScale, uC, uS, uScale, x, out, outH, writeH, sLut, r0, r0 + 1u, iu, cols, lane);
    else glimmer_nvfp4_gu_bN_u2_1row_h<EXACT_B>(gC, gS, gScale, uC, uS, uScale, x, out, outH, writeH, sLut, r0, iu, cols, lane);
}

template <uint EXACT_B>
inline void glimmer_lmhead_bN_u2_2r_impl(
    device const uchar* wCodes, device const uchar* wScales, float wGlobalScale,
    device const half* x, uint vu, uint cols,
    device float* blockBestVal, device int* blockBestIdx,
    threadgroup const half2* sLut, threadgroup float sBestV[8][8], threadgroup int sBestI[8][8],
    uint tg, uint ntg, uint sg, uint nSG, uint lane
) {
#ifdef KD_GLIMMER_VOCAB
    kd_vocab_project<EXACT_B, 2, false, 8>(KdGlimmerMatrix{wCodes, wScales, wGlobalScale},
        x, vu, cols, blockBestVal, blockBestIdx, sLut, sBestV[0], sBestI[0], tg, ntg, sg, nSG, lane);
#else
    float bv[EXACT_B]; int bi[EXACT_B];
    #pragma unroll
    for (uint b = 0u; b < EXACT_B; ++b) { bv[b] = -1e30f; bi[b] = 0x7fffffff; }
    uint stride = (ntg * nSG) << 1;
    for (uint r0 = (tg * nSG + sg) << 1; r0 < vu; r0 += stride) {
        if (r0 + 1u < vu) {
            float o0[EXACT_B], o1[EXACT_B];
            glimmer_nvfp4_gemv_bN_u2_2row_h<EXACT_B>(wCodes, wScales, wGlobalScale, x, sLut, r0, r0 + 1u, cols, lane, o0, o1);
            if (lane == 0u) {
                #pragma unroll
                for (uint b = 0u; b < EXACT_B; ++b) {
                    if (o0[b] > bv[b] || (o0[b] == bv[b] && int(r0) < bi[b])) { bv[b] = o0[b]; bi[b] = int(r0); }
                    if (o1[b] > bv[b] || (o1[b] == bv[b] && int(r0 + 1u) < bi[b])) { bv[b] = o1[b]; bi[b] = int(r0 + 1u); }
                }
            }
        } else {
            float o0[EXACT_B];
            glimmer_nvfp4_gemv_bN_u2_1row_h<EXACT_B>(wCodes, wScales, wGlobalScale, x, sLut, r0, cols, lane, o0);
            if (lane == 0u) {
                #pragma unroll
                for (uint b = 0u; b < EXACT_B; ++b) {
                    if (o0[b] > bv[b] || (o0[b] == bv[b] && int(r0) < bi[b])) { bv[b] = o0[b]; bi[b] = int(r0); }
                }
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint b = 0u; b < EXACT_B; ++b) { sBestV[sg][b] = bv[b]; sBestI[sg][b] = bi[b]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < EXACT_B) {
        float fv = sBestV[0][lane]; int fi = sBestI[0][lane];
        for (uint s = 1u; s < nSG; ++s) {
            float rv = sBestV[s][lane]; int ri = sBestI[s][lane];
            if (rv > fv || (rv == fv && ri < fi)) { fv = rv; fi = ri; }
        }
        ulong outOff = (ulong)lane * ntg + tg;
        blockBestVal[outOff] = fv;
        blockBestIdx[outOff] = fi;
    }
#endif
}

template <uint EXACT_B>
inline void glimmer_lmhead_bN_u2_4r_impl(
    device const uchar* wCodes, device const uchar* wScales, float wGlobalScale,
    device const half* x, uint vu, uint cols,
    device float* blockBestVal, device int* blockBestIdx,
    threadgroup const half2* sLut, threadgroup float sBestV[8][8], threadgroup int sBestI[8][8],
    uint tg, uint ntg, uint sg, uint nSG, uint lane
) {
#ifdef KD_GLIMMER_VOCAB
    kd_vocab_project<EXACT_B, 4, false, 8>(KdGlimmerMatrix{wCodes, wScales, wGlobalScale},
        x, vu, cols, blockBestVal, blockBestIdx, sLut, sBestV[0], sBestI[0], tg, ntg, sg, nSG, lane);
#else
    float bv[EXACT_B]; int bi[EXACT_B];
    #pragma unroll
    for (uint b = 0u; b < EXACT_B; ++b) { bv[b] = -1e30f; bi[b] = 0x7fffffff; }
    uint stride = (ntg * nSG) << 2;
    for (uint r0 = (tg * nSG + sg) << 2; r0 < vu; r0 += stride) {
        if (r0 + 3u < vu) {
            float o0[EXACT_B], o1[EXACT_B], o2[EXACT_B], o3[EXACT_B];
            glimmer_nvfp4_gemv_bN_u2_4row_h<EXACT_B>(wCodes, wScales, wGlobalScale, x, sLut, r0, cols, lane, o0, o1, o2, o3);
            if (lane == 0u) {
                #pragma unroll
                for (uint b = 0u; b < EXACT_B; ++b) {
                    if (o0[b] > bv[b] || (o0[b] == bv[b] && int(r0) < bi[b])) { bv[b] = o0[b]; bi[b] = int(r0); }
                    if (o1[b] > bv[b] || (o1[b] == bv[b] && int(r0 + 1u) < bi[b])) { bv[b] = o1[b]; bi[b] = int(r0 + 1u); }
                    if (o2[b] > bv[b] || (o2[b] == bv[b] && int(r0 + 2u) < bi[b])) { bv[b] = o2[b]; bi[b] = int(r0 + 2u); }
                    if (o3[b] > bv[b] || (o3[b] == bv[b] && int(r0 + 3u) < bi[b])) { bv[b] = o3[b]; bi[b] = int(r0 + 3u); }
                }
            }
        } else {
            for (uint rr = r0; rr < vu; ++rr) {
                float o0[EXACT_B];
                glimmer_nvfp4_gemv_bN_u2_1row_h<EXACT_B>(wCodes, wScales, wGlobalScale, x, sLut, rr, cols, lane, o0);
                if (lane == 0u) {
                    #pragma unroll
                    for (uint b = 0u; b < EXACT_B; ++b) {
                        if (o0[b] > bv[b] || (o0[b] == bv[b] && int(rr) < bi[b])) { bv[b] = o0[b]; bi[b] = int(rr); }
                    }
                }
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint b = 0u; b < EXACT_B; ++b) { sBestV[sg][b] = bv[b]; sBestI[sg][b] = bi[b]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < EXACT_B) {
        float fv = sBestV[0][lane]; int fi = sBestI[0][lane];
        for (uint s = 1u; s < nSG; ++s) {
            float rv = sBestV[s][lane]; int ri = sBestI[s][lane];
            if (rv > fv || (rv == fv && ri < fi)) { fv = rv; fi = ri; }
        }
        ulong outOff = (ulong)lane * ntg + tg;
        blockBestVal[outOff] = fv;
        blockBestIdx[outOff] = fi;
    }
#endif
}

// B=1..5 register-tiled 2-row/sg (16 rows/TG @ 8 warps).
kernel void glimmer_metal_nvfp4_gemm_b4_gemv_h(
    device const uchar* wCodes [[buffer(0)]], device const uchar* wScales [[buffer(1)]], constant float& wGlobalScale [[buffer(2)]],
    device const half* x [[buffer(3)]], device float* out [[buffer(4)]],
    constant int& rows [[buffer(5)]], constant int& cols [[buffer(6)]], constant int& B [[buffer(7)]], constant half2* lut256 [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint nSG [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], uint tsize [[threads_per_threadgroup]]
) {
    threadgroup half2 sLut[256]; for (uint i = tid; i < 256u; i += tsize) sLut[i] = lut256[i]; threadgroup_barrier(mem_flags::mem_threadgroup);
    switch (uint(B)) {
        case 1u: glimmer_gemm_bN_u2_2r_impl<1u>(wCodes,wScales,wGlobalScale,x,out,uint(rows),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 2u: glimmer_gemm_bN_u2_2r_impl<2u>(wCodes,wScales,wGlobalScale,x,out,uint(rows),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 3u: glimmer_gemm_bN_u2_2r_impl<3u>(wCodes,wScales,wGlobalScale,x,out,uint(rows),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 4u: glimmer_gemm_bN_u2_2r_impl<4u>(wCodes,wScales,wGlobalScale,x,out,uint(rows),uint(cols),sLut,tg,sg,nSG,lane); break;
        default: glimmer_gemm_bN_u2_2r_impl<5u>(wCodes,wScales,wGlobalScale,x,out,uint(rows),uint(cols),sLut,tg,sg,nSG,lane); break;
    }
}

kernel void glimmer_metal_nvfp4_qkv_gate_b4_gemv_h(
    device const uchar* qC [[buffer(0)]], device const uchar* qS [[buffer(1)]], constant float& qScale [[buffer(2)]],
    device const uchar* kC [[buffer(3)]], device const uchar* kS [[buffer(4)]], constant float& kScale [[buffer(5)]],
    device const uchar* vC [[buffer(6)]], device const uchar* vS [[buffer(7)]], constant float& vScale [[buffer(8)]],
    device const uchar* gC [[buffer(9)]], device const uchar* gS [[buffer(10)]], constant float& gScale [[buffer(11)]],
    device const half* x [[buffer(12)]], device float* outQ [[buffer(13)]], device float* outK [[buffer(14)]], device float* outV [[buffer(15)]], device float* outGate [[buffer(16)]],
    constant int& qDim [[buffer(17)]], constant int& kvDim [[buffer(18)]], constant int& cols [[buffer(19)]], constant int& B [[buffer(20)]], constant half2* lut256 [[buffer(21)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint nSG [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], uint tsize [[threads_per_threadgroup]]
) {
    threadgroup half2 sLut[256]; for (uint i = tid; i < 256u; i += tsize) sLut[i] = lut256[i]; threadgroup_barrier(mem_flags::mem_threadgroup);
    switch (uint(B)) {
        case 1u: glimmer_qkv_bN_u2_2r_impl<1u>(qC,qS,qScale,kC,kS,kScale,vC,vS,vScale,gC,gS,gScale,x,outQ,outK,outV,outGate,uint(qDim),uint(kvDim),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 2u: glimmer_qkv_bN_u2_2r_impl<2u>(qC,qS,qScale,kC,kS,kScale,vC,vS,vScale,gC,gS,gScale,x,outQ,outK,outV,outGate,uint(qDim),uint(kvDim),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 3u: glimmer_qkv_bN_u2_2r_impl<3u>(qC,qS,qScale,kC,kS,kScale,vC,vS,vScale,gC,gS,gScale,x,outQ,outK,outV,outGate,uint(qDim),uint(kvDim),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 4u: glimmer_qkv_bN_u2_2r_impl<4u>(qC,qS,qScale,kC,kS,kScale,vC,vS,vScale,gC,gS,gScale,x,outQ,outK,outV,outGate,uint(qDim),uint(kvDim),uint(cols),sLut,tg,sg,nSG,lane); break;
        default: glimmer_qkv_bN_u2_2r_impl<5u>(qC,qS,qScale,kC,kS,kScale,vC,vS,vScale,gC,gS,gScale,x,outQ,outK,outV,outGate,uint(qDim),uint(kvDim),uint(cols),sLut,tg,sg,nSG,lane); break;
    }
}

kernel void glimmer_metal_nvfp4_gate_up_swiglu_b4_gemv_h(
    device const uchar* gC [[buffer(0)]], device const uchar* gS [[buffer(1)]], constant float& gScale [[buffer(2)]],
    device const uchar* uC [[buffer(3)]], device const uchar* uS [[buffer(4)]], constant float& uScale [[buffer(5)]],
    device const half* x [[buffer(6)]], device float* out [[buffer(7)]],
    constant int& inter [[buffer(8)]], constant int& cols [[buffer(9)]], constant int& B [[buffer(10)]],
    constant half2* lut256 [[buffer(11)]], device half* outH [[buffer(12)]], constant int& writeH [[buffer(13)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint nSG [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], uint tsize [[threads_per_threadgroup]]
) {
    threadgroup half2 sLut[256]; for (uint i = tid; i < 256u; i += tsize) sLut[i] = lut256[i]; threadgroup_barrier(mem_flags::mem_threadgroup);
    switch (uint(B)) {
        case 1u: glimmer_gu_bN_u2_2r_impl<1u>(gC,gS,gScale,uC,uS,uScale,x,out,outH,writeH,uint(inter),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 2u: glimmer_gu_bN_u2_2r_impl<2u>(gC,gS,gScale,uC,uS,uScale,x,out,outH,writeH,uint(inter),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 3u: glimmer_gu_bN_u2_2r_impl<3u>(gC,gS,gScale,uC,uS,uScale,x,out,outH,writeH,uint(inter),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 4u: glimmer_gu_bN_u2_2r_impl<4u>(gC,gS,gScale,uC,uS,uScale,x,out,outH,writeH,uint(inter),uint(cols),sLut,tg,sg,nSG,lane); break;
        default: glimmer_gu_bN_u2_2r_impl<5u>(gC,gS,gScale,uC,uS,uScale,x,out,outH,writeH,uint(inter),uint(cols),sLut,tg,sg,nSG,lane); break;
    }
}

kernel void glimmer_metal_nvfp4_lmhead_argmax_b4_gemv_h(
    device const uchar* wCodes [[buffer(0)]], device const uchar* wScales [[buffer(1)]], constant float& wGlobalScale [[buffer(2)]],
    device const half* x [[buffer(3)]], constant int& vocab [[buffer(4)]], constant int& cols [[buffer(5)]], constant int& B [[buffer(6)]],
    device float* blockBestVal [[buffer(7)]], device int* blockBestIdx [[buffer(8)]], constant half2* lut256 [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint nSG [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], uint tsize [[threads_per_threadgroup]]
) {
    threadgroup half2 sLut[256]; threadgroup float sBestV[8][8]; threadgroup int sBestI[8][8];
    for (uint i = tid; i < 256u; i += tsize) sLut[i] = lut256[i]; threadgroup_barrier(mem_flags::mem_threadgroup);
    switch (uint(B)) {
        case 1u: glimmer_lmhead_bN_u2_2r_impl<1u>(wCodes,wScales,wGlobalScale,x,uint(vocab),uint(cols),blockBestVal,blockBestIdx,sLut,sBestV,sBestI,tg,ntg,sg,nSG,lane); break;
        case 2u: glimmer_lmhead_bN_u2_2r_impl<2u>(wCodes,wScales,wGlobalScale,x,uint(vocab),uint(cols),blockBestVal,blockBestIdx,sLut,sBestV,sBestI,tg,ntg,sg,nSG,lane); break;
        case 3u: glimmer_lmhead_bN_u2_2r_impl<3u>(wCodes,wScales,wGlobalScale,x,uint(vocab),uint(cols),blockBestVal,blockBestIdx,sLut,sBestV,sBestI,tg,ntg,sg,nSG,lane); break;
        default: glimmer_lmhead_bN_u2_2r_impl<4u>(wCodes,wScales,wGlobalScale,x,uint(vocab),uint(cols),blockBestVal,blockBestIdx,sLut,sBestV,sBestI,tg,ntg,sg,nSG,lane); break;
    }
}

// B=1..8 register-tiled 4-row/sg (32 rows/TG @ 8 warps) for GEMM/QKV/LMHead, 2-row/sg (4 matrices/sg) for GU.
kernel void glimmer_metal_nvfp4_gemm_b8_gemv_h(
    device const uchar* wCodes [[buffer(0)]], device const uchar* wScales [[buffer(1)]], constant float& wGlobalScale [[buffer(2)]],
    device const half* x [[buffer(3)]], device float* out [[buffer(4)]],
    constant int& rows [[buffer(5)]], constant int& cols [[buffer(6)]], constant int& B [[buffer(7)]], constant half2* lut256 [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint nSG [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], uint tsize [[threads_per_threadgroup]]
) {
    threadgroup half2 sLut[256]; for (uint i = tid; i < 256u; i += tsize) sLut[i] = lut256[i]; threadgroup_barrier(mem_flags::mem_threadgroup);
    switch (uint(B)) {
        case 1u: glimmer_gemm_bN_u2_4r_impl<1u>(wCodes,wScales,wGlobalScale,x,out,uint(rows),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 2u: glimmer_gemm_bN_u2_4r_impl<2u>(wCodes,wScales,wGlobalScale,x,out,uint(rows),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 3u: glimmer_gemm_bN_u2_4r_impl<3u>(wCodes,wScales,wGlobalScale,x,out,uint(rows),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 4u: glimmer_gemm_bN_u2_4r_impl<4u>(wCodes,wScales,wGlobalScale,x,out,uint(rows),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 5u: glimmer_gemm_bN_u2_4r_impl<5u>(wCodes,wScales,wGlobalScale,x,out,uint(rows),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 6u: glimmer_gemm_bN_u2_4r_impl<6u>(wCodes,wScales,wGlobalScale,x,out,uint(rows),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 7u: glimmer_gemm_bN_u2_4r_impl<7u>(wCodes,wScales,wGlobalScale,x,out,uint(rows),uint(cols),sLut,tg,sg,nSG,lane); break;
        default: glimmer_gemm_bN_u2_4r_impl<8u>(wCodes,wScales,wGlobalScale,x,out,uint(rows),uint(cols),sLut,tg,sg,nSG,lane); break;
    }
}

kernel void glimmer_metal_nvfp4_qkv_gate_b8_gemv_h(
    device const uchar* qC [[buffer(0)]], device const uchar* qS [[buffer(1)]], constant float& qScale [[buffer(2)]],
    device const uchar* kC [[buffer(3)]], device const uchar* kS [[buffer(4)]], constant float& kScale [[buffer(5)]],
    device const uchar* vC [[buffer(6)]], device const uchar* vS [[buffer(7)]], constant float& vScale [[buffer(8)]],
    device const uchar* gC [[buffer(9)]], device const uchar* gS [[buffer(10)]], constant float& gScale [[buffer(11)]],
    device const half* x [[buffer(12)]], device float* outQ [[buffer(13)]], device float* outK [[buffer(14)]], device float* outV [[buffer(15)]], device float* outGate [[buffer(16)]],
    constant int& qDim [[buffer(17)]], constant int& kvDim [[buffer(18)]], constant int& cols [[buffer(19)]], constant int& B [[buffer(20)]], constant half2* lut256 [[buffer(21)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint nSG [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], uint tsize [[threads_per_threadgroup]]
) {
    threadgroup half2 sLut[256]; for (uint i = tid; i < 256u; i += tsize) sLut[i] = lut256[i]; threadgroup_barrier(mem_flags::mem_threadgroup);
    switch (uint(B)) {
        case 1u: glimmer_qkv_bN_u2_4r_impl<1u>(qC,qS,qScale,kC,kS,kScale,vC,vS,vScale,gC,gS,gScale,x,outQ,outK,outV,outGate,uint(qDim),uint(kvDim),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 2u: glimmer_qkv_bN_u2_4r_impl<2u>(qC,qS,qScale,kC,kS,kScale,vC,vS,vScale,gC,gS,gScale,x,outQ,outK,outV,outGate,uint(qDim),uint(kvDim),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 3u: glimmer_qkv_bN_u2_4r_impl<3u>(qC,qS,qScale,kC,kS,kScale,vC,vS,vScale,gC,gS,gScale,x,outQ,outK,outV,outGate,uint(qDim),uint(kvDim),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 4u: glimmer_qkv_bN_u2_4r_impl<4u>(qC,qS,qScale,kC,kS,kScale,vC,vS,vScale,gC,gS,gScale,x,outQ,outK,outV,outGate,uint(qDim),uint(kvDim),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 5u: glimmer_qkv_bN_u2_4r_impl<5u>(qC,qS,qScale,kC,kS,kScale,vC,vS,vScale,gC,gS,gScale,x,outQ,outK,outV,outGate,uint(qDim),uint(kvDim),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 6u: glimmer_qkv_bN_u2_4r_impl<6u>(qC,qS,qScale,kC,kS,kScale,vC,vS,vScale,gC,gS,gScale,x,outQ,outK,outV,outGate,uint(qDim),uint(kvDim),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 7u: glimmer_qkv_bN_u2_4r_impl<7u>(qC,qS,qScale,kC,kS,kScale,vC,vS,vScale,gC,gS,gScale,x,outQ,outK,outV,outGate,uint(qDim),uint(kvDim),uint(cols),sLut,tg,sg,nSG,lane); break;
        default: glimmer_qkv_bN_u2_4r_impl<8u>(qC,qS,qScale,kC,kS,kScale,vC,vS,vScale,gC,gS,gScale,x,outQ,outK,outV,outGate,uint(qDim),uint(kvDim),uint(cols),sLut,tg,sg,nSG,lane); break;
    }
}

kernel void glimmer_metal_nvfp4_gate_up_swiglu_b8_gemv_h(
    device const uchar* gC [[buffer(0)]], device const uchar* gS [[buffer(1)]], constant float& gScale [[buffer(2)]],
    device const uchar* uC [[buffer(3)]], device const uchar* uS [[buffer(4)]], constant float& uScale [[buffer(5)]],
    device const half* x [[buffer(6)]], device float* out [[buffer(7)]],
    constant int& inter [[buffer(8)]], constant int& cols [[buffer(9)]], constant int& B [[buffer(10)]],
    constant half2* lut256 [[buffer(11)]], device half* outH [[buffer(12)]], constant int& writeH [[buffer(13)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint nSG [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], uint tsize [[threads_per_threadgroup]]
) {
    threadgroup half2 sLut[256]; for (uint i = tid; i < 256u; i += tsize) sLut[i] = lut256[i]; threadgroup_barrier(mem_flags::mem_threadgroup);
    switch (uint(B)) {
        case 1u: glimmer_gu_bN_u2_2r_impl<1u>(gC,gS,gScale,uC,uS,uScale,x,out,outH,writeH,uint(inter),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 2u: glimmer_gu_bN_u2_2r_impl<2u>(gC,gS,gScale,uC,uS,uScale,x,out,outH,writeH,uint(inter),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 3u: glimmer_gu_bN_u2_2r_impl<3u>(gC,gS,gScale,uC,uS,uScale,x,out,outH,writeH,uint(inter),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 4u: glimmer_gu_bN_u2_2r_impl<4u>(gC,gS,gScale,uC,uS,uScale,x,out,outH,writeH,uint(inter),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 5u: glimmer_gu_bN_u2_2r_impl<5u>(gC,gS,gScale,uC,uS,uScale,x,out,outH,writeH,uint(inter),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 6u: glimmer_gu_bN_u2_2r_impl<6u>(gC,gS,gScale,uC,uS,uScale,x,out,outH,writeH,uint(inter),uint(cols),sLut,tg,sg,nSG,lane); break;
        case 7u: glimmer_gu_bN_u2_2r_impl<7u>(gC,gS,gScale,uC,uS,uScale,x,out,outH,writeH,uint(inter),uint(cols),sLut,tg,sg,nSG,lane); break;
        default: glimmer_gu_bN_u2_2r_impl<8u>(gC,gS,gScale,uC,uS,uScale,x,out,outH,writeH,uint(inter),uint(cols),sLut,tg,sg,nSG,lane); break;
    }
}

kernel void glimmer_metal_nvfp4_lmhead_argmax_b8_gemv_h(
    device const uchar* wCodes [[buffer(0)]], device const uchar* wScales [[buffer(1)]], constant float& wGlobalScale [[buffer(2)]],
    device const half* x [[buffer(3)]], constant int& vocab [[buffer(4)]], constant int& cols [[buffer(5)]], constant int& B [[buffer(6)]],
    device float* blockBestVal [[buffer(7)]], device int* blockBestIdx [[buffer(8)]], constant half2* lut256 [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint nSG [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], uint tsize [[threads_per_threadgroup]]
) {
    threadgroup half2 sLut[256]; threadgroup float sBestV[8][8]; threadgroup int sBestI[8][8];
    for (uint i = tid; i < 256u; i += tsize) sLut[i] = lut256[i]; threadgroup_barrier(mem_flags::mem_threadgroup);
    switch (uint(B)) {
        case 1u: glimmer_lmhead_bN_u2_4r_impl<1u>(wCodes,wScales,wGlobalScale,x,uint(vocab),uint(cols),blockBestVal,blockBestIdx,sLut,sBestV,sBestI,tg,ntg,sg,nSG,lane); break;
        case 2u: glimmer_lmhead_bN_u2_4r_impl<2u>(wCodes,wScales,wGlobalScale,x,uint(vocab),uint(cols),blockBestVal,blockBestIdx,sLut,sBestV,sBestI,tg,ntg,sg,nSG,lane); break;
        case 3u: glimmer_lmhead_bN_u2_4r_impl<3u>(wCodes,wScales,wGlobalScale,x,uint(vocab),uint(cols),blockBestVal,blockBestIdx,sLut,sBestV,sBestI,tg,ntg,sg,nSG,lane); break;
        case 4u: glimmer_lmhead_bN_u2_4r_impl<4u>(wCodes,wScales,wGlobalScale,x,uint(vocab),uint(cols),blockBestVal,blockBestIdx,sLut,sBestV,sBestI,tg,ntg,sg,nSG,lane); break;
        case 5u: glimmer_lmhead_bN_u2_4r_impl<5u>(wCodes,wScales,wGlobalScale,x,uint(vocab),uint(cols),blockBestVal,blockBestIdx,sLut,sBestV,sBestI,tg,ntg,sg,nSG,lane); break;
        case 6u: glimmer_lmhead_bN_u2_4r_impl<6u>(wCodes,wScales,wGlobalScale,x,uint(vocab),uint(cols),blockBestVal,blockBestIdx,sLut,sBestV,sBestI,tg,ntg,sg,nSG,lane); break;
        case 7u: glimmer_lmhead_bN_u2_4r_impl<7u>(wCodes,wScales,wGlobalScale,x,uint(vocab),uint(cols),blockBestVal,blockBestIdx,sLut,sBestV,sBestI,tg,ntg,sg,nSG,lane); break;
        default: glimmer_lmhead_bN_u2_4r_impl<8u>(wCodes,wScales,wGlobalScale,x,uint(vocab),uint(cols),blockBestVal,blockBestIdx,sLut,sBestV,sBestI,tg,ntg,sg,nSG,lane); break;
    }
}

// Gather arbitrary rows from a [B, cols] FP32 matrix into a contiguous [numRows, cols]
// buffer so sparse LM-head only normalizes and projects requested logitRows.
kernel void glimmer_metal_gather_rows_f32(
    device const float* src          [[buffer(0)]],
    device float* dst                [[buffer(1)]],
    device const int* rowIdx         [[buffer(2)]],
    constant int& cols               [[buffer(3)]],
    constant int& numRows            [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    int col4 = int(gid.x) << 2;
    int r = int(gid.y);
    if (r >= numRows || col4 >= cols) return;
    int srcRow = rowIdx[r];
    device const float* s = src + (ulong)srcRow * (ulong)cols + (ulong)col4;
    device float* d = dst + (ulong)r * (ulong)cols + (ulong)col4;
    if ((cols & 3) == 0 && col4 + 3 < cols) {
        *reinterpret_cast<device float4*>(d) = *reinterpret_cast<device const float4*>(s);
    } else {
        for (int j = 0; j < 4 && col4 + j < cols; ++j) {
            d[j] = s[j];
        }
    }
}

// ============================================================================
// Wave 4 Track 1: Block-Table PagedAttention Full-Attention Kernels (blockSize=16)
// physRow = blockTable[slotIdx * maxBlocksPerSlot + (pos >> 4)] * 16 + (pos & 15)
// ============================================================================

inline void glimmer_append_q4_head_phys(
    device float* q, device float* k, device const float* v,
    device uchar* kCodes, device ushort* kScales,
    device uchar* vCodes, device ushort* vScales,
    device const float2* ropeTable, int maxRoPEPos,
    int nQ, int nKV, int headDim, int pos, int physRow,
    float ropeTheta, float qkScale, float eps,
    uint bid, uint lane, threadgroup float* sK, threadgroup float* sV
) {
#ifdef KD_GLIMMER_CACHE
    kd_glimmer_append(KdQ4Writer{kCodes, kScales, vCodes, vScales}, q, k, v,
        ropeTable, maxRoPEPos, pos, physRow, nQ, nKV, ropeTheta, qkScale, eps, bid, lane);
#else
    bool isQ = (int(bid) < nQ);
    int head = isQ ? int(bid) : (int(bid) - nQ);
    int off = head * headDim;
    uint i0 = lane << 1;
    uint i1 = i0 + 1u;
    uint j0 = i0 + 64u;

    device float* src = isQ ? (q + off) : (k + off);
    float2 lo = *reinterpret_cast<device const float2*>(src + i0);
    float2 hi = *reinterpret_cast<device const float2*>(src + j0);
    float ss = simd_sum(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
    float inv = rsqrt(ss * (1.0f / 128.0f) + eps);
    float x0 = lo.x * inv, x1 = lo.y * inv;
    float y0 = hi.x * inv, y1 = hi.y * inv;

    if (ropeTheta > 0.0f) {
        float2 cs0, cs1;
        if (pos < maxRoPEPos) {
            device const float2* rp = ropeTable + (ulong)pos * 64ul;
            cs0 = rp[i0];
            cs1 = rp[i1];
        } else {
            float f0 = float(pos) / pow(ropeTheta, float(2u * i0) * (1.0f / 128.0f));
            float f1 = float(pos) / pow(ropeTheta, float(2u * i1) * (1.0f / 128.0f));
            cs0 = float2(cos(f0), sin(f0));
            cs1 = float2(cos(f1), sin(f1));
        }
        float nx0 = x0 * cs0.x - y0 * cs0.y;
        float ny0 = x0 * cs0.y + y0 * cs0.x;
        float nx1 = x1 * cs1.x - y1 * cs1.y;
        float ny1 = x1 * cs1.y + y1 * cs1.x;
        x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
    }

    if (isQ) {
        *reinterpret_cast<device float2*>(q + off + i0) = float2(x0 * qkScale, x1 * qkScale);
        *reinterpret_cast<device float2*>(q + off + j0) = float2(y0 * qkScale, y1 * qkScale);
    } else {
        sK[i0] = x0; sK[i1] = x1;
        sK[j0] = y0; sK[j0 + 1u] = y1;
        float2 vlo = *reinterpret_cast<device const float2*>(v + off + i0);
        float2 vhi = *reinterpret_cast<device const float2*>(v + off + j0);
        sV[i0] = vlo.x; sV[i1] = vlo.y;
        sV[j0] = vhi.x; sV[j0 + 1u] = vhi.y;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint dBase = lane << 2;
        uint grp = lane >> 2;
        ulong cBase = (ulong)physRow * uint(nKV * 64) + uint(head * 64) + (lane << 1);
        ulong sBase = (ulong)physRow * uint(nKV * 8) + uint(head * 8) + grp;
        float4 kv = float4(sK[dBase], sK[dBase + 1u], sK[dBase + 2u], sK[dBase + 3u]);
        float4 vv = float4(sV[dBase], sV[dBase + 1u], sV[dBase + 2u], sV[dBase + 3u]);
        ushort ksOut = 0, vsOut = 0;
        ushort pkK = glimmer_metal_q4_pack4(kv, &ksOut, lane);
        ushort pkV = glimmer_metal_q4_pack4(vv, &vsOut, lane);
        *reinterpret_cast<device ushort*>(kCodes + cBase) = pkK;
        *reinterpret_cast<device ushort*>(vCodes + cBase) = pkV;
        if ((lane & 3u) == 0u) {
            kScales[sBase] = ksOut;
            vScales[sBase] = vsOut;
        }
    }
#endif
}

kernel void glimmer_metal_qk_norm_rope_kv_append_paged(
    device float* q                  [[buffer(0)]],
    device float* k                  [[buffer(1)]],
    device const float* v            [[buffer(2)]],
    device half* kCache              [[buffer(3)]],
    device half* vCache              [[buffer(4)]],
    device const float2* ropeTable   [[buffer(5)]],
    constant int& maxRoPEPos         [[buffer(6)]],
    constant int& nQ                 [[buffer(7)]],
    constant int& nKV                [[buffer(8)]],
    constant int& headDim            [[buffer(9)]],
    device const int* dSlotMeta      [[buffer(10)]],
    device const int* blockTable     [[buffer(11)]],
    constant float& ropeTheta        [[buffer(12)]],
    constant float& qkScale          [[buffer(13)]],
    constant float& eps              [[buffer(14)]],
    constant int& maxBlocksPerSlot   [[buffer(15)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    int b = int(tg.y);
    int slotIdx = dSlotMeta[b * 2 + 0];
    int pos = dSlotMeta[b * 2 + 1];
#ifdef KD_GLIMMER_CACHE
    ulong qOff = ulong(b) * nQ * headDim, kvOff = ulong(b) * nKV * headDim;
    ulong row = (ulong(blockTable[slotIdx * maxBlocksPerSlot + (pos >> 4)]) << 4) + (pos & 15);
    kd_glimmer_append(KdHalfWriter{kCache, vCache}, q + qOff, k + kvOff, v + kvOff,
        ropeTable, maxRoPEPos, pos, row, nQ, nKV, ropeTheta, qkScale, eps, tg.x, lane);
#else
    int bid = int(tg.x);
    bool isQ = (bid < nQ);
    int head = isQ ? bid : (bid - nQ);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int off = head * headDim;
    ulong rowOff = isQ ? ((ulong)b * uint(qDim) + uint(off)) : ((ulong)b * uint(kvDim) + uint(off));
    uint i0 = lane << 1;
    uint i1 = i0 + 1u;
    uint j0 = i0 + 64u;

    device float* src = isQ ? (q + rowOff) : (k + rowOff);
    float2 lo = *reinterpret_cast<device const float2*>(src + i0);
    float2 hi = *reinterpret_cast<device const float2*>(src + j0);
    float ss = simd_sum(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
    float inv = rsqrt(ss * (1.0f / 128.0f) + eps);
    float x0 = lo.x * inv, x1 = lo.y * inv;
    float y0 = hi.x * inv, y1 = hi.y * inv;

    if (ropeTheta > 0.0f) {
        float2 cs0, cs1;
        if (pos < maxRoPEPos) {
            device const float2* rp = ropeTable + (ulong)pos * 64u;
            cs0 = rp[i0];
            cs1 = rp[i1];
        } else {
            float f0 = float(pos) / pow(ropeTheta, float(2u * i0) * (1.0f / 128.0f));
            float f1 = float(pos) / pow(ropeTheta, float(2u * i1) * (1.0f / 128.0f));
            cs0 = float2(cos(f0), sin(f0));
            cs1 = float2(cos(f1), sin(f1));
        }
        float nx0 = x0 * cs0.x - y0 * cs0.y;
        float ny0 = x0 * cs0.y + y0 * cs0.x;
        float nx1 = x1 * cs1.x - y1 * cs1.y;
        float ny1 = x1 * cs1.y + y1 * cs1.x;
        x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
    }

    if (isQ) {
        *reinterpret_cast<device float2*>(q + rowOff + i0) = float2(x0 * qkScale, x1 * qkScale);
        *reinterpret_cast<device float2*>(q + rowOff + j0) = float2(y0 * qkScale, y1 * qkScale);
    } else {
        int blk = blockTable[slotIdx * maxBlocksPerSlot + (pos >> 4)];
        int physRow = (blk << 4) + (pos & 15);
        ulong cBase = (ulong)physRow * uint(kvDim) + uint(off);
        *reinterpret_cast<device half2*>(kCache + cBase + i0) = half2(half(x0), half(x1));
        *reinterpret_cast<device half2*>(kCache + cBase + j0) = half2(half(y0), half(y1));
        float2 vlo = *reinterpret_cast<device const float2*>(v + rowOff + i0);
        float2 vhi = *reinterpret_cast<device const float2*>(v + rowOff + j0);
        *reinterpret_cast<device half2*>(vCache + cBase + i0) = half2(half(vlo.x), half(vlo.y));
        *reinterpret_cast<device half2*>(vCache + cBase + j0) = half2(half(vhi.x), half(vhi.y));
    }
#endif
}

kernel void glimmer_metal_gqa_decode_gate_paged(
    device const float* q            [[buffer(0)]],
    device const float* gate         [[buffer(1)]],
    device const half* kCache        [[buffer(2)]],
    device const half* vCache        [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& nQ                 [[buffer(5)]],
    constant int& nKV                [[buffer(6)]],
    constant int& headDim            [[buffer(7)]],
    device const int* dSlotMeta      [[buffer(8)]],
    device const int* blockTable     [[buffer(9)]],
    constant int& isSliding          [[buffer(10)]],
    constant int& slidingWindow      [[buffer(11)]],
    constant float& attnScale        [[buffer(12)]],
    device half* outH                [[buffer(13)]],
    constant int& writeH             [[buffer(14)]],
    constant int& maxBlocksPerSlot   [[buffer(15)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    (void)isSliding; (void)slidingWindow;
    int b = int(tg.y);
    int slotIdx = dSlotMeta[b * 2 + 0];
    int pos = dSlotMeta[b * 2 + 1];
    int qh = int(tg.x);
    int kvh = qh / (nQ / nKV);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int dBase = int(lane) << 2;
    ulong qOff = (ulong)b * uint(qDim) + uint(qh * headDim + dBase);
    int kvOff = kvh * headDim + dBase;
    float4 qv = *reinterpret_cast<device const float4*>(q + qOff) * attnScale;

    int slotCap = maxBlocksPerSlot << 4;
    int seqLen = pos + 1;
    int activeLen = min(seqLen, slotCap);
    int startPos = seqLen - activeLen;
    device const int* bt = blockTable + slotIdx * maxBlocksPerSlot;

    float m = -1e30f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
#ifdef KD_GLIMMER_ATTENTION
    KdGlimmerHalf cache = {kCache, vCache, uint(kvDim), uint(kvOff)};
    kd_glimmer_attend<true>(cache, qv, uint(startPos), uint(activeLen),
        0, uint(slotCap), bt, m, l, acc);
#else
    for (int i = 0; i < activeLen; ++i) {
        int p = startPos + i;
        int physRow = (bt[p >> 4] << 4) + (p & 15);
        ulong base = (ulong)physRow * uint(kvDim) + uint(kvOff);
        float4 kf = float4(*reinterpret_cast<device const half4*>(kCache + base));
        float sc = simd_sum(dot(qv, kf));
        float newM = max(sc, m);
        float alpha = exp(m - newM);
        float beta = exp(sc - newM);
        float4 vf = float4(*reinterpret_cast<device const half4*>(vCache + base));
        l = l * alpha + beta;
        acc = acc * alpha + beta * vf;
        m = newM;
    }
#endif

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float4 gv = *reinterpret_cast<device const float4*>(gate + qOff);
    float4 res = (acc * invL) / (1.0f + exp(-gv));
    *reinterpret_cast<device float4*>(out + qOff) = res;
    if (writeH != 0) *reinterpret_cast<device half4*>(outH + qOff) = half4(res);
}

kernel void glimmer_metal_gqa_decode_split_paged(
    device const float* q            [[buffer(0)]],
    device const half* kCache        [[buffer(1)]],
    device const half* vCache        [[buffer(2)]],
    device float* partialM           [[buffer(3)]],
    device float* partialL           [[buffer(4)]],
    device float* partialO           [[buffer(5)]],
    constant int& nQ                 [[buffer(6)]],
    constant int& nKV                [[buffer(7)]],
    constant int& headDim            [[buffer(8)]],
    device const int* dSlotMeta      [[buffer(9)]],
    constant int& numSplits          [[buffer(10)]],
    device const int* blockTable     [[buffer(11)]],
    constant int& isSliding          [[buffer(12)]],
    constant int& slidingWindow      [[buffer(13)]],
    constant float& attnScale        [[buffer(14)]],
    constant int& maxBlocksPerSlot   [[buffer(15)]],
    uint3 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    (void)isSliding; (void)slidingWindow;
    int split = int(tg.x);
    int qh = int(tg.y) * 4 + int(sg);
    int b = int(tg.z);
    if (qh >= nQ) return;

    int slotIdx = dSlotMeta[b * 2 + 0];
    int pos = dSlotMeta[b * 2 + 1];
    int slotCap = maxBlocksPerSlot << 4;
    int seqLen = pos + 1;
    int activeLen = min(seqLen, slotCap);
    int startPos = seqLen - activeLen;

    int perSplit = (activeLen + numSplits - 1) / numSplits;
    int sStart = split * perSplit;
    int sEnd = min(sStart + perSplit, activeLen);
    int pIdx = (b * nQ + qh) * numSplits + split;
    if (sStart >= sEnd) {
        if (lane == 0u) {
            partialM[pIdx] = -1e30f;
            partialL[pIdx] = 0.0f;
        }
        return;
    }

    int kvh = qh / (nQ / nKV);
    int dBase = int(lane) << 2;
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    ulong qOff = (ulong)b * uint(qDim) + uint(qh * headDim + dBase);
    int kvOff = kvh * headDim + dBase;
    device const int* bt = blockTable + slotIdx * maxBlocksPerSlot;
    float4 qv = *reinterpret_cast<device const float4*>(q + qOff) * attnScale;

    float m = -1e30f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
#ifdef KD_GLIMMER_ATTENTION
    KdGlimmerHalf cache = {kCache, vCache, uint(kvDim), uint(kvOff)};
    kd_glimmer_attend<true>(cache, qv, uint(startPos + sStart), uint(sEnd - sStart),
        0, uint(slotCap), bt, m, l, acc);
#else
    for (int i = sStart; i < sEnd; ++i) {
        int p = startPos + i;
        int physRow = (bt[p >> 4] << 4) + (p & 15);
        ulong base = (ulong)physRow * uint(kvDim) + uint(kvOff);
        float4 kf = float4(*reinterpret_cast<device const half4*>(kCache + base));
        float sc = simd_sum(dot(qv, kf));
        float newM = max(sc, m);
        float alpha = exp(m - newM);
        float beta = exp(sc - newM);
        float4 vf = float4(*reinterpret_cast<device const half4*>(vCache + base));
        l = l * alpha + beta;
        acc = acc * alpha + beta * vf;
        m = newM;
    }
#endif

    if (lane == 0u) {
        partialM[pIdx] = m;
        partialL[pIdx] = l;
    }
    *reinterpret_cast<device float4*>(partialO + (ulong)pIdx * uint(headDim) + uint(dBase)) = acc;
}

kernel void glimmer_metal_qk_norm_rope_kv_append_q4_paged(
    device float* q                  [[buffer(0)]],
    device float* k                  [[buffer(1)]],
    device const float* v            [[buffer(2)]],
    device uchar* kCodes             [[buffer(3)]],
    device ushort* kScales           [[buffer(4)]],
    device uchar* vCodes             [[buffer(5)]],
    device ushort* vScales           [[buffer(6)]],
    device const float2* ropeTable   [[buffer(7)]],
    constant int& maxRoPEPos         [[buffer(8)]],
    constant int& nQ                 [[buffer(9)]],
    constant int& nKV                [[buffer(10)]],
    constant int& headDim            [[buffer(11)]],
    device const int* dSlotMeta      [[buffer(12)]],
    device const int* blockTable     [[buffer(13)]],
    constant float& ropeTheta        [[buffer(14)]],
    constant float& qkScale          [[buffer(15)]],
    constant float& eps              [[buffer(16)]],
    constant int& maxBlocksPerSlot   [[buffer(17)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup float sK[128], sV[128];
    int b = int(tg.y);
    int slotIdx = dSlotMeta[b * 2 + 0];
    int pos = dSlotMeta[b * 2 + 1];
    int blk = blockTable[slotIdx * maxBlocksPerSlot + (pos >> 4)];
    int physRow = (blk << 4) + (pos & 15);
    ulong qOff = (ulong)b * uint(nQ * headDim);
    ulong kvOff = (ulong)b * uint(nKV * headDim);
    glimmer_append_q4_head_phys(q + qOff, k + kvOff, v + kvOff,
                                kCodes, kScales, vCodes, vScales,
                                ropeTable, maxRoPEPos, nQ, nKV, headDim, pos, physRow,
                                ropeTheta, qkScale, eps, tg.x, lane, sK, sV);
}

kernel void glimmer_metal_gqa_decode_gate_q4_paged(
    device const float* q            [[buffer(0)]],
    device const float* gate         [[buffer(1)]],
    device const uchar* kCodes       [[buffer(2)]],
    device const ushort* kScales     [[buffer(3)]],
    device const uchar* vCodes       [[buffer(4)]],
    device const ushort* vScales     [[buffer(5)]],
    device float* out                [[buffer(6)]],
    constant int& nQ                 [[buffer(7)]],
    constant int& nKV                [[buffer(8)]],
    constant int& headDim            [[buffer(9)]],
    device const int* dSlotMeta      [[buffer(10)]],
    device const int* blockTable     [[buffer(11)]],
    constant float& attnScale        [[buffer(12)]],
    device half* outH                [[buffer(13)]],
    constant int& writeH             [[buffer(14)]],
    constant int& maxBlocksPerSlot   [[buffer(15)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    int b = int(tg.y);
    int slotIdx = dSlotMeta[b * 2 + 0];
    int pos = dSlotMeta[b * 2 + 1];
    int slotCap = maxBlocksPerSlot << 4;
    int seqLen = pos + 1;
    int activeLen = min(seqLen, slotCap);
    int startPos = seqLen - activeLen;
    int kvh = int(tg.x) / (nQ / nKV);
    ulong qOff = ((ulong)b * uint(nQ) + tg.x) * uint(headDim) + (lane << 2);
    float4 qv = *reinterpret_cast<device const float4*>(q + qOff) * attnScale;
    device const int* bt = blockTable + slotIdx * maxBlocksPerSlot;
    float m = -1e30f, l = 0.0f;
    float4 acc = float4(0.0f);
#ifdef KD_GLIMMER_ATTENTION
    KdGlimmerQ4 cache = {kCodes, kScales, vCodes, vScales, uint(nKV), uint(kvh), lane};
    kd_glimmer_attend<true>(cache, qv, uint(startPos), uint(activeLen),
        0, uint(slotCap), bt, m, l, acc);
#else
    for (int i = 0; i < activeLen; ++i) {
        int p = startPos + i;
        int physRow = (bt[p >> 4] << 4) + (p & 15);
        ulong kv = (ulong)physRow * uint(nKV) + uint(kvh);
        ulong cb = kv * 64u + (lane << 1);
        ulong sb = kv * 8u + (lane >> 2);
        ushort pkK = *reinterpret_cast<device const ushort*>(kCodes + cb);
        float4 kf = glimmer_metal_q4_unpack4(pkK, kScales[sb]);
        float sc = simd_sum(dot(qv, kf));
        float newM = max(sc, m);
        float alpha = exp(m - newM);
        float beta = exp(sc - newM);
        ushort pkV = *reinterpret_cast<device const ushort*>(vCodes + cb);
        float4 vf = glimmer_metal_q4_unpack4(pkV, vScales[sb]);
        l = l * alpha + beta;
        acc = acc * alpha + beta * vf;
        m = newM;
    }
#endif
    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float4 gv = *reinterpret_cast<device const float4*>(gate + qOff);
    float4 res = (acc * invL) / (1.0f + exp(-gv));
    *reinterpret_cast<device float4*>(out + qOff) = res;
    if (writeH != 0) *reinterpret_cast<device half4*>(outH + qOff) = half4(res);
}

kernel void glimmer_metal_gqa_decode_split_q4_paged(
    device const float* q            [[buffer(0)]],
    device const uchar* kCodes       [[buffer(1)]],
    device const ushort* kScales     [[buffer(2)]],
    device const uchar* vCodes       [[buffer(3)]],
    device const ushort* vScales     [[buffer(4)]],
    device float* partialM           [[buffer(5)]],
    device float* partialL           [[buffer(6)]],
    device float* partialO           [[buffer(7)]],
    constant int& nQ                 [[buffer(8)]],
    constant int& nKV                [[buffer(9)]],
    constant int& headDim            [[buffer(10)]],
    device const int* dSlotMeta      [[buffer(11)]],
    constant int& numSplits          [[buffer(12)]],
    device const int* blockTable     [[buffer(13)]],
    constant float& attnScale        [[buffer(14)]],
    constant int& maxBlocksPerSlot   [[buffer(15)]],
    uint3 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    int split = int(tg.x);
    int qh = int(tg.y) * 4 + int(sg);
    int b = int(tg.z);
    if (qh >= nQ) return;

    int slotIdx = dSlotMeta[b * 2 + 0];
    int pos = dSlotMeta[b * 2 + 1];
    int slotCap = maxBlocksPerSlot << 4;
    int seqLen = pos + 1;
    int activeLen = min(seqLen, slotCap);
    int startPos = seqLen - activeLen;

    int perSplit = (activeLen + numSplits - 1) / numSplits;
    int sStart = split * perSplit;
    int sEnd = min(sStart + perSplit, activeLen);
    int pIdx = (b * nQ + qh) * numSplits + split;
    if (sStart >= sEnd) {
        if (lane == 0u) {
            partialM[pIdx] = -1e30f;
            partialL[pIdx] = 0.0f;
        }
        return;
    }

    int kvh = qh / (nQ / nKV);
    uint dBase = lane << 2;
    uint grp = lane >> 2;
    ulong codeStride = ulong(nKV * 64);
    ulong scaleStride = ulong(nKV * 8);
    ulong kcOff = ulong(kvh * 64) + ulong(lane << 1);
    ulong ksOff = ulong(kvh * 8) + ulong(grp);
    ulong qOff = ((ulong)b * uint(nQ) + uint(qh)) * uint(headDim) + dBase;
    device const int* bt = blockTable + slotIdx * maxBlocksPerSlot;
    float4 qv = *reinterpret_cast<device const float4*>(q + qOff) * attnScale;

    float m = -1e30f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
#ifdef KD_GLIMMER_ATTENTION
    KdGlimmerQ4 cache = {kCodes, kScales, vCodes, vScales, uint(nKV), uint(kvh), lane};
    kd_glimmer_attend<true>(cache, qv, uint(startPos + sStart), uint(sEnd - sStart),
        0, uint(slotCap), bt, m, l, acc);
#else
    for (int i = sStart; i < sEnd; ++i) {
        int p = startPos + i;
        int physRow = (bt[p >> 4] << 4) + (p & 15);
        ulong cb = (ulong)physRow * codeStride + kcOff;
        ulong sb = (ulong)physRow * scaleStride + ksOff;
        ushort pkK = *reinterpret_cast<device const ushort*>(kCodes + cb);
        float4 kf = glimmer_metal_q4_unpack4(pkK, kScales[sb]);
        float sc = simd_sum(dot(qv, kf));
        float newM = max(sc, m);
        float alpha = exp(m - newM);
        float beta = exp(sc - newM);
        ushort pkV = *reinterpret_cast<device const ushort*>(vCodes + cb);
        float4 vf = glimmer_metal_q4_unpack4(pkV, vScales[sb]);
        l = l * alpha + beta;
        acc = acc * alpha + beta * vf;
        m = newM;
    }
#endif

    if (lane == 0u) {
        partialM[pIdx] = m;
        partialL[pIdx] = l;
    }
    *reinterpret_cast<device float4*>(partialO + (ulong)pIdx * uint(headDim) + dBase) = acc;
}
