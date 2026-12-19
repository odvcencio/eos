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

// 2) Weightless embed RMSNorm (in-place on x) + layer 0 GemmaRMSNorm(1 + wNext) into out.
// Dispatch: 1 TG of 256/512 threads.
kernel void glimmer_metal_embed_norm_prenorm(
    device float* x                  [[buffer(0)]],
    device const float* wNext        [[buffer(1)]],
    device float* out                [[buffer(2)]],
    constant int& n                  [[buffer(3)]],
    constant float& eps              [[buffer(4)]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint tsize                       [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup float wSum[16];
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
    float inv2 = rsqrt(glimmer_tg_sum_512(sum2, tid, tsize, sg, lane, wSum) / float(nu) + eps);
    for (uint i = tid; i < nu; i += tsize) {
        out[i] = x[i] * inv2 * (1.0f + wNext[i]);
    }
}

// 3) Fused post-norm (1+wPost, postEps) + residual add + next pre-norm.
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
    uint tid                         [[thread_position_in_threadgroup]],
    uint tsize                       [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup float wSum[16];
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
        float invPre = rsqrt(glimmer_tg_sum_512(sumNext, tid, tsize, sg, lane, wSum) / float(nu) + preEps);
        k = 0u;
        for (uint i = tid; i < nu; i += 512u) {
            float wn = wNext[i];
            float sc = (addOneNext != 0) ? (1.0f + wn) : wn;
            out[i] = resR[k] * invPre * sc;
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
    float invPre = rsqrt(glimmer_tg_sum_512(sumNext, tid, tsize, sg, lane, wSum) / float(nu) + preEps);
    for (uint i = tid; i < nu; i += tsize) {
        float wn = wNext[i];
        float sc = (addOneNext != 0) ? (1.0f + wn) : wn;
        out[i] = residual[i] * invPre * sc;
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
        int slot = (isSliding != 0) ? (pos % slidingWindow) : (pos % maxSlots);
        int cBase = slot * kvDim + off;
        *reinterpret_cast<device half2*>(kCache + cBase + i0) = half2(half(x0), half(x1));
        *reinterpret_cast<device half2*>(kCache + cBase + j0) = half2(half(y0), half(y1));
        float2 vlo = *reinterpret_cast<device const float2*>(v + off + i0);
        float2 vhi = *reinterpret_cast<device const float2*>(v + off + j0);
        *reinterpret_cast<device half2*>(vCache + cBase + i0) = half2(half(vlo.x), half(vlo.y));
        *reinterpret_cast<device half2*>(vCache + cBase + j0) = half2(half(vhi.x), half(vhi.y));
    }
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

    for (int i = sStart; i < sEnd; ++i) {
        int pos = startPos + i;
        int slot = pos % cap;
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

    if (lane == 0u) {
        partialM[pIdx] = m;
        partialL[pIdx] = l;
    }
    *reinterpret_cast<device float4*>(partialO + (ulong)pIdx * headDim + dBase) = acc;
}

// 11) Split-KV merge + sigmoid output gate.
// Grid: nQ, Threads/TG: headDim (128).
kernel void glimmer_metal_gqa_decode_merge_gate_dev(
    device const float* partialM     [[buffer(0)]],
    device const float* partialL     [[buffer(1)]],
    device const float* partialO     [[buffer(2)]],
    device const float* gate         [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant int& headDim            [[buffer(5)]],
    constant int& numSplits          [[buffer(6)]],
    uint qh                          [[threadgroup_position_in_grid]],
    uint d                           [[thread_position_in_threadgroup]]
) {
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
    out[qOff] = a / (1.0f + exp(-g));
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

// 13) Batched RMSNorm / GemmaRMSNorm.
kernel void glimmer_metal_rmsnorm_batch(
    device const float* x            [[buffer(0)]],
    device const float* w            [[buffer(1)]],
    device float* out                [[buffer(2)]],
    constant int& n                  [[buffer(3)]],
    constant float& eps              [[buffer(4)]],
    constant int& hasW               [[buffer(5)]],
    constant int& addOne             [[buffer(6)]],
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
    float sum = 0.0f;
    for (uint i = tid; i < nu; i += tsize) {
        float v = xr[i];
        sum = fma(v, v, sum);
    }
    float inv = rsqrt(glimmer_tg_sum_512(sum, tid, tsize, sg, lane, wSum) / float(nu) + eps);
    for (uint i = tid; i < nu; i += tsize) {
        float sc = 1.0f;
        if (hasW != 0) sc = (addOne != 0) ? (1.0f + w[i]) : w[i];
        outr[i] = xr[i] * inv * sc;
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
        int slot = (isSliding != 0) ? (pos % slidingWindow) : (pos % maxSlots);
        int cBase = slot * kvDim + off;
        *reinterpret_cast<device half2*>(kCache + cBase + i0) = half2(half(x0), half(x1));
        *reinterpret_cast<device half2*>(kCache + cBase + j0) = half2(half(y0), half(y1));
        float2 vlo = *reinterpret_cast<device const float2*>(v + rowOff + i0);
        float2 vhi = *reinterpret_cast<device const float2*>(v + rowOff + j0);
        *reinterpret_cast<device half2*>(vCache + cBase + i0) = half2(half(vlo.x), half(vlo.y));
        *reinterpret_cast<device half2*>(vCache + cBase + j0) = half2(half(vhi.x), half(vhi.y));
    }
}

// 19) Batched causal GQA + output gate (skips b >= dVerifyState[1]).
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
    for (int i = 0; i < activeLen; ++i) {
        int pos = startPos + i;
        int slot = pos % cap;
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

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float4 gv = *reinterpret_cast<device const float4*>(gate + qOff);
    float4 res = (acc * invL) / (1.0f + exp(-gv));
    *reinterpret_cast<device float4*>(out + qOff) = res;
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
    threadgroup float sK[128];
    threadgroup float sV[128];
    int pos = dState[0];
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

    if (lane == 0u) {
        partialM[pIdx] = m;
        partialL[pIdx] = l;
    }
    *reinterpret_cast<device float4*>(partialO + ulong(pIdx * headDim) + dBase) = acc;
}
