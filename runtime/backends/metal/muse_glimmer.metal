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
        int slot = pos % maxSlots;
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

// ============================================================================
// Metal 4 Tuned Path: 256-entry half2 LUT + half4 activations (B=1) and
// hardware simdgroup_half8x8 MMA K=64 tiled kernels (B<=8, 7.19x faster!).
// ============================================================================

inline half glimmer_decode_ue4m3_h(uchar raw) {
    return half(glimmer_decode_ue4m3(raw));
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
        half4 a1 = half4(sLut[(c.x >> 16) & 255u], sLut[(c.x >> 24) & 255u]);
        half4 a2 = half4(sLut[c.y & 255u], sLut[(c.y >> 8) & 255u]);
        half4 a3 = half4(sLut[(c.y >> 16) & 255u], sLut[(c.y >> 24) & 255u]);
        half s = dot(a0, x4[b4]) + dot(a1, x4[b4 + 1u]) + dot(a2, x4[b4 + 2u]) + dot(a3, x4[b4 + 3u]);
        acc += float(s * sc);
    }
    return simd_sum(acc) * wGlobalScale;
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

// 25) Tuned B=1 GEMV (8 simdgroups/TG, 256 thr, TG half2 LUT256, half4 x).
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
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half2 sLut[256];
    sLut[tid] = lut256[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = tg * 8u + sg;
    if (row >= uint(rows)) return;
    float v = glimmer_nvfp4_gemv_row_h(wCodes, wScales, wGlobalScale, x, sLut, row, uint(cols), lane);
    if (lane == 0u) out[row] = v;
}

// 26) Tuned B=1 fused Q+K+V+Gate GEMV (8 sg/TG, TG LUT256, half4 x).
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
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half2 sLut[256];
    sLut[tid] = lut256[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gid = tg * 8u + sg;
    uint qd = uint(qDim), kvd = uint(kvDim);
    if (gid >= 2u * qd + 2u * kvd) return;
    device const uchar* wC;
    device const uchar* wS;
    float ws;
    device float* dst;
    uint row;
    if (gid < qd) { wC = qC; wS = qS; ws = qScale; dst = outQ; row = gid; }
    else if (gid < qd + kvd) { wC = kC; wS = kS; ws = kScale; dst = outK; row = gid - qd; }
    else if (gid < qd + 2u * kvd) { wC = vC; wS = vS; ws = vScale; dst = outV; row = gid - (qd + kvd); }
    else { wC = gC; wS = gS; ws = gScale; dst = outGate; row = gid - (qd + 2u * kvd); }
    float v = glimmer_nvfp4_gemv_row_h(wC, wS, ws, x, sLut, row, uint(cols), lane);
    if (lane == 0u) dst[row] = v;
}

// 27) Tuned B=1 fused MLP Gate+Up+SwiGLU GEMV (8 sg/TG, TG LUT256, half4 x read once).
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
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half2 sLut[256];
    sLut[tid] = lut256[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = tg * 8u + sg;
    if (row >= uint(inter)) return;
    uint groups = uint(cols) >> 4;
    ulong cOff = (ulong)row * (uint(cols) >> 1);
    ulong sOff = (ulong)row * groups;
    device const uchar* grC = gC + cOff;
    device const uchar* grS = gS + sOff;
    device const uchar* urC = uC + cOff;
    device const uchar* urS = uS + sOff;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    float accG = 0.0f, accU = 0.0f;
    for (uint g = lane; g < groups; g += 32u) {
        uint2 cg = *reinterpret_cast<device const uint2*>(grC + (g << 3));
        uint2 cu = *reinterpret_cast<device const uint2*>(urC + (g << 3));
        half sgv = glimmer_decode_ue4m3_h(grS[g]);
        half suv = glimmer_decode_ue4m3_h(urS[g]);
        uint b4 = g << 2;
        half4 x0 = x4[b4], x1 = x4[b4 + 1u], x2 = x4[b4 + 2u], x3 = x4[b4 + 3u];
        half4 ga0 = half4(sLut[cg.x & 255u], sLut[(cg.x >> 8) & 255u]);
        half4 ga1 = half4(sLut[(cg.x >> 16) & 255u], sLut[(cg.x >> 24) & 255u]);
        half4 ga2 = half4(sLut[cg.y & 255u], sLut[(cg.y >> 8) & 255u]);
        half4 ga3 = half4(sLut[(cg.y >> 16) & 255u], sLut[(cg.y >> 24) & 255u]);
        half4 ua0 = half4(sLut[cu.x & 255u], sLut[(cu.x >> 8) & 255u]);
        half4 ua1 = half4(sLut[(cu.x >> 16) & 255u], sLut[(cu.x >> 24) & 255u]);
        half4 ua2 = half4(sLut[cu.y & 255u], sLut[(cu.y >> 8) & 255u]);
        half4 ua3 = half4(sLut[(cu.y >> 16) & 255u], sLut[(cu.y >> 24) & 255u]);
        accG += float((dot(ga0, x0) + dot(ga1, x1) + dot(ga2, x2) + dot(ga3, x3)) * sgv);
        accU += float((dot(ua0, x0) + dot(ua1, x1) + dot(ua2, x2) + dot(ua3, x3)) * suv);
    }
    accG = simd_sum(accG);
    accU = simd_sum(accU);
    if (lane == 0u) {
        float gv = accG * gScale;
        float uv = accU * uScale;
        out[row] = (gv / (1.0f + exp(-gv))) * uv;
    }
}

// 28) Tuned 2-stage persistent-grid lm_head + greedy argmax (8 sg/TG, TG LUT256, half4 x).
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
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup half2 sLut[256];
    threadgroup float sVal[8];
    threadgroup int sIdx[8];
    sLut[tid] = lut256[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint stride = ntg * 8u;
    uint vu = uint(vocab);
    float bestV = -1e30f;
    int bestI = 0x7fffffff;
    for (uint row = tg * 8u + sg; row < vu; row += stride) {
        float v = glimmer_nvfp4_gemv_row_h(wCodes, wScales, wGlobalScale, x, sLut, row, uint(cols), lane);
        if (lane == 0u) {
            if (v > bestV || (v == bestV && int(row) < bestI)) { bestV = v; bestI = int(row); }
        }
    }
    if (lane == 0u) { sVal[sg] = bestV; sIdx[sg] = bestI; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sVal[0]; int bi = sIdx[0];
        for (uint i = 1u; i < 8u; ++i) {
            if (sVal[i] > bv || (sVal[i] == bv && sIdx[i] < bi)) { bv = sVal[i]; bi = sIdx[i]; }
        }
        blockBestVal[tg] = bv;
        blockBestIdx[tg] = bi;
    }
}

// Helper: 64 rows x 8 tokens hardware simdgroup_half8x8 K=64 GEMM tile (4 sg/TG, 128 thr, 16 rows/sg).
inline void glimmer_mma_b8_k64_16r(
    device const uchar* wCodes,
    device const uchar* wScales,
    float wGlobalScale,
    device const half* x,
    device float* out,
    uint rBase,
    uint rows,
    uint cols,
    uint B,
    threadgroup const half2* sLut,
    threadgroup half (*sW)[16 * 64],
    threadgroup half* sX,
    threadgroup float (*sO)[128],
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
    for (uint kBlk = 0; kBlk < p64; ++kBlk) {
        uint bIdx = tid >> 4;
        uint kQ = tid & 15u;
        uint kb = kQ << 2;
        if (bIdx < B) {
            half4 xv = *reinterpret_cast<device const half4*>(x + (ulong)bIdx * cols + (kBlk << 6) + kb);
            sX[(kb + 0u) * 8u + bIdx] = xv.x;
            sX[(kb + 1u) * 8u + bIdx] = xv.y;
            sX[(kb + 2u) * 8u + bIdx] = xv.z;
            sX[(kb + 3u) * 8u + bIdx] = xv.w;
        } else {
            sX[(kb + 0u) * 8u + bIdx] = 0.0h;
            sX[(kb + 1u) * 8u + bIdx] = 0.0h;
            sX[(kb + 2u) * 8u + bIdx] = 0.0h;
            sX[(kb + 3u) * 8u + bIdx] = 0.0h;
        }
        uint grp = (kBlk << 2) + gLocal;
        {
            half sc = glimmer_decode_ue4m3_h(rS0[grp]);
            uint2 pk = *reinterpret_cast<device const uint2*>(rC0 + (grp << 3));
            threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sW[sg][rLocal * 64u + gLocal * 16u]);
            d[0] = sLut[pk.x & 255u] * sc; d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[(pk.x >> 24) & 255u] * sc;
            d[4] = sLut[pk.y & 255u] * sc; d[5] = sLut[(pk.y >> 8) & 255u] * sc;
            d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[(pk.y >> 24) & 255u] * sc;
        }
        {
            half sc = glimmer_decode_ue4m3_h(rS1[grp]);
            uint2 pk = *reinterpret_cast<device const uint2*>(rC1 + (grp << 3));
            threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sW[sg][(rLocal + 8u) * 64u + gLocal * 16u]);
            d[0] = sLut[pk.x & 255u] * sc; d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[(pk.x >> 24) & 255u] * sc;
            d[4] = sLut[pk.y & 255u] * sc; d[5] = sLut[(pk.y >> 8) & 255u] * sc;
            d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[(pk.y >> 24) & 255u] * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB;
            simdgroup_load(mB, &sX[kk * 8u], 8);
            simdgroup_load(mA0, &sW[sg][kk], 64);
            simdgroup_load(mA1, &sW[sg][8u * 64u + kk], 64);
            simdgroup_multiply_accumulate(acc0, mA0, mB, acc0);
            simdgroup_multiply_accumulate(acc1, mA1, mB, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc0, &sO[sg][0], 8);
    simdgroup_store(acc1, &sO[sg][64], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 128u; i += 32u) {
        uint rr = rBase + (i >> 3);
        uint bb = i & 7u;
        if (rr < rows && bb < B) out[(ulong)bb * rows + rr] = sO[sg][i] * wGlobalScale;
    }
}

// 29) Hardware simdgroup_half8x8 B<=8 GEMM (7.19x faster than scalar b8!). Grid: (ceil(rows/64)), Thr: 128.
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
    threadgroup half sX[64 * 8];
    threadgroup float sO[4][128];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rBase = tg * 64u + sg * 16u;
    glimmer_mma_b8_k64_16r(wCodes, wScales, wGlobalScale, x, out, rBase, uint(rows), uint(cols), min(uint(B), 8u), sLut, sW, sX, sO, sg, lane, tid);
}

inline void glimmer_mma_qkv_tile(
    device const uchar* qC, device const uchar* qS, float qScale,
    device const uchar* kC, device const uchar* kS, float kScale,
    device const uchar* vC, device const uchar* vS, float vScale,
    device const uchar* gC, device const uchar* gS, float gScale,
    device const half* x, device float* outQ, device float* outK,
    device float* outV, device float* outGate,
    uint qd, uint kvd, uint cols, uint validB, uint tgRow,
    threadgroup const half2* sLut, threadgroup half (*sW)[16 * 64],
    threadgroup half* sX, threadgroup float (*sO)[128],
    uint sg, uint lane, uint tid
) {
    device const uchar* wC;
    device const uchar* wS;
    float ws;
    device float* dst;
    uint rows, rBase;
    if (tgRow < qd) { wC = qC; wS = qS; ws = qScale; dst = outQ; rows = qd; rBase = tgRow + sg * 16u; }
    else if (tgRow < qd + kvd) { wC = kC; wS = kS; ws = kScale; dst = outK; rows = kvd; rBase = (tgRow - qd) + sg * 16u; }
    else if (tgRow < qd + 2u * kvd) { wC = vC; wS = vS; ws = vScale; dst = outV; rows = kvd; rBase = (tgRow - qd - kvd) + sg * 16u; }
    else { wC = gC; wS = gS; ws = gScale; dst = outGate; rows = qd; rBase = (tgRow - qd - 2u * kvd) + sg * 16u; }
    glimmer_mma_b8_k64_16r(wC, wS, ws, x, dst, rBase, rows, cols, validB, sLut, sW, sX, sO, sg, lane, tid);
}

// 30) Fused Q+K+V+Gate hardware simdgroup_half8x8 B<=8 GEMM (requires qDim, kvDim % 64 == 0).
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
    threadgroup half sX[64 * 8];
    threadgroup float sO[4][128];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint qd = uint(qDim), kvd = uint(kvDim);
    glimmer_mma_qkv_tile(qC, qS, qScale, kC, kS, kScale, vC, vS, vScale, gC, gS, gScale,
                         x, outQ, outK, outV, outGate, qd, kvd, uint(cols), min(uint(B), 8u),
                         tg * 64u, sLut, sW, sX, sO, sg, lane, tid);
}

inline void glimmer_mma_swiglu_tile(
    device const uchar* gC, device const uchar* gS, float gScale,
    device const uchar* uC, device const uchar* uS, float uScale,
    device const half* x, device float* out, uint iu, uint cols, uint bu, uint rBase,
    threadgroup const half2* sLut, threadgroup half (*sWG)[8 * 64],
    threadgroup half (*sWU)[8 * 64], threadgroup half* sX,
    threadgroup float (*sOG)[64], threadgroup float (*sOU)[64],
    uint sg, uint lane, uint tid
) {
    uint p64 = cols >> 6, cs = cols >> 1, ss = cols >> 4;
    simdgroup_float8x8 accG = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 accU = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint rLocal = lane >> 2, gLocal = lane & 3u;
    uint gRow = min(rBase + rLocal, iu - 1u);
    device const uchar* grC = gC + (ulong)gRow * cs;
    device const uchar* grS = gS + (ulong)gRow * ss;
    device const uchar* urC = uC + (ulong)gRow * cs;
    device const uchar* urS = uS + (ulong)gRow * ss;
    for (uint kBlk = 0; kBlk < p64; ++kBlk) {
        uint bIdx = tid >> 4, kQ = tid & 15u, kb = kQ << 2;
        if (bIdx < bu) {
            half4 xv = *reinterpret_cast<device const half4*>(x + (ulong)bIdx * cols + (kBlk << 6) + kb);
            sX[(kb + 0u) * 8u + bIdx] = xv.x;
            sX[(kb + 1u) * 8u + bIdx] = xv.y;
            sX[(kb + 2u) * 8u + bIdx] = xv.z;
            sX[(kb + 3u) * 8u + bIdx] = xv.w;
        } else {
            sX[(kb + 0u) * 8u + bIdx] = 0.0h;
            sX[(kb + 1u) * 8u + bIdx] = 0.0h;
            sX[(kb + 2u) * 8u + bIdx] = 0.0h;
            sX[(kb + 3u) * 8u + bIdx] = 0.0h;
        }
        uint grp = (kBlk << 2) + gLocal;
        {
            half sc = glimmer_decode_ue4m3_h(grS[grp]);
            uint2 pk = *reinterpret_cast<device const uint2*>(grC + (grp << 3));
            threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sWG[sg][rLocal * 64u + gLocal * 16u]);
            d[0] = sLut[pk.x & 255u] * sc; d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[(pk.x >> 24) & 255u] * sc;
            d[4] = sLut[pk.y & 255u] * sc; d[5] = sLut[(pk.y >> 8) & 255u] * sc;
            d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[(pk.y >> 24) & 255u] * sc;
        }
        {
            half sc = glimmer_decode_ue4m3_h(urS[grp]);
            uint2 pk = *reinterpret_cast<device const uint2*>(urC + (grp << 3));
            threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sWU[sg][rLocal * 64u + gLocal * 16u]);
            d[0] = sLut[pk.x & 255u] * sc; d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[(pk.x >> 24) & 255u] * sc;
            d[4] = sLut[pk.y & 255u] * sc; d[5] = sLut[(pk.y >> 8) & 255u] * sc;
            d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[(pk.y >> 24) & 255u] * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mG, mU, mB;
            simdgroup_load(mB, &sX[kk * 8u], 8);
            simdgroup_load(mG, &sWG[sg][kk], 64);
            simdgroup_load(mU, &sWU[sg][kk], 64);
            simdgroup_multiply_accumulate(accG, mG, mB, accG);
            simdgroup_multiply_accumulate(accU, mU, mB, accU);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(accG, &sOG[sg][0], 8);
    simdgroup_store(accU, &sOU[sg][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64u; i += 32u) {
        uint rr = rBase + (i >> 3), bb = i & 7u;
        if (rr < iu && bb < bu) {
            float gv = sOG[sg][i] * gScale;
            float uv = sOU[sg][i] * uScale;
            out[(ulong)bb * iu + rr] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

// 31) Fused MLP Gate+Up+SwiGLU hardware simdgroup_half8x8 B<=8 GEMM. Grid: (ceil(inter/32)), Thr: 128.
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
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half2 sLut[256];
    threadgroup half sWG[4][8 * 64];
    threadgroup half sWU[4][8 * 64];
    threadgroup half sX[64 * 8];
    threadgroup float sOG[4][64];
    threadgroup float sOU[4][64];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    glimmer_mma_swiglu_tile(gC, gS, gScale, uC, uS, uScale, x, out,
                            uint(inter), uint(cols), min(uint(B), 8u), tg * 32u + sg * 8u,
                            sLut, sWG, sWU, sX, sOG, sOU, sg, lane, tid);
}

// Helper: 64 rows x 16 tokens hardware simdgroup_half8x8 K=64 GEMM tile (4 sg/TG, 128 thr, 16 rows/sg).
// Reuses sW[sg] for epilogue staging to keep threadgroup memory at 11 KiB.
template <uint ACTIVE_BT>
inline void glimmer_mma_b16_k64_16r_core(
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
    simdgroup_float8x8 acc0[ACTIVE_BT], acc1[ACTIVE_BT];
    for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
        acc0[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint rLocal = lane >> 2;
    uint gLocal = lane & 3u;
    uint gRow0 = min(rBase + rLocal, rows - 1u);
    uint gRow1 = min(rBase + 8u + rLocal, rows - 1u);
    device const uchar* rC0 = wCodes + (ulong)gRow0 * cs;
    device const uchar* rS0 = wScales + (ulong)gRow0 * ss;
    device const uchar* rC1 = wCodes + (ulong)gRow1 * cs;
    device const uchar* rS1 = wScales + (ulong)gRow1 * ss;
    for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
        uint kBase = kBlk << 6;
        for (uint q = tid; q < ACTIVE_BT * 8u * 16u; q += 128u) {
            uint bIdx = q >> 4;
            uint kb = (q & 15u) << 2;
            if (bIdx < validB) {
                half4 xv = *reinterpret_cast<device const half4*>(x + (ulong)bIdx * cols + kBase + kb);
                sX[(kb + 0u) * 16u + bIdx] = xv.x;
                sX[(kb + 1u) * 16u + bIdx] = xv.y;
                sX[(kb + 2u) * 16u + bIdx] = xv.z;
                sX[(kb + 3u) * 16u + bIdx] = xv.w;
            } else {
                sX[(kb + 0u) * 16u + bIdx] = 0.0h;
                sX[(kb + 1u) * 16u + bIdx] = 0.0h;
                sX[(kb + 2u) * 16u + bIdx] = 0.0h;
                sX[(kb + 3u) * 16u + bIdx] = 0.0h;
            }
        }
        uint grp = (kBlk << 2) + gLocal;
        {
            half sc = glimmer_decode_ue4m3_h(rS0[grp]);
            uint2 pk = *reinterpret_cast<device const uint2*>(rC0 + (grp << 3));
            threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sW[sg][rLocal * 64u + gLocal * 16u]);
            d[0] = sLut[pk.x & 255u] * sc; d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[pk.x >> 24] * sc;
            d[4] = sLut[pk.y & 255u] * sc; d[5] = sLut[(pk.y >> 8) & 255u] * sc;
            d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[pk.y >> 24] * sc;
        }
        {
            half sc = glimmer_decode_ue4m3_h(rS1[grp]);
            uint2 pk = *reinterpret_cast<device const uint2*>(rC1 + (grp << 3));
            threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sW[sg][(rLocal + 8u) * 64u + gLocal * 16u]);
            d[0] = sLut[pk.x & 255u] * sc; d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[pk.x >> 24] * sc;
            d[4] = sLut[pk.y & 255u] * sc; d[5] = sLut[(pk.y >> 8) & 255u] * sc;
            d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[pk.y >> 24] * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1;
            simdgroup_load(mA0, &sW[sg][kk], 64);
            simdgroup_load(mA1, &sW[sg][8u * 64u + kk], 64);
            for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
                simdgroup_half8x8 mB;
                simdgroup_load(mB, &sX[kk * 16u + bi * 8u], 16);
                simdgroup_multiply_accumulate(acc0[bi], mA0, mB, acc0[bi]);
                simdgroup_multiply_accumulate(acc1[bi], mA1, mB, acc1[bi]);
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
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 32–34) Tile the batch across the Y dimension. GEMM reuses each weight tile
// across up to 16 tokens per 128-thread group (11 KiB threadgroup memory).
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
    uint bBase = tg.y * 16u;
    if (bBase >= uint(B)) return;
    uint validB = min(16u, uint(B) - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[64 * 16];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rBase = tg.x * 64u + sg * 16u;
    if (validB <= 8u) {
        glimmer_mma_b16_k64_16r_core<1u>(wCodes, wScales, wGlobalScale,
            x + (ulong)bBase * uint(cols), out + (ulong)bBase * uint(rows),
            rBase, uint(rows), uint(cols), validB, sLut, sW, sX, sg, lane, tid);
    } else {
        glimmer_mma_b16_k64_16r_core<2u>(wCodes, wScales, wGlobalScale,
            x + (ulong)bBase * uint(cols), out + (ulong)bBase * uint(rows),
            rBase, uint(rows), uint(cols), validB, sLut, sW, sX, sg, lane, tid);
    }
}

// Q and KV dimensions must be multiples of 64.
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
    uint bBase = tg.y * 8u;
    if (bBase >= uint(B)) return;
    uint validB = min(8u, uint(B) - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[64 * 8];
    threadgroup float sO[4][128];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint qd = uint(qDim), kvd = uint(kvDim);
    glimmer_mma_qkv_tile(qC, qS, qScale, kC, kS, kScale, vC, vS, vScale, gC, gS, gScale,
                         x + (ulong)bBase * uint(cols), outQ + (ulong)bBase * qd,
                         outK + (ulong)bBase * kvd, outV + (ulong)bBase * kvd,
                         outGate + (ulong)bBase * qd, qd, kvd, uint(cols), validB,
                         tg.x * 64u, sLut, sW, sX, sO, sg, lane, tid);
}

// Gate+up produces 32 intermediate rows per threadgroup.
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
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint bBase = tg.y * 8u;
    if (bBase >= uint(B)) return;
    uint validB = min(8u, uint(B) - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sWG[4][8 * 64];
    threadgroup half sWU[4][8 * 64];
    threadgroup half sX[64 * 8];
    threadgroup float sOG[4][64];
    threadgroup float sOU[4][64];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    glimmer_mma_swiglu_tile(gC, gS, gScale, uC, uS, uScale,
                            x + (ulong)bBase * uint(cols), out + (ulong)bBase * uint(inter),
                            uint(inter), uint(cols), validB, tg.x * 32u + sg * 8u,
                            sLut, sWG, sWU, sX, sOG, sOU, sg, lane, tid);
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
    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float4 gv = *reinterpret_cast<device const float4*>(gate + qOff);
    *reinterpret_cast<device float4*>(out + qOff) = (acc * invL) / (1.0f + exp(-gv));
}
