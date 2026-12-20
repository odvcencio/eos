#include <metal_stdlib>
using namespace metal;

// Accurate float32 erf approximation (Abramowitz & Stegun 7.1.26, max error < 1.5e-7)
static inline float q3t_erff(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return sign * y;
}

struct Q3TLinearParams {
    int T;
    int inDim;
    int outDim;
    int hasBias;
    int groupSize;
};

kernel void q3t_m_linear_f32(
    device const float* x      [[buffer(0)]],
    device const float* w      [[buffer(1)]],
    device const float* bias   [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant Q3TLinearParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    threadgroup float As[32][16];
    threadgroup float Bs[16][32];

    uint tx = lid.x; // 0..15
    uint ty = lid.y; // 0..15
    uint tid = ty * 16 + tx;

    int rowBase = int(tgid.y) * 32;
    int colBase = int(tgid.x) * 32;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (int k0 = 0; k0 < p.inDim; k0 += 16) {
        int a0 = int(tid);
        int a1 = int(tid) + 256;
        int ar0 = a0 >> 4, ac0 = a0 & 15;
        int ar1 = a1 >> 4, ac1 = a1 & 15;
        As[ar0][ac0] = (rowBase + ar0 < p.T && k0 + ac0 < p.inDim)
            ? x[size_t(rowBase + ar0) * size_t(p.inDim) + size_t(k0 + ac0)] : 0.0f;
        As[ar1][ac1] = (rowBase + ar1 < p.T && k0 + ac1 < p.inDim)
            ? x[size_t(rowBase + ar1) * size_t(p.inDim) + size_t(k0 + ac1)] : 0.0f;

        int br0 = a0 >> 5, bc0 = a0 & 31;
        int br1 = a1 >> 5, bc1 = a1 & 31;
        Bs[br0][bc0] = (colBase + bc0 < p.outDim && k0 + br0 < p.inDim)
            ? w[size_t(colBase + bc0) * size_t(p.inDim) + size_t(k0 + br0)] : 0.0f;
        Bs[br1][bc1] = (colBase + bc1 < p.outDim && k0 + br1 < p.inDim)
            ? w[size_t(colBase + bc1) * size_t(p.inDim) + size_t(k0 + br1)] : 0.0f;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < 16; ++k) {
            float av0 = As[ty * 2 + 0][k];
            float av1 = As[ty * 2 + 1][k];
            float bv0 = Bs[k][tx * 2 + 0];
            float bv1 = Bs[k][tx * 2 + 1];
            c00 = fma(av0, bv0, c00);
            c01 = fma(av0, bv1, c01);
            c10 = fma(av1, bv0, c10);
            c11 = fma(av1, bv1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int t0 = rowBase + int(ty) * 2;
    int t1 = t0 + 1;
    int o0 = colBase + int(tx) * 2;
    int o1 = o0 + 1;
    float b0 = (p.hasBias != 0 && o0 < p.outDim) ? bias[o0] : 0.0f;
    float b1 = (p.hasBias != 0 && o1 < p.outDim) ? bias[o1] : 0.0f;

    if (t0 < p.T && o0 < p.outDim) out[size_t(t0) * size_t(p.outDim) + size_t(o0)] = c00 + b0;
    if (t0 < p.T && o1 < p.outDim) out[size_t(t0) * size_t(p.outDim) + size_t(o1)] = c01 + b1;
    if (t1 < p.T && o0 < p.outDim) out[size_t(t1) * size_t(p.outDim) + size_t(o0)] = c10 + b0;
    if (t1 < p.T && o1 < p.outDim) out[size_t(t1) * size_t(p.outDim) + size_t(o1)] = c11 + b1;
}

kernel void q3t_m_linear_q8(
    device const float* x       [[buffer(0)]],
    device const char* w        [[buffer(1)]],
    device const float* scales  [[buffer(2)]],
    device const float* bias    [[buffer(3)]],
    device float* out           [[buffer(4)]],
    constant Q3TLinearParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int oc = int(gid.x);
    int t = int(gid.y);
    if (oc >= p.outDim || t >= p.T) return;
    int groupsPerRow = (p.inDim + p.groupSize - 1) / p.groupSize;
    device const char* row = w + size_t(oc) * size_t(p.inDim);
    device const float* rowSc = scales + size_t(oc) * size_t(groupsPerRow);
    device const float* xt = x + size_t(t) * size_t(p.inDim);
    float acc = (p.hasBias != 0) ? bias[oc] : 0.0f;
    for (int i = 0; i < p.inDim; ++i) {
        acc = fma(float(row[i]) * rowSc[i / p.groupSize], xt[i], acc);
    }
    out[size_t(t) * size_t(p.outDim) + size_t(oc)] = acc;
}

kernel void q3t_m_linear_q4(
    device const float* x       [[buffer(0)]],
    device const uchar* w       [[buffer(1)]],
    device const float* scales  [[buffer(2)]],
    device const float* bias    [[buffer(3)]],
    device float* out           [[buffer(4)]],
    constant Q3TLinearParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int oc = int(gid.x);
    int t = int(gid.y);
    if (oc >= p.outDim || t >= p.T) return;
    int bytesPerRow = (p.inDim + 1) >> 1;
    int groupsPerRow = (p.inDim + p.groupSize - 1) / p.groupSize;
    device const uchar* row = w + size_t(oc) * size_t(bytesPerRow);
    device const float* rowSc = scales + size_t(oc) * size_t(groupsPerRow);
    device const float* xt = x + size_t(t) * size_t(p.inDim);
    float acc = (p.hasBias != 0) ? bias[oc] : 0.0f;
    for (int i = 0; i < p.inDim; ++i) {
        uchar b = row[i >> 1];
        int nib = ((i & 1) == 0) ? (b & 0x0F) : (b >> 4);
        acc = fma(float(nib - 8) * rowSc[i / p.groupSize], xt[i], acc);
    }
    out[size_t(t) * size_t(p.outDim) + size_t(oc)] = acc;
}

struct Q3TNormParams {
    int T;
    int C;
    float eps;
    int hasWeight;
    int hasBias;
};

kernel void q3t_m_rmsnorm_f32(
    device const float* x      [[buffer(0)]],
    device const float* w      [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant Q3TNormParams& p  [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tsz  [[threads_per_threadgroup]]
) {
    int t = int(tgid);
    if (t >= p.T) return;
    device const float* row = x + size_t(t) * size_t(p.C);
    device float* dst = out + size_t(t) * size_t(p.C);
    float vsum = 0.0f;
    for (int c = int(tid); c < p.C; c += int(tsz)) {
        float v = row[c];
        vsum = fma(v, v, vsum);
    }
    threadgroup float smem[256];
    smem[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tsz >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(smem[0] / float(p.C) + p.eps);
    for (int c = int(tid); c < p.C; c += int(tsz)) {
        float g = (p.hasWeight != 0) ? w[c] : 1.0f;
        dst[c] = row[c] * inv * g;
    }
}

kernel void q3t_m_layernorm_f32(
    device const float* x      [[buffer(0)]],
    device const float* w      [[buffer(1)]],
    device const float* b      [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant Q3TNormParams& p  [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tsz  [[threads_per_threadgroup]]
) {
    int t = int(tgid);
    if (t >= p.T) return;
    device const float* row = x + size_t(t) * size_t(p.C);
    device float* dst = out + size_t(t) * size_t(p.C);
    threadgroup float smem[256];
    float sum = 0.0f;
    for (int c = int(tid); c < p.C; c += int(tsz)) sum += row[c];
    smem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tsz >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = smem[0] / float(p.C);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vsum = 0.0f;
    for (int c = int(tid); c < p.C; c += int(tsz)) {
        float d = row[c] - mean;
        vsum = fma(d, d, vsum);
    }
    smem[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tsz >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(smem[0] / float(p.C) + p.eps);
    for (int c = int(tid); c < p.C; c += int(tsz)) {
        float g = (p.hasWeight != 0) ? w[c] : 1.0f;
        float bt = (p.hasBias != 0) ? b[c] : 0.0f;
        dst[c] = (row[c] - mean) * inv * g + bt;
    }
}

struct Q3TRoPEParams {
    int T;
    int numHeads;
    int headDim;
    int startPos;
    float invThetaLog;
};

kernel void q3t_m_rope_f32(
    device float* x           [[buffer(0)]],
    constant Q3TRoPEParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    int halfDim = p.headDim >> 1;
    int total = p.T * p.numHeads * halfDim;
    if (int(gid) >= total) return;
    int i = int(gid) % halfDim;
    int tmp = int(gid) / halfDim;
    int h = tmp % p.numHeads;
    int t = tmp / p.numHeads;
    int pos = p.startPos + t;
    float invFreq = exp(-(float(2 * i) / float(p.headDim)) * p.invThetaLog);
    float ang = float(pos) * invFreq;
    float cs = cos(ang);
    float sn = sin(ang);
    size_t base = (size_t(t) * size_t(p.numHeads) + size_t(h)) * size_t(p.headDim);
    float x0 = x[base + i];
    float x1 = x[base + i + halfDim];
    x[base + i] = x0 * cs - x1 * sn;
    x[base + i + halfDim] = x0 * sn + x1 * cs;
}

struct Q3TKVAppendParams {
    int startPos;
    int T;
    int kvDim;
};

kernel void q3t_m_kv_append_f32(
    device float* kCache          [[buffer(0)]],
    device float* vCache          [[buffer(1)]],
    device const float* kIn       [[buffer(2)]],
    device const float* vIn       [[buffer(3)]],
    constant Q3TKVAppendParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    int total = p.T * p.kvDim;
    if (int(gid) >= total) return;
    size_t dst = size_t(p.startPos) * size_t(p.kvDim) + size_t(gid);
    kCache[dst] = kIn[gid];
    vCache[dst] = vIn[gid];
}

struct Q3TAttnParams {
    int startPos;
    int T;
    int numQHeads;
    int numKVHeads;
    int headDim;
    float scale;
    int window;
};

// 1 threadgroup of 128 threads (4 simdgroups) per (qi, qh) pair; supports headDim <= 256.
kernel void q3t_m_attn_f32(
    device const float* Q      [[buffer(0)]],
    device const float* K      [[buffer(1)]],
    device const float* V      [[buffer(2)]],
    device float* Out          [[buffer(3)]],
    constant Q3TAttnParams& p  [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int qi = int(tgid) / p.numQHeads;
    int qh = int(tgid) - qi * p.numQHeads;
    if (qi >= p.T) return;

    int headsPerKV = p.numQHeads / p.numKVHeads;
    int kvh = qh / headsPerKV;
    int qPos = p.startPos + qi;
    int kMin = (p.window > 0 && qPos + 1 > p.window) ? (qPos + 1 - p.window) : 0;

    int dIters = (p.headDim + 31) >> 5;
    if (dIters > 8) dIters = 8;
    float qReg[8];
    float oReg[8];
    for (int it = 0; it < 8; ++it) { qReg[it] = 0.0f; oReg[it] = 0.0f; }

    size_t qBase = (size_t(qi) * size_t(p.numQHeads) + size_t(qh)) * size_t(p.headDim);
    for (int it = 0; it < dIters; ++it) {
        int d = int(lane) + (it << 5);
        if (d < p.headDim) qReg[it] = Q[qBase + d];
    }

    float m_w = -1e30f;
    float l_w = 0.0f;

    for (int s = kMin + int(sgid); s <= qPos; s += 4) {
        size_t kvBase = (size_t(s) * size_t(p.numKVHeads) + size_t(kvh)) * size_t(p.headDim);
        float part = 0.0f;
        for (int it = 0; it < dIters; ++it) {
            int d = int(lane) + (it << 5);
            if (d < p.headDim) part = fma(qReg[it], K[kvBase + d], part);
        }
        part = simd_sum(part);
        float sc = part * p.scale;
        float m_new = max(m_w, sc);
        float alpha = (l_w > 0.0f) ? exp(m_w - m_new) : 0.0f;
        float pv = exp(sc - m_new);
        for (int it = 0; it < dIters; ++it) {
            int d = int(lane) + (it << 5);
            float vVal = (d < p.headDim) ? V[kvBase + d] : 0.0f;
            oReg[it] = fma(pv, vVal, oReg[it] * alpha);
        }
        m_w = m_new;
        l_w = l_w * alpha + pv;
    }

    threadgroup float smemM[4];
    threadgroup float smemL[4];
    threadgroup float smemO[4 * 256];

    if (lane == 0) {
        smemM[sgid] = m_w;
        smemL[sgid] = l_w;
    }
    for (int it = 0; it < dIters; ++it) {
        int d = int(lane) + (it << 5);
        if (d < p.headDim) smemO[int(sgid) * p.headDim + d] = oReg[it];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_g = -1e30f;
    for (int w = 0; w < 4; ++w) if (smemL[w] > 0.0f) m_g = max(m_g, smemM[w]);
    float l_g = 0.0f;
    float wSc[4];
    for (int w = 0; w < 4; ++w) {
        if (smemL[w] > 0.0f) {
            wSc[w] = exp(smemM[w] - m_g);
            l_g += smemL[w] * wSc[w];
        } else {
            wSc[w] = 0.0f;
        }
    }
    float invL = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;
    for (int d = int(tid); d < p.headDim; d += 128) {
        float acc = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (wSc[w] > 0.0f) acc = fma(wSc[w], smemO[w * p.headDim + d], acc);
        }
        Out[qBase + d] = acc * invL;
    }
}

kernel void q3t_m_swiglu_f32(
    device float* gate        [[buffer(0)]],
    device const float* up    [[buffer(1)]],
    constant int& n           [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) >= n) return;
    float g = gate[gid];
    gate[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

kernel void q3t_m_add_f32(
    device float* dst         [[buffer(0)]],
    device const float* src   [[buffer(1)]],
    constant int& n           [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) >= n) return;
    dst[gid] += src[gid];
}

struct Q3TScaledResParams {
    int T;
    int C;
    int hasGamma;
};

kernel void q3t_m_scaled_res_f32(
    device float* residual         [[buffer(0)]],
    device const float* x          [[buffer(1)]],
    device const float* gamma      [[buffer(2)]],
    constant Q3TScaledResParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int total = p.T * p.C;
    if (int(gid) >= total) return;
    int c = int(gid) % p.C;
    float g = (p.hasGamma != 0) ? gamma[c] : 1.0f;
    residual[gid] = fma(g, x[gid], residual[gid]);
}

// ---------- 12Hz Codec kernels ----------

struct Q3TRVQParams {
    int frames;
    int numQuantizers;
    int qStart;
    int qCount;
    int codebookSize;
    int vqDim;
};

kernel void q3t_m_rvq_gather_sum_f32(
    device const int* codes      [[buffer(0)]],
    device const float* cbs      [[buffer(1)]],
    device float* out            [[buffer(2)]],
    constant Q3TRVQParams& p     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int total = p.vqDim * p.frames;
    if (int(gid) >= total) return;
    int t = int(gid) % p.frames;
    int d = int(gid) / p.frames;
    int base = t * p.numQuantizers;
    size_t cbStride = size_t(p.codebookSize) * size_t(p.vqDim);
    float acc = 0.0f;
    for (int i = 0; i < p.qCount; ++i) {
        int code = codes[base + p.qStart + i];
        if (code < 0) code = 0;
        if (code >= p.codebookSize) code = p.codebookSize - 1;
        acc += cbs[size_t(i) * cbStride + size_t(code) * size_t(p.vqDim) + size_t(d)];
    }
    out[gid] = acc;
}

struct Q3TConvK1Params {
    int inCh;
    int outCh;
    int T;
    int hasBias;
    int accum;
};

kernel void q3t_m_conv1d_k1_f32(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    device const float* bias    [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant Q3TConvK1Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    threadgroup float As[32][16];
    threadgroup float Bs[16][32];
    uint tx = lid.x, ty = lid.y;
    uint tid = ty * 16 + tx;
    int rowBase = int(tgid.y) * 32;
    int colBase = int(tgid.x) * 32;
    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (int k0 = 0; k0 < p.inCh; k0 += 16) {
        int a0 = int(tid), a1 = int(tid) + 256;
        int ar0 = a0 >> 4, ac0 = a0 & 15;
        int ar1 = a1 >> 4, ac1 = a1 & 15;
        As[ar0][ac0] = (rowBase + ar0 < p.outCh && k0 + ac0 < p.inCh)
            ? w[size_t(rowBase + ar0) * size_t(p.inCh) + size_t(k0 + ac0)] : 0.0f;
        As[ar1][ac1] = (rowBase + ar1 < p.outCh && k0 + ac1 < p.inCh)
            ? w[size_t(rowBase + ar1) * size_t(p.inCh) + size_t(k0 + ac1)] : 0.0f;
        int br0 = a0 >> 5, bc0 = a0 & 31;
        int br1 = a1 >> 5, bc1 = a1 & 31;
        Bs[br0][bc0] = (k0 + br0 < p.inCh && colBase + bc0 < p.T)
            ? x[size_t(k0 + br0) * size_t(p.T) + size_t(colBase + bc0)] : 0.0f;
        Bs[br1][bc1] = (k0 + br1 < p.inCh && colBase + bc1 < p.T)
            ? x[size_t(k0 + br1) * size_t(p.T) + size_t(colBase + bc1)] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < 16; ++k) {
            float av0 = As[ty * 2 + 0][k], av1 = As[ty * 2 + 1][k];
            float bv0 = Bs[k][tx * 2 + 0], bv1 = Bs[k][tx * 2 + 1];
            c00 = fma(av0, bv0, c00);
            c01 = fma(av0, bv1, c01);
            c10 = fma(av1, bv0, c10);
            c11 = fma(av1, bv1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    int r0 = rowBase + int(ty) * 2, r1 = r0 + 1;
    int t0 = colBase + int(tx) * 2, t1 = t0 + 1;
    float b0 = (p.hasBias != 0 && r0 < p.outCh) ? bias[r0] : 0.0f;
    float b1 = (p.hasBias != 0 && r1 < p.outCh) ? bias[r1] : 0.0f;
    if (r0 < p.outCh && t0 < p.T) { size_t i = size_t(r0) * size_t(p.T) + size_t(t0); out[i] = (p.accum ? out[i] : 0.0f) + c00 + b0; }
    if (r0 < p.outCh && t1 < p.T) { size_t i = size_t(r0) * size_t(p.T) + size_t(t1); out[i] = (p.accum ? out[i] : 0.0f) + c01 + b0; }
    if (r1 < p.outCh && t0 < p.T) { size_t i = size_t(r1) * size_t(p.T) + size_t(t0); out[i] = (p.accum ? out[i] : 0.0f) + c10 + b1; }
    if (r1 < p.outCh && t1 < p.T) { size_t i = size_t(r1) * size_t(p.T) + size_t(t1); out[i] = (p.accum ? out[i] : 0.0f) + c11 + b1; }
}

struct Q3TConv1dParams {
    int inCh;
    int outCh;
    int T;
    int kernelSize;
    int dilation;
    int hasBias;
    int addResidual;
    int clampOut;
};

kernel void q3t_m_causal_conv1d_f32(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    device const float* bias    [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant Q3TConv1dParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    threadgroup float As[32][16];
    threadgroup float Bs[16][32];
    uint tx = lid.x, ty = lid.y;
    uint tid = ty * 16 + tx;
    int rowBase = int(tgid.y) * 32;
    int colBase = int(tgid.x) * 32;
    int padLeft = (p.kernelSize - 1) * p.dilation;
    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (int tap = 0; tap < p.kernelSize; ++tap) {
        int shift = tap * p.dilation - padLeft;
        for (int ic0 = 0; ic0 < p.inCh; ic0 += 16) {
            int a0 = int(tid), a1 = int(tid) + 256;
            int ar0 = a0 >> 4, ac0 = a0 & 15;
            int ar1 = a1 >> 4, ac1 = a1 & 15;
            As[ar0][ac0] = (rowBase + ar0 < p.outCh && ic0 + ac0 < p.inCh)
                ? w[(size_t(rowBase + ar0) * size_t(p.inCh) + size_t(ic0 + ac0)) * size_t(p.kernelSize) + size_t(tap)] : 0.0f;
            As[ar1][ac1] = (rowBase + ar1 < p.outCh && ic0 + ac1 < p.inCh)
                ? w[(size_t(rowBase + ar1) * size_t(p.inCh) + size_t(ic0 + ac1)) * size_t(p.kernelSize) + size_t(tap)] : 0.0f;
            int br0 = a0 >> 5, bc0 = a0 & 31;
            int br1 = a1 >> 5, bc1 = a1 & 31;
            int it0 = colBase + bc0 + shift;
            int it1 = colBase + bc1 + shift;
            Bs[br0][bc0] = (ic0 + br0 < p.inCh && it0 >= 0 && it0 < p.T)
                ? x[size_t(ic0 + br0) * size_t(p.T) + size_t(it0)] : 0.0f;
            Bs[br1][bc1] = (ic0 + br1 < p.inCh && it1 >= 0 && it1 < p.T)
                ? x[size_t(ic0 + br1) * size_t(p.T) + size_t(it1)] : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int k = 0; k < 16; ++k) {
                float av0 = As[ty * 2 + 0][k], av1 = As[ty * 2 + 1][k];
                float bv0 = Bs[k][tx * 2 + 0], bv1 = Bs[k][tx * 2 + 1];
                c00 = fma(av0, bv0, c00);
                c01 = fma(av0, bv1, c01);
                c10 = fma(av1, bv0, c10);
                c11 = fma(av1, bv1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    int r0 = rowBase + int(ty) * 2, r1 = r0 + 1;
    int t0 = colBase + int(tx) * 2, t1 = t0 + 1;
    float b0 = (p.hasBias != 0 && r0 < p.outCh) ? bias[r0] : 0.0f;
    float b1 = (p.hasBias != 0 && r1 < p.outCh) ? bias[r1] : 0.0f;
    if (r0 < p.outCh && t0 < p.T) { size_t i = size_t(r0) * size_t(p.T) + size_t(t0); float v = c00 + b0 + (p.addResidual ? out[i] : 0.0f); out[i] = p.clampOut ? clamp(v, -1.0f, 1.0f) : v; }
    if (r0 < p.outCh && t1 < p.T) { size_t i = size_t(r0) * size_t(p.T) + size_t(t1); float v = c01 + b0 + (p.addResidual ? out[i] : 0.0f); out[i] = p.clampOut ? clamp(v, -1.0f, 1.0f) : v; }
    if (r1 < p.outCh && t0 < p.T) { size_t i = size_t(r1) * size_t(p.T) + size_t(t0); float v = c10 + b1 + (p.addResidual ? out[i] : 0.0f); out[i] = p.clampOut ? clamp(v, -1.0f, 1.0f) : v; }
    if (r1 < p.outCh && t1 < p.T) { size_t i = size_t(r1) * size_t(p.T) + size_t(t1); float v = c11 + b1 + (p.addResidual ? out[i] : 0.0f); out[i] = p.clampOut ? clamp(v, -1.0f, 1.0f) : v; }
}

struct Q3TDWConvParams {
    int C;
    int T;
    int kernelSize;
    int hasBias;
};

kernel void q3t_m_causal_dwconv1d_f32(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    device const float* bias    [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant Q3TDWConvParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    int total = p.C * p.T;
    if (int(gid) >= total) return;
    int t = int(gid) % p.T;
    int c = int(gid) / p.T;
    int padLeft = p.kernelSize - 1;
    float acc = (p.hasBias != 0) ? bias[c] : 0.0f;
    for (int k = 0; k < p.kernelSize; ++k) {
        int it = t - padLeft + k;
        if (it >= 0 && it < p.T) {
            acc = fma(w[size_t(c) * size_t(p.kernelSize) + size_t(k)], x[size_t(c) * size_t(p.T) + size_t(it)], acc);
        }
    }
    out[gid] = acc;
}

struct Q3TConvTransParams {
    int inCh;
    int outCh;
    int inT;
    int kernelSize;
    int stride;
    int hasBias;
};

kernel void q3t_m_causal_conv_transpose1d_f32(
    device const float* x          [[buffer(0)]],
    device const float* w          [[buffer(1)]],
    device const float* bias       [[buffer(2)]],
    device float* out              [[buffer(3)]],
    constant Q3TConvTransParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid  [[thread_position_in_threadgroup]]
) {
    threadgroup float As[32][16];
    threadgroup float Bs[16][32];
    uint tx = lid.x, ty = lid.y;
    uint tid = ty * 16 + tx;
    int ocBase = int(tgid.y) * 32;
    int tinBase = int(tgid.x) * 32;
    int phase = int(tgid.z);
    int outT = p.inT * p.stride;
    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (int k = phase; k < p.kernelSize; k += p.stride) {
        int tinOff = -(k / p.stride);
        for (int ic0 = 0; ic0 < p.inCh; ic0 += 16) {
            int a0 = int(tid), a1 = int(tid) + 256;
            int ar0 = a0 >> 4, ac0 = a0 & 15;
            int ar1 = a1 >> 4, ac1 = a1 & 15;
            As[ar0][ac0] = (ocBase + ar0 < p.outCh && ic0 + ac0 < p.inCh)
                ? w[(size_t(ic0 + ac0) * size_t(p.outCh) + size_t(ocBase + ar0)) * size_t(p.kernelSize) + size_t(k)] : 0.0f;
            As[ar1][ac1] = (ocBase + ar1 < p.outCh && ic0 + ac1 < p.inCh)
                ? w[(size_t(ic0 + ac1) * size_t(p.outCh) + size_t(ocBase + ar1)) * size_t(p.kernelSize) + size_t(k)] : 0.0f;
            int br0 = a0 >> 5, bc0 = a0 & 31;
            int br1 = a1 >> 5, bc1 = a1 & 31;
            int s0 = tinBase + bc0 + tinOff;
            int s1 = tinBase + bc1 + tinOff;
            Bs[br0][bc0] = (ic0 + br0 < p.inCh && s0 >= 0 && s0 < p.inT)
                ? x[size_t(ic0 + br0) * size_t(p.inT) + size_t(s0)] : 0.0f;
            Bs[br1][bc1] = (ic0 + br1 < p.inCh && s1 >= 0 && s1 < p.inT)
                ? x[size_t(ic0 + br1) * size_t(p.inT) + size_t(s1)] : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < 16; ++kk) {
                float av0 = As[ty * 2 + 0][kk], av1 = As[ty * 2 + 1][kk];
                float bv0 = Bs[kk][tx * 2 + 0], bv1 = Bs[kk][tx * 2 + 1];
                c00 = fma(av0, bv0, c00);
                c01 = fma(av0, bv1, c01);
                c10 = fma(av1, bv0, c10);
                c11 = fma(av1, bv1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    int oc0 = ocBase + int(ty) * 2, oc1 = oc0 + 1;
    int ti0 = tinBase + int(tx) * 2, ti1 = ti0 + 1;
    int ot0 = ti0 * p.stride + phase, ot1 = ti1 * p.stride + phase;
    float b0 = (p.hasBias != 0 && oc0 < p.outCh) ? bias[oc0] : 0.0f;
    float b1 = (p.hasBias != 0 && oc1 < p.outCh) ? bias[oc1] : 0.0f;
    if (oc0 < p.outCh && ot0 < outT) out[size_t(oc0) * size_t(outT) + size_t(ot0)] = c00 + b0;
    if (oc0 < p.outCh && ot1 < outT) out[size_t(oc0) * size_t(outT) + size_t(ot1)] = c01 + b0;
    if (oc1 < p.outCh && ot0 < outT) out[size_t(oc1) * size_t(outT) + size_t(ot0)] = c10 + b1;
    if (oc1 < p.outCh && ot1 < outT) out[size_t(oc1) * size_t(outT) + size_t(ot1)] = c11 + b1;
}

struct Q3TSnakeParams {
    int C;
    int T;
};

kernel void q3t_m_snake_beta_f32(
    device const float* x       [[buffer(0)]],
    device const float* alpha   [[buffer(1)]],
    device const float* beta    [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant Q3TSnakeParams& p  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    int total = p.C * p.T;
    if (int(gid) >= total) return;
    int c = int(gid) / p.T;
    float a = exp(alpha[c]);
    float b = exp(beta[c]);
    float v = x[gid];
    float s = sin(v * a);
    out[gid] = v + (1.0f / (b + 1e-9f)) * (s * s);
}

struct Q3TTransposeParams {
    int srcRows;
    int srcCols;
};

kernel void q3t_m_transpose_f32(
    device const float* src        [[buffer(0)]],
    device float* dst              [[buffer(1)]],
    constant Q3TTransposeParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    threadgroup float tile[32][33];
    int x = int(tgid.x) * 32 + int(lid.x);
    int y = int(tgid.y) * 32 + int(lid.y);
    for (int j = 0; j < 32; j += 8) {
        if (x < p.srcCols && y + j < p.srcRows) {
            tile[lid.y + j][lid.x] = src[size_t(y + j) * size_t(p.srcCols) + size_t(x)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int tx = int(tgid.y) * 32 + int(lid.x);
    int ty = int(tgid.x) * 32 + int(lid.y);
    for (int j = 0; j < 32; j += 8) {
        if (tx < p.srcRows && ty + j < p.srcCols) {
            dst[size_t(ty + j) * size_t(p.srcRows) + size_t(tx)] = tile[lid.x][lid.y + j];
        }
    }
}

kernel void q3t_m_gelu_f32(
    device float* x  [[buffer(0)]],
    constant int& n  [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) >= n) return;
    float v = x[gid];
    x[gid] = 0.5f * v * (1.0f + q3t_erff(v * 0.70710678118654752440f));
}
