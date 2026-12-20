#include <metal_stdlib>
using namespace metal;

inline float m_e2m1(uint n) {
    uint sign = (n & 8u) << 28;
    uint e = (n >> 1) & 3u;
    uint m = n & 1u;
    uint bits = (e == 0u) ? (m * 0x3f000000u) : (((e + 126u) << 23) | (m << 22));
    return as_type<float>(bits | sign);
}

inline float m_scale_fast(uchar s, uint format) {
    if (format == 3u) {
        if (s >= 127u) return NAN;
        uint e = s >> 3;
        return e == 0u ? float(s & 7u) * 0.001953125f
                       : as_type<float>(((e + 120u) << 23) | ((s & 7u) << 20));
    }
    if (s == 255u) return NAN;
    return as_type<float>(s ? (uint(s) << 23) : 0x00400000u);
}

inline void m_init_lut_f2(threadgroup float2* sLut, uint tid) {
    uint b0 = tid;
    uint b1 = tid + 128u;
    sLut[b0] = float2(m_e2m1(b0 & 15u), m_e2m1(b0 >> 4));
    sLut[b1] = float2(m_e2m1(b1 & 15u), m_e2m1(b1 >> 4));
}

inline void m_init_lut_h2(threadgroup half2* sLut, uint tid) {
    uint b0 = tid;
    uint b1 = tid + 128u;
    sLut[b0] = half2(half(m_e2m1(b0 & 15u)), half(m_e2m1(b0 >> 4)));
    sLut[b1] = half2(half(m_e2m1(b1 & 15u)), half(m_e2m1(b1 >> 4)));
}

inline float m_dot_word_lut(uint q, float4 v0, float4 v1, threadgroup const float2* sLut) {
    float2 p0 = sLut[q & 255u];
    float2 p1 = sLut[(q >> 8) & 255u];
    float2 p2 = sLut[(q >> 16) & 255u];
    float2 p3 = sLut[q >> 24];
    float gs = fma(p0.x, v0.x, fma(p0.y, v0.y, fma(p1.x, v0.z, p1.y * v0.w)));
    return fma(p2.x, v1.x, fma(p2.y, v1.y, fma(p3.x, v1.z, fma(p3.y, v1.w, gs))));
}

inline float mistral_dot_row(device const uchar* w, device const uchar* s, device const float* x,
                             uint cols, uint format, float multiplier, uint lane,
                             threadgroup const float2* sLut) {
    float sum = 0.0f;
    if (format == 0u) {
        device const float* wf = reinterpret_cast<device const float*>(w);
        if ((cols & 3u) == 0u) {
            device const float4* w4 = reinterpret_cast<device const float4*>(wf);
            device const float4* x4 = reinterpret_cast<device const float4*>(x);
            uint n4 = cols >> 2;
            for (uint c = lane; c < n4; c += 32u) {
                float4 a = w4[c], b = x4[c];
                sum = fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, sum))));
            }
        } else {
            for (uint c = lane; c < cols; c += 32u) sum = fma(wf[c], x[c], sum);
        }
        return sum;
    }
    if (format == 1u) {
        device const ushort* wb = reinterpret_cast<device const ushort*>(w);
        for (uint c = lane; c < cols; c += 32u) sum = fma(as_type<float>(uint(wb[c]) << 16), x[c], sum);
        return sum;
    }
    if (format == 2u) {
        device const half* wh = reinterpret_cast<device const half*>(w);
        for (uint c = lane; c < cols; c += 32u) sum = fma(float(wh[c]), x[c], sum);
        return sum;
    }
    if (format == 3u && (cols & 15u) == 0u) {
        uint ng = cols >> 4;
        device const uint2* c8 = reinterpret_cast<device const uint2*>(w);
        for (uint g = lane; g < ng; g += 32u) {
            float sc = m_scale_fast(s[g], 3u);
            uint2 p = c8[g];
            device const float4* x4 = reinterpret_cast<device const float4*>(x + (g << 4));
            float gs = m_dot_word_lut(p.x, x4[0], x4[1], sLut);
            gs += m_dot_word_lut(p.y, x4[2], x4[3], sLut);
            sum = fma(gs, sc, sum);
        }
        return sum * multiplier;
    }
    if (format == 4u && (cols & 31u) == 0u) {
        uint ng = cols >> 5;
        device const uint4* c16 = reinterpret_cast<device const uint4*>(w);
        for (uint g = lane; g < ng; g += 32u) {
            float sc = m_scale_fast(s[g], 4u);
            uint4 p = c16[g];
            device const float4* x4 = reinterpret_cast<device const float4*>(x + (g << 5));
            float gs = m_dot_word_lut(p.x, x4[0], x4[1], sLut);
            gs += m_dot_word_lut(p.y, x4[2], x4[3], sLut);
            gs += m_dot_word_lut(p.z, x4[4], x4[5], sLut);
            gs += m_dot_word_lut(p.w, x4[6], x4[7], sLut);
            sum = fma(gs, sc, sum);
        }
        return sum;
    }
    uint block = format == 3u ? 16u : 32u;
    float mul = format == 3u ? multiplier : 1.0f;
    for (uint c = lane; c < cols; c += 32u) {
        uchar q = w[c >> 1];
        uint n = (c & 1u) ? (q >> 4) : (q & 15u);
        float a = m_e2m1(n) * m_scale_fast(s[c / block], format) * mul;
        sum = fma(a, x[c], sum);
    }
    return sum;
}

// 4 simdgroups/TG (128 threads), 4 output rows/TG, threadgroup float2 LUT256.
// grid = (ceil(rows/4), groups, 1), threads = (128, 1, 1).
kernel void mistral_project(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& groups [[buffer(5)]],
    constant uint& format [[buffer(6)]],
    constant float& multiplier [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float2 sLut[256];
    m_init_lut_f2(sLut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = gid.x * 4u + sg;
    uint group = gid.y;
    if (row >= rows || group >= groups) return;
    float sum;
    if (format <= 2u) {
        uint width = format == 0u ? 4u : 2u;
        sum = mistral_dot_row(weights + ulong(group * rows + row) * cols * width, weights, x + ulong(group) * cols, cols, format, multiplier, lane, sLut);
    } else {
        uint bpr = (cols + 1u) >> 1;
        uint block = format == 3u ? 16u : 32u;
        uint stride = (cols + block - 1u) / block;
        device const uchar* w = weights + ulong(group * rows + row) * bpr;
        device const uchar* s = weights + ulong(groups * rows) * bpr + ulong(group * rows + row) * stride;
        sum = mistral_dot_row(w, s, x + ulong(group) * cols, cols, format, multiplier, lane, sLut);
    }
    sum = simd_sum(sum);
    if (lane == 0u) y[ulong(group) * rows + row] = sum;
}

// 4 simdgroups/TG (128 threads), 4 output rows/TG, threadgroup float2 LUT256.
// grid = (ceil(rows/4), 1, 1), threads = (128, 1, 1).
kernel void mistral_gate_up_swiglu(
    device const uchar* w1 [[buffer(0)]],
    device const uchar* w3 [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    constant uint& format [[buffer(6)]],
    constant float& m1 [[buffer(7)]],
    constant float& m3 [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float2 sLut[256];
    m_init_lut_f2(sLut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = gid * 4u + sg;
    if (row >= rows) return;
    float gate, up;
    if (format <= 2u) {
        uint width = format == 0u ? 4u : 2u;
        ulong off = ulong(row) * cols * width;
        gate = mistral_dot_row(w1 + off, w1, x, cols, format, m1, lane, sLut);
        up   = mistral_dot_row(w3 + off, w3, x, cols, format, m3, lane, sLut);
    } else {
        uint bpr = (cols + 1u) >> 1;
        uint block = format == 3u ? 16u : 32u;
        uint stride = (cols + block - 1u) / block;
        ulong cOff = ulong(row) * bpr;
        ulong sBase = ulong(rows) * bpr + ulong(row) * stride;
        gate = mistral_dot_row(w1 + cOff, w1 + sBase, x, cols, format, m1, lane, sLut);
        up   = mistral_dot_row(w3 + cOff, w3 + sBase, x, cols, format, m3, lane, sLut);
    }
    gate = simd_sum(gate);
    up   = simd_sum(up);
    if (lane == 0u) y[row] = (gate / (1.0f + exp(-gate))) * up;
}

// 4 simdgroups/TG (128 threads), 4 output rows x 8 batch tokens/TG, FP32 LUT256.
// grid = (ceil(rows/4), ceil(batch/8), 1), threads = (128, 1, 1).
kernel void mistral_gemm(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& format [[buffer(6)]],
    constant float& multiplier [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float2 sLut[256];
    m_init_lut_f2(sLut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = gid.x * 4u + sg;
    uint tile = gid.y;
    uint b0 = tile * 8u;
    if (row >= rows || b0 >= batch) return;
    uint nb = min(8u, batch - b0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if (format == 3u && (cols & 15u) == 0u) {
        uint bpr = cols >> 1, stride = cols >> 4;
        device const uint2* c8 = reinterpret_cast<device const uint2*>(w + ulong(row) * bpr);
        device const uchar* sRow = w + ulong(rows) * bpr + ulong(row) * stride;
        for (uint g = lane; g < stride; g += 32u) {
            float sc = m_scale_fast(sRow[g], 3u);
            uint2 p = c8[g];
            float2 a0 = sLut[p.x & 255u], a1 = sLut[(p.x >> 8) & 255u];
            float2 a2 = sLut[(p.x >> 16) & 255u], a3 = sLut[p.x >> 24];
            float2 a4 = sLut[p.y & 255u], a5 = sLut[(p.y >> 8) & 255u];
            float2 a6 = sLut[(p.y >> 16) & 255u], a7 = sLut[p.y >> 24];
            uint base = g << 4;
            for (uint t = 0u; t < nb; t++) {
                device const float4* x4 = reinterpret_cast<device const float4*>(x + ulong(b0 + t) * cols + base);
                float4 v0 = x4[0], v1 = x4[1], v2 = x4[2], v3 = x4[3];
                float gs = fma(a0.x, v0.x, fma(a0.y, v0.y, fma(a1.x, v0.z, a1.y * v0.w)));
                gs = fma(a2.x, v1.x, fma(a2.y, v1.y, fma(a3.x, v1.z, fma(a3.y, v1.w, gs))));
                gs = fma(a4.x, v2.x, fma(a4.y, v2.y, fma(a5.x, v2.z, fma(a5.y, v2.w, gs))));
                gs = fma(a6.x, v3.x, fma(a6.y, v3.y, fma(a7.x, v3.z, fma(a7.y, v3.w, gs))));
                acc[t] = fma(gs, sc, acc[t]);
            }
        }
        for (uint t = 0u; t < nb; t++) acc[t] *= multiplier;
    } else if (format == 4u && (cols & 31u) == 0u) {
        uint bpr = cols >> 1, stride = cols >> 5;
        device const uint4* c16 = reinterpret_cast<device const uint4*>(w + ulong(row) * bpr);
        device const uchar* sRow = w + ulong(rows) * bpr + ulong(row) * stride;
        for (uint g = lane; g < stride; g += 32u) {
            float sc = m_scale_fast(sRow[g], 4u);
            uint4 p = c16[g];
            uint words[4] = {p.x, p.y, p.z, p.w};
            uint base = g << 5;
            for (uint t = 0u; t < nb; t++) {
                device const float4* x4 = reinterpret_cast<device const float4*>(x + ulong(b0 + t) * cols + base);
                float gs = m_dot_word_lut(words[0], x4[0], x4[1], sLut);
                gs += m_dot_word_lut(words[1], x4[2], x4[3], sLut);
                gs += m_dot_word_lut(words[2], x4[4], x4[5], sLut);
                gs += m_dot_word_lut(words[3], x4[6], x4[7], sLut);
                acc[t] = fma(gs, sc, acc[t]);
            }
        }
    } else {
        for (uint t = 0u; t < nb; t++) {
            uint bpr = (cols + 1u) >> 1;
            uint block = format == 3u ? 16u : 32u;
            uint stride = (cols + block - 1u) / block;
            device const uchar* cw = format <= 2u ? w + ulong(row) * cols * (format == 0u ? 4u : 2u) : w + ulong(row) * bpr;
            device const uchar* cs = format <= 2u ? w : w + ulong(rows) * bpr + ulong(row) * stride;
            acc[t] = mistral_dot_row(cw, cs, x + ulong(b0 + t) * cols, cols, format, multiplier, lane, sLut);
        }
    }
    for (uint t = 0u; t < nb; t++) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) y[ulong(b0 + t) * rows + row] = s;
    }
}

kernel void mistral_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) dst[i] = half(src[i]);
}

// Hardware simdgroup_half8x8 FP4 GEMM (NVFP4 format=3 & MXFP4 format=4, cols % 64 == 0).
// 4 simdgroups/TG (128 threads), 64 output rows x 8 batch tokens per TG, K-step = 64.
// grid = (ceil(rows/64), ceil(batch/8), 1), threads = (128, 1, 1).
kernel void mistral_gemm_mma(
    device const uchar* w [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& format [[buffer(6)]],
    constant float& multiplier [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint bBase = tg.y * 8u;
    if (bBase >= batch) return;
    uint validB = min(8u, batch - bBase);

    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[64 * 8];
    threadgroup float sO[4][128];
    m_init_lut_h2(sLut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint bpr = cols >> 1;
    uint sShift = (format == 3u) ? 4u : 5u;
    uint sStride = cols >> sShift;
    device const uchar* sBase = w + ulong(rows) * bpr;

    uint rBase = tg.x * 64u + sg * 16u;
    uint rLocal = lane >> 2;
    uint gLocal = lane & 3u;
    uint gRow0 = min(rBase + rLocal, rows - 1u);
    uint gRow1 = min(rBase + 8u + rLocal, rows - 1u);
    device const uchar* rC0 = w + ulong(gRow0) * bpr;
    device const uchar* rS0 = sBase + ulong(gRow0) * sStride;
    device const uchar* rC1 = w + ulong(gRow1) * bpr;
    device const uchar* rS1 = sBase + ulong(gRow1) * sStride;
    device const half* xb = x + ulong(bBase) * cols;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint p64 = cols >> 6;
    for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
        uint bIdx = tid >> 4;
        uint kQ = tid & 15u;
        uint kb = kQ << 2;
        if (bIdx < validB) {
            half4 xv = *reinterpret_cast<device const half4*>(xb + ulong(bIdx) * cols + (kBlk << 6) + kb);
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

        uint wGrp = (kBlk << 2) + gLocal;
        uint sGrp = (format == 3u) ? wGrp : ((kBlk << 1) + (gLocal >> 1));
        {
            half sc = half(m_scale_fast(rS0[sGrp], format));
            uint2 pk = *reinterpret_cast<device const uint2*>(rC0 + (wGrp << 3));
            threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sW[sg][rLocal * 64u + gLocal * 16u]);
            d[0] = sLut[pk.x & 255u] * sc; d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[pk.x >> 24] * sc;
            d[4] = sLut[pk.y & 255u] * sc; d[5] = sLut[(pk.y >> 8) & 255u] * sc;
            d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[pk.y >> 24] * sc;
        }
        {
            half sc = half(m_scale_fast(rS1[sGrp], format));
            uint2 pk = *reinterpret_cast<device const uint2*>(rC1 + (wGrp << 3));
            threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sW[sg][(rLocal + 8u) * 64u + gLocal * 16u]);
            d[0] = sLut[pk.x & 255u] * sc; d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[pk.x >> 24] * sc;
            d[4] = sLut[pk.y & 255u] * sc; d[5] = sLut[(pk.y >> 8) & 255u] * sc;
            d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[pk.y >> 24] * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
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

    float mul = (format == 3u) ? multiplier : 1.0f;
    device float* oBase = y + ulong(bBase) * rows;
    for (uint i = lane; i < 128u; i += 32u) {
        uint rr = rBase + (i >> 3);
        uint bb = i & 7u;
        if (rr < rows && bb < validB) oBase[ulong(bb) * rows + rr] = sO[sg][i] * mul;
    }
}
