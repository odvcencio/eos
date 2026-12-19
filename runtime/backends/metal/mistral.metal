#include <metal_stdlib>
using namespace metal;

inline float m_e2m1(uint n) {
    uint sign = (n & 8u) << 28;
    uint e = (n >> 1) & 3u;
    uint m = n & 1u;
    uint bits = (e == 0u) ? (m * 0x3f000000u) : (((e + 126u) << 23) | (m << 22));
    return as_type<float>(bits | sign);
}

inline float m_scale(uchar s, uint format) {
    if (format == 3u) {
        if (s >= 127u) return NAN;
        uint se = s >> 3, sm = s & 7u;
        return se == 0u ? float(sm) * exp2(-9.f) : (1.f + float(sm) * 0.125f) * exp2(float(se) - 7.f);
    }
    if (s == 255u) return NAN;
    return exp2(float(s) - 127.f);
}

inline float mistral_dot_row(device const uchar* w, device const uchar* s, device const float* x,
                             uint cols, uint format, float multiplier, uint lane) {
    float sum = 0.0f;
    if (format == 0u) {
        device const float* wf = reinterpret_cast<device const float*>(w);
        for (uint c = lane; c < cols; c += 32u) sum = fma(wf[c], x[c], sum);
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
            float sc = m_scale(s[g], 3u);
            uint2 p = c8[g];
            device const float4* x4 = reinterpret_cast<device const float4*>(x + (g << 4));
            float4 v0 = x4[0], v1 = x4[1], v2 = x4[2], v3 = x4[3];
            float gs = fma(m_e2m1(p.x & 15u), v0.x, fma(m_e2m1((p.x >> 4) & 15u), v0.y,
                       fma(m_e2m1((p.x >> 8) & 15u), v0.z, m_e2m1((p.x >> 12) & 15u) * v0.w)));
            gs = fma(m_e2m1((p.x >> 16) & 15u), v1.x, fma(m_e2m1((p.x >> 20) & 15u), v1.y,
                 fma(m_e2m1((p.x >> 24) & 15u), v1.z, fma(m_e2m1((p.x >> 28) & 15u), v1.w, gs))));
            gs = fma(m_e2m1(p.y & 15u), v2.x, fma(m_e2m1((p.y >> 4) & 15u), v2.y,
                 fma(m_e2m1((p.y >> 8) & 15u), v2.z, fma(m_e2m1((p.y >> 12) & 15u), v2.w, gs))));
            gs = fma(m_e2m1((p.y >> 16) & 15u), v3.x, fma(m_e2m1((p.y >> 20) & 15u), v3.y,
                 fma(m_e2m1((p.y >> 24) & 15u), v3.z, fma(m_e2m1((p.y >> 28) & 15u), v3.w, gs))));
            sum = fma(gs, sc, sum);
        }
        return sum * multiplier;
    }
    if (format == 4u && (cols & 31u) == 0u) {
        uint ng = cols >> 5;
        device const uint4* c16 = reinterpret_cast<device const uint4*>(w);
        for (uint g = lane; g < ng; g += 32u) {
            float sc = m_scale(s[g], 4u);
            uint4 p = c16[g];
            uint words[4] = {p.x, p.y, p.z, p.w};
            device const float4* x4 = reinterpret_cast<device const float4*>(x + (g << 5));
            float gs = 0.0f;
            for (uint wi = 0u; wi < 4u; wi++) {
                uint q = words[wi];
                float4 v0 = x4[wi * 2u], v1 = x4[wi * 2u + 1u];
                gs = fma(m_e2m1(q & 15u), v0.x, fma(m_e2m1((q >> 4) & 15u), v0.y,
                     fma(m_e2m1((q >> 8) & 15u), v0.z, fma(m_e2m1((q >> 12) & 15u), v0.w, gs))));
                gs = fma(m_e2m1((q >> 16) & 15u), v1.x, fma(m_e2m1((q >> 20) & 15u), v1.y,
                     fma(m_e2m1((q >> 24) & 15u), v1.z, fma(m_e2m1((q >> 28) & 15u), v1.w, gs))));
            }
            sum = fma(gs, sc, sum);
        }
        return sum;
    }
    uint block = format == 3u ? 16u : 32u;
    float mul = format == 3u ? multiplier : 1.0f;
    for (uint c = lane; c < cols; c += 32u) {
        uchar q = w[c >> 1];
        uint n = (c & 1u) ? (q >> 4) : (q & 15u);
        float a = m_e2m1(n) * m_scale(s[c / block], format) * mul;
        sum = fma(a, x[c], sum);
    }
    return sum;
}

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
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = gid.x;
    uint group = gid.y;
    if (row >= rows || group >= groups) return;
    float sum;
    if (format <= 2u) {
        uint width = format == 0u ? 4u : 2u;
        sum = mistral_dot_row(weights + ulong(group * rows + row) * cols * width, weights, x + ulong(group) * cols, cols, format, multiplier, lane);
    } else {
        uint bpr = (cols + 1u) >> 1;
        uint block = format == 3u ? 16u : 32u;
        uint stride = (cols + block - 1u) / block;
        device const uchar* w = weights + ulong(group * rows + row) * bpr;
        device const uchar* s = weights + ulong(groups * rows) * bpr + ulong(group * rows + row) * stride;
        sum = mistral_dot_row(w, s, x + ulong(group) * cols, cols, format, multiplier, lane);
    }
    sum = simd_sum(sum);
    if (lane == 0u) y[ulong(group) * rows + row] = sum;
}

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
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= rows) return;
    float gate, up;
    if (format <= 2u) {
        uint width = format == 0u ? 4u : 2u;
        ulong off = ulong(row) * cols * width;
        gate = mistral_dot_row(w1 + off, w1, x, cols, format, m1, lane);
        up   = mistral_dot_row(w3 + off, w3, x, cols, format, m3, lane);
    } else {
        uint bpr = (cols + 1u) >> 1;
        uint block = format == 3u ? 16u : 32u;
        uint stride = (cols + block - 1u) / block;
        ulong cOff = ulong(row) * bpr;
        ulong sBase = ulong(rows) * bpr + ulong(row) * stride;
        gate = mistral_dot_row(w1 + cOff, w1 + sBase, x, cols, format, m1, lane);
        up   = mistral_dot_row(w3 + cOff, w3 + sBase, x, cols, format, m3, lane);
    }
    gate = simd_sum(gate);
    up   = simd_sum(up);
    if (lane == 0u) y[row] = (gate / (1.0f + exp(-gate))) * up;
}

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
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = gid.x;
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
            float sc = m_scale(sRow[g], 3u);
            uint2 p = c8[g];
            float e0  = m_e2m1(p.x & 15u),        e1  = m_e2m1((p.x >> 4) & 15u);
            float e2  = m_e2m1((p.x >> 8) & 15u), e3  = m_e2m1((p.x >> 12) & 15u);
            float e4  = m_e2m1((p.x >> 16) & 15u),e5  = m_e2m1((p.x >> 20) & 15u);
            float e6  = m_e2m1((p.x >> 24) & 15u),e7  = m_e2m1((p.x >> 28) & 15u);
            float e8  = m_e2m1(p.y & 15u),        e9  = m_e2m1((p.y >> 4) & 15u);
            float e10 = m_e2m1((p.y >> 8) & 15u), e11 = m_e2m1((p.y >> 12) & 15u);
            float e12 = m_e2m1((p.y >> 16) & 15u),e13 = m_e2m1((p.y >> 20) & 15u);
            float e14 = m_e2m1((p.y >> 24) & 15u),e15 = m_e2m1((p.y >> 28) & 15u);
            uint base = g << 4;
            for (uint t = 0u; t < nb; t++) {
                device const float4* x4 = reinterpret_cast<device const float4*>(x + ulong(b0 + t) * cols + base);
                float4 v0 = x4[0], v1 = x4[1], v2 = x4[2], v3 = x4[3];
                float gs = fma(e0, v0.x, fma(e1, v0.y, fma(e2, v0.z, e3 * v0.w)));
                gs = fma(e4, v1.x, fma(e5, v1.y, fma(e6, v1.z, fma(e7, v1.w, gs))));
                gs = fma(e8, v2.x, fma(e9, v2.y, fma(e10, v2.z, fma(e11, v2.w, gs))));
                gs = fma(e12, v3.x, fma(e13, v3.y, fma(e14, v3.z, fma(e15, v3.w, gs))));
                acc[t] = fma(gs, sc, acc[t]);
            }
        }
        for (uint t = 0u; t < nb; t++) acc[t] *= multiplier;
    } else if (format == 4u && (cols & 31u) == 0u) {
        uint bpr = cols >> 1, stride = cols >> 5;
        device const uint4* c16 = reinterpret_cast<device const uint4*>(w + ulong(row) * bpr);
        device const uchar* sRow = w + ulong(rows) * bpr + ulong(row) * stride;
        for (uint g = lane; g < stride; g += 32u) {
            float sc = m_scale(sRow[g], 4u);
            uint4 p = c16[g];
            uint words[4] = {p.x, p.y, p.z, p.w};
            uint base = g << 5;
            for (uint t = 0u; t < nb; t++) {
                device const float4* x4 = reinterpret_cast<device const float4*>(x + ulong(b0 + t) * cols + base);
                float gs = 0.0f;
                for (uint wi = 0u; wi < 4u; wi++) {
                    uint q = words[wi];
                    float4 v0 = x4[wi * 2u], v1 = x4[wi * 2u + 1u];
                    gs = fma(m_e2m1(q & 15u), v0.x, fma(m_e2m1((q >> 4) & 15u), v0.y,
                         fma(m_e2m1((q >> 8) & 15u), v0.z, fma(m_e2m1((q >> 12) & 15u), v0.w, gs))));
                    gs = fma(m_e2m1((q >> 16) & 15u), v1.x, fma(m_e2m1((q >> 20) & 15u), v1.y,
                         fma(m_e2m1((q >> 24) & 15u), v1.z, fma(m_e2m1((q >> 28) & 15u), v1.w, gs))));
                }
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
            acc[t] = mistral_dot_row(cw, cs, x + ulong(b0 + t) * cols, cols, format, multiplier, lane);
        }
    }
    for (uint t = 0u; t < nb; t++) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) y[ulong(b0 + t) * rows + row] = s;
    }
}
