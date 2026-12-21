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

// 32-lane SIMD-group cooperative 2-row vectorized float32 GEMV (4 warps = 128 threads/TG = 8 rows/TG).
kernel void q3t_m_gemv_f32(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    device const float* bias    [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant Q3TLinearParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int row0 = int(tgid) * 8 + int(sgid) * 2;
    if (row0 >= p.outDim) return;
    int row1 = row0 + 1;
    bool hasR1 = (row1 < p.outDim);
    device const float* w0 = w + size_t(row0) * size_t(p.inDim);
    device const float* w1 = hasR1 ? (w + size_t(row1) * size_t(p.inDim)) : w0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int vecN = p.inDim >> 2;
    if (vecN > 0 && ((p.inDim & 3) == 0) && ((reinterpret_cast<ulong>(x) & 15) == 0) && ((reinterpret_cast<ulong>(w0) & 15) == 0)) {
        device const float4* xv = reinterpret_cast<device const float4*>(x);
        device const float4* w0v = reinterpret_cast<device const float4*>(w0);
        device const float4* w1v = reinterpret_cast<device const float4*>(w1);
        for (int i = int(lane); i < vecN; i += 32) {
            float4 x4 = xv[i];
            float4 a4 = w0v[i];
            acc0 += dot(a4, x4);
            if (hasR1) {
                float4 b4 = w1v[i];
                acc1 += dot(b4, x4);
            }
        }
    } else {
        for (int i = int(lane); i < p.inDim; i += 32) {
            float xv = x[i];
            acc0 = fma(w0[i], xv, acc0);
            if (hasR1) acc1 = fma(w1[i], xv, acc1);
        }
    }
    acc0 = simd_sum(acc0);
    if (hasR1) acc1 = simd_sum(acc1);
    if (lane == 0) {
        out[row0] = acc0 + ((p.hasBias != 0) ? bias[row0] : 0.0f);
        if (hasR1) out[row1] = acc1 + ((p.hasBias != 0) ? bias[row1] : 0.0f);
    }
}

// 32-lane SIMD-group cooperative 2-row vectorized Q8 GEMV/GEMM (4 warps = 128 threads/TG = 8 rows/TG).
kernel void q3t_m_linear_q8(
    device const float* x       [[buffer(0)]],
    device const char* w        [[buffer(1)]],
    device const float* scales  [[buffer(2)]],
    device const float* bias    [[buffer(3)]],
    device float* out           [[buffer(4)]],
    constant Q3TLinearParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    int row0 = int(tgid.x) * 8 + int(sgid) * 2;
    int tBase = int(tgid.y) * 4;
    if (row0 >= p.outDim || tBase >= p.T) return;
    int row1 = row0 + 1;
    bool hasR1 = (row1 < p.outDim);
    int groupsPerRow = (p.inDim + p.groupSize - 1) / p.groupSize;
    device const char* w0 = w + size_t(row0) * size_t(p.inDim);
    device const char* w1 = hasR1 ? (w + size_t(row1) * size_t(p.inDim)) : w0;
    device const float* sc0 = scales + size_t(row0) * size_t(groupsPerRow);
    device const float* sc1 = hasR1 ? (scales + size_t(row1) * size_t(groupsPerRow)) : sc0;
    bool perRowScale = (groupsPerRow == 1);
    bool aligned4 = ((p.inDim & 3) == 0) && ((p.groupSize & 3) == 0 || perRowScale) &&
                    ((reinterpret_cast<ulong>(x) & 15) == 0) && ((reinterpret_cast<ulong>(w0) & 3) == 0);
    int vecN = p.inDim >> 2;
    int gs4 = p.groupSize >> 2;
    bool pow2GS = (!perRowScale && gs4 > 0 && ((gs4 & (gs4 - 1)) == 0));
    uint gShift = pow2GS ? ctz(uint(gs4)) : 0u;

    if (p.T == 1) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (aligned4 && vecN > 0) {
            device const float4* xv = reinterpret_cast<device const float4*>(x);
            device const char4* w0v = reinterpret_cast<device const char4*>(w0);
            device const char4* w1v = reinterpret_cast<device const char4*>(w1);
            if (perRowScale) {
                for (int i = int(lane); i < vecN; i += 32) {
                    float4 x4 = xv[i];
                    char4 q0 = w0v[i];
                    acc0 += dot(float4(q0), x4);
                    if (hasR1) {
                        char4 q1 = w1v[i];
                        acc1 += dot(float4(q1), x4);
                    }
                }
                acc0 *= sc0[0];
                if (hasR1) acc1 *= sc1[0];
            } else {
                for (int i = int(lane); i < vecN; i += 32) {
                    int g = pow2GS ? (i >> gShift) : ((i << 2) / p.groupSize);
                    float4 x4 = xv[i];
                    char4 q0 = w0v[i];
                    acc0 = fma(sc0[g], dot(float4(q0), x4), acc0);
                    if (hasR1) {
                        char4 q1 = w1v[i];
                        acc1 = fma(sc1[g], dot(float4(q1), x4), acc1);
                    }
                }
            }
        } else {
            for (int i = int(lane); i < p.inDim; i += 32) {
                int g = perRowScale ? 0 : (i / p.groupSize);
                float xv = x[i];
                acc0 = fma(float(w0[i]) * sc0[g], xv, acc0);
                if (hasR1) acc1 = fma(float(w1[i]) * sc1[g], xv, acc1);
            }
        }
        acc0 = simd_sum(acc0);
        if (hasR1) acc1 = simd_sum(acc1);
        if (lane == 0) {
            out[row0] = acc0 + ((p.hasBias != 0) ? bias[row0] : 0.0f);
            if (hasR1) out[row1] = acc1 + ((p.hasBias != 0) ? bias[row1] : 0.0f);
        }
        return;
    }

    int tCount = min(4, p.T - tBase);
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (aligned4 && vecN > 0) {
        device const char4* w0v = reinterpret_cast<device const char4*>(w0);
        device const char4* w1v = reinterpret_cast<device const char4*>(w1);
        device const float4* xv0 = reinterpret_cast<device const float4*>(x + size_t(tBase) * size_t(p.inDim));
        for (int i = int(lane); i < vecN; i += 32) {
            int g = perRowScale ? 0 : (pow2GS ? (i >> gShift) : ((i << 2) / p.groupSize));
            float4 wf0 = float4(w0v[i]) * (perRowScale ? 1.0f : sc0[g]);
            float4 wf1 = hasR1 ? (float4(w1v[i]) * (perRowScale ? 1.0f : sc1[g])) : float4(0.0f);
            for (int k = 0; k < tCount; ++k) {
                float4 x4 = xv0[size_t(k) * size_t(vecN) + size_t(i)];
                acc0[k] += dot(wf0, x4);
                if (hasR1) acc1[k] += dot(wf1, x4);
            }
        }
        if (perRowScale) {
            float s0 = sc0[0];
            float s1 = hasR1 ? sc1[0] : 0.0f;
            for (int k = 0; k < tCount; ++k) {
                acc0[k] *= s0;
                if (hasR1) acc1[k] *= s1;
            }
        }
    } else {
        for (int i = int(lane); i < p.inDim; i += 32) {
            int g = perRowScale ? 0 : (i / p.groupSize);
            float wf0 = float(w0[i]) * sc0[g];
            float wf1 = hasR1 ? (float(w1[i]) * sc1[g]) : 0.0f;
            for (int k = 0; k < tCount; ++k) {
                float xv = x[size_t(tBase + k) * size_t(p.inDim) + size_t(i)];
                acc0[k] = fma(wf0, xv, acc0[k]);
                if (hasR1) acc1[k] = fma(wf1, xv, acc1[k]);
            }
        }
    }
    float b0 = (p.hasBias != 0) ? bias[row0] : 0.0f;
    float b1 = (p.hasBias != 0 && hasR1) ? bias[row1] : 0.0f;
    for (int k = 0; k < tCount; ++k) {
        float r0 = simd_sum(acc0[k]);
        float r1 = hasR1 ? simd_sum(acc1[k]) : 0.0f;
        if (lane == 0) {
            size_t oBase = size_t(tBase + k) * size_t(p.outDim);
            out[oBase + size_t(row0)] = r0 + b0;
            if (hasR1) out[oBase + size_t(row1)] = r1 + b1;
        }
    }
}

// 32-lane SIMD-group cooperative 2-row vectorized Q4 GEMV/GEMM (4 warps = 128 threads/TG = 8 rows/TG).
kernel void q3t_m_linear_q4(
    device const float* x       [[buffer(0)]],
    device const uchar* w       [[buffer(1)]],
    device const float* scales  [[buffer(2)]],
    device const float* bias    [[buffer(3)]],
    device float* out           [[buffer(4)]],
    constant Q3TLinearParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    int row0 = int(tgid.x) * 8 + int(sgid) * 2;
    int tBase = int(tgid.y) * 4;
    if (row0 >= p.outDim || tBase >= p.T) return;
    int row1 = row0 + 1;
    bool hasR1 = (row1 < p.outDim);
    int bytesPerRow = (p.inDim + 1) >> 1;
    int groupsPerRow = (p.inDim + p.groupSize - 1) / p.groupSize;
    device const uchar* w0 = w + size_t(row0) * size_t(bytesPerRow);
    device const uchar* w1 = hasR1 ? (w + size_t(row1) * size_t(bytesPerRow)) : w0;
    device const float* sc0 = scales + size_t(row0) * size_t(groupsPerRow);
    device const float* sc1 = hasR1 ? (scales + size_t(row1) * size_t(groupsPerRow)) : sc0;
    bool perRowScale = (groupsPerRow == 1);
    bool aligned8 = ((p.inDim & 7) == 0) && ((p.groupSize & 7) == 0 || perRowScale) &&
                    ((reinterpret_cast<ulong>(x) & 15) == 0) && ((reinterpret_cast<ulong>(w0) & 3) == 0);
    int vec8N = p.inDim >> 3;
    int gs8 = p.groupSize >> 3;
    bool pow2GS = (!perRowScale && gs8 > 0 && ((gs8 & (gs8 - 1)) == 0));
    uint gShift = pow2GS ? ctz(uint(gs8)) : 0u;

    if (p.T == 1) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (aligned8 && vec8N > 0) {
            device const float4* xv = reinterpret_cast<device const float4*>(x);
            device const uchar4* w0v = reinterpret_cast<device const uchar4*>(w0);
            device const uchar4* w1v = reinterpret_cast<device const uchar4*>(w1);
            if (perRowScale) {
                for (int i = int(lane); i < vec8N; i += 32) {
                    float4 x0 = xv[i * 2];
                    float4 x1 = xv[i * 2 + 1];
                    uchar4 b0 = w0v[i];
                    float4 lo0 = float4(int(b0.x & 0x0F) - 8, int(b0.x >> 4) - 8, int(b0.y & 0x0F) - 8, int(b0.y >> 4) - 8);
                    float4 hi0 = float4(int(b0.z & 0x0F) - 8, int(b0.z >> 4) - 8, int(b0.w & 0x0F) - 8, int(b0.w >> 4) - 8);
                    acc0 += dot(lo0, x0) + dot(hi0, x1);
                    if (hasR1) {
                        uchar4 b1 = w1v[i];
                        float4 lo1 = float4(int(b1.x & 0x0F) - 8, int(b1.x >> 4) - 8, int(b1.y & 0x0F) - 8, int(b1.y >> 4) - 8);
                        float4 hi1 = float4(int(b1.z & 0x0F) - 8, int(b1.z >> 4) - 8, int(b1.w & 0x0F) - 8, int(b1.w >> 4) - 8);
                        acc1 += dot(lo1, x0) + dot(hi1, x1);
                    }
                }
                acc0 *= sc0[0];
                if (hasR1) acc1 *= sc1[0];
            } else {
                for (int i = int(lane); i < vec8N; i += 32) {
                    int g = pow2GS ? (i >> gShift) : ((i << 3) / p.groupSize);
                    float4 x0 = xv[i * 2];
                    float4 x1 = xv[i * 2 + 1];
                    uchar4 b0 = w0v[i];
                    float4 lo0 = float4(int(b0.x & 0x0F) - 8, int(b0.x >> 4) - 8, int(b0.y & 0x0F) - 8, int(b0.y >> 4) - 8);
                    float4 hi0 = float4(int(b0.z & 0x0F) - 8, int(b0.z >> 4) - 8, int(b0.w & 0x0F) - 8, int(b0.w >> 4) - 8);
                    acc0 = fma(sc0[g], dot(lo0, x0) + dot(hi0, x1), acc0);
                    if (hasR1) {
                        uchar4 b1 = w1v[i];
                        float4 lo1 = float4(int(b1.x & 0x0F) - 8, int(b1.x >> 4) - 8, int(b1.y & 0x0F) - 8, int(b1.y >> 4) - 8);
                        float4 hi1 = float4(int(b1.z & 0x0F) - 8, int(b1.z >> 4) - 8, int(b1.w & 0x0F) - 8, int(b1.w >> 4) - 8);
                        acc1 = fma(sc1[g], dot(lo1, x0) + dot(hi1, x1), acc1);
                    }
                }
            }
        } else {
            for (int i = int(lane); i < p.inDim; i += 32) {
                int g = perRowScale ? 0 : (i / p.groupSize);
                float xv = x[i];
                uchar bw0 = w0[i >> 1];
                int nib0 = ((i & 1) == 0) ? (bw0 & 0x0F) : (bw0 >> 4);
                acc0 = fma(float(nib0 - 8) * sc0[g], xv, acc0);
                if (hasR1) {
                    uchar bw1 = w1[i >> 1];
                    int nib1 = ((i & 1) == 0) ? (bw1 & 0x0F) : (bw1 >> 4);
                    acc1 = fma(float(nib1 - 8) * sc1[g], xv, acc1);
                }
            }
        }
        acc0 = simd_sum(acc0);
        if (hasR1) acc1 = simd_sum(acc1);
        if (lane == 0) {
            out[row0] = acc0 + ((p.hasBias != 0) ? bias[row0] : 0.0f);
            if (hasR1) out[row1] = acc1 + ((p.hasBias != 0) ? bias[row1] : 0.0f);
        }
        return;
    }

    int tCount = min(4, p.T - tBase);
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (aligned8 && vec8N > 0) {
        device const uchar4* w0v = reinterpret_cast<device const uchar4*>(w0);
        device const uchar4* w1v = reinterpret_cast<device const uchar4*>(w1);
        device const float4* xv0 = reinterpret_cast<device const float4*>(x + size_t(tBase) * size_t(p.inDim));
        int vec4Stride = p.inDim >> 2;
        for (int i = int(lane); i < vec8N; i += 32) {
            int g = perRowScale ? 0 : (pow2GS ? (i >> gShift) : ((i << 3) / p.groupSize));
            float s0 = perRowScale ? 1.0f : sc0[g];
            float s1 = (hasR1 && !perRowScale) ? sc1[g] : 1.0f;
            uchar4 b0 = w0v[i];
            float4 lo0 = float4(int(b0.x & 0x0F) - 8, int(b0.x >> 4) - 8, int(b0.y & 0x0F) - 8, int(b0.y >> 4) - 8) * s0;
            float4 hi0 = float4(int(b0.z & 0x0F) - 8, int(b0.z >> 4) - 8, int(b0.w & 0x0F) - 8, int(b0.w >> 4) - 8) * s0;
            float4 lo1 = float4(0.0f), hi1 = float4(0.0f);
            if (hasR1) {
                uchar4 b1 = w1v[i];
                lo1 = float4(int(b1.x & 0x0F) - 8, int(b1.x >> 4) - 8, int(b1.y & 0x0F) - 8, int(b1.y >> 4) - 8) * s1;
                hi1 = float4(int(b1.z & 0x0F) - 8, int(b1.z >> 4) - 8, int(b1.w & 0x0F) - 8, int(b1.w >> 4) - 8) * s1;
            }
            for (int k = 0; k < tCount; ++k) {
                size_t xk = size_t(k) * size_t(vec4Stride) + size_t(i * 2);
                float4 x0 = xv0[xk];
                float4 x1 = xv0[xk + 1];
                acc0[k] += dot(lo0, x0) + dot(hi0, x1);
                if (hasR1) acc1[k] += dot(lo1, x0) + dot(hi1, x1);
            }
        }
        if (perRowScale) {
            float s0 = sc0[0];
            float s1 = hasR1 ? sc1[0] : 0.0f;
            for (int k = 0; k < tCount; ++k) {
                acc0[k] *= s0;
                if (hasR1) acc1[k] *= s1;
            }
        }
    } else {
        for (int i = int(lane); i < p.inDim; i += 32) {
            int g = perRowScale ? 0 : (i / p.groupSize);
            uchar bw0 = w0[i >> 1];
            int nib0 = ((i & 1) == 0) ? (bw0 & 0x0F) : (bw0 >> 4);
            float wf0 = float(nib0 - 8) * sc0[g];
            float wf1 = 0.0f;
            if (hasR1) {
                uchar bw1 = w1[i >> 1];
                int nib1 = ((i & 1) == 0) ? (bw1 & 0x0F) : (bw1 >> 4);
                wf1 = float(nib1 - 8) * sc1[g];
            }
            for (int k = 0; k < tCount; ++k) {
                float xv = x[size_t(tBase + k) * size_t(p.inDim) + size_t(i)];
                acc0[k] = fma(wf0, xv, acc0[k]);
                if (hasR1) acc1[k] = fma(wf1, xv, acc1[k]);
            }
        }
    }
    float b0 = (p.hasBias != 0) ? bias[row0] : 0.0f;
    float b1 = (p.hasBias != 0 && hasR1) ? bias[row1] : 0.0f;
    for (int k = 0; k < tCount; ++k) {
        float r0 = simd_sum(acc0[k]);
        float r1 = hasR1 ? simd_sum(acc1[k]) : 0.0f;
        if (lane == 0) {
            size_t oBase = size_t(tBase + k) * size_t(p.outDim);
            out[oBase + size_t(row0)] = r0 + b0;
            if (hasR1) out[oBase + size_t(row1)] = r1 + b1;
        }
    }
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
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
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
    vsum = simd_sum(vsum);
    threadgroup float smem[8];
    uint numSG = (tsz + 31u) >> 5;
    if (lane == 0) smem[sgid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float s = (lane < numSG) ? smem[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) smem[0] = rsqrt(s / float(p.C) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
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

// Precomputed SnakeBeta: expAlpha = exp(alpha), invExpBeta = 1 / (exp(beta) + 1e-9).
kernel void q3t_m_snake_beta_f32(
    device const float* x           [[buffer(0)]],
    device const float* expAlpha    [[buffer(1)]],
    device const float* invExpBeta  [[buffer(2)]],
    device float* out               [[buffer(3)]],
    constant Q3TSnakeParams& p      [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    int total = p.C * p.T;
    if (int(gid) >= total) return;
    int c = int(gid) / p.T;
    float a = expAlpha[c];
    float invB = invExpBeta[c];
    float v = x[gid];
    float s = sin(v * a);
    out[gid] = fma(invB, s * s, v);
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

// ---------- CodePredictor 1-command-buffer kernels ----------

struct Q3TCPEmbedStepParams {
    int prevIdx;
    int projVocab;
    int projDim;
    int rawVocab;
    int rawDim;
    int doProj;
    int doSum;
};

// Reads outCodes[prevIdx], writes projected embed into dstProj, and/or accumulates raw embed into dstSum.
kernel void q3t_m_cp_embed_step_f32(
    device const int* outCodes      [[buffer(0)]],
    device const float* projTable   [[buffer(1)]],
    device float* dstProj           [[buffer(2)]],
    device const float* rawTable    [[buffer(3)]],
    device float* dstSum            [[buffer(4)]],
    constant Q3TCPEmbedStepParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    int maxN = max(p.doProj ? p.projDim : 0, p.doSum ? p.rawDim : 0);
    if (int(gid) >= maxN) return;
    int code = outCodes[p.prevIdx];
    if (p.doProj != 0 && int(gid) < p.projDim) {
        int id = clamp(code, 0, p.projVocab - 1);
        dstProj[gid] = projTable[size_t(id) * size_t(p.projDim) + size_t(gid)];
    }
    if (p.doSum != 0 && int(gid) < p.rawDim) {
        int id = clamp(code, 0, p.rawVocab - 1);
        dstSum[gid] += rawTable[size_t(id) * size_t(p.rawDim) + size_t(gid)];
    }
}

struct Q3TSampleParams {
    int vocab;
    int outIdx;
    int doSample;
    int topK;
    float invTemp;
    float topP;
    uint seedLo;
    uint seedHi;
};

static inline ulong q3t_splitmix64(ulong x) {
    x += 0x9e3779b97f4a7c15UL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9UL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebUL;
    return x ^ (x >> 31);
}

static inline float q3t_rand_u01(uint seedLo, uint seedHi, uint step) {
    ulong seed = (ulong(seedHi) << 32) | ulong(seedLo);
    ulong r = q3t_splitmix64(seed ^ (ulong(step + 1u) * 0xd1b54a32d192ed03UL));
    return float(r >> 40) * (1.0f / 16777216.0f);
}

static inline void q3t_simd_argmax(thread float& val, thread int& idx) {
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(val, offset);
        int oi = simd_shuffle_down(idx, offset);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

static inline void q3t_tg_argmax(
    float myVal, int myIdx,
    uint sgid, uint lane,
    threadgroup float* smVal,
    threadgroup int* smIdx,
    thread float& outVal,
    thread int& outIdx
) {
    float v = myVal;
    int id = myIdx;
    q3t_simd_argmax(v, id);
    if (lane == 0) {
        smVal[sgid] = v;
        smIdx[sgid] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float wv = (lane < 8u) ? smVal[lane] : -INFINITY;
        int wid = (lane < 8u) ? smIdx[lane] : 0x7fffffff;
        q3t_simd_argmax(wv, wid);
        if (lane == 0) {
            smVal[0] = wv;
            smIdx[0] = wid;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    outVal = smVal[0];
    outIdx = smIdx[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Single-threadgroup (256 threads) exact greedy / Top-K / Top-P SplitMix64 sampler.
kernel void q3t_m_sample_topk_topp(
    device const float* logits  [[buffer(0)]],
    device int* outCodes        [[buffer(1)]],
    constant Q3TSampleParams& p [[buffer(2)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float smVal[8];
    threadgroup int smIdx[8];
    threadgroup float candVal[256];
    threadgroup int candIdx[256];
    threadgroup float candProb[256];

    if (p.vocab <= 0) {
        if (tid == 0) outCodes[p.outIdx] = 0;
        return;
    }

    // Greedy path
    if (p.doSample == 0 || p.invTemp <= 0.0f) {
        float bestV = -INFINITY;
        int bestI = 0x7fffffff;
        for (int i = int(tid); i < p.vocab; i += 256) {
            float v = logits[i];
            if (!isnan(v) && (v > bestV || (v == bestV && i < bestI))) {
                bestV = v;
                bestI = i;
            }
        }
        float gV = -INFINITY;
        int gI = 0;
        q3t_tg_argmax(bestV, bestI, sgid, lane, smVal, smIdx, gV, gI);
        if (tid == 0) outCodes[p.outIdx] = (gI == 0x7fffffff) ? 0 : gI;
        return;
    }

    // Full-vocab sampling when topK <= 0 and topP >= 1.0 (no sort needed).
    if (p.topK <= 0 && (p.topP <= 0.0f || p.topP >= 1.0f)) {
        float myMax = -INFINITY;
        for (int i = int(tid); i < p.vocab; i += 256) {
            float v = logits[i];
            if (!isnan(v) && !(isinf(v) && v < 0.0f)) {
                float sv = v * p.invTemp;
                if (sv > myMax) myMax = sv;
            }
        }
        myMax = simd_max(myMax);
        if (lane == 0) smVal[sgid] = myMax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0) {
            float w = (lane < 8u) ? smVal[lane] : -INFINITY;
            w = simd_max(w);
            if (lane == 0) smVal[0] = w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float maxL = smVal[0];
        if (!isfinite(maxL)) {
            if (tid == 0) outCodes[p.outIdx] = 0;
            return;
        }
        float mySum = 0.0f;
        for (int i = int(tid); i < p.vocab; i += 256) {
            float v = logits[i];
            if (!isnan(v) && !(isinf(v) && v < 0.0f)) {
                mySum += exp(v * p.invTemp - maxL);
            }
        }
        mySum = simd_sum(mySum);
        if (lane == 0) smVal[sgid] = mySum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float total = 0.0f;
            for (int s = 0; s < 8; ++s) total += smVal[s];
            float target = q3t_rand_u01(p.seedLo, p.seedHi, uint(p.outIdx)) * total;
            float cum = 0.0f;
            int chosen = 0;
            int lastValid = 0;
            for (int i = 0; i < p.vocab; ++i) {
                float v = logits[i];
                if (!isnan(v) && !(isinf(v) && v < 0.0f)) {
                    lastValid = i;
                    cum += exp(v * p.invTemp - maxL);
                    if (cum > target) {
                        chosen = i;
                        lastValid = -1;
                        break;
                    }
                }
            }
            outCodes[p.outIdx] = (lastValid >= 0) ? lastValid : chosen;
        }
        return;
    }

    // Exact iterative Top-K (capped to 256) with register caching for vocab <= 2048.
    int k = (p.topK > 0) ? min(p.topK, min(p.vocab, 256)) : min(p.vocab, 256);
    int found = 0;
    if (p.vocab <= 2048) {
        float regs[8];
        for (int j = 0; j < 8; ++j) {
            int idx = int(tid) + j * 256;
            if (idx < p.vocab) {
                float v = logits[idx];
                regs[j] = (!isnan(v) && !(isinf(v) && v < 0.0f)) ? (v * p.invTemp) : -INFINITY;
            } else {
                regs[j] = -INFINITY;
            }
        }
        for (int r = 0; r < k; ++r) {
            float bestV = -INFINITY;
            int bestI = 0x7fffffff;
            int bestJ = -1;
            for (int j = 0; j < 8; ++j) {
                int idx = int(tid) + j * 256;
                float v = regs[j];
                if (v > bestV || (v == bestV && v > -INFINITY && idx < bestI)) {
                    bestV = v;
                    bestI = idx;
                    bestJ = j;
                }
            }
            float gV = -INFINITY;
            int gI = 0x7fffffff;
            q3t_tg_argmax(bestV, bestI, sgid, lane, smVal, smIdx, gV, gI);
            if (!isfinite(gV) || gI == 0x7fffffff) break;
            if (tid == 0) {
                candVal[r] = gV;
                candIdx[r] = gI;
            }
            if (bestI == gI && bestJ >= 0) {
                regs[bestJ] = -INFINITY;
            }
            found = r + 1;
        }
    } else {
        for (int r = 0; r < k; ++r) {
            float bestV = -INFINITY;
            int bestI = 0x7fffffff;
            for (int i = int(tid); i < p.vocab; i += 256) {
                float raw = logits[i];
                if (isnan(raw) || (isinf(raw) && raw < 0.0f)) continue;
                bool taken = false;
                for (int prev = 0; prev < r; ++prev) {
                    if (candIdx[prev] == i) { taken = true; break; }
                }
                if (taken) continue;
                float sv = raw * p.invTemp;
                if (sv > bestV || (sv == bestV && i < bestI)) {
                    bestV = sv;
                    bestI = i;
                }
            }
            float gV = -INFINITY;
            int gI = 0x7fffffff;
            q3t_tg_argmax(bestV, bestI, sgid, lane, smVal, smIdx, gV, gI);
            if (!isfinite(gV) || gI == 0x7fffffff) break;
            if (tid == 0) {
                candVal[r] = gV;
                candIdx[r] = gI;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            found = r + 1;
        }
    }

    if (tid == 0) {
        if (found == 0) {
            outCodes[p.outIdx] = 0;
            return;
        }
        if (found == 1) {
            outCodes[p.outIdx] = candIdx[0];
            return;
        }
        float maxL = candVal[0];
        float sumP = 0.0f;
        for (int i = 0; i < found; ++i) {
            float pr = exp(candVal[i] - maxL);
            candProb[i] = pr;
            sumP += pr;
        }
        float invSum = 1.0f / sumP;
        for (int i = 0; i < found; ++i) candProb[i] *= invSum;

        int cutoff = found;
        if (p.topP > 0.0f && p.topP < 1.0f) {
            float cum = 0.0f;
            for (int i = 0; i < found; ++i) {
                cum += candProb[i];
                if (cum >= p.topP) {
                    cutoff = i + 1;
                    break;
                }
            }
            if (cutoff < 1) cutoff = 1;
            float kept = 0.0f;
            for (int i = 0; i < cutoff; ++i) kept += candProb[i];
            float invKept = 1.0f / kept;
            for (int i = 0; i < cutoff; ++i) candProb[i] *= invKept;
        }

        float u = q3t_rand_u01(p.seedLo, p.seedHi, uint(p.outIdx));
        float cum = 0.0f;
        int chosen = candIdx[cutoff - 1];
        for (int i = 0; i < cutoff; ++i) {
            cum += candProb[i];
            if (u < cum) {
                chosen = candIdx[i];
                break;
            }
        }
        outCodes[p.outIdx] = chosen;
    }
}

// ---------- Fused T=1 Decode Kernels (Talker + CodePredictor) ----------

struct Q3TAddNormParams {
    int C;
    float eps;
    int hasWeight;
};

// x[c] += delta[c]; out[c] = x[c] * rsqrt(mean(x^2) + eps) * (hasWeight ? w[c] : 1.0f).
kernel void q3t_m_add_rmsnorm_f32(
    device float* x               [[buffer(0)]],
    device const float* delta     [[buffer(1)]],
    device const float* w         [[buffer(2)]],
    device float* out             [[buffer(3)]],
    constant Q3TAddNormParams& p  [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tsz  [[threads_per_threadgroup]]
) {
    float vsum = 0.0f;
    bool aligned4 = ((p.C & 3) == 0) &&
                    (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(delta) |
                       reinterpret_cast<ulong>(w) | reinterpret_cast<ulong>(out)) & 15) == 0);
    if (aligned4) {
        device float4* x4 = reinterpret_cast<device float4*>(x);
        device const float4* d4 = reinterpret_cast<device const float4*>(delta);
        int C4 = p.C >> 2;
        for (int i = int(tid); i < C4; i += int(tsz)) {
            float4 s = x4[i] + d4[i];
            x4[i] = s;
            vsum += dot(s, s);
        }
    } else {
        for (int c = int(tid); c < p.C; c += int(tsz)) {
            float v = x[c] + delta[c];
            x[c] = v;
            vsum = fma(v, v, vsum);
        }
    }
    vsum = simd_sum(vsum);
    threadgroup float smem[8];
    uint numSG = (tsz + 31u) >> 5;
    if (lane == 0) smem[sgid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float s = (lane < numSG) ? smem[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) smem[0] = rsqrt(s / float(p.C) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    if (aligned4) {
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        device const float4* w4 = reinterpret_cast<device const float4*>(w);
        device float4* o4 = reinterpret_cast<device float4*>(out);
        int C4 = p.C >> 2;
        for (int i = int(tid); i < C4; i += int(tsz)) {
            float4 g = (p.hasWeight != 0) ? w4[i] : float4(1.0f);
            o4[i] = x4[i] * inv * g;
        }
    } else {
        for (int c = int(tid); c < p.C; c += int(tsz)) {
            float g = (p.hasWeight != 0) ? w[c] : 1.0f;
            out[c] = x[c] * inv * g;
        }
    }
}

struct Q3TQKNormRoPEKVParams {
    int startPos;
    int numQHeads;
    int numKVHeads;
    int headDim;
    float eps;
    float invThetaLog;
    int hasQNorm;
    int hasKNorm;
};

// 1 simdgroup (32 lanes) per head, 4 simdgroups (128 threads) per TG.
// Fuses optional Q/K RMSNorm + NeoX RoPE + KV cache append for T=1 decode (even headDim <= 256).
kernel void q3t_m_qknorm_rope_kv_f32(
    device float* Q                  [[buffer(0)]],
    device const float* K            [[buffer(1)]],
    device const float* V            [[buffer(2)]],
    device float* kCache             [[buffer(3)]],
    device float* vCache             [[buffer(4)]],
    device const float* qNorm        [[buffer(5)]],
    device const float* kNorm        [[buffer(6)]],
    constant Q3TQKNormRoPEKVParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sBuf[4][256];
    int h = int(tgid) * 4 + int(sgid);
    if (h >= p.numQHeads + p.numKVHeads) return;
    int halfDim = p.headDim >> 1;

    if (h < p.numQHeads) {
        device float* qh = Q + size_t(h) * size_t(p.headDim);
        if (p.hasQNorm != 0) {
            float vsum = 0.0f;
            for (int d = int(lane); d < p.headDim; d += 32) {
                float v = qh[d];
                vsum = fma(v, v, vsum);
                sBuf[sgid][d] = v;
            }
            vsum = simd_sum(vsum);
            float inv = rsqrt(vsum / float(p.headDim) + p.eps);
            for (int d = int(lane); d < p.headDim; d += 32) {
                sBuf[sgid][d] *= inv * qNorm[d];
            }
        } else {
            for (int d = int(lane); d < p.headDim; d += 32) {
                sBuf[sgid][d] = qh[d];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(lane); i < halfDim; i += 32) {
            float invFreq = exp(-(float(2 * i) / float(p.headDim)) * p.invThetaLog);
            float ang = float(p.startPos) * invFreq;
            float cs = cos(ang);
            float sn = sin(ang);
            float x0 = sBuf[sgid][i];
            float x1 = sBuf[sgid][i + halfDim];
            qh[i] = x0 * cs - x1 * sn;
            qh[i + halfDim] = x0 * sn + x1 * cs;
        }
    } else {
        int kh = h - p.numQHeads;
        int kvDim = p.numKVHeads * p.headDim;
        device const float* kIn = K + size_t(kh) * size_t(p.headDim);
        device const float* vIn = V + size_t(kh) * size_t(p.headDim);
        device float* kDst = kCache + size_t(p.startPos) * size_t(kvDim) + size_t(kh) * size_t(p.headDim);
        device float* vDst = vCache + size_t(p.startPos) * size_t(kvDim) + size_t(kh) * size_t(p.headDim);
        if (p.hasKNorm != 0) {
            float vsum = 0.0f;
            for (int d = int(lane); d < p.headDim; d += 32) {
                float v = kIn[d];
                vsum = fma(v, v, vsum);
                sBuf[sgid][d] = v;
                vDst[d] = vIn[d];
            }
            vsum = simd_sum(vsum);
            float inv = rsqrt(vsum / float(p.headDim) + p.eps);
            for (int d = int(lane); d < p.headDim; d += 32) {
                sBuf[sgid][d] *= inv * kNorm[d];
            }
        } else {
            for (int d = int(lane); d < p.headDim; d += 32) {
                sBuf[sgid][d] = kIn[d];
                vDst[d] = vIn[d];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(lane); i < halfDim; i += 32) {
            float invFreq = exp(-(float(2 * i) / float(p.headDim)) * p.invThetaLog);
            float ang = float(p.startPos) * invFreq;
            float cs = cos(ang);
            float sn = sin(ang);
            float x0 = sBuf[sgid][i];
            float x1 = sBuf[sgid][i + halfDim];
            kDst[i] = x0 * cs - x1 * sn;
            kDst[i + halfDim] = x0 * sn + x1 * cs;
        }
    }
}

struct Q3TFusedMLPParams {
    int rows;
    int cols;
    int groupSize;
};

static inline float q3t_q4_dot8_m(uchar4 b, float4 x0, float4 x1) {
    float4 lo = float4(int(b.x & 0x0F) - 8, int(b.x >> 4) - 8, int(b.y & 0x0F) - 8, int(b.y >> 4) - 8);
    float4 hi = float4(int(b.z & 0x0F) - 8, int(b.z >> 4) - 8, int(b.w & 0x0F) - 8, int(b.w >> 4) - 8);
    return dot(lo, x0) + dot(hi, x1);
}

// Fused Gate+Up+SwiGLU 2-row Q8 GEMV for T=1 (no bias, 128 threads/TG = 8 rows/TG).
kernel void q3t_m_gemv_gate_up_swiglu_q8(
    device const char* wGate     [[buffer(0)]],
    device const float* sGate    [[buffer(1)]],
    device const char* wUp       [[buffer(2)]],
    device const float* sUp      [[buffer(3)]],
    device const float* x        [[buffer(4)]],
    device float* out            [[buffer(5)]],
    constant Q3TFusedMLPParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = int(tgid) * 8 + int(sgid) * 2;
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool hasR1 = (r1 < p.rows);
    int groupsPerRow = (p.cols + p.groupSize - 1) / p.groupSize;
    size_t rowOff0 = size_t(r0) * size_t(p.cols);
    size_t rowOff1 = hasR1 ? (size_t(r1) * size_t(p.cols)) : rowOff0;
    size_t scOff0 = size_t(r0) * size_t(groupsPerRow);
    size_t scOff1 = hasR1 ? (size_t(r1) * size_t(groupsPerRow)) : scOff0;

    device const char* gw0 = wGate + rowOff0;
    device const char* gw1 = wGate + rowOff1;
    device const char* uw0 = wUp + rowOff0;
    device const char* uw1 = wUp + rowOff1;
    device const float* gs0 = sGate + scOff0;
    device const float* gs1 = sGate + scOff1;
    device const float* us0 = sUp + scOff0;
    device const float* us1 = sUp + scOff1;

    bool perRowScale = (groupsPerRow == 1);
    bool aligned4 = ((p.cols & 3) == 0) && ((p.groupSize & 3) == 0 || perRowScale) &&
                    ((reinterpret_cast<ulong>(x) & 15) == 0) &&
                    (((reinterpret_cast<ulong>(gw0) | reinterpret_cast<ulong>(uw0)) & 3) == 0);
    int vecN = p.cols >> 2;
    int gs4 = p.groupSize >> 2;
    bool pow2GS = (!perRowScale && gs4 > 0 && ((gs4 & (gs4 - 1)) == 0));
    uint gShift = pow2GS ? ctz(uint(gs4)) : 0u;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    if (aligned4 && vecN > 0) {
        device const float4* xv = reinterpret_cast<device const float4*>(x);
        device const char4* gw0v = reinterpret_cast<device const char4*>(gw0);
        device const char4* gw1v = reinterpret_cast<device const char4*>(gw1);
        device const char4* uw0v = reinterpret_cast<device const char4*>(uw0);
        device const char4* uw1v = reinterpret_cast<device const char4*>(uw1);
        if (perRowScale) {
            for (int i = int(lane); i < vecN; i += 32) {
                float4 x4 = xv[i];
                g0 += dot(float4(gw0v[i]), x4);
                u0 += dot(float4(uw0v[i]), x4);
                if (hasR1) {
                    g1 += dot(float4(gw1v[i]), x4);
                    u1 += dot(float4(uw1v[i]), x4);
                }
            }
            g0 *= gs0[0];
            u0 *= us0[0];
            if (hasR1) { g1 *= gs1[0]; u1 *= us1[0]; }
        } else {
            for (int i = int(lane); i < vecN; i += 32) {
                int g = pow2GS ? (i >> gShift) : ((i << 2) / p.groupSize);
                float4 x4 = xv[i];
                g0 = fma(gs0[g], dot(float4(gw0v[i]), x4), g0);
                u0 = fma(us0[g], dot(float4(uw0v[i]), x4), u0);
                if (hasR1) {
                    g1 = fma(gs1[g], dot(float4(gw1v[i]), x4), g1);
                    u1 = fma(us1[g], dot(float4(uw1v[i]), x4), u1);
                }
            }
        }
    } else {
        for (int i = int(lane); i < p.cols; i += 32) {
            int g = perRowScale ? 0 : (i / p.groupSize);
            float xv = x[i];
            g0 = fma(float(gw0[i]) * gs0[g], xv, g0);
            u0 = fma(float(uw0[i]) * us0[g], xv, u0);
            if (hasR1) {
                g1 = fma(float(gw1[i]) * gs1[g], xv, g1);
                u1 = fma(float(uw1[i]) * us1[g], xv, u1);
            }
        }
    }
    g0 = simd_sum(g0);
    u0 = simd_sum(u0);
    if (hasR1) { g1 = simd_sum(g1); u1 = simd_sum(u1); }
    if (lane == 0) {
        out[r0] = (g0 / (1.0f + exp(-g0))) * u0;
        if (hasR1) out[r1] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

// Fused Gate+Up+SwiGLU 2-row Q4 GEMV for T=1 (no bias, 128 threads/TG = 8 rows/TG).
kernel void q3t_m_gemv_gate_up_swiglu_q4(
    device const uchar* wGate    [[buffer(0)]],
    device const float* sGate    [[buffer(1)]],
    device const uchar* wUp      [[buffer(2)]],
    device const float* sUp      [[buffer(3)]],
    device const float* x        [[buffer(4)]],
    device float* out            [[buffer(5)]],
    constant Q3TFusedMLPParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = int(tgid) * 8 + int(sgid) * 2;
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool hasR1 = (r1 < p.rows);
    int bytesPerRow = (p.cols + 1) >> 1;
    int groupsPerRow = (p.cols + p.groupSize - 1) / p.groupSize;
    size_t rowOff0 = size_t(r0) * size_t(bytesPerRow);
    size_t rowOff1 = hasR1 ? (size_t(r1) * size_t(bytesPerRow)) : rowOff0;
    size_t scOff0 = size_t(r0) * size_t(groupsPerRow);
    size_t scOff1 = hasR1 ? (size_t(r1) * size_t(groupsPerRow)) : scOff0;

    device const uchar* gw0 = wGate + rowOff0;
    device const uchar* gw1 = wGate + rowOff1;
    device const uchar* uw0 = wUp + rowOff0;
    device const uchar* uw1 = wUp + rowOff1;
    device const float* gs0 = sGate + scOff0;
    device const float* gs1 = sGate + scOff1;
    device const float* us0 = sUp + scOff0;
    device const float* us1 = sUp + scOff1;

    bool perRowScale = (groupsPerRow == 1);
    bool aligned8 = ((p.cols & 7) == 0) && ((p.groupSize & 7) == 0 || perRowScale) &&
                    ((reinterpret_cast<ulong>(x) & 15) == 0) &&
                    (((reinterpret_cast<ulong>(gw0) | reinterpret_cast<ulong>(uw0)) & 3) == 0);
    int vec8N = p.cols >> 3;
    int gs8 = p.groupSize >> 3;
    bool pow2GS = (!perRowScale && gs8 > 0 && ((gs8 & (gs8 - 1)) == 0));
    uint gShift = pow2GS ? ctz(uint(gs8)) : 0u;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    if (aligned8 && vec8N > 0) {
        device const float4* xv = reinterpret_cast<device const float4*>(x);
        device const uchar4* gw0v = reinterpret_cast<device const uchar4*>(gw0);
        device const uchar4* gw1v = reinterpret_cast<device const uchar4*>(gw1);
        device const uchar4* uw0v = reinterpret_cast<device const uchar4*>(uw0);
        device const uchar4* uw1v = reinterpret_cast<device const uchar4*>(uw1);
        if (perRowScale) {
            for (int i = int(lane); i < vec8N; i += 32) {
                float4 x0 = xv[i * 2];
                float4 x1 = xv[i * 2 + 1];
                g0 += q3t_q4_dot8_m(gw0v[i], x0, x1);
                u0 += q3t_q4_dot8_m(uw0v[i], x0, x1);
                if (hasR1) {
                    g1 += q3t_q4_dot8_m(gw1v[i], x0, x1);
                    u1 += q3t_q4_dot8_m(uw1v[i], x0, x1);
                }
            }
            g0 *= gs0[0];
            u0 *= us0[0];
            if (hasR1) { g1 *= gs1[0]; u1 *= us1[0]; }
        } else {
            for (int i = int(lane); i < vec8N; i += 32) {
                int g = pow2GS ? (i >> gShift) : ((i << 3) / p.groupSize);
                float4 x0 = xv[i * 2];
                float4 x1 = xv[i * 2 + 1];
                g0 = fma(gs0[g], q3t_q4_dot8_m(gw0v[i], x0, x1), g0);
                u0 = fma(us0[g], q3t_q4_dot8_m(uw0v[i], x0, x1), u0);
                if (hasR1) {
                    g1 = fma(gs1[g], q3t_q4_dot8_m(gw1v[i], x0, x1), g1);
                    u1 = fma(us1[g], q3t_q4_dot8_m(uw1v[i], x0, x1), u1);
                }
            }
        }
    } else {
        for (int i = int(lane); i < p.cols; i += 32) {
            int g = perRowScale ? 0 : (i / p.groupSize);
            float xv = x[i];
            uchar gb0 = gw0[i >> 1]; uchar ub0 = uw0[i >> 1];
            int gn0 = ((i & 1) == 0) ? (gb0 & 0x0F) : (gb0 >> 4);
            int un0 = ((i & 1) == 0) ? (ub0 & 0x0F) : (ub0 >> 4);
            g0 = fma(float(gn0 - 8) * gs0[g], xv, g0);
            u0 = fma(float(un0 - 8) * us0[g], xv, u0);
            if (hasR1) {
                uchar gb1 = gw1[i >> 1]; uchar ub1 = uw1[i >> 1];
                int gn1 = ((i & 1) == 0) ? (gb1 & 0x0F) : (gb1 >> 4);
                int un1 = ((i & 1) == 0) ? (ub1 & 0x0F) : (ub1 >> 4);
                g1 = fma(float(gn1 - 8) * gs1[g], xv, g1);
                u1 = fma(float(un1 - 8) * us1[g], xv, u1);
            }
        }
    }
    g0 = simd_sum(g0);
    u0 = simd_sum(u0);
    if (hasR1) { g1 = simd_sum(g1); u1 = simd_sum(u1); }
    if (lane == 0) {
        out[r0] = (g0 / (1.0f + exp(-g0))) * u0;
        if (hasR1) out[r1] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

struct Q3TFusedQKVParams {
    int qDim;
    int kvDim;
    int cols;
    int groupSize;
    int hasBQ;
    int hasBK;
    int hasBV;
};

// Fused QKV 3-matrix 2-row Q8 GEMV spanning qDim + 2*kvDim (even qDim, kvDim).
kernel void q3t_m_gemv_qkv_q8(
    device const char* wQ       [[buffer(0)]],
    device const float* sQ      [[buffer(1)]],
    device const float* bQ      [[buffer(2)]],
    device const char* wK       [[buffer(3)]],
    device const float* sK      [[buffer(4)]],
    device const float* bK      [[buffer(5)]],
    device const char* wV       [[buffer(6)]],
    device const float* sV      [[buffer(7)]],
    device const float* bV      [[buffer(8)]],
    device const float* x       [[buffer(9)]],
    device float* outQ          [[buffer(10)]],
    device float* outK          [[buffer(11)]],
    device float* outV          [[buffer(12)]],
    constant Q3TFusedQKVParams& p [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int gr0 = int(tgid) * 8 + int(sgid) * 2;
    int totalRows = p.qDim + 2 * p.kvDim;
    if (gr0 >= totalRows) return;

    device const char* W;
    device const float* scales;
    device const float* bias;
    device float* out;
    int r0, rows, hasB;
    if (gr0 < p.qDim) {
        W = wQ; scales = sQ; bias = bQ; out = outQ; r0 = gr0; rows = p.qDim; hasB = p.hasBQ;
    } else if (gr0 < p.qDim + p.kvDim) {
        W = wK; scales = sK; bias = bK; out = outK; r0 = gr0 - p.qDim; rows = p.kvDim; hasB = p.hasBK;
    } else {
        W = wV; scales = sV; bias = bV; out = outV; r0 = gr0 - p.qDim - p.kvDim; rows = p.kvDim; hasB = p.hasBV;
    }
    int r1 = r0 + 1;
    bool hasR1 = (r1 < rows);
    int groupsPerRow = (p.cols + p.groupSize - 1) / p.groupSize;
    device const char* w0 = W + size_t(r0) * size_t(p.cols);
    device const char* w1 = hasR1 ? (W + size_t(r1) * size_t(p.cols)) : w0;
    device const float* sc0 = scales + size_t(r0) * size_t(groupsPerRow);
    device const float* sc1 = hasR1 ? (scales + size_t(r1) * size_t(groupsPerRow)) : sc0;

    bool perRowScale = (groupsPerRow == 1);
    bool aligned4 = ((p.cols & 3) == 0) && ((p.groupSize & 3) == 0 || perRowScale) &&
                    ((reinterpret_cast<ulong>(x) & 15) == 0) && ((reinterpret_cast<ulong>(w0) & 3) == 0);
    int vecN = p.cols >> 2;
    int gs4 = p.groupSize >> 2;
    bool pow2GS = (!perRowScale && gs4 > 0 && ((gs4 & (gs4 - 1)) == 0));
    uint gShift = pow2GS ? ctz(uint(gs4)) : 0u;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (aligned4 && vecN > 0) {
        device const float4* xv = reinterpret_cast<device const float4*>(x);
        device const char4* w0v = reinterpret_cast<device const char4*>(w0);
        device const char4* w1v = reinterpret_cast<device const char4*>(w1);
        if (perRowScale) {
            for (int i = int(lane); i < vecN; i += 32) {
                float4 x4 = xv[i];
                acc0 += dot(float4(w0v[i]), x4);
                if (hasR1) acc1 += dot(float4(w1v[i]), x4);
            }
            acc0 *= sc0[0];
            if (hasR1) acc1 *= sc1[0];
        } else {
            for (int i = int(lane); i < vecN; i += 32) {
                int g = pow2GS ? (i >> gShift) : ((i << 2) / p.groupSize);
                float4 x4 = xv[i];
                acc0 = fma(sc0[g], dot(float4(w0v[i]), x4), acc0);
                if (hasR1) acc1 = fma(sc1[g], dot(float4(w1v[i]), x4), acc1);
            }
        }
    } else {
        for (int i = int(lane); i < p.cols; i += 32) {
            int g = perRowScale ? 0 : (i / p.groupSize);
            float xv = x[i];
            acc0 = fma(float(w0[i]) * sc0[g], xv, acc0);
            if (hasR1) acc1 = fma(float(w1[i]) * sc1[g], xv, acc1);
        }
    }
    acc0 = simd_sum(acc0);
    if (hasR1) acc1 = simd_sum(acc1);
    if (lane == 0) {
        out[r0] = acc0 + (hasB ? bias[r0] : 0.0f);
        if (hasR1) out[r1] = acc1 + (hasB ? bias[r1] : 0.0f);
    }
}

// Fused QKV 3-matrix 2-row Q4 GEMV spanning qDim + 2*kvDim (even qDim, kvDim).
kernel void q3t_m_gemv_qkv_q4(
    device const uchar* wQ      [[buffer(0)]],
    device const float* sQ      [[buffer(1)]],
    device const float* bQ      [[buffer(2)]],
    device const uchar* wK      [[buffer(3)]],
    device const float* sK      [[buffer(4)]],
    device const float* bK      [[buffer(5)]],
    device const uchar* wV      [[buffer(6)]],
    device const float* sV      [[buffer(7)]],
    device const float* bV      [[buffer(8)]],
    device const float* x       [[buffer(9)]],
    device float* outQ          [[buffer(10)]],
    device float* outK          [[buffer(11)]],
    device float* outV          [[buffer(12)]],
    constant Q3TFusedQKVParams& p [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int gr0 = int(tgid) * 8 + int(sgid) * 2;
    int totalRows = p.qDim + 2 * p.kvDim;
    if (gr0 >= totalRows) return;

    device const uchar* W;
    device const float* scales;
    device const float* bias;
    device float* out;
    int r0, rows, hasB;
    if (gr0 < p.qDim) {
        W = wQ; scales = sQ; bias = bQ; out = outQ; r0 = gr0; rows = p.qDim; hasB = p.hasBQ;
    } else if (gr0 < p.qDim + p.kvDim) {
        W = wK; scales = sK; bias = bK; out = outK; r0 = gr0 - p.qDim; rows = p.kvDim; hasB = p.hasBK;
    } else {
        W = wV; scales = sV; bias = bV; out = outV; r0 = gr0 - p.qDim - p.kvDim; rows = p.kvDim; hasB = p.hasBV;
    }
    int r1 = r0 + 1;
    bool hasR1 = (r1 < rows);
    int bytesPerRow = (p.cols + 1) >> 1;
    int groupsPerRow = (p.cols + p.groupSize - 1) / p.groupSize;
    device const uchar* w0 = W + size_t(r0) * size_t(bytesPerRow);
    device const uchar* w1 = hasR1 ? (W + size_t(r1) * size_t(bytesPerRow)) : w0;
    device const float* sc0 = scales + size_t(r0) * size_t(groupsPerRow);
    device const float* sc1 = hasR1 ? (scales + size_t(r1) * size_t(groupsPerRow)) : sc0;

    bool perRowScale = (groupsPerRow == 1);
    bool aligned8 = ((p.cols & 7) == 0) && ((p.groupSize & 7) == 0 || perRowScale) &&
                    ((reinterpret_cast<ulong>(x) & 15) == 0) && ((reinterpret_cast<ulong>(w0) & 3) == 0);
    int vec8N = p.cols >> 3;
    int gs8 = p.groupSize >> 3;
    bool pow2GS = (!perRowScale && gs8 > 0 && ((gs8 & (gs8 - 1)) == 0));
    uint gShift = pow2GS ? ctz(uint(gs8)) : 0u;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (aligned8 && vec8N > 0) {
        device const float4* xv = reinterpret_cast<device const float4*>(x);
        device const uchar4* w0v = reinterpret_cast<device const uchar4*>(w0);
        device const uchar4* w1v = reinterpret_cast<device const uchar4*>(w1);
        if (perRowScale) {
            for (int i = int(lane); i < vec8N; i += 32) {
                float4 x0 = xv[i * 2];
                float4 x1 = xv[i * 2 + 1];
                acc0 += q3t_q4_dot8_m(w0v[i], x0, x1);
                if (hasR1) acc1 += q3t_q4_dot8_m(w1v[i], x0, x1);
            }
            acc0 *= sc0[0];
            if (hasR1) acc1 *= sc1[0];
        } else {
            for (int i = int(lane); i < vec8N; i += 32) {
                int g = pow2GS ? (i >> gShift) : ((i << 3) / p.groupSize);
                float4 x0 = xv[i * 2];
                float4 x1 = xv[i * 2 + 1];
                acc0 = fma(sc0[g], q3t_q4_dot8_m(w0v[i], x0, x1), acc0);
                if (hasR1) acc1 = fma(sc1[g], q3t_q4_dot8_m(w1v[i], x0, x1), acc1);
            }
        }
    } else {
        for (int i = int(lane); i < p.cols; i += 32) {
            int g = perRowScale ? 0 : (i / p.groupSize);
            float xv = x[i];
            uchar bw0 = w0[i >> 1];
            int nib0 = ((i & 1) == 0) ? (bw0 & 0x0F) : (bw0 >> 4);
            acc0 = fma(float(nib0 - 8) * sc0[g], xv, acc0);
            if (hasR1) {
                uchar bw1 = w1[i >> 1];
                int nib1 = ((i & 1) == 0) ? (bw1 & 0x0F) : (bw1 >> 4);
                acc1 = fma(float(nib1 - 8) * sc1[g], xv, acc1);
            }
        }
    }
    acc0 = simd_sum(acc0);
    if (hasR1) acc1 = simd_sum(acc1);
    if (lane == 0) {
        out[r0] = acc0 + (hasB ? bias[r0] : 0.0f);
        if (hasR1) out[r1] = acc1 + (hasB ? bias[r1] : 0.0f);
    }
}

// ---------- Metal 4 simdgroup_half8x8 MMA Kernels (64x64 tile, K=32, 8 sg / 256 thr) ----------
// Each simdgroup owns a 16x32 subtile (2x4 simdgroup_float8x8 accumulators).
// 64x64 tile halves weight loads (critical for Q8/Q4 prefill and stride-K CausalConv1d).

static inline void q3t_mma_store_tile_rowmajor_f32(
    threadgroup float* sO,
    thread simdgroup_float8x8* acc0,
    thread simdgroup_float8x8* acc1,
    device const float* bias,
    device const float* rowScale,
    device float* out,
    int rowBase,
    int colBase,
    int outDim,
    int T,
    int sgR,
    int sgC,
    int hasBias,
    int hasRowScale,
    uint lane
) {
    for (int j = 0; j < 4; ++j) {
        simdgroup_store(acc0[j], sO, 8);
        simdgroup_store(acc1[j], sO + 64u, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 128u; i += 32u) {
            int r = rowBase + sgR + int(i >> 3);
            int t = colBase + sgC + j * 8 + int(i & 7u);
            if (r < outDim && t < T) {
                float v = sO[i];
                if (hasRowScale != 0) v *= rowScale[r];
                if (hasBias != 0) v += bias[r];
                out[size_t(t) * size_t(outDim) + size_t(r)] = v;
            }
        }
        if (j + 1 < 4) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Linear FP32 MMA: x[T, inDim], w[outDim, inDim], out[T, outDim].
// 64x64 output tile, BK=32, 8 sg (256 thr), FP16 operands + FP32 accumulate.
kernel void q3t_m_linear_f32_mma(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    device const float* bias    [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant Q3TLinearParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup half As[64][32];
    threadgroup half sX[64][32];

    int rowBase = int(tgid.x) * 64; // outDim
    int colBase = int(tgid.y) * 64; // T
    int sgR = int(sgid >> 1) * 16;  // 0, 16, 32, 48
    int sgC = int(sgid & 1u) * 32;  // 0, 32

    simdgroup_float8x8 acc0[4], acc1[4];
    for (int j = 0; j < 4; ++j) {
        acc0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint lRow = tid >> 3;       // 0..31
    uint lCol = (tid & 7u) * 4; // 0,4,..,28
    bool aligned4 = ((p.inDim & 3) == 0);

    for (int k0 = 0; k0 < p.inDim; k0 += 32) {
        // Load As[64][32] from w[outDim, inDim] (2 passes of 32 rows x 32 cols)
        for (int pass = 0; pass < 2; ++pass) {
            int ar = pass * 32 + int(lRow);
            int gr = rowBase + ar;
            int gk = k0 + int(lCol);
            if (aligned4 && gr < p.outDim && gk + 3 < p.inDim) {
                float4 fv = *reinterpret_cast<device const float4*>(w + size_t(gr) * size_t(p.inDim) + size_t(gk));
                *reinterpret_cast<threadgroup half4*>(&As[ar][lCol]) = half4(fv);
            } else {
                for (int e = 0; e < 4; ++e) {
                    int kk = gk + e;
                    As[ar][lCol + e] = (gr < p.outDim && kk < p.inDim)
                        ? half(w[size_t(gr) * size_t(p.inDim) + size_t(kk)]) : 0.0h;
                }
            }
        }
        // Load sX[64][32] from x[T, inDim]
        for (int pass = 0; pass < 2; ++pass) {
            int xr = pass * 32 + int(lRow);
            int gt = colBase + xr;
            int gk = k0 + int(lCol);
            if (aligned4 && gt < p.T && gk + 3 < p.inDim) {
                float4 fv = *reinterpret_cast<device const float4*>(x + size_t(gt) * size_t(p.inDim) + size_t(gk));
                *reinterpret_cast<threadgroup half4*>(&sX[xr][lCol]) = half4(fv);
            } else {
                for (int e = 0; e < 4; ++e) {
                    int kk = gk + e;
                    sX[xr][lCol + e] = (gt < p.T && kk < p.inDim)
                        ? half(x[size_t(gt) * size_t(p.inDim) + size_t(kk)]) : 0.0h;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB[4];
            simdgroup_load(mA0, &As[sgR][kk], 32);
            simdgroup_load(mA1, &As[sgR + 8][kk], 32);
            for (int j = 0; j < 4; ++j) {
                simdgroup_load(mB[j], &sX[sgC + j * 8][kk], 32, 0, true);
            }
            for (int j = 0; j < 4; ++j) {
                simdgroup_multiply_accumulate(acc0[j], mA0, mB[j], acc0[j]);
                simdgroup_multiply_accumulate(acc1[j], mA1, mB[j], acc1[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&As[0][0]) + sgid * 128u;
    q3t_mma_store_tile_rowmajor_f32(sO, acc0, acc1, bias, nullptr, out, rowBase, colBase, p.outDim, p.T, sgR, sgC, p.hasBias, 0, lane);
}

// Linear Q8 MMA: x[T, inDim], w[outDim, inDim] (int8), scales[outDim, groupsPerRow], out[T, outDim].
// Vectorized char4 loads + 64x64 tile (halves weight reads vs 64x32).
kernel void q3t_m_linear_q8_mma(
    device const float* x       [[buffer(0)]],
    device const char* w        [[buffer(1)]],
    device const float* scales  [[buffer(2)]],
    device const float* bias    [[buffer(3)]],
    device float* out           [[buffer(4)]],
    constant Q3TLinearParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup half As[64][32];
    threadgroup half sX[64][32];

    int rowBase = int(tgid.x) * 64;
    int colBase = int(tgid.y) * 64;
    int sgR = int(sgid >> 1) * 16;
    int sgC = int(sgid & 1u) * 32;

    int groupsPerRow = (p.inDim + p.groupSize - 1) / p.groupSize;
    bool perRowScale = (groupsPerRow == 1);
    bool aligned4 = ((p.inDim & 3) == 0);
    bool fastGrp4 = (!perRowScale && aligned4 && (p.groupSize & 3) == 0 && p.groupSize > 0);
    bool pow2GS = (fastGrp4 && ((p.groupSize & (p.groupSize - 1)) == 0));
    uint gShift = pow2GS ? ctz(uint(p.groupSize)) : 0u;

    simdgroup_float8x8 acc0[4], acc1[4];
    for (int j = 0; j < 4; ++j) {
        acc0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint lRow = tid >> 3;
    uint lCol = (tid & 7u) * 4;

    for (int k0 = 0; k0 < p.inDim; k0 += 32) {
        for (int pass = 0; pass < 2; ++pass) {
            int ar = pass * 32 + int(lRow);
            int gr = rowBase + ar;
            int gk = k0 + int(lCol);
            if (aligned4 && gr < p.outDim && gk + 3 < p.inDim) {
                char4 q4 = *reinterpret_cast<device const char4*>(w + size_t(gr) * size_t(p.inDim) + size_t(gk));
                if (perRowScale) {
                    *reinterpret_cast<threadgroup half4*>(&As[ar][lCol]) = half4(q4);
                } else if (fastGrp4) {
                    int g = pow2GS ? (gk >> gShift) : (gk / p.groupSize);
                    float sc = scales[size_t(gr) * size_t(groupsPerRow) + size_t(g)];
                    *reinterpret_cast<threadgroup half4*>(&As[ar][lCol]) = half4(float4(q4) * sc);
                } else {
                    device const float* scRow = scales + size_t(gr) * size_t(groupsPerRow);
                    half4 hv;
                    hv.x = half(float(q4.x) * scRow[(gk + 0) / p.groupSize]);
                    hv.y = half(float(q4.y) * scRow[(gk + 1) / p.groupSize]);
                    hv.z = half(float(q4.z) * scRow[(gk + 2) / p.groupSize]);
                    hv.w = half(float(q4.w) * scRow[(gk + 3) / p.groupSize]);
                    *reinterpret_cast<threadgroup half4*>(&As[ar][lCol]) = hv;
                }
            } else if (gr < p.outDim) {
                device const char* wRow = w + size_t(gr) * size_t(p.inDim);
                device const float* scRow = scales + size_t(gr) * size_t(groupsPerRow);
                for (int e = 0; e < 4; ++e) {
                    int kk = gk + e;
                    if (kk < p.inDim) {
                        float qv = float(wRow[kk]);
                        if (!perRowScale) qv *= scRow[kk / p.groupSize];
                        As[ar][lCol + e] = half(qv);
                    } else {
                        As[ar][lCol + e] = 0.0h;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup half4*>(&As[ar][lCol]) = half4(0.0h);
            }
        }
        for (int pass = 0; pass < 2; ++pass) {
            int xr = pass * 32 + int(lRow);
            int gt = colBase + xr;
            int gk = k0 + int(lCol);
            if (aligned4 && gt < p.T && gk + 3 < p.inDim) {
                float4 fv = *reinterpret_cast<device const float4*>(x + size_t(gt) * size_t(p.inDim) + size_t(gk));
                *reinterpret_cast<threadgroup half4*>(&sX[xr][lCol]) = half4(fv);
            } else {
                for (int e = 0; e < 4; ++e) {
                    int kk = gk + e;
                    sX[xr][lCol + e] = (gt < p.T && kk < p.inDim)
                        ? half(x[size_t(gt) * size_t(p.inDim) + size_t(kk)]) : 0.0h;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB[4];
            simdgroup_load(mA0, &As[sgR][kk], 32);
            simdgroup_load(mA1, &As[sgR + 8][kk], 32);
            for (int j = 0; j < 4; ++j) {
                simdgroup_load(mB[j], &sX[sgC + j * 8][kk], 32, 0, true);
            }
            for (int j = 0; j < 4; ++j) {
                simdgroup_multiply_accumulate(acc0[j], mA0, mB[j], acc0[j]);
                simdgroup_multiply_accumulate(acc1[j], mA1, mB[j], acc1[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&As[0][0]) + sgid * 128u;
    q3t_mma_store_tile_rowmajor_f32(sO, acc0, acc1, bias, scales, out, rowBase, colBase, p.outDim, p.T, sgR, sgC, p.hasBias, perRowScale ? 1 : 0, lane);
}

// Linear Q4 MMA: x[T, inDim], w[outDim, (inDim+1)/2] (packed u4-8), scales[outDim, groupsPerRow], out[T, outDim].
// Vectorized uchar2 loads + 64x64 tile (halves weight reads vs 64x32).
kernel void q3t_m_linear_q4_mma(
    device const float* x       [[buffer(0)]],
    device const uchar* w       [[buffer(1)]],
    device const float* scales  [[buffer(2)]],
    device const float* bias    [[buffer(3)]],
    device float* out           [[buffer(4)]],
    constant Q3TLinearParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup half As[64][32];
    threadgroup half sX[64][32];

    int rowBase = int(tgid.x) * 64;
    int colBase = int(tgid.y) * 64;
    int sgR = int(sgid >> 1) * 16;
    int sgC = int(sgid & 1u) * 32;

    int bytesPerRow = (p.inDim + 1) >> 1;
    int groupsPerRow = (p.inDim + p.groupSize - 1) / p.groupSize;
    bool perRowScale = (groupsPerRow == 1);
    bool aligned4 = ((p.inDim & 3) == 0);
    bool fastGrp4 = (!perRowScale && aligned4 && (p.groupSize & 3) == 0 && p.groupSize > 0);
    bool pow2GS = (fastGrp4 && ((p.groupSize & (p.groupSize - 1)) == 0));
    uint gShift = pow2GS ? ctz(uint(p.groupSize)) : 0u;

    simdgroup_float8x8 acc0[4], acc1[4];
    for (int j = 0; j < 4; ++j) {
        acc0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint lRow = tid >> 3;
    uint lCol = (tid & 7u) * 4;

    for (int k0 = 0; k0 < p.inDim; k0 += 32) {
        for (int pass = 0; pass < 2; ++pass) {
            int ar = pass * 32 + int(lRow);
            int gr = rowBase + ar;
            int gk = k0 + int(lCol);
            if (aligned4 && gr < p.outDim && gk + 3 < p.inDim) {
                uchar2 pk = *reinterpret_cast<device const uchar2*>(w + size_t(gr) * size_t(bytesPerRow) + size_t(gk >> 1));
                float4 fv = float4(int(pk.x & 0x0F) - 8, int(pk.x >> 4) - 8, int(pk.y & 0x0F) - 8, int(pk.y >> 4) - 8);
                if (perRowScale) {
                    *reinterpret_cast<threadgroup half4*>(&As[ar][lCol]) = half4(fv);
                } else if (fastGrp4) {
                    int g = pow2GS ? (gk >> gShift) : (gk / p.groupSize);
                    float sc = scales[size_t(gr) * size_t(groupsPerRow) + size_t(g)];
                    *reinterpret_cast<threadgroup half4*>(&As[ar][lCol]) = half4(fv * sc);
                } else {
                    device const float* scRow = scales + size_t(gr) * size_t(groupsPerRow);
                    fv.x *= scRow[(gk + 0) / p.groupSize];
                    fv.y *= scRow[(gk + 1) / p.groupSize];
                    fv.z *= scRow[(gk + 2) / p.groupSize];
                    fv.w *= scRow[(gk + 3) / p.groupSize];
                    *reinterpret_cast<threadgroup half4*>(&As[ar][lCol]) = half4(fv);
                }
            } else if (gr < p.outDim) {
                device const uchar* wRow = w + size_t(gr) * size_t(bytesPerRow);
                device const float* scRow = scales + size_t(gr) * size_t(groupsPerRow);
                for (int e = 0; e < 4; ++e) {
                    int kk = gk + e;
                    if (kk < p.inDim) {
                        uchar bw = wRow[kk >> 1];
                        int nib = ((kk & 1) == 0) ? int(bw & 0x0F) : int(bw >> 4);
                        float qv = float(nib - 8);
                        if (!perRowScale) qv *= scRow[kk / p.groupSize];
                        As[ar][lCol + e] = half(qv);
                    } else {
                        As[ar][lCol + e] = 0.0h;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup half4*>(&As[ar][lCol]) = half4(0.0h);
            }
        }
        for (int pass = 0; pass < 2; ++pass) {
            int xr = pass * 32 + int(lRow);
            int gt = colBase + xr;
            int gk = k0 + int(lCol);
            if (aligned4 && gt < p.T && gk + 3 < p.inDim) {
                float4 fv = *reinterpret_cast<device const float4*>(x + size_t(gt) * size_t(p.inDim) + size_t(gk));
                *reinterpret_cast<threadgroup half4*>(&sX[xr][lCol]) = half4(fv);
            } else {
                for (int e = 0; e < 4; ++e) {
                    int kk = gk + e;
                    sX[xr][lCol + e] = (gt < p.T && kk < p.inDim)
                        ? half(x[size_t(gt) * size_t(p.inDim) + size_t(kk)]) : 0.0h;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB[4];
            simdgroup_load(mA0, &As[sgR][kk], 32);
            simdgroup_load(mA1, &As[sgR + 8][kk], 32);
            for (int j = 0; j < 4; ++j) {
                simdgroup_load(mB[j], &sX[sgC + j * 8][kk], 32, 0, true);
            }
            for (int j = 0; j < 4; ++j) {
                simdgroup_multiply_accumulate(acc0[j], mA0, mB[j], acc0[j]);
                simdgroup_multiply_accumulate(acc1[j], mA1, mB[j], acc1[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&As[0][0]) + sgid * 128u;
    q3t_mma_store_tile_rowmajor_f32(sO, acc0, acc1, bias, scales, out, rowBase, colBase, p.outDim, p.T, sgR, sgC, p.hasBias, perRowScale ? 1 : 0, lane);
}

// Pointwise 1x1 Conv1d MMA: out[oc, t] = (accum ? out[oc, t] : 0) + bias[oc] + sum_ic w[oc, ic] * x[ic, t].
// 64x64 output tile, BK=32, 8 sg (256 thr), FP16 TG operands + FP32 accumulate.
kernel void q3t_m_conv1d_k1_mma(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    device const float* bias    [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant Q3TConvK1Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup half As[64][32];
    threadgroup half Bs[32][64];

    int rowBase = int(tgid.y) * 64; // outCh
    int colBase = int(tgid.x) * 64; // T
    int sgR = int(sgid >> 1) * 16;  // 0, 16, 32, 48
    int sgC = int(sgid & 1u) * 32;  // 0, 32

    simdgroup_float8x8 acc0[4], acc1[4];
    for (int j = 0; j < 4; ++j) {
        acc0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint aRow = tid >> 3;        // 0..31
    uint aCol = (tid & 7u) * 4;  // 0,4,..,28
    uint bRow = tid >> 4;        // 0..15
    uint bCol = (tid & 15u) * 4; // 0,4,..,60
    bool inCh4 = ((p.inCh & 3) == 0);
    bool t4 = ((p.T & 3) == 0);

    for (int k0 = 0; k0 < p.inCh; k0 += 32) {
        for (int pass = 0; pass < 2; ++pass) {
            int ar = pass * 32 + int(aRow);
            int gr = rowBase + ar;
            int gk = k0 + int(aCol);
            if (inCh4 && gr < p.outCh && gk + 3 < p.inCh) {
                float4 fv = *reinterpret_cast<device const float4*>(w + size_t(gr) * size_t(p.inCh) + size_t(gk));
                *reinterpret_cast<threadgroup half4*>(&As[ar][aCol]) = half4(fv);
            } else {
                for (int e = 0; e < 4; ++e) {
                    int kk = gk + e;
                    As[ar][aCol + e] = (gr < p.outCh && kk < p.inCh)
                        ? half(w[size_t(gr) * size_t(p.inCh) + size_t(kk)]) : 0.0h;
                }
            }
        }
        for (int pass = 0; pass < 2; ++pass) {
            int br = pass * 16 + int(bRow);
            int gk = k0 + br;
            int gt = colBase + int(bCol);
            if (t4 && gk < p.inCh && gt + 3 < p.T) {
                float4 fv = *reinterpret_cast<device const float4*>(x + size_t(gk) * size_t(p.T) + size_t(gt));
                *reinterpret_cast<threadgroup half4*>(&Bs[br][bCol]) = half4(fv);
            } else {
                for (int e = 0; e < 4; ++e) {
                    int tt = gt + e;
                    Bs[br][bCol + e] = (gk < p.inCh && tt < p.T)
                        ? half(x[size_t(gk) * size_t(p.T) + size_t(tt)]) : 0.0h;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB[4];
            simdgroup_load(mA0, &As[sgR][kk], 32);
            simdgroup_load(mA1, &As[sgR + 8][kk], 32);
            for (int j = 0; j < 4; ++j) {
                simdgroup_load(mB[j], &Bs[kk][sgC + j * 8], 64);
            }
            for (int j = 0; j < 4; ++j) {
                simdgroup_multiply_accumulate(acc0[j], mA0, mB[j], acc0[j]);
                simdgroup_multiply_accumulate(acc1[j], mA1, mB[j], acc1[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&As[0][0]) + sgid * 128u;
    for (int j = 0; j < 4; ++j) {
        simdgroup_store(acc0[j], sO, 8);
        simdgroup_store(acc1[j], sO + 64u, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 128u; i += 32u) {
            int r = rowBase + sgR + int(i >> 3);
            int t = colBase + sgC + j * 8 + int(i & 7u);
            if (r < p.outCh && t < p.T) {
                size_t idx = size_t(r) * size_t(p.T) + size_t(t);
                float b = (p.hasBias != 0) ? bias[r] : 0.0f;
                out[idx] = (p.accum ? out[idx] : 0.0f) + sO[i] + b;
            }
        }
        if (j + 1 < 4) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Implicit-GEMM Causal Conv1d MMA: w[outCh, inCh, K], x[inCh, T], out[outCh, T].
// 64x64 output tile, BK=32 per kernel tap, 8 sg (256 thr), FP16 TG operands + FP32 accumulate.
kernel void q3t_m_causal_conv1d_mma(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    device const float* bias    [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant Q3TConv1dParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup half As[64][32];
    threadgroup half Bs[32][64];

    int rowBase = int(tgid.y) * 64; // outCh
    int colBase = int(tgid.x) * 64; // T
    int sgR = int(sgid >> 1) * 16;  // 0, 16, 32, 48
    int sgC = int(sgid & 1u) * 32;  // 0, 32
    int padLeft = (p.kernelSize - 1) * p.dilation;

    simdgroup_float8x8 acc0[4], acc1[4];
    for (int j = 0; j < 4; ++j) {
        acc0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint aRow = tid >> 3;        // 0..31
    uint aCol = (tid & 7u) * 4;  // 0,4,..,28
    uint bRow = tid >> 4;        // 0..15
    uint bCol = (tid & 15u) * 4; // 0,4,..,60

    for (int tap = 0; tap < p.kernelSize; ++tap) {
        int shift = tap * p.dilation - padLeft;
        bool interiorT = (colBase + shift >= 0) && (colBase + 64 + shift <= p.T);
        for (int ic0 = 0; ic0 < p.inCh; ic0 += 32) {
            for (int pass = 0; pass < 2; ++pass) {
                int ar = pass * 32 + int(aRow);
                int gr = rowBase + ar;
                int gk = ic0 + int(aCol);
                if (gr < p.outCh && gk + 3 < p.inCh) {
                    size_t wBase = (size_t(gr) * size_t(p.inCh) + size_t(gk)) * size_t(p.kernelSize) + size_t(tap);
                    half4 hv;
                    hv.x = half(w[wBase + size_t(0 * p.kernelSize)]);
                    hv.y = half(w[wBase + size_t(1 * p.kernelSize)]);
                    hv.z = half(w[wBase + size_t(2 * p.kernelSize)]);
                    hv.w = half(w[wBase + size_t(3 * p.kernelSize)]);
                    *reinterpret_cast<threadgroup half4*>(&As[ar][aCol]) = hv;
                } else if (gr < p.outCh) {
                    size_t wBase = size_t(gr) * size_t(p.inCh);
                    for (int e = 0; e < 4; ++e) {
                        int ic = gk + e;
                        As[ar][aCol + e] = (ic < p.inCh)
                            ? half(w[(wBase + size_t(ic)) * size_t(p.kernelSize) + size_t(tap)]) : 0.0h;
                    }
                } else {
                    *reinterpret_cast<threadgroup half4*>(&As[ar][aCol]) = half4(0.0h);
                }
            }
            for (int pass = 0; pass < 2; ++pass) {
                int br = pass * 16 + int(bRow);
                int ic = ic0 + br;
                int gt = colBase + int(bCol) + shift;
                if (ic < p.inCh) {
                    device const float* xRow = x + size_t(ic) * size_t(p.T) + size_t(gt);
                    if (interiorT) {
                        half4 hv = half4(float4(xRow[0], xRow[1], xRow[2], xRow[3]));
                        *reinterpret_cast<threadgroup half4*>(&Bs[br][bCol]) = hv;
                    } else {
                        for (int e = 0; e < 4; ++e) {
                            int it = gt + e;
                            Bs[br][bCol + e] = (it >= 0 && it < p.T) ? half(xRow[e]) : 0.0h;
                        }
                    }
                } else {
                    *reinterpret_cast<threadgroup half4*>(&Bs[br][bCol]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 mA0, mA1, mB[4];
                simdgroup_load(mA0, &As[sgR][kk], 32);
                simdgroup_load(mA1, &As[sgR + 8][kk], 32);
                for (int j = 0; j < 4; ++j) {
                    simdgroup_load(mB[j], &Bs[kk][sgC + j * 8], 64);
                }
                for (int j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc0[j], mA0, mB[j], acc0[j]);
                    simdgroup_multiply_accumulate(acc1[j], mA1, mB[j], acc1[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&As[0][0]) + sgid * 128u;
    for (int j = 0; j < 4; ++j) {
        simdgroup_store(acc0[j], sO, 8);
        simdgroup_store(acc1[j], sO + 64u, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 128u; i += 32u) {
            int r = rowBase + sgR + int(i >> 3);
            int t = colBase + sgC + j * 8 + int(i & 7u);
            if (r < p.outCh && t < p.T) {
                size_t idx = size_t(r) * size_t(p.T) + size_t(t);
                float b = (p.hasBias != 0) ? bias[r] : 0.0f;
                float v = sO[i] + b + (p.addResidual ? out[idx] : 0.0f);
                out[idx] = p.clampOut ? clamp(v, -1.0f, 1.0f) : v;
            }
        }
        if (j + 1 < 4) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------- Fused B=2 CFG Register-Tiled GEMV Kernels (read weights ONCE for both branches) ----------

// 32-lane SIMD-group cooperative 2-row vectorized float32 B=2 GEMV (128 threads/TG = 8 rows/TG).
kernel void q3t_m_gemv_f32_b2(
    device const float* x0      [[buffer(0)]],
    device const float* x1      [[buffer(1)]],
    device const float* w       [[buffer(2)]],
    device const float* bias    [[buffer(3)]],
    device float* out0          [[buffer(4)]],
    device float* out1          [[buffer(5)]],
    constant Q3TLinearParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int row0 = int(tgid) * 8 + int(sgid) * 2;
    if (row0 >= p.outDim) return;
    int row1 = row0 + 1;
    bool hasR1 = (row1 < p.outDim);
    device const float* w0 = w + size_t(row0) * size_t(p.inDim);
    device const float* w1 = hasR1 ? (w + size_t(row1) * size_t(p.inDim)) : w0;

    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    int vecN = p.inDim >> 2;
    if (vecN > 0 && ((p.inDim & 3) == 0) &&
        (((reinterpret_cast<ulong>(x0) | reinterpret_cast<ulong>(x1) | reinterpret_cast<ulong>(w0)) & 15) == 0)) {
        device const float4* x0v = reinterpret_cast<device const float4*>(x0);
        device const float4* x1v = reinterpret_cast<device const float4*>(x1);
        device const float4* w0v = reinterpret_cast<device const float4*>(w0);
        device const float4* w1v = reinterpret_cast<device const float4*>(w1);
        for (int i = int(lane); i < vecN; i += 32) {
            float4 v0 = x0v[i];
            float4 v1 = x1v[i];
            float4 r0 = w0v[i];
            a00 += dot(r0, v0);
            a01 += dot(r0, v1);
            if (hasR1) {
                float4 r1 = w1v[i];
                a10 += dot(r1, v0);
                a11 += dot(r1, v1);
            }
        }
    } else {
        for (int i = int(lane); i < p.inDim; i += 32) {
            float v0 = x0[i];
            float v1 = x1[i];
            float r0 = w0[i];
            a00 = fma(r0, v0, a00);
            a01 = fma(r0, v1, a01);
            if (hasR1) {
                float r1 = w1[i];
                a10 = fma(r1, v0, a10);
                a11 = fma(r1, v1, a11);
            }
        }
    }
    a00 = simd_sum(a00);
    a01 = simd_sum(a01);
    if (hasR1) { a10 = simd_sum(a10); a11 = simd_sum(a11); }
    if (lane == 0) {
        float b0 = (p.hasBias != 0) ? bias[row0] : 0.0f;
        out0[row0] = a00 + b0;
        out1[row0] = a01 + b0;
        if (hasR1) {
            float b1 = (p.hasBias != 0) ? bias[row1] : 0.0f;
            out0[row1] = a10 + b1;
            out1[row1] = a11 + b1;
        }
    }
}

// 32-lane SIMD-group cooperative 2-row vectorized Q8 B=2 GEMV (128 threads/TG = 8 rows/TG).
kernel void q3t_m_gemv_q8_b2(
    device const float* x0      [[buffer(0)]],
    device const float* x1      [[buffer(1)]],
    device const char* w        [[buffer(2)]],
    device const float* scales  [[buffer(3)]],
    device const float* bias    [[buffer(4)]],
    device float* out0          [[buffer(5)]],
    device float* out1          [[buffer(6)]],
    constant Q3TLinearParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int row0 = int(tgid) * 8 + int(sgid) * 2;
    if (row0 >= p.outDim) return;
    int row1 = row0 + 1;
    bool hasR1 = (row1 < p.outDim);
    int groupsPerRow = (p.inDim + p.groupSize - 1) / p.groupSize;
    device const char* w0 = w + size_t(row0) * size_t(p.inDim);
    device const char* w1 = hasR1 ? (w + size_t(row1) * size_t(p.inDim)) : w0;
    device const float* sc0 = scales + size_t(row0) * size_t(groupsPerRow);
    device const float* sc1 = hasR1 ? (scales + size_t(row1) * size_t(groupsPerRow)) : sc0;

    bool perRowScale = (groupsPerRow == 1);
    bool aligned4 = ((p.inDim & 3) == 0) && ((p.groupSize & 3) == 0 || perRowScale) &&
                    (((reinterpret_cast<ulong>(x0) | reinterpret_cast<ulong>(x1)) & 15) == 0) &&
                    ((reinterpret_cast<ulong>(w0) & 3) == 0);
    int vecN = p.inDim >> 2;
    int gs4 = p.groupSize >> 2;
    bool pow2GS = (!perRowScale && gs4 > 0 && ((gs4 & (gs4 - 1)) == 0));
    uint gShift = pow2GS ? ctz(uint(gs4)) : 0u;

    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    if (aligned4 && vecN > 0) {
        device const float4* x0v = reinterpret_cast<device const float4*>(x0);
        device const float4* x1v = reinterpret_cast<device const float4*>(x1);
        device const char4* w0v = reinterpret_cast<device const char4*>(w0);
        device const char4* w1v = reinterpret_cast<device const char4*>(w1);
        if (perRowScale) {
            for (int i = int(lane); i < vecN; i += 32) {
                float4 v0 = x0v[i];
                float4 v1 = x1v[i];
                float4 q0 = float4(w0v[i]);
                a00 += dot(q0, v0);
                a01 += dot(q0, v1);
                if (hasR1) {
                    float4 q1 = float4(w1v[i]);
                    a10 += dot(q1, v0);
                    a11 += dot(q1, v1);
                }
            }
            a00 *= sc0[0]; a01 *= sc0[0];
            if (hasR1) { a10 *= sc1[0]; a11 *= sc1[0]; }
        } else {
            for (int i = int(lane); i < vecN; i += 32) {
                int g = pow2GS ? (i >> gShift) : ((i << 2) / p.groupSize);
                float4 v0 = x0v[i];
                float4 v1 = x1v[i];
                float4 q0 = float4(w0v[i]);
                float s0 = sc0[g];
                a00 = fma(s0, dot(q0, v0), a00);
                a01 = fma(s0, dot(q0, v1), a01);
                if (hasR1) {
                    float4 q1 = float4(w1v[i]);
                    float s1 = sc1[g];
                    a10 = fma(s1, dot(q1, v0), a10);
                    a11 = fma(s1, dot(q1, v1), a11);
                }
            }
        }
    } else {
        for (int i = int(lane); i < p.inDim; i += 32) {
            int g = perRowScale ? 0 : (i / p.groupSize);
            float v0 = x0[i];
            float v1 = x1[i];
            float wf0 = float(w0[i]) * sc0[g];
            a00 = fma(wf0, v0, a00);
            a01 = fma(wf0, v1, a01);
            if (hasR1) {
                float wf1 = float(w1[i]) * sc1[g];
                a10 = fma(wf1, v0, a10);
                a11 = fma(wf1, v1, a11);
            }
        }
    }
    a00 = simd_sum(a00);
    a01 = simd_sum(a01);
    if (hasR1) { a10 = simd_sum(a10); a11 = simd_sum(a11); }
    if (lane == 0) {
        float b0 = (p.hasBias != 0) ? bias[row0] : 0.0f;
        out0[row0] = a00 + b0;
        out1[row0] = a01 + b0;
        if (hasR1) {
            float b1 = (p.hasBias != 0) ? bias[row1] : 0.0f;
            out0[row1] = a10 + b1;
            out1[row1] = a11 + b1;
        }
    }
}

// 32-lane SIMD-group cooperative 2-row vectorized Q4 B=2 GEMV (128 threads/TG = 8 rows/TG).
kernel void q3t_m_gemv_q4_b2(
    device const float* x0      [[buffer(0)]],
    device const float* x1      [[buffer(1)]],
    device const uchar* w       [[buffer(2)]],
    device const float* scales  [[buffer(3)]],
    device const float* bias    [[buffer(4)]],
    device float* out0          [[buffer(5)]],
    device float* out1          [[buffer(6)]],
    constant Q3TLinearParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int row0 = int(tgid) * 8 + int(sgid) * 2;
    if (row0 >= p.outDim) return;
    int row1 = row0 + 1;
    bool hasR1 = (row1 < p.outDim);
    int bytesPerRow = (p.inDim + 1) >> 1;
    int groupsPerRow = (p.inDim + p.groupSize - 1) / p.groupSize;
    device const uchar* w0 = w + size_t(row0) * size_t(bytesPerRow);
    device const uchar* w1 = hasR1 ? (w + size_t(row1) * size_t(bytesPerRow)) : w0;
    device const float* sc0 = scales + size_t(row0) * size_t(groupsPerRow);
    device const float* sc1 = hasR1 ? (scales + size_t(row1) * size_t(groupsPerRow)) : sc0;

    bool perRowScale = (groupsPerRow == 1);
    bool aligned8 = ((p.inDim & 7) == 0) && ((p.groupSize & 7) == 0 || perRowScale) &&
                    (((reinterpret_cast<ulong>(x0) | reinterpret_cast<ulong>(x1)) & 15) == 0) &&
                    ((reinterpret_cast<ulong>(w0) & 3) == 0);
    int vec8N = p.inDim >> 3;
    int gs8 = p.groupSize >> 3;
    bool pow2GS = (!perRowScale && gs8 > 0 && ((gs8 & (gs8 - 1)) == 0));
    uint gShift = pow2GS ? ctz(uint(gs8)) : 0u;

    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    if (aligned8 && vec8N > 0) {
        device const float4* x0v = reinterpret_cast<device const float4*>(x0);
        device const float4* x1v = reinterpret_cast<device const float4*>(x1);
        device const uchar4* w0v = reinterpret_cast<device const uchar4*>(w0);
        device const uchar4* w1v = reinterpret_cast<device const uchar4*>(w1);
        if (perRowScale) {
            for (int i = int(lane); i < vec8N; i += 32) {
                float4 x0a = x0v[i * 2], x0b = x0v[i * 2 + 1];
                float4 x1a = x1v[i * 2], x1b = x1v[i * 2 + 1];
                uchar4 b0 = w0v[i];
                a00 += q3t_q4_dot8_m(b0, x0a, x0b);
                a01 += q3t_q4_dot8_m(b0, x1a, x1b);
                if (hasR1) {
                    uchar4 b1 = w1v[i];
                    a10 += q3t_q4_dot8_m(b1, x0a, x0b);
                    a11 += q3t_q4_dot8_m(b1, x1a, x1b);
                }
            }
            a00 *= sc0[0]; a01 *= sc0[0];
            if (hasR1) { a10 *= sc1[0]; a11 *= sc1[0]; }
        } else {
            for (int i = int(lane); i < vec8N; i += 32) {
                int g = pow2GS ? (i >> gShift) : ((i << 3) / p.groupSize);
                float4 x0a = x0v[i * 2], x0b = x0v[i * 2 + 1];
                float4 x1a = x1v[i * 2], x1b = x1v[i * 2 + 1];
                uchar4 b0 = w0v[i];
                float s0 = sc0[g];
                a00 = fma(s0, q3t_q4_dot8_m(b0, x0a, x0b), a00);
                a01 = fma(s0, q3t_q4_dot8_m(b0, x1a, x1b), a01);
                if (hasR1) {
                    uchar4 b1 = w1v[i];
                    float s1 = sc1[g];
                    a10 = fma(s1, q3t_q4_dot8_m(b1, x0a, x0b), a10);
                    a11 = fma(s1, q3t_q4_dot8_m(b1, x1a, x1b), a11);
                }
            }
        }
    } else {
        for (int i = int(lane); i < p.inDim; i += 32) {
            int g = perRowScale ? 0 : (i / p.groupSize);
            float v0 = x0[i];
            float v1 = x1[i];
            uchar bw0 = w0[i >> 1];
            int nib0 = ((i & 1) == 0) ? (bw0 & 0x0F) : (bw0 >> 4);
            float wf0 = float(nib0 - 8) * sc0[g];
            a00 = fma(wf0, v0, a00);
            a01 = fma(wf0, v1, a01);
            if (hasR1) {
                uchar bw1 = w1[i >> 1];
                int nib1 = ((i & 1) == 0) ? (bw1 & 0x0F) : (bw1 >> 4);
                float wf1 = float(nib1 - 8) * sc1[g];
                a10 = fma(wf1, v0, a10);
                a11 = fma(wf1, v1, a11);
            }
        }
    }
    a00 = simd_sum(a00);
    a01 = simd_sum(a01);
    if (hasR1) { a10 = simd_sum(a10); a11 = simd_sum(a11); }
    if (lane == 0) {
        float b0 = (p.hasBias != 0) ? bias[row0] : 0.0f;
        out0[row0] = a00 + b0;
        out1[row0] = a01 + b0;
        if (hasR1) {
            float b1 = (p.hasBias != 0) ? bias[row1] : 0.0f;
            out0[row1] = a10 + b1;
            out1[row1] = a11 + b1;
        }
    }
}

// Fused QKV 3-matrix 2-row Q8 B=2 GEMV spanning qDim + 2*kvDim.
kernel void q3t_m_gemv_qkv_q8_b2(
    device const char* wQ       [[buffer(0)]],
    device const float* sQ      [[buffer(1)]],
    device const float* bQ      [[buffer(2)]],
    device const char* wK       [[buffer(3)]],
    device const float* sK      [[buffer(4)]],
    device const float* bK      [[buffer(5)]],
    device const char* wV       [[buffer(6)]],
    device const float* sV      [[buffer(7)]],
    device const float* bV      [[buffer(8)]],
    device const float* x0      [[buffer(9)]],
    device const float* x1      [[buffer(10)]],
    device float* outQ0         [[buffer(11)]],
    device float* outK0         [[buffer(12)]],
    device float* outV0         [[buffer(13)]],
    device float* outQ1         [[buffer(14)]],
    device float* outK1         [[buffer(15)]],
    device float* outV1         [[buffer(16)]],
    constant Q3TFusedQKVParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int gr0 = int(tgid) * 8 + int(sgid) * 2;
    int totalRows = p.qDim + 2 * p.kvDim;
    if (gr0 >= totalRows) return;

    device const char* W;
    device const float* scales;
    device const float* bias;
    device float* out0;
    device float* out1;
    int r0, rows, hasB;
    if (gr0 < p.qDim) {
        W = wQ; scales = sQ; bias = bQ; out0 = outQ0; out1 = outQ1; r0 = gr0; rows = p.qDim; hasB = p.hasBQ;
    } else if (gr0 < p.qDim + p.kvDim) {
        W = wK; scales = sK; bias = bK; out0 = outK0; out1 = outK1; r0 = gr0 - p.qDim; rows = p.kvDim; hasB = p.hasBK;
    } else {
        W = wV; scales = sV; bias = bV; out0 = outV0; out1 = outV1; r0 = gr0 - p.qDim - p.kvDim; rows = p.kvDim; hasB = p.hasBV;
    }
    int r1 = r0 + 1;
    bool hasR1 = (r1 < rows);
    int groupsPerRow = (p.cols + p.groupSize - 1) / p.groupSize;
    device const char* w0 = W + size_t(r0) * size_t(p.cols);
    device const char* w1 = hasR1 ? (W + size_t(r1) * size_t(p.cols)) : w0;
    device const float* sc0 = scales + size_t(r0) * size_t(groupsPerRow);
    device const float* sc1 = hasR1 ? (scales + size_t(r1) * size_t(groupsPerRow)) : sc0;

    bool perRowScale = (groupsPerRow == 1);
    bool aligned4 = ((p.cols & 3) == 0) && ((p.groupSize & 3) == 0 || perRowScale) &&
                    (((reinterpret_cast<ulong>(x0) | reinterpret_cast<ulong>(x1)) & 15) == 0) &&
                    ((reinterpret_cast<ulong>(w0) & 3) == 0);
    int vecN = p.cols >> 2;
    int gs4 = p.groupSize >> 2;
    bool pow2GS = (!perRowScale && gs4 > 0 && ((gs4 & (gs4 - 1)) == 0));
    uint gShift = pow2GS ? ctz(uint(gs4)) : 0u;

    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    if (aligned4 && vecN > 0) {
        device const float4* x0v = reinterpret_cast<device const float4*>(x0);
        device const float4* x1v = reinterpret_cast<device const float4*>(x1);
        device const char4* w0v = reinterpret_cast<device const char4*>(w0);
        device const char4* w1v = reinterpret_cast<device const char4*>(w1);
        if (perRowScale) {
            for (int i = int(lane); i < vecN; i += 32) {
                float4 v0 = x0v[i];
                float4 v1 = x1v[i];
                float4 q0 = float4(w0v[i]);
                a00 += dot(q0, v0);
                a01 += dot(q0, v1);
                if (hasR1) {
                    float4 q1 = float4(w1v[i]);
                    a10 += dot(q1, v0);
                    a11 += dot(q1, v1);
                }
            }
            a00 *= sc0[0]; a01 *= sc0[0];
            if (hasR1) { a10 *= sc1[0]; a11 *= sc1[0]; }
        } else {
            for (int i = int(lane); i < vecN; i += 32) {
                int g = pow2GS ? (i >> gShift) : ((i << 2) / p.groupSize);
                float4 v0 = x0v[i];
                float4 v1 = x1v[i];
                float4 q0 = float4(w0v[i]);
                float s0 = sc0[g];
                a00 = fma(s0, dot(q0, v0), a00);
                a01 = fma(s0, dot(q0, v1), a01);
                if (hasR1) {
                    float4 q1 = float4(w1v[i]);
                    float s1 = sc1[g];
                    a10 = fma(s1, dot(q1, v0), a10);
                    a11 = fma(s1, dot(q1, v1), a11);
                }
            }
        }
    } else {
        for (int i = int(lane); i < p.cols; i += 32) {
            int g = perRowScale ? 0 : (i / p.groupSize);
            float v0 = x0[i];
            float v1 = x1[i];
            float wf0 = float(w0[i]) * sc0[g];
            a00 = fma(wf0, v0, a00);
            a01 = fma(wf0, v1, a01);
            if (hasR1) {
                float wf1 = float(w1[i]) * sc1[g];
                a10 = fma(wf1, v0, a10);
                a11 = fma(wf1, v1, a11);
            }
        }
    }
    a00 = simd_sum(a00);
    a01 = simd_sum(a01);
    if (hasR1) { a10 = simd_sum(a10); a11 = simd_sum(a11); }
    if (lane == 0) {
        float b0 = hasB ? bias[r0] : 0.0f;
        out0[r0] = a00 + b0;
        out1[r0] = a01 + b0;
        if (hasR1) {
            float b1 = hasB ? bias[r1] : 0.0f;
            out0[r1] = a10 + b1;
            out1[r1] = a11 + b1;
        }
    }
}

// Fused QKV 3-matrix 2-row Q4 B=2 GEMV spanning qDim + 2*kvDim.
kernel void q3t_m_gemv_qkv_q4_b2(
    device const uchar* wQ      [[buffer(0)]],
    device const float* sQ      [[buffer(1)]],
    device const float* bQ      [[buffer(2)]],
    device const uchar* wK      [[buffer(3)]],
    device const float* sK      [[buffer(4)]],
    device const float* bK      [[buffer(5)]],
    device const uchar* wV      [[buffer(6)]],
    device const float* sV      [[buffer(7)]],
    device const float* bV      [[buffer(8)]],
    device const float* x0      [[buffer(9)]],
    device const float* x1      [[buffer(10)]],
    device float* outQ0         [[buffer(11)]],
    device float* outK0         [[buffer(12)]],
    device float* outV0         [[buffer(13)]],
    device float* outQ1         [[buffer(14)]],
    device float* outK1         [[buffer(15)]],
    device float* outV1         [[buffer(16)]],
    constant Q3TFusedQKVParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int gr0 = int(tgid) * 8 + int(sgid) * 2;
    int totalRows = p.qDim + 2 * p.kvDim;
    if (gr0 >= totalRows) return;

    device const uchar* W;
    device const float* scales;
    device const float* bias;
    device float* out0;
    device float* out1;
    int r0, rows, hasB;
    if (gr0 < p.qDim) {
        W = wQ; scales = sQ; bias = bQ; out0 = outQ0; out1 = outQ1; r0 = gr0; rows = p.qDim; hasB = p.hasBQ;
    } else if (gr0 < p.qDim + p.kvDim) {
        W = wK; scales = sK; bias = bK; out0 = outK0; out1 = outK1; r0 = gr0 - p.qDim; rows = p.kvDim; hasB = p.hasBK;
    } else {
        W = wV; scales = sV; bias = bV; out0 = outV0; out1 = outV1; r0 = gr0 - p.qDim - p.kvDim; rows = p.kvDim; hasB = p.hasBV;
    }
    int r1 = r0 + 1;
    bool hasR1 = (r1 < rows);
    int bytesPerRow = (p.cols + 1) >> 1;
    int groupsPerRow = (p.cols + p.groupSize - 1) / p.groupSize;
    device const uchar* w0 = W + size_t(r0) * size_t(bytesPerRow);
    device const uchar* w1 = hasR1 ? (W + size_t(r1) * size_t(bytesPerRow)) : w0;
    device const float* sc0 = scales + size_t(r0) * size_t(groupsPerRow);
    device const float* sc1 = hasR1 ? (scales + size_t(r1) * size_t(groupsPerRow)) : sc0;

    bool perRowScale = (groupsPerRow == 1);
    bool aligned8 = ((p.cols & 7) == 0) && ((p.groupSize & 7) == 0 || perRowScale) &&
                    (((reinterpret_cast<ulong>(x0) | reinterpret_cast<ulong>(x1)) & 15) == 0) &&
                    ((reinterpret_cast<ulong>(w0) & 3) == 0);
    int vec8N = p.cols >> 3;
    int gs8 = p.groupSize >> 3;
    bool pow2GS = (!perRowScale && gs8 > 0 && ((gs8 & (gs8 - 1)) == 0));
    uint gShift = pow2GS ? ctz(uint(gs8)) : 0u;

    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    if (aligned8 && vec8N > 0) {
        device const float4* x0v = reinterpret_cast<device const float4*>(x0);
        device const float4* x1v = reinterpret_cast<device const float4*>(x1);
        device const uchar4* w0v = reinterpret_cast<device const uchar4*>(w0);
        device const uchar4* w1v = reinterpret_cast<device const uchar4*>(w1);
        if (perRowScale) {
            for (int i = int(lane); i < vec8N; i += 32) {
                float4 x0a = x0v[i * 2], x0b = x0v[i * 2 + 1];
                float4 x1a = x1v[i * 2], x1b = x1v[i * 2 + 1];
                uchar4 b0 = w0v[i];
                a00 += q3t_q4_dot8_m(b0, x0a, x0b);
                a01 += q3t_q4_dot8_m(b0, x1a, x1b);
                if (hasR1) {
                    uchar4 b1 = w1v[i];
                    a10 += q3t_q4_dot8_m(b1, x0a, x0b);
                    a11 += q3t_q4_dot8_m(b1, x1a, x1b);
                }
            }
            a00 *= sc0[0]; a01 *= sc0[0];
            if (hasR1) { a10 *= sc1[0]; a11 *= sc1[0]; }
        } else {
            for (int i = int(lane); i < vec8N; i += 32) {
                int g = pow2GS ? (i >> gShift) : ((i << 3) / p.groupSize);
                float4 x0a = x0v[i * 2], x0b = x0v[i * 2 + 1];
                float4 x1a = x1v[i * 2], x1b = x1v[i * 2 + 1];
                uchar4 b0 = w0v[i];
                float s0 = sc0[g];
                a00 = fma(s0, q3t_q4_dot8_m(b0, x0a, x0b), a00);
                a01 = fma(s0, q3t_q4_dot8_m(b0, x1a, x1b), a01);
                if (hasR1) {
                    uchar4 b1 = w1v[i];
                    float s1 = sc1[g];
                    a10 = fma(s1, q3t_q4_dot8_m(b1, x0a, x0b), a10);
                    a11 = fma(s1, q3t_q4_dot8_m(b1, x1a, x1b), a11);
                }
            }
        }
    } else {
        for (int i = int(lane); i < p.cols; i += 32) {
            int g = perRowScale ? 0 : (i / p.groupSize);
            float v0 = x0[i];
            float v1 = x1[i];
            uchar bw0 = w0[i >> 1];
            int nib0 = ((i & 1) == 0) ? (bw0 & 0x0F) : (bw0 >> 4);
            float wf0 = float(nib0 - 8) * sc0[g];
            a00 = fma(wf0, v0, a00);
            a01 = fma(wf0, v1, a01);
            if (hasR1) {
                uchar bw1 = w1[i >> 1];
                int nib1 = ((i & 1) == 0) ? (bw1 & 0x0F) : (bw1 >> 4);
                float wf1 = float(nib1 - 8) * sc1[g];
                a10 = fma(wf1, v0, a10);
                a11 = fma(wf1, v1, a11);
            }
        }
    }
    a00 = simd_sum(a00);
    a01 = simd_sum(a01);
    if (hasR1) { a10 = simd_sum(a10); a11 = simd_sum(a11); }
    if (lane == 0) {
        float b0 = hasB ? bias[r0] : 0.0f;
        out0[r0] = a00 + b0;
        out1[r0] = a01 + b0;
        if (hasR1) {
            float b1 = hasB ? bias[r1] : 0.0f;
            out0[r1] = a10 + b1;
            out1[r1] = a11 + b1;
        }
    }
}

// Fused Gate+Up+SwiGLU 2-row Q8 B=2 GEMV (128 threads/TG = 8 rows/TG).
kernel void q3t_m_gemv_gate_up_swiglu_q8_b2(
    device const char* wGate     [[buffer(0)]],
    device const float* sGate    [[buffer(1)]],
    device const char* wUp       [[buffer(2)]],
    device const float* sUp      [[buffer(3)]],
    device const float* x0       [[buffer(4)]],
    device const float* x1       [[buffer(5)]],
    device float* out0           [[buffer(6)]],
    device float* out1           [[buffer(7)]],
    constant Q3TFusedMLPParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = int(tgid) * 8 + int(sgid) * 2;
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool hasR1 = (r1 < p.rows);
    int groupsPerRow = (p.cols + p.groupSize - 1) / p.groupSize;
    size_t rowOff0 = size_t(r0) * size_t(p.cols);
    size_t rowOff1 = hasR1 ? (size_t(r1) * size_t(p.cols)) : rowOff0;
    size_t scOff0 = size_t(r0) * size_t(groupsPerRow);
    size_t scOff1 = hasR1 ? (size_t(r1) * size_t(groupsPerRow)) : scOff0;

    device const char* gw0 = wGate + rowOff0;
    device const char* gw1 = wGate + rowOff1;
    device const char* uw0 = wUp + rowOff0;
    device const char* uw1 = wUp + rowOff1;
    device const float* gs0 = sGate + scOff0;
    device const float* gs1 = sGate + scOff1;
    device const float* us0 = sUp + scOff0;
    device const float* us1 = sUp + scOff1;

    bool perRowScale = (groupsPerRow == 1);
    bool aligned4 = ((p.cols & 3) == 0) && ((p.groupSize & 3) == 0 || perRowScale) &&
                    (((reinterpret_cast<ulong>(x0) | reinterpret_cast<ulong>(x1)) & 15) == 0) &&
                    (((reinterpret_cast<ulong>(gw0) | reinterpret_cast<ulong>(uw0)) & 3) == 0);
    int vecN = p.cols >> 2;
    int gs4 = p.groupSize >> 2;
    bool pow2GS = (!perRowScale && gs4 > 0 && ((gs4 & (gs4 - 1)) == 0));
    uint gShift = pow2GS ? ctz(uint(gs4)) : 0u;

    float g00 = 0.0f, g01 = 0.0f, u00 = 0.0f, u01 = 0.0f;
    float g10 = 0.0f, g11 = 0.0f, u10 = 0.0f, u11 = 0.0f;
    if (aligned4 && vecN > 0) {
        device const float4* x0v = reinterpret_cast<device const float4*>(x0);
        device const float4* x1v = reinterpret_cast<device const float4*>(x1);
        device const char4* gw0v = reinterpret_cast<device const char4*>(gw0);
        device const char4* gw1v = reinterpret_cast<device const char4*>(gw1);
        device const char4* uw0v = reinterpret_cast<device const char4*>(uw0);
        device const char4* uw1v = reinterpret_cast<device const char4*>(uw1);
        if (perRowScale) {
            for (int i = int(lane); i < vecN; i += 32) {
                float4 v0 = x0v[i];
                float4 v1 = x1v[i];
                float4 gq0 = float4(gw0v[i]);
                float4 uq0 = float4(uw0v[i]);
                g00 += dot(gq0, v0); g01 += dot(gq0, v1);
                u00 += dot(uq0, v0); u01 += dot(uq0, v1);
                if (hasR1) {
                    float4 gq1 = float4(gw1v[i]);
                    float4 uq1 = float4(uw1v[i]);
                    g10 += dot(gq1, v0); g11 += dot(gq1, v1);
                    u10 += dot(uq1, v0); u11 += dot(uq1, v1);
                }
            }
            g00 *= gs0[0]; g01 *= gs0[0]; u00 *= us0[0]; u01 *= us0[0];
            if (hasR1) { g10 *= gs1[0]; g11 *= gs1[0]; u10 *= us1[0]; u11 *= us1[0]; }
        } else {
            for (int i = int(lane); i < vecN; i += 32) {
                int g = pow2GS ? (i >> gShift) : ((i << 2) / p.groupSize);
                float4 v0 = x0v[i];
                float4 v1 = x1v[i];
                float4 gq0 = float4(gw0v[i]);
                float4 uq0 = float4(uw0v[i]);
                float gs0v = gs0[g], us0v = us0[g];
                g00 = fma(gs0v, dot(gq0, v0), g00);
                g01 = fma(gs0v, dot(gq0, v1), g01);
                u00 = fma(us0v, dot(uq0, v0), u00);
                u01 = fma(us0v, dot(uq0, v1), u01);
                if (hasR1) {
                    float4 gq1 = float4(gw1v[i]);
                    float4 uq1 = float4(uw1v[i]);
                    float gs1v = gs1[g], us1v = us1[g];
                    g10 = fma(gs1v, dot(gq1, v0), g10);
                    g11 = fma(gs1v, dot(gq1, v1), g11);
                    u10 = fma(us1v, dot(uq1, v0), u10);
                    u11 = fma(us1v, dot(uq1, v1), u11);
                }
            }
        }
    } else {
        for (int i = int(lane); i < p.cols; i += 32) {
            int g = perRowScale ? 0 : (i / p.groupSize);
            float v0 = x0[i];
            float v1 = x1[i];
            float gv0 = float(gw0[i]) * gs0[g];
            float uv0 = float(uw0[i]) * us0[g];
            g00 = fma(gv0, v0, g00); g01 = fma(gv0, v1, g01);
            u00 = fma(uv0, v0, u00); u01 = fma(uv0, v1, u01);
            if (hasR1) {
                float gv1 = float(gw1[i]) * gs1[g];
                float uv1 = float(uw1[i]) * us1[g];
                g10 = fma(gv1, v0, g10); g11 = fma(gv1, v1, g11);
                u10 = fma(uv1, v0, u10); u11 = fma(uv1, v1, u11);
            }
        }
    }
    g00 = simd_sum(g00); g01 = simd_sum(g01);
    u00 = simd_sum(u00); u01 = simd_sum(u01);
    if (hasR1) {
        g10 = simd_sum(g10); g11 = simd_sum(g11);
        u10 = simd_sum(u10); u11 = simd_sum(u11);
    }
    if (lane == 0) {
        out0[r0] = (g00 / (1.0f + exp(-g00))) * u00;
        out1[r0] = (g01 / (1.0f + exp(-g01))) * u01;
        if (hasR1) {
            out0[r1] = (g10 / (1.0f + exp(-g10))) * u10;
            out1[r1] = (g11 / (1.0f + exp(-g11))) * u11;
        }
    }
}

// Fused Gate+Up+SwiGLU 2-row Q4 B=2 GEMV (128 threads/TG = 8 rows/TG).
kernel void q3t_m_gemv_gate_up_swiglu_q4_b2(
    device const uchar* wGate    [[buffer(0)]],
    device const float* sGate    [[buffer(1)]],
    device const uchar* wUp      [[buffer(2)]],
    device const float* sUp      [[buffer(3)]],
    device const float* x0       [[buffer(4)]],
    device const float* x1       [[buffer(5)]],
    device float* out0           [[buffer(6)]],
    device float* out1           [[buffer(7)]],
    constant Q3TFusedMLPParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = int(tgid) * 8 + int(sgid) * 2;
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool hasR1 = (r1 < p.rows);
    int bytesPerRow = (p.cols + 1) >> 1;
    int groupsPerRow = (p.cols + p.groupSize - 1) / p.groupSize;
    size_t rowOff0 = size_t(r0) * size_t(bytesPerRow);
    size_t rowOff1 = hasR1 ? (size_t(r1) * size_t(bytesPerRow)) : rowOff0;
    size_t scOff0 = size_t(r0) * size_t(groupsPerRow);
    size_t scOff1 = hasR1 ? (size_t(r1) * size_t(groupsPerRow)) : scOff0;

    device const uchar* gw0 = wGate + rowOff0;
    device const uchar* gw1 = wGate + rowOff1;
    device const uchar* uw0 = wUp + rowOff0;
    device const uchar* uw1 = wUp + rowOff1;
    device const float* gs0 = sGate + scOff0;
    device const float* gs1 = sGate + scOff1;
    device const float* us0 = sUp + scOff0;
    device const float* us1 = sUp + scOff1;

    bool perRowScale = (groupsPerRow == 1);
    bool aligned8 = ((p.cols & 7) == 0) && ((p.groupSize & 7) == 0 || perRowScale) &&
                    (((reinterpret_cast<ulong>(x0) | reinterpret_cast<ulong>(x1)) & 15) == 0) &&
                    (((reinterpret_cast<ulong>(gw0) | reinterpret_cast<ulong>(uw0)) & 3) == 0);
    int vec8N = p.cols >> 3;
    int gs8 = p.groupSize >> 3;
    bool pow2GS = (!perRowScale && gs8 > 0 && ((gs8 & (gs8 - 1)) == 0));
    uint gShift = pow2GS ? ctz(uint(gs8)) : 0u;

    float g00 = 0.0f, g01 = 0.0f, u00 = 0.0f, u01 = 0.0f;
    float g10 = 0.0f, g11 = 0.0f, u10 = 0.0f, u11 = 0.0f;
    if (aligned8 && vec8N > 0) {
        device const float4* x0v = reinterpret_cast<device const float4*>(x0);
        device const float4* x1v = reinterpret_cast<device const float4*>(x1);
        device const uchar4* gw0v = reinterpret_cast<device const uchar4*>(gw0);
        device const uchar4* gw1v = reinterpret_cast<device const uchar4*>(gw1);
        device const uchar4* uw0v = reinterpret_cast<device const uchar4*>(uw0);
        device const uchar4* uw1v = reinterpret_cast<device const uchar4*>(uw1);
        if (perRowScale) {
            for (int i = int(lane); i < vec8N; i += 32) {
                float4 x0a = x0v[i * 2], x0b = x0v[i * 2 + 1];
                float4 x1a = x1v[i * 2], x1b = x1v[i * 2 + 1];
                uchar4 gb0 = gw0v[i];
                uchar4 ub0 = uw0v[i];
                g00 += q3t_q4_dot8_m(gb0, x0a, x0b);
                g01 += q3t_q4_dot8_m(gb0, x1a, x1b);
                u00 += q3t_q4_dot8_m(ub0, x0a, x0b);
                u01 += q3t_q4_dot8_m(ub0, x1a, x1b);
                if (hasR1) {
                    uchar4 gb1 = gw1v[i];
                    uchar4 ub1 = uw1v[i];
                    g10 += q3t_q4_dot8_m(gb1, x0a, x0b);
                    g11 += q3t_q4_dot8_m(gb1, x1a, x1b);
                    u10 += q3t_q4_dot8_m(ub1, x0a, x0b);
                    u11 += q3t_q4_dot8_m(ub1, x1a, x1b);
                }
            }
            g00 *= gs0[0]; g01 *= gs0[0]; u00 *= us0[0]; u01 *= us0[0];
            if (hasR1) { g10 *= gs1[0]; g11 *= gs1[0]; u10 *= us1[0]; u11 *= us1[0]; }
        } else {
            for (int i = int(lane); i < vec8N; i += 32) {
                int g = pow2GS ? (i >> gShift) : ((i << 3) / p.groupSize);
                float4 x0a = x0v[i * 2], x0b = x0v[i * 2 + 1];
                float4 x1a = x1v[i * 2], x1b = x1v[i * 2 + 1];
                uchar4 gb0 = gw0v[i];
                uchar4 ub0 = uw0v[i];
                float gs0v = gs0[g], us0v = us0[g];
                g00 = fma(gs0v, q3t_q4_dot8_m(gb0, x0a, x0b), g00);
                g01 = fma(gs0v, q3t_q4_dot8_m(gb0, x1a, x1b), g01);
                u00 = fma(us0v, q3t_q4_dot8_m(ub0, x0a, x0b), u00);
                u01 = fma(us0v, q3t_q4_dot8_m(ub0, x1a, x1b), u01);
                if (hasR1) {
                    uchar4 gb1 = gw1v[i];
                    uchar4 ub1 = uw1v[i];
                    float gs1v = gs1[g], us1v = us1[g];
                    g10 = fma(gs1v, q3t_q4_dot8_m(gb1, x0a, x0b), g10);
                    g11 = fma(gs1v, q3t_q4_dot8_m(gb1, x1a, x1b), g11);
                    u10 = fma(us1v, q3t_q4_dot8_m(ub1, x0a, x0b), u10);
                    u11 = fma(us1v, q3t_q4_dot8_m(ub1, x1a, x1b), u11);
                }
            }
        }
    } else {
        for (int i = int(lane); i < p.cols; i += 32) {
            int g = perRowScale ? 0 : (i / p.groupSize);
            float v0 = x0[i];
            float v1 = x1[i];
            uchar gb0 = gw0[i >> 1]; uchar ub0 = uw0[i >> 1];
            int gn0 = ((i & 1) == 0) ? (gb0 & 0x0F) : (gb0 >> 4);
            int un0 = ((i & 1) == 0) ? (ub0 & 0x0F) : (ub0 >> 4);
            float gv0 = float(gn0 - 8) * gs0[g];
            float uv0 = float(un0 - 8) * us0[g];
            g00 = fma(gv0, v0, g00); g01 = fma(gv0, v1, g01);
            u00 = fma(uv0, v0, u00); u01 = fma(uv0, v1, u01);
            if (hasR1) {
                uchar gb1 = gw1[i >> 1]; uchar ub1 = uw1[i >> 1];
                int gn1 = ((i & 1) == 0) ? (gb1 & 0x0F) : (gb1 >> 4);
                int un1 = ((i & 1) == 0) ? (ub1 & 0x0F) : (ub1 >> 4);
                float gv1 = float(gn1 - 8) * gs1[g];
                float uv1 = float(un1 - 8) * us1[g];
                g10 = fma(gv1, v0, g10); g11 = fma(gv1, v1, g11);
                u10 = fma(uv1, v0, u10); u11 = fma(uv1, v1, u11);
            }
        }
    }
    g00 = simd_sum(g00); g01 = simd_sum(g01);
    u00 = simd_sum(u00); u01 = simd_sum(u01);
    if (hasR1) {
        g10 = simd_sum(g10); g11 = simd_sum(g11);
        u10 = simd_sum(u10); u11 = simd_sum(u11);
    }
    if (lane == 0) {
        out0[r0] = (g00 / (1.0f + exp(-g00))) * u00;
        out1[r0] = (g01 / (1.0f + exp(-g01))) * u01;
        if (hasR1) {
            out0[r1] = (g10 / (1.0f + exp(-g10))) * u10;
            out1[r1] = (g11 / (1.0f + exp(-g11))) * u11;
        }
    }
}

// ---------- Multi-Slot Batched Talker Decode (B <= 16) ----------

struct Q3TBSQKNormRoPEKVParams {
    int B;
    int numQHeads;
    int numKVHeads;
    int headDim;
    int layerIdx;
    int layerStrideFloats;
    float eps;
    float invThetaLog;
    int hasQNorm;
    int hasKNorm;
};

struct Q3TBSAttnParams {
    int B;
    int numQHeads;
    int numKVHeads;
    int headDim;
    int layerIdx;
    int layerStrideFloats;
    float scale;
    int window;
};

struct Q3TBSLinearParams {
    int B;
    int inDim;
    int outDim;
    int hasBias;
    int groupSize;
};

// Multi-slot fused Add + RMSNorm: grid=(B, 1, 1), threads=(tsz, 1, 1).
kernel void q3t_m_bs_add_rmsnorm_f32(
    device float* x               [[buffer(0)]],
    device const float* delta     [[buffer(1)]],
    device const float* w         [[buffer(2)]],
    device float* out             [[buffer(3)]],
    constant Q3TAddNormParams& p  [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tgSz [[threads_per_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int b = int(tgid);
    size_t rowOff = size_t(b) * size_t(p.C);
    device float* xRow = x + rowOff;
    device const float* dRow = delta + rowOff;
    device float* oRow = out + rowOff;
    float sum = 0.0f;
    for (int i = int(tid); i < p.C; i += int(tgSz)) {
        float v = xRow[i] + dRow[i];
        xRow[i] = v;
        sum = fma(v, v, sum);
    }
    sum = simd_sum(sum);
    threadgroup float sPart[8];
    if (lane == 0) sPart[sgid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int nSg = int(tgSz >> 5);
    float total = 0.0f;
    for (int s = 0; s < nSg; ++s) total += sPart[s];
    float inv = rsqrt(total / float(p.C) + p.eps);
    if (p.hasWeight != 0) {
        for (int i = int(tid); i < p.C; i += int(tgSz)) {
            oRow[i] = xRow[i] * inv * w[i];
        }
    } else {
        for (int i = int(tid); i < p.C; i += int(tgSz)) {
            oRow[i] = xRow[i] * inv;
        }
    }
}

// Multi-slot fused QK RMSNorm + NeoX RoPE + KV cache append.
// Grid: (ceil((numQHeads+numKVHeads)/4), B, 1), threads: (128, 1, 1).
kernel void q3t_m_bs_qknorm_rope_kv_f32(
    device float* Q                      [[buffer(0)]],
    device const float* K                [[buffer(1)]],
    device const float* V                [[buffer(2)]],
    device const ulong* kAddrs           [[buffer(3)]],
    device const ulong* vAddrs           [[buffer(4)]],
    device const int* seqLens            [[buffer(5)]],
    device const float* qNorm            [[buffer(6)]],
    device const float* kNorm            [[buffer(7)]],
    constant Q3TBSQKNormRoPEKVParams& p  [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float sBuf[4][256];
    int b = int(tgid.y);
    if (b >= p.B) return;
    ulong kBaseAddr = kAddrs[b];
    if (kBaseAddr == 0UL) return;
    int h = int(tgid.x) * 4 + int(sgid);
    if (h >= p.numQHeads + p.numKVHeads) return;

    int startPos = seqLens[b];
    int halfDim = p.headDim >> 1;
    int qDim = p.numQHeads * p.headDim;
    int kvDim = p.numKVHeads * p.headDim;

    if (h < p.numQHeads) {
        device float* qh = Q + size_t(b) * size_t(qDim) + size_t(h) * size_t(p.headDim);
        if (p.hasQNorm != 0) {
            float vsum = 0.0f;
            for (int d = int(lane); d < p.headDim; d += 32) {
                float v = qh[d];
                vsum = fma(v, v, vsum);
                sBuf[sgid][d] = v;
            }
            vsum = simd_sum(vsum);
            float inv = rsqrt(vsum / float(p.headDim) + p.eps);
            for (int d = int(lane); d < p.headDim; d += 32) {
                sBuf[sgid][d] *= inv * qNorm[d];
            }
        } else {
            for (int d = int(lane); d < p.headDim; d += 32) {
                sBuf[sgid][d] = qh[d];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(lane); i < halfDim; i += 32) {
            float invFreq = exp(-(float(2 * i) / float(p.headDim)) * p.invThetaLog);
            float ang = float(startPos) * invFreq;
            float cs = cos(ang);
            float sn = sin(ang);
            float x0 = sBuf[sgid][i];
            float x1 = sBuf[sgid][i + halfDim];
            qh[i] = x0 * cs - x1 * sn;
            qh[i + halfDim] = x0 * sn + x1 * cs;
        }
    } else {
        int kh = h - p.numQHeads;
        size_t layerOff = size_t(p.layerIdx) * size_t(p.layerStrideFloats);
        device float* kCache = reinterpret_cast<device float*>(kBaseAddr) + layerOff;
        device float* vCache = reinterpret_cast<device float*>(vAddrs[b]) + layerOff;
        device const float* kIn = K + size_t(b) * size_t(kvDim) + size_t(kh) * size_t(p.headDim);
        device const float* vIn = V + size_t(b) * size_t(kvDim) + size_t(kh) * size_t(p.headDim);
        device float* kDst = kCache + size_t(startPos) * size_t(kvDim) + size_t(kh) * size_t(p.headDim);
        device float* vDst = vCache + size_t(startPos) * size_t(kvDim) + size_t(kh) * size_t(p.headDim);
        if (p.hasKNorm != 0) {
            float vsum = 0.0f;
            for (int d = int(lane); d < p.headDim; d += 32) {
                float v = kIn[d];
                vsum = fma(v, v, vsum);
                sBuf[sgid][d] = v;
                vDst[d] = vIn[d];
            }
            vsum = simd_sum(vsum);
            float inv = rsqrt(vsum / float(p.headDim) + p.eps);
            for (int d = int(lane); d < p.headDim; d += 32) {
                sBuf[sgid][d] *= inv * kNorm[d];
            }
        } else {
            for (int d = int(lane); d < p.headDim; d += 32) {
                sBuf[sgid][d] = kIn[d];
                vDst[d] = vIn[d];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(lane); i < halfDim; i += 32) {
            float invFreq = exp(-(float(2 * i) / float(p.headDim)) * p.invThetaLog);
            float ang = float(startPos) * invFreq;
            float cs = cos(ang);
            float sn = sin(ang);
            float x0 = sBuf[sgid][i];
            float x1 = sBuf[sgid][i + halfDim];
            kDst[i] = x0 * cs - x1 * sn;
            kDst[i + halfDim] = x0 * sn + x1 * cs;
        }
    }
}

// Multi-slot GQA decode attention: grid=(numQHeads, B, 1), threads=(128, 1, 1).
kernel void q3t_m_bs_attn_decode_f32(
    device const float* Q        [[buffer(0)]],
    device const ulong* kAddrs   [[buffer(1)]],
    device const ulong* vAddrs   [[buffer(2)]],
    device const int* seqLens    [[buffer(3)]],
    device float* Out            [[buffer(4)]],
    constant Q3TBSAttnParams& p  [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    int b = int(tgid.y);
    int qh = int(tgid.x);
    if (b >= p.B || qh >= p.numQHeads) return;
    ulong kBaseAddr = kAddrs[b];
    if (kBaseAddr == 0UL) return;

    size_t layerOff = size_t(p.layerIdx) * size_t(p.layerStrideFloats);
    device const float* K = reinterpret_cast<device const float*>(kBaseAddr) + layerOff;
    device const float* V = reinterpret_cast<device const float*>(vAddrs[b]) + layerOff;
    int qPos = seqLens[b];
    int headsPerKV = p.numQHeads / p.numKVHeads;
    int kvh = qh / headsPerKV;
    int kMin = (p.window > 0 && qPos + 1 > p.window) ? (qPos + 1 - p.window) : 0;

    int dIters = (p.headDim + 31) >> 5;
    if (dIters > 8) dIters = 8;
    float qReg[8];
    float oReg[8];
    for (int it = 0; it < 8; ++it) { qReg[it] = 0.0f; oReg[it] = 0.0f; }

    size_t qBase = (size_t(b) * size_t(p.numQHeads) + size_t(qh)) * size_t(p.headDim);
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

// Batched FP32 tiled B-row linear kernels (pure FP32 FMA, shared weight reads).
// Hybrid per-format X caching tuned on Apple M4 Pro:
//   - f32 & q8: threadgroup sX[TB][128] (up to 61% faster at B=8)
//   - q4: direct L1/SLC broadcast with scale factored out (10-12% faster at B=4/8)
// 4 simdgroups (128 threads)/TG, 1 row/simdgroup = 4 rows/TG.
#define DEFINE_Q3T_BS_GEMM_F32(NAME, TB) \
kernel void NAME( \
    device const float* X            [[buffer(0)]], \
    device const float* W            [[buffer(1)]], \
    device const float* bias         [[buffer(2)]], \
    device float* Out                [[buffer(3)]], \
    constant Q3TBSLinearParams& p    [[buffer(4)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint tid  [[thread_index_in_threadgroup]], \
    uint sgid [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float sX[TB][128]; \
    int row = int(tgid) * 4 + int(sgid); \
    bool validRow = (row < p.outDim); \
    device const float* wRow = validRow ? (W + size_t(row) * size_t(p.inDim)) : W; \
    float acc[TB]; \
    for (int b = 0; b < TB; ++b) acc[b] = 0.0f; \
    bool aligned4 = ((p.inDim & 127) == 0); \
    if (aligned4) { \
        int vecN = p.inDim >> 2; \
        for (int k0 = 0; k0 < p.inDim; k0 += 128) { \
            for (int idx = int(tid); idx < TB * 32; idx += 128) { \
                int bi = idx >> 5; \
                int ki = idx & 31; \
                float4 xv = reinterpret_cast<device const float4*>(X + size_t(bi) * size_t(p.inDim) + size_t(k0))[ki]; \
                *reinterpret_cast<threadgroup float4*>(&sX[bi][ki << 2]) = xv; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (validRow) { \
                int wi = (k0 >> 2) + int(lane); \
                if (wi < vecN) { \
                    float4 wv = reinterpret_cast<device const float4*>(wRow)[wi]; \
                    int kl = int(lane) << 2; \
                    for (int b = 0; b < TB; ++b) { \
                        float4 xv = *reinterpret_cast<threadgroup const float4*>(&sX[b][kl]); \
                        acc[b] += dot(wv, xv); \
                    } \
                } \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } else { \
        for (int k0 = 0; k0 < p.inDim; k0 += 32) { \
            for (int idx = int(tid); idx < TB * 32; idx += 128) { \
                int bi = idx >> 5; \
                int ki = idx & 31; \
                int kc = k0 + ki; \
                sX[bi][ki] = (kc < p.inDim) ? X[size_t(bi) * size_t(p.inDim) + size_t(kc)] : 0.0f; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (validRow) { \
                int kc = k0 + int(lane); \
                if (kc < p.inDim) { \
                    float wv = wRow[kc]; \
                    for (int b = 0; b < TB; ++b) acc[b] = fma(wv, sX[b][lane], acc[b]); \
                } \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } \
    if (validRow) { \
        float bv = (p.hasBias != 0) ? bias[row] : 0.0f; \
        for (int b = 0; b < TB; ++b) { \
            float s = simd_sum(acc[b]); \
            if (lane == 0) Out[size_t(b) * size_t(p.outDim) + size_t(row)] = s + bv; \
        } \
    } \
}

#define DEFINE_Q3T_BS_GEMM_Q8(NAME, TB) \
kernel void NAME( \
    device const float* X            [[buffer(0)]], \
    device const char* W             [[buffer(1)]], \
    device const float* scales       [[buffer(2)]], \
    device const float* bias         [[buffer(3)]], \
    device float* Out                [[buffer(4)]], \
    constant Q3TBSLinearParams& p    [[buffer(5)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint tid  [[thread_index_in_threadgroup]], \
    uint sgid [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float sX[TB][128]; \
    int row = int(tgid) * 4 + int(sgid); \
    bool validRow = (row < p.outDim); \
    int gpr = (p.inDim + p.groupSize - 1) / p.groupSize; \
    device const char* wRow = validRow ? (W + size_t(row) * size_t(p.inDim)) : W; \
    device const float* scRow = validRow ? (scales + size_t(row) * size_t(gpr)) : scales; \
    bool perRow = (gpr == 1); \
    bool pow2GS = (!perRow && p.groupSize > 0 && ((p.groupSize & (p.groupSize - 1)) == 0)); \
    uint gShift = pow2GS ? ctz(uint(p.groupSize)) : 0u; \
    float acc[TB]; \
    for (int b = 0; b < TB; ++b) acc[b] = 0.0f; \
    bool aligned = ((p.inDim & 127) == 0) && (perRow || (pow2GS && (p.groupSize & 3) == 0)); \
    if (aligned) { \
        for (int k0 = 0; k0 < p.inDim; k0 += 128) { \
            for (int idx = int(tid); idx < TB * 32; idx += 128) { \
                int bi = idx >> 5; \
                int ki = idx & 31; \
                float4 xv = reinterpret_cast<device const float4*>(X + size_t(bi) * size_t(p.inDim) + size_t(k0))[ki]; \
                *reinterpret_cast<threadgroup float4*>(&sX[bi][ki << 2]) = xv; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (validRow) { \
                int kc = k0 + (int(lane) << 2); \
                int g = perRow ? 0 : (kc >> gShift); \
                float sc = scRow[g]; \
                char4 q = *reinterpret_cast<device const char4*>(wRow + kc); \
                float4 wv = float4(q); \
                int kl = int(lane) << 2; \
                for (int b = 0; b < TB; ++b) { \
                    float4 xv = *reinterpret_cast<threadgroup const float4*>(&sX[b][kl]); \
                    acc[b] = fma(sc, dot(wv, xv), acc[b]); \
                } \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } else { \
        for (int k0 = 0; k0 < p.inDim; k0 += 32) { \
            for (int idx = int(tid); idx < TB * 32; idx += 128) { \
                int bi = idx >> 5; \
                int ki = idx & 31; \
                int kc = k0 + ki; \
                sX[bi][ki] = (kc < p.inDim) ? X[size_t(bi) * size_t(p.inDim) + size_t(kc)] : 0.0f; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (validRow) { \
                int kc = k0 + int(lane); \
                if (kc < p.inDim) { \
                    int g = perRow ? 0 : (kc / p.groupSize); \
                    float wv = float(wRow[kc]) * scRow[g]; \
                    for (int b = 0; b < TB; ++b) acc[b] = fma(wv, sX[b][lane], acc[b]); \
                } \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } \
    if (validRow) { \
        float bv = (p.hasBias != 0) ? bias[row] : 0.0f; \
        for (int b = 0; b < TB; ++b) { \
            float s = simd_sum(acc[b]); \
            if (lane == 0) Out[size_t(b) * size_t(p.outDim) + size_t(row)] = s + bv; \
        } \
    } \
}

#define DEFINE_Q3T_BS_GEMM_Q4(NAME, TB) \
kernel void NAME( \
    device const float* X            [[buffer(0)]], \
    device const uchar* W            [[buffer(1)]], \
    device const float* scales       [[buffer(2)]], \
    device const float* bias         [[buffer(3)]], \
    device float* Out                [[buffer(4)]], \
    constant Q3TBSLinearParams& p    [[buffer(5)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint tid  [[thread_index_in_threadgroup]], \
    uint sgid [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    int row = int(tgid) * 4 + int(sgid); \
    if (row >= p.outDim) return; \
    int bpr = (p.inDim + 1) >> 1; \
    int gpr = (p.inDim + p.groupSize - 1) / p.groupSize; \
    device const uchar* wRow = W + size_t(row) * size_t(bpr); \
    device const float* scRow = scales + size_t(row) * size_t(gpr); \
    bool perRow = (gpr == 1); \
    bool pow2GS = (!perRow && p.groupSize > 0 && ((p.groupSize & (p.groupSize - 1)) == 0)); \
    float acc[TB]; \
    for (int b = 0; b < TB; ++b) acc[b] = 0.0f; \
    bool aligned = ((p.inDim & 7) == 0) && (perRow || (pow2GS && (p.groupSize & 7) == 0)); \
    if (aligned) { \
        int vec8N = p.inDim >> 3; \
        int vec4N = p.inDim >> 2; \
        uint gShift8 = perRow ? 0u : ctz(uint(p.groupSize >> 3)); \
        device const uchar4* wVec = reinterpret_cast<device const uchar4*>(wRow); \
        device const float4* xVec = reinterpret_cast<device const float4*>(X); \
        for (int wi = int(lane); wi < vec8N; wi += 32) { \
            float sc = scRow[perRow ? 0 : (wi >> gShift8)]; \
            uchar4 bv4 = wVec[wi]; \
            float4 lo = float4(int(bv4.x & 0x0F) - 8, int(bv4.x >> 4) - 8, int(bv4.y & 0x0F) - 8, int(bv4.y >> 4) - 8); \
            float4 hi = float4(int(bv4.z & 0x0F) - 8, int(bv4.z >> 4) - 8, int(bv4.w & 0x0F) - 8, int(bv4.w >> 4) - 8); \
            int xi = wi << 1; \
            for (int b = 0; b < TB; ++b) { \
                device const float4* xb = xVec + size_t(b) * size_t(vec4N) + size_t(xi); \
                acc[b] = fma(sc, dot(lo, xb[0]) + dot(hi, xb[1]), acc[b]); \
            } \
        } \
    } else { \
        for (int kc = int(lane); kc < p.inDim; kc += 32) { \
            int g = perRow ? 0 : (kc / p.groupSize); \
            uchar bw = wRow[kc >> 1]; \
            int nib = ((kc & 1) == 0) ? (bw & 0x0F) : (bw >> 4); \
            float wv = float(nib - 8) * scRow[g]; \
            for (int b = 0; b < TB; ++b) acc[b] = fma(wv, X[size_t(b) * size_t(p.inDim) + size_t(kc)], acc[b]); \
        } \
    } \
    float bv = (p.hasBias != 0) ? bias[row] : 0.0f; \
    for (int b = 0; b < TB; ++b) { \
        float s = simd_sum(acc[b]); \
        if (lane == 0) Out[size_t(b) * size_t(p.outDim) + size_t(row)] = s + bv; \
    } \
}

#define DEFINE_Q3T_BS_GATE_UP_Q8(NAME, TB) \
kernel void NAME( \
    device const char* wGate      [[buffer(0)]], \
    device const float* sGate     [[buffer(1)]], \
    device const char* wUp        [[buffer(2)]], \
    device const float* sUp       [[buffer(3)]], \
    device const float* X         [[buffer(4)]], \
    device float* Out             [[buffer(5)]], \
    constant Q3TFusedMLPParams& p [[buffer(6)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint tid  [[thread_index_in_threadgroup]], \
    uint sgid [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float sX[TB][128]; \
    int row = int(tgid) * 4 + int(sgid); \
    bool validRow = (row < p.rows); \
    int gpr = (p.cols + p.groupSize - 1) / p.groupSize; \
    size_t rOff = size_t(row) * size_t(p.cols); \
    size_t sOff = size_t(row) * size_t(gpr); \
    device const char* gw = validRow ? (wGate + rOff) : wGate; \
    device const char* uw = validRow ? (wUp + rOff) : wUp; \
    device const float* gs = validRow ? (sGate + sOff) : sGate; \
    device const float* us = validRow ? (sUp + sOff) : sUp; \
    bool perRow = (gpr == 1); \
    uint gShift = perRow ? 0u : ctz(uint(p.groupSize)); \
    float ag[TB], au[TB]; \
    for (int b = 0; b < TB; ++b) { ag[b] = 0.0f; au[b] = 0.0f; } \
    for (int k0 = 0; k0 < p.cols; k0 += 128) { \
        for (int idx = int(tid); idx < TB * 32; idx += 128) { \
            int bi = idx >> 5; \
            int ki = idx & 31; \
            float4 xv = reinterpret_cast<device const float4*>(X + size_t(bi) * size_t(p.cols) + size_t(k0))[ki]; \
            *reinterpret_cast<threadgroup float4*>(&sX[bi][ki << 2]) = xv; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (validRow) { \
            int kc = k0 + (int(lane) << 2); \
            int g = perRow ? 0 : (kc >> gShift); \
            float scg = gs[g], scu = us[g]; \
            float4 gwv = float4(*reinterpret_cast<device const char4*>(gw + kc)); \
            float4 uwv = float4(*reinterpret_cast<device const char4*>(uw + kc)); \
            int kl = int(lane) << 2; \
            for (int b = 0; b < TB; ++b) { \
                float4 xv = *reinterpret_cast<threadgroup const float4*>(&sX[b][kl]); \
                ag[b] = fma(scg, dot(gwv, xv), ag[b]); \
                au[b] = fma(scu, dot(uwv, xv), au[b]); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    if (validRow) { \
        for (int b = 0; b < TB; ++b) { \
            float gv = simd_sum(ag[b]); \
            float uv = simd_sum(au[b]); \
            if (lane == 0) Out[size_t(b) * size_t(p.rows) + size_t(row)] = (gv / (1.0f + exp(-gv))) * uv; \
        } \
    } \
}

#define DEFINE_Q3T_BS_GATE_UP_Q4(NAME, TB) \
kernel void NAME( \
    device const uchar* wGate     [[buffer(0)]], \
    device const float* sGate     [[buffer(1)]], \
    device const uchar* wUp       [[buffer(2)]], \
    device const float* sUp       [[buffer(3)]], \
    device const float* X         [[buffer(4)]], \
    device float* Out             [[buffer(5)]], \
    constant Q3TFusedMLPParams& p [[buffer(6)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint tid  [[thread_index_in_threadgroup]], \
    uint sgid [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    int row = int(tgid) * 4 + int(sgid); \
    if (row >= p.rows) return; \
    int bpr = p.cols >> 1; \
    int gpr = (p.cols + p.groupSize - 1) / p.groupSize; \
    int vec8N = p.cols >> 3; \
    int vec4N = p.cols >> 2; \
    size_t rOff = size_t(row) * size_t(bpr); \
    size_t sOff = size_t(row) * size_t(gpr); \
    device const uchar4* gw = reinterpret_cast<device const uchar4*>(wGate + rOff); \
    device const uchar4* uw = reinterpret_cast<device const uchar4*>(wUp + rOff); \
    device const float* gs = sGate + sOff; \
    device const float* us = sUp + sOff; \
    device const float4* xVec = reinterpret_cast<device const float4*>(X); \
    bool perRow = (gpr == 1); \
    uint gShift8 = perRow ? 0u : ctz(uint(p.groupSize >> 3)); \
    float ag[TB], au[TB]; \
    for (int b = 0; b < TB; ++b) { ag[b] = 0.0f; au[b] = 0.0f; } \
    for (int wi = int(lane); wi < vec8N; wi += 32) { \
        int g = perRow ? 0 : (wi >> gShift8); \
        float scg = gs[g], scu = us[g]; \
        uchar4 gb = gw[wi]; \
        uchar4 ub = uw[wi]; \
        float4 gl = float4(int(gb.x & 0x0F) - 8, int(gb.x >> 4) - 8, int(gb.y & 0x0F) - 8, int(gb.y >> 4) - 8); \
        float4 gh = float4(int(gb.z & 0x0F) - 8, int(gb.z >> 4) - 8, int(gb.w & 0x0F) - 8, int(gb.w >> 4) - 8); \
        float4 ul = float4(int(ub.x & 0x0F) - 8, int(ub.x >> 4) - 8, int(ub.y & 0x0F) - 8, int(ub.y >> 4) - 8); \
        float4 uh = float4(int(ub.z & 0x0F) - 8, int(ub.z >> 4) - 8, int(ub.w & 0x0F) - 8, int(ub.w >> 4) - 8); \
        int xi = wi << 1; \
        for (int b = 0; b < TB; ++b) { \
            device const float4* xb = xVec + size_t(b) * size_t(vec4N) + size_t(xi); \
            ag[b] = fma(scg, dot(gl, xb[0]) + dot(gh, xb[1]), ag[b]); \
            au[b] = fma(scu, dot(ul, xb[0]) + dot(uh, xb[1]), au[b]); \
        } \
    } \
    for (int b = 0; b < TB; ++b) { \
        float gv = simd_sum(ag[b]); \
        float uv = simd_sum(au[b]); \
        if (lane == 0) Out[size_t(b) * size_t(p.rows) + size_t(row)] = (gv / (1.0f + exp(-gv))) * uv; \
    } \
}

DEFINE_Q3T_BS_GEMM_F32(q3t_m_bs_gemm_f32_b2, 2)
DEFINE_Q3T_BS_GEMM_F32(q3t_m_bs_gemm_f32_b4, 4)
DEFINE_Q3T_BS_GEMM_F32(q3t_m_bs_gemm_f32_b8, 8)
DEFINE_Q3T_BS_GEMM_F32(q3t_m_bs_gemm_f32_b16, 16)

DEFINE_Q3T_BS_GEMM_Q8(q3t_m_bs_gemm_q8_b2, 2)
DEFINE_Q3T_BS_GEMM_Q8(q3t_m_bs_gemm_q8_b4, 4)
DEFINE_Q3T_BS_GEMM_Q8(q3t_m_bs_gemm_q8_b8, 8)
DEFINE_Q3T_BS_GEMM_Q8(q3t_m_bs_gemm_q8_b16, 16)

DEFINE_Q3T_BS_GEMM_Q4(q3t_m_bs_gemm_q4_b2, 2)
DEFINE_Q3T_BS_GEMM_Q4(q3t_m_bs_gemm_q4_b4, 4)
DEFINE_Q3T_BS_GEMM_Q4(q3t_m_bs_gemm_q4_b8, 8)
DEFINE_Q3T_BS_GEMM_Q4(q3t_m_bs_gemm_q4_b16, 16)

DEFINE_Q3T_BS_GATE_UP_Q8(q3t_m_bs_gate_up_swiglu_q8_b2, 2)
DEFINE_Q3T_BS_GATE_UP_Q8(q3t_m_bs_gate_up_swiglu_q8_b4, 4)
DEFINE_Q3T_BS_GATE_UP_Q8(q3t_m_bs_gate_up_swiglu_q8_b8, 8)
DEFINE_Q3T_BS_GATE_UP_Q8(q3t_m_bs_gate_up_swiglu_q8_b16, 16)

DEFINE_Q3T_BS_GATE_UP_Q4(q3t_m_bs_gate_up_swiglu_q4_b2, 2)
DEFINE_Q3T_BS_GATE_UP_Q4(q3t_m_bs_gate_up_swiglu_q4_b4, 4)
DEFINE_Q3T_BS_GATE_UP_Q4(q3t_m_bs_gate_up_swiglu_q4_b8, 8)
DEFINE_Q3T_BS_GATE_UP_Q4(q3t_m_bs_gate_up_swiglu_q4_b16, 16)
