#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float vis_bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16);
}

inline float vis_decode_ue8m0(uchar b) {
    if (b == 0xffu) return 0.0f;
    return as_type<float>(uint(b) << 23);
}

inline float vis_decode_fp8_e4m3(uchar raw) {
    uint mag = uint(raw & 0x7fu);
    if (mag == 0x7fu) return 0.0f;
    uint e = (mag >> 3) & 0x0fu;
    uint m = mag & 0x07u;
    if (e == 0u) {
        if (m == 0u) return 0.0f;
        float v = float(m) * (1.0f / 512.0f);
        return (raw & 0x80u) ? -v : v;
    }
    uint s = uint(raw & 0x80u) << 24;
    return as_type<float>(s | ((e + 120u) << 23) | (m << 20));
}

inline float vis_decode_ue4m3(uchar raw) {
    uint b = uint(raw & 0x7fu);
    if (b == 0x7fu) return 0.0f;
    uint e = b >> 3;
    if (e == 0u) return float(b) * (1.0f / 512.0f);
    return as_type<float>(((e + 120u) << 23) | ((b & 7u) << 20));
}

inline float vis_decode_e2m1(uint n) {
    constexpr float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[n & 15u];
}

inline float vis_gelu(float x) {
    float z = x * 0.7071067811865475f;
    float az = fabs(z);
    float t = 1.0f / (1.0f + 0.3275911f * az);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t) * exp(-az * az);
    float e = (z >= 0.0f) ? y : -y;
    return 0.5f * x * (1.0f + e);
}

kernel void vision_add_pos_f32(
    device float* x [[buffer(0)]],
    device const float* posTable [[buffer(1)]],
    constant int4& dims [[buffer(2)]], // gridH, gridW, peH, peW
    constant int& H [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]])
{
    int gridH = dims.x, gridW = dims.y, peH = dims.z, peW = dims.w;
    int p = int(tg);
    int row = p / gridH;
    int col = p % gridH;
    float srcY = (float(row) + 0.5f) * float(peH) / float(gridW) - 0.5f;
    float srcX = (float(col) + 0.5f) * float(peW) / float(gridH) - 0.5f;
    float fy = floor(srcY);
    float fx = floor(srcX);
    float wy1 = srcY - fy;
    float wy0 = 1.0f - wy1;
    float wx1 = srcX - fx;
    float wx0 = 1.0f - wx1;
    int iy0 = int(fy);
    int ix0 = int(fx);
    device float* dst = x + ulong(p) * ulong(H);
    for (int d = int(tid); d < H; d += int(nthreads)) {
        float acc = 0.0f;
        for (int dy = 0; dy < 2; ++dy) {
            int iy = iy0 + dy;
            if (iy < 0 || iy >= peH) continue;
            float wy = (dy == 0) ? wy0 : wy1;
            for (int dx = 0; dx < 2; ++dx) {
                int ix = ix0 + dx;
                if (ix < 0 || ix >= peW) continue;
                float wx = (dx == 0) ? wx0 : wx1;
                acc = fma(posTable[ulong(iy * peW + ix) * ulong(H) + ulong(d)], wy * wx, acc);
            }
        }
        dst[d] += acc;
    }
}

kernel void vision_rope_2d_f32(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    constant int4& dims [[buffer(2)]], // gridH, gridW, nHeads, headDim
    constant float& theta [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    int gridW = dims.y, nHeads = dims.z, headDim = dims.w;
    int halfHD = headDim >> 1;
    int i = int(tid.x);
    if (i >= halfHD) return;
    int qtrHD = headDim >> 2;
    int p = int(tg.x);
    int h = int(tg.y);
    int gy = p / gridW;
    int gx = p - gy * gridW;
    float pos = (i < qtrHD) ? float(gx + 1) : float(gy + 1);
    int fi = (i < qtrHD) ? i : (i - qtrHD);
    float invF = 1.0f / pow(theta, float(2 * fi) / float(halfHD));
    float angle = pos * invF;
    float c = cos(angle);
    float s = sin(angle);
    ulong base = (ulong(p) * ulong(nHeads) + ulong(h)) * ulong(headDim);
    float q0 = q[base + ulong(i)], q1 = q[base + ulong(i + halfHD)];
    q[base + ulong(i)] = q0 * c - q1 * s;
    q[base + ulong(i + halfHD)] = q1 * c + q0 * s;
    float k0 = k[base + ulong(i)], k1 = k[base + ulong(i + halfHD)];
    k[base + ulong(i)] = k0 * c - k1 * s;
    k[base + ulong(i + halfHD)] = k1 * c + k0 * s;
}

kernel void vision_rmsnorm_unit_f32(
    device float* x [[buffer(0)]],
    constant int& H [[buffer(1)]],
    constant float& eps [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]])
{
    threadgroup float sWarp[8];
    threadgroup float sInv;
    device float* xr = x + ulong(tg) * ulong(H);
    float sum = 0.0f;
    for (int i = int(tid); i < H; i += int(nthreads)) {
        float v = xr[i];
        sum = fma(v, v, sum);
    }
    sum = simd_sum(sum);
    if (simd_lane == 0) sWarp[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        uint nWarps = nthreads >> 5;
        float v = (simd_lane < nWarps) ? sWarp[simd_lane] : 0.0f;
        v = simd_sum(v);
        if (simd_lane == 0) sInv = rsqrt(v / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sInv;
    for (int i = int(tid); i < H; i += int(nthreads)) {
        xr[i] *= inv;
    }
}

kernel void vision_layernorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& H [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]])
{
    threadgroup float sWarp[8];
    threadgroup float sMean;
    threadgroup float sInv;

    device const float* xr = x + ulong(tg) * ulong(H);
    device float* orow = out + ulong(tg) * ulong(H);

    float sum = 0.0f;
    for (int i = int(tid); i < H; i += int(nthreads)) sum += xr[i];
    sum = simd_sum(sum);
    if (simd_lane == 0) sWarp[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        uint nWarps = nthreads >> 5;
        float v = (simd_lane < nWarps) ? sWarp[simd_lane] : 0.0f;
        v = simd_sum(v);
        if (simd_lane == 0) sMean = v / float(H);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sMean;

    float var = 0.0f;
    for (int i = int(tid); i < H; i += int(nthreads)) {
        float d = xr[i] - mean;
        var = fma(d, d, var);
    }
    var = simd_sum(var);
    if (simd_lane == 0) sWarp[simd_id] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        uint nWarps = nthreads >> 5;
        float v = (simd_lane < nWarps) ? sWarp[simd_lane] : 0.0f;
        v = simd_sum(v);
        if (simd_lane == 0) sInv = 1.0f / sqrt(v / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sInv;

    for (int i = int(tid); i < H; i += int(nthreads)) {
        orow[i] = fma((xr[i] - mean) * inv, w[i], b[i]);
    }
}

kernel void vision_add_f32(
    device float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) < n) x[gid] += delta[gid];
}

kernel void vision_merge_2d_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int4& p [[buffer(2)]], // gridH, gridW, ms, H
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]])
{
    int gridW = p.y, ms = p.z, H = p.w;
    int mW = gridW / ms;
    int mergedIdx = int(tg);
    int my = mergedIdx / mW;
    int mx = mergedIdx - my * mW;
    int mergeFactor = ms * ms;
    int mergeDim = mergeFactor * H;
    device float* dst = out + ulong(mergedIdx) * ulong(mergeDim);
    for (int dy = 0; dy < ms; ++dy) {
        for (int dx = 0; dx < ms; ++dx) {
            int sub = dy * ms + dx;
            device const float* src = x + ulong((my * ms + dy) * gridW + (mx * ms + dx)) * ulong(H);
            for (int d = int(tid); d < H; d += int(nthreads)) {
                dst[ulong(d) * ulong(mergeFactor) + ulong(sub)] = src[d];
            }
        }
    }
}

// ---------- Fast simdgroup_half8x8 -> simdgroup_float8x8 MMA GEMMs ----------
// Tile: BM=32, BN=32, BK=32. 128 threads = 4 simdgroups (2x2), each 16x16.

struct VisGemmParams {
    int B;
    int N;
    int K;
    int hasBias;
    int applyGelu;
    float scale2;
};

kernel void vision_bf16_gemm_mma(
    device const float* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VisGemmParams& P [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 32];
    threadgroup float sC[32 * 32];

    int bm = int(tgid.y) * 32;
    int bn = int(tgid.x) * 32;
    int sgY = int(sg >> 1);
    int sgX = int(sg & 1u);

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < P.K; k0 += 32) {
        for (int t = 0; t < 8; ++t) {
            int idx = int(tid) + t * 128;
            int row = idx >> 5;
            int kl = idx & 31;
            int m = bm + row;
            int n = bn + row;
            int k = k0 + kl;
            sA[idx] = (m < P.B && k < P.K) ? half(x[ulong(m) * ulong(P.K) + ulong(k)]) : 0.0h;
            sB[idx] = (n < P.N && k < P.K) ? half(vis_bf16_to_f32(w[ulong(n) * ulong(P.K) + ulong(k)])) : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ki = 0; ki < 4; ++ki) {
            simdgroup_half8x8 mA[2], mB[2];
            for (int i = 0; i < 2; ++i)
                simdgroup_load(mA[i], sA + (sgY * 16 + i * 8) * 32 + ki * 8, 32, ulong2(0, 0), false);
            for (int j = 0; j < 2; ++j)
                simdgroup_load(mB[j], sB + (sgX * 16 + j * 8) * 32 + ki * 8, 32, ulong2(0, 0), true);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            simdgroup_store(acc[i][j], sC + (sgY * 16 + i * 8) * 32 + sgX * 16 + j * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < 8; ++t) {
        int idx = int(tid) + t * 128;
        int ml = idx >> 5;
        int nl = idx & 31;
        int m = bm + ml;
        int n = bn + nl;
        if (m < P.B && n < P.N) {
            float v = sC[idx];
            if (P.hasBias) v += bias[n];
            if (P.applyGelu) v = vis_gelu(v);
            out[ulong(m) * ulong(P.N) + ulong(n)] = v;
        }
    }
}

kernel void vision_mxfp8_gemm_mma(
    device const float* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant VisGemmParams& P [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 32];
    threadgroup float sC[32 * 32];

    int bm = int(tgid.y) * 32;
    int bn = int(tgid.x) * 32;
    int sgY = int(sg >> 1);
    int sgX = int(sg & 1u);
    int nGroups = P.K >> 5;

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int nlB = int(tid >> 2);      // 0..31
    int kl0B = int((tid & 3u) << 3); // 0, 8, 16, 24
    int nB = bn + nlB;

    for (int k0 = 0; k0 < P.K; k0 += 32) {
        int g = k0 >> 5;
        for (int t = 0; t < 8; ++t) {
            int idx = int(tid) + t * 128;
            int ml = idx >> 5;
            int kl = idx & 31;
            int m = bm + ml;
            int k = k0 + kl;
            sA[idx] = (m < P.B && k < P.K) ? half(x[ulong(m) * ulong(P.K) + ulong(k)]) : 0.0h;
        }
        if (nB < P.N) {
            float sc = (g < nGroups) ? vis_decode_ue8m0(scales[ulong(nB) * ulong(nGroups) + ulong(g)]) : 0.0f;
            device const uchar* wp = w + ulong(nB) * ulong(P.K) + ulong(k0 + kl0B);
            for (int j = 0; j < 8; ++j) {
                int k = k0 + kl0B + j;
                sB[nlB * 32 + kl0B + j] = (k < P.K) ? half(vis_decode_fp8_e4m3(wp[j]) * sc) : 0.0h;
            }
        } else {
            for (int j = 0; j < 8; ++j) sB[nlB * 32 + kl0B + j] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ki = 0; ki < 4; ++ki) {
            simdgroup_half8x8 mA[2], mB[2];
            for (int i = 0; i < 2; ++i)
                simdgroup_load(mA[i], sA + (sgY * 16 + i * 8) * 32 + ki * 8, 32, ulong2(0, 0), false);
            for (int j = 0; j < 2; ++j)
                simdgroup_load(mB[j], sB + (sgX * 16 + j * 8) * 32 + ki * 8, 32, ulong2(0, 0), true);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            simdgroup_store(acc[i][j], sC + (sgY * 16 + i * 8) * 32 + sgX * 16 + j * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < 8; ++t) {
        int idx = int(tid) + t * 128;
        int ml = idx >> 5;
        int nl = idx & 31;
        int m = bm + ml;
        int n = bn + nl;
        if (m < P.B && n < P.N) {
            float v = sC[idx];
            if (P.hasBias) v += bias[n];
            if (P.applyGelu) v = vis_gelu(v);
            out[ulong(m) * ulong(P.N) + ulong(n)] = v;
        }
    }
}

kernel void vision_nvfp4_gemm_mma(
    device const float* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant VisGemmParams& P [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 32];
    threadgroup float sC[32 * 32];

    int bm = int(tgid.y) * 32;
    int bn = int(tgid.x) * 32;
    int sgY = int(sg >> 1);
    int sgX = int(sg & 1u);
    int nGroups = P.K >> 4;
    int bpr = P.K >> 1;

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int nlB = int(tid >> 2);
    int kl0B = int((tid & 3u) << 3);
    int nB = bn + nlB;

    for (int k0 = 0; k0 < P.K; k0 += 32) {
        for (int t = 0; t < 8; ++t) {
            int idx = int(tid) + t * 128;
            int ml = idx >> 5;
            int kl = idx & 31;
            int m = bm + ml;
            int k = k0 + kl;
            sA[idx] = (m < P.B && k < P.K) ? half(x[ulong(m) * ulong(P.K) + ulong(k)]) : 0.0h;
        }
        if (nB < P.N) {
            int g = (k0 + kl0B) >> 4;
            float sc = (g < nGroups) ? vis_decode_ue4m3(scales[ulong(nB) * ulong(nGroups) + ulong(g)]) : 0.0f;
            device const uchar* wp = w + ulong(nB) * ulong(bpr) + ulong((k0 + kl0B) >> 1);
            for (int j = 0; j < 4; ++j) {
                int k = k0 + kl0B + j * 2;
                if (k < P.K) {
                    uchar bv = wp[j];
                    sB[nlB * 32 + kl0B + j * 2 + 0] = half(vis_decode_e2m1(bv & 0x0fu) * sc);
                    sB[nlB * 32 + kl0B + j * 2 + 1] = (k + 1 < P.K) ? half(vis_decode_e2m1(bv >> 4) * sc) : 0.0h;
                } else {
                    sB[nlB * 32 + kl0B + j * 2 + 0] = 0.0h;
                    sB[nlB * 32 + kl0B + j * 2 + 1] = 0.0h;
                }
            }
        } else {
            for (int j = 0; j < 8; ++j) sB[nlB * 32 + kl0B + j] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ki = 0; ki < 4; ++ki) {
            simdgroup_half8x8 mA[2], mB[2];
            for (int i = 0; i < 2; ++i)
                simdgroup_load(mA[i], sA + (sgY * 16 + i * 8) * 32 + ki * 8, 32, ulong2(0, 0), false);
            for (int j = 0; j < 2; ++j)
                simdgroup_load(mB[j], sB + (sgX * 16 + j * 8) * 32 + ki * 8, 32, ulong2(0, 0), true);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            simdgroup_store(acc[i][j], sC + (sgY * 16 + i * 8) * 32 + sgX * 16 + j * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < 8; ++t) {
        int idx = int(tid) + t * 128;
        int ml = idx >> 5;
        int nl = idx & 31;
        int m = bm + ml;
        int n = bn + nl;
        if (m < P.B && n < P.N) {
            float v = sC[idx] * P.scale2;
            if (P.hasBias) v += bias[n];
            if (P.applyGelu) v = vis_gelu(v);
            out[ulong(m) * ulong(P.N) + ulong(n)] = v;
        }
    }
}

// ---------- Exact FP32 simdgroup_float8x8 MMA GEMMs (BM=64, BN=64, BK=32, 256 threads = 8 simdgroups, 16 KB TG mem) ----------

kernel void vision_bf16_gemm_mma_f32(
    device const float* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VisGemmParams& P [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sBuf[64 * 64]; // 16 KB: sA[64*32] + sB[64*32], reused as sC[64*64]
    threadgroup float* sA = sBuf;
    threadgroup float* sB = sBuf + 64 * 32;
    threadgroup float* sC = sBuf;

    int bm = int(tgid.y) * 64;
    int bn = int(tgid.x) * 64;
    int sgY = int(sg >> 1);
    int sgX = int(sg & 1u);

    simdgroup_float8x8 acc[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < P.K; k0 += 32) {
        for (int t = 0; t < 8; ++t) {
            int idx = int(tid) + t * 256;
            int row = idx >> 5;
            int kl = idx & 31;
            int m = bm + row;
            int n = bn + row;
            int k = k0 + kl;
            sA[idx] = (m < P.B && k < P.K) ? x[ulong(m) * ulong(P.K) + ulong(k)] : 0.0f;
            sB[idx] = (n < P.N && k < P.K) ? vis_bf16_to_f32(w[ulong(n) * ulong(P.K) + ulong(k)]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ki = 0; ki < 4; ++ki) {
            simdgroup_float8x8 mA[2], mB[4];
            for (int i = 0; i < 2; ++i)
                simdgroup_load(mA[i], sA + (sgY * 16 + i * 8) * 32 + ki * 8, 32, ulong2(0, 0), false);
            for (int j = 0; j < 4; ++j)
                simdgroup_load(mB[j], sB + (sgX * 32 + j * 8) * 32 + ki * 8, 32, ulong2(0, 0), true);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], sC + (sgY * 16 + i * 8) * 64 + sgX * 32 + j * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < 16; ++t) {
        int idx = int(tid) + t * 256;
        int ml = idx >> 6;
        int nl = idx & 63;
        int m = bm + ml;
        int n = bn + nl;
        if (m < P.B && n < P.N) {
            float v = sC[idx];
            if (P.hasBias) v += bias[n];
            if (P.applyGelu) v = vis_gelu(v);
            out[ulong(m) * ulong(P.N) + ulong(n)] = v;
        }
    }
}

kernel void vision_mxfp8_gemm_mma_f32(
    device const float* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant VisGemmParams& P [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sBuf[64 * 64];
    threadgroup float* sA = sBuf;
    threadgroup float* sB = sBuf + 64 * 32;
    threadgroup float* sC = sBuf;

    int bm = int(tgid.y) * 64;
    int bn = int(tgid.x) * 64;
    int sgY = int(sg >> 1);
    int sgX = int(sg & 1u);
    int nGroups = P.K >> 5;

    simdgroup_float8x8 acc[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 256 threads load 64 rows x 32 cols = 2048 elements -> 8 elements (2 uchar4) per thread!
    int nlB = int(tid >> 2);         // 0..63
    int kl0B = int((tid & 3u) << 3); // 0, 8, 16, 24
    int nB = bn + nlB;

    for (int k0 = 0; k0 < P.K; k0 += 32) {
        int g = k0 >> 5;
        for (int t = 0; t < 8; ++t) {
            int idx = int(tid) + t * 256;
            int ml = idx >> 5;
            int kl = idx & 31;
            int m = bm + ml;
            int k = k0 + kl;
            sA[idx] = (m < P.B && k < P.K) ? x[ulong(m) * ulong(P.K) + ulong(k)] : 0.0f;
        }
        if (nB < P.N && g < nGroups && (k0 + kl0B + 7) < P.K) {
            float sc = vis_decode_ue8m0(scales[ulong(nB) * ulong(nGroups) + ulong(g)]);
            device const uchar* wp = w + ulong(nB) * ulong(P.K) + ulong(k0 + kl0B);
            uchar4 v0 = *reinterpret_cast<device const uchar4*>(wp);
            uchar4 v1 = *reinterpret_cast<device const uchar4*>(wp + 4);
            int dst = nlB * 32 + kl0B;
            sB[dst + 0] = vis_decode_fp8_e4m3(v0.x) * sc;
            sB[dst + 1] = vis_decode_fp8_e4m3(v0.y) * sc;
            sB[dst + 2] = vis_decode_fp8_e4m3(v0.z) * sc;
            sB[dst + 3] = vis_decode_fp8_e4m3(v0.w) * sc;
            sB[dst + 4] = vis_decode_fp8_e4m3(v1.x) * sc;
            sB[dst + 5] = vis_decode_fp8_e4m3(v1.y) * sc;
            sB[dst + 6] = vis_decode_fp8_e4m3(v1.z) * sc;
            sB[dst + 7] = vis_decode_fp8_e4m3(v1.w) * sc;
        } else if (nB < P.N && g < nGroups) {
            float sc = vis_decode_ue8m0(scales[ulong(nB) * ulong(nGroups) + ulong(g)]);
            device const uchar* wp = w + ulong(nB) * ulong(P.K) + ulong(k0 + kl0B);
            for (int j = 0; j < 8; ++j) {
                int k = k0 + kl0B + j;
                sB[nlB * 32 + kl0B + j] = (k < P.K) ? vis_decode_fp8_e4m3(wp[j]) * sc : 0.0f;
            }
        } else {
            int dst = nlB * 32 + kl0B;
            for (int j = 0; j < 8; ++j) sB[dst + j] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ki = 0; ki < 4; ++ki) {
            simdgroup_float8x8 mA[2], mB[4];
            for (int i = 0; i < 2; ++i)
                simdgroup_load(mA[i], sA + (sgY * 16 + i * 8) * 32 + ki * 8, 32, ulong2(0, 0), false);
            for (int j = 0; j < 4; ++j)
                simdgroup_load(mB[j], sB + (sgX * 32 + j * 8) * 32 + ki * 8, 32, ulong2(0, 0), true);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], sC + (sgY * 16 + i * 8) * 64 + sgX * 32 + j * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < 16; ++t) {
        int idx = int(tid) + t * 256;
        int ml = idx >> 6;
        int nl = idx & 63;
        int m = bm + ml;
        int n = bn + nl;
        if (m < P.B && n < P.N) {
            float v = sC[idx];
            if (P.hasBias) v += bias[n];
            if (P.applyGelu) v = vis_gelu(v);
            out[ulong(m) * ulong(P.N) + ulong(n)] = v;
        }
    }
}

kernel void vision_nvfp4_gemm_mma_f32(
    device const float* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant VisGemmParams& P [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sBuf[64 * 64];
    threadgroup float* sA = sBuf;
    threadgroup float* sB = sBuf + 64 * 32;
    threadgroup float* sC = sBuf;

    int bm = int(tgid.y) * 64;
    int bn = int(tgid.x) * 64;
    int sgY = int(sg >> 1);
    int sgX = int(sg & 1u);
    int nGroups = P.K >> 4;
    int bpr = P.K >> 1;

    simdgroup_float8x8 acc[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int nlB = int(tid >> 2);
    int kl0B = int((tid & 3u) << 3);
    int nB = bn + nlB;

    for (int k0 = 0; k0 < P.K; k0 += 32) {
        for (int t = 0; t < 8; ++t) {
            int idx = int(tid) + t * 256;
            int ml = idx >> 5;
            int kl = idx & 31;
            int m = bm + ml;
            int k = k0 + kl;
            sA[idx] = (m < P.B && k < P.K) ? x[ulong(m) * ulong(P.K) + ulong(k)] : 0.0f;
        }
        int g = (k0 + kl0B) >> 4;
        if (nB < P.N && g < nGroups && (k0 + kl0B + 7) < P.K) {
            float sc = vis_decode_ue4m3(scales[ulong(nB) * ulong(nGroups) + ulong(g)]) * P.scale2;
            device const uchar* wp = w + ulong(nB) * ulong(bpr) + ulong((k0 + kl0B) >> 1);
            uchar4 bv = *reinterpret_cast<device const uchar4*>(wp);
            int dst = nlB * 32 + kl0B;
            sB[dst + 0] = vis_decode_e2m1(bv.x & 0x0fu) * sc;
            sB[dst + 1] = vis_decode_e2m1(bv.x >> 4) * sc;
            sB[dst + 2] = vis_decode_e2m1(bv.y & 0x0fu) * sc;
            sB[dst + 3] = vis_decode_e2m1(bv.y >> 4) * sc;
            sB[dst + 4] = vis_decode_e2m1(bv.z & 0x0fu) * sc;
            sB[dst + 5] = vis_decode_e2m1(bv.z >> 4) * sc;
            sB[dst + 6] = vis_decode_e2m1(bv.w & 0x0fu) * sc;
            sB[dst + 7] = vis_decode_e2m1(bv.w >> 4) * sc;
        } else if (nB < P.N && g < nGroups) {
            float sc = vis_decode_ue4m3(scales[ulong(nB) * ulong(nGroups) + ulong(g)]) * P.scale2;
            device const uchar* wp = w + ulong(nB) * ulong(bpr) + ulong((k0 + kl0B) >> 1);
            for (int j = 0; j < 4; ++j) {
                int k = k0 + kl0B + j * 2;
                int dst = nlB * 32 + kl0B + j * 2;
                if (k < P.K) {
                    uchar bv = wp[j];
                    sB[dst + 0] = vis_decode_e2m1(bv & 0x0fu) * sc;
                    sB[dst + 1] = (k + 1 < P.K) ? vis_decode_e2m1(bv >> 4) * sc : 0.0f;
                } else {
                    sB[dst + 0] = 0.0f;
                    sB[dst + 1] = 0.0f;
                }
            }
        } else {
            int dst = nlB * 32 + kl0B;
            for (int j = 0; j < 8; ++j) sB[dst + j] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ki = 0; ki < 4; ++ki) {
            simdgroup_float8x8 mA[2], mB[4];
            for (int i = 0; i < 2; ++i)
                simdgroup_load(mA[i], sA + (sgY * 16 + i * 8) * 32 + ki * 8, 32, ulong2(0, 0), false);
            for (int j = 0; j < 4; ++j)
                simdgroup_load(mB[j], sB + (sgX * 32 + j * 8) * 32 + ki * 8, 32, ulong2(0, 0), true);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], sC + (sgY * 16 + i * 8) * 64 + sgX * 32 + j * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < 16; ++t) {
        int idx = int(tid) + t * 256;
        int ml = idx >> 6;
        int nl = idx & 63;
        int m = bm + ml;
        int n = bn + nl;
        if (m < P.B && n < P.N) {
            float v = sC[idx];
            if (P.hasBias) v += bias[n];
            if (P.applyGelu) v = vis_gelu(v);
            out[ulong(m) * ulong(P.N) + ulong(n)] = v;
        }
    }
}

// ---------- Exact FP32 tiled fallback GEMMs (BM=32, BN=32, BK=32, 256 threads, 2x2 micro-tile) ----------

kernel void vision_bf16_gemm_f32(
    device const float* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VisGemmParams& P [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float sA[32 * 33];
    threadgroup float sB[32 * 33];
    int bm = int(tgid.y) * 32;
    int bn = int(tgid.x) * 32;
    int ty = int(tid >> 4); // 0..15
    int tx = int(tid & 15u); // 0..15
    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    for (int k0 = 0; k0 < P.K; k0 += 32) {
        for (int t = 0; t < 4; ++t) {
            int idx = int(tid) + t * 256;
            int row = idx >> 5;
            int kl = idx & 31;
            int m = bm + row;
            int n = bn + row;
            int k = k0 + kl;
            sA[kl * 33 + row] = (m < P.B && k < P.K) ? x[ulong(m) * ulong(P.K) + ulong(k)] : 0.0f;
            sB[kl * 33 + row] = (n < P.N && k < P.K) ? vis_bf16_to_f32(w[ulong(n) * ulong(P.K) + ulong(k)]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kl = 0; kl < 32; ++kl) {
            float a0 = sA[kl * 33 + ty * 2 + 0];
            float a1 = sA[kl * 33 + ty * 2 + 1];
            float b0 = sB[kl * 33 + tx * 2 + 0];
            float b1 = sB[kl * 33 + tx * 2 + 1];
            acc[0][0] = fma(a0, b0, acc[0][0]);
            acc[0][1] = fma(a0, b1, acc[0][1]);
            acc[1][0] = fma(a1, b0, acc[1][0]);
            acc[1][1] = fma(a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 2; ++i) {
        int m = bm + ty * 2 + i;
        if (m >= P.B) continue;
        for (int j = 0; j < 2; ++j) {
            int n = bn + tx * 2 + j;
            if (n >= P.N) continue;
            float v = acc[i][j];
            if (P.hasBias) v += bias[n];
            if (P.applyGelu) v = vis_gelu(v);
            out[ulong(m) * ulong(P.N) + ulong(n)] = v;
        }
    }
}

kernel void vision_mxfp8_gemm_f32(
    device const float* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant VisGemmParams& P [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float sA[32 * 33];
    threadgroup float sB[32 * 33];
    int bm = int(tgid.y) * 32;
    int bn = int(tgid.x) * 32;
    int ty = int(tid >> 4);
    int tx = int(tid & 15u);
    int nGroups = P.K >> 5;
    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    for (int k0 = 0; k0 < P.K; k0 += 32) {
        int g = k0 >> 5;
        for (int t = 0; t < 4; ++t) {
            int idx = int(tid) + t * 256;
            int row = idx >> 5;
            int kl = idx & 31;
            int m = bm + row;
            int n = bn + row;
            int k = k0 + kl;
            sA[kl * 33 + row] = (m < P.B && k < P.K) ? x[ulong(m) * ulong(P.K) + ulong(k)] : 0.0f;
            float wv = 0.0f;
            if (n < P.N && k < P.K && g < nGroups) {
                float sc = vis_decode_ue8m0(scales[ulong(n) * ulong(nGroups) + ulong(g)]);
                wv = vis_decode_fp8_e4m3(w[ulong(n) * ulong(P.K) + ulong(k)]) * sc;
            }
            sB[kl * 33 + row] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kl = 0; kl < 32; ++kl) {
            float a0 = sA[kl * 33 + ty * 2 + 0];
            float a1 = sA[kl * 33 + ty * 2 + 1];
            float b0 = sB[kl * 33 + tx * 2 + 0];
            float b1 = sB[kl * 33 + tx * 2 + 1];
            acc[0][0] = fma(a0, b0, acc[0][0]);
            acc[0][1] = fma(a0, b1, acc[0][1]);
            acc[1][0] = fma(a1, b0, acc[1][0]);
            acc[1][1] = fma(a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 2; ++i) {
        int m = bm + ty * 2 + i;
        if (m >= P.B) continue;
        for (int j = 0; j < 2; ++j) {
            int n = bn + tx * 2 + j;
            if (n >= P.N) continue;
            float v = acc[i][j];
            if (P.hasBias) v += bias[n];
            if (P.applyGelu) v = vis_gelu(v);
            out[ulong(m) * ulong(P.N) + ulong(n)] = v;
        }
    }
}

kernel void vision_nvfp4_gemm_f32(
    device const float* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant VisGemmParams& P [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float sA[32 * 33];
    threadgroup float sB[32 * 33];
    int bm = int(tgid.y) * 32;
    int bn = int(tgid.x) * 32;
    int ty = int(tid >> 4);
    int tx = int(tid & 15u);
    int nGroups = P.K >> 4;
    int bpr = P.K >> 1;
    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    for (int k0 = 0; k0 < P.K; k0 += 32) {
        for (int t = 0; t < 4; ++t) {
            int idx = int(tid) + t * 256;
            int row = idx >> 5;
            int kl = idx & 31;
            int m = bm + row;
            int n = bn + row;
            int k = k0 + kl;
            sA[kl * 33 + row] = (m < P.B && k < P.K) ? x[ulong(m) * ulong(P.K) + ulong(k)] : 0.0f;
            float wv = 0.0f;
            if (n < P.N && k < P.K) {
                int g = k >> 4;
                if (g < nGroups) {
                    float sc = vis_decode_ue4m3(scales[ulong(n) * ulong(nGroups) + ulong(g)]) * P.scale2;
                    uchar bv = w[ulong(n) * ulong(bpr) + ulong(k >> 1)];
                    uint nib = (k & 1) ? (bv >> 4) : (bv & 0x0fu);
                    wv = vis_decode_e2m1(nib) * sc;
                }
            }
            sB[kl * 33 + row] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kl = 0; kl < 32; ++kl) {
            float a0 = sA[kl * 33 + ty * 2 + 0];
            float a1 = sA[kl * 33 + ty * 2 + 1];
            float b0 = sB[kl * 33 + tx * 2 + 0];
            float b1 = sB[kl * 33 + tx * 2 + 1];
            acc[0][0] = fma(a0, b0, acc[0][0]);
            acc[0][1] = fma(a0, b1, acc[0][1]);
            acc[1][0] = fma(a1, b0, acc[1][0]);
            acc[1][1] = fma(a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 2; ++i) {
        int m = bm + ty * 2 + i;
        if (m >= P.B) continue;
        for (int j = 0; j < 2; ++j) {
            int n = bn + tx * 2 + j;
            if (n >= P.N) continue;
            float v = acc[i][j];
            if (P.hasBias) v += bias[n];
            if (P.applyGelu) v = vis_gelu(v);
            out[ulong(m) * ulong(P.N) + ulong(n)] = v;
        }
    }
}

// ---------- Online-softmax Multi-Head Attention ----------

struct VisMHAParams {
    int nP;
    int nHeads;
    int headDim;
    int BC;
    float scale;
};

kernel void vision_mha_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VisMHAParams& P [[buffer(4)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int BC = P.BC;
    int headDim = P.headDim;
    int H = P.nHeads * headDim;
    int h = int(tgid.y);
    int hOff = h * headDim;
    int qIdx = int(tgid.x) * 4 + int(warp);
    bool validQ = (qIdx < P.nP);

    threadgroup float* sK = smem;
    threadgroup float* sV = sK + BC * headDim;
    threadgroup float* sQ = sV + BC * headDim;
    threadgroup float* sO = sQ + 4 * headDim;

    if (validQ) {
        device const float* qp = q + ulong(qIdx) * ulong(H) + ulong(hOff);
        threadgroup float* sq = sQ + int(warp) * headDim;
        threadgroup float* so = sO + int(warp) * headDim;
        for (int d = int(lane); d < headDim; d += 32) {
            sq[d] = qp[d];
            so[d] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = -1e30f;
    float l = 0.0f;

    for (int j0 = 0; j0 < P.nP; j0 += BC) {
        int kCount = min(BC, P.nP - j0);
        int totalKV = kCount * headDim;
        for (int idx = int(tid); idx < totalKV; idx += 128) {
            int bc = idx / headDim;
            int d = idx - bc * headDim;
            ulong gOff = ulong(j0 + bc) * ulong(H) + ulong(hOff + d);
            sK[idx] = k[gOff];
            sV[idx] = v[gOff];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (validQ) {
            threadgroup float* sq = sQ + int(warp) * headDim;
            threadgroup float* so = sO + int(warp) * headDim;
            float myScore = -1e30f;
            float tileMax = -1e30f;
            for (int bc = 0; bc < kCount; ++bc) {
                threadgroup const float* sk = sK + bc * headDim;
                float dot = 0.0f;
                for (int dBase = 0; dBase < headDim; dBase += 32) {
                    int d = dBase + int(lane);
                    float prod = (d < headDim) ? sq[d] * sk[d] : 0.0f;
                    dot += simd_sum(prod);
                }
                float sc = dot * P.scale;
                if (int(lane) == bc) myScore = sc;
                tileMax = max(tileMax, sc);
            }
            float mNew = (j0 == 0) ? tileMax : max(m, tileMax);
            float alpha = (j0 == 0) ? 0.0f : exp(m - mNew);
            float myP = (int(lane) < kCount) ? exp(myScore - mNew) : 0.0f;
            float tileSum = simd_sum(myP);
            l = l * alpha + tileSum;
            m = mNew;

            for (int dBase = 0; dBase < headDim; dBase += 32) {
                int d = dBase + int(lane);
                float ov = (d < headDim) ? so[d] * alpha : 0.0f;
                for (int bc = 0; bc < kCount; ++bc) {
                    float p = simd_shuffle(myP, ushort(bc));
                    if (d < headDim) ov = fma(p, sV[bc * headDim + d], ov);
                }
                if (d < headDim) so[d] = ov;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (validQ) {
        float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
        threadgroup float* so = sO + int(warp) * headDim;
        device float* op = out + ulong(qIdx) * ulong(H) + ulong(hOff);
        for (int d = int(lane); d < headDim; d += 32) {
            op[d] = so[d] * invL;
        }
    }
}
