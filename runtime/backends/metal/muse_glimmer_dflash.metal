#include <metal_stdlib>
using namespace metal;

inline float df_e2m1(uint n) {
    uint sign = (n & 8u) << 28;
    uint e = (n >> 1) & 3u;
    uint m = n & 1u;
    uint bits = (e == 0u) ? (m * 0x3f000000u) : (((e + 126u) << 23) | (m << 22));
    return as_type<float>(bits | sign);
}

inline float df_ue4m3(uchar b) {
    uint u = uint(b) & 127u;
    if (u == 0u || u >= 127u) return 0.0f;
    uint e = u >> 3;
    uint m = u & 7u;
    if (e == 0u) return float(m) * exp2(-9.0f);
    return (1.0f + float(m) * 0.125f) * exp2(float(e) - 7.0f);
}

inline float df_bf16(ushort u) {
    return as_type<float>(uint(u) << 16);
}

// BF16 [rows, cols] x FP32 [batch, cols] -> FP32 [batch, rows].
// 4 simdgroups/TG (128 threads), 1 simdgroup per output row.
kernel void dflash_metal_bf16_gemm_f32(
    device const ushort* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r = tg.x * 4u + sg;
    if (r >= rows || batch == 0u) return;
    uint nb = min(batch, 16u);
    device const ushort* wRow = w + ulong(r) * cols;

    float acc[16];
    for (uint b = 0u; b < 16u; b++) acc[b] = 0.0f;

    if ((cols & 3u) == 0u) {
        uint n4 = cols >> 2;
        device const ushort4* w4 = reinterpret_cast<device const ushort4*>(wRow);
        for (uint c4 = lane; c4 < n4; c4 += 32u) {
            ushort4 q = w4[c4];
            float w0 = df_bf16(q.x), w1 = df_bf16(q.y), w2 = df_bf16(q.z), w3 = df_bf16(q.w);
            uint base = c4 << 2;
            for (uint b = 0u; b < nb; b++) {
                float4 xv = *reinterpret_cast<device const float4*>(x + ulong(b) * cols + base);
                acc[b] = fma(w0, xv.x, fma(w1, xv.y, fma(w2, xv.z, fma(w3, xv.w, acc[b]))));
            }
        }
    } else {
        for (uint c = lane; c < cols; c += 32u) {
            float wv = df_bf16(wRow[c]);
            for (uint b = 0u; b < nb; b++) acc[b] = fma(wv, x[ulong(b) * cols + c], acc[b]);
        }
    }
    for (uint b = 0u; b < nb; b++) {
        float s = simd_sum(acc[b]);
        if (lane == 0u) y[ulong(b) * rows + r] = s;
    }
}

// NVFP4 [rows, cols] x FP32 [batch, cols] -> FP32 [batch, rows].
// 4 simdgroups/TG (128 threads), 1 simdgroup per output row.
kernel void dflash_metal_nvfp4_gemm_f32(
    device const uchar* codes [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    constant float& scale2 [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    constant uint& batch [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r = tg.x * 4u + sg;
    if (r >= rows || batch == 0u) return;
    uint nb = min(batch, 16u);
    uint rowBytes = (cols + 1u) >> 1;
    uint nGroups = (cols + 15u) >> 4;
    device const uchar* cRow = codes + ulong(r) * rowBytes;
    device const uchar* sRow = scales + ulong(r) * nGroups;

    float acc[16];
    for (uint b = 0u; b < 16u; b++) acc[b] = 0.0f;

    if ((cols & 15u) == 0u) {
        uint fullGroups = cols >> 4;
        device const uint2* c8 = reinterpret_cast<device const uint2*>(cRow);
        for (uint g = lane; g < fullGroups; g += 32u) {
            float sc = df_ue4m3(sRow[g]);
            if (sc == 0.0f) continue;
            uint2 p = c8[g];
            uint base = g << 4;
            float e0  = df_e2m1((p.x) & 0xfu);
            float e1  = df_e2m1((p.x >> 4) & 0xfu);
            float e2  = df_e2m1((p.x >> 8) & 0xfu);
            float e3  = df_e2m1((p.x >> 12) & 0xfu);
            float e4  = df_e2m1((p.x >> 16) & 0xfu);
            float e5  = df_e2m1((p.x >> 20) & 0xfu);
            float e6  = df_e2m1((p.x >> 24) & 0xfu);
            float e7  = df_e2m1((p.x >> 28) & 0xfu);
            float e8  = df_e2m1((p.y) & 0xfu);
            float e9  = df_e2m1((p.y >> 4) & 0xfu);
            float e10 = df_e2m1((p.y >> 8) & 0xfu);
            float e11 = df_e2m1((p.y >> 12) & 0xfu);
            float e12 = df_e2m1((p.y >> 16) & 0xfu);
            float e13 = df_e2m1((p.y >> 20) & 0xfu);
            float e14 = df_e2m1((p.y >> 24) & 0xfu);
            float e15 = df_e2m1((p.y >> 28) & 0xfu);
            for (uint b = 0u; b < nb; b++) {
                device const float4* xb4 = reinterpret_cast<device const float4*>(x + ulong(b) * cols + base);
                float4 v0 = xb4[0], v1 = xb4[1], v2 = xb4[2], v3 = xb4[3];
                float gs = fma(e0, v0.x, fma(e1, v0.y, fma(e2, v0.z, e3 * v0.w)));
                gs = fma(e4, v1.x, fma(e5, v1.y, fma(e6, v1.z, fma(e7, v1.w, gs))));
                gs = fma(e8, v2.x, fma(e9, v2.y, fma(e10, v2.z, fma(e11, v2.w, gs))));
                gs = fma(e12, v3.x, fma(e13, v3.y, fma(e14, v3.z, fma(e15, v3.w, gs))));
                acc[b] = fma(gs, sc, acc[b]);
            }
        }
    } else {
        for (uint c = lane; c < cols; c += 32u) {
            uchar bv = cRow[c >> 1];
            uint nib = (c & 1u) ? (bv >> 4) : (bv & 0xfu);
            float wv = df_e2m1(nib) * df_ue4m3(sRow[c >> 4]);
            for (uint b = 0u; b < nb; b++) acc[b] = fma(wv, x[ulong(b) * cols + c], acc[b]);
        }
    }

    for (uint b = 0u; b < nb; b++) {
        float s = simd_sum(acc[b]);
        if (lane == 0u) y[ulong(b) * rows + r] = s * scale2;
    }
}

kernel void dflash_metal_rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid3.x;
    uint row = tg.x;
    if (row >= batch) return;
    threadgroup float sums[8];
    device const float* xb = x + ulong(row) * n;
    device float* yb = y + ulong(row) * n;
    float z = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float v = xb[i];
        z = fma(v, v, z);
    }
    z = simd_sum(z);
    if (lane == 0u) sums[sg] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = lane < 8u ? sums[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) sums[0] = rsqrt(v / float(n) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sums[0];
    for (uint i = tid; i < n; i += 256u) yb[i] = xb[i] * inv * w[i];
}

kernel void dflash_metal_dynamic_conv_f32(
    device const float* x [[buffer(0)]],
    device const float* base [[buffer(1)]],
    device const float* delta [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& h [[buffer(5)]],
    constant uint& groupSize [[buffer(6)]],
    constant uint& k [[buffer(7)]],
    constant uint& side [[buffer(8)]],
    uint i [[thread_position_in_grid]])
{
    uint total = batch * h;
    if (i >= total) return;
    uint pos = i / h;
    uint ch = i % h;
    uint nGroups = h / groupSize;
    uint dStride = 2u * k * nGroups;
    uint grp = ch / groupSize;
    float acc = 0.0f;
    for (uint lag = 0u; lag < k && lag <= pos; lag++) {
        uint tap = side * k + lag;
        float coeff = base[ulong(tap) * h + ch] + delta[ulong(pos) * dStride + tap * nGroups + grp];
        acc = fma(x[ulong(pos - lag) * h + ch], coeff, acc);
    }
    out[i] = acc;
}

kernel void dflash_metal_res_add_f32(
    device float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) x[i] += y[i];
}

kernel void dflash_metal_swiglu_f32(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) {
        float g = gate[i];
        gate[i] = (g / (1.0f + exp(-g))) * up[i];
    }
}

kernel void dflash_metal_copy_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) dst[i] = src[i];
}

// Non-causal GQA matching draftLayer.attentionRows (with qNorm/kNorm + split-half RoPE).
// grid = (nQ, batch, 1), threadsPerThreadgroup = (128, 1, 1).
kernel void dflash_metal_noncausal_gqa_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* qNorm [[buffer(3)]],
    device const float* kNorm [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint& nQ [[buffer(6)]],
    constant uint& nKV [[buffer(7)]],
    constant uint& headDim [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    constant float& ropeTheta [[buffer(10)]],
    constant uint& batch [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    uint tid = tid3.x;
    uint head = tg.x;
    uint qRow = tg.y;
    if (head >= nQ || qRow >= batch || batch == 0u || batch > 16u || headDim > 256u) return;

    uint group = nQ / nKV;
    uint kvHead = head / group;
    uint halfDim = headDim >> 1;
    float scale = rsqrt(float(headDim));

    threadgroup float smQ[256];
    threadgroup float smK[256];
    threadgroup float smRed[128];
    threadgroup float smScore[17];
    threadgroup float smInvSum;

    device const float* qSrc = q + (ulong(qRow) * nQ + head) * headDim;
    float qSq = 0.0f;
    for (uint i = tid; i < headDim; i += 128u) {
        float val = qSrc[i];
        qSq = fma(val, val, qSq);
    }
    smRed[tid] = qSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (tid < s) smRed[tid] += smRed[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float qInv = rsqrt(smRed[0] / float(headDim) + eps);
    for (uint i = tid; i < headDim; i += 128u) smQ[i] = qSrc[i] * qInv * qNorm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < halfDim; i += 128u) {
        float ang = float(qRow + 1u) * pow(ropeTheta, -float(i) / float(halfDim));
        float cs = cos(ang), sn = sin(ang);
        float u = smQ[i], w = smQ[i + halfDim];
        smQ[i] = cs * u - sn * w;
        smQ[i + halfDim] = sn * u + cs * w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nKeys = batch + 1u;
    for (uint kr = 0u; kr < nKeys; kr++) {
        device const float* kSrc = k + (ulong(kr) * nKV + kvHead) * headDim;
        float kSq = 0.0f;
        for (uint i = tid; i < headDim; i += 128u) {
            float val = kSrc[i];
            kSq = fma(val, val, kSq);
        }
        smRed[tid] = kSq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64u; s > 0u; s >>= 1) {
            if (tid < s) smRed[tid] += smRed[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float kInv = rsqrt(smRed[0] / float(headDim) + eps);
        for (uint i = tid; i < headDim; i += 128u) smK[i] = kSrc[i] * kInv * kNorm[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot = 0.0f;
        for (uint i = tid; i < halfDim; i += 128u) {
            float ang = float(kr) * pow(ropeTheta, -float(i) / float(halfDim));
            float cs = cos(ang), sn = sin(ang);
            float u = smK[i], w = smK[i + halfDim];
            float r0 = cs * u - sn * w;
            float r1 = sn * u + cs * w;
            dot = fma(smQ[i], r0, fma(smQ[i + halfDim], r1, dot));
        }
        smRed[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64u; s > 0u; s >>= 1) {
            if (tid < s) smRed[tid] += smRed[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) smScore[kr] = smRed[0] * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float mx = smScore[0];
        for (uint kr = 1u; kr < nKeys; kr++) if (smScore[kr] > mx) mx = smScore[kr];
        float denom = 0.0f;
        for (uint kr = 0u; kr < nKeys; kr++) {
            float e = exp(smScore[kr] - mx);
            smScore[kr] = e;
            denom += e;
        }
        smInvSum = 1.0f / denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = out + (ulong(qRow) * nQ + head) * headDim;
    for (uint d = tid; d < headDim; d += 128u) {
        float acc = 0.0f;
        for (uint kr = 0u; kr < nKeys; kr++) {
            acc = fma(smScore[kr] * smInvSum, v[(ulong(kr) * nKV + kvHead) * headDim + d], acc);
        }
        dst[d] = acc;
    }
}

inline void df_topk_insert_tg(threadgroup float* vals, threadgroup int* ids, uint k, float v, int id) {
    float lastV = vals[k - 1u];
    int lastID = ids[k - 1u];
    if (v < lastV || (v == lastV && id >= lastID)) return;
    int pos = int(k) - 1;
    while (pos > 0) {
        float pv = vals[pos - 1];
        int pi = ids[pos - 1];
        if (v > pv || (v == pv && id < pi)) {
            vals[pos] = pv;
            ids[pos] = pi;
            pos--;
        } else {
            break;
        }
    }
    vals[pos] = v;
    ids[pos] = id;
}

inline void df_topk_insert_priv(thread float* vals, thread int* ids, uint k, float v, int id) {
    float lastV = vals[k - 1u];
    int lastID = ids[k - 1u];
    if (v < lastV || (v == lastV && id >= lastID)) return;
    int pos = int(k) - 1;
    while (pos > 0) {
        float pv = vals[pos - 1];
        int pi = ids[pos - 1];
        if (v > pv || (v == pv && id < pi)) {
            vals[pos] = pv;
            ids[pos] = pi;
            pos--;
        } else {
            break;
        }
    }
    vals[pos] = v;
    ids[pos] = id;
}

// Single-pass batched NVFP4 LM-head top-K stage 1.
// Reads each vocab row ONCE across all batch <= 15 rows.
// grid = (numBlocks, 1, 1), threadsPerThreadgroup = (128, 1, 1) (4 simdgroups).
kernel void dflash_metal_lmhead_topk_s1(
    device const uchar* codes [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    constant float& scale2 [[buffer(2)]],
    device const float* h [[buffer(3)]],
    device float* outVals [[buffer(4)]],
    device int* outIDs [[buffer(5)]],
    constant uint& vocab [[buffer(6)]],
    constant uint& hidden [[buffer(7)]],
    constant uint& batch [[buffer(8)]],
    constant uint& k [[buffer(9)]],
    constant uint& numBlocks [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tid3.x;
    uint nb = min(batch, 15u);
    uint kk = min(k, 16u);
    if (nb == 0u || kk == 0u) return;

    uint stride = numBlocks * 4u;
    uint rowStart = tg.x * 4u + sg;
    uint rowBytes = (hidden + 1u) >> 1;
    uint nGroups = (hidden + 15u) >> 4;
    bool aligned = (hidden & 15u) == 0u;
    float negInf = -3.402823466e+38f;

    threadgroup float smV[4][15][16];
    threadgroup int smI[4][15][16];
    if (lane == 0u) {
        for (uint b = 0u; b < nb; b++) {
            for (uint j = 0u; j < kk; j++) {
                smV[sg][b][j] = negInf;
                smI[sg][b][j] = 0x7fffffff;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (nb <= 7u) {
        for (uint r = rowStart; r < vocab; r += stride) {
            device const uchar* cRow = codes + ulong(r) * rowBytes;
            device const uchar* sRow = scales + ulong(r) * nGroups;
            float acc[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (aligned) {
                uint fullGroups = hidden >> 4;
                device const uint2* c8 = reinterpret_cast<device const uint2*>(cRow);
                for (uint g = lane; g < fullGroups; g += 32u) {
                    float sc = df_ue4m3(sRow[g]);
                    if (sc == 0.0f) continue;
                    uint2 p = c8[g];
                    uint base = g << 4;
                    float e0  = df_e2m1((p.x) & 0xfu),        e1  = df_e2m1((p.x >> 4) & 0xfu);
                    float e2  = df_e2m1((p.x >> 8) & 0xfu),   e3  = df_e2m1((p.x >> 12) & 0xfu);
                    float e4  = df_e2m1((p.x >> 16) & 0xfu),  e5  = df_e2m1((p.x >> 20) & 0xfu);
                    float e6  = df_e2m1((p.x >> 24) & 0xfu),  e7  = df_e2m1((p.x >> 28) & 0xfu);
                    float e8  = df_e2m1((p.y) & 0xfu),        e9  = df_e2m1((p.y >> 4) & 0xfu);
                    float e10 = df_e2m1((p.y >> 8) & 0xfu),   e11 = df_e2m1((p.y >> 12) & 0xfu);
                    float e12 = df_e2m1((p.y >> 16) & 0xfu),  e13 = df_e2m1((p.y >> 20) & 0xfu);
                    float e14 = df_e2m1((p.y >> 24) & 0xfu),  e15 = df_e2m1((p.y >> 28) & 0xfu);
                    for (uint b = 0u; b < 7u; b++) {
                        if (b < nb) {
                            device const float4* hb4 = reinterpret_cast<device const float4*>(h + ulong(b) * hidden + base);
                            float4 v0 = hb4[0], v1 = hb4[1], v2 = hb4[2], v3 = hb4[3];
                            float gs = fma(e0, v0.x, fma(e1, v0.y, fma(e2, v0.z, e3 * v0.w)));
                            gs = fma(e4, v1.x, fma(e5, v1.y, fma(e6, v1.z, fma(e7, v1.w, gs))));
                            gs = fma(e8, v2.x, fma(e9, v2.y, fma(e10, v2.z, fma(e11, v2.w, gs))));
                            gs = fma(e12, v3.x, fma(e13, v3.y, fma(e14, v3.z, fma(e15, v3.w, gs))));
                            acc[b] = fma(gs, sc, acc[b]);
                        }
                    }
                }
            } else {
                for (uint c = lane; c < hidden; c += 32u) {
                    uchar bv = cRow[c >> 1];
                    uint nib = (c & 1u) ? (bv >> 4) : (bv & 0xfu);
                    float wv = df_e2m1(nib) * df_ue4m3(sRow[c >> 4]);
                    for (uint b = 0u; b < 7u; b++) {
                        if (b < nb) acc[b] = fma(wv, h[ulong(b) * hidden + c], acc[b]);
                    }
                }
            }
            for (uint b = 0u; b < 7u; b++) {
                if (b < nb) {
                    float logit = simd_sum(acc[b]) * scale2;
                    if (lane == 0u) df_topk_insert_tg(smV[sg][b], smI[sg][b], kk, logit, int(r));
                }
            }
        }
    } else {
    for (uint r = rowStart; r < vocab; r += stride) {
        device const uchar* cRow = codes + ulong(r) * rowBytes;
        device const uchar* sRow = scales + ulong(r) * nGroups;
        float acc[15];
        for (uint b = 0u; b < 15u; b++) acc[b] = 0.0f;

        if (aligned) {
            uint fullGroups = hidden >> 4;
            device const uint2* c8 = reinterpret_cast<device const uint2*>(cRow);
            for (uint g = lane; g < fullGroups; g += 32u) {
                float sc = df_ue4m3(sRow[g]);
                if (sc == 0.0f) continue;
                uint2 p = c8[g];
                uint base = g << 4;
                float e0  = df_e2m1((p.x) & 0xfu);
                float e1  = df_e2m1((p.x >> 4) & 0xfu);
                float e2  = df_e2m1((p.x >> 8) & 0xfu);
                float e3  = df_e2m1((p.x >> 12) & 0xfu);
                float e4  = df_e2m1((p.x >> 16) & 0xfu);
                float e5  = df_e2m1((p.x >> 20) & 0xfu);
                float e6  = df_e2m1((p.x >> 24) & 0xfu);
                float e7  = df_e2m1((p.x >> 28) & 0xfu);
                float e8  = df_e2m1((p.y) & 0xfu);
                float e9  = df_e2m1((p.y >> 4) & 0xfu);
                float e10 = df_e2m1((p.y >> 8) & 0xfu);
                float e11 = df_e2m1((p.y >> 12) & 0xfu);
                float e12 = df_e2m1((p.y >> 16) & 0xfu);
                float e13 = df_e2m1((p.y >> 20) & 0xfu);
                float e14 = df_e2m1((p.y >> 24) & 0xfu);
                float e15 = df_e2m1((p.y >> 28) & 0xfu);
                for (uint b = 0u; b < nb; b++) {
                    device const float4* hb4 = reinterpret_cast<device const float4*>(h + ulong(b) * hidden + base);
                    float4 v0 = hb4[0], v1 = hb4[1], v2 = hb4[2], v3 = hb4[3];
                    float gs = fma(e0, v0.x, fma(e1, v0.y, fma(e2, v0.z, e3 * v0.w)));
                    gs = fma(e4, v1.x, fma(e5, v1.y, fma(e6, v1.z, fma(e7, v1.w, gs))));
                    gs = fma(e8, v2.x, fma(e9, v2.y, fma(e10, v2.z, fma(e11, v2.w, gs))));
                    gs = fma(e12, v3.x, fma(e13, v3.y, fma(e14, v3.z, fma(e15, v3.w, gs))));
                    acc[b] = fma(gs, sc, acc[b]);
                }
            }
        } else {
            for (uint c = lane; c < hidden; c += 32u) {
                uchar bv = cRow[c >> 1];
                uint nib = (c & 1u) ? (bv >> 4) : (bv & 0xfu);
                float wv = df_e2m1(nib) * df_ue4m3(sRow[c >> 4]);
                for (uint b = 0u; b < nb; b++) acc[b] = fma(wv, h[ulong(b) * hidden + c], acc[b]);
            }
        }

        for (uint b = 0u; b < nb; b++) {
            float logit = simd_sum(acc[b]) * scale2;
            if (lane == 0u) df_topk_insert_tg(smV[sg][b], smI[sg][b], kk, logit, int(r));
        }
    }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < nb) {
        uint b = tid;
        float bestV[16];
        int bestI[16];
        for (uint j = 0u; j < kk; j++) { bestV[j] = negInf; bestI[j] = 0x7fffffff; }
        for (uint w = 0u; w < 4u; w++) {
            for (uint j = 0u; j < kk; j++) {
                int cid = smI[w][b][j];
                if (cid < 0x7fffffff) df_topk_insert_priv(bestV, bestI, kk, smV[w][b][j], cid);
            }
        }
        ulong off = (ulong(b) * numBlocks + tg.x) * kk;
        for (uint j = 0u; j < kk; j++) {
            outVals[off + j] = bestV[j];
            outIDs[off + j] = bestI[j];
        }
    }
}

kernel void dflash_metal_lmhead_topk_s2(
    device const float* inVals [[buffer(0)]],
    device const int* inIDs [[buffer(1)]],
    device float* outVals [[buffer(2)]],
    device int* outIDs [[buffer(3)]],
    constant uint& numBlocks [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& k [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    uint tid = tid3.x;
    uint b = tg.x;
    uint kk = min(k, 16u);
    if (b >= batch || kk == 0u || tid != 0u) return;
    float negInf = -3.402823466e+38f;
    float bestV[16];
    int bestI[16];
    for (uint j = 0u; j < kk; j++) { bestV[j] = negInf; bestI[j] = 0x7fffffff; }
    uint total = numBlocks * kk;
    ulong inOff = ulong(b) * total;
    for (uint i = 0u; i < total; i++) {
        int cid = inIDs[inOff + i];
        if (cid >= 0 && cid < 0x7fffffff) df_topk_insert_priv(bestV, bestI, kk, inVals[inOff + i], cid);
    }
    ulong outOff = ulong(b) * kk;
    for (uint j = 0u; j < kk; j++) {
        outVals[outOff + j] = bestV[j];
        outIDs[outOff + j] = bestI[j];
    }
}
