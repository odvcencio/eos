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

// ============================================================================
// Wave AD: Metal 4 simdgroup_half8x8 + half2 LUT256 + Persistent FP16 Context KV
// ============================================================================

inline half df_decode_ue4m3_h(uchar raw) {
    uint b = uint(raw & 0x7fu);
    if (b == 0x7fu) return 0.0h;
    uint e = b >> 3;
    if (e == 0u) return half(float(b) * (1.0f / 512.0f));
    return half(as_type<float>(((e + 120u) << 23) | ((b & 7u) << 20)));
}

kernel void dflash_metal_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) dst[i] = half(src[i]);
}

inline void df_mma_b8_k64_16r(
    device const uchar* wCodes,
    device const uchar* wScales,
    float wGlobalScale,
    device const half* x,
    uint rBase,
    uint rows,
    uint cols,
    uint B,
    threadgroup const half2* sLut,
    threadgroup half (*sW)[16 * 64],
    threadgroup half* sX,
    threadgroup float (*sO)[128],
    uint sg, uint lane, uint tid)
{
    uint p64 = cols >> 6;
    uint cs = cols >> 1;
    uint ss = cols >> 4;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint rLocal = lane >> 2;
    uint gLocal = lane & 3u;
    uint gRow0 = min(rBase + rLocal, rows - 1u);
    uint gRow1 = min(rBase + 8u + rLocal, rows - 1u);
    device const uchar* rC0 = wCodes + ulong(gRow0) * cs;
    device const uchar* rS0 = wScales + ulong(gRow0) * ss;
    device const uchar* rC1 = wCodes + ulong(gRow1) * cs;
    device const uchar* rS1 = wScales + ulong(gRow1) * ss;
    for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
        uint bIdx = tid >> 4;
        uint kQ = tid & 15u;
        uint kb = kQ << 2;
        if (bIdx < B) {
            half4 xv = *reinterpret_cast<device const half4*>(x + ulong(bIdx) * cols + (kBlk << 6) + kb);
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
            half sc = df_decode_ue4m3_h(rS0[grp]);
            uint2 pk = *reinterpret_cast<device const uint2*>(rC0 + (grp << 3));
            threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sW[sg][rLocal * 64u + gLocal * 16u]);
            d[0] = sLut[pk.x & 255u] * sc; d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[(pk.x >> 24) & 255u] * sc;
            d[4] = sLut[pk.y & 255u] * sc; d[5] = sLut[(pk.y >> 8) & 255u] * sc;
            d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[(pk.y >> 24) & 255u] * sc;
        }
        {
            half sc = df_decode_ue4m3_h(rS1[grp]);
            uint2 pk = *reinterpret_cast<device const uint2*>(rC1 + (grp << 3));
            threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sW[sg][(rLocal + 8u) * 64u + gLocal * 16u]);
            d[0] = sLut[pk.x & 255u] * sc; d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[(pk.x >> 24) & 255u] * sc;
            d[4] = sLut[pk.y & 255u] * sc; d[5] = sLut[(pk.y >> 8) & 255u] * sc;
            d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[(pk.y >> 24) & 255u] * sc;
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
}

// Hardware simdgroup_half8x8 NVFP4 GEMM (cols % 64 == 0).
// grid = (ceil(rows/64), ceil(batch/8), 1), thr = (128, 1, 1).
kernel void dflash_metal_nvfp4_gemm_mma(
    device const uchar* wCodes [[buffer(0)]],
    device const uchar* wScales [[buffer(1)]],
    constant float& wGlobalScale [[buffer(2)]],
    device const half* x [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    constant uint& batch [[buffer(7)]],
    constant half2* lut256 [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tid3.x;
    uint bBase = tg.y * 8u;
    if (bBase >= batch) return;
    uint validB = min(8u, batch - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[64 * 8];
    threadgroup float sO[4][128];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rBase = tg.x * 64u + sg * 16u;
    df_mma_b8_k64_16r(wCodes, wScales, wGlobalScale, x + ulong(bBase) * cols,
                      rBase, rows, cols, validB, sLut, sW, sX, sO, sg, lane, tid);
    device float* oBase = out + ulong(bBase) * rows;
    for (uint i = lane; i < 128u; i += 32u) {
        uint rr = rBase + (i >> 3);
        uint bb = i & 7u;
        if (rr < rows && bb < validB) oBase[ulong(bb) * rows + rr] = sO[sg][i] * wGlobalScale;
    }
}

// Fused MLP Gate+Up+SwiGLU hardware simdgroup_half8x8 GEMM (cols % 64 == 0).
// grid = (ceil(inter/32), ceil(batch/8), 1), thr = (128, 1, 1).
kernel void dflash_metal_nvfp4_gate_up_swiglu_mma(
    device const uchar* gC [[buffer(0)]],
    device const uchar* gS [[buffer(1)]],
    constant float& gScale [[buffer(2)]],
    device const uchar* uC [[buffer(3)]],
    device const uchar* uS [[buffer(4)]],
    constant float& uScale [[buffer(5)]],
    device const half* x [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant uint& inter [[buffer(8)]],
    constant uint& cols [[buffer(9)]],
    constant uint& batch [[buffer(10)]],
    constant half2* lut256 [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tid3.x;
    uint bBase = tg.y * 8u;
    if (bBase >= batch) return;
    uint validB = min(8u, batch - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sWG[4][8 * 64];
    threadgroup half sWU[4][8 * 64];
    threadgroup half sX[64 * 8];
    threadgroup float sOG[4][64];
    threadgroup float sOU[4][64];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rBase = tg.x * 32u + sg * 8u;
    uint p64 = cols >> 6, cs = cols >> 1, ss = cols >> 4;
    device const half* xb = x + ulong(bBase) * cols;
    simdgroup_float8x8 accG = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 accU = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint rLocal = lane >> 2, gLocal = lane & 3u;
    uint gRow = min(rBase + rLocal, inter - 1u);
    device const uchar* grC = gC + ulong(gRow) * cs;
    device const uchar* grS = gS + ulong(gRow) * ss;
    device const uchar* urC = uC + ulong(gRow) * cs;
    device const uchar* urS = uS + ulong(gRow) * ss;
    for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
        uint bIdx = tid >> 4, kQ = tid & 15u, kb = kQ << 2;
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
        uint grp = (kBlk << 2) + gLocal;
        {
            half sc = df_decode_ue4m3_h(grS[grp]);
            uint2 pk = *reinterpret_cast<device const uint2*>(grC + (grp << 3));
            threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sWG[sg][rLocal * 64u + gLocal * 16u]);
            d[0] = sLut[pk.x & 255u] * sc; d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[(pk.x >> 24) & 255u] * sc;
            d[4] = sLut[pk.y & 255u] * sc; d[5] = sLut[(pk.y >> 8) & 255u] * sc;
            d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[(pk.y >> 24) & 255u] * sc;
        }
        {
            half sc = df_decode_ue4m3_h(urS[grp]);
            uint2 pk = *reinterpret_cast<device const uint2*>(urC + (grp << 3));
            threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sWU[sg][rLocal * 64u + gLocal * 16u]);
            d[0] = sLut[pk.x & 255u] * sc; d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[(pk.x >> 24) & 255u] * sc;
            d[4] = sLut[pk.y & 255u] * sc; d[5] = sLut[(pk.y >> 8) & 255u] * sc;
            d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[(pk.y >> 24) & 255u] * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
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
    device float* oBase = out + ulong(bBase) * inter;
    for (uint i = lane; i < 64u; i += 32u) {
        uint rr = rBase + (i >> 3), bb = i & 7u;
        if (rr < inter && bb < validB) {
            float gv = sOG[sg][i] * gScale;
            float uv = sOU[sg][i] * uScale;
            oBase[ulong(bb) * inter + rr] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

// Hardware simdgroup_half8x8 persistent-grid LM-head top-K stage 1 (hidden % 64 == 0).
// grid = (numBlocks, ceil(batch/8), 1), thr = (128, 1, 1).
kernel void dflash_metal_lmhead_topk_s1_mma(
    device const uchar* codes [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    constant float& scale2 [[buffer(2)]],
    device const half* h [[buffer(3)]],
    device float* outVals [[buffer(4)]],
    device int* outIDs [[buffer(5)]],
    constant uint& vocab [[buffer(6)]],
    constant uint& hidden [[buffer(7)]],
    constant uint& batch [[buffer(8)]],
    constant uint& k [[buffer(9)]],
    constant uint& numBlocks [[buffer(10)]],
    constant half2* lut256 [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tid3.x;
    uint bBase = tg.y * 8u;
    if (bBase >= batch || k == 0u) return;
    uint validB = min(8u, batch - bBase);
    uint kk = min(k, 16u);
    float negInf = -3.402823466e+38f;

    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[64 * 8];
    threadgroup float sO[4][128];
    threadgroup float smV[8][16];
    threadgroup int smI[8][16];

    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    if (tid < validB) {
        for (uint j = 0u; j < kk; j++) {
            smV[tid][j] = negInf;
            smI[tid][j] = 0x7fffffff;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half* hb = h + ulong(bBase) * hidden;
    uint stride = numBlocks * 64u;
    for (uint tileRow = tg.x * 64u; tileRow < vocab; tileRow += stride) {
        uint rBase = tileRow + sg * 16u;
        df_mma_b8_k64_16r(codes, scales, scale2, hb, rBase, vocab, hidden, validB,
                          sLut, sW, sX, sO, sg, lane, tid);
        uint validRows = min(64u, vocab - tileRow);
        if (tid < validB) {
            uint bb = tid;
            for (uint lr = 0u; lr < validRows; lr++) {
                uint s = lr >> 4;
                uint rm = lr & 15u;
                float logit = sO[s][rm * 8u + bb] * scale2;
                df_topk_insert_tg(smV[bb], smI[bb], kk, logit, int(tileRow + lr));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < validB) {
        uint b = bBase + tid;
        ulong off = (ulong(b) * numBlocks + tg.x) * kk;
        for (uint j = 0u; j < kk; j++) {
            outVals[off + j] = smV[tid][j];
            outIDs[off + j] = smI[tid][j];
        }
    }
}

// Normalizes + applies split-half RoPE to nNew context K rows at pos = ctxStart + row,
// then writes K and V as FP16 into sliding-window ring slot (ctxStart + row) % window.
// grid = (nKV, nNew, 1), thr = (128, 1, 1).
kernel void dflash_metal_k_norm_rope_cache_f16(
    device const float* kIn [[buffer(0)]],
    device const float* vIn [[buffer(1)]],
    device const float* kNorm [[buffer(2)]],
    device half* kCache [[buffer(3)]],
    device half* vCache [[buffer(4)]],
    constant uint& nKV [[buffer(5)]],
    constant uint& headDim [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant float& ropeTheta [[buffer(8)]],
    constant uint& ctxStart [[buffer(9)]],
    constant uint& nNew [[buffer(10)]],
    constant uint& window [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    uint kvh = tg.x;
    uint row = tg.y;
    uint tid = tid3.x;
    if (kvh >= nKV || row >= nNew || headDim == 0u || headDim > 256u || window == 0u) return;
    if (row + window < nNew) return; // avoid concurrent write race; newer row owns this ring slot

    uint halfDim = headDim >> 1;
    uint pos = ctxStart + row;
    uint slot = pos % window;
    ulong inOff = (ulong(row) * nKV + kvh) * headDim;
    ulong outOff = (ulong(slot) * nKV + kvh) * headDim;
    device const float* kSrc = kIn + inOff;
    device const float* vSrc = vIn + inOff;
    device half* kDst = kCache + outOff;
    device half* vDst = vCache + outOff;

    threadgroup float smK[256];
    threadgroup float smRed[128];

    float sq = 0.0f;
    for (uint i = tid; i < headDim; i += 128u) {
        float val = kSrc[i];
        sq = fma(val, val, sq);
    }
    smRed[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (tid < s) smRed[tid] += smRed[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(smRed[0] / float(headDim) + eps);
    for (uint i = tid; i < headDim; i += 128u) smK[i] = kSrc[i] * inv * kNorm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < halfDim; i += 128u) {
        float ang = float(pos) * pow(ropeTheta, -float(i) / float(halfDim));
        float cs = cos(ang), sn = sin(ang);
        float u = smK[i], w = smK[i + halfDim];
        kDst[i] = half(cs * u - sn * w);
        kDst[i + halfDim] = half(sn * u + cs * w);
    }
    for (uint i = tid; i < headDim; i += 128u) vDst[i] = half(vSrc[i]);
}

// Normalizes + applies split-half RoPE in-place to fresh block K rows at pos = totalCtx + row.
// grid = (nKV, batch, 1), thr = (128, 1, 1).
kernel void dflash_metal_k_norm_rope_blk_f32(
    device float* kBlk [[buffer(0)]],
    device const float* kNorm [[buffer(1)]],
    constant uint& nKV [[buffer(2)]],
    constant uint& headDim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant float& ropeTheta [[buffer(5)]],
    constant uint& totalCtx [[buffer(6)]],
    constant uint& batch [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    uint kvh = tg.x;
    uint row = tg.y;
    uint tid = tid3.x;
    if (kvh >= nKV || row >= batch || headDim == 0u || headDim > 256u) return;

    uint halfDim = headDim >> 1;
    uint pos = totalCtx + row;
    device float* kp = kBlk + (ulong(row) * nKV + kvh) * headDim;

    threadgroup float smK[256];
    threadgroup float smRed[128];

    float sq = 0.0f;
    for (uint i = tid; i < headDim; i += 128u) {
        float val = kp[i];
        sq = fma(val, val, sq);
    }
    smRed[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (tid < s) smRed[tid] += smRed[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(smRed[0] / float(headDim) + eps);
    for (uint i = tid; i < headDim; i += 128u) smK[i] = kp[i] * inv * kNorm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < halfDim; i += 128u) {
        float ang = float(pos) * pow(ropeTheta, -float(i) / float(halfDim));
        float cs = cos(ang), sn = sin(ang);
        float u = smK[i], w = smK[i + halfDim];
        kp[i] = cs * u - sn * w;
        kp[i + halfDim] = sn * u + cs * w;
    }
}

// Flash-style online-softmax non-causal GQA over FP16 sliding-window context KV
// plus pre-normalized/RoPE'd FP32 block K/V.
// grid = (nQ, batch, 1), thr = (128, 1, 1).
kernel void dflash_metal_noncausal_gqa_ctx_f32(
    device const float* q [[buffer(0)]],
    device const half* kCache [[buffer(1)]],
    device const half* vCache [[buffer(2)]],
    device const float* kBlk [[buffer(3)]],
    device const float* vBlk [[buffer(4)]],
    device const float* qNorm [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant uint& nQ [[buffer(7)]],
    constant uint& nKV [[buffer(8)]],
    constant uint& headDim [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    constant float& ropeTheta [[buffer(11)]],
    constant uint& totalCtx [[buffer(12)]],
    constant uint& window [[buffer(13)]],
    constant uint& batch [[buffer(14)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tg.x;
    uint qRow = tg.y;
    uint tid = tid3.x;
    if (head >= nQ || qRow >= batch || batch == 0u || batch > 16u || headDim == 0u || headDim > 256u || window == 0u) return;

    uint group = nQ / nKV;
    uint kvHead = head / group;
    uint halfDim = headDim >> 1;
    uint qPos = totalCtx + qRow;
    float scale = rsqrt(float(headDim));

    threadgroup float smQ[256];
    threadgroup float smRed[4];

    device const float* qSrc = q + (ulong(qRow) * nQ + head) * headDim;
    float qSq = 0.0f;
    for (uint i = tid; i < headDim; i += 128u) {
        float val = qSrc[i];
        qSq = fma(val, val, qSq);
    }
    qSq = simd_sum(qSq);
    if (lane == 0u) smRed[sg] = qSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) smRed[0] = rsqrt((smRed[0] + smRed[1] + smRed[2] + smRed[3]) / float(headDim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qInv = smRed[0];
    for (uint i = tid; i < headDim; i += 128u) smQ[i] = qSrc[i] * qInv * qNorm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < halfDim; i += 128u) {
        float ang = float(qPos) * pow(ropeTheta, -float(i) / float(halfDim));
        float cs = cos(ang), sn = sin(ang);
        float u = smQ[i], w = smQ[i + halfDim];
        smQ[i] = cs * u - sn * w;
        smQ[i + halfDim] = sn * u + cs * w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = -3.402823466e+38f;
    float l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    bool has0 = (tid < headDim);
    bool has1 = (tid + 128u < headDim);

    uint activeCtx = min(totalCtx, window);
    uint startPos = totalCtx - activeCtx;
    for (uint p = startPos; p < totalCtx; p++) {
        if (qPos - p >= window) continue;
        uint slot = p % window;
        ulong kvOff = (ulong(slot) * nKV + kvHead) * headDim;
        float dot = 0.0f;
        if (has0) dot = fma(smQ[tid], float(kCache[kvOff + tid]), dot);
        if (has1) dot = fma(smQ[tid + 128u], float(kCache[kvOff + tid + 128u]), dot);
        dot = simd_sum(dot);
        if (lane == 0u) smRed[sg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = (smRed[0] + smRed[1] + smRed[2] + smRed[3]) * scale;
        float newM = max(m, sc);
        float alpha = exp(m - newM);
        float beta = exp(sc - newM);
        l = l * alpha + beta;
        if (has0) acc0 = fma(acc0, alpha, beta * float(vCache[kvOff + tid]));
        if (has1) acc1 = fma(acc1, alpha, beta * float(vCache[kvOff + tid + 128u]));
        m = newM;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint kb = 0u; kb < batch; kb++) {
        ulong kvOff = (ulong(kb) * nKV + kvHead) * headDim;
        float dot = 0.0f;
        if (has0) dot = fma(smQ[tid], kBlk[kvOff + tid], dot);
        if (has1) dot = fma(smQ[tid + 128u], kBlk[kvOff + tid + 128u], dot);
        dot = simd_sum(dot);
        if (lane == 0u) smRed[sg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = (smRed[0] + smRed[1] + smRed[2] + smRed[3]) * scale;
        float newM = max(m, sc);
        float alpha = exp(m - newM);
        float beta = exp(sc - newM);
        l = l * alpha + beta;
        if (has0) acc0 = fma(acc0, alpha, beta * vBlk[kvOff + tid]);
        if (has1) acc1 = fma(acc1, alpha, beta * vBlk[kvOff + tid + 128u]);
        m = newM;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float* dst = out + (ulong(qRow) * nQ + head) * headDim;
    if (has0) dst[tid] = acc0 * invL;
    if (has1) dst[tid + 128u] = acc1 * invL;
}
