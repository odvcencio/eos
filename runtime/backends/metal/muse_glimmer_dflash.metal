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

// ============================================================================
// Wave AP: Zero-Copy Device Taps + Coalesced LUT256 Half2 BW-Optimal Kernels
// ============================================================================

// Packs nRows of target taps [nTaps, capRows, hidden] starting at startRow
// directly into half [nRows, nTaps * hidden] without any host round-trip.
kernel void dflash_metal_pack_taps_f16(
    device const float* taps [[buffer(0)]],
    device half* dstH [[buffer(1)]],
    constant uint& nTaps [[buffer(2)]],
    constant uint& capRows [[buffer(3)]],
    constant uint& startRow [[buffer(4)]],
    constant uint& nRows [[buffer(5)]],
    constant uint& hidden [[buffer(6)]],
    uint i [[thread_position_in_grid]])
{
    uint concatCols = nTaps * hidden;
    uint total = nRows * concatCols;
    if (i >= total) return;
    uint r = i / concatCols;
    uint rem = i - r * concatCols;
    uint ti = rem / hidden;
    uint c = rem - ti * hidden;
    ulong srcIdx = (ulong(ti) * capRows + startRow + r) * hidden + c;
    dstH[i] = half(taps[srcIdx]);
}

// Prepares dBlockX [count+1, hidden] on GPU from dAnchor [hidden] and dMask [hidden].
kernel void dflash_metal_prepare_block_f32(
    device const float* anchor [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device float* blockX [[buffer(2)]],
    constant uint& hidden [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    uint total = (count + 1u) * hidden;
    if (i >= total) return;
    uint row = i / hidden;
    uint c = i - row * hidden;
    blockX[i] = (row == 0u) ? anchor[c] : mask[c];
}

// RMSNorm with fused optional half output (eliminates separate f32_to_f16 dispatch).
kernel void dflash_metal_rmsnorm_f32_h(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    device half* yH [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint& writeH [[buffer(7)]],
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
    device half* yhb = yH + ulong(row) * n;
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
    if (writeH != 0u) {
        for (uint i = tid; i < n; i += 256u) {
            float val = xb[i] * inv * w[i];
            yb[i] = val;
            yhb[i] = half(val);
        }
    } else {
        for (uint i = tid; i < n; i += 256u) {
            yb[i] = xb[i] * inv * w[i];
        }
    }
}

// Dynamic grouped conv with fused optional half output (eliminates f32_to_f16 dispatch).
kernel void dflash_metal_dynamic_conv_f32_h(
    device const float* x [[buffer(0)]],
    device const float* base [[buffer(1)]],
    device const float* delta [[buffer(2)]],
    device float* out [[buffer(3)]],
    device half* outH [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& h [[buffer(6)]],
    constant uint& groupSize [[buffer(7)]],
    constant uint& k [[buffer(8)]],
    constant uint& side [[buffer(9)]],
    constant uint& writeH [[buffer(10)]],
    uint i [[thread_position_in_grid]])
{
    uint total = batch * h;
    if (i >= total) return;
    uint pos = i / h;
    uint ch = i - pos * h;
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
    if (writeH != 0u) outH[i] = half(acc);
}

// Helper: dot 16 NVFP4 weights (uint2 pk, half sc, sLut) against half4[4] (16 elements).
inline float df_lut_dot16_h4(uint2 pk, threadgroup const half2* sLut,
                             half4 v0, half4 v1, half4 v2, half4 v3)
{
    half2 w0 = sLut[pk.x & 255u],        w1 = sLut[(pk.x >> 8) & 255u];
    half2 w2 = sLut[(pk.x >> 16) & 255u], w3 = sLut[(pk.x >> 24) & 255u];
    half2 w4 = sLut[pk.y & 255u],        w5 = sLut[(pk.y >> 8) & 255u];
    half2 w6 = sLut[(pk.y >> 16) & 255u], w7 = sLut[(pk.y >> 24) & 255u];
    float s = dot(float2(w0), float2(v0.xy)) + dot(float2(w1), float2(v0.zw))
            + dot(float2(w2), float2(v1.xy)) + dot(float2(w3), float2(v1.zw))
            + dot(float2(w4), float2(v2.xy)) + dot(float2(w5), float2(v2.zw))
            + dot(float2(w6), float2(v3.xy)) + dot(float2(w7), float2(v3.zw));
    return s;
}

// Faster pure-half2 inner dot (accumulated in float per 16-elem group) for max M4 Pro throughput.
inline float df_lut_dot16_h(half2 w0, half2 w1, half2 w2, half2 w3,
                            half2 w4, half2 w5, half2 w6, half2 w7,
                            device const half4* xv)
{
    half4 v0 = xv[0], v1 = xv[1], v2 = xv[2], v3 = xv[3];
    half2 p = w0 * v0.xy + w1 * v0.zw;
    p = fma(w2, v1.xy, p); p = fma(w3, v1.zw, p);
    p = fma(w4, v2.xy, p); p = fma(w5, v2.zw, p);
    p = fma(w6, v3.xy, p); p = fma(w7, v3.zw, p);
    return float(p.x) + float(p.y);
}

// Helper: coalesced LUT256 NVFP4 GEMM for 1 <= batch <= 8 rows on 1 row per simdgroup.
template <uint NB>
inline void df_nvfp4_row_lut_t(
    device const uchar* cRow,
    device const uchar* sRow,
    float scale2,
    device const half* x,
    device float* y,
    uint r,
    uint rows,
    uint cols,
    uint validB,
    threadgroup const half2* sLut,
    uint lane)
{
    uint fullGroups = cols >> 4;
    device const uint2* c8 = reinterpret_cast<device const uint2*>(cRow);
    float acc[NB];
    for (uint b = 0u; b < NB; b++) acc[b] = 0.0f;

    for (uint g = lane; g < fullGroups; g += 32u) {
        float sc = float(df_decode_ue4m3_h(sRow[g]));
        if (sc == 0.0f) continue;
        uint2 pk = c8[g];
        half2 w0 = sLut[pk.x & 255u],         w1 = sLut[(pk.x >> 8) & 255u];
        half2 w2 = sLut[(pk.x >> 16) & 255u], w3 = sLut[(pk.x >> 24) & 255u];
        half2 w4 = sLut[pk.y & 255u],         w5 = sLut[(pk.y >> 8) & 255u];
        half2 w6 = sLut[(pk.y >> 16) & 255u], w7 = sLut[(pk.y >> 24) & 255u];
        uint base = g << 4;
        for (uint b = 0u; b < NB; b++) {
            if (NB == 8u || b < validB) {
                device const half4* xv = reinterpret_cast<device const half4*>(x + ulong(b) * cols + base);
                acc[b] = fma(df_lut_dot16_h(w0, w1, w2, w3, w4, w5, w6, w7, xv), sc, acc[b]);
            }
        }
    }
    for (uint b = 0u; b < NB; b++) {
        if (NB == 8u || b < validB) {
            float s = simd_sum(acc[b]);
            if (lane == 0u) y[ulong(b) * rows + r] = s * scale2;
        }
    }
}

// Helper: 2 rows per simdgroup (reads x ONCE per 2 rows) for BW-optimal B=1..8 NVFP4 GEMM.
inline void df_nvfp4_2row_lut_b1(
    device const uchar* codes,
    device const uchar* scales,
    float scale2,
    device const half* x,
    device float* y,
    uint r0,
    uint rows,
    uint cols,
    threadgroup const half2* sLut,
    uint lane)
{
    uint fullGroups = cols >> 4;
    uint cs = cols >> 1;
    uint ss = cols >> 4;
    uint r1 = min(r0 + 1u, rows - 1u);
    device const uint2* c0 = reinterpret_cast<device const uint2*>(codes + ulong(r0) * cs);
    device const uchar* s0 = scales + ulong(r0) * ss;
    device const uint2* c1 = reinterpret_cast<device const uint2*>(codes + ulong(r1) * cs);
    device const uchar* s1 = scales + ulong(r1) * ss;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = lane; g < fullGroups; g += 32u) {
        device const half4* xv = reinterpret_cast<device const half4*>(x + (g << 4));
        half4 v0 = xv[0], v1 = xv[1], v2 = xv[2], v3 = xv[3];
        {
            uint2 pk = c0[g];
            float sc = float(df_decode_ue4m3_h(s0[g]));
            half2 p = sLut[pk.x & 255u] * v0.xy + sLut[(pk.x >> 8) & 255u] * v0.zw;
            p = fma(sLut[(pk.x >> 16) & 255u], v1.xy, p); p = fma(sLut[(pk.x >> 24) & 255u], v1.zw, p);
            p = fma(sLut[pk.y & 255u], v2.xy, p);         p = fma(sLut[(pk.y >> 8) & 255u], v2.zw, p);
            p = fma(sLut[(pk.y >> 16) & 255u], v3.xy, p); p = fma(sLut[(pk.y >> 24) & 255u], v3.zw, p);
            a0 = fma(float(p.x) + float(p.y), sc, a0);
        }
        {
            uint2 pk = c1[g];
            float sc = float(df_decode_ue4m3_h(s1[g]));
            half2 p = sLut[pk.x & 255u] * v0.xy + sLut[(pk.x >> 8) & 255u] * v0.zw;
            p = fma(sLut[(pk.x >> 16) & 255u], v1.xy, p); p = fma(sLut[(pk.x >> 24) & 255u], v1.zw, p);
            p = fma(sLut[pk.y & 255u], v2.xy, p);         p = fma(sLut[(pk.y >> 8) & 255u], v2.zw, p);
            p = fma(sLut[(pk.y >> 16) & 255u], v3.xy, p); p = fma(sLut[(pk.y >> 24) & 255u], v3.zw, p);
            a1 = fma(float(p.x) + float(p.y), sc, a1);
        }
    }
    float sm0 = simd_sum(a0) * scale2;
    float sm1 = simd_sum(a1) * scale2;
    if (lane == 0u) {
        y[r0] = sm0;
        if (r0 + 1u < rows) y[r0 + 1u] = sm1;
    }
}

// Coalesced LUT256 NVFP4 GEMM (cols % 16 == 0, batch <= 8).
// grid = (ceil(rows/8), 1, 1) for batch > 1, or (ceil(rows/16), 1, 1) for batch == 1; thr = (256, 1, 1).
kernel void dflash_metal_nvfp4_gemm_b8_lut(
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
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half2 sLut[256];
    sLut[tid] = lut256[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (batch == 1u) {
        uint r0 = tg.x * 16u + sg * 2u;
        if (r0 >= rows) return;
        df_nvfp4_2row_lut_b1(wCodes, wScales, wGlobalScale, x, out, r0, rows, cols, sLut, lane);
        return;
    }
    uint r = tg.x * 8u + sg;
    if (r >= rows || batch == 0u) return;
    uint cs = cols >> 1;
    uint ss = cols >> 4;
    device const uchar* cRow = wCodes + ulong(r) * cs;
    device const uchar* sRow = wScales + ulong(r) * ss;
    if (batch == 8u) {
        df_nvfp4_row_lut_t<8u>(cRow, sRow, wGlobalScale, x, out, r, rows, cols, 8u, sLut, lane);
    } else if (batch == 7u) {
        df_nvfp4_row_lut_t<7u>(cRow, sRow, wGlobalScale, x, out, r, rows, cols, 7u, sLut, lane);
    } else if (batch <= 4u) {
        df_nvfp4_row_lut_t<4u>(cRow, sRow, wGlobalScale, x, out, r, rows, cols, batch, sLut, lane);
    } else {
        df_nvfp4_row_lut_t<8u>(cRow, sRow, wGlobalScale, x, out, r, rows, cols, batch, sLut, lane);
    }
}

// Fused Q+K+V coalesced LUT256 NVFP4 GEMM (reads x once, 8 sg/TG = 256 thr).
// grid = (ceil((qDim + 2*kvDim)/8), 1, 1), thr = (256, 1, 1).
kernel void dflash_metal_nvfp4_qkv_b8_lut(
    device const uchar* qC [[buffer(0)]],
    device const uchar* qS [[buffer(1)]],
    constant float& qScale [[buffer(2)]],
    device const uchar* kC [[buffer(3)]],
    device const uchar* kS [[buffer(4)]],
    constant float& kScale [[buffer(5)]],
    device const uchar* vC [[buffer(6)]],
    device const uchar* vS [[buffer(7)]],
    constant float& vScale [[buffer(8)]],
    device const half* x [[buffer(9)]],
    device float* outQ [[buffer(10)]],
    device float* outK [[buffer(11)]],
    device float* outV [[buffer(12)]],
    constant uint& qDim [[buffer(13)]],
    constant uint& kvDim [[buffer(14)]],
    constant uint& cols [[buffer(15)]],
    constant uint& batch [[buffer(16)]],
    constant half2* lut256 [[buffer(17)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half2 sLut[256];
    sLut[tid] = lut256[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gRow = tg.x * 8u + sg;
    uint totalRows = qDim + 2u * kvDim;
    if (gRow >= totalRows || batch == 0u) return;

    device const uchar* wC;
    device const uchar* wS;
    float ws;
    device float* dst;
    uint r, rows;
    if (gRow < qDim) {
        wC = qC; wS = qS; ws = qScale; dst = outQ; r = gRow; rows = qDim;
    } else if (gRow < qDim + kvDim) {
        wC = kC; wS = kS; ws = kScale; dst = outK; r = gRow - qDim; rows = kvDim;
    } else {
        wC = vC; wS = vS; ws = vScale; dst = outV; r = gRow - qDim - kvDim; rows = kvDim;
    }
    uint cs = cols >> 1;
    uint ss = cols >> 4;
    device const uchar* cRow = wC + ulong(r) * cs;
    device const uchar* sRow = wS + ulong(r) * ss;
    if (batch == 8u) {
        df_nvfp4_row_lut_t<8u>(cRow, sRow, ws, x, dst, r, rows, cols, 8u, sLut, lane);
    } else if (batch <= 4u) {
        df_nvfp4_row_lut_t<4u>(cRow, sRow, ws, x, dst, r, rows, cols, batch, sLut, lane);
    } else {
        df_nvfp4_row_lut_t<8u>(cRow, sRow, ws, x, dst, r, rows, cols, batch, sLut, lane);
    }
}

// Fused Gate+Up+SwiGLU coalesced LUT256 NVFP4 GEMM (reads x once, writes half outH directly!).
// grid = (ceil(inter/8), 1, 1), thr = (256, 1, 1).
kernel void dflash_metal_nvfp4_gate_up_swiglu_b8_lut(
    device const uchar* gC [[buffer(0)]],
    device const uchar* gS [[buffer(1)]],
    constant float& gScale [[buffer(2)]],
    device const uchar* uC [[buffer(3)]],
    device const uchar* uS [[buffer(4)]],
    constant float& uScale [[buffer(5)]],
    device const half* x [[buffer(6)]],
    device half* outH [[buffer(7)]],
    constant uint& inter [[buffer(8)]],
    constant uint& cols [[buffer(9)]],
    constant uint& batch [[buffer(10)]],
    constant half2* lut256 [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half2 sLut[256];
    sLut[tid] = lut256[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r = tg.x * 8u + sg;
    if (r >= inter || batch == 0u) return;
    uint fullGroups = cols >> 4;
    uint cs = cols >> 1;
    uint ss = cols >> 4;
    device const uint2* gc8 = reinterpret_cast<device const uint2*>(gC + ulong(r) * cs);
    device const uchar* gsR = gS + ulong(r) * ss;
    device const uint2* uc8 = reinterpret_cast<device const uint2*>(uC + ulong(r) * cs);
    device const uchar* usR = uS + ulong(r) * ss;

    if (batch == 8u) {
        float ag[8] = {0,0,0,0,0,0,0,0};
        float au[8] = {0,0,0,0,0,0,0,0};
        for (uint g = lane; g < fullGroups; g += 32u) {
            float sgv = float(df_decode_ue4m3_h(gsR[g]));
            float suv = float(df_decode_ue4m3_h(usR[g]));
            uint2 gp = gc8[g];
            uint2 up = uc8[g];
            half2 gw0 = sLut[gp.x & 255u],         gw1 = sLut[(gp.x >> 8) & 255u];
            half2 gw2 = sLut[(gp.x >> 16) & 255u], gw3 = sLut[(gp.x >> 24) & 255u];
            half2 gw4 = sLut[gp.y & 255u],         gw5 = sLut[(gp.y >> 8) & 255u];
            half2 gw6 = sLut[(gp.y >> 16) & 255u], gw7 = sLut[(gp.y >> 24) & 255u];
            half2 uw0 = sLut[up.x & 255u],         uw1 = sLut[(up.x >> 8) & 255u];
            half2 uw2 = sLut[(up.x >> 16) & 255u], uw3 = sLut[(up.x >> 24) & 255u];
            half2 uw4 = sLut[up.y & 255u],         uw5 = sLut[(up.y >> 8) & 255u];
            half2 uw6 = sLut[(up.y >> 16) & 255u], uw7 = sLut[(up.y >> 24) & 255u];
            uint base = g << 4;
            for (uint b = 0u; b < 8u; b++) {
                device const half4* xv = reinterpret_cast<device const half4*>(x + ulong(b) * cols + base);
                half4 v0 = xv[0], v1 = xv[1], v2 = xv[2], v3 = xv[3];
                if (sgv != 0.0f) {
                    half2 p = gw0 * v0.xy + gw1 * v0.zw;
                    p = fma(gw2, v1.xy, p); p = fma(gw3, v1.zw, p);
                    p = fma(gw4, v2.xy, p); p = fma(gw5, v2.zw, p);
                    p = fma(gw6, v3.xy, p); p = fma(gw7, v3.zw, p);
                    ag[b] = fma(float(p.x) + float(p.y), sgv, ag[b]);
                }
                if (suv != 0.0f) {
                    half2 p = uw0 * v0.xy + uw1 * v0.zw;
                    p = fma(uw2, v1.xy, p); p = fma(uw3, v1.zw, p);
                    p = fma(uw4, v2.xy, p); p = fma(uw5, v2.zw, p);
                    p = fma(uw6, v3.xy, p); p = fma(uw7, v3.zw, p);
                    au[b] = fma(float(p.x) + float(p.y), suv, au[b]);
                }
            }
        }
        for (uint b = 0u; b < 8u; b++) {
            float gv = simd_sum(ag[b]) * gScale;
            float uv = simd_sum(au[b]) * uScale;
            if (lane == 0u) outH[ulong(b) * inter + r] = half((gv / (1.0f + exp(-gv))) * uv);
        }
    } else {
        uint nb = min(batch, 8u);
        float ag[8] = {0,0,0,0,0,0,0,0};
        float au[8] = {0,0,0,0,0,0,0,0};
        for (uint g = lane; g < fullGroups; g += 32u) {
            float sgv = float(df_decode_ue4m3_h(gsR[g]));
            float suv = float(df_decode_ue4m3_h(usR[g]));
            uint2 gp = gc8[g];
            uint2 up = uc8[g];
            half2 gw0 = sLut[gp.x & 255u],         gw1 = sLut[(gp.x >> 8) & 255u];
            half2 gw2 = sLut[(gp.x >> 16) & 255u], gw3 = sLut[(gp.x >> 24) & 255u];
            half2 gw4 = sLut[gp.y & 255u],         gw5 = sLut[(gp.y >> 8) & 255u];
            half2 gw6 = sLut[(gp.y >> 16) & 255u], gw7 = sLut[(gp.y >> 24) & 255u];
            half2 uw0 = sLut[up.x & 255u],         uw1 = sLut[(up.x >> 8) & 255u];
            half2 uw2 = sLut[(up.x >> 16) & 255u], uw3 = sLut[(up.x >> 24) & 255u];
            half2 uw4 = sLut[up.y & 255u],         uw5 = sLut[(up.y >> 8) & 255u];
            half2 uw6 = sLut[(up.y >> 16) & 255u], uw7 = sLut[(up.y >> 24) & 255u];
            uint base = g << 4;
            for (uint b = 0u; b < nb; b++) {
                device const half4* xv = reinterpret_cast<device const half4*>(x + ulong(b) * cols + base);
                half4 v0 = xv[0], v1 = xv[1], v2 = xv[2], v3 = xv[3];
                if (sgv != 0.0f) {
                    half2 p = gw0 * v0.xy + gw1 * v0.zw;
                    p = fma(gw2, v1.xy, p); p = fma(gw3, v1.zw, p);
                    p = fma(gw4, v2.xy, p); p = fma(gw5, v2.zw, p);
                    p = fma(gw6, v3.xy, p); p = fma(gw7, v3.zw, p);
                    ag[b] = fma(float(p.x) + float(p.y), sgv, ag[b]);
                }
                if (suv != 0.0f) {
                    half2 p = uw0 * v0.xy + uw1 * v0.zw;
                    p = fma(uw2, v1.xy, p); p = fma(uw3, v1.zw, p);
                    p = fma(uw4, v2.xy, p); p = fma(uw5, v2.zw, p);
                    p = fma(uw6, v3.xy, p); p = fma(uw7, v3.zw, p);
                    au[b] = fma(float(p.x) + float(p.y), suv, au[b]);
                }
            }
        }
        for (uint b = 0u; b < nb; b++) {
            float gv = simd_sum(ag[b]) * gScale;
            float uv = simd_sum(au[b]) * uScale;
            if (lane == 0u) outH[ulong(b) * inter + r] = half((gv / (1.0f + exp(-gv))) * uv);
        }
    }
}

// Fast BF16 [rows, cols] x half [batch, cols] -> float [batch, rows] (batch <= 8).
// Uses 8 simdgroups/TG (256 thr), 1 SG/row, uint2/ushort4 coalesced loads, unrolled NB=8.
kernel void dflash_metal_bf16_gemm_b8_h(
    device const ushort* w [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r = tg.x * 8u + sg;
    if (r >= rows || batch == 0u) return;
    uint nb = min(batch, 8u);
    uint n4 = cols >> 2;
    device const ushort4* w4 = reinterpret_cast<device const ushort4*>(w + ulong(r) * cols);

    if (nb == 8u) {
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint c4 = lane; c4 < n4; c4 += 32u) {
            ushort4 q = w4[c4];
            float4 wf = float4(df_bf16(q.x), df_bf16(q.y), df_bf16(q.z), df_bf16(q.w));
            uint base = c4 << 2;
            for (uint b = 0u; b < 8u; b++) {
                half4 xv = *reinterpret_cast<device const half4*>(x + ulong(b) * cols + base);
                acc[b] += dot(wf, float4(xv));
            }
        }
        for (uint b = 0u; b < 8u; b++) {
            float s = simd_sum(acc[b]);
            if (lane == 0u) y[ulong(b) * rows + r] = s;
        }
    } else {
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint c4 = lane; c4 < n4; c4 += 32u) {
            ushort4 q = w4[c4];
            float4 wf = float4(df_bf16(q.x), df_bf16(q.y), df_bf16(q.z), df_bf16(q.w));
            uint base = c4 << 2;
            for (uint b = 0u; b < nb; b++) {
                half4 xv = *reinterpret_cast<device const half4*>(x + ulong(b) * cols + base);
                acc[b] += dot(wf, float4(xv));
            }
        }
        for (uint b = 0u; b < nb; b++) {
            float s = simd_sum(acc[b]);
            if (lane == 0u) y[ulong(b) * rows + r] = s;
        }
    }
}

// Coalesced LUT256 persistent-grid LM-head top-K stage 1 (hidden % 16 == 0, batch <= 8).
// 8 simdgroups/TG (256 thr), ZERO sW/sO, ZERO barriers inside vocab loop, thread-local threshold guard.
// grid = (numBlocks, 1, 1), thr = (256, 1, 1).
kernel void dflash_metal_lmhead_topk_s1_lut(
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
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint nb = min(batch, 8u);
    uint kk = min(k, 16u);
    if (nb == 0u || kk == 0u) return;

    threadgroup half2 sLut[256];
    threadgroup float smV[8][8][16];
    threadgroup int smI[8][8][16];
    float negInf = -3.402823466e+38f;

    sLut[tid] = lut256[tid];
    if (lane == 0u) {
        for (uint b = 0u; b < nb; b++) {
            for (uint j = 0u; j < kk; j++) {
                smV[sg][b][j] = negInf;
                smI[sg][b][j] = 0x7fffffff;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stride = numBlocks * 8u;
    uint rowStart = tg.x * 8u + sg;
    uint fullGroups = hidden >> 4;
    uint cs = hidden >> 1;
    uint ss = hidden >> 4;

    if (nb == 7u) {
        float thresh[7];
        for (uint b = 0u; b < 7u; b++) thresh[b] = negInf;
        for (uint r = rowStart; r < vocab; r += stride) {
            device const uint2* c8 = reinterpret_cast<device const uint2*>(codes + ulong(r) * cs);
            device const uchar* sRow = scales + ulong(r) * ss;
            float acc[7] = {0,0,0,0,0,0,0};
            for (uint g = lane; g < fullGroups; g += 32u) {
                float sc = float(df_decode_ue4m3_h(sRow[g]));
                if (sc == 0.0f) continue;
                uint2 pk = c8[g];
                half2 w0 = sLut[pk.x & 255u],         w1 = sLut[(pk.x >> 8) & 255u];
                half2 w2 = sLut[(pk.x >> 16) & 255u], w3 = sLut[(pk.x >> 24) & 255u];
                half2 w4 = sLut[pk.y & 255u],         w5 = sLut[(pk.y >> 8) & 255u];
                half2 w6 = sLut[(pk.y >> 16) & 255u], w7 = sLut[(pk.y >> 24) & 255u];
                uint base = g << 4;
                for (uint b = 0u; b < 7u; b++) {
                    device const half4* xv = reinterpret_cast<device const half4*>(h + ulong(b) * hidden + base);
                    acc[b] = fma(df_lut_dot16_h(w0, w1, w2, w3, w4, w5, w6, w7, xv), sc, acc[b]);
                }
            }
            for (uint b = 0u; b < 7u; b++) {
                float logit = simd_sum(acc[b]) * scale2;
                if (lane == 0u && logit >= thresh[b]) {
                    df_topk_insert_tg(smV[sg][b], smI[sg][b], kk, logit, int(r));
                    thresh[b] = smV[sg][b][kk - 1u];
                }
            }
        }
    } else {
        float thresh[8];
        for (uint b = 0u; b < nb; b++) thresh[b] = negInf;
        for (uint r = rowStart; r < vocab; r += stride) {
            device const uint2* c8 = reinterpret_cast<device const uint2*>(codes + ulong(r) * cs);
            device const uchar* sRow = scales + ulong(r) * ss;
            float acc[8] = {0,0,0,0,0,0,0,0};
            for (uint g = lane; g < fullGroups; g += 32u) {
                float sc = float(df_decode_ue4m3_h(sRow[g]));
                if (sc == 0.0f) continue;
                uint2 pk = c8[g];
                half2 w0 = sLut[pk.x & 255u],         w1 = sLut[(pk.x >> 8) & 255u];
                half2 w2 = sLut[(pk.x >> 16) & 255u], w3 = sLut[(pk.x >> 24) & 255u];
                half2 w4 = sLut[pk.y & 255u],         w5 = sLut[(pk.y >> 8) & 255u];
                half2 w6 = sLut[(pk.y >> 16) & 255u], w7 = sLut[(pk.y >> 24) & 255u];
                uint base = g << 4;
                for (uint b = 0u; b < nb; b++) {
                    device const half4* xv = reinterpret_cast<device const half4*>(h + ulong(b) * hidden + base);
                    acc[b] = fma(df_lut_dot16_h(w0, w1, w2, w3, w4, w5, w6, w7, xv), sc, acc[b]);
                }
            }
            for (uint b = 0u; b < nb; b++) {
                float logit = simd_sum(acc[b]) * scale2;
                if (lane == 0u && logit >= thresh[b]) {
                    df_topk_insert_tg(smV[sg][b], smI[sg][b], kk, logit, int(r));
                    thresh[b] = smV[sg][b][kk - 1u];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < nb) {
        uint b = tid;
        float bestV[16];
        int bestI[16];
        for (uint j = 0u; j < kk; j++) { bestV[j] = negInf; bestI[j] = 0x7fffffff; }
        for (uint w = 0u; w < 8u; w++) {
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

// Parallel top-K stage 2: 128 threads/TG merge numBlocks*k candidates in parallel!
// grid = (batch, 1, 1), thr = (128, 1, 1).
kernel void dflash_metal_lmhead_topk_s2_par(
    device const float* inVals [[buffer(0)]],
    device const int* inIDs [[buffer(1)]],
    device float* outVals [[buffer(2)]],
    device int* outIDs [[buffer(3)]],
    constant uint& numBlocks [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& k [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint b = tg.x;
    uint kk = min(k, 16u);
    if (b >= batch || kk == 0u) return;
    float negInf = -3.402823466e+38f;
    threadgroup float smV[128];
    threadgroup int smI[128];

    float bestV[16];
    int bestI[16];
    for (uint j = 0u; j < kk; j++) { bestV[j] = negInf; bestI[j] = 0x7fffffff; }

    uint total = numBlocks * kk;
    ulong inOff = ulong(b) * total;
    for (uint i = tid; i < total; i += 128u) {
        int cid = inIDs[inOff + i];
        if (cid >= 0 && cid < 0x7fffffff) df_topk_insert_priv(bestV, bestI, kk, inVals[inOff + i], cid);
    }

    // Parallel k-round max-extraction across all 128 threads (only 16 rounds max!).
    uint ptr = 0u;
    ulong outOff = ulong(b) * kk;
    for (uint r = 0u; r < kk; r++) {
        smV[tid] = (ptr < kk) ? bestV[ptr] : negInf;
        smI[tid] = (ptr < kk) ? bestI[ptr] : 0x7fffffff;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64u; s > 0u; s >>= 1) {
            if (tid < s) {
                float ov = smV[tid + s];
                int oi = smI[tid + s];
                if (ov > smV[tid] || (ov == smV[tid] && oi < smI[tid])) {
                    smV[tid] = ov;
                    smI[tid] = oi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        int winI = smI[0];
        if (tid == 0u) {
            outVals[outOff + r] = smV[0];
            outIDs[outOff + r] = winI;
        }
        if (ptr < kk && bestI[ptr] == winI) ptr++;
    }
}

// Helper: K=64 16 rows x 8 tokens hardware simdgroup_half8x8 reusing sW for epilogue (no sO!).
// TG mem: sLut(0.5 KiB) + sW(8 KiB) + sX(1 KiB) = 9.5 KiB (saves 2 KiB vs old sO).
inline void df_mma_b8_k64_16r_noso(
    device const uchar* wCodes,
    device const uchar* wScales,
    device const half* x,
    uint rBase,
    uint rows,
    uint cols,
    uint B,
    threadgroup const half2* sLut,
    threadgroup half (*sW)[16 * 64],
    threadgroup half* sX,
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
            d[0] = sLut[pk.x & 255u] * sc;         d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[(pk.x >> 24) & 255u] * sc;
            d[4] = sLut[pk.y & 255u] * sc;         d[5] = sLut[(pk.y >> 8) & 255u] * sc;
            d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[(pk.y >> 24) & 255u] * sc;
        }
        {
            half sc = df_decode_ue4m3_h(rS1[grp]);
            uint2 pk = *reinterpret_cast<device const uint2*>(rC1 + (grp << 3));
            threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sW[sg][(rLocal + 8u) * 64u + gLocal * 16u]);
            d[0] = sLut[pk.x & 255u] * sc;         d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[(pk.x >> 24) & 255u] * sc;
            d[4] = sLut[pk.y & 255u] * sc;         d[5] = sLut[(pk.y >> 8) & 255u] * sc;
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
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    simdgroup_store(acc0, sO, 8);
    simdgroup_store(acc1, sO + 64u, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Fused Q+K+V hardware simdgroup_half8x8 GEMM (cols % 64 == 0, qDim/kvDim % 64 == 0, batch <= 8).
// Single dispatch reading dXH (half) once, reusing sW for epilogue.
// grid = (ceil((qDim + 2*kvDim)/64), 1, 1), thr = (128, 1, 1).
kernel void dflash_metal_nvfp4_qkv_b8_mma(
    device const uchar* qC [[buffer(0)]],
    device const uchar* qS [[buffer(1)]],
    constant float& qScale [[buffer(2)]],
    device const uchar* kC [[buffer(3)]],
    device const uchar* kS [[buffer(4)]],
    constant float& kScale [[buffer(5)]],
    device const uchar* vC [[buffer(6)]],
    device const uchar* vS [[buffer(7)]],
    constant float& vScale [[buffer(8)]],
    device const half* x [[buffer(9)]],
    device float* outQ [[buffer(10)]],
    device float* outK [[buffer(11)]],
    device float* outV [[buffer(12)]],
    constant uint& qDim [[buffer(13)]],
    constant uint& kvDim [[buffer(14)]],
    constant uint& cols [[buffer(15)]],
    constant uint& batch [[buffer(16)]],
    constant half2* lut256 [[buffer(17)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint validB = min(8u, batch);
    if (validB == 0u) return;
    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[64 * 8];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tgRow = tg.x * 64u;
    device const uchar* wC;
    device const uchar* wS;
    float ws;
    device float* dst;
    uint rows, rBase;
    if (tgRow < qDim) {
        wC = qC; wS = qS; ws = qScale; dst = outQ; rows = qDim; rBase = tgRow + sg * 16u;
    } else if (tgRow < qDim + kvDim) {
        wC = kC; wS = kS; ws = kScale; dst = outK; rows = kvDim; rBase = (tgRow - qDim) + sg * 16u;
    } else {
        wC = vC; wS = vS; ws = vScale; dst = outV; rows = kvDim; rBase = (tgRow - qDim - kvDim) + sg * 16u;
    }
    df_mma_b8_k64_16r_noso(wC, wS, x, rBase, rows, cols, validB, sLut, sW, sX, sg, lane, tid);
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    for (uint i = lane; i < 128u; i += 32u) {
        uint rr = rBase + (i >> 3);
        uint bb = i & 7u;
        if (rr < rows && bb < validB) dst[ulong(bb) * rows + rr] = sO[i] * ws;
    }
}

// Fused Gate+Up+SwiGLU hardware simdgroup_half8x8 GEMM writing half outH directly!
// Reuses sWG/sWU for epilogue (saves 1 KiB TG mem, eliminates f32_to_f16 before down!).
// TG mem: sLut(0.5) + sWG(4) + sWU(4) + sX(1) = 9.5 KiB.
// grid = (ceil(inter/32), ceil(batch/8), 1), thr = (128, 1, 1).
kernel void dflash_metal_nvfp4_gate_up_swiglu_b8_mma_h(
    device const uchar* gC [[buffer(0)]],
    device const uchar* gS [[buffer(1)]],
    constant float& gScale [[buffer(2)]],
    device const uchar* uC [[buffer(3)]],
    device const uchar* uS [[buffer(4)]],
    constant float& uScale [[buffer(5)]],
    device const half* x [[buffer(6)]],
    device half* outH [[buffer(7)]],
    constant uint& inter [[buffer(8)]],
    constant uint& cols [[buffer(9)]],
    constant uint& batch [[buffer(10)]],
    constant half2* lut256 [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint bBase = tg.y * 8u;
    if (bBase >= batch) return;
    uint validB = min(8u, batch - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sWG[4][8 * 64];
    threadgroup half sWU[4][8 * 64];
    threadgroup half sX[64 * 8];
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
            d[0] = sLut[pk.x & 255u] * sc;         d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[(pk.x >> 24) & 255u] * sc;
            d[4] = sLut[pk.y & 255u] * sc;         d[5] = sLut[(pk.y >> 8) & 255u] * sc;
            d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[(pk.y >> 24) & 255u] * sc;
        }
        {
            half sc = df_decode_ue4m3_h(urS[grp]);
            uint2 pk = *reinterpret_cast<device const uint2*>(urC + (grp << 3));
            threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sWU[sg][rLocal * 64u + gLocal * 16u]);
            d[0] = sLut[pk.x & 255u] * sc;         d[1] = sLut[(pk.x >> 8) & 255u] * sc;
            d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[(pk.x >> 24) & 255u] * sc;
            d[4] = sLut[pk.y & 255u] * sc;         d[5] = sLut[(pk.y >> 8) & 255u] * sc;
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
    threadgroup float* sOG = reinterpret_cast<threadgroup float*>(&sWG[sg][0]);
    threadgroup float* sOU = reinterpret_cast<threadgroup float*>(&sWU[sg][0]);
    simdgroup_store(accG, sOG, 8);
    simdgroup_store(accU, sOU, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* oBase = outH + ulong(bBase) * inter;
    for (uint i = lane; i < 64u; i += 32u) {
        uint rr = rBase + (i >> 3), bb = i & 7u;
        if (rr < inter && bb < validB) {
            float gv = sOG[i] * gScale;
            float uv = sOU[i] * uScale;
            oBase[ulong(bb) * inter + rr] = half((gv / (1.0f + exp(-gv))) * uv);
        }
    }
}

// Fast persistent-grid LM-head top-K stage 1 using simdgroup_half8x8 MMA:
// reuses sW for epilogue (no sO!) + register threshold guard skips >99% of TG insertions.
// grid = (numBlocks, ceil(batch/8), 1), thr = (128, 1, 1).
kernel void dflash_metal_lmhead_topk_s1_mma_fast(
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
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint bBase = tg.y * 8u;
    if (bBase >= batch || k == 0u) return;
    uint validB = min(8u, batch - bBase);
    uint kk = min(k, 16u);
    float negInf = -3.402823466e+38f;

    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[64 * 8];
    threadgroup float smV[8][16];
    threadgroup int smI[8][16];

    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    float thresh = negInf;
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
        df_mma_b8_k64_16r_noso(codes, scales, hb, rBase, vocab, hidden, validB,
                               sLut, sW, sX, sg, lane, tid);
        uint validRows = min(64u, vocab - tileRow);
        if (tid < validB) {
            uint bb = tid;
            for (uint lr = 0u; lr < validRows; lr++) {
                uint s = lr >> 4;
                uint rm = lr & 15u;
                threadgroup float* sOs = reinterpret_cast<threadgroup float*>(&sW[s][0]);
                float logit = sOs[rm * 8u + bb] * scale2;
                if (logit >= thresh) {
                    df_topk_insert_tg(smV[bb], smI[bb], kk, logit, int(tileRow + lr));
                    thresh = smV[bb][kk - 1u];
                }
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

// Fast K=32 64x8 (16x8/sg) NVFP4 GEMM reusing sW for epilogue (4.5 KiB TG mem = max occupancy on M4 Pro!).
// grid = (ceil(rows/64), ceil(batch/8), 1), thr = (128, 1, 1).
kernel void dflash_metal_nvfp4_gemm_b8_k32_mma(
    device const uchar* wCodes [[buffer(0)]],
    device const uchar* wScales [[buffer(1)]],
    constant float& wGlobalScale [[buffer(2)]],
    device const half* x [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    constant uint& batch [[buffer(7)]],
    constant half2* lut256 [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint bBase = tg.y * 8u;
    if (bBase >= batch) return;
    uint validB = min(8u, batch - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 32];
    threadgroup half sX[32 * 8];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rBase = tg.x * 64u + sg * 16u;
    uint p32 = cols >> 5, cs = cols >> 1, ss = cols >> 4;
    device const half* xb = x + ulong(bBase) * cols;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint rLocal = lane >> 1;
    uint gLocal = lane & 1u;
    uint gRow = min(rBase + rLocal, rows - 1u);
    device const uchar* rC = wCodes + ulong(gRow) * cs;
    device const uchar* rS = wScales + ulong(gRow) * ss;
    uint bIdx = tid >> 3;
    uint kb = (tid & 7u) << 2;
    for (uint kBlk = 0u; kBlk < p32; kBlk++) {
        uint kBase = kBlk << 5;
        if (bIdx < 8u) {
            if (bIdx < validB) {
                half4 xv = *reinterpret_cast<device const half4*>(xb + ulong(bIdx) * cols + kBase + kb);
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
        }
        uint grp = (kBlk << 1) + gLocal;
        half sc = df_decode_ue4m3_h(rS[grp]);
        uint2 pk = *reinterpret_cast<device const uint2*>(rC + (grp << 3));
        threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sW[sg][rLocal * 32u + gLocal * 16u]);
        d[0] = sLut[pk.x & 255u] * sc;         d[1] = sLut[(pk.x >> 8) & 255u] * sc;
        d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[(pk.x >> 24) & 255u] * sc;
        d[4] = sLut[pk.y & 255u] * sc;         d[5] = sLut[(pk.y >> 8) & 255u] * sc;
        d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[(pk.y >> 24) & 255u] * sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB;
            simdgroup_load(mB, &sX[kk * 8u], 8);
            simdgroup_load(mA0, &sW[sg][kk], 32);
            simdgroup_load(mA1, &sW[sg][8u * 32u + kk], 32);
            simdgroup_multiply_accumulate(acc0, mA0, mB, acc0);
            simdgroup_multiply_accumulate(acc1, mA1, mB, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    simdgroup_store(acc0, sO, 8);
    simdgroup_store(acc1, sO + 64u, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* oBase = out + ulong(bBase) * rows;
    for (uint i = lane; i < 128u; i += 32u) {
        uint rr = rBase + (i >> 3);
        uint bb = i & 7u;
        if (rr < rows && bb < validB) oBase[ulong(bb) * rows + rr] = sO[i] * wGlobalScale;
    }
}

// Helper: K=64 64x8 (16x8/sg) reusing sW for epilogue (9.5 KiB TG mem, half the barriers of K=32!).
kernel void dflash_metal_nvfp4_gemm_b8_k64_mma_noso(
    device const uchar* wCodes [[buffer(0)]],
    device const uchar* wScales [[buffer(1)]],
    constant float& wGlobalScale [[buffer(2)]],
    device const half* x [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    constant uint& batch [[buffer(7)]],
    constant half2* lut256 [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint bBase = tg.y * 8u;
    if (bBase >= batch) return;
    uint validB = min(8u, batch - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[64 * 8];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rBase = tg.x * 64u + sg * 16u;
    df_mma_b8_k64_16r_noso(wCodes, wScales, x + ulong(bBase) * cols, rBase, rows, cols, validB, sLut, sW, sX, sg, lane, tid);
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    device float* oBase = out + ulong(bBase) * rows;
    for (uint i = lane; i < 128u; i += 32u) {
        uint rr = rBase + (i >> 3);
        uint bb = i & 7u;
        if (rr < rows && bb < validB) oBase[ulong(bb) * rows + rr] = sO[i] * wGlobalScale;
    }
}

// Fast batched NVFP4 GEMM for context ingest (16..64 rows, cols % 64 == 0).
// Reuses sW for epilogue (eliminates sO) and packs 4 simdgroups x 16 rows x 32 tokens = 64x32 tile.
// TG mem: sLut(0.5 KiB) + sW(4 KiB) + sX(2 KiB) = 6.5 KiB (4 TGs/core on M4 Pro!).
// grid = (ceil(rows/64), ceil(batch/32), 1), thr = (128, 1, 1).
kernel void dflash_metal_nvfp4_gemm_b32_mma(
    device const uchar* wCodes [[buffer(0)]],
    device const uchar* wScales [[buffer(1)]],
    constant float& wGlobalScale [[buffer(2)]],
    device const half* x [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    constant uint& batch [[buffer(7)]],
    constant half2* lut256 [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint bBase = tg.y * 32u;
    if (bBase >= batch) return;
    uint validB = min(32u, batch - bBase);
    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 32];
    threadgroup half sX[32 * 32];
    sLut[tid] = lut256[tid];
    sLut[tid + 128u] = lut256[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rBase = tg.x * 64u + sg * 16u;
    uint p32 = cols >> 5, cs = cols >> 1, ss = cols >> 4;
    device const half* xb = x + ulong(bBase) * cols;
    device float* ob = out + ulong(bBase) * rows;

    simdgroup_float8x8 acc0[4], acc1[4];
    for (uint bi = 0u; bi < 4u; bi++) {
        acc0[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint rLocal = lane >> 1;
    uint gLocal = lane & 1u;
    uint gRow = min(rBase + rLocal, rows - 1u);
    device const uchar* rC = wCodes + ulong(gRow) * cs;
    device const uchar* rS = wScales + ulong(gRow) * ss;
    for (uint kBlk = 0u; kBlk < p32; kBlk++) {
        uint kBase = kBlk << 5;
        uint bIdx = tid & 31u;
        uint kb0 = (tid >> 5) << 2;
        for (uint pass = 0u; pass < 2u; pass++) {
            uint kb = kb0 + pass * 16u;
            if (bIdx < validB) {
                half4 xv = *reinterpret_cast<device const half4*>(xb + ulong(bIdx) * cols + kBase + kb);
                sX[(kb + 0u) * 32u + bIdx] = xv.x;
                sX[(kb + 1u) * 32u + bIdx] = xv.y;
                sX[(kb + 2u) * 32u + bIdx] = xv.z;
                sX[(kb + 3u) * 32u + bIdx] = xv.w;
            } else {
                sX[(kb + 0u) * 32u + bIdx] = 0.0h;
                sX[(kb + 1u) * 32u + bIdx] = 0.0h;
                sX[(kb + 2u) * 32u + bIdx] = 0.0h;
                sX[(kb + 3u) * 32u + bIdx] = 0.0h;
            }
        }
        uint grp = (kBlk << 1) + gLocal;
        half sc = df_decode_ue4m3_h(rS[grp]);
        uint2 pk = *reinterpret_cast<device const uint2*>(rC + (grp << 3));
        threadgroup half2* d = reinterpret_cast<threadgroup half2*>(&sW[sg][rLocal * 32u + gLocal * 16u]);
        d[0] = sLut[pk.x & 255u] * sc;         d[1] = sLut[(pk.x >> 8) & 255u] * sc;
        d[2] = sLut[(pk.x >> 16) & 255u] * sc; d[3] = sLut[(pk.x >> 24) & 255u] * sc;
        d[4] = sLut[pk.y & 255u] * sc;         d[5] = sLut[(pk.y >> 8) & 255u] * sc;
        d[6] = sLut[(pk.y >> 16) & 255u] * sc; d[7] = sLut[(pk.y >> 24) & 255u] * sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB[4];
            simdgroup_load(mA0, &sW[sg][kk], 32);
            simdgroup_load(mA1, &sW[sg][8u * 32u + kk], 32);
            for (uint bi = 0u; bi < 4u; bi++) simdgroup_load(mB[bi], &sX[kk * 32u + bi * 8u], 32);
            for (uint bi = 0u; bi < 4u; bi++) {
                simdgroup_multiply_accumulate(acc0[bi], mA0, mB[bi], acc0[bi]);
                simdgroup_multiply_accumulate(acc1[bi], mA1, mB[bi], acc1[bi]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    for (uint bi = 0u; bi < 4u; bi++) {
        simdgroup_store(acc0[bi], sO, 8);
        simdgroup_store(acc1[bi], sO + 64u, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 128u; i += 32u) {
            uint rr = rBase + (i >> 3);
            uint bb = bi * 8u + (i & 7u);
            if (rr < rows && bb < validB) ob[ulong(bb) * rows + rr] = sO[i] * wGlobalScale;
        }
        if (bi < 3u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Wave 3 Track 2: Multi-Slot DFlash-2 Kernels (strictly isolated per slot)
// ============================================================================

// Appends nNew context rows into arbitrary (slotIdx, ctxPos) pairs using
// ctxMeta[2*row] = slotIdx, ctxMeta[2*row + 1] = ctxPos.
// grid = (nKV, nNew, 1), thr = (128, 1, 1).
kernel void dflash_metal_k_norm_rope_cache_f16_slots(
    device const float* kIn [[buffer(0)]],
    device const float* vIn [[buffer(1)]],
    device const float* kNorm [[buffer(2)]],
    device half* kCache [[buffer(3)]],
    device half* vCache [[buffer(4)]],
    device const uint* ctxMeta [[buffer(5)]],
    constant uint& nKV [[buffer(6)]],
    constant uint& headDim [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    constant float& ropeTheta [[buffer(9)]],
    constant uint& nNew [[buffer(10)]],
    constant uint& window [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    uint kvh = tg.x;
    uint row = tg.y;
    uint tid = tid3.x;
    if (kvh >= nKV || row >= nNew || headDim == 0u || headDim > 256u || window == 0u) return;

    uint slotIdx = ctxMeta[2u * row];
    uint pos = ctxMeta[2u * row + 1u];
    uint ringSlot = pos % window;
    uint halfDim = headDim >> 1;
    ulong inOff = (ulong(row) * nKV + kvh) * headDim;
    ulong outOff = ((ulong(slotIdx) * window + ringSlot) * nKV + kvh) * headDim;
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

// Normalizes + applies split-half RoPE in-place to S blocks of size blk using each
// slot's own pos = draftMeta[2*s + 1] + localRow.
// grid = (nKV, S * blk, 1), thr = (128, 1, 1).
kernel void dflash_metal_k_norm_rope_blk_slots_f32(
    device float* kBlk [[buffer(0)]],
    device const float* kNorm [[buffer(1)]],
    device const uint* draftMeta [[buffer(2)]],
    constant uint& nKV [[buffer(3)]],
    constant uint& headDim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant float& ropeTheta [[buffer(6)]],
    constant uint& blk [[buffer(7)]],
    constant uint& totalBatch [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    uint kvh = tg.x;
    uint row = tg.y;
    uint tid = tid3.x;
    if (kvh >= nKV || row >= totalBatch || blk == 0u || headDim == 0u || headDim > 256u) return;

    uint s = row / blk;
    uint localRow = row - s * blk;
    uint totalCtx = draftMeta[2u * s + 1u];
    uint pos = totalCtx + localRow;
    uint halfDim = headDim >> 1;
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
    for (uint st = 64u; st > 0u; st >>= 1) {
        if (tid < st) smRed[tid] += smRed[tid + st];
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

// Multi-slot online-softmax non-causal GQA: runs S blocks of size blk (B = S*blk <= 16)
// in ONE dispatch. Each block strictly attends only to its own slot's KV ring slice and
// its own block slice [s*blk .. (s+1)*blk - 1].
// grid = (nQ, S * blk, 1), thr = (128, 1, 1).
kernel void dflash_metal_noncausal_gqa_ctx_slots_f32(
    device const float* q [[buffer(0)]],
    device const half* kCache [[buffer(1)]],
    device const half* vCache [[buffer(2)]],
    device const float* kBlk [[buffer(3)]],
    device const float* vBlk [[buffer(4)]],
    device const float* qNorm [[buffer(5)]],
    device const uint* draftMeta [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant uint& nQ [[buffer(8)]],
    constant uint& nKV [[buffer(9)]],
    constant uint& headDim [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    constant float& ropeTheta [[buffer(12)]],
    constant uint& window [[buffer(13)]],
    constant uint& blk [[buffer(14)]],
    constant uint& totalBatch [[buffer(15)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tg.x;
    uint qRow = tg.y;
    uint tid = tid3.x;
    if (head >= nQ || qRow >= totalBatch || totalBatch == 0u || totalBatch > 16u || blk == 0u || blk > 16u || headDim == 0u || headDim > 256u || window == 0u) return;

    uint s = qRow / blk;
    uint localRow = qRow - s * blk;
    uint slotIdx = draftMeta[2u * s];
    uint totalCtx = draftMeta[2u * s + 1u];

    uint group = nQ / nKV;
    uint kvHead = head / group;
    uint halfDim = headDim >> 1;
    uint qPos = totalCtx + localRow;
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
    ulong slotBase = ulong(slotIdx) * window;
    for (uint p = startPos; p < totalCtx; p++) {
        if (qPos - p >= window) continue;
        uint ringSlot = p % window;
        ulong kvOff = ((slotBase + ringSlot) * nKV + kvHead) * headDim;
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

    uint blkStart = s * blk;
    for (uint kb = 0u; kb < blk; kb++) {
        ulong kvOff = (ulong(blkStart + kb) * nKV + kvHead) * headDim;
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

// Multi-slot dynamic grouped conv with fused optional half output.
// Strictly clamps tap indices inside [slotStart .. slotStart + blkSize - 1].
kernel void dflash_metal_dynamic_conv_f32_h_slots(
    device const float* x [[buffer(0)]],
    device const float* base [[buffer(1)]],
    device const float* delta [[buffer(2)]],
    device float* out [[buffer(3)]],
    device half* outH [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& h [[buffer(6)]],
    constant uint& groupSize [[buffer(7)]],
    constant uint& k [[buffer(8)]],
    constant uint& side [[buffer(9)]],
    constant uint& writeH [[buffer(10)]],
    constant uint& blkSize [[buffer(11)]],
    uint i [[thread_position_in_grid]])
{
    uint total = batch * h;
    if (i >= total || blkSize == 0u) return;
    uint pos = i / h;
    uint ch = i - pos * h;
    uint localPos = pos % blkSize;
    uint nGroups = h / groupSize;
    uint dStride = 2u * k * nGroups;
    uint grp = ch / groupSize;
    float acc = 0.0f;
    for (uint lag = 0u; lag < k && lag <= localPos; lag++) {
        uint tap = side * k + lag;
        float coeff = base[ulong(tap) * h + ch] + delta[ulong(pos) * dStride + tap * nGroups + grp];
        acc = fma(x[ulong(pos - lag) * h + ch], coeff, acc);
    }
    out[i] = acc;
    if (writeH != 0u) outH[i] = half(acc);
}

// Prepares dBlockX [S * blk, hidden] from contiguous anchors [S, hidden] and mask [hidden].
kernel void dflash_metal_prepare_block_multi_f32(
    device const float* anchors [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device float* blockX [[buffer(2)]],
    constant uint& hidden [[buffer(3)]],
    constant uint& numSlots [[buffer(4)]],
    constant uint& blk [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    uint total = numSlots * blk * hidden;
    if (i >= total || blk == 0u) return;
    uint row = i / hidden;
    uint c = i - row * hidden;
    uint s = row / blk;
    uint localRow = row - s * blk;
    blockX[i] = (localRow == 0u) ? anchors[ulong(s) * hidden + c] : mask[c];
}

// Compacts draft-only rows (skipping row 0 anchor of each slot block) from [S*blk, h]
// into contiguous [S*count, h] for final norm / hiddenProj / LM-head top-K.
kernel void dflash_metal_gather_draft_rows_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& hidden [[buffer(2)]],
    constant uint& numSlots [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    uint totalDraft = numSlots * count;
    uint total = totalDraft * hidden;
    if (i >= total || count == 0u) return;
    uint outRow = i / hidden;
    uint c = i - outRow * hidden;
    uint s = outRow / count;
    uint d = outRow - s * count;
    uint inRow = s * (count + 1u) + 1u + d;
    dst[i] = src[ulong(inRow) * hidden + c];
}
