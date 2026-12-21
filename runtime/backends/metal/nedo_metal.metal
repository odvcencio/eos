#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ---- Preserved legacy kernel signatures (tested by nedo_neucodec_msl_test.go) ----

// One thread computes the RMS normalization factor for a contiguous vector.
kernel void nedo_rms_reduce(device const float *x [[buffer(0)]],
                            device float *rms [[buffer(1)]],
                            constant uint &count [[buffer(2)]],
                            constant float &epsilon [[buffer(3)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid != 0 || count == 0) return;
    float sum = 0.0f;
    for (uint i = 0; i < count; ++i) sum += x[i] * x[i];
    rms[0] = sqrt(sum / float(count)) + epsilon;
}

// CSR row aggregation; one thread computes one row/feature pair.
kernel void nedo_csr_aggregate(device const float *values [[buffer(0)]],
                               device const uint *rowPtr [[buffer(1)]],
                               device const uint *colIdx [[buffer(2)]],
                               device float *out [[buffer(3)]],
                               constant uint &rows [[buffer(4)]],
                               constant uint &width [[buffer(5)]],
                               uint tid [[thread_position_in_grid]]) {
    uint row = tid / width, col = tid % width;
    if (row >= rows || width == 0) return;
    uint first = rowPtr[row], end = rowPtr[row + 1];
    float sum = 0.0f;
    for (uint e = first; e < end; ++e) sum += values[size_t(colIdx[e]) * width + col];
    out[size_t(row) * width + col] = end > first ? sum / float(end - first) : 0.0f;
}

// ReLU elementwise activation.
kernel void nedo_mlp_relu(device const float *x [[buffer(0)]],
                          device float *out [[buffer(1)]],
                          constant uint &count [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    if (i < count) out[i] = max(x[i], 0.0f);
}

// Scale an elementwise direction tensor.
kernel void nedo_direction_scale(device const float *direction [[buffer(0)]],
                                 device float *out [[buffer(1)]],
                                 constant uint &count [[buffer(2)]],
                                 constant float &scale [[buffer(3)]],
                                 uint i [[thread_position_in_grid]]) {
    if (i < count) out[i] = direction[i] * scale;
}

// ---- NeDO Metal 4 helpers ----

inline float nedo_gelu_tanh(float x) {
    float x3 = x * x * x;
    float a = 0.7978845608f * (x + 0.044715f * x3);
    a = clamp(a, -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(a));
}

inline float nedo_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float nedo_apply_act(float x, uint act) {
    if (act == 1u) return nedo_gelu_tanh(x);
    if (act == 2u) return max(x, 0.0f);
    if (act == 3u) return nedo_silu(x);
    return x;
}

inline float nedo_clamp(float v, float lo, float hi) {
    if (isnan(v)) return (lo <= 0.0f && hi >= 0.0f) ? 0.0f : lo;
    return clamp(v, lo, hi);
}

inline float nedo_tg_sum256(float v, threadgroup float *smem, uint tid) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    v = simd_sum(v);
    if (lane == 0u) smem[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = 0.0f;
    if (sg == 0u) {
        out = (lane < 8u) ? smem[lane] : 0.0f;
        out = simd_sum(out);
        if (lane == 0u) smem[0] = out;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return smem[0];
}

inline float nedo_tg_max256(float v, threadgroup float *smem, uint tid) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    v = simd_max(v);
    if (lane == 0u) smem[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = 0.0f;
    if (sg == 0u) {
        out = (lane < 8u) ? smem[lane] : 0.0f;
        out = simd_max(out);
        if (lane == 0u) smem[0] = out;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return smem[0];
}

inline void nedo_layernorm_row(
    threadgroup float *row,
    threadgroup float *meanInv,
    device const float *gain,
    device const float *bias,
    uint dim,
    float eps,
    uint tid,
    uint tgSize)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float sum = 0.0f;
        for (uint i = 0u; i < dim; ++i) sum += row[i];
        float mean = sum / float(dim);
        float var = 0.0f;
        for (uint i = 0u; i < dim; ++i) {
            float d = row[i] - mean;
            var += d * d;
        }
        meanInv[0] = mean;
        meanInv[1] = rsqrt(var / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = meanInv[0];
    float inv = meanInv[1];
    for (uint i = tid; i < dim; i += tgSize) {
        row[i] = (row[i] - mean) * inv * gain[i] + bias[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---- Warp-parallel RMS reduce (overflow/underflow safe via max-rescaling) ----
// Launch 1 threadgroup of 256 threads.
kernel void nedo_rms_reduce_warp(
    device const float *x [[buffer(0)]],
    device float *rmsOut [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    constant float &eps [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[8];
    if (count == 0u) {
        if (tid == 0u) rmsOut[0] = eps;
        return;
    }
    float localMax = 0.0f;
    for (uint i = tid; i < count; i += 256u) {
        localMax = max(localMax, fabs(x[i]));
    }
    float mx = nedo_tg_max256(localMax, smem, tid);
    if (mx == 0.0f) {
        if (tid == 0u) rmsOut[0] = eps;
        return;
    }
    float invMx = 1.0f / mx;
    float localSum = 0.0f;
    for (uint i = tid; i < count; i += 256u) {
        float s = x[i] * invMx;
        localSum += s * s;
    }
    float total = nedo_tg_sum256(localSum, smem, tid);
    if (tid == 0u) {
        rmsOut[0] = mx * sqrt(total / float(count)) + eps;
    }
}

// ---- v1/v2/v3 input packing ----
// in layout: [gradCurr (3*N) | gradHist (K*3*N) | dxHist (K*3*N) | rms | scalePrev]
kernel void nedo_pack_v1(
    device const float *in [[buffer(0)]],
    device float *features [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    constant uint &f [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    uint total = n * f;
    if (i >= total) return;
    uint v = i / f;
    uint k = i - v * f;
    uint denomIdx = total + uint(k >= (f + 3u) / 2u);
    float denom = in[denomIdx];
    uint slot = k / 3u;
    uint c = k - slot * 3u;
    features[i] = in[(slot * n + v) * 3u + c] / denom;
}

// ---- v4 curvature stats reduction (1 TG of 256 threads) ----
// stats[0] = rms_g, stats[1] = rms_p, stats[2] = mean_log_h
kernel void nedo_v4_reduce_stats(
    device const float *in [[buffer(0)]],
    device const float *diagH [[buffer(1)]],
    device float *pCurr [[buffer(2)]],
    device float *sqrtDiag [[buffer(3)]],
    device float *logDiag [[buffer(4)]],
    device float *stats [[buffer(5)]],
    constant uint &n [[buffer(6)]],
    constant float &rmsEps [[buffer(7)]],
    constant uint &usePrecond [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[8];
    float localMaxG = 0.0f;
    float localMaxP = 0.0f;
    float localLogSum = 0.0f;

    for (uint i = tid; i < n; i += 256u) {
        float hi = max(diagH[i], 1e-8f);
        float lg = usePrecond ? log(hi) : 0.0f;
        logDiag[i] = lg;
        sqrtDiag[i] = sqrt(hi);
        localLogSum += lg;
        for (uint c = 0u; c < 3u; ++c) {
            float g = in[3u * i + c];
            float p = usePrecond ? (g / hi) : g;
            pCurr[3u * i + c] = p;
            localMaxG = max(localMaxG, fabs(g));
            localMaxP = max(localMaxP, fabs(p));
        }
    }
    float maxG = nedo_tg_max256(localMaxG, smem, tid);
    float maxP = nedo_tg_max256(localMaxP, smem, tid);
    float logSum = nedo_tg_sum256(localLogSum, smem, tid);

    float invMaxG = (maxG > 0.0f) ? (1.0f / maxG) : 0.0f;
    float invMaxP = (maxP > 0.0f) ? (1.0f / maxP) : 0.0f;
    float localSqG = 0.0f;
    float localSqP = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        for (uint c = 0u; c < 3u; ++c) {
            float g = in[3u * i + c] * invMaxG;
            float p = pCurr[3u * i + c] * invMaxP;
            localSqG += g * g;
            localSqP += p * p;
        }
    }
    float sqG = nedo_tg_sum256(localSqG, smem, tid);
    float sqP = nedo_tg_sum256(localSqP, smem, tid);

    if (tid == 0u) {
        float denom = 3.0f * float(n);
        float rmsG = (maxG > 0.0f) ? (maxG * sqrt(sqG / denom)) : 0.0f;
        float rmsP = (maxP > 0.0f) ? (maxP * sqrt(sqP / denom)) : 0.0f;
        stats[0] = rmsG + rmsEps;
        stats[1] = rmsP + rmsEps;
        stats[2] = usePrecond ? (logSum / float(n)) : 0.0f;
        stats[3] = stats[4] = stats[5] = stats[6] = stats[7] = 0.0f;
    }
}

// ---- v4 curvature-preconditioned input packing ----
kernel void nedo_v4_pack_precond(
    device const float *in [[buffer(0)]],
    device const float *diagH [[buffer(1)]],
    device const float *pCurr [[buffer(2)]],
    device const float *logDiag [[buffer(3)]],
    device const float *stats [[buffer(4)]],
    device float *encIn [[buffer(5)]],
    constant uint &n [[buffer(6)]],
    constant uint &kHis [[buffer(7)]],
    constant uint &f [[buffer(8)]],
    constant float &rmsEps [[buffer(9)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float rmsG = stats[0];
    float rmsP = stats[1];
    float meanLogH = stats[2];
    float scalePrev = in[n * f + 1u];
    float dxDenom = scalePrev * rmsP + rmsEps;
    float hi = max(diagH[i], 1e-8f);
    device float *feat = encIn + size_t(i) * f;
    device const float *gradHist = in + 3u * n;
    device const float *dxHist = in + 3u * n + kHis * 3u * n;

    for (uint c = 0u; c < 3u; ++c) {
        feat[c] = pCurr[3u * i + c] / rmsP;
    }
    for (uint slot = 0u; slot < kHis; ++slot) {
        uint hBase = (slot * n + i) * 3u;
        uint gOff = 3u + 3u * slot;
        uint dOff = 3u + 3u * kHis + 3u * slot;
        for (uint c = 0u; c < 3u; ++c) {
            feat[gOff + c] = (gradHist[hBase + c] / hi) / rmsP;
            feat[dOff + c] = dxHist[hBase + c] / dxDenom;
        }
    }
    uint extra = 3u + 6u * kHis;
    for (uint c = 0u; c < 3u; ++c) {
        feat[extra + c] = in[3u * i + c] / rmsG;
    }
    float ld = nedo_clamp(logDiag[i] - meanLogH, -8.0f, 8.0f);
    feat[extra + 3u] = ld * 0.25f;
}

// ---- Global mean over vertices (1 TG per channel, 256 threads) ----
kernel void nedo_global_mean(
    device const float *vIn [[buffer(0)]],
    device float *gMean [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    constant uint &h [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint c [[threadgroup_position_in_grid]])
{
    if (c >= h) return;
    threadgroup float smem[8];
    float acc = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        acc += vIn[size_t(i) * h + c];
    }
    float total = nedo_tg_sum256(acc, smem, tid);
    if (tid == 0u) {
        gMean[c] = (n > 0u) ? (total / float(n)) : 0.0f;
    }
}

// ---- Ordinary LayerNorm (1 TG per vertex, tgSize = ceil(h/32)*32) ----
kernel void nedo_norm(
    device const float *x [[buffer(0)]],
    device const float *gain [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    constant uint &h [[buffer(5)]],
    constant float &eps [[buffer(6)]],
    uint v [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]])
{
    if (v >= n) return;
    threadgroup float row[128];
    threadgroup float meanInv[2];
    for (uint c = tid; c < h; c += tgSize) {
        row[c] = x[size_t(v) * h + c];
    }
    nedo_layernorm_row(row, meanInv, gain, bias, h, eps, tid, tgSize);
    for (uint c = tid; c < h; c += tgSize) {
        y[size_t(v) * h + c] = row[c];
    }
}

// ---- Unified v1/v2/v3/v4 CSR aggregation + LayerNorm (1 TG per vertex) ----
struct NeDOAggParams {
    uint n;
    uint h;
    float eps;
    uint useLap;
    uint useGlob;
    uint useEdgeWeight;
};

kernel void nedo_v4_norm_lap_glob_weighted(
    device const float *vIn [[buffer(0)]],
    device const uint *rowPtr [[buffer(1)]],
    device const uint *colIdx [[buffer(2)]],
    device const float *sqrtDiag [[buffer(3)]],
    device const float *gMean [[buffer(4)]],
    device const float *gain [[buffer(5)]],
    device const float *bias [[buffer(6)]],
    device float *y [[buffer(7)]],
    constant NeDOAggParams &p [[buffer(8)]],
    uint v [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]])
{
    if (v >= p.n) return;
    threadgroup float row[384];
    threadgroup float meanInv[2];
    uint h = p.h;
    uint aggDim = h * (1u + p.useLap + p.useGlob);
    if (tid < h) {
        uint start = rowPtr[v];
        uint end = rowPtr[v + 1u];
        float m = 0.0f;
        if (p.useEdgeWeight) {
            if (start == end) {
                m = vIn[size_t(v) * h + tid];
            } else {
                float wSum = 0.0f;
                float acc = 0.0f;
                for (uint j = start; j < end; ++j) {
                    uint nb = colIdx[j];
                    float wgt = sqrtDiag[nb];
                    wSum += wgt;
                    acc += wgt * vIn[size_t(nb) * h + tid];
                }
                m = (wSum > 0.0f) ? (acc / wSum) : vIn[size_t(v) * h + tid];
            }
        } else if (start != end) {
            float sum = 0.0f;
            for (uint j = start; j < end; ++j) {
                sum += vIn[size_t(colIdx[j]) * h + tid];
            }
            m = sum / float(end - start);
        }
        row[tid] = m;
        if (p.useLap) row[h + tid] = vIn[size_t(v) * h + tid] - m;
        if (p.useGlob) row[h * (1u + p.useLap) + tid] = gMean[tid];
    }
    nedo_layernorm_row(row, meanInv, gain, bias, aggDim, p.eps, tid, tgSize);
    for (uint i = tid; i < aggDim; i += tgSize) {
        y[size_t(v) * aggDim + i] = row[i];
    }
}

// ---- Exact FP32 dense linear + bias + act + optional residual ----
// Weights are row-major [outDim, inDim].
// Grid: (ceil(outDim / 32), ceil(n / 4), 1), Threads: (128, 1, 1).
struct NeDOLinearParams {
    uint n;
    uint inner;
    uint width;
    uint act;         // 0=none, 1=gelu_tanh, 2=relu, 3=silu
    uint hasResidual; // 0/1
};

kernel void nedo_linear_f32(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device const float *residual [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant NeDOLinearParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint r = tgid.y * 4u + sg;
    uint c = tgid.x * 32u + lane;
    if (r >= p.n || c >= p.width) return;

    device const float *xRow = x + size_t(r) * p.inner;
    device const float *wRow = w + size_t(c) * p.inner;
    float acc = bias[c];
    for (uint k = 0u; k < p.inner; ++k) {
        acc += xRow[k] * wRow[k];
    }
    acc = nedo_apply_act(acc, p.act);
    size_t outIdx = size_t(r) * p.width + c;
    if (p.hasResidual) acc += residual[outIdx];
    y[outIdx] = acc;
}

// ---- Tiled simdgroup_half8x8 MMA linear + bias + act(none/GELU/ReLU/SiLU) + residual ----
// y[n, width] = act(x[n, inner] @ wH[width, inner]^T + bias[width]) + residual[n, width]
// Tile: BM=32, BN=32, BK=32, 4 simdgroups (128 threads, 2x2), each SG owns 16x16.
// Grid: (ceil(width / 32), ceil(n / 32), 1), Threads: (128, 1, 1).
kernel void nedo_linear_mma_f32(
    device const float *x [[buffer(0)]],
    device const half *wH [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device const float *residual [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant NeDOLinearParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint SSTR = 40u;

    uint blockM = tgid.y * BM;
    uint blockN = tgid.x * BN;
    if (blockM >= p.n || blockN >= p.width) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sgM = (sg >> 1) * 16u;
    uint sgN = (sg & 1u) * 16u;

    threadgroup half sX[BM * SSTR];
    threadgroup half sW[BN * SSTR];
    threadgroup float sOut[4u * 64u];

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint N = p.n;
    uint K = p.inner;
    uint W = p.width;

    for (uint k0 = 0u; k0 < K; k0 += BK) {
        // 32 * 32 = 1024 elems -> 8 elems per thread.
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint r = idx >> 5;
            uint c = idx & 31u;
            uint gk = k0 + c;
            uint gr = blockM + r;
            sX[r * SSTR + c] = (gr < N && gk < K) ? half(x[size_t(gr) * K + gk]) : half(0.0f);
            uint gw = blockN + r;
            sW[r * SSTR + c] = (gw < W && gk < K) ? wH[size_t(gw) * K + gk] : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 aFrag[2], bFrag[2];
            simdgroup_load(aFrag[0], &sX[(sgM + 0u) * SSTR + kk], SSTR);
            simdgroup_load(aFrag[1], &sX[(sgM + 8u) * SSTR + kk], SSTR);
            simdgroup_load(bFrag[0], &sW[(sgN + 0u) * SSTR + kk], SSTR, ulong2(0, 0), true);
            simdgroup_load(bFrag[1], &sW[(sgN + 8u) * SSTR + kk], SSTR, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], aFrag[0], bFrag[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], aFrag[0], bFrag[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], aFrag[1], bFrag[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], aFrag[1], bFrag[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *myOut = &sOut[sg * 64u];
    for (uint i = 0u; i < 2u; ++i) {
        uint tileM = blockM + sgM + i * 8u;
        if (tileM >= N) break;
        for (uint j = 0u; j < 2u; ++j) {
            uint tileN = blockN + sgN + j * 8u;
            if (tileN >= W) break;
            simdgroup_store(acc[i][j], myOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                uint rr = e >> 3;
                uint cc = e & 7u;
                uint gm = tileM + rr;
                uint gn = tileN + cc;
                if (gm < N && gn < W) {
                    float v = nedo_apply_act(myOut[e] + bias[gn], p.act);
                    size_t outIdx = size_t(gm) * W + gn;
                    if (p.hasResidual) v += residual[outIdx];
                    y[outIdx] = v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Wider tile for larger meshes: BM=64, BN=64, BK=32, 4 simdgroups (128 threads, 2x2).
// Each simdgroup owns 32x32 (4x4 simdgroup_float8x8 accumulators).
kernel void nedo_linear_mma64_f32(
    device const float *x [[buffer(0)]],
    device const half *wH [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device const float *residual [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant NeDOLinearParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint SSTR = 40u;

    uint blockM = tgid.y * BM;
    uint blockN = tgid.x * BN;
    if (blockM >= p.n || blockN >= p.width) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sgM = (sg >> 1) * 32u;
    uint sgN = (sg & 1u) * 32u;

    threadgroup half sX[BM * SSTR];
    threadgroup half sW[BN * SSTR];
    threadgroup float sOut[4u * 64u];

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint N = p.n;
    uint K = p.inner;
    uint W = p.width;

    for (uint k0 = 0u; k0 < K; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint r = idx >> 5;
            uint c = idx & 31u;
            uint gk = k0 + c;
            uint gr = blockM + r;
            sX[r * SSTR + c] = (gr < N && gk < K) ? half(x[size_t(gr) * K + gk]) : half(0.0f);
            uint gw = blockN + r;
            sW[r * SSTR + c] = (gw < W && gk < K) ? wH[size_t(gw) * K + gk] : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 aFrag[4], bFrag[4];
            simdgroup_load(aFrag[0], &sX[(sgM + 0u) * SSTR + kk], SSTR);
            simdgroup_load(aFrag[1], &sX[(sgM + 8u) * SSTR + kk], SSTR);
            simdgroup_load(aFrag[2], &sX[(sgM + 16u) * SSTR + kk], SSTR);
            simdgroup_load(aFrag[3], &sX[(sgM + 24u) * SSTR + kk], SSTR);
            simdgroup_load(bFrag[0], &sW[(sgN + 0u) * SSTR + kk], SSTR, ulong2(0, 0), true);
            simdgroup_load(bFrag[1], &sW[(sgN + 8u) * SSTR + kk], SSTR, ulong2(0, 0), true);
            simdgroup_load(bFrag[2], &sW[(sgN + 16u) * SSTR + kk], SSTR, ulong2(0, 0), true);
            simdgroup_load(bFrag[3], &sW[(sgN + 24u) * SSTR + kk], SSTR, ulong2(0, 0), true);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], aFrag[i], bFrag[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *myOut = &sOut[sg * 64u];
    for (uint i = 0u; i < 4u; ++i) {
        uint tileM = blockM + sgM + i * 8u;
        if (tileM >= N) break;
        for (uint j = 0u; j < 4u; ++j) {
            uint tileN = blockN + sgN + j * 8u;
            if (tileN >= W) break;
            simdgroup_store(acc[i][j], myOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                uint rr = e >> 3;
                uint cc = e & 7u;
                uint gm = tileM + rr;
                uint gn = tileN + cc;
                if (gm < N && gn < W) {
                    float v = nedo_apply_act(myOut[e] + bias[gn], p.act);
                    size_t outIdx = size_t(gm) * W + gn;
                    if (p.hasResidual) v += residual[outIdx];
                    y[outIdx] = v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---- Scale head (1 TG, tgSize = ceil(h/32)*32) ----
struct NeDOScaleParams {
    uint n;
    uint f;
    uint h;
    float eps;
    float limit;
    float low;
    float high;
};

kernel void nedo_scale(
    device const float *v [[buffer(0)]],
    device const float *in [[buffer(1)]],
    device const float *gain [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device const float *w1 [[buffer(4)]], // row-major [h, h]
    device const float *b1 [[buffer(5)]],
    device const float *w2 [[buffer(6)]], // [h]
    device const float *b2 [[buffer(7)]], // [1]
    device float *out [[buffer(8)]],
    constant NeDOScaleParams &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]])
{
    threadgroup float row[128];
    threadgroup float hidden[128];
    threadgroup float meanInv[2];
    uint h = p.h;
    uint n = p.n;
    if (tid < h) {
        float acc = 0.0f;
        for (uint j = 0u; j < n; ++j) {
            acc += v[size_t(j) * h + tid];
        }
        row[tid] = acc / float(n);
    }
    nedo_layernorm_row(row, meanInv, gain, bias, h, p.eps, tid, tgSize);
    if (tid < h) {
        float acc = b1[tid];
        device const float *wRow = w1 + size_t(tid) * h;
        for (uint i = 0u; i < h; ++i) {
            acc += wRow[i] * row[i];
        }
        hidden[tid] = nedo_gelu_tanh(acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float delta = b2[0];
        for (uint i = 0u; i < h; ++i) {
            delta += w2[i] * hidden[i];
        }
        delta = nedo_clamp(delta, -p.limit, p.limit);
        out[3u * n + 1u] = delta;
        out[3u * n] = nedo_clamp(in[n * p.f + 1u] * exp(delta), p.low, p.high);
    }
}

// ---- Output heads ----
kernel void nedo_output_v1(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]], // row-major [3, h]
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    constant uint &h [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n * 3u) return;
    uint r = i / 3u;
    uint c = i - r * 3u;
    float acc = bias[c];
    device const float *wRow = w + size_t(c) * h;
    device const float *xRow = x + size_t(r) * h;
    for (uint k = 0u; k < h; ++k) acc += wRow[k] * xRow[k];
    out[i] = acc * out[n * 3u];
}

kernel void nedo_output_local_scale(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]], // row-major [4, h]
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    constant uint &h [[buffer(5)]],
    constant float &localScaleMax [[buffer(6)]],
    uint v [[thread_position_in_grid]])
{
    if (v >= n) return;
    device const float *xRow = x + size_t(v) * h;
    float d0 = bias[0], d1 = bias[1], d2 = bias[2], d3 = bias[3];
    for (uint k = 0u; k < h; ++k) {
        float xk = xRow[k];
        d0 += w[0u * h + k] * xk;
        d1 += w[1u * h + k] * xk;
        d2 += w[2u * h + k] * xk;
        d3 += w[3u * h + k] * xk;
    }
    float a = nedo_clamp(d3, -localScaleMax, localScaleMax);
    float eff = out[n * 3u] * exp(a);
    out[3u * v + 0u] = eff * d0;
    out[3u * v + 1u] = eff * d1;
    out[3u * v + 2u] = eff * d2;
}

kernel void nedo_v4_output_newton_skip(
    device const float *dirRaw [[buffer(0)]],
    device const float *pCurr [[buffer(1)]],
    device const float *sNew [[buffer(2)]],
    device const float *rmsP [[buffer(3)]],
    constant float &localScaleMax [[buffer(4)]],
    device float *dxOut [[buffer(5)]],
    constant uint &n [[buffer(6)]],
    uint v [[thread_position_in_grid]])
{
    if (v >= n) return;
    device const float *raw = dirRaw + size_t(v) * 5u;
    float a = nedo_clamp(raw[3], -localScaleMax, localScaleMax);
    float u = sNew[0] * exp(a);
    float r4 = nedo_clamp(raw[4], -12.0f, 12.0f);
    float alpha = 0.5f / (1.0f + exp(-r4));
    float rp = rmsP[0];
    dxOut[3u * v + 0u] = u * rp * raw[0] - alpha * pCurr[3u * v + 0u];
    dxOut[3u * v + 1u] = u * rp * raw[1] - alpha * pCurr[3u * v + 1u];
    dxOut[3u * v + 2u] = u * rp * raw[2] - alpha * pCurr[3u * v + 2u];
}
