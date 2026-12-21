#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// ---------------------------------------------------------------------------
// Complete RecurrentMoE-35B-A3B Resident Metal 4 Kernel Library
// Covers:
//   - ResidualMix (4-stream hyper-connection RMSNorm + Q4 down/up + sigmoid)
//   - Group-64 Q4 batched matvec (DeltaNet, IndexedAttn, PLE, ResidualMix, VocabHead)
//   - Gated DeltaNet (conv1d k=4 + L2 Q/K + decay/beta + FP32/FP16 recurrence + output gate)
//   - IndexedAttention (Q/K RMSNorm + RoPE + FP32/FP16 KV append + GQA online-softmax + Q-gate)
//   - Per-Layer Embeddings (PLE norm + signed-sqrt sigmoid gate + n-gram conv + history shift)
//   - BF16 Router Top-K selection & BF16 Shared Expert (SwiGLU + sigmoid gate)
//   - TQ3 3-bit Hadamard MoE (1-barrier 128-pt FWHT rotate, fused SwiGLU+rotate,
//     2-rows/simdgroup TQ3 matvec with FP32 & log8 norms, weighted reduction)
//   - On-GPU exact Top-64 + shift-invariant online-softmax (max, logZ, entropy)
//     + compact SelectedLogits gather + greedy argmax
//   - 5.31 MiB Path A BF16 Multi-LoRA (per-slot GPU pointer table, shared-expert gate scaling)
// ---------------------------------------------------------------------------

inline float q4_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float q4_bf16(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float q4_softplus(float x) {
    return x > 20.0f ? x : (x < -20.0f ? exp(x) : log(1.0f + exp(x)));
}

// ---------------------------------------------------------------------------
// 1. Stream Seeding & ResidualMix (4-stream hyper-connections)
// ---------------------------------------------------------------------------

struct SeedParams {
    uint hidden;
    uint width; // streams * hidden
};

kernel void eos_rmoe_seed_streams(
        device const float *input [[buffer(0)]],
        device float *streams [[buffer(1)]],
        constant SeedParams &p [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x;
    uint tok = gid.y;
    if (col >= p.width) return;
    streams[size_t(tok) * p.width + col] = input[size_t(tok) * p.hidden + (col % p.hidden)];
}

struct InjectParams {
    uint hidden;
    uint streams;
};

kernel void eos_rmoe_inject_streams(
        device float *streams [[buffer(0)]],
        device const float *update [[buffer(1)]],
        device const float *gates [[buffer(2)]],
        constant InjectParams &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x;
    uint tok = gid.y;
    uint width = p.streams * p.hidden;
    if (col >= width) return;
    uint s = col / p.hidden;
    uint h = col % p.hidden;
    float g = gates[size_t(tok) * p.streams + s];
    streams[size_t(tok) * width + col] += g * update[size_t(tok) * p.hidden + h];
}

struct ResidualNormParams {
    uint hidden;
    uint streams;
    float eps;
    uint hasPendingInject;
};

// Grid: (streams, batch, 1), Threadgroup: (256, 1, 1)
// Vectorized float4 RMSNorm + optional fused injection: keeps v0/v1 in registers across the
// reduction (ZERO second DRAM read of streams!).
kernel void eos_rmoe_residual_add_norm(
        device float *streams [[buffer(0)]],
        device const float *pendingUpdate [[buffer(1)]],
        device const float *pendingGates [[buffer(2)]],
        device const float *normWeight [[buffer(3)]],
        device float *normedOut [[buffer(4)]],
        constant ResidualNormParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint stream = tgid.x;
    uint tok = tgid.y;
    uint width = p.streams * p.hidden;
    size_t base = size_t(tok) * width + size_t(stream) * p.hidden;
    size_t normBase = size_t(stream) * p.hidden;

    float g = p.hasPendingInject ? pendingGates[size_t(tok) * p.streams + stream] : 0.0f;
    threadgroup float warpSq[8];
    threadgroup float invRms;
    uint warp = tid >> 5;
    uint lane = tid & 31;

    if (p.hidden == 2048u) {
        // Fast register-resident float4 path (512 float4s / 256 threads = 2 float4s/thread, 0 re-reads!)
        device float4 *s4 = reinterpret_cast<device float4 *>(streams + base);
        device const float4 *u4 = reinterpret_cast<device const float4 *>(pendingUpdate + size_t(tok) * 2048u);
        device const float4 *w4 = reinterpret_cast<device const float4 *>(normWeight + normBase);
        device float4 *o4 = reinterpret_cast<device float4 *>(normedOut + base);
        float4 v0 = s4[tid];
        float4 v1 = s4[tid + 256u];
        if (p.hasPendingInject) {
            v0 = fma(g, u4[tid], v0);
            v1 = fma(g, u4[tid + 256u], v1);
            s4[tid] = v0;
            s4[tid + 256u] = v1;
        }
        float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) warpSq[warp] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = (warpSq[0] + warpSq[1]) + (warpSq[2] + warpSq[3])
                        + (warpSq[4] + warpSq[5]) + (warpSq[6] + warpSq[7]);
            invRms = rsqrt(total * (1.0f / 2048.0f) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = invRms;
        o4[tid] = (v0 * sc) * w4[tid];
        o4[tid + 256u] = (v1 * sc) * w4[tid + 256u];
        return;
    }

    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256u) {
        float v = streams[base + i];
        if (p.hasPendingInject) {
            v = fma(g, pendingUpdate[size_t(tok) * p.hidden + i], v);
            streams[base + i] = v;
        }
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0u) warpSq[warp] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint w = 0u; w < 8u; ++w) total += warpSq[w];
        invRms = rsqrt(total / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = invRms;
    for (uint i = tid; i < p.hidden; i += 256u) {
        normedOut[base + i] = (streams[base + i] * scale) * normWeight[normBase + i];
    }
}

struct ResidualActParams {
    uint rank;
    uint streams;
};

kernel void eos_rmoe_residual_activate_low(
        device float *low [[buffer(0)]],
        constant ResidualActParams &p [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x;
    uint tok = gid.y;
    if (col >= p.rank) return;
    size_t idx = size_t(tok) * p.rank + col;
    float x = low[idx] / float(p.streams);
    low[idx] = x * q4_sigmoid(x);
}

struct ResidualCombineParams {
    uint hidden;
    uint streams;
    uint hasInjection; // reused as batch token count for batched residual_injection_gate
};

// Grid: ((hidden+255)/256, batch, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_residual_combine(
        device const float *normed [[buffer(0)]],
        device const float *weights [[buffer(1)]],
        device float *mixed [[buffer(2)]],
        constant ResidualCombineParams &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint h = gid.x;
    uint tok = gid.y;
    if (h >= p.hidden) return;
    uint width = p.streams * p.hidden;
    size_t base = size_t(tok) * width;
    float acc = 0.0f;
    for (uint s = 0; s < p.streams; ++s) {
        size_t off = base + size_t(s) * p.hidden + h;
        acc = fma(q4_sigmoid(weights[off]), normed[off], acc);
    }
    mixed[size_t(tok) * p.hidden + h] = acc / float(p.streams);
}

// Batched vectorized float4 ResidualMix injection gate!
// Reads injWeight[s, 0..width-1] ONCE across up to 8 tokens (cuts DRAM reads 8x at B=8/16!).
// Grid: (streams, (batch+7)/8, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_residual_injection_gate(
        device const float *normed [[buffer(0)]],
        device const float *injWeight [[buffer(1)]], // [streams, width] FP32
        device float *gatesOut [[buffer(2)]],
        constant ResidualCombineParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint s = tgid.x;
    uint tBase = tgid.y * 8u;
    uint batch = p.hasInjection;
    uint cnt = (tBase < batch) ? min(8u, batch - tBase) : 0u;
    if (cnt == 0u) return;

    uint width = p.streams * p.hidden;
    uint width4 = width >> 2;
    device const float4 *w4 = reinterpret_cast<device const float4 *>(injWeight + size_t(s) * width);
    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(normed);
    device const float4 *x0 = xBase4 + size_t(tBase + 0u) * width4;
    device const float4 *x1 = xBase4 + size_t(tBase + (cnt > 1u ? 1u : 0u)) * width4;
    device const float4 *x2 = xBase4 + size_t(tBase + (cnt > 2u ? 2u : 0u)) * width4;
    device const float4 *x3 = xBase4 + size_t(tBase + (cnt > 3u ? 3u : 0u)) * width4;
    device const float4 *x4p = xBase4 + size_t(tBase + (cnt > 4u ? 4u : 0u)) * width4;
    device const float4 *x5 = xBase4 + size_t(tBase + (cnt > 5u ? 5u : 0u)) * width4;
    device const float4 *x6 = xBase4 + size_t(tBase + (cnt > 6u ? 6u : 0u)) * width4;
    device const float4 *x7 = xBase4 + size_t(tBase + (cnt > 7u ? 7u : 0u)) * width4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint i = tid; i < width4; i += 256u) {
        float4 wv = w4[i];
        a0 += dot(wv, x0[i]);
        if (cnt > 1u) a1 += dot(wv, x1[i]);
        if (cnt > 2u) a2 += dot(wv, x2[i]);
        if (cnt > 3u) a3 += dot(wv, x3[i]);
        if (cnt > 4u) a4 += dot(wv, x4p[i]);
        if (cnt > 5u) a5 += dot(wv, x5[i]);
        if (cnt > 6u) a6 += dot(wv, x6[i]);
        if (cnt > 7u) a7 += dot(wv, x7[i]);
    }
    a0 = simd_sum(a0);
    if (cnt > 1u) a1 = simd_sum(a1);
    if (cnt > 2u) a2 = simd_sum(a2);
    if (cnt > 3u) a3 = simd_sum(a3);
    if (cnt > 4u) a4 = simd_sum(a4);
    if (cnt > 5u) a5 = simd_sum(a5);
    if (cnt > 6u) a6 = simd_sum(a6);
    if (cnt > 7u) a7 = simd_sum(a7);

    threadgroup float shSum[8 * 8];
    uint warp = tid >> 5;
    uint lane = tid & 31;
    if (lane == 0u) {
        shSum[0u * 8u + warp] = a0;
        shSum[1u * 8u + warp] = a1;
        shSum[2u * 8u + warp] = a2;
        shSum[3u * 8u + warp] = a3;
        shSum[4u * 8u + warp] = a4;
        shSum[5u * 8u + warp] = a5;
        shSum[6u * 8u + warp] = a6;
        shSum[7u * 8u + warp] = a7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < cnt) {
        uint off = tid * 8u;
        float total = (shSum[off + 0u] + shSum[off + 1u]) + (shSum[off + 2u] + shSum[off + 3u])
                    + (shSum[off + 4u] + shSum[off + 5u]) + (shSum[off + 6u] + shSum[off + 7u]);
        gatesOut[size_t(tBase + tid) * p.streams + s] = 2.0f * q4_sigmoid(total / float(p.streams));
    }
}

// ---------------------------------------------------------------------------
// 2. Group-64 Q4 Batched MatVec (128-bit uint4 loads, uchar4 unpack,
//    compile-time register-only BT=1/4/8 tiles, optional fused ResidualMix SiLU)
//    Layout: [codes: rows * (cols/2) bytes][scales: rows * (cols/64) floats]
// ---------------------------------------------------------------------------

struct Q4MatVecParams {
    uint rows;
    uint cols;
    uint tokens;
    uint inputOffsetWords;
    uint outputOffsetWords;
    float residualActInvStreams; // 0.0f = plain linear; > 0.0f = apply (y*inv)*sigmoid(y*inv)
};

inline float q4_dot8(uint q, float4 a, float4 b) {
    uchar4 bytes = as_type<uchar4>(q);
    float4 lo = float4(bytes & uchar4(15)) - 8.0f;
    float4 hi = float4(bytes >> 4) - 8.0f;
    return dot(lo, float4(a.x, a.z, b.x, b.z)) + dot(hi, float4(a.y, a.w, b.y, b.w));
}

inline float q4_post_act(float v, float invStreams) {
    if (invStreams == 0.0f) return v;
    float x = v * invStreams;
    return x * q4_sigmoid(x);
}

// B=1 specialized: 2 rows per simdgroup (8 rows per 128-thread threadgroup),
// shares input vector x in registers across both rows, 128-bit uint4 weight loads!
// Grid: ((rows+7)/8, 1, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_q4_matvec_b1(
        device const uint *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Q4MatVecParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint lane = tid & 31;
    uint row0 = tgid.x * 8 + 2 * (tid >> 5);
    if (row0 >= p.rows) return;
    bool valid1 = (row0 + 1) < p.rows;
    uint row1 = valid1 ? (row0 + 1) : row0;

    uint wordsPerRow = p.cols >> 3;
    uint groupsPerRow = p.cols >> 6;
    device const uint *p0 = weight + size_t(row0) * wordsPerRow;
    device const uint *p1 = weight + size_t(row1) * wordsPerRow;
    device const float *scalesBase = reinterpret_cast<device const float *>(weight + size_t(p.rows) * wordsPerRow);
    device const float *sc0 = scalesBase + size_t(row0) * groupsPerRow;
    device const float *sc1 = scalesBase + size_t(row1) * groupsPerRow;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(input + p.inputOffsetWords);

    float sum0 = 0.0f, sum1 = 0.0f;
    if ((p.cols & 1023u) == 0u) {
        uint vec4PerRow = p.cols >> 5; // 32 nibbles per uint4 (multiple of 32)
        device const uint4 *p0v = reinterpret_cast<device const uint4 *>(p0);
        device const uint4 *p1v = reinterpret_cast<device const uint4 *>(p1);
        for (uint v = lane; v < vec4PerRow; v += 32) {
            uint4 q0 = p0v[v];
            float s0 = sc0[v >> 1];
            uint xOff = v << 3;
            float4 x0 = x4[xOff + 0], x1 = x4[xOff + 1];
            float4 x2 = x4[xOff + 2], x3 = x4[xOff + 3];
            float4 x4v = x4[xOff + 4], x5 = x4[xOff + 5];
            float4 x6 = x4[xOff + 6], x7 = x4[xOff + 7];
            float d0 = q4_dot8(q0.x, x0, x1) + q4_dot8(q0.y, x2, x3)
                     + q4_dot8(q0.z, x4v, x5) + q4_dot8(q0.w, x6, x7);
            sum0 = fma(d0, s0, sum0);
            if (valid1) {
                uint4 q1 = p1v[v];
                float s1 = sc1[v >> 1];
                float d1 = q4_dot8(q1.x, x0, x1) + q4_dot8(q1.y, x2, x3)
                         + q4_dot8(q1.z, x4v, x5) + q4_dot8(q1.w, x6, x7);
                sum1 = fma(d1, s1, sum1);
            }
        }
    } else {
        for (uint i = lane; i < wordsPerRow; i += 32) {
            float4 a = x4[2 * i], b = x4[2 * i + 1];
            sum0 = fma(q4_dot8(p0[i], a, b), sc0[i >> 3], sum0);
            if (valid1) {
                sum1 = fma(q4_dot8(p1[i], a, b), sc1[i >> 3], sum1);
            }
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (lane == 0) {
        output[p.outputOffsetWords + row0] = q4_post_act(sum0, p.residualActInvStreams);
        if (valid1) {
            output[p.outputOffsetWords + row1] = q4_post_act(sum1, p.residualActInvStreams);
        }
    }
}

// B=1 4-warp Split-K specialized Q4 MatVec for small-row large-col matrices
// (ResMix.Down [256x8192] -> 128 tgs instead of 32 tail-wave tgs, DeltaNet.a/b [32x2048] -> 16 tgs!).
// ZERO barriers inside K loop, 2 rows per 128-thread threadgroup, 128-bit uint4 loads!
// Grid: ((rows+1)/2, 1, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_q4_matvec_b1_small(
        device const uint *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Q4MatVecParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint row0 = tgid.x * 2u;
    if (row0 >= p.rows) return;
    bool valid1 = (row0 + 1u) < p.rows;
    uint row1 = valid1 ? (row0 + 1u) : row0;

    uint wordsPerRow = p.cols >> 3;
    uint groupsPerRow = p.cols >> 6;
    uint vec4PerRow = p.cols >> 5;
    device const uint4 *p0v = reinterpret_cast<device const uint4 *>(weight + size_t(row0) * wordsPerRow);
    device const uint4 *p1v = reinterpret_cast<device const uint4 *>(weight + size_t(row1) * wordsPerRow);
    device const float *scalesBase = reinterpret_cast<device const float *>(weight + size_t(p.rows) * wordsPerRow);
    device const float *sc0 = scalesBase + size_t(row0) * groupsPerRow;
    device const float *sc1 = scalesBase + size_t(row1) * groupsPerRow;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(input + p.inputOffsetWords);

    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint v = warp * 32u + lane; v < vec4PerRow; v += 128u) {
        uint4 q0 = p0v[v];
        float s0 = sc0[v >> 1];
        uint xOff = v << 3;
        float4 x0 = x4[xOff + 0], x1 = x4[xOff + 1];
        float4 x2 = x4[xOff + 2], x3 = x4[xOff + 3];
        float4 x4v = x4[xOff + 4], x5 = x4[xOff + 5];
        float4 x6 = x4[xOff + 6], x7 = x4[xOff + 7];
        float d0 = q4_dot8(q0.x, x0, x1) + q4_dot8(q0.y, x2, x3)
                 + q4_dot8(q0.z, x4v, x5) + q4_dot8(q0.w, x6, x7);
        sum0 = fma(d0, s0, sum0);
        if (valid1) {
            uint4 q1 = p1v[v];
            float s1 = sc1[v >> 1];
            float d1 = q4_dot8(q1.x, x0, x1) + q4_dot8(q1.y, x2, x3)
                     + q4_dot8(q1.z, x4v, x5) + q4_dot8(q1.w, x6, x7);
            sum1 = fma(d1, s1, sum1);
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    threadgroup float sh0[4], sh1[4];
    if (lane == 0u) {
        sh0[warp] = sum0;
        sh1[warp] = sum1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        output[p.outputOffsetWords + row0] = q4_post_act((sh0[0] + sh0[1]) + (sh0[2] + sh0[3]), p.residualActInvStreams);
        if (valid1) {
            output[p.outputOffsetWords + row1] = q4_post_act((sh1[0] + sh1[1]) + (sh1[2] + sh1[3]), p.residualActInvStreams);
        }
    }
}

// Single-unpack half4 B=2 Q4 MatVec (for MTP-1 B=2 speculative verification!):
// 2 rows/simdgroup (8 rows/tg, identical grid to B=1!), unpacks each uint4 ONCE into half4,
// dots against BOTH tokens in 2x-rate FP16 ALU with ZERO TG mem and ZERO barriers!
inline void q4_dot8_b2_h(uint q,
        half4 x0e, half4 x0o, half4 x1e, half4 x1o,
        thread half &a0, thread half &a1) {
    uchar4 b = as_type<uchar4>(q);
    half4 we = half4(b & uchar4(15)) - 8.0h;
    half4 wo = half4(b >> 4) - 8.0h;
    a0 += dot(we, x0e) + dot(wo, x0o);
    a1 += dot(we, x1e) + dot(wo, x1o);
}

kernel void eos_rmoe_q4_matvec_b2_b4(
        device const uint *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Q4MatVecParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint lane = tid & 31;
    uint row0 = tgid.x * 8u + 2u * (tid >> 5);
    if (row0 >= p.rows) return;
    bool valid1 = (row0 + 1u) < p.rows;
    uint row1 = valid1 ? (row0 + 1u) : row0;

    uint wordsPerRow = p.cols >> 3;
    uint groupsPerRow = p.cols >> 6;
    device const uint *pk0 = weight + size_t(row0) * wordsPerRow;
    device const uint *pk1 = weight + size_t(row1) * wordsPerRow;
    device const float *scalesBase = reinterpret_cast<device const float *>(weight + size_t(p.rows) * wordsPerRow);
    device const float *sc0 = scalesBase + size_t(row0) * groupsPerRow;
    device const float *sc1 = scalesBase + size_t(row1) * groupsPerRow;
    uint stride4 = p.cols >> 2;
    device const float4 *x0 = reinterpret_cast<device const float4 *>(input + p.inputOffsetWords);
    device const float4 *x1 = x0 + stride4;

    float r0t0 = 0.0f, r0t1 = 0.0f, r1t0 = 0.0f, r1t1 = 0.0f;
    if ((p.cols & 1023u) == 0u) {
        uint vec4PerRow = p.cols >> 5;
        device const uint4 *p0v = reinterpret_cast<device const uint4 *>(pk0);
        device const uint4 *p1v = reinterpret_cast<device const uint4 *>(pk1);
        for (uint v = lane; v < vec4PerRow; v += 32u) {
            uint4 q0 = p0v[v];
            float s0 = sc0[v >> 1];
            uint xo = v << 3;
            half4 a0 = half4(x0[xo+0]), b0 = half4(x0[xo+1]);
            half4 a1 = half4(x1[xo+0]), b1 = half4(x1[xo+1]);
            half4 x0e0 = half4(a0.x, a0.z, b0.x, b0.z), x0o0 = half4(a0.y, a0.w, b0.y, b0.w);
            half4 x1e0 = half4(a1.x, a1.z, b1.x, b1.z), x1o0 = half4(a1.y, a1.w, b1.y, b1.w);

            a0 = half4(x0[xo+2]); b0 = half4(x0[xo+3]);
            a1 = half4(x1[xo+2]); b1 = half4(x1[xo+3]);
            half4 x0e1 = half4(a0.x, a0.z, b0.x, b0.z), x0o1 = half4(a0.y, a0.w, b0.y, b0.w);
            half4 x1e1 = half4(a1.x, a1.z, b1.x, b1.z), x1o1 = half4(a1.y, a1.w, b1.y, b1.w);

            a0 = half4(x0[xo+4]); b0 = half4(x0[xo+5]);
            a1 = half4(x1[xo+4]); b1 = half4(x1[xo+5]);
            half4 x0e2 = half4(a0.x, a0.z, b0.x, b0.z), x0o2 = half4(a0.y, a0.w, b0.y, b0.w);
            half4 x1e2 = half4(a1.x, a1.z, b1.x, b1.z), x1o2 = half4(a1.y, a1.w, b1.y, b1.w);

            a0 = half4(x0[xo+6]); b0 = half4(x0[xo+7]);
            a1 = half4(x1[xo+6]); b1 = half4(x1[xo+7]);
            half4 x0e3 = half4(a0.x, a0.z, b0.x, b0.z), x0o3 = half4(a0.y, a0.w, b0.y, b0.w);
            half4 x1e3 = half4(a1.x, a1.z, b1.x, b1.z), x1o3 = half4(a1.y, a1.w, b1.y, b1.w);

            half d0t0 = 0.0h, d0t1 = 0.0h;
            q4_dot8_b2_h(q0.x, x0e0, x0o0, x1e0, x1o0, d0t0, d0t1);
            q4_dot8_b2_h(q0.y, x0e1, x0o1, x1e1, x1o1, d0t0, d0t1);
            q4_dot8_b2_h(q0.z, x0e2, x0o2, x1e2, x1o2, d0t0, d0t1);
            q4_dot8_b2_h(q0.w, x0e3, x0o3, x1e3, x1o3, d0t0, d0t1);
            r0t0 = fma(float(d0t0), s0, r0t0);
            r0t1 = fma(float(d0t1), s0, r0t1);

            if (valid1) {
                uint4 q1 = p1v[v];
                float s1 = sc1[v >> 1];
                half d1t0 = 0.0h, d1t1 = 0.0h;
                q4_dot8_b2_h(q1.x, x0e0, x0o0, x1e0, x1o0, d1t0, d1t1);
                q4_dot8_b2_h(q1.y, x0e1, x0o1, x1e1, x1o1, d1t0, d1t1);
                q4_dot8_b2_h(q1.z, x0e2, x0o2, x1e2, x1o2, d1t0, d1t1);
                q4_dot8_b2_h(q1.w, x0e3, x0o3, x1e3, x1o3, d1t0, d1t1);
                r1t0 = fma(float(d1t0), s1, r1t0);
                r1t1 = fma(float(d1t1), s1, r1t1);
            }
        }
    } else {
        for (uint i = lane; i < wordsPerRow; i += 32u) {
            uint xo = i << 1;
            half4 a0 = half4(x0[xo]), b0 = half4(x0[xo+1]);
            half4 a1 = half4(x1[xo]), b1 = half4(x1[xo+1]);
            half4 x0e = half4(a0.x, a0.z, b0.x, b0.z), x0o = half4(a0.y, a0.w, b0.y, b0.w);
            half4 x1e = half4(a1.x, a1.z, b1.x, b1.z), x1o = half4(a1.y, a1.w, b1.y, b1.w);
            float s0 = sc0[i >> 3];
            half d0t0 = 0.0h, d0t1 = 0.0h;
            q4_dot8_b2_h(pk0[i], x0e, x0o, x1e, x1o, d0t0, d0t1);
            r0t0 = fma(float(d0t0), s0, r0t0); r0t1 = fma(float(d0t1), s0, r0t1);
            if (valid1) {
                float s1 = sc1[i >> 3];
                half d1t0 = 0.0h, d1t1 = 0.0h;
                q4_dot8_b2_h(pk1[i], x0e, x0o, x1e, x1o, d1t0, d1t1);
                r1t0 = fma(float(d1t0), s1, r1t0); r1t1 = fma(float(d1t1), s1, r1t1);
            }
        }
    }
    r0t0 = simd_sum(r0t0); r0t1 = simd_sum(r0t1);
    r1t0 = simd_sum(r1t0); r1t1 = simd_sum(r1t1);
    if (lane == 0u) {
        output[p.outputOffsetWords + row0] = q4_post_act(r0t0, p.residualActInvStreams);
        output[p.outputOffsetWords + size_t(p.rows) + row0] = q4_post_act(r0t1, p.residualActInvStreams);
        if (valid1) {
            output[p.outputOffsetWords + row1] = q4_post_act(r1t0, p.residualActInvStreams);
            output[p.outputOffsetWords + size_t(p.rows) + row1] = q4_post_act(r1t1, p.residualActInvStreams);
        }
    }
}

// 4-warp Split-K single-unpack half4 B=2 Q4 MatVec for small-row large-col matrices
// (ResMix.Down [256x8192] -> 128 tgs, 2 rows/tg!).
kernel void eos_rmoe_q4_matvec_b2_b4_small(
        device const uint *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Q4MatVecParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint row0 = tgid.x * 2u;
    if (row0 >= p.rows) return;
    bool valid1 = (row0 + 1u) < p.rows;
    uint row1 = valid1 ? (row0 + 1u) : row0;

    uint wordsPerRow = p.cols >> 3;
    uint groupsPerRow = p.cols >> 6;
    uint vec4PerRow = p.cols >> 5;
    device const uint4 *p0v = reinterpret_cast<device const uint4 *>(weight + size_t(row0) * wordsPerRow);
    device const uint4 *p1v = reinterpret_cast<device const uint4 *>(weight + size_t(row1) * wordsPerRow);
    device const float *scalesBase = reinterpret_cast<device const float *>(weight + size_t(p.rows) * wordsPerRow);
    device const float *sc0 = scalesBase + size_t(row0) * groupsPerRow;
    device const float *sc1 = scalesBase + size_t(row1) * groupsPerRow;
    uint stride4 = p.cols >> 2;
    device const float4 *x0 = reinterpret_cast<device const float4 *>(input + p.inputOffsetWords);
    device const float4 *x1 = x0 + stride4;

    float r0t0 = 0.0f, r0t1 = 0.0f, r1t0 = 0.0f, r1t1 = 0.0f;
    for (uint v = warp * 32u + lane; v < vec4PerRow; v += 128u) {
        uint4 q0 = p0v[v];
        float s0 = sc0[v >> 1];
        uint xo = v << 3;
        half4 a0 = half4(x0[xo+0]), b0 = half4(x0[xo+1]);
        half4 a1 = half4(x1[xo+0]), b1 = half4(x1[xo+1]);
        half4 x0e0 = half4(a0.x, a0.z, b0.x, b0.z), x0o0 = half4(a0.y, a0.w, b0.y, b0.w);
        half4 x1e0 = half4(a1.x, a1.z, b1.x, b1.z), x1o0 = half4(a1.y, a1.w, b1.y, b1.w);

        a0 = half4(x0[xo+2]); b0 = half4(x0[xo+3]);
        a1 = half4(x1[xo+2]); b1 = half4(x1[xo+3]);
        half4 x0e1 = half4(a0.x, a0.z, b0.x, b0.z), x0o1 = half4(a0.y, a0.w, b0.y, b0.w);
        half4 x1e1 = half4(a1.x, a1.z, b1.x, b1.z), x1o1 = half4(a1.y, a1.w, b1.y, b1.w);

        a0 = half4(x0[xo+4]); b0 = half4(x0[xo+5]);
        a1 = half4(x1[xo+4]); b1 = half4(x1[xo+5]);
        half4 x0e2 = half4(a0.x, a0.z, b0.x, b0.z), x0o2 = half4(a0.y, a0.w, b0.y, b0.w);
        half4 x1e2 = half4(a1.x, a1.z, b1.x, b1.z), x1o2 = half4(a1.y, a1.w, b1.y, b1.w);

        a0 = half4(x0[xo+6]); b0 = half4(x0[xo+7]);
        a1 = half4(x1[xo+6]); b1 = half4(x1[xo+7]);
        half4 x0e3 = half4(a0.x, a0.z, b0.x, b0.z), x0o3 = half4(a0.y, a0.w, b0.y, b0.w);
        half4 x1e3 = half4(a1.x, a1.z, b1.x, b1.z), x1o3 = half4(a1.y, a1.w, b1.y, b1.w);

        half d0t0 = 0.0h, d0t1 = 0.0h;
        q4_dot8_b2_h(q0.x, x0e0, x0o0, x1e0, x1o0, d0t0, d0t1);
        q4_dot8_b2_h(q0.y, x0e1, x0o1, x1e1, x1o1, d0t0, d0t1);
        q4_dot8_b2_h(q0.z, x0e2, x0o2, x1e2, x1o2, d0t0, d0t1);
        q4_dot8_b2_h(q0.w, x0e3, x0o3, x1e3, x1o3, d0t0, d0t1);
        r0t0 = fma(float(d0t0), s0, r0t0); r0t1 = fma(float(d0t1), s0, r0t1);

        if (valid1) {
            uint4 q1 = p1v[v];
            float s1 = sc1[v >> 1];
            half d1t0 = 0.0h, d1t1 = 0.0h;
            q4_dot8_b2_h(q1.x, x0e0, x0o0, x1e0, x1o0, d1t0, d1t1);
            q4_dot8_b2_h(q1.y, x0e1, x0o1, x1e1, x1o1, d1t0, d1t1);
            q4_dot8_b2_h(q1.z, x0e2, x0o2, x1e2, x1o2, d1t0, d1t1);
            q4_dot8_b2_h(q1.w, x0e3, x0o3, x1e3, x1o3, d1t0, d1t1);
            r1t0 = fma(float(d1t0), s1, r1t0); r1t1 = fma(float(d1t1), s1, r1t1);
        }
    }
    r0t0 = simd_sum(r0t0); r0t1 = simd_sum(r0t1);
    r1t0 = simd_sum(r1t0); r1t1 = simd_sum(r1t1);
    threadgroup float sh[4][4];
    if (lane == 0u) {
        sh[0][warp] = r0t0; sh[1][warp] = r0t1;
        sh[2][warp] = r1t0; sh[3][warp] = r1t1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        output[p.outputOffsetWords + row0] = q4_post_act((sh[0][0] + sh[0][1]) + (sh[0][2] + sh[0][3]), p.residualActInvStreams);
        output[p.outputOffsetWords + size_t(p.rows) + row0] = q4_post_act((sh[1][0] + sh[1][1]) + (sh[1][2] + sh[1][3]), p.residualActInvStreams);
        if (valid1) {
            output[p.outputOffsetWords + row1] = q4_post_act((sh[2][0] + sh[2][1]) + (sh[2][2] + sh[2][3]), p.residualActInvStreams);
            output[p.outputOffsetWords + size_t(p.rows) + row1] = q4_post_act((sh[3][0] + sh[3][1]) + (sh[3][2] + sh[3][3]), p.residualActInvStreams);
        }
    }
}

// Pre-pack [2, cols] FP32 activations ONCE into [cols/8, 4] interleaved half4:
//   [x0e, x0o, x1e, x1o] per 8 columns -> eliminates ALL per-row FP32->FP16 casts & swizzles
//   and slashes register pressure 8x in B=2 Q4 projections and VocabHead!
// Grid: ((cols/8 + 63)/64, 1, 1), Threadgroup: (64, 1, 1)
struct PackB2Params {
    uint cols;
    uint inputOffsetWords;
};

struct PackBXParams {
    uint cols;
    uint tokens; // 1..8
    uint inputOffsetWords;
};

// Pre-pack [tokens, cols] FP32 activations ONCE into [cols/8, 16] interleaved half4:
//   stride 16 half4 per 8-col group -> [t0e, t0o, t1e, t1o, ..., t7e, t7o] in 1 cache line!
// Grid: ((cols/8 + 63)/64, tokens, 1), Threadgroup: (64, 1, 1)
kernel void eos_rmoe_pack_bx(
        device const float *input [[buffer(0)]],
        device half4 *packedOut [[buffer(1)]],
        constant PackBXParams &p [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint num8 = p.cols >> 3;
    uint g = gid.x;
    uint t = gid.y;
    if (g >= num8 || t >= p.tokens) return;
    uint stride4 = p.cols >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(input + p.inputOffsetWords) + size_t(t) * stride4;
    uint xo = g << 1;
    half4 a = half4(x4[xo]), b = half4(x4[xo + 1u]);
    device half4 *dst = packedOut + (size_t(g) << 4) + (t << 1);
    dst[0] = half4(a.x, a.z, b.x, b.z);
    dst[1] = half4(a.y, a.w, b.y, b.w);
}

inline void q4_dot8_bx_h(uint q, device const half4 *xb, uint toks, thread half *d) {
    uchar4 bytes = as_type<uchar4>(q);
    half4 lo = half4(bytes & uchar4(15)) - 8.0h;
    half4 hi = half4(bytes >> 4) - 8.0h;
    d[0] += dot(lo, xb[0]) + dot(hi, xb[1]);
    if (toks > 1u) d[1] += dot(lo, xb[2]) + dot(hi, xb[3]);
    if (toks > 2u) d[2] += dot(lo, xb[4]) + dot(hi, xb[5]);
    if (toks > 3u) d[3] += dot(lo, xb[6]) + dot(hi, xb[7]);
    if (toks > 4u) d[4] += dot(lo, xb[8]) + dot(hi, xb[9]);
    if (toks > 5u) d[5] += dot(lo, xb[10]) + dot(hi, xb[11]);
    if (toks > 6u) d[6] += dot(lo, xb[12]) + dot(hi, xb[13]);
    if (toks > 7u) d[7] += dot(lo, xb[14]) + dot(hi, xb[15]);
}

// 4-warp Split-K pre-packed half4 B=1..8 Q4 MatVec for small-row large-col matrices (ResMix.Down).
// 1 row/TG -> 256 TGs for ResMix.Down [256x8192], ZERO loop barriers, 128-bit uint4 loads!
// Grid: (rows, 1, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_q4_matvec_b8_packed_small(
        device const uint *weight [[buffer(0)]],
        device const half4 *packedX [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Q4MatVecParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint row = tgid.x;
    if (row >= p.rows) return;
    uint toks = p.tokens;

    uint wordsPerRow = p.cols >> 3;
    uint groupsPerRow = p.cols >> 6;
    uint vec4PerRow = p.cols >> 5;
    device const uint4 *pv = reinterpret_cast<device const uint4 *>(weight + size_t(row) * wordsPerRow);
    device const float *sc = reinterpret_cast<device const float *>(weight + size_t(p.rows) * wordsPerRow)
                           + size_t(row) * groupsPerRow;

    float r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint v = warp * 32u + lane; v < vec4PerRow; v += 128u) {
        uint4 q = pv[v];
        float s = sc[v >> 1];
        size_t xb = size_t(v) << 6;
        half d[8] = {0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h};
        q4_dot8_bx_h(q.x, packedX + xb + 0u, toks, d);
        q4_dot8_bx_h(q.y, packedX + xb + 16u, toks, d);
        q4_dot8_bx_h(q.z, packedX + xb + 32u, toks, d);
        q4_dot8_bx_h(q.w, packedX + xb + 48u, toks, d);
        r[0] = fma(float(d[0]), s, r[0]);
        if (toks > 1u) r[1] = fma(float(d[1]), s, r[1]);
        if (toks > 2u) r[2] = fma(float(d[2]), s, r[2]);
        if (toks > 3u) r[3] = fma(float(d[3]), s, r[3]);
        if (toks > 4u) r[4] = fma(float(d[4]), s, r[4]);
        if (toks > 5u) r[5] = fma(float(d[5]), s, r[5]);
        if (toks > 6u) r[6] = fma(float(d[6]), s, r[6]);
        if (toks > 7u) r[7] = fma(float(d[7]), s, r[7]);
    }
    r[0] = simd_sum(r[0]);
    if (toks > 1u) r[1] = simd_sum(r[1]);
    if (toks > 2u) r[2] = simd_sum(r[2]);
    if (toks > 3u) r[3] = simd_sum(r[3]);
    if (toks > 4u) r[4] = simd_sum(r[4]);
    if (toks > 5u) r[5] = simd_sum(r[5]);
    if (toks > 6u) r[6] = simd_sum(r[6]);
    if (toks > 7u) r[7] = simd_sum(r[7]);
    threadgroup float sh[8][4];
    if (lane == 0u) {
        for (uint t = 0u; t < toks; ++t) {
            sh[t][warp] = r[t];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < toks) {
        float tot = (sh[tid][0] + sh[tid][1]) + (sh[tid][2] + sh[tid][3]);
        output[p.outputOffsetWords + size_t(tid) * p.rows + row] = q4_post_act(tot, p.residualActInvStreams);
    }
}

kernel void eos_rmoe_pack_b2_x(
        device const float *input [[buffer(0)]],
        device half4 *packedOut [[buffer(1)]],
        constant PackB2Params &p [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    uint num8 = p.cols >> 3;
    if (gid >= num8) return;
    uint stride4 = p.cols >> 2;
    device const float4 *x0 = reinterpret_cast<device const float4 *>(input + p.inputOffsetWords);
    device const float4 *x1 = x0 + stride4;
    uint xo = gid << 1;
    half4 a0 = half4(x0[xo]), b0 = half4(x0[xo + 1u]);
    half4 a1 = half4(x1[xo]), b1 = half4(x1[xo + 1u]);
    device half4 *dst = packedOut + (gid << 2);
    dst[0] = half4(a0.x, a0.z, b0.x, b0.z);
    dst[1] = half4(a0.y, a0.w, b0.y, b0.w);
    dst[2] = half4(a1.x, a1.z, b1.x, b1.z);
    dst[3] = half4(a1.y, a1.w, b1.y, b1.w);
}

// Low-register streaming pre-packed half4 B=2 Q4 MatVec (8 live half4 regs vs 64, 0 casts/swizzles!).
// Grid: ((rows+7)/8, 1, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_q4_matvec_b2_packed(
        device const uint *weight [[buffer(0)]],
        device const half4 *packedX [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Q4MatVecParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint lane = tid & 31;
    uint row0 = tgid.x * 8u + 2u * (tid >> 5);
    if (row0 >= p.rows) return;
    bool valid1 = (row0 + 1u) < p.rows;
    uint row1 = valid1 ? (row0 + 1u) : row0;

    uint wordsPerRow = p.cols >> 3;
    uint groupsPerRow = p.cols >> 6;
    device const uint *pk0 = weight + size_t(row0) * wordsPerRow;
    device const uint *pk1 = weight + size_t(row1) * wordsPerRow;
    device const float *scalesBase = reinterpret_cast<device const float *>(weight + size_t(p.rows) * wordsPerRow);
    device const float *sc0 = scalesBase + size_t(row0) * groupsPerRow;
    device const float *sc1 = scalesBase + size_t(row1) * groupsPerRow;

    float r0t0 = 0.0f, r0t1 = 0.0f, r1t0 = 0.0f, r1t1 = 0.0f;
    if ((p.cols & 1023u) == 0u) {
        uint vec4PerRow = p.cols >> 5;
        device const uint4 *p0v = reinterpret_cast<device const uint4 *>(pk0);
        device const uint4 *p1v = reinterpret_cast<device const uint4 *>(pk1);
        for (uint v = lane; v < vec4PerRow; v += 32u) {
            uint4 q0 = p0v[v];
            uint4 q1 = valid1 ? p1v[v] : uint4(0u);
            float s0 = sc0[v >> 1];
            float s1 = valid1 ? sc1[v >> 1] : 0.0f;
            uint xb = v << 4;
            half d0t0 = 0.0h, d0t1 = 0.0h, d1t0 = 0.0h, d1t1 = 0.0h;

            half4 x0e = packedX[xb + 0u], x0o = packedX[xb + 1u], x1e = packedX[xb + 2u], x1o = packedX[xb + 3u];
            q4_dot8_b2_h(q0.x, x0e, x0o, x1e, x1o, d0t0, d0t1);
            if (valid1) q4_dot8_b2_h(q1.x, x0e, x0o, x1e, x1o, d1t0, d1t1);

            x0e = packedX[xb + 4u]; x0o = packedX[xb + 5u]; x1e = packedX[xb + 6u]; x1o = packedX[xb + 7u];
            q4_dot8_b2_h(q0.y, x0e, x0o, x1e, x1o, d0t0, d0t1);
            if (valid1) q4_dot8_b2_h(q1.y, x0e, x0o, x1e, x1o, d1t0, d1t1);

            x0e = packedX[xb + 8u]; x0o = packedX[xb + 9u]; x1e = packedX[xb + 10u]; x1o = packedX[xb + 11u];
            q4_dot8_b2_h(q0.z, x0e, x0o, x1e, x1o, d0t0, d0t1);
            if (valid1) q4_dot8_b2_h(q1.z, x0e, x0o, x1e, x1o, d1t0, d1t1);

            x0e = packedX[xb + 12u]; x0o = packedX[xb + 13u]; x1e = packedX[xb + 14u]; x1o = packedX[xb + 15u];
            q4_dot8_b2_h(q0.w, x0e, x0o, x1e, x1o, d0t0, d0t1);
            if (valid1) q4_dot8_b2_h(q1.w, x0e, x0o, x1e, x1o, d1t0, d1t1);

            r0t0 = fma(float(d0t0), s0, r0t0);
            r0t1 = fma(float(d0t1), s0, r0t1);
            if (valid1) {
                r1t0 = fma(float(d1t0), s1, r1t0);
                r1t1 = fma(float(d1t1), s1, r1t1);
            }
        }
    } else {
        for (uint i = lane; i < wordsPerRow; i += 32u) {
            uint xb = i << 2;
            half4 x0e = packedX[xb + 0u], x0o = packedX[xb + 1u], x1e = packedX[xb + 2u], x1o = packedX[xb + 3u];
            half d0t0 = 0.0h, d0t1 = 0.0h;
            q4_dot8_b2_h(pk0[i], x0e, x0o, x1e, x1o, d0t0, d0t1);
            float s0 = sc0[i >> 3];
            r0t0 = fma(float(d0t0), s0, r0t0);
            r0t1 = fma(float(d0t1), s0, r0t1);
            if (valid1) {
                half d1t0 = 0.0h, d1t1 = 0.0h;
                q4_dot8_b2_h(pk1[i], x0e, x0o, x1e, x1o, d1t0, d1t1);
                float s1 = sc1[i >> 3];
                r1t0 = fma(float(d1t0), s1, r1t0);
                r1t1 = fma(float(d1t1), s1, r1t1);
            }
        }
    }
    r0t0 = simd_sum(r0t0); r0t1 = simd_sum(r0t1);
    r1t0 = simd_sum(r1t0); r1t1 = simd_sum(r1t1);
    if (lane == 0u) {
        output[p.outputOffsetWords + row0] = q4_post_act(r0t0, p.residualActInvStreams);
        output[p.outputOffsetWords + size_t(p.rows) + row0] = q4_post_act(r0t1, p.residualActInvStreams);
        if (valid1) {
            output[p.outputOffsetWords + row1] = q4_post_act(r1t0, p.residualActInvStreams);
            output[p.outputOffsetWords + size_t(p.rows) + row1] = q4_post_act(r1t1, p.residualActInvStreams);
        }
    }
}

// 4-warp Split-K pre-packed half4 B=2 Q4 MatVec for small-row large-col matrices (ResMix.Down, DeltaNet.a/b).
// Grid: ((rows+1)/2, 1, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_q4_matvec_b2_packed_small(
        device const uint *weight [[buffer(0)]],
        device const half4 *packedX [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Q4MatVecParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint row0 = tgid.x * 2u;
    if (row0 >= p.rows) return;
    bool valid1 = (row0 + 1u) < p.rows;
    uint row1 = valid1 ? (row0 + 1u) : row0;

    uint wordsPerRow = p.cols >> 3;
    uint groupsPerRow = p.cols >> 6;
    uint vec4PerRow = p.cols >> 5;
    device const uint4 *p0v = reinterpret_cast<device const uint4 *>(weight + size_t(row0) * wordsPerRow);
    device const uint4 *p1v = reinterpret_cast<device const uint4 *>(weight + size_t(row1) * wordsPerRow);
    device const float *scalesBase = reinterpret_cast<device const float *>(weight + size_t(p.rows) * wordsPerRow);
    device const float *sc0 = scalesBase + size_t(row0) * groupsPerRow;
    device const float *sc1 = scalesBase + size_t(row1) * groupsPerRow;

    float r0t0 = 0.0f, r0t1 = 0.0f, r1t0 = 0.0f, r1t1 = 0.0f;
    for (uint v = warp * 32u + lane; v < vec4PerRow; v += 128u) {
        uint4 q0 = p0v[v];
        uint4 q1 = valid1 ? p1v[v] : uint4(0u);
        float s0 = sc0[v >> 1];
        float s1 = valid1 ? sc1[v >> 1] : 0.0f;
        uint xb = v << 4;
        half d0t0 = 0.0h, d0t1 = 0.0h, d1t0 = 0.0h, d1t1 = 0.0h;

        half4 x0e = packedX[xb + 0u], x0o = packedX[xb + 1u], x1e = packedX[xb + 2u], x1o = packedX[xb + 3u];
        q4_dot8_b2_h(q0.x, x0e, x0o, x1e, x1o, d0t0, d0t1);
        if (valid1) q4_dot8_b2_h(q1.x, x0e, x0o, x1e, x1o, d1t0, d1t1);

        x0e = packedX[xb + 4u]; x0o = packedX[xb + 5u]; x1e = packedX[xb + 6u]; x1o = packedX[xb + 7u];
        q4_dot8_b2_h(q0.y, x0e, x0o, x1e, x1o, d0t0, d0t1);
        if (valid1) q4_dot8_b2_h(q1.y, x0e, x0o, x1e, x1o, d1t0, d1t1);

        x0e = packedX[xb + 8u]; x0o = packedX[xb + 9u]; x1e = packedX[xb + 10u]; x1o = packedX[xb + 11u];
        q4_dot8_b2_h(q0.z, x0e, x0o, x1e, x1o, d0t0, d0t1);
        if (valid1) q4_dot8_b2_h(q1.z, x0e, x0o, x1e, x1o, d1t0, d1t1);

        x0e = packedX[xb + 12u]; x0o = packedX[xb + 13u]; x1e = packedX[xb + 14u]; x1o = packedX[xb + 15u];
        q4_dot8_b2_h(q0.w, x0e, x0o, x1e, x1o, d0t0, d0t1);
        if (valid1) q4_dot8_b2_h(q1.w, x0e, x0o, x1e, x1o, d1t0, d1t1);

        r0t0 = fma(float(d0t0), s0, r0t0); r0t1 = fma(float(d0t1), s0, r0t1);
        if (valid1) { r1t0 = fma(float(d1t0), s1, r1t0); r1t1 = fma(float(d1t1), s1, r1t1); }
    }
    r0t0 = simd_sum(r0t0); r0t1 = simd_sum(r0t1);
    r1t0 = simd_sum(r1t0); r1t1 = simd_sum(r1t1);
    threadgroup float sh[4][4];
    if (lane == 0u) {
        sh[0][warp] = r0t0; sh[1][warp] = r0t1;
        sh[2][warp] = r1t0; sh[3][warp] = r1t1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        output[p.outputOffsetWords + row0] = q4_post_act((sh[0][0] + sh[0][1]) + (sh[0][2] + sh[0][3]), p.residualActInvStreams);
        output[p.outputOffsetWords + size_t(p.rows) + row0] = q4_post_act((sh[1][0] + sh[1][1]) + (sh[1][2] + sh[1][3]), p.residualActInvStreams);
        if (valid1) {
            output[p.outputOffsetWords + row1] = q4_post_act((sh[2][0] + sh[2][1]) + (sh[2][2] + sh[2][3]), p.residualActInvStreams);
            output[p.outputOffsetWords + size_t(p.rows) + row1] = q4_post_act((sh[3][0] + sh[3][1]) + (sh[3][2] + sh[3][3]), p.residualActInvStreams);
        }
    }
}

// Persistent Fused Greedy VocabHead (ZERO logitsBuf DRAM write + ZERO argmax_partial read!):
// Matches VocabPick layout in recurrent_moe_resident_moe.metal byte-for-byte.
struct Q4VocabPick {
    float score;
    int token;
    int invalid;
};

struct VocabGreedyParams {
    uint rows;
    uint cols;
    uint inputOffsetWords;
    uint blocks;
};

inline Q4VocabPick q4_vpick_merge(Q4VocabPick a, Q4VocabPick b) {
    int inv = min(a.invalid, b.invalid);
    if (b.score > a.score || (b.score == a.score && b.token < a.token)) a = b;
    a.invalid = inv;
    return a;
}

// Grid: (blocks, 1, 1), Threadgroup: (128, 1, 1) -> persistent B=1 Q4 VocabHead + Fused Argmax!
kernel void eos_rmoe_vocab_greedy_b1(
        device const uint *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device Q4VocabPick *partial [[buffer(2)]],
        constant VocabGreedyParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    const int sentinel = 0x7fffffff;
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint wordsPerRow = p.cols >> 3;
    uint groupsPerRow = p.cols >> 6;
    device const float *scalesBase = reinterpret_cast<device const float *>(weight + size_t(p.rows) * wordsPerRow);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(input + p.inputOffsetWords);

    Q4VocabPick best = {-INFINITY, sentinel, sentinel};
    uint rowsPerTG = ((p.rows + p.blocks - 1u) / p.blocks + 7u) & ~7u;
    uint tgStart = tgid.x * rowsPerTG;
    uint tgEnd = min(p.rows, tgStart + rowsPerTG);
    if ((p.cols & 1023u) == 0u) {
        uint vec4PerRow = p.cols >> 5;
        for (uint row0 = tgStart + 2u * warp; row0 < tgEnd; row0 += 8u) {
            bool valid1 = (row0 + 1u) < p.rows;
            uint row1 = valid1 ? (row0 + 1u) : row0;
            device const uint4 *p0v = reinterpret_cast<device const uint4 *>(weight + size_t(row0) * wordsPerRow);
            device const uint4 *p1v = reinterpret_cast<device const uint4 *>(weight + size_t(row1) * wordsPerRow);
            device const float *sc0 = scalesBase + size_t(row0) * groupsPerRow;
            device const float *sc1 = scalesBase + size_t(row1) * groupsPerRow;
            float sum0 = 0.0f, sum1 = 0.0f;
            for (uint v = lane; v < vec4PerRow; v += 32u) {
                uint4 q0 = p0v[v];
                float s0 = sc0[v >> 1];
                uint xOff = v << 3;
                float4 x0 = x4[xOff + 0], x1 = x4[xOff + 1];
                float4 x2 = x4[xOff + 2], x3 = x4[xOff + 3];
                float4 x4v = x4[xOff + 4], x5 = x4[xOff + 5];
                float4 x6 = x4[xOff + 6], x7 = x4[xOff + 7];
                float d0 = q4_dot8(q0.x, x0, x1) + q4_dot8(q0.y, x2, x3)
                         + q4_dot8(q0.z, x4v, x5) + q4_dot8(q0.w, x6, x7);
                sum0 = fma(d0, s0, sum0);
                if (valid1) {
                    uint4 q1 = p1v[v];
                    float s1 = sc1[v >> 1];
                    float d1 = q4_dot8(q1.x, x0, x1) + q4_dot8(q1.y, x2, x3)
                             + q4_dot8(q1.z, x4v, x5) + q4_dot8(q1.w, x6, x7);
                    sum1 = fma(d1, s1, sum1);
                }
            }
            sum0 = simd_sum(sum0);
            sum1 = simd_sum(sum1);
            if (lane == 0u) {
                if (isfinite(sum0)) best = q4_vpick_merge(best, {sum0, int(row0), sentinel});
                else best.invalid = min(best.invalid, int(row0));
                if (valid1) {
                    if (isfinite(sum1)) best = q4_vpick_merge(best, {sum1, int(row1), sentinel});
                    else best.invalid = min(best.invalid, int(row1));
                }
            }
        }
    } else {
        for (uint row0 = tgStart + 2u * warp; row0 < tgEnd; row0 += 8u) {
            bool valid1 = (row0 + 1u) < p.rows;
            uint row1 = valid1 ? (row0 + 1u) : row0;
            device const uint *p0 = weight + size_t(row0) * wordsPerRow;
            device const uint *p1 = weight + size_t(row1) * wordsPerRow;
            device const float *sc0 = scalesBase + size_t(row0) * groupsPerRow;
            device const float *sc1 = scalesBase + size_t(row1) * groupsPerRow;
            float sum0 = 0.0f, sum1 = 0.0f;
            for (uint i = lane; i < wordsPerRow; i += 32u) {
                float4 a = x4[2u * i], b = x4[2u * i + 1u];
                sum0 = fma(q4_dot8(p0[i], a, b), sc0[i >> 3], sum0);
                if (valid1) sum1 = fma(q4_dot8(p1[i], a, b), sc1[i >> 3], sum1);
            }
            sum0 = simd_sum(sum0);
            sum1 = simd_sum(sum1);
            if (lane == 0u) {
                if (isfinite(sum0)) best = q4_vpick_merge(best, {sum0, int(row0), sentinel});
                else best.invalid = min(best.invalid, int(row0));
                if (valid1) {
                    if (isfinite(sum1)) best = q4_vpick_merge(best, {sum1, int(row1), sentinel});
                    else best.invalid = min(best.invalid, int(row1));
                }
            }
        }
    }
    threadgroup Q4VocabPick sh[4];
    if (lane == 0u) sh[warp] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        Q4VocabPick p01 = q4_vpick_merge(sh[0], sh[1]);
        Q4VocabPick p23 = q4_vpick_merge(sh[2], sh[3]);
        partial[tgid.x] = q4_vpick_merge(p01, p23);
    }
}

// Grid: (blocks, 1, 1), Threadgroup: (128, 1, 1) -> persistent pre-packed B=2 Q4 VocabHead + Fused Argmax!
// Zero logitsBuf DRAM writes, zero argmax_partial pass, 8 live half4 regs -> full memory bandwidth at B=2!
kernel void eos_rmoe_vocab_greedy_b2(
        device const uint *weight [[buffer(0)]],
        device const half4 *packedX [[buffer(1)]],
        device Q4VocabPick *partial [[buffer(2)]],
        constant VocabGreedyParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    const int sentinel = 0x7fffffff;
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint wordsPerRow = p.cols >> 3;
    uint groupsPerRow = p.cols >> 6;
    device const float *scalesBase = reinterpret_cast<device const float *>(weight + size_t(p.rows) * wordsPerRow);

    Q4VocabPick best0 = {-INFINITY, sentinel, sentinel};
    Q4VocabPick best1 = {-INFINITY, sentinel, sentinel};
    uint rowsPerTG = ((p.rows + p.blocks - 1u) / p.blocks + 7u) & ~7u;
    uint tgStart = tgid.x * rowsPerTG;
    uint tgEnd = min(p.rows, tgStart + rowsPerTG);
    if ((p.cols & 1023u) == 0u) {
        uint vec4PerRow = p.cols >> 5;
        for (uint row0 = tgStart + 2u * warp; row0 < tgEnd; row0 += 8u) {
            bool valid1 = (row0 + 1u) < p.rows;
            uint row1 = valid1 ? (row0 + 1u) : row0;
            device const uint4 *p0v = reinterpret_cast<device const uint4 *>(weight + size_t(row0) * wordsPerRow);
            device const uint4 *p1v = reinterpret_cast<device const uint4 *>(weight + size_t(row1) * wordsPerRow);
            device const float *sc0 = scalesBase + size_t(row0) * groupsPerRow;
            device const float *sc1 = scalesBase + size_t(row1) * groupsPerRow;
            float r0t0 = 0.0f, r0t1 = 0.0f, r1t0 = 0.0f, r1t1 = 0.0f;
            for (uint v = lane; v < vec4PerRow; v += 32u) {
                uint4 q0 = p0v[v];
                uint4 q1 = valid1 ? p1v[v] : uint4(0u);
                float s0 = sc0[v >> 1];
                float s1 = valid1 ? sc1[v >> 1] : 0.0f;
                uint xb = v << 4;
                half d0t0 = 0.0h, d0t1 = 0.0h, d1t0 = 0.0h, d1t1 = 0.0h;

                half4 x0e = packedX[xb + 0u], x0o = packedX[xb + 1u], x1e = packedX[xb + 2u], x1o = packedX[xb + 3u];
                q4_dot8_b2_h(q0.x, x0e, x0o, x1e, x1o, d0t0, d0t1);
                if (valid1) q4_dot8_b2_h(q1.x, x0e, x0o, x1e, x1o, d1t0, d1t1);

                x0e = packedX[xb + 4u]; x0o = packedX[xb + 5u]; x1e = packedX[xb + 6u]; x1o = packedX[xb + 7u];
                q4_dot8_b2_h(q0.y, x0e, x0o, x1e, x1o, d0t0, d0t1);
                if (valid1) q4_dot8_b2_h(q1.y, x0e, x0o, x1e, x1o, d1t0, d1t1);

                x0e = packedX[xb + 8u]; x0o = packedX[xb + 9u]; x1e = packedX[xb + 10u]; x1o = packedX[xb + 11u];
                q4_dot8_b2_h(q0.z, x0e, x0o, x1e, x1o, d0t0, d0t1);
                if (valid1) q4_dot8_b2_h(q1.z, x0e, x0o, x1e, x1o, d1t0, d1t1);

                x0e = packedX[xb + 12u]; x0o = packedX[xb + 13u]; x1e = packedX[xb + 14u]; x1o = packedX[xb + 15u];
                q4_dot8_b2_h(q0.w, x0e, x0o, x1e, x1o, d0t0, d0t1);
                if (valid1) q4_dot8_b2_h(q1.w, x0e, x0o, x1e, x1o, d1t0, d1t1);

                r0t0 = fma(float(d0t0), s0, r0t0);
                r0t1 = fma(float(d0t1), s0, r0t1);
                if (valid1) {
                    r1t0 = fma(float(d1t0), s1, r1t0);
                    r1t1 = fma(float(d1t1), s1, r1t1);
                }
            }
            r0t0 = simd_sum(r0t0); r0t1 = simd_sum(r0t1);
            r1t0 = simd_sum(r1t0); r1t1 = simd_sum(r1t1);
            if (lane == 0u) {
                if (isfinite(r0t0)) best0 = q4_vpick_merge(best0, {r0t0, int(row0), sentinel});
                else best0.invalid = min(best0.invalid, int(row0));
                if (isfinite(r0t1)) best1 = q4_vpick_merge(best1, {r0t1, int(row0), sentinel});
                else best1.invalid = min(best1.invalid, int(row0));
                if (valid1) {
                    if (isfinite(r1t0)) best0 = q4_vpick_merge(best0, {r1t0, int(row1), sentinel});
                    else best0.invalid = min(best0.invalid, int(row1));
                    if (isfinite(r1t1)) best1 = q4_vpick_merge(best1, {r1t1, int(row1), sentinel});
                    else best1.invalid = min(best1.invalid, int(row1));
                }
            }
        }
    } else {
        for (uint row0 = tgStart + 2u * warp; row0 < tgEnd; row0 += 8u) {
            bool valid1 = (row0 + 1u) < p.rows;
            uint row1 = valid1 ? (row0 + 1u) : row0;
            device const uint *pk0 = weight + size_t(row0) * wordsPerRow;
            device const uint *pk1 = weight + size_t(row1) * wordsPerRow;
            device const float *sc0 = scalesBase + size_t(row0) * groupsPerRow;
            device const float *sc1 = scalesBase + size_t(row1) * groupsPerRow;
            float r0t0 = 0.0f, r0t1 = 0.0f, r1t0 = 0.0f, r1t1 = 0.0f;
            for (uint i = lane; i < wordsPerRow; i += 32u) {
                uint xb = i << 2;
                half4 x0e = packedX[xb + 0u], x0o = packedX[xb + 1u], x1e = packedX[xb + 2u], x1o = packedX[xb + 3u];
                half d0t0 = 0.0h, d0t1 = 0.0h;
                q4_dot8_b2_h(pk0[i], x0e, x0o, x1e, x1o, d0t0, d0t1);
                float s0 = sc0[i >> 3];
                r0t0 = fma(float(d0t0), s0, r0t0);
                r0t1 = fma(float(d0t1), s0, r0t1);
                if (valid1) {
                    half d1t0 = 0.0h, d1t1 = 0.0h;
                    q4_dot8_b2_h(pk1[i], x0e, x0o, x1e, x1o, d1t0, d1t1);
                    float s1 = sc1[i >> 3];
                    r1t0 = fma(float(d1t0), s1, r1t0);
                    r1t1 = fma(float(d1t1), s1, r1t1);
                }
            }
            r0t0 = simd_sum(r0t0); r0t1 = simd_sum(r0t1);
            r1t0 = simd_sum(r1t0); r1t1 = simd_sum(r1t1);
            if (lane == 0u) {
                if (isfinite(r0t0)) best0 = q4_vpick_merge(best0, {r0t0, int(row0), sentinel});
                else best0.invalid = min(best0.invalid, int(row0));
                if (isfinite(r0t1)) best1 = q4_vpick_merge(best1, {r0t1, int(row0), sentinel});
                else best1.invalid = min(best1.invalid, int(row0));
                if (valid1) {
                    if (isfinite(r1t0)) best0 = q4_vpick_merge(best0, {r1t0, int(row1), sentinel});
                    else best0.invalid = min(best0.invalid, int(row1));
                    if (isfinite(r1t1)) best1 = q4_vpick_merge(best1, {r1t1, int(row1), sentinel});
                    else best1.invalid = min(best1.invalid, int(row1));
                }
            }
        }
    }
    threadgroup Q4VocabPick sh0[4], sh1[4];
    if (lane == 0u) {
        sh0[warp] = best0;
        sh1[warp] = best1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        partial[tgid.x] = q4_vpick_merge(q4_vpick_merge(sh0[0], sh0[1]), q4_vpick_merge(sh0[2], sh0[3]));
        partial[p.blocks + tgid.x] = q4_vpick_merge(q4_vpick_merge(sh1[0], sh1[1]), q4_vpick_merge(sh1[2], sh1[3]));
    }
}

struct VocabGreedyB8Params {
    uint rows;
    uint cols;
    uint inputOffsetWords;
    uint blocks;
    uint tokens; // 3..8
};

// Grid: (blocks, 1, 1), Threadgroup: (128, 1, 1) -> persistent K_TILE=64 shared-shX simdgroup_half8x8
// B=3..8 Q4 VocabHead + Fused Argmax with single-scalar myBest (ZERO best[8] spill, ZERO logitsBuf traffic!).
kernel void eos_rmoe_vocab_greedy_b8(
        device const uint *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device Q4VocabPick *partial [[buffer(2)]],
        constant VocabGreedyB8Params &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    const int sentinel = 0x7fffffff;
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint toks = p.tokens;
    uint rLocal = lane >> 2;
    uint cPair = lane & 3;
    uint t0 = tid >> 4;
    uint v4 = tid & 15;
    uint wordsPerRow = p.cols >> 3;
    uint groupsPerRow = p.cols >> 6;
    uint stride4 = p.cols >> 2;
    device const float *scalesBase = reinterpret_cast<device const float *>(weight + size_t(p.rows) * wordsPerRow);
    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(input + p.inputOffsetWords);

    threadgroup half shX[64 * 8];
    threadgroup half shW[4 * 512];
    threadgroup half *warpW = shW + warp * 512u;
    threadgroup float *warpOut = reinterpret_cast<threadgroup float *>(warpW);

    Q4VocabPick myBest = {-INFINITY, sentinel, sentinel};

    uint rowsPerTG = ((p.rows + p.blocks - 1u) / p.blocks + 31u) & ~31u;
    uint tgStart = tgid.x * rowsPerTG;
    uint tgEnd = min(p.rows, tgStart + rowsPerTG);
    for (uint rowTile = tgStart; rowTile < tgEnd; rowTile += 32u) {
        uint rowBase = rowTile + warp * 8u;
        uint row = rowBase + rLocal;
        bool validRow = row < p.rows;
        device const uint2 *packedRow2 = reinterpret_cast<device const uint2 *>(weight + size_t(validRow ? row : 0u) * wordsPerRow);
        device const float *scalesRow = scalesBase + size_t(validRow ? row : 0u) * groupsPerRow;

        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k = 0u; k < p.cols; k += 64u) {
            uint k4 = k >> 2;
            half4 xv = (t0 < toks) ? half4(xBase4[size_t(t0) * stride4 + k4 + v4]) : half4(0.0h);
            uint kv = v4 << 2;
            shX[(kv + 0u) * 8u + t0] = xv.x;
            shX[(kv + 1u) * 8u + t0] = xv.y;
            shX[(kv + 2u) * 8u + t0] = xv.z;
            shX[(kv + 3u) * 8u + t0] = xv.w;
            uint2 q2 = validRow ? packedRow2[(k >> 4) + cPair] : uint2(0u);
            half sc = validRow ? half(scalesRow[k >> 6]) : 0.0h;
            uchar4 b0 = as_type<uchar4>(q2.x);
            uchar4 b1 = as_type<uchar4>(q2.y);
            half4 lo0 = (half4(b0 & uchar4(15)) - 8.0h) * sc;
            half4 hi0 = (half4(b0 >> 4) - 8.0h) * sc;
            half4 lo1 = (half4(b1 & uchar4(15)) - 8.0h) * sc;
            half4 hi1 = (half4(b1 >> 4) - 8.0h) * sc;
            threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(warpW + rLocal * 64u + cPair * 16u);
            dstW4[0] = half4(lo0.x, hi0.x, lo0.y, hi0.y);
            dstW4[1] = half4(lo0.z, hi0.z, lo0.w, hi0.w);
            dstW4[2] = half4(lo1.x, hi1.x, lo1.y, hi1.y);
            dstW4[3] = half4(lo1.z, hi1.z, lo1.w, hi1.w);

            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mW, mX;
                simdgroup_load(mW, warpW + kk, 64);
                simdgroup_load(mX, shX + kk * 8u, 8u);
                simdgroup_multiply_accumulate(acc, mW, mX, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc, warpOut, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < toks) {
            uint t = lane;
            for (uint r = 0u; r < 8u; ++r) {
                uint outRow = rowBase + r;
                if (outRow < p.rows) {
                    float val = warpOut[r * 8u + t];
                    if (isfinite(val)) {
                        myBest = q4_vpick_merge(myBest, {val, int(outRow), sentinel});
                    } else {
                        myBest.invalid = min(myBest.invalid, int(outRow));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup Q4VocabPick shBest[4 * 8];
    if (lane < toks) {
        shBest[warp * 8u + lane] = myBest;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < toks) {
        uint t = tid;
        Q4VocabPick w0 = shBest[0 * 8u + t];
        Q4VocabPick w1 = shBest[1 * 8u + t];
        Q4VocabPick w2 = shBest[2 * 8u + t];
        Q4VocabPick w3 = shBest[3 * 8u + t];
        partial[size_t(t) * p.blocks + tgid.x] = q4_vpick_merge(q4_vpick_merge(w0, w1), q4_vpick_merge(w2, w3));
    }
}

struct RecurrentMoEVocabTopK16Block {
    float val[16];
    int idx[16];
    int invalid;
};

// Grid: (blocks, 1, 1), Threadgroup: (128, 1, 1) -> persistent K_TILE=64 simdgroup_half8x8
// B=3..8 Q4 VocabHead + Exact Online Top-16 (ZERO logitsBuf DRAM traffic, ZERO exp!).
kernel void eos_rmoe_vocab_topk16_b8(
        device const uint *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device RecurrentMoEVocabTopK16Block *partial [[buffer(2)]],
        constant VocabGreedyB8Params &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    const int sentinel = 0x7fffffff;
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint toks = p.tokens;
    uint rLocal = lane >> 2;
    uint cPair = lane & 3;
    uint t0 = tid >> 4;
    uint v4 = tid & 15;
    uint wordsPerRow = p.cols >> 3;
    uint groupsPerRow = p.cols >> 6;
    uint stride4 = p.cols >> 2;
    device const float *scalesBase = reinterpret_cast<device const float *>(weight + size_t(p.rows) * wordsPerRow);
    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(input + p.inputOffsetWords);

    threadgroup half shX[64 * 8];
    threadgroup half shW[4 * 512];
    threadgroup float shTopV[4][8][16];
    threadgroup int shTopI[4][8][16];
    threadgroup int shInv[4][8];
    threadgroup half *warpW = shW + warp * 512u;
    threadgroup float *warpOut = reinterpret_cast<threadgroup float *>(warpW);

    for (uint tok = 0u; tok < 8u; ++tok) {
        if (lane < 16u) {
            shTopV[warp][tok][lane] = -INFINITY;
            shTopI[warp][tok][lane] = sentinel;
        }
        if (lane == 0u) shInv[warp][tok] = sentinel;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float minV = -INFINITY;
    int minI = sentinel;
    int myInv = sentinel;

    uint rowsPerTG = ((p.rows + p.blocks - 1u) / p.blocks + 31u) & ~31u;
    uint tgStart = tgid.x * rowsPerTG;
    uint tgEnd = min(p.rows, tgStart + rowsPerTG);
    for (uint rowTile = tgStart; rowTile < tgEnd; rowTile += 32u) {
        uint rowBase = rowTile + warp * 8u;
        uint row = rowBase + rLocal;
        bool validRow = row < p.rows;
        device const uint2 *packedRow2 = reinterpret_cast<device const uint2 *>(weight + size_t(validRow ? row : 0u) * wordsPerRow);
        device const float *scalesRow = scalesBase + size_t(validRow ? row : 0u) * groupsPerRow;

        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k = 0u; k < p.cols; k += 64u) {
            uint k4 = k >> 2;
            half4 xv = (t0 < toks) ? half4(xBase4[size_t(t0) * stride4 + k4 + v4]) : half4(0.0h);
            uint kv = v4 << 2;
            shX[(kv + 0u) * 8u + t0] = xv.x;
            shX[(kv + 1u) * 8u + t0] = xv.y;
            shX[(kv + 2u) * 8u + t0] = xv.z;
            shX[(kv + 3u) * 8u + t0] = xv.w;
            uint2 q2 = validRow ? packedRow2[(k >> 4) + cPair] : uint2(0u);
            half sc = validRow ? half(scalesRow[k >> 6]) : 0.0h;
            uchar4 b0 = as_type<uchar4>(q2.x);
            uchar4 b1 = as_type<uchar4>(q2.y);
            half4 lo0 = (half4(b0 & uchar4(15)) - 8.0h) * sc;
            half4 hi0 = (half4(b0 >> 4) - 8.0h) * sc;
            half4 lo1 = (half4(b1 & uchar4(15)) - 8.0h) * sc;
            half4 hi1 = (half4(b1 >> 4) - 8.0h) * sc;
            threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(warpW + rLocal * 64u + cPair * 16u);
            dstW4[0] = half4(lo0.x, hi0.x, lo0.y, hi0.y);
            dstW4[1] = half4(lo0.z, hi0.z, lo0.w, hi0.w);
            dstW4[2] = half4(lo1.x, hi1.x, lo1.y, hi1.y);
            dstW4[3] = half4(lo1.z, hi1.z, lo1.w, hi1.w);

            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mW, mX;
                simdgroup_load(mW, warpW + kk, 64);
                simdgroup_load(mX, shX + kk * 8u, 8u);
                simdgroup_multiply_accumulate(acc, mW, mX, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc, warpOut, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < toks) {
            uint t = lane;
            for (uint r = 0u; r < 8u; ++r) {
                uint outRow = rowBase + r;
                if (outRow < p.rows) {
                    float val = warpOut[r * 8u + t];
                    int irow = int(outRow);
                    if (!isfinite(val)) {
                        myInv = min(myInv, irow);
                    } else if (val > minV || (val == minV && irow < minI)) {
                        int pos = 15;
                        while (pos > 0) {
                            float pv = shTopV[warp][t][pos - 1];
                            int pi = shTopI[warp][t][pos - 1];
                            if (val > pv || (val == pv && irow < pi)) {
                                shTopV[warp][t][pos] = pv;
                                shTopI[warp][t][pos] = pi;
                                --pos;
                            } else {
                                break;
                            }
                        }
                        shTopV[warp][t][pos] = val;
                        shTopI[warp][t][pos] = irow;
                        minV = shTopV[warp][t][15];
                        minI = shTopI[warp][t][15];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < toks) {
        shInv[warp][lane] = myInv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < toks) {
        uint t = tid;
        int inv = min(min(shInv[0][t], shInv[1][t]), min(shInv[2][t], shInv[3][t]));
        float mV[16];
        int mI[16];
        for (uint k = 0u; k < 16u; ++k) {
            mV[k] = shTopV[0][t][k];
            mI[k] = shTopI[0][t][k];
        }
        for (uint w = 1u; w < 4u; ++w) {
            for (uint k = 0u; k < 16u; ++k) {
                float val = shTopV[w][t][k];
                int irow = shTopI[w][t][k];
                if (irow == sentinel) break;
                if (val > mV[15] || (val == mV[15] && irow < mI[15])) {
                    int pos = 15;
                    while (pos > 0 && (val > mV[pos - 1] || (val == mV[pos - 1] && irow < mI[pos - 1]))) {
                        mV[pos] = mV[pos - 1];
                        mI[pos] = mI[pos - 1];
                        --pos;
                    }
                    mV[pos] = val;
                    mI[pos] = irow;
                }
            }
        }
        device RecurrentMoEVocabTopK16Block *dst = partial + size_t(t) * p.blocks + tgid.x;
        for (uint k = 0u; k < 16u; ++k) {
            dst->val[k] = mV[k];
            dst->idx[k] = mI[k];
        }
        dst->invalid = inv;
    }
}

// Fused ResidualMix Up Q4 MatVec + Sigmoid Combine (zero mixUpBuf DRAM traffic, kills 81 dispatches + 81 barriers!)
struct ResidualUpCombineParams {
    uint hidden;
    uint streams;
    uint rank;
    uint tokens;
    float invStreams;
};

// B=1 specialized: 2 hidden outputs per simdgroup (8 hidden/tg), shares mixLow in registers
// across ALL 8 rows (2 hidden x 4 streams)!
// Grid: ((hidden+7)/8, 1, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_residual_up_combine_b1(
        device const uint *upWeight [[buffer(0)]],
        device const float *mixLow [[buffer(1)]],
        device const float *normed [[buffer(2)]],
        device float *mixedOut [[buffer(3)]],
        constant ResidualUpCombineParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint tgid [[threadgroup_position_in_grid]]) {
    uint lane = tid & 31;
    uint h0 = tgid * 8u + 2u * (tid >> 5);
    if (h0 >= p.hidden) return;
    bool has1 = (h0 + 1u) < p.hidden;
    uint h1 = has1 ? (h0 + 1u) : h0;

    uint width = p.streams * p.hidden;
    uint wordsPerRow = p.rank >> 3;
    uint groupsPerRow = p.rank >> 6;
    device const float *scalesBase = reinterpret_cast<device const float *>(upWeight + size_t(width) * wordsPerRow);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(mixLow);

    if (wordsPerRow == 32u) {
        // Fast path for rank=256: mixLow loaded ONCE in registers and reused across 4 streams x 2 rows!
        float4 a = x4[2u * lane];
        float4 b = x4[2u * lane + 1u];
        float acc0 = 0.0f, acc1 = 0.0f;
        uint scIdx = lane >> 3;
        for (uint s = 0u; s < p.streams; ++s) {
            uint row0 = s * p.hidden + h0;
            uint q0 = upWeight[size_t(row0) * 32u + lane];
            float sc0 = scalesBase[size_t(row0) * groupsPerRow + scIdx];
            float w0 = simd_sum(q4_dot8(q0, a, b) * sc0);
            if (lane == 0u) acc0 = fma(q4_sigmoid(w0), normed[row0], acc0);
            if (has1) {
                uint row1 = s * p.hidden + h1;
                uint q1 = upWeight[size_t(row1) * 32u + lane];
                float sc1 = scalesBase[size_t(row1) * groupsPerRow + scIdx];
                float w1 = simd_sum(q4_dot8(q1, a, b) * sc1);
                if (lane == 0u) acc1 = fma(q4_sigmoid(w1), normed[row1], acc1);
            }
        }
        if (lane == 0u) {
            mixedOut[h0] = acc0 * p.invStreams;
            if (has1) mixedOut[h1] = acc1 * p.invStreams;
        }
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint s = 0u; s < p.streams; ++s) {
        uint row0 = s * p.hidden + h0;
        device const uint *pk0 = upWeight + size_t(row0) * wordsPerRow;
        device const float *sc0 = scalesBase + size_t(row0) * groupsPerRow;
        float dot0 = 0.0f, dot1 = 0.0f;
        if (has1) {
            uint row1 = s * p.hidden + h1;
            device const uint *pk1 = upWeight + size_t(row1) * wordsPerRow;
            device const float *sc1 = scalesBase + size_t(row1) * groupsPerRow;
            for (uint i = lane; i < wordsPerRow; i += 32u) {
                float4 xa = x4[2u * i], xb = x4[2u * i + 1u];
                dot0 = fma(q4_dot8(pk0[i], xa, xb), sc0[i >> 3], dot0);
                dot1 = fma(q4_dot8(pk1[i], xa, xb), sc1[i >> 3], dot1);
            }
            float w0 = simd_sum(dot0);
            float w1 = simd_sum(dot1);
            if (lane == 0u) {
                acc0 = fma(q4_sigmoid(w0), normed[row0], acc0);
                acc1 = fma(q4_sigmoid(w1), normed[row1], acc1);
            }
        } else {
            for (uint i = lane; i < wordsPerRow; i += 32u) {
                dot0 = fma(q4_dot8(pk0[i], x4[2u * i], x4[2u * i + 1u]), sc0[i >> 3], dot0);
            }
            float w0 = simd_sum(dot0);
            if (lane == 0u) acc0 = fma(q4_sigmoid(w0), normed[row0], acc0);
        }
    }
    if (lane == 0u) {
        mixedOut[h0] = acc0 * p.invStreams;
        if (has1) mixedOut[h1] = acc1 * p.invStreams;
    }
}

// Register-only zero-barrier B=2..4 ResidualMix Up + Sigmoid Combine:
// Loads mixLow[0..toks-1] ONCE into registers (rank=256), reads upWeight ONCE per stream!
// Grid: ((hidden+3)/4, 1, 1), Threadgroup: (128, 1, 1) -> 1 hidden output per simdgroup.
kernel void eos_rmoe_residual_up_combine_b2_b4(
        device const uint *upWeight [[buffer(0)]],
        device const float *mixLow [[buffer(1)]],
        device const float *normed [[buffer(2)]],
        device float *mixedOut [[buffer(3)]],
        constant ResidualUpCombineParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint tgid [[threadgroup_position_in_grid]]) {
    uint lane = tid & 31;
    uint h = tgid * 4u + (tid >> 5);
    if (h >= p.hidden) return;
    uint toks = p.tokens; // 2..4

    uint width = p.streams * p.hidden;
    uint wordsPerRow = p.rank >> 3;
    uint groupsPerRow = p.rank >> 6;
    device const float *scalesBase = reinterpret_cast<device const float *>(upWeight + size_t(width) * wordsPerRow);
    uint stride4 = p.rank >> 2;
    device const float4 *x0 = reinterpret_cast<device const float4 *>(mixLow);
    device const float4 *x1 = x0 + stride4;
    device const float4 *x2 = (toks > 2u) ? (x0 + 2u * stride4) : x0;
    device const float4 *x3 = (toks > 3u) ? (x0 + 3u * stride4) : x0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (wordsPerRow == 32u) {
        float4 a0 = x0[2u * lane], b0 = x0[2u * lane + 1u];
        float4 a1 = x1[2u * lane], b1 = x1[2u * lane + 1u];
        float4 a2 = (toks > 2u) ? x2[2u * lane] : float4(0.0f);
        float4 b2 = (toks > 2u) ? x2[2u * lane + 1u] : float4(0.0f);
        float4 a3 = (toks > 3u) ? x3[2u * lane] : float4(0.0f);
        float4 b3 = (toks > 3u) ? x3[2u * lane + 1u] : float4(0.0f);
        uint scIdx = lane >> 3;
        for (uint s = 0u; s < p.streams; ++s) {
            uint row = s * p.hidden + h;
            uint q = upWeight[size_t(row) * 32u + lane];
            float sc = scalesBase[size_t(row) * groupsPerRow + scIdx];
            float w0 = simd_sum(q4_dot8(q, a0, b0) * sc);
            float w1 = simd_sum(q4_dot8(q, a1, b1) * sc);
            float w2 = (toks > 2u) ? simd_sum(q4_dot8(q, a2, b2) * sc) : 0.0f;
            float w3 = (toks > 3u) ? simd_sum(q4_dot8(q, a3, b3) * sc) : 0.0f;
            if (lane == 0u) {
                acc0 = fma(q4_sigmoid(w0), normed[size_t(0u) * width + row], acc0);
                acc1 = fma(q4_sigmoid(w1), normed[size_t(1u) * width + row], acc1);
                if (toks > 2u) acc2 = fma(q4_sigmoid(w2), normed[size_t(2u) * width + row], acc2);
                if (toks > 3u) acc3 = fma(q4_sigmoid(w3), normed[size_t(3u) * width + row], acc3);
            }
        }
    } else {
        for (uint s = 0u; s < p.streams; ++s) {
            uint row = s * p.hidden + h;
            device const uint *pk = upWeight + size_t(row) * wordsPerRow;
            device const float *scRow = scalesBase + size_t(row) * groupsPerRow;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint i = lane; i < wordsPerRow; i += 32u) {
                uint q = pk[i];
                float sc = scRow[i >> 3];
                d0 = fma(q4_dot8(q, x0[2u*i], x0[2u*i+1u]), sc, d0);
                d1 = fma(q4_dot8(q, x1[2u*i], x1[2u*i+1u]), sc, d1);
                if (toks > 2u) d2 = fma(q4_dot8(q, x2[2u*i], x2[2u*i+1u]), sc, d2);
                if (toks > 3u) d3 = fma(q4_dot8(q, x3[2u*i], x3[2u*i+1u]), sc, d3);
            }
            float w0 = simd_sum(d0);
            float w1 = simd_sum(d1);
            float w2 = (toks > 2u) ? simd_sum(d2) : 0.0f;
            float w3 = (toks > 3u) ? simd_sum(d3) : 0.0f;
            if (lane == 0u) {
                acc0 = fma(q4_sigmoid(w0), normed[size_t(0u) * width + row], acc0);
                acc1 = fma(q4_sigmoid(w1), normed[size_t(1u) * width + row], acc1);
                if (toks > 2u) acc2 = fma(q4_sigmoid(w2), normed[size_t(2u) * width + row], acc2);
                if (toks > 3u) acc3 = fma(q4_sigmoid(w3), normed[size_t(3u) * width + row], acc3);
            }
        }
    }
    if (lane == 0u) {
        mixedOut[size_t(0u) * p.hidden + h] = acc0 * p.invStreams;
        mixedOut[size_t(1u) * p.hidden + h] = acc1 * p.invStreams;
        if (toks > 2u) mixedOut[size_t(2u) * p.hidden + h] = acc2 * p.invStreams;
        if (toks > 3u) mixedOut[size_t(3u) * p.hidden + h] = acc3 * p.invStreams;
    }
}

// Fused B > 1 1-barrier mixed-precision simdgroup_half8x8->float8x8 ResidualMix Up + Sigmoid Combine!
// - 2 warps (64 threads/tg) -> 128 threadgroups for hidden=2048 (6.4 waves on 20 cores, zero tail stall!)
// - Loads ALL 256 cols of mixLow into half shX[BN*256] ONCE (1 single threadgroup_barrier for ALL 4 streams!)
// - Register accumulators out0..out3 (ZERO shAcc TG memory!) + 512-FMA/cycle half8x8->float8x8 MMA!
// Grid: ((hidden+15)/16, 1, 1), Threadgroup: (64, 1, 1)
template <uint BN>
inline void residual_up_combine_mm_impl(
        device const uint *upWeight,
        device const float *mixLow,
        device const float *normed,
        device float *mixedOut,
        constant ResidualUpCombineParams &p,
        threadgroup half *shX,
        threadgroup half *shW,
        uint tid,
        uint2 tgid) {
    uint warp = tid >> 5;   // 0..1
    uint lane = tid & 31;
    uint tokBase = tgid.y * BN;
    uint hBase = tgid.x * 16u + warp * 8u;
    uint rLocal = lane >> 2;
    uint cPair = lane & 3;
    uint hRow = hBase + rLocal;
    bool validH = hRow < p.hidden;

    uint width = p.streams * p.hidden;
    uint wordsPerRow = p.rank >> 3;
    uint groupsPerRow = p.rank >> 6;
    device const float *scalesBase = reinterpret_cast<device const float *>(upWeight + size_t(width) * wordsPerRow);
    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(mixLow);
    uint stride4 = p.rank >> 2;

    threadgroup half4 *shX4 = reinterpret_cast<threadgroup half4 *>(shX);
    threadgroup half *warpW = shW + warp * 512u;
    threadgroup float *warpOut = reinterpret_cast<threadgroup float *>(warpW);

    // Load ALL 256 cols of mixLow ONCE into half shX[BN][256] -> ONLY 1 threadgroup_barrier total!
    if (p.rank == 256u) {
        for (uint idx = tid; idx < BN * 64u; idx += 64u) {
            uint t = tokBase + (idx >> 6);
            uint c4 = idx & 63u;
            shX4[idx] = (t < p.tokens) ? half4(xBase4[size_t(t) * 64u + c4]) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;
        uint r0 = lane & 7u, t0 = lane >> 3;
        uint r1 = (lane + 32u) & 7u, t1 = (lane + 32u) >> 3;
        uint r2 = (lane + 64u) & 7u, t2 = (lane + 64u) >> 3;
        uint r3 = (lane + 96u) & 7u, t3 = (lane + 96u) >> 3;

        for (uint s = 0u; s < p.streams; ++s) {
            uint wRow = validH ? (s * p.hidden + hRow) : 0u;
            device const uint2 *packedRow2 = reinterpret_cast<device const uint2 *>(upWeight + size_t(wRow) * wordsPerRow);
            device const float *scalesRow = scalesBase + size_t(wRow) * groupsPerRow;

            simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma unroll
            for (uint k = 0u; k < 256u; k += 64u) {
                uint2 q2 = validH ? packedRow2[(k >> 4) + cPair] : uint2(0u);
                half sc = validH ? half(scalesRow[k >> 6]) : 0.0h;
                uchar4 b0 = as_type<uchar4>(q2.x);
                uchar4 b1 = as_type<uchar4>(q2.y);
                half4 lo0 = (half4(b0 & uchar4(15)) - 8.0h) * sc;
                half4 hi0 = (half4(b0 >> 4) - 8.0h) * sc;
                half4 lo1 = (half4(b1 & uchar4(15)) - 8.0h) * sc;
                half4 hi1 = (half4(b1 >> 4) - 8.0h) * sc;
                threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(warpW + rLocal * 64u + cPair * 16u);
                dstW4[0] = half4(lo0.x, hi0.x, lo0.y, hi0.y);
                dstW4[1] = half4(lo0.z, hi0.z, lo0.w, hi0.w);
                dstW4[2] = half4(lo1.x, hi1.x, lo1.y, hi1.y);
                dstW4[3] = half4(lo1.z, hi1.z, lo1.w, hi1.w);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 mW, mX0;
                    simdgroup_load(mW, warpW + kk, 64);
                    simdgroup_load(mX0, shX + k + kk, 256, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, mW, mX0, acc0);
                    if (BN == 16u) {
                        simdgroup_half8x8 mX1;
                        simdgroup_load(mX1, shX + 8u * 256u + k + kk, 256, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc1, mW, mX1, acc1);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            simdgroup_store(acc0, warpOut, BN);
            if (BN == 16u) simdgroup_store(acc1, warpOut + 8u, BN);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint sOff = s * p.hidden;
            if (hBase + r0 < p.hidden && (tokBase + t0) < p.tokens)
                out0 = fma(q4_sigmoid(warpOut[r0 * BN + t0]), normed[size_t(tokBase + t0) * width + sOff + hBase + r0], out0);
            if (hBase + r1 < p.hidden && (tokBase + t1) < p.tokens)
                out1 = fma(q4_sigmoid(warpOut[r1 * BN + t1]), normed[size_t(tokBase + t1) * width + sOff + hBase + r1], out1);
            if (BN == 16u) {
                if (hBase + r2 < p.hidden && (tokBase + t2) < p.tokens)
                    out2 = fma(q4_sigmoid(warpOut[r2 * BN + t2]), normed[size_t(tokBase + t2) * width + sOff + hBase + r2], out2);
                if (hBase + r3 < p.hidden && (tokBase + t3) < p.tokens)
                    out3 = fma(q4_sigmoid(warpOut[r3 * BN + t3]), normed[size_t(tokBase + t3) * width + sOff + hBase + r3], out3);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (hBase + r0 < p.hidden && (tokBase + t0) < p.tokens) mixedOut[size_t(tokBase + t0) * p.hidden + hBase + r0] = out0 * p.invStreams;
        if (hBase + r1 < p.hidden && (tokBase + t1) < p.tokens) mixedOut[size_t(tokBase + t1) * p.hidden + hBase + r1] = out1 * p.invStreams;
        if (BN == 16u) {
            if (hBase + r2 < p.hidden && (tokBase + t2) < p.tokens) mixedOut[size_t(tokBase + t2) * p.hidden + hBase + r2] = out2 * p.invStreams;
            if (hBase + r3 < p.hidden && (tokBase + t3) < p.tokens) mixedOut[size_t(tokBase + t3) * p.hidden + hBase + r3] = out3 * p.invStreams;
        }
        return;
    }

    // Generic fallback for non-256 rank
    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;
    uint r0 = lane / BN, t0 = lane % BN;
    uint r1 = (lane + 32u) / BN, t1 = (lane + 32u) % BN;
    uint r2 = (lane + 64u) / BN, t2 = (lane + 64u) % BN;
    uint r3 = (lane + 96u) / BN, t3 = (lane + 96u) % BN;
    for (uint s = 0u; s < p.streams; ++s) {
        uint wRow = validH ? (s * p.hidden + hRow) : 0u;
        device const uint2 *packedRow2 = reinterpret_cast<device const uint2 *>(upWeight + size_t(wRow) * wordsPerRow);
        device const float *scalesRow = scalesBase + size_t(wRow) * groupsPerRow;
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k = 0u; k < p.rank; k += 64u) {
            uint k4 = k >> 2;
            for (uint idx = tid; idx < BN * 16u; idx += 64u) {
                uint lt = idx >> 4;
                uint t = tokBase + lt;
                uint v4 = idx & 15u;
                half4 xv = (t < p.tokens) ? half4(xBase4[size_t(t) * stride4 + k4 + v4]) : half4(0.0h);
                uint kv = v4 << 2;
                shX[(kv + 0u) * BN + lt] = xv.x;
                shX[(kv + 1u) * BN + lt] = xv.y;
                shX[(kv + 2u) * BN + lt] = xv.z;
                shX[(kv + 3u) * BN + lt] = xv.w;
            }
            uint2 q2 = validH ? packedRow2[(k >> 4) + cPair] : uint2(0u);
            half sc = validH ? half(scalesRow[k >> 6]) : 0.0h;
            uchar4 b0 = as_type<uchar4>(q2.x), b1 = as_type<uchar4>(q2.y);
            half4 lo0 = (half4(b0 & uchar4(15)) - 8.0h) * sc, hi0 = (half4(b0 >> 4) - 8.0h) * sc;
            half4 lo1 = (half4(b1 & uchar4(15)) - 8.0h) * sc, hi1 = (half4(b1 >> 4) - 8.0h) * sc;
            threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(warpW + rLocal * 64u + cPair * 16u);
            dstW4[0] = half4(lo0.x, hi0.x, lo0.y, hi0.y); dstW4[1] = half4(lo0.z, hi0.z, lo0.w, hi0.w);
            dstW4[2] = half4(lo1.x, hi1.x, lo1.y, hi1.y); dstW4[3] = half4(lo1.z, hi1.z, lo1.w, hi1.w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mW, mX0;
                simdgroup_load(mW, warpW + kk, 64);
                simdgroup_load(mX0, shX + kk * BN, BN);
                simdgroup_multiply_accumulate(acc0, mW, mX0, acc0);
                if (BN == 16u) {
                    simdgroup_half8x8 mX1;
                    simdgroup_load(mX1, shX + kk * BN + 8u, BN);
                    simdgroup_multiply_accumulate(acc1, mW, mX1, acc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc0, warpOut, BN);
        if (BN == 16u) simdgroup_store(acc1, warpOut + 8u, BN);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint sOff = s * p.hidden;
        if (hBase + r0 < p.hidden && (tokBase + t0) < p.tokens) out0 = fma(q4_sigmoid(warpOut[lane]), normed[size_t(tokBase + t0) * width + sOff + hBase + r0], out0);
        if (hBase + r1 < p.hidden && (tokBase + t1) < p.tokens) out1 = fma(q4_sigmoid(warpOut[lane + 32u]), normed[size_t(tokBase + t1) * width + sOff + hBase + r1], out1);
        if (BN == 16u) {
            if (hBase + r2 < p.hidden && (tokBase + t2) < p.tokens) out2 = fma(q4_sigmoid(warpOut[lane + 64u]), normed[size_t(tokBase + t2) * width + sOff + hBase + r2], out2);
            if (hBase + r3 < p.hidden && (tokBase + t3) < p.tokens) out3 = fma(q4_sigmoid(warpOut[lane + 96u]), normed[size_t(tokBase + t3) * width + sOff + hBase + r3], out3);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (hBase + r0 < p.hidden && (tokBase + t0) < p.tokens) mixedOut[size_t(tokBase + t0) * p.hidden + hBase + r0] = out0 * p.invStreams;
    if (hBase + r1 < p.hidden && (tokBase + t1) < p.tokens) mixedOut[size_t(tokBase + t1) * p.hidden + hBase + r1] = out1 * p.invStreams;
    if (BN == 16u) {
        if (hBase + r2 < p.hidden && (tokBase + t2) < p.tokens) mixedOut[size_t(tokBase + t2) * p.hidden + hBase + r2] = out2 * p.invStreams;
        if (hBase + r3 < p.hidden && (tokBase + t3) < p.tokens) mixedOut[size_t(tokBase + t3) * p.hidden + hBase + r3] = out3 * p.invStreams;
    }
}

kernel void eos_rmoe_residual_up_combine_b4(
        device const uint *upWeight [[buffer(0)]],
        device const float *mixLow [[buffer(1)]],
        device const float *normed [[buffer(2)]],
        device float *mixedOut [[buffer(3)]],
        constant ResidualUpCombineParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[8 * 256];
    threadgroup half shW[2 * 512];
    residual_up_combine_mm_impl<8u>(upWeight, mixLow, normed, mixedOut, p, shX, shW, tid, tgid);
}

kernel void eos_rmoe_residual_up_combine_b8(
        device const uint *upWeight [[buffer(0)]],
        device const float *mixLow [[buffer(1)]],
        device const float *normed [[buffer(2)]],
        device float *mixedOut [[buffer(3)]],
        constant ResidualUpCombineParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[16 * 256];
    threadgroup half shW[2 * 512];
    residual_up_combine_mm_impl<16u>(upWeight, mixLow, normed, mixedOut, p, shX, shW, tid, tgid);
}

// Mixed-precision hardware Apple GPU simdgroup_half8x8 x half8x8 -> float8x8 Q4 GEMM (K_TILE=64):
// - Halves TG memory (5 KiB / 6 KiB -> 5x occupancy on M4 Pro!)
// - 2x Q4 dequant ALU rate + coalesced half4 TG stores + 512-FMA/cycle hardware MMA + FP32 accum!
// Grid: ((rows+31)/32, 1, 1), Threadgroup: (128, 1, 1) -> 4 simdgroups x 8 rows = 32 rows/tg!
template <uint BN>
inline void q4_gemm_mm_impl(
        device const uint *weight,
        device const float *input,
        device float *output,
        constant Q4MatVecParams &p,
        threadgroup half *shX,
        threadgroup half *shW,
        uint tid,
        uint2 tgid) {
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint tokBase = tgid.y * BN;
    uint rowBase = tgid.x * 32u + warp * 8u;
    uint rLocal = lane >> 2;
    uint cPair = lane & 3;
    uint row = rowBase + rLocal;
    bool validRow = row < p.rows;

    uint wordsPerRow = p.cols >> 3;
    uint groupsPerRow = p.cols >> 6;
    device const uint2 *packedRow2 = reinterpret_cast<device const uint2 *>(weight + size_t(validRow ? row : 0u) * wordsPerRow);
    device const float *scalesRow = reinterpret_cast<device const float *>(weight + size_t(p.rows) * wordsPerRow)
                                  + size_t(validRow ? row : 0u) * groupsPerRow;
    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(input + p.inputOffsetWords);
    uint stride4 = p.cols >> 2;
    threadgroup half *warpW = shW + warp * 512u;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint t0 = tid >> 4;
    uint v4 = tid & 15;
    uint kv = v4 << 2;
    for (uint k = 0; k < p.cols; k += 64u) {
        uint k4 = k >> 2;
        #pragma unroll
        for (uint bt = 0u; bt < BN; bt += 8u) {
            uint lt = t0 + bt;
            uint gt = tokBase + lt;
            half4 xv = (gt < p.tokens) ? half4(xBase4[size_t(gt) * stride4 + k4 + v4]) : half4(0.0h);
            shX[(kv + 0u) * BN + lt] = xv.x;
            shX[(kv + 1u) * BN + lt] = xv.y;
            shX[(kv + 2u) * BN + lt] = xv.z;
            shX[(kv + 3u) * BN + lt] = xv.w;
        }
        uint2 q2 = validRow ? packedRow2[(k >> 4) + cPair] : uint2(0u);
        half sc = validRow ? half(scalesRow[k >> 6]) : 0.0h;
        uchar4 b0 = as_type<uchar4>(q2.x);
        uchar4 b1 = as_type<uchar4>(q2.y);
        half4 lo0 = (half4(b0 & uchar4(15)) - 8.0h) * sc;
        half4 hi0 = (half4(b0 >> 4) - 8.0h) * sc;
        half4 lo1 = (half4(b1 & uchar4(15)) - 8.0h) * sc;
        half4 hi1 = (half4(b1 >> 4) - 8.0h) * sc;
        threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(warpW + rLocal * 64u + cPair * 16u);
        dstW4[0] = half4(lo0.x, hi0.x, lo0.y, hi0.y);
        dstW4[1] = half4(lo0.z, hi0.z, lo0.w, hi0.w);
        dstW4[2] = half4(lo1.x, hi1.x, lo1.y, hi1.y);
        dstW4[3] = half4(lo1.z, hi1.z, lo1.w, hi1.w);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mW, mX0;
            simdgroup_load(mW, warpW + kk, 64);
            simdgroup_load(mX0, shX + kk * BN, BN);
            simdgroup_multiply_accumulate(acc0, mW, mX0, acc0);
            if (BN >= 16u) {
                simdgroup_half8x8 mX1;
                simdgroup_load(mX1, shX + kk * BN + 8u, BN);
                simdgroup_multiply_accumulate(acc1, mW, mX1, acc1);
            }
            if (BN >= 32u) {
                simdgroup_half8x8 mX2, mX3;
                simdgroup_load(mX2, shX + kk * BN + 16u, BN);
                simdgroup_multiply_accumulate(acc2, mW, mX2, acc2);
                simdgroup_load(mX3, shX + kk * BN + 24u, BN);
                simdgroup_multiply_accumulate(acc3, mW, mX3, acc3);
            }
            if (BN == 64u) {
                simdgroup_half8x8 mX4, mX5, mX6, mX7;
                simdgroup_load(mX4, shX + kk * BN + 32u, BN);
                simdgroup_multiply_accumulate(acc4, mW, mX4, acc4);
                simdgroup_load(mX5, shX + kk * BN + 40u, BN);
                simdgroup_multiply_accumulate(acc5, mW, mX5, acc5);
                simdgroup_load(mX6, shX + kk * BN + 48u, BN);
                simdgroup_multiply_accumulate(acc6, mW, mX6, acc6);
                simdgroup_load(mX7, shX + kk * BN + 56u, BN);
                simdgroup_multiply_accumulate(acc7, mW, mX7, acc7);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *warpOut = reinterpret_cast<threadgroup float *>(warpW);
    uint halfN = (BN == 64u) ? 32u : BN;
    simdgroup_store(acc0, warpOut, halfN);
    if (BN >= 16u) simdgroup_store(acc1, warpOut + 8u, halfN);
    if (BN >= 32u) {
        simdgroup_store(acc2, warpOut + 16u, halfN);
        simdgroup_store(acc3, warpOut + 24u, halfN);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lane; idx < 8u * halfN; idx += 32u) {
        uint r = idx & 7u;
        uint t = idx >> 3;
        uint outRow = rowBase + r;
        uint gt = tokBase + t;
        if (outRow < p.rows && gt < p.tokens) {
            output[p.outputOffsetWords + size_t(gt) * p.rows + outRow] = q4_post_act(warpOut[r * halfN + t], p.residualActInvStreams);
        }
    }
    if (BN == 64u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc4, warpOut, 32u);
        simdgroup_store(acc5, warpOut + 8u, 32u);
        simdgroup_store(acc6, warpOut + 16u, 32u);
        simdgroup_store(acc7, warpOut + 24u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 8u * 32u; idx += 32u) {
            uint r = idx & 7u;
            uint t = 32u + (idx >> 3);
            uint outRow = rowBase + r;
            uint gt = tokBase + t;
            if (outRow < p.rows && gt < p.tokens) {
                output[p.outputOffsetWords + size_t(gt) * p.rows + outRow] = q4_post_act(warpOut[r * 32u + (idx >> 3)], p.residualActInvStreams);
            }
        }
    }
}

// 4-warp Split-K mixed-precision simdgroup_half8x8->float8x8 Q4 GEMM for small-row matrices!
// Halves TG memory (4 KiB / 6 KiB!), ZERO cross-warp barriers inside K loop, 2x MMA rate!
// Grid: ((rows+7)/8, 1, 1), Threadgroup: (128, 1, 1)
template <uint BN>
inline void q4_gemm_small_impl(
        device const uint *weight,
        device const float *input,
        device float *output,
        constant Q4MatVecParams &p,
        threadgroup half *shXAll,
        threadgroup half *shWAll,
        uint tid,
        uint2 tgid) {
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint tokBase = tgid.y * BN;
    uint rowBase = tgid.x * 8u;
    uint rLocal = lane >> 2;
    uint cWord = lane & 3;
    uint row = rowBase + rLocal;
    bool validRow = row < p.rows;

    uint wordsPerRow = p.cols >> 3;
    uint groupsPerRow = p.cols >> 6;
    device const uint *packedRow = weight + size_t(validRow ? row : 0u) * wordsPerRow;
    device const float *scalesRow = reinterpret_cast<device const float *>(weight + size_t(p.rows) * wordsPerRow)
                                  + size_t(validRow ? row : 0u) * groupsPerRow;
    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(input + p.inputOffsetWords);
    uint stride4 = p.cols >> 2;

    threadgroup half *shX = shXAll + warp * (BN * 32u);
    threadgroup half *shW = shWAll + warp * 256u;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint v4 = lane & 7;
    uint tBase = lane >> 3;
    uint kv = v4 << 2;
    for (uint k = warp * 32u; k < p.cols; k += 128u) {
        uint k4 = k >> 2;
        #pragma unroll
        for (uint step = 0; step < BN; step += 4u) {
            uint t = step + tBase;
            uint gt = tokBase + t;
            half4 xv = (gt < p.tokens) ? half4(xBase4[size_t(gt) * stride4 + k4 + v4]) : half4(0.0h);
            shX[(kv + 0u) * BN + t] = xv.x;
            shX[(kv + 1u) * BN + t] = xv.y;
            shX[(kv + 2u) * BN + t] = xv.z;
            shX[(kv + 3u) * BN + t] = xv.w;
        }
        uint q = validRow ? packedRow[(k >> 3) + cWord] : 0u;
        half sc = validRow ? half(scalesRow[k >> 6]) : 0.0h;
        uchar4 b = as_type<uchar4>(q);
        half4 lo = (half4(b & uchar4(15)) - 8.0h) * sc;
        half4 hi = (half4(b >> 4) - 8.0h) * sc;
        threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(shW + rLocal * 32u + cWord * 8u);
        dstW4[0] = half4(lo.x, hi.x, lo.y, hi.y);
        dstW4[1] = half4(lo.z, hi.z, lo.w, hi.w);

        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mW, mX0;
            simdgroup_load(mW, shW + kk, 32);
            simdgroup_load(mX0, shX + kk * BN, BN);
            simdgroup_multiply_accumulate(acc0, mW, mX0, acc0);
            if (BN == 16u) {
                simdgroup_half8x8 mX1;
                simdgroup_load(mX1, shX + kk * BN + 8u, BN);
                simdgroup_multiply_accumulate(acc1, mW, mX1, acc1);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse shWAll (4 * 256 halfs = 4 * 128 floats = 2 KiB!) as float partial output table!
    threadgroup float *shOutAll = reinterpret_cast<threadgroup float *>(shWAll);
    threadgroup float *myOut = shOutAll + warp * 128u;
    simdgroup_store(acc0, myOut, BN);
    if (BN == 16u) simdgroup_store(acc1, myOut + 8u, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        for (uint idx = lane; idx < 8u * BN; idx += 32u) {
            uint r = idx & 7u;
            uint t = idx >> 3;
            uint outRow = rowBase + r;
            uint gt = tokBase + t;
            if (outRow < p.rows && gt < p.tokens) {
                uint sIdx = r * BN + t;
                float total = shOutAll[0 * 128u + sIdx] + shOutAll[1 * 128u + sIdx]
                            + shOutAll[2 * 128u + sIdx] + shOutAll[3 * 128u + sIdx];
                output[p.outputOffsetWords + size_t(gt) * p.rows + outRow] = q4_post_act(total, p.residualActInvStreams);
            }
        }
    }
}

// Software-pipelined (double-buffered shX/warpW + register prefetch) K_TILE=64 simdgroup_half8x8 B=3..8 Q4 GEMM:
// - 10 KiB TG (still high occupancy on M4 Pro!) -> ONLY 1 threadgroup_barrier per K=64 tile (2x fewer barriers!)
// - Overlaps global Q4 uint2 + float4 x loads + dequant directly with hardware MMA!
// - Non-transposed shX[64][8] (zero read bank conflicts!)
// Grid: ((rows+31)/32, 1, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_q4_matvec_b4(
        device const uint *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Q4MatVecParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[2][64 * 8];
    threadgroup half shW[2][4 * 512];

    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint rowBase = tgid.x * 32u + warp * 8u;
    uint rLocal = lane >> 2;
    uint cPair = lane & 3;
    uint row = rowBase + rLocal;
    bool validRow = row < p.rows;

    uint wordsPerRow = p.cols >> 3;
    uint groupsPerRow = p.cols >> 6;
    device const uint2 *packedRow2 = reinterpret_cast<device const uint2 *>(weight + size_t(validRow ? row : 0u) * wordsPerRow);
    device const float *scalesRow = reinterpret_cast<device const float *>(weight + size_t(p.rows) * wordsPerRow)
                                  + size_t(validRow ? row : 0u) * groupsPerRow;
    device const float4 *xBase4 = reinterpret_cast<device const float4 *>(input + p.inputOffsetWords);
    uint stride4 = p.cols >> 2;

    uint t0 = tid >> 4;
    uint v4 = tid & 15;
    uint kv = v4 << 2;
    uint toks = p.tokens;
    uint nTiles = p.cols >> 6;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (nTiles > 0u) {
        // Prologue: fill stage 0
        half4 xv = (t0 < toks) ? half4(xBase4[size_t(t0) * stride4 + v4]) : half4(0.0h);
        shX[0][(kv + 0u) * 8u + t0] = xv.x;
        shX[0][(kv + 1u) * 8u + t0] = xv.y;
        shX[0][(kv + 2u) * 8u + t0] = xv.z;
        shX[0][(kv + 3u) * 8u + t0] = xv.w;
        uint2 q2 = validRow ? packedRow2[cPair] : uint2(0u);
        half sc = validRow ? half(scalesRow[0]) : 0.0h;
        uchar4 b0 = as_type<uchar4>(q2.x), b1 = as_type<uchar4>(q2.y);
        half4 lo0 = (half4(b0 & uchar4(15)) - 8.0h) * sc;
        half4 hi0 = (half4(b0 >> 4) - 8.0h) * sc;
        half4 lo1 = (half4(b1 & uchar4(15)) - 8.0h) * sc;
        half4 hi1 = (half4(b1 >> 4) - 8.0h) * sc;
        threadgroup half4 *dstW4 = reinterpret_cast<threadgroup half4 *>(shW[0] + warp * 512u + rLocal * 64u + cPair * 16u);
        dstW4[0] = half4(lo0.x, hi0.x, lo0.y, hi0.y);
        dstW4[1] = half4(lo0.z, hi0.z, lo0.w, hi0.w);
        dstW4[2] = half4(lo1.x, hi1.x, lo1.y, hi1.y);
        dstW4[3] = half4(lo1.z, hi1.z, lo1.w, hi1.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tile = 0u; tile < nTiles; ++tile) {
            uint cur = tile & 1u;
            uint nxt = cur ^ 1u;
            bool hasNext = (tile + 1u) < nTiles;
            uint2 q2n = uint2(0u);
            half scn = 0.0h;
            half4 xvn = half4(0.0h);
            if (hasNext) {
                uint nk = (tile + 1u) << 6;
                uint nk4 = nk >> 2;
                q2n = validRow ? packedRow2[(nk >> 4) + cPair] : uint2(0u);
                scn = validRow ? half(scalesRow[tile + 1u]) : 0.0h;
                xvn = (t0 < toks) ? half4(xBase4[size_t(t0) * stride4 + nk4 + v4]) : half4(0.0h);
            }
            threadgroup half *curW = shW[cur] + warp * 512u;
            threadgroup half *curX = shX[cur];
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mW, mX;
                simdgroup_load(mW, curW + kk, 64u);
                simdgroup_load(mX, curX + kk * 8u, 8u);
                simdgroup_multiply_accumulate(acc, mW, mX, acc);
            }
            if (hasNext) {
                shX[nxt][(kv + 0u) * 8u + t0] = xvn.x;
                shX[nxt][(kv + 1u) * 8u + t0] = xvn.y;
                shX[nxt][(kv + 2u) * 8u + t0] = xvn.z;
                shX[nxt][(kv + 3u) * 8u + t0] = xvn.w;
                uchar4 nb0 = as_type<uchar4>(q2n.x), nb1 = as_type<uchar4>(q2n.y);
                half4 nlo0 = (half4(nb0 & uchar4(15)) - 8.0h) * scn;
                half4 nhi0 = (half4(nb0 >> 4) - 8.0h) * scn;
                half4 nlo1 = (half4(nb1 & uchar4(15)) - 8.0h) * scn;
                half4 nhi1 = (half4(nb1 >> 4) - 8.0h) * scn;
                threadgroup half4 *ndstW4 = reinterpret_cast<threadgroup half4 *>(shW[nxt] + warp * 512u + rLocal * 64u + cPair * 16u);
                ndstW4[0] = half4(nlo0.x, nhi0.x, nlo0.y, nhi0.y);
                ndstW4[1] = half4(nlo0.z, nhi0.z, nlo0.w, nhi0.w);
                ndstW4[2] = half4(nlo1.x, nhi1.x, nlo1.y, nhi1.y);
                ndstW4[3] = half4(nlo1.z, nhi1.z, nlo1.w, nhi1.w);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup float *warpOut = reinterpret_cast<threadgroup float *>(shW[0] + warp * 512u);
    simdgroup_store(acc, warpOut, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint r = idx & 7u;
        uint t = idx >> 3;
        uint outRow = rowBase + r;
        if (outRow < p.rows && t < toks) {
            output[p.outputOffsetWords + size_t(t) * p.rows + outRow] = q4_post_act(warpOut[r * 8u + t], p.residualActInvStreams);
        }
    }
}

kernel void eos_rmoe_q4_matvec_b8(
        device const uint *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Q4MatVecParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[16 * 64];
    threadgroup half shW[4 * 512];
    q4_gemm_mm_impl<16u>(weight, input, output, p, shX, shW, tid, tgid);
}

kernel void eos_rmoe_q4_matvec_b32(
        device const uint *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Q4MatVecParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[32 * 64];
    threadgroup half shW[4 * 512];
    q4_gemm_mm_impl<32u>(weight, input, output, p, shX, shW, tid, tgid);
}

kernel void eos_rmoe_q4_matvec_b64(
        device const uint *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Q4MatVecParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[64 * 64];
    threadgroup half shW[4 * 512];
    q4_gemm_mm_impl<64u>(weight, input, output, p, shX, shW, tid, tgid);
}

kernel void eos_rmoe_q4_gemm_small_b4(
        device const uint *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Q4MatVecParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[4 * 8 * 32];
    threadgroup half shW[4 * 256];
    q4_gemm_small_impl<8u>(weight, input, output, p, shX, shW, tid, tgid);
}

kernel void eos_rmoe_q4_gemm_small_b8(
        device const uint *weight [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Q4MatVecParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half shX[4 * 16 * 32];
    threadgroup half shW[4 * 256];
    q4_gemm_small_impl<16u>(weight, input, output, p, shX, shW, tid, tgid);
}

// ---------------------------------------------------------------------------
// 3. Gated DeltaNet (30 layers): Conv1D + L2 Q/K + Decay/Beta + FP32/FP16 State + Output Gate
// ---------------------------------------------------------------------------

struct DeltaNetParams {
    uint keyHeads;
    uint valueHeads;
    uint keyWidth;    // 128
    uint valueWidth;  // 128
    uint qkvRows;     // (2*keyHeads + valueHeads) * 128
    uint convWidth;   // 4
    float eps;
    uint siluGate;
    uint fp16State;
    uint batch;
    uint seqOffset;
    uint saveCkpt; // 1 => write post-seq state to PtrTable[seq+1] for zero-replay draft rollback
};

// Per-slot pointer table using Metal 3+ direct GPU pointers (gpuAddress).
struct PtrTable {
    device float *ptr[16];
};
struct HalfPtrTable {
    device half *ptr[16];
};
struct BytePtrTable {
    device uchar *ptr[16];
};

// Grid: (keyHeads + valueHeads, batch, 1), Threadgroup: (128, 1, 1)
// Performs causal conv1d (k=4) + SiLU + history shift, L2-normalizes Q & K, computes q.k and decay/beta.
kernel void eos_rmoe_delta_conv_qk_gates(
        device const float *qkv [[buffer(0)]],
        device const PtrTable *convPtrs [[buffer(1)]],
        device const float *convWeight [[buffer(2)]], // [qkvRows, convWidth]
        device float *convOut [[buffer(3)]],          // [batch, qkvRows]
        device float *dotOut [[buffer(4)]],           // [batch, keyHeads]
        device const float *aIn [[buffer(5)]],        // [batch, valueHeads]
        device const float *bIn [[buffer(6)]],        // [batch, valueHeads]
        device const float *aLog [[buffer(7)]],       // [valueHeads]
        device const float *dtBias [[buffer(8)]],     // [valueHeads]
        device float *decayOut [[buffer(9)]],         // [batch, valueHeads]
        device float *betaOut [[buffer(10)]],         // [batch, valueHeads]
        constant DeltaNetParams &p [[buffer(11)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint seq = p.seqOffset + tgid.y;
    uint block = tgid.x;
    uint kw = p.keyWidth; // 128
    uint histW = p.convWidth - 1; // 3
    device const float *seqQKV = qkv + size_t(seq) * p.qkvRows;
    device float *seqOut = convOut + size_t(seq) * p.qkvRows;
    device float *seqHist = convPtrs->ptr[seq];

    if (block < p.keyHeads) {
        // Compute both Q head `block` and K head `block`, L2-normalize both, and store q.k!
        uint qCh = block * kw + tid;
        uint kCh = (p.keyHeads + block) * kw + tid;

        // Conv Q
        float qRaw = seqQKV[qCh];
        device const float *wQ = convWeight + size_t(qCh) * p.convWidth;
        device float *hQ = seqHist + size_t(qCh) * histW;
        float qSum = qRaw * wQ[histW];
        for (uint j = 0; j < histW; ++j) qSum = fma(hQ[j], wQ[j], qSum);
        for (uint j = 1; j < histW; ++j) hQ[j - 1] = hQ[j];
        if (histW > 0) hQ[histW - 1] = qRaw;
        float qVal = qSum * q4_sigmoid(qSum);

        // Conv K
        float kRaw = seqQKV[kCh];
        device const float *wK = convWeight + size_t(kCh) * p.convWidth;
        device float *hK = seqHist + size_t(kCh) * histW;
        float kSum = kRaw * wK[histW];
        for (uint j = 0; j < histW; ++j) kSum = fma(hK[j], wK[j], kSum);
        for (uint j = 1; j < histW; ++j) hK[j - 1] = hK[j];
        if (histW > 0) hK[histW - 1] = kRaw;
        float kVal = kSum * q4_sigmoid(kSum);

        // L2 norms across 128 elements (4 simdgroups)
        float qSq = simd_sum(qVal * qVal);
        float kSq = simd_sum(kVal * kVal);
        threadgroup float shQ[4], shK[4], shDot[4];
        uint warp = tid >> 5, lane = tid & 31;
        if (lane == 0) { shQ[warp] = qSq; shK[warp] = kSq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float qInv, kInv;
        if (tid == 0) {
            float qs = shQ[0] + shQ[1] + shQ[2] + shQ[3];
            float ks = shK[0] + shK[1] + shK[2] + shK[3];
            qInv = (1.0f / sqrt(float(kw))) * rsqrt(qs + 1e-6f);
            kInv = rsqrt(ks + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qVal *= qInv;
        kVal *= kInv;
        seqOut[qCh] = qVal;
        seqOut[kCh] = kVal;

        float qk = simd_sum(qVal * kVal);
        if (lane == 0) shDot[warp] = qk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            dotOut[size_t(seq) * p.keyHeads + block] = shDot[0] + shDot[1] + shDot[2] + shDot[3];
        }
        return;
    }

    // Value head `vh = block - keyHeads`
    uint vh = block - p.keyHeads;
    uint vCh = (2 * p.keyHeads + vh) * kw + tid;
    float vRaw = seqQKV[vCh];
    device const float *wV = convWeight + size_t(vCh) * p.convWidth;
    device float *hV = seqHist + size_t(vCh) * histW;
    float vSum = vRaw * wV[histW];
    for (uint j = 0; j < histW; ++j) vSum = fma(hV[j], wV[j], vSum);
    for (uint j = 1; j < histW; ++j) hV[j - 1] = hV[j];
    if (histW > 0) hV[histW - 1] = vRaw;
    seqOut[vCh] = vSum * q4_sigmoid(vSum);

    if (tid == 0) {
        float a = aIn[size_t(seq) * p.valueHeads + vh];
        float b = bIn[size_t(seq) * p.valueHeads + vh];
        decayOut[size_t(seq) * p.valueHeads + vh] = exp(-exp(aLog[vh]) * q4_softplus(a + dtBias[vh]));
        betaOut[size_t(seq) * p.valueHeads + vh] = q4_sigmoid(b);
    }
}

// Register-resident multi-token causal DeltaNet Conv1D + L2 Q/K + Gates!
// Keeps the 3-tap conv history in registers across all p.batch tokens -> 1 DRAM load + 1 DRAM store!
// Grid: (keyHeads + valueHeads, 1, 1), Threadgroup: (128, 1, 1)
kernel void eos_rmoe_delta_conv_causal(
        device const float *qkv [[buffer(0)]],
        device const PtrTable *convPtrs [[buffer(1)]],
        device const float *convWeight [[buffer(2)]],
        device float *convOut [[buffer(3)]],
        device float *dotOut [[buffer(4)]],
        device const float *aIn [[buffer(5)]],
        device const float *bIn [[buffer(6)]],
        device const float *aLog [[buffer(7)]],
        device const float *dtBias [[buffer(8)]],
        device float *decayOut [[buffer(9)]],
        device float *betaOut [[buffer(10)]],
        constant DeltaNetParams &p [[buffer(11)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint block = tgid.x;
    uint kw = p.keyWidth; // 128
    uint histW = p.convWidth - 1u; // 3
    device float *seqHist = convPtrs->ptr[p.seqOffset];

    if (block < p.keyHeads) {
        uint qCh = block * kw + tid;
        uint kCh = (p.keyHeads + block) * kw + tid;
        device const float *wQ = convWeight + size_t(qCh) * p.convWidth;
        device const float *wK = convWeight + size_t(kCh) * p.convWidth;
        device float *hQPtr = seqHist + size_t(qCh) * histW;
        device float *hKPtr = seqHist + size_t(kCh) * histW;

        float qh0 = (histW > 0u) ? hQPtr[0] : 0.0f;
        float qh1 = (histW > 1u) ? hQPtr[1] : 0.0f;
        float qh2 = (histW > 2u) ? hQPtr[2] : 0.0f;
        float qw0 = wQ[0], qw1 = (p.convWidth > 1u) ? wQ[1] : 0.0f, qw2 = (p.convWidth > 2u) ? wQ[2] : 0.0f, qw3 = (p.convWidth > 3u) ? wQ[3] : 0.0f;

        float kh0 = (histW > 0u) ? hKPtr[0] : 0.0f;
        float kh1 = (histW > 1u) ? hKPtr[1] : 0.0f;
        float kh2 = (histW > 2u) ? hKPtr[2] : 0.0f;
        float kw0 = wK[0], kw1 = (p.convWidth > 1u) ? wK[1] : 0.0f, kw2 = (p.convWidth > 2u) ? wK[2] : 0.0f, kw3 = (p.convWidth > 3u) ? wK[3] : 0.0f;

        threadgroup float shQ[4], shK[4], shDot[4];
        threadgroup float qInv, kInv;
        uint warp = tid >> 5, lane = tid & 31;

        for (uint k = 0u; k < p.batch; ++k) {
            uint seq = p.seqOffset + k;
            device const float *seqQKV = qkv + size_t(seq) * p.qkvRows;
            device float *seqOut = convOut + size_t(seq) * p.qkvRows;
            float qRaw = seqQKV[qCh];
            float kRaw = seqQKV[kCh];
            float qSum, kSum;
            if (histW == 3u) {
                qSum = fma(qh0, qw0, fma(qh1, qw1, fma(qh2, qw2, qRaw * qw3)));
                qh0 = qh1; qh1 = qh2; qh2 = qRaw;
                kSum = fma(kh0, kw0, fma(kh1, kw1, fma(kh2, kw2, kRaw * kw3)));
                kh0 = kh1; kh1 = kh2; kh2 = kRaw;
            } else {
                qSum = qRaw * wQ[histW];
                for (uint j = 0u; j < histW; ++j) qSum = fma(hQPtr[j], wQ[j], qSum);
                for (uint j = 1u; j < histW; ++j) hQPtr[j - 1u] = hQPtr[j];
                if (histW > 0u) hQPtr[histW - 1u] = qRaw;
                kSum = kRaw * wK[histW];
                for (uint j = 0u; j < histW; ++j) kSum = fma(hKPtr[j], wK[j], kSum);
                for (uint j = 1u; j < histW; ++j) hKPtr[j - 1u] = hKPtr[j];
                if (histW > 0u) hKPtr[histW - 1u] = kRaw;
            }
            float qVal = qSum * q4_sigmoid(qSum);
            float kVal = kSum * q4_sigmoid(kSum);
            float qSq = simd_sum(qVal * qVal);
            float kSq = simd_sum(kVal * kVal);
            if (lane == 0u) { shQ[warp] = qSq; shK[warp] = kSq; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float qs = shQ[0] + shQ[1] + shQ[2] + shQ[3];
                float ks = shK[0] + shK[1] + shK[2] + shK[3];
                qInv = (1.0f / sqrt(float(kw))) * rsqrt(qs + 1e-6f);
                kInv = rsqrt(ks + 1e-6f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qVal *= qInv;
            kVal *= kInv;
            seqOut[qCh] = qVal;
            seqOut[kCh] = kVal;

            float qk = simd_sum(qVal * kVal);
            if (lane == 0u) shDot[warp] = qk;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                dotOut[size_t(seq) * p.keyHeads + block] = shDot[0] + shDot[1] + shDot[2] + shDot[3];
            }
            if (p.saveCkpt != 0u && k + 1u < p.batch) {
                device float *ckHist = convPtrs->ptr[seq + 1u];
                device float *ckQ = ckHist + size_t(qCh) * histW;
                device float *ckK = ckHist + size_t(kCh) * histW;
                if (histW == 3u) {
                    ckQ[0] = qh0; ckQ[1] = qh1; ckQ[2] = qh2;
                    ckK[0] = kh0; ckK[1] = kh1; ckK[2] = kh2;
                } else {
                    for (uint j = 0u; j < histW; ++j) { ckQ[j] = hQPtr[j]; ckK[j] = hKPtr[j]; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (histW == 3u) {
            hQPtr[0] = qh0; hQPtr[1] = qh1; hQPtr[2] = qh2;
            hKPtr[0] = kh0; hKPtr[1] = kh1; hKPtr[2] = kh2;
        }
        return;
    }

    uint vh = block - p.keyHeads;
    uint vCh = (2u * p.keyHeads + vh) * kw + tid;
    device const float *wV = convWeight + size_t(vCh) * p.convWidth;
    device float *hVPtr = seqHist + size_t(vCh) * histW;
    float vh0 = (histW > 0u) ? hVPtr[0] : 0.0f;
    float vh1 = (histW > 1u) ? hVPtr[1] : 0.0f;
    float vh2 = (histW > 2u) ? hVPtr[2] : 0.0f;
    float vw0 = wV[0], vw1 = (p.convWidth > 1u) ? wV[1] : 0.0f, vw2 = (p.convWidth > 2u) ? wV[2] : 0.0f, vw3 = (p.convWidth > 3u) ? wV[3] : 0.0f;
    float expALog = (tid == 0u) ? exp(aLog[vh]) : 0.0f;
    float dtB = (tid == 0u) ? dtBias[vh] : 0.0f;

    for (uint k = 0u; k < p.batch; ++k) {
        uint seq = p.seqOffset + k;
        float vRaw = qkv[size_t(seq) * p.qkvRows + vCh];
        float vSum;
        if (histW == 3u) {
            vSum = fma(vh0, vw0, fma(vh1, vw1, fma(vh2, vw2, vRaw * vw3)));
            vh0 = vh1; vh1 = vh2; vh2 = vRaw;
        } else {
            vSum = vRaw * wV[histW];
            for (uint j = 0u; j < histW; ++j) vSum = fma(hVPtr[j], wV[j], vSum);
            for (uint j = 1u; j < histW; ++j) hVPtr[j - 1u] = hVPtr[j];
            if (histW > 0u) hVPtr[histW - 1u] = vRaw;
        }
        convOut[size_t(seq) * p.qkvRows + vCh] = vSum * q4_sigmoid(vSum);
        if (tid == 0u) {
            float a = aIn[size_t(seq) * p.valueHeads + vh];
            float b = bIn[size_t(seq) * p.valueHeads + vh];
            decayOut[size_t(seq) * p.valueHeads + vh] = exp(-expALog * q4_softplus(a + dtB));
            betaOut[size_t(seq) * p.valueHeads + vh] = q4_sigmoid(b);
        }
        if (p.saveCkpt != 0u && k + 1u < p.batch) {
            device float *ckV = convPtrs->ptr[seq + 1u] + size_t(vCh) * histW;
            if (histW == 3u) {
                ckV[0] = vh0; ckV[1] = vh1; ckV[2] = vh2;
            } else {
                for (uint j = 0u; j < histW; ++j) ckV[j] = hVPtr[j];
            }
        }
    }
    if (histW == 3u) {
        hVPtr[0] = vh0; hVPtr[1] = vh1; hVPtr[2] = vh2;
    }
}

// Grid: (valueHeads * 4, batch, 1), Threadgroup: (256, 1, 1) -> 8 simdgroups split the 128 rows
// (16 rows/thread in 4 float4 registers — ZERO arrays, ZERO stack spills!), single-pass S read+write!
// Grid: (valueHeads * 2, batch, 1), Threadgroup: (256, 1, 1)
// 128-byte cacheline-coalesced half2/float2 DeltaNet recurrent state update (2 col-tiles of 64 cols = 32 half2/float2)!
kernel void eos_rmoe_delta_recurrent(
        device const float *convOut [[buffer(0)]],
        device const float *dotIn [[buffer(1)]],
        device const float *decayIn [[buffer(2)]],
        device const float *betaIn [[buffer(3)]],
        device const PtrTable *statePtrsF32 [[buffer(4)]],
        device const HalfPtrTable *statePtrsF16 [[buffer(5)]],
        device float *gatedOut [[buffer(6)]], // [batch, valueHeads * 128]
        constant DeltaNetParams &p [[buffer(7)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint seq = p.seqOffset + tgid.y;
    uint vh = tgid.x >> 1;
    uint colTile = tgid.x & 1u;
    uint warp = tid >> 5;   // 0..7 -> 16 rows each
    uint lane = tid & 31;
    uint j2 = colTile * 32u + lane; // half2/float2 column index in [0..63]
    uint qh = vh / (p.valueHeads / p.keyHeads);

    device const float *seqConv = convOut + size_t(seq) * p.qkvRows;
    device const float *qPtr = seqConv + size_t(qh) * 128u;
    device const float *kPtr = seqConv + size_t(p.keyHeads + qh) * 128u;
    device const float2 *vPtr2 = reinterpret_cast<device const float2 *>(seqConv + size_t(2u * p.keyHeads + vh) * 128u);
    float2 vVal = vPtr2[j2];
    float qDotK = dotIn[size_t(seq) * p.keyHeads + qh];
    float dec = decayIn[size_t(seq) * p.valueHeads + vh];
    float beta = betaIn[size_t(seq) * p.valueHeads + vh];

    threadgroup float shQ[128], shK[128];
    if (tid < 128u) {
        shQ[tid] = qPtr[tid];
        shK[tid] = kPtr[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r0 = warp * 16u;
    float4 k0 = float4(shK[r0+0], shK[r0+1], shK[r0+2], shK[r0+3]);
    float4 k1 = float4(shK[r0+4], shK[r0+5], shK[r0+6], shK[r0+7]);
    float4 k2 = float4(shK[r0+8], shK[r0+9], shK[r0+10], shK[r0+11]);
    float4 k3 = float4(shK[r0+12], shK[r0+13], shK[r0+14], shK[r0+15]);
    float4 q0 = float4(shQ[r0+0], shQ[r0+1], shQ[r0+2], shQ[r0+3]);
    float4 q1 = float4(shQ[r0+4], shQ[r0+5], shQ[r0+6], shQ[r0+7]);
    float4 q2 = float4(shQ[r0+8], shQ[r0+9], shQ[r0+10], shQ[r0+11]);
    float4 q3 = float4(shQ[r0+12], shQ[r0+13], shQ[r0+14], shQ[r0+15]);

    size_t headBase2 = (size_t(vh) * 128u * 128u) >> 1;
    threadgroup float2 shPred[8][32], shRes[8][32];

    float4 s0x, s1x, s2x, s3x;
    float4 s0y, s1y, s2y, s3y;
    if (p.fp16State != 0u) {
        device half2 *S = reinterpret_cast<device half2 *>(statePtrsF16->ptr[seq]) + headBase2 + r0 * 64u + j2;
        float2 a0 = float2(S[0*64]) * dec, a1 = float2(S[1*64]) * dec, a2 = float2(S[2*64]) * dec, a3 = float2(S[3*64]) * dec;
        float2 b0 = float2(S[4*64]) * dec, b1 = float2(S[5*64]) * dec, b2 = float2(S[6*64]) * dec, b3 = float2(S[7*64]) * dec;
        float2 c0 = float2(S[8*64]) * dec, c1 = float2(S[9*64]) * dec, c2 = float2(S[10*64]) * dec, c3 = float2(S[11*64]) * dec;
        float2 d0 = float2(S[12*64]) * dec, d1 = float2(S[13*64]) * dec, d2 = float2(S[14*64]) * dec, d3 = float2(S[15*64]) * dec;
        s0x = float4(a0.x, a1.x, a2.x, a3.x); s0y = float4(a0.y, a1.y, a2.y, a3.y);
        s1x = float4(b0.x, b1.x, b2.x, b3.x); s1y = float4(b0.y, b1.y, b2.y, b3.y);
        s2x = float4(c0.x, c1.x, c2.x, c3.x); s2y = float4(c0.y, c1.y, c2.y, c3.y);
        s3x = float4(d0.x, d1.x, d2.x, d3.x); s3y = float4(d0.y, d1.y, d2.y, d3.y);
    } else {
        device float2 *S = reinterpret_cast<device float2 *>(statePtrsF32->ptr[seq]) + headBase2 + r0 * 64u + j2;
        float2 a0 = S[0*64] * dec, a1 = S[1*64] * dec, a2 = S[2*64] * dec, a3 = S[3*64] * dec;
        float2 b0 = S[4*64] * dec, b1 = S[5*64] * dec, b2 = S[6*64] * dec, b3 = S[7*64] * dec;
        float2 c0 = S[8*64] * dec, c1 = S[9*64] * dec, c2 = S[10*64] * dec, c3 = S[11*64] * dec;
        float2 d0 = S[12*64] * dec, d1 = S[13*64] * dec, d2 = S[14*64] * dec, d3 = S[15*64] * dec;
        s0x = float4(a0.x, a1.x, a2.x, a3.x); s0y = float4(a0.y, a1.y, a2.y, a3.y);
        s1x = float4(b0.x, b1.x, b2.x, b3.x); s1y = float4(b0.y, b1.y, b2.y, b3.y);
        s2x = float4(c0.x, c1.x, c2.x, c3.x); s2y = float4(c0.y, c1.y, c2.y, c3.y);
        s3x = float4(d0.x, d1.x, d2.x, d3.x); s3y = float4(d0.y, d1.y, d2.y, d3.y);
    }

    shPred[warp][lane] = float2(
        dot(s0x, k0) + dot(s1x, k1) + dot(s2x, k2) + dot(s3x, k3),
        dot(s0y, k0) + dot(s1y, k1) + dot(s2y, k2) + dot(s3y, k3));
    shRes[warp][lane] = float2(
        dot(s0x, q0) + dot(s1x, q1) + dot(s2x, q2) + dot(s3x, q3),
        dot(s0y, q0) + dot(s1y, q1) + dot(s2y, q2) + dot(s3y, q3));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 totalPred = (shPred[0][lane] + shPred[1][lane] + shPred[2][lane] + shPred[3][lane])
                     + (shPred[4][lane] + shPred[5][lane] + shPred[6][lane] + shPred[7][lane]);
    float2 delta = (vVal - totalPred) * beta;
    if (warp == 0u) {
        float2 totalRes = (shRes[0][lane] + shRes[1][lane] + shRes[2][lane] + shRes[3][lane])
                        + (shRes[4][lane] + shRes[5][lane] + shRes[6][lane] + shRes[7][lane]);
        device float2 *gOut2 = reinterpret_cast<device float2 *>(gatedOut + size_t(seq) * (p.valueHeads * 128u) + size_t(vh) * 128u);
        gOut2[j2] = fma(float2(qDotK), delta, totalRes);
    }
    s0x = fma(k0, delta.x, s0x); s1x = fma(k1, delta.x, s1x); s2x = fma(k2, delta.x, s2x); s3x = fma(k3, delta.x, s3x);
    s0y = fma(k0, delta.y, s0y); s1y = fma(k1, delta.y, s1y); s2y = fma(k2, delta.y, s2y); s3y = fma(k3, delta.y, s3y);
    if (p.fp16State != 0u) {
        device half2 *S = reinterpret_cast<device half2 *>(statePtrsF16->ptr[seq]) + headBase2 + r0 * 64u + j2;
        S[0*64]  = half2(s0x.x, s0y.x); S[1*64]  = half2(s0x.y, s0y.y); S[2*64]  = half2(s0x.z, s0y.z); S[3*64]  = half2(s0x.w, s0y.w);
        S[4*64]  = half2(s1x.x, s1y.x); S[5*64]  = half2(s1x.y, s1y.y); S[6*64]  = half2(s1x.z, s1y.z); S[7*64]  = half2(s1x.w, s1y.w);
        S[8*64]  = half2(s2x.x, s2y.x); S[9*64]  = half2(s2x.y, s2y.y); S[10*64] = half2(s2x.z, s2y.z); S[11*64] = half2(s2x.w, s2y.w);
        S[12*64] = half2(s3x.x, s3y.x); S[13*64] = half2(s3x.y, s3y.y); S[14*64] = half2(s3x.z, s3y.z); S[15*64] = half2(s3x.w, s3y.w);
    } else {
        device float2 *S = reinterpret_cast<device float2 *>(statePtrsF32->ptr[seq]) + headBase2 + r0 * 64u + j2;
        S[0*64]  = float2(s0x.x, s0y.x); S[1*64]  = float2(s0x.y, s0y.y); S[2*64]  = float2(s0x.z, s0y.z); S[3*64]  = float2(s0x.w, s0y.w);
        S[4*64]  = float2(s1x.x, s1y.x); S[5*64]  = float2(s1x.y, s1y.y); S[6*64]  = float2(s1x.z, s1y.z); S[7*64]  = float2(s1x.w, s1y.w);
        S[8*64]  = float2(s2x.x, s2y.x); S[9*64]  = float2(s2x.y, s2y.y); S[10*64] = float2(s2x.z, s2y.z); S[11*64] = float2(s2x.w, s2y.w);
        S[12*64] = float2(s3x.x, s3y.x); S[13*64] = float2(s3x.y, s3y.y); S[14*64] = float2(s3x.z, s3y.z); S[15*64] = float2(s3x.w, s3y.w);
    }
}

// Register-resident multi-token causal DeltaNet recurrence!
// Loads S[128,128] ONCE from DRAM into registers, loops over all p.batch sequential tokens
// in registers (94%+ less DRAM traffic, 16x fewer barriers!), writes S ONCE at the end!
// Grid: (valueHeads * 2, 1, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_delta_recurrent_causal(
        device const float *convOut [[buffer(0)]],
        device const float *dotIn [[buffer(1)]],
        device const float *decayIn [[buffer(2)]],
        device const float *betaIn [[buffer(3)]],
        device const PtrTable *statePtrsF32 [[buffer(4)]],
        device const HalfPtrTable *statePtrsF16 [[buffer(5)]],
        device float *gatedOut [[buffer(6)]],
        constant DeltaNetParams &p [[buffer(7)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint vh = tgid.x >> 1;
    uint colTile = tgid.x & 1u;
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint j2 = colTile * 32u + lane;
    uint qh = vh / (p.valueHeads / p.keyHeads);
    uint r0 = warp * 16u;
    size_t headBase2 = (size_t(vh) * 128u * 128u) >> 1;

    float4 s0x, s1x, s2x, s3x;
    float4 s0y, s1y, s2y, s3y;
    if (p.fp16State != 0u) {
        device half2 *S = reinterpret_cast<device half2 *>(statePtrsF16->ptr[p.seqOffset]) + headBase2 + r0 * 64u + j2;
        float2 a0 = float2(S[0*64]),  a1 = float2(S[1*64]),  a2 = float2(S[2*64]),  a3 = float2(S[3*64]);
        float2 b0 = float2(S[4*64]),  b1 = float2(S[5*64]),  b2 = float2(S[6*64]),  b3 = float2(S[7*64]);
        float2 c0 = float2(S[8*64]),  c1 = float2(S[9*64]),  c2 = float2(S[10*64]), c3 = float2(S[11*64]);
        float2 d0 = float2(S[12*64]), d1 = float2(S[13*64]), d2 = float2(S[14*64]), d3 = float2(S[15*64]);
        s0x = float4(a0.x, a1.x, a2.x, a3.x); s0y = float4(a0.y, a1.y, a2.y, a3.y);
        s1x = float4(b0.x, b1.x, b2.x, b3.x); s1y = float4(b0.y, b1.y, b2.y, b3.y);
        s2x = float4(c0.x, c1.x, c2.x, c3.x); s2y = float4(c0.y, c1.y, c2.y, c3.y);
        s3x = float4(d0.x, d1.x, d2.x, d3.x); s3y = float4(d0.y, d1.y, d2.y, d3.y);
    } else {
        device float2 *S = reinterpret_cast<device float2 *>(statePtrsF32->ptr[p.seqOffset]) + headBase2 + r0 * 64u + j2;
        float2 a0 = S[0*64],  a1 = S[1*64],  a2 = S[2*64],  a3 = S[3*64];
        float2 b0 = S[4*64],  b1 = S[5*64],  b2 = S[6*64],  b3 = S[7*64];
        float2 c0 = S[8*64],  c1 = S[9*64],  c2 = S[10*64], c3 = S[11*64];
        float2 d0 = S[12*64], d1 = S[13*64], d2 = S[14*64], d3 = S[15*64];
        s0x = float4(a0.x, a1.x, a2.x, a3.x); s0y = float4(a0.y, a1.y, a2.y, a3.y);
        s1x = float4(b0.x, b1.x, b2.x, b3.x); s1y = float4(b0.y, b1.y, b2.y, b3.y);
        s2x = float4(c0.x, c1.x, c2.x, c3.x); s2y = float4(c0.y, c1.y, c2.y, c3.y);
        s3x = float4(d0.x, d1.x, d2.x, d3.x); s3y = float4(d0.y, d1.y, d2.y, d3.y);
    }

    threadgroup float shQ[128], shK[128];
    threadgroup float2 shPred[8][32], shRes[8][32];

    for (uint k = 0u; k < p.batch; ++k) {
        uint seq = p.seqOffset + k;
        device const float *seqConv = convOut + size_t(seq) * p.qkvRows;
        device const float *qPtr = seqConv + size_t(qh) * 128u;
        device const float *kPtr = seqConv + size_t(p.keyHeads + qh) * 128u;
        device const float2 *vPtr2 = reinterpret_cast<device const float2 *>(seqConv + size_t(2u * p.keyHeads + vh) * 128u);
        float2 vVal = vPtr2[j2];
        float qDotK = dotIn[size_t(seq) * p.keyHeads + qh];
        float dec = decayIn[size_t(seq) * p.valueHeads + vh];
        float beta = betaIn[size_t(seq) * p.valueHeads + vh];

        if (tid < 128u) {
            shQ[tid] = qPtr[tid];
            shK[tid] = kPtr[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 k0 = float4(shK[r0+0], shK[r0+1], shK[r0+2], shK[r0+3]);
        float4 k1 = float4(shK[r0+4], shK[r0+5], shK[r0+6], shK[r0+7]);
        float4 k2 = float4(shK[r0+8], shK[r0+9], shK[r0+10], shK[r0+11]);
        float4 k3 = float4(shK[r0+12], shK[r0+13], shK[r0+14], shK[r0+15]);
        float4 q0 = float4(shQ[r0+0], shQ[r0+1], shQ[r0+2], shQ[r0+3]);
        float4 q1 = float4(shQ[r0+4], shQ[r0+5], shQ[r0+6], shQ[r0+7]);
        float4 q2 = float4(shQ[r0+8], shQ[r0+9], shQ[r0+10], shQ[r0+11]);
        float4 q3 = float4(shQ[r0+12], shQ[r0+13], shQ[r0+14], shQ[r0+15]);

        s0x *= dec; s1x *= dec; s2x *= dec; s3x *= dec;
        s0y *= dec; s1y *= dec; s2y *= dec; s3y *= dec;

        shPred[warp][lane] = float2(
            dot(s0x, k0) + dot(s1x, k1) + dot(s2x, k2) + dot(s3x, k3),
            dot(s0y, k0) + dot(s1y, k1) + dot(s2y, k2) + dot(s3y, k3));
        shRes[warp][lane] = float2(
            dot(s0x, q0) + dot(s1x, q1) + dot(s2x, q2) + dot(s3x, q3),
            dot(s0y, q0) + dot(s1y, q1) + dot(s2y, q2) + dot(s3y, q3));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 totalPred = (shPred[0][lane] + shPred[1][lane] + shPred[2][lane] + shPred[3][lane])
                         + (shPred[4][lane] + shPred[5][lane] + shPred[6][lane] + shPred[7][lane]);
        float2 delta = (vVal - totalPred) * beta;
        if (warp == 0u) {
            float2 totalRes = (shRes[0][lane] + shRes[1][lane] + shRes[2][lane] + shRes[3][lane])
                            + (shRes[4][lane] + shRes[5][lane] + shRes[6][lane] + shRes[7][lane]);
            device float2 *gOut2 = reinterpret_cast<device float2 *>(gatedOut + size_t(seq) * (p.valueHeads * 128u) + size_t(vh) * 128u);
            gOut2[j2] = fma(float2(qDotK), delta, totalRes);
        }
        s0x = fma(k0, delta.x, s0x); s1x = fma(k1, delta.x, s1x); s2x = fma(k2, delta.x, s2x); s3x = fma(k3, delta.x, s3x);
        s0y = fma(k0, delta.y, s0y); s1y = fma(k1, delta.y, s1y); s2y = fma(k2, delta.y, s2y); s3y = fma(k3, delta.y, s3y);
        if (p.saveCkpt != 0u && k + 1u < p.batch) {
            if (p.fp16State != 0u) {
                device half2 *Ck = reinterpret_cast<device half2 *>(statePtrsF16->ptr[seq + 1u]) + headBase2 + r0 * 64u + j2;
                Ck[0*64]  = half2(s0x.x, s0y.x); Ck[1*64]  = half2(s0x.y, s0y.y); Ck[2*64]  = half2(s0x.z, s0y.z); Ck[3*64]  = half2(s0x.w, s0y.w);
                Ck[4*64]  = half2(s1x.x, s1y.x); Ck[5*64]  = half2(s1x.y, s1y.y); Ck[6*64]  = half2(s1x.z, s1y.z); Ck[7*64]  = half2(s1x.w, s1y.w);
                Ck[8*64]  = half2(s2x.x, s2y.x); Ck[9*64]  = half2(s2x.y, s2y.y); Ck[10*64] = half2(s2x.z, s2y.z); Ck[11*64] = half2(s2x.w, s2y.w);
                Ck[12*64] = half2(s3x.x, s3y.x); Ck[13*64] = half2(s3x.y, s3y.y); Ck[14*64] = half2(s3x.z, s3y.z); Ck[15*64] = half2(s3x.w, s3y.w);
            } else {
                device float2 *Ck = reinterpret_cast<device float2 *>(statePtrsF32->ptr[seq + 1u]) + headBase2 + r0 * 64u + j2;
                Ck[0*64]  = float2(s0x.x, s0y.x); Ck[1*64]  = float2(s0x.y, s0y.y); Ck[2*64]  = float2(s0x.z, s0y.z); Ck[3*64]  = float2(s0x.w, s0y.w);
                Ck[4*64]  = float2(s1x.x, s1y.x); Ck[5*64]  = float2(s1x.y, s1y.y); Ck[6*64]  = float2(s1x.z, s1y.z); Ck[7*64]  = float2(s1x.w, s1y.w);
                Ck[8*64]  = float2(s2x.x, s2y.x); Ck[9*64]  = float2(s2x.y, s2y.y); Ck[10*64] = float2(s2x.z, s2y.z); Ck[11*64] = float2(s2x.w, s2y.w);
                Ck[12*64] = float2(s3x.x, s3y.x); Ck[13*64] = float2(s3x.y, s3y.y); Ck[14*64] = float2(s3x.z, s3y.z); Ck[15*64] = float2(s3x.w, s3y.w);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.fp16State != 0u) {
        device half2 *S = reinterpret_cast<device half2 *>(statePtrsF16->ptr[p.seqOffset]) + headBase2 + r0 * 64u + j2;
        S[0*64]  = half2(s0x.x, s0y.x); S[1*64]  = half2(s0x.y, s0y.y); S[2*64]  = half2(s0x.z, s0y.z); S[3*64]  = half2(s0x.w, s0y.w);
        S[4*64]  = half2(s1x.x, s1y.x); S[5*64]  = half2(s1x.y, s1y.y); S[6*64]  = half2(s1x.z, s1y.z); S[7*64]  = half2(s1x.w, s1y.w);
        S[8*64]  = half2(s2x.x, s2y.x); S[9*64]  = half2(s2x.y, s2y.y); S[10*64] = half2(s2x.z, s2y.z); S[11*64] = half2(s2x.w, s2y.w);
        S[12*64] = half2(s3x.x, s3y.x); S[13*64] = half2(s3x.y, s3y.y); S[14*64] = half2(s3x.z, s3y.z); S[15*64] = half2(s3x.w, s3y.w);
    } else {
        device float2 *S = reinterpret_cast<device float2 *>(statePtrsF32->ptr[p.seqOffset]) + headBase2 + r0 * 64u + j2;
        S[0*64]  = float2(s0x.x, s0y.x); S[1*64]  = float2(s0x.y, s0y.y); S[2*64]  = float2(s0x.z, s0y.z); S[3*64]  = float2(s0x.w, s0y.w);
        S[4*64]  = float2(s1x.x, s1y.x); S[5*64]  = float2(s1x.y, s1y.y); S[6*64]  = float2(s1x.z, s1y.z); S[7*64]  = float2(s1x.w, s1y.w);
        S[8*64]  = float2(s2x.x, s2y.x); S[9*64]  = float2(s2x.y, s2y.y); S[10*64] = float2(s2x.z, s2y.z); S[11*64] = float2(s2x.w, s2y.w);
        S[12*64] = float2(s3x.x, s3y.x); S[13*64] = float2(s3x.y, s3y.y); S[14*64] = float2(s3x.z, s3y.z); S[15*64] = float2(s3x.w, s3y.w);
    }
}

// Sequential fallback helper for chunked WY DeltaNet (high-decay chunks and <32 token tails).
inline void rmoe_delta_seq_chunk_h(
        device const float *convOut,
        device const float *dotIn,
        device const float *decayIn,
        device const float *betaIn,
        device float *gatedOut,
        constant DeltaNetParams &p,
        threadgroup half *shS,
        threadgroup float *shTmp,
        uint vh,
        uint qh,
        uint jBase,
        uint seqBase,
        uint count,
        uint tid) {
    uint grp = tid >> 5;   // 0..3 -> 32 rows each
    uint col = tid & 31u;  // 0..31 -> 1 col each
    uint r0 = grp * 32u;
    size_t outHeadStride = size_t(p.valueHeads) * 128u;
    for (uint k = 0u; k < count; ++k) {
        uint seq = seqBase + k;
        device const float *seqConv = convOut + size_t(seq) * p.qkvRows;
        device const float *qPtr = seqConv + size_t(qh) * 128u;
        device const float *kPtr = seqConv + size_t(p.keyHeads + qh) * 128u;
        float vVal = seqConv[size_t(2u * p.keyHeads + vh) * 128u + jBase + col];
        float qDotK = dotIn[size_t(seq) * p.keyHeads + qh];
        float dec = decayIn[size_t(seq) * p.valueHeads + vh];
        float beta = betaIn[size_t(seq) * p.valueHeads + vh];

        shTmp[tid] = qPtr[tid];
        shTmp[128u + tid] = kPtr[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float pred = 0.0f;
        float res = 0.0f;
        for (uint r = r0; r < r0 + 32u; ++r) {
            float s = float(shS[r * 32u + col]) * dec;
            shS[r * 32u + col] = half(s);
            pred = fma(s, shTmp[128u + r], pred);
            res = fma(s, shTmp[r], res);
        }
        shTmp[256u + grp * 32u + col] = pred;
        shTmp[384u + grp * 32u + col] = res;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float totalPred = (shTmp[256u + col] + shTmp[256u + 32u + col])
                        + (shTmp[256u + 64u + col] + shTmp[256u + 96u + col]);
        float delta = (vVal - totalPred) * beta;
        if (grp == 0u) {
            float totalRes = (shTmp[384u + col] + shTmp[384u + 32u + col])
                           + (shTmp[384u + 64u + col] + shTmp[384u + 96u + col]);
            gatedOut[size_t(seq) * outHeadStride + size_t(vh) * 128u + jBase + col] = fma(qDotK, delta, totalRes);
        }
        for (uint r = r0; r < r0 + 32u; ++r) {
            shS[r * 32u + col] = half(fma(shTmp[128u + r], delta, float(shS[r * 32u + col])));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Helper: compute 8x8 half tile product outH = A * B (via FP32 simdgroup_half8x8 -> half).
inline void rmoe_wy_mm8(
        threadgroup const half *A, uint aStr,
        threadgroup const half *B, uint bStr,
        threadgroup const half *C_add, uint cStr, bool hasAdd,
        threadgroup float *tmpF,
        threadgroup half *outH, uint oStr,
        uint lane) {
    simdgroup_half8x8 mA, mB;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_load(mA, A, aStr);
    simdgroup_load(mB, B, bStr);
    simdgroup_multiply_accumulate(acc, mA, mB, acc);
    simdgroup_store(acc, tmpF, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64u; i += 32u) {
        uint r = i >> 3, c = i & 7u;
        float v = tmpF[i];
        if (hasAdd) v += float(C_add[r * cStr + c]);
        outH[r * oStr + c] = half(v);
    }
}

// 2-Stage Split-WY Parallel Gated DeltaNet Prefill (C = 32, D = 128, BN = 32).
// Per (chunk, vh) packed half layout in wyBuf (stride = 17408 halfs = 34 KB):
//   [0..4095]      W_neg = -T * diag(beta*gamma) * K   [32, 128]
//   [4096..8191]   U     =  T * diag(beta) * V         [32, 128]
//   [8192..12287]  Qg    =  diag(gamma) * Q            [32, 128]
//   [12288..16383] Kt    =  diag(exp(lgEnd-logG)) * K  [32, 128]
//   [16384..17407] M     =  causal_mask(Q * K^T)       [32, 32]
// Per (chunk, vh) wyMeta: float2(isWY ? 1.0f : 0.0f, gEnd).
//
// Stage 1: ALL (valueHeads, numChunks) run completely in parallel — zero redundant work!
// Grid: (valueHeads, batch / 32, 1), Threadgroup: (128, 1, 1), TG mem: ~18 KB.
kernel void eos_rmoe_delta_wy_prep(
        device const float *convOut [[buffer(0)]],
        device const float *dotIn [[buffer(1)]],
        device const float *decayIn [[buffer(2)]],
        device const float *betaIn [[buffer(3)]],
        device half *wyBuf [[buffer(4)]],
        device float2 *wyMeta [[buffer(5)]],
        constant DeltaNetParams &p [[buffer(6)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr uint STR = 40u;
    constexpr size_t WY_STRIDE = 17408u;
    uint vh = tgid.x;
    uint cIdx = tgid.y;
    uint numChunks = p.batch >> 5;
    uint qh = vh / (p.valueHeads / p.keyHeads);
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    uint wRow = warp * 8u;
    uint seqBase = p.seqOffset + cIdx * 32u;
    size_t qOff = size_t(qh) * 128u;
    size_t kOff = size_t(p.keyHeads + qh) * 128u;
    size_t vOff = size_t(2u * p.keyHeads + vh) * 128u;
    size_t metaIdx = size_t(cIdx) * p.valueHeads + vh;
    device half *dst = wyBuf + metaIdx * WY_STRIDE;
    device half *dstW  = dst + 0u;
    device half *dstU  = dst + 4096u;
    device half *dstQg = dst + 8192u;
    device half *dstKt = dst + 12288u;
    device half *dstM  = dst + 16384u;

    threadgroup half shK[32u * 128u];       //  8.0 KB
    threadgroup half shT[32u * STR];        //  2.5 KB
    threadgroup half shDelta[32u * STR];    //  2.5 KB
    threadgroup float shF[32u * 32u];       //  4.0 KB
    threadgroup half shTmp8[4u * 64u];      //  0.5 KB
    threadgroup float shLogG[32u];
    threadgroup float shGamma[32u];
    threadgroup float shBeta[32u];
    threadgroup float shQDotK[32u];
    threadgroup float *warpF = shF + warp * 256u;
    threadgroup half *warpH = shTmp8 + warp * 64u;
    (void)numChunks;

    if (tid < 32u) {
        uint seq = seqBase + tid;
        float g = decayIn[size_t(seq) * p.valueHeads + vh];
        float lg = log(max(g, 1e-30f));
        float csum = simd_prefix_inclusive_sum(lg);
        shLogG[tid] = csum;
        shGamma[tid] = exp(csum);
        shBeta[tid] = betaIn[size_t(seq) * p.valueHeads + vh];
        shQDotK[tid] = dotIn[size_t(seq) * p.keyHeads + qh];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!(shLogG[31] >= -20.0f)) {
        if (tid == 0u) wyMeta[metaIdx] = float2(0.0f, 0.0f);
        return;
    }
    float lgEnd = shLogG[31];
    float gEnd = shGamma[31];
    if (tid == 0u) wyMeta[metaIdx] = float2(1.0f, gEnd);

    // Load K[32, 128] into shK and write Kt[32, 128] = exp(lgEnd - logG[t]) * K.
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint t = idx >> 5;
        uint d4 = idx & 31u;
        device const float4 *kSrc = reinterpret_cast<device const float4 *>(convOut + size_t(seqBase + t) * p.qkvRows + kOff);
        float4 kf = kSrc[d4];
        half4 kv = half4(kf);
        uint dstOff = t * 128u + (d4 << 2);
        shK[dstOff + 0u] = kv.x;
        shK[dstOff + 1u] = kv.y;
        shK[dstOff + 2u] = kv.z;
        shK[dstOff + 3u] = kv.w;
        float sc = exp(lgEnd - shLogG[t]);
        *reinterpret_cast<device half4 *>(dstKt + dstOff) = half4(kf * sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. N = -A (strictly lower-triangular: -beta_t * exp(logG[t] - logG[i]) * (k_t . k_i)).
    simdgroup_float8x8 accA[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) accA[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint kk = 0u; kk < 128u; kk += 8u) {
        simdgroup_half8x8 mL;
        simdgroup_load(mL, shK + wRow * 128u + kk, 128u);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            simdgroup_half8x8 mR;
            simdgroup_load(mR, shK + (c * 8u) * 128u + kk, 128u, ulong2(0), true);
            simdgroup_multiply_accumulate(accA[c], mL, mR, accA[c]);
        }
    }
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) simdgroup_store(accA[c], shF + wRow * 32u + c * 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint t = idx >> 5, i = idx & 31u;
        float val = (i < t) ? (-shF[idx] * shBeta[t] * exp(shLogG[t] - shLogG[i])) : 0.0f;
        shT[t * STR + i] = half(val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Parallel 4x4 block-8x8 inversion: T = (I - N)^{-1} into shDelta.
    if (lane < 8u) {
        uint j = lane;
        uint base = wRow * STR + wRow;
        float col[8];
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) col[t] = (t == j) ? 1.0f : 0.0f;
        for (uint t = j + 1u; t < 8u; ++t) {
            float sum = 0.0f;
            for (uint i = j; i < t; ++i) sum = fma(float(shT[base + t * STR + i]), col[i], sum);
            col[t] = sum;
        }
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) shDelta[base + t * STR + j] = half(col[t]);
    }
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint t = idx >> 5, i = idx & 31u;
        if ((t >> 3) != (i >> 3)) shDelta[t * STR + i] = 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp >= 1u) {
        uint r0 = warp * 8u, c0 = (warp - 1u) * 8u;
        rmoe_wy_mm8(shT + r0 * STR + c0, STR, shDelta + c0 * STR + c0, STR,
                    nullptr, 0u, false, warpF, warpH, 8u, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        rmoe_wy_mm8(shDelta + r0 * STR + r0, STR, warpH, 8u,
                    nullptr, 0u, false, warpF, shDelta + r0 * STR + c0, STR, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp >= 2u) {
        uint r0 = warp * 8u, m0 = (warp - 1u) * 8u, c0 = (warp - 2u) * 8u;
        simdgroup_half8x8 mN0, mD0, mN1, mB1;
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_load(mN0, shT + r0 * STR + c0, STR);
        simdgroup_load(mD0, shDelta + c0 * STR + c0, STR);
        simdgroup_multiply_accumulate(acc, mN0, mD0, acc);
        simdgroup_load(mN1, shT + r0 * STR + m0, STR);
        simdgroup_load(mB1, shDelta + m0 * STR + c0, STR);
        simdgroup_multiply_accumulate(acc, mN1, mB1, acc);
        simdgroup_store(acc, warpF, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 64u; i += 32u) warpH[i] = half(warpF[i]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        rmoe_wy_mm8(shDelta + r0 * STR + r0, STR, warpH, 8u,
                    nullptr, 0u, false, warpF, shDelta + r0 * STR + c0, STR, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 3u) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint k = 0u; k < 3u; ++k) {
            simdgroup_half8x8 mN, mB;
            simdgroup_load(mN, shT + 24u * STR + k * 8u, STR);
            simdgroup_load(mB, shDelta + (k * 8u) * STR, STR);
            simdgroup_multiply_accumulate(acc, mN, mB, acc);
        }
        simdgroup_store(acc, warpF, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 64u; i += 32u) warpH[i] = half(warpF[i]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        rmoe_wy_mm8(shDelta + 24u * STR + 24u, STR, warpH, 8u,
                    nullptr, 0u, false, warpF, shDelta + 24u * STR, STR, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Form T_beta (in shT) and T_neg = T * diag(-beta*gamma) (in shDelta).
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint t = idx >> 5, i = idx & 31u;
        float tv = float(shDelta[t * STR + i]);
        shT[t * STR + i] = half(tv * shBeta[i]);
        shDelta[t * STR + i] = half(tv * (-shBeta[i] * shGamma[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Compute W_neg = T_neg * shK [32, 128] -> dstW.
    for (uint d0 = 0u; d0 < 128u; d0 += 32u) {
        simdgroup_float8x8 accW[4];
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) accW[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mT;
            simdgroup_load(mT, shDelta + wRow * STR + kk, STR);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 mK;
                simdgroup_load(mK, shK + kk * 128u + d0 + c * 8u, 128u);
                simdgroup_multiply_accumulate(accW[c], mT, mK, accW[c]);
            }
        }
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) simdgroup_store(accW[c], shF + wRow * 32u + c * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint t = idx >> 3;
            uint d4 = (idx & 7u) << 2;
            float4 fv = *reinterpret_cast<threadgroup const float4 *>(shF + (idx << 2));
            *reinterpret_cast<device half4 *>(dstW + t * 128u + d0 + d4) = half4(fv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Compute M = causal_mask(Q * K^T) -> dstM, and write Qg = diag(gamma) * Q -> dstQg.
    //    Reuses shDelta as Q_tile (4x 32x32 slices, zero extra TG mem!).
    simdgroup_float8x8 accM[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) accM[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint d0 = 0u; d0 < 128u; d0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint t = idx >> 5, d = idx & 31u;
            float qv = convOut[size_t(seqBase + t) * p.qkvRows + qOff + d0 + d];
            shDelta[t * STR + d] = half(qv);
            dstQg[t * 128u + d0 + d] = half(qv * shGamma[t]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mQ;
            simdgroup_load(mQ, shDelta + wRow * STR + kk, STR);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 mKt;
                simdgroup_load(mKt, shK + (c * 8u) * 128u + d0 + kk, 128u, ulong2(0), true);
                simdgroup_multiply_accumulate(accM[c], mQ, mKt, accM[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) simdgroup_store(accM[c], shF + wRow * 32u + c * 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint t = idx >> 5, i = idx & 31u;
        float m = shF[idx];
        if (i < t) m *= exp(shLogG[t] - shLogG[i]);
        else if (i == t) m = shQDotK[t];
        else m = 0.0f;
        dstM[t * 32u + i] = half(m);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Compute U = T_beta * V [32, 128] -> dstU (load V into shK, overwrite safely!).
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint t = idx >> 5, d4 = idx & 31u;
        device const float4 *vSrc = reinterpret_cast<device const float4 *>(convOut + size_t(seqBase + t) * p.qkvRows + vOff);
        half4 vv = half4(vSrc[d4]);
        uint dstOff = t * 128u + (d4 << 2);
        shK[dstOff + 0u] = vv.x;
        shK[dstOff + 1u] = vv.y;
        shK[dstOff + 2u] = vv.z;
        shK[dstOff + 3u] = vv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d0 = 0u; d0 < 128u; d0 += 32u) {
        simdgroup_float8x8 accU[4];
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) accU[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mT;
            simdgroup_load(mT, shT + wRow * STR + kk, STR);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 mV;
                simdgroup_load(mV, shK + kk * 128u + d0 + c * 8u, 128u);
                simdgroup_multiply_accumulate(accU[c], mT, mV, accU[c]);
            }
        }
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) simdgroup_store(accU[c], shF + wRow * 32u + c * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint t = idx >> 3;
            uint d4 = (idx & 7u) << 2;
            float4 fv = *reinterpret_cast<threadgroup const float4 *>(shF + (idx << 2));
            *reinterpret_cast<device half4 *>(dstU + t * 128u + d0 + d4) = half4(fv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Stage 2: Ultra-lightweight sequential chunk scan over precomputed [W_neg, U, Qg, Kt, M].
// Grid: (valueHeads * 4, 1, 1), Threadgroup: (128, 1, 1), TG mem: ~14 KB (high occupancy!).
kernel void eos_rmoe_delta_wy_scan(
        device const float *convOut [[buffer(0)]],
        device const float *dotIn [[buffer(1)]],
        device const float *decayIn [[buffer(2)]],
        device const float *betaIn [[buffer(3)]],
        device const PtrTable *statePtrsF32 [[buffer(4)]],
        device const HalfPtrTable *statePtrsF16 [[buffer(5)]],
        device float *gatedOut [[buffer(6)]],
        device const half *wyBuf [[buffer(7)]],
        device const float2 *wyMeta [[buffer(8)]],
        constant DeltaNetParams &p [[buffer(9)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr size_t WY_STRIDE = 17408u;
    uint vh = tgid.x >> 2;
    uint colTile = tgid.x & 3u;
    uint jBase = colTile * 32u;
    uint qh = vh / (p.valueHeads / p.keyHeads);
    uint warp = tid >> 5;
    uint wRow = warp * 8u;
    size_t headBase2 = (size_t(vh) * 128u * 128u) >> 1;
    size_t outHeadStride = size_t(p.valueHeads) * 128u;

    threadgroup half shS[128u * 32u];     //  8.0 KB
    threadgroup half shDelta[32u * 32u];  //  2.0 KB
    threadgroup float shF[32u * 32u];     //  4.0 KB (total 14 KB!)

    // Load S[128, jBase:jBase+32] once into shS.
    if (p.fp16State != 0u) {
        device const half2 *S = reinterpret_cast<device const half2 *>(statePtrsF16->ptr[p.seqOffset]) + headBase2 + (jBase >> 1);
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 4, c2 = idx & 15u;
            half2 v = S[size_t(r) * 64u + c2];
            shS[r * 32u + (c2 << 1)] = v.x;
            shS[r * 32u + (c2 << 1) + 1u] = v.y;
        }
    } else {
        device const float2 *S = reinterpret_cast<device const float2 *>(statePtrsF32->ptr[p.seqOffset]) + headBase2 + (jBase >> 1);
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 4, c2 = idx & 15u;
            half2 v = half2(S[size_t(r) * 64u + c2]);
            shS[r * 32u + (c2 << 1)] = v.x;
            shS[r * 32u + (c2 << 1) + 1u] = v.y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint numChunks = p.batch >> 5;
    for (uint cIdx = 0u; cIdx < numChunks; ++cIdx) {
        uint seqBase = p.seqOffset + cIdx * 32u;
        size_t metaIdx = size_t(cIdx) * p.valueHeads + vh;
        float2 meta = wyMeta[metaIdx];
        if (meta.x == 0.0f) {
            rmoe_delta_seq_chunk_h(convOut, dotIn, decayIn, betaIn, gatedOut, p,
                                   shS, shF, vh, qh, jBase, seqBase, 32u, tid);
            continue;
        }
        float gEnd = meta.y;
        device const half *src = wyBuf + metaIdx * WY_STRIDE;
        device const half *Wneg = src + 0u;
        device const half *U    = src + 4096u + jBase;
        device const half *Qg   = src + 8192u;
        device const half *Kt   = src + 12288u;
        device const half *M    = src + 16384u;

        // 1. Delta = U + W_neg * S
        simdgroup_float8x8 accD[4];
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) accD[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 mW;
            simdgroup_load(mW, Wneg + wRow * 128u + kk, 128u);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 mS;
                simdgroup_load(mS, shS + kk * 32u + c * 8u, 32u);
                simdgroup_multiply_accumulate(accD[c], mW, mS, accD[c]);
            }
        }
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) simdgroup_store(accD[c], shF + wRow * 32u + c * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint t = idx >> 3, j4 = (idx & 7u) << 2;
            float4 fv = *reinterpret_cast<threadgroup const float4 *>(shF + (idx << 2));
            float4 uv = float4(*reinterpret_cast<device const half4 *>(U + t * 128u + j4));
            *reinterpret_cast<threadgroup half4 *>(shDelta + (idx << 2)) = half4(fv + uv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Y = Qg * S + M * Delta
        simdgroup_float8x8 accY[4];
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) accY[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 mQ;
            simdgroup_load(mQ, Qg + wRow * 128u + kk, 128u);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 mS;
                simdgroup_load(mS, shS + kk * 32u + c * 8u, 32u);
                simdgroup_multiply_accumulate(accY[c], mQ, mS, accY[c]);
            }
        }
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mM;
            simdgroup_load(mM, M + wRow * 32u + kk, 32u);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 mD;
                simdgroup_load(mD, shDelta + kk * 32u + c * 8u, 32u);
                simdgroup_multiply_accumulate(accY[c], mM, mD, accY[c]);
            }
        }
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) simdgroup_store(accY[c], shF + wRow * 32u + c * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint t = idx >> 3, j4 = (idx & 7u) << 2;
            float4 fv = *reinterpret_cast<threadgroup const float4 *>(shF + (idx << 2));
            *reinterpret_cast<device float4 *>(gatedOut + size_t(seqBase + t) * outHeadStride + size_t(vh) * 128u + jBase + j4) = fv;
        }
        // No barrier needed here before reading shDelta/shS since we only read shF to write gatedOut!

        // 3. S = gEnd * S + Kt^T * Delta (4 slices of 32 rows of S, reusing shF).
        for (uint d0 = 0u; d0 < 128u; d0 += 32u) {
            simdgroup_float8x8 accS[4];
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) accS[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 mKt;
                simdgroup_load(mKt, Kt + kk * 128u + d0 + wRow, 128u, ulong2(0), true);
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    simdgroup_half8x8 mD;
                    simdgroup_load(mD, shDelta + kk * 32u + c * 8u, 32u);
                    simdgroup_multiply_accumulate(accS[c], mKt, mD, accS[c]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) simdgroup_store(accS[c], shF + wRow * 32u + c * 8u, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 256u; idx += 128u) {
                uint r = idx >> 3, j4 = (idx & 7u) << 2;
                size_t si = (d0 + r) * 32u + j4;
                float4 sv = float4(*reinterpret_cast<threadgroup const half4 *>(shS + si));
                float4 fv = *reinterpret_cast<threadgroup const float4 *>(shF + (idx << 2));
                *reinterpret_cast<threadgroup half4 *>(shS + si) = half4(fma(sv, gEnd, fv));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Handle any remaining tail tokens (< 32) sequentially.
    uint done = numChunks * 32u;
    if (done < p.batch) {
        rmoe_delta_seq_chunk_h(convOut, dotIn, decayIn, betaIn, gatedOut, p,
                               shS, shF, vh, qh, jBase, p.seqOffset + done, p.batch - done, tid);
    }

    // Write S[128, jBase:jBase+32] back once.
    if (p.fp16State != 0u) {
        device half2 *S = reinterpret_cast<device half2 *>(statePtrsF16->ptr[p.seqOffset]) + headBase2 + (jBase >> 1);
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 4, c2 = idx & 15u;
            S[size_t(r) * 64u + c2] = half2(shS[r * 32u + (c2 << 1)], shS[r * 32u + (c2 << 1) + 1u]);
        }
    } else {
        device float2 *S = reinterpret_cast<device float2 *>(statePtrsF32->ptr[p.seqOffset]) + headBase2 + (jBase >> 1);
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 4, c2 = idx & 15u;
            S[size_t(r) * 64u + c2] = float2(shS[r * 32u + (c2 << 1)], shS[r * 32u + (c2 << 1) + 1u]);
        }
    }
}
kernel void eos_rmoe_delta_output_gate(
        device float *gated [[buffer(0)]],
        device const float *zIn [[buffer(1)]],
        device const float *normW [[buffer(2)]],
        constant DeltaNetParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint seq = tgid.y;
    uint vh = tgid.x;
    size_t off = (size_t(seq) * p.valueHeads + vh) * 128;
    float x = gated[off + tid];
    float sq = simd_sum(x * x);
    threadgroup float shSq[4];
    if ((tid & 31) == 0) shSq[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv;
    if (tid == 0) {
        float total = shSq[0] + shSq[1] + shSq[2] + shSq[3];
        inv = rsqrt(total / 128.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float z = zIn[off + tid];
    float g = q4_sigmoid(z);
    if (p.siluGate != 0) g *= z;
    gated[off + tid] = ((x * inv) * normW[tid]) * g;
}

// ---------------------------------------------------------------------------
// 4. IndexedAttention (10 layers): Q/K RMSNorm + RoPE + KV append + GQA Attend + Q-Gate
// ---------------------------------------------------------------------------

struct IndexedAttnParams {
    uint heads;          // 16
    uint kvHeads;        // 2
    uint width;          // 256
    uint rotaryHalf;     // 32
    uint rotaryWords;    // 64 (2 * rotaryHalf)
    float eps;
    float scale;         // 1/sqrt(width)
    uint kvMode;         // 0=fp32, 1=fp16, 2=q8 (264 B/head), 3=q4 (144 B/head)
    uint batch;
    uint sparseActive;   // 0=dense 0..len-1, 1=Top-K sparse blocks when len/block > budgetBlocks
    uint idxBudget;      // 2048
    uint idxBlock;       // 4
    uint idxBudgetBlocks;// 512
    uint kvHeadBytes;    // 1024 / 512 / 264 / 144
    uint numSplits;      // Split-K partitions for GQA-8 FlashDecoding
    uint prefillCausal;  // 1 => all tokens share PtrTable slot 0
};

// Grid: (heads + kvHeads, batch, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_indexed_prep(
        device float *queryGate [[buffer(0)]], // [batch, heads * 2 * width] (in-place Q normed & RoPE'd)
        device const float *nextK [[buffer(1)]],
        device const float *nextV [[buffer(2)]],
        device const float *qNorm [[buffer(3)]],
        device const float *kNorm [[buffer(4)]],
        device const float *rotary [[buffer(5)]], // [batch, 2 * rotaryHalf]
        device const BytePtrTable *kPtrs [[buffer(6)]],
        device const BytePtrTable *vPtrs [[buffer(7)]],
        device const uint *positions [[buffer(8)]],
        constant IndexedAttnParams &p [[buffer(9)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint seq = tgid.y;
    uint blk = tgid.x;
    uint w = p.width; // 256
    if (tid >= w) return;
    device const float *sinPtr = rotary + size_t(seq) * p.rotaryWords;
    device const float *cosPtr = sinPtr + p.rotaryHalf;

    threadgroup float buf[256];
    threadgroup float warpSq[8];
    threadgroup float warpMin[8];
    threadgroup float inv;

    if (blk < p.heads) {
        size_t qOff = (size_t(seq) * p.heads + blk) * (2 * w);
        float x = queryGate[qOff + tid];
        float sq = simd_sum(x * x);
        if ((tid & 31) == 0) warpSq[tid >> 5] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float t = 0.0f;
            for (uint k = 0; k < 8; ++k) t += warpSq[k];
            inv = rsqrt(t / float(w) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[tid] = (x * inv) * qNorm[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float out = buf[tid];
        if (tid < p.rotaryHalf) {
            float u = buf[tid], v = buf[tid + p.rotaryHalf];
            out = u * cosPtr[tid] - v * sinPtr[tid];
        } else if (tid < 2 * p.rotaryHalf) {
            uint pair = tid - p.rotaryHalf;
            float u = buf[pair], v = buf[tid];
            out = v * cosPtr[pair] + u * sinPtr[pair];
        }
        queryGate[qOff + tid] = out;
        return;
    }

    uint kvh = blk - p.heads;
    size_t kvElems = size_t(p.kvHeads) * w;
    size_t srcOff = size_t(seq) * kvElems + size_t(kvh) * w;
    float kx = nextK[srcOff + tid];
    float sq = simd_sum(kx * kx);
    if ((tid & 31) == 0) warpSq[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint k = 0; k < 8; ++k) t += warpSq[k];
        inv = rsqrt(t / float(w) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf[tid] = (kx * inv) * kNorm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float kOut = buf[tid];
    if (tid < p.rotaryHalf) {
        float u = buf[tid], v = buf[tid + p.rotaryHalf];
        kOut = u * cosPtr[tid] - v * sinPtr[tid];
    } else if (tid < 2 * p.rotaryHalf) {
        uint pair = tid - p.rotaryHalf;
        float u = buf[pair], v = buf[tid];
        kOut = v * cosPtr[pair] + u * sinPtr[pair];
    }
    uint pos = positions[seq];
    uint ptrSlot = (p.prefillCausal != 0u) ? 0u : seq;
    size_t rowByteOff = (size_t(pos) * size_t(p.kvHeads) + size_t(kvh)) * size_t(p.kvHeadBytes);
    device uchar *kDst = kPtrs->ptr[ptrSlot] + rowByteOff;
    device uchar *vDst = vPtrs->ptr[ptrSlot] + rowByteOff;
    float vOut = nextV[srcOff + tid];

    if (p.kvMode == 0) {
        reinterpret_cast<device float *>(kDst)[tid] = kOut;
        reinterpret_cast<device float *>(vDst)[tid] = vOut;
    } else if (p.kvMode == 1) {
        reinterpret_cast<device half *>(kDst)[tid] = half(kOut);
        reinterpret_cast<device half *>(vDst)[tid] = half(vOut);
    } else if (p.kvMode == 2) {
        // Symmetric group-64 INT8 + FP16 scale: [256 int8] + [4 half] = 264 B/head
        uint warp = tid >> 5;
        uint g = tid >> 6;
        float kWMax = simd_max(fabs(kOut));
        if ((tid & 31) == 0) warpSq[warp] = kWMax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kGMax = max(warpSq[2 * g], warpSq[2 * g + 1]);
        half kScH = half(kGMax / 127.0f);
        float kScF = float(kScH);
        float kInv = (kScF > 0.0f) ? (1.0f / kScF) : 0.0f;
        reinterpret_cast<device char *>(kDst)[tid] = char(clamp(rint(kOut * kInv), -127.0f, 127.0f));
        if ((tid & 63) == 0) reinterpret_cast<device half *>(kDst + w)[g] = kScH;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float vWMax = simd_max(fabs(vOut));
        if ((tid & 31) == 0) warpSq[warp] = vWMax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float vGMax = max(warpSq[2 * g], warpSq[2 * g + 1]);
        half vScH = half(vGMax / 127.0f);
        float vScF = float(vScH);
        float vInv = (vScF > 0.0f) ? (1.0f / vScF) : 0.0f;
        reinterpret_cast<device char *>(vDst)[tid] = char(clamp(rint(vOut * vInv), -127.0f, 127.0f));
        if ((tid & 63) == 0) reinterpret_cast<device half *>(vDst + w)[g] = vScH;
    } else {
        // Asymmetric group-64 UINT4 + FP16 (min, scale): [128 packed bytes] + [4 half2] = 144 B/head
        uint warp = tid >> 5;
        uint g = tid >> 6;
        float kWMax = simd_max(kOut);
        float kWMin = simd_min(kOut);
        if ((tid & 31) == 0) {
            warpSq[warp] = kWMax;
            warpMin[warp] = kWMin;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kGMax = max(warpSq[2 * g], warpSq[2 * g + 1]);
        float kGMin = min(warpMin[2 * g], warpMin[2 * g + 1]);
        half kMinH = half(kGMin);
        half kScH = half((kGMax - float(kMinH)) / 15.0f);
        float kScF = float(kScH);
        float kInv = (kScF > 0.0f) ? (1.0f / kScF) : 0.0f;
        uint kNib = uint(clamp(rint((kOut - float(kMinH)) * kInv), 0.0f, 15.0f));
        uint kHi = simd_shuffle_down(kNib, 1);
        if ((tid & 1) == 0) kDst[tid >> 1] = uchar(kNib | (kHi << 4));
        if ((tid & 63) == 0) reinterpret_cast<device half2 *>(kDst + (w >> 1))[g] = half2(kMinH, kScH);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float vWMax = simd_max(vOut);
        float vWMin = simd_min(vOut);
        if ((tid & 31) == 0) {
            warpSq[warp] = vWMax;
            warpMin[warp] = vWMin;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float vGMax = max(warpSq[2 * g], warpSq[2 * g + 1]);
        float vGMin = min(warpMin[2 * g], warpMin[2 * g + 1]);
        half vMinH = half(vGMin);
        half vScH = half((vGMax - float(vMinH)) / 15.0f);
        float vScF = float(vScH);
        float vInv = (vScF > 0.0f) ? (1.0f / vScF) : 0.0f;
        uint vNib = uint(clamp(rint((vOut - float(vMinH)) * vInv), 0.0f, 15.0f));
        uint vHi = simd_shuffle_down(vNib, 1);
        if ((tid & 1) == 0) vDst[tid >> 1] = uchar(vNib | (vHi << 4));
        if ((tid & 63) == 0) reinterpret_cast<device half2 *>(vDst + (w >> 1))[g] = half2(vMinH, vScH);
    }
}

// Grid: (heads, batch, 1), Threadgroup: (128, 1, 1) -> 4-simdgroup zero-barrier FlashDecoding!
// Supports FP32, FP16, Q8 (264 B/head), and Q4 (144 B/head) KV caches + RecurrentMoE block-sparse Top-K!
kernel void eos_rmoe_indexed_attend(
        device const float *queryGate [[buffer(0)]],
        device const BytePtrTable *kPtrs [[buffer(1)]],
        device const BytePtrTable *vPtrs [[buffer(2)]],
        device const uint *positions [[buffer(3)]],
        device const uint *selBlocks [[buffer(4)]], // [batch, idxBudgetBlocks] (used iff sparseActive)
        device float *attnOut [[buffer(5)]],
        constant IndexedAttnParams &p [[buffer(6)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint seq = tgid.y;
    uint h = tgid.x;
    uint w = p.width; // 256
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint kvh = h / (p.heads / p.kvHeads);
    size_t kvRowBytes = size_t(p.kvHeads) * size_t(p.kvHeadBytes);
    size_t kvhByteOff = size_t(kvh) * size_t(p.kvHeadBytes);
    uint len = positions[seq] + 1;

    uint numBlocks = (p.idxBlock > 0) ? (len / p.idxBlock) : 0;
    bool useSparse = (p.sparseActive != 0) && (numBlocks > p.idxBudgetBlocks);
    uint attendCount = len;
    uint tailStart = numBlocks * p.idxBlock;
    device const uint *seqSel = selBlocks + size_t(seq) * p.idxBudgetBlocks;
    if (useSparse) {
        attendCount = p.idxBudget + (len - tailStart);
    }

    size_t qBase4 = ((size_t(seq) * p.heads + h) * (2 * w)) >> 2;
    device const float4 *qg4 = reinterpret_cast<device const float4 *>(queryGate) + qBase4;
    float4 q0 = qg4[lane];
    float4 q1 = qg4[32 + lane];

    float runMax = -INFINITY;
    float runSum = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    uint ptrSlot = (p.prefillCausal != 0u) ? 0u : seq;
    device const uchar *kBase = kPtrs->ptr[ptrSlot] + kvhByteOff;
    device const uchar *vBase = vPtrs->ptr[ptrSlot] + kvhByteOff;
    uint g0 = lane >> 4;        // 0 for lane 0..15, 1 for lane 16..31
    uint g1 = 2u + (lane >> 4); // 2 for lane 0..15, 3 for lane 16..31

    if (p.kvMode == 3) {
        // Asymmetric group-64 Q4 KV: 144 B/head ([128 packed bytes] + [4 half2(min,scale)])
        for (uint idx = warp; idx < attendCount; idx += 4) {
            uint pos = idx;
            if (useSparse) {
                pos = (idx < p.idxBudget)
                    ? (seqSel[idx / p.idxBlock] * p.idxBlock + (idx % p.idxBlock))
                    : (tailStart + (idx - p.idxBudget));
            }
            size_t off = size_t(pos) * kvRowBytes;
            device const uchar *kr = kBase + off;
            device const ushort *k16 = reinterpret_cast<device const ushort *>(kr);
            device const half2 *km = reinterpret_cast<device const half2 *>(kr + (w >> 1));
            ushort pk0 = k16[lane];
            ushort pk1 = k16[32 + lane];
            float2 m0 = float2(km[g0]);
            float2 m1 = float2(km[g1]);
            float4 k0 = float4(pk0 & 0xFu, (pk0 >> 4) & 0xFu, (pk0 >> 8) & 0xFu, (pk0 >> 12) & 0xFu) * m0.y + m0.x;
            float4 k1 = float4(pk1 & 0xFu, (pk1 >> 4) & 0xFu, (pk1 >> 8) & 0xFu, (pk1 >> 12) & 0xFu) * m1.y + m1.x;

            float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * p.scale;
            float newMax = max(runMax, sc);
            float alpha = (runSum == 0.0f) ? 0.0f : exp(runMax - newMax);
            float wt = exp(sc - newMax);
            runSum = runSum * alpha + wt;

            device const uchar *vr = vBase + off;
            device const ushort *v16 = reinterpret_cast<device const ushort *>(vr);
            device const half2 *vm = reinterpret_cast<device const half2 *>(vr + (w >> 1));
            ushort pv0 = v16[lane];
            ushort pv1 = v16[32 + lane];
            float2 vm0 = float2(vm[g0]);
            float2 vm1 = float2(vm[g1]);
            float4 v0 = float4(pv0 & 0xFu, (pv0 >> 4) & 0xFu, (pv0 >> 8) & 0xFu, (pv0 >> 12) & 0xFu) * vm0.y + vm0.x;
            float4 v1 = float4(pv1 & 0xFu, (pv1 >> 4) & 0xFu, (pv1 >> 8) & 0xFu, (pv1 >> 12) & 0xFu) * vm1.y + vm1.x;
            acc0 = acc0 * alpha + wt * v0;
            acc1 = acc1 * alpha + wt * v1;
            runMax = newMax;
        }
    } else if (p.kvMode == 2) {
        // Symmetric group-64 Q8 KV: 264 B/head ([256 int8] + [4 half scales])
        for (uint idx = warp; idx < attendCount; idx += 4) {
            uint pos = idx;
            if (useSparse) {
                pos = (idx < p.idxBudget)
                    ? (seqSel[idx / p.idxBlock] * p.idxBlock + (idx % p.idxBlock))
                    : (tailStart + (idx - p.idxBudget));
            }
            size_t off = size_t(pos) * kvRowBytes;
            device const uchar *kr = kBase + off;
            device const char4 *k4 = reinterpret_cast<device const char4 *>(kr);
            device const half *ks = reinterpret_cast<device const half *>(kr + w);
            float4 k0 = float4(k4[lane]) * float(ks[g0]);
            float4 k1 = float4(k4[32 + lane]) * float(ks[g1]);

            float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * p.scale;
            float newMax = max(runMax, sc);
            float alpha = (runSum == 0.0f) ? 0.0f : exp(runMax - newMax);
            float wt = exp(sc - newMax);
            runSum = runSum * alpha + wt;

            device const uchar *vr = vBase + off;
            device const char4 *v4 = reinterpret_cast<device const char4 *>(vr);
            device const half *vs = reinterpret_cast<device const half *>(vr + w);
            acc0 = acc0 * alpha + wt * (float4(v4[lane]) * float(vs[g0]));
            acc1 = acc1 * alpha + wt * (float4(v4[32 + lane]) * float(vs[g1]));
            runMax = newMax;
        }
    } else if (p.kvMode == 1) {
        size_t kvStride4 = kvRowBytes >> 3; // half4 elements per row
        device const half4 *K = reinterpret_cast<device const half4 *>(kBase);
        device const half4 *V = reinterpret_cast<device const half4 *>(vBase);
        for (uint idx = warp; idx < attendCount; idx += 4) {
            uint pos = idx;
            if (useSparse) {
                pos = (idx < p.idxBudget)
                    ? (seqSel[idx / p.idxBlock] * p.idxBlock + (idx % p.idxBlock))
                    : (tailStart + (idx - p.idxBudget));
            }
            size_t row4 = size_t(pos) * kvStride4;
            float4 k0 = float4(K[row4 + lane]);
            float4 k1 = float4(K[row4 + 32 + lane]);
            float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * p.scale;
            float newMax = max(runMax, sc);
            float alpha = (runSum == 0.0f) ? 0.0f : exp(runMax - newMax);
            float wt = exp(sc - newMax);
            runSum = runSum * alpha + wt;
            acc0 = acc0 * alpha + wt * float4(V[row4 + lane]);
            acc1 = acc1 * alpha + wt * float4(V[row4 + 32 + lane]);
            runMax = newMax;
        }
    } else {
        size_t kvStride4 = kvRowBytes >> 4; // float4 elements per row
        device const float4 *K = reinterpret_cast<device const float4 *>(kBase);
        device const float4 *V = reinterpret_cast<device const float4 *>(vBase);
        for (uint idx = warp; idx < attendCount; idx += 4) {
            uint pos = idx;
            if (useSparse) {
                pos = (idx < p.idxBudget)
                    ? (seqSel[idx / p.idxBlock] * p.idxBlock + (idx % p.idxBlock))
                    : (tailStart + (idx - p.idxBudget));
            }
            size_t row4 = size_t(pos) * kvStride4;
            float4 k0 = K[row4 + lane];
            float4 k1 = K[row4 + 32 + lane];
            float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * p.scale;
            float newMax = max(runMax, sc);
            float alpha = (runSum == 0.0f) ? 0.0f : exp(runMax - newMax);
            float wt = exp(sc - newMax);
            runSum = runSum * alpha + wt;
            acc0 = acc0 * alpha + wt * V[row4 + lane];
            acc1 = acc1 * alpha + wt * V[row4 + 32 + lane];
            runMax = newMax;
        }
    }

    threadgroup float shM[4], shS[4];
    threadgroup float4 shA0[4][32], shA1[4][32];
    if (lane == 0) {
        shM[warp] = runMax;
        shS[warp] = runSum;
    }
    shA0[warp][lane] = acc0;
    shA1[warp][lane] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0) {
        float gMax = max(max(shM[0], shM[1]), max(shM[2], shM[3]));
        float gSum = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            if (shS[k] > 0.0f) {
                float e = exp(shM[k] - gMax);
                gSum += shS[k] * e;
                o0 += shA0[k][lane] * e;
                o1 += shA1[k][lane] * e;
            }
        }
        float inv = 1.0f / gSum;
        float4 g0 = qg4[64 + lane];
        float4 g1 = qg4[96 + lane];
        g0 = 1.0f / (1.0f + exp(-g0));
        g1 = 1.0f / (1.0f + exp(-g1));
        device float4 *dst4 = reinterpret_cast<device float4 *>(attnOut + (size_t(seq) * p.heads + h) * w);
        dst4[lane] = (o0 * inv) * g0;
        dst4[32 + lane] = (o1 * inv) * g1;
    }
}

// Helper: load & dequantize one 256-dim KV row into float4[2] for lane 0..31.
inline void q4_load_kv_row(device const uchar *row, uint kvMode, uint w, uint lane, thread float4 &out0, thread float4 &out1) {
    uint g0 = lane >> 4;
    uint g1 = 2u + (lane >> 4);
    if (kvMode == 3u) {
        device const ushort *r16 = reinterpret_cast<device const ushort *>(row);
        device const half2 *rm = reinterpret_cast<device const half2 *>(row + (w >> 1));
        ushort p0 = r16[lane];
        ushort p1 = r16[32u + lane];
        float2 m0 = float2(rm[g0]);
        float2 m1 = float2(rm[g1]);
        out0 = float4(p0 & 0xFu, (p0 >> 4) & 0xFu, (p0 >> 8) & 0xFu, (p0 >> 12) & 0xFu) * m0.y + m0.x;
        out1 = float4(p1 & 0xFu, (p1 >> 4) & 0xFu, (p1 >> 8) & 0xFu, (p1 >> 12) & 0xFu) * m1.y + m1.x;
    } else if (kvMode == 2u) {
        device const char4 *r4 = reinterpret_cast<device const char4 *>(row);
        device const half *rs = reinterpret_cast<device const half *>(row + w);
        out0 = float4(r4[lane]) * float(rs[g0]);
        out1 = float4(r4[32u + lane]) * float(rs[g1]);
    } else if (kvMode == 1u) {
        device const half4 *r4 = reinterpret_cast<device const half4 *>(row);
        out0 = float4(r4[lane]);
        out1 = float4(r4[32u + lane]);
    } else {
        device const float4 *r4 = reinterpret_cast<device const float4 *>(row);
        out0 = r4[lane];
        out1 = r4[32u + lane];
    }
}

// GQA-8 4-Token-Block Split-K FlashDecoding!
// Grid: (kvHeads * numSplits, batch, 1), Threadgroup: (256, 1, 1) -> 8 warps = 8 GQA query heads!
// Warps 0..3 load & dequantize 4 K rows, warps 4..7 load & dequantize 4 V rows IN PARALLEL ONCE,
// then all 8 GQA query heads dot & accumulate against the cached 4-token block!
// 8x less KV DRAM bandwidth + 8x less Q4/Q8 dequant ALU + 16x Split-K parallelism!
kernel void eos_rmoe_indexed_attend_gqa_splitk(
        device const float *queryGate [[buffer(0)]],
        device const BytePtrTable *kPtrs [[buffer(1)]],
        device const BytePtrTable *vPtrs [[buffer(2)]],
        device const uint *positions [[buffer(3)]],
        device const uint *selBlocks [[buffer(4)]],
        device float *splitOrOut [[buffer(5)]], // attnOut if numSplits==1, else [batch, heads, numSplits, 260]
        constant IndexedAttnParams &p [[buffer(6)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint seq = tgid.y;
    uint kvh = tgid.x / p.numSplits;
    uint split = tgid.x % p.numSplits;
    uint warp = tid >> 5;   // 0..7 -> one GQA query head per simdgroup
    uint lane = tid & 31;
    uint h = kvh * 8u + warp;
    uint w = p.width; // 256
    size_t kvRowBytes = size_t(p.kvHeads) * size_t(p.kvHeadBytes);
    size_t kvhByteOff = size_t(kvh) * size_t(p.kvHeadBytes);
    uint len = positions[seq] + 1u;

    uint numBlocks = (p.idxBlock > 0u) ? (len / p.idxBlock) : 0u;
    bool useSparse = (p.sparseActive != 0u) && (numBlocks > p.idxBudgetBlocks);
    uint attendCount = len;
    uint tailStart = numBlocks * p.idxBlock;
    device const uint *seqSel = selBlocks + size_t(seq) * p.idxBudgetBlocks;
    if (useSparse) {
        attendCount = p.idxBudget + (len - tailStart);
    }

    size_t qBase4 = ((size_t(seq) * p.heads + h) * (2u * w)) >> 2;
    device const float4 *qg4 = reinterpret_cast<device const float4 *>(queryGate) + qBase4;
    float4 q0 = qg4[lane];
    float4 q1 = qg4[32u + lane];

    uint numTiles = (attendCount + 3u) >> 2;
    uint tilesPerSplit = (numTiles + p.numSplits - 1u) / p.numSplits;
    uint tileLo = split * tilesPerSplit;
    uint tileHi = min(numTiles, tileLo + tilesPerSplit);

    float runMax = -INFINITY;
    float runSum = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    uint ptrSlot = (p.prefillCausal != 0u) ? 0u : seq;
    device const uchar *kBase = kPtrs->ptr[ptrSlot] + kvhByteOff;
    device const uchar *vBase = vPtrs->ptr[ptrSlot] + kvhByteOff;

    threadgroup float4 shK0[4][32], shK1[4][32];
    threadgroup float4 shV0[4][32], shV1[4][32];

    uint tSlot = warp & 3u;
    bool loadV = (warp >= 4u);

    for (uint tile = tileLo; tile < tileHi; ++tile) {
        uint baseIdx = tile * 4u;
        uint validCnt = min(4u, attendCount - baseIdx);
        if (tSlot < validCnt) {
            uint idx = baseIdx + tSlot;
            uint pos = idx;
            if (useSparse) {
                if (idx < p.idxBudget) {
                    pos = (p.idxBlock == 4u)
                        ? (seqSel[tile] * 4u + tSlot)
                        : (seqSel[idx / p.idxBlock] * p.idxBlock + (idx % p.idxBlock));
                } else {
                    pos = tailStart + (idx - p.idxBudget);
                }
            }
            size_t off = size_t(pos) * kvRowBytes;
            float4 r0, r1;
            if (!loadV) {
                q4_load_kv_row(kBase + off, p.kvMode, w, lane, r0, r1);
                shK0[tSlot][lane] = r0;
                shK1[tSlot][lane] = r1;
            } else {
                q4_load_kv_row(vBase + off, p.kvMode, w, lane, r0, r1);
                shV0[tSlot][lane] = r0;
                shV1[tSlot][lane] = r1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (validCnt == 4u) {
            #pragma unroll
            for (uint t = 0u; t < 4u; ++t) {
                float sc = simd_sum(dot(q0, shK0[t][lane]) + dot(q1, shK1[t][lane])) * p.scale;
                float newMax = max(runMax, sc);
                float alpha = (runSum == 0.0f) ? 0.0f : exp(runMax - newMax);
                float wt = exp(sc - newMax);
                runSum = runSum * alpha + wt;
                acc0 = acc0 * alpha + wt * shV0[t][lane];
                acc1 = acc1 * alpha + wt * shV1[t][lane];
                runMax = newMax;
            }
        } else {
            for (uint t = 0u; t < validCnt; ++t) {
                float sc = simd_sum(dot(q0, shK0[t][lane]) + dot(q1, shK1[t][lane])) * p.scale;
                float newMax = max(runMax, sc);
                float alpha = (runSum == 0.0f) ? 0.0f : exp(runMax - newMax);
                float wt = exp(sc - newMax);
                runSum = runSum * alpha + wt;
                acc0 = acc0 * alpha + wt * shV0[t][lane];
                acc1 = acc1 * alpha + wt * shV1[t][lane];
                runMax = newMax;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.numSplits == 1u) {
        float inv = (runSum > 0.0f) ? (1.0f / runSum) : 0.0f;
        float4 g0 = 1.0f / (1.0f + exp(-qg4[64u + lane]));
        float4 g1 = 1.0f / (1.0f + exp(-qg4[96u + lane]));
        device float4 *dst4 = reinterpret_cast<device float4 *>(splitOrOut + (size_t(seq) * p.heads + h) * w);
        dst4[lane] = (acc0 * inv) * g0;
        dst4[32u + lane] = (acc1 * inv) * g1;
        return;
    }

    size_t partBase = ((size_t(seq) * p.heads + h) * p.numSplits + split) * 260u;
    if (lane == 0u) {
        splitOrOut[partBase + 0u] = runMax;
        splitOrOut[partBase + 1u] = runSum;
    }
    device float4 *partAcc4 = reinterpret_cast<device float4 *>(splitOrOut + partBase + 4u);
    partAcc4[lane] = acc0;
    partAcc4[32u + lane] = acc1;
}

// Combines numSplits partial FlashDecoding outputs + applies Q-gate sigmoid!
// Grid: (heads, batch, 1), Threadgroup: (32, 1, 1) -> zero barriers, 1 simdgroup/head!
kernel void eos_rmoe_indexed_attend_gqa_reduce(
        device const float *queryGate [[buffer(0)]],
        device const float *splitBuf [[buffer(1)]],
        device float *attnOut [[buffer(2)]],
        constant IndexedAttnParams &p [[buffer(3)]],
        uint lane [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint seq = tgid.y;
    uint h = tgid.x;
    uint w = p.width;
    size_t headPartBase = (size_t(seq) * p.heads + h) * p.numSplits * 260u;

    float gMax = -INFINITY;
    for (uint s = 0u; s < p.numSplits; ++s) {
        float sumS = splitBuf[headPartBase + size_t(s) * 260u + 1u];
        if (sumS > 0.0f) {
            gMax = max(gMax, splitBuf[headPartBase + size_t(s) * 260u + 0u]);
        }
    }
    float gSum = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint s = 0u; s < p.numSplits; ++s) {
        size_t off = headPartBase + size_t(s) * 260u;
        float sumS = splitBuf[off + 1u];
        if (sumS > 0.0f) {
            float e = exp(splitBuf[off + 0u] - gMax);
            gSum += sumS * e;
            device const float4 *p4 = reinterpret_cast<device const float4 *>(splitBuf + off + 4u);
            o0 += p4[lane] * e;
            o1 += p4[32u + lane] * e;
        }
    }
    float inv = (gSum > 0.0f) ? (1.0f / gSum) : 0.0f;
    size_t qBase4 = ((size_t(seq) * p.heads + h) * (2u * w)) >> 2;
    device const float4 *qg4 = reinterpret_cast<device const float4 *>(queryGate) + qBase4;
    float4 g0 = 1.0f / (1.0f + exp(-qg4[64u + lane]));
    float4 g1 = 1.0f / (1.0f + exp(-qg4[96u + lane]));
    device float4 *dst4 = reinterpret_cast<device float4 *>(attnOut + (size_t(seq) * p.heads + h) * w);
    dst4[lane] = (o0 * inv) * g0;
    dst4[32u + lane] = (o1 * inv) * g1;
}

// ---------------------------------------------------------------------------
// 4b. RecurrentMoE Native Block-Sparse Indexer (Top-512 x 4-token blocks -> O(1) up to 1M!)
// ---------------------------------------------------------------------------

struct IndexerParams {
    uint hidden;          // 2048
    uint idxHeads;        // 4
    uint idxWidth;        // 128
    uint rotaryHalf;      // 32
    uint rotaryWords;     // 64
    uint idxBlock;        // 4
    uint idxBudgetBlocks; // 512
    float eps;
    uint batch;
    uint prefillCausal;   // 1 => sequential tokens of session at seqOffset
    uint scoreStride;     // allocated blocks per batch slot in scores buffer
    uint keyOnly;         // 1 => project only the 128 key rows (when maxBlocks <= idxBudgetBlocks)
    uint numTG;           // multi-TG count for large-context (>8192 blocks) Top-K
    uint candCap;         // candidate buffer capacity per batch slot
    uint saveCkpt;        // 1 => save post-seq idxSum to idxSumPtrs[seq+1]
    uint seqOffset;       // token & PtrTable base offset for grouped causal updates
};

// Grid: (ceil(projRows/4), batch, 1), Threadgroup: (128, 1, 1) (4 warps = 4 rows/TG)
kernel void eos_rmoe_indexer_project(
        device const half *weight [[buffer(0)]], // [(idxHeads+1)*idxWidth, hidden]
        device const float *input [[buffer(1)]], // [batch, hidden]
        device float *output [[buffer(2)]],      // [batch, (idxHeads+1)*idxWidth]
        constant IndexerParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint outRows = (p.idxHeads + 1u) * p.idxWidth;
    uint rowOff = (p.keyOnly != 0u) ? (p.idxHeads * p.idxWidth) : 0u;
    uint row = rowOff + tgid.x * 4u + warp;
    uint seq = tgid.y;
    if (row >= outRows || seq >= p.batch) return;
    uint hidden4 = p.hidden >> 2;
    device const half4 *w4 = reinterpret_cast<device const half4 *>(weight + size_t(row) * p.hidden);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(input + size_t(seq) * p.hidden);
    float acc = 0.0f;
    for (uint i = lane; i < hidden4; i += 32u) {
        acc += dot(float4(w4[i]), x4[i]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        output[size_t(seq) * outRows + row] = acc;
    }
}

// Grid: (1, prefillCausal ? 1 : batch, 1), Threadgroup: (128, 1, 1)
// Updates 4-token indexSum -> emits RMSNorm+RoPE block key into idxKeys every 4 tokens,
// and RMSNorm+RoPEs the 4 query heads in-place whenever blocks > idxBudgetBlocks.
kernel void eos_rmoe_indexer_update(
        device float *idxQK [[buffer(0)]],             // [batch, (idxHeads+1)*idxWidth]
        device const float *qNorm [[buffer(1)]],       // [idxWidth]
        device const float *kNorm [[buffer(2)]],       // [idxWidth]
        device const float *rotary [[buffer(3)]],      // [batch, rotaryWords] (pos)
        device const float *blockRot [[buffer(4)]],    // [batch, rotaryWords] (pos + 1 - idxBlock)
        device const HalfPtrTable *idxKeysPtrs [[buffer(5)]],
        device const PtrTable *idxSumPtrs [[buffer(6)]],
        device const uint *positions [[buffer(7)]],
        constant IndexerParams &p [[buffer(8)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint w = p.idxWidth; // 128
    if (tid >= w) return;
    uint numWarps = (w + 31u) >> 5;
    uint qkStride = (p.idxHeads + 1) * w;
    uint seqStart = (p.prefillCausal != 0) ? p.seqOffset : tgid.y;
    uint seqEnd = (p.prefillCausal != 0) ? (p.seqOffset + p.batch) : (tgid.y + 1u);

    threadgroup float buf[128];
    threadgroup float warpSq[4];
    threadgroup float inv;

    for (uint seq = seqStart; seq < seqEnd; ++seq) {
        uint ptrSlot = (p.prefillCausal != 0u) ? p.seqOffset : seq;
        device float *sumPtr = idxSumPtrs->ptr[ptrSlot];
        device half *keysPtr = idxKeysPtrs->ptr[ptrSlot];
        uint pos = positions[seq];
        uint toks = pos + 1u;

        // 1. Accumulate current token's index key into 4-token block sum.
        float acc = sumPtr[tid] + idxQK[size_t(seq) * qkStride + size_t(p.idxHeads) * w + tid];
        if ((toks % p.idxBlock) == 0u) {
            float meanK = acc / float(p.idxBlock);
            float sq = simd_sum(meanK * meanK);
            if ((tid & 31) == 0) warpSq[tid >> 5] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float tot = 0.0f;
                for (uint wi = 0; wi < numWarps; ++wi) tot += warpSq[wi];
                inv = rsqrt(tot / float(w) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf[tid] = (meanK * inv) * kNorm[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device const float *bsin = blockRot + size_t(seq) * p.rotaryWords;
            device const float *bcos = bsin + p.rotaryHalf;
            float kRot = buf[tid];
            if (tid < p.rotaryHalf) {
                float u = buf[tid], v = buf[tid + p.rotaryHalf];
                kRot = u * bcos[tid] - v * bsin[tid];
            } else if (tid < 2 * p.rotaryHalf) {
                uint pair = tid - p.rotaryHalf;
                float u = buf[pair], v = buf[tid];
                kRot = v * bcos[pair] + u * bsin[pair];
            }
            uint blkIdx = (toks / p.idxBlock) - 1u;
            keysPtr[size_t(blkIdx) * w + tid] = half(kRot);
            sumPtr[tid] = 0.0f;
            if (p.saveCkpt != 0u && p.prefillCausal != 0u && seq + 1u < seqEnd) {
                idxSumPtrs->ptr[seq + 1u][tid] = 0.0f;
            }
        } else {
            sumPtr[tid] = acc;
            if (p.saveCkpt != 0u && p.prefillCausal != 0u && seq + 1u < seqEnd) {
                idxSumPtrs->ptr[seq + 1u][tid] = acc;
            }
        }

        // 2. If sparse regime active for this token, RMSNorm + RoPE the 4 query heads in-place.
        if (p.keyOnly == 0u && (toks / p.idxBlock) > p.idxBudgetBlocks) {
            device const float *qsin = rotary + size_t(seq) * p.rotaryWords;
            device const float *qcos = qsin + p.rotaryHalf;
            for (uint h = 0; h < p.idxHeads; ++h) {
                size_t qOff = size_t(seq) * qkStride + size_t(h) * w;
                float qx = idxQK[qOff + tid];
                float sq = simd_sum(qx * qx);
                if ((tid & 31) == 0) warpSq[tid >> 5] = sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    float tot = 0.0f;
                    for (uint wi = 0; wi < numWarps; ++wi) tot += warpSq[wi];
                    inv = rsqrt(tot / float(w) + p.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                buf[tid] = (qx * inv) * qNorm[tid];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float qRot = buf[tid];
                if (tid < p.rotaryHalf) {
                    float u = buf[tid], v = buf[tid + p.rotaryHalf];
                    qRot = u * qcos[tid] - v * qsin[tid];
                } else if (tid < 2 * p.rotaryHalf) {
                    uint pair = tid - p.rotaryHalf;
                    float u = buf[pair], v = buf[tid];
                    qRot = v * qcos[pair] + u * qsin[pair];
                }
                idxQK[qOff + tid] = qRot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grid: (ceil(maxBlocks/256), batch, 1), Threadgroup: (256, 1, 1)
// Scores every completed 4-token block b < (pos+1)/4: sum_{h=0..3} max(0, dot(q[h], idxKeys[b])).
kernel void eos_rmoe_indexer_score(
        device const float *idxQK [[buffer(0)]],
        device const HalfPtrTable *idxKeysPtrs [[buffer(1)]],
        device const uint *positions [[buffer(2)]],
        device float *scores [[buffer(3)]], // [batch, scoreStride]
        constant IndexerParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint seq = tgid.y;
    if (seq >= p.batch) return;
    uint numBlocks = (positions[seq] + 1u) / p.idxBlock;
    if (numBlocks <= p.idxBudgetBlocks) return;

    // Load query heads [idxHeads, idxWidth] into threadgroup memory (2 KB for 4x128).
    threadgroup float4 shQ[4][32];
    uint w4 = p.idxWidth >> 2;
    uint qkStride4 = ((p.idxHeads + 1) * p.idxWidth) >> 2;
    device const float4 *qBase = reinterpret_cast<device const float4 *>(idxQK) + size_t(seq) * qkStride4;
    if (tid < p.idxHeads * w4) {
        shQ[tid / w4][tid % w4] = qBase[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint b = tgid.x * 256u + tid;
    if (b >= numBlocks) return;
    uint ptrSlot = (p.prefillCausal != 0u) ? 0u : seq;
    device const half4 *k4 = reinterpret_cast<device const half4 *>(idxKeysPtrs->ptr[ptrSlot] + size_t(b) * p.idxWidth);
    float total = 0.0f;
    if (p.idxHeads == 4u) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint i = 0; i < w4; ++i) {
            float4 kv = float4(k4[i]);
            d0 += dot(shQ[0][i], kv);
            d1 += dot(shQ[1][i], kv);
            d2 += dot(shQ[2][i], kv);
            d3 += dot(shQ[3][i], kv);
        }
        total = max(0.0f, d0) + max(0.0f, d1) + max(0.0f, d2) + max(0.0f, d3);
    } else {
        for (uint h = 0; h < p.idxHeads; ++h) {
            float d = 0.0f;
            for (uint i = 0; i < w4; ++i) {
                d += dot(shQ[h][i], float4(k4[i]));
            }
            total += max(0.0f, d);
        }
    }
    scores[size_t(seq) * p.scoreStride + b] = total;
}

inline uint q4_score_key(float s) {
    return (s > 0.0f && isfinite(s)) ? as_type<uint>(s) : 0u;
}

// Macro: 256-thread parallel descending prefix scan over NUM_BINS (2048 or 1024) atomic TG histogram!
// Replaces 2048-iteration serial tid==0 loop with O(8) parallel ops (~25 ns vs ~100 us!).
#define Q4_PARALLEL_HIST_FIND_DESC(HIST, NUM_BINS, TARGET, TID, WTOT, WOFF, OUT_BIN, OUT_REM) \
    do { \
        uint _warp = (TID) >> 5; \
        uint _lane = (TID) & 31u; \
        uint _bpt = (NUM_BINS) >> 8; \
        uint _hiBin = (NUM_BINS) - 1u - (TID) * _bpt; \
        uint _mySum = 0u; \
        for (uint _j = 0u; _j < _bpt; ++_j) { \
            _mySum += atomic_load_explicit(&(HIST)[_hiBin - _j], memory_order_relaxed); \
        } \
        uint _wIncl = simd_prefix_inclusive_sum(_mySum); \
        if (_lane == 31u) (WTOT)[_warp] = _wIncl; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (_warp == 0u) { \
            uint _v = (_lane < 8u) ? (WTOT)[_lane] : 0u; \
            uint _ex = simd_prefix_exclusive_sum(_v); \
            if (_lane < 8u) (WOFF)[_lane] = _ex; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        uint _totIncl = (WOFF)[_warp] + _wIncl; \
        uint _totExcl = _totIncl - _mySum; \
        if (_totExcl < (TARGET) && _totIncl >= (TARGET)) { \
            uint _cum = _totExcl; \
            for (uint _j = 0u; _j < _bpt; ++_j) { \
                uint _bin = _hiBin - _j; \
                uint _c = atomic_load_explicit(&(HIST)[_bin], memory_order_relaxed); \
                if (_cum + _c >= (TARGET)) { \
                    (OUT_BIN) = _bin; \
                    (OUT_REM) = (TARGET) - _cum; \
                    break; \
                } \
                _cum += _c; \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } while (false)

// Macro: 256-thread parallel exclusive prefix sum over uint[256] TG array -> sets SH_TOTAL!
#define Q4_PARALLEL_PREFIX256(ARR, VAL, TID, WTOT, WOFF, SH_TOTAL) \
    do { \
        uint _warp = (TID) >> 5; \
        uint _lane = (TID) & 31u; \
        uint _val = (VAL); \
        uint _wIncl = simd_prefix_inclusive_sum(_val); \
        if (_lane == 31u) (WTOT)[_warp] = _wIncl; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (_warp == 0u) { \
            uint _v = (_lane < 8u) ? (WTOT)[_lane] : 0u; \
            uint _ex = simd_prefix_exclusive_sum(_v); \
            if (_lane < 8u) (WOFF)[_lane] = _ex; \
            if (_lane == 7u) (SH_TOTAL) = _ex + _v; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        (ARR)[(TID)] = (WOFF)[_warp] + (_wIncl - _val); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } while (false)

// Grid: (1, batch, 1), Threadgroup: (256, 1, 1)
// Parallel-prefix-scan exact 3-pass radix Top-K (11+10+10 bits on 31-bit non-negative float key,
// zero hist[0] atomic contention, ZERO serial 2048-iter loops!) -> 35x faster than serial scan!
kernel void eos_rmoe_indexer_topk(
        device const float *scores [[buffer(0)]],
        device const uint *positions [[buffer(1)]],
        device uint *selBlocks [[buffer(2)]], // [batch, idxBudgetBlocks]
        constant IndexerParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint seq = tgid.y;
    if (seq >= p.batch) return;
    uint numBlocks = (positions[seq] + 1u) / p.idxBlock;
    uint topK = p.idxBudgetBlocks;
    if (numBlocks <= topK) return;

    device const float *sc = scores + size_t(seq) * p.scoreStride;
    device uint *out = selBlocks + size_t(seq) * topK;

    threadgroup atomic_uint hist[2048];
    threadgroup uint warpTot[8], warpOff[8];
    threadgroup uint shBin1, shRem1, shBin2, shRem2, shBin3, shTieQuota, shGtTotal, shTmpTotal;
    threadgroup uint shGt[256], shEq[256];

    // Pass 1: top 11 bits (30..20; bit 31 is always 0 for non-negative float!).
    // Skip atomic adds on bin 0 (eliminates 256-thread contention on zero-score blocks!).
    for (uint i = tid; i < 2048u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nzLocal = 0u;
    for (uint b = tid; b < numBlocks; b += 256u) {
        uint bin = q4_score_key(sc[b]) >> 20;
        if (bin != 0u) {
            atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            nzLocal++;
        }
    }
    uint nzWarp = simd_sum(nzLocal);
    if ((tid & 31u) == 0u) warpTot[tid >> 5] = nzWarp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint totNZ = (warpTot[0] + warpTot[1] + warpTot[2] + warpTot[3])
                   + (warpTot[4] + warpTot[5] + warpTot[6] + warpTot[7]);
        atomic_store_explicit(&hist[0], numBlocks - totNZ, memory_order_relaxed);
        shBin1 = 0u; shRem1 = topK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Q4_PARALLEL_HIST_FIND_DESC(hist, 2048u, topK, tid, warpTot, warpOff, shBin1, shRem1);

    // Pass 2: middle 10 bits (19..10)
    uint bin1 = shBin1;
    uint rem1 = shRem1;
    uint thresh, tieQuota;
    if (bin1 == 0u) {
        thresh = 0u;
        tieQuota = rem1;
    } else {
        for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < numBlocks; b += 256u) {
            uint k = q4_score_key(sc[b]);
            if ((k >> 20) == bin1) {
                atomic_fetch_add_explicit(&hist[(k >> 10) & 0x3FFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { shBin2 = 0u; shRem2 = rem1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4_PARALLEL_HIST_FIND_DESC(hist, 1024u, rem1, tid, warpTot, warpOff, shBin2, shRem2);

        // Pass 3: bottom 10 bits (9..0)
        uint prefix2 = (bin1 << 10) | shBin2;
        uint rem2 = shRem2;
        for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < numBlocks; b += 256u) {
            uint k = q4_score_key(sc[b]);
            if ((k >> 10) == prefix2) {
                atomic_fetch_add_explicit(&hist[k & 0x3FFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { shBin3 = 0u; shTieQuota = rem2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4_PARALLEL_HIST_FIND_DESC(hist, 1024u, rem2, tid, warpTot, warpOff, shBin3, shTieQuota);

        thresh = (prefix2 << 10) | shBin3;
        tieQuota = shTieQuota;
    }

    // Pass 4: contiguous-chunk ascending-ID exact scatter with parallel prefix sums!
    uint chunk = (numBlocks + 255u) >> 8;
    uint lo = min(numBlocks, tid * chunk);
    uint hi = min(numBlocks, lo + chunk);
    uint gtCnt = 0u, eqCnt = 0u;
    for (uint b = lo; b < hi; ++b) {
        uint k = q4_score_key(sc[b]);
        if (k > thresh) gtCnt++;
        else if (k == thresh) eqCnt++;
    }
    Q4_PARALLEL_PREFIX256(shGt, gtCnt, tid, warpTot, warpOff, shGtTotal);
    Q4_PARALLEL_PREFIX256(shEq, eqCnt, tid, warpTot, warpOff, shTmpTotal);

    uint gtOff = shGt[tid];
    uint eqOff = shEq[tid];
    uint gtTotal = shGtTotal;
    for (uint b = lo; b < hi; ++b) {
        uint k = q4_score_key(sc[b]);
        if (k > thresh) {
            out[gtOff++] = b;
        } else if (k == thresh) {
            if (eqOff < tieQuota) {
                out[gtTotal + eqOff] = b;
            }
            eqOff++;
        }
    }
}

// Multi-TG Parallel 1M-Context Top-K (used when maxBlocks > 8192, saturating all 20 M4 Pro cores!):
// Stage 1: Grid (numTG, batch, 1), TG (256, 1, 1) -> per-TG local 2048-bin histogram merged to global!
kernel void eos_rmoe_indexer_topk_hist1(
        device const float *scores [[buffer(0)]],
        device const uint *positions [[buffer(1)]],
        device atomic_uint *gHist [[buffer(2)]], // [batch, 2048] (zero-initialized & cleared by find1)
        device atomic_uint *gMeta [[buffer(3)]], // [batch, 8]: [0]=bin1,[1]=rem1,[2]=gtCnt,[3]=eqCnt,[4]=nzTotal
        constant IndexerParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint seq = tgid.y;
    if (seq >= p.batch) return;
    uint numBlocks = (positions[seq] + 1u) / p.idxBlock;
    if (numBlocks <= p.idxBudgetBlocks) return;

    device const float *sc = scores + size_t(seq) * p.scoreStride;
    device atomic_uint *seqHist = gHist + size_t(seq) * 2048u;
    device atomic_uint *seqMeta = gMeta + size_t(seq) * 8u;

    threadgroup atomic_uint localHist[2048];
    for (uint i = tid; i < 2048u; i += 256u) atomic_store_explicit(&localHist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint chunk = (numBlocks + p.numTG - 1u) / p.numTG;
    uint lo = min(numBlocks, tgid.x * chunk);
    uint hi = min(numBlocks, lo + chunk);
    uint nzLocal = 0u;
    for (uint b = lo + tid; b < hi; b += 256u) {
        uint bin = q4_score_key(sc[b]) >> 20;
        if (bin != 0u) {
            atomic_fetch_add_explicit(&localHist[bin], 1u, memory_order_relaxed);
            nzLocal++;
        }
    }
    uint nzWarp = simd_sum(nzLocal);
    threadgroup uint warpTot[8];
    if ((tid & 31u) == 0u) warpTot[tid >> 5] = nzWarp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint totNZ = (warpTot[0] + warpTot[1] + warpTot[2] + warpTot[3])
                   + (warpTot[4] + warpTot[5] + warpTot[6] + warpTot[7]);
        if (totNZ > 0u) atomic_fetch_add_explicit(&seqMeta[4], totNZ, memory_order_relaxed);
    }
    for (uint i = tid; i < 2048u; i += 256u) {
        if (i != 0u) {
            uint c = atomic_load_explicit(&localHist[i], memory_order_relaxed);
            if (c > 0u) atomic_fetch_add_explicit(&seqHist[i], c, memory_order_relaxed);
        }
    }
}

// Stage 2: Grid (1, batch, 1), TG (256, 1, 1) -> zero-TG-hist register-only parallel prefix find bin1 + reset gHist!
kernel void eos_rmoe_indexer_topk_find1(
        device const uint *positions [[buffer(0)]],
        device uint *gHist [[buffer(1)]],
        device uint *gMeta [[buffer(2)]],
        constant IndexerParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint seq = tgid.y;
    if (seq >= p.batch) return;
    uint numBlocks = (positions[seq] + 1u) / p.idxBlock;
    uint topK = p.idxBudgetBlocks;
    if (numBlocks <= topK) return;

    device uint *seqHist = gHist + size_t(seq) * 2048u;
    device uint *seqMeta = gMeta + size_t(seq) * 8u;
    uint totNZ = seqMeta[4];
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    uint loBin = (255u - tid) * 8u;

    uint c0 = (loBin == 0u) ? (numBlocks - totNZ) : seqHist[loBin + 0u];
    uint c1 = seqHist[loBin + 1u];
    uint c2 = seqHist[loBin + 2u];
    uint c3 = seqHist[loBin + 3u];
    uint c4 = seqHist[loBin + 4u];
    uint c5 = seqHist[loBin + 5u];
    uint c6 = seqHist[loBin + 6u];
    uint c7 = seqHist[loBin + 7u];
    seqHist[loBin + 0u] = 0u; seqHist[loBin + 1u] = 0u; seqHist[loBin + 2u] = 0u; seqHist[loBin + 3u] = 0u;
    seqHist[loBin + 4u] = 0u; seqHist[loBin + 5u] = 0u; seqHist[loBin + 6u] = 0u; seqHist[loBin + 7u] = 0u;

    uint mySum = (c0 + c1) + (c2 + c3) + (c4 + c5) + (c6 + c7);
    threadgroup uint warpTot[8], warpOff[8];
    threadgroup uint shBin1, shRem1;
    if (tid == 0u) { shBin1 = 0u; shRem1 = topK; }

    uint wIncl = simd_prefix_inclusive_sum(mySum);
    if (lane == 31u) warpTot[warp] = wIncl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint w = 0u; w < 8u; ++w) { warpOff[w] = acc; acc += warpTot[w]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint totIncl = warpOff[warp] + wIncl;
    uint totExcl = totIncl - mySum;
    if (totExcl < topK && totIncl >= topK) {
        uint cum = totExcl;
        uint bin = loBin;
        uint rem = 1u;
        if (cum + c7 >= topK) { bin = loBin + 7u; rem = topK - cum; }
        else if ((cum += c7) + c6 >= topK) { bin = loBin + 6u; rem = topK - cum; }
        else if ((cum += c6) + c5 >= topK) { bin = loBin + 5u; rem = topK - cum; }
        else if ((cum += c5) + c4 >= topK) { bin = loBin + 4u; rem = topK - cum; }
        else if ((cum += c4) + c3 >= topK) { bin = loBin + 3u; rem = topK - cum; }
        else if ((cum += c3) + c2 >= topK) { bin = loBin + 2u; rem = topK - cum; }
        else if ((cum += c2) + c1 >= topK) { bin = loBin + 1u; rem = topK - cum; }
        else { cum += c1; bin = loBin + 0u; rem = topK - cum; }
        shBin1 = bin;
        shRem1 = rem;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        seqMeta[0] = shBin1;
        seqMeta[1] = shRem1;
        seqMeta[2] = 0u;
        seqMeta[3] = 0u;
        seqMeta[4] = 0u;
    }
}

// Stage 3: Grid (numTG, batch, 1), TG (256, 1, 1) -> single parallel scan extracting >bin1 winners & ==bin1 candidates!
kernel void eos_rmoe_indexer_topk_filter(
        device const float *scores [[buffer(0)]],
        device const uint *positions [[buffer(1)]],
        device atomic_uint *gMeta [[buffer(2)]],
        device uint *selBlocks [[buffer(3)]],
        device uint *candBuf [[buffer(4)]],
        constant IndexerParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint seq = tgid.y;
    if (seq >= p.batch) return;
    uint numBlocks = (positions[seq] + 1u) / p.idxBlock;
    uint topK = p.idxBudgetBlocks;
    if (numBlocks <= topK) return;

    device const float *sc = scores + size_t(seq) * p.scoreStride;
    device atomic_uint *seqMeta = gMeta + size_t(seq) * 8u;
    device uint *out = selBlocks + size_t(seq) * topK;
    device uint *cand = candBuf + size_t(seq) * p.candCap;

    uint bin1 = atomic_load_explicit(&seqMeta[0], memory_order_relaxed);
    uint chunk = (numBlocks + p.numTG - 1u) / p.numTG;
    uint lo = min(numBlocks, tgid.x * chunk);
    uint hi = min(numBlocks, lo + chunk);

    for (uint b = lo + tid; b < hi; b += 256u) {
        uint top11 = q4_score_key(sc[b]) >> 20;
        if (top11 > bin1) {
            uint slot = atomic_fetch_add_explicit(&seqMeta[2], 1u, memory_order_relaxed);
            if (slot < topK) out[slot] = b;
        } else if (top11 == bin1 && bin1 != 0u) {
            uint cSlot = atomic_fetch_add_explicit(&seqMeta[3], 1u, memory_order_relaxed);
            if (cSlot < p.candCap) cand[cSlot] = b;
        }
    }
}

// Stage 4: Grid (1, batch, 1), TG (256, 1, 1) -> refines ONLY the tiny ==bin1 candidate list (~100 items) in ~2 us!
kernel void eos_rmoe_indexer_topk_finish(
        device const float *scores [[buffer(0)]],
        device const uint *positions [[buffer(1)]],
        device atomic_uint *gMeta [[buffer(2)]],
        device uint *selBlocks [[buffer(3)]],
        device const uint *candBuf [[buffer(4)]],
        constant IndexerParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint seq = tgid.y;
    if (seq >= p.batch) return;
    uint numBlocks = (positions[seq] + 1u) / p.idxBlock;
    uint topK = p.idxBudgetBlocks;
    if (numBlocks <= topK) return;

    device const float *sc = scores + size_t(seq) * p.scoreStride;
    device atomic_uint *seqMeta = gMeta + size_t(seq) * 8u;
    device uint *out = selBlocks + size_t(seq) * topK;
    device const uint *cand = candBuf + size_t(seq) * p.candCap;

    uint bin1 = atomic_load_explicit(&seqMeta[0], memory_order_relaxed);
    uint rem1 = atomic_load_explicit(&seqMeta[1], memory_order_relaxed);
    uint gtBase = atomic_load_explicit(&seqMeta[2], memory_order_relaxed);
    uint eqCount = atomic_load_explicit(&seqMeta[3], memory_order_relaxed);

    threadgroup atomic_uint hist[1024];
    threadgroup uint warpTot[8], warpOff[8];
    threadgroup uint shBin2, shRem2, shBin3, shTieQuota, shTot;
    threadgroup uint shOff[256];

    if (bin1 != 0u && eqCount <= p.candCap) {
        for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < eqCount; i += 256u) {
            uint k = q4_score_key(sc[cand[i]]);
            atomic_fetch_add_explicit(&hist[(k >> 10) & 0x3FFu], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { shBin2 = 0u; shRem2 = rem1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4_PARALLEL_HIST_FIND_DESC(hist, 1024u, rem1, tid, warpTot, warpOff, shBin2, shRem2);

        uint prefix2 = (bin1 << 10) | shBin2;
        uint rem2 = shRem2;
        for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < eqCount; i += 256u) {
            uint k = q4_score_key(sc[cand[i]]);
            if ((k >> 10) == prefix2) {
                atomic_fetch_add_explicit(&hist[k & 0x3FFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { shBin3 = 0u; shTieQuota = rem2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4_PARALLEL_HIST_FIND_DESC(hist, 1024u, rem2, tid, warpTot, warpOff, shBin3, shTieQuota);

        uint thresh = (prefix2 << 10) | shBin3;
        uint tieQuota = shTieQuota;
        uint tiesTotal = atomic_load_explicit(&hist[shBin3], memory_order_relaxed);

        if (tiesTotal <= tieQuota) {
            uint cChunk = (eqCount + 255u) >> 8;
            uint cLo = min(eqCount, tid * cChunk);
            uint cHi = min(eqCount, cLo + cChunk);
            uint pickCnt = 0u;
            for (uint i = cLo; i < cHi; ++i) {
                if (q4_score_key(sc[cand[i]]) >= thresh) pickCnt++;
            }
            Q4_PARALLEL_PREFIX256(shOff, pickCnt, tid, warpTot, warpOff, shTot);
            uint dstIdx = gtBase + shOff[tid];
            for (uint i = cLo; i < cHi; ++i) {
                uint b = cand[i];
                if (q4_score_key(sc[b]) >= thresh && dstIdx < topK) {
                    out[dstIdx++] = b;
                }
            }
            return;
        }
        uint cChunk = (eqCount + 255u) >> 8;
        uint cLo = min(eqCount, tid * cChunk);
        uint cHi = min(eqCount, cLo + cChunk);
        uint gtPick = 0u;
        for (uint i = cLo; i < cHi; ++i) {
            if (q4_score_key(sc[cand[i]]) > thresh) gtPick++;
        }
        Q4_PARALLEL_PREFIX256(shOff, gtPick, tid, warpTot, warpOff, shTot);
        uint gtAdded = shTot;
        uint dstIdx = gtBase + shOff[tid];
        for (uint i = cLo; i < cHi; ++i) {
            uint b = cand[i];
            if (q4_score_key(sc[b]) > thresh && dstIdx < topK) {
                out[dstIdx++] = b;
            }
        }
        uint tieBase = gtBase + gtAdded;
        uint sChunk = (numBlocks + 255u) >> 8;
        uint sLo = min(numBlocks, tid * sChunk);
        uint sHi = min(numBlocks, sLo + sChunk);
        uint eqLocal = 0u;
        for (uint b = sLo; b < sHi; ++b) {
            if (q4_score_key(sc[b]) == thresh) eqLocal++;
        }
        Q4_PARALLEL_PREFIX256(shOff, eqLocal, tid, warpTot, warpOff, shTot);
        uint eqOff = shOff[tid];
        for (uint b = sLo; b < sHi; ++b) {
            if (q4_score_key(sc[b]) == thresh) {
                if (eqOff < tieQuota && (tieBase + eqOff) < topK) out[tieBase + eqOff] = b;
                eqOff++;
            }
        }
        return;
    }

    // Exact fallback when bin1==0 or candidate list exceeded candCap.
    uint thresh = 0u;
    uint tieQuota = rem1;
    if (bin1 != 0u) {
        for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < numBlocks; b += 256u) {
            uint k = q4_score_key(sc[b]);
            if ((k >> 20) == bin1) atomic_fetch_add_explicit(&hist[(k >> 10) & 0x3FFu], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { shBin2 = 0u; shRem2 = rem1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4_PARALLEL_HIST_FIND_DESC(hist, 1024u, rem1, tid, warpTot, warpOff, shBin2, shRem2);
        uint prefix2 = (bin1 << 10) | shBin2;
        uint rem2 = shRem2;
        for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < numBlocks; b += 256u) {
            uint k = q4_score_key(sc[b]);
            if ((k >> 10) == prefix2) atomic_fetch_add_explicit(&hist[k & 0x3FFu], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { shBin3 = 0u; shTieQuota = rem2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4_PARALLEL_HIST_FIND_DESC(hist, 1024u, rem2, tid, warpTot, warpOff, shBin3, shTieQuota);
        thresh = (prefix2 << 10) | shBin3;
        tieQuota = shTieQuota;
    }
    threadgroup uint shEq[256];
    uint sChunk = (numBlocks + 255u) >> 8;
    uint sLo = min(numBlocks, tid * sChunk);
    uint sHi = min(numBlocks, sLo + sChunk);
    uint gtLocal = 0u, eqLocal = 0u;
    for (uint b = sLo; b < sHi; ++b) {
        uint k = q4_score_key(sc[b]);
        if ((k >> 20) == bin1) {
            if (k > thresh) gtLocal++;
            else if (k == thresh) eqLocal++;
        }
    }
    Q4_PARALLEL_PREFIX256(shOff, gtLocal, tid, warpTot, warpOff, shTot);
    uint gtAdded = shTot;
    Q4_PARALLEL_PREFIX256(shEq, eqLocal, tid, warpTot, warpOff, shTot);
    uint gtDst = gtBase + shOff[tid];
    uint eqOff = shEq[tid];
    uint tieBase = gtBase + gtAdded;
    for (uint b = sLo; b < sHi; ++b) {
        uint k = q4_score_key(sc[b]);
        if ((k >> 20) == bin1) {
            if (k > thresh) {
                if (gtDst < topK) out[gtDst++] = b;
            } else if (k == thresh) {
                if (eqOff < tieQuota && (tieBase + eqOff) < topK) out[tieBase + eqOff] = b;
                eqOff++;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Per-Layer Embeddings (PLE)
// ---------------------------------------------------------------------------

struct PLEParams {
    uint hidden;
    uint streams;
    uint ngram;
    uint kernelSize;
    float invSqrt;
    float eps;
    uint seqOffset;
    uint saveCkpt;
    uint count; // when != 0, causal update processes [seqOffset .. seqOffset+count-1]
};

// Grid: (2 * streams, batch, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_ple_norm(
        device float *keys [[buffer(0)]],
        device const float *streams [[buffer(1)]],
        device float *queries [[buffer(2)]],
        device const float *keyNorm [[buffer(3)]],
        device const float *queryNorm [[buffer(4)]],
        constant PLEParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    bool isQ = tgid.x >= p.streams;
    uint s = tgid.x % p.streams;
    uint seq = tgid.y;
    uint width = p.streams * p.hidden;
    size_t start = size_t(s) * p.hidden;
    size_t off = size_t(seq) * width + start;
    device const float *src = (isQ ? streams : keys) + off;
    device float *dst = (isQ ? queries : keys) + off;
    device const float *w = (isQ ? queryNorm : keyNorm) + start;
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256) sq = fma(src[i], src[i], sq);
    sq = simd_sum(sq);
    threadgroup float warpSq[8];
    if ((tid & 31) == 0) warpSq[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv;
    if (tid == 0) {
        float t = 0.0f;
        for (uint k = 0; k < 8; ++k) t += warpSq[k];
        inv = rsqrt(t / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = inv;
    for (uint i = tid; i < p.hidden; i += 256) dst[i] = (src[i] * sc) * w[i];
}

// Grid: (streams, batch, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_ple_update(
        device float *streams [[buffer(0)]],
        device const float *keys [[buffer(1)]],
        device const float *queries [[buffer(2)]],
        device const float *values [[buffer(3)]],
        device float *gated [[buffer(4)]],
        device const float *convNorm [[buffer(5)]],
        device const float *convW [[buffer(6)]],
        device const PtrTable *histPtrs [[buffer(7)]],
        constant PLEParams &p [[buffer(8)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint s = tgid.x;
    uint seq = p.seqOffset + tgid.y;
    uint width = p.streams * p.hidden;
    size_t start = size_t(s) * p.hidden;
    size_t seqBase = size_t(seq) * width;
    device float *seqStreams = streams + seqBase;
    device const float *seqKeys = keys + seqBase;
    device const float *seqQueries = queries + seqBase;
    device const float *seqVal = values + size_t(seq) * p.hidden;
    device float *seqGated = gated + seqBase;
    device float *hist = histPtrs->ptr[seq];

    float dot = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256) dot = fma(seqKeys[start + i], seqQueries[start + i], dot);
    dot = simd_sum(dot);
    threadgroup float warpBuf[8];
    if ((tid & 31) == 0) warpBuf[tid >> 5] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float coeff;
    if (tid == 0) {
        float total = 0.0f;
        for (uint k = 0; k < 8; ++k) total += warpBuf[k];
        float score = total * p.invSqrt;
        float gate = (score == 0.0f) ? 0.0f : copysign(sqrt(max(1e-6f, fabs(score))), score);
        coeff = q4_sigmoid(gate);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float c = coeff;
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256) {
        float v = seqVal[i] * c;
        seqStreams[start + i] += v;
        seqGated[start + i] = v;
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    if ((tid & 31) == 0) warpBuf[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv;
    if (tid == 0) {
        float total = 0.0f;
        for (uint k = 0; k < 8; ++k) total += warpBuf[k];
        inv = rsqrt(total / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = inv;
    uint histW = (p.kernelSize - 1) * p.ngram;
    for (uint i = tid; i < p.hidden; i += 256) {
        uint row = uint(start) + i;
        float cur = (seqGated[row] * sc) * convNorm[row];
        device const float *w = convW + size_t(row) * p.kernelSize;
        device float *tail = histW > 0 ? hist + size_t(row) * histW : nullptr;
        float sum = 0.0f;
        for (uint j = 0; j < p.kernelSize - 1; ++j) sum = fma(tail[j * p.ngram], w[j], sum);
        sum = fma(cur, w[p.kernelSize - 1], sum);
        seqStreams[row] += sum * q4_sigmoid(sum);
        for (uint j = 1; j < histW; ++j) tail[j - 1] = tail[j];
        if (histW > 0) tail[histW - 1] = cur;
    }
}

// Multi-token causal PLE update (replaces batch serial PLE dispatches + barriers with 1 dispatch!).
// Grid: (streams, 1, 1), Threadgroup: (256, 1, 1)
kernel void eos_rmoe_ple_update_causal(
        device float *streams [[buffer(0)]],
        device const float *keys [[buffer(1)]],
        device const float *queries [[buffer(2)]],
        device const float *values [[buffer(3)]],
        device float *gated [[buffer(4)]],
        device const float *convNorm [[buffer(5)]],
        device const float *convW [[buffer(6)]],
        device const PtrTable *histPtrs [[buffer(7)]],
        constant PLEParams &p [[buffer(8)]], // count != 0 => grouped causal [seqOffset .. seqOffset+count-1]
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint s = tgid.x;
    uint startSeq = (p.count != 0u) ? p.seqOffset : 0u;
    uint batch = (p.count != 0u) ? p.count : p.seqOffset;
    uint width = p.streams * p.hidden;
    size_t start = size_t(s) * p.hidden;
    device float *hist = histPtrs->ptr[startSeq];
    uint histW = (p.kernelSize - 1u) * p.ngram;
    threadgroup float warpBuf[8];
    threadgroup float coeff, inv;

    for (uint k = 0u; k < batch; ++k) {
        uint seq = startSeq + k;
        size_t seqBase = size_t(seq) * width;
        device float *seqStreams = streams + seqBase;
        device const float *seqKeys = keys + seqBase;
        device const float *seqQueries = queries + seqBase;
        device const float *seqVal = values + size_t(seq) * p.hidden;
        device float *seqGated = gated + seqBase;

        float d = 0.0f;
        for (uint i = tid; i < p.hidden; i += 256u) d = fma(seqKeys[start + i], seqQueries[start + i], d);
        d = simd_sum(d);
        if ((tid & 31u) == 0u) warpBuf[tid >> 5] = d;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = (warpBuf[0] + warpBuf[1] + warpBuf[2] + warpBuf[3])
                        + (warpBuf[4] + warpBuf[5] + warpBuf[6] + warpBuf[7]);
            float score = total * p.invSqrt;
            float gate = (score == 0.0f) ? 0.0f : copysign(sqrt(max(1e-6f, fabs(score))), score);
            coeff = q4_sigmoid(gate);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float c = coeff;
        float sq = 0.0f;
        for (uint i = tid; i < p.hidden; i += 256u) {
            float v = seqVal[i] * c;
            seqStreams[start + i] += v;
            seqGated[start + i] = v;
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if ((tid & 31u) == 0u) warpBuf[tid >> 5] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = (warpBuf[0] + warpBuf[1] + warpBuf[2] + warpBuf[3])
                        + (warpBuf[4] + warpBuf[5] + warpBuf[6] + warpBuf[7]);
            inv = rsqrt(total / float(p.hidden) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = inv;
        for (uint i = tid; i < p.hidden; i += 256u) {
            uint row = uint(start) + i;
            float cur = (seqGated[row] * sc) * convNorm[row];
            device const float *w = convW + size_t(row) * p.kernelSize;
            device float *tail = histW > 0u ? hist + size_t(row) * histW : nullptr;
            float sum = 0.0f;
            for (uint j = 0u; j < p.kernelSize - 1u; ++j) sum = fma(tail[j * p.ngram], w[j], sum);
            sum = fma(cur, w[p.kernelSize - 1u], sum);
            seqStreams[row] += sum * q4_sigmoid(sum);
            for (uint j = 1u; j < histW; ++j) tail[j - 1u] = tail[j];
            if (histW > 0u) tail[histW - 1u] = cur;
            if (p.saveCkpt != 0u && k + 1u < batch && histW > 0u) {
                device float *ckTail = histPtrs->ptr[seq + 1u] + size_t(row) * histW;
                for (uint j = 0u; j < histW; ++j) ckTail[j] = tail[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

