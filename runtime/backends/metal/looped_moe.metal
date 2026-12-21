#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// Looped MoE kernels for Apple Silicon unified memory.
//
// Layouts (shared-device buffers, 16-byte aligned):
//   Q4 projection: codes[rows*cols/2] low-nibble-first (value-8), then
//     FP32 scales[rows*cols/64] per row per 64-column group.
//   F32 projection: row-major [rows, cols].
//   LoRA: A [rank, inDim], B [outDim, rank], F32 or BF16 (u16 << 16).
//   KV fp32: per-slot [maxLen, kvDim] K/V rings; KV q4: packed nibbles
//     [maxLen, kvDim/2] plus per-entry per-head scales [maxLen, kvHeads],
//     scale = maxAbs(head)/7, code = clamp(round(v/scale)+8, 0, 15).
//   KV posCache: [maxLen] int32 token positions, -1 empty. Ring index is
//     visit % maxLen, independent of token position.
//   Conv state: [channels, kernel-1] oldest-first history, shifted in place.
//   RelProj: [dRel, relExtent], index j*relExtent + dist.

inline float looped_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float looped_softcap(float x, float cap) {
    return (cap > 0.0f) ? cap * tanh(x / cap) : x;
}
inline float looped_rms_factor(float sumsq, uint n, float eps) {
    if (n == 0) return 0.0f;
    float mean = sumsq / float(n) + eps;
    if (!(mean > 0.0f)) return 0.0f;
    float f = 1.0f / sqrt(mean);
    return (f == f && f < 3.4028235e38f) ? f : 0.0f;
}
inline float looped_tg_sum(float v, threadgroup float *red, uint tid, uint warps) {
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    v = simd_sum(v);
    if (lane == 0u) red[warp] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float w = (lane < warps) ? red[lane] : 0.0f;
        w = simd_sum(w);
        if (lane == 0u) red[0] = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return red[0];
}
inline float looped_tg_max(float v, threadgroup float *red, uint tid, uint warps) {
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    v = simd_max(v);
    if (lane == 0u) red[warp] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float w = (lane < warps) ? red[lane] : -INFINITY;
        w = simd_max(w);
        if (lane == 0u) red[0] = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return red[0];
}
inline float looped_bf16(ushort bits) { return as_type<float>(uint(bits) << 16); }
inline float looped_q4_elem(device const uchar *packed, uint col) {
    uchar b = packed[col >> 1];
    int nib = (col & 1u) ? int(b >> 4) : int(b & 15u);
    return float(nib - 8);
}

struct LoopedRMSParams { uint n; float eps; };
// Grid: (1,1,1), TG: (256,1,1)
kernel void eos_mtl_looped_rmsnorm(
        device const float *x [[buffer(0)]],
        device const float *w [[buffer(1)]],
        device float *dst [[buffer(2)]],
        constant LoopedRMSParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    if (p.n == 0) return;
    float ss = 0.0f;
    for (uint i = tid; i < p.n; i += 256u) { float v = x[i]; ss += v * v; }
    float factor = looped_rms_factor(looped_tg_sum(ss, red, tid, 8u), p.n, p.eps);
    for (uint i = tid; i < p.n; i += 256u) dst[i] = x[i] * factor * w[i];
}

struct LoopedBlockAttnResParams { uint numStates; uint numQueries; uint hidden; float eps; };
// Grid: (numQueries,1,1), TG: (256,1,1). numStates <= 256 (validated host-side).
kernel void eos_mtl_looped_block_attnres(
        device const float *states [[buffer(0)]],
        device const float *queries [[buffer(1)]],
        device float *out [[buffer(2)]],
        constant LoopedBlockAttnResParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float red[8];
    threadgroup float scores[256];
    threadgroup float inv[256];
    uint qi = tgid;
    if (qi >= p.numQueries || p.hidden == 0) return;
    device float *dst = out + size_t(qi) * p.hidden;
    if (p.numStates == 0 || p.numStates > 256u) {
        for (uint i = tid; i < p.hidden; i += 256u) dst[i] = 0.0f;
        return;
    }
    for (uint s = 0; s < p.numStates; s++) {
        device const float *state = states + size_t(s) * p.hidden;
        float ss = 0.0f;
        for (uint i = tid; i < p.hidden; i += 256u) { float v = state[i]; ss += v * v; }
        float f = looped_rms_factor(looped_tg_sum(ss, red, tid, 8u), p.hidden, p.eps);
        if (tid == 0u) inv[s] = f;
    }
    device const float *q = queries + size_t(qi) * p.hidden;
    float denom = sqrt(float(p.hidden));
    for (uint s = 0; s < p.numStates; s++) {
        device const float *state = states + size_t(s) * p.hidden;
        float dot = 0.0f;
        for (uint i = tid; i < p.hidden; i += 256u) dot += q[i] * state[i];
        float sc = looped_tg_sum(dot, red, tid, 8u) * inv[s] / denom;
        if (tid == 0u) scores[s] = sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mx = scores[0];
        for (uint s = 1; s < p.numStates; s++) mx = max(mx, scores[s]);
        float den = 0.0f;
        for (uint s = 0; s < p.numStates; s++) { scores[s] = exp(scores[s] - mx); den += scores[s]; }
        if (den > 0.0f) { for (uint s = 0; s < p.numStates; s++) scores[s] /= den; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < p.hidden; i += 256u) {
        float acc = 0.0f;
        for (uint s = 0; s < p.numStates; s++) acc += scores[s] * inv[s] * states[size_t(s) * p.hidden + i];
        dst[i] = acc;
    }
}

struct LoopedMatvecParams { uint rows; uint cols; uint accum; uint hasBias; };
// Grid: ((rows+3)/4,1,1), TG: (128,1,1), one simdgroup per row.
kernel void eos_mtl_looped_q4_matvec_add(
        device const uchar *weight [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device float *dst [[buffer(2)]],
        device const float *bias [[buffer(3)]],
        constant LoopedMatvecParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint tgid [[threadgroup_position_in_grid]]) {
    uint lane = tid & 31u;
    uint row = tgid * 4u + (tid >> 5);
    if (row >= p.rows) return;
    float sum = 0.0f;
    if ((p.cols & 63u) == 0u && p.cols >= 8u) {
        device const uint *packed = reinterpret_cast<device const uint *>(weight) + size_t(row) * (p.cols >> 3);
        device const float *scales = reinterpret_cast<device const float *>(weight + size_t(p.rows) * (p.cols / 2u)) + size_t(row) * (p.cols / 64u);
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
        for (uint i = lane; i < p.cols / 8u; i += 32u) {
            uint q = packed[i];
            float4 a = x4[2u * i], b = x4[2u * i + 1u];
            float v = float(int((q >> 0u) & 15u) - 8) * a.x + float(int((q >> 4u) & 15u) - 8) * a.y
                    + float(int((q >> 8u) & 15u) - 8) * a.z + float(int((q >> 12u) & 15u) - 8) * a.w
                    + float(int((q >> 16u) & 15u) - 8) * b.x + float(int((q >> 20u) & 15u) - 8) * b.y
                    + float(int((q >> 24u) & 15u) - 8) * b.z + float(int((q >> 28u) & 15u) - 8) * b.w;
            sum += v * scales[i >> 3];
        }
    } else {
        device const uchar *packed = weight + size_t(row) * ((p.cols + 1u) / 2u);
        device const float *scales = reinterpret_cast<device const float *>(weight + size_t(p.rows) * (p.cols / 2u)) + size_t(row) * ((p.cols + 63u) / 64u);
        for (uint j = lane; j < p.cols; j += 32u) sum += looped_q4_elem(packed, j) * x[j] * scales[j >> 6];
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        float v = sum + ((p.hasBias != 0u) ? bias[row] : 0.0f);
        dst[row] = (p.accum != 0u) ? dst[row] + v : v;
    }
}

kernel void eos_mtl_looped_f32_matvec_add(
        device const float *weight [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device float *dst [[buffer(2)]],
        device const float *bias [[buffer(3)]],
        constant LoopedMatvecParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint tgid [[threadgroup_position_in_grid]]) {
    uint lane = tid & 31u;
    uint row = tgid * 4u + (tid >> 5);
    if (row >= p.rows) return;
    device const float *w = weight + size_t(row) * p.cols;
    float sum = 0.0f;
    for (uint j = lane; j < p.cols; j += 32u) sum += w[j] * x[j];
    sum = simd_sum(sum);
    if (lane == 0u) {
        float v = sum + ((p.hasBias != 0u) ? bias[row] : 0.0f);
        dst[row] = (p.accum != 0u) ? dst[row] + v : v;
    }
}

struct LoopedLoRAApplyParams { uint inDim; uint outDim; uint rank; float scale; uint isBF16; };
// dst += scale * B @ (A @ x). Two-phase so x may alias dst (rank <= 1024).
// Grid: ((outDim+3)/4,1,1), TG: (128,1,1)
kernel void eos_mtl_looped_lora_apply(
        device const float *x [[buffer(0)]],
        device const uchar *aPtr [[buffer(1)]],
        device const uchar *bPtr [[buffer(2)]],
        device float *dst [[buffer(3)]],
        constant LoopedLoRAApplyParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float red[4];
    threadgroup float tmp[1024];
    if (p.rank == 0 || p.rank > 1024u) return;
    for (uint r = 0; r < p.rank; r++) {
        float h = 0.0f;
        if (p.isBF16 != 0u) {
            device const ushort *arow = reinterpret_cast<device const ushort *>(aPtr) + size_t(r) * p.inDim;
            for (uint i = tid; i < p.inDim; i += 128u) h += looped_bf16(arow[i]) * x[i];
        } else {
            device const float *arow = reinterpret_cast<device const float *>(aPtr) + size_t(r) * p.inDim;
            for (uint i = tid; i < p.inDim; i += 128u) h += arow[i] * x[i];
        }
        h = looped_tg_sum(h, red, tid, 4u);
        if (tid == 0u) tmp[r] = h;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint lane = tid & 31u;
    uint row = tgid * 4u + (tid >> 5);
    if (row >= p.outDim) return;
    float acc = 0.0f;
    for (uint r = lane; r < p.rank; r += 32u) {
        float bv = (p.isBF16 != 0u)
            ? looped_bf16((reinterpret_cast<device const ushort *>(bPtr) + size_t(row) * p.rank)[r])
            : (reinterpret_cast<device const float *>(bPtr) + size_t(row) * p.rank)[r];
        acc += bv * tmp[r];
    }
    acc = simd_sum(acc);
    if (lane == 0u) dst[row] += p.scale * acc;
}

inline float looped_scalar_dot_q4(device const uchar *weight, uint row, uint rows, uint cols, device const float *x) {
    if (cols == 0) return 0.0f;
    device const uchar *packed = weight + size_t(row) * ((cols + 1u) / 2u);
    device const float *scales = reinterpret_cast<device const float *>(weight + size_t(rows) * (cols / 2u)) + size_t(row) * ((cols + 63u) / 64u);
    float sum = 0.0f;
    for (uint j = 0; j < cols; j++) sum += looped_q4_elem(packed, j) * x[j] * scales[j >> 6];
    return sum;
}
inline float looped_scalar_dot_f32(device const float *weight, uint row, uint cols, device const float *x) {
    if (cols == 0) return 0.0f;
    device const float *w = weight + size_t(row) * cols;
    float sum = 0.0f;
    for (uint j = 0; j < cols; j++) sum += w[j] * x[j];
    return sum;
}

struct LoopedMsgGateParams { uint hidden; uint gateCols; uint forgetQ4; uint gainQ4; uint hasForget; uint hasGain; };
// dst[i] = (1-tanh(forget@downOut))*h[i] + tanh(gain@downOut)*msg[i]
kernel void eos_mtl_looped_msg_gate(
        device const float *h [[buffer(0)]],
        device const float *msg [[buffer(1)]],
        device const float *downOut [[buffer(2)]],
        device const uchar *forgetW [[buffer(3)]],
        device const uchar *gainW [[buffer(4)]],
        device float *dst [[buffer(5)]],
        constant LoopedMsgGateParams &p [[buffer(6)]],
        uint gid [[thread_position_in_grid]]) {
    uint i = gid;
    if (i >= p.hidden) return;
    float forget = 0.0f, gain = 0.0f;
    if (p.gateCols > 0) {
        if (p.hasForget != 0u) {
            float d = (p.forgetQ4 != 0u)
                ? looped_scalar_dot_q4(reinterpret_cast<device const uchar *>(forgetW), i, p.hidden, p.gateCols, downOut)
                : looped_scalar_dot_f32(reinterpret_cast<device const float *>(forgetW), i, p.gateCols, downOut);
            forget = tanh(d);
        }
        if (p.hasGain != 0u) {
            float d = (p.gainQ4 != 0u)
                ? looped_scalar_dot_q4(reinterpret_cast<device const uchar *>(gainW), i, p.hidden, p.gateCols, downOut)
                : looped_scalar_dot_f32(reinterpret_cast<device const float *>(gainW), i, p.gateCols, downOut);
            gain = tanh(d);
        }
    }
    dst[i] = (1.0f - forget) * h[i] + gain * msg[i];
}

struct LoopedConcatRMSParams { uint hidden; float eps; };
// Grid: (1,1,1), TG: (256,1,1); combined = [rms(h) | rms(msg)]
kernel void eos_mtl_looped_concat_rms(
        device const float *h [[buffer(0)]],
        device const float *msg [[buffer(1)]],
        device float *combined [[buffer(2)]],
        constant LoopedConcatRMSParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    if (p.hidden == 0) return;
    float ss = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256u) { float v = h[i]; ss += v * v; }
    float f1 = looped_rms_factor(looped_tg_sum(ss, red, tid, 8u), p.hidden, p.eps);
    for (uint i = tid; i < p.hidden; i += 256u) combined[i] = h[i] * f1;
    float ss2 = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256u) { float v = msg[i]; ss2 += v * v; }
    float f2 = looped_rms_factor(looped_tg_sum(ss2, red, tid, 8u), p.hidden, p.eps);
    for (uint i = tid; i < p.hidden; i += 256u) combined[p.hidden + i] = msg[i] * f2;
}

struct LoopedL2ClipParams { uint numHeads; uint headDim; float clip; float globalScale; uint hasPerElem; };
// Grid: (numHeads,1,1), TG: (256,1,1); per-elem scale, then L2 clip, then global.
kernel void eos_mtl_looped_l2clip_scale(
        device float *x [[buffer(0)]],
        device const float *perElem [[buffer(1)]],
        constant LoopedL2ClipParams &p [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]],
        uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float red[8];
    uint head = tgid;
    if (head >= p.numHeads || p.headDim == 0) return;
    device float *base = x + size_t(head) * p.headDim;
    float ss = 0.0f;
    for (uint j = tid; j < p.headDim; j += 256u) {
        if (p.hasPerElem != 0u) base[j] *= perElem[size_t(head) * p.headDim + j];
        ss += base[j] * base[j];
    }
    ss = looped_tg_sum(ss, red, tid, 8u);
    float clip = 1.0f;
    if (p.clip > 0.0f) {
        float sc = p.clip / (sqrt(ss) + 1e-6f);
        clip = clamp(sc < 1.0f ? sc : 1.0f, 0.0f, 1.0f);
    }
    float factor = clip * p.globalScale;
    for (uint j = tid; j < p.headDim; j += 256u) base[j] *= factor;
}

struct LoopedStaticSConvParams { uint channels; uint kernel; };
// dst[ch] = (sum_k w[k]*hist[k] + w[last]*x[ch] + x[ch]) / sqrt(kernel+1); state shifted.
kernel void eos_mtl_looped_static_sconv(
        device const float *x [[buffer(0)]],
        device const float *weight [[buffer(1)]],
        device float *state [[buffer(2)]],
        device float *dst [[buffer(3)]],
        constant LoopedStaticSConvParams &p [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    uint ch = gid;
    if (ch >= p.channels || p.kernel == 0) return;
    uint hist = p.kernel - 1u;
    float value = x[ch];
    device const float *w = weight + size_t(ch) * p.kernel;
    device float *st = state + size_t(ch) * hist;
    float conv = 0.0f;
    for (uint k = 0; k < hist; k++) conv += w[k] * st[k];
    conv += w[hist] * value;
    dst[ch] = (conv + value) / sqrt(float(p.kernel + 1u));
    for (uint k = 0; k + 1u < hist; k++) st[k] = st[k + 1u];
    if (hist > 0) st[hist - 1u] = value;
}

struct LoopedDynSConvParams { uint channels; uint kvHeads; uint kernel; uint hasDyn; };
// staticW [kernel, channels]; dyn [kvHeads, kernel] added per head+lag.
kernel void eos_mtl_looped_dyn_sconv(
        device const float *x [[buffer(0)]],
        device const float *staticW [[buffer(1)]],
        device const float *dyn [[buffer(2)]],
        device float *state [[buffer(3)]],
        device float *dst [[buffer(4)]],
        constant LoopedDynSConvParams &p [[buffer(5)]],
        uint gid [[thread_position_in_grid]]) {
    uint ch = gid;
    if (ch >= p.channels || p.kernel == 0) return;
    uint hist = p.kernel - 1u;
    uint headDim = 1;
    uint head = 0;
    if (p.kvHeads > 0) {
        headDim = p.channels / p.kvHeads;
        if (headDim == 0) headDim = 1;
        head = ch / headDim;
        if (head >= p.kvHeads) head = p.kvHeads - 1u;
    }
    float value = x[ch];
    device float *st = state + size_t(ch) * hist;
    float conv = 0.0f;
    for (uint lag = 0; lag < p.kernel; lag++) {
        float combined = 0.0f;
        combined += staticW[size_t(lag) * p.channels + ch];
        if (p.hasDyn != 0u) combined += dyn[size_t(head) * p.kernel + lag];
        float token = (lag > 0) ? st[p.kernel - 1u - lag] : value;
        conv += combined * token;
    }
    dst[ch] = (conv + value) / sqrt(float(2u * p.kernel + 1u));
    for (uint k = 0; k + 1u < hist; k++) st[k] = st[k + 1u];
    if (hist > 0) st[hist - 1u] = value;
}

struct LoopedVRMSParams { uint kvHeads; uint headDim; float eps; };
// Grid: (kvHeads,1,1), TG: (256,1,1); in-place per-head RMSNorm.
kernel void eos_mtl_looped_v_rmsnorm(
        device float *v [[buffer(0)]],
        constant LoopedVRMSParams &p [[buffer(1)]],
        uint tid [[thread_index_in_threadgroup]],
        uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float red[8];
    uint head = tgid;
    if (head >= p.kvHeads || p.headDim == 0) return;
    device float *base = v + size_t(head) * p.headDim;
    float ss = 0.0f;
    for (uint j = tid; j < p.headDim; j += 256u) { float x = base[j]; ss += x * x; }
    float factor = looped_rms_factor(looped_tg_sum(ss, red, tid, 8u), p.headDim, p.eps);
    for (uint j = tid; j < p.headDim; j += 256u) base[j] *= factor;
}

struct LoopedKVStoreParams { uint kvDim; uint maxLen; uint ring; uint entryPos; };
// Grid: (1,1,1), TG: (256,1,1)
kernel void eos_mtl_looped_kv_store_fp32(
        device const float *k [[buffer(0)]],
        device const float *v [[buffer(1)]],
        device float *kCache [[buffer(2)]],
        device float *vCache [[buffer(3)]],
        device int *posCache [[buffer(4)]],
        constant LoopedKVStoreParams &p [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]]) {
    if (p.maxLen == 0 || p.ring >= p.maxLen) return;
    device float *kd = kCache + size_t(p.ring) * p.kvDim;
    device float *vd = vCache + size_t(p.ring) * p.kvDim;
    for (uint i = tid; i < p.kvDim; i += 256u) { kd[i] = k[i]; vd[i] = v[i]; }
    if (tid == 0u) posCache[p.ring] = int(p.entryPos);
}

struct LoopedKVStoreQ4Params { uint kvDim; uint kvHeads; uint headDim; uint maxLen; uint ring; uint entryPos; };
// Grid: (kvHeads,1,1), TG: (256,1,1); per-head scale = maxAbs/7.
kernel void eos_mtl_looped_kv_store_q4(
        device const float *k [[buffer(0)]],
        device const float *v [[buffer(1)]],
        device uchar *kCache [[buffer(2)]],
        device uchar *vCache [[buffer(3)]],
        device float *kScales [[buffer(4)]],
        device float *vScales [[buffer(5)]],
        device int *posCache [[buffer(6)]],
        constant LoopedKVStoreQ4Params &p [[buffer(7)]],
        uint tid [[thread_index_in_threadgroup]],
        uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float red[8];
    uint head = tgid;
    if (head >= p.kvHeads || p.headDim == 0 || p.maxLen == 0 || p.ring >= p.maxLen) return;
    if (head == 0u && tid == 0u) posCache[p.ring] = int(p.entryPos);
    device const float *kb = k + size_t(head) * p.headDim;
    device const float *vb = v + size_t(head) * p.headDim;
    float mk = 0.0f, mv = 0.0f;
    for (uint j = tid; j < p.headDim; j += 256u) {
        mk = max(mk, abs(kb[j]));
        mv = max(mv, abs(vb[j]));
    }
    mk = looped_tg_max(mk, red, tid, 8u);
    mv = looped_tg_max(mv, red, tid, 8u);
    float ks = (mk > 0.0f) ? mk / 7.0f : 0.0f;
    float vs = (mv > 0.0f) ? mv / 7.0f : 0.0f;
    if (tid == 0u) {
        kScales[size_t(p.ring) * p.kvHeads + head] = ks;
        vScales[size_t(p.ring) * p.kvHeads + head] = vs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uchar *kd = kCache + size_t(p.ring) * (p.kvDim / 2u) + size_t(head) * (p.headDim / 2u);
    device uchar *vd = vCache + size_t(p.ring) * (p.kvDim / 2u) + size_t(head) * (p.headDim / 2u);
    for (uint j = tid * 2u; j + 1u < p.headDim; j += 512u) {
        int c0 = (ks == 0.0f) ? 8 : clamp(int(round(kb[j] / ks)) + 8, 0, 15);
        int c1 = (ks == 0.0f) ? 8 : clamp(int(round(kb[j + 1u] / ks)) + 8, 0, 15);
        kd[j >> 1] = uchar(c0 | (c1 << 4));
        int d0 = (vs == 0.0f) ? 8 : clamp(int(round(vb[j] / vs)) + 8, 0, 15);
        int d1 = (vs == 0.0f) ? 8 : clamp(int(round(vb[j + 1u] / vs)) + 8, 0, 15);
        vd[j >> 1] = uchar(d0 | (d1 << 4));
    }
    if ((p.headDim & 1u) != 0u && tid == 0u) {
        uint j = p.headDim - 1u;
        int c0 = (ks == 0.0f) ? 8 : clamp(int(round(kb[j] / ks)) + 8, 0, 15);
        kd[j >> 1] = uchar(c0);
        int d0 = (vs == 0.0f) ? 8 : clamp(int(round(vb[j] / vs)) + 8, 0, 15);
        vd[j >> 1] = uchar(d0);
    }
}

inline float looped_kv_read_f32(device const float *cache, uint ring, uint kvDim, uint elem) {
    return cache[size_t(ring) * kvDim + elem];
}
inline float looped_kv_read_q4(device const uchar *cache, device const float *scales, uint ring, uint kvHeads, uint kvDim, uint elem, uint kh) {
    uchar b = cache[size_t(ring) * (kvDim / 2u) + (elem >> 1)];
    int nib = (elem & 1u) ? int(b >> 4) : int(b & 15u);
    return float(nib - 8) * scales[size_t(ring) * kvHeads + kh];
}
inline float looped_kv_read(device const uchar *cache, device const float *scales, uint ring, uint kvHeads, uint kvDim, uint elem, uint kvFormat, uint kh) {
    if (kvFormat == 1u) {
        return looped_kv_read_q4(cache, scales, ring, kvHeads, kvDim, elem, kh);
    }
    return looped_kv_read_f32(reinterpret_cast<device const float *>(cache), ring, kvDim, elem);
}

struct LoopedAttnParams {
    uint heads; uint kvHeads; uint headDim; uint dRel; uint relExtent;
    uint pos; uint maxLen; uint sliding; uint windowEff; uint kvFormat;
    float attnScale; uint hasRel; uint hasSinks; uint hasGate;
};
// Grid: (heads,1,1), TG: (256,1,1); online softmax over ring cache.
kernel void eos_mtl_looped_attn_forward(
        device const float *q [[buffer(0)]],
        device const float *rel [[buffer(1)]],
        device const float *relProj [[buffer(2)]],
        device const float *sinks [[buffer(3)]],
        device const float *gate [[buffer(4)]],
        device const uchar *kCache [[buffer(5)]],
        device const uchar *vCache [[buffer(6)]],
        device const float *kScales [[buffer(7)]],
        device const float *vScales [[buffer(8)]],
        device const int *posCache [[buffer(9)]],
        device float *attnOut [[buffer(10)]],
        constant LoopedAttnParams &p [[buffer(11)]],
        uint tid [[thread_index_in_threadgroup]],
        uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float red[8];
    uint head = tgid;
    if (head >= p.heads || p.headDim == 0 || p.kvHeads == 0 || p.maxLen == 0) return;
    uint group = p.heads / p.kvHeads;
    if (group == 0) group = 1;
    uint kh = head / group;
    if (kh >= p.kvHeads) kh = p.kvHeads - 1u;
    uint kvDim = p.kvHeads * p.headDim;
    device float *out = attnOut + size_t(head) * p.headDim;
    float m = -INFINITY;
    float l = 0.0f;
    if (p.hasSinks != 0u) { m = sinks[head]; l = 1.0f; }
    for (uint j = tid; j < p.headDim; j += 256u) out[j] = 0.0f;
    for (uint ring = 0; ring < p.maxLen; ring++) {
        int entryPos = posCache[ring];
        int dist = int(p.pos) - entryPos;
        bool valid = entryPos >= 0 && dist >= 0 && !(p.sliding != 0u && p.windowEff > 0 && uint(dist) >= p.windowEff);
        float score = -1.0e30f;
        if (valid) {
            float dot = 0.0f;
            for (uint j = tid; j < p.headDim; j += 256u) {
                dot += q[size_t(head) * p.headDim + j]
                     * looped_kv_read(kCache, kScales, ring, p.kvHeads, kvDim, kh * p.headDim + j, p.kvFormat, kh);
            }
            score = looped_tg_sum(dot, red, tid, 8u) * p.attnScale;
            if (p.hasRel != 0u && p.dRel > 0 && p.relExtent > 0 && uint(dist) < p.relExtent) {
                float rd = 0.0f;
                for (uint j = tid; j < p.dRel; j += 256u) {
                    rd += rel[size_t(head) * p.dRel + j] * relProj[size_t(j) * p.relExtent + uint(dist)];
                }
                score += looped_tg_sum(rd, red, tid, 8u);
            }
        } else {
            // Keep all threads in lockstep for the reductions above.
            float dummy = looped_tg_sum(0.0f, red, tid, 8u);
            if (p.hasRel != 0u && p.dRel > 0) { float d2 = looped_tg_sum(0.0f, red, tid, 8u); (void)d2; }
            (void)dummy;
        }
        if (score > -1.0e29f) {
            float mNew = max(m, score);
            float alpha = (l == 0.0f) ? 0.0f : exp(m - mNew);
            float w = exp(score - mNew);
            l = l * alpha + w;
            m = mNew;
            for (uint j = tid; j < p.headDim; j += 256u) {
                float vv = looped_kv_read(vCache, vScales, ring, p.kvHeads, kvDim, kh * p.headDim + j, p.kvFormat, kh);
                out[j] = out[j] * alpha + w * vv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = tid; j < p.headDim; j += 256u) {
        float o = (l > 0.0f) ? out[j] / l : 0.0f;
        if (p.hasGate != 0u) o *= looped_sigmoid(gate[size_t(head) * p.headDim + j]);
        out[j] = o;
    }
}

struct LoopedBiasedTopKParams { uint numExperts; uint topK; uint isSoftmax; float routeScale; uint hasBias; };
// Grid: (1,1,1), TG: (256,1,1); thread 0 selects deterministically.
kernel void eos_mtl_looped_biased_topk(
        device const float *logits [[buffer(0)]],
        device const float *bias [[buffer(1)]],
        device int *outIDs [[buffer(2)]],
        device float *outCoefs [[buffer(3)]],
        constant LoopedBiasedTopKParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0u) return;
    if (p.numExperts == 0 || p.topK == 0 || p.topK > 32u) return;
    float mx = logits[0];
    for (uint i = 1; i < p.numExperts; i++) mx = max(mx, logits[i]);
    int sel[32];
    float total = 0.0f;
    for (uint t = 0; t < p.topK; t++) {
        int best = -1;
        float bv = 0.0f;
        for (uint i = 0; i < p.numExperts; i++) {
            bool taken = false;
            for (uint u = 0; u < t; u++) if (sel[u] == int(i)) taken = true;
            if (taken) continue;
            float sc = (p.isSoftmax != 0u) ? exp(logits[i] - mx) : looped_sigmoid(logits[i]);
            float key = sc + ((p.hasBias != 0u) ? bias[i] : 0.0f);
            if (best < 0 || key > bv) { best = int(i); bv = key; }
        }
        sel[t] = best;
        total += (p.isSoftmax != 0u) ? exp(logits[uint(best)] - mx) : looped_sigmoid(logits[uint(best)]);
        outIDs[t] = best;
    }
    for (uint t = 0; t < p.topK; t++) {
        float sc = (p.isSoftmax != 0u) ? exp(logits[uint(sel[t])] - mx) : looped_sigmoid(logits[uint(sel[t])]);
        outCoefs[t] = sc / (total + 1e-20f) * p.routeScale;
    }
}

struct LoopedVecParams { uint n; };
kernel void eos_mtl_looped_vec_add(
        device const float *a [[buffer(0)]],
        device const float *b [[buffer(1)]],
        device float *dst [[buffer(2)]],
        constant LoopedVecParams &p [[buffer(3)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid < p.n) dst[gid] = a[gid] + b[gid];
}

struct LoopedVecScaleAddParams { uint n; float alpha; };
kernel void eos_mtl_looped_vec_scale_add(
        device float *dst [[buffer(0)]],
        device const float *src [[buffer(1)]],
        constant LoopedVecScaleAddParams &p [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid < p.n) dst[gid] += p.alpha * src[gid];
}

struct LoopedSoftcapParams { uint n; float cap; };
kernel void eos_mtl_looped_softcap_vec(
        device float *v [[buffer(0)]],
        constant LoopedSoftcapParams &p [[buffer(1)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid < p.n && p.cap > 0.0f) v[gid] = looped_softcap(v[gid], p.cap);
}

struct LoopedArgmaxParams { uint n; };
kernel void eos_mtl_looped_argmax(
        device const float *logits [[buffer(0)]],
        device int *outTok [[buffer(1)]],
        constant LoopedArgmaxParams &p [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float vals[256];
    threadgroup int idxs[256];
    float best = 0.0f;
    int bestIdx = (p.n > 0) ? 0 : 0;
    bool have = false;
    for (uint i = tid; i < p.n; i += 256u) {
        float v = logits[i];
        if (!have || v > best || (v == best && int(i) < bestIdx)) { best = v; bestIdx = int(i); have = true; }
    }
    vals[tid] = best;
    idxs[tid] = bestIdx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float cv = vals[tid + stride];
            int ci = idxs[tid + stride];
            if (cv > vals[tid] || (cv == vals[tid] && ci < idxs[tid])) { vals[tid] = cv; idxs[tid] = ci; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) outTok[0] = idxs[0];
}

// ---- Class 2 LoRA training kernels ----
// Layouts: x [batch,inDim], A [rank,inDim], B [outDim,rank],
// dst/dx [batch,outDim|inDim], dA [rank,inDim], dB [outDim,rank].
// Forward/backward accumulate (+=) into outputs.

struct LoopedLoRABatchParams { uint batch; uint inDim; uint outDim; uint rank; float scale; };

// Grid: (outDim,batch,1), TG: (128,1,1)
kernel void eos_mtl_lora_fwd_batch(
        device const float *x [[buffer(0)]],
        device const float *A [[buffer(1)]],
        device const float *B [[buffer(2)]],
        device float *dst [[buffer(3)]],
        constant LoopedLoRABatchParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float red[4];
    uint o = tgid.x, b = tgid.y;
    if (o >= p.outDim || b >= p.batch) return;
    device const float *xRow = x + size_t(b) * p.inDim;
    float acc = 0.0f;
    for (uint r = tid; r < p.rank; r += 128u) {
        device const float *aRow = A + size_t(r) * p.inDim;
        float h = 0.0f;
        for (uint i = 0; i < p.inDim; i++) h += aRow[i] * xRow[i];
        acc += B[size_t(o) * p.rank + r] * h;
    }
    float total = looped_tg_sum(acc, red, tid, 4u);
    if (tid == 0u) dst[size_t(b) * p.outDim + o] += p.scale * total;
}

// Grid: (rank,inDim,1), TG: (128,1,1)
kernel void eos_mtl_lora_bwd_da(
        device const float *x [[buffer(0)]],
        device const float *dy [[buffer(1)]],
        device const float *B [[buffer(2)]],
        device float *dA [[buffer(3)]],
        constant LoopedLoRABatchParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float red[4];
    uint r = tgid.x, i = tgid.y;
    if (r >= p.rank || i >= p.inDim) return;
    float acc = 0.0f;
    for (uint b = tid; b < p.batch; b += 128u) {
        float dh = 0.0f;
        for (uint o = 0; o < p.outDim; o++) dh += dy[size_t(b) * p.outDim + o] * B[size_t(o) * p.rank + r];
        acc += (p.scale * dh) * x[size_t(b) * p.inDim + i];
    }
    float total = looped_tg_sum(acc, red, tid, 4u);
    if (tid == 0u) dA[size_t(r) * p.inDim + i] += total;
}

// Grid: (outDim,rank,1), TG: (128,1,1)
kernel void eos_mtl_lora_bwd_db(
        device const float *x [[buffer(0)]],
        device const float *dy [[buffer(1)]],
        device const float *A [[buffer(2)]],
        device float *dB [[buffer(3)]],
        constant LoopedLoRABatchParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float red[4];
    uint o = tgid.x, r = tgid.y;
    if (o >= p.outDim || r >= p.rank) return;
    device const float *aRow = A + size_t(r) * p.inDim;
    float acc = 0.0f;
    for (uint b = tid; b < p.batch; b += 128u) {
        device const float *xRow = x + size_t(b) * p.inDim;
        float h = 0.0f;
        for (uint i = 0; i < p.inDim; i++) h += aRow[i] * xRow[i];
        acc += dy[size_t(b) * p.outDim + o] * h;
    }
    float total = looped_tg_sum(acc, red, tid, 4u);
    if (tid == 0u) dB[size_t(o) * p.rank + r] += p.scale * total;
}

// Grid: (inDim,batch,1), TG: (128,1,1)
kernel void eos_mtl_lora_bwd_dx(
        device const float *dy [[buffer(0)]],
        device const float *A [[buffer(1)]],
        device const float *B [[buffer(2)]],
        device float *dx [[buffer(3)]],
        constant LoopedLoRABatchParams &p [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float red[4];
    uint i = tgid.x, b = tgid.y;
    if (i >= p.inDim || b >= p.batch) return;
    float acc = 0.0f;
    for (uint r = tid; r < p.rank; r += 128u) {
        float dh = 0.0f;
        for (uint o = 0; o < p.outDim; o++) dh += dy[size_t(b) * p.outDim + o] * B[size_t(o) * p.rank + r];
        acc += dh * A[size_t(r) * p.inDim + i];
    }
    float total = looped_tg_sum(acc, red, tid, 4u);
    if (tid == 0u) dx[size_t(b) * p.inDim + i] += p.scale * total;
}

struct LoopedAdamWParams {
    uint n; float lr; float beta1; float beta2; float eps;
    float weightDecay; float bc1; float bc2;
};
// Grid: ((n+255)/256,1,1), TG: (256,1,1); in-place decoupled AdamW step.
kernel void eos_mtl_adamw_update(
        device float *param [[buffer(0)]],
        device const float *grad [[buffer(1)]],
        device float *mState [[buffer(2)]],
        device float *vState [[buffer(3)]],
        constant LoopedAdamWParams &p [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    uint i = gid;
    if (i >= p.n) return;
    float g = grad[i];
    float mi = p.beta1 * mState[i] + (1.0f - p.beta1) * g;
    float vi = p.beta2 * vState[i] + (1.0f - p.beta2) * g * g;
    mState[i] = mi;
    vState[i] = vi;
    float mhat = mi / p.bc1;
    float vhat = vi / p.bc2;
    float denom = sqrt(max(vhat, 0.0f)) + p.eps;
    float adapt = (denom > 0.0f) ? mhat / denom : 0.0f;
    param[i] -= p.lr * (adapt + p.weightDecay * param[i]);
}

// Convert FP32 activations [batch, cols] to FP16 for simdgroup_half8x8 GEMM.
kernel void eos_mtl_looped_f32_to_f16(
        device const float *src [[buffer(0)]],
        device half *dst [[buffer(1)]],
        constant uint &n [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = half(src[gid]);
}

struct LoopedQ4GEMMMMAParams {
    uint rows;
    uint cols;
    uint batch;
    uint accum;
    uint hasBias;
};

// Hardware simdgroup_half8x8 Q4 batched GEMM (cols % 64 == 0).
// Q4 layout matches eos_mtl_looped_q4_matvec_add: codes[rows*(cols/2)] low nibble
// first (value = nib - 8, exact in FP16), followed by FP32 scales[rows*(cols/64)].
// Each 64-wide K group applies its exact FP32 scale to the simdgroup partial sum.
// Grid: (ceil(rows/64), ceil(batch/8), 1), TG: (128, 1, 1) (4 simdgroups).
kernel void eos_mtl_looped_q4_gemm_mma(
        device const uchar *weight [[buffer(0)]],
        device const half *xH [[buffer(1)]],
        device float *dst [[buffer(2)]],
        device const float *bias [[buffer(3)]],
        constant LoopedQ4GEMMMMAParams &p [[buffer(4)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    uint bBase = tg.y * 8u;
    if (bBase >= p.batch || p.rows == 0u || p.cols == 0u || (p.cols & 63u) != 0u) return;
    uint validB = min(8u, p.batch - bBase);

    threadgroup half sW[4][16 * 64];
    threadgroup half sX[64 * 8];
    threadgroup float sO[4][128];

    uint bpr = p.cols >> 1;
    uint nGroups = p.cols >> 6;
    device const float *scalesBase = reinterpret_cast<device const float *>(weight + size_t(p.rows) * bpr);

    uint rBase = tg.x * 64u + sg * 16u;
    uint rLocal = lane >> 2;
    uint gLocal = lane & 3u;
    uint gRow0 = min(rBase + rLocal, p.rows - 1u);
    uint gRow1 = min(rBase + 8u + rLocal, p.rows - 1u);
    device const uchar *cRow0 = weight + size_t(gRow0) * bpr;
    device const uchar *cRow1 = weight + size_t(gRow1) * bpr;
    device const half *xb = xH + size_t(bBase) * p.cols;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = 0u; g < nGroups; ++g) {
        // Cooperative load of X[bBase..bBase+7, g*64..g*64+63] transposed into sX[k*8 + b].
        uint bIdx = tid >> 4;
        uint kQ = tid & 15u;
        uint kb = kQ << 2;
        if (bIdx < validB) {
            half4 xv = *reinterpret_cast<device const half4 *>(xb + size_t(bIdx) * p.cols + (g << 6) + kb);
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

        // Unpack 16 Q4 nibbles (8 bytes = uint2) for row0 and row1 into sW[sg].
        uint byteOff = (g << 5) + (gLocal << 3);
        uint2 pk0 = *reinterpret_cast<device const uint2 *>(cRow0 + byteOff);
        uint2 pk1 = *reinterpret_cast<device const uint2 *>(cRow1 + byteOff);
        threadgroup half *d0 = &sW[sg][rLocal * 64u + gLocal * 16u];
        threadgroup half *d1 = &sW[sg][(rLocal + 8u) * 64u + gLocal * 16u];
        for (uint wi = 0u; wi < 2u; ++wi) {
            uint w0 = (wi == 0u) ? pk0.x : pk0.y;
            uint w1 = (wi == 0u) ? pk1.x : pk1.y;
            uint base = wi << 3;
            for (uint j = 0u; j < 8u; ++j) {
                d0[base + j] = half(int((w0 >> (j * 4u)) & 15u) - 8);
                d1[base + j] = half(int((w1 >> (j * 4u)) & 15u) - 8);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 t1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB;
            simdgroup_load(mB, &sX[kk * 8u], 8);
            simdgroup_load(mA0, &sW[sg][kk], 64);
            simdgroup_load(mA1, &sW[sg][8u * 64u + kk], 64);
            simdgroup_multiply_accumulate(t0, mA0, mB, t0);
            simdgroup_multiply_accumulate(t1, mA1, mB, t1);
        }
        simdgroup_store(t0, &sO[sg][0], 8);
        simdgroup_store(t1, &sO[sg][64], 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Map each lane to 4 outputs inside the 16x8 tile (row = i>>3, col = i&7).
        for (uint k = 0u; k < 4u; ++k) {
            uint i = lane + k * 32u;
            uint rOff = i >> 3;
            uint rIdx = min(rBase + rOff, p.rows - 1u);
            acc[k] += sO[sg][i] * scalesBase[size_t(rIdx) * nGroups + g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *oBase = dst + size_t(bBase) * p.rows;
    for (uint k = 0u; k < 4u; ++k) {
        uint i = lane + k * 32u;
        uint rr = rBase + (i >> 3);
        uint bb = i & 7u;
        if (rr < p.rows && bb < validB) {
            float v = acc[k] + ((p.hasBias != 0u) ? bias[rr] : 0.0f);
            size_t off = size_t(bb) * p.rows + rr;
            oBase[off] = (p.accum != 0u) ? (oBase[off] + v) : v;
        }
    }
}
