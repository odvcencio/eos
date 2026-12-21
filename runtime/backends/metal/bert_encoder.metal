#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

struct BERTParams {
    uint rows;
    uint batch;
    uint tokens;
    uint hidden;
    uint heads;
    uint headDim;
    uint inter;
    uint vocab;
    uint maxPos;
    uint typeVocab;
    float eps;
    float attnScale;
    uint isCLS;
};

struct BERTGemmParams {
    uint M;
    uint N;
    uint K;
    uint hasBias;
    uint fuseGELU;
};

// High-precision FP32 erf approximation (Abramowitz & Stegun 7.1.26, max err < 1.5e-7).
inline float bert_erf(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return s * y;
}

inline float bert_gelu(float x) {
    return 0.5f * x * (1.0f + bert_erf(x * 0.7071067811865475244f));
}

inline float bert_tg_sum(float v, threadgroup float *smem, uint tid) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    v = simd_sum(v);
    if (lane == 0u) {
        smem[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = 0.0f;
    if (sg == 0u) {
        out = (lane < 8u) ? smem[lane] : 0.0f;
        out = simd_sum(out);
        if (lane == 0u) {
            smem[0] = out;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return smem[0];
}

// 1. Fused Embedding lookup (token F32 + pos F32 + type F32) + LayerNorm -> FP16.
// Grid: (rows, 1, 1), Threads: (256, 1, 1).
kernel void eos_bert_embed_ln_fp16(
    device const int *inputIDs [[buffer(0)]],
    device const int *typeIDs [[buffer(1)]],
    device const float *wordEmb [[buffer(2)]],
    device const float *posEmb [[buffer(3)]],
    device const float *typeEmb [[buffer(4)]],
    device const float *lnW [[buffer(5)]],
    device const float *lnB [[buffer(6)]],
    device half *out [[buffer(7)]],
    constant BERTParams &p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.rows) return;
    uint H = p.hidden;
    uint t = row % p.tokens;
    int tok = inputIDs[row];
    int typ = typeIDs[row];
    uint tokBase = uint(tok) * H;
    uint posBase = t * H;
    uint typBase = uint(typ) * H;
    uint outBase = row * H;

    threadgroup float smem[8];
    float localSum = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        float v = wordEmb[tokBase + d] + posEmb[posBase + d] + typeEmb[typBase + d];
        localSum += v;
    }
    float mean = bert_tg_sum(localSum, smem, tid) / float(H);

    float localVar = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        float v = wordEmb[tokBase + d] + posEmb[posBase + d] + typeEmb[typBase + d] - mean;
        localVar += v * v;
    }
    float invStd = rsqrt(bert_tg_sum(localVar, smem, tid) / float(H) + p.eps);

    for (uint d = tid; d < H; d += 256u) {
        float v = wordEmb[tokBase + d] + posEmb[posBase + d] + typeEmb[typBase + d];
        out[outBase + d] = half((v - mean) * invStd * lnW[d] + lnB[d]);
    }
}

// 2. Tiled simdgroup_half8x8 GEMM: C[M,N] = act(A[M,K] @ B[N,K]^T + bias[N])
// Tile: BM=64, BN=64, BK=32, 4 simdgroups (2x2), each SG owns 32x32 (4x4 of 8x8 FP32 acc).
// Grid: ((N + 63)/64, (M + 63)/64, 1), Threads: (128, 1, 1).
kernel void eos_bert_gemm_f16_bias_gelu(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device half *C [[buffer(3)]],
    constant BERTGemmParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint BM = 64u;
    const uint BN = 64u;
    const uint BK = 32u;
    const uint SSTR = 40u; // padded to avoid bank conflicts

    uint blockN = tgid.x * BN;
    uint blockM = tgid.y * BM;
    if (blockM >= p.M || blockN >= p.N) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sgM = (sg >> 1) * 32u; // 0 or 32
    uint sgN = (sg & 1u) * 32u; // 0 or 32

    threadgroup half sA[BM * SSTR];
    threadgroup half sB[BN * SSTR];
    threadgroup float sOut[4u * 64u];

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc[i][j] = simdgroup_float8x8(0.0f);
        }
    }

    uint K = p.K;
    uint M = p.M;
    uint N = p.N;

    for (uint k0 = 0; k0 < K; k0 += BK) {
        // Cooperative load sA[64][32] and sB[64][32] (2048 halfs each -> 4 half4/thread each).
        for (uint idx = tid * 4u; idx < BM * BK; idx += 128u * 4u) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gm = blockM + r;
            uint gk = k0 + c;
            if (gm < M && gk + 3u < K) {
                *reinterpret_cast<threadgroup half4 *>(&sA[r * SSTR + c]) = *reinterpret_cast<device const half4 *>(A + gm * K + gk);
            } else {
                for (uint u = 0; u < 4u; ++u) {
                    sA[r * SSTR + c + u] = (gm < M && gk + u < K) ? A[gm * K + gk + u] : half(0.0f);
                }
            }
            uint gn = blockN + r;
            if (gn < N && gk + 3u < K) {
                *reinterpret_cast<threadgroup half4 *>(&sB[r * SSTR + c]) = *reinterpret_cast<device const half4 *>(B + gn * K + gk);
            } else {
                for (uint u = 0; u < 4u; ++u) {
                    sB[r * SSTR + c + u] = (gn < N && gk + u < K) ? B[gn * K + gk + u] : half(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 aFrag[4];
            simdgroup_half8x8 bFrag[4];
            simdgroup_load(aFrag[0], &sA[(sgM + 0u) * SSTR + kk], SSTR);
            simdgroup_load(aFrag[1], &sA[(sgM + 8u) * SSTR + kk], SSTR);
            simdgroup_load(aFrag[2], &sA[(sgM + 16u) * SSTR + kk], SSTR);
            simdgroup_load(aFrag[3], &sA[(sgM + 24u) * SSTR + kk], SSTR);
            simdgroup_load(bFrag[0], &sB[(sgN + 0u) * SSTR + kk], SSTR, ulong2(0, 0), true);
            simdgroup_load(bFrag[1], &sB[(sgN + 8u) * SSTR + kk], SSTR, ulong2(0, 0), true);
            simdgroup_load(bFrag[2], &sB[(sgN + 16u) * SSTR + kk], SSTR, ulong2(0, 0), true);
            simdgroup_load(bFrag[3], &sB[(sgN + 24u) * SSTR + kk], SSTR, ulong2(0, 0), true);
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], aFrag[i], bFrag[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *myOut = &sOut[sg * 64u];
    for (uint i = 0; i < 4u; ++i) {
        uint tileM = blockM + sgM + i * 8u;
        if (tileM >= M) break;
        for (uint j = 0; j < 4u; ++j) {
            uint tileN = blockN + sgN + j * 8u;
            if (tileN >= N) break;
            simdgroup_store(acc[i][j], myOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                uint rr = e >> 3;
                uint cc = e & 7u;
                uint gm = tileM + rr;
                uint gn = tileN + cc;
                if (gm < M && gn < N) {
                    float v = myOut[e];
                    if (p.hasBias) {
                        v += bias[gn];
                    }
                    if (p.fuseGELU) {
                        v = bert_gelu(v);
                    }
                    C[gm * N + gn] = half(v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 3. Tiled FP16 FlashAttention-2 bidirectional masked self-attention reading QKV directly from [rows, 3*H].
// Supports headDim multiple of 8, headDim <= 128.
// Tile: BQ=16, BK=32, 4 simdgroups (128 threads).
// Grid: (heads, (tokens + 15)/16, batch), Threads: (128, 1, 1).
kernel void eos_bert_fa2_bidir_fp16(
    device const half *qkv [[buffer(0)]],
    device const int *mask [[buffer(1)]],
    device half *ctx [[buffer(2)]],
    constant BERTParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint BQ = 16u;
    const uint BK = 32u;

    uint head = tgid.x;
    uint qBlock = tgid.y;
    uint b = tgid.z;
    if (head >= p.heads || b >= p.batch) return;

    uint T = p.tokens;
    uint H = p.hidden;
    uint hd = p.headDim;
    uint qStart = qBlock * BQ;
    if (qStart >= T) return;
    uint qLen = min(BQ, T - qStart);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint qkvStride = 3u * H;
    uint headOff = head * hd;
    uint batchRowBase = b * T;

    // Total TG mem for hd <= 128: sQ(4KB) + sKV(8KB) + sS(2KB) + sP(1KB) + sO(8KB) = 23KB (< 32KB).
    threadgroup half sQ[BQ * 128u];
    threadgroup half sKV[BK * 128u];
    threadgroup float sS[BQ * BK];
    threadgroup half sP[BQ * BK];
    threadgroup float sO[BQ * 128u];
    threadgroup float sM[BQ];
    threadgroup float sL[BQ];
    threadgroup float sAlpha[BQ];
    threadgroup int sMask[BK];

    // Load Q[BQ, hd] into sQ and initialize sO, sM, sL with half4/float4.
    for (uint idx = tid * 4u; idx < BQ * hd; idx += 128u * 4u) {
        uint r = idx / hd;
        uint d = idx % hd;
        if (r < qLen) {
            *reinterpret_cast<threadgroup half4 *>(&sQ[idx]) = *reinterpret_cast<device const half4 *>(qkv + (batchRowBase + qStart + r) * qkvStride + headOff + d);
        } else {
            *reinterpret_cast<threadgroup half4 *>(&sQ[idx]) = half4(0.0f);
        }
        *reinterpret_cast<threadgroup float4 *>(&sO[idx]) = float4(0.0f);
    }
    if (tid < BQ) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint dTiles = hd >> 3;
    float scale = p.attnScale;

    for (uint kStart = 0; kStart < T; kStart += BK) {
        uint kLen = min(BK, T - kStart);
        if (tid < BK) {
            sMask[tid] = (tid < kLen) ? mask[batchRowBase + kStart + tid] : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool anyValid = false;
        for (uint u = 0; u < kLen; ++u) {
            if (sMask[u] != 0) {
                anyValid = true;
                break;
            }
        }
        if (!anyValid) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // Load K[BK, hd] into sKV with half4.
        for (uint idx = tid * 4u; idx < BK * hd; idx += 128u * 4u) {
            uint r = idx / hd;
            uint d = idx % hd;
            if (r < kLen && sMask[r] != 0) {
                *reinterpret_cast<threadgroup half4 *>(&sKV[idx]) = *reinterpret_cast<device const half4 *>(qkv + (batchRowBase + kStart + r) * qkvStride + H + headOff + d);
            } else {
                *reinterpret_cast<threadgroup half4 *>(&sKV[idx]) = half4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute S = Q @ K^T: 16x32 = 2x4 = 8 tiles across 4 simdgroups (2 tiles per SG).
        for (uint tile = sg; tile < 8u; tile += 4u) {
            uint tm = (tile >> 2) * 8u;   // 0 or 8
            uint tn = (tile & 3u) * 8u;   // 0, 8, 16, 24
            simdgroup_float8x8 sAcc = simdgroup_float8x8(0.0f);
            for (uint dk = 0; dk < hd; dk += 8u) {
                simdgroup_half8x8 qf, kf;
                simdgroup_load(qf, &sQ[tm * hd + dk], hd);
                simdgroup_load(kf, &sKV[tn * hd + dk], hd, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sAcc, qf, kf, sAcc);
            }
            simdgroup_store(sAcc, &sS[tm * BK + tn], BK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax per row (4 simdgroups x 4 rows = 16 rows; 32 lanes = 32 cols).
        for (uint r = sg; r < BQ; r += 4u) {
            float sc = (lane < kLen && sMask[lane] != 0) ? (sS[r * BK + lane] * scale) : -INFINITY;
            float rowMax = simd_max(sc);
            float mOld = sM[r];
            float mNew = fmax(mOld, rowMax);
            float alpha = (mOld == -INFINITY) ? 0.0f : exp(mOld - mNew);
            float pVal = (lane < kLen && sMask[lane] != 0 && mNew != -INFINITY) ? exp(sc - mNew) : 0.0f;
            float pSum = simd_sum(pVal);
            sP[r * BK + lane] = half(pVal);
            if (lane == 0u) {
                sAlpha[r] = alpha;
                sM[r] = mNew;
                sL[r] = sL[r] * alpha + pSum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale sO by alpha and load V[BK, hd] into sKV with float4/half4.
        for (uint idx = tid * 4u; idx < BQ * hd; idx += 128u * 4u) {
            uint r = idx / hd;
            float a = sAlpha[r];
            *reinterpret_cast<threadgroup float4 *>(&sO[idx]) *= a;
        }
        for (uint idx = tid * 4u; idx < BK * hd; idx += 128u * 4u) {
            uint r = idx / hd;
            uint d = idx % hd;
            if (r < kLen && sMask[r] != 0) {
                *reinterpret_cast<threadgroup half4 *>(&sKV[idx]) = *reinterpret_cast<device const half4 *>(qkv + (batchRowBase + kStart + r) * qkvStride + 2u * H + headOff + d);
            } else {
                *reinterpret_cast<threadgroup half4 *>(&sKV[idx]) = half4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Accumulate O += P @ V: 2 * dTiles tiles distributed across 4 simdgroups.
        uint totalOTiles = 2u * dTiles;
        for (uint tile = sg; tile < totalOTiles; tile += 4u) {
            uint tm = (tile / dTiles) * 8u;
            uint td = (tile % dTiles) * 8u;
            simdgroup_float8x8 oAcc;
            simdgroup_load(oAcc, &sO[tm * hd + td], hd);
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 pf, vf;
                simdgroup_load(pf, &sP[tm * BK + kk], BK);
                simdgroup_load(vf, &sKV[kk * hd + td], hd);
                simdgroup_multiply_accumulate(oAcc, pf, vf, oAcc);
            }
            simdgroup_store(oAcc, &sO[tm * hd + td], hd);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write normalized context back to ctx[row, headOff + d].
    for (uint idx = tid; idx < qLen * hd; idx += 128u) {
        uint r = idx / hd;
        uint d = idx % hd;
        float invL = (sL[r] > 0.0f) ? (1.0f / sL[r]) : 0.0f;
        ctx[(batchRowBase + qStart + r) * H + headOff + d] = half(sO[idx] * invL);
    }
}

// 4. Fused bias + residual + LayerNorm -> FP16.
// Grid: (rows, 1, 1), Threads: (256, 1, 1).
kernel void eos_bert_bias_res_ln_fp16(
    device const half *proj [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device const half *residual [[buffer(2)]],
    device const float *lnW [[buffer(3)]],
    device const float *lnB [[buffer(4)]],
    device half *out [[buffer(5)]],
    constant BERTParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.rows) return;
    uint H = p.hidden;
    uint base = row * H;

    threadgroup float smem[8];
    float localSum = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        float v = float(proj[base + d]) + bias[d] + float(residual[base + d]);
        localSum += v;
    }
    float mean = bert_tg_sum(localSum, smem, tid) / float(H);

    float localVar = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        float v = float(proj[base + d]) + bias[d] + float(residual[base + d]) - mean;
        localVar += v * v;
    }
    float invStd = rsqrt(bert_tg_sum(localVar, smem, tid) / float(H) + p.eps);

    for (uint d = tid; d < H; d += 256u) {
        float v = float(proj[base + d]) + bias[d] + float(residual[base + d]);
        out[base + d] = half((v - mean) * invStd * lnW[d] + lnB[d]);
    }
}

// 5. Fused CLS / masked-mean pooling + L2 normalization -> FP32.
// Grid: (batch, 1, 1), Threads: (256, 1, 1).
kernel void eos_bert_pool_l2_fp16(
    device const half *hiddenStates [[buffer(0)]],
    device const int *mask [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant BERTParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint b [[threadgroup_position_in_grid]]
) {
    if (b >= p.batch) return;
    uint H = p.hidden;
    uint T = p.tokens;
    uint maskBase = b * T;
    uint outBase = b * H;

    threadgroup float smem[8];
    threadgroup uint sCount;
    if (tid == 0u) {
        uint cnt = 0u;
        if (p.isCLS) {
            cnt = (T > 0u) ? 1u : 0u;
        } else {
            for (uint t = 0u; t < T; ++t) {
                if (mask[maskBase + t] != 0) {
                    cnt++;
                }
            }
        }
        sCount = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = sCount;
    if (cnt == 0u) {
        for (uint d = tid; d < H; d += 256u) {
            out[outBase + d] = 0.0f;
        }
        return;
    }

    float invCnt = 1.0f / float(cnt);
    float localNorm2 = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        float acc = 0.0f;
        if (p.isCLS) {
            acc = float(hiddenStates[maskBase * H + d]);
        } else {
            for (uint t = 0u; t < T; ++t) {
                if (mask[maskBase + t] != 0) {
                    acc += float(hiddenStates[(maskBase + t) * H + d]);
                }
            }
            acc *= invCnt;
        }
        out[outBase + d] = acc;
        localNorm2 += acc * acc;
    }
    float norm2 = bert_tg_sum(localNorm2, smem, tid);
    if (norm2 == 0.0f) {
        return;
    }
    float invNorm = rsqrt(norm2);
    for (uint d = tid; d < H; d += 256u) {
        out[outBase + d] *= invNorm;
    }
}
