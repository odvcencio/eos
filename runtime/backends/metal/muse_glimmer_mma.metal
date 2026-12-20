#include <metal_stdlib>
using namespace metal;

#ifndef GM_TILE_B
#define GM_TILE_B 16u
#endif
#define GM_BTILES (GM_TILE_B / 8u)
#define GM_THREADS 128u

inline float gm_ue4m3_fast(uchar s) {
    uint b = uint(s & 0x7fu);
    if (b == 0x7fu) return 0.0f;
    uint e = b >> 3;
    return e == 0u ? float(b) * 0.001953125f
                   : as_type<float>(((e + 120u) << 23) | ((b & 7u) << 20));
}

inline half gm_e2m1(uint n) {
    uint sign = (n & 8u) << 28;
    uint e = (n >> 1) & 3u, m = n & 1u;
    uint bits = e == 0u ? (m * 0x3f000000u) : (((e + 126u) << 23) | (m << 22));
    return half(as_type<float>(bits | sign));
}

inline void gm_init_lut(threadgroup half2* lut, uint tid) {
    uint a = tid, b = tid + 128u;
    lut[a] = half2(gm_e2m1(a & 15u), gm_e2m1(a >> 4));
    lut[b] = half2(gm_e2m1(b & 15u), gm_e2m1(b >> 4));
}

inline void gm_unpack_w16_vec(
    device const uchar* rC,
    device const uchar* rS,
    uint grp,
    threadgroup const half2* sLut,
    threadgroup half* dst)
{
    half sc = half(gm_ue4m3_fast(rS[grp]));
    uint2 pk = *reinterpret_cast<device const uint2*>(rC + (grp << 3));
    threadgroup half2* d = reinterpret_cast<threadgroup half2*>(dst);
    d[0] = sLut[pk.x & 255u] * sc;
    d[1] = sLut[(pk.x >> 8) & 255u] * sc;
    d[2] = sLut[(pk.x >> 16) & 255u] * sc;
    d[3] = sLut[pk.x >> 24] * sc;
    d[4] = sLut[pk.y & 255u] * sc;
    d[5] = sLut[(pk.y >> 8) & 255u] * sc;
    d[6] = sLut[(pk.y >> 16) & 255u] * sc;
    d[7] = sLut[pk.y >> 24] * sc;
}

inline void gm_unpack_w16_scalar(
    device const uchar* w,
    device const uchar* scales,
    uint row, uint rows,
    uint k0, uint cols,
    uint bpr, uint sStride,
    threadgroup const half2* sLut,
    threadgroup half* dst)
{
    if (row >= rows || k0 >= cols) {
        for (uint j = 0u; j < 16u; ++j) dst[j] = 0.0h;
        return;
    }
    half sc = half(gm_ue4m3_fast(scales[ulong(row) * sStride + (k0 >> 4)]));
    device const uchar* rC = w + ulong(row) * bpr;
    for (uint j = 0u; j < 16u; ++j) {
        uint k = k0 + j;
        if (k < cols) {
            half2 pair = sLut[rC[k >> 1]];
            dst[j] = ((k & 1u) ? pair.y : pair.x) * sc;
        } else {
            dst[j] = 0.0h;
        }
    }
}

template <uint ACTIVE_BT>
inline void gm_load_x_vec(
    device const half* xb,
    uint kBase, uint cols, uint validB,
    uint tid,
    threadgroup half* sX)
{
    for (uint q = tid; q < ACTIVE_BT * 8u * 16u; q += GM_THREADS) {
        uint bIdx = q >> 4;
        uint kb = (q & 15u) << 2;
        if (bIdx < validB) {
            half4 xv = *reinterpret_cast<device const half4*>(xb + ulong(bIdx) * cols + kBase + kb);
            sX[(kb + 0u) * GM_TILE_B + bIdx] = xv.x;
            sX[(kb + 1u) * GM_TILE_B + bIdx] = xv.y;
            sX[(kb + 2u) * GM_TILE_B + bIdx] = xv.z;
            sX[(kb + 3u) * GM_TILE_B + bIdx] = xv.w;
        } else {
            sX[(kb + 0u) * GM_TILE_B + bIdx] = 0.0h;
            sX[(kb + 1u) * GM_TILE_B + bIdx] = 0.0h;
            sX[(kb + 2u) * GM_TILE_B + bIdx] = 0.0h;
            sX[(kb + 3u) * GM_TILE_B + bIdx] = 0.0h;
        }
    }
}

inline void gm_load_x_scalar(
    device const half* xb,
    uint kBase, uint cols, uint validB,
    uint tid,
    threadgroup half* sX)
{
    for (uint q = tid; q < 64u * GM_TILE_B; q += GM_THREADS) {
        uint kl = q / GM_TILE_B;
        uint bIdx = q % GM_TILE_B;
        uint k = kBase + kl;
        sX[q] = (k < cols && bIdx < validB) ? xb[ulong(bIdx) * cols + k] : 0.0h;
    }
}

template <uint ACTIVE_BT>
inline void gm_gemm_core_vec(
    device const uchar* w, device const uchar* scales,
    device const half* xb, device float* oBase,
    uint rows, uint cols, uint validB, uint rBase,
    uint tid, uint sg, uint lane,
    threadgroup const half2* sLut,
    threadgroup half (*sW)[16 * 64],
    threadgroup half* sX)
{
    uint rLocal = lane >> 2;
    uint gLocal = lane & 3u;
    uint bpr = cols >> 1;
    uint sStride = cols >> 4;
    uint gRow0 = min(rBase + rLocal, rows - 1u);
    uint gRow1 = min(rBase + 8u + rLocal, rows - 1u);
    device const uchar* rC0 = w + ulong(gRow0) * bpr;
    device const uchar* rS0 = scales + ulong(gRow0) * sStride;
    device const uchar* rC1 = w + ulong(gRow1) * bpr;
    device const uchar* rS1 = scales + ulong(gRow1) * sStride;

    simdgroup_float8x8 acc0[ACTIVE_BT], acc1[ACTIVE_BT];
    for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
        acc0[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint p64 = cols >> 6;
    for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
        gm_load_x_vec<ACTIVE_BT>(xb, kBlk << 6, cols, validB, tid, sX);
        uint grp = (kBlk << 2) + gLocal;
        gm_unpack_w16_vec(rC0, rS0, grp, sLut, &sW[sg][rLocal * 64u + gLocal * 16u]);
        gm_unpack_w16_vec(rC1, rS1, grp, sLut, &sW[sg][(rLocal + 8u) * 64u + gLocal * 16u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1;
            simdgroup_load(mA0, &sW[sg][kk], 64);
            simdgroup_load(mA1, &sW[sg][8u * 64u + kk], 64);
            for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
                simdgroup_half8x8 mB;
                simdgroup_load(mB, &sX[kk * GM_TILE_B + bi * 8u], GM_TILE_B);
                simdgroup_multiply_accumulate(acc0[bi], mA0, mB, acc0[bi]);
                simdgroup_multiply_accumulate(acc1[bi], mA1, mB, acc1[bi]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Alias epilogue staging into sW[sg] (2048 B >= 512 B) to keep TG mem at 11 KiB.
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
        simdgroup_store(acc0[bi], sO, 8);
        simdgroup_store(acc1[bi], sO + 64u, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 128u; i += 32u) {
            uint rr = rBase + (i >> 3);
            uint bb = bi * 8u + (i & 7u);
            if (rr < rows && bb < validB) oBase[ulong(bb) * rows + rr] = sO[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Weights are row-major packed E2M1; one UE4M3 scale per 16 values.
// 4 simdgroups/TG (128 threads), 64 output rows x 16 batch tokens per TG, K-step = 64.
// Threadgroup memory: 1 KiB (sLut) + 8 KiB (sW, reused for sO) + 2 KiB (sX) = 11 KiB.
// grid = (ceil(rows/64), ceil(batch/16), 1), threads = (128, 1, 1).
kernel void glimmer_nvfp4_gemm_mma(
    device const uchar* w [[buffer(0)]], device const uchar* scales [[buffer(1)]],
    device const half* x [[buffer(2)]], device float* y [[buffer(3)]],
    constant uint& rows [[buffer(4)]], constant uint& cols [[buffer(5)]],
    constant uint& batch [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (rows == 0u || cols == 0u || batch == 0u) return;
    uint bBase = tg.y * GM_TILE_B;
    if (bBase >= batch) return;
    uint validB = min(uint(GM_TILE_B), batch - bBase);

    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[64 * GM_TILE_B];
    gm_init_lut(sLut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rBase = tg.x * 64u + sg * 16u;
    device const half* xb = x + ulong(bBase) * cols;
    device float* oBase = y + ulong(bBase) * rows;

    if ((cols & 63u) == 0u) {
        if (validB <= 8u) {
            gm_gemm_core_vec<1u>(w, scales, xb, oBase, rows, cols, validB, rBase, tid, sg, lane, sLut, sW, sX);
        } else {
            gm_gemm_core_vec<GM_BTILES>(w, scales, xb, oBase, rows, cols, validB, rBase, tid, sg, lane, sLut, sW, sX);
        }
        return;
    }

    uint rLocal = lane >> 2;
    uint gLocal = lane & 3u;
    uint bpr = (cols + 1u) >> 1;
    uint sStride = (cols + 15u) >> 4;
    simdgroup_float8x8 acc0[GM_BTILES], acc1[GM_BTILES];
    for (uint bi = 0u; bi < GM_BTILES; ++bi) {
        acc0[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint kBlocks = (cols + 63u) >> 6;
    for (uint kBlk = 0u; kBlk < kBlocks; ++kBlk) {
        uint kBase = kBlk << 6;
        gm_load_x_scalar(xb, kBase, cols, validB, tid, sX);
        uint k0 = kBase + (gLocal << 4);
        gm_unpack_w16_scalar(w, scales, rBase + rLocal, rows, k0, cols, bpr, sStride,
                             sLut, &sW[sg][rLocal * 64u + gLocal * 16u]);
        gm_unpack_w16_scalar(w, scales, rBase + 8u + rLocal, rows, k0, cols, bpr, sStride,
                             sLut, &sW[sg][(rLocal + 8u) * 64u + gLocal * 16u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1;
            simdgroup_load(mA0, &sW[sg][kk], 64);
            simdgroup_load(mA1, &sW[sg][8u * 64u + kk], 64);
            for (uint bi = 0u; bi < GM_BTILES; ++bi) {
                simdgroup_half8x8 mB;
                simdgroup_load(mB, &sX[kk * GM_TILE_B + bi * 8u], GM_TILE_B);
                simdgroup_multiply_accumulate(acc0[bi], mA0, mB, acc0[bi]);
                simdgroup_multiply_accumulate(acc1[bi], mA1, mB, acc1[bi]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    for (uint bi = 0u; bi < GM_BTILES; ++bi) {
        if (bi * 8u >= validB) break;
        simdgroup_store(acc0[bi], sO, 8);
        simdgroup_store(acc1[bi], sO + 64u, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 128u; i += 32u) {
            uint rr = rBase + (i >> 3);
            uint bb = bi * 8u + (i & 7u);
            if (rr < rows && bb < validB) oBase[ulong(bb) * rows + rr] = sO[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint ACTIVE_BT>
inline void gm_gu_core_vec(
    device const uchar* gateW, device const uchar* gateS,
    device const uchar* upW, device const uchar* upS,
    device const half* xb, device float* oBase,
    uint rows, uint cols, uint validB, uint rBase,
    uint tid, uint sg, uint lane,
    threadgroup const half2* sLut,
    threadgroup half (*sW)[16 * 64],
    threadgroup half* sX)
{
    uint rLocal = lane >> 2;
    uint gLocal = lane & 3u;
    uint bpr = cols >> 1;
    uint sStride = cols >> 4;
    uint gRow0 = min(rBase + rLocal, rows - 1u);
    uint gRow1 = min(rBase + 8u + rLocal, rows - 1u);
    device const uchar* gc0 = gateW + ulong(gRow0) * bpr;
    device const uchar* gs0 = gateS + ulong(gRow0) * sStride;
    device const uchar* gc1 = gateW + ulong(gRow1) * bpr;
    device const uchar* gs1 = gateS + ulong(gRow1) * sStride;
    device const uchar* uc0 = upW + ulong(gRow0) * bpr;
    device const uchar* us0 = upS + ulong(gRow0) * sStride;
    device const uchar* uc1 = upW + ulong(gRow1) * bpr;
    device const uchar* us1 = upS + ulong(gRow1) * sStride;

    simdgroup_float8x8 ag0[ACTIVE_BT], ag1[ACTIVE_BT];
    simdgroup_float8x8 au0[ACTIVE_BT], au1[ACTIVE_BT];
    for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
        ag0[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        ag1[bi] = ag0[bi];
        au0[bi] = ag0[bi];
        au1[bi] = ag0[bi];
    }

    uint p64 = cols >> 6;
    for (uint kBlk = 0u; kBlk < p64; ++kBlk) {
        gm_load_x_vec<ACTIVE_BT>(xb, kBlk << 6, cols, validB, tid, sX);
        uint grp = (kBlk << 2) + gLocal;
        gm_unpack_w16_vec(gc0, gs0, grp, sLut, &sW[sg][rLocal * 64u + gLocal * 16u]);
        gm_unpack_w16_vec(gc1, gs1, grp, sLut, &sW[sg][(rLocal + 8u) * 64u + gLocal * 16u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1;
            simdgroup_load(mA0, &sW[sg][kk], 64);
            simdgroup_load(mA1, &sW[sg][8u * 64u + kk], 64);
            for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
                simdgroup_half8x8 mB;
                simdgroup_load(mB, &sX[kk * GM_TILE_B + bi * 8u], GM_TILE_B);
                simdgroup_multiply_accumulate(ag0[bi], mA0, mB, ag0[bi]);
                simdgroup_multiply_accumulate(ag1[bi], mA1, mB, ag1[bi]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        gm_unpack_w16_vec(uc0, us0, grp, sLut, &sW[sg][rLocal * 64u + gLocal * 16u]);
        gm_unpack_w16_vec(uc1, us1, grp, sLut, &sW[sg][(rLocal + 8u) * 64u + gLocal * 16u]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1;
            simdgroup_load(mA0, &sW[sg][kk], 64);
            simdgroup_load(mA1, &sW[sg][8u * 64u + kk], 64);
            for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
                simdgroup_half8x8 mB;
                simdgroup_load(mB, &sX[kk * GM_TILE_B + bi * 8u], GM_TILE_B);
                simdgroup_multiply_accumulate(au0[bi], mA0, mB, au0[bi]);
                simdgroup_multiply_accumulate(au1[bi], mA1, mB, au1[bi]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Alias gO + uO into sW[sg] (2048 B >= 512 B + 512 B) to keep TG mem at 11 KiB.
    threadgroup float* gO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    threadgroup float* uO = gO + 128u;
    for (uint bi = 0u; bi < ACTIVE_BT; ++bi) {
        simdgroup_store(ag0[bi], gO, 8);
        simdgroup_store(ag1[bi], gO + 64u, 8);
        simdgroup_store(au0[bi], uO, 8);
        simdgroup_store(au1[bi], uO + 64u, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 128u; i += 32u) {
            uint row = rBase + (i >> 3);
            uint bb = bi * 8u + (i & 7u);
            if (row < rows && bb < validB) {
                float g = gO[i], u = uO[i];
                oBase[ulong(bb) * rows + row] = (g / (1.0f + exp(-g))) * u;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused projection variant: activations are staged once per K-block and reused by gate and up MMA.
// 4 simdgroups/TG (128 threads), 64 output rows x 16 batch tokens per TG, K-step = 64.
// Threadgroup memory: 1 KiB (sLut) + 8 KiB (shared sW, reused for gO/uO) + 2 KiB (sX) = 11 KiB.
// grid = (ceil(rows/64), ceil(batch/16), 1), threads = (128, 1, 1).
kernel void glimmer_nvfp4_gate_up_swiglu_mma(
    device const uchar* gateW [[buffer(0)]], device const uchar* gateS [[buffer(1)]],
    device const uchar* upW [[buffer(2)]], device const uchar* upS [[buffer(3)]],
    device const half* x [[buffer(4)]], device float* y [[buffer(5)]],
    constant uint& rows [[buffer(6)]], constant uint& cols [[buffer(7)]],
    constant uint& batch [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (rows == 0u || cols == 0u || batch == 0u) return;
    uint bBase = tg.y * GM_TILE_B;
    if (bBase >= batch) return;
    uint validB = min(uint(GM_TILE_B), batch - bBase);

    threadgroup half2 sLut[256];
    threadgroup half sW[4][16 * 64];
    threadgroup half sX[64 * GM_TILE_B];
    gm_init_lut(sLut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rBase = tg.x * 64u + sg * 16u;
    device const half* xb = x + ulong(bBase) * cols;
    device float* oBase = y + ulong(bBase) * rows;

    if ((cols & 63u) == 0u) {
        if (validB <= 8u) {
            gm_gu_core_vec<1u>(gateW, gateS, upW, upS, xb, oBase, rows, cols, validB, rBase, tid, sg, lane, sLut, sW, sX);
        } else {
            gm_gu_core_vec<GM_BTILES>(gateW, gateS, upW, upS, xb, oBase, rows, cols, validB, rBase, tid, sg, lane, sLut, sW, sX);
        }
        return;
    }

    uint rLocal = lane >> 2;
    uint gLocal = lane & 3u;
    uint bpr = (cols + 1u) >> 1;
    uint sStride = (cols + 15u) >> 4;
    simdgroup_float8x8 ag0[GM_BTILES], ag1[GM_BTILES];
    simdgroup_float8x8 au0[GM_BTILES], au1[GM_BTILES];
    for (uint bi = 0u; bi < GM_BTILES; ++bi) {
        ag0[bi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        ag1[bi] = ag0[bi];
        au0[bi] = ag0[bi];
        au1[bi] = ag0[bi];
    }
    uint kBlocks = (cols + 63u) >> 6;
    for (uint kBlk = 0u; kBlk < kBlocks; ++kBlk) {
        uint kBase = kBlk << 6;
        gm_load_x_scalar(xb, kBase, cols, validB, tid, sX);
        uint k0 = kBase + (gLocal << 4);
        gm_unpack_w16_scalar(gateW, gateS, rBase + rLocal, rows, k0, cols, bpr, sStride,
                             sLut, &sW[sg][rLocal * 64u + gLocal * 16u]);
        gm_unpack_w16_scalar(gateW, gateS, rBase + 8u + rLocal, rows, k0, cols, bpr, sStride,
                             sLut, &sW[sg][(rLocal + 8u) * 64u + gLocal * 16u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1;
            simdgroup_load(mA0, &sW[sg][kk], 64);
            simdgroup_load(mA1, &sW[sg][8u * 64u + kk], 64);
            for (uint bi = 0u; bi < GM_BTILES; ++bi) {
                simdgroup_half8x8 mB;
                simdgroup_load(mB, &sX[kk * GM_TILE_B + bi * 8u], GM_TILE_B);
                simdgroup_multiply_accumulate(ag0[bi], mA0, mB, ag0[bi]);
                simdgroup_multiply_accumulate(ag1[bi], mA1, mB, ag1[bi]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        gm_unpack_w16_scalar(upW, upS, rBase + rLocal, rows, k0, cols, bpr, sStride,
                             sLut, &sW[sg][rLocal * 64u + gLocal * 16u]);
        gm_unpack_w16_scalar(upW, upS, rBase + 8u + rLocal, rows, k0, cols, bpr, sStride,
                             sLut, &sW[sg][(rLocal + 8u) * 64u + gLocal * 16u]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1;
            simdgroup_load(mA0, &sW[sg][kk], 64);
            simdgroup_load(mA1, &sW[sg][8u * 64u + kk], 64);
            for (uint bi = 0u; bi < GM_BTILES; ++bi) {
                simdgroup_half8x8 mB;
                simdgroup_load(mB, &sX[kk * GM_TILE_B + bi * 8u], GM_TILE_B);
                simdgroup_multiply_accumulate(au0[bi], mA0, mB, au0[bi]);
                simdgroup_multiply_accumulate(au1[bi], mA1, mB, au1[bi]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* gO = reinterpret_cast<threadgroup float*>(&sW[sg][0]);
    threadgroup float* uO = gO + 128u;
    for (uint bi = 0u; bi < GM_BTILES; ++bi) {
        if (bi * 8u >= validB) break;
        simdgroup_store(ag0[bi], gO, 8);
        simdgroup_store(ag1[bi], gO + 64u, 8);
        simdgroup_store(au0[bi], uO, 8);
        simdgroup_store(au1[bi], uO + 64u, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 128u; i += 32u) {
            uint row = rBase + (i >> 3);
            uint bb = bi * 8u + (i & 7u);
            if (row < rows && bb < validB) {
                float g = gO[i], u = uO[i];
                oBase[ulong(bb) * rows + row] = (g / (1.0f + exp(-g))) * u;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
