#include <metal_stdlib>
using namespace metal;

inline float gm_ue4m3_fast(uchar s) {
    uint e = uint(s) >> 3;
    return e == 0u ? float(s & 7u) * 0.001953125f
                   : as_type<float>(((e + 120u) << 23) | (uint(s & 7u) << 20));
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

// Weights are row-major packed E2M1; one UE4M3 scale per 16 values.
kernel void glimmer_nvfp4_gemm_mma(
    device const uchar* w [[buffer(0)]], device const uchar* scales [[buffer(1)]],
    device const half* x [[buffer(2)]], device float* y [[buffer(3)]],
    constant uint& rows [[buffer(4)]], constant uint& cols [[buffer(5)]],
    constant uint& batch [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half2 sLut[256];
    threadgroup half aTile[4][16 * 64];
    threadgroup half bTile[64 * 8];
    threadgroup float outTile[4][128];
    gm_init_lut(sLut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row0 = tg.x * 64u + sg * 16u, batch0 = tg.y * 8u;
    uint r = lane >> 2, g = lane & 3u;
    uint kBlocks = (cols + 63u) / 64u;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (uint kb = 0; kb < kBlocks; ++kb) {
        for (uint q = tid; q < 64u * 8u; q += 128u) {
            uint k = kb * 64u + q / 8u, b = batch0 + q % 8u;
            bTile[q] = (k < cols && b < batch) ? x[ulong(b) * cols + k] : half(0.0f);
        }
        for (uint rr = 0; rr < 16u; ++rr) for (uint kk = g; kk < 64u; kk += 4u) {
            uint row = row0 + rr, k = kb * 64u + kk;
            half v = 0.0h;
            if (row < rows && k < cols) {
                uchar packed = w[ulong(row) * ((cols + 1u) / 2u) + k / 2u];
                half2 pair = sLut[packed];
                uint sb = k / 16u;
                v = (k & 1u) ? pair.y : pair.x;
                v *= half(gm_ue4m3_fast(scales[ulong(row) * ((cols + 15u) / 16u) + sb]));
            }
            aTile[sg][rr * 64u + kk] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &aTile[sg][kk], 64);
            simdgroup_load(mb, &bTile[kk * 8u], 8);
            simdgroup_multiply_accumulate(acc0, ma, mb, acc0);
            simdgroup_load(ma, &aTile[sg][8u * 64u + kk], 64);
            simdgroup_multiply_accumulate(acc1, ma, mb, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc0, &outTile[sg][0], 8); simdgroup_store(acc1, &outTile[sg][64], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 128u; i += 32u) {
        uint rr = row0 + (i >> 3), b = batch0 + (i & 7u);
        if (rr < rows && b < batch) y[ulong(b) * rows + rr] = outTile[sg][i];
    }
}

// Fused projection variant: activations are staged once, then consumed by gate and up MMA.
kernel void glimmer_nvfp4_gate_up_swiglu_mma(
    device const uchar* gateW [[buffer(0)]], device const uchar* gateS [[buffer(1)]],
    device const uchar* upW [[buffer(2)]], device const uchar* upS [[buffer(3)]],
    device const half* x [[buffer(4)]], device float* y [[buffer(5)]],
    constant uint& rows [[buffer(6)]], constant uint& cols [[buffer(7)]],
    constant uint& batch [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half2 sLut[256];
    threadgroup half xTile[64 * 8], gTile[16 * 64], uTile[16 * 64];
    gm_init_lut(sLut, tid);
    uint batch0 = tg.y * 8u, row0 = tg.x * 64u + sg * 16u;
    for (uint q = tid; q < 512u; q += 128u) {
        uint k = q / 8u, b = batch0 + q % 8u;
        xTile[q] = (k < cols && b < batch) ? x[ulong(b) * cols + k] : 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint laneRow = lane >> 2, laneGroup = lane & 3u;
    simdgroup_float8x8 ag0 = make_filled_simdgroup_matrix<float,8,8>(0.0f), ag1 = ag0;
    simdgroup_float8x8 au0 = ag0, au1 = ag0;
    for (uint kb = 0; kb < (cols + 63u) / 64u; ++kb) {
        for (uint rr = 0; rr < 16u; ++rr) for (uint kk = laneGroup; kk < 64u; kk += 4u) {
            uint row = row0 + rr, k = kb * 64u + kk;
            half gv = 0.0h, uv = 0.0h;
            if (row < rows && k < cols) {
                uint byte = ulong(row) * ((cols + 1u) / 2u) + k / 2u;
                half2 gp = sLut[gateW[byte]], up = sLut[upW[byte]];
                uint gs = ulong(row) * ((cols + 15u) / 16u) + k / 16u;
                half scaleG = half(gm_ue4m3_fast(gateS[gs])), scaleU = half(gm_ue4m3_fast(upS[gs]));
                gv = ((k & 1u) ? gp.y : gp.x) * scaleG;
                uv = ((k & 1u) ? up.y : up.x) * scaleU;
            }
            gTile[rr * 64u + kk] = gv; uTile[rr * 64u + kk] = uv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(mb, &xTile[kk * 8u], 8);
            simdgroup_load(ma, &gTile[kk], 64); simdgroup_multiply_accumulate(ag0, ma, mb, ag0);
            simdgroup_load(ma, &uTile[kk], 64); simdgroup_multiply_accumulate(au0, ma, mb, au0);
            simdgroup_load(ma, &gTile[8u * 64u + kk], 64); simdgroup_multiply_accumulate(ag1, ma, mb, ag1);
            simdgroup_load(ma, &uTile[8u * 64u + kk], 64); simdgroup_multiply_accumulate(au1, ma, mb, au1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float gOut[4][128], uOut[4][128];
    simdgroup_store(ag0, &gOut[sg][0], 8); simdgroup_store(ag1, &gOut[sg][64], 8);
    simdgroup_store(au0, &uOut[sg][0], 8); simdgroup_store(au1, &uOut[sg][64], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 128u; i += 32u) {
        uint row = row0 + (i >> 3), b = batch0 + (i & 7u);
        if (row < rows && b < batch) {
            float g = gOut[sg][i], u = uOut[sg][i];
            y[ulong(b) * rows + row] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

