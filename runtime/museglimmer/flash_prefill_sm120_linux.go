//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"runtime"
	"unsafe"
)

// flashPrefillSM120CUDASource implements tiled FlashAttention-2 prefill kernels
// for Blackwell SM 12.0 (headDim=128, GQA with fused sigmoid output gate).
//
// Each CTA uses 128 threads (4 warps), tiles K/V in blocks of Bk=32 into SMEM,
// and shares each loaded K/V block across up to 4 GQA query heads (1 head/warp)
// x 4 query tokens (in registers) = 16x global KV traffic reduction compared to
// the 1-warp-per-(qHead, token) baseline kernels.
//
// Softmax scores are kept one-key-per-lane in registers (zero score SMEM!),
// cutting SFU __expf calls by 32x per tile and broadcasting P via __shfl_sync.
const flashPrefillSM120CUDASource = `
#define FA2_BK 32
#define FA2_BT 4

__device__ __forceinline__ float fa2_f16_to_f32(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ float4 fa2_half4_to_f4(uint2 h) {
    float4 out;
    out.x = fa2_f16_to_f32((unsigned short)(h.x & 0xffffu));
    out.y = fa2_f16_to_f32((unsigned short)(h.x >> 16));
    out.z = fa2_f16_to_f32((unsigned short)(h.y & 0xffffu));
    out.w = fa2_f16_to_f32((unsigned short)(h.y >> 16));
    return out;
}

__device__ __forceinline__ float4 fa2_q4_unpack4(unsigned short pk, unsigned short scH) {
    float sc = fa2_f16_to_f32(scH);
    float4 o;
    o.x = ((float)(pk & 0x0fu) - 8.0f) * sc;
    o.y = ((float)((pk >> 4) & 0x0fu) - 8.0f) * sc;
    o.z = ((float)((pk >> 8) & 0x0fu) - 8.0f) * sc;
    o.w = ((float)((pk >> 12) & 0x0fu) - 8.0f) * sc;
    return o;
}

__device__ __forceinline__ float fa2_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Tiled FlashAttention-2 prefill for FP16 sliding/full KV cache (headDim == 128).
// Grid: (nKV * ((gqa + 3) / 4), (B + 3) / 4), Block: 128 (4 warps).
extern "C" __global__ __launch_bounds__(128, 4) void eos_glimmer_fa2_prefill_f16(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    float* __restrict__ out,
    int nQ,
    int nKV,
    int headDim,
    int B,
    int basePos,
    int maxSlots,
    int isSliding,
    int slidingWindow,
    int windowRows,
    float attnScale
) {
    __shared__ uint2 sK[FA2_BK][32];
    __shared__ uint2 sV[FA2_BK][32];

    int gqa = nQ / nKV;
    int qGroups = (gqa + 3) >> 2;
    int kvh = blockIdx.x / qGroups;
    int qGrp = blockIdx.x - kvh * qGroups;
    int bBase = blockIdx.y * FA2_BT;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qhLocal = (qGrp << 2) + warp;
    int qh = kvh * gqa + qhLocal;
    bool qhActive = (qhLocal < gqa);

    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int kvDimU2 = kvDim >> 2; // uint2 elements per slot row
    int kvOffU2 = (kvh * headDim) >> 2;
    int dBase = lane << 2;

    int cap = isSliding ? slidingWindow : maxSlots;
    int stride = isSliding ? windowRows : maxSlots;

    float4 qv[FA2_BT];
    float m[FA2_BT], l[FA2_BT];
    float a0[FA2_BT], a1[FA2_BT], a2[FA2_BT], a3[FA2_BT];
    int sPos[FA2_BT], ePos[FA2_BT];
    bool rActive[FA2_BT];

    int minStart = 0x7fffffff;
    int maxEnd = 0;

    #pragma unroll
    for (int r = 0; r < FA2_BT; ++r) {
        int b = bBase + r;
        bool valid = (b < B);
        rActive[r] = valid && qhActive;
        m[r] = -1e30f;
        l[r] = 0.0f;
        a0[r] = 0.0f; a1[r] = 0.0f; a2[r] = 0.0f; a3[r] = 0.0f;
        if (valid) {
            int seqLen = basePos + b + 1;
            int sp = (seqLen > cap) ? (seqLen - cap) : 0;
            sPos[r] = sp;
            ePos[r] = seqLen;
            if (sp < minStart) minStart = sp;
            if (seqLen > maxEnd) maxEnd = seqLen;
            if (qhActive) {
                size_t qOff = (size_t)b * qDim + qh * headDim + dBase;
                float4 tmp = *reinterpret_cast<const float4*>(q + qOff);
                tmp.x *= attnScale; tmp.y *= attnScale; tmp.z *= attnScale; tmp.w *= attnScale;
                qv[r] = tmp;
            }
        } else {
            sPos[r] = 0;
            ePos[r] = 0;
            qv[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    if (minStart >= maxEnd) return;

    const uint2* kCacheU2 = reinterpret_cast<const uint2*>(kCache);
    const uint2* vCacheU2 = reinterpret_cast<const uint2*>(vCache);

    for (int posStart = minStart; posStart < maxEnd; posStart += FA2_BK) {
        int tileLen = maxEnd - posStart;
        if (tileLen > FA2_BK) tileLen = FA2_BK;

        // Cooperative SMEM load: 4 warps x 8 rows = 32 rows, 32 lanes = 128 halfs/row.
        for (int row = warp; row < tileLen; row += 4) {
            int slot = posStart + row;
            if (slot >= stride) slot %= stride;
            size_t base = (size_t)slot * kvDimU2 + kvOffU2 + lane;
            sK[row][lane] = __ldg(kCacheU2 + base);
            sV[row][lane] = __ldg(vCacheU2 + base);
        }
        __syncthreads();

        if (qhActive) {
            int tStart[FA2_BT], tEnd[FA2_BT];
            float tileMax[FA2_BT];
            float mySc[FA2_BT];
            float pReg[FA2_BT];
            bool allFull = true;
            #pragma unroll
            for (int r = 0; r < FA2_BT; ++r) {
                tileMax[r] = -1e30f;
                mySc[r] = -1e30f;
                pReg[r] = 0.0f;
                if (rActive[r]) {
                    int ts = sPos[r] - posStart;
                    if (ts < 0) ts = 0;
                    int te = ePos[r] - posStart;
                    if (te > tileLen) te = tileLen;
                    tStart[r] = ts;
                    tEnd[r] = te;
                    if (ts != 0 || te != tileLen) allFull = false;
                } else {
                    tStart[r] = 0;
                    tEnd[r] = 0;
                    allFull = false;
                }
            }

            if (allFull) {
                #pragma unroll 4
                for (int t = 0; t < tileLen; ++t) {
                    float4 kf = fa2_half4_to_f4(sK[t][lane]);
                    #pragma unroll
                    for (int r = 0; r < FA2_BT; ++r) {
                        float dot = qv[r].x * kf.x + qv[r].y * kf.y + qv[r].z * kf.z + qv[r].w * kf.w;
                        float sc = fa2_warp_sum_f32(dot);
                        if (lane == t) mySc[r] = sc;
                        if (sc > tileMax[r]) tileMax[r] = sc;
                    }
                }
                #pragma unroll
                for (int r = 0; r < FA2_BT; ++r) {
                    float newM = (tileMax[r] > m[r]) ? tileMax[r] : m[r];
                    float alpha = (l[r] > 0.0f) ? __expf(m[r] - newM) : 0.0f;
                    float pr = (lane < tileLen) ? __expf(mySc[r] - newM) : 0.0f;
                    float tileL = fa2_warp_sum_f32(pr);
                    l[r] = l[r] * alpha + tileL;
                    a0[r] *= alpha; a1[r] *= alpha; a2[r] *= alpha; a3[r] *= alpha;
                    m[r] = newM;
                    pReg[r] = pr;
                }
                #pragma unroll 4
                for (int t = 0; t < tileLen; ++t) {
                    float4 vf = fa2_half4_to_f4(sV[t][lane]);
                    #pragma unroll
                    for (int r = 0; r < FA2_BT; ++r) {
                        float p = __shfl_sync(0xffffffffu, pReg[r], t);
                        a0[r] = fmaf(p, vf.x, a0[r]);
                        a1[r] = fmaf(p, vf.y, a1[r]);
                        a2[r] = fmaf(p, vf.z, a2[r]);
                        a3[r] = fmaf(p, vf.w, a3[r]);
                    }
                }
            } else {
                for (int t = 0; t < tileLen; ++t) {
                    float4 kf = fa2_half4_to_f4(sK[t][lane]);
                    #pragma unroll
                    for (int r = 0; r < FA2_BT; ++r) {
                        if (t >= tStart[r] && t < tEnd[r]) {
                            float dot = qv[r].x * kf.x + qv[r].y * kf.y + qv[r].z * kf.z + qv[r].w * kf.w;
                            float sc = fa2_warp_sum_f32(dot);
                            if (lane == t) mySc[r] = sc;
                            if (sc > tileMax[r]) tileMax[r] = sc;
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < FA2_BT; ++r) {
                    if (tStart[r] < tEnd[r]) {
                        float newM = (tileMax[r] > m[r]) ? tileMax[r] : m[r];
                        float alpha = (l[r] > 0.0f) ? __expf(m[r] - newM) : 0.0f;
                        float pr = (lane >= tStart[r] && lane < tEnd[r]) ? __expf(mySc[r] - newM) : 0.0f;
                        float tileL = fa2_warp_sum_f32(pr);
                        l[r] = l[r] * alpha + tileL;
                        a0[r] *= alpha; a1[r] *= alpha; a2[r] *= alpha; a3[r] *= alpha;
                        m[r] = newM;
                        pReg[r] = pr;
                    }
                }
                for (int t = 0; t < tileLen; ++t) {
                    float4 vf = fa2_half4_to_f4(sV[t][lane]);
                    #pragma unroll
                    for (int r = 0; r < FA2_BT; ++r) {
                        if (t >= tStart[r] && t < tEnd[r]) {
                            float p = __shfl_sync(0xffffffffu, pReg[r], t);
                            a0[r] = fmaf(p, vf.x, a0[r]);
                            a1[r] = fmaf(p, vf.y, a1[r]);
                            a2[r] = fmaf(p, vf.z, a2[r]);
                            a3[r] = fmaf(p, vf.w, a3[r]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (qhActive) {
        #pragma unroll
        for (int r = 0; r < FA2_BT; ++r) {
            if (rActive[r]) {
                int b = bBase + r;
                size_t qOff = (size_t)b * qDim + qh * headDim + dBase;
                float invL = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;
                float4 gv = *reinterpret_cast<const float4*>(gate + qOff);
                float4 res;
                res.x = (a0[r] * invL) / (1.0f + __expf(-gv.x));
                res.y = (a1[r] * invL) / (1.0f + __expf(-gv.y));
                res.z = (a2[r] * invL) / (1.0f + __expf(-gv.z));
                res.w = (a3[r] * invL) / (1.0f + __expf(-gv.w));
                *reinterpret_cast<float4*>(out + qOff) = res;
            }
        }
    }
}

// Tiled FlashAttention-2 prefill for Q4 full KV cache (headDim == 128).
// Unpacks Q4 once per tile into SMEM float4 so all 4 warps x 4 tokens reuse it.
// Grid: (nKV * ((gqa + 3) / 4), (B + 3) / 4), Block: 128 (4 warps).
extern "C" __global__ __launch_bounds__(128, 2) void eos_glimmer_fa2_prefill_q4(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned char* __restrict__ kCodes,
    const unsigned short* __restrict__ kScales,
    const unsigned char* __restrict__ vCodes,
    const unsigned short* __restrict__ vScales,
    float* __restrict__ out,
    int nQ,
    int nKV,
    int headDim,
    int B,
    int basePos,
    int maxSlots,
    float attnScale
) {
    __shared__ float4 sK[FA2_BK][32];
    __shared__ float4 sV[FA2_BK][32];

    int gqa = nQ / nKV;
    int qGroups = (gqa + 3) >> 2;
    int kvh = blockIdx.x / qGroups;
    int qGrp = blockIdx.x - kvh * qGroups;
    int bBase = blockIdx.y * FA2_BT;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qhLocal = (qGrp << 2) + warp;
    int qh = kvh * gqa + qhLocal;
    bool qhActive = (qhLocal < gqa);

    int qDim = nQ * headDim;
    int dBase = lane << 2;
    int grp = lane >> 2;
    int codeStride = nKV * 64;
    int scaleStride = nKV * 8;
    int kcOff = kvh * 64 + (lane << 1);
    int ksOff = kvh * 8 + grp;

    float4 qv[FA2_BT];
    float m[FA2_BT], l[FA2_BT];
    float a0[FA2_BT], a1[FA2_BT], a2[FA2_BT], a3[FA2_BT];
    int sPos[FA2_BT], ePos[FA2_BT];
    bool rActive[FA2_BT];

    int minStart = 0x7fffffff;
    int maxEnd = 0;

    #pragma unroll
    for (int r = 0; r < FA2_BT; ++r) {
        int b = bBase + r;
        bool valid = (b < B);
        rActive[r] = valid && qhActive;
        m[r] = -1e30f;
        l[r] = 0.0f;
        a0[r] = 0.0f; a1[r] = 0.0f; a2[r] = 0.0f; a3[r] = 0.0f;
        if (valid) {
            int seqLen = basePos + b + 1;
            int sp = (seqLen > maxSlots) ? (seqLen - maxSlots) : 0;
            sPos[r] = sp;
            ePos[r] = seqLen;
            if (sp < minStart) minStart = sp;
            if (seqLen > maxEnd) maxEnd = seqLen;
            if (qhActive) {
                size_t qOff = (size_t)b * qDim + qh * headDim + dBase;
                float4 tmp = *reinterpret_cast<const float4*>(q + qOff);
                tmp.x *= attnScale; tmp.y *= attnScale; tmp.z *= attnScale; tmp.w *= attnScale;
                qv[r] = tmp;
            }
        } else {
            sPos[r] = 0;
            ePos[r] = 0;
            qv[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    if (minStart >= maxEnd) return;

    for (int posStart = minStart; posStart < maxEnd; posStart += FA2_BK) {
        int tileLen = maxEnd - posStart;
        if (tileLen > FA2_BK) tileLen = FA2_BK;

        // Cooperative Q4 load + unpack into float4 SMEM (once per 16 queries).
        for (int row = warp; row < tileLen; row += 4) {
            int slot = posStart + row;
            if (slot >= maxSlots) slot %= maxSlots;
            size_t cb = (size_t)slot * codeStride + kcOff;
            size_t sb = (size_t)slot * scaleStride + ksOff;
            unsigned short pkK = __ldg(reinterpret_cast<const unsigned short*>(kCodes + cb));
            unsigned short sk = __ldg(kScales + sb);
            sK[row][lane] = fa2_q4_unpack4(pkK, sk);
            unsigned short pkV = __ldg(reinterpret_cast<const unsigned short*>(vCodes + cb));
            unsigned short sv = __ldg(vScales + sb);
            sV[row][lane] = fa2_q4_unpack4(pkV, sv);
        }
        __syncthreads();

        if (qhActive) {
            int tStart[FA2_BT], tEnd[FA2_BT];
            float tileMax[FA2_BT];
            float mySc[FA2_BT];
            float pReg[FA2_BT];
            bool allFull = true;
            #pragma unroll
            for (int r = 0; r < FA2_BT; ++r) {
                tileMax[r] = -1e30f;
                mySc[r] = -1e30f;
                pReg[r] = 0.0f;
                if (rActive[r]) {
                    int ts = sPos[r] - posStart;
                    if (ts < 0) ts = 0;
                    int te = ePos[r] - posStart;
                    if (te > tileLen) te = tileLen;
                    tStart[r] = ts;
                    tEnd[r] = te;
                    if (ts != 0 || te != tileLen) allFull = false;
                } else {
                    tStart[r] = 0;
                    tEnd[r] = 0;
                    allFull = false;
                }
            }

            if (allFull) {
                #pragma unroll 4
                for (int t = 0; t < tileLen; ++t) {
                    float4 kf = sK[t][lane];
                    #pragma unroll
                    for (int r = 0; r < FA2_BT; ++r) {
                        float dot = qv[r].x * kf.x + qv[r].y * kf.y + qv[r].z * kf.z + qv[r].w * kf.w;
                        float sc = fa2_warp_sum_f32(dot);
                        if (lane == t) mySc[r] = sc;
                        if (sc > tileMax[r]) tileMax[r] = sc;
                    }
                }
                #pragma unroll
                for (int r = 0; r < FA2_BT; ++r) {
                    float newM = (tileMax[r] > m[r]) ? tileMax[r] : m[r];
                    float alpha = (l[r] > 0.0f) ? __expf(m[r] - newM) : 0.0f;
                    float pr = (lane < tileLen) ? __expf(mySc[r] - newM) : 0.0f;
                    float tileL = fa2_warp_sum_f32(pr);
                    l[r] = l[r] * alpha + tileL;
                    a0[r] *= alpha; a1[r] *= alpha; a2[r] *= alpha; a3[r] *= alpha;
                    m[r] = newM;
                    pReg[r] = pr;
                }
                #pragma unroll 4
                for (int t = 0; t < tileLen; ++t) {
                    float4 vf = sV[t][lane];
                    #pragma unroll
                    for (int r = 0; r < FA2_BT; ++r) {
                        float p = __shfl_sync(0xffffffffu, pReg[r], t);
                        a0[r] = fmaf(p, vf.x, a0[r]);
                        a1[r] = fmaf(p, vf.y, a1[r]);
                        a2[r] = fmaf(p, vf.z, a2[r]);
                        a3[r] = fmaf(p, vf.w, a3[r]);
                    }
                }
            } else {
                for (int t = 0; t < tileLen; ++t) {
                    float4 kf = sK[t][lane];
                    #pragma unroll
                    for (int r = 0; r < FA2_BT; ++r) {
                        if (t >= tStart[r] && t < tEnd[r]) {
                            float dot = qv[r].x * kf.x + qv[r].y * kf.y + qv[r].z * kf.z + qv[r].w * kf.w;
                            float sc = fa2_warp_sum_f32(dot);
                            if (lane == t) mySc[r] = sc;
                            if (sc > tileMax[r]) tileMax[r] = sc;
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < FA2_BT; ++r) {
                    if (tStart[r] < tEnd[r]) {
                        float newM = (tileMax[r] > m[r]) ? tileMax[r] : m[r];
                        float alpha = (l[r] > 0.0f) ? __expf(m[r] - newM) : 0.0f;
                        float pr = (lane >= tStart[r] && lane < tEnd[r]) ? __expf(mySc[r] - newM) : 0.0f;
                        float tileL = fa2_warp_sum_f32(pr);
                        l[r] = l[r] * alpha + tileL;
                        a0[r] *= alpha; a1[r] *= alpha; a2[r] *= alpha; a3[r] *= alpha;
                        m[r] = newM;
                        pReg[r] = pr;
                    }
                }
                for (int t = 0; t < tileLen; ++t) {
                    float4 vf = sV[t][lane];
                    #pragma unroll
                    for (int r = 0; r < FA2_BT; ++r) {
                        if (t >= tStart[r] && t < tEnd[r]) {
                            float p = __shfl_sync(0xffffffffu, pReg[r], t);
                            a0[r] = fmaf(p, vf.x, a0[r]);
                            a1[r] = fmaf(p, vf.y, a1[r]);
                            a2[r] = fmaf(p, vf.z, a2[r]);
                            a3[r] = fmaf(p, vf.w, a3[r]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (qhActive) {
        #pragma unroll
        for (int r = 0; r < FA2_BT; ++r) {
            if (rActive[r]) {
                int b = bBase + r;
                size_t qOff = (size_t)b * qDim + qh * headDim + dBase;
                float invL = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;
                float4 gv = *reinterpret_cast<const float4*>(gate + qOff);
                float4 res;
                res.x = (a0[r] * invL) / (1.0f + __expf(-gv.x));
                res.y = (a1[r] * invL) / (1.0f + __expf(-gv.y));
                res.z = (a2[r] * invL) / (1.0f + __expf(-gv.z));
                res.w = (a3[r] * invL) / (1.0f + __expf(-gv.w));
                *reinterpret_cast<float4*>(out + qOff) = res;
            }
        }
    }
}
`

type flashPrefillSM120Ops struct {
	module uintptr
	kF16   uintptr
	kQ4    uintptr
}

func compileFlashPrefillSM120Ops(d nvfp4Driver, smMajor, smMinor int) (*flashPrefillSM120Ops, error) {
	ptx, err := compileNVRTCSourceToPTX(flashPrefillSM120CUDASource, "flash_prefill_sm120.cu", smMajor, smMinor)
	if err != nil {
		return nil, err
	}
	ops := &flashPrefillSM120Ops{}
	if err := cudaErr("cuModuleLoadData(flash_prefill_sm120)", d.load(&ops.module, unsafe.Pointer(&ptx[0]))); err != nil {
		return nil, err
	}
	runtime.KeepAlive(ptx)
	for _, spec := range []struct {
		name string
		dst  *uintptr
	}{
		{"eos_glimmer_fa2_prefill_f16", &ops.kF16},
		{"eos_glimmer_fa2_prefill_q4", &ops.kQ4},
	} {
		cn := append([]byte(spec.name), 0)
		e := cudaErr("cuModuleGetFunction("+spec.name+")", d.fn(spec.dst, ops.module, &cn[0]))
		runtime.KeepAlive(cn)
		if e != nil {
			_ = d.unload(ops.module)
			return nil, e
		}
	}
	return ops, nil
}

func (o *flashPrefillSM120Ops) close(d nvfp4Driver) {
	if o != nil && o.module != 0 {
		_ = d.unload(o.module)
		o.module = 0
	}
}
