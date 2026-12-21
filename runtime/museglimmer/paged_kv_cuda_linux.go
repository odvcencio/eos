//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"os"
	"runtime"
	"sync"
	"unsafe"
)

// pagedKVCUDASource contains self-contained (zero #include!) NVRTC kernels for
// Block-Table PagedAttention (blockSize=16) full-attention layers on SM 12.0.
// Math matches glimmer_gpu_ops_linux.go multislot kernels verbatim so paged and
// contiguous modes achieve bit-exact parity.
const pagedKVCUDASource = `
__device__ __forceinline__ unsigned short f32_to_f16(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ float4 glimmer_half4_to_f4(uint2 h) {
    float4 out;
    out.x = f16_to_f32((unsigned short)(h.x & 0xffffu));
    out.y = f16_to_f32((unsigned short)(h.x >> 16));
    out.z = f16_to_f32((unsigned short)(h.y & 0xffffu));
    out.w = f16_to_f32((unsigned short)(h.y >> 16));
    return out;
}

__device__ __forceinline__ float glimmer_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ unsigned short glimmer_q4_pack4(
    float v0, float v1, float v2, float v3,
    unsigned short* scaleOut,
    int lane
) {
    float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    float scale = (m > 0.0f) ? (m * (1.0f / 7.0f)) : 0.0f;
    float invScale = (m > 0.0f) ? (7.0f / m) : 0.0f;
    int q0 = (int)rintf(v0 * invScale); if (q0 < -7) q0 = -7; if (q0 > 7) q0 = 7;
    int q1 = (int)rintf(v1 * invScale); if (q1 < -7) q1 = -7; if (q1 > 7) q1 = 7;
    int q2 = (int)rintf(v2 * invScale); if (q2 < -7) q2 = -7; if (q2 > 7) q2 = 7;
    int q3 = (int)rintf(v3 * invScale); if (q3 < -7) q3 = -7; if (q3 > 7) q3 = 7;
    q0 += 8; q1 += 8; q2 += 8; q3 += 8;
    if ((lane & 3) == 0) {
        *scaleOut = f32_to_f16(scale);
    }
    return (unsigned short)((q0 | (q1 << 4)) | ((q2 | (q3 << 4)) << 8));
}

__device__ __forceinline__ float4 glimmer_q4_unpack4(unsigned short pk, unsigned short scH) {
    float sc = f16_to_f32(scH);
    float4 o;
    o.x = ((float)(pk & 0x0fu) - 8.0f) * sc;
    o.y = ((float)((pk >> 4) & 0x0fu) - 8.0f) * sc;
    o.z = ((float)((pk >> 8) & 0x0fu) - 8.0f) * sc;
    o.w = ((float)((pk >> 12) & 0x0fu) - 8.0f) * sc;
    return o;
}

__device__ __forceinline__ void glimmer_q4_write_kv_warp(
    int head,
    int nKV,
    int physRow,
    const float* sK,
    const float* sV,
    unsigned char* __restrict__ kCodes,
    unsigned short* __restrict__ kScales,
    unsigned char* __restrict__ vCodes,
    unsigned short* __restrict__ vScales,
    int lane
) {
    int dBase = lane << 2;
    int grp = lane >> 2;
    int codeStride = nKV * 64;
    int scaleStride = nKV * 8;
    size_t cBase = (size_t)physRow * codeStride + head * 64 + (lane << 1);
    size_t sBase = (size_t)physRow * scaleStride + head * 8 + grp;

    float4 kv = *reinterpret_cast<const float4*>(sK + dBase);
    float4 vv = *reinterpret_cast<const float4*>(sV + dBase);
    unsigned short ksOut = 0, vsOut = 0;
    unsigned short pkK = glimmer_q4_pack4(kv.x, kv.y, kv.z, kv.w, &ksOut, lane);
    unsigned short pkV = glimmer_q4_pack4(vv.x, vv.y, vv.z, vv.w, &vsOut, lane);
    *reinterpret_cast<unsigned short*>(kCodes + cBase) = pkK;
    *reinterpret_cast<unsigned short*>(vCodes + cBase) = pkV;
    if ((lane & 3) == 0) {
        kScales[sBase] = ksOut;
        vScales[sBase] = vsOut;
    }
}

// dPagedMeta[2*b + 0] = slotIdx
// dPagedMeta[2*b + 1] = pos
// physRow = (blockTable[slotIdx * maxBlocksPerSlot + (pos >> 4)] << 4) + (pos & 15)

extern "C" __global__ void glimmer_qk_norm_rope_paged(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned short* __restrict__ kCache,
    unsigned short* __restrict__ vCache,
    const float2* __restrict__ ropeTable,
    int maxRoPEPos,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dPagedMeta,
    const int* __restrict__ blockTable,
    int maxBlocksPerSlot,
    float ropeTheta,
    float qkScale,
    float eps
) {
    int b = blockIdx.y;
    int slotIdx = dPagedMeta[b * 2];
    int pos = dPagedMeta[b * 2 + 1];
    int bid = blockIdx.x;
    int lane = threadIdx.x;
    int isQ = (bid < nQ);
    int head = isQ ? bid : (bid - nQ);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int off = head * headDim;
    size_t rowOff = isQ ? ((size_t)b * qDim + off) : ((size_t)b * kvDim + off);
    int i0 = lane << 1;
    int i1 = i0 + 1;
    int j0 = i0 + 64;

    float* src = isQ ? (q + rowOff) : (k + rowOff);
    float2 lo = *reinterpret_cast<const float2*>(src + i0);
    float2 hi = *reinterpret_cast<const float2*>(src + j0);
    float ss = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
    ss = glimmer_warp_sum_f32(ss);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float x0 = lo.x * inv, x1 = lo.y * inv;
    float y0 = hi.x * inv, y1 = hi.y * inv;

    if (ropeTheta > 0.0f) {
        float2 cs0, cs1;
        if (ropeTable != nullptr && pos < maxRoPEPos) {
            const float2* rp = ropeTable + (size_t)pos * 64;
            cs0 = __ldg(rp + i0);
            cs1 = __ldg(rp + i1);
        } else {
            float f0 = (float)pos / powf(ropeTheta, (float)(2 * i0) * (1.0f / 128.0f));
            float f1 = (float)pos / powf(ropeTheta, (float)(2 * i1) * (1.0f / 128.0f));
            cs0 = make_float2(cosf(f0), sinf(f0));
            cs1 = make_float2(cosf(f1), sinf(f1));
        }
        float nx0 = x0 * cs0.x - y0 * cs0.y;
        float ny0 = x0 * cs0.y + y0 * cs0.x;
        float nx1 = x1 * cs1.x - y1 * cs1.y;
        float ny1 = x1 * cs1.y + y1 * cs1.x;
        x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
    }

    if (isQ) {
        *reinterpret_cast<float2*>(q + rowOff + i0) = make_float2(x0 * qkScale, x1 * qkScale);
        *reinterpret_cast<float2*>(q + rowOff + j0) = make_float2(y0 * qkScale, y1 * qkScale);
    } else {
        int blk = blockTable[slotIdx * maxBlocksPerSlot + (pos >> 4)];
        int physRow = (blk << 4) + (pos & 15);
        size_t cBase = (size_t)physRow * kvDim + off;
        unsigned int kh0 = (unsigned int)f32_to_f16(x0) | ((unsigned int)f32_to_f16(x1) << 16);
        unsigned int kh1 = (unsigned int)f32_to_f16(y0) | ((unsigned int)f32_to_f16(y1) << 16);
        *reinterpret_cast<unsigned int*>(kCache + cBase + i0) = kh0;
        *reinterpret_cast<unsigned int*>(kCache + cBase + j0) = kh1;
        float2 vlo = *reinterpret_cast<const float2*>(v + rowOff + i0);
        float2 vhi = *reinterpret_cast<const float2*>(v + rowOff + j0);
        unsigned int vh0 = (unsigned int)f32_to_f16(vlo.x) | ((unsigned int)f32_to_f16(vlo.y) << 16);
        unsigned int vh1 = (unsigned int)f32_to_f16(vhi.x) | ((unsigned int)f32_to_f16(vhi.y) << 16);
        *reinterpret_cast<unsigned int*>(vCache + cBase + i0) = vh0;
        *reinterpret_cast<unsigned int*>(vCache + cBase + j0) = vh1;
    }
}

extern "C" __global__ void glimmer_gqa_decode_paged(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    float* __restrict__ out,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dPagedMeta,
    const int* __restrict__ blockTable,
    int maxBlocksPerSlot,
    float attnScale
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    int slotIdx = dPagedMeta[b * 2];
    int seqLen = dPagedMeta[b * 2 + 1] + 1;
    int slotCap = maxBlocksPerSlot << 4;
    int activeLen = seqLen < slotCap ? seqLen : slotCap;
    int startPos = seqLen - activeLen;

    int kvh = qh / (nQ / nKV);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int dBase = lane << 2;
    size_t qOff = (size_t)b * qDim + qh * headDim + dBase;
    int kvOff = kvh * headDim + dBase;
    float4 qv = *reinterpret_cast<const float4*>(q + qOff);
    qv.x *= attnScale; qv.y *= attnScale; qv.z *= attnScale; qv.w *= attnScale;

    const int* bt = blockTable + slotIdx * maxBlocksPerSlot;
    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int i = 0; i < activeLen; ++i) {
        int p = startPos + i;
        int physRow = (bt[p >> 4] << 4) + (p & 15);
        size_t base = (size_t)physRow * kvDim + kvOff;
        uint2 kh = *reinterpret_cast<const uint2*>(kCache + base);
        float4 kf = glimmer_half4_to_f4(kh);
        float dot = qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w;
        float sc = glimmer_warp_sum_f32(dot);
        float newM = sc > m ? sc : m;
        float alpha = __expf(m - newM);
        float beta = __expf(sc - newM);
        uint2 vh = *reinterpret_cast<const uint2*>(vCache + base);
        float4 vf = glimmer_half4_to_f4(vh);
        l = l * alpha + beta;
        a0 = a0 * alpha + beta * vf.x;
        a1 = a1 * alpha + beta * vf.y;
        a2 = a2 * alpha + beta * vf.z;
        a3 = a3 * alpha + beta * vf.w;
        m = newM;
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float4 gv = *reinterpret_cast<const float4*>(gate + qOff);
    float4 res;
    res.x = (a0 * invL) / (1.0f + __expf(-gv.x));
    res.y = (a1 * invL) / (1.0f + __expf(-gv.y));
    res.z = (a2 * invL) / (1.0f + __expf(-gv.z));
    res.w = (a3 * invL) / (1.0f + __expf(-gv.w));
    *reinterpret_cast<float4*>(out + qOff) = res;
}

extern "C" __global__ void glimmer_qk_norm_rope_q4_paged(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    unsigned char* __restrict__ kCodes,
    unsigned short* __restrict__ kScales,
    unsigned char* __restrict__ vCodes,
    unsigned short* __restrict__ vScales,
    const float2* __restrict__ ropeTable,
    int maxRoPEPos,
    int nQ,
    int nKV,
    int headDim,
    const int* __restrict__ dPagedMeta,
    const int* __restrict__ blockTable,
    int maxBlocksPerSlot,
    float ropeTheta,
    float qkScale,
    float eps
) {
    __shared__ float sK[128];
    __shared__ float sV[128];
    int b = blockIdx.y;
    int slotIdx = dPagedMeta[b * 2];
    int pos = dPagedMeta[b * 2 + 1];
    int blk = blockTable[slotIdx * maxBlocksPerSlot + (pos >> 4)];
    int physRow = (blk << 4) + (pos & 15);
    int bid = blockIdx.x;
    int lane = threadIdx.x;
    int isQ = (bid < nQ);
    int head = isQ ? bid : (bid - nQ);
    int qDim = nQ * headDim;
    int kvDim = nKV * headDim;
    int off = head * headDim;
    size_t rowOff = isQ ? ((size_t)b * qDim + off) : ((size_t)b * kvDim + off);
    int i0 = lane << 1;
    int i1 = i0 + 1;
    int j0 = i0 + 64;

    float* src = isQ ? (q + rowOff) : (k + rowOff);
    float2 lo = *reinterpret_cast<const float2*>(src + i0);
    float2 hi = *reinterpret_cast<const float2*>(src + j0);
    float ss = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
    ss = glimmer_warp_sum_f32(ss);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float x0 = lo.x * inv, x1 = lo.y * inv;
    float y0 = hi.x * inv, y1 = hi.y * inv;

    if (ropeTheta > 0.0f) {
        float2 cs0, cs1;
        if (ropeTable != nullptr && pos < maxRoPEPos) {
            const float2* rp = ropeTable + (size_t)pos * 64;
            cs0 = __ldg(rp + i0);
            cs1 = __ldg(rp + i1);
        } else {
            float f0 = (float)pos / powf(ropeTheta, (float)(2 * i0) * (1.0f / 128.0f));
            float f1 = (float)pos / powf(ropeTheta, (float)(2 * i1) * (1.0f / 128.0f));
            cs0 = make_float2(cosf(f0), sinf(f0));
            cs1 = make_float2(cosf(f1), sinf(f1));
        }
        float nx0 = x0 * cs0.x - y0 * cs0.y;
        float ny0 = x0 * cs0.y + y0 * cs0.x;
        float nx1 = x1 * cs1.x - y1 * cs1.y;
        float ny1 = x1 * cs1.y + y1 * cs1.x;
        x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
    }

    if (isQ) {
        *reinterpret_cast<float2*>(q + rowOff + i0) = make_float2(x0 * qkScale, x1 * qkScale);
        *reinterpret_cast<float2*>(q + rowOff + j0) = make_float2(y0 * qkScale, y1 * qkScale);
    } else {
        *reinterpret_cast<float2*>(sK + i0) = make_float2(x0, x1);
        *reinterpret_cast<float2*>(sK + j0) = make_float2(y0, y1);
        float2 vlo = *reinterpret_cast<const float2*>(v + rowOff + i0);
        float2 vhi = *reinterpret_cast<const float2*>(v + rowOff + j0);
        *reinterpret_cast<float2*>(sV + i0) = vlo;
        *reinterpret_cast<float2*>(sV + j0) = vhi;
        __syncwarp();
        glimmer_q4_write_kv_warp(head, nKV, physRow, sK, sV, kCodes, kScales, vCodes, vScales, lane);
    }
}

extern "C" __global__ void glimmer_gqa_decode_q4_paged(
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
    const int* __restrict__ dPagedMeta,
    const int* __restrict__ blockTable,
    int maxBlocksPerSlot,
    float attnScale
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    int slotIdx = dPagedMeta[b * 2];
    int seqLen = dPagedMeta[b * 2 + 1] + 1;
    int slotCap = maxBlocksPerSlot << 4;
    int activeLen = seqLen < slotCap ? seqLen : slotCap;
    int startPos = seqLen - activeLen;

    int kvh = qh / (nQ / nKV);
    int qDim = nQ * headDim;
    int dBase = lane << 2;
    int grp = lane >> 2;
    int codeStride = nKV * 64;
    int scaleStride = nKV * 8;
    int kcOff = kvh * 64 + (lane << 1);
    int ksOff = kvh * 8 + grp;
    size_t qOff = (size_t)b * qDim + qh * headDim + dBase;
    float4 qv = *reinterpret_cast<const float4*>(q + qOff);
    qv.x *= attnScale; qv.y *= attnScale; qv.z *= attnScale; qv.w *= attnScale;

    const int* bt = blockTable + slotIdx * maxBlocksPerSlot;
    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int i = 0; i < activeLen; ++i) {
        int p = startPos + i;
        int physRow = (bt[p >> 4] << 4) + (p & 15);
        size_t cb = (size_t)physRow * codeStride + kcOff;
        size_t sb = (size_t)physRow * scaleStride + ksOff;
        unsigned short pkK = *reinterpret_cast<const unsigned short*>(kCodes + cb);
        float4 kf = glimmer_q4_unpack4(pkK, kScales[sb]);
        float dot = qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w;
        float sc = glimmer_warp_sum_f32(dot);
        float newM = sc > m ? sc : m;
        float alpha = __expf(m - newM);
        float beta = __expf(sc - newM);
        unsigned short pkV = *reinterpret_cast<const unsigned short*>(vCodes + cb);
        float4 vf = glimmer_q4_unpack4(pkV, vScales[sb]);
        l = l * alpha + beta;
        a0 = a0 * alpha + beta * vf.x;
        a1 = a1 * alpha + beta * vf.y;
        a2 = a2 * alpha + beta * vf.z;
        a3 = a3 * alpha + beta * vf.w;
        m = newM;
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float4 gv = *reinterpret_cast<const float4*>(gate + qOff);
    float4 res;
    res.x = (a0 * invL) / (1.0f + __expf(-gv.x));
    res.y = (a1 * invL) / (1.0f + __expf(-gv.y));
    res.z = (a2 * invL) / (1.0f + __expf(-gv.z));
    res.w = (a3 * invL) / (1.0f + __expf(-gv.w));
    *reinterpret_cast<float4*>(out + qOff) = res;
}
`

type pagedKVCUDAOps struct {
	mod                  uintptr
	kQKNormRoPEPaged     uintptr
	kGQADecodePaged      uintptr
	kQKNormRoPEQ4Paged   uintptr
	kGQADecodeQ4Paged    uintptr
}

func openPagedKVCUDAOps(d nvfp4Driver, smMajor, smMinor int) (*pagedKVCUDAOps, error) {
	ptx, err := compileNVRTCSourceToPTX(pagedKVCUDASource, "paged_kv_sm120.cu", smMajor, smMinor)
	if err != nil {
		return nil, err
	}
	var mod uintptr
	if err = cudaErr("cuModuleLoadData(paged_kv)", d.load(&mod, unsafe.Pointer(&ptx[0]))); err != nil {
		return nil, err
	}
	runtime.KeepAlive(ptx)
	ops := &pagedKVCUDAOps{mod: mod}
	for _, s := range []struct {
		name string
		dst  *uintptr
	}{
		{"glimmer_qk_norm_rope_paged", &ops.kQKNormRoPEPaged},
		{"glimmer_gqa_decode_paged", &ops.kGQADecodePaged},
		{"glimmer_qk_norm_rope_q4_paged", &ops.kQKNormRoPEQ4Paged},
		{"glimmer_gqa_decode_q4_paged", &ops.kGQADecodeQ4Paged},
	} {
		n := append([]byte(s.name), 0)
		if err = cudaErr("cuModuleGetFunction("+s.name+")", d.fn(s.dst, mod, &n[0])); err != nil {
			ops.close(d)
			return nil, err
		}
		runtime.KeepAlive(n)
	}
	return ops, nil
}

func (o *pagedKVCUDAOps) close(d nvfp4Driver) {
	if o != nil && o.mod != 0 {
		_ = d.unload(o.mod)
		o.mod = 0
	}
}

type sm120PagedKVState struct {
	enabled          bool
	ops              *pagedKVCUDAOps
	mgr              *RadixKVManager
	dBlockTable      uint64
	dPagedMeta       uint64
	pagedMetaCap     int
	maxBlocksPerSlot int
	metaH            []int32
}

var (
	sm120PagedMu     sync.Mutex
	sm120PagedStates = make(map[*SM120Engine]*sm120PagedKVState)
)

func pagedKVStateFor(e *SM120Engine) *sm120PagedKVState {
	if e == nil {
		return nil
	}
	sm120PagedMu.Lock()
	st := sm120PagedStates[e]
	sm120PagedMu.Unlock()
	return st
}

// EnablePagedKV compiles the paged full-attention NVRTC kernels and initializes
// a unified RadixKVManager over the existing full-attention KV VRAM pool.
// Returns an error if EOS_PAGED_KV=0 kill-switch is set.
func (e *SM120Engine) EnablePagedKV() error {
	if os.Getenv("EOS_PAGED_KV") == "0" {
		return fmt.Errorf("paged KV disabled by EOS_PAGED_KV=0")
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return fmt.Errorf("SM120Engine is closed")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
		return err
	}
	defer func() { var p uintptr; _ = e.d.pop(&p) }()
	return e.enablePagedKVLocked()
}

func (e *SM120Engine) enablePagedKVLocked() error {
	if os.Getenv("EOS_PAGED_KV") == "0" {
		return fmt.Errorf("paged KV disabled by EOS_PAGED_KV=0")
	}
	if err := e.ensureMultiSlotState(); err != nil {
		return err
	}
	st := pagedKVStateFor(e)
	if st != nil && st.enabled {
		return nil
	}
	maxBPS := e.slotCapFull / PagedKVBlockSize
	numBlocks := (e.maxBatchSlots * e.slotCapFull) / PagedKVBlockSize
	if maxBPS < 1 || numBlocks < 1 {
		return fmt.Errorf("paged KV: slotCapFull=%d too small for blockSize=%d", e.slotCapFull, PagedKVBlockSize)
	}
	ops, err := openPagedKVCUDAOps(e.d, e.info.SMMajor, e.info.SMMinor)
	if err != nil {
		return err
	}
	var dBT uint64
	btBytes := uintptr(e.maxBatchSlots * maxBPS * 4)
	if err := cudaErr("alloc dBlockTable", e.d.alloc(&dBT, btBytes)); err != nil {
		ops.close(e.d)
		return err
	}
	metaCap := max(glimmerMaxBatch, e.maxBatchSlots)
	var dPM uint64
	if err := cudaErr("alloc dPagedMeta", e.d.alloc(&dPM, uintptr(metaCap*2*4))); err != nil {
		_ = e.d.free(dBT)
		ops.close(e.d)
		return err
	}
	st = &sm120PagedKVState{
		enabled:          true,
		ops:              ops,
		mgr:              NewRadixKVManager(e.maxBatchSlots, numBlocks, maxBPS),
		dBlockTable:      dBT,
		dPagedMeta:       dPM,
		pagedMetaCap:     metaCap,
		maxBlocksPerSlot: maxBPS,
		metaH:            make([]int32, metaCap*2),
	}
	sm120PagedMu.Lock()
	sm120PagedStates[e] = st
	sm120PagedMu.Unlock()
	return e.uploadPagedBlockTableLocked(st, e.stream)
}

// PagedKVEnabled reports whether paged full-attention KV is active on this
// SM120Engine (always false when EOS_PAGED_KV=0 kill-switch is set).
func (e *SM120Engine) PagedKVEnabled() bool {
	if os.Getenv("EOS_PAGED_KV") == "0" {
		return false
	}
	st := pagedKVStateFor(e)
	return st != nil && st.enabled
}

// PagedKVStats returns live physical block pool and radix prefix cache metrics.
func (e *SM120Engine) PagedKVStats() PagedKVStats {
	st := pagedKVStateFor(e)
	if st == nil || st.mgr == nil {
		return PagedKVStats{}
	}
	return st.mgr.Stats()
}

// RadixMatchAndPin walks the radix tree for full 16-token blocks of promptIDs
// (leaving >=1 token un-matched for logits), pins them into slot, uploads the
// device block table, and returns the matched token count.
func (e *SM120Engine) RadixMatchAndPin(slot int, promptIDs []int) int {
	st := pagedKVStateFor(e)
	if st == nil || !st.enabled || os.Getenv("EOS_PAGED_KV") == "0" {
		return 0
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return 0
	}
	matched, _ := st.mgr.MatchAndPin(slot, promptIDs)
	if slot >= 0 && slot < len(e.slotSeqLens) {
		e.slotSeqLens[slot] = matched
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err == nil {
		defer func() { var p uintptr; _ = e.d.pop(&p) }()
		_ = e.uploadPagedBlockTableLocked(st, e.stream)
	}
	return matched
}

// RadixCommitSlot inserts newly completed aligned 16-token blocks from slot
// into the radix prefix tree and uploads the updated device block table.
func (e *SM120Engine) RadixCommitSlot(slot int, tokens []int) {
	st := pagedKVStateFor(e)
	if st == nil || !st.enabled || os.Getenv("EOS_PAGED_KV") == "0" {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return
	}
	st.mgr.CommitRadixBlocks(slot, tokens)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err == nil {
		defer func() { var p uintptr; _ = e.d.pop(&p) }()
		_ = e.uploadPagedBlockTableLocked(st, e.stream)
	}
}

func (e *SM120Engine) releasePagedSlotLocked(slot int) {
	st := pagedKVStateFor(e)
	if st == nil || st.mgr == nil {
		return
	}
	st.mgr.ReleaseSlot(slot)
}

func (e *SM120Engine) ensurePagedMetaCapLocked(st *sm120PagedKVState, B int) error {
	if B <= st.pagedMetaCap && st.dPagedMeta != 0 {
		return nil
	}
	newCap := max(B, st.pagedMetaCap*2)
	var dPM uint64
	if err := cudaErr("alloc dPagedMeta", e.d.alloc(&dPM, uintptr(newCap*2*4))); err != nil {
		return err
	}
	if st.dPagedMeta != 0 {
		_ = e.d.free(st.dPagedMeta)
	}
	st.dPagedMeta = dPM
	st.pagedMetaCap = newCap
	st.metaH = make([]int32, newCap*2)
	return nil
}

func (e *SM120Engine) uploadPagedBlockTableLocked(st *sm120PagedKVState, stream uintptr) error {
	if st == nil || st.mgr == nil || st.dBlockTable == 0 {
		return nil
	}
	flat := st.mgr.BlockTableFlat()
	if len(flat) == 0 {
		return nil
	}
	if err := e.htoDStream(stream, st.dBlockTable, unsafe.Pointer(&flat[0]), uintptr(len(flat)*4)); err != nil {
		return err
	}
	runtime.KeepAlive(flat)
	return nil
}

// copyKVBlockCUDA copies one 16-token physical KV block (srcBlock -> dstBlock)
// across all full-attention layers on e.stream using single-stream dtoDAsync.
func (e *SM120Engine) copyKVBlockCUDA(dstBlock, srcBlock int) error {
	if dstBlock < 0 || srcBlock < 0 || dstBlock == srcBlock {
		return nil
	}
	if !e.d.hasDtoD {
		return fmt.Errorf("copyKVBlockCUDA requires device-to-device copy support")
	}
	copyBytes := func(dst, src uint64, n uintptr) error {
		if n == 0 {
			return nil
		}
		if e.d.dtoDAsync != nil {
			return cudaErr("copyKVBlockCUDA dtoDAsync", e.d.dtoDAsync(dst, src, n, e.stream))
		}
		return cudaErr("copyKVBlockCUDA dtoD", e.d.dtoD(dst, src, n))
	}
	const rows = uintptr(PagedKVBlockSize)
	sRow := uintptr(srcBlock) * rows
	dRow := uintptr(dstBlock) * rows
	fp16RowBytes := uintptr(e.kvDim * 2)
	q4CodeRowBytes := uintptr(e.nKV * 64)
	q4ScaleRowBytes := uintptr(e.nKV * 8 * 2)
	for li := range e.devLayers {
		dl := &e.devLayers[li]
		if dl.isSliding {
			continue
		}
		if dl.isQ4KV {
			cOffS := uint64(sRow * q4CodeRowBytes)
			cOffD := uint64(dRow * q4CodeRowBytes)
			cBytes := rows * q4CodeRowBytes
			sOffS := uint64(sRow * q4ScaleRowBytes)
			sOffD := uint64(dRow * q4ScaleRowBytes)
			sBytes := rows * q4ScaleRowBytes
			if err := copyBytes(dl.kCodes+cOffD, dl.kCodes+cOffS, cBytes); err != nil {
				return err
			}
			if err := copyBytes(dl.vCodes+cOffD, dl.vCodes+cOffS, cBytes); err != nil {
				return err
			}
			if err := copyBytes(dl.kScales+sOffD, dl.kScales+sOffS, sBytes); err != nil {
				return err
			}
			if err := copyBytes(dl.vScales+sOffD, dl.vScales+sOffS, sBytes); err != nil {
				return err
			}
		} else {
			offS := uint64(sRow * fp16RowBytes)
			offD := uint64(dRow * fp16RowBytes)
			bytes := rows * fp16RowBytes
			if err := copyBytes(dl.kCache+offD, dl.kCache+offS, bytes); err != nil {
				return err
			}
			if err := copyBytes(dl.vCache+offD, dl.vCache+offS, bytes); err != nil {
				return err
			}
		}
	}
	return nil
}

func (e *SM120Engine) preparePagedWritesLocked(st *sm120PagedKVState, stream uintptr, slots []int, positions []int) error {
	B := len(slots)
	if err := e.ensurePagedMetaCapLocked(st, B); err != nil {
		return err
	}
	maxTarget := make(map[int]int, B)
	for i := 0; i < B; i++ {
		s, p := slots[i], positions[i]
		st.metaH[2*i] = int32(s)
		st.metaH[2*i+1] = int32(p)
		if p+1 > maxTarget[s] {
			maxTarget[s] = p + 1
		}
	}
	for s, targetLen := range maxTarget {
		cows, err := st.mgr.EnsureBlocksForWrite(s, targetLen)
		if err != nil {
			return err
		}
		for _, pair := range cows {
			if err := e.copyKVBlockCUDA(int(pair[1]), int(pair[0])); err != nil {
				return err
			}
		}
	}
	if err := e.uploadPagedBlockTableLocked(st, stream); err != nil {
		return err
	}
	if err := e.htoDStream(stream, st.dPagedMeta, unsafe.Pointer(&st.metaH[0]), uintptr(2*B*4)); err != nil {
		return err
	}
	runtime.KeepAlive(st.metaH)
	return nil
}

func (e *SM120Engine) launchPagedFullAttnLocked(
	st *sm120PagedKVState, activeStream uintptr, dl *devLayer,
	dOutQ, dOutK, dOutV, dOutGate, dAttn uint64,
	B int, nQ32, nKV32, hd32, maxRoPE32 int32,
	ropeT, qkScale, preEps, attnScale float32,
) error {
	maxBPS32 := int32(st.maxBlocksPerSlot)
	if dl.isQ4KV {
		if err := e.launchOn(activeStream, st.ops.kQKNormRoPEQ4Paged, uint32(e.nQ+e.nKV), uint32(B), 32,
			unsafe.Pointer(&dOutQ), unsafe.Pointer(&dOutK), unsafe.Pointer(&dOutV),
			unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
			unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&st.dPagedMeta), unsafe.Pointer(&st.dBlockTable), unsafe.Pointer(&maxBPS32),
			unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
			return err
		}
		if err := e.launchOn(activeStream, st.ops.kGQADecodeQ4Paged, uint32(e.nQ), uint32(B), 32,
			unsafe.Pointer(&dOutQ), unsafe.Pointer(&dOutGate),
			unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
			unsafe.Pointer(&dAttn),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&st.dPagedMeta), unsafe.Pointer(&st.dBlockTable), unsafe.Pointer(&maxBPS32),
			unsafe.Pointer(&attnScale)); err != nil {
			return err
		}
	} else {
		if err := e.launchOn(activeStream, st.ops.kQKNormRoPEPaged, uint32(e.nQ+e.nKV), uint32(B), 32,
			unsafe.Pointer(&dOutQ), unsafe.Pointer(&dOutK), unsafe.Pointer(&dOutV),
			unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache),
			unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&st.dPagedMeta), unsafe.Pointer(&st.dBlockTable), unsafe.Pointer(&maxBPS32),
			unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
			return err
		}
		if err := e.launchOn(activeStream, st.ops.kGQADecodePaged, uint32(e.nQ), uint32(B), 32,
			unsafe.Pointer(&dOutQ), unsafe.Pointer(&dOutGate),
			unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache), unsafe.Pointer(&dAttn),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&st.dPagedMeta), unsafe.Pointer(&st.dBlockTable), unsafe.Pointer(&maxBPS32),
			unsafe.Pointer(&attnScale)); err != nil {
			return err
		}
	}
	runtime.KeepAlive(maxBPS32)
	return nil
}

// StepPagedSlots runs one multi-slot forward step using block-table
// PagedAttention for full-attention layers (automatically enabling paged KV
// unless EOS_PAGED_KV=0 kill-switch is set). Does not mutate slotSeqLens.
func (e *SM120Engine) StepPagedSlots(slots, positions, tokenIDs []int) ([]int, error) {
	if len(slots) == 0 || len(slots) != len(positions) || len(slots) != len(tokenIDs) {
		return nil, fmt.Errorf("invalid StepPagedSlots args")
	}
	if len(slots) > glimmerMaxBatch {
		return nil, fmt.Errorf("StepPagedSlots batch %d exceeds %d", len(slots), glimmerMaxBatch)
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil, fmt.Errorf("SM120Engine is closed")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
		return nil, err
	}
	defer func() { var p uintptr; _ = e.d.pop(&p) }()

	if err := e.enablePagedKVLocked(); err != nil {
		return nil, err
	}
	st := pagedKVStateFor(e)
	B := len(slots)
	for b := 0; b < B; b++ {
		if slots[b] < 0 || slots[b] >= e.maxBatchSlots || positions[b] < 0 || positions[b] >= e.slotCapFull {
			return nil, fmt.Errorf("StepPagedSlots invalid (slot=%d, pos=%d)", slots[b], positions[b])
		}
		if err := e.dequantEmbedRow(e.bxBuf[b*e.hidden:(b+1)*e.hidden], tokenIDs[b]); err != nil {
			return nil, err
		}
	}
	slideMeta := e.slotMetaH[:2*B]
	for b, s := range slots {
		slideMeta[2*b], slideMeta[2*b+1] = int32(s*e.slotCapSlide), int32(positions[b])
	}
	if err := e.preparePagedWritesLocked(st, e.stream, slots, positions); err != nil {
		return nil, err
	}
	if err := e.htoDStream(e.stream, e.dBX, unsafe.Pointer(&e.bxBuf[0]), uintptr(B*e.hidden*4)); err != nil {
		return nil, err
	}
	if err := e.htoDStream(e.stream, e.dSlotMeta, unsafe.Pointer(&e.slotMetaH[0]), uintptr(2*B*4)); err != nil {
		return nil, err
	}
	if err := e.stepBatchSlotsBodyOnStream(e.stream, B, true); err != nil {
		return nil, err
	}
	if err := e.dtoHStream(e.stream, unsafe.Pointer(&e.bestIDBuf[0]), e.dBestIDs, uintptr(B*4)); err != nil {
		return nil, err
	}
	runtime.KeepAlive(slideMeta)
	out := make([]int, B)
	for b := 0; b < B; b++ {
		out[b] = int(e.bestIDBuf[b])
	}
	return out, nil
}

// CopySlotPrefixPaged shares aligned 16-token full-attention blocks zero-copy
// from srcSlot to dstSlot, copies only the partial tail block (if any) via
// single-stream dtoDAsync, and copies sliding layers if present.
func (e *SM120Engine) CopySlotPrefixPaged(dstSlot, srcSlot, prefixLen int) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return fmt.Errorf("SM120Engine is closed")
	}
	st := pagedKVStateFor(e)
	if st == nil || !st.enabled || os.Getenv("EOS_PAGED_KV") == "0" {
		return fmt.Errorf("paged KV is not enabled")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
		return err
	}
	defer func() { var p uintptr; _ = e.d.pop(&p) }()

	alignedLen, err := st.mgr.SharePrefixZeroCopy(dstSlot, srcSlot, prefixLen)
	if err != nil {
		return err
	}
	if prefixLen > alignedLen {
		srcTail, dstTail, hasTail, terr := st.mgr.AllocateForkTailBlock(dstSlot, srcSlot, prefixLen)
		if terr != nil {
			st.mgr.ReleaseSlot(dstSlot)
			return terr
		}
		if hasTail {
			if err := e.copyKVBlockCUDA(int(dstTail), int(srcTail)); err != nil {
				st.mgr.ReleaseSlot(dstSlot)
				return err
			}
		}
	}
	if err := e.uploadPagedBlockTableLocked(st, e.stream); err != nil {
		return err
	}
	srcLen := e.slotSeqLens[srcSlot]
	for li := range e.layers {
		if !e.devLayers[li].isSliding {
			continue
		}
		srcDL := e.slotLayer(li, srcSlot)
		dstDL := e.slotLayer(li, dstSlot)
		starts, lens, nSeg := prefixCopySegments(true, e.slotCapSlide, prefixLen, srcLen)
		fp16RowBytes := uintptr(e.kvDim * 2)
		for si := 0; si < nSeg; si++ {
			off := uint64(uintptr(starts[si]) * fp16RowBytes)
			n := uintptr(lens[si]) * fp16RowBytes
			if n == 0 {
				continue
			}
			if e.d.dtoDAsync != nil {
				if err := cudaErr("CopySlotPrefixPaged slideK", e.d.dtoDAsync(dstDL.kCache+off, srcDL.kCache+off, n, e.stream)); err != nil {
					return err
				}
				if err := cudaErr("CopySlotPrefixPaged slideV", e.d.dtoDAsync(dstDL.vCache+off, srcDL.vCache+off, n, e.stream)); err != nil {
					return err
				}
			}
		}
	}
	e.slotSeqLens[dstSlot] = prefixLen
	return nil
}
