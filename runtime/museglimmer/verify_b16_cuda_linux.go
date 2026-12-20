//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"runtime"
	"unsafe"
)

const verifyB16CUDASrc = `
__constant__ float c_e2m1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ uint2 ld_cg_u2(const void* p) {
    uint2 v;
    asm("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ unsigned char ld_cg_u8(const unsigned char* p) {
    unsigned int v;
    asm("ld.global.cg.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return (unsigned char)v;
}

__device__ __forceinline__ float glimmer_decode_ue4m3(unsigned char raw) {
    unsigned int b = (unsigned int)(raw & 0x7fu);
    if (b == 0x7fu) return 0.0f;
    unsigned int e = b >> 3;
    if (e == 0u) return (float)b * (1.0f / 512.0f);
    unsigned int bits = ((e + 120u) << 23) | ((b & 7u) << 20);
    return __uint_as_float(bits);
}

__device__ __forceinline__ void glimmer_decode_e2m1x2(unsigned int byteVal, float& f0, float& f1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned int h2;
    asm("{\n\t"
        ".reg .b8 _b;\n\t"
        "cvt.u8.u32 _b, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, _b;\n\t"
        "}" : "=r"(h2) : "r"(byteVal));
    unsigned short h0 = (unsigned short)(h2 & 0xffffu);
    unsigned short h1 = (unsigned short)(h2 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(h1));
#else
    f0 = c_e2m1[byteVal & 0x0fu];
    f1 = c_e2m1[(byteVal >> 4) & 0x0fu];
#endif
}

__device__ __forceinline__ float glimmer_dot_e2m1_group(uint2 c, const float4& x0, const float4& x1, const float4& x2, const float4& x3) {
    float s = 0.0f;
    float w0, w1;
    glimmer_decode_e2m1x2(c.x & 0xffu, w0, w1);
    s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
    glimmer_decode_e2m1x2((c.x >> 8) & 0xffu, w0, w1);
    s = fmaf(w0, x0.z, s); s = fmaf(w1, x0.w, s);
    glimmer_decode_e2m1x2((c.x >> 16) & 0xffu, w0, w1);
    s = fmaf(w0, x1.x, s); s = fmaf(w1, x1.y, s);
    glimmer_decode_e2m1x2((c.x >> 24) & 0xffu, w0, w1);
    s = fmaf(w0, x1.z, s); s = fmaf(w1, x1.w, s);
    glimmer_decode_e2m1x2(c.y & 0xffu, w0, w1);
    s = fmaf(w0, x2.x, s); s = fmaf(w1, x2.y, s);
    glimmer_decode_e2m1x2((c.y >> 8) & 0xffu, w0, w1);
    s = fmaf(w0, x2.z, s); s = fmaf(w1, x2.w, s);
    glimmer_decode_e2m1x2((c.y >> 16) & 0xffu, w0, w1);
    s = fmaf(w0, x3.x, s); s = fmaf(w1, x3.y, s);
    glimmer_decode_e2m1x2((c.y >> 24) & 0xffu, w0, w1);
    s = fmaf(w0, x3.z, s); s = fmaf(w1, x3.w, s);
    return s;
}

__device__ __forceinline__ float glimmer_block_sum_hd(float val, int tid, int headDim, float* wSum) {
    int warp = tid >> 5;
    int lane = tid & 31;
    int nWarps = (headDim + 31) >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    if (lane == 0) wSum[warp] = val;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < nWarps; ++i) tot += wSum[i];
    return tot;
}

// Single-weight-read B<=16 NVFP4 GEMV matching glimmer_nvfp4_gemv_batch exact FMA & warp-reduction order.
// Grid: ((rows + 3) / 4, (batch + 15) / 16), Block: 128 (4 warps, 1 warp/row).
extern "C" __global__ __launch_bounds__(128, 4) void glimmer_nvfp4_gemv_b16(
    const unsigned char* __restrict__ wCodes,
    const unsigned char* __restrict__ wScales,
    float wGlobalScale,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols,
    int batch
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int bBase = blockIdx.y * 16;
    if (row >= rows || bBase >= batch) return;
    int validB = batch - bBase;
    if (validB > 16) validB = 16;

    int groups = cols >> 4;
    const unsigned char* rowC = wCodes + (size_t)row * (cols >> 1);
    const unsigned char* rowS = wScales + (size_t)row * groups;
    const float4* x4Base = reinterpret_cast<const float4*>(x + (size_t)bBase * cols);
    int stride4 = cols >> 2;

    float acc[16];
    #pragma unroll
    for (int b = 0; b < 16; ++b) acc[b] = 0.0f;

    for (int g = lane; g < groups; g += 32) {
        uint2 c = ld_cg_u2(rowC + (g << 3));
        unsigned char sb = ld_cg_u8(rowS + g);
        float sc = glimmer_decode_ue4m3(sb);
        int base4 = g << 2;
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            if (b < validB) {
                const float4* x4 = x4Base + (size_t)b * stride4 + base4;
                float4 x0 = __ldg(x4);
                float4 x1 = __ldg(x4 + 1);
                float4 x2 = __ldg(x4 + 2);
                float4 x3 = __ldg(x4 + 3);
                acc[b] = fmaf(glimmer_dot_e2m1_group(c, x0, x1, x2, x3), sc, acc[b]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < 16; ++b) {
        if (b < validB) {
            float s = acc[b];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_down_sync(0xffffffffu, s, off);
            }
            if (lane == 0) out[(size_t)(bBase + b) * rows + row] = s * wGlobalScale;
        }
    }
}

// Batched FP16/sliding GQA decode gate matching glimmer_gqa_decode_gate EXACTLY
// (same KV layout, same block=headDim glimmer_block_sum_hd reduction, same online softmax, same sigmoid gate).
// Grid: (nQ, batch), Block: headDim (128).
extern "C" __global__ void glimmer_gqa_decode_gate_batch128(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned short* __restrict__ kCache,
    const unsigned short* __restrict__ vCache,
    float* __restrict__ out,
    int nQ,
    int nKV,
    int headDim,
    int basePos,
    int maxSlots,
    int isSliding,
    int slidingWindow,
    float attnScale
) {
    __shared__ float wSum[8];
    int qh = blockIdx.x;
    int row = blockIdx.y;
    int d = threadIdx.x;
    if (d >= headDim) return;

    int kvh = qh / (nQ / nKV);
    int qDim = nQ * headDim;
    int qOff = row * qDim + qh * headDim;
    int kvDim = nKV * headDim;
    int kvOff = kvh * headDim;
    float qd = q[qOff + d];

    int seqLen = basePos + row + 1;
    int cap = isSliding ? slidingWindow : maxSlots;
    int activeLen = seqLen < cap ? seqLen : cap;
    int startPos = seqLen > cap ? (seqLen - cap) : 0;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int i = 0; i < activeLen; ++i) {
        int pos = startPos + i;
        int slot = pos % cap;
        int base = slot * kvDim + kvOff;
        float dot = glimmer_block_sum_hd(qd * f16_to_f32(kCache[base + d]), d, headDim, wSum);
        float sc = dot * attnScale;
        float newM = sc > m ? sc : m;
        float alpha = __expf(m - newM);
        float beta = __expf(sc - newM);
        l = l * alpha + beta;
        acc = acc * alpha + beta * f16_to_f32(vCache[base + d]);
        m = newM;
    }

    float a = (l > 0.0f) ? (acc / l) : 0.0f;
    float g = gate[qOff + d];
    float sig = 1.0f / (1.0f + __expf(-g));
    out[qOff + d] = a * sig;
}
`

type verifyB16Ops struct {
	mod                     uintptr
	kGEMVB16                uintptr
	kGQADecodeGateBatch128  uintptr
}

func openVerifyB16Ops(d nvfp4Driver, info CUDAHardwareInfo) (*verifyB16Ops, error) {
	ptx, err := compileNVRTCSourceToPTX(verifyB16CUDASrc, "verify_b16.cu", info.SMMajor, info.SMMinor)
	if err != nil {
		return nil, err
	}
	var mod uintptr
	if err = cudaErr("cuModuleLoadData(verify_b16)", d.load(&mod, unsafe.Pointer(&ptx[0]))); err != nil {
		return nil, err
	}
	runtime.KeepAlive(ptx)
	v := &verifyB16Ops{mod: mod}
	for _, s := range []struct {
		name string
		dst  *uintptr
	}{
		{"glimmer_nvfp4_gemv_b16", &v.kGEMVB16},
		{"glimmer_gqa_decode_gate_batch128", &v.kGQADecodeGateBatch128},
	} {
		n := append([]byte(s.name), 0)
		if err = cudaErr("cuModuleGetFunction("+s.name+")", d.fn(s.dst, mod, &n[0])); err != nil {
			v.Close(d)
			return nil, err
		}
		runtime.KeepAlive(n)
	}
	return v, nil
}

func (v *verifyB16Ops) Close(d nvfp4Driver) {
	if v != nil && v.mod != 0 {
		_ = d.unload(v.mod)
		v.mod = 0
	}
}
