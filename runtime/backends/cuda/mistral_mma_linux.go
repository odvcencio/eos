//go:build linux && (amd64 || arm64)

package cuda

import (
	"fmt"
	"os"
	"sync"
	"unsafe"
)

const mistralTCMaxScratchBytes = 64 << 20

type mistralTCKernels struct {
	mod       uintptr
	convert   uintptr // eos_mistral_f32_convert_tc
	gemm32x8  uintptr // eos_mistral_gemm_tc_m32_n8
	gemm32x16 uintptr // eos_mistral_gemm_tc_m32_n16
	gemm64x32 uintptr // eos_mistral_gemm_tc_m64_n32
	failed    bool
}

type mistralTCScratch struct {
	r     *RoutedQ4
	xh    uint64
	xhCap int
}

var (
	mistralTCMu       sync.Mutex
	mistralTCCache    = map[uintptr]mistralTCKernels{}
	mistralTCScrCache = map[*MistralProjector]*mistralTCScratch{}
)

// Compile-time CUDA C++ source for sm_80+ Tensor Core Mistral GEMM.
// Converts F32 activations ONCE into half (mode=0) or bfloat16 (mode=1) and
// runs mma.sync.aligned.m16n8k16 tiles with FP32 accumulation:
//   format 1 = BF16 weights -> mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//   format 2 = FP16 weights -> mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
//   format 3 = NVFP4 (group=16, exact FP32 per-group scale on m16n8k16 partial)
//   format 4 = MXFP4 (group=32, exact FP32 per-group scale across two m16n8k16 partials)
const mistralTCSource = `
__device__ __forceinline__ unsigned short mtc_f32_to_f16_bits(float v) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
}

__device__ __forceinline__ unsigned short mtc_f32_to_bf16_bits(float v) {
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
}

__device__ __forceinline__ float mtc_block_scale(unsigned s, int format) {
    if (format == 3) {
        if (s >= 127u) return __uint_as_float(0x7fc00000u);
        unsigned e = s >> 3;
        return e ? (1.0f + (float)(s & 7u) * 0.125f) * __uint_as_float((e + 120u) << 23)
                 : (float)(s & 7u) * 0.001953125f;
    }
    if (s == 255u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(s ? (s << 23) : 0x00400000u);
}

// Branchless E2M1 nibble (0..15) -> IEEE FP16 bits (all 16 values are exact in FP16).
__device__ __forceinline__ unsigned short mtc_e2m1_h16(unsigned int u) {
    unsigned int sign = (u & 8u) << 12;
    unsigned int e = (u >> 1) & 3u;
    unsigned int m = u & 1u;
    unsigned int bits = (e == 0u) ? (m * 0x3800u) : (((e + 14u) << 10) | (m << 9));
    return (unsigned short)(bits | sign);
}

// Decode 2 E2M1 nibbles (lo at bit 0, hi at bit 4) into a packed half2 uint32.
__device__ __forceinline__ unsigned int mtc_e2m1_pair_h2(unsigned int byteVal) {
    unsigned int lo = mtc_e2m1_h16(byteVal & 15u);
    unsigned int hi = mtc_e2m1_h16((byteVal >> 4) & 15u);
    return lo | (hi << 16);
}

__device__ __forceinline__ void mtc_mma_f16(
    float &d0, float &d1, float &d2, float &d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mtc_mma_bf16(
    float &d0, float &d1, float &d2, float &d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Convert F32 activations to FP16 (mode=0) or BF16 (mode=1).
extern "C" __global__ __launch_bounds__(256) void eos_mistral_f32_convert_tc(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    int n,
    int mode)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = (mode == 1) ? mtc_f32_to_bf16_bits(src[i]) : mtc_f32_to_f16_bits(src[i]);
}

// Block computes (NW * 16) output rows x (NT * 8) batch tokens.
// Threads = NW * 32. Grid = (ceil(rows/(NW*16)), ceil(batch/(NT*8)), 1).
// Requires rows % 16 == 0, cols % 64 == 0, batch >= 8.
template<int NW, int NT>
__device__ __forceinline__ void mtc_gemm_impl(
    const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ x,
    float* __restrict__ y,
    int format, int rows, int cols, int batch, float multiplier)
{
    constexpr int BLOCK_THREADS = NW * 32;
    constexpr int BM = NW * 16;
    constexpr int BN = NT * 8;
    constexpr int X_STRIDE = 72; // uint16 elements (144 bytes, multiple of 16)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int lt = lane & 3;    // 0..3

    const int rBlock = blockIdx.x * BM;
    const int bBlock = blockIdx.y * BN;
    if (bBlock >= batch) return;
    const int rWarp = rBlock + warp * 16;
    const bool warpActive = (rWarp < rows);

    const int m0 = warpActive ? (rWarp + gid) : 0;
    const int m1 = warpActive ? (rWarp + gid + 8) : 0;

    __shared__ __align__(16) unsigned short sX[BN * X_STRIDE];

    float acc[NT][4];
    #pragma unroll
    for (int ni = 0; ni < NT; ni++) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }

    const int kTiles = cols >> 6; // 64-wide K tiles
    const int bpr = (format < 3) ? (cols * 2) : (cols >> 1);
    const int sShift = (format == 3) ? 4 : 5;
    const int sStride = cols >> sShift;
    const unsigned char* wRow0 = w + (size_t)m0 * bpr;
    const unsigned char* wRow1 = w + (size_t)m1 * bpr;
    const unsigned char* sRow0 = (format >= 3) ? (w + (size_t)rows * bpr + (size_t)m0 * sStride) : nullptr;
    const unsigned char* sRow1 = (format >= 3) ? (w + (size_t)rows * bpr + (size_t)m1 * sStride) : nullptr;

    for (int kt = 0; kt < kTiles; kt++) {
        const int kBase = kt << 6;

        // Cooperative uint4 load of X[bBlock..bBlock+BN, kBase..kBase+63] into sX.
        constexpr int totalChunks = BN * 8;
        for (int idx = tid; idx < totalChunks; idx += BLOCK_THREADS) {
            int bn = idx >> 3;
            int kc = idx & 7;
            int gb = bBlock + bn;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (gb < batch) {
                val = __ldg(reinterpret_cast<const uint4*>(x + (size_t)gb * cols + kBase + (kc << 3)));
            }
            *reinterpret_cast<uint4*>(&sX[bn * X_STRIDE + (kc << 3)]) = val;
        }
        __syncthreads();

        if (!warpActive) {
            __syncthreads();
            continue;
        }

        if (format == 1 || format == 2) {
            #pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                const int kOff = (ks << 4) + (lt << 1);
                const unsigned int a0 = __ldg(reinterpret_cast<const unsigned int*>(wRow0 + (kBase + kOff) * 2));
                const unsigned int a1 = __ldg(reinterpret_cast<const unsigned int*>(wRow1 + (kBase + kOff) * 2));
                const unsigned int a2 = __ldg(reinterpret_cast<const unsigned int*>(wRow0 + (kBase + kOff + 8) * 2));
                const unsigned int a3 = __ldg(reinterpret_cast<const unsigned int*>(wRow1 + (kBase + kOff + 8) * 2));
                #pragma unroll
                for (int ni = 0; ni < NT; ni++) {
                    const int sRowIdx = (ni * 8 + gid) * X_STRIDE;
                    const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&sX[sRowIdx + kOff]);
                    const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&sX[sRowIdx + kOff + 8]);
                    if (format == 1) {
                        mtc_mma_bf16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2, a3, b0, b1);
                    } else {
                        mtc_mma_f16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        } else if (format == 3) {
            #pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                const int grp = (kt << 2) + ks;
                const float sc0 = mtc_block_scale(__ldg(&sRow0[grp]), 3);
                const float sc1 = mtc_block_scale(__ldg(&sRow1[grp]), 3);
                const int kByte = (grp << 3) + lt;
                const unsigned int a0 = mtc_e2m1_pair_h2(__ldg(&wRow0[kByte]));
                const unsigned int a1 = mtc_e2m1_pair_h2(__ldg(&wRow1[kByte]));
                const unsigned int a2 = mtc_e2m1_pair_h2(__ldg(&wRow0[kByte + 4]));
                const unsigned int a3 = mtc_e2m1_pair_h2(__ldg(&wRow1[kByte + 4]));
                const int kOff = (ks << 4) + (lt << 1);
                #pragma unroll
                for (int ni = 0; ni < NT; ni++) {
                    const int sRowIdx = (ni * 8 + gid) * X_STRIDE;
                    const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&sX[sRowIdx + kOff]);
                    const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&sX[sRowIdx + kOff + 8]);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    mtc_mma_f16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    acc[ni][0] = fmaf(t0, sc0, acc[ni][0]);
                    acc[ni][1] = fmaf(t1, sc0, acc[ni][1]);
                    acc[ni][2] = fmaf(t2, sc1, acc[ni][2]);
                    acc[ni][3] = fmaf(t3, sc1, acc[ni][3]);
                }
            }
        } else {
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                const int sGrp = (kt << 1) + half;
                const float sc0 = mtc_block_scale(__ldg(&sRow0[sGrp]), 4);
                const float sc1 = mtc_block_scale(__ldg(&sRow1[sGrp]), 4);
                float t[NT][4];
                #pragma unroll
                for (int ni = 0; ni < NT; ni++) { t[ni][0] = 0.0f; t[ni][1] = 0.0f; t[ni][2] = 0.0f; t[ni][3] = 0.0f; }

                #pragma unroll
                for (int sub = 0; sub < 2; sub++) {
                    const int ks = half * 2 + sub;
                    const int kByte = ((kt << 5) + (ks << 3)) + lt;
                    const unsigned int a0 = mtc_e2m1_pair_h2(__ldg(&wRow0[kByte]));
                    const unsigned int a1 = mtc_e2m1_pair_h2(__ldg(&wRow1[kByte]));
                    const unsigned int a2 = mtc_e2m1_pair_h2(__ldg(&wRow0[kByte + 4]));
                    const unsigned int a3 = mtc_e2m1_pair_h2(__ldg(&wRow1[kByte + 4]));
                    const int kOff = (ks << 4) + (lt << 1);
                    #pragma unroll
                    for (int ni = 0; ni < NT; ni++) {
                        const int sRowIdx = (ni * 8 + gid) * X_STRIDE;
                        const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&sX[sRowIdx + kOff]);
                        const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&sX[sRowIdx + kOff + 8]);
                        mtc_mma_f16(t[ni][0], t[ni][1], t[ni][2], t[ni][3], a0, a1, a2, a3, b0, b1);
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < NT; ni++) {
                    acc[ni][0] = fmaf(t[ni][0], sc0, acc[ni][0]);
                    acc[ni][1] = fmaf(t[ni][1], sc0, acc[ni][1]);
                    acc[ni][2] = fmaf(t[ni][2], sc1, acc[ni][2]);
                    acc[ni][3] = fmaf(t[ni][3], sc1, acc[ni][3]);
                }
            }
        }
        __syncthreads();
    }

    if (!warpActive) return;
    const float mul = (format == 3) ? multiplier : 1.0f;
    #pragma unroll
    for (int ni = 0; ni < NT; ni++) {
        const int b0 = bBlock + ni * 8 + lt * 2;
        const int b1 = b0 + 1;
        if (b0 < batch) {
            y[(size_t)b0 * rows + m0] = acc[ni][0] * mul;
            y[(size_t)b0 * rows + m1] = acc[ni][2] * mul;
        }
        if (b1 < batch) {
            y[(size_t)b1 * rows + m0] = acc[ni][1] * mul;
            y[(size_t)b1 * rows + m1] = acc[ni][3] * mul;
        }
    }
}

extern "C" __global__ __launch_bounds__(64) void eos_mistral_gemm_tc_m32_n8(
    const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ x,
    float* __restrict__ y,
    int format, int rows, int cols, int batch, float multiplier)
{
    mtc_gemm_impl<2, 1>(w, x, y, format, rows, cols, batch, multiplier);
}

extern "C" __global__ __launch_bounds__(64) void eos_mistral_gemm_tc_m32_n16(
    const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ x,
    float* __restrict__ y,
    int format, int rows, int cols, int batch, float multiplier)
{
    mtc_gemm_impl<2, 2>(w, x, y, format, rows, cols, batch, multiplier);
}

extern "C" __global__ __launch_bounds__(128) void eos_mistral_gemm_tc_m64_n32(
    const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ x,
    float* __restrict__ y,
    int format, int rows, int cols, int batch, float multiplier)
{
    mtc_gemm_impl<4, 4>(w, x, y, format, rows, cols, batch, multiplier);
}
`

func init() {
	mistralTCMatMulHook = func(p *MistralProjector, wPtr, xPtr, yPtr uint64, format, rows, cols, batch int, multiplier float32) (bool, error) {
		if !mistralTCEligible(format, rows, cols, batch) {
			return false, nil
		}
		k, ok := p.mistralTCKernelsLocked()
		if !ok {
			return false, nil
		}
		xhPtr, err := p.mistralTCXHScratchLocked(batch * cols * 2)
		if err != nil {
			return false, err
		}
		if err := p.launchMistralTCLocked(k, wPtr, xPtr, yPtr, xhPtr, format, rows, cols, batch, multiplier); err != nil {
			return true, err
		}
		return true, nil
	}
}

func (p *MistralProjector) mistralTCKernelsLocked() (mistralTCKernels, bool) {
	if p.r == nil || p.r.smMajor < 8 || os.Getenv("EOS_MISTRAL_NO_TC") == "1" {
		return mistralTCKernels{failed: true}, false
	}
	mistralTCMu.Lock()
	defer mistralTCMu.Unlock()
	if k, ok := mistralTCCache[p.r.module]; ok {
		return k, !k.failed
	}
	mod, err := compileNVRTCModule(p.r, "eos_mistral_mma.cu", mistralTCSource)
	if err != nil {
		if os.Getenv("EOS_MISTRAL_TC_DEBUG") == "1" {
			fmt.Fprintf(os.Stderr, "mistral TC NVRTC compile failed: %v\n", err)
		}
		k := mistralTCKernels{failed: true}
		mistralTCCache[p.r.module] = k
		return k, false
	}
	var k mistralTCKernels
	k.mod = mod
	if routedCUDAError("eos_mistral_f32_convert_tc", p.r.d.function(&k.convert, mod, "eos_mistral_f32_convert_tc")) != nil ||
		routedCUDAError("eos_mistral_gemm_tc_m32_n8", p.r.d.function(&k.gemm32x8, mod, "eos_mistral_gemm_tc_m32_n8")) != nil ||
		routedCUDAError("eos_mistral_gemm_tc_m32_n16", p.r.d.function(&k.gemm32x16, mod, "eos_mistral_gemm_tc_m32_n16")) != nil ||
		routedCUDAError("eos_mistral_gemm_tc_m64_n32", p.r.d.function(&k.gemm64x32, mod, "eos_mistral_gemm_tc_m64_n32")) != nil {
		k.failed = true
		mistralTCCache[p.r.module] = k
		return k, false
	}
	mistralTCCache[p.r.module] = k
	return k, true
}

func (p *MistralProjector) mistralTCXHScratchLocked(xhBytes int) (uint64, error) {
	if xhBytes > mistralTCMaxScratchBytes {
		return 0, fmt.Errorf("Mistral TC scratch exceeds %d MiB (xh=%d)", mistralTCMaxScratchBytes>>20, xhBytes)
	}
	const baseCap = 4 << 20
	mistralTCMu.Lock()
	sc := mistralTCScrCache[p]
	if sc == nil || sc.r != p.r {
		sc = &mistralTCScratch{r: p.r}
		mistralTCScrCache[p] = sc
	}
	mistralTCMu.Unlock()
	if xhBytes <= sc.xhCap {
		return sc.xh, nil
	}
	nCap := baseCap
	if sc.xhCap*2 > nCap {
		nCap = sc.xhCap * 2
	}
	for nCap < xhBytes {
		nCap *= 2
	}
	if nCap > mistralTCMaxScratchBytes {
		nCap = mistralTCMaxScratchBytes
	}
	var ptr uint64
	if err := p.r.allocate(&ptr, nCap, true); err != nil {
		return 0, err
	}
	sc.xh = ptr
	sc.xhCap = nCap
	return sc.xh, nil
}

func mistralTCEligible(format, rows, cols, batch int) bool {
	if os.Getenv("EOS_MISTRAL_NO_TC") == "1" {
		return false
	}
	minBatch := 16
	if format == 4 {
		minBatch = 8
	}
	return (format == 1 || format == 2 || format == 3 || format == 4) &&
		batch >= minBatch && rows > 0 && cols > 0 && rows%16 == 0 && cols%64 == 0
}

func (p *MistralProjector) launchMistralTCLocked(k mistralTCKernels, wPtr, xPtr, yPtr, xhPtr uint64, format, rows, cols, batch int, multiplier float32) error {
	nElem := int32(batch * cols)
	mode := int32(0)
	if format == 1 {
		mode = 1
	}
	if err := p.r.gpuLaunch(k.convert, (int(nElem)+255)/256, 1, 256,
		unsafe.Pointer(&xPtr), unsafe.Pointer(&xhPtr),
		unsafe.Pointer(&nElem), unsafe.Pointer(&mode)); err != nil {
		return err
	}
	f, rr, cc, bb := int32(format), int32(rows), int32(cols), int32(batch)
	kern, bm, bn, threads := k.gemm32x8, 32, 8, 64
	if batch >= 32 {
		kern, bm, bn, threads = k.gemm64x32, 64, 32, 128
	} else if batch >= 16 {
		kern, bm, bn, threads = k.gemm32x16, 32, 16, 64
	}
	return p.r.gpuLaunch(kern, (rows+bm-1)/bm, (batch+bn-1)/bn, threads,
		unsafe.Pointer(&wPtr), unsafe.Pointer(&xhPtr), unsafe.Pointer(&yPtr),
		unsafe.Pointer(&f), unsafe.Pointer(&rr), unsafe.Pointer(&cc), unsafe.Pointer(&bb),
		unsafe.Pointer(&multiplier))
}
