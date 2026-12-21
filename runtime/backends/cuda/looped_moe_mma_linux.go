//go:build linux && (amd64 || arm64)

package cuda

import (
	"fmt"
	"os"
	"sync"
	"unsafe"
)

type loopedTCKernels struct {
	mod       uintptr
	convert   uintptr // eos_looped_f32_to_f16
	gemm32x8  uintptr // eos_looped_q4_gemm_tc_m32_n8
	gemm32x16 uintptr // eos_looped_q4_gemm_tc_m32_n16
	gemm64x32 uintptr // eos_looped_q4_gemm_tc_m64_n32
	failed    bool
}

type loopedTCScratch struct {
	r     *RoutedQ4
	xh    uint64
	xhCap int
}

var (
	loopedTCMu       sync.Mutex
	loopedTCCache    = map[uintptr]loopedTCKernels{}
	loopedTCScrCache = map[*RoutedQ4]*loopedTCScratch{}
)

// Compile-time CUDA C++ source for sm_80+ Tensor Core LoopedMoE Q4 GEMM.
// Layout matches eos_looped_q4_mmatvec_add exactly:
//   weightQ4: codes[rows * (cols/2)] (low nibble first, value = nib - 8),
//             followed by FP32 scales[rows * (cols/64)] (group = 64).
//   xBatch:   [batch, cols] float32 (converted once to FP16)
//   dstBatch: [batch, rows] float32
//   bias:     optional [rows] float32 (may be null)
//   accum:    0 overwrite, 1 accumulate
// Unscaled integer nibbles (-8..7) are exact in FP16; each 64-wide group's FP32
// scale is multiplied onto the 4-MMA FP32 partial accumulator, so extreme scales
// never overflow or underflow FP16.
const loopedTCSource = `
__device__ __forceinline__ unsigned short ltc_f32_to_f16_bits(float v) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
}

// Convert signed 4-bit value (nib - 8 in -8..7) to exact IEEE FP16 bits.
__device__ __forceinline__ unsigned short ltc_q4_to_f16_bits(unsigned int nib) {
    int v = (int)(nib & 15u) - 8;
    return ltc_f32_to_f16_bits((float)v);
}

// Decode low byte (2 Q4 nibbles) into packed half2 uint32.
__device__ __forceinline__ unsigned int ltc_q4_pair_h2(unsigned int byteVal) {
    unsigned int lo = ltc_q4_to_f16_bits(byteVal & 15u);
    unsigned int hi = ltc_q4_to_f16_bits((byteVal >> 4) & 15u);
    return lo | (hi << 16);
}

__device__ __forceinline__ void ltc_mma_f16(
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

extern "C" __global__ __launch_bounds__(256) void eos_looped_f32_to_f16(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = ltc_f32_to_f16_bits(src[i]);
}

template<int NW, int NT>
__device__ __forceinline__ void ltc_q4_gemm_impl(
    const unsigned char* __restrict__ weightQ4,
    const unsigned short* __restrict__ xH,
    float* __restrict__ dstBatch,
    const float* __restrict__ bias,
    int rows, int cols, int batch, int accum)
{
    constexpr int BLOCK_THREADS = NW * 32;
    constexpr int BM = NW * 16;
    constexpr int BN = NT * 8;
    constexpr int X_STRIDE = 72; // uint16 elements (144 bytes, 16-byte aligned)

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

    const int bpr = cols >> 1;
    const int nGroups = cols >> 6;
    const unsigned char* cRow0 = weightQ4 + (size_t)m0 * bpr;
    const unsigned char* cRow1 = weightQ4 + (size_t)m1 * bpr;
    const float* scalesBase = reinterpret_cast<const float*>(weightQ4 + (size_t)rows * bpr);
    const float* sRow0 = scalesBase + (size_t)m0 * nGroups;
    const float* sRow1 = scalesBase + (size_t)m1 * nGroups;

    for (int g = 0; g < nGroups; g++) {
        const int kBase = g << 6;

        // Cooperative uint4 load of X[bBlock..bBlock+BN, kBase..kBase+63] into sX.
        constexpr int totalChunks = BN * 8;
        for (int idx = tid; idx < totalChunks; idx += BLOCK_THREADS) {
            int bn = idx >> 3;
            int kc = idx & 7;
            int gb = bBlock + bn;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (gb < batch) {
                val = __ldg(reinterpret_cast<const uint4*>(xH + (size_t)gb * cols + kBase + (kc << 3)));
            }
            *reinterpret_cast<uint4*>(&sX[bn * X_STRIDE + (kc << 3)]) = val;
        }
        __syncthreads();

        if (!warpActive) {
            __syncthreads();
            continue;
        }

        const float sc0 = __ldg(&sRow0[g]);
        const float sc1 = __ldg(&sRow1[g]);

        float t[NT][4];
        #pragma unroll
        for (int ni = 0; ni < NT; ni++) {
            t[ni][0] = 0.0f; t[ni][1] = 0.0f; t[ni][2] = 0.0f; t[ni][3] = 0.0f;
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            const int kByte = (g << 5) + (ks << 3) + lt;
            const unsigned int a0 = ltc_q4_pair_h2(__ldg(&cRow0[kByte]));
            const unsigned int a1 = ltc_q4_pair_h2(__ldg(&cRow1[kByte]));
            const unsigned int a2 = ltc_q4_pair_h2(__ldg(&cRow0[kByte + 4]));
            const unsigned int a3 = ltc_q4_pair_h2(__ldg(&cRow1[kByte + 4]));
            const int kOff = (ks << 4) + (lt << 1);
            #pragma unroll
            for (int ni = 0; ni < NT; ni++) {
                const int sRowIdx = (ni * 8 + gid) * X_STRIDE;
                const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&sX[sRowIdx + kOff]);
                const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&sX[sRowIdx + kOff + 8]);
                ltc_mma_f16(t[ni][0], t[ni][1], t[ni][2], t[ni][3], a0, a1, a2, a3, b0, b1);
            }
        }
        #pragma unroll
        for (int ni = 0; ni < NT; ni++) {
            acc[ni][0] = fmaf(t[ni][0], sc0, acc[ni][0]);
            acc[ni][1] = fmaf(t[ni][1], sc0, acc[ni][1]);
            acc[ni][2] = fmaf(t[ni][2], sc1, acc[ni][2]);
            acc[ni][3] = fmaf(t[ni][3], sc1, acc[ni][3]);
        }
        __syncthreads();
    }

    if (!warpActive) return;
    const float bias0 = (bias != 0) ? __ldg(&bias[m0]) : 0.0f;
    const float bias1 = (bias != 0) ? __ldg(&bias[m1]) : 0.0f;

    #pragma unroll
    for (int ni = 0; ni < NT; ni++) {
        const int b0 = bBlock + ni * 8 + lt * 2;
        const int b1 = b0 + 1;
        if (b0 < batch) {
            float v0 = acc[ni][0] + bias0;
            float v2 = acc[ni][2] + bias1;
            float* d = dstBatch + (size_t)b0 * rows;
            if (accum == 1) { d[m0] += v0; d[m1] += v2; }
            else { d[m0] = v0; d[m1] = v2; }
        }
        if (b1 < batch) {
            float v1 = acc[ni][1] + bias0;
            float v3 = acc[ni][3] + bias1;
            float* d = dstBatch + (size_t)b1 * rows;
            if (accum == 1) { d[m0] += v1; d[m1] += v3; }
            else { d[m0] = v1; d[m1] = v3; }
        }
    }
}

extern "C" __global__ __launch_bounds__(64) void eos_looped_q4_gemm_tc_m32_n8(
    const unsigned char* __restrict__ weightQ4,
    const unsigned short* __restrict__ xH,
    float* __restrict__ dstBatch,
    const float* __restrict__ bias,
    int rows, int cols, int batch, int accum)
{
    ltc_q4_gemm_impl<2, 1>(weightQ4, xH, dstBatch, bias, rows, cols, batch, accum);
}

extern "C" __global__ __launch_bounds__(64) void eos_looped_q4_gemm_tc_m32_n16(
    const unsigned char* __restrict__ weightQ4,
    const unsigned short* __restrict__ xH,
    float* __restrict__ dstBatch,
    const float* __restrict__ bias,
    int rows, int cols, int batch, int accum)
{
    ltc_q4_gemm_impl<2, 2>(weightQ4, xH, dstBatch, bias, rows, cols, batch, accum);
}

extern "C" __global__ __launch_bounds__(128) void eos_looped_q4_gemm_tc_m64_n32(
    const unsigned char* __restrict__ weightQ4,
    const unsigned short* __restrict__ xH,
    float* __restrict__ dstBatch,
    const float* __restrict__ bias,
    int rows, int cols, int batch, int accum)
{
    ltc_q4_gemm_impl<4, 4>(weightQ4, xH, dstBatch, bias, rows, cols, batch, accum);
}
`

func init() {
	loopedQ4TCBatchHook = func(r *RoutedQ4, weightQ4, xBatch, dstBatch, bias uint64, rows, cols, batch, accum int) (bool, error) {
		if !loopedQ4TCEligible(r, rows, cols, batch) {
			return false, nil
		}
		k, ok := loadLoopedTCKernelsLocked(r)
		if !ok {
			return false, nil
		}
		xhPtr, err := ensureLoopedTCScratchLocked(r, batch*cols*2)
		if err != nil {
			return false, err
		}
		if err := launchLoopedQ4TCLocked(r, k, weightQ4, xBatch, xhPtr, dstBatch, bias, rows, cols, batch, accum); err != nil {
			return true, err
		}
		return true, nil
	}
}

func loopedQ4TCEligible(r *RoutedQ4, rows, cols, batch int) bool {
	if r == nil || r.smMajor < 8 || os.Getenv("EOS_LOOPED_NO_TC") == "1" {
		return false
	}
	return batch >= 8 && rows > 0 && cols > 0 && rows%16 == 0 && cols%64 == 0
}

func loadLoopedTCKernelsLocked(r *RoutedQ4) (loopedTCKernels, bool) {
	if r == nil || r.smMajor < 8 || os.Getenv("EOS_LOOPED_NO_TC") == "1" {
		return loopedTCKernels{failed: true}, false
	}
	loopedTCMu.Lock()
	defer loopedTCMu.Unlock()
	if k, ok := loopedTCCache[r.module]; ok {
		return k, !k.failed
	}
	mod, err := compileNVRTCModule(r, "eos_looped_q4_mma.cu", loopedTCSource)
	if err != nil {
		if os.Getenv("EOS_LOOPED_TC_DEBUG") == "1" {
			fmt.Fprintf(os.Stderr, "looped Q4 TC NVRTC compile failed: %v\n", err)
		}
		k := loopedTCKernels{failed: true}
		loopedTCCache[r.module] = k
		return k, false
	}
	var k loopedTCKernels
	k.mod = mod
	if routedCUDAError("eos_looped_f32_to_f16", r.d.function(&k.convert, mod, "eos_looped_f32_to_f16")) != nil ||
		routedCUDAError("eos_looped_q4_gemm_tc_m32_n8", r.d.function(&k.gemm32x8, mod, "eos_looped_q4_gemm_tc_m32_n8")) != nil ||
		routedCUDAError("eos_looped_q4_gemm_tc_m32_n16", r.d.function(&k.gemm32x16, mod, "eos_looped_q4_gemm_tc_m32_n16")) != nil ||
		routedCUDAError("eos_looped_q4_gemm_tc_m64_n32", r.d.function(&k.gemm64x32, mod, "eos_looped_q4_gemm_tc_m64_n32")) != nil {
		k.failed = true
		loopedTCCache[r.module] = k
		return k, false
	}
	loopedTCCache[r.module] = k
	return k, true
}

func ensureLoopedTCScratchLocked(r *RoutedQ4, xhBytes int) (uint64, error) {
	const maxBytes = 64 << 20
	if xhBytes > maxBytes {
		return 0, fmt.Errorf("looped Q4 TC scratch exceeds 64 MiB (need %d)", xhBytes)
	}
	loopedTCMu.Lock()
	sc := loopedTCScrCache[r]
	if sc == nil {
		sc = &loopedTCScratch{r: r}
		loopedTCScrCache[r] = sc
	}
	loopedTCMu.Unlock()
	if xhBytes <= sc.xhCap {
		return sc.xh, nil
	}
	nCap := 4 << 20
	if sc.xhCap*2 > nCap {
		nCap = sc.xhCap * 2
	}
	for nCap < xhBytes {
		nCap *= 2
	}
	if nCap > maxBytes {
		nCap = maxBytes
	}
	var ptr uint64
	if err := r.allocate(&ptr, nCap, true); err != nil {
		return 0, err
	}
	sc.xh = ptr
	sc.xhCap = nCap
	return sc.xh, nil
}

func launchLoopedQ4TCLocked(r *RoutedQ4, k loopedTCKernels, weightQ4, xBatch, xhPtr, dstBatch, bias uint64, rows, cols, batch, accum int) error {
	nElem := int32(batch * cols)
	if err := r.gpuLaunch(k.convert, (int(nElem)+255)/256, 1, 256,
		unsafe.Pointer(&xBatch), unsafe.Pointer(&xhPtr), unsafe.Pointer(&nElem)); err != nil {
		return err
	}
	rr, cc, bb, aa := int32(rows), int32(cols), int32(batch), int32(accum)
	kern, bm, bn, threads := k.gemm32x8, 32, 8, 64
	if batch >= 32 {
		kern, bm, bn, threads = k.gemm64x32, 64, 32, 128
	} else if batch >= 16 {
		kern, bm, bn, threads = k.gemm32x16, 32, 16, 64
	}
	return r.gpuLaunch(kern, (rows+bm-1)/bm, (batch+bn-1)/bn, threads,
		unsafe.Pointer(&weightQ4), unsafe.Pointer(&xhPtr), unsafe.Pointer(&dstBatch),
		unsafe.Pointer(&bias), unsafe.Pointer(&rr), unsafe.Pointer(&cc), unsafe.Pointer(&bb), unsafe.Pointer(&aa))
}
