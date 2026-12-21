//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"
)

type devTQ3Matrix struct {
	codes  uint64
	scales uint64
	rows   int
	cols   int
}

type hostTQ3Matrix struct {
	codes  []byte
	scales []byte
	rows   int
	cols   int
}

func (m hostTQ3Matrix) byteSize() int64 {
	return int64(len(m.codes) + len(m.scales))
}

func tq3MatrixByteSize(rows, cols int) int64 {
	return int64(rows)*int64(cols*3/8) + int64(rows)*int64(cols/64)*2
}

func nvfp4MatrixByteSize(m hostNVFP4) int64 {
	return int64(len(m.codes) + len(m.scales))
}

type tq3SM120Ops struct {
	mod               uintptr
	kGateUpSwiGLUGEMV uintptr
	kGEMV             uintptr
	kGateUpSwiGLUB    uintptr
	kGEMMB            uintptr
}

const tq3SM120CUDASrc = `
extern "C" {

__device__ __forceinline__ float tq3_half_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int exp  = (unsigned int)((h >> 10) & 31u);
    unsigned int frac = (unsigned int)(h & 1023u);
    unsigned int bits;
    if (exp == 0u) {
        if (frac == 0u) bits = sign;
        else {
            int e = -14;
            while ((frac & 0x400u) == 0u) { frac <<= 1; e--; }
            frac &= 0x3ffu;
            bits = sign | ((unsigned int)(e + 127) << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ float tq3_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float tq3_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ int tq3_unpack_elem(const unsigned char* __restrict__ cRow, int elem) {
    int bit = elem * 3;
    int v = ((int)((cRow[bit >> 3] >> (bit & 7)) & 1u))
          | (((int)((cRow[(bit + 1) >> 3] >> ((bit + 1) & 7)) & 1u)) << 1)
          | (((int)((cRow[(bit + 2) >> 3] >> ((bit + 2) & 7)) & 1u)) << 2);
    return (v & 4) ? (v - 8) : v;
}

__device__ __forceinline__ float tq3_wht32_warp(float x, int lane) {
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, x, h);
        x = (lane & h) ? (other - x) : (x + other);
    }
    return x * 0.17677669529663687f; // 1 / sqrt(32)
}

// 1) Fused Gate+Up+SwiGLU TQ3 Hadamard GEMV (reads x & computes WHT ONCE for both rows!).
// Grid: ((inter+3)/4), block: 128 (4 warps, 1 row/warp).
__global__ void glimmer_tq3_gate_up_swiglu_gemv_f32(
    const unsigned char* __restrict__ gCodes,
    const unsigned short* __restrict__ gScales,
    const unsigned char* __restrict__ uCodes,
    const unsigned short* __restrict__ uScales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int inter, int hidden)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= inter) return;
    size_t cStr = ((size_t)hidden * 3u) >> 3;
    size_t sStr = (size_t)hidden >> 6;
    const unsigned char* gc = gCodes + (size_t)r * cStr;
    const unsigned short* gs = gScales + (size_t)r * sStr;
    const unsigned char* uc = uCodes + (size_t)r * cStr;
    const unsigned short* us = uScales + (size_t)r * sStr;
    int nB = hidden >> 5;
    float gAcc = 0.0f, uAcc = 0.0f;
    for (int b = 0; b < nB; ++b) {
        int elem = (b << 5) + lane;
        float xw = tq3_wht32_warp(x[elem], lane);
        float sg = tq3_half_to_f32(gs[b >> 1]);
        float su = tq3_half_to_f32(us[b >> 1]);
        gAcc = fmaf((float)tq3_unpack_elem(gc, elem) * sg, xw, gAcc);
        uAcc = fmaf((float)tq3_unpack_elem(uc, elem) * su, xw, uAcc);
    }
    gAcc = tq3_warp_sum(gAcc);
    uAcc = tq3_warp_sum(uAcc);
    if (lane == 0) out[r] = tq3_silu(gAcc) * uAcc;
}

// 2) TQ3 Hadamard GEMV (for mlpDown).
// Grid: ((rows+3)/4), block: 128.
__global__ void glimmer_tq3_gemv_f32(
    const unsigned char* __restrict__ codes,
    const unsigned short* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows, int cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    size_t cStr = ((size_t)cols * 3u) >> 3;
    size_t sStr = (size_t)cols >> 6;
    const unsigned char* cRow = codes + (size_t)r * cStr;
    const unsigned short* sRow = scales + (size_t)r * sStr;
    int nB = cols >> 5;
    float acc = 0.0f;
    for (int b = 0; b < nB; ++b) {
        int elem = (b << 5) + lane;
        float xw = tq3_wht32_warp(x[elem], lane);
        float sc = tq3_half_to_f32(sRow[b >> 1]);
        acc = fmaf((float)tq3_unpack_elem(cRow, elem) * sc, xw, acc);
    }
    acc = tq3_warp_sum(acc);
    if (lane == 0) out[r] = acc;
}

// 3) Weight-reusing batched Gate+Up+SwiGLU TQ3 Hadamard GEMM (8-token register tile per CTA).
// Loads each 3-bit weight once across up to 8 tokens!
// Grid: ((inter+3)/4, (B+7)/8), block: 128.
__global__ void glimmer_tq3_gate_up_swiglu_batch_f32(
    const unsigned char* __restrict__ gCodes,
    const unsigned short* __restrict__ gScales,
    const unsigned char* __restrict__ uCodes,
    const unsigned short* __restrict__ uScales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int inter, int hidden, int batch)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= inter) return;
    int bStart = blockIdx.y * 8;
    int bCnt = batch - bStart;
    if (bCnt > 8) bCnt = 8;
    if (bCnt <= 0) return;

    size_t cStr = ((size_t)hidden * 3u) >> 3;
    size_t sStr = (size_t)hidden >> 6;
    const unsigned char* gc = gCodes + (size_t)r * cStr;
    const unsigned short* gs = gScales + (size_t)r * sStr;
    const unsigned char* uc = uCodes + (size_t)r * cStr;
    const unsigned short* us = uScales + (size_t)r * sStr;

    float gAcc[8], uAcc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) { gAcc[t] = 0.0f; uAcc[t] = 0.0f; }

    int nB = hidden >> 5;
    for (int b = 0; b < nB; ++b) {
        int elem = (b << 5) + lane;
        float wg = (float)tq3_unpack_elem(gc, elem) * tq3_half_to_f32(gs[b >> 1]);
        float wu = (float)tq3_unpack_elem(uc, elem) * tq3_half_to_f32(us[b >> 1]);
        for (int t = 0; t < bCnt; ++t) {
            float xw = tq3_wht32_warp(x[(size_t)(bStart + t) * hidden + elem], lane);
            gAcc[t] = fmaf(wg, xw, gAcc[t]);
            uAcc[t] = fmaf(wu, xw, uAcc[t]);
        }
    }
    for (int t = 0; t < bCnt; ++t) {
        float g = tq3_warp_sum(gAcc[t]);
        float u = tq3_warp_sum(uAcc[t]);
        if (lane == 0) out[(size_t)(bStart + t) * inter + r] = tq3_silu(g) * u;
    }
}

// 4) Weight-reusing batched TQ3 Hadamard GEMM (for mlpDown).
// Grid: ((rows+3)/4, (B+7)/8), block: 128.
__global__ void glimmer_tq3_gemm_batch_f32(
    const unsigned char* __restrict__ codes,
    const unsigned short* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows, int cols, int batch)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int bStart = blockIdx.y * 8;
    int bCnt = batch - bStart;
    if (bCnt > 8) bCnt = 8;
    if (bCnt <= 0) return;

    size_t cStr = ((size_t)cols * 3u) >> 3;
    size_t sStr = (size_t)cols >> 6;
    const unsigned char* cRow = codes + (size_t)r * cStr;
    const unsigned short* sRow = scales + (size_t)r * sStr;

    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;

    int nB = cols >> 5;
    for (int b = 0; b < nB; ++b) {
        int elem = (b << 5) + lane;
        float w = (float)tq3_unpack_elem(cRow, elem) * tq3_half_to_f32(sRow[b >> 1]);
        for (int t = 0; t < bCnt; ++t) {
            float xw = tq3_wht32_warp(x[(size_t)(bStart + t) * cols + elem], lane);
            acc[t] = fmaf(w, xw, acc[t]);
        }
    }
    for (int t = 0; t < bCnt; ++t) {
        float v = tq3_warp_sum(acc[t]);
        if (lane == 0) out[(size_t)(bStart + t) * rows + r] = v;
    }
}

} // extern "C"
`

func compileTQ3SM120Ops(d nvfp4Driver, smMajor, smMinor int) (*tq3SM120Ops, error) {
	ptx, err := compileNVRTCSourceToPTX(tq3SM120CUDASrc, "glimmer_tq3_sm120.cu", smMajor, smMinor)
	if err != nil {
		return nil, err
	}
	ptxZ := append(ptx, 0)
	var mod uintptr
	if err := cudaErr("load tq3 module", d.load(&mod, unsafe.Pointer(&ptxZ[0]))); err != nil {
		return nil, err
	}
	runtime.KeepAlive(ptxZ)
	load := func(name string) (uintptr, error) {
		nz := append([]byte(name), 0)
		var fn uintptr
		e := cudaErr("get tq3 fn "+name, d.fn(&fn, mod, &nz[0]))
		runtime.KeepAlive(nz)
		return fn, e
	}
	ops := &tq3SM120Ops{mod: mod}
	if ops.kGateUpSwiGLUGEMV, err = load("glimmer_tq3_gate_up_swiglu_gemv_f32"); err != nil {
		return nil, err
	}
	if ops.kGEMV, err = load("glimmer_tq3_gemv_f32"); err != nil {
		return nil, err
	}
	if ops.kGateUpSwiGLUB, err = load("glimmer_tq3_gate_up_swiglu_batch_f32"); err != nil {
		return nil, err
	}
	if ops.kGEMMB, err = load("glimmer_tq3_gemm_batch_f32"); err != nil {
		return nil, err
	}
	return ops, nil
}

// packNVFP4ToTQ3GS64 dequantizes an NVFP4 matrix (exact E2M1 + fixed UE4M3 subnormal)
// and packs into MSE-optimal TQ3 Hadamard gs=64 (32-pt WHT per sub-block).
func packNVFP4ToTQ3GS64(m hostNVFP4) (hostTQ3Matrix, error) {
	if m.rows <= 0 || m.cols <= 0 || m.cols%64 != 0 {
		return hostTQ3Matrix{}, fmt.Errorf("tq3 gs64: invalid NVFP4 shape %dx%d", m.rows, m.cols)
	}
	cStr := m.cols * 3 / 8
	sStr := (m.cols / 64) * 2
	codes := make([]byte, m.rows*cStr)
	scales := make([]byte, m.rows*sStr)
	const invSqrt32 = float32(0.17677669529663687)
	var ue4m3LUT [256]float32
	for i := 0; i < 256; i++ {
		ue4m3LUT[i] = DecodeUE4M3(byte(i))
	}
	var fp4LUT [16]float32
	for i := 0; i < 16; i++ {
		fp4LUT[i] = DecodeFP4E2M1(byte(i))
	}
	roundClamp := func(v float32) int {
		var q int
		if v >= 0 {
			q = int(v + 0.5)
		} else {
			q = int(v - 0.5)
		}
		if q < -4 {
			return -4
		}
		if q > 3 {
			return 3
		}
		return q
	}
	groupsPerRow := m.cols / 64
	scPerRow := m.cols / 16
	codesPerRow := m.cols / 2

	nWorkers := runtime.NumCPU()
	if nWorkers > 12 {
		nWorkers = 12
	}
	if nWorkers < 1 {
		nWorkers = 1
	}
	var wg sync.WaitGroup
	rowsPerW := (m.rows + nWorkers - 1) / nWorkers
	for w := 0; w < nWorkers; w++ {
		r0 := w * rowsPerW
		r1 := r0 + rowsPerW
		if r1 > m.rows {
			r1 = m.rows
		}
		if r0 >= r1 {
			continue
		}
		wg.Add(1)
		go func(startR, endR int) {
			defer wg.Done()
			var buf [64]float32
			for r := startR; r < endR; r++ {
				mc := m.codes[r*codesPerRow:]
				ms := m.scales[r*scPerRow:]
				oc := codes[r*cStr:]
				os := scales[r*sStr:]
				for g := 0; g < groupsPerRow; g++ {
					// Dequant 64 NVFP4 elements (4 blocks of 16).
					for sb := 0; sb < 4; sb++ {
						s := m.scale2 * ue4m3LUT[ms[g*4+sb]]
						cb := mc[(g*4+sb)*8:]
						ob := buf[sb*16:]
						for j := 0; j < 8; j++ {
							b := cb[j]
							ob[j*2] = fp4LUT[b&0x0f] * s
							ob[j*2+1] = fp4LUT[b>>4] * s
						}
					}
					// 32-pt WHT on each half.
					for half := 0; half < 2; half++ {
						h := buf[half*32 : (half+1)*32]
						for step := 1; step < 32; step <<= 1 {
							for i := 0; i < 32; i += step << 1 {
								for j := 0; j < step; j++ {
									a, b := h[i+j], h[i+j+step]
									h[i+j] = a + b
									h[i+j+step] = a - b
								}
							}
						}
						for i := 0; i < 32; i++ {
							h[i] *= invSqrt32
						}
					}
					maxAbs := float32(0)
					for i := 0; i < 64; i++ {
						a := buf[i]
						if a < 0 {
							a = -a
						}
						if a > maxAbs {
							maxAbs = a
						}
					}
					bestSc := float32(1)
					if maxAbs > 0 {
						bestErr := float32(math.MaxFloat32)
						for _, div := range [4]float32{3.2, 3.8, 4.4, 5.2} {
							cand := maxAbs / div
							inv := float32(1.0) / cand
							var sse float32
							for i := 0; i < 64; i++ {
								q := roundClamp(buf[i] * inv)
								d := buf[i] - float32(q)*cand
								sse += d * d
							}
							if sse < bestErr {
								bestErr = sse
								bestSc = cand
							}
						}
					}
					sh := floatToHalf(bestSc)
					binary.LittleEndian.PutUint16(os[g*2:], sh)
					scEff := halfToFloat(sh)
					invSc := float32(0)
					if scEff > 0 {
						invSc = 1.0 / scEff
					}
					base := g * 64
					for i := 0; i < 64; i++ {
						q := roundClamp(buf[i] * invSc)
						v := uint32(q) & 7
						bit := (base + i) * 3
						oc[bit>>3] |= byte(v&1) << uint(bit&7)
						oc[(bit+1)>>3] |= byte((v>>1)&1) << uint((bit+1)&7)
						oc[(bit+2)>>3] |= byte((v>>2)&1) << uint((bit+2)&7)
					}
				}
			}
		}(r0, r1)
	}
	wg.Wait()
	return hostTQ3Matrix{codes: codes, scales: scales, rows: m.rows, cols: m.cols}, nil
}

// planSelectiveTQ3MiddleLayers chooses the minimum number of middle layers (expanding
// outward from nLayers/2 while keeping layers [0..3] and [nLayers-4..nLayers-1] in
// untouched NVFP4) whose MLP compression saves at least shortfallBytes.
func planSelectiveTQ3MiddleLayers(nLayers int, h, inter int, shortfallBytes int64) map[int]bool {
	out := make(map[int]bool)
	if shortfallBytes <= 0 || nLayers <= 8 {
		return out
	}
	nvfp4MLP := 3 * int64(h) * int64(inter) * 9 / 16
	tq3MLP := 3 * tq3MatrixByteSize(inter, h)
	savePerLayer := nvfp4MLP - tq3MLP
	if savePerLayer <= 0 {
		return out
	}
	var order []int
	mid := nLayers / 2
	for d := 0; d < nLayers; d++ {
		if d == 0 {
			if mid >= 4 && mid < nLayers-4 {
				order = append(order, mid)
			}
			continue
		}
		if lo := mid - d; lo >= 4 && lo < nLayers-4 {
			order = append(order, lo)
		}
		if hi := mid + d; hi >= 4 && hi < nLayers-4 {
			order = append(order, hi)
		}
	}
	var saved int64
	for _, li := range order {
		out[li] = true
		saved += savePerLayer
		if saved >= shortfallBytes {
			break
		}
	}
	return out
}

func (e *SM120Engine) uploadTQ3(m hostTQ3Matrix) (devTQ3Matrix, error) {
	var out devTQ3Matrix
	if err := cudaErr("alloc tq3 codes", e.d.alloc(&out.codes, uintptr(len(m.codes)))); err != nil {
		return out, err
	}
	e.gpuUsedB += int64(len(m.codes))
	if err := cudaErr("upload tq3 codes", e.d.htoD(out.codes, unsafe.Pointer(&m.codes[0]), uintptr(len(m.codes)))); err != nil {
		return out, err
	}
	if err := cudaErr("alloc tq3 scales", e.d.alloc(&out.scales, uintptr(len(m.scales)))); err != nil {
		return out, err
	}
	e.gpuUsedB += int64(len(m.scales))
	if err := cudaErr("upload tq3 scales", e.d.htoD(out.scales, unsafe.Pointer(&m.scales[0]), uintptr(len(m.scales)))); err != nil {
		return out, err
	}
	out.rows = m.rows
	out.cols = m.cols
	return out, nil
}

func (e *SM120Engine) launchTQ3MLP(stream uintptr, dl *devLayer, xNorm, act, outH uint64, batch int) error {
	if e.tq3Ops == nil {
		return fmt.Errorf("glimmer tq3: ops not initialized")
	}
	i32 := int32(e.inter)
	h32 := int32(e.hidden)
	b32 := int32(batch)
	iBlocks := uint32((e.inter + 3) / 4)
	hBlocks := uint32((e.hidden + 3) / 4)
	if batch == 1 {
		if err := e.launchOn(stream, e.tq3Ops.kGateUpSwiGLUGEMV, iBlocks, 1, 128,
			unsafe.Pointer(&dl.tq3Gate.codes), unsafe.Pointer(&dl.tq3Gate.scales),
			unsafe.Pointer(&dl.tq3Up.codes), unsafe.Pointer(&dl.tq3Up.scales),
			unsafe.Pointer(&xNorm), unsafe.Pointer(&act),
			unsafe.Pointer(&i32), unsafe.Pointer(&h32)); err != nil {
			return err
		}
		return e.launchOn(stream, e.tq3Ops.kGEMV, hBlocks, 1, 128,
			unsafe.Pointer(&dl.tq3Down.codes), unsafe.Pointer(&dl.tq3Down.scales),
			unsafe.Pointer(&act), unsafe.Pointer(&outH),
			unsafe.Pointer(&h32), unsafe.Pointer(&i32))
	}
	gy := uint32((batch + 7) / 8)
	if err := e.launchOn(stream, e.tq3Ops.kGateUpSwiGLUB, iBlocks, gy, 128,
		unsafe.Pointer(&dl.tq3Gate.codes), unsafe.Pointer(&dl.tq3Gate.scales),
		unsafe.Pointer(&dl.tq3Up.codes), unsafe.Pointer(&dl.tq3Up.scales),
		unsafe.Pointer(&xNorm), unsafe.Pointer(&act),
		unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
		return err
	}
	return e.launchOn(stream, e.tq3Ops.kGEMMB, hBlocks, gy, 128,
		unsafe.Pointer(&dl.tq3Down.codes), unsafe.Pointer(&dl.tq3Down.scales),
		unsafe.Pointer(&act), unsafe.Pointer(&outH),
		unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&b32))
}

var _ = atomic.Int64{}
