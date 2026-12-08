package eosruntime

import (
	"fmt"
	"math"
	"runtime"
	"sync"

	"m31labs.dev/eos/runtime/backend"
)

var nvfp4E2M1Mag = [8]float32{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}

// DecodeE2M1 converts a 4-bit FP4 E2M1 nibble into float32.
func DecodeE2M1(nib byte) float32 {
	v := nvfp4E2M1Mag[nib&7]
	if nib&8 != 0 {
		return -v
	}
	return v
}

// EncodeE2M1 converts a float32 to the nearest 4-bit FP4 E2M1 nibble (round-to-nearest-even).
func EncodeE2M1(x float32) byte {
	var sign byte
	if x < 0 {
		sign = 8
		x = -x
	}
	var idx byte
	switch {
	case x <= 0.25:
		idx = 0 // 0.0 (ties at 0.25 -> even 0)
	case x < 0.75:
		idx = 1 // 0.5
	case x <= 1.25:
		idx = 2 // 1.0 (ties at 0.75, 1.25 -> even 2)
	case x < 1.75:
		idx = 3 // 1.5
	case x <= 2.5:
		idx = 4 // 2.0 (ties at 1.75, 2.5 -> even 4)
	case x < 3.5:
		idx = 5 // 3.0
	case x <= 5.0:
		idx = 6 // 4.0 (ties at 3.5, 5.0 -> even 6)
	default:
		idx = 7 // 6.0 (saturated)
	}
	if idx == 0 {
		return 0
	}
	return sign | idx
}

var ue4m3Table = func() [256]float32 {
	var tbl [256]float32
	for i := range 127 { // 0x7f is NaN; >=0x80 is negative (clamped to 0)
		exp := (i >> 3) & 15
		mant := i & 7
		if exp == 0 {
			tbl[i] = float32(mant) * float32(math.Ldexp(1.0/8.0, -6))
		} else {
			tbl[i] = (1.0 + float32(mant)/8.0) * float32(math.Ldexp(1.0, exp-7))
		}
	}
	return tbl
}()

// DecodeUE4M3 converts an unsigned OCP FP8 E4M3 byte (0x00..0x7e) into float32.
func DecodeUE4M3(b byte) float32 {
	return ue4m3Table[b]
}

// EncodeUE4M3 encodes a non-negative float32 into the nearest valid unsigned E4M3 byte (0x00..0x7e).
func EncodeUE4M3(v float32) byte {
	if !(v > 0) {
		return 0
	}
	if v >= 448.0 {
		return 0x7e
	}
	// Binary search over sorted finite UE4M3 table [0..0x7e] (127 entries).
	lo, hi := 0, 0x7e
	for lo < hi {
		mid := (lo + hi + 1) >> 1
		if ue4m3Table[mid] <= v {
			lo = mid
		} else {
			hi = mid - 1
		}
	}
	if lo < 0x7e {
		dLo := v - ue4m3Table[lo]
		dHi := ue4m3Table[lo+1] - v
		if dHi < dLo || (dHi == dLo && (lo&1) != 0) {
			return byte(lo + 1)
		}
	}
	return byte(lo)
}

const nvfp4ScaleDenom = 448.0 * 6.0 // UE4M3 max (448) * E2M1 max (6) = 2688

func parallelNVFP4Workers(elements, chunks int) int {
	workers := min(runtime.GOMAXPROCS(0), chunks)
	if workers < 2 || elements < 65536 {
		return 1
	}
	return workers
}

// QuantizeF32ToNVFP4 quantizes row-major [rows, cols] float32 weights into Blackwell NVFP4 format.
func QuantizeF32ToNVFP4(rows, cols int, src []float32) (backend.NVFP4Projection, error) {
	if rows <= 0 || cols <= 0 || cols%64 != 0 || len(src) != rows*cols {
		return backend.NVFP4Projection{}, fmt.Errorf("invalid NVFP4 geometry rows=%d cols=%d len=%d", rows, cols, len(src))
	}
	workers := parallelNVFP4Workers(len(src), rows)
	var maxAbs float32
	if workers == 1 {
		for _, v := range src {
			if a := float32(math.Abs(float64(v))); a > maxAbs {
				maxAbs = a
			}
		}
	} else {
		localMax := make([]float32, workers)
		var wg sync.WaitGroup
		wg.Add(workers)
		for w := range workers {
			start := w * len(src) / workers
			end := (w + 1) * len(src) / workers
			go func(idx, s, e int) {
				defer wg.Done()
				var m float32
				for _, v := range src[s:e] {
					if a := float32(math.Abs(float64(v))); a > m {
						m = a
					}
				}
				localMax[idx] = m
			}(w, start, end)
		}
		wg.Wait()
		for _, m := range localMax {
			if m > maxAbs {
				maxAbs = m
			}
		}
	}
	globalScale := float32(1.0)
	if maxAbs > 0 {
		globalScale = maxAbs / nvfp4ScaleDenom
	}
	groups := cols / backend.NVFP4GroupSize
	codes := make([]byte, rows*(cols/2))
	scales := make([]byte, rows*groups)

	quantizeRows := func(startRow, endRow int) {
		for r := startRow; r < endRow; r++ {
			rowSrc := src[r*cols : (r+1)*cols]
			rowCodes := codes[r*(cols/2) : (r+1)*(cols/2)]
			rowScales := scales[r*groups : (r+1)*groups]
			for g := range groups {
				base := g * backend.NVFP4GroupSize
				var gMax float32
				for i := range backend.NVFP4GroupSize {
					if a := float32(math.Abs(float64(rowSrc[base+i]))); a > gMax {
						gMax = a
					}
				}
				sb := EncodeUE4M3(gMax / (6.0 * globalScale))
				rowScales[g] = sb
				effScale := globalScale * DecodeUE4M3(sb)
				if effScale == 0 {
					continue
				}
				inv := 1.0 / effScale
				cBase := g * (backend.NVFP4GroupSize / 2)
				for i := range backend.NVFP4GroupSize / 2 {
					n0 := EncodeE2M1(rowSrc[base+2*i] * inv)
					n1 := EncodeE2M1(rowSrc[base+2*i+1] * inv)
					rowCodes[cBase+i] = n0 | (n1 << 4)
				}
			}
		}
	}

	if workers == 1 {
		quantizeRows(0, rows)
	} else {
		var wg sync.WaitGroup
		wg.Add(workers)
		for w := range workers {
			sr := w * rows / workers
			er := (w + 1) * rows / workers
			go func(s, e int) {
				defer wg.Done()
				quantizeRows(s, e)
			}(sr, er)
		}
		wg.Wait()
	}
	return backend.NVFP4Projection{
		Rows:        rows,
		Cols:        cols,
		Codes:       codes,
		Scales:      scales,
		GlobalScale: globalScale,
	}, nil
}

// QuantizeBF16ToNVFP4 quantizes little-endian BF16 [rows, cols] weights into Blackwell NVFP4 format.
func QuantizeBF16ToNVFP4(rows, cols int, bf16 []byte) (backend.NVFP4Projection, error) {
	if rows <= 0 || cols <= 0 || len(bf16) != 2*rows*cols {
		return backend.NVFP4Projection{}, fmt.Errorf("invalid BF16 NVFP4 geometry rows=%d cols=%d bytes=%d", rows, cols, len(bf16))
	}
	f32 := make([]float32, rows*cols)
	workers := parallelNVFP4Workers(len(f32), rows)
	if workers == 1 {
		for i := range f32 {
			f32[i] = dflashBF16ToF32(bf16[2*i:])
		}
	} else {
		var wg sync.WaitGroup
		wg.Add(workers)
		for w := range workers {
			start := w * len(f32) / workers
			end := (w + 1) * len(f32) / workers
			go func(s, e int) {
				defer wg.Done()
				for i := s; i < e; i++ {
					f32[i] = dflashBF16ToF32(bf16[2*i:])
				}
			}(start, end)
		}
		wg.Wait()
	}
	return QuantizeF32ToNVFP4(rows, cols, f32)
}

// QuantizeXToNVFP4 quantizes an activation vector [cols] into Blackwell NVFP4 format.
func QuantizeXToNVFP4(x []float32) (codes []byte, scales []byte, globalScale float32) {
	cols := len(x)
	groups := cols / backend.NVFP4GroupSize
	codes = make([]byte, cols/2)
	scales = make([]byte, groups)
	var maxAbs float32
	for _, v := range x {
		if a := float32(math.Abs(float64(v))); a > maxAbs {
			maxAbs = a
		}
	}
	globalScale = 1.0
	if maxAbs > 0 {
		globalScale = maxAbs / nvfp4ScaleDenom
	}
	for g := range groups {
		base := g * backend.NVFP4GroupSize
		var gMax float32
		for i := range backend.NVFP4GroupSize {
			if a := float32(math.Abs(float64(x[base+i]))); a > gMax {
				gMax = a
			}
		}
		sb := EncodeUE4M3(gMax / (6.0 * globalScale))
		scales[g] = sb
		effScale := globalScale * DecodeUE4M3(sb)
		if effScale == 0 {
			continue
		}
		inv := 1.0 / effScale
		cBase := g * (backend.NVFP4GroupSize / 2)
		for i := range backend.NVFP4GroupSize / 2 {
			n0 := EncodeE2M1(x[base+2*i] * inv)
			n1 := EncodeE2M1(x[base+2*i+1] * inv)
			codes[cBase+i] = n0 | (n1 << 4)
		}
	}
	return codes, scales, globalScale
}

// MatVecNVFP4PreQuantized computes dst = (W * X) * (W.GlobalScale * xGlobalScale)
// using exact E2M1 values and UE4M3 block-16 scales for both W and X.
func MatVecNVFP4PreQuantized(dst []float32, w backend.NVFP4Projection, xCodes, xScales []byte, xGlobalScale float32) {
	groups := w.Cols / backend.NVFP4GroupSize
	bytesPerRow := w.Cols / 2
	outScale := w.GlobalScale * xGlobalScale
	for r := range w.Rows {
		wCodeRow := w.Codes[r*bytesPerRow : (r+1)*bytesPerRow]
		wScaleRow := w.Scales[r*groups : (r+1)*groups]
		var sum float32
		for g := range groups {
			ws := DecodeUE4M3(wScaleRow[g])
			xs := DecodeUE4M3(xScales[g])
			var gDot float32
			cBase := g * (backend.NVFP4GroupSize / 2)
			for i := range backend.NVFP4GroupSize / 2 {
				wb := wCodeRow[cBase+i]
				xb := xCodes[cBase+i]
				gDot += DecodeE2M1(wb&0xf) * DecodeE2M1(xb&0xf)
				gDot += DecodeE2M1(wb>>4) * DecodeE2M1(xb>>4)
			}
			sum += gDot * (ws * xs)
		}
		dst[r] = sum * outScale
	}
}

// MatVecNVFP4 quantizes x to NVFP4 and evaluates MatVecNVFP4PreQuantized.
func MatVecNVFP4(dst []float32, w backend.NVFP4Projection, x []float32) {
	xc, xs, xg := QuantizeXToNVFP4(x[:w.Cols])
	MatVecNVFP4PreQuantized(dst, w, xc, xs, xg)
}

// MatVecNVFP4Deq multiplies dequantized NVFP4 weights against float32 activations directly.
func MatVecNVFP4Deq(dst []float32, w backend.NVFP4Projection, x []float32) {
	groups := w.Cols / backend.NVFP4GroupSize
	bytesPerRow := w.Cols / 2
	for r := range w.Rows {
		wCodeRow := w.Codes[r*bytesPerRow : (r+1)*bytesPerRow]
		wScaleRow := w.Scales[r*groups : (r+1)*groups]
		var sum float32
		for g := range groups {
			ws := w.GlobalScale * DecodeUE4M3(wScaleRow[g])
			var gDot float32
			xBase := g * backend.NVFP4GroupSize
			cBase := g * (backend.NVFP4GroupSize / 2)
			for i := range backend.NVFP4GroupSize / 2 {
				wb := wCodeRow[cBase+i]
				gDot += DecodeE2M1(wb&0xf)*x[xBase+2*i] + DecodeE2M1(wb>>4)*x[xBase+2*i+1]
			}
			sum += gDot * ws
		}
		dst[r] = sum
	}
}
