package backend

import (
	"math"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
)

var (
	simdAVX2FMA bool
	simdNEON    bool
	forceScalar atomic.Bool
)

func init() {
	if os.Getenv("EOS_GEMV_SCALAR") == "1" {
		forceScalar.Store(true)
	}
}

// SetGEMVScalarOverride forces scalar reference GEMV/Dot paths when enabled (for tests/benchmarks).
// Returns the previous override value.
func SetGEMVScalarOverride(scalar bool) bool {
	return forceScalar.Swap(scalar)
}

func useSIMD() bool {
	return !forceScalar.Load() && (simdAVX2FMA || simdNEON)
}

// SIMDAccelerationInfo reports active CPU SIMD backend flags.
func SIMDAccelerationInfo() string {
	if forceScalar.Load() {
		return "scalar (forced)"
	}
	if simdAVX2FMA {
		return "avx2+fma"
	}
	if simdNEON {
		return "neon"
	}
	return "scalar"
}

type q4QuantScratch struct {
	xEven   []int8
	xOdd    []int8
	xScales []float32
	xSums   []int32
}

type q8QuantScratch struct {
	xq      []int8
	xScales []float32
}

var q4ScratchPool = sync.Pool{
	New: func() any { return &q4QuantScratch{} },
}

var q8ScratchPool = sync.Pool{
	New: func() any { return &q8QuantScratch{} },
}

func clampInt8Sym(v float64) int8 {
	q := int(math.Round(v))
	if q > 127 {
		return 127
	}
	if q < -127 {
		return -127
	}
	return int8(q)
}

func quantizeXForQ4(x []float32, gs int, s *q4QuantScratch) {
	cols := len(x)
	groups := cols / gs
	half := cols / 2
	if cap(s.xEven) < half {
		s.xEven = make([]int8, half)
	} else {
		s.xEven = s.xEven[:half]
	}
	if cap(s.xOdd) < half {
		s.xOdd = make([]int8, half)
	} else {
		s.xOdd = s.xOdd[:half]
	}
	if cap(s.xScales) < groups {
		s.xScales = make([]float32, groups)
	} else {
		s.xScales = s.xScales[:groups]
	}
	if cap(s.xSums) < groups {
		s.xSums = make([]int32, groups)
	} else {
		s.xSums = s.xSums[:groups]
	}

	halfGS := gs / 2
	for g := 0; g < groups; g++ {
		base := g * gs
		xg := x[base : base+gs]
		var maxAbs float32
		for i := 0; i < gs; i++ {
			v := xg[i]
			if v < 0 {
				v = -v
			}
			if v > maxAbs {
				maxAbs = v
			}
		}
		hBase := g * halfGS
		xEvenG := s.xEven[hBase : hBase+halfGS]
		xOddG := s.xOdd[hBase : hBase+halfGS]
		if maxAbs == 0 {
			for k := 0; k < halfGS; k++ {
				xEvenG[k] = 0
				xOddG[k] = 0
			}
			s.xScales[g] = 0
			s.xSums[g] = 0
			continue
		}
		scale := maxAbs / 127.0
		inv := float64(1.0 / scale)
		var gSum int32
		for k := 0; k < halfGS; k++ {
			qe := clampInt8Sym(float64(xg[2*k]) * inv)
			qo := clampInt8Sym(float64(xg[2*k+1]) * inv)
			xEvenG[k] = qe
			xOddG[k] = qo
			gSum += int32(qe) + int32(qo)
		}
		s.xScales[g] = scale
		s.xSums[g] = gSum
	}
}

func quantizeXForQ8(x []float32, gs int, s *q8QuantScratch) {
	cols := len(x)
	groups := cols / gs
	if cap(s.xq) < cols {
		s.xq = make([]int8, cols)
	} else {
		s.xq = s.xq[:cols]
	}
	if cap(s.xScales) < groups {
		s.xScales = make([]float32, groups)
	} else {
		s.xScales = s.xScales[:groups]
	}

	for g := 0; g < groups; g++ {
		base := g * gs
		xg := x[base : base+gs]
		xqG := s.xq[base : base+gs]
		var maxAbs float32
		for i := 0; i < gs; i++ {
			v := xg[i]
			if v < 0 {
				v = -v
			}
			if v > maxAbs {
				maxAbs = v
			}
		}
		if maxAbs == 0 {
			for i := 0; i < gs; i++ {
				xqG[i] = 0
			}
			s.xScales[g] = 0
			continue
		}
		scale := maxAbs / 127.0
		inv := float64(1.0 / scale)
		for i := 0; i < gs; i++ {
			xqG[i] = clampInt8Sym(float64(xg[i]) * inv)
		}
		s.xScales[g] = scale
	}
}

// DotF32 returns the dot product of a and b (len must match; uses min(len(a), len(b))).
func DotF32(a, b []float32) float32 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	if n <= 0 {
		return 0
	}
	if !forceScalar.Load() && (simdAVX2FMA || simdNEON) && n >= 8 {
		return dotF32RowArch(a[:n], b[:n])
	}
	return dotF32Scalar(a[:n], b[:n])
}

func dotF32Scalar(a, b []float32) float32 {
	var sum float32
	for i := 0; i < len(a); i++ {
		sum += a[i] * b[i]
	}
	return sum
}

func gemvWorkers(rows, cols int) int {
	if rows < 64 || rows*cols < 262144 {
		return 1
	}
	w := runtime.GOMAXPROCS(0)
	if w > 8 {
		w = 8
	}
	if w > rows/16 {
		w = rows / 16
	}
	if w < 1 {
		return 1
	}
	return w
}

// MatVecF32 computes dst = weight * x (+ bias if non-nil), where weight is row-major [rows, cols].
func MatVecF32(dst, weight, x, bias []float32, rows, cols int) {
	if rows <= 0 || cols <= 0 {
		return
	}
	if forceScalar.Load() || !(simdAVX2FMA || simdNEON) || cols < 8 {
		matVecF32ScalarRange(dst, weight, x, bias, 0, rows, cols)
		return
	}
	workers := gemvWorkers(rows, cols)
	if workers <= 1 {
		matVecF32SIMDRange(dst, weight, x, bias, 0, rows, cols)
		return
	}
	chunk := ((rows + workers - 1) / workers)
	chunk = ((chunk + 3) / 4) * 4
	if chunk < 4 {
		chunk = 4
	}
	var wg sync.WaitGroup
	for rStart := 0; rStart < rows; rStart += chunk {
		rEnd := rStart + chunk
		if rEnd > rows {
			rEnd = rows
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			matVecF32SIMDRange(dst, weight, x, bias, start, end, cols)
		}(rStart, rEnd)
	}
	wg.Wait()
}

func matVecF32ScalarRange(dst, weight, x, bias []float32, rStart, rEnd, cols int) {
	for r := rStart; r < rEnd; r++ {
		row := weight[r*cols : (r+1)*cols]
		var sum float32
		for c := 0; c < cols; c++ {
			sum += row[c] * x[c]
		}
		if bias != nil {
			sum += bias[r]
		}
		dst[r] = sum
	}
}

// MatVecQ8 computes dst = dequant(q8, scales) * x (+ bias if non-nil).
func MatVecQ8(dst []float32, q8 []int8, scales, x, bias []float32, rows, cols, groupSize int) {
	if rows <= 0 || cols <= 0 {
		return
	}
	if groupSize <= 0 {
		groupSize = 64
	}
	if forceScalar.Load() || !simdAVX2FMA || groupSize != 64 || cols < 64 || cols%64 != 0 {
		matVecQ8Scalar(dst, q8, scales, x, bias, rows, cols, groupSize)
		return
	}
	sc := q8ScratchPool.Get().(*q8QuantScratch)
	quantizeXForQ8(x[:cols], groupSize, sc)

	workers := gemvWorkers(rows, cols)
	if workers <= 1 {
		matVecQ8SIMDRange(dst, q8, scales, sc.xq, sc.xScales, bias, 0, rows, cols, groupSize)
		q8ScratchPool.Put(sc)
		return
	}
	chunk := (rows + workers - 1) / workers
	chunk = ((chunk + 1) / 2) * 2
	if chunk < 2 {
		chunk = 2
	}
	var wg sync.WaitGroup
	for rStart := 0; rStart < rows; rStart += chunk {
		rEnd := rStart + chunk
		if rEnd > rows {
			rEnd = rows
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			matVecQ8SIMDRange(dst, q8, scales, sc.xq, sc.xScales, bias, start, end, cols, groupSize)
		}(rStart, rEnd)
	}
	wg.Wait()
	q8ScratchPool.Put(sc)
}

func matVecQ8Scalar(dst []float32, q8 []int8, scales, x, bias []float32, rows, cols, gs int) {
	groupsPerRow := (cols + gs - 1) / gs
	for r := 0; r < rows; r++ {
		qRow := q8[r*cols : (r+1)*cols]
		scaleBase := r * groupsPerRow
		var sum float32
		for g := 0; g < groupsPerRow; g++ {
			scale := scales[scaleBase+g]
			if scale == 0 {
				continue
			}
			start := g * gs
			end := start + gs
			if end > cols {
				end = cols
			}
			var gSum float32
			for c := start; c < end; c++ {
				gSum += float32(qRow[c]) * x[c]
			}
			sum += gSum * scale
		}
		if bias != nil {
			sum += bias[r]
		}
		dst[r] = sum
	}
}

// CopyQ4MatVecInput keeps the activation rounding used by the CPU Q4 matvec
// when the same weights are evaluated by a device kernel taking float32 input.
func CopyQ4MatVecInput(dst, x []float32, groupSize int) {
	if groupSize <= 0 {
		groupSize = 64
	}
	if !Q4MatVecQuantizesInput(len(x), groupSize) {
		copy(dst, x)
		return
	}
	scratch := q4ScratchPool.Get().(*q4QuantScratch)
	quantizeXForQ4(x, groupSize, scratch)
	for i, scale := range scratch.xScales {
		start := i * (groupSize / 2)
		for j := start; j < start+groupSize/2; j++ {
			dst[2*j] = float32(scratch.xEven[j]) * scale
			dst[2*j+1] = float32(scratch.xOdd[j]) * scale
		}
	}
	q4ScratchPool.Put(scratch)
}

// Q4MatVecQuantizesInput reports whether the active CPU Q4 path rounds
// activations to signed eight bits per group before projection.
func Q4MatVecQuantizesInput(cols, groupSize int) bool {
	return !forceScalar.Load() && simdAVX2FMA && groupSize == 64 && cols >= 64 && cols%64 == 0
}

// MatVecQ4 computes dst = dequant(q4, scales) * x (+ bias if non-nil).
func MatVecQ4(dst []float32, q4 []byte, scales, x, bias []float32, rows, cols, groupSize int) {
	if rows <= 0 || cols <= 0 {
		return
	}
	if groupSize <= 0 {
		groupSize = 64
	}
	if !Q4MatVecQuantizesInput(cols, groupSize) {
		matVecQ4Scalar(dst, q4, scales, x, bias, rows, cols, groupSize)
		return
	}
	sc := q4ScratchPool.Get().(*q4QuantScratch)
	quantizeXForQ4(x[:cols], groupSize, sc)

	workers := gemvWorkers(rows, cols)
	if workers <= 1 {
		matVecQ4SIMDRange(dst, q4, scales, sc.xEven, sc.xOdd, sc.xScales, sc.xSums, bias, 0, rows, cols, groupSize)
		q4ScratchPool.Put(sc)
		return
	}
	chunk := (rows + workers - 1) / workers
	chunk = ((chunk + 1) / 2) * 2
	if chunk < 2 {
		chunk = 2
	}
	var wg sync.WaitGroup
	for rStart := 0; rStart < rows; rStart += chunk {
		rEnd := rStart + chunk
		if rEnd > rows {
			rEnd = rows
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			matVecQ4SIMDRange(dst, q4, scales, sc.xEven, sc.xOdd, sc.xScales, sc.xSums, bias, start, end, cols, groupSize)
		}(rStart, rEnd)
	}
	wg.Wait()
	q4ScratchPool.Put(sc)
}

func matVecQ4Scalar(dst []float32, q4 []byte, scales, x, bias []float32, rows, cols, gs int) {
	groupsPerRow := (cols + gs - 1) / gs
	bytesPerRow := (cols + 1) / 2
	for r := 0; r < rows; r++ {
		qRow := q4[r*bytesPerRow : (r+1)*bytesPerRow]
		scaleBase := r * groupsPerRow
		var sum float32
		for g := 0; g < groupsPerRow; g++ {
			scale := scales[scaleBase+g]
			if scale == 0 {
				continue
			}
			start := g * gs
			end := start + gs
			if end > cols {
				end = cols
			}
			var gSum float32
			c := start
			if c < end && c%2 == 1 {
				nib := int(qRow[c/2] >> 4)
				gSum += float32(nib-8) * x[c]
				c++
			}
			for c+1 < end {
				b := qRow[c/2]
				lo := int(b&0x0f) - 8
				hi := int(b>>4) - 8
				gSum += float32(lo)*x[c] + float32(hi)*x[c+1]
				c += 2
			}
			if c < end {
				nib := int(qRow[c/2] & 0x0f)
				gSum += float32(nib-8) * x[c]
			}
			sum += gSum * scale
		}
		if bias != nil {
			sum += bias[r]
		}
		dst[r] = sum
	}
}
