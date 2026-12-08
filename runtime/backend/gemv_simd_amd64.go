//go:build amd64

package backend

import (
	"unsafe"

	"golang.org/x/sys/cpu"
)

func init() {
	simdAVX2FMA = cpu.X86.HasAVX2 && cpu.X86.HasFMA
}

//go:noescape
func dotF32RowAVX2(w, x *float32, n int) float32

//go:noescape
func dotF32Rows4AVX2(w0, w1, w2, w3, x *float32, n int, dst *float32)

//go:noescape
func q4GroupDotRows2AVX2(w0, w1 *byte, scales0, scales1 *float32, xEven, xOdd *int8, xScales *float32, xSums *int32, groups int, dst *float32)

//go:noescape
func q4GroupDotRows4AVX2(w *byte, scales *float32, xEven, xOdd *int8, xScales *float32, xSums *int32, cols, groups int, dst *float32)

//go:noescape
func q8GroupDotRows2AVX2(w0, w1 *int8, scales0, scales1 *float32, xq *int8, xScales *float32, groups int, dst *float32)

func dotF32RowArch(a, b []float32) float32 {
	return dotF32RowAVX2(unsafe.SliceData(a), unsafe.SliceData(b), len(a))
}

func matVecF32SIMDRange(dst, weight, x, bias []float32, rStart, rEnd, cols int) {
	xPtr := unsafe.SliceData(x)
	var tmp [4]float32
	r := rStart
	for ; r+3 < rEnd; r += 4 {
		w0 := &weight[r*cols]
		w1 := &weight[(r+1)*cols]
		w2 := &weight[(r+2)*cols]
		w3 := &weight[(r+3)*cols]
		dotF32Rows4AVX2(w0, w1, w2, w3, xPtr, cols, &tmp[0])
		if bias != nil {
			dst[r] = tmp[0] + bias[r]
			dst[r+1] = tmp[1] + bias[r+1]
			dst[r+2] = tmp[2] + bias[r+2]
			dst[r+3] = tmp[3] + bias[r+3]
		} else {
			dst[r] = tmp[0]
			dst[r+1] = tmp[1]
			dst[r+2] = tmp[2]
			dst[r+3] = tmp[3]
		}
	}
	for ; r < rEnd; r++ {
		sum := dotF32RowAVX2(&weight[r*cols], xPtr, cols)
		if bias != nil {
			sum += bias[r]
		}
		dst[r] = sum
	}
}

func denseHFRangeColsSIMD(input, result []float32, rowStart, rowEnd, outStart, outEnd, in, out int, weight, bias []float32) {
	for r := rowStart; r < rowEnd; r++ {
		xPtr := &input[r*in]
		res := result[r*out : r*out+out]
		var tmp [4]float32
		o := outStart
		for ; o+3 < outEnd; o += 4 {
			w0 := &weight[o*in]
			w1 := &weight[(o+1)*in]
			w2 := &weight[(o+2)*in]
			w3 := &weight[(o+3)*in]
			dotF32Rows4AVX2(w0, w1, w2, w3, xPtr, in, &tmp[0])
			res[o] = tmp[0] + bias[o]
			res[o+1] = tmp[1] + bias[o+1]
			res[o+2] = tmp[2] + bias[o+2]
			res[o+3] = tmp[3] + bias[o+3]
		}
		for ; o < outEnd; o++ {
			res[o] = dotF32RowAVX2(&weight[o*in], xPtr, in) + bias[o]
		}
	}
}

func matVecQ4SIMDRange(dst []float32, q4 []byte, scales []float32, xEven, xOdd []int8, xScales []float32, xSums []int32, bias []float32, rStart, rEnd, cols, gs int) {
	groups := cols / gs
	bytesPerRow := cols / 2
	xePtr := unsafe.SliceData(xEven)
	xoPtr := unsafe.SliceData(xOdd)
	xsPtr := unsafe.SliceData(xScales)
	xsumPtr := unsafe.SliceData(xSums)
	var tmp [4]float32

	r := rStart
	for ; r+3 < rEnd; r += 4 {
		q4GroupDotRows4AVX2(&q4[r*bytesPerRow], &scales[r*groups], xePtr, xoPtr, xsPtr, xsumPtr, cols, groups, &tmp[0])
		copy(dst[r:r+4], tmp[:])
		if bias != nil {
			for i := range 4 {
				dst[r+i] += bias[r+i]
			}
		}
	}
	for ; r+1 < rEnd; r += 2 {
		w0 := &q4[r*bytesPerRow]
		w1 := &q4[(r+1)*bytesPerRow]
		s0 := &scales[r*groups]
		s1 := &scales[(r+1)*groups]
		q4GroupDotRows2AVX2(w0, w1, s0, s1, xePtr, xoPtr, xsPtr, xsumPtr, groups, &tmp[0])
		if bias != nil {
			dst[r] = tmp[0] + bias[r]
			dst[r+1] = tmp[1] + bias[r+1]
		} else {
			dst[r] = tmp[0]
			dst[r+1] = tmp[1]
		}
	}
	if r < rEnd {
		w0 := &q4[r*bytesPerRow]
		s0 := &scales[r*groups]
		q4GroupDotRows2AVX2(w0, w0, s0, s0, xePtr, xoPtr, xsPtr, xsumPtr, groups, &tmp[0])
		if bias != nil {
			dst[r] = tmp[0] + bias[r]
		} else {
			dst[r] = tmp[0]
		}
	}
}

func matVecQ8SIMDRange(dst []float32, q8 []int8, scales []float32, xq []int8, xScales []float32, bias []float32, rStart, rEnd, cols, gs int) {
	groups := cols / gs
	xqPtr := unsafe.SliceData(xq)
	xsPtr := unsafe.SliceData(xScales)
	var tmp [2]float32

	r := rStart
	for ; r+1 < rEnd; r += 2 {
		w0 := &q8[r*cols]
		w1 := &q8[(r+1)*cols]
		s0 := &scales[r*groups]
		s1 := &scales[(r+1)*groups]
		q8GroupDotRows2AVX2(w0, w1, s0, s1, xqPtr, xsPtr, groups, &tmp[0])
		if bias != nil {
			dst[r] = tmp[0] + bias[r]
			dst[r+1] = tmp[1] + bias[r+1]
		} else {
			dst[r] = tmp[0]
			dst[r+1] = tmp[1]
		}
	}
	if r < rEnd {
		w0 := &q8[r*cols]
		s0 := &scales[r*groups]
		q8GroupDotRows2AVX2(w0, w0, s0, s0, xqPtr, xsPtr, groups, &tmp[0])
		if bias != nil {
			dst[r] = tmp[0] + bias[r]
		} else {
			dst[r] = tmp[0]
		}
	}
}
