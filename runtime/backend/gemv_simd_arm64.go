//go:build arm64

package backend

import "unsafe"

func init() {
	simdNEON = true
}

//go:noescape
func dotF32RowNEON(w, x *float32, n int) float32

//go:noescape
func dotF32Rows4NEON(w0, w1, w2, w3, x *float32, n int, dst *float32)

func dotF32RowArch(a, b []float32) float32 {
	return dotF32RowNEON(unsafe.SliceData(a), unsafe.SliceData(b), len(a))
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
		dotF32Rows4NEON(w0, w1, w2, w3, xPtr, cols, &tmp[0])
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
		sum := dotF32RowNEON(&weight[r*cols], xPtr, cols)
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
			dotF32Rows4NEON(w0, w1, w2, w3, xPtr, in, &tmp[0])
			res[o] = tmp[0] + bias[o]
			res[o+1] = tmp[1] + bias[o+1]
			res[o+2] = tmp[2] + bias[o+2]
			res[o+3] = tmp[3] + bias[o+3]
		}
		for ; o < outEnd; o++ {
			res[o] = dotF32RowNEON(&weight[o*in], xPtr, in) + bias[o]
		}
	}
}

func matVecQ4SIMDRange(dst []float32, q4 []byte, scales []float32, xEven, xOdd []int8, xScales []float32, xSums []int32, bias []float32, rStart, rEnd, cols, gs int) {
	// NEON uses scalar group path unless dedicated SDOT kernel is enabled.
	_ = xEven
	_ = xOdd
	_ = xScales
	_ = xSums
	_ = rStart
	_ = rEnd
	matVecQ4Scalar(dst, q4, scales, nil, bias, 0, cols, gs)
}

func matVecQ8SIMDRange(dst []float32, q8 []int8, scales []float32, xq []int8, xScales []float32, bias []float32, rStart, rEnd, cols, gs int) {
	_ = xq
	_ = xScales
	_ = rStart
	_ = rEnd
	matVecQ8Scalar(dst, q8, scales, nil, bias, 0, cols, gs)
}
