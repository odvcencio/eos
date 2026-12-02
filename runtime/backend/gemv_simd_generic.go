//go:build !amd64 && !arm64

package backend

func dotF32RowArch(a, b []float32) float32 {
	return dotF32Scalar(a, b)
}

func matVecF32SIMDRange(dst, weight, x, bias []float32, rStart, rEnd, cols int) {
	matVecF32ScalarRange(dst, weight, x, bias, rStart, rEnd, cols)
}

func denseHFRangeColsSIMD(input, result []float32, rowStart, rowEnd, outStart, outEnd, in, out int, weight, bias []float32) {
	for r := rowStart; r < rowEnd; r++ {
		x := input[r*in : r*in+in]
		res := result[r*out : r*out+out]
		for o := outStart; o < outEnd; o++ {
			sum := bias[o]
			w := weight[o*in : o*in+in]
			for c := 0; c < in; c++ {
				sum += x[c] * w[c]
			}
			res[o] = sum
		}
	}
}

func matVecQ4SIMDRange(dst []float32, q4 []byte, scales []float32, xEven, xOdd []int8, xScales []float32, xSums []int32, bias []float32, rStart, rEnd, cols, gs int) {
	_ = dst
	_ = q4
	_ = scales
	_ = xEven
	_ = xOdd
	_ = xScales
	_ = xSums
	_ = bias
	_ = rStart
	_ = rEnd
	_ = cols
	_ = gs
}

func matVecQ8SIMDRange(dst []float32, q8 []int8, scales []float32, xq []int8, xScales []float32, bias []float32, rStart, rEnd, cols, gs int) {
	_ = dst
	_ = q8
	_ = scales
	_ = xq
	_ = xScales
	_ = bias
	_ = rStart
	_ = rEnd
	_ = cols
	_ = gs
}
