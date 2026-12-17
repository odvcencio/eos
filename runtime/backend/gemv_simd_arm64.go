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
	if rEnd <= rStart || cols <= 0 || gs <= 0 {
		return
	}
	groups := cols / gs
	halfGS := gs / 2
	bytesPerRow := cols / 2
	_ = xEven[len(xEven)-1]
	_ = xOdd[len(xOdd)-1]
	_ = xScales[groups-1]
	_ = xSums[groups-1]
	_ = q4[rEnd*bytesPerRow-1]
	_ = scales[rEnd*groups-1]
	if bias != nil {
		_ = bias[rEnd-1]
	}
	for r := rStart; r < rEnd; r++ {
		var sum float32
		for g := 0; g < groups; g++ {
			wScale := scales[r*groups+g]
			if wScale == 0 {
				continue
			}
			xBase := g * halfGS
			qBase := r*bytesPerRow + g*halfGS
			var dot int32
			k := 0
			for ; k+3 < halfGS; k += 4 {
				b0, b1, b2, b3 := q4[qBase+k], q4[qBase+k+1], q4[qBase+k+2], q4[qBase+k+3]
				dot += int32(b0&0x0f)*int32(xEven[xBase+k]) + int32(b0>>4)*int32(xOdd[xBase+k])
				dot += int32(b1&0x0f)*int32(xEven[xBase+k+1]) + int32(b1>>4)*int32(xOdd[xBase+k+1])
				dot += int32(b2&0x0f)*int32(xEven[xBase+k+2]) + int32(b2>>4)*int32(xOdd[xBase+k+2])
				dot += int32(b3&0x0f)*int32(xEven[xBase+k+3]) + int32(b3>>4)*int32(xOdd[xBase+k+3])
			}
			for ; k < halfGS; k++ {
				b := q4[qBase+k]
				dot += int32(b&0x0f)*int32(xEven[xBase+k]) + int32(b>>4)*int32(xOdd[xBase+k])
			}
			dot -= 8 * xSums[g]
			sum += float32(dot) * (wScale * xScales[g])
		}
		if bias != nil {
			sum += bias[r]
		}
		dst[r] = sum
	}
}

func matVecQ8SIMDRange(dst []float32, q8 []int8, scales []float32, xq []int8, xScales []float32, bias []float32, rStart, rEnd, cols, gs int) {
	if rEnd <= rStart || cols <= 0 || gs <= 0 {
		return
	}
	groups := cols / gs
	_ = xq[len(xq)-1]
	_ = xScales[groups-1]
	_ = q8[rEnd*cols-1]
	_ = scales[rEnd*groups-1]
	if bias != nil {
		_ = bias[rEnd-1]
	}
	for r := rStart; r < rEnd; r++ {
		var sum float32
		for g := 0; g < groups; g++ {
			wScale := scales[r*groups+g]
			if wScale == 0 {
				continue
			}
			base := g * gs
			qRow := r*cols + base
			var dot int32
			c := 0
			for ; c+3 < gs; c += 4 {
				dot += int32(q8[qRow+c]) * int32(xq[base+c])
				dot += int32(q8[qRow+c+1]) * int32(xq[base+c+1])
				dot += int32(q8[qRow+c+2]) * int32(xq[base+c+2])
				dot += int32(q8[qRow+c+3]) * int32(xq[base+c+3])
			}
			for ; c < gs; c++ {
				dot += int32(q8[qRow+c]) * int32(xq[base+c])
			}
			sum += float32(dot) * (wScale * xScales[g])
		}
		if bias != nil {
			sum += bias[r]
		}
		dst[r] = sum
	}
}
