package cuda

import "math"

// BERT packages bind dequantized F32 tensors. Recover the original symmetric
// row grid only when every reconstructed float has exactly the same bits.
// Words hold consecutive low-to-high codes followed by one F32 scale per row.
// Hidden widths on the fast path are multiples of eight.
func packBERTTokenTable(values []float32, hidden int) (words []int32, bits int) {
	if hidden <= 0 || hidden%8 != 0 || len(values) == 0 || len(values)%hidden != 0 {
		return nil, 32
	}
	rows := len(values) / hidden
	for _, width := range [...]int{4, 8} {
		stride := hidden / (32 / width)
		codes := rows * stride
		// Probe one nonzero row before reserving a table for an F32 model.
		probe := make([]int32, stride)
		var table []int32
		for r := 0; r < rows; r++ {
			row := values[r*hidden : (r+1)*hidden]
			var peak float32
			for _, v := range row {
				peak = max(peak, float32(math.Abs(float64(v))))
			}
			if peak == 0 {
				// Multiplication by +0 must also preserve the sign of zero.
				for _, v := range row {
					if math.Float32bits(v) != 0 {
						return nil, 32
					}
				}
				continue
			}
			if math.IsNaN(float64(peak)) || math.IsInf(float64(peak), 0) {
				return nil, 32
			}
			dst := probe
			if table != nil {
				dst = table[r*stride : (r+1)*stride]
			}
			scale, ok := packBERTTokenRow(row, dst, peak, width)
			if !ok {
				table = nil
				break
			}
			if table == nil {
				table = make([]int32, codes+rows)
				copy(table[r*stride:], probe)
			}
			table[codes+r] = int32(math.Float32bits(scale))
		}
		if table != nil {
			return table, width
		}
	}
	return nil, 32
}

func packBERTTokenRow(row []float32, dst []int32, peak float32, width int) (float32, bool) {
	levels := (1 << (width - 1)) - 1
	estimate := peak / float32(levels)
	// Rounding the original scale times the largest code, then dividing,
	// can move the recovered scale one float away from the original.
	for _, scale := range [...]float32{estimate, math.Nextafter32(estimate, 0), math.Nextafter32(estimate, math.MaxFloat32)} {
		if scale <= 0 || float32(levels)*scale != peak {
			continue
		}
		clear(dst)
		ok := true
		for i, v := range row {
			code := int(math.Round(float64(v / scale)))
			if code < -levels || code > levels || math.Float32bits(float32(code)*scale) != math.Float32bits(v) {
				ok = false
				break
			}
			// Signed, two's complement. A zero-scale row needs no payload writes.
			dst[i*width/32] |= int32(code&((1<<width)-1)) << ((i * width) % 32)
		}
		if ok {
			return scale, true
		}
	}
	return 0, false
}
