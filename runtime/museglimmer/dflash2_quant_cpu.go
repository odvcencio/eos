package museglimmer

import (
	"fmt"
	"math"
	"runtime"
	"sync"
)

// QuantizedLinearCPU stores a linear weight matrix compressed in host RAM as either:
//   - INT8 (per-row symmetric: ~2x smaller than BF16, ~4x smaller than FP32)
//   - INT4 (16-elem group symmetric nibbles q+8 + FP32 scale: ~4x smaller than BF16, ~8x smaller than FP32)
//
// Ideal for keeping DFlash-2 (~1.87 GB -> ~0.5-0.9 GB) fast on DDR5 CPU without using GPU VRAM.
type QuantizedLinearCPU struct {
	Bits   int // 4 or 8
	Rows   int
	Cols   int
	Q8     []int8
	Q4     []byte
	Scales []float32
	Bias   []float32
}

// QuantizeLinearCPU compresses row-major FP32 weights [rows, cols] into INT4 or INT8.
func QuantizeLinearCPU(weights []float32, bias []float32, rows, cols, bits int) (*QuantizedLinearCPU, error) {
	if rows <= 0 || cols <= 0 || len(weights) != rows*cols {
		return nil, fmt.Errorf("invalid weight shape rows=%d cols=%d len=%d", rows, cols, len(weights))
	}
	if bits != 4 && bits != 8 {
		return nil, fmt.Errorf("unsupported bits %d (want 4 or 8)", bits)
	}
	q := &QuantizedLinearCPU{Bits: bits, Rows: rows, Cols: cols}
	if len(bias) > 0 {
		q.Bias = append([]float32(nil), bias...)
	}
	if bits == 8 {
		q.Q8 = make([]int8, rows*cols)
		q.Scales = make([]float32, rows)
		for r := 0; r < rows; r++ {
			row := weights[r*cols : (r+1)*cols]
			var maxA float32
			for _, v := range row {
				if av := float32(math.Abs(float64(v))); av > maxA {
					maxA = av
				}
			}
			sc := float32(0)
			inv := float32(0)
			if maxA > 0 {
				sc = maxA / 127.0
				inv = 127.0 / maxA
			}
			q.Scales[r] = sc
			dst := q.Q8[r*cols : (r+1)*cols]
			for c, v := range row {
				qi := int(math.Round(float64(v * inv)))
				if qi < -127 {
					qi = -127
				} else if qi > 127 {
					qi = 127
				}
				dst[c] = int8(qi)
			}
		}
		return q, nil
	}
	if cols%16 != 0 {
		return nil, fmt.Errorf("INT4 requires cols %% 16 == 0, got %d", cols)
	}
	groups := cols / 16
	q.Q4 = make([]byte, rows*(cols/2))
	q.Scales = make([]float32, rows*groups)
	for r := 0; r < rows; r++ {
		row := weights[r*cols : (r+1)*cols]
		for g := 0; g < groups; g++ {
			grp := row[g*16 : (g+1)*16]
			var maxA float32
			for _, v := range grp {
				if av := float32(math.Abs(float64(v))); av > maxA {
					maxA = av
				}
			}
			sc, inv := float32(0), float32(0)
			if maxA > 0 {
				sc = maxA / 7.0
				inv = 7.0 / maxA
			}
			q.Scales[r*groups+g] = sc
			cb := r*(cols/2) + g*8
			for j := 0; j < 8; j++ {
				q0 := clampQ4(int(math.Round(float64(grp[j*2] * inv))))
				q1 := clampQ4(int(math.Round(float64(grp[j*2+1] * inv))))
				q.Q4[cb+j] = byte((q0 + 8) | ((q1 + 8) << 4))
			}
		}
	}
	return q, nil
}

func clampQ4(v int) int {
	if v < -7 {
		return -7
	}
	if v > 7 {
		return 7
	}
	return v
}

// ByteSize returns the quantized payload size in bytes.
func (q *QuantizedLinearCPU) ByteSize() int64 {
	return int64(len(q.Q8) + len(q.Q4) + len(q.Scales)*4 + len(q.Bias)*4)
}

func dotInt8F32Scalar(row []int8, x []float32) float32 {
	var acc0, acc1, acc2, acc3 float32
	c := 0
	for ; c+3 < len(row); c += 4 {
		acc0 += float32(row[c]) * x[c]
		acc1 += float32(row[c+1]) * x[c+1]
		acc2 += float32(row[c+2]) * x[c+2]
		acc3 += float32(row[c+3]) * x[c+3]
	}
	sum := (acc0 + acc1) + (acc2 + acc3)
	for ; c < len(row); c++ {
		sum += float32(row[c]) * x[c]
	}
	return sum
}

// MatVec computes out[rows] = x[cols] @ W^T + bias across all CPU cores (AVX2+FMA on amd64).
func (q *QuantizedLinearCPU) MatVec(x, out []float32) {
	workers := runtime.GOMAXPROCS(0)
	if workers > q.Rows {
		workers = q.Rows
	}
	if workers < 1 {
		workers = 1
	}
	if workers == 1 || q.Rows*q.Cols < 65536 {
		q.matVecRows(x, out, 0, q.Rows)
		return
	}
	rowsPer := (q.Rows + workers - 1) / workers
	var wg sync.WaitGroup
	for start := 0; start < q.Rows; start += rowsPer {
		wg.Add(1)
		go func(start int) {
			defer wg.Done()
			q.matVecRows(x, out, start, min(start+rowsPer, q.Rows))
		}(start)
	}
	wg.Wait()
}

func (q *QuantizedLinearCPU) matVecRows(x, out []float32, rs, re int) {
	if q.Bits == 8 {
		for r := rs; r < re; r++ {
			row := q.Q8[r*q.Cols : (r+1)*q.Cols]
			res := dotInt8F32(row, x) * q.Scales[r]
			if r < len(q.Bias) {
				res += q.Bias[r]
			}
			out[r] = res
		}
		return
	}
	groups := q.Cols / 16
	for r := rs; r < re; r++ {
		sBase := r * groups
		cBase := r * (q.Cols / 2)
		var total float32
		for g := 0; g < groups; g++ {
			cb := cBase + g*8
			xb := g * 16
			var gs float32
			for j := 0; j < 8; j++ {
				b := q.Q4[cb+j]
				gs += float32(int(b&0x0f)-8)*x[xb+j*2] + float32(int(b>>4)-8)*x[xb+j*2+1]
			}
			total += gs * q.Scales[sBase+g]
		}
		if r < len(q.Bias) {
			total += q.Bias[r]
		}
		out[r] = total
	}
}
