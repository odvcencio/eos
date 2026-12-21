package qwen3tts

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	eosruntime "m31labs.dev/eos/runtime"
)

// QuantMode controls in-memory weight storage for Talker and CodePredictor linears.
type QuantMode string

const (
	QuantF32  QuantMode = "f32"
	QuantBF16 QuantMode = "bf16"
	QuantQ8   QuantMode = "q8"
	QuantQ4   QuantMode = "q4"

	// DefaultQuantGroupSize is the symmetric quantization group size for Q8 and Q4 weights.
	DefaultQuantGroupSize = 64
)

// ParseQuantMode parses a CLI/API quantization flag value.
func ParseQuantMode(s string) (QuantMode, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "f32", "fp32":
		return QuantF32, nil
	case "bf16":
		return QuantBF16, nil
	case "q8", "int8":
		return QuantQ8, nil
	case "q4", "int4":
		return QuantQ4, nil
	default:
		return "", fmt.Errorf("unsupported quant mode %q (want q4, q8, bf16, or f32)", s)
	}
}

// LinearWeight stores a 2D weight matrix [Rows, Cols] (row-major) with optional Bias [Rows].
type LinearWeight struct {
	Rows      int
	Cols      int
	Quant     QuantMode
	GroupSize int       // group size for Q8/Q4 (defaults to DefaultQuantGroupSize, or Cols if Cols < 64)
	F32       []float32 // FP32 weights [Rows * Cols]
	BF16      []uint16  // BF16 weights [Rows * Cols]
	Q8        []int8    // symmetric int8 weights [Rows * Cols]
	Q8Scale   []float32 // [Rows * groupsPerRow] (or legacy [Rows] when GroupSize == 0)
	Q4        []byte    // packed 4-bit weights [Rows * ((Cols + 1) >> 1)]; low=even, high=odd, nibble=q+8
	Q4Scale   []float32 // [Rows * groupsPerRow]
	Bias      []float32
}

// NewLinearWeightF32 wraps an FP32 row-major matrix [rows, cols] and optional bias.
func NewLinearWeightF32(rows, cols int, weight, bias []float32) LinearWeight {
	return LinearWeight{
		Rows:  rows,
		Cols:  cols,
		Quant: QuantF32,
		F32:   weight,
		Bias:  bias,
	}
}

func effectiveGroupSize(cols, gs int) int {
	if cols <= 0 {
		return 0
	}
	if gs <= 0 {
		gs = DefaultQuantGroupSize
	}
	if cols < gs {
		return cols
	}
	return gs
}

func q8Layout(w *LinearWeight) (gs, gpr int) {
	if w.Cols <= 0 {
		return 0, 0
	}
	if w.GroupSize > 0 {
		gs = w.GroupSize
		gpr = (w.Cols + gs - 1) / gs
		if len(w.Q8Scale) == w.Rows*gpr {
			return gs, gpr
		}
	}
	return w.Cols, 1
}

func q4Layout(w *LinearWeight) (gs, gpr, bpr int) {
	if w.Cols <= 0 {
		return 0, 0, 0
	}
	gs = effectiveGroupSize(w.Cols, w.GroupSize)
	gpr = (w.Cols + gs - 1) / gs
	bpr = (w.Cols + 1) >> 1
	return gs, gpr, bpr
}

func isLittleEndianHost() bool {
	var v uint16 = 1
	return *(*byte)(unsafe.Pointer(&v)) == 1
}

func copyBytesToU16LE(dst []uint16, raw []byte) {
	if len(dst) == 0 {
		return
	}
	if isLittleEndianHost() {
		copy(unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*2), raw)
		return
	}
	for i := range dst {
		dst[i] = binary.LittleEndian.Uint16(raw[i*2:])
	}
}

func copyBytesToF32LE(dst []float32, raw []byte) {
	if len(dst) == 0 {
		return
	}
	if isLittleEndianHost() {
		copy(unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*4), raw)
		return
	}
	for i := range dst {
		dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
}

func absF32(v float32) float32 {
	return math.Float32frombits(math.Float32bits(v) & 0x7fffffff)
}

func fastRoundClamp(x float32, hi int32) int32 {
	fhi := float32(hi)
	if x >= fhi {
		return hi
	}
	if x <= -fhi {
		return -hi
	}
	// Branchless half-away-from-zero: copy sign bit of x onto 0.5.
	half := math.Float32frombits(0x3f000000 | (math.Float32bits(x) & 0x80000000))
	return int32(x + half)
}

func quantizeGroupQ8(src []float32, dst []int8) float32 {
	n := len(src)
	if n == 0 {
		return 0
	}
	_ = dst[n-1]
	var maxAbs float32
	i := 0
	for ; i+3 < n; i += 4 {
		a0 := absF32(src[i])
		a1 := absF32(src[i+1])
		a2 := absF32(src[i+2])
		a3 := absF32(src[i+3])
		if a0 > maxAbs {
			maxAbs = a0
		}
		if a1 > maxAbs {
			maxAbs = a1
		}
		if a2 > maxAbs {
			maxAbs = a2
		}
		if a3 > maxAbs {
			maxAbs = a3
		}
	}
	for ; i < n; i++ {
		if av := absF32(src[i]); av > maxAbs {
			maxAbs = av
		}
	}
	if maxAbs == 0 {
		clear(dst)
		return 0
	}
	scale := maxAbs / 127.0
	inv := 127.0 / maxAbs
	i = 0
	for ; i+3 < n; i += 4 {
		dst[i] = int8(fastRoundClamp(src[i]*inv, 127))
		dst[i+1] = int8(fastRoundClamp(src[i+1]*inv, 127))
		dst[i+2] = int8(fastRoundClamp(src[i+2]*inv, 127))
		dst[i+3] = int8(fastRoundClamp(src[i+3]*inv, 127))
	}
	for ; i < n; i++ {
		dst[i] = int8(fastRoundClamp(src[i]*inv, 127))
	}
	return scale
}

func quantizeGroupQ4(src []float32, dstRow []byte, c0 int) float32 {
	n := len(src)
	if n == 0 {
		return 0
	}
	var maxAbs float32
	i := 0
	for ; i+3 < n; i += 4 {
		a0 := absF32(src[i])
		a1 := absF32(src[i+1])
		a2 := absF32(src[i+2])
		a3 := absF32(src[i+3])
		if a0 > maxAbs {
			maxAbs = a0
		}
		if a1 > maxAbs {
			maxAbs = a1
		}
		if a2 > maxAbs {
			maxAbs = a2
		}
		if a3 > maxAbs {
			maxAbs = a3
		}
	}
	for ; i < n; i++ {
		if av := absF32(src[i]); av > maxAbs {
			maxAbs = av
		}
	}
	if maxAbs == 0 {
		c := 0
		if c < n && (c0+c)&1 == 1 {
			idx := (c0 + c) >> 1
			dstRow[idx] = (dstRow[idx] & 0x0F) | (8 << 4)
			c++
		}
		for ; c+1 < n; c += 2 {
			dstRow[(c0+c)>>1] = 0x88
		}
		if c < n {
			dstRow[(c0+c)>>1] = 8
		}
		return 0
	}
	scale := maxAbs / 7.0
	inv := 7.0 / maxAbs
	c := 0
	if c < n && (c0+c)&1 == 1 {
		idx := (c0 + c) >> 1
		q := byte(fastRoundClamp(src[c]*inv, 7) + 8)
		dstRow[idx] = (dstRow[idx] & 0x0F) | (q << 4)
		c++
	}
	for ; c+1 < n; c += 2 {
		q0 := byte(fastRoundClamp(src[c]*inv, 7) + 8)
		q1 := byte(fastRoundClamp(src[c+1]*inv, 7) + 8)
		dstRow[(c0+c)>>1] = q0 | (q1 << 4)
	}
	if c < n {
		q0 := byte(fastRoundClamp(src[c]*inv, 7) + 8)
		dstRow[(c0+c)>>1] = q0
	}
	return scale
}

// QuantizeLinearF32 converts an FP32 row-major weight matrix into the requested QuantMode.
func QuantizeLinearF32(rows, cols int, weight, bias []float32, mode QuantMode) LinearWeight {
	switch mode {
	case QuantQ8:
		gs := effectiveGroupSize(cols, DefaultQuantGroupSize)
		gpr := 0
		if gs > 0 {
			gpr = (cols + gs - 1) / gs
		}
		q := make([]int8, rows*cols)
		scales := make([]float32, rows*gpr)
		parallelRows(rows, cols, func(start, end int) {
			for r := start; r < end; r++ {
				row := weight[r*cols : (r+1)*cols]
				dst := q[r*cols : (r+1)*cols]
				sRow := scales[r*gpr : (r+1)*gpr]
				for g := 0; g < gpr; g++ {
					c0 := g * gs
					c1 := c0 + gs
					if c1 > cols {
						c1 = cols
					}
					sRow[g] = quantizeGroupQ8(row[c0:c1], dst[c0:c1])
				}
			}
		})
		return LinearWeight{
			Rows:      rows,
			Cols:      cols,
			Quant:     QuantQ8,
			GroupSize: gs,
			Q8:        q,
			Q8Scale:   scales,
			Bias:      bias,
		}
	case QuantQ4:
		gs := effectiveGroupSize(cols, DefaultQuantGroupSize)
		gpr := 0
		if gs > 0 {
			gpr = (cols + gs - 1) / gs
		}
		bpr := (cols + 1) >> 1
		q := make([]byte, rows*bpr)
		scales := make([]float32, rows*gpr)
		parallelRows(rows, cols, func(start, end int) {
			for r := start; r < end; r++ {
				row := weight[r*cols : (r+1)*cols]
				dstRow := q[r*bpr : (r+1)*bpr]
				sRow := scales[r*gpr : (r+1)*gpr]
				for g := 0; g < gpr; g++ {
					c0 := g * gs
					c1 := c0 + gs
					if c1 > cols {
						c1 = cols
					}
					sRow[g] = quantizeGroupQ4(row[c0:c1], dstRow, c0)
				}
			}
		})
		return LinearWeight{
			Rows:      rows,
			Cols:      cols,
			Quant:     QuantQ4,
			GroupSize: gs,
			Q4:        q,
			Q4Scale:   scales,
			Bias:      bias,
		}
	case QuantBF16:
		b := make([]uint16, len(weight))
		parallelRows(rows, cols, func(start, end int) {
			off0 := start * cols
			off1 := end * cols
			for i := off0; i < off1; i++ {
				b[i] = float32ToBF16(weight[i])
			}
		})
		return LinearWeight{Rows: rows, Cols: cols, Quant: QuantBF16, BF16: b, Bias: bias}
	default:
		return NewLinearWeightF32(rows, cols, weight, bias)
	}
}

// MatVec computes dst[r] = dot(W[r], x) + bias[r].
func (w *LinearWeight) MatVec(dst, x []float32) {
	rows, cols := w.Rows, w.Cols
	hasBias := len(w.Bias) == rows
	parallelRows(rows, cols, func(start, end int) {
		switch w.Quant {
		case QuantQ8:
			gs, gpr := q8Layout(w)
			if gpr == 1 {
				for r := start; r < end; r++ {
					row := w.Q8[r*cols : (r+1)*cols]
					var sum float32
					c := 0
					for ; c+3 < cols; c += 4 {
						sum += float32(row[c])*x[c] +
							float32(row[c+1])*x[c+1] +
							float32(row[c+2])*x[c+2] +
							float32(row[c+3])*x[c+3]
					}
					for ; c < cols; c++ {
						sum += float32(row[c]) * x[c]
					}
					val := sum * w.Q8Scale[r]
					if hasBias {
						val += w.Bias[r]
					}
					dst[r] = val
				}
				return
			}
			for r := start; r < end; r++ {
				row := w.Q8[r*cols : (r+1)*cols]
				sRow := w.Q8Scale[r*gpr : (r+1)*gpr]
				var sum float32
				for g := 0; g < gpr; g++ {
					c0 := g * gs
					c1 := c0 + gs
					if c1 > cols {
						c1 = cols
					}
					var gSum float32
					c := c0
					for ; c+3 < c1; c += 4 {
						gSum += float32(row[c])*x[c] +
							float32(row[c+1])*x[c+1] +
							float32(row[c+2])*x[c+2] +
							float32(row[c+3])*x[c+3]
					}
					for ; c < c1; c++ {
						gSum += float32(row[c]) * x[c]
					}
					sum += gSum * sRow[g]
				}
				if hasBias {
					sum += w.Bias[r]
				}
				dst[r] = sum
			}
		case QuantQ4:
			gs, gpr, bpr := q4Layout(w)
			for r := start; r < end; r++ {
				rowBytes := w.Q4[r*bpr : (r+1)*bpr]
				sRow := w.Q4Scale[r*gpr : (r+1)*gpr]
				var sum float32
				for g := 0; g < gpr; g++ {
					c0 := g * gs
					c1 := c0 + gs
					if c1 > cols {
						c1 = cols
					}
					var gSum float32
					c := c0
					if c < c1 && c&1 == 1 {
						gSum += float32(int32(rowBytes[c>>1]>>4)-8) * x[c]
						c++
					}
					for ; c+3 < c1; c += 4 {
						bi := c >> 1
						b0 := rowBytes[bi]
						b1 := rowBytes[bi+1]
						gSum += float32(int32(b0&0x0F)-8)*x[c] +
							float32(int32(b0>>4)-8)*x[c+1] +
							float32(int32(b1&0x0F)-8)*x[c+2] +
							float32(int32(b1>>4)-8)*x[c+3]
					}
					for ; c+1 < c1; c += 2 {
						b := rowBytes[c>>1]
						gSum += float32(int32(b&0x0F)-8)*x[c] +
							float32(int32(b>>4)-8)*x[c+1]
					}
					if c < c1 {
						gSum += float32(int32(rowBytes[c>>1]&0x0F)-8) * x[c]
					}
					sum += gSum * sRow[g]
				}
				if hasBias {
					sum += w.Bias[r]
				}
				dst[r] = sum
			}
		case QuantBF16:
			for r := start; r < end; r++ {
				row := w.BF16[r*cols : (r+1)*cols]
				var sum float32
				c := 0
				for ; c+3 < cols; c += 4 {
					sum += bf16ToFloat32(row[c])*x[c] +
						bf16ToFloat32(row[c+1])*x[c+1] +
						bf16ToFloat32(row[c+2])*x[c+2] +
						bf16ToFloat32(row[c+3])*x[c+3]
				}
				for ; c < cols; c++ {
					sum += bf16ToFloat32(row[c]) * x[c]
				}
				if hasBias {
					sum += w.Bias[r]
				}
				dst[r] = sum
			}
		default:
			for r := start; r < end; r++ {
				val := dotF32(w.F32[r*cols:(r+1)*cols], x[:cols])
				if hasBias {
					val += w.Bias[r]
				}
				dst[r] = val
			}
		}
	})
}

// MatMul computes dst[t, r] = dot(W[r], x[t]) + bias[r] for seqLen rows.
func (w *LinearWeight) MatMul(dst, x []float32, seqLen int) {
	rows, cols := w.Rows, w.Cols
	if seqLen == 1 {
		w.MatVec(dst[:rows], x[:cols])
		return
	}
	hasBias := len(w.Bias) == rows
	parallelRows(rows, cols*seqLen, func(start, end int) {
		switch w.Quant {
		case QuantQ8:
			gs, gpr := q8Layout(w)
			for t := 0; t < seqLen; t++ {
				xt := x[t*cols : (t+1)*cols]
				dt := dst[t*rows : (t+1)*rows]
				if gpr == 1 {
					for r := start; r < end; r++ {
						row := w.Q8[r*cols : (r+1)*cols]
						var sum float32
						c := 0
						for ; c+3 < cols; c += 4 {
							sum += float32(row[c])*xt[c] +
								float32(row[c+1])*xt[c+1] +
								float32(row[c+2])*xt[c+2] +
								float32(row[c+3])*xt[c+3]
						}
						for ; c < cols; c++ {
							sum += float32(row[c]) * xt[c]
						}
						val := sum * w.Q8Scale[r]
						if hasBias {
							val += w.Bias[r]
						}
						dt[r] = val
					}
					continue
				}
				for r := start; r < end; r++ {
					row := w.Q8[r*cols : (r+1)*cols]
					sRow := w.Q8Scale[r*gpr : (r+1)*gpr]
					var sum float32
					for g := 0; g < gpr; g++ {
						c0 := g * gs
						c1 := c0 + gs
						if c1 > cols {
							c1 = cols
						}
						var gSum float32
						c := c0
						for ; c+3 < c1; c += 4 {
							gSum += float32(row[c])*xt[c] +
								float32(row[c+1])*xt[c+1] +
								float32(row[c+2])*xt[c+2] +
								float32(row[c+3])*xt[c+3]
						}
						for ; c < c1; c++ {
							gSum += float32(row[c]) * xt[c]
						}
						sum += gSum * sRow[g]
					}
					if hasBias {
						sum += w.Bias[r]
					}
					dt[r] = sum
				}
			}
		case QuantQ4:
			gs, gpr, bpr := q4Layout(w)
			for t := 0; t < seqLen; t++ {
				xt := x[t*cols : (t+1)*cols]
				dt := dst[t*rows : (t+1)*rows]
				for r := start; r < end; r++ {
					rowBytes := w.Q4[r*bpr : (r+1)*bpr]
					sRow := w.Q4Scale[r*gpr : (r+1)*gpr]
					var sum float32
					for g := 0; g < gpr; g++ {
						c0 := g * gs
						c1 := c0 + gs
						if c1 > cols {
							c1 = cols
						}
						var gSum float32
						c := c0
						if c < c1 && c&1 == 1 {
							gSum += float32(int32(rowBytes[c>>1]>>4)-8) * xt[c]
							c++
						}
						for ; c+3 < c1; c += 4 {
							bi := c >> 1
							b0 := rowBytes[bi]
							b1 := rowBytes[bi+1]
							gSum += float32(int32(b0&0x0F)-8)*xt[c] +
								float32(int32(b0>>4)-8)*xt[c+1] +
								float32(int32(b1&0x0F)-8)*xt[c+2] +
								float32(int32(b1>>4)-8)*xt[c+3]
						}
						for ; c+1 < c1; c += 2 {
							b := rowBytes[c>>1]
							gSum += float32(int32(b&0x0F)-8)*xt[c] +
								float32(int32(b>>4)-8)*xt[c+1]
						}
						if c < c1 {
							gSum += float32(int32(rowBytes[c>>1]&0x0F)-8) * xt[c]
						}
						sum += gSum * sRow[g]
					}
					if hasBias {
						sum += w.Bias[r]
					}
					dt[r] = sum
				}
			}
		case QuantBF16:
			for t := 0; t < seqLen; t++ {
				xt := x[t*cols : (t+1)*cols]
				dt := dst[t*rows : (t+1)*rows]
				for r := start; r < end; r++ {
					row := w.BF16[r*cols : (r+1)*cols]
					var sum float32
					c := 0
					for ; c+3 < cols; c += 4 {
						sum += bf16ToFloat32(row[c])*xt[c] +
							bf16ToFloat32(row[c+1])*xt[c+1] +
							bf16ToFloat32(row[c+2])*xt[c+2] +
							bf16ToFloat32(row[c+3])*xt[c+3]
					}
					for ; c < cols; c++ {
						sum += bf16ToFloat32(row[c]) * xt[c]
					}
					if hasBias {
						sum += w.Bias[r]
					}
					dt[r] = sum
				}
			}
		default:
			for t := 0; t < seqLen; t++ {
				xt := x[t*cols : (t+1)*cols]
				dt := dst[t*rows : (t+1)*rows]
				for r := start; r < end; r++ {
					val := dotF32(w.F32[r*cols:(r+1)*cols], xt)
					if hasBias {
						val += w.Bias[r]
					}
					dt[r] = val
				}
			}
		}
	})
}

// ToFloat32 materializes the matrix in FP32 row-major order (used by GPU backends).
func (w *LinearWeight) ToFloat32() []float32 {
	if w.Quant == QuantF32 || len(w.F32) == w.Rows*w.Cols {
		out := make([]float32, len(w.F32))
		copy(out, w.F32)
		return out
	}
	out := make([]float32, w.Rows*w.Cols)
	switch w.Quant {
	case QuantQ8:
		gs, gpr := q8Layout(w)
		parallelRows(w.Rows, w.Cols, func(start, end int) {
			for r := start; r < end; r++ {
				src := w.Q8[r*w.Cols : (r+1)*w.Cols]
				dst := out[r*w.Cols : (r+1)*w.Cols]
				sRow := w.Q8Scale[r*gpr : (r+1)*gpr]
				for g := 0; g < gpr; g++ {
					c0 := g * gs
					c1 := c0 + gs
					if c1 > w.Cols {
						c1 = w.Cols
					}
					scale := sRow[g]
					for c := c0; c < c1; c++ {
						dst[c] = float32(src[c]) * scale
					}
				}
			}
		})
	case QuantQ4:
		gs, gpr, bpr := q4Layout(w)
		parallelRows(w.Rows, w.Cols, func(start, end int) {
			for r := start; r < end; r++ {
				rowBytes := w.Q4[r*bpr : (r+1)*bpr]
				dst := out[r*w.Cols : (r+1)*w.Cols]
				sRow := w.Q4Scale[r*gpr : (r+1)*gpr]
				for g := 0; g < gpr; g++ {
					c0 := g * gs
					c1 := c0 + gs
					if c1 > w.Cols {
						c1 = w.Cols
					}
					scale := sRow[g]
					c := c0
					if c < c1 && c&1 == 1 {
						dst[c] = float32(int32(rowBytes[c>>1]>>4)-8) * scale
						c++
					}
					for ; c+1 < c1; c += 2 {
						b := rowBytes[c>>1]
						dst[c] = float32(int32(b&0x0F)-8) * scale
						dst[c+1] = float32(int32(b>>4)-8) * scale
					}
					if c < c1 {
						dst[c] = float32(int32(rowBytes[c>>1]&0x0F)-8) * scale
					}
				}
			}
		})
	case QuantBF16:
		parallelRows(w.Rows, w.Cols, func(start, end int) {
			off0 := start * w.Cols
			off1 := end * w.Cols
			for i := off0; i < off1; i++ {
				out[i] = bf16ToFloat32(w.BF16[i])
			}
		})
	}
	return out
}

// EmbeddingWeight stores an embedding table [Vocab, Dim] in FP32 or BF16.
type EmbeddingWeight struct {
	Vocab int
	Dim   int
	Quant QuantMode
	F32   []float32
	BF16  []uint16
}

// NewEmbeddingWeightF32 wraps an FP32 embedding table [vocab, dim].
func NewEmbeddingWeightF32(vocab, dim int, data []float32) EmbeddingWeight {
	return EmbeddingWeight{Vocab: vocab, Dim: dim, Quant: QuantF32, F32: data}
}

// LookupInto copies embedding row id into dst (must have length Dim).
func (e *EmbeddingWeight) LookupInto(dst []float32, id int32) error {
	if id < 0 || int(id) >= e.Vocab {
		return fmt.Errorf("embedding id %d out of range [0, %d)", id, e.Vocab)
	}
	off := int(id) * e.Dim
	if e.Quant == QuantBF16 {
		src := e.BF16[off : off+e.Dim]
		for i := 0; i < e.Dim; i++ {
			dst[i] = bf16ToFloat32(src[i])
		}
		return nil
	}
	copy(dst[:e.Dim], e.F32[off:off+e.Dim])
	return nil
}

// AddInto adds embedding row id into dst (must have length Dim).
func (e *EmbeddingWeight) AddInto(dst []float32, id int32) error {
	if id < 0 || int(id) >= e.Vocab {
		return fmt.Errorf("embedding id %d out of range [0, %d)", id, e.Vocab)
	}
	off := int(id) * e.Dim
	if e.Quant == QuantBF16 {
		src := e.BF16[off : off+e.Dim]
		for i := 0; i < e.Dim; i++ {
			dst[i] += bf16ToFloat32(src[i])
		}
		return nil
	}
	src := e.F32[off : off+e.Dim]
	for i := 0; i < e.Dim; i++ {
		dst[i] += src[i]
	}
	return nil
}

// ToFloat32 materializes the table in FP32 row-major order.
func (e *EmbeddingWeight) ToFloat32() []float32 {
	if e.Quant != QuantBF16 {
		out := make([]float32, len(e.F32))
		copy(out, e.F32)
		return out
	}
	out := make([]float32, len(e.BF16))
	for i, v := range e.BF16 {
		out[i] = bf16ToFloat32(v)
	}
	return out
}

// DecoderLayerWeights stores weights for one Qwen3 or Codec12Hz transformer layer.
type DecoderLayerWeights struct {
	InputNorm      []float32
	PostNorm       []float32
	QProj          LinearWeight
	KProj          LinearWeight
	VProj          LinearWeight
	OProj          LinearWeight
	QNorm          []float32 // nil for Codec12Hz pre_transformer
	KNorm          []float32 // nil for Codec12Hz pre_transformer
	GateProj       LinearWeight
	UpProj         LinearWeight
	DownProj       LinearWeight
	AttnLayerScale []float32 // Codec12Hz pre_transformer only
	MLPLayerScale  []float32 // Codec12Hz pre_transformer only
}

// TalkerWeights stores all Talker parameters.
type TalkerWeights struct {
	TextEmbedding   EmbeddingWeight
	CodecEmbedding  EmbeddingWeight
	TextProjFC1     LinearWeight
	TextProjFC2     LinearWeight
	Layers          []DecoderLayerWeights
	FinalNorm       []float32
	CodecHead       LinearWeight
	CodePredictor   CodePredictorWeights
	TextHiddenSize  int
	TalkerHiddenDim int
}

// CodePredictorWeights stores all 5L CodePredictor parameters.
type CodePredictorWeights struct {
	SmallToMTPProj *LinearWeight // non-nil when talker.hidden != cp.hidden
	CodecEmbedding []EmbeddingWeight
	LMHead         []LinearWeight
	Layers         []DecoderLayerWeights
	FinalNorm      []float32
}

// Conv1dWeight stores a Conv1d weight [OutCh, InChPerGroup, Kernel] and optional Bias [OutCh].
type Conv1dWeight struct {
	OutCh    int
	InCh     int
	Kernel   int
	Groups   int
	Dilation int
	Weight   []float32
	Bias     []float32
}

// ConvTranspose1dWeight stores a PyTorch ConvTranspose1d weight [InCh, OutCh, Kernel] and optional Bias [OutCh].
type ConvTranspose1dWeight struct {
	InCh   int
	OutCh  int
	Kernel int
	Stride int
	Weight []float32
	Bias   []float32
}

// SnakeBetaParams holds per-channel alpha and beta vectors for SnakeBeta.
type SnakeBetaParams struct {
	Alpha []float32
	Beta  []float32
}

// ConvNeXtBlockWeights holds parameters for Qwen3TTSTokenizerV2ConvNeXtBlock.
type ConvNeXtBlockWeights struct {
	DWConv     Conv1dWeight
	NormWeight []float32
	NormBias   []float32
	PWConv1    LinearWeight
	PWConv2    LinearWeight
	Gamma      []float32
}

// CodecUpsampleStageWeights holds one (ConvTranspose1d, ConvNeXtBlock) stage.
type CodecUpsampleStageWeights struct {
	ConvT    ConvTranspose1dWeight
	ConvNeXt ConvNeXtBlockWeights
}

// CodecResidualUnitWeights holds one BigVGAN dilated residual unit.
type CodecResidualUnitWeights struct {
	Act1  SnakeBetaParams
	Conv1 Conv1dWeight
	Act2  SnakeBetaParams
	Conv2 Conv1dWeight
}

// CodecDecoderBlockWeights holds one BigVGAN upsampling block.
type CodecDecoderBlockWeights struct {
	Act   SnakeBetaParams
	ConvT ConvTranspose1dWeight
	Units [3]CodecResidualUnitWeights
}

// Codec12HzWeights holds all Qwen3TTSTokenizerV2Decoder parameters.
type Codec12HzWeights struct {
	Config SpeechTokenizerDecoderConfig

	// SplitResidualVectorQuantizer: pre-normalized codebooks [codebookSize, codebookDim/2]
	RVQFirstCodebook  []float32
	RVQFirstOutProj   []float32 // [codebookDim, codebookDim/2]
	RVQRestCodebooks  [][]float32
	RVQRestOutProj    []float32 // [codebookDim, codebookDim/2]
	RVQCodebookDim    int       // codebook_dim / 2 (256)
	RVQOutputDim      int       // codebook_dim (512)
	RVQCodebookSize   int       // 2048

	PreConv Conv1dWeight

	PreTransformerInputProj  LinearWeight
	PreTransformerLayers     []DecoderLayerWeights
	PreTransformerNorm       []float32
	PreTransformerOutputProj LinearWeight

	UpsampleStages []CodecUpsampleStageWeights

	DecoderInitConv  Conv1dWeight
	DecoderBlocks    []CodecDecoderBlockWeights
	DecoderFinalAct  SnakeBetaParams
	DecoderFinalConv Conv1dWeight
}

// ModelWeights bundles Talker, CodePredictor, Codec12Hz, and optional Base encoders.
type ModelWeights struct {
	Quant          QuantMode
	Talker         TalkerWeights
	Codec          Codec12HzWeights
	CodecEncoder   *Codec12HzEncoderWeights
	SpeakerEncoder *SpeakerEncoderWeights
}

// openSafeTensorShard holds an opened/mapped shard and the byte offset of its tensor payload.
type openSafeTensorShard struct {
	shard     *mappedShard
	dataStart int64
	fileSize  int64
}

// safetensorsStore keeps each shard file mapped/open once and serves tensor slices concurrently.
type safetensorsStore struct {
	dir    string
	col    eosruntime.SafeTensorsCollection
	shards map[string]*openSafeTensorShard
}

func newSafetensorsStore(dir string, col eosruntime.SafeTensorsCollection) (*safetensorsStore, error) {
	st := &safetensorsStore{
		dir:    dir,
		col:    col,
		shards: make(map[string]*openSafeTensorShard, len(col.Shards)),
	}
	for name, meta := range col.Shards {
		path := filepath.Join(dir, name)
		ms, err := openMappedShard(path, meta.FileSize)
		if err != nil {
			_ = st.Close()
			return nil, fmt.Errorf("open safetensors shard %s: %w", path, err)
		}
		dataStart := int64(8 + meta.HeaderLength)
		if dataStart < 8 || (meta.FileSize > 0 && dataStart > meta.FileSize) {
			_ = ms.Close()
			_ = st.Close()
			return nil, fmt.Errorf("safetensors shard %s invalid header length %d (file size %d)", path, meta.HeaderLength, meta.FileSize)
		}
		st.shards[name] = &openSafeTensorShard{
			shard:     ms,
			dataStart: dataStart,
			fileSize:  meta.FileSize,
		}
	}
	return st, nil
}

func (s *safetensorsStore) Close() error {
	if s == nil {
		return nil
	}
	var err error
	for name, sh := range s.shards {
		if sh != nil && sh.shard != nil {
			err = errors.Join(err, sh.shard.Close())
		}
		delete(s.shards, name)
	}
	return err
}

func (s *safetensorsStore) hasTensor(name string) bool {
	_, ok := s.col.Tensors[name]
	return ok
}

func (s *safetensorsStore) tensorRaw(name string) (eosruntime.SafeTensorData, error) {
	info, ok := s.col.Tensors[name]
	if !ok {
		return eosruntime.SafeTensorData{}, fmt.Errorf("tensor %q not found", name)
	}
	sh, ok := s.shards[info.SourceFile]
	if !ok {
		return eosruntime.SafeTensorData{}, fmt.Errorf("tensor %q references unknown source file %q", name, info.SourceFile)
	}
	if info.DataOffsets[0] < 0 || info.DataOffsets[1] < info.DataOffsets[0] {
		return eosruntime.SafeTensorData{}, fmt.Errorf("tensor %q invalid offsets %v", name, info.DataOffsets)
	}
	start := sh.dataStart + info.DataOffsets[0]
	length := info.DataOffsets[1] - info.DataOffsets[0]
	raw, err := sh.shard.readSlice(start, length)
	if err != nil {
		return eosruntime.SafeTensorData{}, fmt.Errorf("%s: slice tensor %q bytes: %w", info.SourceFile, name, err)
	}
	shape := make([]int64, len(info.Shape))
	copy(shape, info.Shape)
	return eosruntime.SafeTensorData{
		Name:       name,
		DType:      info.DType,
		Shape:      shape,
		SourceFile: info.SourceFile,
		ByteOffset: start,
		ByteLength: length,
		Bytes:      raw,
	}, nil
}

type loaderPool struct {
	sem chan struct{}
	wg  sync.WaitGroup
	mu  sync.Mutex
	err error
}

func newLoaderPool() *loaderPool {
	workers := runtime.GOMAXPROCS(0)
	if workers < 2 {
		workers = 2
	}
	return &loaderPool{sem: make(chan struct{}, workers)}
}

func (p *loaderPool) goTask(fn func() error) {
	p.wg.Add(1)
	go func() {
		defer p.wg.Done()
		p.sem <- struct{}{}
		defer func() { <-p.sem }()
		if p.failed() {
			return
		}
		if err := fn(); err != nil {
			p.recordErr(err)
		}
	}()
}

func (p *loaderPool) recordErr(err error) {
	if err == nil {
		return
	}
	p.mu.Lock()
	if p.err == nil {
		p.err = err
	}
	p.mu.Unlock()
}

func (p *loaderPool) failed() bool {
	p.mu.Lock()
	has := p.err != nil
	p.mu.Unlock()
	return has
}

func (p *loaderPool) wait() error {
	p.wg.Wait()
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.err
}

// LoadModelWeights loads Talker + CodePredictor from model.safetensors (or sharded index)
// and Codec12Hz decoder weights from speech_tokenizer/model.safetensors using zero-copy
// mmap (on Unix) and bounded parallel workers.
func LoadModelWeights(dir string, cfg *Config, quant QuantMode) (*ModelWeights, error) {
	if quant == "" {
		quant = QuantF32
	}
	mainCol, err := eosruntime.ReadSafeTensorsCollectionFromDir(dir)
	if err != nil {
		return nil, fmt.Errorf("read main safetensors metadata in %s: %w", dir, err)
	}
	mainStore, err := newSafetensorsStore(dir, mainCol)
	if err != nil {
		return nil, err
	}
	defer mainStore.Close()

	codecDir := filepath.Join(dir, "speech_tokenizer")
	codecCol, err := eosruntime.ReadSafeTensorsCollectionFromDir(codecDir)
	if err != nil {
		return nil, fmt.Errorf("read speech_tokenizer safetensors metadata in %s: %w", codecDir, err)
	}
	codecStore, err := newSafetensorsStore(codecDir, codecCol)
	if err != nil {
		return nil, err
	}
	defer codecStore.Close()

	pool := newLoaderPool()
	var (
		talker   TalkerWeights
		codec    Codec12HzWeights
		codecEnc *Codec12HzEncoderWeights
		spkEnc   *SpeakerEncoderWeights
		talkErr  error
		codecErr error
		encErr   error
		spkErr   error
		topWG    sync.WaitGroup
	)
	hasSpkEnc := mainStore.hasTensor("speaker_encoder.fc.weight")
	hasCodecEnc := codecStore.hasTensor("encoder.encoder.layers.0.conv.weight")
	topWG.Add(2)
	if hasSpkEnc {
		topWG.Add(1)
	}
	if hasCodecEnc {
		topWG.Add(1)
	}
	go func() {
		defer topWG.Done()
		talkErr = loadTalkerWeightsInto(mainStore, cfg, quant, &talker, pool)
	}()
	go func() {
		defer topWG.Done()
		codecErr = loadCodec12HzWeightsInto(codecStore, cfg.SpeechTok.DecoderConfig, &codec, pool)
	}()
	if hasCodecEnc {
		go func() {
			defer topWG.Done()
			codecEnc, encErr = loadCodec12HzEncoderWeights(codecStore, cfg.SpeechTok)
		}()
	}
	if hasSpkEnc {
		go func() {
			defer topWG.Done()
			spkEnc, spkErr = loadSpeakerEncoderWeights(mainStore, cfg.SpeakerEncoder)
		}()
	}
	topWG.Wait()
	poolErr := pool.wait()
	if talkErr != nil {
		return nil, talkErr
	}
	if codecErr != nil {
		return nil, codecErr
	}
	if encErr != nil {
		return nil, encErr
	}
	if spkErr != nil {
		return nil, spkErr
	}
	if poolErr != nil {
		return nil, poolErr
	}
	return &ModelWeights{
		Quant:          quant,
		Talker:         talker,
		Codec:          codec,
		CodecEncoder:   codecEnc,
		SpeakerEncoder: spkEnc,
	}, nil
}

func loadTensorOptionalF32(store *safetensorsStore, name string) ([]float32, bool, error) {
	if !store.hasTensor(name) {
		return nil, false, nil
	}
	vals, err := loadTensorF32(store, name)
	if err != nil {
		return nil, false, err
	}
	return vals, true, nil
}

func loadTensorF32(store *safetensorsStore, name string) ([]float32, error) {
	t, err := store.tensorRaw(name)
	if err != nil {
		return nil, err
	}
	return decodeTensorToF32With(t, false)
}

func loadEmbeddingWith(store *safetensorsStore, name string, quant QuantMode, parallel bool) (EmbeddingWeight, error) {
	t, err := store.tensorRaw(name)
	if err != nil {
		return EmbeddingWeight{}, err
	}
	if len(t.Shape) != 2 {
		return EmbeddingWeight{}, fmt.Errorf("embedding %q expected 2D shape, got %v", name, t.Shape)
	}
	vocab, dim := int(t.Shape[0]), int(t.Shape[1])
	if quant != QuantF32 && (t.DType == "BF16" || t.DType == "F16" || t.DType == "F32") {
		if t.DType == "BF16" {
			bf16 := make([]uint16, vocab*dim)
			raw := t.Bytes
			if len(raw) != vocab*dim*2 {
				return EmbeddingWeight{}, fmt.Errorf("tensor %q BF16 byte length %d != %d", t.Name, len(raw), vocab*dim*2)
			}
			if parallel && isLittleEndianHost() {
				parallelRows(vocab, dim, func(start, end int) {
					off0 := start * dim
					off1 := end * dim
					copyBytesToU16LE(bf16[off0:off1], raw[off0*2:off1*2])
				})
			} else if parallel {
				parallelRows(vocab, dim, func(start, end int) {
					off0 := start * dim
					off1 := end * dim
					for i := off0; i < off1; i++ {
						bf16[i] = binary.LittleEndian.Uint16(raw[i*2:])
					}
				})
			} else {
				copyBytesToU16LE(bf16, raw)
			}
			return EmbeddingWeight{Vocab: vocab, Dim: dim, Quant: QuantBF16, BF16: bf16}, nil
		}
		if quant == QuantBF16 {
			f32, err := decodeTensorToF32With(t, parallel)
			if err != nil {
				return EmbeddingWeight{}, err
			}
			bf16 := make([]uint16, len(f32))
			if parallel {
				parallelRows(len(f32), 1, func(start, end int) {
					for i := start; i < end; i++ {
						bf16[i] = float32ToBF16(f32[i])
					}
				})
			} else {
				for i, v := range f32 {
					bf16[i] = float32ToBF16(v)
				}
			}
			return EmbeddingWeight{Vocab: vocab, Dim: dim, Quant: QuantBF16, BF16: bf16}, nil
		}
	}
	f32, err := decodeTensorToF32With(t, parallel)
	if err != nil {
		return EmbeddingWeight{}, err
	}
	return NewEmbeddingWeightF32(vocab, dim, f32), nil
}

func loadEmbedding(store *safetensorsStore, name string, quant QuantMode) (EmbeddingWeight, error) {
	return loadEmbeddingWith(store, name, quant, true)
}

func loadLinearWith(store *safetensorsStore, prefix string, quant QuantMode, requireBias bool, parallel bool) (LinearWeight, error) {
	wName := prefix + ".weight"
	t, err := store.tensorRaw(wName)
	if err != nil {
		return LinearWeight{}, err
	}
	if len(t.Shape) != 2 {
		return LinearWeight{}, fmt.Errorf("linear %q expected 2D shape, got %v", wName, t.Shape)
	}
	rows, cols := int(t.Shape[0]), int(t.Shape[1])
	var bias []float32
	if b, ok, err := loadTensorOptionalF32(store, prefix+".bias"); err != nil {
		return LinearWeight{}, err
	} else if ok {
		bias = b
	} else if requireBias {
		return LinearWeight{}, fmt.Errorf("missing required bias tensor %q", prefix+".bias")
	}

	if quant == QuantBF16 && t.DType == "BF16" {
		raw := t.Bytes
		if len(raw) != rows*cols*2 {
			return LinearWeight{}, fmt.Errorf("tensor %q BF16 byte length %d != %d", t.Name, len(raw), rows*cols*2)
		}
		bf16 := make([]uint16, rows*cols)
		if parallel {
			parallelRows(rows, cols, func(start, end int) {
				off0 := start * cols
				off1 := end * cols
				for i := off0; i < off1; i++ {
					bf16[i] = binary.LittleEndian.Uint16(raw[i*2:])
				}
			})
		} else {
			for i := range bf16 {
				bf16[i] = binary.LittleEndian.Uint16(raw[i*2:])
			}
		}
		return LinearWeight{Rows: rows, Cols: cols, Quant: QuantBF16, BF16: bf16, Bias: bias}, nil
	}
	if (quant == QuantQ8 || quant == QuantQ4) && (t.DType == "BF16" || t.DType == "F16" || t.DType == "F32") {
		return quantizeRawTensorWith(rows, cols, t, bias, quant, parallel)
	}
	f32, err := decodeTensorToF32With(t, parallel)
	if err != nil {
		return LinearWeight{}, err
	}
	return QuantizeLinearF32(rows, cols, f32, bias, quant), nil
}

func loadLinear(store *safetensorsStore, prefix string, quant QuantMode, requireBias bool) (LinearWeight, error) {
	return loadLinearWith(store, prefix, quant, requireBias, true)
}

func quantizeRawTensorWith(rows, cols int, t eosruntime.SafeTensorData, bias []float32, mode QuantMode, parallel bool) (LinearWeight, error) {
	total := rows * cols
	raw := t.Bytes
	var elemBytes int
	switch t.DType {
	case "BF16", "F16":
		elemBytes = 2
	case "F32":
		elemBytes = 4
	default:
		return LinearWeight{}, fmt.Errorf("tensor %q unsupported dtype %q", t.Name, t.DType)
	}
	if len(raw) != total*elemBytes {
		return LinearWeight{}, fmt.Errorf("tensor %q %s byte length %d != %d", t.Name, t.DType, len(raw), total*elemBytes)
	}
	gs := effectiveGroupSize(cols, DefaultQuantGroupSize)
	gpr := 0
	if gs > 0 {
		gpr = (cols + gs - 1) / gs
	}

	decodeGroup := func(dst []float32, baseElem int) {
		switch t.DType {
		case "BF16":
			b := raw[baseElem*2:]
			for i := range dst {
				dst[i] = bf16ToFloat32(binary.LittleEndian.Uint16(b[i*2:]))
			}
		case "F16":
			b := raw[baseElem*2:]
			for i := range dst {
				dst[i] = fp16ToFloat32(binary.LittleEndian.Uint16(b[i*2:]))
			}
		case "F32":
			b := raw[baseElem*4:]
			for i := range dst {
				dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
			}
		}
	}

	runRows := func(fn func(start, end int)) {
		if parallel {
			parallelRows(rows, cols, fn)
		} else {
			fn(0, rows)
		}
	}

	switch mode {
	case QuantQ8:
		q := make([]int8, total)
		scales := make([]float32, rows*gpr)
		if t.DType == "BF16" {
			runRows(func(start, end int) {
				for r := start; r < end; r++ {
					rowOff := r * cols
					dst := q[rowOff : rowOff+cols]
					sRow := scales[r*gpr : (r+1)*gpr]
					for g := 0; g < gpr; g++ {
						c0 := g * gs
						c1 := c0 + gs
						if c1 > cols {
							c1 = cols
						}
						b := raw[(rowOff+c0)*2 : (rowOff+c1)*2]
						n := c1 - c0
						_ = b[n*2-1]
						var maxU uint16
						i := 0
						for ; i+3 < n; i += 4 {
							m0 := binary.LittleEndian.Uint16(b[i*2:]) & 0x7fff
							m1 := binary.LittleEndian.Uint16(b[i*2+2:]) & 0x7fff
							m2 := binary.LittleEndian.Uint16(b[i*2+4:]) & 0x7fff
							m3 := binary.LittleEndian.Uint16(b[i*2+6:]) & 0x7fff
							if m0 > maxU {
								maxU = m0
							}
							if m1 > maxU {
								maxU = m1
							}
							if m2 > maxU {
								maxU = m2
							}
							if m3 > maxU {
								maxU = m3
							}
						}
						for ; i < n; i++ {
							if m := binary.LittleEndian.Uint16(b[i*2:]) & 0x7fff; m > maxU {
								maxU = m
							}
						}
						d := dst[c0:c1]
						if maxU == 0 {
							clear(d)
							sRow[g] = 0
							continue
						}
						if maxU >= 0x7f80 {
							var tmp [DefaultQuantGroupSize]float32
							var gb []float32
							if n <= len(tmp) {
								gb = tmp[:n]
							} else {
								gb = make([]float32, n)
							}
							for k := 0; k < n; k++ {
								gb[k] = bf16ToFloat32(binary.LittleEndian.Uint16(b[k*2:]))
							}
							sRow[g] = quantizeGroupQ8(gb, d)
							continue
						}
						maxAbs := bf16ToFloat32(maxU)
						sRow[g] = maxAbs / 127.0
						inv := 127.0 / maxAbs
						_ = d[n-1]
						i = 0
						for ; i+3 < n; i += 4 {
							d[i] = int8(fastRoundClamp(bf16ToFloat32(binary.LittleEndian.Uint16(b[i*2:]))*inv, 127))
							d[i+1] = int8(fastRoundClamp(bf16ToFloat32(binary.LittleEndian.Uint16(b[i*2+2:]))*inv, 127))
							d[i+2] = int8(fastRoundClamp(bf16ToFloat32(binary.LittleEndian.Uint16(b[i*2+4:]))*inv, 127))
							d[i+3] = int8(fastRoundClamp(bf16ToFloat32(binary.LittleEndian.Uint16(b[i*2+6:]))*inv, 127))
						}
						for ; i < n; i++ {
							d[i] = int8(fastRoundClamp(bf16ToFloat32(binary.LittleEndian.Uint16(b[i*2:]))*inv, 127))
						}
					}
				}
			})
			return LinearWeight{
				Rows:      rows,
				Cols:      cols,
				Quant:     QuantQ8,
				GroupSize: gs,
				Q8:        q,
				Q8Scale:   scales,
				Bias:      bias,
			}, nil
		}
		runRows(func(start, end int) {
			var stackBuf [DefaultQuantGroupSize]float32
			var buf []float32
			if gs <= len(stackBuf) {
				buf = stackBuf[:gs]
			} else {
				buf = make([]float32, gs)
			}
			for r := start; r < end; r++ {
				rowOff := r * cols
				dst := q[rowOff : rowOff+cols]
				sRow := scales[r*gpr : (r+1)*gpr]
				for g := 0; g < gpr; g++ {
					c0 := g * gs
					c1 := c0 + gs
					if c1 > cols {
						c1 = cols
					}
					gb := buf[:c1-c0]
					decodeGroup(gb, rowOff+c0)
					sRow[g] = quantizeGroupQ8(gb, dst[c0:c1])
				}
			}
		})
		return LinearWeight{
			Rows:      rows,
			Cols:      cols,
			Quant:     QuantQ8,
			GroupSize: gs,
			Q8:        q,
			Q8Scale:   scales,
			Bias:      bias,
		}, nil
	case QuantQ4:
		bpr := (cols + 1) >> 1
		q := make([]byte, rows*bpr)
		scales := make([]float32, rows*gpr)
		if t.DType == "BF16" {
			runRows(func(start, end int) {
				for r := start; r < end; r++ {
					rowOff := r * cols
					dstRow := q[r*bpr : (r+1)*bpr]
					sRow := scales[r*gpr : (r+1)*gpr]
					for g := 0; g < gpr; g++ {
						c0 := g * gs
						c1 := c0 + gs
						if c1 > cols {
							c1 = cols
						}
						b := raw[(rowOff+c0)*2 : (rowOff+c1)*2]
						n := c1 - c0
						_ = b[n*2-1]
						var maxU uint16
						i := 0
						for ; i+3 < n; i += 4 {
							m0 := binary.LittleEndian.Uint16(b[i*2:]) & 0x7fff
							m1 := binary.LittleEndian.Uint16(b[i*2+2:]) & 0x7fff
							m2 := binary.LittleEndian.Uint16(b[i*2+4:]) & 0x7fff
							m3 := binary.LittleEndian.Uint16(b[i*2+6:]) & 0x7fff
							if m0 > maxU {
								maxU = m0
							}
							if m1 > maxU {
								maxU = m1
							}
							if m2 > maxU {
								maxU = m2
							}
							if m3 > maxU {
								maxU = m3
							}
						}
						for ; i < n; i++ {
							if m := binary.LittleEndian.Uint16(b[i*2:]) & 0x7fff; m > maxU {
								maxU = m
							}
						}
						if maxU == 0 {
							c := 0
							if c < n && (c0+c)&1 == 1 {
								idx := (c0 + c) >> 1
								dstRow[idx] = (dstRow[idx] & 0x0F) | (8 << 4)
								c++
							}
							for ; c+1 < n; c += 2 {
								dstRow[(c0+c)>>1] = 0x88
							}
							if c < n {
								dstRow[(c0+c)>>1] = 8
							}
							sRow[g] = 0
							continue
						}
						if maxU >= 0x7f80 {
							var tmp [DefaultQuantGroupSize]float32
							var gb []float32
							if n <= len(tmp) {
								gb = tmp[:n]
							} else {
								gb = make([]float32, n)
							}
							for k := 0; k < n; k++ {
								gb[k] = bf16ToFloat32(binary.LittleEndian.Uint16(b[k*2:]))
							}
							sRow[g] = quantizeGroupQ4(gb, dstRow, c0)
							continue
						}
						maxAbs := bf16ToFloat32(maxU)
						sRow[g] = maxAbs / 7.0
						inv := 7.0 / maxAbs
						c := 0
						if c < n && (c0+c)&1 == 1 {
							idx := (c0 + c) >> 1
							qv := byte(fastRoundClamp(bf16ToFloat32(binary.LittleEndian.Uint16(b[c*2:]))*inv, 7) + 8)
							dstRow[idx] = (dstRow[idx] & 0x0F) | (qv << 4)
							c++
						}
						for ; c+1 < n; c += 2 {
							q0 := byte(fastRoundClamp(bf16ToFloat32(binary.LittleEndian.Uint16(b[c*2:]))*inv, 7) + 8)
							q1 := byte(fastRoundClamp(bf16ToFloat32(binary.LittleEndian.Uint16(b[c*2+2:]))*inv, 7) + 8)
							dstRow[(c0+c)>>1] = q0 | (q1 << 4)
						}
						if c < n {
							q0 := byte(fastRoundClamp(bf16ToFloat32(binary.LittleEndian.Uint16(b[c*2:]))*inv, 7) + 8)
							dstRow[(c0+c)>>1] = q0
						}
					}
				}
			})
			return LinearWeight{
				Rows:      rows,
				Cols:      cols,
				Quant:     QuantQ4,
				GroupSize: gs,
				Q4:        q,
				Q4Scale:   scales,
				Bias:      bias,
			}, nil
		}
		runRows(func(start, end int) {
			var stackBuf [DefaultQuantGroupSize]float32
			var buf []float32
			if gs <= len(stackBuf) {
				buf = stackBuf[:gs]
			} else {
				buf = make([]float32, gs)
			}
			for r := start; r < end; r++ {
				rowOff := r * cols
				dstRow := q[r*bpr : (r+1)*bpr]
				sRow := scales[r*gpr : (r+1)*gpr]
				for g := 0; g < gpr; g++ {
					c0 := g * gs
					c1 := c0 + gs
					if c1 > cols {
						c1 = cols
					}
					gb := buf[:c1-c0]
					decodeGroup(gb, rowOff+c0)
					sRow[g] = quantizeGroupQ4(gb, dstRow, c0)
				}
			}
		})
		return LinearWeight{
			Rows:      rows,
			Cols:      cols,
			Quant:     QuantQ4,
			GroupSize: gs,
			Q4:        q,
			Q4Scale:   scales,
			Bias:      bias,
		}, nil
	default:
		return LinearWeight{}, fmt.Errorf("quantizeRawTensor called with unsupported mode %q", mode)
	}
}

// quantizeRawTensor quantizes BF16, F16, or F32 safetensors bytes directly into
// grouped Q8 or Q4 without allocating an intermediate full-matrix FP32 buffer.
func quantizeRawTensor(rows, cols int, t eosruntime.SafeTensorData, bias []float32, mode QuantMode) (LinearWeight, error) {
	return quantizeRawTensorWith(rows, cols, t, bias, mode, true)
}

func loadDecoderLayer(store *safetensorsStore, prefix string, quant QuantMode, withQKNorm, withLayerScale bool) (DecoderLayerWeights, error) {
	var lw DecoderLayerWeights
	var err error
	if lw.InputNorm, err = loadTensorF32(store, prefix+".input_layernorm.weight"); err != nil {
		return lw, err
	}
	if lw.PostNorm, err = loadTensorF32(store, prefix+".post_attention_layernorm.weight"); err != nil {
		return lw, err
	}
	if lw.QProj, err = loadLinearWith(store, prefix+".self_attn.q_proj", quant, false, false); err != nil {
		return lw, err
	}
	if lw.KProj, err = loadLinearWith(store, prefix+".self_attn.k_proj", quant, false, false); err != nil {
		return lw, err
	}
	if lw.VProj, err = loadLinearWith(store, prefix+".self_attn.v_proj", quant, false, false); err != nil {
		return lw, err
	}
	if lw.OProj, err = loadLinearWith(store, prefix+".self_attn.o_proj", quant, false, false); err != nil {
		return lw, err
	}
	if withQKNorm {
		if lw.QNorm, err = loadTensorF32(store, prefix+".self_attn.q_norm.weight"); err != nil {
			return lw, err
		}
		if lw.KNorm, err = loadTensorF32(store, prefix+".self_attn.k_norm.weight"); err != nil {
			return lw, err
		}
	}
	if lw.GateProj, err = loadLinearWith(store, prefix+".mlp.gate_proj", quant, false, false); err != nil {
		return lw, err
	}
	if lw.UpProj, err = loadLinearWith(store, prefix+".mlp.up_proj", quant, false, false); err != nil {
		return lw, err
	}
	if lw.DownProj, err = loadLinearWith(store, prefix+".mlp.down_proj", quant, false, false); err != nil {
		return lw, err
	}
	if withLayerScale {
		if lw.AttnLayerScale, err = loadTensorF32(store, prefix+".self_attn_layer_scale.scale"); err != nil {
			return lw, err
		}
		if lw.MLPLayerScale, err = loadTensorF32(store, prefix+".mlp_layer_scale.scale"); err != nil {
			return lw, err
		}
	}
	return lw, nil
}

func loadTalkerWeightsInto(store *safetensorsStore, cfg *Config, quant QuantMode, tw *TalkerWeights, pool *loaderPool) error {
	tw.TextHiddenSize = cfg.Talker.TextHiddenSize
	tw.TalkerHiddenDim = cfg.Talker.HiddenSize
	tw.Layers = make([]DecoderLayerWeights, cfg.Talker.NumHiddenLayers)

	cpCfg := cfg.Talker.CodePredictorConfig
	cp := &tw.CodePredictor
	nSub := cpCfg.NumCodeGroups - 1
	cp.CodecEmbedding = make([]EmbeddingWeight, nSub)
	cp.LMHead = make([]LinearWeight, nSub)
	cp.Layers = make([]DecoderLayerWeights, cpCfg.NumHiddenLayers)

	local := pool
	if local == nil {
		local = newLoaderPool()
	}

	local.goTask(func() error {
		var err error
		tw.TextEmbedding, err = loadEmbedding(store, "talker.model.text_embedding.weight", quant)
		return err
	})
	local.goTask(func() error {
		var err error
		tw.CodecEmbedding, err = loadEmbedding(store, "talker.model.codec_embedding.weight", quant)
		return err
	})
	local.goTask(func() error {
		var err error
		if tw.TextProjFC1, err = loadLinear(store, "talker.text_projection.linear_fc1", QuantF32, true); err != nil {
			return err
		}
		tw.TextProjFC2, err = loadLinear(store, "talker.text_projection.linear_fc2", QuantF32, true)
		return err
	})
	local.goTask(func() error {
		var err error
		tw.FinalNorm, err = loadTensorF32(store, "talker.model.norm.weight")
		return err
	})
	local.goTask(func() error {
		var err error
		tw.CodecHead, err = loadLinear(store, "talker.codec_head", quant, false)
		return err
	})

	for i := 0; i < cfg.Talker.NumHiddenLayers; i++ {
		i := i
		prefix := fmt.Sprintf("talker.model.layers.%d", i)
		lw := &tw.Layers[i]
		local.goTask(func() error {
			var err error
			if lw.InputNorm, err = loadTensorF32(store, prefix+".input_layernorm.weight"); err != nil {
				return err
			}
			if lw.PostNorm, err = loadTensorF32(store, prefix+".post_attention_layernorm.weight"); err != nil {
				return err
			}
			if lw.QNorm, err = loadTensorF32(store, prefix+".self_attn.q_norm.weight"); err != nil {
				return err
			}
			if lw.KNorm, err = loadTensorF32(store, prefix+".self_attn.k_norm.weight"); err != nil {
				return err
			}
			if lw.KProj, err = loadLinearWith(store, prefix+".self_attn.k_proj", quant, false, false); err != nil {
				return err
			}
			lw.VProj, err = loadLinearWith(store, prefix+".self_attn.v_proj", quant, false, false)
			return err
		})
		for _, spec := range []struct {
			name string
			dst  *LinearWeight
		}{
			{".self_attn.q_proj", &lw.QProj},
			{".self_attn.o_proj", &lw.OProj},
			{".mlp.gate_proj", &lw.GateProj},
			{".mlp.up_proj", &lw.UpProj},
			{".mlp.down_proj", &lw.DownProj},
		} {
			name, dst := spec.name, spec.dst
			local.goTask(func() error {
				w, err := loadLinearWith(store, prefix+name, quant, false, false)
				if err != nil {
					return err
				}
				*dst = w
				return nil
			})
		}
	}

	// CodePredictor
	if store.hasTensor("talker.code_predictor.small_to_mtp_projection.weight") {
		local.goTask(func() error {
			proj, err := loadLinear(store, "talker.code_predictor.small_to_mtp_projection", QuantF32, false)
			if err != nil {
				return err
			}
			cp.SmallToMTPProj = &proj
			return nil
		})
	}
	for g := 0; g < nSub; g++ {
		g := g
		local.goTask(func() error {
			embName := fmt.Sprintf("talker.code_predictor.model.codec_embedding.%d.weight", g)
			emb, err := loadEmbedding(store, embName, quant)
			if err != nil {
				return err
			}
			cp.CodecEmbedding[g] = emb
			headPrefix := fmt.Sprintf("talker.code_predictor.lm_head.%d", g)
			hd, err := loadLinear(store, headPrefix, quant, false)
			if err != nil {
				return err
			}
			cp.LMHead[g] = hd
			return nil
		})
	}
	for i := 0; i < cpCfg.NumHiddenLayers; i++ {
		i := i
		local.goTask(func() error {
			prefix := fmt.Sprintf("talker.code_predictor.model.layers.%d", i)
			lw, err := loadDecoderLayer(store, prefix, quant, true, false)
			if err != nil {
				return err
			}
			cp.Layers[i] = lw
			return nil
		})
	}
	local.goTask(func() error {
		var err error
		cp.FinalNorm, err = loadTensorF32(store, "talker.code_predictor.model.norm.weight")
		return err
	})

	if pool == nil {
		return local.wait()
	}
	return nil
}

func loadConv1d(store *safetensorsStore, prefix string, groups, dilation int) (Conv1dWeight, error) {
	t, err := store.tensorRaw(prefix + ".weight")
	if err != nil {
		return Conv1dWeight{}, err
	}
	if len(t.Shape) != 3 {
		return Conv1dWeight{}, fmt.Errorf("conv1d %q expected 3D shape, got %v", prefix+".weight", t.Shape)
	}
	w, err := decodeTensorToF32(t)
	if err != nil {
		return Conv1dWeight{}, err
	}
	bias, _, err := loadTensorOptionalF32(store, prefix+".bias")
	if err != nil {
		return Conv1dWeight{}, err
	}
	if groups <= 0 {
		groups = 1
	}
	if dilation <= 0 {
		dilation = 1
	}
	return Conv1dWeight{
		OutCh:    int(t.Shape[0]),
		InCh:     int(t.Shape[1]) * groups,
		Kernel:   int(t.Shape[2]),
		Groups:   groups,
		Dilation: dilation,
		Weight:   w,
		Bias:     bias,
	}, nil
}

func loadConvTranspose1d(store *safetensorsStore, prefix string, stride int) (ConvTranspose1dWeight, error) {
	t, err := store.tensorRaw(prefix + ".weight")
	if err != nil {
		return ConvTranspose1dWeight{}, err
	}
	if len(t.Shape) != 3 {
		return ConvTranspose1dWeight{}, fmt.Errorf("convtranspose1d %q expected 3D shape, got %v", prefix+".weight", t.Shape)
	}
	w, err := decodeTensorToF32(t)
	if err != nil {
		return ConvTranspose1dWeight{}, err
	}
	bias, _, err := loadTensorOptionalF32(store, prefix+".bias")
	if err != nil {
		return ConvTranspose1dWeight{}, err
	}
	return ConvTranspose1dWeight{
		InCh:   int(t.Shape[0]),
		OutCh:  int(t.Shape[1]),
		Kernel: int(t.Shape[2]),
		Stride: stride,
		Weight: w,
		Bias:   bias,
	}, nil
}

func loadSnakeBeta(store *safetensorsStore, prefix string) (SnakeBetaParams, error) {
	alpha, err := loadTensorF32(store, prefix+".alpha")
	if err != nil {
		return SnakeBetaParams{}, err
	}
	beta, err := loadTensorF32(store, prefix+".beta")
	if err != nil {
		return SnakeBetaParams{}, err
	}
	return SnakeBetaParams{Alpha: alpha, Beta: beta}, nil
}

func loadNormalizedCodebook(store *safetensorsStore, prefix string) ([]float32, int, int, error) {
	embT, err := store.tensorRaw(prefix + ".embedding_sum")
	if err != nil {
		return nil, 0, 0, err
	}
	if len(embT.Shape) != 2 {
		return nil, 0, 0, fmt.Errorf("codebook %q expected 2D shape, got %v", prefix+".embedding_sum", embT.Shape)
	}
	embSum, err := decodeTensorToF32(embT)
	if err != nil {
		return nil, 0, 0, err
	}
	usage, err := loadTensorF32(store, prefix+".cluster_usage")
	if err != nil {
		return nil, 0, 0, err
	}
	size, dim := int(embT.Shape[0]), int(embT.Shape[1])
	const eps = float32(1e-5)
	for i := 0; i < size; i++ {
		u := usage[i]
		if u < eps {
			u = eps
		}
		inv := 1.0 / u
		row := embSum[i*dim : (i+1)*dim]
		for d := 0; d < dim; d++ {
			row[d] *= inv
		}
	}
	return embSum, size, dim, nil
}

func loadCodec12HzWeightsInto(store *safetensorsStore, dc SpeechTokenizerDecoderConfig, cw *Codec12HzWeights, pool *loaderPool) error {
	pfx := "decoder."
	if !store.hasTensor(pfx + "pre_conv.conv.weight") {
		if store.hasTensor("pre_conv.conv.weight") {
			pfx = ""
		}
	}

	cw.Config = dc
	cw.RVQOutputDim = dc.CodebookDim
	cw.RVQCodebookDim = dc.CodebookDim / 2
	cw.RVQCodebookSize = dc.CodebookSize
	nRest := dc.NumQuantizers - 1
	cw.RVQRestCodebooks = make([][]float32, nRest)
	cw.PreTransformerLayers = make([]DecoderLayerWeights, dc.NumHiddenLayers)
	cw.UpsampleStages = make([]CodecUpsampleStageWeights, len(dc.UpsamplingRatios))
	cw.DecoderBlocks = make([]CodecDecoderBlockWeights, len(dc.UpsampleRates))

	local := pool
	if local == nil {
		local = newLoaderPool()
	}

	// RVQ first + projections + pre-conv + pre-transformer projections + init/final convs.
	local.goTask(func() error {
		var err error
		if cw.RVQFirstCodebook, _, _, err = loadNormalizedCodebook(store, pfx+"quantizer.rvq_first.vq.layers.0._codebook"); err != nil {
			return err
		}
		if cw.RVQFirstOutProj, err = loadTensorF32(store, pfx+"quantizer.rvq_first.output_proj.weight"); err != nil {
			return err
		}
		cw.RVQRestOutProj, err = loadTensorF32(store, pfx+"quantizer.rvq_rest.output_proj.weight")
		return err
	})
	for j := 0; j < nRest; j++ {
		j := j
		local.goTask(func() error {
			cbPfx := fmt.Sprintf("%squantizer.rvq_rest.vq.layers.%d._codebook", pfx, j)
			cb, _, _, err := loadNormalizedCodebook(store, cbPfx)
			if err != nil {
				return err
			}
			cw.RVQRestCodebooks[j] = cb
			return nil
		})
	}
	local.goTask(func() error {
		var err error
		if cw.PreConv, err = loadConv1d(store, pfx+"pre_conv.conv", 1, 1); err != nil {
			return err
		}
		if cw.PreTransformerInputProj, err = loadLinear(store, pfx+"pre_transformer.input_proj", QuantF32, false); err != nil {
			return err
		}
		if cw.PreTransformerNorm, err = loadTensorF32(store, pfx+"pre_transformer.norm.weight"); err != nil {
			return err
		}
		cw.PreTransformerOutputProj, err = loadLinear(store, pfx+"pre_transformer.output_proj", QuantF32, false)
		return err
	})
	for i := 0; i < dc.NumHiddenLayers; i++ {
		i := i
		local.goTask(func() error {
			lpfx := fmt.Sprintf("%spre_transformer.layers.%d", pfx, i)
			lw, err := loadDecoderLayer(store, lpfx, QuantF32, false, true)
			if err != nil {
				return err
			}
			cw.PreTransformerLayers[i] = lw
			return nil
		})
	}
	for s, factor := range dc.UpsamplingRatios {
		s, factor := s, factor
		local.goTask(func() error {
			spfx := fmt.Sprintf("%supsample.%d", pfx, s)
			var err error
			if cw.UpsampleStages[s].ConvT, err = loadConvTranspose1d(store, spfx+".0.conv", factor); err != nil {
				return err
			}
			cnx := &cw.UpsampleStages[s].ConvNeXt
			if cnx.DWConv, err = loadConv1d(store, spfx+".1.dwconv.conv", dc.LatentDim, 1); err != nil {
				return err
			}
			if cnx.NormWeight, err = loadTensorF32(store, spfx+".1.norm.weight"); err != nil {
				return err
			}
			if cnx.NormBias, err = loadTensorF32(store, spfx+".1.norm.bias"); err != nil {
				return err
			}
			if cnx.PWConv1, err = loadLinear(store, spfx+".1.pwconv1", QuantF32, false); err != nil {
				return err
			}
			if cnx.PWConv2, err = loadLinear(store, spfx+".1.pwconv2", QuantF32, false); err != nil {
				return err
			}
			cnx.Gamma, err = loadTensorF32(store, spfx+".1.gamma")
			return err
		})
	}
	local.goTask(func() error {
		var err error
		if cw.DecoderInitConv, err = loadConv1d(store, pfx+"decoder.0.conv", 1, 1); err != nil {
			return err
		}
		finalIdx := len(dc.UpsampleRates) + 1
		if cw.DecoderFinalAct, err = loadSnakeBeta(store, fmt.Sprintf("%sdecoder.%d", pfx, finalIdx)); err != nil {
			return err
		}
		cw.DecoderFinalConv, err = loadConv1d(store, fmt.Sprintf("%sdecoder.%d.conv", pfx, finalIdx+1), 1, 1)
		return err
	})
	dilations := [3]int{1, 3, 9}
	for b, rate := range dc.UpsampleRates {
		b, rate := b, rate
		local.goTask(func() error {
			bpfx := fmt.Sprintf("%sdecoder.%d.block", pfx, b+1)
			blk := &cw.DecoderBlocks[b]
			var err error
			if blk.Act, err = loadSnakeBeta(store, bpfx+".0"); err != nil {
				return err
			}
			if blk.ConvT, err = loadConvTranspose1d(store, bpfx+".1.conv", rate); err != nil {
				return err
			}
			for u, dil := range dilations {
				upfx := fmt.Sprintf("%s.%d", bpfx, u+2)
				unit := &blk.Units[u]
				if unit.Act1, err = loadSnakeBeta(store, upfx+".act1"); err != nil {
					return err
				}
				if unit.Conv1, err = loadConv1d(store, upfx+".conv1.conv", 1, dil); err != nil {
					return err
				}
				if unit.Act2, err = loadSnakeBeta(store, upfx+".act2"); err != nil {
					return err
				}
				if unit.Conv2, err = loadConv1d(store, upfx+".conv2.conv", 1, 1); err != nil {
					return err
				}
			}
			return nil
		})
	}

	if pool == nil {
		return local.wait()
	}
	return nil
}

func decodeTensorToF32With(t eosruntime.SafeTensorData, parallel bool) ([]float32, error) {
	var n int64 = 1
	for _, d := range t.Shape {
		n *= d
	}
	out := make([]float32, n)
	raw := t.Bytes
	run := func(fn func(start, end int)) {
		if parallel && n >= 65536 {
			parallelRows(int(n), 1, fn)
		} else {
			fn(0, int(n))
		}
	}
	switch t.DType {
	case "F32":
		if len(raw) != int(n)*4 {
			return nil, fmt.Errorf("tensor %q F32 byte length %d != %d", t.Name, len(raw), n*4)
		}
		run(func(start, end int) {
			copyBytesToF32LE(out[start:end], raw[start*4:end*4])
		})
	case "BF16":
		if len(raw) != int(n)*2 {
			return nil, fmt.Errorf("tensor %q BF16 byte length %d != %d", t.Name, len(raw), n*2)
		}
		run(func(start, end int) {
			for i := start; i < end; i++ {
				out[i] = bf16ToFloat32(binary.LittleEndian.Uint16(raw[i*2:]))
			}
		})
	case "F16":
		if len(raw) != int(n)*2 {
			return nil, fmt.Errorf("tensor %q F16 byte length %d != %d", t.Name, len(raw), n*2)
		}
		run(func(start, end int) {
			for i := start; i < end; i++ {
				out[i] = fp16ToFloat32(binary.LittleEndian.Uint16(raw[i*2:]))
			}
		})
	default:
		return nil, fmt.Errorf("tensor %q unsupported dtype %q", t.Name, t.DType)
	}
	return out, nil
}

func decodeTensorToF32(t eosruntime.SafeTensorData) ([]float32, error) {
	return decodeTensorToF32With(t, true)
}

func bf16ToFloat32(bits uint16) float32 {
	return math.Float32frombits(uint32(bits) << 16)
}

func float32ToBF16(v float32) uint16 {
	u := math.Float32bits(v)
	// Round-to-nearest-even.
	rounding := uint32(0x7fff) + ((u >> 16) & 1)
	return uint16((u + rounding) >> 16)
}

func fp16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) & 1
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h) & 0x3ff
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign << 31)
		}
		for mant&0x400 == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= 0x3ff
		return math.Float32frombits((sign << 31) | ((exp + 112) << 23) | (mant << 13))
	case 0x1f:
		return math.Float32frombits((sign << 31) | 0x7f800000 | (mant << 13))
	default:
		return math.Float32frombits((sign << 31) | ((exp + 112) << 23) | (mant << 13))
	}
}
