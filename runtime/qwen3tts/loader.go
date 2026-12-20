package qwen3tts

import (
	"encoding/binary"
	"fmt"
	"math"
	"path/filepath"
	"strings"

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

func fastRoundClamp(x float32, hi int32) int32 {
	fhi := float32(hi)
	if x >= fhi {
		return hi
	}
	if x <= -fhi {
		return -hi
	}
	if x >= 0 {
		return int32(x + 0.5)
	}
	return int32(x - 0.5)
}

func quantizeGroupQ8(src []float32, dst []int8) float32 {
	var maxAbs float32
	for _, v := range src {
		av := v
		if av < 0 {
			av = -av
		}
		if av > maxAbs {
			maxAbs = av
		}
	}
	if maxAbs == 0 {
		clear(dst)
		return 0
	}
	scale := maxAbs / 127.0
	inv := 127.0 / maxAbs
	for c, v := range src {
		dst[c] = int8(fastRoundClamp(v*inv, 127))
	}
	return scale
}

func quantizeGroupQ4(src []float32, dstRow []byte, c0 int) float32 {
	var maxAbs float32
	for _, v := range src {
		av := v
		if av < 0 {
			av = -av
		}
		if av > maxAbs {
			maxAbs = av
		}
	}
	n := len(src)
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

// ModelWeights bundles Talker, CodePredictor, and Codec12Hz weights for CPU or GPU backends.
type ModelWeights struct {
	Quant  QuantMode
	Talker TalkerWeights
	Codec  Codec12HzWeights
}

// LoadModelWeights loads Talker + CodePredictor from model.safetensors (or sharded index)
// and Codec12Hz decoder weights from speech_tokenizer/model.safetensors.
func LoadModelWeights(dir string, cfg *Config, quant QuantMode) (*ModelWeights, error) {
	if quant == "" {
		quant = QuantF32
	}
	mainCol, err := eosruntime.ReadSafeTensorsCollectionFromDir(dir)
	if err != nil {
		return nil, fmt.Errorf("read main safetensors metadata in %s: %w", dir, err)
	}
	talker, err := loadTalkerWeights(dir, mainCol, cfg, quant)
	if err != nil {
		return nil, err
	}

	codecDir := filepath.Join(dir, "speech_tokenizer")
	codecCol, err := eosruntime.ReadSafeTensorsCollectionFromDir(codecDir)
	if err != nil {
		return nil, fmt.Errorf("read speech_tokenizer safetensors metadata in %s: %w", codecDir, err)
	}
	codec, err := loadCodec12HzWeights(codecDir, codecCol, cfg.SpeechTok.DecoderConfig)
	if err != nil {
		return nil, err
	}
	return &ModelWeights{
		Quant:  quant,
		Talker: talker,
		Codec:  codec,
	}, nil
}

func loadTensorRaw(dir string, col eosruntime.SafeTensorsCollection, name string) (eosruntime.SafeTensorData, error) {
	m, err := eosruntime.LoadSafeTensorData(col, dir, []string{name})
	if err != nil {
		return eosruntime.SafeTensorData{}, err
	}
	t, ok := m[name]
	if !ok {
		return eosruntime.SafeTensorData{}, fmt.Errorf("tensor %q not found", name)
	}
	return t, nil
}

func loadTensorOptionalF32(dir string, col eosruntime.SafeTensorsCollection, name string) ([]float32, bool, error) {
	if _, ok := col.Tensors[name]; !ok {
		return nil, false, nil
	}
	vals, err := loadTensorF32(dir, col, name)
	if err != nil {
		return nil, false, err
	}
	return vals, true, nil
}

func loadTensorF32(dir string, col eosruntime.SafeTensorsCollection, name string) ([]float32, error) {
	t, err := loadTensorRaw(dir, col, name)
	if err != nil {
		return nil, err
	}
	return decodeTensorToF32(t)
}

func loadEmbedding(dir string, col eosruntime.SafeTensorsCollection, name string, quant QuantMode) (EmbeddingWeight, error) {
	t, err := loadTensorRaw(dir, col, name)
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
			parallelRows(vocab, dim, func(start, end int) {
				off0 := start * dim
				off1 := end * dim
				for i := off0; i < off1; i++ {
					bf16[i] = binary.LittleEndian.Uint16(raw[i*2:])
				}
			})
			return EmbeddingWeight{Vocab: vocab, Dim: dim, Quant: QuantBF16, BF16: bf16}, nil
		}
		if quant == QuantBF16 {
			f32, err := decodeTensorToF32(t)
			if err != nil {
				return EmbeddingWeight{}, err
			}
			bf16 := make([]uint16, len(f32))
			for i, v := range f32 {
				bf16[i] = float32ToBF16(v)
			}
			return EmbeddingWeight{Vocab: vocab, Dim: dim, Quant: QuantBF16, BF16: bf16}, nil
		}
	}
	f32, err := decodeTensorToF32(t)
	if err != nil {
		return EmbeddingWeight{}, err
	}
	return NewEmbeddingWeightF32(vocab, dim, f32), nil
}

func loadLinear(dir string, col eosruntime.SafeTensorsCollection, prefix string, quant QuantMode, requireBias bool) (LinearWeight, error) {
	wName := prefix + ".weight"
	t, err := loadTensorRaw(dir, col, wName)
	if err != nil {
		return LinearWeight{}, err
	}
	if len(t.Shape) != 2 {
		return LinearWeight{}, fmt.Errorf("linear %q expected 2D shape, got %v", wName, t.Shape)
	}
	rows, cols := int(t.Shape[0]), int(t.Shape[1])
	var bias []float32
	if b, ok, err := loadTensorOptionalF32(dir, col, prefix+".bias"); err != nil {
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
		parallelRows(rows, cols, func(start, end int) {
			off0 := start * cols
			off1 := end * cols
			for i := off0; i < off1; i++ {
				bf16[i] = binary.LittleEndian.Uint16(raw[i*2:])
			}
		})
		return LinearWeight{Rows: rows, Cols: cols, Quant: QuantBF16, BF16: bf16, Bias: bias}, nil
	}
	if (quant == QuantQ8 || quant == QuantQ4) && (t.DType == "BF16" || t.DType == "F16" || t.DType == "F32") {
		return quantizeRawTensor(rows, cols, t, bias, quant)
	}
	f32, err := decodeTensorToF32(t)
	if err != nil {
		return LinearWeight{}, err
	}
	return QuantizeLinearF32(rows, cols, f32, bias, quant), nil
}

// quantizeRawTensor quantizes BF16, F16, or F32 safetensors bytes directly into
// grouped Q8 or Q4 without allocating an intermediate full-matrix FP32 buffer.
func quantizeRawTensor(rows, cols int, t eosruntime.SafeTensorData, bias []float32, mode QuantMode) (LinearWeight, error) {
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

	switch mode {
	case QuantQ8:
		q := make([]int8, total)
		scales := make([]float32, rows*gpr)
		parallelRows(rows, cols, func(start, end int) {
			buf := make([]float32, gs)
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
		parallelRows(rows, cols, func(start, end int) {
			buf := make([]float32, gs)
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

func loadDecoderLayer(dir string, col eosruntime.SafeTensorsCollection, prefix string, quant QuantMode, withQKNorm, withLayerScale bool) (DecoderLayerWeights, error) {
	var lw DecoderLayerWeights
	var err error
	if lw.InputNorm, err = loadTensorF32(dir, col, prefix+".input_layernorm.weight"); err != nil {
		return lw, err
	}
	if lw.PostNorm, err = loadTensorF32(dir, col, prefix+".post_attention_layernorm.weight"); err != nil {
		return lw, err
	}
	if lw.QProj, err = loadLinear(dir, col, prefix+".self_attn.q_proj", quant, false); err != nil {
		return lw, err
	}
	if lw.KProj, err = loadLinear(dir, col, prefix+".self_attn.k_proj", quant, false); err != nil {
		return lw, err
	}
	if lw.VProj, err = loadLinear(dir, col, prefix+".self_attn.v_proj", quant, false); err != nil {
		return lw, err
	}
	if lw.OProj, err = loadLinear(dir, col, prefix+".self_attn.o_proj", quant, false); err != nil {
		return lw, err
	}
	if withQKNorm {
		if lw.QNorm, err = loadTensorF32(dir, col, prefix+".self_attn.q_norm.weight"); err != nil {
			return lw, err
		}
		if lw.KNorm, err = loadTensorF32(dir, col, prefix+".self_attn.k_norm.weight"); err != nil {
			return lw, err
		}
	}
	if lw.GateProj, err = loadLinear(dir, col, prefix+".mlp.gate_proj", quant, false); err != nil {
		return lw, err
	}
	if lw.UpProj, err = loadLinear(dir, col, prefix+".mlp.up_proj", quant, false); err != nil {
		return lw, err
	}
	if lw.DownProj, err = loadLinear(dir, col, prefix+".mlp.down_proj", quant, false); err != nil {
		return lw, err
	}
	if withLayerScale {
		if lw.AttnLayerScale, err = loadTensorF32(dir, col, prefix+".self_attn_layer_scale.scale"); err != nil {
			return lw, err
		}
		if lw.MLPLayerScale, err = loadTensorF32(dir, col, prefix+".mlp_layer_scale.scale"); err != nil {
			return lw, err
		}
	}
	return lw, nil
}

func loadTalkerWeights(dir string, col eosruntime.SafeTensorsCollection, cfg *Config, quant QuantMode) (TalkerWeights, error) {
	var tw TalkerWeights
	var err error
	tw.TextHiddenSize = cfg.Talker.TextHiddenSize
	tw.TalkerHiddenDim = cfg.Talker.HiddenSize

	if tw.TextEmbedding, err = loadEmbedding(dir, col, "talker.model.text_embedding.weight", quant); err != nil {
		return tw, err
	}
	if tw.CodecEmbedding, err = loadEmbedding(dir, col, "talker.model.codec_embedding.weight", quant); err != nil {
		return tw, err
	}
	if tw.TextProjFC1, err = loadLinear(dir, col, "talker.text_projection.linear_fc1", QuantF32, true); err != nil {
		return tw, err
	}
	if tw.TextProjFC2, err = loadLinear(dir, col, "talker.text_projection.linear_fc2", QuantF32, true); err != nil {
		return tw, err
	}
	tw.Layers = make([]DecoderLayerWeights, cfg.Talker.NumHiddenLayers)
	for i := 0; i < cfg.Talker.NumHiddenLayers; i++ {
		prefix := fmt.Sprintf("talker.model.layers.%d", i)
		if tw.Layers[i], err = loadDecoderLayer(dir, col, prefix, quant, true, false); err != nil {
			return tw, err
		}
	}
	if tw.FinalNorm, err = loadTensorF32(dir, col, "talker.model.norm.weight"); err != nil {
		return tw, err
	}
	if tw.CodecHead, err = loadLinear(dir, col, "talker.codec_head", quant, false); err != nil {
		return tw, err
	}

	// CodePredictor
	cpCfg := cfg.Talker.CodePredictorConfig
	cp := &tw.CodePredictor
	if _, hasProj := col.Tensors["talker.code_predictor.small_to_mtp_projection.weight"]; hasProj {
		proj, err := loadLinear(dir, col, "talker.code_predictor.small_to_mtp_projection", QuantF32, false)
		if err != nil {
			return tw, err
		}
		cp.SmallToMTPProj = &proj
	}
	nSub := cpCfg.NumCodeGroups - 1
	cp.CodecEmbedding = make([]EmbeddingWeight, nSub)
	cp.LMHead = make([]LinearWeight, nSub)
	for g := 0; g < nSub; g++ {
		embName := fmt.Sprintf("talker.code_predictor.model.codec_embedding.%d.weight", g)
		if cp.CodecEmbedding[g], err = loadEmbedding(dir, col, embName, quant); err != nil {
			return tw, err
		}
		headPrefix := fmt.Sprintf("talker.code_predictor.lm_head.%d", g)
		if cp.LMHead[g], err = loadLinear(dir, col, headPrefix, quant, false); err != nil {
			return tw, err
		}
	}
	cp.Layers = make([]DecoderLayerWeights, cpCfg.NumHiddenLayers)
	for i := 0; i < cpCfg.NumHiddenLayers; i++ {
		prefix := fmt.Sprintf("talker.code_predictor.model.layers.%d", i)
		if cp.Layers[i], err = loadDecoderLayer(dir, col, prefix, quant, true, false); err != nil {
			return tw, err
		}
	}
	if cp.FinalNorm, err = loadTensorF32(dir, col, "talker.code_predictor.model.norm.weight"); err != nil {
		return tw, err
	}
	return tw, nil
}

func loadConv1d(dir string, col eosruntime.SafeTensorsCollection, prefix string, groups, dilation int) (Conv1dWeight, error) {
	t, err := loadTensorRaw(dir, col, prefix+".weight")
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
	bias, _, err := loadTensorOptionalF32(dir, col, prefix+".bias")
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

func loadConvTranspose1d(dir string, col eosruntime.SafeTensorsCollection, prefix string, stride int) (ConvTranspose1dWeight, error) {
	t, err := loadTensorRaw(dir, col, prefix+".weight")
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
	bias, _, err := loadTensorOptionalF32(dir, col, prefix+".bias")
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

func loadSnakeBeta(dir string, col eosruntime.SafeTensorsCollection, prefix string) (SnakeBetaParams, error) {
	alpha, err := loadTensorF32(dir, col, prefix+".alpha")
	if err != nil {
		return SnakeBetaParams{}, err
	}
	beta, err := loadTensorF32(dir, col, prefix+".beta")
	if err != nil {
		return SnakeBetaParams{}, err
	}
	return SnakeBetaParams{Alpha: alpha, Beta: beta}, nil
}

func loadNormalizedCodebook(dir string, col eosruntime.SafeTensorsCollection, prefix string) ([]float32, int, int, error) {
	embT, err := loadTensorRaw(dir, col, prefix+".embedding_sum")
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
	usage, err := loadTensorF32(dir, col, prefix+".cluster_usage")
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

func loadCodec12HzWeights(dir string, col eosruntime.SafeTensorsCollection, dc SpeechTokenizerDecoderConfig) (Codec12HzWeights, error) {
	pfx := "decoder."
	if _, ok := col.Tensors[pfx+"pre_conv.conv.weight"]; !ok {
		if _, ok2 := col.Tensors["pre_conv.conv.weight"]; ok2 {
			pfx = ""
		}
	}

	var cw Codec12HzWeights
	cw.Config = dc
	cw.RVQOutputDim = dc.CodebookDim
	cw.RVQCodebookDim = dc.CodebookDim / 2
	cw.RVQCodebookSize = dc.CodebookSize

	var err error
	// RVQ first (1 semantic codebook)
	if cw.RVQFirstCodebook, _, _, err = loadNormalizedCodebook(dir, col, pfx+"quantizer.rvq_first.vq.layers.0._codebook"); err != nil {
		return cw, err
	}
	if cw.RVQFirstOutProj, err = loadTensorF32(dir, col, pfx+"quantizer.rvq_first.output_proj.weight"); err != nil {
		return cw, err
	}

	// RVQ rest (num_quantizers - 1 acoustic codebooks)
	nRest := dc.NumQuantizers - 1
	cw.RVQRestCodebooks = make([][]float32, nRest)
	for j := 0; j < nRest; j++ {
		cbPfx := fmt.Sprintf("%squantizer.rvq_rest.vq.layers.%d._codebook", pfx, j)
		if cw.RVQRestCodebooks[j], _, _, err = loadNormalizedCodebook(dir, col, cbPfx); err != nil {
			return cw, err
		}
	}
	if cw.RVQRestOutProj, err = loadTensorF32(dir, col, pfx+"quantizer.rvq_rest.output_proj.weight"); err != nil {
		return cw, err
	}

	// Pre-conv
	if cw.PreConv, err = loadConv1d(dir, col, pfx+"pre_conv.conv", 1, 1); err != nil {
		return cw, err
	}

	// Pre-transformer
	if cw.PreTransformerInputProj, err = loadLinear(dir, col, pfx+"pre_transformer.input_proj", QuantF32, false); err != nil {
		return cw, err
	}
	cw.PreTransformerLayers = make([]DecoderLayerWeights, dc.NumHiddenLayers)
	for i := 0; i < dc.NumHiddenLayers; i++ {
		lpfx := fmt.Sprintf("%spre_transformer.layers.%d", pfx, i)
		if cw.PreTransformerLayers[i], err = loadDecoderLayer(dir, col, lpfx, QuantF32, false, true); err != nil {
			return cw, err
		}
	}
	if cw.PreTransformerNorm, err = loadTensorF32(dir, col, pfx+"pre_transformer.norm.weight"); err != nil {
		return cw, err
	}
	if cw.PreTransformerOutputProj, err = loadLinear(dir, col, pfx+"pre_transformer.output_proj", QuantF32, false); err != nil {
		return cw, err
	}

	// Upsample stages (ConvTranspose1d + ConvNeXtBlock)
	cw.UpsampleStages = make([]CodecUpsampleStageWeights, len(dc.UpsamplingRatios))
	for s, factor := range dc.UpsamplingRatios {
		spfx := fmt.Sprintf("%supsample.%d", pfx, s)
		if cw.UpsampleStages[s].ConvT, err = loadConvTranspose1d(dir, col, spfx+".0.conv", factor); err != nil {
			return cw, err
		}
		cnx := &cw.UpsampleStages[s].ConvNeXt
		if cnx.DWConv, err = loadConv1d(dir, col, spfx+".1.dwconv.conv", dc.LatentDim, 1); err != nil {
			return cw, err
		}
		if cnx.NormWeight, err = loadTensorF32(dir, col, spfx+".1.norm.weight"); err != nil {
			return cw, err
		}
		if cnx.NormBias, err = loadTensorF32(dir, col, spfx+".1.norm.bias"); err != nil {
			return cw, err
		}
		if cnx.PWConv1, err = loadLinear(dir, col, spfx+".1.pwconv1", QuantF32, false); err != nil {
			return cw, err
		}
		if cnx.PWConv2, err = loadLinear(dir, col, spfx+".1.pwconv2", QuantF32, false); err != nil {
			return cw, err
		}
		if cnx.Gamma, err = loadTensorF32(dir, col, spfx+".1.gamma"); err != nil {
			return cw, err
		}
	}

	// BigVGAN decoder
	if cw.DecoderInitConv, err = loadConv1d(dir, col, pfx+"decoder.0.conv", 1, 1); err != nil {
		return cw, err
	}
	cw.DecoderBlocks = make([]CodecDecoderBlockWeights, len(dc.UpsampleRates))
	dilations := [3]int{1, 3, 9}
	for b, rate := range dc.UpsampleRates {
		bpfx := fmt.Sprintf("%sdecoder.%d.block", pfx, b+1)
		blk := &cw.DecoderBlocks[b]
		if blk.Act, err = loadSnakeBeta(dir, col, bpfx+".0"); err != nil {
			return cw, err
		}
		if blk.ConvT, err = loadConvTranspose1d(dir, col, bpfx+".1.conv", rate); err != nil {
			return cw, err
		}
		for u, dil := range dilations {
			upfx := fmt.Sprintf("%s.%d", bpfx, u+2)
			unit := &blk.Units[u]
			if unit.Act1, err = loadSnakeBeta(dir, col, upfx+".act1"); err != nil {
				return cw, err
			}
			if unit.Conv1, err = loadConv1d(dir, col, upfx+".conv1.conv", 1, dil); err != nil {
				return cw, err
			}
			if unit.Act2, err = loadSnakeBeta(dir, col, upfx+".act2"); err != nil {
				return cw, err
			}
			if unit.Conv2, err = loadConv1d(dir, col, upfx+".conv2.conv", 1, 1); err != nil {
				return cw, err
			}
		}
	}
	finalIdx := len(dc.UpsampleRates) + 1
	if cw.DecoderFinalAct, err = loadSnakeBeta(dir, col, fmt.Sprintf("%sdecoder.%d", pfx, finalIdx)); err != nil {
		return cw, err
	}
	if cw.DecoderFinalConv, err = loadConv1d(dir, col, fmt.Sprintf("%sdecoder.%d.conv", pfx, finalIdx+1), 1, 1); err != nil {
		return cw, err
	}
	return cw, nil
}

func decodeTensorToF32(t eosruntime.SafeTensorData) ([]float32, error) {
	var n int64 = 1
	for _, d := range t.Shape {
		n *= d
	}
	out := make([]float32, n)
	raw := t.Bytes
	switch t.DType {
	case "F32":
		if len(raw) != int(n)*4 {
			return nil, fmt.Errorf("tensor %q F32 byte length %d != %d", t.Name, len(raw), n*4)
		}
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
	case "BF16":
		if len(raw) != int(n)*2 {
			return nil, fmt.Errorf("tensor %q BF16 byte length %d != %d", t.Name, len(raw), n*2)
		}
		for i := range out {
			out[i] = bf16ToFloat32(binary.LittleEndian.Uint16(raw[i*2:]))
		}
	case "F16":
		if len(raw) != int(n)*2 {
			return nil, fmt.Errorf("tensor %q F16 byte length %d != %d", t.Name, len(raw), n*2)
		}
		for i := range out {
			out[i] = fp16ToFloat32(binary.LittleEndian.Uint16(raw[i*2:]))
		}
	default:
		return nil, fmt.Errorf("tensor %q unsupported dtype %q", t.Name, t.DType)
	}
	return out, nil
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
