// Package moecheckpoint prepares routed MoE checkpoints.
package moecheckpoint

import (
	"fmt"
	"math"
)

var nvfp4E2M1 = [16]float32{
	0, 0.5, 1, 1.5, 2, 3, 4, 6,
	float32(math.Copysign(0, -1)), -0.5, -1, -1.5, -2, -3, -4, -6,
}

var nvfp4Table [16]float32
var e4m3Table [256]float32

func init() {
	copy(nvfp4Table[:], nvfp4E2M1[:])
	for i := range e4m3Table {
		e4m3Table[i] = decodeF8E4M3FN(byte(i))
	}
}

// DecodeF8E4M3FN decodes one FP8 value.
func DecodeF8E4M3FN(b byte) float32 { return e4m3Table[b] }

func decodeF8E4M3FN(b byte) float32 {
	sign := b >> 7
	exp := (b >> 3) & 0xF
	mant := b & 0x7
	if exp == 0xF && mant == 0x7 {
		return float32(math.NaN())
	}
	var mag float32
	if exp == 0 {
		mag = float32(math.Ldexp(float64(mant)/8, -6))
	} else {
		mag = float32(math.Ldexp(1+float64(mant)/8, int(exp)-7))
	}
	if sign != 0 {
		return -mag
	}
	return mag
}

// RoundBF16 rounds to BF16 precision.
func RoundBF16(f float32) float32 {
	bits := math.Float32bits(f)
	if math.IsNaN(float64(f)) {
		return math.Float32frombits((bits & 0xFFFF0000) | 0x00400000)
	}
	if math.IsInf(float64(f), 0) {
		return f
	}
	bits += 0x7FFF + ((bits >> 16) & 1)
	return math.Float32frombits(bits & 0xFFFF0000)
}

// DequantizeNVFP4Matrix dequantizes one NVFP4 matrix.
func DequantizeNVFP4Matrix(codes, scales []byte, amax, denom float32, rows, cols int) ([]float32, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("invalid NVFP4 matrix shape [%d %d]", rows, cols)
	}
	if denom == 0 {
		return nil, fmt.Errorf("NVFP4 denom is zero")
	}
	total := rows * cols
	if cols%2 != 0 || total%16 != 0 {
		return nil, fmt.Errorf("NVFP4 matrix shape [%d %d] is not 16-element aligned", rows, cols)
	}
	if len(codes) != total/2 {
		return nil, fmt.Errorf("NVFP4 codes have %d bytes, want %d", len(codes), total/2)
	}
	if len(scales) != total/16 {
		return nil, fmt.Errorf("NVFP4 scales have %d bytes, want %d", len(scales), total/16)
	}
	factor := amax / denom
	out := make([]float32, total)
	for idx := range out {
		row := idx / cols
		col := idx % cols
		codeByte := codes[row*(cols/2)+col/2]
		var nibble byte
		if col%2 == 0 {
			nibble = codeByte & 0xF
		} else {
			nibble = codeByte >> 4
		}
		scale := e4m3Table[scales[idx/16]] * factor
		out[idx] = RoundBF16(nvfp4Table[nibble] * scale)
	}
	return out, nil
}

// DequantizeMXFP8Matrix dequantizes one MXFP8 matrix.
func DequantizeMXFP8Matrix(weights, scales []byte, rows, cols int) ([]float32, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("invalid MXFP8 matrix shape [%d %d]", rows, cols)
	}
	total := rows * cols
	if total%32 != 0 {
		return nil, fmt.Errorf("MXFP8 matrix shape [%d %d] is not 32-element aligned", rows, cols)
	}
	if len(weights) != total {
		return nil, fmt.Errorf("MXFP8 weights have %d bytes, want %d", len(weights), total)
	}
	if len(scales) != total/32 {
		return nil, fmt.Errorf("MXFP8 scales have %d bytes, want %d", len(scales), total/32)
	}
	out := make([]float32, total)
	for group := range scales {
		factor := float32(math.Exp2(float64(scales[group]) - 127))
		for i := range 32 {
			idx := group*32 + i
			out[idx] = RoundBF16(e4m3Table[weights[idx]] * factor)
		}
	}
	return out, nil
}

// DeinterleaveGateUpRows de-interleaves gate and up rows.
func DeinterleaveGateUpRows(src []float32, rows, cols int) ([]float32, error) {
	if rows <= 0 || cols <= 0 || rows%2 != 0 {
		return nil, fmt.Errorf("invalid gate-up shape [%d %d]", rows, cols)
	}
	if len(src) != rows*cols {
		return nil, fmt.Errorf("gate-up values have %d elements, want %d", len(src), rows*cols)
	}
	out := make([]float32, len(src))
	half := rows / 2
	for i := range half {
		copy(out[i*cols:(i+1)*cols], src[(2*i)*cols:(2*i+1)*cols])
		copy(out[(half+i)*cols:(half+i+1)*cols], src[(2*i+1)*cols:(2*i+2)*cols])
	}
	return out, nil
}
