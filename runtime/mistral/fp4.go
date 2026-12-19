package mistral

import (
	"errors"
	"fmt"
	"math"
)

var errFP4Shape = errors.New("mistral: invalid FP4 matvec shape or buffer length")

// Valid scale codes form a contiguous range starting at zero for each format.
// Fold only the first multiply into these tables to keep the scalar rounding
// order, including subnormal and zero block scales.
var (
	nvfp4Blocks = fp4BlockTable(0x7f, func(s byte) float32 {
		v, _ := decodeE4M3FNScale(s)
		return v
	})
	mxfp4Blocks = fp4BlockTable(0xff, func(s byte) float32 {
		return float32(math.Ldexp(1, int(s)-127))
	})
)

func fp4BlockTable(count int, scale func(byte) float32) [][16]float32 {
	table := make([][16]float32, count)
	for s := range table {
		factor := scale(byte(s))
		for n := range table[s] {
			table[s][n] = decodeE2M1(byte(n)) * factor
		}
	}
	return table
}

// NVFP4MatVec computes y = W*x for row-major NVFP4 weights. Each byte stores
// two E2M1 values (low nibble first); one nonnegative E4M3FN scale is used per
// group of 16 columns, and multiplier is the positive finite tensor scale.
// packed must contain exactly rows*ceil(cols/2) bytes and scales exactly
// rows*ceil(cols/16) bytes. The unused high nibble of an odd final column is
// ignored.
func NVFP4MatVec(packed, scales []byte, multiplier float32, x []float32, rows, cols int) ([]float32, error) {
	if err := validateFP4MatVec(packed, scales, x, rows, cols, 16); err != nil {
		return nil, err
	}
	if !(multiplier > 0) || math.IsInf(float64(multiplier), 0) {
		return nil, errors.New("mistral: NVFP4 tensor multiplier must be positive and finite")
	}
	return fp4MatVec(packed, scales, x, rows, cols, 16, multiplier, nvfp4Blocks)
}

// MXFP4MatVec computes y = W*x for row-major MXFP4 weights. Each byte stores
// two E2M1 values (low nibble first), with one UE8M0 scale per group of 32
// columns. packed must contain exactly rows*ceil(cols/2) bytes and scales
// exactly rows*ceil(cols/32) bytes. The unused high nibble of an odd final
// column is ignored. UE8M0 encodings 0..254 represent 2^(e-127); 255 is reserved.
func MXFP4MatVec(packed, scales []byte, x []float32, rows, cols int) ([]float32, error) {
	if err := validateFP4MatVec(packed, scales, x, rows, cols, 32); err != nil {
		return nil, err
	}
	return fp4MatVec(packed, scales, x, rows, cols, 32, 1, mxfp4Blocks)
}

func fp4MatVec(packed, scales []byte, x []float32, rows, cols, block int, multiplier float32, table [][16]float32) ([]float32, error) {
	out := make([]float32, rows)
	blocks := 1 + (cols-1)/block
	stride := cols/2 + cols%2
	for r := 0; r < rows; r++ {
		data := packed[r*stride : (r+1)*stride]
		var sum float32
		for i, s := range scales[r*blocks : (r+1)*blocks] {
			if int(s) >= len(table) {
				return nil, fmt.Errorf("mistral: invalid FP4 scale 0x%02x at row %d block %d", s, r, i)
			}
			values := &table[s]
			c := i * block
			end := c + min(block, cols-c)
			for ; c < end-1; c += 2 {
				pair := data[c/2]
				sum += values[pair&15] * multiplier * x[c]
				sum += values[pair>>4] * multiplier * x[c+1]
			}
			if c < end {
				sum += values[data[c/2]&15] * multiplier * x[c]
			}
		}
		out[r] = sum
	}
	return out, nil
}

func validateFP4MatVec(packed, scales []byte, x []float32, rows, cols, block int) error {
	if rows <= 0 || cols <= 0 || len(x) != cols {
		return errFP4Shape
	}
	// Check arithmetic before deriving expected lengths or indexing buffers.
	if rows > math.MaxInt/cols || rows > math.MaxInt/(cols/2+cols%2) {
		return errFP4Shape
	}
	blocksPerRow := 1 + (cols-1)/block
	if rows > math.MaxInt/blocksPerRow {
		return errFP4Shape
	}
	if len(packed) != rows*(cols/2+cols%2) || len(scales) != rows*blocksPerRow {
		return errFP4Shape
	}
	return nil
}

func decodeE2M1(n byte) float32 {
	sign := float32(1)
	if n&8 != 0 {
		sign = -1
	}
	e, m := (n>>1)&3, n&1
	var v float32
	if e == 0 {
		v = float32(m) * 0.5
	} else {
		v = float32(1+float32(m)*0.5) * float32(uint32(1)<<(e-1))
	}
	return sign * v
}

func decodeE4M3FNScale(b byte) (float32, bool) {
	if b&0x80 != 0 || b == 0x7f {
		return 0, false
	}
	e, m := (b>>3)&0x0f, b&7
	if e == 0 {
		return float32(m) * float32(math.Ldexp(1, -9)), true
	}
	return float32(1+float32(m)/8) * float32(math.Ldexp(1, int(e)-7)), true
}
