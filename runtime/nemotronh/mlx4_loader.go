package nemotronh

import (
	"encoding/binary"
	"fmt"
	"math"
)

// MLX4Matrix holds a row-major MLX affine 4-bit quantized matrix (group_size=64, bits=4).
// Weight layout: uint32 packed 8 x 4-bit unsigned nibbles per word (low nibble first).
// Dequantized element: w = float32(q) * bf16(scale) + bf16(bias).
type MLX4Matrix struct {
	Rows      int
	Cols      int
	GroupSize int
	Weights   []byte // raw uint32 LE bytes: Rows * (Cols/8) * 4
	Scales    []byte // raw BF16 LE bytes:   Rows * (Cols/GroupSize) * 2
	Biases    []byte // raw BF16 LE bytes:   Rows * (Cols/GroupSize) * 2
}

// Validate checks shape and byte-length invariants of an MLX4Matrix.
func (m MLX4Matrix) Validate() error {
	if m.Rows <= 0 || m.Cols <= 0 {
		return fmt.Errorf("nemotronh: invalid MLX4 shape %dx%d", m.Rows, m.Cols)
	}
	gs := m.GroupSize
	if gs <= 0 {
		gs = 64
	}
	if m.Cols%8 != 0 || m.Cols%gs != 0 {
		return fmt.Errorf("nemotronh: MLX4 cols=%d must be divisible by 8 and group_size=%d", m.Cols, gs)
	}
	wantW := m.Rows * (m.Cols / 8) * 4
	wantSB := m.Rows * (m.Cols / gs) * 2
	if len(m.Weights) != wantW || len(m.Scales) != wantSB || len(m.Biases) != wantSB {
		return fmt.Errorf("nemotronh: MLX4 byte mismatch (%dx%d gs=%d): w=%d/%d sc=%d/%d bi=%d/%d",
			m.Rows, m.Cols, gs, len(m.Weights), wantW, len(m.Scales), wantSB, len(m.Biases), wantSB)
	}
	return nil
}

// MLX4BF16ToF32 decodes a little-endian uint16 BF16 value to float32.
func MLX4BF16ToF32(b []byte) float32 {
	u := binary.LittleEndian.Uint16(b)
	return math.Float32frombits(uint32(u) << 16)
}

// MLX4F32ToBF16 encodes a float32 to round-to-nearest-even BF16 uint16.
func MLX4F32ToBF16(f float32) uint16 {
	u := math.Float32bits(f)
	round := uint32(0x7fff) + ((u >> 16) & 1)
	return uint16((u + round) >> 16)
}

// PackMLX4Affine quantizes a row-major float32 matrix [rows, cols] into MLX affine 4-bit format.
func PackMLX4Affine(w []float32, rows, cols, groupSize int) (MLX4Matrix, error) {
	if groupSize <= 0 {
		groupSize = 64
	}
	if rows <= 0 || cols <= 0 || cols%8 != 0 || cols%groupSize != 0 {
		return MLX4Matrix{}, fmt.Errorf("nemotronh: invalid PackMLX4Affine shape %dx%d gs=%d", rows, cols, groupSize)
	}
	if len(w) != rows*cols {
		return MLX4Matrix{}, fmt.Errorf("nemotronh: weight len=%d != %d", len(w), rows*cols)
	}
	groups := cols / groupSize
	wordsPerRow := cols / 8
	m := MLX4Matrix{
		Rows:      rows,
		Cols:      cols,
		GroupSize: groupSize,
		Weights:   make([]byte, rows*wordsPerRow*4),
		Scales:    make([]byte, rows*groups*2),
		Biases:    make([]byte, rows*groups*2),
	}
	for r := 0; r < rows; r++ {
		row := w[r*cols : (r+1)*cols]
		for g := 0; g < groups; g++ {
			base := g * groupSize
			minV, maxV := row[base], row[base]
			for j := 1; j < groupSize; j++ {
				v := row[base+j]
				if v < minV {
					minV = v
				}
				if v > maxV {
					maxV = v
				}
			}
			scale := (maxV - minV) / 15.0
			bias := minV
			sb := MLX4F32ToBF16(scale)
			bb := MLX4F32ToBF16(bias)
			sbIdx := (r*groups + g) * 2
			binary.LittleEndian.PutUint16(m.Scales[sbIdx:], sb)
			binary.LittleEndian.PutUint16(m.Biases[sbIdx:], bb)
			sEff := math.Float32frombits(uint32(sb) << 16)
			bEff := math.Float32frombits(uint32(bb) << 16)
			invS := float32(0)
			if sEff > 0 {
				invS = 1.0 / sEff
			}
			for wi := 0; wi < groupSize/8; wi++ {
				var word uint32
				for j := 0; j < 8; j++ {
					v := row[base+wi*8+j]
					q := 0
					if sEff > 0 {
						qf := math.Round(float64((v - bEff) * invS))
						if qf < 0 {
							qf = 0
						} else if qf > 15 {
							qf = 15
						}
						q = int(qf)
					}
					word |= uint32(q) << uint(j*4)
				}
				wIdx := (r*wordsPerRow + (base/8 + wi)) * 4
				binary.LittleEndian.PutUint32(m.Weights[wIdx:], word)
			}
		}
	}
	return m, nil
}

// MLX4AffineDequantRow dequantizes row `row` of m into dst (length m.Cols).
func MLX4AffineDequantRow(m MLX4Matrix, row int, dst []float32) error {
	gs := m.GroupSize
	if gs <= 0 {
		gs = 64
	}
	if row < 0 || row >= m.Rows || len(dst) != m.Cols {
		return fmt.Errorf("nemotronh: MLX4AffineDequantRow invalid row=%d (rows=%d) or dst=%d (cols=%d)", row, m.Rows, len(dst), m.Cols)
	}
	groups := m.Cols / gs
	wordsPerRow := m.Cols / 8
	wordsPerGrp := gs / 8
	wBase := row * wordsPerRow * 4
	sbBase := row * groups * 2
	for g := 0; g < groups; g++ {
		sc := MLX4BF16ToF32(m.Scales[sbBase+g*2:])
		bi := MLX4BF16ToF32(m.Biases[sbBase+g*2:])
		col := g * gs
		for wi := 0; wi < wordsPerGrp; wi++ {
			word := binary.LittleEndian.Uint32(m.Weights[wBase+(g*wordsPerGrp+wi)*4:])
			for j := 0; j < 8; j++ {
				q := float32((word >> uint(j*4)) & 0xF)
				dst[col+wi*8+j] = q*sc + bi
			}
		}
	}
	return nil
}

// MLX4AffineGEMV computes out = m @ x for a single vector x (len m.Cols) into out (len m.Rows).
func MLX4AffineGEMV(m MLX4Matrix, x, out []float32) error {
	gs := m.GroupSize
	if gs <= 0 {
		gs = 64
	}
	if len(x) != m.Cols || len(out) != m.Rows {
		return fmt.Errorf("nemotronh: MLX4AffineGEMV shape mismatch x=%d out=%d want=%d/%d", len(x), len(out), m.Cols, m.Rows)
	}
	groups := m.Cols / gs
	wordsPerRow := m.Cols / 8
	wordsPerGrp := gs / 8
	for r := 0; r < m.Rows; r++ {
		wBase := r * wordsPerRow * 4
		sbBase := r * groups * 2
		var acc float32
		for g := 0; g < groups; g++ {
			sc := MLX4BF16ToF32(m.Scales[sbBase+g*2:])
			bi := MLX4BF16ToF32(m.Biases[sbBase+g*2:])
			col := g * gs
			var qSum, xSum float32
			for wi := 0; wi < wordsPerGrp; wi++ {
				word := binary.LittleEndian.Uint32(m.Weights[wBase+(g*wordsPerGrp+wi)*4:])
				xp := x[col+wi*8:]
				for j := 0; j < 8; j++ {
					xv := xp[j]
					qSum += float32((word>>uint(j*4))&0xF) * xv
					xSum += xv
				}
			}
			acc += qSum*sc + xSum*bi
		}
		out[r] = acc
	}
	return nil
}
