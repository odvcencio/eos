package portable

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"

	"m31labs.dev/eos/runtime/backend"
)

const (
	formatF32 uint32 = iota
	formatQ8
	formatQ4
)

type matrix struct {
	rows, cols                       uint32
	weights, scales, bias, groupSize uint32
	format                           uint32
}

// Arena offsets use a zero sentinel for optional vectors such as projection
// biases. Packed matrices keep the artifact's row stride and nibble order.
type arena []byte

func newArena() arena { return make(arena, 4) }

func (a *arena) floats(data []float32) uint32 {
	if len(data) == 0 {
		return 0
	}
	offset := uint32(len(*a) / 4)
	*a = slices.Grow(*a, len(data)*4)
	for _, value := range data {
		*a = binary.LittleEndian.AppendUint32(*a, math.Float32bits(value))
	}
	return offset
}

func (a *arena) matrix(w backend.FastDecoderLinearWeight, rows, cols int, bias []float32) (matrix, error) {
	if w.Rows != rows || w.Cols != cols || len(bias) != 0 && len(bias) != rows {
		return matrix{}, fmt.Errorf("weight or bias shape does not match [%d,%d]", rows, cols)
	}
	if rows <= 0 || cols <= 0 || uint64(rows) > (math.MaxUint32/4)/uint64(cols) {
		return matrix{}, fmt.Errorf("invalid decoder matrix size [%d,%d]", rows, cols)
	}
	m := matrix{rows: uint32(rows), cols: uint32(cols), format: formatF32}
	switch w.Format {
	case "", "f32":
		if len(w.F32) != rows*cols {
			return matrix{}, fmt.Errorf("invalid f32 matrix payload")
		}
		m.weights = a.floats(w.F32)
	case "q8", "q4":
		if w.GroupSize <= 0 || uint64(w.GroupSize) > math.MaxUint32 || len(w.Scales) != rows*ceilDiv(cols, w.GroupSize) {
			return matrix{}, fmt.Errorf("invalid %s scale groups", w.Format)
		}
		m.groupSize = uint32(w.GroupSize)
		m.weights = uint32(len(*a) / 4)
		if w.Format == "q8" {
			if len(w.Q8) != rows*cols {
				return matrix{}, fmt.Errorf("invalid q8 matrix payload")
			}
			m.format = formatQ8
			*a = slices.Grow(*a, len(w.Q8)+3)
			for _, value := range w.Q8 {
				*a = append(*a, byte(value))
			}
		} else {
			if len(w.Q4) != rows*ceilDiv(cols, 2) {
				return matrix{}, fmt.Errorf("invalid q4 matrix payload")
			}
			m.format = formatQ4
			*a = append(*a, w.Q4...)
		}
		for len(*a)%4 != 0 {
			*a = append(*a, 0)
		}
		m.scales = a.floats(w.Scales)
	default:
		return matrix{}, fmt.Errorf("unsupported decoder weight format %q", w.Format)
	}
	m.bias = a.floats(bias)
	return m, nil
}

func ceilDiv(n, d int) int { return 1 + (n-1)/d }
