package portable

import "math"

// ScheduleTiledMatMul emits a matmul dispatch using the shared 32-bit-word ABI.
// A, B, and C carry the tile dimensions and tile size respectively.
func ScheduleTiledMatMul(set, src, dst, rows, cols, inner, tile uint32) []Dispatch {
	if rows == 0 || cols == 0 || inner == 0 || tile == 0 {
		return nil
	}
	p := Params{Op: opLinear, Src: src, Dst: dst, Width: cols, A: rows, B: inner, C: tile}
	return []Dispatch{{X: (cols + tile - 1) / tile, Y: (rows + tile - 1) / tile, Set: set, Params: p}}
}

// ScheduleRMSNorm emits one workgroup per row. Offsets are 32-bit word offsets.
func ScheduleRMSNorm(set, src, dst, width, rows, weights uint32, epsilon float32) []Dispatch {
	if width == 0 || rows == 0 {
		return nil
	}
	return []Dispatch{{X: rows, Y: 1, Set: set, Params: Params{Op: opNorm, Src: src, Dst: dst, Width: width, Weights: weights, C: math.Float32bits(epsilon)}}}
}
