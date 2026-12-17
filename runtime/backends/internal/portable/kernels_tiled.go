package portable

import "math"

// ExecuteTiledMatMul computes dst = a*b for row-major matrices using the same
// dispatch schedule as ScheduleTiledMatMul and cache-blocked loops.
func ExecuteTiledMatMul(dst, a, b []float32, m, n, k int) {
	if m <= 0 || n <= 0 || k <= 0 || len(dst) < m*n || len(a) < m*k || len(b) < k*n {
		return
	}
	const tile = 32
	ScheduleTiledMatMul(0, 0, 0, uint32(m), uint32(n), uint32(k), tile)
	for i0 := 0; i0 < m; i0 += tile {
		for j0 := 0; j0 < n; j0 += tile {
			for k0 := 0; k0 < k; k0 += tile {
				for i := i0; i < minInt(i0+tile, m); i++ {
					for j := j0; j < minInt(j0+tile, n); j++ {
						sum := float32(0)
						if k0 > 0 {
							sum = dst[i*n+j]
						}
						for q := k0; q < minInt(k0+tile, k); q++ {
							sum += a[i*k+q] * b[q*n+j]
						}
						dst[i*n+j] = sum
					}
				}
			}
		}
	}
}

// ExecuteRMSNorm applies row-wise RMS normalization and learned weights.
func ExecuteRMSNorm(dst, x, weight []float32, rows, cols int, eps float32) {
	if rows <= 0 || cols <= 0 || len(dst) < rows*cols || len(x) < rows*cols || len(weight) < cols {
		return
	}
	ScheduleRMSNorm(0, 0, 0, uint32(cols), uint32(rows), 0, eps)
	for row := 0; row < rows; row++ {
		sum := float32(0)
		for col := 0; col < cols; col++ {
			v := x[row*cols+col]
			sum += v * v
		}
		inv := float32(1) / float32(math.Sqrt(float64(sum/float32(cols)+eps)))
		for col := 0; col < cols; col++ {
			dst[row*cols+col] = x[row*cols+col] * inv * weight[col]
		}
	}
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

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
