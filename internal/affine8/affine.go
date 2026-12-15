// Package affine8 evaluates a row-major affine layer on eight independent
// samples. The sample index is the innermost dimension of input and output.
package affine8

// Available reports whether this CPU has a vectorized implementation.
func Available() bool { return accelerated }

// Apply computes dst[row, lane] = bias[row] + weights[row, :] * input[:, lane].
// Input and output must not overlap. The reduction order matches a scalar dot
// product starting at the bias, including the separate multiply and add.
func Apply(dst, weights, bias, input []float32) {
	apply(dst, weights, bias, input, false)
}

// ApplyReLU applies the same layer followed by a positive-value threshold.
func ApplyReLU(dst, weights, bias, input []float32) {
	apply(dst, weights, bias, input, true)
}

func apply(dst, weights, bias, input []float32, relu bool) {
	rows, cols := len(bias), len(input)/8
	if len(input)%8 != 0 || rows != len(dst)/8 || len(dst)%8 != 0 || (cols > 0 && rows > len(weights)/cols) || len(weights) != rows*cols {
		panic("affine8: incompatible matrix shapes")
	}
	if accelerated && rows >= 4 && cols > 0 {
		n := rows &^ 3
		apply4(&dst[0], &weights[0], &bias[0], &input[0], n, cols, relu)
		dst, weights, bias = dst[8*n:], weights[n*cols:], bias[n:]
	}
	for row, b := range bias {
		sums := dst[8*row:][:8]
		for lane := range sums {
			sums[lane] = b
		}
		for k, w := range weights[row*cols:][:cols] {
			for lane, v := range input[8*k:][:8] {
				sums[lane] += w * v
			}
		}
		if relu {
			for lane, x := range sums {
				if !(x > 0) {
					sums[lane] = 0
				}
			}
		}
	}
}
