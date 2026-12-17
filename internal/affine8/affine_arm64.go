//go:build arm64

package affine8

const accelerated = true

//go:noescape
func apply4(dst, weights, bias, input *float32, rows, cols int, relu bool)
