//go:build !amd64 && !arm64

package affine8

const accelerated = false

func apply4(dst, weights, bias, input *float32, rows, cols int, relu bool) {
	panic("affine8: unsupported CPU")
}
