//go:build !amd64 || purego

package museglimmer

func dotInt8F32(q []int8, x []float32) float32 {
	return dotInt8F32Scalar(q, x)
}
