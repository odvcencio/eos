//go:build !amd64 && !arm64

package eosruntime

func dotProductInt8(a, b []int8) int32 {
	return dotProductInt8Scalar(a, b)
}
