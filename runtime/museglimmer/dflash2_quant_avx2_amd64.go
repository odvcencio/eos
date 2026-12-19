//go:build amd64 && !purego

package museglimmer

import "golang.org/x/sys/cpu"

var hasAVX2FMA = cpu.X86.HasAVX2 && cpu.X86.HasFMA

//go:noescape
func dotInt8F32AVX2(q *int8, x *float32, n int) float32

func dotInt8F32(q []int8, x []float32) float32 {
	n := len(q)
	if n == 0 {
		return 0
	}
	if hasAVX2FMA {
		return dotInt8F32AVX2(&q[0], &x[0], n)
	}
	return dotInt8F32Scalar(q, x)
}
