package eosruntime

import "golang.org/x/sys/cpu"

//go:noescape
func needleDotAVX2(a, b *int8, blocks int) int32

func dotProductInt8(a, b []int8) int32 {
	if len(a) != len(b) {
		return 0
	}
	if !cpu.X86.HasAVX2 || len(a) < 32 {
		return dotProductInt8Scalar(a, b)
	}
	n := len(a) &^ 31
	sum := needleDotAVX2(&a[0], &b[0], n/32)
	if n < len(a) {
		sum += dotProductInt8Scalar(a[n:], b[n:])
	}
	return sum
}
