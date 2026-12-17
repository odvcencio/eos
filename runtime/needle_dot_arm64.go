//go:build arm64

package eosruntime

//go:noescape
func needleDotNEON(a, b *int8, blocks int) int32

func dotProductInt8(a, b []int8) int32 {
	n := len(a)
	if n == 0 || len(b) != n {
		return 0
	}
	b = b[:n]
	i := 0
	var sum int32
	if n >= 32 {
		blocks := n / 32
		sum = needleDotNEON(&a[0], &b[0], blocks)
		i = blocks * 32
	}
	for ; i < n; i++ {
		sum += int32(a[i]) * int32(b[i])
	}
	return sum
}
