package eosruntime

import (
	"math/rand"
	"testing"
)

func TestNeedleDotSigned(t *testing.T) {
	rng := rand.New(rand.NewSource(19))
	for _, n := range []int{0, 1, 15, 31, 32, 33, 63, 64, 95, 128, 256, 384, 769, 2048} {
		a, b := make([]int8, n+1)[1:], make([]int8, n+3)[3:]
		for _, edge := range []bool{true, false} {
			var want int32
			for i := range a {
				a[i], b[i] = -128, -128
				if !edge {
					a[i], b[i] = int8(rng.Intn(256)), int8(rng.Intn(256))
				}
				want += int32(a[i]) * int32(b[i])
			}
			if got := dotProductInt8(a, b); got != want {
				t.Fatalf("n=%d edge=%v dot=%d want=%d", n, edge, got, want)
			}
			if n > 0 && dotProductInt8(a, b[1:]) != 0 {
				t.Fatal("mismatched lengths must not read beyond either row")
			}
		}
	}
}

func BenchmarkNeedleDot256(b *testing.B) {
	var x, y [256]int8
	for i := range x {
		x[i], y[i] = int8(i), int8(i*5)
	}
	b.Run("scalar", func(b *testing.B) {
		for b.Loop() {
			dotProductInt8Scalar(x[:], y[:])
		}
	})
	b.Run("native", func(b *testing.B) {
		for b.Loop() {
			dotProductInt8(x[:], y[:])
		}
	})
}
