package nedo

import (
	"math"
	"math/rand"
	"testing"
)

func TestAffinePreservesScalarOrder(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	vector := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = 2*rng.Float32() - 1
		}
		return x
	}
	for _, width := range []int{1, 7, 21, 27, 32, 96, 128, 384, 512} {
		for _, rows := range []int{1, 3, 4, 7, 32, 96, 384} {
			w, b, x := vector(width*rows), vector(rows), vector(width)
			got := make([]float32, rows)
			for _, activate := range []bool{false, true} {
				if activate {
					affineGELU(got, w, b, x)
				} else {
					affine(got, w, b, x)
				}
				for i, bias := range b {
					want := bias
					for j := range x {
						want += w[i*width+j] * x[j]
					}
					if activate {
						want = geluTanh(want)
					}
					if math.Float32bits(want) != math.Float32bits(got[i]) {
						t.Fatalf("width %d, rows %d, activation %t, output %d: got %v, want %v", width, rows, activate, i, got[i], want)
					}
				}
			}
		}
	}
}
