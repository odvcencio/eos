//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"math"
	"slices"
	"testing"
)

func TestLoopedLossRowReuse(t *testing.T) {
	for range 4 {
		t.Run("concurrent", func(t *testing.T) {
			t.Parallel()
			m := &ResidentExperts{}
			for _, n := range []int{5, 32, 9, 5, 64} {
				x := make([]float32, n*3)
				y := make([]float32, len(x))
				grad := make([]float32, len(x))
				y[0] = 1
				y[2*n] = 1
				for _, teacher := range [][]float32{y, nil, y} {
					for i := range grad {
						grad[i] = float32(math.NaN())
					}
					ce, kl, valid, err := m.CrossEntropyKLBackward(x, teacher, []int32{0, -1, 1}, []uint8{1, 0, 1}, 0.5, grad)
					wantKL := 0.0
					denom := math.E + float64(n-1)
					if teacher != nil {
						wantKL = math.E/denom + math.Log(float64(n)/denom)
					}
					if err != nil || valid != 2 || math.Abs(ce-math.Log(float64(n))) > 1e-12 || math.Abs(kl-wantKL) > 1e-12 {
						t.Fatalf("invalid loss: %g %g %d %v", ce, kl, valid, err)
					}
					expected := make([]float32, len(x))
					for _, k := range []int{0, 2} {
						for i := range n {
							p := 1 / float64(n)
							g := p
							if i == k/2 {
								g--
							}
							if teacher != nil {
								q := math.Exp(float64(teacher[k*n+i])) / denom
								g += 0.5 * (p - q)
							}
							expected[k*n+i] = float32(g) * 0.5
						}
					}
					if !slices.Equal(expected, grad) {
						t.Fatalf("gradient mismatch at width %d", n)
					}
					a, b, v, err := m.CrossEntropyKLBackward(x, teacher, []int32{0, -1, 1}, []uint8{1, 0, 1}, 0.5, nil)
					if err != nil || v != valid || a != ce || b != kl {
						t.Fatal("loss-only results differ")
					}
				}
			}
		})
	}
}

func BenchmarkLoopedMiniLoss(b *testing.B) {
	x := make([]float32, 201024)
	for i := range x {
		x[i] = float32(i%113) * 0.01
	}
	grad := make([]float32, len(x))
	m := &ResidentExperts{}
	b.ReportAllocs()
	for b.Loop() {
		if _, _, _, err := m.CrossEntropyKLBackward(x, nil, []int32{81}, nil, 0, grad); err != nil {
			b.Fatal(err)
		}
	}
}
