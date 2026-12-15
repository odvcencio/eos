package nedo

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

func TestBatchedAggregationMatchesScalar(t *testing.T) {
	for _, dim := range []int{32, 96} {
		cfg := DefaultConfigV2(dim)
		cfg.GlobalContext = true
		w, err := NewDeterministicWeights(cfg, 871)
		if err != nil {
			t.Fatal(err)
		}
		for _, n := range []int{8, 19} {
			grad := make([]float32, n*3)
			hist := make([]float32, n*3*cfg.KHis)
			rows, cols := make([]uint32, n+1), make([]uint32, n)
			for i := range n {
				rows[i+1] = uint32(i + 1)
				cols[i] = uint32((i + 1) % n)
			}
			for i := range grad {
				grad[i] = float32(math.Sin(float64(i)))
			}
			var ws CPUWorkspace
			run := func() ForwardResult {
				r, err := w.forwardCPUInto(make([]float32, n*3), grad, hist, hist, 1, rows, cols, nil, &ws)
				if err != nil {
					t.Fatal(err)
				}
				return r
			}
			got := run()
			ws.aggBatch = nil
			want := run()
			if got.ScaleNew != want.ScaleNew || !slices.Equal(got.DXPred, want.DXPred) {
				t.Fatalf("batch changes predictions for H=%d N=%d", dim, n)
			}
		}
	}
}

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
