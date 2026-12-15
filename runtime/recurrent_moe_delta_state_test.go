package eosruntime

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

func TestRecurrentMoEDeltaStatePreservesScalarOrder(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	values := func(count int) []float32 {
		out := make([]float32, count)
		for i := range out {
			out[i] = rng.Float32()*2 - 1
		}
		return out
	}
	for _, shape := range [][2]int{{128, 128}, {3, 5}} {
		keys, width := shape[0], shape[1]
		query, key, matrix := values(keys), values(keys), values(keys*width)
		prediction, result := values(width), values(width)
		wantPred, wantOut := slices.Clone(prediction), slices.Clone(result)
		const decay = float32(0.876)
		recurrentMoEDeltaProjectStateScalar(wantPred, wantOut, matrix, query, key, decay)
		recurrentMoEDeltaProjectState(prediction, result, matrix, query, key, decay)
		compare := func(name string, got, want []float32) {
			t.Helper()
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("%s %v at %d: got %g, want %g", name, shape, i, got[i], want[i])
				}
			}
		}
		compare("prediction", prediction, wantPred)
		compare("result", result, wantOut)
		delta, wantState := values(width), slices.Clone(matrix)
		recurrentMoEDeltaUpdateStateScalar(wantState, key, delta, decay)
		recurrentMoEDeltaUpdateState(matrix, key, delta, decay)
		compare("state", matrix, wantState)
	}
}
