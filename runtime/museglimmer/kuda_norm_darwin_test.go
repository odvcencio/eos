//go:build darwin && cgo

package museglimmer

import (
	"math"
	"slices"
	"testing"
)

func TestKudaGlimmerBatchNorm(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	makeEngine := func(mode string) *MetalEngine {
		t.Setenv("EOS_KUDA", mode)
		e, err := newSyntheticMetalEngine(2, 6656, 256, 4, 2, 128, 256, 87)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { e.Close() })
		if (e.eng.pKudaNormPair != nil) != (mode == "all") {
			t.Fatalf("unexpected paired normalization selection for %s", mode)
		}
		return e
	}
	ref, kd := makeEngine("0"), makeEngine("all")
	for _, tuned := range []bool{false, true} {
		ref.setUseTuned(tuned)
		kd.setUseTuned(tuned)
		for _, n := range []int{1, 3, 8} {
			run := func(e *MetalEngine) []int {
				slots, pos, tok := make([]int, n), make([]int, n), make([]int, n)
				for i := range n {
					pos[i], tok[i] = i, 7*i+13
				}
				_, _, got, err := e.benchStepSlotsMixedTimed(slots, pos, tok, []int{n - 1})
				if err != nil {
					t.Fatal(err)
				}
				return got
			}
			if a, b := run(ref), run(kd); !slices.Equal(a, b) {
				t.Fatalf("tuned %t n %d top tokens %v vs %v", tuned, n, a, b)
			}
			expected := ref.batchResidual(n)
			maxErr := 0.0
			for i, v := range kd.batchResidual(n) {
				maxErr = math.Max(maxErr, math.Abs(float64(v-expected[i])))
			}
			t.Logf("tuned=%t rows=%d max residual difference=%g", tuned, n, maxErr)
			if !(maxErr <= 1e-5) {
				t.Errorf("residual differs by %g", maxErr)
			}
		}
	}
}
