package nedotrain

import (
	"errors"
	"reflect"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func TestEvalStepParity(t *testing.T) {
	for _, k := range []int{0, 3} {
		cfg := nedo.DefaultConfig(8)
		cfg.KHis, cfg.InputDim = k, 3+6*k
		w, err := nedo.NewDeterministicWeights(cfg, 17)
		if err != nil {
			t.Fatal(err)
		}
		var scratch []float32
		calls := 0
		step := func(w *nedo.Weights, state *nedo.HistoryState, grad []float32, rows, cols []uint32) ([]float32, error) {
			dx, err := w.StepCPU(state, grad, rows, cols)
			calls++
			scratch = append(scratch[:0], dx...)
			return scratch, err
		}
		want, err := RunBenchmarks(w, true)
		if err != nil {
			t.Fatal(err)
		}
		got, err := RunBenchmarksWithStep(w, true, step)
		if err != nil || calls != 10*30 || !reflect.DeepEqual(got, want) {
			t.Fatalf("K=%d benchmark calls %d, err %v", k, calls, err)
		}
		calls = 0
		expected, err := RunContactRollouts(w, true, false)
		if err != nil {
			t.Fatal(err)
		}
		result, err := RunContactRolloutsWithStep(w, true, false, step)
		if err != nil || calls != 4*3*10 || !reflect.DeepEqual(result, expected) {
			t.Fatalf("K=%d contact calls %d, err %v", k, calls, err)
		}
	}
}

func TestEvalStepErrors(t *testing.T) {
	w, err := nedo.NewDeterministicWeights(nedo.DefaultConfig(8), 3)
	if err != nil {
		t.Fatal(err)
	}
	failure := errors.New("proposed step failed")
	for _, tc := range []struct {
		name string
		step EvalStep
		want error
	}{
		{"nil", nil, nil},
		{"backend", func(*nedo.Weights, *nedo.HistoryState, []float32, []uint32, []uint32) ([]float32, error) {
			return nil, failure
		}, failure},
		{"short", func(*nedo.Weights, *nedo.HistoryState, []float32, []uint32, []uint32) ([]float32, error) {
			return []float32{1}, nil
		}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, a := RunBenchmarksWithStep(w, true, tc.step)
			_, b := RunContactRolloutsWithStep(w, true, false, tc.step)
			for _, err := range []error{a, b} {
				if err == nil || (tc.want != nil && !errors.Is(err, tc.want)) {
					t.Fatalf("invalid step error = %v", err)
				}
			}
		})
	}
}
