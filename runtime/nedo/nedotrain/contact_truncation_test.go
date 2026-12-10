package nedotrain

import (
	"math"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func TestTrainingContactTruncation(t *testing.T) {
	cfg := nedo.DefaultConfig(32)
	inst := &SimInstance{
		Mesh: &Mesh{N: 3}, XCurr: []float64{0, .1, 0, 1.1, 3, 0, 0, 3, 0},
		CapACur: []float64{0, 2, 0}, CapBCur: []float64{0, 4, 0}, CapR: []float64{1},
	}
	step := &stepResult{sNew: .1, g32: make([]float32, 9), dx: []float32{0, -.2, 0, -.2, 0, 0, 0, .2, 0}}
	if err := truncateContactStep(inst, step, cfg); err != nil {
		t.Fatal(err)
	}
	for axis, want := range map[int]float64{1: -.085, 3: -.085, 7: .2} {
		if math.Abs(float64(step.dx[axis])-want) > 1e-6 {
			t.Errorf("displacement at index %d = %g, want %g", axis, step.dx[axis], want)
		}
	}
	if step.sNew >= .1 || step.sNew <= .01 {
		t.Fatalf("scale should account for the removed displacement, got %g", step.sNew)
	}
}
