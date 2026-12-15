package nedo_test

import (
	"errors"
	"math"
	"reflect"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

type testPredictor struct {
	w                    *nedo.Weights
	rows, cols           []uint32
	checkErr, predictErr error
	calls                int
	badDX                bool
}

func (p *testPredictor) Check(*nedo.Weights, []uint32, []uint32) error { return p.checkErr }
func (p *testPredictor) Predict(dst, grad []float32, state *nedo.HistoryState) (float32, error) {
	p.calls++
	if p.predictErr != nil {
		return 0, p.predictErr
	}
	if p.badDX {
		dst[1] = float32(math.Inf(1))
		return 1, nil
	}
	if p.w == nil {
		return float32(math.NaN()), nil
	}
	r, err := p.w.ForwardCPU(grad, state.GradHist, state.DXHist, state.Scale, p.rows, p.cols)
	copy(dst, r.DXPred)
	return r.ScaleNew, err
}

type elasticFailure struct{ testPredictor }

func (p *elasticFailure) AddElasticGradients(*nedo.DeformableSim) error { return p.predictErr }

func TestStepWithPredictor(t *testing.T) {
	mesh, err := buildGridCloth(8, 8, 1, 1, 1.2, false, true)
	if err != nil {
		t.Fatal(err)
	}
	w := syntheticWeights(32)
	makeSim := func() *nedo.DeformableSim {
		s, err := nedo.NewClothSim(mesh, nedo.DefaultClothMaterial(), w)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	a, b := makeSim(), makeSim()
	p := &testPredictor{w: w, rows: a.CSRRowPtr, cols: a.CSRColIdx}
	for range 3 {
		want := a.Step(1.0/60, 2, 3, nil)
		got, err := b.StepWithPredictor(1.0/60, 2, 3, nil, p)
		if err != nil || got != want || !reflect.DeepEqual(a.History, b.History) || !reflect.DeepEqual(a.Positions, b.Positions) {
			t.Fatalf("predictor mismatch %v: %+v vs %+v", err, got, want)
		}
	}
	if p.calls != 18 {
		t.Fatalf("predicted %d times", p.calls)
	}
	problem := errors.New("accelerator error")
	for _, p := range []*testPredictor{{checkErr: problem}, {predictErr: problem}, {badDX: true}, {}} {
		s := makeSim()
		_, err := s.StepWithPredictor(1.0/60, 1, 3, nil, p)
		if err == nil || s.StepCount != 0 || p.calls > 1 {
			t.Fatalf("silent fallback, error = %v calls = %d", err, p.calls)
		}
		if p.checkErr != nil && (p.calls != 0 || !reflect.DeepEqual(s, makeSim())) {
			t.Fatal("invalid binding modified the simulation")
		}
	}
	e := &elasticFailure{testPredictor{predictErr: problem}}
	if _, err := makeSim().StepWithPredictor(1.0/60, 1, 1, nil, e); !errors.Is(err, problem) || e.calls != 0 {
		t.Fatal("failed elastic gradient did not stop the step", err)
	}
	if _, err := a.StepWithPredictor(1.0/60, 1, 1, nil, nil); err == nil {
		t.Fatal("accepted nil predictor")
	}
}
