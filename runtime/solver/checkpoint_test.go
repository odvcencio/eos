package solver

import (
	"fmt"
	"math"
	"testing"
)

const checkpointOscCoupling = 0.3

var checkpointOscTarget = []float64{0.3, -0.2}

// checkpointOscillator is a coupled nonlinear damped oscillator.
type checkpointOscillator struct {
	dt float64
}

func (m checkpointOscillator) StepForward(step int, uPrev, theta []float64) ([]float64, error) {
	if len(uPrev) != 2 || len(theta) != 2 {
		return nil, fmt.Errorf("checkpoint test: length mismatch")
	}
	x, v := uPrev[0], uPrev[1]
	a, b := theta[0], theta[1]
	return []float64{
		x + m.dt*(a*v-b*x*x*x),
		v + m.dt*(-a*x-b*v*v*v+checkpointOscCoupling*x*v),
	}, nil
}

func (m checkpointOscillator) StepAdjoint(step int, uPrev, theta, adjNext []float64) ([]float64, []float64, error) {
	if len(uPrev) != 2 || len(theta) != 2 || len(adjNext) != 2 {
		return nil, nil, fmt.Errorf("checkpoint test: length mismatch")
	}
	x, v := uPrev[0], uPrev[1]
	a, b := theta[0], theta[1]
	lx, lv := adjNext[0], adjNext[1]
	dt := m.dt
	adjPrev := []float64{
		(1-3*dt*b*x*x)*lx + dt*(-a+checkpointOscCoupling*v)*lv,
		dt*a*lx + (1+dt*(-3*b*v*v+checkpointOscCoupling*x))*lv,
	}
	grad := []float64{
		dt * (v*lx - x*lv),
		dt * (-x*x*x*lx - v*v*v*lv),
	}
	return adjPrev, grad, nil
}

func (m checkpointOscillator) FinalObjective(uFinal, theta []float64) (float64, []float64, []float64, error) {
	if len(uFinal) != 2 || len(theta) != 2 {
		return 0, nil, nil, fmt.Errorf("checkpoint test: length mismatch")
	}
	x, v := uFinal[0], uFinal[1]
	a, b := theta[0], theta[1]
	dx := x - checkpointOscTarget[0]
	dv := v - checkpointOscTarget[1]
	val := 0.5*(dx*dx+dv*dv) + 0.2*x*v + 0.1*a*a - 0.05*b*b + 0.05*a*b
	dJdU := []float64{dx + 0.2*v, dv + 0.2*x}
	dJdTheta := []float64{0.2*a + 0.05*b, -0.1*b + 0.05*a}
	return val, dJdU, dJdTheta, nil
}

func checkpointObjectiveAt(m checkpointOscillator, u0, theta []float64, steps int) (float64, []float64, error) {
	cur := cloneVec(u0)
	for step := 0; step < steps; step++ {
		next, err := m.StepForward(step, cloneVec(cur), cloneVec(theta))
		if err != nil {
			return 0, nil, err
		}
		cur = next
	}
	val, _, _, err := m.FinalObjective(cloneVec(cur), cloneVec(theta))
	return val, cur, err
}

func TestCheckpointedAdjointExactMatchAndFD(t *testing.T) {
	model := checkpointOscillator{dt: 0.05}
	u0 := []float64{1.0, 0.25}
	theta := []float64{1.1, 0.35}
	const steps = 40

	full, err := RunCheckpointedAdjoint(model, u0, theta, CheckpointConfig{NumSteps: steps, MaxCheckpoints: steps + 1})
	if err != nil {
		t.Fatalf("full checkpoint run: %v", err)
	}
	if full.PeakSlots != steps+1 {
		t.Fatalf("full PeakSlots = %d, want %d", full.PeakSlots, steps+1)
	}

	bounded, err := RunCheckpointedAdjoint(model, u0, theta, CheckpointConfig{NumSteps: steps, MaxCheckpoints: 4})
	if err != nil {
		t.Fatalf("bounded checkpoint run: %v", err)
	}
	if bounded.PeakSlots > 4 {
		t.Fatalf("bounded PeakSlots = %d, want <= 4", bounded.PeakSlots)
	}
	if bounded.RecomputationSteps <= 0 {
		t.Fatalf("bounded RecomputationSteps = %d, want > 0", bounded.RecomputationSteps)
	}
	if len(bounded.FinalState) != len(full.FinalState) || len(bounded.GradTheta) != len(full.GradTheta) {
		t.Fatalf("bounded lengths: final %d vs %d, grad %d vs %d", len(bounded.FinalState), len(full.FinalState), len(bounded.GradTheta), len(full.GradTheta))
	}
	if d := math.Abs(bounded.Objective - full.Objective); d >= 1e-12 {
		t.Fatalf("objective mismatch %g (bounded %g, full %g)", d, bounded.Objective, full.Objective)
	}
	for i := range full.FinalState {
		if d := math.Abs(bounded.FinalState[i] - full.FinalState[i]); d >= 1e-12 {
			t.Fatalf("FinalState[%d] mismatch %g (bounded %g, full %g)", i, d, bounded.FinalState[i], full.FinalState[i])
		}
	}
	for i := range full.GradTheta {
		if d := math.Abs(bounded.GradTheta[i] - full.GradTheta[i]); d >= 1e-12 {
			t.Fatalf("GradTheta[%d] mismatch %g (bounded %g, full %g)", i, d, bounded.GradTheta[i], full.GradTheta[i])
		}
	}

	// Clamping extremes still reproduce the full gradient.
	for _, maxChk := range []int{2, 10000} {
		res, err := RunCheckpointedAdjoint(model, u0, theta, CheckpointConfig{NumSteps: steps, MaxCheckpoints: maxChk})
		if err != nil {
			t.Fatalf("MaxCheckpoints=%d run: %v", maxChk, err)
		}
		limit := maxChk
		if limit > steps+1 {
			limit = steps + 1
		}
		if res.PeakSlots > limit {
			t.Fatalf("MaxCheckpoints=%d PeakSlots = %d, want <= %d", maxChk, res.PeakSlots, limit)
		}
		for i := range full.GradTheta {
			if d := math.Abs(res.GradTheta[i] - full.GradTheta[i]); d >= 1e-12 {
				t.Fatalf("MaxCheckpoints=%d GradTheta[%d] mismatch %g", maxChk, i, d)
			}
		}
	}

	// Centered finite differences.
	const eps = 1e-6
	for j := range theta {
		plus := cloneVec(theta)
		minus := cloneVec(theta)
		plus[j] += eps
		minus[j] -= eps
		jPlus, _, err := checkpointObjectiveAt(model, u0, plus, steps)
		if err != nil {
			t.Fatalf("FD plus[%d]: %v", j, err)
		}
		jMinus, _, err := checkpointObjectiveAt(model, u0, minus, steps)
		if err != nil {
			t.Fatalf("FD minus[%d]: %v", j, err)
		}
		fd := (jPlus - jMinus) / (2 * eps)
		if d := math.Abs(fd - bounded.GradTheta[j]); d >= 1e-8 {
			t.Fatalf("FD GradTheta[%d] mismatch %g (fd %g, adjoint %g)", j, d, fd, bounded.GradTheta[j])
		}
	}

	// Taylor remainder must decay quadratically.
	obj := func(th []float64) (float64, error) {
		val, _, err := checkpointObjectiveAt(model, u0, th, steps)
		return val, err
	}
	dir := []float64{0.6, -0.8}
	tsteps := []float64{0.02, 0.01, 0.005, 0.0025, 0.00125}
	errs, err := TaylorGradientTest(obj, theta, bounded.GradTheta, dir, tsteps)
	if err != nil {
		t.Fatalf("TaylorGradientTest: %v", err)
	}
	if len(errs) != len(tsteps) {
		t.Fatalf("Taylor errors length %d, want %d", len(errs), len(tsteps))
	}
	t.Logf("Taylor errors: %v", errs)
	for i, e := range errs {
		if !(e > 0) || math.IsNaN(e) || math.IsInf(e, 0) {
			t.Fatalf("Taylor errs[%d] = %g, want positive finite", i, e)
		}
		if i > 0 && !(e < errs[i-1]) {
			t.Fatalf("Taylor errors not decreasing: %v", errs)
		}
	}
	for i := 0; i+1 < len(errs); i++ {
		ratio := errs[i] / errs[i+1]
		if ratio < 3.8 {
			t.Fatalf("Taylor decay ratio %d: %g, want >= 3.8 (errs=%v)", i, ratio, errs)
		}
	}
}
