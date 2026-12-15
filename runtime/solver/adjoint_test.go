package solver

import (
	"fmt"
	"math"
	"testing"
)

var adjointTestTarget = []float64{0.3, -0.2, 0.1}

func adjointTestB(theta []float64) []float64 {
	return []float64{
		theta[0] + 0.2*math.Sin(theta[1]),
		theta[1] + 0.2*theta[0]*theta[0],
		0.5*(theta[0]-theta[1]) + 0.1*math.Cos(theta[0]),
	}
}

func adjointTestDb(theta []float64) [][]float64 {
	return [][]float64{
		{1, 0.2 * math.Cos(theta[1])},
		{0.4 * theta[0], 1},
		{0.5 - 0.1*math.Sin(theta[0]), -0.5},
	}
}

func adjointTestObjective(u, theta []float64) float64 {
	v := 0.0
	for i := range u {
		d := u[i] - adjointTestTarget[i]
		v += 0.5 * d * d
	}
	v += 0.1 * theta[0] * u[2]
	v += 0.15 * theta[0] * theta[0]
	v -= 0.05 * theta[1] * theta[1]
	return v
}

func adjointTestDJdU(u, theta []float64) []float64 {
	return []float64{
		u[0] - adjointTestTarget[0],
		u[1] - adjointTestTarget[1],
		u[2] - adjointTestTarget[2] + 0.1*theta[0],
	}
}

func adjointTestDJdTheta(u, theta []float64) []float64 {
	return []float64{0.1*u[2] + 0.3*theta[0], -0.1 * theta[1]}
}

func adjointTestSystem(theta []float64) NonlinearSystem {
	b := adjointTestB(theta)
	residual := func(dst, u []float64) error {
		dst[0] = u[0] + 0.2*u[0]*u[0]*u[0] + 0.3*u[1] - b[0]
		dst[1] = u[1] + 0.2*u[1]*u[1]*u[1] - 0.2*u[0] + 0.4*u[2] - b[1]
		dst[2] = u[2] + 0.2*u[2]*u[2]*u[2] + 0.1*u[0] - b[2]
		return nil
	}
	jvp := func(u []float64) LinearOp {
		uu := cloneVec(u)
		return func(dst, x []float64) error {
			dst[0] = (1+0.6*uu[0]*uu[0])*x[0] + 0.3*x[1]
			dst[1] = -0.2*x[0] + (1+0.6*uu[1]*uu[1])*x[1] + 0.4*x[2]
			dst[2] = 0.1*x[0] + (1+0.6*uu[2]*uu[2])*x[2]
			return nil
		}
	}
	vjp := func(u []float64) LinearOp {
		uu := cloneVec(u)
		return func(dst, x []float64) error {
			dst[0] = (1+0.6*uu[0]*uu[0])*x[0] - 0.2*x[1] + 0.1*x[2]
			dst[1] = 0.3*x[0] + (1+0.6*uu[1]*uu[1])*x[1]
			dst[2] = 0.4*x[1] + (1+0.6*uu[2]*uu[2])*x[2]
			return nil
		}
	}
	return NonlinearSystem{Residual: residual, JVP: jvp, VJP: vjp}
}

func adjointTestForward(theta []float64) ([]float64, error) {
	sys := adjointTestSystem(theta)
	u := make([]float64, 3)
	builder := func(u, r []float64) Preconditioner {
		diag := make([]float64, len(u))
		for i := range u {
			diag[i] = 1 + 0.6*u[i]*u[i]
		}
		return func(dst, rr []float64) error {
			for i := range rr {
				dst[i] = rr[i] / diag[i]
			}
			return nil
		}
	}
	cfg := NewtonConfig{
		MaxIter:      50,
		AbsTol:       1e-13,
		RelTol:       1e-13,
		ArmijoC:      1e-4,
		MaxBacktrack: 25,
		ETAInit:      0.5,
		ETAMin:       1e-12,
		ETAMax:       0.9,
		Krylov:       KrylovConfig{MaxIter: 200, Restart: 30, RelTol: 1e-12, AbsTol: 1e-14},
	}
	res, err := SolveNewtonFGMRES(sys, u, nil, builder, cfg)
	if err != nil {
		return nil, err
	}
	if !res.Converged {
		return nil, fmt.Errorf("forward solve did not converge: %+v", res)
	}
	return u, nil
}

func TestAdjointTaylorGradientDecay(t *testing.T) {
	theta := []float64{0.7, -0.4}
	state, err := adjointTestForward(theta)
	if err != nil {
		t.Fatalf("forward solve: %v", err)
	}
	st := cloneVec(state)
	dRdUT := LinearOp(func(dst, x []float64) error {
		dst[0] = (1+0.6*st[0]*st[0])*x[0] - 0.2*x[1] + 0.1*x[2]
		dst[1] = 0.3*x[0] + (1+0.6*st[1]*st[1])*x[1]
		dst[2] = 0.4*x[1] + (1+0.6*st[2]*st[2])*x[2]
		return nil
	})
	prob := AdjointProblem{
		State:     cloneVec(state),
		Theta:     cloneVec(theta),
		SolveFwd:  adjointTestForward,
		Objective: adjointTestObjective,
		dJdU: func(u, th []float64) ([]float64, error) {
			return adjointTestDJdU(u, th), nil
		},
		dJdTheta: func(u, th []float64) ([]float64, error) {
			return adjointTestDJdTheta(u, th), nil
		},
		dRdUT: dRdUT,
		dRdThetaT: func(lambda, u, th []float64) ([]float64, error) {
			db := adjointTestDb(th)
			out := make([]float64, len(th))
			for j := range out {
				s := 0.0
				for i := range lambda {
					s += lambda[i] * (-db[i][j])
				}
				out[j] = s
			}
			return out, nil
		},
	}
	precond := Preconditioner(func(dst, r []float64) error {
		for i := range r {
			dst[i] = r[i] / (1 + 0.6*st[i]*st[i])
		}
		return nil
	})
	res, err := SolveAdjoint(prob, precond, KrylovConfig{MaxIter: 200, Restart: 30, RelTol: 1e-13, AbsTol: 1e-14})
	if err != nil {
		t.Fatalf("SolveAdjoint: %v", err)
	}
	if !res.Linear.Converged {
		t.Fatalf("adjoint linear solve did not converge: %+v", res.Linear)
	}
	if len(res.GradTheta) != len(theta) {
		t.Fatalf("GradTheta length %d, want %d", len(res.GradTheta), len(theta))
	}
	if err := checkFinite(res.GradTheta); err != nil {
		t.Fatalf("GradTheta: %v", err)
	}
	obj := func(th []float64) (float64, error) {
		uu, err := adjointTestForward(th)
		if err != nil {
			return 0, err
		}
		return adjointTestObjective(uu, th), nil
	}
	dir := []float64{0.6, -0.8}
	steps := []float64{0.04, 0.02, 0.01, 0.005, 0.0025}
	errs, err := TaylorGradientTest(obj, theta, res.GradTheta, dir, steps)
	if err != nil {
		t.Fatalf("TaylorGradientTest: %v", err)
	}
	if len(errs) != len(steps) {
		t.Fatalf("got %d errors, want %d", len(errs), len(steps))
	}
	for i, e := range errs {
		if !(e > 0) || math.IsNaN(e) || math.IsInf(e, 0) {
			t.Fatalf("errs[%d] = %g, want positive finite", i, e)
		}
	}
	for i := 0; i+1 < len(errs); i++ {
		ratio := errs[i] / errs[i+1]
		if ratio < 3.5 {
			t.Fatalf("Taylor decay ratio %d: err(%g)/err(%g) = %g, want >= 3.5 (errs=%v)", i, steps[i], steps[i+1], ratio, errs)
		}
	}
}

func TestMinimizeLBFGSBBoxConstrained(t *testing.T) {
	cfg := LBFGSBConfig{MaxIter: 500, GradTol: 1e-12, History: 10, ArmijoC: 1e-4, MaxLineSearch: 40}

	quadFn := func(x []float64) (float64, []float64, error) {
		d0 := x[0] - 2
		d1 := x[1] + 1.5
		return d0*d0 + 2*d1*d1, []float64{2 * d0, 4 * d1}, nil
	}
	xQuad := []float64{0, 0}
	resQ, err := MinimizeLBFGSB(quadFn, xQuad, []float64{-1, -0.5}, []float64{1, 2}, cfg)
	if err != nil {
		t.Fatalf("quadratic MinimizeLBFGSB: %v", err)
	}
	if !resQ.Converged {
		t.Fatalf("quadratic did not converge: %+v x=%v", resQ, xQuad)
	}
	if d := math.Abs(resQ.Value - 3); d >= 1e-8 {
		t.Fatalf("quadratic value error %g, want < 1e-8 (value %g)", d, resQ.Value)
	}
	if d := math.Abs(xQuad[0] - 1); d >= 1e-8 {
		t.Fatalf("quadratic x[0] error %g, want < 1e-8 (x=%v)", d, xQuad)
	}
	if d := math.Abs(xQuad[1] + 0.5); d >= 1e-8 {
		t.Fatalf("quadratic x[1] error %g, want < 1e-8 (x=%v)", d, xQuad)
	}

	rosenFn := func(x []float64) (float64, []float64, error) {
		a := x[1] - x[0]*x[0]
		v := 100*a*a + (1-x[0])*(1-x[0])
		g := []float64{-400*x[0]*a - 2*(1 - x[0]), 200 * a}
		return v, g, nil
	}
	xRosen := []float64{-1.2, 1}
	resR, err := MinimizeLBFGSB(rosenFn, xRosen, []float64{-2, -2}, []float64{2, 2}, cfg)
	if err != nil {
		t.Fatalf("Rosenbrock MinimizeLBFGSB: %v", err)
	}
	if !resR.Converged {
		t.Fatalf("Rosenbrock did not converge: %+v x=%v", resR, xRosen)
	}
	if resR.Value >= 1e-8 {
		t.Fatalf("Rosenbrock value %g, want < 1e-8", resR.Value)
	}
	if d := math.Abs(xRosen[0] - 1); d >= 1e-6 {
		t.Fatalf("Rosenbrock x[0] error %g (x=%v)", d, xRosen)
	}
	if d := math.Abs(xRosen[1] - 1); d >= 1e-6 {
		t.Fatalf("Rosenbrock x[1] error %g (x=%v)", d, xRosen)
	}

	xBound := []float64{-1.2, 1}
	resB, err := MinimizeLBFGSB(rosenFn, xBound, []float64{-2, -2}, []float64{0.8, 2}, cfg)
	if err != nil {
		t.Fatalf("bounded Rosenbrock MinimizeLBFGSB: %v", err)
	}
	if !resB.Converged {
		t.Fatalf("bounded Rosenbrock did not converge: %+v x=%v", resB, xBound)
	}
	if d := math.Abs(resB.Value - 0.04); d >= 1e-8 {
		t.Fatalf("bounded Rosenbrock value error %g, want < 1e-8 (value %g)", d, resB.Value)
	}
	if d := math.Abs(xBound[0] - 0.8); d >= 1e-8 {
		t.Fatalf("bounded Rosenbrock x[0] error %g, want < 1e-8 (x=%v)", d, xBound)
	}
	if d := math.Abs(xBound[1] - 0.64); d >= 1e-6 {
		t.Fatalf("bounded Rosenbrock x[1] error %g (x=%v)", d, xBound)
	}
}
