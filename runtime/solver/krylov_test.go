package solver

import (
	"math"
	"testing"
)

func trueRelResidual(t *testing.T, op LinearOp, b, x []float64) float64 {
	t.Helper()
	n := len(b)
	ax := make([]float64, n)
	if err := op(ax, x); err != nil {
		t.Fatalf("operator: %v", err)
	}
	var rNorm, bNorm float64
	for i := range b {
		d := b[i] - ax[i]
		rNorm += d * d
		bNorm += b[i] * b[i]
	}
	rNorm = math.Sqrt(rNorm)
	bNorm = math.Sqrt(bNorm)
	if bNorm == 0 {
		return rNorm
	}
	return rNorm / bNorm
}

func TestPCGPoisson1D(t *testing.T) {
	n := 64
	op := func(dst, x []float64) error {
		for i := range x {
			value := 2 * x[i]
			if i > 0 {
				value -= x[i-1]
			}
			if i < n-1 {
				value -= x[i+1]
			}
			dst[i] = value
		}
		return nil
	}
	precond := func(dst, r []float64) error {
		for i := range r {
			dst[i] = r[i] / 2
		}
		return nil
	}
	xTrue := make([]float64, n)
	for i := range xTrue {
		xTrue[i] = math.Sin(math.Pi * float64(i+1) / float64(n+1))
	}
	b := make([]float64, n)
	if err := op(b, xTrue); err != nil {
		t.Fatalf("operator: %v", err)
	}
	x := make([]float64, n)
	res, err := PCG(op, precond, b, x, KrylovConfig{MaxIter: 500, Restart: 30, RelTol: 1e-13, AbsTol: 1e-14})
	if err != nil {
		t.Fatalf("PCG: %v", err)
	}
	if !res.Converged {
		t.Fatalf("PCG did not converge: %+v", res)
	}
	if rel := trueRelResidual(t, op, b, x); rel >= 1e-12 {
		t.Fatalf("true relative residual %g, want < 1e-12", rel)
	}
	if res.RelResidual >= 1e-12 {
		t.Fatalf("reported relative residual %g, want < 1e-12", res.RelResidual)
	}
}

func TestFGMRESVaryingPreconditioner(t *testing.T) {
	n := 48
	h := 1.0 / float64(n+1)
	eps := 0.1
	conv := 1.0
	diag := 2 * eps / (h * h)
	sub := -eps/(h*h) - conv/(2*h)
	sup := -eps/(h*h) + conv/(2*h)
	op := func(dst, x []float64) error {
		for i := range x {
			value := diag * x[i]
			if i > 0 {
				value += sub * x[i-1]
			}
			if i < n-1 {
				value += sup * x[i+1]
			}
			dst[i] = value
		}
		return nil
	}
	calls := 0
	precond := func(dst, r []float64) error {
		calls++
		for i := range r {
			// Scaling changes on every call (and component), so the
			// preconditioner is iteration-varying and nonlinear.
			scale := 1.0 + 0.08*math.Sin(float64(calls*7+i*3)) + 0.03*float64(calls%4)
			base := r[i] / diag * scale
			dst[i] = base + 0.001*base*math.Abs(base)
		}
		return nil
	}
	xTrue := make([]float64, n)
	for i := range xTrue {
		xTrue[i] = math.Sin(math.Pi * float64(i+1) / float64(n+1))
	}
	b := make([]float64, n)
	if err := op(b, xTrue); err != nil {
		t.Fatalf("operator: %v", err)
	}
	x := make([]float64, n)
	res, err := FGMRES(op, precond, b, x, KrylovConfig{MaxIter: 500, Restart: 30, RelTol: 1e-12, AbsTol: 1e-14})
	if err != nil {
		t.Fatalf("FGMRES: %v", err)
	}
	if calls < 2 {
		t.Fatalf("preconditioner calls = %d, want varying multiple calls", calls)
	}
	if !res.Converged {
		t.Fatalf("FGMRES did not converge: %+v", res)
	}
	if rel := trueRelResidual(t, op, b, x); rel >= 1e-11 {
		t.Fatalf("true relative residual %g, want < 1e-11", rel)
	}
	maxErr := 0.0
	for i := range x {
		if d := math.Abs(x[i] - xTrue[i]); d > maxErr {
			maxErr = d
		}
	}
	if maxErr > 1e-6 {
		t.Fatalf("max solution error %g, want <= 1e-6", maxErr)
	}
}

func TestFGMRESRejectsNaNPreconditioner(t *testing.T) {
	n := 16
	op := func(dst, x []float64) error {
		copy(dst, x)
		return nil
	}
	precond := func(dst, r []float64) error {
		for i := range dst {
			dst[i] = math.NaN()
		}
		return nil
	}
	b := make([]float64, n)
	for i := range b {
		b[i] = 1
	}
	x := make([]float64, n)
	if _, err := FGMRES(op, precond, b, x, KrylovConfig{}); err == nil {
		t.Fatalf("FGMRES with NaN preconditioner succeeded, want error")
	}
}
