package physics

import (
	"math"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
	"m31labs.dev/eos/runtime/nedo/nedotrain"
	"m31labs.dev/eos/runtime/solver"
)

func TestNeDOReuseAcrossVectorAndScalar(t *testing.T) {
	p := nedoBridgePreconditioner(t, false)
	initial := p.State.Scale
	vector := make([]float64, 48)
	for i := range vector {
		vector[i] = float64(i+1) / 8
	}
	r := vector[:16]
	want, got := make([]float64, 16), make([]float64, 48)
	if err := p.Apply(want, r); err != nil {
		t.Fatal(err)
	}
	if err := p.Apply(got, vector); err != nil {
		t.Fatal(err)
	}
	if err := p.Apply(got[:16], r); err != nil {
		t.Fatal(err)
	}
	if p.State.Scale != initial || !slices.Equal(got[:16], want) {
		t.Fatal("a vector probe changed the scalar result or persistent scale")
	}
	for i := range r {
		if p.gradient[3*i+1] != 0 || p.gradient[3*i+2] != 0 {
			t.Fatalf("stale vector components at vertex %d", i)
		}
	}
	if n := testing.AllocsPerRun(10, func() {
		if err := p.Apply(got[:16], r); err != nil {
			t.Fatal(err)
		}
	}); n != 0 {
		t.Fatalf("expected no allocations after warmup, got %g", n)
	}
}

func TestNeDOVectorFallbackUsesVertexScale(t *testing.T) {
	p := nedoBridgePreconditioner(t, true)
	for i := range p.FallbackDiag {
		p.FallbackDiag[i] = float64(i+1) / 128
	}
	v := make([]float64, 48)
	for i := range v {
		v[i] = float64(i + 1)
	}
	if err := p.Apply(v, v); err != nil {
		t.Fatal(err)
	}
	for i, x := range v {
		if want := float64(i+1) * p.FallbackDiag[i/3]; x != want {
			t.Fatalf("component %d got %g want %g", i, x, want)
		}
	}
}

func nedoBridgeElliptic(n int) (solver.NonlinearSystem, []float64) {
	h := 1.0 / float64(n+1)
	h2 := h * h
	uStar := make([]float64, n)
	for i := range uStar {
		x := float64(i+1) * h
		uStar[i] = math.Sin(math.Pi*x) + 0.3*math.Sin(2*math.Pi*x)
	}
	f := make([]float64, n)
	for i := range uStar {
		left, right := 0.0, 0.0
		if i > 0 {
			left = uStar[i-1]
		}
		if i < n-1 {
			right = uStar[i+1]
		}
		f[i] = (2*uStar[i]-left-right)/h2 + 0.5*uStar[i]*uStar[i]*uStar[i]
	}
	residual := func(dst, u []float64) error {
		for i := range u {
			left, right := 0.0, 0.0
			if i > 0 {
				left = u[i-1]
			}
			if i < n-1 {
				right = u[i+1]
			}
			dst[i] = (2*u[i] - left - right) + h2*(0.5*u[i]*u[i]*u[i]-f[i])
		}
		return nil
	}
	jvp := func(u []float64) solver.LinearOp {
		uu := append([]float64(nil), u...)
		return func(dst, x []float64) error {
			for i := range x {
				left, right := 0.0, 0.0
				if i > 0 {
					left = x[i-1]
				}
				if i < n-1 {
					right = x[i+1]
				}
				dst[i] = (2+1.5*h2*uu[i]*uu[i])*x[i] - left - right
			}
			return nil
		}
	}
	return solver.NonlinearSystem{Residual: residual, JVP: jvp, VJP: jvp}, uStar
}

func nedoBridgeJacobiBuilder(n int) solver.PrecondBuilder {
	h := 1.0 / float64(n+1)
	h2 := h * h
	return func(u, r []float64) solver.Preconditioner {
		diag := make([]float64, len(u))
		for i := range u {
			diag[i] = 2 + 1.5*h2*u[i]*u[i]
		}
		return func(dst, rr []float64) error {
			for i := range rr {
				dst[i] = rr[i] / diag[i]
			}
			return nil
		}
	}
}

func nedoBridgeNewtonConfig() solver.NewtonConfig {
	return solver.NewtonConfig{
		MaxIter: 50, AbsTol: 1e-13, RelTol: 1e-13, ArmijoC: 1e-4,
		MaxBacktrack: 25, ETAInit: 0.5, ETAMin: 1e-12, ETAMax: 0.9,
		Krylov: solver.KrylovConfig{MaxIter: 200, Restart: 30, RelTol: 1e-12, AbsTol: 1e-14},
	}
}

func nedoBridgePreconditioner(t *testing.T, poison bool) *NeDOPreconditioner {
	t.Helper()
	cfg := nedo.DefaultConfigV4(16)
	w, err := nedotrain.NewInitWeights(cfg, nedotrain.NewRNG(42))
	if err != nil {
		t.Fatalf("NewInitWeights: %v", err)
	}
	if poison {
		w.EncW1[0] = float32(math.NaN())
	}
	rowPtr, colIdx := BuildChainCSR(16)
	diag := make([]float32, 16)
	for i := range diag {
		diag[i] = 2
	}
	prec, err := NewNeDOPreconditioner(w, rowPtr, colIdx, diag, 5.0, 0.05)
	if err != nil {
		t.Fatalf("NewNeDOPreconditioner: %v", err)
	}
	return prec
}

func TestNeDOPreconditionerWithNewtonFGMRES(t *testing.T) {
	sys, uStar := nedoBridgeElliptic(16)
	prec := nedoBridgePreconditioner(t, false)
	u := make([]float64, 16)
	res, err := solver.SolveNewtonFGMRES(sys, u, prec.Build(), nedoBridgeJacobiBuilder(16), nedoBridgeNewtonConfig())
	if err != nil {
		t.Fatalf("SolveNewtonFGMRES: %v", err)
	}
	if !res.Converged {
		t.Fatalf("did not converge: %+v calls=%d fallbacks=%d", res, prec.Calls, prec.Fallbacks)
	}
	if res.ResidualNorm >= 1e-10 {
		t.Fatalf("residual norm %g, want < 1e-10", res.ResidualNorm)
	}
	if prec.Calls == 0 {
		t.Fatal("preconditioner was never called")
	}
	for i := range u {
		if d := math.Abs(u[i] - uStar[i]); d >= 1e-8 {
			t.Fatalf("u[%d] error %g, want < 1e-8", i, d)
		}
	}
}

func TestNeDOPreconditionerPoisonedFallback(t *testing.T) {
	sys, uStar := nedoBridgeElliptic(16)
	prec := nedoBridgePreconditioner(t, true)
	r := make([]float64, 16)
	for i := range r {
		r[i] = float64(i + 1)
	}
	dst := make([]float64, 16)
	if err := prec.Apply(dst, r); err != nil {
		t.Fatalf("Apply with poisoned weights: %v", err)
	}
	if prec.Fallbacks == 0 {
		t.Fatalf("Fallbacks = 0 after poisoned Apply, dst=%v", dst)
	}
	alpha := (1.0 - 0.05) / 5.0
	for i := range dst {
		if !finiteFloat(dst[i]) {
			t.Fatalf("dst[%d] = %v, want finite fallback", i, dst[i])
		}
		if math.Abs(dst[i]-alpha*r[i]) > 1e-12 {
			t.Fatalf("dst[%d] = %v, want certified fallback %v", i, dst[i], alpha*r[i])
		}
	}
	u := make([]float64, 16)
	res, err := solver.SolveNewtonFGMRES(sys, u, prec.Build(), nedoBridgeJacobiBuilder(16), nedoBridgeNewtonConfig())
	if err != nil {
		t.Fatalf("SolveNewtonFGMRES: %v", err)
	}
	if !res.Converged {
		t.Fatalf("did not converge: %+v calls=%d fallbacks=%d", res, prec.Calls, prec.Fallbacks)
	}
	if res.ResidualNorm >= 1e-10 {
		t.Fatalf("residual norm %g, want < 1e-10", res.ResidualNorm)
	}
	if prec.Fallbacks == 0 {
		t.Fatal("Fallbacks = 0 after poisoned solve")
	}
	for i := range u {
		if d := math.Abs(u[i] - uStar[i]); d >= 1e-8 {
			t.Fatalf("u[%d] error %g, want < 1e-8", i, d)
		}
	}
}
