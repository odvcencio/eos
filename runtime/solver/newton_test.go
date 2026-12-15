package solver

import (
	"math"
	"testing"
)

func makeNewtonElliptic(n int) (NonlinearSystem, []float64) {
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
		lap := (2*uStar[i] - left - right) / h2
		f[i] = lap + uStar[i]*uStar[i]*uStar[i]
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
			dst[i] = (2*u[i] - left - right) + h2*(u[i]*u[i]*u[i]-f[i])
		}
		return nil
	}
	jvp := func(u []float64) LinearOp {
		uu := cloneVec(u)
		return func(dst, x []float64) error {
			for i := range x {
				left, right := 0.0, 0.0
				if i > 0 {
					left = x[i-1]
				}
				if i < n-1 {
					right = x[i+1]
				}
				dst[i] = (2+3*h2*uu[i]*uu[i])*x[i] - left - right
			}
			return nil
		}
	}
	sys := NonlinearSystem{Residual: residual, JVP: jvp, VJP: jvp}
	return sys, uStar
}

func ellipticJacobiBuilder(n int) PrecondBuilder {
	h := 1.0 / float64(n+1)
	h2 := h * h
	return func(u, r []float64) Preconditioner {
		diag := make([]float64, len(u))
		for i := range u {
			diag[i] = 2 + 3*h2*u[i]*u[i]
		}
		return func(dst, rr []float64) error {
			for i := range rr {
				dst[i] = rr[i] / diag[i]
			}
			return nil
		}
	}
}

func newtonTestConfig() NewtonConfig {
	return NewtonConfig{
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
}

func TestNewtonFGMRESSolvesNonlinearElliptic(t *testing.T) {
	n := 24
	sys, uStar := makeNewtonElliptic(n)
	u := make([]float64, n)
	res, err := SolveNewtonFGMRES(sys, u, nil, ellipticJacobiBuilder(n), newtonTestConfig())
	if err != nil {
		t.Fatalf("SolveNewtonFGMRES: %v", err)
	}
	if !res.Converged {
		t.Fatalf("did not converge: %+v", res)
	}
	if res.ResidualNorm >= 1e-11 {
		t.Fatalf("residual norm %g, want < 1e-11", res.ResidualNorm)
	}
	for i := range u {
		if d := math.Abs(u[i] - uStar[i]); d >= 1e-8 {
			t.Fatalf("u[%d] error %g, want < 1e-8", i, d)
		}
	}
}

func TestNewtonFGMRESPoisonedLearnedPreconditioner(t *testing.T) {
	n := 16
	sys, uStar := makeNewtonElliptic(n)
	h := 1.0 / float64(n+1)
	h2 := h * h
	builderCalls := 0
	learned := func(u, r []float64) Preconditioner {
		call := builderCalls
		builderCalls++
		if call == 0 {
			return func(dst, rr []float64) error {
				for i := range dst {
					dst[i] = math.NaN()
				}
				return nil
			}
		}
		diag := make([]float64, len(u))
		for i := range u {
			diag[i] = 2 + 3*h2*u[i]*u[i]
		}
		return func(dst, rr []float64) error {
			for i := range rr {
				dst[i] = -rr[i] / diag[i]
			}
			return nil
		}
	}
	u := make([]float64, n)
	res, err := SolveNewtonFGMRES(sys, u, learned, ellipticJacobiBuilder(n), newtonTestConfig())
	if err != nil {
		t.Fatalf("SolveNewtonFGMRES: %v", err)
	}
	if !res.Converged {
		t.Fatalf("did not converge: %+v", res)
	}
	if res.LearnedFallbacks < 1 {
		t.Fatalf("LearnedFallbacks %d, want >= 1", res.LearnedFallbacks)
	}
	if res.ResidualNorm >= 1e-11 {
		t.Fatalf("residual norm %g, want < 1e-11", res.ResidualNorm)
	}
	for i := range u {
		if d := math.Abs(u[i] - uStar[i]); d >= 1e-8 {
			t.Fatalf("u[%d] error %g, want < 1e-8", i, d)
		}
	}
}
