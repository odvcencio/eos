package water

import (
	"math"
	"testing"

	"m31labs.dev/eos/runtime/physics"
)

func pnpEquilibriumState(t *testing.T, n int) (*PNP1D, []float64) {
	t.Helper()
	h := 1.0 / float64(n)
	u := make([]float64, 3*n)
	rhoF := make([]float64, n)
	for i := 0; i < n; i++ {
		x := (float64(i) + 0.5) * h
		phi := 0.5 * math.Cos(math.Pi*x)
		cp := math.Exp(-phi)
		cm := math.Exp(phi)
		u[i] = phi
		u[n+i] = cp
		u[2*n+i] = cm
		rhoF[i] = 0.01*math.Pi*math.Pi*phi - (cp - cm)
	}
	op, err := NewPNP1D(n, 1, 0.1, 1, 1, rhoF)
	if err != nil {
		t.Fatalf("NewPNP1D: %v", err)
	}
	return op, u
}

func pnpDeterministicState(t *testing.T, n int) (*PNP1D, []float64) {
	t.Helper()
	u := make([]float64, 3*n)
	rhoF := make([]float64, n)
	for i := 0; i < n; i++ {
		fi := float64(i)
		u[i] = 0.35*math.Sin(0.9*fi) + 0.15*math.Cos(0.4*fi)
		u[n+i] = 1.3 + 0.4*math.Sin(1.3*fi+0.4)
		u[2*n+i] = 1.1 + 0.3*math.Cos(1.7*fi)
		rhoF[i] = 0.2 * math.Sin(0.7*fi)
	}
	op, err := NewPNP1D(n, 1, 0.1, 1, 1, rhoF)
	if err != nil {
		t.Fatalf("NewPNP1D: %v", err)
	}
	return op, u
}

func TestPNPVerification(t *testing.T) {
	report, err := RunPNPVerification()
	if err != nil {
		t.Fatalf("RunPNPVerification: %v", err)
	}
	if !report.Passed {
		t.Fatalf("verification did not pass: %+v", report)
	}
	expected := []float64{8.0293e-4, 2.0078e-4, 5.0198e-5, 1.2550e-5}
	if len(report.PoissonRelErrors) != len(expected) {
		t.Fatalf("PoissonRelErrors length = %d, want %d", len(report.PoissonRelErrors), len(expected))
	}
	for i, want := range expected {
		got := report.PoissonRelErrors[i]
		if math.Abs(got-want)/want > 0.01 {
			t.Errorf("PoissonRelErrors[%d] = %.8g, want %.8g within 1%%", i, got, want)
		}
	}
	if len(report.Orders) != 3 {
		t.Fatalf("Orders length = %d, want 3", len(report.Orders))
	}
	for i, order := range report.Orders {
		if order < 1.95 {
			t.Errorf("Orders[%d] = %.6g, want >= 1.95", i, order)
		}
	}
	if report.MaxEqFlux > 1e-12 {
		t.Errorf("MaxEqFlux = %.3g, want <= 1e-12", report.MaxEqFlux)
	}
	if report.AdjointDotErr >= 1e-11 {
		t.Errorf("AdjointDotErr = %.3g, want < 1e-11", report.AdjointDotErr)
	}
}

func TestPNPEquilibriumFluxConservationWrongSign(t *testing.T) {
	const n = 256
	op, u := pnpEquilibriumState(t, n)
	jp, jm, err := op.FaceFluxes(u)
	if err != nil {
		t.Fatalf("FaceFluxes: %v", err)
	}
	if len(jp) != n-1 || len(jm) != n-1 {
		t.Fatalf("flux lengths = %d, %d, want %d", len(jp), len(jm), n-1)
	}
	maxFlux := 0.0
	for _, v := range jp {
		maxFlux = math.Max(maxFlux, math.Abs(v))
	}
	for _, v := range jm {
		maxFlux = math.Max(maxFlux, math.Abs(v))
	}
	if maxFlux > 1e-12 {
		t.Fatalf("equilibrium MaxEqFlux = %.3g, want <= 1e-12", maxFlux)
	}

	h := 1.0 / float64(n)
	res := make([]float64, 3*n)
	if err := op.Residual(res, u); err != nil {
		t.Fatalf("Residual: %v", err)
	}
	var sumP, sumM float64
	for i := 0; i < n; i++ {
		sumP += h * res[n+i]
		sumM += h * res[2*n+i]
	}
	if math.Abs(sumP) >= 1e-14 {
		t.Errorf("positive divergence sum = %.3g, want < 1e-14", math.Abs(sumP))
	}
	if math.Abs(sumM) >= 1e-14 {
		t.Errorf("negative divergence sum = %.3g, want < 1e-14", math.Abs(sumM))
	}

	// Wrong drift sign fluxes.
	maxWrong := 0.0
	for f := 0; f < n-1; f++ {
		delta := u[f+1] - u[f]
		bp := Bernoulli(delta)
		bm := Bernoulli(-delta)
		wrongP := -(1.0 / h) * (bp*u[n+f+1] - bm*u[n+f])
		wrongM := -(1.0 / h) * (bm*u[2*n+f+1] - bp*u[2*n+f])
		maxWrong = math.Max(maxWrong, math.Abs(wrongP))
		maxWrong = math.Max(maxWrong, math.Abs(wrongM))
	}
	if maxWrong <= 3.0 {
		t.Fatalf("wrong-sign MaxEqFlux = %.3g, want > 3.0", maxWrong)
	}
}

func TestPNPAdjointDotTest(t *testing.T) {
	const n = 16
	op, u := pnpDeterministicState(t, n)
	if op.Class() != physics.ClassNonsymmetric {
		t.Fatalf("Class = %v, want Nonsymmetric", op.Class())
	}
	if op.Dim() != 3*n {
		t.Fatalf("Dim = %d, want %d", op.Dim(), 3*n)
	}
	v := make([]float64, 3*n)
	w := make([]float64, 3*n)
	for k := range v {
		tk := float64(k + 1)
		v[k] = math.Sin(0.43*tk) + 0.31*math.Cos(0.19*tk)
		w[k] = math.Cos(0.37*tk) - 0.27*math.Sin(0.23*tk)
	}
	rel, err := physics.CheckAdjointDotTest(op, u, v, w, 1e-11)
	if err != nil {
		t.Fatalf("CheckAdjointDotTest: %v (rel=%g)", err, rel)
	}
	if rel >= 1e-11 {
		t.Fatalf("adjoint relative error = %.3g, want < 1e-11", rel)
	}
}

func TestPNPJVPFiniteDifference(t *testing.T) {
	const n = 12
	op, u := pnpDeterministicState(t, n)
	v := make([]float64, 3*n)
	for k := range v {
		tk := float64(k + 1)
		v[k] = 0.5*math.Sin(0.51*tk) + 0.23*math.Cos(0.29*tk)
	}
	analytic := make([]float64, 3*n)
	if err := op.JVP(analytic, u, v); err != nil {
		t.Fatalf("JVP: %v", err)
	}
	const eps = 1e-6
	up := make([]float64, 3*n)
	down := make([]float64, 3*n)
	for i := range u {
		up[i] = u[i] + eps*v[i]
		down[i] = u[i] - eps*v[i]
	}
	resUp := make([]float64, 3*n)
	resDown := make([]float64, 3*n)
	if err := op.Residual(resUp, up); err != nil {
		t.Fatalf("Residual(up): %v", err)
	}
	if err := op.Residual(resDown, down); err != nil {
		t.Fatalf("Residual(down): %v", err)
	}
	maxDiff := 0.0
	for i := range analytic {
		fd := (resUp[i] - resDown[i]) / (2 * eps)
		maxDiff = math.Max(maxDiff, math.Abs(fd-analytic[i]))
	}
	if maxDiff > 1e-5 {
		t.Fatalf("JVP finite-difference max diff = %.3g, want <= 1e-5", maxDiff)
	}

	diag := make([]float64, 3*n)
	if err := op.Diagonal(diag, u); err != nil {
		t.Fatalf("Diagonal: %v", err)
	}
	for _, idx := range []int{0, 1, n - 1, n, n + 1, 2*n + 1, 3*n - 1} {
		uidx := make([]float64, 3*n)
		copy(uidx, u)
		step := make([]float64, 3*n)
		step[idx] = 1
		for i := range uidx {
			uidx[i] = u[i] + eps*step[i]
		}
		rUp := make([]float64, 3*n)
		if err := op.Residual(rUp, uidx); err != nil {
			t.Fatalf("Residual diagonal up: %v", err)
		}
		for i := range uidx {
			uidx[i] = u[i] - eps*step[i]
		}
		rDown := make([]float64, 3*n)
		if err := op.Residual(rDown, uidx); err != nil {
			t.Fatalf("Residual diagonal down: %v", err)
		}
		fd := (rUp[idx] - rDown[idx]) / (2 * eps)
		if math.Abs(fd-diag[idx]) > 1e-4 {
			t.Errorf("Diagonal[%d] = %.8g, finite difference %.8g", idx, diag[idx], fd)
		}
	}
}

func TestPNPAdmissibleAndValidation(t *testing.T) {
	const n = 8
	op, u := pnpEquilibriumState(t, n)
	if err := op.Admissible(u); err != nil {
		t.Fatalf("Admissible(valid): %v", err)
	}
	bad := make([]float64, 3*n)
	copy(bad, u)
	bad[n+2] = 0
	if err := op.Admissible(bad); err == nil {
		t.Error("Admissible with cp=0: want error")
	}
	copy(bad, u)
	bad[2*n+1] = -0.1
	if err := op.Admissible(bad); err == nil {
		t.Error("Admissible with cm<0: want error")
	}
	copy(bad, u)
	bad[0] = math.NaN()
	if err := op.Admissible(bad); err == nil {
		t.Error("Admissible with NaN phi: want error")
	}

	rho := make([]float64, n)
	cases := []struct {
		name string
		call func() (*PNP1D, error)
	}{
		{"n", func() (*PNP1D, error) { return NewPNP1D(1, 1, 0.1, 1, 1, rho[:1]) }},
		{"length", func() (*PNP1D, error) { return NewPNP1D(n, 0, 0.1, 1, 1, rho) }},
		{"lambda", func() (*PNP1D, error) { return NewPNP1D(n, 1, -0.1, 1, 1, rho) }},
		{"dpos", func() (*PNP1D, error) { return NewPNP1D(n, 1, 0.1, 0, 1, rho) }},
		{"dneg", func() (*PNP1D, error) { return NewPNP1D(n, 1, 0.1, 1, math.NaN(), rho) }},
		{"rho length", func() (*PNP1D, error) { return NewPNP1D(n, 1, 0.1, 1, 1, rho[:n-1]) }},
	}
	for _, tc := range cases {
		if _, err := tc.call(); err == nil {
			t.Errorf("NewPNP1D invalid %s: want error", tc.name)
		}
	}
	badRho := make([]float64, n)
	badRho[3] = math.Inf(1)
	if _, err := NewPNP1D(n, 1, 0.1, 1, 1, badRho); err == nil {
		t.Error("NewPNP1D with Inf RhoF: want error")
	}
}

func TestPNPBernoulli(t *testing.T) {
	if got := Bernoulli(0); got != 1 {
		t.Errorf("Bernoulli(0) = %g, want 1", got)
	}
	if got, want := Bernoulli(1), 1/math.Expm1(1); math.Abs(got-want) > 1e-15 {
		t.Errorf("Bernoulli(1) = %.17g, want %.17g", got, want)
	}
	if got, want := Bernoulli(-1), -1/math.Expm1(-1); math.Abs(got-want) > 1e-15 {
		t.Errorf("Bernoulli(-1) = %.17g, want %.17g", got, want)
	}
	if got := Bernoulli(800); got != 0 {
		t.Errorf("Bernoulli(800) = %g, want 0", got)
	}
	if got := Bernoulli(-800); got != 800 {
		t.Errorf("Bernoulli(-800) = %g, want 800", got)
	}
	x := 1e-5
	wantSmall := 1.0 - 0.5*x + x*x/12.0 - x*x*x*x/720.0
	if got := Bernoulli(x); math.Abs(got-wantSmall) > 1e-18 {
		t.Errorf("Bernoulli(%g) = %.17g, want %.17g", x, got, wantSmall)
	}
	if got := BernoulliDeriv(0); got != -0.5 {
		t.Errorf("BernoulliDeriv(0) = %g, want -0.5", got)
	}
	e := math.Expm1(1)
	wantDeriv := (e - math.E) / (e * e)
	if got := BernoulliDeriv(1); math.Abs(got-wantDeriv) > 1e-15 {
		t.Errorf("BernoulliDeriv(1) = %.17g, want %.17g", got, wantDeriv)
	}
	if got := BernoulliDeriv(800); got != 0 {
		t.Errorf("BernoulliDeriv(800) = %g, want 0", got)
	}
	if got := BernoulliDeriv(-800); got != -1 {
		t.Errorf("BernoulliDeriv(-800) = %g, want -1", got)
	}
}
