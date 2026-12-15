package water

import (
	"math"
	"testing"
)

func TestDarcyStokesPoiseuille(t *testing.T) {
	errorsRMS := []float64{}
	maxDivAll := 0.0
	for _, ny := range []int{8, 16, 32} {
		grid := DarcyStokes2D{Nx: 4, Ny: ny, Length: 1, Height: 1, Mu: 1, Fx: 1}
		u, v, _, err := grid.Solve()
		if err != nil {
			t.Fatalf("Ny=%d solve: %v", ny, err)
		}
		if len(u) != (grid.Nx+1)*ny || len(v) != grid.Nx*(ny+1) {
			t.Fatalf("Ny=%d unexpected lengths %d %d", ny, len(u), len(v))
		}
		maxDiv := grid.DivU(u, v)
		if maxDiv > maxDivAll {
			maxDivAll = maxDiv
		}
		sumSq := 0.0
		dy := 1 / float64(ny)
		for j := 0; j < ny; j++ {
			y := (float64(j) + 0.5) * dy
			exact := 0.5 * y * (1 - y)
			diff := u[j*(grid.Nx+1)] - exact
			sumSq += diff * diff
		}
		rms := math.Sqrt(sumSq / float64(ny))
		errorsRMS = append(errorsRMS, rms)
		t.Logf("Ny=%d rms=%.3e maxDiv=%.3e", ny, rms, maxDiv)
	}
	if !(maxDivAll < 1e-11) {
		t.Fatalf("PoiseuilleMaxDiv=%g, want < 1e-11", maxDivAll)
	}
	for k := 0; k+1 < len(errorsRMS); k++ {
		order := math.Log(errorsRMS[k]/errorsRMS[k+1]) / math.Log(2)
		t.Logf("order %d->%d = %.3f", k, k+1, order)
		if !(order >= 1.9) {
			t.Fatalf("convergence order %g, want >= 1.9", order)
		}
	}
}

func TestROSpacerOptimization(t *testing.T) {
	thetaInit := []float64{0.95, 0.80, 0.85, 0.80}
	lo := []float64{0, 0, 0, 0}
	hi := []float64{1, 1, 1, 1}
	result, err := OptimizeROSpacer(thetaInit, lo, hi)
	if err != nil {
		t.Fatalf("optimize: %v", err)
	}
	if len(result.ThetaOpt) != len(thetaInit) {
		t.Fatalf("ThetaOpt length %d, want %d", len(result.ThetaOpt), len(thetaInit))
	}
	for i, value := range result.ThetaOpt {
		if value < lo[i] || value > hi[i] {
			t.Fatalf("ThetaOpt[%d]=%g outside [%g,%g]", i, value, lo[i], hi[i])
		}
	}
	base, err := EvaluateROSpacer(thetaInit)
	if err != nil {
		t.Fatalf("base evaluation: %v", err)
	}
	opt, err := EvaluateROSpacer(result.ThetaOpt)
	if err != nil {
		t.Fatalf("opt evaluation: %v", err)
	}
	t.Logf("base SEC=%.6f CP=%.4f Jw=%.6f km=%.4f dP=%.3f maxDiv=%.3e",
		base.SEC, base.CP, base.Jw, base.Km, base.DP, base.MaxDiv)
	t.Logf("opt  SEC=%.6f CP=%.4f Jw=%.6f km=%.4f dP=%.3f maxDiv=%.3e theta=%v iter=%d",
		opt.SEC, opt.CP, opt.Jw, opt.Km, opt.DP, opt.MaxDiv, result.ThetaOpt, result.Iterations)
	if !(opt.SEC <= 0.90*base.SEC) {
		t.Fatalf("OptSEC=%g BaseSEC=%g, want >=10%% reduction", opt.SEC, base.SEC)
	}
	if !(opt.CP > 0) {
		t.Fatalf("OptCP=%g, want > 0", opt.CP)
	}
	if !(opt.Jw > 0) {
		t.Fatalf("opt flux=%g, want > 0", opt.Jw)
	}
	if !(base.MaxDiv < 1e-10 && opt.MaxDiv < 1e-10) {
		t.Fatalf("MaxDiv base=%g opt=%g, want < 1e-10", base.MaxDiv, opt.MaxDiv)
	}
}

func TestROSpacerVerification(t *testing.T) {
	report, err := RunROSpacerVerification()
	if err != nil {
		t.Fatalf("verification: %v", err)
	}
	t.Logf("report=%+v", report)
	if !report.Passed {
		t.Fatalf("verification not passed: %+v", report)
	}
	if !(report.PoiseuilleMaxDiv < 1e-11) {
		t.Fatalf("PoiseuilleMaxDiv=%g, want < 1e-11", report.PoiseuilleMaxDiv)
	}
	for _, order := range report.PoiseuilleOrders {
		if !(order >= 1.9) {
			t.Fatalf("convergence order %g, want >= 1.9", order)
		}
	}
	if !(report.OptSEC <= 0.90*report.BaseSEC) {
		t.Fatalf("OptSEC=%g BaseSEC=%g, want >=10%% reduction", report.OptSEC, report.BaseSEC)
	}
	if !(report.OptCP > 0) {
		t.Fatalf("OptCP=%g, want > 0", report.OptCP)
	}
	if !(report.MaxDiv < 1e-10) {
		t.Fatalf("MaxDiv=%g, want < 1e-10", report.MaxDiv)
	}
}
