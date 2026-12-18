package water

import (
	"errors"
	"math"
	"testing"

	"m31labs.dev/eos/runtime/physics"
	"m31labs.dev/eos/runtime/solver"
)

const (
	pbTestN      = 64
	pbTestLength = 1.0
	pbTestLambda = 0.1
	pbTestAmp    = 1.0
	pbRefObj     = 1.054671895403775
	pbRefGrad    = 0.105483423308020
)

func pbTestSolve(t *testing.T) (PB1D, []float64) {
	t.Helper()
	op := PB1D{N: pbTestN, Length: pbTestLength, Lambda: pbTestLambda, Amp: pbTestAmp}
	phi, res, err := SolvePB1D(pbTestN, pbTestLength, pbTestLambda, pbTestAmp, nil)
	if err != nil {
		t.Fatalf("SolvePB1D: %v", err)
	}
	if !res.Converged {
		t.Fatalf("SolvePB1D did not converge: %+v", res)
	}
	return op, phi
}

func TestPB1DResidualAndObjective(t *testing.T) {
	op, phi := pbTestSolve(t)
	if op.Class() != physics.ClassSPD {
		t.Fatalf("Class() = %v, want SPD", op.Class())
	}
	if op.Dim() != pbTestN {
		t.Fatalf("Dim() = %d, want %d", op.Dim(), pbTestN)
	}
	rvec := make([]float64, pbTestN)
	if err := op.Residual(rvec, phi); err != nil {
		t.Fatalf("Residual: %v", err)
	}
	norm := pbNorm2(rvec)
	if !(norm < 1e-13) {
		t.Fatalf("residual norm %g, want < 1e-13", norm)
	}
	obj := op.objective(phi)
	if d := math.Abs(obj - pbRefObj); d > 1e-10 {
		t.Fatalf("objective %v differs from reference %v by %g, want <= 1e-10", obj, pbRefObj, d)
	}
	diag := make([]float64, pbTestN)
	if err := op.Diagonal(diag, phi); err != nil {
		t.Fatalf("Diagonal: %v", err)
	}
	c := pbTestLambda * pbTestLambda / ((pbTestLength / float64(pbTestN)) * (pbTestLength / float64(pbTestN)))
	for i := range diag {
		want := 2*c + 2*math.Cosh(phi[i])
		if d := math.Abs(diag[i] - want); d > 1e-12 {
			t.Fatalf("Diagonal[%d] = %v, want %v", i, diag[i], want)
		}
	}
	if err := op.Admissible(phi); err != nil {
		t.Fatalf("Admissible(solution): %v", err)
	}
}

func TestPB1DAdjointGradientFiniteDifference(t *testing.T) {
	obj, grad, resNorm, err := SolvePB1DAdjoint(pbTestN, pbTestLength, pbTestLambda, pbTestAmp)
	if err != nil {
		t.Fatalf("SolvePB1DAdjoint: %v", err)
	}
	if !(resNorm < 1e-13) {
		t.Fatalf("adjoint residual norm %g, want < 1e-13", resNorm)
	}
	if d := math.Abs(obj - pbRefObj); d > 1e-10 {
		t.Fatalf("objective %v differs from reference %v by %g, want <= 1e-10", obj, pbRefObj, d)
	}
	if d := math.Abs(grad - pbRefGrad); d > 1e-10 {
		t.Fatalf("adjoint gradient %v differs from reference %v by %g, want <= 1e-10", grad, pbRefGrad, d)
	}
	const h = 1e-4
	objPlus, err := pbObjectiveForAmp(pbTestN, pbTestLength, pbTestLambda, pbTestAmp+h)
	if err != nil {
		t.Fatalf("objective at Amp+h: %v", err)
	}
	objMinus, err := pbObjectiveForAmp(pbTestN, pbTestLength, pbTestLambda, pbTestAmp-h)
	if err != nil {
		t.Fatalf("objective at Amp-h: %v", err)
	}
	fd := (objPlus - objMinus) / (2 * h)
	if d := math.Abs(fd - grad); d > 1e-9 {
		t.Fatalf("centered FD %v differs from adjoint %v by %g, want <= 1e-9", fd, grad, d)
	}
}

func TestPB1DTaylorGradientDecay(t *testing.T) {
	_, grad, _, err := SolvePB1DAdjoint(pbTestN, pbTestLength, pbTestLambda, pbTestAmp)
	if err != nil {
		t.Fatalf("SolvePB1DAdjoint: %v", err)
	}
	steps := []float64{1e-2, 5e-3, 2.5e-3, 1.25e-3}
	errs, err := solver.TaylorGradientTest(
		func(theta []float64) (float64, error) {
			if len(theta) != 1 {
				return 0, errors.New("water: theta length != 1")
			}
			return pbObjectiveForAmp(pbTestN, pbTestLength, pbTestLambda, theta[0])
		},
		[]float64{pbTestAmp}, []float64{grad}, []float64{1}, steps)
	if err != nil {
		t.Fatalf("TaylorGradientTest: %v", err)
	}
	if len(errs) != len(steps) {
		t.Fatalf("got %d Taylor errors, want %d", len(errs), len(steps))
	}
	for i, e := range errs {
		if !(e > 0) || math.IsNaN(e) || math.IsInf(e, 0) {
			t.Fatalf("Taylor err[%d] = %g, want positive finite (errs=%v)", i, e, errs)
		}
	}
	for i := 0; i+1 < len(errs); i++ {
		ratio := errs[i] / errs[i+1]
		if ratio < 3.8 {
			t.Fatalf("Taylor ratio %d: err(%g)/err(%g) = %g, want >= 3.8 (errs=%v)", i, steps[i], steps[i+1], ratio, errs)
		}
	}
}

func TestPB1DAdjointDotTestPasses(t *testing.T) {
	op, phi := pbTestSolve(t)
	v := make([]float64, pbTestN)
	w := make([]float64, pbTestN)
	for i := range v {
		v[i] = math.Sin(float64(i+1)*0.37) + 0.3*math.Cos(float64(i)*0.11)
		w[i] = math.Cos(float64(i+1)*0.53) - 0.2*math.Sin(float64(i)*0.29)
	}
	rel, err := physics.CheckAdjointDotTest(op, phi, v, w, 1e-12)
	if err != nil {
		t.Fatalf("CheckAdjointDotTest: %v (rel=%g)", err, rel)
	}
	if !(rel < 1e-12) {
		t.Fatalf("adjoint dot relative error %g, want < 1e-12", rel)
	}
}

func TestPB1DReport(t *testing.T) {
	rep, err := RunPBAdjointVerification()
	if err != nil {
		t.Fatalf("RunPBAdjointVerification: %v", err)
	}
	if !rep.Passed {
		t.Fatalf("report not passed: %+v", rep)
	}
	if !(rep.ResidualNorm < 1e-13) {
		t.Fatalf("report residual norm %g, want < 1e-13", rep.ResidualNorm)
	}
	if d := math.Abs(rep.Objective - pbRefObj); d > 1e-10 {
		t.Fatalf("report objective %v differs from reference by %g", rep.Objective, d)
	}
	if d := math.Abs(rep.AdjointGrad - pbRefGrad); d > 1e-10 {
		t.Fatalf("report adjoint gradient %v differs from reference by %g", rep.AdjointGrad, d)
	}
	if !(rep.Diff < 1e-9) {
		t.Fatalf("report FD diff %g, want < 1e-9", rep.Diff)
	}
	if !(rep.TaylorRatio >= 3.8) {
		t.Fatalf("report Taylor ratio %g, want >= 3.8", rep.TaylorRatio)
	}
	if d := math.Abs(rep.FDCenteredGrad - rep.AdjointGrad); d != rep.Diff {
		t.Fatalf("report Diff %g inconsistent with FD/adjoint values %v/%v", rep.Diff, rep.FDCenteredGrad, rep.AdjointGrad)
	}
}

func TestPB1DAdjointConvergenceAcrossLambda(t *testing.T) {
	lambdas := []float64{0.05, 0.10, 0.25, 0.50}
	for _, lam := range lambdas {
		obj, grad, resNorm, err := SolvePB1DAdjoint(pbTestN, pbTestLength, lam, pbTestAmp)
		if err != nil {
			t.Fatalf("SolvePB1DAdjoint(lambda=%g): %v", lam, err)
		}
		if math.IsNaN(obj) || math.IsInf(obj, 0) || !(obj >= 1.0) {
			t.Fatalf("lambda=%g: unexpected objective %v", lam, obj)
		}
		if math.IsNaN(grad) || math.IsInf(grad, 0) {
			t.Fatalf("lambda=%g: non-finite gradient %v", lam, grad)
		}
		if !(resNorm < 1e-12) {
			t.Fatalf("lambda=%g: residual norm %g, want < 1e-12", lam, resNorm)
		}
	}
}
