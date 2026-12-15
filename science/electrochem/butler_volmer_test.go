package electrochem

import (
	"math"
	"testing"

	"m31labs.dev/eos/runtime/solver"
)

func TestButlerVolmerProperties(t *testing.T) {
	for _, alpha := range []float64{0.3, 0.5, 0.7} {
		j, err := ButlerVolmerCurrent(2.5, 0, alpha, 298.15)
		if err != nil {
			t.Fatalf("zero overpotential alpha=%v: %v", alpha, err)
		}
		if j != 0 {
			t.Fatalf("zero overpotential current = %v, want 0", j)
		}
	}
	// Odd symmetry for alpha = 0.5.
	for _, eta := range []float64{0.001, 0.01, 0.05, 0.1} {
		jp, err := ButlerVolmerCurrent(1.7, eta, 0.5, 300)
		if err != nil {
			t.Fatalf("j(+eta): %v", err)
		}
		jn, err := ButlerVolmerCurrent(1.7, -eta, 0.5, 300)
		if err != nil {
			t.Fatalf("j(-eta): %v", err)
		}
		if math.Abs(jp+jn) > 1e-12*(1+math.Abs(jp)) {
			t.Fatalf("odd symmetry failed for eta=%v: %v + %v", eta, jp, jn)
		}
		if !(jp > 0 && jn < 0) {
			t.Fatalf("signs wrong for eta=%v: %v, %v", eta, jp, jn)
		}
	}
	// Known value: exponent equal to one when alpha = 1/2.
	etaOne := GasConstant * 298.15 / (0.5 * Faraday)
	jOne, err := ButlerVolmerCurrent(3, etaOne, 0.5, 298.15)
	if err != nil {
		t.Fatalf("known value: %v", err)
	}
	wantOne := 3 * (math.Exp(1) - math.Exp(-1))
	if math.Abs(jOne-wantOne) > 1e-12*math.Abs(wantOne) {
		t.Fatalf("known value = %v, want %v", jOne, wantOne)
	}
	// Monotonicity in eta.
	prev := math.Inf(-1)
	for k := -10; k <= 10; k++ {
		eta := float64(k) * 0.01
		j, err := ButlerVolmerCurrent(1.3, eta, 0.4, 310)
		if err != nil {
			t.Fatalf("monotonic eta=%v: %v", eta, err)
		}
		if !(j > prev) {
			t.Fatalf("not monotone at eta=%v: %v <= %v", eta, j, prev)
		}
		prev = j
	}
	// Rejections.
	bad := []struct {
		i0, eta, alpha, tempK float64
	}{
		{1, 0.01, 0.5, 0},
		{1, 0.01, 0.5, -10},
		{0, 0.01, 0.5, 298},
		{-1, 0.01, 0.5, 298},
		{1, 0.01, 0, 298},
		{1, 0.01, 1, 298},
		{1, 0.01, -0.1, 298},
		{1, 0.01, 1.1, 298},
		{math.NaN(), 0.01, 0.5, 298},
		{1, math.Inf(1), 0.5, 298},
		{1, 0.01, math.NaN(), 298},
		{1, 0.01, 0.5, math.Inf(-1)},
		{1, 1e4, 0.5, 298},
	}
	for idx, tc := range bad {
		if j, err := ButlerVolmerCurrent(tc.i0, tc.eta, tc.alpha, tc.tempK); err == nil {
			t.Fatalf("bad case %d accepted: j=%v", idx, j)
		}
	}
}

func TestSphericalParticleConservationAndAdjoint(t *testing.T) {
	p := &SphericalParticle1D{N: 16, Radius: 1, Ds: 0.1, CMax: 1}
	if err := p.Validate(); err != nil {
		t.Fatalf("validate: %v", err)
	}
	// Geometry: volumes sum to sphere volume, surface area is outer face.
	volSum := 0.0
	for _, v := range p.Volumes() {
		volSum += v
	}
	wantVol := 4.0 / 3.0 * math.Pi
	if math.Abs(volSum-wantVol) > 1e-13*wantVol {
		t.Fatalf("volume sum = %v, want %v", volSum, wantVol)
	}
	if got := p.SurfaceArea(); math.Abs(got-4*math.Pi) > 1e-13*4*math.Pi {
		t.Fatalf("surface area = %v, want %v", got, 4*math.Pi)
	}
	if got := p.ShellVolume(0); math.Abs(got-(4.0/3.0)*math.Pi*(p.Dr()*p.Dr()*p.Dr())) > 1e-15 {
		t.Fatalf("first shell volume = %v", got)
	}
	if p.FaceArea(0) != 0 {
		t.Fatalf("centre face area = %v, want 0", p.FaceArea(0))
	}

	const dt = 0.2
	const flux = 0.0085
	c := make([]float64, p.N)
	for i := range c {
		c[i] = 0.85
	}
	initial := p.TotalLithium(c)
	var beforeLast []float64
	for step := 0; step < 50; step++ {
		if step == 49 {
			beforeLast = append([]float64(nil), c...)
		}
		next, err := p.Step(c, dt, flux)
		if err != nil {
			t.Fatalf("step %d: %v", step, err)
		}
		c = next
		for i, v := range c {
			if !(v > 0 && v < p.CMax) {
				t.Fatalf("step %d cell %d concentration %v outside (0, CMax)", step, i, v)
			}
		}
	}
	final := p.TotalLithium(c)
	expected := initial - flux*p.SurfaceArea()*dt*50
	liRel := math.Abs(final-expected) / math.Abs(initial)
	t.Logf("conservation rel err = %g final=%g expected=%g", liRel, final, expected)
	if liRel >= 1e-13 {
		t.Fatalf("LiMassRelErr = %g, want < 1e-13", liRel)
	}
	// Zero-flux step preserves a uniform profile and its inventory.
	uni := make([]float64, p.N)
	for i := range uni {
		uni[i] = 0.7
	}
	uniNext, err := p.Step(uni, dt, 0)
	if err != nil {
		t.Fatalf("zero flux step: %v", err)
	}
	for i, v := range uniNext {
		if math.Abs(v-0.7) > 1e-13 {
			t.Fatalf("uniform profile changed at %d: %v", i, v)
		}
	}

	// One backward-Euler adjoint step from the developed profile.
	const dtAdj = 2.0
	cAdj, err := p.Step(beforeLast, dtAdj, flux)
	if err != nil {
		t.Fatalf("adjoint step: %v", err)
	}
	// Exercise solver.SolveAdjoint directly through the problem builder.
	prob, err := p.adjointProblem(beforeLast, cAdj, dtAdj, flux)
	if err != nil {
		t.Fatalf("adjoint problem: %v", err)
	}
	res, err := solver.SolveAdjoint(prob, nil, solver.KrylovConfig{MaxIter: 1000, Restart: 64, RelTol: 1e-14, AbsTol: 1e-30})
	if err != nil {
		t.Fatalf("SolveAdjoint: %v", err)
	}
	if !res.Linear.Converged {
		t.Fatalf("adjoint linear solve did not converge: %+v", res.Linear)
	}
	if len(res.GradTheta) != 1 {
		t.Fatalf("gradient length = %d, want 1", len(res.GradTheta))
	}
	adjGrad := res.GradTheta[0]
	adjGrad2, err := p.AdjointGradientDs(beforeLast, cAdj, dtAdj, flux)
	if err != nil {
		t.Fatalf("AdjointGradientDs: %v", err)
	}
	if math.Abs(adjGrad-adjGrad2) > 1e-9*(1+math.Abs(adjGrad)) {
		t.Fatalf("adjoint gradients disagree: %v vs %v", adjGrad, adjGrad2)
	}
	h := 1e-6 * p.Ds
	fdGrad, err := p.FiniteDifferenceGradientDs(beforeLast, dtAdj, flux, h)
	if err != nil {
		t.Fatalf("FD gradient: %v", err)
	}
	relDiff := math.Abs(adjGrad-fdGrad) / math.Max(math.Abs(fdGrad), 1e-300)
	t.Logf("adjoint=%g fd=%g relDiff=%g absDiff=%g", adjGrad, fdGrad, relDiff, math.Abs(adjGrad-fdGrad))
	if relDiff >= 1e-8 {
		t.Fatalf("adjoint/FD relative diff = %g, want < 1e-8", relDiff)
	}

	// Taylor remainder must decay like O(h^2).
	obj := func(theta []float64) (float64, error) {
		if len(theta) != 1 {
			t.Fatalf("theta length %d", len(theta))
		}
		cc, err := p.StepWithDs(beforeLast, dtAdj, flux, theta[0])
		if err != nil {
			return 0, err
		}
		return ParticleObjective(cc), nil
	}
	steps := []float64{0.004, 0.002, 0.001, 0.0005}
	errs, err := solver.TaylorGradientTest(obj, []float64{p.Ds}, []float64{adjGrad}, []float64{1}, steps)
	if err != nil {
		t.Fatalf("TaylorGradientTest: %v", err)
	}
	t.Logf("Taylor errs = %v", errs)
	if len(errs) != len(steps) {
		t.Fatalf("Taylor errors length = %d, want %d", len(errs), len(steps))
	}
	for i, e := range errs {
		if !(e > 0) || math.IsNaN(e) || math.IsInf(e, 0) {
			t.Fatalf("Taylor err %d = %g, want positive finite", i, e)
		}
	}
	for i := 0; i+1 < len(errs); i++ {
		ratio := errs[i] / errs[i+1]
		if ratio < 3.0 {
			t.Fatalf("Taylor decay ratio %d = %g, want >= 3 (errs=%v)", i, ratio, errs)
		}
	}

	// Full verification report.
	rep, err := RunElectrochemVerification()
	if err != nil {
		t.Fatalf("RunElectrochemVerification: %v", err)
	}
	t.Logf("report = %+v", rep)
	if !rep.Passed {
		t.Fatalf("report did not pass: %+v", rep)
	}
	if rep.LiMassRelErr >= 1e-13 {
		t.Fatalf("report LiMassRelErr = %g", rep.LiMassRelErr)
	}
	if !(rep.MinConc > 0 && rep.MaxConc < 1 && rep.MaxConc > rep.MinConc) {
		t.Fatalf("report concentrations out of range: %+v", rep)
	}
	if rep.AdjointDiff >= 1e-8 {
		t.Fatalf("report AdjointDiff = %g", rep.AdjointDiff)
	}
	if !(rep.ButlerVolmerSignCheck > 0) {
		t.Fatalf("report sign check = %g, want > 0", rep.ButlerVolmerSignCheck)
	}
}
