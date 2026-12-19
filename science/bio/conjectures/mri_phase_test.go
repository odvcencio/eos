package conjectures

import (
	"math"
	"testing"
)

func TestBiotSavartBzPhysics(t *testing.T) {
	src := [3]float64{0, 0, 0}
	moment := [3]float64{1.0, 0.0, 0.0} // A*m along +x

	// 1. Guard r = 0 returns exact zero.
	if got := BiotSavartBz(src, src, moment); got != 0 {
		t.Fatalf("BiotSavartBz at r=0 = %g, want 0", got)
	}

	// 2. Exact zero along the dipole axis (r parallel to p).
	for _, x := range []float64{-0.1, -0.02, 0.01, 0.05} {
		if got := BiotSavartBz([3]float64{x, 0, 0}, src, moment); got != 0 {
			t.Fatalf("BiotSavartBz on dipole axis x=%g = %g, want 0", x, got)
		}
	}

	// 3. Exact Biot-Savart formula and 1/r^2 decay in the equatorial plane.
	r1 := 0.01
	r2 := 0.02
	r3 := 0.04
	b1 := BiotSavartBz([3]float64{0, r1, 0}, src, moment)
	b2 := BiotSavartBz([3]float64{0, r2, 0}, src, moment)
	b3 := BiotSavartBz([3]float64{0, r3, 0}, src, moment)

	wantB1 := mu0Over4Pi * moment[0] / (r1 * r1)
	if math.Abs(b1-wantB1) > 1e-18 {
		t.Fatalf("B_z(r=%g) = %.12e, want %.12e", r1, b1, wantB1)
	}
	if ratio := b1 / b2; math.Abs(ratio-4.0) > 1e-12 {
		t.Fatalf("1/r^2 decay broken: B(r1)/B(2*r1) = %.12g, want 4", ratio)
	}
	if ratio := b1 / b3; math.Abs(ratio-16.0) > 1e-12 {
		t.Fatalf("1/r^2 decay broken: B(r1)/B(4*r1) = %.12g, want 16", ratio)
	}

	// 4. Antisymmetry under y -> -y.
	bNeg := BiotSavartBz([3]float64{0, -r1, 0}, src, moment)
	if math.Abs(b1+bNeg) > 1e-18 {
		t.Fatalf("antisymmetry broken: B(+y)=%g, B(-y)=%g", b1, bNeg)
	}

	// 5. Non-finite inputs return 0 cleanly.
	if got := BiotSavartBz([3]float64{math.NaN(), 0.01, 0}, src, moment); got != 0 {
		t.Fatalf("expected 0 for NaN voxel, got %g", got)
	}
	if got := BiotSavartBz([3]float64{0, 0.01, 0}, src, [3]float64{math.Inf(1), 0, 0}); got != 0 {
		t.Fatalf("expected 0 for Inf moment, got %g", got)
	}
}

func TestBuildSlowWaveDesignShape(t *testing.T) {
	if X := BuildSlowWaveDesign(nil, [3]float64{}, [3]float64{1, 0, 0}); len(X) != 0 {
		t.Fatalf("expected empty design matrix for nil voxels, got %d rows", len(X))
	}
	voxels := [][3]float64{
		{0.0, 0.01, 0.01},
		{0.01, 0.01, 0.01},
		{-0.01, -0.01, -0.02},
		{0.02, -0.01, 0.02},
	}
	pos := [3]float64{0, 0, 0}
	dir := [3]float64{1e-8, 0, 0}
	X := BuildSlowWaveDesign(voxels, pos, dir)
	if len(X) != len(voxels) {
		t.Fatalf("got %d rows, want %d", len(X), len(voxels))
	}
	for i, row := range X {
		if len(row) != 3 {
			t.Fatalf("row %d has %d cols, want 3", i, len(row))
		}
		wantBz := BiotSavartBz(voxels[i], pos, dir)
		if row[0] != wantBz {
			t.Fatalf("row %d focal Bz = %g, want %g", i, row[0], wantBz)
		}
		for c := 0; c < 3; c++ {
			if !finite(row[c]) {
				t.Fatalf("row %d col %d is non-finite: %g", i, c, row[c])
			}
		}
	}
}

func TestAnalyzeSlowWaveSeparation(t *testing.T) {
	rep, err := AnalyzeSlowWaveSeparation()
	if err != nil {
		t.Fatalf("AnalyzeSlowWaveSeparation: %v", err)
	}
	if rep.NumVoxels != rep.CorticalVoxels+rep.BuriedVoxels || rep.CorticalVoxels <= 0 || rep.BuriedVoxels <= 0 {
		t.Fatalf("invalid voxel counts: total=%d cortical=%d buried=%d", rep.NumVoxels, rep.CorticalVoxels, rep.BuriedVoxels)
	}

	// Gram and cosine matrices must be finite and symmetric.
	for r := 0; r < 3; r++ {
		if math.Abs(rep.CosineSimilarity[r][r]-1.0) > 1e-12 {
			t.Fatalf("cosine diag[%d] = %g, want 1", r, rep.CosineSimilarity[r][r])
		}
		for c := 0; c < 3; c++ {
			if !finite(rep.Gram[r][c]) || !finite(rep.CosineSimilarity[r][c]) {
				t.Fatalf("non-finite matrix entry at (%d,%d)", r, c)
			}
			if math.Abs(rep.Gram[r][c]-rep.Gram[c][r]) > 1e-24 {
				t.Fatalf("Gram asymmetry at (%d,%d): %g vs %g", r, c, rep.Gram[r][c], rep.Gram[c][r])
			}
			if math.Abs(rep.CosineSimilarity[r][c]-rep.CosineSimilarity[c][r]) > 1e-12 {
				t.Fatalf("CosineSimilarity asymmetry at (%d,%d)", r, c)
			}
		}
	}

	// Collinearity metrics must be strictly bounded and finite.
	if !finite(rep.MaxConfCosine) || rep.MaxConfCosine <= 0 || rep.MaxConfCosine >= 1 {
		t.Fatalf("MaxConfCosine = %g, want in (0, 1)", rep.MaxConfCosine)
	}
	if !finite(rep.FocalConfoundR2) || rep.FocalConfoundR2 <= 0 || rep.FocalConfoundR2 >= 1 {
		t.Fatalf("FocalConfoundR2 = %g, want in (0, 1)", rep.FocalConfoundR2)
	}
	if !finite(rep.ProjectedResidual) || rep.ProjectedResidual <= 0 || rep.ProjectedResidual >= 1 {
		t.Fatalf("ProjectedResidual = %g, want in (0, 1)", rep.ProjectedResidual)
	}
	if d := math.Abs(rep.ProjectedResidual*rep.ProjectedResidual + rep.FocalConfoundR2 - 1.0); d > 1e-12 {
		t.Fatalf("R^2 + residual^2 = %g, want 1", 1.0-d)
	}

	// Condition number and eigenvalues must be finite and strictly positive.
	if !finite(rep.ConditionNumber) || rep.ConditionNumber < 1.0 {
		t.Fatalf("ConditionNumber = %g, want finite >= 1", rep.ConditionNumber)
	}
	if !(rep.Eigenvalues[0] > 0 && rep.Eigenvalues[0] <= rep.Eigenvalues[1] && rep.Eigenvalues[1] <= rep.Eigenvalues[2]) {
		t.Fatalf("unexpected eigenvalues: %v", rep.Eigenvalues)
	}
	if d := math.Abs(rep.Eigenvalues[2]/rep.Eigenvalues[0] - rep.ConditionNumber); d > 1e-9*rep.ConditionNumber {
		t.Fatalf("condition number %g != eig_max/eig_min %g", rep.ConditionNumber, rep.Eigenvalues[2]/rep.Eigenvalues[0])
	}

	// Sensed (B_z) vs unsensed (B_x, B_y) field ratios must be positive and finite.
	if !(rep.SensedBzRMS > 0 && rep.UnsensedBxRMS > 0 && rep.UnsensedByRMS > 0) {
		t.Fatalf("expected positive RMS components: Bz=%g Bx=%g By=%g", rep.SensedBzRMS, rep.UnsensedBxRMS, rep.UnsensedByRMS)
	}
	if !finite(rep.SensedToUnsensed) || rep.SensedToUnsensed <= 0 {
		t.Fatalf("SensedToUnsensed = %g, want finite > 0", rep.SensedToUnsensed)
	}
	if !finite(rep.BzToBxRatio) || rep.BzToBxRatio <= 0 || !finite(rep.BzToByRatio) || rep.BzToByRatio <= 0 {
		t.Fatalf("expected positive finite Bz/Bx=%g and Bz/By=%g", rep.BzToBxRatio, rep.BzToByRatio)
	}

	// OpenNeuro ds005127 reference caveat retained.
	if rep.ResidualSlopeMean != 0.10 || rep.ResidualSlopeSD != 0.11 {
		t.Fatalf("ds005127 residual slope = %g +/- %g, want 0.10 +/- 0.11", rep.ResidualSlopeMean, rep.ResidualSlopeSD)
	}
}

func TestSimulateMRIPhaseSNRSweep(t *testing.T) {
	points, err := SimulateMRIPhaseSNRSweep([]float64{3, 7, 11.7}, 0.030, 0.05, []int{1, 100})
	if err != nil {
		t.Fatalf("SimulateMRIPhaseSNRSweep: %v", err)
	}
	if len(points) != 6 {
		t.Fatalf("got %d points, want 6", len(points))
	}
	for _, trials := range []int{1, 100} {
		var snrs []float64
		for _, p := range points {
			if p.CoherentTrials != trials {
				continue
			}
			for name, value := range map[string]float64{
				"phase noise": p.PhaseNoiseRad, "effective noise": p.EffectiveNoiseRad,
				"SNR": p.SingleDipoleSNR, "minimum detectable moment": p.MinDetectableMomentNAm,
			} {
				if !finite(value) {
					t.Fatalf("non-finite %s in %+v", name, p)
				}
			}
			snrs = append(snrs, p.SingleDipoleSNR)
		}
		if !(snrs[2] > snrs[1] && snrs[1] > snrs[0]) {
			t.Fatalf("field-strength SNR not monotonic at N=%d: %v", trials, snrs)
		}
	}
	if ratio := points[1].SingleDipoleSNR / points[0].SingleDipoleSNR; math.Abs(ratio-10) > 1e-12 {
		t.Fatalf("N=100 SNR ratio = %g, want 10", ratio)
	}
	defaults, err := DefaultMRIFeasibilitySweep()
	if err != nil || len(defaults) != 9 {
		t.Fatalf("DefaultMRIFeasibilitySweep returned %d points, err=%v; want 9", len(defaults), err)
	}
}

func TestSimulateMRIPhaseSNRSweepValidation(t *testing.T) {
	validFields, validTrials := []float64{3}, []int{1}
	cases := []struct {
		name   string
		fields []float64
		te     float64
		noise  float64
		trials []int
	}{
		{"empty fields", nil, .03, .05, validTrials},
		{"zero field", []float64{0}, .03, .05, validTrials},
		{"nan field", []float64{math.NaN()}, .03, .05, validTrials},
		{"infinite field", []float64{math.Inf(1)}, .03, .05, validTrials},
		{"zero TE", validFields, 0, .05, validTrials},
		{"infinite TE", validFields, math.Inf(1), .05, validTrials},
		{"zero noise", validFields, .03, 0, validTrials},
		{"nan noise", validFields, .03, math.NaN(), validTrials},
		{"empty trials", validFields, .03, .05, nil},
		{"zero trials", validFields, .03, .05, []int{0}},
		{"negative trials", validFields, .03, .05, []int{-1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := SimulateMRIPhaseSNRSweep(tc.fields, tc.te, tc.noise, tc.trials); err == nil {
				t.Fatal("expected validation error")
			}
		})
	}
}

func TestSimulateMRIPhaseSNR(t *testing.T) {
	rep, err := SimulateMRIPhaseSNR(0.030, 0.05, 200)
	if err != nil {
		t.Fatalf("SimulateMRIPhaseSNR: %v", err)
	}
	// Deterministic seeded output.
	rep2, err := SimulateMRIPhaseSNR(0.030, 0.05, 200)
	if err != nil {
		t.Fatalf("SimulateMRIPhaseSNR repeat: %v", err)
	}
	if rep != rep2 {
		t.Fatalf("expected deterministic output, got %+v vs %+v", rep, rep2)
	}

	if rep.TESeconds != 0.030 || rep.PhaseNoiseRad != 0.05 || rep.Trials != 200 {
		t.Fatalf("unexpected echoed parameters: %+v", rep)
	}
	if !finite(rep.TrueMomentNAm) || math.Abs(rep.TrueMomentNAm-10.0) > 1e-6 {
		t.Fatalf("TrueMomentNAm = %g, want ~10.0", rep.TrueMomentNAm)
	}
	if !finite(rep.RecoveredMean) || !finite(rep.RecoveredStd) || rep.RecoveredStd <= 0 {
		t.Fatalf("invalid recovery stats: mean=%g std=%g", rep.RecoveredMean, rep.RecoveredStd)
	}
	if !finite(rep.SNR) || rep.SNR <= 0 {
		t.Fatalf("invalid SNR: %g", rep.SNR)
	}
	if d := math.Abs(rep.SNR - rep.TrueMomentNAm/rep.RecoveredStd); d > 1e-12*rep.SNR {
		t.Fatalf("SNR %g != TrueMomentNAm/RecoveredStd %g", rep.SNR, rep.TrueMomentNAm/rep.RecoveredStd)
	}
	if d := math.Abs(rep.MinDetectableMomentNAm - 3.0*rep.RecoveredStd); d > 1e-12*rep.MinDetectableMomentNAm {
		t.Fatalf("MinDetectableMomentNAm %g != 3*std %g", rep.MinDetectableMomentNAm, 3.0*rep.RecoveredStd)
	}
	// Unbiased estimator: recovered mean should be within 4 SE of true moment.
	se := rep.RecoveredStd / math.Sqrt(float64(rep.Trials))
	if math.Abs(rep.RecoveredMean-rep.TrueMomentNAm) > 4.0*se {
		t.Fatalf("RecoveredMean %g outside 4 SE (%g) of TrueMomentNAm %g", rep.RecoveredMean, se, rep.TrueMomentNAm)
	}

	// Longer TE improves SNR and lowers detection threshold.
	repLongTE, err := SimulateMRIPhaseSNR(0.060, 0.05, 200)
	if err != nil {
		t.Fatalf("SimulateMRIPhaseSNR long TE: %v", err)
	}
	if !(repLongTE.SNR > rep.SNR && repLongTE.MinDetectableMomentNAm < rep.MinDetectableMomentNAm) {
		t.Fatalf("longer TE did not improve sensitivity: base=%+v longTE=%+v", rep, repLongTE)
	}

	// Lower phase noise improves SNR and lowers detection threshold.
	repLowNoise, err := SimulateMRIPhaseSNR(0.030, 0.01, 200)
	if err != nil {
		t.Fatalf("SimulateMRIPhaseSNR low noise: %v", err)
	}
	if !(repLowNoise.SNR > rep.SNR && repLowNoise.MinDetectableMomentNAm < rep.MinDetectableMomentNAm) {
		t.Fatalf("lower noise did not improve sensitivity: base=%+v lowNoise=%+v", rep, repLowNoise)
	}

	// Input validation.
	for _, tc := range []struct {
		name  string
		te    float64
		noise float64
		n     int
	}{
		{"zero_te", 0, 0.05, 10},
		{"nan_te", math.NaN(), 0.05, 10},
		{"neg_noise", 0.030, -0.01, 10},
		{"inf_noise", 0.030, math.Inf(1), 10},
		{"zero_trials", 0.030, 0.05, 0},
		{"negative_trials", 0.030, 0.05, -1},
		{"inf_te", math.Inf(1), 0.05, 10},
		{"one_trial", 0.030, 0.05, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := SimulateMRIPhaseSNR(tc.te, tc.noise, tc.n); err == nil {
				t.Fatalf("expected error for %s", tc.name)
			}
		})
	}
}
