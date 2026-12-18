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
