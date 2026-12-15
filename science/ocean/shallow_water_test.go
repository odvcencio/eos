package ocean

import (
	"math"
	"testing"
)

func nextRand(seed *uint64) float64 {
	*seed = *seed*6364136223846793005 + 1442695040888963407
	return float64((*seed>>11)&((1<<53)-1)) / float64(1<<53)
}

func TestShallowWaterLakeAtRest(t *testing.T) {
	n := 64
	length := 1.0
	gravity := 9.81
	dx := length / float64(n)
	bed := make([]float64, n)
	eta := make([]float64, n)
	u := make([]float64, n)
	for i := 0; i < n; i++ {
		x := (float64(i) + 0.5) * dx
		d := x - 0.5
		bed[i] = 0.6 * math.Exp(-40*d*d)
		eta[i] = 1.0
	}
	sw, err := NewShallowWater1D(n, length, gravity, bed, eta, u)
	if err != nil {
		t.Fatal(err)
	}
	initialMass := sw.TotalMass()
	dt := 0.4 * dx / sw.maxWaveSpeed()
	for step := 0; step < 100; step++ {
		if err := sw.Step(dt); err != nil {
			t.Fatal(err)
		}
	}
	if got := sw.MaxSpeed(); got >= 1e-14 {
		t.Fatalf("MaxSpeed = %g, want < 1e-14", got)
	}
	massRel := math.Abs(sw.TotalMass()-initialMass) / math.Abs(initialMass)
	if massRel >= 1e-13 {
		t.Fatalf("MassRelErr = %g, want < 1e-13", massRel)
	}
	if got := sw.MinDepth(); got <= 0 {
		t.Fatalf("MinDepth = %g, want > 0", got)
	}
}

func TestShallowWaterWetDryPositivity(t *testing.T) {
	n := 128
	length := 1.0
	gravity := 9.81
	dx := length / float64(n)
	bed := make([]float64, n)
	eta := make([]float64, n)
	u := make([]float64, n)
	for i := 0; i < n; i++ {
		x := (float64(i) + 0.5) * dx
		if x < 0.5 {
			eta[i] = 1.0
		}
	}
	sw, err := NewShallowWater1D(n, length, gravity, bed, eta, u)
	if err != nil {
		t.Fatal(err)
	}
	initialMass := sw.TotalMass()
	if initialMass <= 0 {
		t.Fatalf("initial mass = %g", initialMass)
	}
	elapsed := 0.0
	for iter := 0; iter < 10000 && elapsed < 0.2; iter++ {
		speed := sw.maxWaveSpeed()
		if speed <= 0 {
			break
		}
		dt := 0.4 * dx / speed
		if err := sw.Step(dt); err != nil {
			t.Fatal(err)
		}
		elapsed += dt
	}
	if elapsed < 0.2 {
		t.Fatalf("elapsed = %g", elapsed)
	}
	for i := 0; i < n; i++ {
		if math.IsNaN(sw.H[i]) || math.IsInf(sw.H[i], 0) || math.IsNaN(sw.Q[i]) || math.IsInf(sw.Q[i], 0) {
			t.Fatalf("non-finite state at %d: h=%g q=%g", i, sw.H[i], sw.Q[i])
		}
		if sw.H[i] < 0 {
			t.Fatalf("negative depth at %d: %g", i, sw.H[i])
		}
	}
	if got := sw.MinDepth(); got < 0 {
		t.Fatalf("MinDepth = %g, want >= 0", got)
	}
	massRel := math.Abs(sw.TotalMass()-initialMass) / math.Abs(initialMass)
	if massRel >= 1e-13 {
		t.Fatalf("MassRelErr = %g, want < 1e-13", massRel)
	}
	if got := sw.MaxSpeed(); got <= 0 || math.IsNaN(got) || math.IsInf(got, 0) {
		t.Fatalf("MaxSpeed = %g", got)
	}
}

func transposeMat(a [][]float64) [][]float64 {
	rows := len(a)
	cols := len(a[0])
	out := make([][]float64, cols)
	for j := 0; j < cols; j++ {
		out[j] = make([]float64, rows)
		for i := 0; i < rows; i++ {
			out[j][i] = a[i][j]
		}
	}
	return out
}

func mulMat(a, b [][]float64) [][]float64 {
	rows := len(a)
	inner := len(b)
	cols := len(b[0])
	out := make([][]float64, rows)
	for i := 0; i < rows; i++ {
		out[i] = make([]float64, cols)
		for k := 0; k < inner; k++ {
			for j := 0; j < cols; j++ {
				out[i][j] += a[i][k] * b[k][j]
			}
		}
	}
	return out
}

func diagMat(d []float64) [][]float64 {
	n := len(d)
	out := make([][]float64, n)
	for i := 0; i < n; i++ {
		out[i] = make([]float64, n)
		out[i][i] = d[i]
	}
	return out
}

func flattenMat(a [][]float64) []float64 {
	out := make([]float64, 0, len(a)*len(a[0]))
	for _, row := range a {
		out = append(out, row...)
	}
	return out
}

func rotationMat(n, i, j int, angle float64) [][]float64 {
	out := diagMat(make([]float64, n))
	for k := 0; k < n; k++ {
		out[k][k] = 1
	}
	c := math.Cos(angle)
	s := math.Sin(angle)
	out[i][i] = c
	out[j][j] = c
	out[i][j] = -s
	out[j][i] = s
	return out
}

func TestPowerConsistentFSI(t *testing.T) {
	seed := uint64(123456789)
	// Diagonal block-consistent case: each fluid node couples to a
	// single structure node with matching mass.
	ns := 4
	per := 3
	nf := ns * per
	ms := make([]float64, ns)
	for k := 0; k < ns; k++ {
		ms[k] = 0.5 + 2.0*nextRand(&seed)
	}
	invMf := make([]float64, nf)
	interp := make([][]float64, ns)
	for k := 0; k < ns; k++ {
		interp[k] = make([]float64, nf)
		for j := 0; j < nf; j++ {
			invMf[j] = 1.0 / ms[j/per]
			if j/per == k {
				interp[k][j] = nextRand(&seed)
			}
		}
	}
	uf := make([]float64, nf)
	for j := range uf {
		uf[j] = 2*nextRand(&seed) - 1
	}
	fs := make([]float64, ns)
	for k := range fs {
		fs[k] = 2*nextRand(&seed) - 1
	}
	rel, err := CheckPowerConsistentFSI(interp, invMf, ms, uf, fs)
	if err != nil {
		t.Fatal(err)
	}
	if rel >= 1e-13 {
		t.Fatalf("diagonal relative discrepancy = %g", rel)
	}
	// Full flat-matrix case with an orthogonal interpolation.
	n := 4
	interpM := mulMat(mulMat(rotationMat(n, 0, 1, 0.7), rotationMat(n, 2, 3, -0.4)), rotationMat(n, 1, 2, 0.3))
	msDiag := []float64{1.2, 2.5, 0.7, 3.1}
	invMsDiag := make([]float64, n)
	for i := range msDiag {
		invMsDiag[i] = 1.0 / msDiag[i]
	}
	invMfM := mulMat(mulMat(transposeMat(interpM), diagMat(invMsDiag)), interpM)
	uf2 := make([]float64, n)
	fs2 := make([]float64, n)
	for i := 0; i < n; i++ {
		uf2[i] = 2*nextRand(&seed) - 1
		fs2[i] = 2*nextRand(&seed) - 1
	}
	rel2, err := CheckPowerConsistentFSI(interpM, flattenMat(invMfM), flattenMat(diagMat(msDiag)), uf2, fs2)
	if err != nil {
		t.Fatal(err)
	}
	if rel2 >= 1e-13 {
		t.Fatalf("full-matrix relative discrepancy = %g", rel2)
	}
	// Inconsistent case must be detected.
	badInv := []float64{0.5, 0.5}
	badRel, err := CheckPowerConsistentFSI([][]float64{{1, 0}, {0, 1}}, badInv, []float64{2, 2}, []float64{1, 2}, []float64{3, 4})
	if err != nil {
		t.Fatal(err)
	}
	if badRel >= 1e-13 {
		t.Fatalf("consistent toy discrepancy = %g", badRel)
	}
	badInv[0] = 1.0
	badRel, err = CheckPowerConsistentFSI([][]float64{{1, 0}, {0, 1}}, badInv, []float64{2, 2}, []float64{1, 2}, []float64{3, 4})
	if err != nil {
		t.Fatal(err)
	}
	if badRel <= 1e-3 {
		t.Fatalf("inconsistent discrepancy = %g, want > 1e-3", badRel)
	}
	if _, err := CheckPowerConsistentFSI(interp, invMf, ms, uf, fs[:2]); err == nil {
		t.Fatalf("expected dimension error")
	}
}

func TestRunOceanVerification(t *testing.T) {
	report, err := RunOceanVerification()
	if err != nil {
		t.Fatal(err)
	}
	if !report.Passed {
		t.Fatalf("report = %+v", report)
	}
	if report.LakeMaxSpeed >= 1e-14 || report.MassRelErr >= 1e-13 || report.MinDepth <= 0 || report.FSIPowerErr >= 1e-13 {
		t.Fatalf("report = %+v", report)
	}
}
