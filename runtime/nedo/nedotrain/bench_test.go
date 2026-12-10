package nedotrain

import (
	"math"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func checkCurve(t *testing.T, name string, c SolverCurve, monotone bool) {
	t.Helper()
	for _, s := range [][]float64{c.Energy, c.GradNorm, c.RelResidual} {
		if len(s) != 31 {
			t.Fatalf("%s: got %d points, want 31", name, len(s))
		}
		for i, v := range s {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Fatalf("%s: non-finite value at %d", name, i)
			}
		}
	}
	if math.Abs(c.RelResidual[0]-1) > 1e-9 {
		t.Errorf("%s: rel_residual[0]=%v", name, c.RelResidual[0])
	}
	if monotone {
		for k := 0; k+1 < len(c.Energy); k++ {
			if c.Energy[k+1] > c.Energy[k]+1e-12*math.Abs(c.Energy[k]) {
				t.Errorf("%s: energy increased at %d: %v -> %v", name, k, c.Energy[k], c.Energy[k+1])
			}
		}
	}
}

func TestBenchmarksSmoke(t *testing.T) {
	w, err := nedo.NewDeterministicWeights(nedo.DefaultConfig(16), 3)
	if err != nil {
		t.Fatal(err)
	}
	b, err := RunBenchmarks(w, true)
	if err != nil {
		t.Fatal(err)
	}
	hs := b.HangingSheet
	if hs.NumVertices != 64 || hs.Iters != 30 {
		t.Errorf("hanging sheet: %d vertices, %d iters", hs.NumVertices, hs.Iters)
	}
	checkCurve(t, "sheet nedo", hs.NeDO, false)
	checkCurve(t, "sheet gd", hs.GD, true)
	checkCurve(t, "sheet pcg", hs.JacobiPCG, true)
	if r := hs.JacobiPCG.RelResidual[30]; r >= 0.05 {
		t.Errorf("sheet pcg final rel residual %v >= 0.05", r)
	}
	tt := b.TetTwist
	if tt.NumVertices != 54 || tt.NumTets != 100 {
		t.Errorf("tet twist: %d vertices, %d tets", tt.NumVertices, tt.NumTets)
	}
	checkCurve(t, "tet nedo", tt.NeDO, false)
	checkCurve(t, "tet gd", tt.GD, true)
	checkCurve(t, "tet pcg", tt.JacobiPCG, true)
	for _, k := range []string{"1x", "10x", "100x"} {
		s, ok := b.Stiffness[k]
		if !ok {
			t.Errorf("missing stiffness %s", k)
		}
		m, ok2 := b.Mass[k]
		if !ok2 {
			t.Errorf("missing mass %s", k)
		}
		for _, v := range []float64{s.EnergyFinal, s.FinalRelResidual, m.EnergyFinal, m.FinalRelResidual} {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Errorf("non-finite sweep value for %s", k)
			}
		}
	}
}

func TestHVPMatchesFiniteDifferenceOfEnergy(t *testing.T) {
	sp, err := makeHangingSheet(8, 8, 15, 30, 1e-4, 0.5, 0.5, benchH)
	if err != nil {
		t.Fatal(err)
	}
	e := sp.energy(benchH)
	fixed := sp.mesh.Fixed
	rng := NewRNG(7)
	p := make([]float64, len(sp.xInit))
	for i := range p {
		p[i] = rng.Uniform(-1, 1)
	}
	maskFixed(p, fixed, 0)
	hp := hvp(sp.xInit, p, e, fixed)
	got := dotF64(p, hp)
	const eps = 1e-3
	xp := make([]float64, len(p))
	xm := make([]float64, len(p))
	for i := range p {
		xp[i] = sp.xInit[i] + eps*p[i]
		xm[i] = sp.xInit[i] - eps*p[i]
	}
	want := (e(nil, xp) - 2*e(nil, sp.xInit) + e(nil, xm)) / (eps * eps)
	if rel := math.Abs(got-want) / math.Abs(want); rel > 1e-3 {
		t.Errorf("p^T H p = %v, second difference = %v, rel err %v", got, want, rel)
	}
}
