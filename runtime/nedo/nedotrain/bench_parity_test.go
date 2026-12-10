package nedotrain

import (
	"math"
	"testing"
)

func benchRel(got, want float64) float64 {
	return math.Abs(got-want) / math.Max(math.Abs(want), 1e-12)
}

// benchCurveParity compares energy and grad_norm per iteration: tolerance tight
// on iterations 0..10, tolAfter on the rest.
//
// The Python runs in float32. Once its line search can no longer lower the
// energy, the reference repeats the same grad_norm to the last bit while the
// float64 Go solver keeps converging. From that stall index on, the test
// compares only that the Go value is no worse than the reference.
func benchCurveParity(t *testing.T, name string, got, want SolverCurve, tight, tolAfter float64) {
	t.Helper()
	for _, s := range []struct {
		field     string
		got, want []float64
	}{{"energy", got.Energy, want.Energy}, {"grad_norm", got.GradNorm, want.GradNorm}} {
		if len(s.got) != len(s.want) {
			t.Errorf("%s %s: %d points, want %d", name, s.field, len(s.got), len(s.want))
			continue
		}
		stall := len(s.want)
		if s.field == "grad_norm" {
			for i := 1; i < len(s.want); i++ {
				if s.want[i] == s.want[i-1] {
					stall = i
					break
				}
			}
			if stall < len(s.want) {
				t.Logf("%s: reference stalls (float32) from iteration %d; later Go values only checked to be no worse", name, stall)
			}
		}
		worst, worstAt := 0.0, 0
		for i := range s.got {
			if i >= stall {
				if s.got[i] > s.want[i]*(1+tolAfter) {
					t.Errorf("%s %s[%d]: got %.9g worse than stalled reference %.9g", name, s.field, i, s.got[i], s.want[i])
				}
				continue
			}
			r := benchRel(s.got[i], s.want[i])
			if r > worst {
				worst, worstAt = r, i
			}
			tol := tight
			if i > 10 {
				tol = tolAfter
			}
			if !(r <= tol) {
				t.Errorf("%s %s[%d]: got %.9g want %.9g rel %.3g > %.0e", name, s.field, i, s.got[i], s.want[i], r, tol)
			}
		}
		t.Logf("%s %s: largest rel error %.3g at iteration %d", name, s.field, worst, worstAt)
	}
}

func TestBenchmarksParity(t *testing.T) {
	var fx struct {
		Weights    map[string][]float64 `json:"weights"`
		Benchmarks Benchmarks           `json:"benchmarks"`
	}
	loadFixture(t, "bench_nedo.json", &fx)
	w := weightsFromFixture(t, 16, fx.Weights)
	got, err := RunBenchmarks(w, true)
	if err != nil {
		t.Fatal(err)
	}
	want := &fx.Benchmarks

	if got.HangingSheet.NumVertices != want.HangingSheet.NumVertices {
		t.Errorf("sheet num_vertices %d, want %d", got.HangingSheet.NumVertices, want.HangingSheet.NumVertices)
	}
	if got.HangingSheet.Iters != want.HangingSheet.Iters {
		t.Errorf("sheet iters %d, want %d", got.HangingSheet.Iters, want.HangingSheet.Iters)
	}
	if got.TetTwist.NumVertices != want.TetTwist.NumVertices {
		t.Errorf("tet num_vertices %d, want %d", got.TetTwist.NumVertices, want.TetTwist.NumVertices)
	}
	if got.TetTwist.NumTets != want.TetTwist.NumTets {
		t.Errorf("tet num_tets %d, want %d", got.TetTwist.NumTets, want.TetTwist.NumTets)
	}

	// Tight on iterations 0..10, looser afterwards (float32 vs float64 drift).
	const tight, loose = 2e-3, 5e-2
	benchCurveParity(t, "sheet nedo", got.HangingSheet.NeDO, want.HangingSheet.NeDO, tight, loose)
	benchCurveParity(t, "sheet gd", got.HangingSheet.GD, want.HangingSheet.GD, tight, loose)
	benchCurveParity(t, "tet nedo", got.TetTwist.NeDO, want.TetTwist.NeDO, tight, loose)
	benchCurveParity(t, "tet gd", got.TetTwist.GD, want.TetTwist.GD, tight, loose)

	chk := func(name, field string, g, w, tol float64) {
		if r := benchRel(g, w); !(r <= tol) {
			t.Errorf("%s %s: got %.9g want %.9g rel %.3g > %.0e", name, field, g, w, r, tol)
		}
	}
	for _, key := range []string{"1x", "10x", "100x"} {
		gs, ok1 := got.Stiffness[key]
		ws, ok2 := want.Stiffness[key]
		if !ok1 || !ok2 {
			t.Errorf("stiffness %s missing (go %v, fixture %v)", key, ok1, ok2)
			continue
		}
		n := "stiffness " + key
		chk(n, "mu", gs.Mu, ws.Mu, 1e-6)
		chk(n, "lam", gs.Lam, ws.Lam, 1e-6)
		chk(n, "energy_init", gs.EnergyInit, ws.EnergyInit, 1e-3)
		chk(n, "final_rel_residual", gs.FinalRelResidual, ws.FinalRelResidual, 5e-2)
		chk(n, "energy_final", gs.EnergyFinal, ws.EnergyFinal, 5e-2)

		gm, ok1 := got.Mass[key]
		wm, ok2 := want.Mass[key]
		if !ok1 || !ok2 {
			t.Errorf("mass %s missing (go %v, fixture %v)", key, ok1, ok2)
			continue
		}
		n = "mass " + key
		chk(n, "rho_min", gm.RhoMin, wm.RhoMin, 1e-6)
		chk(n, "rho_max", gm.RhoMax, wm.RhoMax, 1e-6)
		chk(n, "energy_init", gm.EnergyInit, wm.EnergyInit, 1e-3)
		chk(n, "final_rel_residual", gm.FinalRelResidual, wm.FinalRelResidual, 5e-2)
		chk(n, "energy_final", gm.EnergyFinal, wm.EnergyFinal, 5e-2)
	}

	// Jacobi-PCG differs by design (probes, Hessian product): loose check only.
	gr, wr := got.HangingSheet.JacobiPCG.RelResidual, want.HangingSheet.JacobiPCG.RelResidual
	if len(gr) == 0 || len(wr) == 0 {
		t.Fatalf("jacobi_pcg rel_residual empty (go %d, fixture %d)", len(gr), len(wr))
	}
	// The float32 reference stalls at its first repeated value; compare the Go
	// run at that same iteration, and log the Go final value as well.
	p := wr[len(wr)-1]
	stall := len(wr) - 1
	for i := 1; i < len(wr); i++ {
		if wr[i] == wr[i-1] {
			stall = i
			break
		}
	}
	g := gr[min(stall, len(gr)-1)]
	t.Logf("jacobi_pcg rel_residual: python final %.4g (stalls at iteration %d); go at that iteration %.4g, go final %.4g", p, stall, g, gr[len(gr)-1])
	// One-sided: the float32 reference stalls early while the float64 Go run
	// converges further, so only "Go is more than 3x worse" is an error.
	if ratio := g / p; !(ratio <= 3) {
		t.Errorf("jacobi_pcg rel_residual at iteration %d is %.3gx the reference, want <= 3x", stall, ratio)
	}
}
