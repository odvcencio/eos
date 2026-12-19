package conjectures

import (
	"math"
	"testing"

	"m31labs.dev/eos/science/bio/viaalign"
	"m31labs.dev/eos/science/electrochem"
)

func TestSweepHydrogenaseExchangeMonotonicity(t *testing.T) {
	results, err := SweepHydrogenaseExchange()
	if err != nil {
		t.Fatalf("SweepHydrogenaseExchange: %v", err)
	}
	if len(results) != 6 {
		t.Fatalf("got %d results, want 6", len(results))
	}

	// Verify exact decade span 1e-6..1e-1.
	if results[0].Params.ExchangeCurrent != 1e-6 || results[len(results)-1].Params.ExchangeCurrent != 1e-1 {
		t.Fatalf("unexpected i0 span: first=%g last=%g", results[0].Params.ExchangeCurrent, results[len(results)-1].Params.ExchangeCurrent)
	}

	for i, r := range results {
		// Achieved current must match target current accurately.
		if d := math.Abs(r.AchievedCurrent - r.Params.TargetCurrent); d > 1e-12*r.Params.TargetCurrent {
			t.Fatalf("%s: achieved current %g != target %g", r.Params.Name, r.AchievedCurrent, r.Params.TargetCurrent)
		}
		// Molar flux must match achieved current / Faraday constant.
		wantFlux := r.AchievedCurrent / electrochem.Faraday
		if d := math.Abs(r.MolarFlux - wantFlux); d > 1e-18 {
			t.Fatalf("%s: molar flux %g != j/F %g", r.Params.Name, r.MolarFlux, wantFlux)
		}
		// Electron balance sums strictly to 1.
		if d := math.Abs((r.H2ElectronFraction + r.ButyrateElectronFraction) - 1.0); d > 1e-12 {
			t.Fatalf("%s: electron balance sum = %g, want 1", r.Params.Name, r.H2ElectronFraction+r.ButyrateElectronFraction)
		}
		if i > 0 {
			prev := results[i-1]
			// Higher i0 -> strictly lower required overpotential.
			if !(r.OverpotentialV < prev.OverpotentialV) {
				t.Fatalf("overpotential not decreasing: i0=%g eta=%g vs i0=%g eta=%g",
					r.Params.ExchangeCurrent, r.OverpotentialV, prev.Params.ExchangeCurrent, prev.OverpotentialV)
			}
			// Higher i0 -> strictly lower effective dG and higher H2 electron fraction.
			if !(r.EffectiveDeltaGKJ < prev.EffectiveDeltaGKJ) {
				t.Fatalf("effective dG not decreasing: %s=%g vs %s=%g",
					r.Params.Name, r.EffectiveDeltaGKJ, prev.Params.Name, prev.EffectiveDeltaGKJ)
			}
			if !(r.H2ElectronFraction >= prev.H2ElectronFraction) {
				t.Fatalf("H2 electron fraction decreased: %s=%g vs %s=%g",
					r.Params.Name, r.H2ElectronFraction, prev.Params.Name, prev.H2ElectronFraction)
			}
		}
	}

	// Lowest i0 (unactivated apo-HydA) should be infeasible; highest i0 (active) feasible.
	if results[0].Feasible {
		t.Fatalf("expected lowest i0 (%g) to be infeasible (eta=%g, dG=%g)",
			results[0].Params.ExchangeCurrent, results[0].OverpotentialV, results[0].EffectiveDeltaGKJ)
	}
	if !results[len(results)-1].Feasible {
		t.Fatalf("expected highest i0 (%g) to be feasible (eta=%g, dG=%g)",
			results[len(results)-1].Params.ExchangeCurrent, results[len(results)-1].OverpotentialV, results[len(results)-1].EffectiveDeltaGKJ)
	}
	if !(results[len(results)-1].H2ElectronFraction > results[0].H2ElectronFraction) {
		t.Fatalf("expected active HydA to route more electrons to H2 than apo-HydA")
	}
}

func TestHydrogenaseNernstShiftMonotonicity(t *testing.T) {
	pressures := []float64{1.0, 1e-2, 1e-4, 1e-6}
	var prev HydrogenaseResult
	for i, pH2 := range pressures {
		res, err := EvaluateHydrogenaseCoupling(HydrogenaseParams{
			Name:            "nernst_sweep",
			ExchangeCurrent: 1e-1,
			TargetCurrent:   1e-2,
			Alpha:           0.5,
			TempK:           298.15,
			PH2:             pH2,
			PH2Ref:          1.0,
		})
		if err != nil {
			t.Fatalf("pH2=%g: %v", pH2, err)
		}
		wantNernst := (electrochem.GasConstant * 298.15 / (2.0 * electrochem.Faraday)) * math.Log(pH2)
		if d := math.Abs(res.NernstShiftV - wantNernst); d > 1e-15 {
			t.Fatalf("pH2=%g: NernstShiftV=%g, want %g", pH2, res.NernstShiftV, wantNernst)
		}
		if i > 0 {
			// Lower pH2 -> more negative (favorable) Nernst shift and higher H2 fraction.
			if !(res.NernstShiftV < prev.NernstShiftV) {
				t.Fatalf("Nernst shift not decreasing with lower pH2: %g (%g) vs %g (%g)",
					pH2, res.NernstShiftV, pressures[i-1], prev.NernstShiftV)
			}
			if !(res.DeltaGShiftKJ < prev.DeltaGShiftKJ) {
				t.Fatalf("dG shift not decreasing with lower pH2: %g vs %g", res.DeltaGShiftKJ, prev.DeltaGShiftKJ)
			}
			if !(res.H2ElectronFraction > prev.H2ElectronFraction) {
				t.Fatalf("H2 fraction not increasing with lower pH2: %g vs %g", res.H2ElectronFraction, prev.H2ElectronFraction)
			}
		}
		prev = res
	}
}

func TestHydrogenaseValidationAndZeroTarget(t *testing.T) {
	base := HydrogenaseParams{
		Name:            "valid",
		ExchangeCurrent: 1e-3,
		TargetCurrent:   0,
		Alpha:           0.5,
		TempK:           298.15,
		PH2:             1.0,
		PH2Ref:          1.0,
	}
	res, err := EvaluateHydrogenaseCoupling(base)
	if err != nil {
		t.Fatalf("zero target failed: %v", err)
	}
	if res.OverpotentialV != 0 || res.AchievedCurrent != 0 || res.MolarFlux != 0 || res.NernstShiftV != 0 {
		t.Fatalf("unexpected equilibrium result: %+v", res)
	}

	// Negative target current gives negative overpotential and negative flux.
	neg := base
	neg.TargetCurrent = -1e-3
	negRes, err := EvaluateHydrogenaseCoupling(neg)
	if err != nil {
		t.Fatalf("negative target failed: %v", err)
	}
	if !(negRes.OverpotentialV < 0 && negRes.MolarFlux < 0) {
		t.Fatalf("expected negative eta and flux, got eta=%g flux=%g", negRes.OverpotentialV, negRes.MolarFlux)
	}

	badCases := []struct {
		name   string
		mutate func(*HydrogenaseParams)
	}{
		{"zero_i0", func(p *HydrogenaseParams) { p.ExchangeCurrent = 0 }},
		{"nan_i0", func(p *HydrogenaseParams) { p.ExchangeCurrent = math.NaN() }},
		{"inf_i0", func(p *HydrogenaseParams) { p.ExchangeCurrent = math.Inf(1) }},
		{"nan_target", func(p *HydrogenaseParams) { p.TargetCurrent = math.NaN() }},
		{"alpha_zero", func(p *HydrogenaseParams) { p.Alpha = 0 }},
		{"alpha_one", func(p *HydrogenaseParams) { p.Alpha = 1 }},
		{"zero_temp", func(p *HydrogenaseParams) { p.TempK = 0 }},
		{"nan_temp", func(p *HydrogenaseParams) { p.TempK = math.NaN() }},
		{"zero_ph2", func(p *HydrogenaseParams) { p.PH2 = 0 }},
		{"nan_ph2", func(p *HydrogenaseParams) { p.PH2 = math.NaN() }},
		{"neg_ph2ref", func(p *HydrogenaseParams) { p.PH2Ref = -1 }},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			p := base
			p.Name = tc.name
			tc.mutate(&p)
			if _, err := EvaluateHydrogenaseCoupling(p); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}
}

func TestAnalyzeBindingCleft(t *testing.T) {
	// Symmetric inner shell at radius 6 A plus two distant residues outside 12 A.
	chain := &viaalign.Chain{
		Name:    "hydA_test",
		ChainID: "A",
		Residues: []viaalign.Residue{
			{Name: "ASP", Code: 'D', AuthID: 1, CA: viaalign.Vec3{X: 0, Y: 0, Z: 0}},   // deepest-buried anchor
			{Name: "GLU", Code: 'E', AuthID: 2, CA: viaalign.Vec3{X: 6, Y: 0, Z: 0}},   // d = 6
			{Name: "LYS", Code: 'K', AuthID: 3, CA: viaalign.Vec3{X: -6, Y: 0, Z: 0}},  // d = 6
			{Name: "ARG", Code: 'R', AuthID: 4, CA: viaalign.Vec3{X: 0, Y: 6, Z: 0}},   // d = 6
			{Name: "HIS", Code: 'H', AuthID: 5, CA: viaalign.Vec3{X: 0, Y: -6, Z: 0}},  // d = 6
			{Name: "ARG", Code: 'R', AuthID: 6, CA: viaalign.Vec3{X: 0, Y: 0, Z: 20}},  // d = 20 (>12, excluded from RMS)
			{Name: "ALA", Code: 'A', AuthID: 7, CA: viaalign.Vec3{X: 0, Y: 0, Z: -20}}, // d = 20 (>12, excluded from RMS)
		},
	}

	rep, err := AnalyzeBindingCleft(chain)
	if err != nil {
		t.Fatalf("AnalyzeBindingCleft: %v", err)
	}
	if rep.ChainName != "hydA_test" || rep.NumResidues != 7 {
		t.Fatalf("unexpected header: %+v", rep)
	}
	// 5 atoms within 12 A: distances {0, 6, 6, 6, 6} -> RMS = sqrt(4*36/5)
	wantRMS := math.Sqrt(4.0 * 36.0 / 5.0)
	if d := math.Abs(rep.PocketRadiusA - wantRMS); d > 1e-12 {
		t.Fatalf("PocketRadiusA = %g, want %g", rep.PocketRadiusA, wantRMS)
	}
	if rep.AcidicCount != 2 || rep.BasicCount != 3 || rep.HistidineCount != 1 {
		t.Fatalf("unexpected counts: acidic=%d basic=%d hist=%d", rep.AcidicCount, rep.BasicCount, rep.HistidineCount)
	}
	if rep.NetChargeEstimate != 1 {
		t.Fatalf("NetChargeEstimate = %d, want 1", rep.NetChargeEstimate)
	}

	// Single-residue chain yields 0 pocket radius.
	single, err := AnalyzeBindingCleft(&viaalign.Chain{
		Name:     "single",
		Residues: []viaalign.Residue{{Name: "GLY", Code: 'G', AuthID: 1, CA: viaalign.Vec3{X: 1, Y: 2, Z: 3}}},
	})
	if err != nil {
		t.Fatalf("single residue: %v", err)
	}
	if single.PocketRadiusA != 0 {
		t.Fatalf("single PocketRadiusA = %g, want 0", single.PocketRadiusA)
	}

	// Validation errors.
	if _, err := AnalyzeBindingCleft(nil); err == nil {
		t.Fatalf("expected error for nil chain")
	}
	if _, err := AnalyzeBindingCleft(&viaalign.Chain{Name: "empty"}); err == nil {
		t.Fatalf("expected error for empty chain")
	}
	if _, err := AnalyzeBindingCleft(&viaalign.Chain{
		Name:     "nan",
		Residues: []viaalign.Residue{{Name: "ALA", Code: 'A', AuthID: 1, CA: viaalign.Vec3{X: math.NaN()}}},
	}); err == nil {
		t.Fatalf("expected error for NaN CA coordinate")
	}
}

func TestAnalyzeBindingCleftAtResidues(t *testing.T) {
	chain := &viaalign.Chain{Name: "target", Residues: []viaalign.Residue{
		{Name: "ASP", Code: 'D', AuthID: 1, CA: viaalign.Vec3{X: 0}},
		{Name: "LYS", Code: 'K', AuthID: 2, CA: viaalign.Vec3{X: 2}},
		{Name: "HIS", Code: 'H', AuthID: 3, CA: viaalign.Vec3{X: 30}},
	}}
	targeted, err := AnalyzeBindingCleftAtResidues(chain, []int{1}, 5)
	if err != nil {
		t.Fatal(err)
	}
	if targeted.NumResidues != 2 || targeted.AcidicCount != 1 || targeted.BasicCount != 1 || targeted.HistidineCount != 0 {
		t.Fatalf("unexpected targeted report: %+v", targeted)
	}
	fallback, err := AnalyzeBindingCleftAtResidues(chain, nil, 5)
	if err != nil {
		t.Fatal(err)
	}

	ordinary, err := AnalyzeBindingCleft(chain)
	if err != nil {
		t.Fatal(err)
	}
	if fallback != ordinary {
		t.Fatalf("empty anchors did not delegate: %+v != %+v", fallback, ordinary)
	}
	if _, err := AnalyzeBindingCleftAtResidues(chain, []int{99}, 5); err == nil {
		t.Fatal("expected unmatched anchor error")
	}
}

func TestSimulateSyntrophicEnvSweep(t *testing.T) {
	points, err := SimulateSyntrophicEnvSweep([]float64{6, 7, 8}, []float64{298.15}, 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	if len(points) != 3 || !(points[2].EffectiveDeltaGKJ < points[1].EffectiveDeltaGKJ && points[1].EffectiveDeltaGKJ < points[0].EffectiveDeltaGKJ) {
		t.Fatalf("unexpected pH sweep: %+v", points)
	}
	defaults, err := DefaultSyntrophicEnvSweep()
	if err != nil || len(defaults) != 9 {
		t.Fatalf("default sweep: got %d points, err=%v", len(defaults), err)
	}
	bad := []struct {
		phs, temps []float64
		pressure   float64
	}{
		{nil, []float64{300}, 1}, {[]float64{math.NaN()}, []float64{300}, 1}, {[]float64{7}, nil, 1}, {[]float64{7}, []float64{0}, 1}, {[]float64{7}, []float64{math.Inf(1)}, 1}, {[]float64{7}, []float64{300}, 0}, {[]float64{7}, []float64{300}, math.NaN()},
	}
	for _, tc := range bad {
		if _, err := SimulateSyntrophicEnvSweep(tc.phs, tc.temps, tc.pressure); err == nil {
			t.Fatalf("expected invalid input error for %+v", tc)
		}
	}
}

func TestSimulateSyntrophicButyrateShift(t *testing.T) {
	pts, err := SimulateSyntrophicButyrateShift()
	if err != nil {
		t.Fatalf("SimulateSyntrophicButyrateShift: %v", err)
	}
	if len(pts) != 7 {
		t.Fatalf("got %d points, want 7", len(pts))
	}
	if pts[0].PH2 != 1e-1 || pts[len(pts)-1].PH2 != 1e-7 {
		t.Fatalf("unexpected pH2 range: first=%g last=%g", pts[0].PH2, pts[len(pts)-1].PH2)
	}
	for i, pt := range pts {
		if d := math.Abs((pt.H2ElectronFraction + pt.ButyrateElectronFraction) - 1.0); d > 1e-12 {
			t.Fatalf("point %d electron balance = %g, want 1", i, pt.H2ElectronFraction+pt.ButyrateElectronFraction)
		}
		if i > 0 {
			prev := pts[i-1]
			if !(pt.PH2 < prev.PH2) {
				t.Fatalf("pH2 not decreasing: %g vs %g", pt.PH2, prev.PH2)
			}
			if !(pt.NernstShiftV < prev.NernstShiftV) {
				t.Fatalf("NernstShiftV not decreasing: %g vs %g", pt.NernstShiftV, prev.NernstShiftV)
			}
			if !(pt.EffectiveDeltaGKJ < prev.EffectiveDeltaGKJ) {
				t.Fatalf("EffectiveDeltaGKJ not decreasing: %g vs %g", pt.EffectiveDeltaGKJ, prev.EffectiveDeltaGKJ)
			}
			if !(pt.H2ElectronFraction > prev.H2ElectronFraction) {
				t.Fatalf("H2ElectronFraction not increasing: %g vs %g", pt.H2ElectronFraction, prev.H2ElectronFraction)
			}
			if !(pt.ButyrateElectronFraction < prev.ButyrateElectronFraction) {
				t.Fatalf("ButyrateElectronFraction not decreasing: %g vs %g", pt.ButyrateElectronFraction, prev.ButyrateElectronFraction)
			}
		}
	}
	if !(pts[0].EffectiveDeltaGKJ > 0) {
		t.Fatalf("expected pH2=1e-1 to be endergonic, got dG=%g", pts[0].EffectiveDeltaGKJ)
	}
	if !(pts[len(pts)-1].EffectiveDeltaGKJ < 0) {
		t.Fatalf("expected pH2=1e-7 to be exergonic, got dG=%g", pts[len(pts)-1].EffectiveDeltaGKJ)
	}
}
