package conjectures

import (
	"math"
	"testing"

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
		{"nan_target", func(p *HydrogenaseParams) { p.TargetCurrent = math.NaN() }},
		{"alpha_zero", func(p *HydrogenaseParams) { p.Alpha = 0 }},
		{"alpha_one", func(p *HydrogenaseParams) { p.Alpha = 1 }},
		{"zero_temp", func(p *HydrogenaseParams) { p.TempK = 0 }},
		{"zero_ph2", func(p *HydrogenaseParams) { p.PH2 = 0 }},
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
