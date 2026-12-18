package conjectures

import (
	"math"
	"testing"
)

func TestSweepOraiPoreRegimes(t *testing.T) {
	results, err := SweepOraiPoreRegimes()
	if err != nil {
		t.Fatalf("SweepOraiPoreRegimes: %v", err)
	}
	if len(results) != 3 {
		t.Fatalf("got %d regimes, want 3", len(results))
	}
	acidic, neutral, inverted := results[0], results[1], results[2]

	// Prevalence sanity for PF07856 acidic vs neutral split and inverted topology.
	if d := math.Abs((acidic.Params.Prevalence + neutral.Params.Prevalence) - 1.0); d > 1e-12 {
		t.Fatalf("acidic+neutral prevalence = %g, want 1.0", acidic.Params.Prevalence+neutral.Params.Prevalence)
	}
	if inverted.Params.Prevalence != 0.86 {
		t.Fatalf("inverted prevalence = %g, want 0.86", inverted.Params.Prevalence)
	}

	// Residuals must converge tightly across all regimes.
	for _, r := range results {
		if !(r.ResidualNorm < 1e-12) {
			t.Fatalf("%s: residual norm %g, want < 1e-12", r.Params.Name, r.ResidualNorm)
		}
	}

	// Canonical acidic Glu106 pore: elevated electrostatic objective, positive
	// sensitivity dJ/dAmp, negative Donnan potential, and cation enrichment.
	if !(acidic.Objective > neutral.Objective) {
		t.Fatalf("acidic J (%g) should exceed neutral J (%g)", acidic.Objective, neutral.Objective)
	}
	if !(acidic.AdjointGrad > 0) {
		t.Fatalf("acidic dJ/dAmp = %g, want > 0", acidic.AdjointGrad)
	}
	if !(acidic.Donnan.DonnanPotDimless < 0) {
		t.Fatalf("acidic Donnan potential = %g, want < 0", acidic.Donnan.DonnanPotDimless)
	}
	if !(acidic.PartitionRatio > 1.0) {
		t.Fatalf("acidic partition ratio = %g, want > 1", acidic.PartitionRatio)
	}

	// Neutral bacterial majority: J = 1, dJ/dAmp = 0, flat Donnan state.
	if d := math.Abs(neutral.Objective - 1.0); d > 1e-12 {
		t.Fatalf("neutral J = %g, want 1.0", neutral.Objective)
	}
	if d := math.Abs(neutral.AdjointGrad); d > 1e-12 {
		t.Fatalf("neutral dJ/dAmp = %g, want 0.0", neutral.AdjointGrad)
	}
	if d := math.Abs(neutral.PartitionRatio - 1.0); d > 1e-12 {
		t.Fatalf("neutral partition ratio = %g, want 1.0", neutral.PartitionRatio)
	}
	if d := math.Abs(neutral.Donnan.DonnanPotDimless); d > 1e-12 {
		t.Fatalf("neutral Donnan potential = %g, want 0.0", neutral.Donnan.DonnanPotDimless)
	}
	if neutral.Donnan.ExclusionRatio != 0 {
		t.Fatalf("neutral exclusion ratio = %g, want 0.0", neutral.Donnan.ExclusionRatio)
	}

	// Orientation-inversion symmetry: under Inverted=true (Amp -> -Amp, Z -> -Z),
	// J is even, dJ/dAmp is odd, Donnan potential is odd, exclusion is even,
	// and partition ratio inverts (ratio_inv = 1 / ratio_canon).
	if d := math.Abs(inverted.Objective - acidic.Objective); d > 1e-11 {
		t.Fatalf("inversion J symmetry broken: inverted=%g acidic=%g diff=%g", inverted.Objective, acidic.Objective, d)
	}
	if d := math.Abs(inverted.AdjointGrad + acidic.AdjointGrad); d > 1e-11 {
		t.Fatalf("inversion dJ/dAmp antisymmetry broken: inverted=%g acidic=%g sum=%g", inverted.AdjointGrad, acidic.AdjointGrad, d)
	}
	if d := math.Abs(inverted.Donnan.DonnanPotDimless + acidic.Donnan.DonnanPotDimless); d > 1e-12 {
		t.Fatalf("inversion Donnan potential antisymmetry broken: inverted=%g acidic=%g", inverted.Donnan.DonnanPotDimless, acidic.Donnan.DonnanPotDimless)
	}
	if d := math.Abs(inverted.Donnan.ExclusionRatio - acidic.Donnan.ExclusionRatio); d > 1e-12 {
		t.Fatalf("inversion exclusion symmetry broken: inverted=%g acidic=%g", inverted.Donnan.ExclusionRatio, acidic.Donnan.ExclusionRatio)
	}
	if d := math.Abs(inverted.PartitionRatio*acidic.PartitionRatio - 1.0); d > 1e-11 {
		t.Fatalf("inversion partition ratio reciprocity broken: product=%g, want 1.0", inverted.PartitionRatio*acidic.PartitionRatio)
	}
	if d := math.Abs(inverted.Donnan.CPosMem - acidic.Donnan.CNegMem); d > 1e-12 {
		t.Fatalf("inversion ion swap broken: inv CPos=%g acid CNeg=%g", inverted.Donnan.CPosMem, acidic.Donnan.CNegMem)
	}
	if !(inverted.PartitionRatio < 1.0) {
		t.Fatalf("inverted partition ratio = %g, want < 1", inverted.PartitionRatio)
	}
}

func TestEvaluateOraiPoreValidation(t *testing.T) {
	base := OraiPoreParams{
		Name:       "valid",
		N:          64,
		Length:     1.0,
		Lambda:     0.25,
		ChargeAmp:  1.0,
		CBulk:      0.1,
		ZFixedX:    -0.5,
		Prevalence: 0.5,
	}
	badCases := []struct {
		name   string
		mutate func(*OraiPoreParams)
	}{
		{"nan_amp", func(p *OraiPoreParams) { p.ChargeAmp = math.NaN() }},
		{"inf_z", func(p *OraiPoreParams) { p.ZFixedX = math.Inf(1) }},
		{"prevalence_gt_1", func(p *OraiPoreParams) { p.Prevalence = 1.1 }},
		{"prevalence_lt_0", func(p *OraiPoreParams) { p.Prevalence = -0.1 }},
		{"zero_cbulk", func(p *OraiPoreParams) { p.CBulk = 0 }},
		{"zero_n", func(p *OraiPoreParams) { p.N = 0 }},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			p := base
			p.Name = tc.name
			tc.mutate(&p)
			if _, err := EvaluateOraiPore(p); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}
}
