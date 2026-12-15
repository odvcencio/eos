package water

import (
	"math"
	"testing"
)

func membraneDonnanForTest(t *testing.T, cBulk, x float64) DonnanState {
	t.Helper()
	state, err := SolveDonnanEquilibrium(cBulk, x)
	if err != nil {
		t.Fatalf("SolveDonnanEquilibrium(%g, %g): %v", cBulk, x, err)
	}
	return state
}

func membraneRejectionForTest(t *testing.T, cFeed, x, jw, peclet float64) (float64, float64) {
	t.Helper()
	cPermeate, rejection, err := MembraneSaltRejection(cFeed, x, jw, peclet)
	if err != nil {
		t.Fatalf("MembraneSaltRejection(%g, %g, %g, %g): %v", cFeed, x, jw, peclet, err)
	}
	return cPermeate, rejection
}

// membraneRejectionAnalyticDerivForTest returns dR/dX for the model in
// MembraneSaltRejection. With S=cPos+cNeg, the Donnan factor 2*cFeed/S has
// derivative -factor*X/S^2, sigma=1-passage*factor, and for
// R=sigma*(1-e)/(1-sigma*e) one has dR/dsigma=(1-e)/(1-sigma*e)^2.
func membraneRejectionAnalyticDerivForTest(t *testing.T, cFeed, x, jw, peclet float64) float64 {
	t.Helper()
	state := membraneDonnanForTest(t, cFeed, x)
	s := state.CPosMem + state.CNegMem
	factor := 2 * cFeed / s
	if factor > 1 {
		factor = 1
	}
	sigma := 1 - membraneStericPassage*factor
	dSigmaDX := membraneStericPassage * factor * x / (s * s)
	fluxFactor := 0.0
	if jw > 0 {
		fluxFactor = jw / (jw + membraneReferenceFlux)
	}
	peEff := peclet*(1+fluxFactor) + fluxFactor
	oneMinusExp := -math.Expm1(-peEff)
	denom := 1 - sigma*math.Exp(-peEff)
	if denom == 0 {
		t.Fatalf("analytic derivative denominator vanished at X=%g", x)
	}
	return oneMinusExp / (denom * denom) * dSigmaDX
}

func TestDonnanEquilibriumInvariants(t *testing.T) {
	cBulks := []float64{0.001, 0.01, 0.1, 0.5, 1.0, 2.0}
	xs := []float64{-2.0, -0.1, 0, 0.1, 2.0}
	absXs := []float64{0, 0.1, 2.0}
	for _, cBulk := range cBulks {
		for _, signed := range []float64{1, -1} {
			prevExclusion := -1.0
			for _, absX := range absXs {
				x := signed * absX
				state := membraneDonnanForTest(t, cBulk, x)
				if !(state.CPosMem > 0) || !(state.CNegMem > 0) {
					t.Errorf("cBulk=%g X=%g: concentrations must be positive, got %g and %g", cBulk, x, state.CPosMem, state.CNegMem)
				}
				if state.ElectroneutralityErr >= 1e-14 {
					t.Errorf("cBulk=%g X=%g: ElectroneutralityErr=%g, want < 1e-14", cBulk, x, state.ElectroneutralityErr)
				}
				if state.EquilibriumErr >= 1e-14 {
					t.Errorf("cBulk=%g X=%g: EquilibriumErr=%g, want < 1e-14", cBulk, x, state.EquilibriumErr)
				}
				enRes := math.Abs(state.CPosMem - state.CNegMem + x)
				eqRes := math.Abs(state.CPosMem*state.CNegMem - cBulk*cBulk)
				if enRes >= 1e-14 {
					t.Errorf("cBulk=%g X=%g: recomputed electroneutrality residual=%g, want < 1e-14", cBulk, x, enRes)
				}
				if eqRes >= 1e-14 {
					t.Errorf("cBulk=%g X=%g: recomputed equilibrium residual=%g, want < 1e-14", cBulk, x, eqRes)
				}
				wantPot := math.Log(cBulk / state.CPosMem)
				wantPot2 := math.Log(state.CNegMem / cBulk)
				if math.Abs(state.DonnanPotDimless-wantPot) > 1e-12 || math.Abs(state.DonnanPotDimless-wantPot2) > 1e-12 {
					t.Errorf("cBulk=%g X=%g: DonnanPotDimless=%g, want %g (also %g)", cBulk, x, state.DonnanPotDimless, wantPot, wantPot2)
				}
				if x == 0 && state.ExclusionRatio != 0 {
					t.Errorf("cBulk=%g X=0: ExclusionRatio=%g, want 0", cBulk, state.ExclusionRatio)
				}
				if state.ExclusionRatio < 0 || state.ExclusionRatio >= 1 {
					t.Errorf("cBulk=%g X=%g: ExclusionRatio=%g outside [0,1)", cBulk, x, state.ExclusionRatio)
				}
				if !(state.ExclusionRatio > prevExclusion) {
					t.Errorf("cBulk=%g signed=%g: ExclusionRatio not strictly increasing with |X|: prev=%g curr=%g at |X|=%g", cBulk, signed, prevExclusion, state.ExclusionRatio, absX)
				}
				prevExclusion = state.ExclusionRatio
			}
		}
		for _, x := range xs {
			state := membraneDonnanForTest(t, cBulk, x)
			mirror := membraneDonnanForTest(t, cBulk, -x)
			if math.Abs(state.CPosMem-mirror.CNegMem) > 1e-14 || math.Abs(state.CNegMem-mirror.CPosMem) > 1e-14 {
				t.Errorf("cBulk=%g X=%g: mirror symmetry failed: (%g,%g) vs (%g,%g)", cBulk, x, state.CPosMem, state.CNegMem, mirror.CNegMem, mirror.CPosMem)
			}
			if math.Abs(state.DonnanPotDimless+mirror.DonnanPotDimless) > 1e-12 {
				t.Errorf("cBulk=%g X=%g: Donnan potential not odd: %g vs %g", cBulk, x, state.DonnanPotDimless, mirror.DonnanPotDimless)
			}
			if math.Abs(state.ExclusionRatio-mirror.ExclusionRatio) > 1e-14 {
				t.Errorf("cBulk=%g X=%g: ExclusionRatio not even: %g vs %g", cBulk, x, state.ExclusionRatio, mirror.ExclusionRatio)
			}
		}
	}
	invalid := [][2]float64{
		{0, 0.1}, {-1, 0.1}, {math.NaN(), 0.1}, {math.Inf(1), 0.1},
		{0.1, math.NaN()}, {0.1, math.Inf(-1)}, {0, 0},
	}
	for _, in := range invalid {
		if state, err := SolveDonnanEquilibrium(in[0], in[1]); err == nil {
			t.Errorf("SolveDonnanEquilibrium(%g, %g): expected error, got %+v", in[0], in[1], state)
		}
	}
}

func TestMembraneSaltRejectionFD(t *testing.T) {
	cFeed := 0.05
	jw := 2e-6
	peclet := 1.3

	// Rejection increases strictly and symmetrically with |X|.
	absXs := []float64{0, 0.05, 0.1, 0.25, 0.5, 1.0}
	for _, signed := range []float64{1, -1} {
		prevRejection := -1.0
		for _, absX := range absXs {
			x := signed * absX
			cPermeate, rejection := membraneRejectionForTest(t, cFeed, x, jw, peclet)
			if rejection < 0 || rejection >= 1 {
				t.Errorf("X=%g: rejection=%g outside [0,1)", x, rejection)
			}
			if !(cPermeate > 0) || !(cPermeate < cFeed) {
				t.Errorf("X=%g: permeate=%g not in (0,%g)", x, cPermeate, cFeed)
			}
			if diff := math.Abs(cPermeate - cFeed*(1-rejection)); diff > 1e-14 {
				t.Errorf("X=%g: permeate=%g inconsistent with cFeed*(1-R)=%g (diff %g)", x, cPermeate, cFeed*(1-rejection), diff)
			}
			if !(rejection > prevRejection) {
				t.Errorf("signed=%g: rejection not strictly increasing with |X|: prev=%g curr=%g at |X|=%g", signed, prevRejection, rejection, absX)
			}
			prevRejection = rejection
			_, mirrorRejection := membraneRejectionForTest(t, cFeed, -x, jw, peclet)
			if math.Abs(rejection-mirrorRejection) > 1e-14 {
				t.Errorf("rejection not even in X: X=%g gives %g vs %g", x, rejection, mirrorRejection)
			}
		}
	}

	// Rejection increases with water flux and with Peclet individually.
	prev := -1.0
	for _, jwVal := range []float64{0, 1e-6, 1e-5, 1e-4} {
		_, rejection := membraneRejectionForTest(t, cFeed, 0.25, jwVal, 0.7)
		if !(rejection > prev) {
			t.Errorf("rejection not strictly increasing with jw: prev=%g curr=%g at jw=%g", prev, rejection, jwVal)
		}
		prev = rejection
	}
	prev = -1.0
	for _, peVal := range []float64{0, 0.5, 1.0, 2.0} {
		_, rejection := membraneRejectionForTest(t, cFeed, 0.25, 1e-6, peVal)
		if !(rejection > prev) {
			t.Errorf("rejection not strictly increasing with peclet: prev=%g curr=%g at peclet=%g", prev, rejection, peVal)
		}
		prev = rejection
	}

	// No convection and no Peclet: diffusive limit gives zero rejection.
	if cPermeate, rejection := membraneRejectionForTest(t, cFeed, 0.5, 0, 0); rejection != 0 || cPermeate != cFeed {
		t.Errorf("jw=peclet=0: got permeate=%g rejection=%g, want %g and 0", cPermeate, rejection, cFeed)
	}

	// Centered FD (Richardson-extrapolated from steps h and h/2, removing
	// the O(h^2) error) matches the analytic dR/dX to < 1e-9, including
	// at X=0 where the smooth even model has zero derivative.
	const h = 1e-3
	for _, x := range []float64{0, 0.05, 0.35, -0.35, 1.0, -1.0} {
		_, rPlus := membraneRejectionForTest(t, cFeed, x+h, jw, peclet)
		_, rMinus := membraneRejectionForTest(t, cFeed, x-h, jw, peclet)
		_, rPlusHalf := membraneRejectionForTest(t, cFeed, x+h/2, jw, peclet)
		_, rMinusHalf := membraneRejectionForTest(t, cFeed, x-h/2, jw, peclet)
		fdH := (rPlus - rMinus) / (2 * h)
		fdHalf := (rPlusHalf - rMinusHalf) / h
		richardson := (4*fdHalf - fdH) / 3
		analytic := membraneRejectionAnalyticDerivForTest(t, cFeed, x, jw, peclet)
		if diff := math.Abs(richardson - analytic); diff >= 1e-9 {
			t.Errorf("X=%g: Richardson centered FD=%g analytic=%g diff=%g, want < 1e-9 (fdH=%g fdH2=%g)", x, richardson, analytic, diff, fdH, fdHalf)
		}
	}

	invalid := []struct{ cFeed, x, jw, peclet float64 }{
		{0, 0.1, 1e-6, 1},
		{-0.1, 0.1, 1e-6, 1},
		{math.NaN(), 0.1, 1e-6, 1},
		{0.1, math.NaN(), 1e-6, 1},
		{0.1, 0.1, math.NaN(), 1},
		{0.1, 0.1, 1e-6, math.NaN()},
		{0.1, math.Inf(1), 1e-6, 1},
		{0.1, 0.1, -1e-6, 1},
		{0.1, 0.1, 1e-6, -1},
		{0.1, 0.1, math.Inf(1), 1},
	}
	for _, in := range invalid {
		if cPermeate, rejection, err := MembraneSaltRejection(in.cFeed, in.x, in.jw, in.peclet); err == nil {
			t.Errorf("MembraneSaltRejection(%g, %g, %g, %g): expected error, got permeate=%g rejection=%g", in.cFeed, in.x, in.jw, in.peclet, cPermeate, rejection)
		}
	}
}
