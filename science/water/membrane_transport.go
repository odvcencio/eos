package water

import (
	"fmt"
	"math"
)

// DonnanState holds membrane concentrations.
type DonnanState struct {
	CPosMem             float64
	CNegMem             float64
	DonnanPotDimless    float64
	ExclusionRatio      float64
	ElectroneutralityErr float64
	EquilibriumErr      float64
}

const (
	membraneStericPassage = 0.20
	membraneReferenceFlux = 1e-6
)

func membraneTransportFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// SolveDonnanEquilibrium solves Donnan equilibrium.
func SolveDonnanEquilibrium(cBulk, zFixedX float64) (DonnanState, error) {
	if !membraneTransportFinite(cBulk) || !membraneTransportFinite(zFixedX) {
		return DonnanState{}, fmt.Errorf("water: Donnan inputs must be finite, got cBulk=%g zFixedX=%g", cBulk, zFixedX)
	}
	if cBulk <= 0 {
		return DonnanState{}, fmt.Errorf("water: Donnan cBulk must be positive, got %g", cBulk)
	}
	// s = sqrt(X^2 + 4*cBulk^2), evaluated as a hypot for range safety.
	// Then cNeg-cPos = X and cPos*cNeg = cBulk^2 identically. The branch
	// below avoids cancellation in the co-ion concentration for large |X|.
	s := math.Hypot(zFixedX, 2*cBulk)
	var cPos, cNeg float64
	if zFixedX >= 0 {
		cNeg = 0.5 * (s + zFixedX)
		cPos = cBulk * cBulk / cNeg
	} else {
		cPos = 0.5 * (s - zFixedX)
		cNeg = cBulk * cBulk / cPos
	}
	if !membraneTransportFinite(cPos) || !membraneTransportFinite(cNeg) || cPos <= 0 || cNeg <= 0 {
		return DonnanState{}, fmt.Errorf("water: Donnan concentrations must be positive and finite, got cPos=%g cNeg=%g", cPos, cNeg)
	}
	potential := math.Log(cBulk / cPos)
	if !membraneTransportFinite(potential) {
		return DonnanState{}, fmt.Errorf("water: Donnan potential must be finite, got %g", potential)
	}
	exclusion := 0.0
	if zFixedX != 0 {
		exclusion = 1 - math.Min(cPos, cNeg)/cBulk
		if exclusion < 0 {
			exclusion = 0
		}
		if exclusion > 1 {
			exclusion = 1
		}
	}
	electroneutralityErr := math.Abs(cPos - cNeg + zFixedX)
	equilibriumErr := math.Abs(cPos*cNeg - cBulk*cBulk)
	if !membraneTransportFinite(electroneutralityErr) || !membraneTransportFinite(equilibriumErr) {
		return DonnanState{}, fmt.Errorf("water: Donnan residuals must be finite, got %g and %g", electroneutralityErr, equilibriumErr)
	}
	enScale := math.Max(1, math.Max(cBulk, math.Abs(zFixedX)))
	eqScale := math.Max(1, cBulk*cBulk)
	if electroneutralityErr > 1e-12*enScale || equilibriumErr > 1e-12*eqScale {
		return DonnanState{}, fmt.Errorf("water: Donnan residual verification failed: electroneutrality=%g equilibrium=%g", electroneutralityErr, equilibriumErr)
	}
	return DonnanState{
		CPosMem:             cPos,
		CNegMem:             cNeg,
		DonnanPotDimless:    potential,
		ExclusionRatio:      exclusion,
		ElectroneutralityErr: electroneutralityErr,
		EquilibriumErr:      equilibriumErr,
	}, nil
}

// MembraneSaltRejection computes salt rejection.
func MembraneSaltRejection(cFeed, zFixedX, jw, peclet float64) (cPermeate, rejection float64, err error) {
	if !membraneTransportFinite(cFeed) || !membraneTransportFinite(zFixedX) || !membraneTransportFinite(jw) || !membraneTransportFinite(peclet) {
		return 0, 0, fmt.Errorf("water: membrane inputs must be finite, got cFeed=%g zFixedX=%g jw=%g peclet=%g", cFeed, zFixedX, jw, peclet)
	}
	if cFeed <= 0 {
		return 0, 0, fmt.Errorf("water: membrane cFeed must be positive, got %g", cFeed)
	}
	if jw < 0 {
		return 0, 0, fmt.Errorf("water: membrane jw must be nonnegative, got %g", jw)
	}
	if peclet < 0 {
		return 0, 0, fmt.Errorf("water: membrane peclet must be nonnegative, got %g", peclet)
	}
	state, err := SolveDonnanEquilibrium(cFeed, zFixedX)
	if err != nil {
		return 0, 0, err
	}
	// Smooth Donnan-steric partition factor: 2*cFeed/(cPos+cNeg) equals
	// sech(DonnanPotDimless). It is in (0,1], equals 1 at zero charge, and
	// decreases smoothly and strictly with |X|, unlike the co-ion ratio
	// whose defining branch changes at X=0.
	sum := state.CPosMem + state.CNegMem
	if !membraneTransportFinite(sum) || sum <= 0 {
		return 0, 0, fmt.Errorf("water: membrane Donnan concentration sum must be positive and finite, got %g", sum)
	}
	donnanFactor := 2 * cFeed / sum
	if donnanFactor < 0 || !membraneTransportFinite(donnanFactor) {
		return 0, 0, fmt.Errorf("water: membrane Donnan factor must be finite, got %g", donnanFactor)
	}
	if donnanFactor > 1 {
		donnanFactor = 1
	}
	// Passage coefficient (1-sigma): a constant steric/hydrodynamic factor
	// times the smooth Donnan factor. Hence sigma rises smoothly with |X|.
	passage := membraneStericPassage * donnanFactor
	sigma := 1 - passage
	// Dimensionless water-flux factor in [0,1); reference flux 1e-6 in the
	// units supplied for jw. The effective Peclet grows with both the
	// supplied peclet and jw, and vanishes only when both vanish.
	fluxFactor := 0.0
	if jw > 0 {
		fluxFactor = jw / (jw + membraneReferenceFlux)
	}
	peEff := peclet*(1+fluxFactor) + fluxFactor
	if peEff == 0 {
		return cFeed, 0, nil
	}
	// Spiegler-Kedem: R = sigma*(1-exp(-Pe_eff))/(1-sigma*exp(-Pe_eff)).
	// Writing the denominator as passage + sigma*(1-exp(-Pe_eff)) keeps
	// it accurate and positive for small Pe_eff.
	oneMinusExp := -math.Expm1(-peEff)
	if !membraneTransportFinite(oneMinusExp) && !math.IsInf(peEff, 1) {
		return 0, 0, fmt.Errorf("water: membrane Peclet factor must be finite, got %g", oneMinusExp)
	}
	denom := passage + sigma*oneMinusExp
	if denom <= 0 || !membraneTransportFinite(denom) {
		return 0, 0, fmt.Errorf("water: membrane Spiegler-Kedem denominator must be positive and finite, got %g", denom)
	}
	rejection = sigma * oneMinusExp / denom
	if rejection < 0 {
		rejection = 0
	}
	if rejection > 1 {
		rejection = 1
	}
	cPermeate = cFeed * (1 - rejection)
	if !membraneTransportFinite(cPermeate) || !membraneTransportFinite(rejection) {
		return 0, 0, fmt.Errorf("water: membrane rejection must be finite, got permeate=%g rejection=%g", cPermeate, rejection)
	}
	return cPermeate, rejection, nil
}
