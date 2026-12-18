package conjectures

import (
	"fmt"
	"math"

	"m31labs.dev/eos/science/water"
)

// OraiPoreParams defines a 1D Poisson-Boltzmann and Donnan equilibrium model
// for bacterial Orai calcium channel homologs (PF07856, Conjecture #208).
type OraiPoreParams struct {
	Name       string
	N          int
	Length     float64
	Lambda     float64
	ChargeAmp  float64
	CBulk      float64
	ZFixedX    float64
	Inverted   bool
	Prevalence float64
}

// OraiPoreResult holds the electrostatic and Donnan observables for one
// Orai pore regime.
type OraiPoreResult struct {
	Params           OraiPoreParams
	EffectiveAmp     float64
	EffectiveZFixedX float64
	Objective        float64
	AdjointGrad      float64
	ResidualNorm     float64
	Donnan           water.DonnanState
	PartitionRatio   float64
}

func finite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// EvaluateOraiPore solves the 1D Poisson-Boltzmann adjoint problem and Donnan
// equilibrium for the given pore regime. When p.Inverted is true, both the
// pore charge amplitude and fixed charge density are negated to represent an
// inverted membrane orientation.
func EvaluateOraiPore(p OraiPoreParams) (OraiPoreResult, error) {
	if !finite(p.ChargeAmp) || !finite(p.ZFixedX) || !finite(p.CBulk) || !finite(p.Length) || !finite(p.Lambda) {
		return OraiPoreResult{}, fmt.Errorf("conjectures: non-finite parameter in %q", p.Name)
	}
	if !finite(p.Prevalence) || p.Prevalence < 0 || p.Prevalence > 1 {
		return OraiPoreResult{}, fmt.Errorf("conjectures: prevalence must be in [0, 1], got %g", p.Prevalence)
	}
	effAmp := p.ChargeAmp
	effZ := p.ZFixedX
	if p.Inverted {
		effAmp = -effAmp
		effZ = -effZ
	}
	obj, grad, resNorm, err := water.SolvePB1DAdjoint(p.N, p.Length, p.Lambda, effAmp)
	if err != nil {
		return OraiPoreResult{}, fmt.Errorf("conjectures: SolvePB1DAdjoint(%s): %w", p.Name, err)
	}
	donnan, err := water.SolveDonnanEquilibrium(p.CBulk, effZ)
	if err != nil {
		return OraiPoreResult{}, fmt.Errorf("conjectures: SolveDonnanEquilibrium(%s): %w", p.Name, err)
	}
	ratio := donnan.CPosMem / donnan.CNegMem
	if !finite(ratio) || ratio <= 0 {
		return OraiPoreResult{}, fmt.Errorf("conjectures: invalid partition ratio %g in %q", ratio, p.Name)
	}
	return OraiPoreResult{
		Params:           p,
		EffectiveAmp:     effAmp,
		EffectiveZFixedX: effZ,
		Objective:        obj,
		AdjointGrad:      grad,
		ResidualNorm:     resNorm,
		Donnan:           donnan,
		PartitionRatio:   ratio,
	}, nil
}

// SweepOraiPoreRegimes evaluates the three canonical PF07856 regimes for
// Conjecture #208:
//  1. canonical_acidic_glu106 (4.2% acidic minority with strong negative fixed charge)
//  2. neutral_bacterial_majority (95.8% lacking acidic Glu106)
//  3. inverted_positive_inside (86% positive-inside inverted bacterial topology)
func SweepOraiPoreRegimes() ([]OraiPoreResult, error) {
	const (
		n      = 64
		length = 1.0
		lambda = 0.25
		cBulk  = 0.10
		amp    = 1.0
		zAcid  = -0.50
	)
	regimes := []OraiPoreParams{
		{
			Name:       "canonical_acidic_glu106",
			N:          n,
			Length:     length,
			Lambda:     lambda,
			ChargeAmp:  amp,
			CBulk:      cBulk,
			ZFixedX:    zAcid,
			Inverted:   false,
			Prevalence: 0.042,
		},
		{
			Name:       "neutral_bacterial_majority",
			N:          n,
			Length:     length,
			Lambda:     lambda,
			ChargeAmp:  0.0,
			CBulk:      cBulk,
			ZFixedX:    0.0,
			Inverted:   false,
			Prevalence: 0.958,
		},
		{
			Name:       "inverted_positive_inside",
			N:          n,
			Length:     length,
			Lambda:     lambda,
			ChargeAmp:  amp,
			CBulk:      cBulk,
			ZFixedX:    zAcid,
			Inverted:   true,
			Prevalence: 0.86,
		},
	}
	out := make([]OraiPoreResult, 0, len(regimes))
	for _, r := range regimes {
		res, err := EvaluateOraiPore(r)
		if err != nil {
			return nil, err
		}
		out = append(out, res)
	}
	return out, nil
}
