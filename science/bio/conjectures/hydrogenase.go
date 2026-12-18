package conjectures

import (
	"fmt"
	"math"

	"m31labs.dev/eos/science/electrochem"
)

const (
	// Standard biochemical free energy change (kJ/mol H2) for syntrophic
	// butyrate oxidation: Butyrate- + 2 H2O -> 2 Acetate- + H+ + 2 H2
	// has dG0' = +48.3 kJ/mol (+24.15 kJ/mol H2 at pH 7, pH2 = 1 bar).
	butyrateOxidationDeltaG0PerH2KJ = 24.15
)

// HydrogenaseParams defines an electrochemical and thermodynamic coupling model
// for bacterial [FeFe]-hydrogenase (HydA) H-cluster cofactor activation and
// syntrophic H2 scavenging across maturase-less HydA+ genomes (Conjecture #13).
type HydrogenaseParams struct {
	Name            string
	ExchangeCurrent float64 // i0 in A/m^2 (increases with di-iron cofactor activation)
	TargetCurrent   float64 // target catalytic current density j in A/m^2
	Alpha           float64 // Butler-Volmer symmetry factor in (0, 1)
	TempK           float64 // temperature in K
	PH2             float64 // local H2 partial pressure (bar)
	PH2Ref          float64 // reference H2 partial pressure (bar)
}

// HydrogenaseResult holds the solved overpotential, molar H2/electron flux,
// Nernst potential shift, and butyrate-vs-H2 electron balance for one HydA state.
type HydrogenaseResult struct {
	Params                   HydrogenaseParams
	OverpotentialV           float64 // solved eta (V) such that ButlerVolmerCurrent == TargetCurrent
	AchievedCurrent          float64 // ButlerVolmerCurrent(i0, eta, alpha, T) in A/m^2
	MolarFlux                float64 // ButlerVolmerMolarFlux(i0, eta, alpha, T) in mol/(m^2*s)
	NernstShiftV             float64 // (R*T / (2*F)) * ln(pH2 / pH2_ref) in V
	DeltaGShiftKJ            float64 // 2*F*NernstShiftV / 1000 in kJ/mol H2
	EffectiveDeltaGKJ        float64 // dG0'/H2 + DeltaGShiftKJ + 2*F*|eta|/1000 in kJ/mol H2
	H2ElectronFraction       float64 // fraction of reducing equivalents routed to H2 [0, 1]
	ButyrateElectronFraction float64 // fraction retained in butyrate fermentation [0, 1]
	Feasible                 bool    // true when EffectiveDeltaGKJ < 0
}

func validateHydrogenaseParams(p HydrogenaseParams) error {
	if !finite(p.ExchangeCurrent) || p.ExchangeCurrent <= 0 {
		return fmt.Errorf("conjectures: exchange current must be finite and > 0 in %q, got %g", p.Name, p.ExchangeCurrent)
	}
	if !finite(p.TargetCurrent) {
		return fmt.Errorf("conjectures: target current must be finite in %q, got %g", p.Name, p.TargetCurrent)
	}
	if !finite(p.Alpha) || p.Alpha <= 0 || p.Alpha >= 1 {
		return fmt.Errorf("conjectures: alpha must lie in (0, 1) in %q, got %g", p.Name, p.Alpha)
	}
	if !finite(p.TempK) || p.TempK <= 0 {
		return fmt.Errorf("conjectures: temperature must be finite and > 0 in %q, got %g", p.Name, p.TempK)
	}
	if !finite(p.PH2) || p.PH2 <= 0 {
		return fmt.Errorf("conjectures: pH2 must be finite and > 0 in %q, got %g", p.Name, p.PH2)
	}
	if !finite(p.PH2Ref) || p.PH2Ref <= 0 {
		return fmt.Errorf("conjectures: pH2Ref must be finite and > 0 in %q, got %g", p.Name, p.PH2Ref)
	}
	return nil
}

func solveOverpotentialBisection(p HydrogenaseParams) (float64, error) {
	if p.TargetCurrent == 0 {
		return 0, nil
	}
	thermalV := (electrochem.GasConstant * p.TempK) / electrochem.Faraday
	maxAlpha := math.Max(p.Alpha, 1.0-p.Alpha)
	etaCap := 600.0 * thermalV / maxAlpha

	var lo, hi float64
	if p.TargetCurrent > 0 {
		lo = 0
		hi = math.Min(0.05, etaCap)
		for {
			jHi, err := electrochem.ButlerVolmerCurrent(p.ExchangeCurrent, hi, p.Alpha, p.TempK)
			if err != nil {
				return 0, err
			}
			if jHi >= p.TargetCurrent {
				break
			}
			if hi >= etaCap {
				return 0, fmt.Errorf("conjectures: target current %g unreachable within overpotential cap %g V", p.TargetCurrent, etaCap)
			}
			hi = math.Min(hi*2.0, etaCap)
		}
	} else {
		hi = 0
		lo = -math.Min(0.05, etaCap)
		for {
			jLo, err := electrochem.ButlerVolmerCurrent(p.ExchangeCurrent, lo, p.Alpha, p.TempK)
			if err != nil {
				return 0, err
			}
			if jLo <= p.TargetCurrent {
				break
			}
			if lo <= -etaCap {
				return 0, fmt.Errorf("conjectures: target current %g unreachable within overpotential cap -%g V", p.TargetCurrent, etaCap)
			}
			lo = math.Max(lo*2.0, -etaCap)
		}
	}

	jTol := 1e-14 * math.Abs(p.TargetCurrent)
	for iter := 0; iter < 200; iter++ {
		mid := 0.5 * (lo + hi)
		jMid, err := electrochem.ButlerVolmerCurrent(p.ExchangeCurrent, mid, p.Alpha, p.TempK)
		if err != nil {
			return 0, err
		}
		if math.Abs(jMid-p.TargetCurrent) <= jTol || math.Abs(hi-lo) <= 1e-14*(1.0+math.Abs(mid)) {
			return mid, nil
		}
		if jMid < p.TargetCurrent {
			lo = mid
		} else {
			hi = mid
		}
	}
	return 0.5 * (lo + hi), nil
}

// EvaluateHydrogenaseCoupling solves the required Butler-Volmer overpotential
// via bisection for p.TargetCurrent, evaluates the Nernst potential shift
// RT/(2F)*ln(pH2/pH2_ref), and computes the resulting reaction feasibility and
// butyrate-vs-H2 electron balance.
func EvaluateHydrogenaseCoupling(p HydrogenaseParams) (HydrogenaseResult, error) {
	if err := validateHydrogenaseParams(p); err != nil {
		return HydrogenaseResult{}, err
	}
	eta, err := solveOverpotentialBisection(p)
	if err != nil {
		return HydrogenaseResult{}, err
	}
	j, err := electrochem.ButlerVolmerCurrent(p.ExchangeCurrent, eta, p.Alpha, p.TempK)
	if err != nil {
		return HydrogenaseResult{}, fmt.Errorf("conjectures: ButlerVolmerCurrent(%s): %w", p.Name, err)
	}
	flux, err := electrochem.ButlerVolmerMolarFlux(p.ExchangeCurrent, eta, p.Alpha, p.TempK)
	if err != nil {
		return HydrogenaseResult{}, fmt.Errorf("conjectures: ButlerVolmerMolarFlux(%s): %w", p.Name, err)
	}

	nernstShift := (electrochem.GasConstant * p.TempK / (2.0 * electrochem.Faraday)) * math.Log(p.PH2/p.PH2Ref)
	deltaGShiftKJ := (2.0 * electrochem.Faraday * nernstShift) / 1000.0
	kineticLossKJ := (2.0 * electrochem.Faraday * math.Abs(eta)) / 1000.0
	effectiveDeltaGKJ := butyrateOxidationDeltaG0PerH2KJ + deltaGShiftKJ + kineticLossKJ

	rtKJ := (electrochem.GasConstant * p.TempK) / 1000.0
	x := effectiveDeltaGKJ / rtKJ
	var h2Frac float64
	switch {
	case x > 700:
		h2Frac = 0
	case x < -700:
		h2Frac = 1
	default:
		h2Frac = 1.0 / (1.0 + math.Exp(x))
	}

	return HydrogenaseResult{
		Params:                   p,
		OverpotentialV:           eta,
		AchievedCurrent:          j,
		MolarFlux:                flux,
		NernstShiftV:             nernstShift,
		DeltaGShiftKJ:            deltaGShiftKJ,
		EffectiveDeltaGKJ:        effectiveDeltaGKJ,
		H2ElectronFraction:       h2Frac,
		ButyrateElectronFraction: 1.0 - h2Frac,
		Feasible:                 effectiveDeltaGKJ < 0,
	}, nil
}

// SweepHydrogenaseExchange sweeps exchange current densities i0 across six
// decades (1e-6 to 1e-1 A/m^2) under syntrophic H2 scavenging (pH2 = 1e-6 bar
// vs pH2_ref = 1.0 bar), demonstrating the activation transition from
// kinetically bottlenecked butyrate retention to feasible H2 evolution.
func SweepHydrogenaseExchange() ([]HydrogenaseResult, error) {
	exchanges := []float64{1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1}
	out := make([]HydrogenaseResult, 0, len(exchanges))
	for _, i0 := range exchanges {
		res, err := EvaluateHydrogenaseCoupling(HydrogenaseParams{
			Name:            fmt.Sprintf("i0_%g", i0),
			ExchangeCurrent: i0,
			TargetCurrent:   1e-2,
			Alpha:           0.5,
			TempK:           298.15,
			PH2:             1e-6,
			PH2Ref:          1.0,
		})
		if err != nil {
			return nil, err
		}
		out = append(out, res)
	}
	return out, nil
}
