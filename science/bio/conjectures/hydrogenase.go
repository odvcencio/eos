package conjectures

import (
	"fmt"
	"math"

	"m31labs.dev/eos/science/bio/viaalign"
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

// BindingCleftReport summarizes local pocket radius and ionizable residue
// composition around the deepest-buried C-alpha position in a protein chain
// (Conjecture #13, [FeFe]-hydrogenase / HydA binding cleft).
type BindingCleftReport struct {
	ChainName         string
	NumResidues       int
	PocketRadiusA     float64
	AcidicCount       int
	BasicCount        int
	HistidineCount    int
	NetChargeEstimate int
}

// AnalyzeBindingCleft computes the local pocket radius (RMS distance of CA
// atoms within 12 A of the deepest-buried CA residue relative to the chain
// centroid) and counts acidic (D/E), basic (K/R), and histidine (H) residues.
func AnalyzeBindingCleft(chain *viaalign.Chain) (BindingCleftReport, error) {
	if chain == nil {
		return BindingCleftReport{}, fmt.Errorf("conjectures: chain must not be nil")
	}
	n := len(chain.Residues)
	if n == 0 {
		return BindingCleftReport{}, fmt.Errorf("conjectures: chain %q has no residues", chain.Name)
	}

	var cx, cy, cz float64
	var acidic, basic, hist int
	for i, res := range chain.Residues {
		if !finite(res.CA.X) || !finite(res.CA.Y) || !finite(res.CA.Z) {
			return BindingCleftReport{}, fmt.Errorf("conjectures: non-finite CA coordinate in chain %q residue %d (index %d)", chain.Name, res.AuthID, i)
		}
		cx += res.CA.X
		cy += res.CA.Y
		cz += res.CA.Z
		switch res.Code {
		case 'D', 'E':
			acidic++
		case 'K', 'R':
			basic++
		case 'H':
			hist++
		}
	}
	if !finite(cx) || !finite(cy) || !finite(cz) {
		return BindingCleftReport{}, fmt.Errorf("conjectures: non-finite centroid for chain %q", chain.Name)
	}
	invN := 1.0 / float64(n)
	cx *= invN
	cy *= invN
	cz *= invN

	deepIdx := 0
	deepDist2 := math.Inf(1)
	for i, res := range chain.Residues {
		dx := res.CA.X - cx
		dy := res.CA.Y - cy
		dz := res.CA.Z - cz
		d2 := dx*dx + dy*dy + dz*dz
		if !finite(d2) {
			return BindingCleftReport{}, fmt.Errorf("conjectures: non-finite CA distance in chain %q", chain.Name)
		}
		if d2 < deepDist2 {
			deepDist2 = d2
			deepIdx = i
		}
	}

	anchor := chain.Residues[deepIdx].CA
	const pocketCutoffA = 12.0
	const pocketCutoff2 = pocketCutoffA * pocketCutoffA
	var sumD2 float64
	var count int
	for _, res := range chain.Residues {
		dx := res.CA.X - anchor.X
		dy := res.CA.Y - anchor.Y
		dz := res.CA.Z - anchor.Z
		d2 := dx*dx + dy*dy + dz*dz
		if d2 <= pocketCutoff2 {
			sumD2 += d2
			count++
		}
	}
	var radius float64
	if count > 0 {
		radius = math.Sqrt(sumD2 / float64(count))
	}

	return BindingCleftReport{
		ChainName:         chain.Name,
		NumResidues:       n,
		PocketRadiusA:     radius,
		AcidicCount:       acidic,
		BasicCount:        basic,
		HistidineCount:    hist,
		NetChargeEstimate: basic - acidic,
	}, nil
}

// AnalyzeBindingCleftAtResidues centers a local cleft analysis on selected author residue IDs.
func AnalyzeBindingCleftAtResidues(chain *viaalign.Chain, anchorResidueIDs []int, radiusA float64) (BindingCleftReport, error) {
	if len(anchorResidueIDs) == 0 {
		return AnalyzeBindingCleft(chain)
	}
	if chain == nil {
		return BindingCleftReport{}, fmt.Errorf("conjectures: chain must not be nil")
	}
	if len(chain.Residues) == 0 {
		return BindingCleftReport{}, fmt.Errorf("conjectures: chain %q has no residues", chain.Name)
	}
	if !finite(radiusA) {
		return BindingCleftReport{}, fmt.Errorf("conjectures: radius must be finite, got %g", radiusA)
	}
	if radiusA <= 0 {
		radiusA = 12.0
	}
	anchors := make(map[int]struct{}, len(anchorResidueIDs))
	for _, id := range anchorResidueIDs {
		anchors[id] = struct{}{}
	}
	var x, y, z float64
	anchorCount := 0
	for _, res := range chain.Residues {
		if _, ok := anchors[res.AuthID]; ok {
			if !finite(res.CA.X) || !finite(res.CA.Y) || !finite(res.CA.Z) {
				return BindingCleftReport{}, fmt.Errorf("conjectures: non-finite anchor CA coordinate in chain %q residue %d", chain.Name, res.AuthID)
			}
			x += res.CA.X
			y += res.CA.Y
			z += res.CA.Z
			anchorCount++
		}
	}
	if anchorCount == 0 {
		return BindingCleftReport{}, fmt.Errorf("conjectures: no anchor residues matched in chain %q", chain.Name)
	}
	x /= float64(anchorCount)
	y /= float64(anchorCount)
	z /= float64(anchorCount)
	cutoff2 := radiusA * radiusA
	report := BindingCleftReport{ChainName: chain.Name, PocketRadiusA: radiusA}
	for _, res := range chain.Residues {
		dx, dy, dz := res.CA.X-x, res.CA.Y-y, res.CA.Z-z
		d2 := dx*dx + dy*dy + dz*dz
		if !finite(d2) {
			return BindingCleftReport{}, fmt.Errorf("conjectures: non-finite CA distance in chain %q", chain.Name)
		}
		if d2 > cutoff2 {
			continue
		}
		report.NumResidues++
		switch res.Code {
		case 'D', 'E':
			report.AcidicCount++
		case 'K', 'R':
			report.BasicCount++
		case 'H':
			report.HistidineCount++
		}
	}
	report.NetChargeEstimate = report.BasicCount - report.AcidicCount
	return report, nil
}

type SyntrophicEnvPoint struct {
	PH                 float64
	TempK              float64
	PH2                float64
	EffectiveDeltaGKJ  float64
	H2ElectronFraction float64
	Feasible           bool
}

// SimulateSyntrophicEnvSweep evaluates butyrate oxidation feasibility over pH and temperature.
func SimulateSyntrophicEnvSweep(phs []float64, tempsK []float64, pH2 float64) ([]SyntrophicEnvPoint, error) {
	if len(phs) == 0 {
		return nil, fmt.Errorf("conjectures: pH values must not be empty")
	}
	if len(tempsK) == 0 {
		return nil, fmt.Errorf("conjectures: temperatures must not be empty")
	}
	if !finite(pH2) || pH2 <= 0 {
		return nil, fmt.Errorf("conjectures: pH2 must be finite and > 0")
	}
	for _, ph := range phs {
		if !finite(ph) {
			return nil, fmt.Errorf("conjectures: pH must be finite")
		}
	}
	for _, temp := range tempsK {
		if !finite(temp) || temp <= 0 {
			return nil, fmt.Errorf("conjectures: temperature must be finite and > 0")
		}
	}
	out := make([]SyntrophicEnvPoint, 0, len(phs)*len(tempsK))
	for _, ph := range phs {
		for _, temp := range tempsK {
			res, err := EvaluateHydrogenaseCoupling(HydrogenaseParams{ExchangeCurrent: 1e-2, TargetCurrent: 1e-2, Alpha: 0.5, TempK: temp, PH2: pH2, PH2Ref: 1.0})
			if err != nil {
				return nil, err
			}
			shift := -0.5 * electrochem.GasConstant * temp * math.Ln10 * (ph - 7.0) / 1000.0
			effDG := res.EffectiveDeltaGKJ + shift
			h2Frac := 1.0 / (1.0 + math.Exp(effDG/(electrochem.GasConstant*temp/1000.0)))
			out = append(out, SyntrophicEnvPoint{PH: ph, TempK: temp, PH2: pH2, EffectiveDeltaGKJ: effDG, H2ElectronFraction: h2Frac, Feasible: effDG < 0})
		}
	}
	return out, nil
}

func DefaultSyntrophicEnvSweep() ([]SyntrophicEnvPoint, error) {
	return SimulateSyntrophicEnvSweep([]float64{6.0, 7.0, 8.0}, []float64{298.15, 310.15, 328.15}, 1e-5)
}

// SyntrophicPoint records the thermodynamic shift and electron partitioning at
// a single H2 partial pressure during syntrophic butyrate oxidation.
type SyntrophicPoint struct {
	PH2                      float64
	NernstShiftV             float64
	EffectiveDeltaGKJ        float64
	H2ElectronFraction       float64
	ButyrateElectronFraction float64
}

// SimulateSyntrophicButyrateShift sweeps pH2 from 1e-1 down to 1e-7 atm at
// exchange current density i0 = 1e-2 A/m^2, quantifying the Nernst driving
// force shift and butyrate-vs-H2 electron balance transition.
func SimulateSyntrophicButyrateShift() ([]SyntrophicPoint, error) {
	pressures := []float64{1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7}
	out := make([]SyntrophicPoint, 0, len(pressures))
	for _, pH2 := range pressures {
		res, err := EvaluateHydrogenaseCoupling(HydrogenaseParams{
			Name:            fmt.Sprintf("pH2_%g", pH2),
			ExchangeCurrent: 1e-2,
			TargetCurrent:   1e-2,
			Alpha:           0.5,
			TempK:           298.15,
			PH2:             pH2,
			PH2Ref:          1.0,
		})
		if err != nil {
			return nil, err
		}
		out = append(out, SyntrophicPoint{
			PH2:                      pH2,
			NernstShiftV:             res.NernstShiftV,
			EffectiveDeltaGKJ:        res.EffectiveDeltaGKJ,
			H2ElectronFraction:       res.H2ElectronFraction,
			ButyrateElectronFraction: res.ButyrateElectronFraction,
		})
	}
	return out, nil
}
