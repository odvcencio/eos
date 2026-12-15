package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"strings"
	"text/tabwriter"

	"m31labs.dev/eos/runtime/physics"
	"m31labs.dev/eos/science/electrochem"
	"m31labs.dev/eos/science/ocean"
	water "m31labs.dev/eos/science/water"
)

const verifyPhysicsUsage = "eos verify-physics [--json]"

type physicsGateResult struct {
	Name   string `json:"name"`
	Passed bool   `json:"passed"`
	Detail string `json:"detail"`
}

type jacobiCounterexampleReport struct {
	UncertifiedAlpha     float64 `json:"uncertified_alpha"`
	CertifiedAlpha       float64 `json:"certified_alpha"`
	InitialEnergy        float64 `json:"initial_energy"`
	UncertifiedEnergy    float64 `json:"uncertified_energy"`
	UncertifiedRelChange float64 `json:"uncertified_rel_change"`
	CertifiedEnergy      float64 `json:"certified_energy"`
	CertifiedRelChange   float64 `json:"certified_rel_change"`
	Passed               bool    `json:"passed"`
}

type pnpVerificationReport struct {
	PoissonRelErrors []float64 `json:"poisson_rel_errors"`
	Orders           []float64 `json:"orders"`
	MaxEqFlux        float64   `json:"max_eq_flux"`
	AdjointDotErr    float64   `json:"adjoint_dot_err"`
	Passed           bool      `json:"passed"`
}

type pbVerificationReport struct {
	ResidualNorm      float64 `json:"residual_norm"`
	Objective         float64 `json:"objective"`
	AdjointGrad       float64 `json:"adjoint_grad"`
	FDCenteredGrad    float64 `json:"fd_centered_grad"`
	Diff              float64 `json:"diff"`
	TaylorRatio       float64 `json:"taylor_ratio"`
	Passed            bool    `json:"passed"`
}

type roSpacerVerificationReport struct {
	PoiseuilleOrders   []float64 `json:"poiseuille_orders"`
	PoiseuilleMaxDiv   float64   `json:"poiseuille_max_div"`
	BaseSEC            float64   `json:"base_sec"`
	OptSEC             float64   `json:"opt_sec"`
	ReductionPct       float64   `json:"reduction_pct"`
	BaseCP             float64   `json:"base_cp"`
	OptCP              float64   `json:"opt_cp"`
	MaxDiv             float64   `json:"max_div"`
	Passed             bool      `json:"passed"`
}

type oceanVerificationReport struct {
	LakeMaxSpeed float64 `json:"lake_max_speed"`
	MassRelErr   float64 `json:"mass_rel_err"`
	MinDepth     float64 `json:"min_depth"`
	FSIPowerErr  float64 `json:"fsi_power_err"`
	Passed       bool    `json:"passed"`
}

type electrochemVerificationReport struct {
	LiMassRelErr          float64 `json:"li_mass_rel_err"`
	MinConc               float64 `json:"min_conc"`
	MaxConc               float64 `json:"max_conc"`
	AdjointGrad           float64 `json:"adjoint_grad"`
	FDGrad                float64 `json:"fd_grad"`
	AdjointDiff           float64 `json:"adjoint_diff"`
	ButlerVolmerSignCheck float64 `json:"butler_volmer_sign_check"`
	Passed                bool    `json:"passed"`
}

type verifyPhysicsReport struct {
	Passed                    bool                          `json:"passed"`
	Gates                     []physicsGateResult           `json:"gates"`
	JacobiCounterexample      jacobiCounterexampleReport    `json:"jacobi_counterexample"`
	PNPScharfetterGummel      pnpVerificationReport         `json:"pnp_scharfetter_gummel"`
	PBImplicitAdjoint         pbVerificationReport          `json:"pb_implicit_adjoint"`
	ROSpacerSECOpt            roSpacerVerificationReport    `json:"ro_spacer_sec_opt"`
	OceanLakeAtRest           oceanVerificationReport       `json:"ocean_lake_at_rest"`
	ElectrochemLiConservation electrochemVerificationReport `json:"electrochem_li_conservation"`
}

func physicsOrdersNearTwo(orders []float64) bool {
	if len(orders) == 0 {
		return false
	}
	for _, order := range orders {
		if order < 1.9 || order > 2.1 {
			return false
		}
	}
	return true
}

func formatPhysicsOrders(orders []float64) string {
	parts := make([]string, len(orders))
	for i, order := range orders {
		parts[i] = fmt.Sprintf("%.3f", order)
	}
	return "[" + strings.Join(parts, ", ") + "]"
}

func decreasingPhysicsValues(values []float64) bool {
	if len(values) == 0 {
		return false
	}
	for i := 1; i < len(values); i++ {
		if !(values[i] < values[i-1]) {
			return false
		}
	}
	return true
}

func runVerifyPhysics(args []string) error {
	fs := flag.NewFlagSet("verify-physics", flag.ContinueOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "usage: "+verifyPhysicsUsage)
		fs.PrintDefaults()
	}
	jsonOut := fs.Bool("json", false, "write JSON output")
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("usage: %s", verifyPhysicsUsage)
	}

	report := verifyPhysicsReport{Passed: true}
	appendGate := func(name string, passed bool, detail string) {
		report.Gates = append(report.Gates, physicsGateResult{Name: name, Passed: passed, Detail: detail})
		if !passed {
			report.Passed = false
		}
	}

	u0 := []float64{1, 1, 1, 1, 1}
	sumU0 := 0.0
	for _, v := range u0 {
		sumU0 += v
	}
	direction := make([]float64, len(u0))
	for i, v := range u0 {
		direction[i] = -(0.1*v + 0.9*sumU0)
	}
	energy := func(u []float64) float64 {
		sum := 0.0
		for _, v := range u {
			sum += v
		}
		quad := 0.0
		for _, v := range u {
			quad += v * (0.1*v + 0.9*sum)
		}
		return 0.5 * quad
	}
	initialEnergy := energy(u0)
	uncertified := make([]float64, len(u0))
	for i := range u0 {
		uncertified[i] = u0[i] + 0.49*direction[i]
	}
	uncertifiedEnergy := energy(uncertified)
	uncertifiedRelChange := (uncertifiedEnergy - initialEnergy) / initialEnergy
	certifiedAlpha, alphaErr := physics.CertifiedJacobiAlpha(0, 4.6, 0.05)
	step := make([]float64, len(u0))
	stepErr := physics.CertifiedJacobiStep(step, direction, make([]float64, len(u0)), 4.6, 0.05)
	certified := make([]float64, len(u0))
	for i := range u0 {
		certified[i] = u0[i] + step[i]
	}
	certifiedEnergy := energy(certified)
	certifiedRelChange := (certifiedEnergy - initialEnergy) / initialEnergy
	jacobiPassed := alphaErr == nil && stepErr == nil && initialEnergy > 0 &&
		uncertifiedEnergy > initialEnergy &&
		math.Abs(uncertifiedRelChange-0.572516) <= 1e-6 &&
		certifiedEnergy < initialEnergy && certifiedRelChange < 0
	report.JacobiCounterexample = jacobiCounterexampleReport{
		UncertifiedAlpha:     0.49,
		CertifiedAlpha:       certifiedAlpha,
		InitialEnergy:        initialEnergy,
		UncertifiedEnergy:    uncertifiedEnergy,
		UncertifiedRelChange: uncertifiedRelChange,
		CertifiedEnergy:      certifiedEnergy,
		CertifiedRelChange:   certifiedRelChange,
		Passed:               jacobiPassed,
	}
	jacobiDetail := fmt.Sprintf("uncertified alpha=0.49 energy %+.2f%%; certified alpha=%.6f energy %+.2f%%",
		100*uncertifiedRelChange, certifiedAlpha, 100*certifiedRelChange)
	if alphaErr != nil {
		jacobiDetail = fmt.Sprintf("certified alpha failed: %v", alphaErr)
	} else if stepErr != nil {
		jacobiDetail = fmt.Sprintf("certified step failed: %v", stepErr)
	}
	appendGate("jacobi_counterexample", jacobiPassed, jacobiDetail)

	pnp, pnpErr := water.RunPNPVerification()
	pnpPassed := pnpErr == nil && pnp.Passed && physicsOrdersNearTwo(pnp.Orders) &&
		decreasingPhysicsValues(pnp.PoissonRelErrors) && pnp.MaxEqFlux <= 1e-12
	report.PNPScharfetterGummel = pnpVerificationReport{
		PoissonRelErrors: pnp.PoissonRelErrors,
		Orders:           pnp.Orders,
		MaxEqFlux:        pnp.MaxEqFlux,
		AdjointDotErr:    pnp.AdjointDotErr,
		Passed:           pnpPassed,
	}
	pnpDetail := fmt.Sprintf("orders=%s max_eq_flux=%.3e adjoint_dot_err=%.3e",
		formatPhysicsOrders(pnp.Orders), pnp.MaxEqFlux, pnp.AdjointDotErr)
	if pnpErr != nil {
		pnpDetail = fmt.Sprintf("error: %v", pnpErr)
	}
	appendGate("pnp_scharfetter_gummel", pnpPassed, pnpDetail)

	pb, pbErr := water.RunPBAdjointVerification()
	pbPassed := pbErr == nil && pb.Passed &&
		math.Abs(pb.Objective-1.054672) <= 1e-6 &&
		math.Abs(pb.AdjointGrad-0.105483) <= 1e-6 &&
		pb.Diff < 1e-9
	report.PBImplicitAdjoint = pbVerificationReport{
		ResidualNorm:   pb.ResidualNorm,
		Objective:      pb.Objective,
		AdjointGrad:    pb.AdjointGrad,
		FDCenteredGrad: pb.FDCenteredGrad,
		Diff:           pb.Diff,
		TaylorRatio:    pb.TaylorRatio,
		Passed:         pbPassed,
	}
	pbDetail := fmt.Sprintf("J=%.6f dJ/da=%.6f fd_diff=%.3e", pb.Objective, pb.AdjointGrad, pb.Diff)
	if pbErr != nil {
		pbDetail = fmt.Sprintf("error: %v", pbErr)
	}
	appendGate("pb_implicit_adjoint", pbPassed, pbDetail)

	ro, roErr := water.RunROSpacerVerification()
	roPassed := roErr == nil && ro.Passed && physicsOrdersNearTwo(ro.PoiseuilleOrders) &&
		ro.OptSEC < ro.BaseSEC && ro.ReductionPct > 0 && ro.MaxDiv < 1e-10
	report.ROSpacerSECOpt = roSpacerVerificationReport{
		PoiseuilleOrders: ro.PoiseuilleOrders,
		PoiseuilleMaxDiv: ro.PoiseuilleMaxDiv,
		BaseSEC:          ro.BaseSEC,
		OptSEC:           ro.OptSEC,
		ReductionPct:     ro.ReductionPct,
		BaseCP:           ro.BaseCP,
		OptCP:            ro.OptCP,
		MaxDiv:           ro.MaxDiv,
		Passed:           roPassed,
	}
	roDetail := fmt.Sprintf("orders=%s SEC %.3f -> %.3f (reduction %.2f%%) max_div=%.3e",
		formatPhysicsOrders(ro.PoiseuilleOrders), ro.BaseSEC, ro.OptSEC, ro.ReductionPct, ro.MaxDiv)
	if roErr != nil {
		roDetail = fmt.Sprintf("error: %v", roErr)
	}
	appendGate("ro_spacer_sec_opt", roPassed, roDetail)

	oceanRep, oceanErr := ocean.RunOceanVerification()
	oceanPassed := oceanErr == nil && oceanRep.Passed &&
		oceanRep.LakeMaxSpeed <= 1e-12 && oceanRep.MassRelErr <= 1e-12 &&
		oceanRep.MinDepth > 0 && oceanRep.FSIPowerErr <= 1e-12
	report.OceanLakeAtRest = oceanVerificationReport{
		LakeMaxSpeed: oceanRep.LakeMaxSpeed,
		MassRelErr:   oceanRep.MassRelErr,
		MinDepth:     oceanRep.MinDepth,
		FSIPowerErr:  oceanRep.FSIPowerErr,
		Passed:       oceanPassed,
	}
	oceanDetail := fmt.Sprintf("lake_max_speed=%.3e mass_rel_err=%.3e min_depth=%.3f fsi_power_err=%.3e",
		oceanRep.LakeMaxSpeed, oceanRep.MassRelErr, oceanRep.MinDepth, oceanRep.FSIPowerErr)
	if oceanErr != nil {
		oceanDetail = fmt.Sprintf("error: %v", oceanErr)
	}
	appendGate("ocean_lake_at_rest", oceanPassed, oceanDetail)

	ec, ecErr := electrochem.RunElectrochemVerification()
	ecPassed := ecErr == nil && ec.Passed && ec.LiMassRelErr <= 1e-12 && ec.AdjointDiff <= 1e-9
	report.ElectrochemLiConservation = electrochemVerificationReport{
		LiMassRelErr:          ec.LiMassRelErr,
		MinConc:               ec.MinConc,
		MaxConc:               ec.MaxConc,
		AdjointGrad:           ec.AdjointGrad,
		FDGrad:                ec.FDGrad,
		AdjointDiff:           ec.AdjointDiff,
		ButlerVolmerSignCheck: ec.ButlerVolmerSignCheck,
		Passed:                ecPassed,
	}
	ecDetail := fmt.Sprintf("li_mass_rel_err=%.3e adjoint_diff=%.3e min_conc=%.3f max_conc=%.3f",
		ec.LiMassRelErr, ec.AdjointDiff, ec.MinConc, ec.MaxConc)
	if ecErr != nil {
		ecDetail = fmt.Sprintf("error: %v", ecErr)
	}
	appendGate("electrochem_li_conservation", ecPassed, ecDetail)

	if *jsonOut {
		if err := writeJSON(os.Stdout, report); err != nil {
			return err
		}
	} else {
		table := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
		if _, err := fmt.Fprintln(table, "GATE\tSTATUS\tDETAIL"); err != nil {
			return err
		}
		for _, gate := range report.Gates {
			status := "PASS"
			if !gate.Passed {
				status = "FAIL"
			}
			if _, err := fmt.Fprintf(table, "%s\t%s\t%s\n", gate.Name, status, gate.Detail); err != nil {
				return err
			}
		}
		if err := table.Flush(); err != nil {
			return err
		}
		overall := "PASS"
		if !report.Passed {
			overall = "FAIL"
		}
		passedCount := 0
		for _, gate := range report.Gates {
			if gate.Passed {
				passedCount++
			}
		}
		fmt.Printf("overall: %s (%d/%d gates passed)\n", overall, passedCount, len(report.Gates))
	}

	if !report.Passed {
		var failed []string
		for _, gate := range report.Gates {
			if !gate.Passed {
				failed = append(failed, gate.Name)
			}
		}
		return fmt.Errorf("verify-physics: %d/%d gates failed: %s", len(failed), len(report.Gates), strings.Join(failed, ", "))
	}
	return nil
}
