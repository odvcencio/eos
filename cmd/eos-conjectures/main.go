package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"m31labs.dev/eos/science/bio/conjectures"
	"m31labs.dev/eos/science/bio/viaalign"
)

var oraiGateResidueIDs = []int{170, 171, 178}

type oraiSection struct {
	Regimes        []conjectures.OraiPoreResult   `json:"regimes"`
	PNP            conjectures.OraiPNPResult      `json:"pnp"`
	ClosedGeometry *conjectures.OraiGateGeometry  `json:"closed_geometry,omitempty"`
	OpenGeometry   *conjectures.OraiGateGeometry  `json:"open_geometry,omitempty"`
	ClosedProfile  *conjectures.OraiPoreProfile   `json:"closed_profile,omitempty"`
	OpenProfile    *conjectures.OraiPoreProfile   `json:"open_profile,omitempty"`
	OpenHexamers   []conjectures.OraiGateGeometry `json:"open_hexamers,omitempty"`
}

type mriSection struct {
	Separation  conjectures.MRISeparationReport   `json:"separation"`
	PhaseSNR    conjectures.MRIPhaseSNRReport     `json:"phase_snr"`
	Feasibility []conjectures.MRIFeasibilityPoint `json:"feasibility,omitempty"`
}

type hydrogenaseSection struct {
	ExchangeSweep   []conjectures.HydrogenaseResult  `json:"exchange_sweep"`
	SyntrophicShift []conjectures.SyntrophicPoint    `json:"syntrophic_shift"`
	BindingCleft    *conjectures.BindingCleftReport  `json:"binding_cleft,omitempty"`
	EnvSweep        []conjectures.SyntrophicEnvPoint `json:"env_sweep,omitempty"`
}

type cliReport struct {
	Orai        *oraiSection        `json:"orai,omitempty"`
	MRI         *mriSection         `json:"mri,omitempty"`
	Hydrogenase *hydrogenaseSection `json:"hydrogenase,omitempty"`
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("eos-conjectures", flag.ContinueOnError)
	fs.SetOutput(stderr)
	asJSON := fs.Bool("json", false, "output JSON")
	oraiClosedPath := fs.String("orai-closed", "", "PDB/mmCIF path for closed Orai structure")
	oraiOpenPath := fs.String("orai-open", "", "PDB/mmCIF path for open Orai structure")
	oraiClosedChains := fs.String("orai-closed-chains", "", "closed structure filter, overrides --chains")
	oraiOpenChains := fs.String("orai-open-chains", "", "open structure filter, overrides --chains")
	chains := fs.String("chains", "", "fallback chain filter for Orai structures")
	cleftPDBPath := fs.String("cleft-pdb", "", "PDB/mmCIF path for hydrogenase binding cleft analysis")

	valueFlags := map[string]bool{
		"orai-closed":        true,
		"orai-open":          true,
		"orai-closed-chains": true,
		"orai-open-chains":   true,
		"chains":             true,
		"cleft-pdb":          true,
	}
	if err := fs.Parse(reorderArgs(args, valueFlags)); err != nil {
		return 2
	}
	if fs.NArg() > 1 {
		printUsage(stderr)
		return 2
	}

	mode := "all"
	if fs.NArg() == 1 {
		mode = strings.ToLower(fs.Arg(0))
	}
	if mode == "-h" || mode == "--help" || mode == "help" {
		printUsage(stdout)
		return 0
	}

	runOrai, runMRI, runHyd := false, false, false
	switch mode {
	case "all":
		runOrai, runMRI, runHyd = true, true, true
	case "orai":
		runOrai = true
	case "mri":
		runMRI = true
	case "hydrogenase":
		runHyd = true
	default:
		fmt.Fprintf(stderr, "eos-conjectures: unknown mode %q\n", mode)
		printUsage(stderr)
		return 2
	}

	var report cliReport

	if runOrai {
		sec, err := buildOraiSection(*oraiClosedPath, *oraiOpenPath, *chains, *oraiClosedChains, *oraiOpenChains)
		if err != nil {
			fmt.Fprintf(stderr, "eos-conjectures: orai: %v\n", err)
			return 1
		}
		report.Orai = sec
	}
	if runMRI {
		sec, err := buildMRISection()
		if err != nil {
			fmt.Fprintf(stderr, "eos-conjectures: mri: %v\n", err)
			return 1
		}
		report.MRI = sec
	}
	if runHyd {
		sec, err := buildHydrogenaseSection(*cleftPDBPath)
		if err != nil {
			fmt.Fprintf(stderr, "eos-conjectures: hydrogenase: %v\n", err)
			return 1
		}
		report.Hydrogenase = sec
	}

	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(report); err != nil {
			fmt.Fprintf(stderr, "eos-conjectures: encode json: %v\n", err)
			return 1
		}
		return 0
	}

	writeTextReport(stdout, report)
	return 0
}

func buildOraiSection(closedPath, openPath, fallbackChains, closedChains, openChains string) (*oraiSection, error) {
	regimes, err := conjectures.SweepOraiPoreRegimes()
	if err != nil {
		return nil, err
	}
	pnp, err := conjectures.EvaluateOraiPNPFlux(-0.5)
	if err != nil {
		return nil, err
	}
	sec := &oraiSection{Regimes: regimes, PNP: pnp}
	if closedPath != "" {
		chains, err := viaalign.ParseFile(closedPath)
		if err != nil {
			return nil, fmt.Errorf("parse closed %s: %w", closedPath, err)
		}
		chainSpec := fallbackChains
		if closedChains != "" {
			chainSpec = closedChains
		}
		geom, err := conjectures.AnalyzeOraiChannelGeometryWithChains(chains, chainSpec, oraiGateResidueIDs)
		if err != nil {
			return nil, fmt.Errorf("closed geometry: %w", err)
		}
		sec.ClosedGeometry = &geom
		ringIDs, labels := conjectures.DefaultOraiRingResidues()
		if profile, err := conjectures.AnalyzeOraiPoreProfile(chains, chainSpec, ringIDs, labels); err == nil {
			sec.ClosedProfile = &profile
		}
	}
	if openPath != "" {
		chains, err := viaalign.ParseFile(openPath)
		if err != nil {
			return nil, fmt.Errorf("parse open %s: %w", openPath, err)
		}
		chainSpec := fallbackChains
		if openChains != "" {
			chainSpec = openChains
		}
		geom, err := conjectures.AnalyzeOraiChannelGeometryWithChains(chains, chainSpec, oraiGateResidueIDs)
		if err != nil {
			return nil, fmt.Errorf("open geometry: %w", err)
		}
		sec.OpenGeometry = &geom
		ringIDs, labels := conjectures.DefaultOraiRingResidues()
		if profile, err := conjectures.AnalyzeOraiPoreProfile(chains, chainSpec, ringIDs, labels); err == nil {
			sec.OpenProfile = &profile
		}
		if len(chains) > 6 {
			hexamers, err := conjectures.ClusterOraiHexamers(chains, oraiGateResidueIDs)
			if err != nil {
				return nil, fmt.Errorf("open hexamers: %w", err)
			}
			sec.OpenHexamers = hexamers
		}
	}
	return sec, nil
}

func buildMRISection() (*mriSection, error) {
	sep, err := conjectures.AnalyzeSlowWaveSeparation()
	if err != nil {
		return nil, err
	}
	snr, err := conjectures.SimulateMRIPhaseSNR(0.030, 0.05, 200)
	if err != nil {
		return nil, err
	}
	feasibility, err := conjectures.DefaultMRIFeasibilitySweep()
	if err != nil {
		return nil, err
	}
	return &mriSection{
		Separation:  sep,
		PhaseSNR:    snr,
		Feasibility: feasibility,
	}, nil
}

func buildHydrogenaseSection(cleftPath string) (*hydrogenaseSection, error) {
	sweep, err := conjectures.SweepHydrogenaseExchange()
	if err != nil {
		return nil, err
	}
	shift, err := conjectures.SimulateSyntrophicButyrateShift()
	if err != nil {
		return nil, err
	}
	envSweep, err := conjectures.DefaultSyntrophicEnvSweep()
	if err != nil {
		return nil, err
	}
	sec := &hydrogenaseSection{
		ExchangeSweep:   sweep,
		SyntrophicShift: shift,
		EnvSweep:        envSweep,
	}
	if cleftPath != "" {
		chains, err := viaalign.ParseFile(cleftPath)
		if err != nil {
			return nil, fmt.Errorf("parse cleft %s: %w", cleftPath, err)
		}
		if len(chains) == 0 {
			return nil, fmt.Errorf("no chains found in %s", cleftPath)
		}
		cleft, err := conjectures.AnalyzeBindingCleft(chains[0])
		if err != nil {
			return nil, fmt.Errorf("binding cleft: %w", err)
		}
		sec.BindingCleft = &cleft
	}
	return sec, nil
}

func writeTextReport(w io.Writer, r cliReport) {
	if r.Orai != nil {
		fmt.Fprintln(w, "=== Conjecture #208: Orai Pore (PF07856) ===")
		for _, reg := range r.Orai.Regimes {
			fmt.Fprintf(w, "  %-28s prev=%.3f obj=%.4e ratio=%.4f\n",
				reg.Params.Name, reg.Params.Prevalence, reg.Objective, reg.PartitionRatio)
		}
		fmt.Fprintf(w, "  PNP(z=-0.5): converged=%v residual=%.3e maxEqFlux=%.3e posMean=%.4f negMean=%.4f\n",
			r.Orai.PNP.Converged, r.Orai.PNP.ResidualNorm, r.Orai.PNP.MaxEqFlux, r.Orai.PNP.PosConcMean, r.Orai.PNP.NegConcMean)
		if g := r.Orai.ClosedGeometry; g != nil {
			fmt.Fprintf(w, "  Closed gate %v: subunits=%d meanR=%.3fA minR=%.3fA maxR=%.3fA", g.GateResidueIDs, g.NumSubunits, g.MeanRadiusA, g.MinRadiusA, g.MaxRadiusA)
			if len(g.ChainIDs) > 0 {
				fmt.Fprintf(w, " chains=%v", g.ChainIDs)
			}
			fmt.Fprintln(w)
		}
		if g := r.Orai.OpenGeometry; g != nil {
			fmt.Fprintf(w, "  Open gate   %v: subunits=%d meanR=%.3fA minR=%.3fA maxR=%.3fA", g.GateResidueIDs, g.NumSubunits, g.MeanRadiusA, g.MinRadiusA, g.MaxRadiusA)
			if len(g.ChainIDs) > 0 {
				fmt.Fprintf(w, " chains=%v", g.ChainIDs)
			}
			fmt.Fprintln(w)
		}
		if p := r.Orai.ClosedProfile; p != nil {
			fmt.Fprintf(w, "  Closed pore profile: rings=%d bottleneck=%.3fA residue=%d axis=%v\n", len(p.Rings), p.MinBottleneckA, p.BottleneckResidueID, p.AxisDir)
		}
		if p := r.Orai.OpenProfile; p != nil {
			fmt.Fprintf(w, "  Open pore profile: rings=%d bottleneck=%.3fA residue=%d axis=%v\n", len(p.Rings), p.MinBottleneckA, p.BottleneckResidueID, p.AxisDir)
		}
		for i, g := range r.Orai.OpenHexamers {
			fmt.Fprintf(w, "  Open hexamer %d: chains=%v meanR=%.3fA minR=%.3fA maxR=%.3fA\n", i+1, g.ChainIDs, g.MeanRadiusA, g.MinRadiusA, g.MaxRadiusA)
		}
	}
	if r.MRI != nil {
		sep := r.MRI.Separation
		snr := r.MRI.PhaseSNR
		fmt.Fprintln(w, "=== Conjecture #233: MRI Slow-Wave Phase ===")
		fmt.Fprintf(w, "  Separation: voxels=%d (cortical=%d buried=%d) maxConfCos=%.4f R2=%.4f cond=%.2f\n",
			sep.NumVoxels, sep.CorticalVoxels, sep.BuriedVoxels, sep.MaxConfCosine, sep.FocalConfoundR2, sep.ConditionNumber)
		fmt.Fprintf(w, "  Field RMS:  Bz=%.3eT Bx=%.3eT By=%.3eT sensed/unsensed=%.4f\n",
			sep.SensedBzRMS, sep.UnsensedBxRMS, sep.UnsensedByRMS, sep.SensedToUnsensed)
		fmt.Fprintf(w, "  Phase SNR:  TE=%.3fs noise=%.3frad trials=%d true=%.2fnAm rec=%.2f+/-%.2fnAm SNR=%.4e minDetect=%.2fnAm\n",
			snr.TESeconds, snr.PhaseNoiseRad, snr.Trials, snr.TrueMomentNAm, snr.RecoveredMean, snr.RecoveredStd, snr.SNR, snr.MinDetectableMomentNAm)
		for _, p := range r.MRI.Feasibility {
			if p.FieldStrengthT == 3 || p.FieldStrengthT == 7 || p.FieldStrengthT == 11.7 {
				fmt.Fprintf(w, "  Feasibility %.1fT: SNR=%.4g minDetect=%.2fnAm feasible=%v\n", p.FieldStrengthT, p.SingleDipoleSNR, p.MinDetectableMomentNAm, p.FeasibleAt10nAm)
			}
		}
	}
	if r.Hydrogenase != nil {
		fmt.Fprintln(w, "=== Conjecture #13: [FeFe]-Hydrogenase / Syntrophy ===")
		for _, h := range r.Hydrogenase.ExchangeSweep {
			fmt.Fprintf(w, "  i0=%-8.1e eta=%.4fV dG=%.2fkJ/mol H2Frac=%.4f feasible=%v\n",
				h.Params.ExchangeCurrent, h.OverpotentialV, h.EffectiveDeltaGKJ, h.H2ElectronFraction, h.Feasible)
		}
		fmt.Fprintln(w, "  Syntrophic butyrate shift (i0=1e-2):")
		for _, pt := range r.Hydrogenase.SyntrophicShift {
			fmt.Fprintf(w, "    pH2=%-8.1e nernst=%.4fV dG=%.2fkJ/mol H2Frac=%.4f butFrac=%.4f\n",
				pt.PH2, pt.NernstShiftV, pt.EffectiveDeltaGKJ, pt.H2ElectronFraction, pt.ButyrateElectronFraction)
		}
		for _, pt := range r.Hydrogenase.EnvSweep {
			fmt.Fprintf(w, "  Env sweep pH=%.2f T=%.1fK pH2=%.1e feasible=%v\n", pt.PH, pt.TempK, pt.PH2, pt.Feasible)
		}
		if c := r.Hydrogenase.BindingCleft; c != nil {
			fmt.Fprintf(w, "  Binding cleft %s: residues=%d pocketR=%.3fA D/E=%d K/R=%d H=%d netCharge=%+d\n",
				c.ChainName, c.NumResidues, c.PocketRadiusA, c.AcidicCount, c.BasicCount, c.HistidineCount, c.NetChargeEstimate)
		}
	}
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, "usage: eos-conjectures [all|orai|mri|hydrogenase] [--json] [--orai-closed <path>] [--orai-open <path>] [--chains <filter>] [--orai-closed-chains <filter>] [--orai-open-chains <filter>] [--cleft-pdb <path>]")
}

func reorderArgs(args []string, valueFlags map[string]bool) []string {
	var flags []string
	var pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			pos = append(pos, args[i+1:]...)
			break
		}
		if strings.HasPrefix(a, "-") && a != "-" {
			flags = append(flags, a)
			name := strings.TrimLeft(a, "-")
			if !strings.Contains(name, "=") && valueFlags[name] && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
			continue
		}
		pos = append(pos, a)
	}
	return append(flags, pos...)
}
