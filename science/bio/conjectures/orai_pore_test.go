package conjectures

import (
	"fmt"
	"math"
	"testing"

	"m31labs.dev/eos/science/bio/viaalign"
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

func makeSyntheticHexamer(radius, zOffset float64, gateResID int, tiltAxis [3]float64, origin [3]float64) []*viaalign.Chain {
	// Normalize axis and construct orthonormal basis (u, v, axis).
	an := math.Sqrt(tiltAxis[0]*tiltAxis[0] + tiltAxis[1]*tiltAxis[1] + tiltAxis[2]*tiltAxis[2])
	axis := [3]float64{tiltAxis[0] / an, tiltAxis[1] / an, tiltAxis[2] / an}
	ref := [3]float64{1, 0, 0}
	if math.Abs(axis[0]) > 0.9 {
		ref = [3]float64{0, 1, 0}
	}
	// u = normalize(ref x axis)
	ux := ref[1]*axis[2] - ref[2]*axis[1]
	uy := ref[2]*axis[0] - ref[0]*axis[2]
	uz := ref[0]*axis[1] - ref[1]*axis[0]
	un := math.Sqrt(ux*ux + uy*uy + uz*uz)
	u := [3]float64{ux / un, uy / un, uz / un}
	// v = axis x u
	v := [3]float64{
		axis[1]*u[2] - axis[2]*u[1],
		axis[2]*u[0] - axis[0]*u[2],
		axis[0]*u[1] - axis[1]*u[0],
	}

	chains := make([]*viaalign.Chain, 6)
	for i := 0; i < 6; i++ {
		theta := float64(i) * (2.0 * math.Pi / 6.0)
		ct, st := math.Cos(theta), math.Sin(theta)
		px := origin[0] + radius*(ct*u[0]+st*v[0]) + zOffset*axis[0]
		py := origin[1] + radius*(ct*u[1]+st*v[1]) + zOffset*axis[1]
		pz := origin[2] + radius*(ct*u[2]+st*v[2]) + zOffset*axis[2]
		chains[i] = &viaalign.Chain{
			ChainID: fmt.Sprintf("%c", 'A'+i),
			Residues: []viaalign.Residue{
				{Name: "GLU", Code: 'E', AuthID: gateResID, CA: viaalign.Vec3{X: px, Y: py, Z: pz}},
				{Name: "VAL", Code: 'V', AuthID: gateResID + 1, CA: viaalign.Vec3{X: px + 2*axis[0], Y: py + 2*axis[1], Z: pz + 2*axis[2]}},
			},
		}
	}
	return chains
}

func TestAnalyzeOraiChannelGeometry(t *testing.T) {
	const (
		gateID       = 106
		closedRadius = 3.2
		openRadius   = 5.8
	)
	origin := [3]float64{10.5, -4.2, 7.1}
	closedChains := makeSyntheticHexamer(closedRadius, 0.0, gateID, [3]float64{0, 0, 1}, origin)
	openChains := makeSyntheticHexamer(openRadius, 0.0, gateID, [3]float64{0, 0, 1}, origin)

	closed, err := AnalyzeOraiChannelGeometry(closedChains, []int{gateID})
	if err != nil {
		t.Fatalf("closed geometry: %v", err)
	}
	if closed.NumSubunits != 6 {
		t.Fatalf("closed NumSubunits = %d, want 6", closed.NumSubunits)
	}
	if len(closed.GateResidueIDs) != 1 || closed.GateResidueIDs[0] != gateID {
		t.Fatalf("closed GateResidueIDs = %v, want [%d]", closed.GateResidueIDs, gateID)
	}
	if len(closed.ChainIDs) != 6 {
		t.Fatalf("closed ChainIDs = %v, want six chain IDs", closed.ChainIDs)
	}
	if d := math.Abs(closed.MeanRadiusA - closedRadius); d > 1e-12 {
		t.Fatalf("closed MeanRadiusA = %g, want %g", closed.MeanRadiusA, closedRadius)
	}
	if d := math.Abs(closed.MinRadiusA - closedRadius); d > 1e-12 {
		t.Fatalf("closed MinRadiusA = %g, want %g", closed.MinRadiusA, closedRadius)
	}
	if d := math.Abs(closed.MaxRadiusA - closedRadius); d > 1e-12 {
		t.Fatalf("closed MaxRadiusA = %g, want %g", closed.MaxRadiusA, closedRadius)
	}
	for k := 0; k < 3; k++ {
		if d := math.Abs(closed.AxisPoint[k] - origin[k]); d > 1e-12 {
			t.Fatalf("closed AxisPoint[%d] = %g, want %g", k, closed.AxisPoint[k], origin[k])
		}
	}
	if d := math.Abs(math.Abs(closed.AxisDir[2]) - 1.0); d > 1e-12 {
		t.Fatalf("closed AxisDir = %v, want Z-aligned", closed.AxisDir)
	}

	open, err := AnalyzeOraiChannelGeometry(openChains, []int{gateID})
	if err != nil {
		t.Fatalf("open geometry: %v", err)
	}
	if d := math.Abs(open.MeanRadiusA - openRadius); d > 1e-12 {
		t.Fatalf("open MeanRadiusA = %g, want %g", open.MeanRadiusA, openRadius)
	}
	if !(open.MeanRadiusA > closed.MeanRadiusA) {
		t.Fatalf("expected open radius (%g) > closed radius (%g)", open.MeanRadiusA, closed.MeanRadiusA)
	}

	// Tilted hexamer should recover exact radius and symmetry axis direction.
	tilt := [3]float64{1.0, 2.0, 2.0}
	tiltNorm := 3.0
	tiltedChains := makeSyntheticHexamer(openRadius, 1.5, gateID, tilt, origin)
	tilted, err := AnalyzeOraiChannelGeometry(tiltedChains, []int{gateID})
	if err != nil {
		t.Fatalf("tilted geometry: %v", err)
	}
	if d := math.Abs(tilted.MeanRadiusA - openRadius); d > 1e-11 {
		t.Fatalf("tilted MeanRadiusA = %g, want %g", tilted.MeanRadiusA, openRadius)
	}
	dot := math.Abs(tilted.AxisDir[0]*tilt[0]/tiltNorm + tilted.AxisDir[1]*tilt[1]/tiltNorm + tilted.AxisDir[2]*tilt[2]/tiltNorm)
	if math.Abs(dot-1.0) > 1e-11 {
		t.Fatalf("tilted AxisDir %v not aligned with %v (|dot|=%g)", tilted.AxisDir, tilt, dot)
	}

	// Collinear centroids should fall back to Z-axis without error.
	collinear := make([]*viaalign.Chain, 3)
	for i := 0; i < 3; i++ {
		collinear[i] = &viaalign.Chain{
			ChainID:  fmt.Sprintf("%c", 'A'+i),
			Residues: []viaalign.Residue{{AuthID: gateID, CA: viaalign.Vec3{X: float64(i) * 2.0, Y: 0, Z: 0}}},
		}
	}
	colGeom, err := AnalyzeOraiChannelGeometry(collinear, []int{gateID})
	if err != nil {
		t.Fatalf("collinear geometry: %v", err)
	}
	if colGeom.AxisDir != [3]float64{0, 0, 1} {
		t.Fatalf("collinear AxisDir = %v, want [0 0 1]", colGeom.AxisDir)
	}

	// Validation errors.
	if _, err := AnalyzeOraiChannelGeometry(closedChains[:2], []int{gateID}); err == nil {
		t.Fatalf("expected error for <3 chains")
	}
	if _, err := AnalyzeOraiChannelGeometry(closedChains, nil); err == nil {
		t.Fatalf("expected error for empty gateResidueIDs")
	}
	if _, err := AnalyzeOraiChannelGeometry(closedChains, []int{999}); err == nil {
		t.Fatalf("expected error for unmatched gateResidueIDs")
	}
}

func TestOraiPoreProfile(t *testing.T) {
	chains := makeSyntheticHexamer(12, 0, 155, [3]float64{0, 0, 1}, [3]float64{})
	for _, ch := range chains {
		for _, item := range []struct {
			id     int
			radius float64
		}{{159, 11}, {170, 8}, {171, 6}, {174, 8}, {178, 10}} {
			angle := math.Atan2(ch.Residues[0].CA.Y, ch.Residues[0].CA.X)
			ch.Residues = append(ch.Residues, viaalign.Residue{AuthID: item.id, CA: viaalign.Vec3{X: item.radius * math.Cos(angle), Y: item.radius * math.Sin(angle), Z: float64(item.id - 155)}})
		}
	}
	profile, err := AnalyzeOraiPoreProfile(chains, "", []int{155, 159, 170, 171, 174, 178}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if profile.NumSubunits != 6 || len(profile.Rings) != 6 {
		t.Fatalf("profile: %+v", profile)
	}
	if profile.BottleneckResidueID != 171 || math.Abs(profile.MinBottleneckA-6) > 1e-10 {
		t.Fatalf("bottleneck: %+v", profile)
	}
	for i, r := range profile.Rings {
		if math.Abs(r.AxialPosA-(float64(r.ResidueID-155)-77.0/6.0)) > 1e-10 || r.MatchedSubunits != 6 {
			t.Errorf("ring %+v", r)
		}
		if i == 0 && math.Abs(r.MeanRadiusA-12) > 1e-10 {
			t.Errorf("R155 radius %g", r.MeanRadiusA)
		}
	}
}

func TestClusterOraiHexamers(t *testing.T) {
	const gateID = 106
	a := makeSyntheticHexamer(4, 0, gateID, [3]float64{0, 0, 1}, [3]float64{})
	b := makeSyntheticHexamer(4, 30, gateID, [3]float64{0, 0, 1}, [3]float64{})
	chains := make([]*viaalign.Chain, 0, 12)
	for i := 0; i < 6; i++ {
		a[i].ChainID = fmt.Sprintf("%c", 'A'+i)
		b[i].ChainID = fmt.Sprintf("%c", 'G'+i)
		chains = append(chains, a[i], b[i])
	}
	clusters, err := ClusterOraiHexamers(chains, []int{gateID})
	if err != nil {
		t.Fatal(err)
	}
	if len(clusters) != 2 {
		t.Fatalf("clusters=%d", len(clusters))
	}
	for _, g := range clusters {
		if g.NumSubunits != 6 || math.Abs(g.MeanRadiusA-4) > 1e-10 {
			t.Errorf("cluster: %+v", g)
		}
	}
}

func TestParseChainFilterAndFilterChains(t *testing.T) {
	for spec, want := range map[string][]string{"A,C-E": {"A", "C", "D", "E"}, " A - C , E ": {"A", "B", "C", "E"}} {
		got, err := ParseChainFilter(spec)
		if err != nil {
			t.Fatalf("ParseChainFilter(%q): %v", spec, err)
		}
		if len(got) != len(want) {
			t.Fatalf("ParseChainFilter(%q) returned %v", spec, got)
		}
		for _, id := range want {
			if _, ok := got[id]; !ok {
				t.Errorf("ParseChainFilter(%q) missing %s", spec, id)
			}
		}
	}
	for _, spec := range []string{"A,,B", "C-A", "AA-C", "A-", "-A", "A--B"} {
		if _, err := ParseChainFilter(spec); err == nil {
			t.Errorf("ParseChainFilter(%q) expected error", spec)
		}
	}
	chains := makeSyntheticHexamer(3, 0, 106, [3]float64{0, 0, 1}, [3]float64{})
	chains[1].ChainID, chains[2].ChainID = "C", "B"
	got, err := FilterChains(chains, "B,C")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0] != chains[1] || got[1] != chains[2] {
		t.Fatalf("FilterChains order not preserved: %v", got)
	}
	if _, err := FilterChains(chains, "Z"); err == nil {
		t.Fatal("expected zero-match error")
	}
}

func TestAnalyzeOraiTwoHexamersChainFilter(t *testing.T) {
	const gateID = 106
	chains := append(makeSyntheticHexamer(3.2, 0, gateID, [3]float64{0, 0, 1}, [3]float64{}),
		makeSyntheticHexamer(3.2, 30, gateID, [3]float64{0, 0, 1}, [3]float64{})...)
	for i := 6; i < 12; i++ {
		chains[i].ChainID = fmt.Sprintf("%c", 'G'+i-6)
	}
	filtered, err := AnalyzeOraiChannelGeometryWithChains(chains, "A-F", []int{gateID})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(filtered.MeanRadiusA-3.2) > 1e-12 {
		t.Fatalf("filtered radius=%g, want 3.2", filtered.MeanRadiusA)
	}
	all, err := AnalyzeOraiChannelGeometry(chains, []int{gateID})
	if err != nil {
		t.Fatal(err)
	}
	if !(all.MeanRadiusA > filtered.MeanRadiusA) {
		t.Fatalf("unfiltered radius %g should span both hexamers", all.MeanRadiusA)
	}
	if len(filtered.ChainIDs) != 6 {
		t.Fatalf("ChainIDs=%v", filtered.ChainIDs)
	}
}

func TestEvaluateOraiPNPFlux(t *testing.T) {
	charges := []float64{-2.0, -0.5, 0.0, 0.5, 2.0}
	results := make([]OraiPNPResult, len(charges))
	for i, q := range charges {
		res, err := EvaluateOraiPNPFlux(q)
		if err != nil {
			t.Fatalf("EvaluateOraiPNPFlux(%g): %v", q, err)
		}
		if res.FixedCharge != q {
			t.Fatalf("FixedCharge = %g, want %g", res.FixedCharge, q)
		}
		if !res.Converged {
			t.Fatalf("q=%g did not converge: %+v", q, res)
		}
		if !(res.ResidualNorm < 1e-10) {
			t.Fatalf("q=%g ResidualNorm = %g, want < 1e-10", q, res.ResidualNorm)
		}
		if !(res.MaxEqFlux < 1e-10) {
			t.Fatalf("q=%g MaxEqFlux = %g, want < 1e-10", q, res.MaxEqFlux)
		}
		results[i] = res
	}

	// Zero fixed charge yields flat unit concentrations.
	neutral := results[2]
	if math.Abs(neutral.PosConcMean-1.0) > 1e-12 || math.Abs(neutral.NegConcMean-1.0) > 1e-12 {
		t.Fatalf("neutral means = (%g, %g), want (1, 1)", neutral.PosConcMean, neutral.NegConcMean)
	}

	// Fixed-charge sensitivity: negative charge enriches cations (PosConcMean > NegConcMean),
	// positive charge enriches anions (NegConcMean > PosConcMean), and means are strictly monotonic.
	if !(results[0].PosConcMean > results[0].NegConcMean) {
		t.Fatalf("negative fixed charge should enrich cations: %+v", results[0])
	}
	if !(results[4].NegConcMean > results[4].PosConcMean) {
		t.Fatalf("positive fixed charge should enrich anions: %+v", results[4])
	}
	for i := 1; i < len(results); i++ {
		if !(results[i].PosConcMean < results[i-1].PosConcMean) {
			t.Fatalf("PosConcMean should decrease with fixedCharge: q=%g (%g) vs q=%g (%g)",
				charges[i], results[i].PosConcMean, charges[i-1], results[i-1].PosConcMean)
		}
		if !(results[i].NegConcMean > results[i-1].NegConcMean) {
			t.Fatalf("NegConcMean should increase with fixedCharge: q=%g (%g) vs q=%g (%g)",
				charges[i], results[i].NegConcMean, charges[i-1], results[i-1].NegConcMean)
		}
	}

	// Non-finite input validation.
	for _, bad := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		if _, err := EvaluateOraiPNPFlux(bad); err == nil {
			t.Fatalf("expected error for non-finite fixedCharge %g", bad)
		}
	}
}
