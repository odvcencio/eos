package conjectures

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"m31labs.dev/eos/science/bio/viaalign"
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

// OraiGateGeometry summarizes the subunit ring geometry of an Orai channel
// selectivity filter or gate (e.g. 4HKR closed vs 6BBF open hexamers,
// Conjecture #208).
type OraiGateGeometry struct {
	NumSubunits    int
	GateResidueIDs []int
	MeanRadiusA    float64
	MinRadiusA     float64
	MaxRadiusA     float64
	AxisPoint      [3]float64
	AxisDir        [3]float64
	ChainIDs       []string
}

// AnalyzeOraiChannelGeometry computes the pore center, symmetry axis, and
// subunit radial distances (in Angstroms) across C-alpha coordinates matching
// gateResidueIDs. At least 3 chains and at least 3 matching subunits are
// required. When matched subunit centroids are collinear or coincident, the
// symmetry axis falls back to the Z-axis [0, 0, 1].
func AnalyzeOraiChannelGeometry(chains []*viaalign.Chain, gateResidueIDs []int) (OraiGateGeometry, error) {
	return analyzeOraiChannelGeometry(chains, gateResidueIDs)
}

func AnalyzeOraiChannelGeometryWithChains(chains []*viaalign.Chain, chainSpec string, gateResidueIDs []int) (OraiGateGeometry, error) {
	filtered, err := FilterChains(chains, chainSpec)
	if err != nil {
		return OraiGateGeometry{}, err
	}
	return analyzeOraiChannelGeometry(filtered, gateResidueIDs)
}

func analyzeOraiChannelGeometry(chains []*viaalign.Chain, gateResidueIDs []int) (OraiGateGeometry, error) {
	if len(chains) < 3 {
		return OraiGateGeometry{}, fmt.Errorf("conjectures: need at least 3 chains for Orai geometry, got %d", len(chains))
	}
	if len(gateResidueIDs) == 0 {
		return OraiGateGeometry{}, fmt.Errorf("conjectures: gateResidueIDs must not be empty")
	}

	gateSet := make(map[int]struct{}, len(gateResidueIDs))
	gateCopy := make([]int, len(gateResidueIDs))
	copy(gateCopy, gateResidueIDs)
	for _, id := range gateResidueIDs {
		gateSet[id] = struct{}{}
	}

	centroids := make([][3]float64, 0, len(chains))
	chainIDs := make([]string, 0, len(chains))
	for ci, ch := range chains {
		if ch == nil {
			continue
		}
		var sum [3]float64
		count := 0
		for _, res := range ch.Residues {
			if _, ok := gateSet[res.AuthID]; !ok {
				continue
			}
			if !finite(res.CA.X) || !finite(res.CA.Y) || !finite(res.CA.Z) {
				return OraiGateGeometry{}, fmt.Errorf("conjectures: non-finite CA coordinate in chain %d residue %d", ci, res.AuthID)
			}
			sum[0] += res.CA.X
			sum[1] += res.CA.Y
			sum[2] += res.CA.Z
			count++
		}
		if count == 0 {
			continue
		}
		inv := 1.0 / float64(count)
		centroids = append(centroids, [3]float64{sum[0] * inv, sum[1] * inv, sum[2] * inv})
		id := strings.TrimSpace(ch.ChainID)
		if id == "" {
			name := strings.TrimSpace(ch.Name)
			if i := strings.LastIndex(name, "_"); i >= 0 {
				id = strings.TrimSpace(name[i+1:])
			} else {
				id = name
			}
		}
		chainIDs = append(chainIDs, id)
	}
	if len(centroids) < 3 {
		return OraiGateGeometry{}, fmt.Errorf("conjectures: need at least 3 subunits matching gateResidueIDs %v, matched %d", gateResidueIDs, len(centroids))
	}

	var center [3]float64
	for _, c := range centroids {
		center[0] += c[0]
		center[1] += c[1]
		center[2] += c[2]
	}
	invN := 1.0 / float64(len(centroids))
	center[0] *= invN
	center[1] *= invN
	center[2] *= invN

	var cov [3][3]float64
	for _, c := range centroids {
		dx := c[0] - center[0]
		dy := c[1] - center[1]
		dz := c[2] - center[2]
		cov[0][0] += dx * dx
		cov[0][1] += dx * dy
		cov[0][2] += dx * dz
		cov[1][1] += dy * dy
		cov[1][2] += dy * dz
		cov[2][2] += dz * dz
	}
	cov[1][0] = cov[0][1]
	cov[2][0] = cov[0][2]
	cov[2][1] = cov[1][2]

	axis := [3]float64{0, 0, 1}
	evals, evecs := jacobiSym3(cov)
	// For a ring of centroids around a channel axis, two eigenvalues span the
	// ring plane (evals[1], evals[2]) and the smallest eigenvalue (evals[0])
	// corresponds to the symmetry axis normal. Fall back to Z if coincident or
	// collinear (fewer than two non-negligible eigenvalues).
	if evals[2] > 1e-12 && evals[1] > 1e-9*evals[2] {
		v := evecs[0]
		norm := math.Sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
		if norm > 1e-12 {
			axis = [3]float64{v[0] / norm, v[1] / norm, v[2] / norm}
		}
	}
	if axis[2] < -1e-12 || (math.Abs(axis[2]) <= 1e-12 && (axis[1] < -1e-12 || (math.Abs(axis[1]) <= 1e-12 && axis[0] < 0))) {
		axis = [3]float64{-axis[0], -axis[1], -axis[2]}
	}

	minR := math.Inf(1)
	maxR := 0.0
	sumR := 0.0
	for _, c := range centroids {
		dx := c[0] - center[0]
		dy := c[1] - center[1]
		dz := c[2] - center[2]
		proj := dx*axis[0] + dy*axis[1] + dz*axis[2]
		rx := dx - proj*axis[0]
		ry := dy - proj*axis[1]
		rz := dz - proj*axis[2]
		r := math.Sqrt(rx*rx + ry*ry + rz*rz)
		if r < minR {
			minR = r
		}
		if r > maxR {
			maxR = r
		}
		sumR += r
	}

	return OraiGateGeometry{
		NumSubunits:    len(centroids),
		GateResidueIDs: gateCopy,
		MeanRadiusA:    sumR * invN,
		MinRadiusA:     minR,
		MaxRadiusA:     maxR,
		AxisPoint:      center,
		AxisDir:        axis,
		ChainIDs:       chainIDs,
	}, nil
}

// OraiRingRadius describes the radial profile at one residue-defined pore ring.
type OraiRingRadius struct {
	ResidueID                                      int
	Label                                          string
	MeanRadiusA, MinRadiusA, MaxRadiusA, AxialPosA float64
	MatchedSubunits                                int
}

type OraiPoreProfile struct {
	ChainIDs            []string
	NumSubunits         int
	AxisPoint           [3]float64
	AxisDir             [3]float64
	Rings               []OraiRingRadius
	MinBottleneckA      float64
	BottleneckResidueID int
}

func DefaultOraiRingResidues() ([]int, map[int]string) {
	return []int{155, 159, 170, 171, 174, 178}, map[int]string{
		155: "R155_basic", 159: "K159_basic", 170: "L170_hydrophobic",
		171: "F171_gate", 174: "V174_hydrophobic", 178: "E178_selectivity",
	}
}

func AnalyzeOraiPoreProfile(chains []*viaalign.Chain, chainSpec string, ringResidueIDs []int, labels map[int]string) (OraiPoreProfile, error) {
	filtered, err := FilterChains(chains, chainSpec)
	if err != nil {
		return OraiPoreProfile{}, err
	}
	axis, err := analyzeOraiChannelGeometry(filtered, ringResidueIDs)
	if err != nil {
		return OraiPoreProfile{}, err
	}
	profile := OraiPoreProfile{ChainIDs: axis.ChainIDs, NumSubunits: axis.NumSubunits, AxisPoint: axis.AxisPoint, AxisDir: axis.AxisDir, MinBottleneckA: math.Inf(1)}
	for _, id := range ringResidueIDs {
		var centers [][3]float64
		for _, ch := range filtered {
			if ch == nil {
				continue
			}
			var sum [3]float64
			n := 0
			for _, res := range ch.Residues {
				if res.AuthID == id {
					if !finite(res.CA.X) || !finite(res.CA.Y) || !finite(res.CA.Z) {
						return OraiPoreProfile{}, fmt.Errorf("conjectures: non-finite CA coordinate in residue %d", id)
					}
					sum[0] += res.CA.X
					sum[1] += res.CA.Y
					sum[2] += res.CA.Z
					n++
				}
			}
			if n > 0 {
				centers = append(centers, [3]float64{sum[0] / float64(n), sum[1] / float64(n), sum[2] / float64(n)})
			}
		}
		if len(centers) == 0 {
			continue
		}
		var ringCenter [3]float64
		minR, maxR, sumR := math.Inf(1), 0.0, 0.0
		for _, c := range centers {
			for k := range c {
				ringCenter[k] += c[k] / float64(len(centers))
			}
			dx, dy, dz := c[0]-axis.AxisPoint[0], c[1]-axis.AxisPoint[1], c[2]-axis.AxisPoint[2]
			proj := dx*axis.AxisDir[0] + dy*axis.AxisDir[1] + dz*axis.AxisDir[2]
			rx, ry, rz := dx-proj*axis.AxisDir[0], dy-proj*axis.AxisDir[1], dz-proj*axis.AxisDir[2]
			r := math.Sqrt(rx*rx + ry*ry + rz*rz)
			sumR += r
			if r < minR {
				minR = r
			}
			if r > maxR {
				maxR = r
			}
		}
		dx, dy, dz := ringCenter[0]-axis.AxisPoint[0], ringCenter[1]-axis.AxisPoint[1], ringCenter[2]-axis.AxisPoint[2]
		ring := OraiRingRadius{ResidueID: id, Label: labels[id], MeanRadiusA: sumR / float64(len(centers)), MinRadiusA: minR, MaxRadiusA: maxR, AxialPosA: dx*axis.AxisDir[0] + dy*axis.AxisDir[1] + dz*axis.AxisDir[2], MatchedSubunits: len(centers)}
		profile.Rings = append(profile.Rings, ring)
		if ring.MeanRadiusA < profile.MinBottleneckA {
			profile.MinBottleneckA = ring.MeanRadiusA
			profile.BottleneckResidueID = id
		}
	}
	if len(profile.Rings) == 0 {
		return OraiPoreProfile{}, fmt.Errorf("conjectures: no pore profile rings matched")
	}
	return profile, nil
}

func ClusterOraiHexamers(chains []*viaalign.Chain, gateResidueIDs []int) ([]OraiGateGeometry, error) {
	type candidate struct {
		ch     *viaalign.Chain
		id     string
		center [3]float64
	}
	var remaining []candidate
	for _, ch := range chains {
		if ch == nil {
			continue
		}
		g, err := analyzeOraiChannelGeometry([]*viaalign.Chain{ch, ch, ch}, gateResidueIDs)
		_ = g
		_ = err
		set := make(map[int]bool)
		for _, id := range gateResidueIDs {
			set[id] = true
		}
		var c [3]float64
		n := 0
		for _, r := range ch.Residues {
			if set[r.AuthID] {
				c[0] += r.CA.X
				c[1] += r.CA.Y
				c[2] += r.CA.Z
				n++
			}
		}
		if n == 0 {
			continue
		}
		for k := range c {
			c[k] /= float64(n)
		}
		id := strings.TrimSpace(ch.ChainID)
		if id == "" {
			id = strings.TrimSpace(ch.Name)
		}
		remaining = append(remaining, candidate{ch: ch, id: id, center: c})
	}
	if len(remaining) < 6 {
		return nil, fmt.Errorf("conjectures: need at least 6 chains matching gate residues, got %d", len(remaining))
	}
	var out []OraiGateGeometry
	for len(remaining) >= 6 {
		sort.Slice(remaining, func(i, j int) bool { return remaining[i].id < remaining[j].id })
		seed := remaining[0]
		indices := make([]int, 1, 6)
		indices[0] = 0
		for i := 1; i < len(remaining); i++ {
			indices = append(indices, i)
		}
		sort.Slice(indices[1:], func(i, j int) bool {
			a, b := remaining[indices[i+1]], remaining[indices[j+1]]
			dist := func(x candidate) float64 {
				dx, dy, dz := x.center[0]-seed.center[0], x.center[1]-seed.center[1], x.center[2]-seed.center[2]
				return dx*dx + dy*dy + dz*dz
			}
			return dist(a) < dist(b)
		})
		cluster := make([]*viaalign.Chain, 0, 6)
		for _, i := range indices[:6] {
			cluster = append(cluster, remaining[i].ch)
		}
		geom, err := analyzeOraiChannelGeometry(cluster, gateResidueIDs)
		if err != nil {
			return nil, err
		}
		out = append(out, geom)
		used := make(map[*viaalign.Chain]bool)
		for _, ch := range cluster {
			used[ch] = true
		}
		next := remaining[:0]
		for _, c := range remaining {
			if !used[c.ch] {
				next = append(next, c)
			}
		}
		remaining = next
	}
	sort.Slice(out, func(i, j int) bool {
		if len(out[i].ChainIDs) == 0 {
			return false
		}
		if len(out[j].ChainIDs) == 0 {
			return true
		}
		return out[i].ChainIDs[0] < out[j].ChainIDs[0]
	})
	return out, nil
}

func ParseChainFilter(spec string) (map[string]struct{}, error) {
	if strings.TrimSpace(spec) == "" {
		return nil, nil
	}
	out := make(map[string]struct{})
	for _, raw := range strings.Split(spec, ",") {
		seg := strings.TrimSpace(raw)
		if seg == "" {
			return nil, fmt.Errorf("conjectures: empty chain filter segment in %q", spec)
		}
		if strings.Count(seg, "-") > 0 {
			if strings.Count(seg, "-") != 1 {
				return nil, fmt.Errorf("conjectures: malformed chain range %q", seg)
			}
			parts := strings.SplitN(seg, "-", 2)
			a, b := strings.TrimSpace(parts[0]), strings.TrimSpace(parts[1])
			if len(a) != 1 || len(b) != 1 || a[0] >= 128 || b[0] >= 128 {
				return nil, fmt.Errorf("conjectures: range endpoints must be single-character ASCII in %q", seg)
			}
			if a[0] > b[0] {
				return nil, fmt.Errorf("conjectures: reversed chain range %q", seg)
			}
			for c := int(a[0]); c <= int(b[0]); c++ {
				out[string(byte(c))] = struct{}{}
			}
		} else {
			out[seg] = struct{}{}
		}
	}
	return out, nil
}

// FilterChains retains chains whose IDs match spec while preserving input order.
func FilterChains(chains []*viaalign.Chain, spec string) ([]*viaalign.Chain, error) {
	filter, err := ParseChainFilter(spec)
	if err != nil {
		return nil, err
	}
	if filter == nil {
		return append([]*viaalign.Chain(nil), chains...), nil
	}
	out := make([]*viaalign.Chain, 0)
	for _, ch := range chains {
		if ch == nil {
			continue
		}
		id := strings.TrimSpace(ch.ChainID)
		if id == "" {
			name := strings.TrimSpace(ch.Name)
			if i := strings.LastIndex(name, "_"); i >= 0 {
				id = strings.TrimSpace(name[i+1:])
			} else {
				id = name
			}
		}
		if _, ok := filter[id]; ok {
			out = append(out, ch)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("conjectures: chain filter %q matched no chains", spec)
	}
	return out, nil
}

// jacobiSym3 computes eigenvalues in ascending order and corresponding unit
// eigenvectors (evecs[k] matches evals[k]) of a 3x3 real symmetric matrix.
func jacobiSym3(a [3][3]float64) ([3]float64, [3][3]float64) {
	v := [3][3]float64{
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
	}
	for iter := 0; iter < 50; iter++ {
		p, q := 0, 1
		maxOff := math.Abs(a[0][1])
		if math.Abs(a[0][2]) > maxOff {
			p, q = 0, 2
			maxOff = math.Abs(a[0][2])
		}
		if math.Abs(a[1][2]) > maxOff {
			p, q = 1, 2
			maxOff = math.Abs(a[1][2])
		}
		if maxOff <= 1e-15 {
			break
		}
		app, aqq, apq := a[p][p], a[q][q], a[p][q]
		tau := (aqq - app) / (2.0 * apq)
		var t float64
		if tau >= 0 {
			t = 1.0 / (tau + math.Sqrt(1.0+tau*tau))
		} else {
			t = -1.0 / (-tau + math.Sqrt(1.0+tau*tau))
		}
		c := 1.0 / math.Sqrt(1.0+t*t)
		s := t * c
		for k := 0; k < 3; k++ {
			if k != p && k != q {
				akp := a[k][p]
				akq := a[k][q]
				a[k][p] = c*akp - s*akq
				a[p][k] = a[k][p]
				a[k][q] = s*akp + c*akq
				a[q][k] = a[k][q]
			}
		}
		a[p][p] = c*c*app - 2.0*s*c*apq + s*s*aqq
		a[q][q] = s*s*app + 2.0*s*c*apq + c*c*aqq
		a[p][q] = 0
		a[q][p] = 0
		for k := 0; k < 3; k++ {
			vkp := v[k][p]
			vkq := v[k][q]
			v[k][p] = c*vkp - s*vkq
			v[k][q] = s*vkp + c*vkq
		}
	}

	evals := [3]float64{a[0][0], a[1][1], a[2][2]}
	evecs := [3][3]float64{
		{v[0][0], v[1][0], v[2][0]},
		{v[0][1], v[1][1], v[2][1]},
		{v[0][2], v[1][2], v[2][2]},
	}
	for i := 0; i < 2; i++ {
		for j := i + 1; j < 3; j++ {
			if evals[j] < evals[i] {
				evals[i], evals[j] = evals[j], evals[i]
				evecs[i], evecs[j] = evecs[j], evecs[i]
			}
		}
	}
	return evals, evecs
}

// OraiPNPResult holds zero-bias equilibrium 1D Poisson-Nernst-Planck metrics
// for an Orai pore with a smooth fixed-charge selectivity filter profile.
type OraiPNPResult struct {
	FixedCharge  float64
	ResidualNorm float64
	MaxEqFlux    float64
	Converged    bool
	PosConcMean  float64
	NegConcMean  float64
}

// EvaluateOraiPNPFlux evaluates the zero-bias equilibrium residual and face
// fluxes of water.PNP1D using a smooth pore-centered fixed-charge profile
// rhoF(x) = fixedCharge * sin^2(pi*x/L).
func EvaluateOraiPNPFlux(fixedCharge float64) (OraiPNPResult, error) {
	if !finite(fixedCharge) {
		return OraiPNPResult{}, fmt.Errorf("conjectures: non-finite fixedCharge %g", fixedCharge)
	}
	const (
		n      = 64
		length = 1.0
		lambda = 0.1
		dPos   = 1.0
		dNeg   = 1.0
	)
	h := length / float64(n)
	c := lambda * lambda / (h * h)
	rhoF := make([]float64, n)
	phi := make([]float64, n)
	for i := 0; i < n; i++ {
		x := (float64(i) + 0.5) * h
		s := math.Sin(math.Pi * x / length)
		rhoF[i] = fixedCharge * s * s
		phi[i] = math.Asinh(0.5 * rhoF[i])
	}

	resPB := make([]float64, n)
	diag := make([]float64, n)
	sub := make([]float64, n)
	sup := make([]float64, n)
	step := make([]float64, n)
	trial := make([]float64, n)
	trialRes := make([]float64, n)

	evalPBResidual := func(dst, u []float64) (float64, bool) {
		var sum float64
		for i := 0; i < n; i++ {
			left, right := u[i], u[i]
			if i > 0 {
				left = u[i-1]
			}
			if i < n-1 {
				right = u[i+1]
			}
			val := -c*(right-2*u[i]+left) + 2*math.Sinh(u[i]) - rhoF[i]
			if !finite(val) {
				return math.Inf(1), false
			}
			dst[i] = val
			sum += val * val
		}
		norm := math.Sqrt(sum)
		return norm, finite(norm)
	}

	norm, ok := evalPBResidual(resPB, phi)
	if !ok {
		return OraiPNPResult{}, fmt.Errorf("conjectures: initial PB residual overflow for fixedCharge %g", fixedCharge)
	}
	newtonOK := norm <= 1e-12
	for iter := 0; iter < 60 && !newtonOK; iter++ {
		for i := 0; i < n; i++ {
			deg := 2.0
			if i == 0 || i == n-1 {
				deg = 1.0
			}
			diag[i] = c*deg + 2.0*math.Cosh(phi[i])
			if i > 0 {
				sub[i] = -c
			}
			if i < n-1 {
				sup[i] = -c
			}
			step[i] = -resPB[i]
		}
		if !solveTridiag(sub, diag, sup, step) {
			break
		}
		alpha := 1.0
		accepted := false
		for bt := 0; bt < 40; bt++ {
			for i := 0; i < n; i++ {
				trial[i] = phi[i] + alpha*step[i]
			}
			tn, tok := evalPBResidual(trialRes, trial)
			if tok && tn < norm {
				copy(phi, trial)
				copy(resPB, trialRes)
				norm = tn
				accepted = true
				break
			}
			alpha *= 0.5
		}
		if !accepted {
			break
		}
		if norm <= 1e-12 {
			newtonOK = true
		}
	}

	op, err := water.NewPNP1D(n, length, lambda, dPos, dNeg, rhoF)
	if err != nil {
		return OraiPNPResult{}, fmt.Errorf("conjectures: NewPNP1D: %w", err)
	}

	u := make([]float64, op.Dim())
	posSum, negSum := 0.0, 0.0
	for i := 0; i < n; i++ {
		cp := math.Exp(-phi[i])
		cm := math.Exp(phi[i])
		if !finite(phi[i]) || !finite(cp) || !finite(cm) {
			return OraiPNPResult{}, fmt.Errorf("conjectures: non-finite equilibrium state for fixedCharge %g", fixedCharge)
		}
		u[i] = phi[i]
		u[n+i] = cp
		u[2*n+i] = cm
		posSum += cp
		negSum += cm
	}

	res := make([]float64, op.Dim())
	if err := op.Residual(res, u); err != nil {
		return OraiPNPResult{}, fmt.Errorf("conjectures: PNP1D.Residual: %w", err)
	}
	resSq := 0.0
	for _, v := range res {
		resSq += v * v
	}
	resNorm := math.Sqrt(resSq)

	jp, jm, err := op.FaceFluxes(u)
	if err != nil {
		return OraiPNPResult{}, fmt.Errorf("conjectures: PNP1D.FaceFluxes: %w", err)
	}
	maxEqFlux := 0.0
	for _, v := range jp {
		if a := math.Abs(v); a > maxEqFlux {
			maxEqFlux = a
		}
	}
	for _, v := range jm {
		if a := math.Abs(v); a > maxEqFlux {
			maxEqFlux = a
		}
	}

	converged := newtonOK && finite(resNorm) && finite(maxEqFlux) && resNorm < 1e-10 && maxEqFlux < 1e-10
	return OraiPNPResult{
		FixedCharge:  fixedCharge,
		ResidualNorm: resNorm,
		MaxEqFlux:    maxEqFlux,
		Converged:    converged,
		PosConcMean:  posSum / float64(n),
		NegConcMean:  negSum / float64(n),
	}, nil
}

// solveTridiag solves a tridiagonal system in place using the Thomas algorithm.
// rhs is overwritten with the solution. diag is modified.
func solveTridiag(sub, diag, sup, rhs []float64) bool {
	n := len(diag)
	if n == 0 {
		return false
	}
	for i := 1; i < n; i++ {
		if diag[i-1] == 0 || !finite(diag[i-1]) {
			return false
		}
		w := sub[i] / diag[i-1]
		diag[i] -= w * sup[i-1]
		rhs[i] -= w * rhs[i-1]
	}
	if diag[n-1] == 0 || !finite(diag[n-1]) {
		return false
	}
	rhs[n-1] /= diag[n-1]
	for i := n - 2; i >= 0; i-- {
		rhs[i] = (rhs[i] - sup[i]*rhs[i+1]) / diag[i]
		if !finite(rhs[i]) {
			return false
		}
	}
	return finite(rhs[n-1])
}
