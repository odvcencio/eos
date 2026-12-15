package ocean

import (
	"fmt"
	"math"
)

const dryTol = 1e-14

// ShallowWater1D holds one-dimensional shallow-water state.
type ShallowWater1D struct {
	N       int
	Length  float64
	Gravity float64
	Bed     []float64
	H       []float64
	Q       []float64
}

func isFinite(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

// NewShallowWater1D creates a validated shallow-water state.
func NewShallowWater1D(n int, length, gravity float64, bed, eta, u []float64) (*ShallowWater1D, error) {
	if n <= 0 {
		return nil, fmt.Errorf("ocean: n must be positive")
	}
	if length <= 0 || !isFinite(length) {
		return nil, fmt.Errorf("ocean: invalid length")
	}
	if gravity <= 0 || !isFinite(gravity) {
		return nil, fmt.Errorf("ocean: invalid gravity")
	}
	if len(bed) != n {
		return nil, fmt.Errorf("ocean: bed length mismatch")
	}
	if len(eta) != n {
		return nil, fmt.Errorf("ocean: eta length mismatch")
	}
	if len(u) != 0 && len(u) != n {
		return nil, fmt.Errorf("ocean: velocity length mismatch")
	}
	s := &ShallowWater1D{
		N:       n,
		Length:  length,
		Gravity: gravity,
		Bed:     make([]float64, n),
		H:       make([]float64, n),
		Q:       make([]float64, n),
	}
	for i := 0; i < n; i++ {
		ui := 0.0
		if len(u) == n {
			ui = u[i]
		}
		if !isFinite(bed[i]) || !isFinite(eta[i]) || !isFinite(ui) {
			return nil, fmt.Errorf("ocean: non-finite input")
		}
		s.Bed[i] = bed[i]
		s.H[i] = math.Max(0, eta[i]-bed[i])
		s.Q[i] = s.H[i] * ui
	}
	return s, nil
}

func (s *ShallowWater1D) velocity(i int) float64 {
	if s.H[i] <= dryTol {
		return 0
	}
	return s.Q[i] / s.H[i]
}

func (s *ShallowWater1D) maxWaveSpeed() float64 {
	m := 0.0
	for i := 0; i < s.N; i++ {
		if s.H[i] <= 0 {
			continue
		}
		sp := math.Abs(s.velocity(i)) + math.Sqrt(s.Gravity*s.H[i])
		if sp > m {
			m = sp
		}
	}
	return m
}

// Step advances the state by dt.
func (s *ShallowWater1D) Step(dt float64) error {
	if s == nil {
		return fmt.Errorf("ocean: nil state")
	}
	if dt < 0 || !isFinite(dt) {
		return fmt.Errorf("ocean: invalid dt")
	}
	if s.N <= 0 || len(s.Bed) != s.N || len(s.H) != s.N || len(s.Q) != s.N {
		return fmt.Errorf("ocean: state length mismatch")
	}
	if s.Length <= 0 || !isFinite(s.Length) || s.Gravity <= 0 || !isFinite(s.Gravity) {
		return fmt.Errorf("ocean: invalid parameters")
	}
	if dt == 0 {
		return nil
	}
	n := s.N
	dx := s.Length / float64(n)
	g := s.Gravity
	u := make([]float64, n)
	for i := 0; i < n; i++ {
		u[i] = s.velocity(i)
	}
	nf := n + 1
	hL := make([]float64, nf)
	hR := make([]float64, nf)
	uL := make([]float64, nf)
	uR := make([]float64, nf)
	qL := make([]float64, nf)
	qR := make([]float64, nf)
	aF := make([]float64, nf)
	fluxH := make([]float64, nf)
	for f := 0; f <= n; f++ {
		var bedL, bedR, hCellL, hCellR, uCellL, uCellR float64
		if f == 0 {
			bedL = s.Bed[0]
			hCellL = s.H[0]
			uCellL = -u[0]
		} else {
			bedL = s.Bed[f-1]
			hCellL = s.H[f-1]
			uCellL = u[f-1]
		}
		if f == n {
			bedR = s.Bed[n-1]
			hCellR = s.H[n-1]
			uCellR = -u[n-1]
		} else {
			bedR = s.Bed[f]
			hCellR = s.H[f]
			uCellR = u[f]
		}
		bStar := math.Max(bedL, bedR)
		hl := math.Max(0, hCellL+bedL-bStar)
		hr := math.Max(0, hCellR+bedR-bStar)
		ul := 0.0
		if hl > 0 {
			ul = uCellL
		}
		ur := 0.0
		if hr > 0 {
			ur = uCellR
		}
		ql := hl * ul
		qr := hr * ur
		a := math.Max(math.Abs(ul)+math.Sqrt(g*hl), math.Abs(ur)+math.Sqrt(g*hr))
		hL[f] = hl
		hR[f] = hr
		uL[f] = ul
		uR[f] = ur
		qL[f] = ql
		qR[f] = qr
		aF[f] = a
		fluxH[f] = 0.5*(ql+qr) - 0.5*a*(hr-hl)
	}
	newH := make([]float64, n)
	newQ := make([]float64, n)
	ratio := dt / dx
	for i := 0; i < n; i++ {
		// Effective momentum fluxes include the Audusse correction
		// 0.5*g*(H[i]^2 - hFace^2) on the cell side of each face.
		// Algebraically combining it with the Rusanov pressure term
		// 0.25*g*(hL^2+hR^2) gives the expressions below, so a lake
		// at rest has identical left and right effective pressures.
		effR := 0.5*(qL[i+1]*uL[i+1]+qR[i+1]*uR[i+1]) - 0.5*aF[i+1]*(qR[i+1]-qL[i+1]) + 0.25*g*(hR[i+1]*hR[i+1]-hL[i+1]*hL[i+1]) + 0.5*g*s.H[i]*s.H[i]
		effL := 0.5*(qL[i]*uL[i]+qR[i]*uR[i]) - 0.5*aF[i]*(qR[i]-qL[i]) + 0.25*g*(hL[i]*hL[i]-hR[i]*hR[i]) + 0.5*g*s.H[i]*s.H[i]
		hnew := s.H[i] - ratio*(fluxH[i+1]-fluxH[i])
		qnew := s.Q[i] - ratio*(effR-effL)
		if hnew < 0 {
			hnew = 0
		}
		if hnew <= dryTol {
			qnew = 0
		}
		newH[i] = hnew
		newQ[i] = qnew
	}
	copy(s.H, newH)
	copy(s.Q, newQ)
	return nil
}

// MaxSpeed returns the maximum flow speed.
func (s *ShallowWater1D) MaxSpeed() float64 {
	if s == nil || s.N <= 0 {
		return 0
	}
	m := 0.0
	for i := 0; i < s.N && i < len(s.H) && i < len(s.Q); i++ {
		if s.H[i] <= dryTol {
			continue
		}
		sp := math.Abs(s.Q[i] / s.H[i])
		if sp > m {
			m = sp
		}
	}
	return m
}

// TotalMass returns total water mass.
func (s *ShallowWater1D) TotalMass() float64 {
	if s == nil || s.N <= 0 {
		return 0
	}
	dx := s.Length / float64(s.N)
	sum := 0.0
	for _, h := range s.H {
		sum += h
	}
	return sum * dx
}

// MinDepth returns the minimum depth.
func (s *ShallowWater1D) MinDepth() float64 {
	if s == nil || len(s.H) == 0 {
		return 0
	}
	m := s.H[0]
	for _, h := range s.H[1:] {
		if h < m {
			m = h
		}
	}
	return m
}

// CheckPowerConsistentFSI verifies mass-weighted power transfer.
func CheckPowerConsistentFSI(interp [][]float64, invMf, ms, uf, fs []float64) (float64, error) {
	if len(interp) == 0 || len(uf) == 0 || len(fs) == 0 {
		return 0, fmt.Errorf("ocean: empty FSI input")
	}
	rows := len(interp)
	cols := len(interp[0])
	if cols == 0 {
		return 0, fmt.Errorf("ocean: empty interpolation")
	}
	for _, row := range interp {
		if len(row) != cols {
			return 0, fmt.Errorf("ocean: ragged interpolation")
		}
		for _, v := range row {
			if !isFinite(v) {
				return 0, fmt.Errorf("ocean: non-finite interpolation")
			}
		}
	}
	for _, v := range uf {
		if !isFinite(v) {
			return 0, fmt.Errorf("ocean: non-finite fluid velocity")
		}
	}
	for _, v := range fs {
		if !isFinite(v) {
			return 0, fmt.Errorf("ocean: non-finite structure force")
		}
	}
	nf := len(uf)
	ns := len(fs)
	transposed := false
	if rows == ns && cols == nf {
		transposed = false
	} else if rows == nf && cols == ns {
		transposed = true
	} else {
		return 0, fmt.Errorf("ocean: interpolation dimension mismatch")
	}
	invFlat := false
	if len(invMf) == nf {
		invFlat = false
	} else if len(invMf) == nf*nf {
		invFlat = true
	} else {
		return 0, fmt.Errorf("ocean: invMf length mismatch")
	}
	msFlat := false
	if len(ms) == ns {
		msFlat = false
	} else if len(ms) == ns*ns {
		msFlat = true
	} else {
		return 0, fmt.Errorf("ocean: ms length mismatch")
	}
	for _, v := range invMf {
		if !isFinite(v) {
			return 0, fmt.Errorf("ocean: non-finite invMf")
		}
	}
	for _, v := range ms {
		if !isFinite(v) {
			return 0, fmt.Errorf("ocean: non-finite ms")
		}
	}
	getI := func(k, j int) float64 {
		if transposed {
			return interp[j][k]
		}
		return interp[k][j]
	}
	lhs := 0.0
	for k := 0; k < ns; k++ {
		sum := 0.0
		for j := 0; j < nf; j++ {
			sum += getI(k, j) * uf[j]
		}
		lhs += sum * fs[k]
	}
	msFs := make([]float64, ns)
	if msFlat {
		for k := 0; k < ns; k++ {
			sum := 0.0
			for l := 0; l < ns; l++ {
				sum += ms[k*ns+l] * fs[l]
			}
			msFs[k] = sum
		}
	} else {
		for k := 0; k < ns; k++ {
			msFs[k] = ms[k] * fs[k]
		}
	}
	tf := make([]float64, nf)
	for j := 0; j < nf; j++ {
		sum := 0.0
		for k := 0; k < ns; k++ {
			sum += getI(k, j) * msFs[k]
		}
		tf[j] = sum
	}
	rhs := 0.0
	if invFlat {
		for j := 0; j < nf; j++ {
			sum := 0.0
			for m := 0; m < nf; m++ {
				sum += invMf[j*nf+m] * tf[m]
			}
			rhs += uf[j] * sum
		}
	} else {
		for j := 0; j < nf; j++ {
			rhs += uf[j] * invMf[j] * tf[j]
		}
	}
	denom := math.Max(math.Abs(lhs), math.Abs(rhs))
	if denom == 0 {
		return 0, nil
	}
	return math.Abs(lhs - rhs) / denom, nil
}

// OceanReport stores verification results.
type OceanReport struct {
	LakeMaxSpeed float64
	MassRelErr   float64
	MinDepth     float64
	FSIPowerErr  float64
	Passed       bool
}

// RunOceanVerification runs lake-at-rest verification.
func RunOceanVerification() (OceanReport, error) {
	n := 64
	length := 1.0
	gravity := 9.81
	dx := length / float64(n)
	bed := make([]float64, n)
	eta := make([]float64, n)
	u := make([]float64, n)
	for i := 0; i < n; i++ {
		x := (float64(i) + 0.5) * dx
		d := x - 0.5
		bed[i] = 0.6 * math.Exp(-40*d*d)
		eta[i] = 1.0
	}
	sw, err := NewShallowWater1D(n, length, gravity, bed, eta, u)
	if err != nil {
		return OceanReport{}, err
	}
	initialMass := sw.TotalMass()
	speed := sw.maxWaveSpeed()
	if speed <= 0 {
		return OceanReport{}, fmt.Errorf("ocean: zero wave speed")
	}
	dt := 0.4 * dx / speed
	for step := 0; step < 100; step++ {
		if err := sw.Step(dt); err != nil {
			return OceanReport{}, err
		}
	}
	massRel := 0.0
	if initialMass != 0 {
		massRel = math.Abs(sw.TotalMass()-initialMass) / math.Abs(initialMass)
	}
	msBlock := []float64{1.7, 0.6, 2.3}
	interp := [][]float64{
		{0.25, 0.75, 0, 0, 0, 0},
		{0, 0, 0.6, 0.4, 0, 0},
		{0, 0, 0, 0, 0.9, 0.1},
	}
	ms := append([]float64(nil), msBlock...)
	invMf := make([]float64, 6)
	for j := 0; j < 6; j++ {
		invMf[j] = 1.0 / msBlock[j/2]
	}
	uf := []float64{0.3, -1.2, 2.0, 0.7, -0.5, 1.1}
	fs := []float64{1.4, -0.6, 0.9}
	fsiErr, err := CheckPowerConsistentFSI(interp, invMf, ms, uf, fs)
	if err != nil {
		return OceanReport{}, err
	}
	report := OceanReport{
		LakeMaxSpeed: sw.MaxSpeed(),
		MassRelErr:   massRel,
		MinDepth:     sw.MinDepth(),
		FSIPowerErr:  fsiErr,
	}
	report.Passed = report.LakeMaxSpeed < 1e-14 && report.MassRelErr < 1e-13 && report.MinDepth > 0 && report.FSIPowerErr < 1e-13
	return report, nil
}
