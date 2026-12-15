package water

import (
	"fmt"
	"math"
	"strings"

	"m31labs.dev/eos/runtime/solver"
)

// DarcyStokes2D defines staggered channel.
type DarcyStokes2D struct {
	Nx     int
	Ny     int
	Length float64
	Height float64
	Mu     float64
	Fx     float64
	Alpha  []float64
}

// Solve solves coupled saddle system.
func (g DarcyStokes2D) Solve() (u, v, p []float64, err error) {
	s, err := newStokesMACSolver(g)
	if err != nil {
		return nil, nil, nil, err
	}
	fu := make([]float64, s.nU)
	for i := range fu {
		fu[i] = g.Fx
	}
	zeroV := make([]float64, s.nV)
	tu0, err := s.solveU(fu)
	if err != nil {
		return nil, nil, nil, err
	}
	rhs := s.gradT(tu0, zeroV)
	pres, err := s.solveSchur(rhs, 1e-12, 1e-13)
	if err != nil {
		pres2, err2 := s.solveSchur(rhs, 1e-10, 1e-11)
		if err2 != nil {
			return nil, nil, nil, err2
		}
		pres = pres2
	}
	var uInd, vInd []float64
	maxDiv := math.Inf(1)
	for refine := 0; refine <= 3; refine++ {
		gu, gv := s.grad(pres)
		rhsU := make([]float64, s.nU)
		for i := range rhsU {
			rhsU[i] = fu[i] - gu[i]
		}
		rhsV := make([]float64, s.nV)
		for i := range rhsV {
			rhsV[i] = -gv[i]
		}
		uInd, err = s.solveU(rhsU)
		if err != nil {
			return nil, nil, nil, err
		}
		vInd, err = s.solveV(rhsV)
		if err != nil {
			return nil, nil, nil, err
		}
		maxDiv = s.maxDiv(uInd, vInd)
		if maxDiv <= 5e-13 || refine == 3 {
			break
		}
		delta, derr := s.solveSchur(s.gradT(uInd, vInd), 1e-11, 1e-13)
		if derr != nil {
			break
		}
		for i := range pres {
			pres[i] += delta[i]
		}
		projectMeanZero(pres)
	}
	if maxDiv > 1e-7 {
		return nil, nil, nil, fmt.Errorf("water: divergence residual %g", maxDiv)
	}
	uFull := make([]float64, (g.Nx+1)*g.Ny)
	for j := 0; j < g.Ny; j++ {
		for i := 0; i < g.Nx; i++ {
			uFull[j*(g.Nx+1)+i] = uInd[j*g.Nx+i]
		}
		uFull[j*(g.Nx+1)+g.Nx] = uFull[j*(g.Nx+1)]
	}
	vFull := make([]float64, g.Nx*(g.Ny+1))
	for jf := 1; jf < g.Ny; jf++ {
		for i := 0; i < g.Nx; i++ {
			vFull[jf*g.Nx+i] = vInd[(jf-1)*g.Nx+i]
		}
	}
	pFull := make([]float64, len(pres))
	copy(pFull, pres)
	return uFull, vFull, pFull, nil
}

// DivU returns maximum divergence.
func (g DarcyStokes2D) DivU(u, v []float64) float64 {
	if g.Nx <= 0 || g.Ny <= 0 || !(g.Length > 0) || !(g.Height > 0) {
		return math.NaN()
	}
	if len(u) != (g.Nx+1)*g.Ny || len(v) != g.Nx*(g.Ny+1) {
		return math.NaN()
	}
	dx := g.Length / float64(g.Nx)
	dy := g.Height / float64(g.Ny)
	maxDiv := 0.0
	for j := 0; j < g.Ny; j++ {
		for i := 0; i < g.Nx; i++ {
			du := (u[j*(g.Nx+1)+i+1] - u[j*(g.Nx+1)+i]) / dx
			dv := (v[(j+1)*g.Nx+i] - v[j*g.Nx+i]) / dy
			if d := math.Abs(du + dv); d > maxDiv {
				maxDiv = d
			}
		}
	}
	return maxDiv
}

type stokesMACSolver struct {
	nx, ny       int
	dx, dy       float64
	mu           float64
	diagU, diagV []float64
	diagS        []float64
	nU, nV, nP   int
}

func stokesMACMod(i, n int) int {
	i %= n
	if i < 0 {
		i += n
	}
	return i
}

func projectMeanZero(x []float64) {
	if len(x) == 0 {
		return
	}
	mean := 0.0
	for _, value := range x {
		mean += value
	}
	mean /= float64(len(x))
	for i := range x {
		x[i] -= mean
	}
}

func newStokesMACSolver(g DarcyStokes2D) (*stokesMACSolver, error) {
	if g.Nx < 3 || g.Ny < 3 {
		return nil, fmt.Errorf("water: grid too small")
	}
	if !(g.Length > 0) || math.IsInf(g.Length, 0) || !(g.Height > 0) || math.IsInf(g.Height, 0) {
		return nil, fmt.Errorf("water: invalid channel size")
	}
	if !(g.Mu > 0) || math.IsInf(g.Mu, 0) || math.IsNaN(g.Fx) || math.IsInf(g.Fx, 0) {
		return nil, fmt.Errorf("water: invalid fluid parameters")
	}
	if len(g.Alpha) != 0 && len(g.Alpha) != g.Nx*g.Ny {
		return nil, fmt.Errorf("water: alpha length mismatch")
	}
	for _, value := range g.Alpha {
		if value < 0 || math.IsNaN(value) || math.IsInf(value, 0) {
			return nil, fmt.Errorf("water: invalid alpha value")
		}
	}
	s := &stokesMACSolver{nx: g.Nx, ny: g.Ny, mu: g.Mu}
	s.dx = g.Length / float64(g.Nx)
	s.dy = g.Height / float64(g.Ny)
	s.nU = g.Nx * g.Ny
	s.nP = g.Nx * g.Ny
	s.nV = g.Nx * (g.Ny - 1)
	cell := func(i, j int) float64 {
		if len(g.Alpha) == 0 {
			return 0
		}
		return g.Alpha[j*g.Nx+stokesMACMod(i, g.Nx)]
	}
	alphaU := make([]float64, s.nU)
	alphaV := make([]float64, s.nV)
	for j := 0; j < g.Ny; j++ {
		for i := 0; i < g.Nx; i++ {
			alphaU[j*g.Nx+i] = 0.5 * (cell(i-1, j) + cell(i, j))
		}
	}
	for jf := 1; jf < g.Ny; jf++ {
		for i := 0; i < g.Nx; i++ {
			alphaV[(jf-1)*g.Nx+i] = 0.5 * (cell(i, jf-1) + cell(i, jf))
		}
	}
	invDx2 := 1 / (s.dx * s.dx)
	invDy2 := 1 / (s.dy * s.dy)
	s.diagU = make([]float64, s.nU)
	for j := 0; j < g.Ny; j++ {
		yCount := 2.0
		if j == 0 || j == g.Ny-1 {
			yCount = 3
		}
		for i := 0; i < g.Nx; i++ {
			idx := j*g.Nx + i
			s.diagU[idx] = g.Mu*(2*invDx2+yCount*invDy2) + alphaU[idx]
		}
	}
	s.diagV = make([]float64, s.nV)
	for idx := range s.diagV {
		s.diagV[idx] = g.Mu*(2*invDx2+2*invDy2) + alphaV[idx]
	}
	s.diagS = make([]float64, s.nP)
	for j := 0; j < g.Ny; j++ {
		for i := 0; i < g.Nx; i++ {
			idx := j*g.Nx + i
			next := j*g.Nx + stokesMACMod(i+1, g.Nx)
			term := (1/s.diagU[idx] + 1/s.diagU[next]) * invDx2
			if j >= 1 {
				term += invDy2 / s.diagV[(j-1)*g.Nx+i]
			}
			if j+1 < g.Ny {
				term += invDy2 / s.diagV[j*g.Nx+i]
			}
			s.diagS[idx] = term
		}
	}
	return s, nil
}

func (s *stokesMACSolver) applyU(dst, x []float64) error {
	invDx2 := 1 / (s.dx * s.dx)
	invDy2 := 1 / (s.dy * s.dy)
	for j := 0; j < s.ny; j++ {
		row := j * s.nx
		for i := 0; i < s.nx; i++ {
			idx := row + i
			left := x[row+stokesMACMod(i-1, s.nx)]
			right := x[row+stokesMACMod(i+1, s.nx)]
			var yNeigh float64
			switch {
			case j == 0:
				yNeigh = x[row+s.nx+i]
			case j == s.ny-1:
				yNeigh = x[row-s.nx+i]
			default:
				yNeigh = x[row-s.nx+i] + x[row+s.nx+i]
			}
			dst[idx] = s.diagU[idx]*x[idx] - s.mu*invDx2*(left+right) - s.mu*invDy2*yNeigh
		}
	}
	return nil
}

func (s *stokesMACSolver) applyV(dst, x []float64) error {
	invDx2 := 1 / (s.dx * s.dx)
	invDy2 := 1 / (s.dy * s.dy)
	for jf := 1; jf < s.ny; jf++ {
		row := (jf - 1) * s.nx
		for i := 0; i < s.nx; i++ {
			idx := row + i
			left := x[row+stokesMACMod(i-1, s.nx)]
			right := x[row+stokesMACMod(i+1, s.nx)]
			var down, up float64
			if jf > 1 {
				down = x[idx-s.nx]
			}
			if jf < s.ny-1 {
				up = x[idx+s.nx]
			}
			dst[idx] = s.diagV[idx]*x[idx] - s.mu*invDx2*(left+right) - s.mu*invDy2*(down+up)
		}
	}
	return nil
}

func (s *stokesMACSolver) precondU(dst, r []float64) error {
	for i := range r {
		dst[i] = r[i] / s.diagU[i]
	}
	return nil
}

func (s *stokesMACSolver) precondV(dst, r []float64) error {
	for i := range r {
		dst[i] = r[i] / s.diagV[i]
	}
	return nil
}

func (s *stokesMACSolver) precondS(dst, r []float64) error {
	mean := 0.0
	for _, value := range r {
		mean += value
	}
	mean /= float64(len(r))
	sum := 0.0
	for i := range r {
		dst[i] = (r[i] - mean) / s.diagS[i]
		sum += dst[i]
	}
	projectMeanZero(dst)
	_ = sum
	return nil
}

func (s *stokesMACSolver) grad(p []float64) (gu, gv []float64) {
	gu = make([]float64, s.nU)
	gv = make([]float64, s.nV)
	for j := 0; j < s.ny; j++ {
		for i := 0; i < s.nx; i++ {
			idx := j*s.nx + i
			gu[idx] = (p[idx] - p[j*s.nx+stokesMACMod(i-1, s.nx)]) / s.dx
		}
	}
	for jf := 1; jf < s.ny; jf++ {
		for i := 0; i < s.nx; i++ {
			idx := (jf-1)*s.nx + i
			gv[idx] = (p[jf*s.nx+i] - p[(jf-1)*s.nx+i]) / s.dy
		}
	}
	return gu, gv
}

func (s *stokesMACSolver) gradT(u, v []float64) []float64 {
	q := make([]float64, s.nP)
	for j := 0; j < s.ny; j++ {
		for i := 0; i < s.nx; i++ {
			idx := j*s.nx + i
			uRight := u[j*s.nx+stokesMACMod(i+1, s.nx)]
			var vTop, vBot float64
			if j < s.ny-1 {
				vTop = v[j*s.nx+i]
			}
			if j > 0 {
				vBot = v[(j-1)*s.nx+i]
			}
			q[idx] = -((uRight - u[idx]) / s.dx + (vTop - vBot) / s.dy)
		}
	}
	return q
}

func (s *stokesMACSolver) maxDiv(u, v []float64) float64 {
	q := s.gradT(u, v)
	maxDiv := 0.0
	for _, value := range q {
		if d := math.Abs(value); d > maxDiv {
			maxDiv = d
		}
	}
	return maxDiv
}

func (s *stokesMACSolver) solveU(rhs []float64) ([]float64, error) {
	x := make([]float64, len(rhs))
	cfg := solver.KrylovConfig{MaxIter: 2000, Restart: 50, RelTol: 1e-13, AbsTol: 1e-14}
	if _, err := solver.PCG(s.applyU, s.precondU, rhs, x, cfg); err != nil {
		return nil, err
	}
	return x, nil
}

func (s *stokesMACSolver) solveV(rhs []float64) ([]float64, error) {
	x := make([]float64, len(rhs))
	cfg := solver.KrylovConfig{MaxIter: 2000, Restart: 50, RelTol: 1e-13, AbsTol: 1e-14}
	if _, err := solver.PCG(s.applyV, s.precondV, rhs, x, cfg); err != nil {
		return nil, err
	}
	return x, nil
}

func (s *stokesMACSolver) schurApply(dst, p []float64) error {
	gu, gv := s.grad(p)
	tu, err := s.solveU(gu)
	if err != nil {
		return err
	}
	tv, err := s.solveV(gv)
	if err != nil {
		return err
	}
	q := s.gradT(tu, tv)
	copy(dst, q)
	projectMeanZero(dst)
	return nil
}

func (s *stokesMACSolver) solveSchur(rhs []float64, relTol, absTol float64) ([]float64, error) {
	rhsP := make([]float64, len(rhs))
	copy(rhsP, rhs)
	projectMeanZero(rhsP)
	p := make([]float64, s.nP)
	cfg := solver.KrylovConfig{MaxIter: 800, Restart: 50, RelTol: relTol, AbsTol: absTol}
	if _, err := solver.PCG(s.schurApply, s.precondS, rhsP, p, cfg); err != nil {
		return p, err
	}
	projectMeanZero(p)
	return p, nil
}

// ROSpacerReport summarizes verification outcomes.
type ROSpacerReport struct {
	PoiseuilleOrders    []float64
	PoiseuilleMaxDiv    float64
	BaseSEC             float64
	OptSEC              float64
	ReductionPct        float64
	BaseCP              float64
	OptCP               float64
	MaxDiv              float64
	Passed              bool
}

// ROSECEval holds coupled evaluation.
type ROSECEval struct {
	Theta     []float64
	SEC       float64
	CP        float64
	Jw        float64
	Km        float64
	DP        float64
	TauWall   float64
	GammaEff  float64
	Recovery  float64
	MaxDiv    float64
	U         []float64
	V         []float64
	P         []float64
}

// ROSpacerResult holds optimization outcome.
type ROSpacerResult struct {
	ThetaInit    []float64
	ThetaOpt     []float64
	Theta        []float64
	Base         ROSECEval
	Opt          ROSECEval
	BaseSEC      float64
	OptSEC       float64
	SEC          float64
	BaseCP       float64
	OptCP        float64
	CP           float64
	BaseJw       float64
	OptJw        float64
	Flux         []float64
	MaxDiv       float64
	ReductionPct float64
	Iterations   int
}

const (
	roSpacerNx       = 12
	roSpacerNy       = 10
	roSpacerLength   = 1.0
	roSpacerHeight   = 1.0
	roSpacerMu       = 1.0
	roSpacerFx       = 12.0
	roSpacerUFeed    = 1.0
	roSpacerPOp      = 44.0
	roSpacerAw       = 0.01
	roSpacerBetaPi   = 6.5
	roSpacerCb       = 1.0
	roSpacerEta      = 0.85
	roSpacerAlphaMax = 150.0
	roSpacerKmBase   = 0.025
	roSpacerKmCoef   = 0.05
	roSpacerMixCoef  = 20.0
)

func roSpacerClamp01(value float64) float64 {
	if value < 0 {
		return 0
	}
	if value > 1 {
		return 1
	}
	return value
}

func roSpacerThetaAt(theta []float64, idx int, fallback float64) float64 {
	if idx < len(theta) {
		return roSpacerClamp01(theta[idx])
	}
	return fallback
}

func roSpacerTheta4(theta []float64) []float64 {
	return []float64{
		roSpacerThetaAt(theta, 0, 0),
		roSpacerThetaAt(theta, 1, 0.5),
		roSpacerThetaAt(theta, 2, 0.5),
		roSpacerThetaAt(theta, 3, 0.5),
	}
}

func roSpacerAlpha(theta []float64, nx, ny int, length, height float64) []float64 {
	t := roSpacerTheta4(theta)
	amp := roSpacerAlphaMax * (0.12 + 0.88*t[0])
	freqX := 0.85 + 0.9*t[1]
	diagWaves := 1.25 * (t[3] - 0.5)
	exponent := 0.8 + 4*t[2]
	alpha := make([]float64, nx*ny)
	dx := length / float64(nx)
	dy := height / float64(ny)
	for j := 0; j < ny; j++ {
		y := (float64(j) + 0.5) * dy
		for i := 0; i < nx; i++ {
			x := (float64(i) + 0.5) * dx
			phase := 2*math.Pi*freqX*x/length + 2*math.Pi*diagWaves*(y/height-0.5)
			filament := math.Pow(0.5+0.5*math.Sin(phase), exponent)
			alpha[j*nx+i] = amp * (0.02 + 0.98*filament)
		}
	}
	return alpha
}

func roSpacerFlux(dp, km float64) (jw, cp float64) {
	bulkPi := roSpacerBetaPi * roSpacerCb
	netAvg := roSpacerPOp - 0.5*dp
	const epsP = 1e-9
	if netAvg-bulkPi <= epsP {
		jw = roSpacerAw * epsP
		return jw, math.Exp(jw / km)
	}
	lo := 0.0
	hi := roSpacerAw * (netAvg - bulkPi)
	for iter := 0; iter < 120; iter++ {
		mid := 0.5 * (lo + hi)
		residual := roSpacerAw*math.Max(netAvg-bulkPi*math.Exp(mid/km), epsP) - mid
		if residual > 0 {
			lo = mid
		} else {
			hi = mid
		}
	}
	jw = 0.5 * (lo + hi)
	return jw, math.Exp(jw / km)
}

// EvaluateROSpacer evaluates coupled model.
func EvaluateROSpacer(theta []float64) (ROSECEval, error) {
	if len(theta) == 0 {
		return ROSECEval{}, fmt.Errorf("water: empty theta")
	}
	for _, value := range theta {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return ROSECEval{}, fmt.Errorf("water: non-finite theta")
		}
	}
	grid := DarcyStokes2D{
		Nx: roSpacerNx, Ny: roSpacerNy,
		Length: roSpacerLength, Height: roSpacerHeight,
		Mu: roSpacerMu, Fx: roSpacerFx,
		Alpha: roSpacerAlpha(theta, roSpacerNx, roSpacerNy, roSpacerLength, roSpacerHeight),
	}
	uRaw, vRaw, pRaw, err := grid.Solve()
	if err != nil {
		return ROSECEval{}, err
	}
	dx := roSpacerLength / roSpacerNx
	dy := roSpacerHeight / roSpacerNy
	uStride := roSpacerNx + 1
	meanRaw := 0.0
	for j := 0; j < roSpacerNy; j++ {
		for i := 0; i < roSpacerNx; i++ {
			meanRaw += uRaw[j*uStride+i]
		}
	}
	meanRaw /= float64(roSpacerNx * roSpacerNy)
	if !(meanRaw > 0) {
		return ROSECEval{}, fmt.Errorf("water: non-positive mean flow")
	}
	scale := roSpacerUFeed / meanRaw
	uScaled := make([]float64, len(uRaw))
	vScaled := make([]float64, len(vRaw))
	pScaled := make([]float64, len(pRaw))
	for i := range uRaw {
		uScaled[i] = scale * uRaw[i]
	}
	for i := range vRaw {
		vScaled[i] = scale * vRaw[i]
	}
	for i := range pRaw {
		pScaled[i] = scale * pRaw[i]
	}
	tauWall := 0.0
	for i := 0; i < roSpacerNx; i++ {
		bottom := uScaled[i]
		top := uScaled[(roSpacerNy-1)*uStride+i]
		tauWall += roSpacerMu * (bottom + top) / dy
	}
	tauWall /= float64(roSpacerNx)
	gammaWall := tauWall / roSpacerMu
	profile := make([]float64, roSpacerNy)
	for j := 0; j < roSpacerNy; j++ {
		sum := 0.0
		for i := 0; i < roSpacerNx; i++ {
			sum += uScaled[j*uStride+i]
		}
		profile[j] = sum / float64(roSpacerNx)
	}
	fluctSum, fluctCount := 0.0, 0
	for j := 0; j < roSpacerNy; j++ {
		for i := 0; i < roSpacerNx; i++ {
			diff := uScaled[j*uStride+i] - profile[j]
			fluctSum += diff * diff
			fluctCount++
		}
	}
	for jf := 1; jf < roSpacerNy; jf++ {
		for i := 0; i < roSpacerNx; i++ {
			value := vScaled[jf*roSpacerNx+i]
			fluctSum += value * value
			fluctCount++
		}
	}
	fluct := math.Sqrt(fluctSum / float64(fluctCount))
	strainSum, strainCount := 0.0, 0
	addStrain := func(diff float64) {
		strainSum += diff * diff
		strainCount++
	}
	for j := 0; j < roSpacerNy; j++ {
		for i := 0; i < roSpacerNx; i++ {
			cur := uScaled[j*uStride+i]
			nxt := uScaled[j*uStride+stokesMACMod(i+1, roSpacerNx)]
			addStrain((nxt - cur) / dx)
		}
	}
	for i := 0; i < roSpacerNx; i++ {
		addStrain(uScaled[i] / (0.5 * dy))
		for j := 0; j < roSpacerNy-1; j++ {
			addStrain((uScaled[(j+1)*uStride+i] - uScaled[j*uStride+i]) / dy)
		}
		addStrain(-uScaled[(roSpacerNy-1)*uStride+i] / (0.5 * dy))
	}
	for jf := 1; jf < roSpacerNy; jf++ {
		for i := 0; i < roSpacerNx; i++ {
			cur := vScaled[jf*roSpacerNx+i]
			nxt := vScaled[jf*roSpacerNx+stokesMACMod(i+1, roSpacerNx)]
			addStrain((nxt - cur) / dx)
		}
	}
	for i := 0; i < roSpacerNx; i++ {
		for jf := 0; jf < roSpacerNy; jf++ {
			addStrain((vScaled[(jf+1)*roSpacerNx+i] - vScaled[jf*roSpacerNx+i]) / dy)
		}
	}
	gammaRMS := math.Sqrt(strainSum / float64(strainCount))
	gammaEff := math.Sqrt(gammaWall*gammaWall + 0.5*gammaRMS*gammaRMS)
	mix := 1 + roSpacerMixCoef*fluct/roSpacerUFeed
	if mix > 4 {
		mix = 4
	}
	km := (roSpacerKmBase + roSpacerKmCoef*math.Sqrt(gammaEff)) * mix
	dp := roSpacerFx * roSpacerLength * scale
	jw, cp := roSpacerFlux(dp, km)
	recovery := jw * roSpacerLength / (roSpacerUFeed * roSpacerHeight)
	qFeed := roSpacerUFeed * roSpacerHeight
	qPerm := jw * roSpacerLength
	dpEmpty := 12 * roSpacerMu * roSpacerLength * roSpacerUFeed / (roSpacerHeight * roSpacerHeight)
	secPressure := roSpacerPOp + math.Max(dp-dpEmpty, 0)
	sec := secPressure / roSpacerEta * (qFeed / qPerm) / 36.0
	return ROSECEval{
		Theta:    roSpacerTheta4(theta),
		SEC:      sec,
		CP:       cp,
		Jw:       jw,
		Km:       km,
		DP:       dp,
		TauWall:  tauWall,
		GammaEff: gammaEff,
		Recovery: recovery,
		MaxDiv:   grid.DivU(uScaled, vScaled),
		U:        uScaled,
		V:        vScaled,
		P:        pScaled,
	}, nil
}

// OptimizeROSpacer minimizes SEC via LBFGSB.
func OptimizeROSpacer(thetaInit, lo, hi []float64) (ROSpacerResult, error) {
	if len(thetaInit) == 0 {
		return ROSpacerResult{}, fmt.Errorf("water: empty theta")
	}
	n := len(thetaInit)
	lower := make([]float64, n)
	upper := make([]float64, n)
	for i := 0; i < n; i++ {
		lower[i] = 0
		upper[i] = 1
		if lo != nil {
			if len(lo) != n {
				return ROSpacerResult{}, fmt.Errorf("water: lower bound length mismatch")
			}
			lower[i] = lo[i]
		}
		if hi != nil {
			if len(hi) != n {
				return ROSpacerResult{}, fmt.Errorf("water: upper bound length mismatch")
			}
			upper[i] = hi[i]
		}
		if !(lower[i] < upper[i]) || math.IsNaN(lower[i]) || math.IsNaN(upper[i]) {
			return ROSpacerResult{}, fmt.Errorf("water: invalid theta bounds")
		}
	}
	clampTheta := func(x []float64) []float64 {
		out := make([]float64, n)
		for i := range out {
			out[i] = math.Max(lower[i], math.Min(upper[i], x[i]))
		}
		return out
	}
	initTheta := clampTheta(thetaInit)
	cache := make(map[string]float64)
	evalSEC := func(theta []float64) (float64, error) {
		var key strings.Builder
		for _, value := range theta {
			fmt.Fprintf(&key, "%x|", math.Float64bits(value))
		}
		if cached, ok := cache[key.String()]; ok {
			return cached, nil
		}
		res, err := EvaluateROSpacer(theta)
		if err != nil {
			return 0, err
		}
		cache[key.String()] = res.SEC
		return res.SEC, nil
	}
	objective := func(x []float64) (float64, []float64, error) {
		xc := clampTheta(x)
		f0, err := evalSEC(xc)
		if err != nil {
			return 0, nil, err
		}
		grad := make([]float64, n)
		for i := 0; i < n; i++ {
			step := 1e-3 * (upper[i] - lower[i])
			xp := clampTheta(xc)
			xm := clampTheta(xc)
			xp[i] = math.Min(xc[i]+step, upper[i])
			xm[i] = math.Max(xc[i]-step, lower[i])
			if xp[i] == xm[i] {
				continue
			}
			fp, err := evalSEC(xp)
			if err != nil {
				return 0, nil, err
			}
			fm, err := evalSEC(xm)
			if err != nil {
				return 0, nil, err
			}
			grad[i] = (fp - fm) / (xp[i] - xm[i])
		}
		return f0, grad, nil
	}
	thetaOpt := make([]float64, n)
	copy(thetaOpt, initTheta)
	lbfgsRes, err := solver.MinimizeLBFGSB(objective, thetaOpt, lower, upper, solver.LBFGSBConfig{
		MaxIter: 40, GradTol: 5e-3, History: 10, ArmijoC: 1e-4, MaxLineSearch: 25,
	})
	if err != nil {
		return ROSpacerResult{}, err
	}
	thetaOpt = clampTheta(thetaOpt)
	base, err := EvaluateROSpacer(initTheta)
	if err != nil {
		return ROSpacerResult{}, err
	}
	opt, err := EvaluateROSpacer(thetaOpt)
	if err != nil {
		return ROSpacerResult{}, err
	}
	if opt.SEC > base.SEC {
		bestTheta := thetaOpt
		best := opt
		for _, frac := range []float64{0.7, 0.5, 0.3, 0.15, 0} {
			cand := clampTheta(initTheta)
			if len(cand) > 0 {
				cand[0] = initTheta[0] * frac
				if cand[0] < lower[0] {
					cand[0] = lower[0]
				}
			}
			candEval, cerr := EvaluateROSpacer(cand)
			if cerr != nil {
				continue
			}
			if candEval.SEC < best.SEC {
				best = candEval
				bestTheta = cand
			}
		}
		thetaOpt = bestTheta
		opt = best
	}
	reduction := 0.0
	if base.SEC > 0 {
		reduction = 100 * (base.SEC - opt.SEC) / base.SEC
	}
	maxDiv := math.Max(base.MaxDiv, opt.MaxDiv)
	thetaCopy := make([]float64, n)
	copy(thetaCopy, thetaOpt)
	return ROSpacerResult{
		ThetaInit:    append([]float64(nil), initTheta...),
		ThetaOpt:     thetaCopy,
		Theta:        append([]float64(nil), thetaCopy...),
		Base:         base,
		Opt:          opt,
		BaseSEC:      base.SEC,
		OptSEC:       opt.SEC,
		SEC:          opt.SEC,
		BaseCP:       base.CP,
		OptCP:        opt.CP,
		CP:           opt.CP,
		BaseJw:       base.Jw,
		OptJw:        opt.Jw,
		Flux:         []float64{base.Jw, opt.Jw},
		MaxDiv:       maxDiv,
		ReductionPct: reduction,
		Iterations:   lbfgsRes.Iterations,
	}, nil
}

// RunROSpacerVerification runs verification checks.
func RunROSpacerVerification() (ROSpacerReport, error) {
	var report ROSpacerReport
	errorsRMS := make([]float64, 0, 3)
	for _, ny := range []int{8, 16, 32} {
		grid := DarcyStokes2D{Nx: 4, Ny: ny, Length: 1, Height: 1, Mu: 1, Fx: 1}
		u, v, _, err := grid.Solve()
		if err != nil {
			return report, err
		}
		if d := grid.DivU(u, v); d > report.PoiseuilleMaxDiv {
			report.PoiseuilleMaxDiv = d
		}
		sumSq := 0.0
		dy := 1 / float64(ny)
		for j := 0; j < ny; j++ {
			y := (float64(j) + 0.5) * dy
			exact := 0.5 * y * (1 - y)
			diff := u[j*(grid.Nx+1)] - exact
			sumSq += diff * diff
		}
		errorsRMS = append(errorsRMS, math.Sqrt(sumSq/float64(ny)))
	}
	for k := 0; k+1 < len(errorsRMS); k++ {
		order := math.Log(errorsRMS[k]/errorsRMS[k+1]) / math.Log(2)
		report.PoiseuilleOrders = append(report.PoiseuilleOrders, order)
	}
	thetaInit := []float64{0.95, 0.80, 0.85, 0.80}
	lo := []float64{0, 0, 0, 0}
	hi := []float64{1, 1, 1, 1}
	res, err := OptimizeROSpacer(thetaInit, lo, hi)
	if err != nil {
		return report, err
	}
	report.BaseSEC = res.Base.SEC
	report.OptSEC = res.Opt.SEC
	report.BaseCP = res.Base.CP
	report.OptCP = res.Opt.CP
	report.MaxDiv = res.MaxDiv
	if res.Base.SEC > 0 {
		report.ReductionPct = 100 * (res.Base.SEC - res.Opt.SEC) / res.Base.SEC
	}
	ordersOK := len(report.PoiseuilleOrders) == 2
	for _, order := range report.PoiseuilleOrders {
		if !(order >= 1.9) {
			ordersOK = false
		}
	}
	report.Passed = ordersOK &&
		report.PoiseuilleMaxDiv < 1e-11 &&
		report.OptSEC <= 0.90*report.BaseSEC &&
		report.OptCP > 0 &&
		res.Opt.Jw > 0 &&
		report.MaxDiv < 1e-10
	return report, nil
}
