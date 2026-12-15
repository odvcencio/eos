package nedotrain

import (
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/nedo"
)

// SolverCurve is the per-iteration record of one solver run. It has iters+1
// points: the state before the first step and after every step.
type SolverCurve struct {
	Energy      []float64 `json:"energy"`
	GradNorm    []float64 `json:"grad_norm"`
	RelResidual []float64 `json:"rel_residual"`
}

// HangingSheetBench is the NeDO vs GD vs Jacobi-PCG hanging sheet result.
type HangingSheetBench struct {
	NumVertices int         `json:"num_vertices"`
	Iters       int         `json:"iters"`
	NeDO        SolverCurve `json:"nedo"`
	GD          SolverCurve `json:"gd"`
	JacobiPCG   SolverCurve `json:"jacobi_pcg"`
	NeDOPCG     *SolverCurve `json:"nedo_pcg,omitempty"`
}

// StiffnessPoint is one point of the stiffness generalization sweep.
type StiffnessPoint struct {
	Mu               float64 `json:"mu"`
	Lam              float64 `json:"lam"`
	EnergyInit       float64 `json:"energy_init"`
	EnergyFinal      float64 `json:"energy_final"`
	EnergyRatio      float64 `json:"energy_ratio"`
	FinalRelResidual float64 `json:"final_rel_residual"`
}

// MassPoint is one point of the mass generalization sweep.
type MassPoint struct {
	RhoMin           float64 `json:"rho_min"`
	RhoMax           float64 `json:"rho_max"`
	EnergyInit       float64 `json:"energy_init"`
	EnergyFinal      float64 `json:"energy_final"`
	EnergyRatio      float64 `json:"energy_ratio"`
	FinalRelResidual float64 `json:"final_rel_residual"`
}

// TetTwistBench is the zero-shot volumetric tet bar twist result.
type TetTwistBench struct {
	NumVertices int         `json:"num_vertices"`
	NumTets     int         `json:"num_tets"`
	TwistDeg    float64     `json:"twist_deg"`
	NeDO        SolverCurve `json:"nedo"`
	GD          SolverCurve `json:"gd"`
	JacobiPCG   SolverCurve `json:"jacobi_pcg"`
	NeDOPCG     *SolverCurve `json:"nedo_pcg,omitempty"`
}

// Benchmarks is the full post-training benchmark report.
type Benchmarks struct {
	HangingSheet HangingSheetBench         `json:"hanging_sheet"`
	Stiffness    map[string]StiffnessPoint `json:"stiffness_generalization"`
	Mass         map[string]MassPoint      `json:"mass_generalization"`
	TetTwist     TetTwistBench             `json:"volumetric_tet_twist_zero_shot"`
}

// FrontierStress is the extended stress evaluation: 1000x stiffness,
// 20x anisotropic stiffness (lam = 20*mu), a large 1/30s timestep, a
// 192-vertex tet bar twist, and the hard analytical-contact rollouts.
type FrontierStress struct {
	Stiffness1000x      StiffnessPoint   `json:"stiffness_1000x"`
	Stiffness10000x     StiffnessPoint   `json:"stiffness_10000x,omitempty"`
	Anisotropic20x      StiffnessPoint   `json:"anisotropic_20x"`
	Anisotropic100x     StiffnessPoint   `json:"anisotropic_100x,omitempty"`
	LargeDT30Hz         SolverCurve      `json:"large_dt_30hz"`
	LargeDT15Hz         SolverCurve      `json:"large_dt_15hz,omitempty"`
	TetBar192           TetTwistBench    `json:"tet_bar_192"`
	HardContactRollouts []ContactRollout `json:"hard_contact_rollouts"`
}

// energyFn returns the energy at x and, when grad != nil, writes the gradient
// (zero on fixed vertices) into grad.
type energyFn func(grad, x []float64) float64

const benchH = 1.0 / 60.0

func newCurve() SolverCurve { return SolverCurve{} }

func (c *SolverCurve) record(e, gn float64) {
	c.Energy = append(c.Energy, e)
	c.GradNorm = append(c.GradNorm, gn)
}

func (c *SolverCurve) finish() {
	g0 := c.GradNorm[0] + 1e-12
	c.RelResidual = make([]float64, len(c.GradNorm))
	for i, gn := range c.GradNorm {
		c.RelResidual[i] = gn / g0
	}
}

func dotF64(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func maskFixed(v []float64, fixed []bool, val float64) {
	for i, f := range fixed {
		if f {
			v[3*i], v[3*i+1], v[3*i+2] = val, val, val
		}
	}
}

// hvp returns H(x) p by a central difference of the analytic gradient. The
// step is scaled so the largest position change is 1e-6 m. Fixed rows are zero.
func hvp(x, p []float64, e energyFn, fixed []bool) []float64 {
	maxP := 1e-12
	for _, v := range p {
		maxP = math.Max(maxP, math.Abs(v))
	}
	eps := 1e-6 / maxP
	xp := make([]float64, len(x))
	xm := make([]float64, len(x))
	for i := range x {
		xp[i] = x[i] + eps*p[i]
		xm[i] = x[i] - eps*p[i]
	}
	gp := make([]float64, len(x))
	gm := make([]float64, len(x))
	e(gp, xp)
	e(gm, xm)
	out := make([]float64, len(x))
	for i := range out {
		out[i] = (gp[i] - gm[i]) / (2 * eps)
	}
	maskFixed(out, fixed, 0)
	return out
}

// estimateHessianDiag is the Hutchinson-Rademacher estimate of |diag H| with 12
// probes, floored at m/h^2. Fixed vertices get 1.
func estimateHessianDiag(x []float64, e energyFn, fixed []bool, masses []float64, h float64) []float64 {
	const probes = 12
	rng := NewRNG(999)
	diag := make([]float64, len(x))
	z := make([]float64, len(x))
	for k := 0; k < probes; k++ {
		for i := range z {
			if rng.Bool() {
				z[i] = 1
			} else {
				z[i] = -1
			}
		}
		maskFixed(z, fixed, 0)
		hz := hvp(x, z, e, fixed)
		for i := range diag {
			diag[i] += z[i] * hz[i]
		}
	}
	for i := range diag {
		minD := masses[i/3] / (h * h)
		diag[i] = math.Max(math.Max(math.Abs(diag[i]/probes), minD), 1e-6)
	}
	maskFixed(diag, fixed, 1)
	return diag
}

func evalGrad(x []float64, e energyFn) (float64, []float64, float64) {
	g := make([]float64, len(x))
	en := e(g, x)
	return en, g, math.Sqrt(dotF64(g, g))
}

// EvalStep has the same contract as (*nedo.Weights).StepCPU. It updates
// state.Scale only. The returned proposal may be reused at the next call.
type EvalStep func(w *nedo.Weights, state *nedo.HistoryState, grad []float32, rowPtr, colIdx []uint32) ([]float32, error)

type diagHProvider func(x []float64, dst []float32) []float32

func runNeDOSolver(w *nedo.Weights, x0 []float64, e energyFn, rowPtr, colIdx []uint32, fixed []bool, iters int, step EvalStep) (SolverCurve, error) {
	return runNeDOSolverWithDiag(w, x0, e, rowPtr, colIdx, fixed, iters, step, nil)
}

func runNeDOSolverWithDiag(w *nedo.Weights, x0 []float64, e energyFn, rowPtr, colIdx []uint32, fixed []bool, iters int, step EvalStep, diagFn diagHProvider) (SolverCurve, error) {
	x := append([]float64(nil), x0...)
	n3 := len(x)
	cur := newCurve()
	state, err := nedo.NewHistoryState(n3/3, w.Config)
	if err != nil {
		return cur, err
	}
	g32 := make([]float32, n3)
	dx := make([]float64, n3)
	for it := 0; it <= iters; it++ {
		en, g, gn := evalGrad(x, e)
		cur.record(en, gn)
		if it == iters {
			break
		}
		if diagFn != nil && (w.Config.CurvaturePrecond || w.Config.EdgeWeightAgg) {
			state.DiagH = diagFn(x, state.DiagH)
		}
		for i := range g {
			g32[i] = float32(g[i])
		}
		proposal, err := step(w, state, g32, rowPtr, colIdx)
		if err != nil {
			return cur, fmt.Errorf("nedotrain: nedo forward at iteration %d: %w", it, err)
		}
		if len(proposal) != n3 {
			return cur, fmt.Errorf("nedotrain: got %d displacement components, want %d", len(proposal), n3)
		}
		for i := range dx {
			dx[i] = float64(proposal[i])
		}
		maskFixed(dx, fixed, 0)
		for i := range x {
			x[i] += dx[i]
		}
		if state.KHis > 0 {
			copy(state.GradHist[n3:], state.GradHist)
			copy(state.DXHist[n3:], state.DXHist)
			copy(state.GradHist, g32)
			for i := range dx {
				state.DXHist[i] = float32(dx[i])
			}
		}
	}
	cur.finish()
	return cur, nil
}

func runNeDOPCGHybridSolver(w *nedo.Weights, x0 []float64, e energyFn, rowPtr, colIdx []uint32, fixed []bool, masses []float64, h float64, iters int, step EvalStep, diagFn diagHProvider) (SolverCurve, error) {
	x := append([]float64(nil), x0...)
	n3 := len(x)
	cur := newCurve()
	state, err := nedo.NewHistoryState(n3/3, w.Config)
	if err != nil {
		return cur, err
	}
	fallbackInv := make([]float64, n3)
	{
		var diagPerComp []float64
		if diagFn != nil && (w.Config.CurvaturePrecond || w.Config.EdgeWeightAgg) {
			d32 := diagFn(x, nil)
			diagPerComp = make([]float64, n3)
			for i := range diagPerComp {
				v := 1.0
				if i/3 < len(d32) {
					v = float64(d32[i/3])
				}
				diagPerComp[i] = v
			}
		} else {
			diagPerComp = estimateHessianDiag(x, e, fixed, masses, h)
		}
		for i := range fallbackInv {
			d := 1.0
			if i < len(diagPerComp) {
				d = diagPerComp[i]
			}
			if !(d > 1e-12) || !isFinite(d) {
				d = 1.0
				if i/3 < len(masses) && h > 0 {
					d = math.Max(masses[i/3]/(h*h), 1e-6)
				}
			}
			fallbackInv[i] = 1 / d
		}
	}
	g32f := make([]float32, n3)
	xTry := make([]float64, n3)
	applied := make([]float64, n3)
	var pDir, zPrev, gPrev []float64
	var currentEnergy float64
	armijo := func(p []float64, slope float64) (float64, bool) {
		alpha := 1.0
		for ls := 0; ls < 25; ls++ {
			for i := range x {
				xTry[i] = x[i] + alpha*p[i]
			}
			eTry := e(nil, xTry)
			if isFinite(eTry) && eTry <= currentEnergy+1e-4*alpha*slope {
				copy(x, xTry)
				for i := range applied {
					applied[i] = alpha * p[i]
				}
				return alpha, true
			}
			alpha *= 0.5
		}
		return 0, false
	}
	for it := 0; it <= iters; it++ {
		en, g, gn := evalGrad(x, e)
		currentEnergy = en
		cur.record(en, gn)
		if it == iters {
			break
		}
		if diagFn != nil && (w.Config.CurvaturePrecond || w.Config.EdgeWeightAgg) {
			state.DiagH = diagFn(x, state.DiagH)
		}
		for i := range g {
			g32f[i] = float32(g[i])
		}
		proposal, err := step(w, state, g32f, rowPtr, colIdx)
		if err != nil {
			return cur, fmt.Errorf("nedotrain: nedo_pcg forward at iteration %d: %w", it, err)
		}
		if len(proposal) != n3 {
			return cur, fmt.Errorf("nedotrain: got %d displacement components, want %d", len(proposal), n3)
		}
		z := make([]float64, n3)
		for i := range z {
			z[i] = -float64(proposal[i])
		}
		maskFixed(z, fixed, 0)
		zUsed := z
		if gz := dotF64(g, z); !(gz > 0) || !isFinite(gz) {
			zUsed = make([]float64, n3)
			for i := range zUsed {
				zUsed[i] = fallbackInv[i] * g[i]
			}
			maskFixed(zUsed, fixed, 0)
		}
		if pDir == nil || zPrev == nil || gPrev == nil {
			pDir = make([]float64, n3)
			for i := range pDir {
				pDir[i] = -zUsed[i]
			}
		} else {
			denomBeta := dotF64(gPrev, zPrev)
			numBeta := 0.0
			for i := range g {
				numBeta += (g[i] - gPrev[i]) * zUsed[i]
			}
			beta := 0.0
			if denomBeta > 1e-12 {
				beta = math.Max(0, numBeta/denomBeta)
			}
			for i := range pDir {
				pDir[i] = -zUsed[i] + beta*pDir[i]
			}
			if dotF64(g, pDir) >= 0 {
				for i := range pDir {
					pDir[i] = -zUsed[i]
				}
			}
		}
		maskFixed(pDir, fixed, 0)
		slope := dotF64(g, pDir)
		accepted := false
		if slope < 0 && isFinite(slope) {
			_, accepted = armijo(pDir, slope)
		}
		if !accepted {
			zUsed = make([]float64, n3)
			for i := range zUsed {
				zUsed[i] = fallbackInv[i] * g[i]
			}
			maskFixed(zUsed, fixed, 0)
			pDir = make([]float64, n3)
			for i := range pDir {
				pDir[i] = -zUsed[i]
			}
			slope = dotF64(g, pDir)
			if slope < 0 {
				_, accepted = armijo(pDir, slope)
			}
		}
		if !accepted {
			pDir, zPrev, gPrev = nil, nil, nil
			continue
		}
		if state.KHis > 0 {
			copy(state.GradHist[n3:], state.GradHist)
			copy(state.DXHist[n3:], state.DXHist)
			copy(state.GradHist, g32f)
			for i := range applied {
				state.DXHist[i] = float32(applied[i])
			}
		}
		gPrev, zPrev = g, zUsed
	}
	cur.finish()
	return cur, nil
}

func runGDSolver(x0 []float64, e energyFn, fixed []bool, masses []float64, h float64, iters int) SolverCurve {
	x := append([]float64(nil), x0...)
	cur := newCurve()
	maxM := 0.0
	for _, m := range masses {
		maxM = math.Max(maxM, m/(h*h))
	}
	xTry := make([]float64, len(x))
	for it := 0; it <= iters; it++ {
		en, g, gn := evalGrad(x, e)
		cur.record(en, gn)
		if it == iters {
			break
		}
		hg := hvp(x, g, e, fixed)
		denom := dotF64(g, hg)
		gg := dotF64(g, g)
		alpha := 1.0 / maxM
		if denom > 0 {
			alpha = gg / math.Max(denom, 1e-12)
		}
		alpha = math.Min(alpha, 1)
		for ls := 0; ls < 6; ls++ {
			for i := range x {
				xTry[i] = x[i] - alpha*g[i]
			}
			if e(nil, xTry) <= en {
				copy(x, xTry)
				break
			}
			alpha *= 0.5
		}
	}
	cur.finish()
	return cur
}

func runJacobiPCGSolver(x0 []float64, e energyFn, fixed []bool, masses []float64, h float64, iters int) SolverCurve {
	x := append([]float64(nil), x0...)
	diag := estimateHessianDiag(x, e, fixed, masses, h)
	invDiag := make([]float64, len(diag))
	for i, d := range diag {
		invDiag[i] = 1 / d
	}
	cur := newCurve()
	var p, zPrev, gPrev []float64
	xTry := make([]float64, len(x))
	for it := 0; it <= iters; it++ {
		en, g, gn := evalGrad(x, e)
		cur.record(en, gn)
		if it == iters {
			break
		}
		z := make([]float64, len(g))
		for i := range z {
			z[i] = invDiag[i] * g[i]
		}
		if p == nil || gPrev == nil || zPrev == nil {
			p = make([]float64, len(z))
			for i := range p {
				p[i] = -z[i]
			}
		} else {
			denomBeta := dotF64(gPrev, zPrev)
			numBeta := 0.0
			for i := range g {
				numBeta += (g[i] - gPrev[i]) * z[i]
			}
			beta := math.Max(0, numBeta/(denomBeta+1e-12))
			for i := range p {
				p[i] = -z[i] + beta*p[i]
			}
			if dotF64(g, p) >= 0 {
				for i := range p {
					p[i] = -z[i]
				}
			}
		}
		hp := hvp(x, p, e, fixed)
		curv := dotF64(p, hp)
		slope := dotF64(g, p)
		alpha := 1e-3
		if curv > 1e-12 {
			alpha = -slope / math.Max(curv, 1e-12)
		}
		alpha = math.Min(math.Max(alpha, 0), 2)
		accepted := false
		for ls := 0; ls < 6; ls++ {
			for i := range x {
				xTry[i] = x[i] + alpha*p[i]
			}
			if e(nil, xTry) <= en {
				copy(x, xTry)
				accepted = true
				break
			}
			alpha *= 0.5
		}
		if !accepted {
			p = nil
		}
		gPrev, zPrev = g, z
	}
	cur.finish()
	return cur
}

// sheetProblem is one hanging sheet instance.
type sheetProblem struct {
	mesh    *Mesh
	masses  []float64
	xInit   []float64
	yTarget []float64
	mat     Material
}

func (s *sheetProblem) energy(h float64) energyFn {
	return func(grad, x []float64) float64 {
		return ClothEnergyGrad(grad, x, s.yTarget, s.masses, s.mesh, s.mat, h, nil)
	}
}

func sheetDiagProvider(sp *sheetProblem, h float64) diagHProvider {
	return func(x []float64, dst []float32) []float32 {
		return ComputeDiagH(x, sp.mesh, sp.mat, sp.masses, h, nil, dst)
	}
}

func tetDiagProvider(tm *TetMesh, mu, lam, h float64, fixed []bool) diagHProvider {
	return func(x []float64, dst []float32) []float32 {
		return ComputeTetDiagH(x, tm, mu, lam, h, fixed, dst)
	}
}

func benchLinspace(a, b float64, n int) []float64 {
	out := make([]float64, n)
	if n == 1 {
		out[0] = a
		return out
	}
	for i := range out {
		out[i] = a + (b-a)*float64(i)/float64(n-1)
	}
	return out
}

func makeHangingSheet(nx, ny int, mu, lam, kB, rhoTop, rhoBottom, h float64) (*sheetProblem, error) {
	xs := benchLinspace(-0.5, 0.5, nx)
	ys := benchLinspace(1.5, 0.5, ny)
	n := nx * ny
	rest := make([]float64, 3*n)
	for iy := 0; iy < ny; iy++ {
		for ix := 0; ix < nx; ix++ {
			v := iy*nx + ix
			rest[3*v] = xs[ix]
			rest[3*v+1] = ys[iy]
			rest[3*v+2] = 0.02 * math.Sin(math.Pi*(xs[ix]+0.5)) * math.Sin(math.Pi*(1.5-ys[iy]))
		}
	}
	tris := TriangulateGrid(nx, ny, false, nil, false)
	fixed := make([]bool, n)
	fixed[0], fixed[nx-1] = true, true
	mesh, err := NewMesh("bench_hanging_sheet", rest, tris, fixed, PinWorld, [3]float64{}, true)
	if err != nil {
		return nil, err
	}
	mat := DefaultMaterial()
	mat.Rho, mat.Mu, mat.Lam, mat.KB, mat.MuF = 0.5*(rhoTop+rhoBottom), mu, lam, kB, 0
	masses := make([]float64, n)
	vFrac := make([]float64, n)
	for iy := 0; iy < ny; iy++ {
		for ix := 0; ix < nx; ix++ {
			v := iy*nx + ix
			vFrac[v] = float64(iy) / float64(ny-1)
			rho := rhoTop + (rhoBottom-rhoTop)*vFrac[v]
			masses[v] = math.Max(rho*mesh.VertexArea[v], 1e-6)
		}
	}
	grav := [3]float64{0, -9.81, 0}
	yT := make([]float64, 3*n)
	xInit := append([]float64(nil), rest...)
	for v := 0; v < n; v++ {
		for c := 0; c < 3; c++ {
			yT[3*v+c] = rest[3*v+c] + h*h*grav[c]
		}
		xInit[3*v+1] -= 0.02 * vFrac[v]
		xInit[3*v+2] += 0.015 * vFrac[v]
		if fixed[v] {
			for c := 0; c < 3; c++ {
				yT[3*v+c] = rest[3*v+c]
				xInit[3*v+c] = rest[3*v+c]
			}
		}
	}
	return &sheetProblem{mesh: mesh, masses: masses, xInit: xInit, yTarget: yT, mat: mat}, nil
}

// buildTetBar builds the [0.2 x 0.2 x 1.0] bar split into 5 tets per cell.
func buildTetBar(nx, ny, nz int) (*TetMesh, error) {
	xs := benchLinspace(-0.1, 0.1, nx)
	ys := benchLinspace(-0.1, 0.1, ny)
	zs := benchLinspace(0, 1, nz)
	rest := make([]float64, 0, 3*nx*ny*nz)
	for iz := 0; iz < nz; iz++ {
		for iy := 0; iy < ny; iy++ {
			for ix := 0; ix < nx; ix++ {
				rest = append(rest, xs[ix], ys[iy], zs[iz])
			}
		}
	}
	vid := func(ix, iy, iz int) int32 { return int32((iz*ny+iy)*nx + ix) }
	var tets []int32
	for iz := 0; iz < nz-1; iz++ {
		for iy := 0; iy < ny-1; iy++ {
			for ix := 0; ix < nx-1; ix++ {
				c000, c100 := vid(ix, iy, iz), vid(ix+1, iy, iz)
				c010, c110 := vid(ix, iy+1, iz), vid(ix+1, iy+1, iz)
				c001, c101 := vid(ix, iy, iz+1), vid(ix+1, iy, iz+1)
				c011, c111 := vid(ix, iy+1, iz+1), vid(ix+1, iy+1, iz+1)
				var cell [5][4]int32
				if (ix+iy+iz)%2 == 0 {
					cell = [5][4]int32{
						{c000, c100, c110, c101},
						{c000, c110, c010, c011},
						{c000, c001, c101, c011},
						{c110, c101, c011, c111},
						{c000, c110, c101, c011},
					}
				} else {
					cell = [5][4]int32{
						{c000, c100, c010, c001},
						{c100, c110, c010, c111},
						{c100, c001, c101, c111},
						{c010, c001, c011, c111},
						{c100, c010, c001, c111},
					}
				}
				for _, t := range cell {
					a, b, c, d := t[0], t[1], t[2], t[3]
					u := sub3(vec3(rest, b), vec3(rest, a))
					v := sub3(vec3(rest, c), vec3(rest, a))
					w := sub3(vec3(rest, d), vec3(rest, a))
					if dot3(u, cross3(v, w)) < 0 {
						tets = append(tets, a, c, b, d)
					} else {
						tets = append(tets, a, b, c, d)
					}
				}
			}
		}
	}
	return NewTetMesh(rest, tets, 1000.0)
}

func sweepPoint(c SolverCurve) (init, final, ratio, rel float64) {
	init, final = c.Energy[0], c.Energy[len(c.Energy)-1]
	return init, final, final / (math.Abs(init) + 1e-12), c.RelResidual[len(c.RelResidual)-1]
}

// RunBenchmarks runs the hanging sheet (NeDO vs GD vs Jacobi-PCG), the 100x
// stiffness and mass sweeps, and the zero-shot tet bar twist. smoke uses the
// small problem sizes.
func RunBenchmarks(w *nedo.Weights, smoke bool) (*Benchmarks, error) {
	return RunBenchmarksWithStep(w, smoke, (*nedo.Weights).StepCPU)
}

// RunBenchmarksWithStep replaces just the learned update. The reference
// solvers and float64 energy measurements are identical for every backend.
func RunBenchmarksWithStep(w *nedo.Weights, smoke bool, step EvalStep) (*Benchmarks, error) {
	if step == nil || w == nil {
		return nil, fmt.Errorf("nedotrain: weights and an evaluation step are required")
	}
	const iters = 30
	h := benchH
	nx, ny := 16, 16
	if smoke {
		nx, ny = 8, 8
	}
	out := &Benchmarks{Stiffness: map[string]StiffnessPoint{}, Mass: map[string]MassPoint{}}

	sp, err := makeHangingSheet(nx, ny, 15, 30, 1e-4, 0.5, 0.5, h)
	if err != nil {
		return nil, err
	}
	ef := sp.energy(h)
	fixed := sp.mesh.Fixed
	hs := &out.HangingSheet
	hs.NumVertices, hs.Iters = nx*ny, iters
	if hs.NeDO, err = runNeDOSolverWithDiag(w, sp.xInit, ef, sp.mesh.RowPtr, sp.mesh.ColIdx, fixed, iters, step, sheetDiagProvider(sp, h)); err != nil {
		return nil, err
	}
	hs.GD = runGDSolver(sp.xInit, ef, fixed, sp.masses, h, iters)
	hs.JacobiPCG = runJacobiPCGSolver(sp.xInit, ef, fixed, sp.masses, h, iters)
	sheetPCG, err := runNeDOPCGHybridSolver(w, sp.xInit, ef, sp.mesh.RowPtr, sp.mesh.ColIdx, fixed, sp.masses, h, iters, step, sheetDiagProvider(sp, h))
	if err != nil {
		return nil, err
	}
	hs.NeDOPCG = &sheetPCG

	for _, mult := range []int{1, 10, 100} {
		m := float64(mult)
		p, err := makeHangingSheet(nx, ny, 15*m, 30*m, 1e-4*m, 0.5, 0.5, h)
		if err != nil {
			return nil, err
		}
		r, err := runNeDOSolverWithDiag(w, p.xInit, p.energy(h), p.mesh.RowPtr, p.mesh.ColIdx, p.mesh.Fixed, iters, step, sheetDiagProvider(p, h))
		if err != nil {
			return nil, err
		}
		pt := StiffnessPoint{Mu: p.mat.Mu, Lam: p.mat.Lam}
		pt.EnergyInit, pt.EnergyFinal, pt.EnergyRatio, pt.FinalRelResidual = sweepPoint(r)
		out.Stiffness[fmt.Sprintf("%dx", mult)] = pt
	}

	for _, ratio := range []int{1, 10, 100} {
		p, err := makeHangingSheet(nx, ny, 15, 30, 1e-4, 0.1, 0.1*float64(ratio), h)
		if err != nil {
			return nil, err
		}
		r, err := runNeDOSolverWithDiag(w, p.xInit, p.energy(h), p.mesh.RowPtr, p.mesh.ColIdx, p.mesh.Fixed, iters, step, sheetDiagProvider(p, h))
		if err != nil {
			return nil, err
		}
		pt := MassPoint{RhoMin: 0.1, RhoMax: 0.1 * float64(ratio)}
		pt.EnergyInit, pt.EnergyFinal, pt.EnergyRatio, pt.FinalRelResidual = sweepPoint(r)
		out.Mass[fmt.Sprintf("%dx", ratio)] = pt
	}

	tx, ty, tz := 3, 3, 11
	if smoke {
		tz = 6
	}
	tm, err := buildTetBar(tx, ty, tz)
	if err != nil {
		return nil, err
	}
	nv := tm.N
	fixedTet := make([]bool, nv)
	for i := 0; i < nv; i++ {
		z := tm.Rest[3*i+2]
		fixedTet[i] = z <= 1e-5 || z >= 1-1e-5
	}
	twist := 60.0 * math.Pi / 180
	xT := append([]float64(nil), tm.Rest...)
	for i := 0; i < nv; i++ {
		z := tm.Rest[3*i+2]
		f := 0.35 * z
		if z >= 1-1e-5 {
			f = 1
		}
		ang := twist * f
		ca, sa := math.Cos(ang), math.Sin(ang)
		x, y := tm.Rest[3*i], tm.Rest[3*i+1]
		xT[3*i] = x*ca - y*sa
		xT[3*i+1] = x*sa + y*ca
	}
	yT := append([]float64(nil), xT...)
	const mu, lam = 5e3, 1e4
	te := func(grad, x []float64) float64 { return TetEnergyGrad(grad, x, yT, tm, mu, lam, benchH, fixedTet) }
	tt := &out.TetTwist
	tt.NumVertices, tt.NumTets, tt.TwistDeg = nv, len(tm.Tets)/4, 60
	if tt.NeDO, err = runNeDOSolverWithDiag(w, xT, te, tm.RowPtr, tm.ColIdx, fixedTet, iters, step, tetDiagProvider(tm, mu, lam, benchH, fixedTet)); err != nil {
		return nil, err
	}
	tt.GD = runGDSolver(xT, te, fixedTet, tm.Mass, benchH, iters)
	tt.JacobiPCG = runJacobiPCGSolver(xT, te, fixedTet, tm.Mass, benchH, iters)
	tetPCG, err := runNeDOPCGHybridSolver(w, xT, te, tm.RowPtr, tm.ColIdx, fixedTet, tm.Mass, benchH, iters, step, tetDiagProvider(tm, mu, lam, benchH, fixedTet))
	if err != nil {
		return nil, err
	}
	tt.NeDOPCG = &tetPCG
	return out, nil
}

// RunFrontierStress runs the frontier stress evaluation with the CPU step.
func RunFrontierStress(w *nedo.Weights, smoke bool) (*FrontierStress, error) {
	return RunFrontierStressWithStep(w, smoke, (*nedo.Weights).StepCPU)
}

// RunFrontierStressWithStep replaces just the learned update, as in
// RunBenchmarksWithStep. smoke uses the small hanging-sheet size; the
// 192-vertex tet bar is always the full frontier size.
func RunFrontierStressWithStep(w *nedo.Weights, smoke bool, step EvalStep) (*FrontierStress, error) {
	if step == nil || w == nil {
		return nil, fmt.Errorf("nedotrain: weights and an evaluation step are required")
	}
	const iters = 30
	nx, ny := 16, 16
	if smoke {
		nx, ny = 8, 8
	}
	out := &FrontierStress{HardContactRollouts: []ContactRollout{}}

	// 1000x stiffness hanging sheet.
	p1000, err := makeHangingSheet(nx, ny, 15*1000, 30*1000, 1e-4*1000, 0.5, 0.5, benchH)
	if err != nil {
		return nil, err
	}
	r1000, err := runNeDOSolverWithDiag(w, p1000.xInit, p1000.energy(benchH), p1000.mesh.RowPtr, p1000.mesh.ColIdx, p1000.mesh.Fixed, iters, step, sheetDiagProvider(p1000, benchH))
	if err != nil {
		return nil, err
	}
	out.Stiffness1000x = StiffnessPoint{Mu: p1000.mat.Mu, Lam: p1000.mat.Lam}
	out.Stiffness1000x.EnergyInit, out.Stiffness1000x.EnergyFinal, out.Stiffness1000x.EnergyRatio, out.Stiffness1000x.FinalRelResidual = sweepPoint(r1000)

	// Anisotropic 20x stiffness: lam = 20*mu.
	pAniso, err := makeHangingSheet(nx, ny, 15, 15*20, 1e-4, 0.5, 0.5, benchH)
	if err != nil {
		return nil, err
	}
	rAniso, err := runNeDOSolverWithDiag(w, pAniso.xInit, pAniso.energy(benchH), pAniso.mesh.RowPtr, pAniso.mesh.ColIdx, pAniso.mesh.Fixed, iters, step, sheetDiagProvider(pAniso, benchH))
	if err != nil {
		return nil, err
	}
	out.Anisotropic20x = StiffnessPoint{Mu: pAniso.mat.Mu, Lam: pAniso.mat.Lam}
	out.Anisotropic20x.EnergyInit, out.Anisotropic20x.EnergyFinal, out.Anisotropic20x.EnergyRatio, out.Anisotropic20x.FinalRelResidual = sweepPoint(rAniso)

	// Large timestep: h = 1/30s (30 Hz) hanging sheet.
	hLarge := 1.0 / 30.0
	pLarge, err := makeHangingSheet(nx, ny, 15, 30, 1e-4, 0.5, 0.5, hLarge)
	if err != nil {
		return nil, err
	}
	if out.LargeDT30Hz, err = runNeDOSolverWithDiag(w, pLarge.xInit, pLarge.energy(hLarge), pLarge.mesh.RowPtr, pLarge.mesh.ColIdx, pLarge.mesh.Fixed, iters, step, sheetDiagProvider(pLarge, hLarge)); err != nil {
		return nil, err
	}

	// 10000x stiffness hanging sheet.
	p10000, err := makeHangingSheet(nx, ny, 15*10000, 30*10000, 1e-4*10000, 0.5, 0.5, benchH)
	if err != nil {
		return nil, err
	}
	r10000, err := runNeDOSolverWithDiag(w, p10000.xInit, p10000.energy(benchH), p10000.mesh.RowPtr, p10000.mesh.ColIdx, p10000.mesh.Fixed, iters, step, sheetDiagProvider(p10000, benchH))
	if err != nil {
		return nil, err
	}
	out.Stiffness10000x = StiffnessPoint{Mu: p10000.mat.Mu, Lam: p10000.mat.Lam}
	out.Stiffness10000x.EnergyInit, out.Stiffness10000x.EnergyFinal, out.Stiffness10000x.EnergyRatio, out.Stiffness10000x.FinalRelResidual = sweepPoint(r10000)

	// Anisotropic 100x stiffness: lam = 100*mu.
	pAniso100, err := makeHangingSheet(nx, ny, 15, 15*100, 1e-4, 0.5, 0.5, benchH)
	if err != nil {
		return nil, err
	}
	rAniso100, err := runNeDOSolverWithDiag(w, pAniso100.xInit, pAniso100.energy(benchH), pAniso100.mesh.RowPtr, pAniso100.mesh.ColIdx, pAniso100.mesh.Fixed, iters, step, sheetDiagProvider(pAniso100, benchH))
	if err != nil {
		return nil, err
	}
	out.Anisotropic100x = StiffnessPoint{Mu: pAniso100.mat.Mu, Lam: pAniso100.mat.Lam}
	out.Anisotropic100x.EnergyInit, out.Anisotropic100x.EnergyFinal, out.Anisotropic100x.EnergyRatio, out.Anisotropic100x.FinalRelResidual = sweepPoint(rAniso100)

	// Large timestep: h = 1/15s (15 Hz) hanging sheet.
	h15 := 1.0 / 15.0
	p15, err := makeHangingSheet(nx, ny, 15, 30, 1e-4, 0.5, 0.5, h15)
	if err != nil {
		return nil, err
	}
	if out.LargeDT15Hz, err = runNeDOSolverWithDiag(w, p15.xInit, p15.energy(h15), p15.mesh.RowPtr, p15.mesh.ColIdx, p15.mesh.Fixed, iters, step, sheetDiagProvider(p15, h15)); err != nil {
		return nil, err
	}

	// 192-vertex tet bar twist (4 x 4 x 12).
	tm, err := buildTetBar(4, 4, 12)
	if err != nil {
		return nil, err
	}
	nv := tm.N
	fixedTet := make([]bool, nv)
	for i := 0; i < nv; i++ {
		z := tm.Rest[3*i+2]
		fixedTet[i] = z <= 1e-5 || z >= 1-1e-5
	}
	twist := 60.0 * math.Pi / 180
	xT := append([]float64(nil), tm.Rest...)
	for i := 0; i < nv; i++ {
		z := tm.Rest[3*i+2]
		f := 0.35 * z
		if z >= 1-1e-5 {
			f = 1
		}
		ang := twist * f
		ca, sa := math.Cos(ang), math.Sin(ang)
		x, y := tm.Rest[3*i], tm.Rest[3*i+1]
		xT[3*i] = x*ca - y*sa
		xT[3*i+1] = x*sa + y*ca
	}
	yT := append([]float64(nil), xT...)
	const mu, lam = 5e3, 1e4
	te := func(grad, x []float64) float64 { return TetEnergyGrad(grad, x, yT, tm, mu, lam, benchH, fixedTet) }
	tt := &out.TetBar192
	tt.NumVertices, tt.NumTets, tt.TwistDeg = nv, len(tm.Tets)/4, 60
	if tt.NeDO, err = runNeDOSolverWithDiag(w, xT, te, tm.RowPtr, tm.ColIdx, fixedTet, iters, step, tetDiagProvider(tm, mu, lam, benchH, fixedTet)); err != nil {
		return nil, err
	}
	tt.GD = runGDSolver(xT, te, fixedTet, tm.Mass, benchH, iters)
	tt.JacobiPCG = runJacobiPCGSolver(xT, te, fixedTet, tm.Mass, benchH, iters)
	frontierPCG, err := runNeDOPCGHybridSolver(w, xT, te, tm.RowPtr, tm.ColIdx, fixedTet, tm.Mass, benchH, iters, step, tetDiagProvider(tm, mu, lam, benchH, fixedTet))
	if err != nil {
		return nil, err
	}
	tt.NeDOPCG = &frontierPCG

	rollouts, err := RunContactRolloutsWithStep(w, smoke, false, step)
	if err != nil {
		return nil, err
	}
	out.HardContactRollouts = rollouts
	return out, nil
}
