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
}

// Benchmarks is the full post-training benchmark report.
type Benchmarks struct {
	HangingSheet HangingSheetBench         `json:"hanging_sheet"`
	Stiffness    map[string]StiffnessPoint `json:"stiffness_generalization"`
	Mass         map[string]MassPoint      `json:"mass_generalization"`
	TetTwist     TetTwistBench             `json:"volumetric_tet_twist_zero_shot"`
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

func runNeDOSolver(w *nedo.Weights, x0 []float64, e energyFn, rowPtr, colIdx []uint32, fixed []bool, iters int) (SolverCurve, error) {
	x := append([]float64(nil), x0...)
	n3 := len(x)
	k := w.Config.KHis
	gHist := make([]float32, k*n3)
	dxHist := make([]float32, k*n3)
	sPrev := float32(w.Config.ScaleInit)
	cur := newCurve()
	g32 := make([]float32, n3)
	for it := 0; it <= iters; it++ {
		en, g, gn := evalGrad(x, e)
		cur.record(en, gn)
		if it == iters {
			break
		}
		for i := range g {
			g32[i] = float32(g[i])
		}
		res, err := w.ForwardCPU(g32, gHist, dxHist, sPrev, rowPtr, colIdx)
		if err != nil {
			return cur, fmt.Errorf("nedotrain: nedo forward at iteration %d: %w", it, err)
		}
		dx := make([]float64, n3)
		for i := range dx {
			dx[i] = float64(res.DXPred[i])
		}
		maskFixed(dx, fixed, 0)
		for i := range x {
			x[i] += dx[i]
		}
		copy(gHist[n3:], gHist[:(k-1)*n3])
		copy(dxHist[n3:], dxHist[:(k-1)*n3])
		for i := 0; i < n3; i++ {
			gHist[i] = g32[i]
			dxHist[i] = float32(dx[i])
		}
		sPrev = res.ScaleNew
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
	if hs.NeDO, err = runNeDOSolver(w, sp.xInit, ef, sp.mesh.RowPtr, sp.mesh.ColIdx, fixed, iters); err != nil {
		return nil, err
	}
	hs.GD = runGDSolver(sp.xInit, ef, fixed, sp.masses, h, iters)
	hs.JacobiPCG = runJacobiPCGSolver(sp.xInit, ef, fixed, sp.masses, h, iters)

	for _, mult := range []int{1, 10, 100} {
		m := float64(mult)
		p, err := makeHangingSheet(nx, ny, 15*m, 30*m, 1e-4*m, 0.5, 0.5, h)
		if err != nil {
			return nil, err
		}
		r, err := runNeDOSolver(w, p.xInit, p.energy(h), p.mesh.RowPtr, p.mesh.ColIdx, p.mesh.Fixed, iters)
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
		r, err := runNeDOSolver(w, p.xInit, p.energy(h), p.mesh.RowPtr, p.mesh.ColIdx, p.mesh.Fixed, iters)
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
	if tt.NeDO, err = runNeDOSolver(w, xT, te, tm.RowPtr, tm.ColIdx, fixedTet, iters); err != nil {
		return nil, err
	}
	tt.GD = runGDSolver(xT, te, fixedTet, tm.Mass, benchH, iters)
	tt.JacobiPCG = runJacobiPCGSolver(xT, te, fixedTet, tm.Mass, benchH, iters)
	return out, nil
}
