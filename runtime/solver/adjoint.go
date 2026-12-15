package solver

import (
	"fmt"
	"math"
)

// AdjointProblem defines implicit adjoint problem.
type AdjointProblem struct {
	State       []float64
	Theta       []float64
	SolveFwd    func(theta []float64) ([]float64, error)
	Objective   func(u, theta []float64) float64
	dJdU        func(u, theta []float64) ([]float64, error)
	dJdTheta    func(u, theta []float64) ([]float64, error)
	dRdUT       LinearOp
	dRdThetaT   func(lambda, u, theta []float64) ([]float64, error)
}

// AdjointResult holds adjoint gradient outcome.
type AdjointResult struct {
	Adjoint   []float64
	GradTheta []float64
	Linear    KrylovResult
}

// SolveAdjoint solves discrete adjoint system.
func SolveAdjoint(prob AdjointProblem, precond Preconditioner, cfg KrylovConfig) (AdjointResult, error) {
	if prob.dRdUT == nil {
		return AdjointResult{}, fmt.Errorf("solver: nil adjoint operator")
	}
	if prob.dJdU == nil {
		return AdjointResult{}, fmt.Errorf("solver: nil dJdU")
	}
	theta := cloneVec(prob.Theta)
	if theta == nil {
		theta = []float64{}
	}
	if err := checkFinite(theta); err != nil {
		return AdjointResult{}, err
	}
	var u []float64
	if prob.State != nil {
		u = cloneVec(prob.State)
	} else if prob.SolveFwd != nil {
		solved, err := prob.SolveFwd(cloneVec(theta))
		if err != nil {
			return AdjointResult{}, err
		}
		if solved == nil {
			return AdjointResult{}, fmt.Errorf("solver: nil forward state")
		}
		u = cloneVec(solved)
	} else {
		return AdjointResult{}, fmt.Errorf("solver: no forward state")
	}
	if len(u) == 0 {
		return AdjointResult{}, fmt.Errorf("solver: empty state")
	}
	if err := checkFinite(u); err != nil {
		return AdjointResult{}, err
	}
	rhs, err := prob.dJdU(cloneVec(u), cloneVec(theta))
	if err != nil {
		return AdjointResult{}, err
	}
	if len(rhs) != len(u) {
		return AdjointResult{}, fmt.Errorf("solver: dJdU length mismatch")
	}
	rhs = cloneVec(rhs)
	if err := checkFinite(rhs); err != nil {
		return AdjointResult{}, err
	}
	lambda := make([]float64, len(rhs))
	linRes, err := FGMRES(prob.dRdUT, precond, cloneVec(rhs), lambda, cfg)
	if err != nil {
		return AdjointResult{Adjoint: cloneVec(lambda), Linear: linRes}, err
	}
	if err := checkFinite(lambda); err != nil {
		return AdjointResult{Adjoint: cloneVec(lambda), Linear: linRes}, err
	}
	lambda = cloneVec(lambda)

	var gradRaw []float64
	if prob.dJdTheta != nil {
		dj, derr := prob.dJdTheta(cloneVec(u), cloneVec(theta))
		if derr != nil {
			return AdjointResult{Adjoint: lambda, Linear: linRes}, derr
		}
		gradRaw = cloneVec(dj)
	}
	var termRaw []float64
	if prob.dRdThetaT != nil {
		term, terr := prob.dRdThetaT(cloneVec(lambda), cloneVec(u), cloneVec(theta))
		if terr != nil {
			return AdjointResult{Adjoint: lambda, Linear: linRes}, terr
		}
		termRaw = cloneVec(term)
	}
	m := len(theta)
	if m == 0 {
		m = len(gradRaw)
		if len(termRaw) > m {
			m = len(termRaw)
		}
	}
	if len(gradRaw) != 0 && len(gradRaw) != m {
		return AdjointResult{Adjoint: lambda, Linear: linRes}, fmt.Errorf("solver: dJdTheta length mismatch")
	}
	if len(termRaw) != 0 && len(termRaw) != m {
		return AdjointResult{Adjoint: lambda, Linear: linRes}, fmt.Errorf("solver: dRdThetaT length mismatch")
	}
	if err := checkFinite(gradRaw); err != nil {
		return AdjointResult{Adjoint: lambda, Linear: linRes}, err
	}
	if err := checkFinite(termRaw); err != nil {
		return AdjointResult{Adjoint: lambda, Linear: linRes}, err
	}
	gradTheta := make([]float64, m)
	for i := range gradTheta {
		v := 0.0
		if i < len(gradRaw) {
			v += gradRaw[i]
		}
		if i < len(termRaw) {
			v -= termRaw[i]
		}
		gradTheta[i] = v
	}
	if err := checkFinite(gradTheta); err != nil {
		return AdjointResult{Adjoint: lambda, Linear: linRes}, err
	}
	return AdjointResult{Adjoint: lambda, GradTheta: gradTheta, Linear: linRes}, nil
}

// TaylorGradientTest checks gradient Taylor remainder.
func TaylorGradientTest(obj func(theta []float64) (float64, error), theta, grad, dir []float64, steps []float64) ([]float64, error) {
	if obj == nil {
		return nil, fmt.Errorf("solver: nil objective")
	}
	if len(theta) != len(grad) || len(theta) != len(dir) {
		return nil, fmt.Errorf("solver: length mismatch")
	}
	if err := checkFinite(theta); err != nil {
		return nil, err
	}
	if err := checkFinite(grad); err != nil {
		return nil, err
	}
	if err := checkFinite(dir); err != nil {
		return nil, err
	}
	if err := checkFinite(steps); err != nil {
		return nil, err
	}
	if len(steps) == 0 {
		return []float64{}, nil
	}
	j0, err := obj(cloneVec(theta))
	if err != nil {
		return nil, err
	}
	if !isFiniteNumber(j0) {
		return nil, fmt.Errorf("solver: non-finite objective")
	}
	gd := dot(grad, dir)
	if !isFiniteNumber(gd) {
		return nil, fmt.Errorf("solver: non-finite directional gradient")
	}
	errs := make([]float64, len(steps))
	for k, h := range steps {
		trial := make([]float64, len(theta))
		for i := range theta {
			trial[i] = theta[i] + h*dir[i]
		}
		jt, err := obj(trial)
		if err != nil {
			return nil, err
		}
		if !isFiniteNumber(jt) {
			return nil, fmt.Errorf("solver: non-finite objective")
		}
		v := jt - j0 - h*gd
		if v < 0 {
			v = -v
		}
		errs[k] = v
	}
	return errs, nil
}

// LBFGSBConfig holds optimizer settings.
type LBFGSBConfig struct {
	MaxIter       int
	GradTol       float64
	History       int
	ArmijoC       float64
	MaxLineSearch int
}

// LBFGSBResult reports optimizer outcome.
type LBFGSBResult struct {
	Iterations     int
	Value          float64
	ProjGradNorm   float64
	Converged      bool
}

func projectBox(x, lo, hi []float64) []float64 {
	out := cloneVec(x)
	for i := range out {
		out[i] = clampValue(out[i], lo[i], hi[i])
	}
	return out
}

type lbfgsPair struct {
	s []float64
	y []float64
}

type wolfePoint struct {
	alpha float64
	phi   float64
	dphi  float64
	x     []float64
	grad  []float64
}

// MinimizeLBFGSB minimizes boxed objective.
func MinimizeLBFGSB(fn func(x []float64) (val float64, grad []float64, err error), x, lower, upper []float64, cfg LBFGSBConfig) (LBFGSBResult, error) {
	if fn == nil {
		return LBFGSBResult{}, fmt.Errorf("solver: nil objective")
	}
	n := len(x)
	if n == 0 {
		return LBFGSBResult{}, fmt.Errorf("solver: empty system")
	}
	if lower != nil && len(lower) != n {
		return LBFGSBResult{}, fmt.Errorf("solver: lower bound length mismatch")
	}
	if upper != nil && len(upper) != n {
		return LBFGSBResult{}, fmt.Errorf("solver: upper bound length mismatch")
	}
	if err := checkFinite(x); err != nil {
		return LBFGSBResult{}, err
	}
	lo := make([]float64, n)
	hi := make([]float64, n)
	for i := 0; i < n; i++ {
		lo[i] = math.Inf(-1)
		hi[i] = math.Inf(1)
		if lower != nil {
			lo[i] = lower[i]
		}
		if upper != nil {
			hi[i] = upper[i]
		}
		if math.IsNaN(lo[i]) || math.IsNaN(hi[i]) || lo[i] > hi[i] {
			return LBFGSBResult{}, fmt.Errorf("solver: invalid bounds")
		}
	}
	if math.IsNaN(cfg.GradTol) || math.IsInf(cfg.GradTol, 0) || math.IsNaN(cfg.ArmijoC) || math.IsInf(cfg.ArmijoC, 0) {
		return LBFGSBResult{}, fmt.Errorf("solver: non-finite optimizer tolerance")
	}
	if cfg.MaxIter <= 0 {
		cfg.MaxIter = 500
	}
	if cfg.GradTol <= 0 {
		cfg.GradTol = 1e-10
	}
	if cfg.History <= 0 {
		cfg.History = 10
	}
	if !(cfg.ArmijoC > 0 && cfg.ArmijoC < 1) {
		cfg.ArmijoC = 1e-4
	}
	if cfg.MaxLineSearch <= 0 {
		cfg.MaxLineSearch = 30
	}

	cur := projectBox(x, lo, hi)
	eval := func(pt []float64) (float64, []float64, error) {
		val, grad, err := fn(cloneVec(pt))
		if err != nil {
			return 0, nil, err
		}
		if len(grad) != n {
			return 0, nil, fmt.Errorf("solver: gradient length mismatch")
		}
		if !isFiniteNumber(val) {
			return 0, nil, fmt.Errorf("solver: non-finite objective")
		}
		if err := checkFinite(grad); err != nil {
			return 0, nil, err
		}
		return val, cloneVec(grad), nil
	}
	projGradNorm := func(pt, grad []float64) float64 {
		pg := make([]float64, n)
		for i := range pt {
			pg[i] = pt[i] - clampValue(pt[i]-grad[i], lo[i], hi[i])
		}
		return norm2(pg)
	}
	curVal, curGrad, err := eval(cur)
	if err != nil {
		return LBFGSBResult{}, err
	}
	pairs := []lbfgsPair{}
	iterations := 0

	projectedGradientDirection := func() []float64 {
		dir := make([]float64, n)
		for i := range cur {
			dir[i] = clampValue(cur[i]-curGrad[i], lo[i], hi[i]) - cur[i]
		}
		return dir
	}
	freeIndices := func(grad []float64) []int {
		free := []int{}
		for i := range cur {
			atLo := !math.IsInf(lo[i], -1) && cur[i] <= lo[i]+1e-12*(1+math.Abs(lo[i]))
			atHi := !math.IsInf(hi[i], 1) && cur[i] >= hi[i]-1e-12*(1+math.Abs(hi[i]))
			if atLo && atHi {
				continue
			}
			if atLo && grad[i] > 0 {
				continue
			}
			if atHi && grad[i] < 0 {
				continue
			}
			free = append(free, i)
		}
		return free
	}
	computeDirection := func() []float64 {
		dir := make([]float64, n)
		free := freeIndices(curGrad)
		if len(free) == 0 {
			return projectedGradientDirection()
		}
		gFree := make([]float64, len(free))
		for k, idx := range free {
			gFree[k] = curGrad[idx]
		}
		sList := make([][]float64, len(pairs))
		yList := make([][]float64, len(pairs))
		rhoList := make([]float64, len(pairs))
		valid := make([]bool, len(pairs))
		for k, pr := range pairs {
			sF := make([]float64, len(free))
			yF := make([]float64, len(free))
			for j, idx := range free {
				sF[j] = pr.s[idx]
				yF[j] = pr.y[idx]
			}
			sList[k] = sF
			yList[k] = yF
			sy := dot(sF, yF)
			denom := norm2(sF) * norm2(yF)
			if isFiniteNumber(sy) && denom > 0 && sy > 1e-12*denom {
				rhoList[k] = 1 / sy
				valid[k] = true
			}
		}
		q := cloneVec(gFree)
		alphas := make([]float64, len(pairs))
		for k := len(pairs) - 1; k >= 0; k-- {
			if !valid[k] {
				continue
			}
			a := rhoList[k] * dot(sList[k], q)
			alphas[k] = a
			for i := range q {
				q[i] -= a * yList[k][i]
			}
		}
		h0 := 1.0
		for k := len(pairs) - 1; k >= 0; k-- {
			if valid[k] {
				yy := dot(yList[k], yList[k])
				if yy > 0 {
					cand := dot(sList[k], yList[k]) / yy
					if isFiniteNumber(cand) && cand > 0 {
						h0 = cand
					}
				}
				break
			}
		}
		r := make([]float64, len(free))
		for i := range q {
			r[i] = h0 * q[i]
		}
		for k := 0; k < len(pairs); k++ {
			if !valid[k] {
				continue
			}
			beta := rhoList[k] * dot(yList[k], r)
			coeff := alphas[k] - beta
			for i := range r {
				r[i] += sList[k][i] * coeff
			}
		}
		ok := true
		gd := 0.0
		for i := range r {
			if !isFiniteNumber(r[i]) {
				ok = false
				break
			}
			gd -= gFree[i] * r[i]
			dir[free[i]] = -r[i]
		}
		if ok && gd >= 0 {
			for i := range dir {
				dir[i] = 0
			}
			for k, idx := range free {
				dir[idx] = -gFree[k]
			}
			ok = false
		}
		if !ok {
			dir = make([]float64, n)
			for k, idx := range free {
				dir[idx] = -gFree[k]
			}
		}
		if norm2(dir) == 0 {
			return projectedGradientDirection()
		}
		return dir
	}
	armijoLineSearch := func(dir []float64) ([]float64, float64, []float64, bool) {
		alpha := 1.0
		for ls := 0; ls < cfg.MaxLineSearch; ls++ {
			raw := make([]float64, n)
			for i := range cur {
				raw[i] = cur[i] + alpha*dir[i]
			}
			if checkFinite(raw) != nil {
				alpha *= 0.5
				continue
			}
			trial := projectBox(raw, lo, hi)
			step := make([]float64, n)
			for i := range cur {
				step[i] = trial[i] - cur[i]
			}
			if norm2(step) == 0 {
				return nil, 0, nil, false
			}
			slope := dot(curGrad, step)
			if !isFiniteNumber(slope) || slope >= 0 {
				return nil, 0, nil, false
			}
			trialVal, trialGrad, ferr := eval(trial)
			if ferr == nil && trialVal <= curVal+cfg.ArmijoC*slope {
				return trial, trialVal, trialGrad, true
			}
			alpha *= 0.5
		}
		return nil, 0, nil, false
	}

	wolfeEval := func(dir []float64, alpha float64) (wolfePoint, bool) {
		raw := make([]float64, n)
		for i := range cur {
			raw[i] = cur[i] + alpha*dir[i]
		}
		if checkFinite(raw) != nil {
			return wolfePoint{}, false
		}
		trial := projectBox(raw, lo, hi)
		val, grad, ferr := eval(trial)
		if ferr != nil {
			return wolfePoint{}, false
		}
		dphi := 0.0
		for i := range cur {
			deriv := dir[i]
			if raw[i] < lo[i] || raw[i] > hi[i] {
				deriv = 0
			}
			dphi += grad[i] * deriv
		}
		if !isFiniteNumber(dphi) {
			return wolfePoint{}, false
		}
		return wolfePoint{alpha: alpha, phi: val, dphi: dphi, x: trial, grad: grad}, true
	}
	wolfeZoom := func(dir []float64, loP, hiP wolfePoint, dphi0 float64) (wolfePoint, bool) {
		c1 := cfg.ArmijoC
		c2 := 0.9
		for iter := 0; iter < 25; iter++ {
			loA := math.Min(loP.alpha, hiP.alpha)
			hiA := math.Max(loP.alpha, hiP.alpha)
			width := hiA - loA
			if !(width > 0) || width < 1e-14*(1+math.Abs(loA)+math.Abs(hiA)) {
				return wolfePoint{}, false
			}
			aj := 0.5 * (loP.alpha + hiP.alpha)
			if loP.alpha != hiP.alpha {
				d1 := loP.dphi + hiP.dphi - 3*(loP.phi-hiP.phi)/(loP.alpha-hiP.alpha)
				disc := d1*d1 - loP.dphi*hiP.dphi
				if disc >= 0 && isFiniteNumber(d1) && isFiniteNumber(disc) {
					delta := math.Sqrt(disc)
					if hiP.alpha < loP.alpha {
						delta = -delta
					}
					denom := hiP.dphi - loP.dphi + 2*delta
					if denom != 0 && isFiniteNumber(denom) {
						cand := hiP.alpha - (hiP.alpha-loP.alpha)*(hiP.dphi+delta-d1)/denom
						if isFiniteNumber(cand) && cand > loA+0.05*width && cand < hiA-0.05*width {
							aj = cand
						}
					}
				}
			}
			pt, ok := wolfeEval(dir, aj)
			if !ok {
				return wolfePoint{}, false
			}
			if pt.phi > curVal+c1*aj*dphi0 || pt.phi >= loP.phi {
				hiP = pt
			} else {
				if math.Abs(pt.dphi) <= -c2*dphi0 {
					return pt, true
				}
				if pt.dphi*(aj-loP.alpha) >= 0 {
					hiP = loP
				}
				loP = pt
			}
		}
		return wolfePoint{}, false
	}
	wolfeLineSearch := func(dir []float64) (wolfePoint, bool) {
		dphi0 := dot(curGrad, dir)
		if !isFiniteNumber(dphi0) || dphi0 >= 0 {
			return wolfePoint{}, false
		}
		c1 := cfg.ArmijoC
		c2 := 0.9
		alphaMax := 8.0
		prev := wolfePoint{alpha: 0, phi: curVal, dphi: dphi0, x: cur, grad: curGrad}
		alpha := 1.0
		for i := 0; i < 20; i++ {
			pt, ok := wolfeEval(dir, alpha)
			if !ok {
				return wolfePoint{}, false
			}
			stepZero := true
			for j := range cur {
				if pt.x[j] != cur[j] {
					stepZero = false
					break
				}
			}
			if stepZero {
				return wolfePoint{}, false
			}
			if pt.phi > curVal+c1*alpha*dphi0 || (i > 0 && pt.phi >= prev.phi) {
				return wolfeZoom(dir, prev, pt, dphi0)
			}
			if math.Abs(pt.dphi) <= -c2*dphi0 {
				return pt, true
			}
			if pt.dphi >= 0 {
				return wolfeZoom(dir, pt, prev, dphi0)
			}
			if alpha >= alphaMax {
				return pt, true
			}
			prev = pt
			alpha = math.Min(2*alpha, alphaMax)
		}
		return wolfePoint{}, false
	}
	lineSearch := func(dir []float64) ([]float64, float64, []float64, bool) {
		if pt, ok := wolfeLineSearch(dir); ok {
			return pt.x, pt.phi, pt.grad, true
		}
		return armijoLineSearch(dir)
	}

	for iterations < cfg.MaxIter {
		if projGradNorm(cur, curGrad) <= cfg.GradTol {
			break
		}
		dir := computeDirection()
		trial, trialVal, trialGrad, ok := lineSearch(dir)
		if !ok {
			pairs = pairs[:0]
			trial, trialVal, trialGrad, ok = lineSearch(projectedGradientDirection())
		}
		if !ok {
			break
		}
		step := make([]float64, n)
		yVec := make([]float64, n)
		for i := range cur {
			step[i] = trial[i] - cur[i]
			yVec[i] = trialGrad[i] - curGrad[i]
		}
		sy := dot(step, yVec)
		denom := norm2(step) * norm2(yVec)
		if isFiniteNumber(sy) && denom > 0 && sy > 1e-12*denom {
			pairs = append(pairs, lbfgsPair{s: step, y: yVec})
			if len(pairs) > cfg.History {
				pairs = append([]lbfgsPair{}, pairs[len(pairs)-cfg.History:]...)
			}
		}
		cur = trial
		curVal = trialVal
		curGrad = trialGrad
		iterations++
	}
	copy(x, cur)
	pg := projGradNorm(cur, curGrad)
	return LBFGSBResult{Iterations: iterations, Value: curVal, ProjGradNorm: pg, Converged: pg <= cfg.GradTol}, nil
}
