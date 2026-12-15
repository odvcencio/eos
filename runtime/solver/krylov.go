package solver

import (
	"fmt"
	"math"
)

// LinearOp applies matrix-free operator.
type LinearOp func(dst, x []float64) error

// Preconditioner applies approximate inverse.
type Preconditioner func(dst, r []float64) error

// KrylovConfig holds solver tolerances.
type KrylovConfig struct {
	MaxIter int
	Restart int
	RelTol  float64
	AbsTol  float64
}

// KrylovResult reports solver outcome.
type KrylovResult struct {
	Iterations    int
	ResidualNorm  float64
	RelResidual   float64
	Converged     bool
}

func resolveConfig(cfg KrylovConfig) (KrylovConfig, error) {
	if math.IsNaN(cfg.RelTol) || math.IsInf(cfg.RelTol, 0) || math.IsNaN(cfg.AbsTol) || math.IsInf(cfg.AbsTol, 0) {
		return KrylovConfig{}, fmt.Errorf("solver: non-finite tolerance")
	}
	if cfg.MaxIter <= 0 {
		cfg.MaxIter = 500
	}
	if cfg.Restart <= 0 {
		cfg.Restart = 30
	}
	if cfg.RelTol <= 0 {
		cfg.RelTol = 1e-10
	}
	if cfg.AbsTol <= 0 {
		cfg.AbsTol = 1e-12
	}
	return cfg, nil
}

func checkFinite(v []float64) error {
	for _, value := range v {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return fmt.Errorf("solver: non-finite value")
		}
	}
	return nil
}

func dot(a, b []float64) float64 {
	sum := 0.0
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

func norm2(a []float64) float64 {
	return math.Sqrt(dot(a, a))
}

func isFiniteNumber(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func applyOp(op LinearOp, dst, x []float64) error {
	if err := op(dst, x); err != nil {
		return err
	}
	if err := checkFinite(dst); err != nil {
		return fmt.Errorf("solver: operator: %w", err)
	}
	return nil
}

func applyPrecond(precond Preconditioner, dst, r []float64) error {
	if precond == nil {
		copy(dst, r)
	} else if err := precond(dst, r); err != nil {
		return err
	}
	if err := checkFinite(dst); err != nil {
		return fmt.Errorf("solver: preconditioner: %w", err)
	}
	return nil
}

func effectiveTol(cfg KrylovConfig, bNorm float64) float64 {
	tol := cfg.AbsTol
	if bNorm > 0 {
		if rel := cfg.RelTol * bNorm; rel > tol {
			tol = rel
		}
	}
	return tol
}

func relResidual(residualNorm, bNorm float64) float64 {
	if bNorm > 0 {
		return residualNorm / bNorm
	}
	if residualNorm == 0 {
		return 0
	}
	return residualNorm
}

func trueResidual(op LinearOp, b, x, ax, residual []float64) (float64, error) {
	if err := applyOp(op, ax, x); err != nil {
		return 0, err
	}
	for i := range b {
		residual[i] = b[i] - ax[i]
	}
	if err := checkFinite(residual); err != nil {
		return 0, err
	}
	norm := norm2(residual)
	if !isFiniteNumber(norm) {
		return 0, fmt.Errorf("solver: non-finite residual norm")
	}
	return norm, nil
}

// PCG solves SPD linear systems.
func PCG(op LinearOp, precond Preconditioner, b, x []float64, cfg KrylovConfig) (KrylovResult, error) {
	cfg, err := resolveConfig(cfg)
	if err != nil {
		return KrylovResult{}, err
	}
	if op == nil {
		return KrylovResult{}, fmt.Errorf("solver: nil operator")
	}
	if len(b) != len(x) {
		return KrylovResult{}, fmt.Errorf("solver: length mismatch")
	}
	n := len(b)
	if n == 0 {
		return KrylovResult{}, fmt.Errorf("solver: empty system")
	}
	if err := checkFinite(b); err != nil {
		return KrylovResult{}, err
	}
	if err := checkFinite(x); err != nil {
		return KrylovResult{}, err
	}
	bNorm := norm2(b)
	if !isFiniteNumber(bNorm) {
		return KrylovResult{}, fmt.Errorf("solver: non-finite rhs norm")
	}
	tol := effectiveTol(cfg, bNorm)
	ax := make([]float64, n)
	r := make([]float64, n)
	rNorm, err := trueResidual(op, b, x, ax, r)
	if err != nil {
		return KrylovResult{}, err
	}
	if bNorm == 0 && rNorm == 0 {
		return KrylovResult{Iterations: 0, ResidualNorm: rNorm, RelResidual: 0, Converged: true}, nil
	}
	if rNorm <= tol {
		return KrylovResult{Iterations: 0, ResidualNorm: rNorm, RelResidual: relResidual(rNorm, bNorm), Converged: true}, nil
	}
	z := make([]float64, n)
	if err := applyPrecond(precond, z, r); err != nil {
		return KrylovResult{}, err
	}
	rz := dot(r, z)
	if !isFiniteNumber(rz) || rz <= 0 {
		return KrylovResult{}, fmt.Errorf("solver: non-positive preconditioned residual")
	}
	p := make([]float64, n)
	copy(p, z)
	ap := make([]float64, n)
	iterations := 0
	for iter := 1; iter <= cfg.MaxIter; iter++ {
		iterations = iter
		if err := applyOp(op, ap, p); err != nil {
			return KrylovResult{}, err
		}
		pAp := dot(p, ap)
		if !isFiniteNumber(pAp) || pAp <= 0 {
			return KrylovResult{}, fmt.Errorf("solver: non-positive curvature")
		}
		alpha := rz / pAp
		if !isFiniteNumber(alpha) {
			return KrylovResult{}, fmt.Errorf("solver: non-finite step")
		}
		for i := range x {
			x[i] += alpha * p[i]
			r[i] -= alpha * ap[i]
		}
		if err := checkFinite(x); err != nil {
			return KrylovResult{}, err
		}
		if err := checkFinite(r); err != nil {
			return KrylovResult{}, err
		}
		rNorm = norm2(r)
		if !isFiniteNumber(rNorm) {
			return KrylovResult{}, fmt.Errorf("solver: non-finite residual norm")
		}
		if rNorm <= tol {
			trueNorm, terr := trueResidual(op, b, x, ax, r)
			if terr != nil {
				return KrylovResult{}, terr
			}
			rNorm = trueNorm
			if rNorm <= tol {
				return KrylovResult{Iterations: iter, ResidualNorm: rNorm, RelResidual: relResidual(rNorm, bNorm), Converged: true}, nil
			}
			if iter == cfg.MaxIter {
				break
			}
			if err := applyPrecond(precond, z, r); err != nil {
				return KrylovResult{}, err
			}
			rzNew := dot(r, z)
			if !isFiniteNumber(rzNew) || rzNew <= 0 {
				return KrylovResult{}, fmt.Errorf("solver: non-positive preconditioned residual")
			}
			rz = rzNew
			copy(p, z)
			continue
		}
		if iter == cfg.MaxIter {
			break
		}
		if err := applyPrecond(precond, z, r); err != nil {
			return KrylovResult{}, err
		}
		rzNew := dot(r, z)
		if !isFiniteNumber(rzNew) || rzNew <= 0 {
			return KrylovResult{}, fmt.Errorf("solver: non-positive preconditioned residual")
		}
		beta := rzNew / rz
		if !isFiniteNumber(beta) {
			return KrylovResult{}, fmt.Errorf("solver: non-finite beta")
		}
		for i := range p {
			p[i] = z[i] + beta*p[i]
		}
		if err := checkFinite(p); err != nil {
			return KrylovResult{}, err
		}
		rz = rzNew
	}
	trueNorm, err := trueResidual(op, b, x, ax, r)
	if err != nil {
		return KrylovResult{}, err
	}
	return KrylovResult{Iterations: iterations, ResidualNorm: trueNorm, RelResidual: relResidual(trueNorm, bNorm), Converged: trueNorm <= tol}, nil
}

// FGMRES solves general linear systems.
func FGMRES(op LinearOp, precond Preconditioner, b, x []float64, cfg KrylovConfig) (KrylovResult, error) {
	cfg, err := resolveConfig(cfg)
	if err != nil {
		return KrylovResult{}, err
	}
	if op == nil {
		return KrylovResult{}, fmt.Errorf("solver: nil operator")
	}
	if len(b) != len(x) {
		return KrylovResult{}, fmt.Errorf("solver: length mismatch")
	}
	n := len(b)
	if n == 0 {
		return KrylovResult{}, fmt.Errorf("solver: empty system")
	}
	if err := checkFinite(b); err != nil {
		return KrylovResult{}, err
	}
	if err := checkFinite(x); err != nil {
		return KrylovResult{}, err
	}
	bNorm := norm2(b)
	if !isFiniteNumber(bNorm) {
		return KrylovResult{}, fmt.Errorf("solver: non-finite rhs norm")
	}
	tol := effectiveTol(cfg, bNorm)
	mAlloc := cfg.Restart
	if cfg.MaxIter < mAlloc {
		mAlloc = cfg.MaxIter
	}
	if mAlloc <= 0 {
		mAlloc = 1
	}
	vBasis := make([][]float64, mAlloc+1)
	for i := range vBasis {
		vBasis[i] = make([]float64, n)
	}
	zBasis := make([][]float64, mAlloc)
	for i := range zBasis {
		zBasis[i] = make([]float64, n)
	}
	hMatrix := make([][]float64, mAlloc+1)
	for i := range hMatrix {
		hMatrix[i] = make([]float64, mAlloc)
	}
	cs := make([]float64, mAlloc)
	sn := make([]float64, mAlloc)
	g := make([]float64, mAlloc+1)
	w := make([]float64, n)
	ax := make([]float64, n)
	rTrue := make([]float64, n)
	total := 0
	lastNorm := 0.0
	converged := false
	for total < cfg.MaxIter {
		beta, terr := trueResidual(op, b, x, ax, rTrue)
		if terr != nil {
			return KrylovResult{}, terr
		}
		lastNorm = beta
		if beta <= tol {
			converged = true
			break
		}
		mCycle := cfg.Restart
		if remaining := cfg.MaxIter - total; remaining < mCycle {
			mCycle = remaining
		}
		if mCycle > mAlloc {
			mCycle = mAlloc
		}
		for i := range vBasis[0] {
			vBasis[0][i] = rTrue[i] / beta
		}
		for i := range hMatrix {
			for j := range hMatrix[i] {
				hMatrix[i][j] = 0
			}
		}
		for i := range g {
			g[i] = 0
		}
		g[0] = beta
		for i := range cs {
			cs[i] = 1
			sn[i] = 0
		}
		kEffective := -1
		for j := 0; j < mCycle; j++ {
			if err := applyPrecond(precond, zBasis[j], vBasis[j]); err != nil {
				return KrylovResult{}, err
			}
			if err := applyOp(op, w, zBasis[j]); err != nil {
				return KrylovResult{}, err
			}
			for pass := 0; pass < 2; pass++ {
				for i := 0; i <= j; i++ {
					hij := dot(w, vBasis[i])
					if !isFiniteNumber(hij) {
						return KrylovResult{}, fmt.Errorf("solver: non-finite Arnoldi coefficient")
					}
					hMatrix[i][j] += hij
					for idx := range w {
						w[idx] -= hij * vBasis[i][idx]
					}
				}
				if err := checkFinite(w); err != nil {
					return KrylovResult{}, err
				}
			}
			hNext := norm2(w)
			if !isFiniteNumber(hNext) {
				return KrylovResult{}, fmt.Errorf("solver: non-finite Arnoldi norm")
			}
			hMatrix[j+1][j] = hNext
			if hNext > 0 {
				for i := range w {
					vBasis[j+1][i] = w[i] / hNext
				}
			} else {
				for i := range vBasis[j+1] {
					vBasis[j+1][i] = 0
				}
			}
			if err := checkFinite(vBasis[j+1]); err != nil {
				return KrylovResult{}, err
			}
			for i := 0; i < j; i++ {
				hij := hMatrix[i][j]
				hNextRot := hMatrix[i+1][j]
				hMatrix[i][j] = cs[i]*hij + sn[i]*hNextRot
				hMatrix[i+1][j] = -sn[i]*hij + cs[i]*hNextRot
			}
			hjj := hMatrix[j][j]
			hj1 := hMatrix[j+1][j]
			if hj1 == 0 {
				cs[j] = 1
				sn[j] = 0
			} else {
				denom := math.Hypot(hjj, hj1)
				if denom == 0 || !isFiniteNumber(denom) {
					return KrylovResult{}, fmt.Errorf("solver: non-finite Givens rotation")
				}
				cs[j] = hjj / denom
				sn[j] = hj1 / denom
				hMatrix[j][j] = cs[j]*hjj + sn[j]*hj1
				hMatrix[j+1][j] = 0
			}
			gj := g[j]
			gj1 := g[j+1]
			g[j] = cs[j]*gj + sn[j]*gj1
			g[j+1] = -sn[j]*gj + cs[j]*gj1
			if !isFiniteNumber(g[j]) || !isFiniteNumber(g[j+1]) {
				return KrylovResult{}, fmt.Errorf("solver: non-finite Givens update")
			}
			total++
			kEffective = j
			estimated := math.Abs(g[j+1])
			if !isFiniteNumber(estimated) {
				return KrylovResult{}, fmt.Errorf("solver: non-finite residual estimate")
			}
			if estimated <= tol || hNext == 0 {
				break
			}
		}
		if kEffective < 0 {
			break
		}
		y := make([]float64, kEffective+1)
		for i := kEffective; i >= 0; i-- {
			sum := g[i]
			for jj := i + 1; jj <= kEffective; jj++ {
				sum -= hMatrix[i][jj] * y[jj]
			}
			diag := hMatrix[i][i]
			if diag == 0 || !isFiniteNumber(diag) || !isFiniteNumber(sum) {
				return KrylovResult{}, fmt.Errorf("solver: singular Arnoldi system")
			}
			y[i] = sum / diag
			if !isFiniteNumber(y[i]) {
				return KrylovResult{}, fmt.Errorf("solver: non-finite solution coefficient")
			}
		}
		for j := 0; j <= kEffective; j++ {
			if y[j] == 0 {
				continue
			}
			for i := range x {
				x[i] += y[j] * zBasis[j][i]
			}
		}
		if err := checkFinite(x); err != nil {
			return KrylovResult{}, err
		}
		betaAfter, terr := trueResidual(op, b, x, ax, rTrue)
		if terr != nil {
			return KrylovResult{}, terr
		}
		lastNorm = betaAfter
		if betaAfter <= tol {
			converged = true
			break
		}
		if total >= cfg.MaxIter {
			break
		}
	}
	finalNorm, terr := trueResidual(op, b, x, ax, rTrue)
	if terr != nil {
		return KrylovResult{}, terr
	}
	lastNorm = finalNorm
	converged = finalNorm <= tol
	return KrylovResult{Iterations: total, ResidualNorm: lastNorm, RelResidual: relResidual(lastNorm, bNorm), Converged: converged}, nil
}
