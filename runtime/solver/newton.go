package solver

import (
	"fmt"
	"math"
)

// NonlinearSystem defines residual and derivatives.
type NonlinearSystem struct {
	Residual   func(dst, u []float64) error
	JVP        func(u []float64) LinearOp
	VJP        func(u []float64) LinearOp
	Admissible func(u []float64) error
}

// PrecondBuilder builds preconditioner for state.
type PrecondBuilder func(u, r []float64) Preconditioner

// NewtonConfig holds Newton solver settings.
type NewtonConfig struct {
	MaxIter      int
	AbsTol       float64
	RelTol       float64
	ArmijoC      float64
	MaxBacktrack int
	ETAInit      float64
	ETAMin       float64
	ETAMax       float64
	Krylov       KrylovConfig
}

// NewtonResult reports Newton solver outcome.
type NewtonResult struct {
	Iterations       int
	LinearIters      int
	LearnedFallbacks int
	ResidualNorm     float64
	RelResidual      float64
	Converged        bool
}

func cloneVec(v []float64) []float64 {
	if v == nil {
		return nil
	}
	out := make([]float64, len(v))
	copy(out, v)
	return out
}

func clampValue(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func evalNewtonResidual(sys NonlinearSystem, u []float64) ([]float64, error) {
	if sys.Residual == nil {
		return nil, fmt.Errorf("solver: nil residual")
	}
	r := make([]float64, len(u))
	if err := sys.Residual(r, cloneVec(u)); err != nil {
		return nil, err
	}
	if err := checkFinite(r); err != nil {
		return nil, fmt.Errorf("solver: residual: %w", err)
	}
	return r, nil
}

func resolveNewtonConfig(cfg NewtonConfig) (NewtonConfig, error) {
	fields := []float64{cfg.AbsTol, cfg.RelTol, cfg.ArmijoC, cfg.ETAInit, cfg.ETAMin, cfg.ETAMax, cfg.Krylov.RelTol, cfg.Krylov.AbsTol}
	for _, v := range fields {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return NewtonConfig{}, fmt.Errorf("solver: non-finite Newton tolerance")
		}
	}
	if cfg.MaxIter <= 0 {
		cfg.MaxIter = 50
	}
	if cfg.AbsTol <= 0 {
		cfg.AbsTol = 1e-12
	}
	if cfg.RelTol <= 0 {
		cfg.RelTol = 1e-10
	}
	if !(cfg.ArmijoC > 0 && cfg.ArmijoC < 1) {
		cfg.ArmijoC = 1e-4
	}
	if cfg.MaxBacktrack <= 0 {
		cfg.MaxBacktrack = 25
	}
	if cfg.ETAMax <= 0 {
		cfg.ETAMax = 0.9
	}
	if cfg.ETAMin <= 0 {
		cfg.ETAMin = 1e-12
	}
	if cfg.ETAMin > cfg.ETAMax {
		cfg.ETAMin = cfg.ETAMax
	}
	if cfg.ETAInit <= 0 {
		cfg.ETAInit = 0.5
	}
	cfg.ETAInit = clampValue(cfg.ETAInit, cfg.ETAMin, cfg.ETAMax)
	return cfg, nil
}

// SolveNewtonFGMRES solves nonlinear system inexactly.
func SolveNewtonFGMRES(sys NonlinearSystem, u []float64, learnedPrecond, fallbackPrecond PrecondBuilder, cfg NewtonConfig) (NewtonResult, error) {
	cfg, err := resolveNewtonConfig(cfg)
	if err != nil {
		return NewtonResult{}, err
	}
	if sys.Residual == nil {
		return NewtonResult{}, fmt.Errorf("solver: nil residual")
	}
	if sys.JVP == nil {
		return NewtonResult{}, fmt.Errorf("solver: nil Jacobian")
	}
	if len(u) == 0 {
		return NewtonResult{}, fmt.Errorf("solver: empty system")
	}
	if err := checkFinite(u); err != nil {
		return NewtonResult{}, err
	}
	n := len(u)
	rvec, err := evalNewtonResidual(sys, u)
	if err != nil {
		return NewtonResult{}, err
	}
	rNorm := norm2(rvec)
	if !isFiniteNumber(rNorm) {
		return NewtonResult{}, fmt.Errorf("solver: non-finite residual norm")
	}
	initialNorm := rNorm
	result := NewtonResult{ResidualNorm: rNorm, RelResidual: relResidual(rNorm, initialNorm)}
	convergedNow := func(norm float64) bool {
		return norm <= cfg.AbsTol || relResidual(norm, initialNorm) <= cfg.RelTol
	}
	if convergedNow(rNorm) {
		result.Converged = true
		return result, nil
	}
	phi := 0.5 * rNorm * rNorm

	computeStep := func(builder PrecondBuilder, eta float64) ([]float64, float64, error) {
		snapshot := cloneVec(u)
		op := sys.JVP(cloneVec(snapshot))
		if op == nil {
			return nil, 0, fmt.Errorf("solver: nil Jacobian operator")
		}
		var precond Preconditioner
		if builder != nil {
			precond = builder(cloneVec(snapshot), cloneVec(rvec))
		}
		rhs := make([]float64, n)
		for i := range rvec {
			rhs[i] = -rvec[i]
		}
		linCfg := cfg.Krylov
		linCfg.RelTol = eta
		linCfg.AbsTol = eta * rNorm
		du := make([]float64, n)
		linRes, ferr := FGMRES(op, precond, rhs, du, linCfg)
		result.LinearIters += linRes.Iterations
		if ferr != nil {
			return nil, 0, ferr
		}
		if err := checkFinite(du); err != nil {
			return nil, 0, err
		}
		if norm2(du) == 0 {
			return nil, 0, fmt.Errorf("solver: zero Newton step")
		}
		jdu := make([]float64, n)
		slope := 0.0
		haveSlope := false
		if err := op(jdu, cloneVec(du)); err == nil && checkFinite(jdu) == nil {
			slope = dot(rvec, jdu)
			haveSlope = true
		}
		if sys.VJP != nil {
			vt := sys.VJP(cloneVec(snapshot))
			if vt != nil {
				grad := make([]float64, n)
				if verr := vt(grad, cloneVec(rvec)); verr == nil && checkFinite(grad) == nil {
					gdot := dot(grad, du)
					if !isFiniteNumber(gdot) || gdot >= 0 {
						return nil, 0, fmt.Errorf("solver: Newton step is not a descent direction")
					}
					slope = gdot
					haveSlope = true
				}
			}
		}
		if !haveSlope || !isFiniteNumber(slope) || slope >= 0 {
			return nil, 0, fmt.Errorf("solver: Newton step is not a descent direction")
		}
		return du, slope, nil
	}

	lineSearch := func(du []float64, slope float64) ([]float64, []float64, float64, bool) {
		alpha := 1.0
		for bt := 0; bt < cfg.MaxBacktrack; bt++ {
			trial := make([]float64, n)
			for i := range u {
				trial[i] = u[i] + alpha*du[i]
			}
			if checkFinite(trial) == nil {
				admissible := sys.Admissible == nil || sys.Admissible(cloneVec(trial)) == nil
				if admissible {
					trialR, rerr := evalNewtonResidual(sys, trial)
					if rerr == nil {
						trialNorm := norm2(trialR)
						phiTrial := 0.5 * trialNorm * trialNorm
						if isFiniteNumber(phiTrial) && phiTrial <= phi+cfg.ArmijoC*alpha*slope {
							return trial, trialR, trialNorm, true
						}
					}
				}
			}
			alpha *= 0.5
		}
		return nil, nil, 0, false
	}

	prevNorm := 0.0
	havePrev := false
	for iter := 0; iter < cfg.MaxIter; iter++ {
		if convergedNow(rNorm) {
			result.Converged = true
			break
		}
		eta := cfg.ETAInit
		if havePrev && prevNorm > 0 {
			eta = clampValue(0.9*math.Pow(rNorm/prevNorm, 1.5), cfg.ETAMin, cfg.ETAMax)
		}
		prevNorm = rNorm
		havePrev = true

		var trialU, trialR []float64
		var trialNorm float64
		tryBuilder := func(builder PrecondBuilder) (bool, error) {
			du, slope, serr := computeStep(builder, eta)
			if serr != nil {
				return false, serr
			}
			tu, tr, tn, ok := lineSearch(du, slope)
			if !ok {
				return false, fmt.Errorf("solver: Newton line search failed")
			}
			trialU, trialR, trialNorm = tu, tr, tn
			return true, nil
		}

		accepted := false
		var attemptErr error
		if learnedPrecond != nil {
			ok, serr := tryBuilder(learnedPrecond)
			if ok {
				accepted = true
			} else {
				result.LearnedFallbacks++
				ok2, serr2 := tryBuilder(fallbackPrecond)
				if ok2 {
					accepted = true
				} else {
					attemptErr = serr2
					_ = serr
				}
			}
		} else {
			ok, serr := tryBuilder(fallbackPrecond)
			if ok {
				accepted = true
			} else {
				attemptErr = serr
			}
		}
		if !accepted {
			result.ResidualNorm = rNorm
			result.RelResidual = relResidual(rNorm, initialNorm)
			result.Converged = false
			if attemptErr != nil {
				return result, fmt.Errorf("solver: Newton step failed: %w", attemptErr)
			}
			return result, fmt.Errorf("solver: Newton step failed")
		}
		copy(u, trialU)
		rvec = trialR
		rNorm = trialNorm
		phi = 0.5 * rNorm * rNorm
		result.Iterations++
	}
	result.ResidualNorm = rNorm
	result.RelResidual = relResidual(rNorm, initialNorm)
	result.Converged = convergedNow(rNorm)
	return result, nil
}
