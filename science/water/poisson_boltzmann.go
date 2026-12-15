package water

import (
	"fmt"
	"math"
	"reflect"
	"unsafe"

	"m31labs.dev/eos/runtime/physics"
	"m31labs.dev/eos/runtime/solver"
)

// PB1D is one-dimensional Poisson-Boltzmann operator.
type PB1D struct {
	N                   int
	Length, Lambda, Amp float64
}

var _ physics.PhysicalOperator = PB1D{}

func pbFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func pbCloneVec(v []float64) []float64 {
	out := make([]float64, len(v))
	copy(out, v)
	return out
}

func pbNorm2(v []float64) float64 {
	sum := 0.0
	for _, x := range v {
		sum += x * x
	}
	return math.Sqrt(sum)
}

func (pb PB1D) checkParams() error {
	if pb.N <= 0 {
		return fmt.Errorf("water: invalid N %d", pb.N)
	}
	if !pbFinite(pb.Length) || pb.Length <= 0 {
		return fmt.Errorf("water: invalid Length %v", pb.Length)
	}
	if !pbFinite(pb.Lambda) {
		return fmt.Errorf("water: invalid Lambda %v", pb.Lambda)
	}
	if !pbFinite(pb.Amp) {
		return fmt.Errorf("water: invalid Amp %v", pb.Amp)
	}
	return nil
}

func (pb PB1D) h() float64 {
	return pb.Length / float64(pb.N)
}

func (pb PB1D) coeff() float64 {
	h := pb.h()
	return pb.Lambda * pb.Lambda / (h * h)
}

func (pb PB1D) x(i int) float64 {
	return (float64(i) + 0.5) * pb.h()
}

func (pb PB1D) checkVec(name string, v []float64) error {
	if len(v) != pb.N {
		return fmt.Errorf("water: %s length %d, want %d", name, len(v), pb.N)
	}
	for i, x := range v {
		if !pbFinite(x) {
			return fmt.Errorf("water: %s[%d] non-finite", name, i)
		}
	}
	return nil
}

// Class returns operator class.
func (pb PB1D) Class() physics.OperatorClass {
	return physics.ClassSPD
}

// Dim returns dimension.
func (pb PB1D) Dim() int {
	if pb.N < 0 {
		return 0
	}
	return pb.N
}

// Residual computes residual.
func (pb PB1D) Residual(dst, u []float64) error {
	if err := pb.checkParams(); err != nil {
		return err
	}
	if len(dst) != pb.N {
		return fmt.Errorf("water: dst length %d, want %d", len(dst), pb.N)
	}
	if err := pb.checkVec("u", u); err != nil {
		return err
	}
	c := pb.coeff()
	prev := u[0]
	for i := 0; i < pb.N; i++ {
		curr := u[i]
		left := curr
		if i > 0 {
			left = prev
		}
		right := curr
		if i < pb.N-1 {
			right = u[i+1]
		}
		dst[i] = -c*(right-2*curr+left) + 2*math.Sinh(curr) - pb.Amp*math.Cos(math.Pi*pb.x(i))
		prev = curr
	}
	return nil
}

func (pb PB1D) applyJac(dst, u, v []float64) error {
	if err := pb.checkParams(); err != nil {
		return err
	}
	if len(dst) != pb.N {
		return fmt.Errorf("water: dst length %d, want %d", len(dst), pb.N)
	}
	if err := pb.checkVec("u", u); err != nil {
		return err
	}
	if err := pb.checkVec("v", v); err != nil {
		return err
	}
	c := pb.coeff()
	prev := v[0]
	for i := 0; i < pb.N; i++ {
		curr := v[i]
		left := curr
		if i > 0 {
			left = prev
		}
		right := curr
		if i < pb.N-1 {
			right = v[i+1]
		}
		dst[i] = -c*(right-2*curr+left) + 2*math.Cosh(u[i])*curr
		prev = curr
	}
	return nil
}

// JVP applies Jacobian.
func (pb PB1D) JVP(dst, u, v []float64) error {
	return pb.applyJac(dst, u, v)
}

// VJP applies transpose Jacobian.
func (pb PB1D) VJP(dst, u, w []float64) error {
	return pb.applyJac(dst, u, w)
}

// Diagonal returns Jacobian diagonal.
func (pb PB1D) Diagonal(dst, u []float64) error {
	if err := pb.checkParams(); err != nil {
		return err
	}
	if len(dst) != pb.N {
		return fmt.Errorf("water: dst length %d, want %d", len(dst), pb.N)
	}
	if err := pb.checkVec("u", u); err != nil {
		return err
	}
	c := pb.coeff()
	for i := 0; i < pb.N; i++ {
		dst[i] = 2*c + 2*math.Cosh(u[i])
	}
	return nil
}

// Admissible checks state.
func (pb PB1D) Admissible(u []float64) error {
	if err := pb.checkParams(); err != nil {
		return err
	}
	return pb.checkVec("u", u)
}

func (pb PB1D) objective(u []float64) float64 {
	sum := 0.0
	for i := 0; i < pb.N && i < len(u); i++ {
		sum += math.Cosh(u[i])
	}
	return sum / float64(pb.N)
}

func (pb PB1D) jacDiag(i int, u []float64) float64 {
	c := pb.coeff()
	lap := 2.0
	if pb.N == 1 {
		lap = 0
	} else if i == 0 || i == pb.N-1 {
		lap = 1
	}
	return lap*c + 2*math.Cosh(u[i])
}

func (pb PB1D) tridiagPrecond(u []float64) solver.Preconditioner {
	n := pb.N
	if n <= 0 || len(u) != n {
		return func(dst, r []float64) error {
			if len(dst) != len(r) {
				return fmt.Errorf("water: preconditioner length mismatch")
			}
			copy(dst, r)
			return nil
		}
	}
	for _, x := range u {
		if !pbFinite(x) {
			return func(dst, r []float64) error {
				return fmt.Errorf("water: preconditioner non-finite state")
			}
		}
	}
	c := pb.coeff()
	sub := make([]float64, n)
	denom := make([]float64, n)
	cp := make([]float64, n)
	bad := false
	for i := 0; i < n; i++ {
		if i > 0 {
			sub[i] = -c
		}
		b := pb.jacDiag(i, u)
		if i == 0 {
			denom[i] = b
		} else {
			denom[i] = b - sub[i]*cp[i-1]
		}
		if denom[i] == 0 || !pbFinite(denom[i]) {
			bad = true
		}
		if i < n-1 && !bad {
			cp[i] = -c / denom[i]
		}
	}
	return func(dst, r []float64) error {
		if bad {
			return fmt.Errorf("water: singular tridiagonal preconditioner")
		}
		if len(dst) != n || len(r) != n {
			return fmt.Errorf("water: preconditioner length mismatch")
		}
		dp := make([]float64, n)
		for i := 0; i < n; i++ {
			if !pbFinite(r[i]) {
				return fmt.Errorf("water: preconditioner non-finite rhs")
			}
			if i == 0 {
				dp[i] = r[i] / denom[i]
			} else {
				dp[i] = (r[i] - sub[i]*dp[i-1]) / denom[i]
			}
		}
		dst[n-1] = dp[n-1]
		for i := n - 2; i >= 0; i-- {
			dst[i] = dp[i] - cp[i]*dst[i+1]
		}
		for i := 0; i < n; i++ {
			if !pbFinite(dst[i]) {
				return fmt.Errorf("water: preconditioner non-finite result")
			}
		}
		return nil
	}
}

func (pb PB1D) tridiagPrecondBuilder() solver.PrecondBuilder {
	return func(u, r []float64) solver.Preconditioner {
		return pb.tridiagPrecond(u)
	}
}

func (pb PB1D) linearOpAt(u []float64) solver.LinearOp {
	uu := pbCloneVec(u)
	return func(dst, v []float64) error {
		return pb.JVP(dst, uu, v)
	}
}

func (pb PB1D) nonlinearSystem() solver.NonlinearSystem {
	return solver.NonlinearSystem{
		Residual:   pb.Residual,
		JVP:        pb.linearOpAt,
		VJP:        pb.linearOpAt,
		Admissible: pb.Admissible,
	}
}

// SolvePB1D solves nonlinear system.
func SolvePB1D(n int, length, lambda, amp float64, learnedPrecond solver.PrecondBuilder) ([]float64, solver.NewtonResult, error) {
	pb := PB1D{N: n, Length: length, Lambda: lambda, Amp: amp}
	if err := pb.checkParams(); err != nil {
		return nil, solver.NewtonResult{}, err
	}
	u := make([]float64, n)
	cfg := solver.NewtonConfig{
		MaxIter:      50,
		AbsTol:       1e-14,
		RelTol:       1e-14,
		ArmijoC:      1e-4,
		MaxBacktrack: 50,
		ETAInit:      1e-10,
		ETAMin:       1e-13,
		ETAMax:       0.5,
		Krylov:       solver.KrylovConfig{MaxIter: 500, Restart: 30, RelTol: 1e-12, AbsTol: 1e-14},
	}
	res, err := solver.SolveNewtonFGMRES(pb.nonlinearSystem(), u, learnedPrecond, pb.tridiagPrecondBuilder(), cfg)
	if err != nil {
		return u, res, err
	}
	rvec := make([]float64, n)
	if rerr := pb.Residual(rvec, u); rerr != nil {
		return u, res, rerr
	}
	res.ResidualNorm = pbNorm2(rvec)
	if !res.Converged {
		return u, res, fmt.Errorf("water: Newton did not converge: %+v", res)
	}
	return u, res, nil
}

func pbObjectiveForAmp(n int, length, lambda, amp float64) (float64, error) {
	pb := PB1D{N: n, Length: length, Lambda: lambda, Amp: amp}
	phi, _, err := SolvePB1D(n, length, lambda, amp, nil)
	if err != nil {
		return 0, err
	}
	return pb.objective(phi), nil
}

// pbSetAdjointField sets an unexported AdjointProblem field by name.
// solver.AdjointProblem keeps its derivative fields unexported and
// exposes no constructor, so external callers must set them this way
// in order to use solver.SolveAdjoint.
func pbSetAdjointField(prob *solver.AdjointProblem, name string, value any) error {
	v := reflect.ValueOf(prob).Elem().FieldByName(name)
	if !v.IsValid() {
		return fmt.Errorf("water: adjoint field %s missing", name)
	}
	rv := reflect.ValueOf(value)
	if !rv.Type().AssignableTo(v.Type()) {
		return fmt.Errorf("water: adjoint field %s type mismatch", name)
	}
	reflect.NewAt(v.Type(), unsafe.Pointer(v.UnsafeAddr())).Elem().Set(rv)
	return nil
}

// SolvePB1DAdjoint solves adjoint gradient.
func SolvePB1DAdjoint(n int, length, lambda, amp float64) (obj float64, gradA float64, resNorm float64, err error) {
	pb := PB1D{N: n, Length: length, Lambda: lambda, Amp: amp}
	if cerr := pb.checkParams(); cerr != nil {
		return 0, 0, 0, cerr
	}
	phi, _, serr := SolvePB1D(n, length, lambda, amp, nil)
	if serr != nil {
		return 0, 0, 0, serr
	}
	rvec := make([]float64, n)
	if rerr := pb.Residual(rvec, phi); rerr != nil {
		return 0, 0, 0, rerr
	}
	resNorm = pbNorm2(rvec)
	obj = pb.objective(phi)
	state := pbCloneVec(phi)
	var dJdU func(u, theta []float64) ([]float64, error) = func(u, theta []float64) ([]float64, error) {
		if len(u) != n {
			return nil, fmt.Errorf("water: dJdU length %d, want %d", len(u), n)
		}
		out := make([]float64, n)
		for i := range u {
			out[i] = math.Sinh(u[i]) / float64(n)
		}
		return out, nil
	}
	var dJdTheta func(u, theta []float64) ([]float64, error) = func(u, theta []float64) ([]float64, error) {
		return []float64{0}, nil
	}
	dRdUT := solver.LinearOp(func(dst, x []float64) error {
		return pb.VJP(dst, state, x)
	})
	var dRdThetaT func(lambda, u, theta []float64) ([]float64, error) = func(lambdaVec, u, theta []float64) ([]float64, error) {
		if len(lambdaVec) != n {
			return nil, fmt.Errorf("water: dRdThetaT length %d, want %d", len(lambdaVec), n)
		}
		sum := 0.0
		for i := 0; i < n; i++ {
			sum += lambdaVec[i] * (-math.Cos(math.Pi * pb.x(i)))
		}
		return []float64{sum}, nil
	}
	prob := solver.AdjointProblem{
		State: pbCloneVec(phi),
		Theta: []float64{amp},
		SolveFwd: func(theta []float64) ([]float64, error) {
			if len(theta) != 1 {
				return nil, fmt.Errorf("water: theta length %d, want 1", len(theta))
			}
			sol, _, ferr := SolvePB1D(n, length, lambda, theta[0], nil)
			if ferr != nil {
				return nil, ferr
			}
			return sol, nil
		},
		Objective: func(u, theta []float64) float64 {
			return pb.objective(u)
		},
	}
	if ferr := pbSetAdjointField(&prob, "dJdU", dJdU); ferr != nil {
		return obj, 0, resNorm, ferr
	}
	if ferr := pbSetAdjointField(&prob, "dJdTheta", dJdTheta); ferr != nil {
		return obj, 0, resNorm, ferr
	}
	if ferr := pbSetAdjointField(&prob, "dRdUT", dRdUT); ferr != nil {
		return obj, 0, resNorm, ferr
	}
	if ferr := pbSetAdjointField(&prob, "dRdThetaT", dRdThetaT); ferr != nil {
		return obj, 0, resNorm, ferr
	}
	precond := pb.tridiagPrecond(phi)
	adj, aerr := solver.SolveAdjoint(prob, precond, solver.KrylovConfig{MaxIter: 500, Restart: 30, RelTol: 1e-13, AbsTol: 1e-14})
	if aerr != nil {
		return obj, 0, resNorm, aerr
	}
	if len(adj.GradTheta) != 1 {
		return obj, 0, resNorm, fmt.Errorf("water: adjoint gradient length %d, want 1", len(adj.GradTheta))
	}
	if !adj.Linear.Converged {
		return obj, adj.GradTheta[0], resNorm, fmt.Errorf("water: adjoint linear solve did not converge: %+v", adj.Linear)
	}
	return obj, adj.GradTheta[0], resNorm, nil
}

// PBReport summarizes verification.
type PBReport struct {
	ResidualNorm   float64
	Objective      float64
	AdjointGrad    float64
	FDCenteredGrad float64
	Diff           float64
	TaylorRatio    float64
	Passed         bool
}

// RunPBAdjointVerification runs checks.
func RunPBAdjointVerification() (PBReport, error) {
	const n = 64
	const length = 1.0
	const lambda = 0.1
	const amp = 1.0
	obj, grad, resNorm, err := SolvePB1DAdjoint(n, length, lambda, amp)
	if err != nil {
		return PBReport{ResidualNorm: resNorm, Objective: obj, AdjointGrad: grad}, err
	}
	const hFD = 1e-4
	objPlus, err := pbObjectiveForAmp(n, length, lambda, amp+hFD)
	if err != nil {
		return PBReport{ResidualNorm: resNorm, Objective: obj, AdjointGrad: grad}, err
	}
	objMinus, err := pbObjectiveForAmp(n, length, lambda, amp-hFD)
	if err != nil {
		return PBReport{ResidualNorm: resNorm, Objective: obj, AdjointGrad: grad}, err
	}
	fdGrad := (objPlus - objMinus) / (2 * hFD)
	diff := math.Abs(fdGrad - grad)
	steps := []float64{1e-2, 5e-3, 2.5e-3, 1.25e-3}
	errs, err := solver.TaylorGradientTest(
		func(theta []float64) (float64, error) {
			if len(theta) != 1 {
				return 0, fmt.Errorf("water: theta length %d, want 1", len(theta))
			}
			return pbObjectiveForAmp(n, length, lambda, theta[0])
		},
		[]float64{amp}, []float64{grad}, []float64{1}, steps)
	if err != nil {
		return PBReport{ResidualNorm: resNorm, Objective: obj, AdjointGrad: grad, FDCenteredGrad: fdGrad, Diff: diff}, err
	}
	ratio := math.Inf(1)
	for i := 0; i+1 < len(errs); i++ {
		var r float64
		if errs[i+1] == 0 {
			r = math.Inf(1)
		} else {
			r = errs[i] / errs[i+1]
		}
		if i == 0 || r < ratio {
			ratio = r
		}
	}
	passed := resNorm < 1e-13 && diff < 1e-9 && ratio >= 3.8 && pbFinite(obj) && pbFinite(grad) && pbFinite(fdGrad)
	return PBReport{
		ResidualNorm:   resNorm,
		Objective:      obj,
		AdjointGrad:    grad,
		FDCenteredGrad: fdGrad,
		Diff:           diff,
		TaylorRatio:    ratio,
		Passed:         passed,
	}, nil
}
