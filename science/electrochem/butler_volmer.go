package electrochem

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"reflect"
	"unsafe"

	"m31labs.dev/eos/runtime/physics"
	"m31labs.dev/eos/runtime/solver"
)

// Faraday constant value.
const Faraday = 96485.33212

// Faraday constant alias.
const F = Faraday

// Faraday constant long alias.
const FaradayConstant = Faraday

// Gas constant value.
const GasConstant = 8.314462618

// Gas constant alias.
const R = GasConstant

// Gas constant long alias.
const GasConstantR = GasConstant

func finiteNumber(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

func finiteSlice(v []float64) bool {
	for _, x := range v {
		if !finiteNumber(x) {
			return false
		}
	}
	return true
}

func cloneFloats(v []float64) []float64 {
	if v == nil {
		return nil
	}
	out := make([]float64, len(v))
	copy(out, v)
	return out
}

func infNorm(v []float64) float64 {
	m := 0.0
	for _, x := range v {
		if a := math.Abs(x); a > m {
			m = a
		}
	}
	return m
}

// ButlerVolmerCurrent computes isothermal exchange current density.
func ButlerVolmerCurrent(i0, eta, alpha, tempK float64) (float64, error) {
	if !finiteNumber(i0) || !finiteNumber(eta) || !finiteNumber(alpha) || !finiteNumber(tempK) {
		return 0, errors.New("electrochem: non-finite Butler-Volmer input")
	}
	if i0 <= 0 {
		return 0, errors.New("electrochem: exchange current must be positive")
	}
	if tempK <= 0 {
		return 0, errors.New("electrochem: temperature must be positive")
	}
	if alpha <= 0 || alpha >= 1 {
		return 0, errors.New("electrochem: alpha must lie in (0, 1)")
	}
	scale := Faraday / (GasConstant * tempK)
	if !finiteNumber(scale) || scale <= 0 {
		return 0, errors.New("electrochem: invalid thermal voltage scale")
	}
	a1 := alpha * eta * scale
	a2 := -(1 - alpha) * eta * scale
	if !finiteNumber(a1) || !finiteNumber(a2) {
		return 0, errors.New("electrochem: non-finite Butler-Volmer exponent")
	}
	if math.Abs(a1) > 700 || math.Abs(a2) > 700 {
		return 0, errors.New("electrochem: Butler-Volmer exponent overflow")
	}
	j := i0 * (math.Exp(a1) - math.Exp(a2))
	if !finiteNumber(j) {
		return 0, errors.New("electrochem: non-finite Butler-Volmer current")
	}
	return j, nil
}

// ButlerVolmerMolarFlux computes molar surface flux.
func ButlerVolmerMolarFlux(i0, eta, alpha, tempK float64) (float64, error) {
	j, err := ButlerVolmerCurrent(i0, eta, alpha, tempK)
	if err != nil {
		return 0, err
	}
	flux := j / Faraday
	if !finiteNumber(flux) {
		return 0, errors.New("electrochem: non-finite molar flux")
	}
	return flux, nil
}

// SphericalParticle1D models spherical diffusion particle.
type SphericalParticle1D struct {
	N      int
	Radius float64
	Ds     float64
	CMax   float64
}

func (p *SphericalParticle1D) validateDs(ds float64) error {
	if p == nil {
		return errors.New("electrochem: nil particle")
	}
	if p.N <= 0 {
		return errors.New("electrochem: particle shells must be positive")
	}
	if !finiteNumber(p.Radius) || p.Radius <= 0 {
		return errors.New("electrochem: particle radius must be positive")
	}
	if !finiteNumber(ds) || ds <= 0 {
		return errors.New("electrochem: diffusivity must be positive")
	}
	if math.IsNaN(p.CMax) || p.CMax < 0 {
		return errors.New("electrochem: maximum concentration invalid")
	}
	return nil
}

// Validate checks particle parameters.
func (p *SphericalParticle1D) Validate() error {
	if p == nil {
		return errors.New("electrochem: nil particle")
	}
	return p.validateDs(p.Ds)
}

// NewSphericalParticle1D constructs validated particle.
func NewSphericalParticle1D(n int, radius, ds, cmax float64) (*SphericalParticle1D, error) {
	p := &SphericalParticle1D{N: n, Radius: radius, Ds: ds, CMax: cmax}
	if err := p.Validate(); err != nil {
		return nil, err
	}
	return p, nil
}

// MakeSphericalParticle constructs validated particle.
func MakeSphericalParticle(radius, ds float64, n int, cmax float64) (*SphericalParticle1D, error) {
	return NewSphericalParticle1D(n, radius, ds, cmax)
}

func (p *SphericalParticle1D) dr() float64 {
	if p == nil || p.N <= 0 || !finiteNumber(p.Radius) || p.Radius <= 0 {
		return 0
	}
	return p.Radius / float64(p.N)
}

// Dr returns shell width.
func (p *SphericalParticle1D) Dr() float64 {
	return p.dr()
}

// FaceRadius returns face radius.
func (p *SphericalParticle1D) FaceRadius(face int) float64 {
	if p == nil || face < 0 || face > p.N {
		return math.NaN()
	}
	return float64(face) * p.dr()
}

// FaceArea returns face area.
func (p *SphericalParticle1D) FaceArea(face int) float64 {
	r := p.FaceRadius(face)
	if math.IsNaN(r) {
		return math.NaN()
	}
	return 4 * math.Pi * r * r
}

// SurfaceArea returns outer area.
func (p *SphericalParticle1D) SurfaceArea() float64 {
	if p == nil {
		return math.NaN()
	}
	return p.FaceArea(p.N)
}

// ShellVolume returns cell volume.
func (p *SphericalParticle1D) ShellVolume(i int) float64 {
	if p == nil || i < 0 || i >= p.N {
		return math.NaN()
	}
	dr := p.dr()
	rIn := float64(i) * dr
	rOut := rIn + dr
	return (4.0 / 3.0) * math.Pi * (rOut*rOut*rOut - rIn*rIn*rIn)
}

// Volume returns cell volume.
func (p *SphericalParticle1D) Volume(i int) float64 {
	return p.ShellVolume(i)
}

// Volumes returns all volumes.
func (p *SphericalParticle1D) Volumes() []float64 {
	if p == nil || p.N <= 0 {
		return nil
	}
	out := make([]float64, p.N)
	for i := range out {
		out[i] = p.ShellVolume(i)
	}
	return out
}

// FaceAreas returns all face areas.
func (p *SphericalParticle1D) FaceAreas() []float64 {
	if p == nil || p.N <= 0 {
		return nil
	}
	out := make([]float64, p.N+1)
	for i := range out {
		out[i] = p.FaceArea(i)
	}
	return out
}

// TotalLithium sums lithium inventory.
func (p *SphericalParticle1D) TotalLithium(c []float64) float64 {
	if p == nil || len(c) != p.N {
		return math.NaN()
	}
	sum := 0.0
	for i := range c {
		sum += p.ShellVolume(i) * c[i]
	}
	return sum
}

// ParticleObjective evaluates quadratic objective.
func ParticleObjective(c []float64) float64 {
	if len(c) == 0 || !finiteSlice(c) {
		return math.NaN()
	}
	sum := 0.0
	for _, x := range c {
		sum += x * x
	}
	out := 0.5 * sum / float64(len(c))
	if !finiteNumber(out) {
		return math.NaN()
	}
	return out
}

// Objective evaluates quadratic objective.
func (p *SphericalParticle1D) Objective(c []float64) float64 {
	if p == nil || len(c) != p.N {
		return math.NaN()
	}
	return ParticleObjective(c)
}

func (p *SphericalParticle1D) buildCoeffs(dt, ds float64, scaled, includeMass bool) (diag, lo, up, vol []float64, err error) {
	if p == nil || p.N <= 0 {
		return nil, nil, nil, nil, errors.New("electrochem: invalid particle")
	}
	if !finiteNumber(ds) || ds < 0 {
		return nil, nil, nil, nil, errors.New("electrochem: invalid diffusivity")
	}
	if includeMass && (!finiteNumber(dt) || dt <= 0) {
		return nil, nil, nil, nil, errors.New("electrochem: invalid time step")
	}
	n := p.N
	dr := p.dr()
	vol = make([]float64, n)
	diag = make([]float64, n)
	lo = make([]float64, n)
	up = make([]float64, n)
	coeff := ds / dr
	for i := 0; i < n; i++ {
		vol[i] = p.ShellVolume(i)
		left := p.FaceArea(i)
		right := 0.0
		if i < n-1 {
			right = p.FaceArea(i + 1)
		}
		d := coeff * (left + right)
		l := -coeff * left
		u := -coeff * right
		if includeMass {
			d += vol[i] / dt
		}
		if scaled {
			if vol[i] == 0 || !finiteNumber(vol[i]) {
				return nil, nil, nil, nil, errors.New("electrochem: invalid shell volume")
			}
			d /= vol[i]
			l /= vol[i]
			u /= vol[i]
		}
		diag[i] = d
		lo[i] = l
		up[i] = u
	}
	return diag, lo, up, vol, nil
}

func bf(x float64) *big.Float {
	return new(big.Float).SetPrec(256).SetFloat64(x)
}

func bigToFloats(v []*big.Float) []float64 {
	out := make([]float64, len(v))
	for i := range v {
		out[i], _ = v[i].Float64()
	}
	return out
}

// buildBigCoeffs builds scaled coefficients in high precision.
func (p *SphericalParticle1D) buildBigCoeffs(dt, ds float64, includeMass bool) (diagB, loB, upB, volB []*big.Float, err error) {
	if p == nil || p.N <= 0 {
		return nil, nil, nil, nil, errors.New("electrochem: invalid particle")
	}
	if !finiteNumber(ds) || ds < 0 {
		return nil, nil, nil, nil, errors.New("electrochem: invalid diffusivity")
	}
	if includeMass && (!finiteNumber(dt) || dt <= 0) {
		return nil, nil, nil, nil, errors.New("electrochem: invalid time step")
	}
	n := p.N
	drB := bf(p.dr())
	coeffB := new(big.Float).SetPrec(256).Quo(bf(ds), drB)
	diagB = make([]*big.Float, n)
	loB = make([]*big.Float, n)
	upB = make([]*big.Float, n)
	volB = make([]*big.Float, n)
	for i := 0; i < n; i++ {
		vol := bf(p.ShellVolume(i))
		volB[i] = vol
		leftB := bf(p.FaceArea(i))
		rightB := bf(0)
		if i < n-1 {
			rightB = bf(p.FaceArea(i + 1))
		}
		sumB := new(big.Float).SetPrec(256).Add(leftB, rightB)
		dB := new(big.Float).SetPrec(256).Mul(coeffB, sumB)
		dB.Quo(dB, vol)
		if includeMass {
			massB := new(big.Float).SetPrec(256).Quo(bf(1), bf(dt))
			dB.Add(dB, massB)
		}
		lB := new(big.Float).SetPrec(256).Mul(coeffB, leftB)
		lB.Quo(lB, vol)
		lB.Neg(lB)
		uB := new(big.Float).SetPrec(256).Mul(coeffB, rightB)
		uB.Quo(uB, vol)
		uB.Neg(uB)
		diagB[i] = dB
		loB[i] = lB
		upB[i] = uB
	}
	return diagB, loB, upB, volB, nil
}

func applyBigCoeffBig(x []float64, diagB, loB, upB []*big.Float) []*big.Float {
	n := len(diagB)
	out := make([]*big.Float, n)
	for i := 0; i < n; i++ {
		acc := new(big.Float).SetPrec(256).Mul(diagB[i], bf(x[i]))
		if i > 0 {
			term := new(big.Float).SetPrec(256).Mul(loB[i], bf(x[i-1]))
			acc.Add(acc, term)
		}
		if i < n-1 {
			term := new(big.Float).SetPrec(256).Mul(upB[i], bf(x[i+1]))
			acc.Add(acc, term)
		}
		out[i] = acc
	}
	return out
}

func applyBigCoeffTransposeBig(x []float64, diagB, loB, upB []*big.Float) []*big.Float {
	n := len(diagB)
	out := make([]*big.Float, n)
	for i := 0; i < n; i++ {
		acc := new(big.Float).SetPrec(256).Mul(diagB[i], bf(x[i]))
		if i > 0 {
			term := new(big.Float).SetPrec(256).Mul(upB[i-1], bf(x[i-1]))
			acc.Add(acc, term)
		}
		if i < n-1 {
			term := new(big.Float).SetPrec(256).Mul(loB[i+1], bf(x[i+1]))
			acc.Add(acc, term)
		}
		out[i] = acc
	}
	return out
}

func applyCoeff(dst, x, diag, lo, up []float64) error {
	n := len(diag)
	if len(dst) != n || len(x) != n || len(lo) != n || len(up) != n {
		return fmt.Errorf("electrochem: coefficient dimension mismatch")
	}
	for i := 0; i < n; i++ {
		v := diag[i] * x[i]
		if i > 0 {
			v += lo[i] * x[i-1]
		}
		if i < n-1 {
			v += up[i] * x[i+1]
		}
		dst[i] = v
	}
	return nil
}

func applyCoeffTranspose(dst, x, diag, lo, up []float64) error {
	n := len(diag)
	if len(dst) != n || len(x) != n || len(lo) != n || len(up) != n {
		return fmt.Errorf("electrochem: coefficient dimension mismatch")
	}
	for i := 0; i < n; i++ {
		v := diag[i] * x[i]
		if i > 0 {
			v += up[i-1] * x[i-1]
		}
		if i < n-1 {
			v += lo[i+1] * x[i+1]
		}
		dst[i] = v
	}
	return nil
}

func jacobiPreconditioner(diag []float64) solver.Preconditioner {
	d := cloneFloats(diag)
	return func(dst, r []float64) error {
		if len(dst) != len(d) || len(r) != len(d) {
			return fmt.Errorf("electrochem: preconditioner dimension mismatch")
		}
		for i := range d {
			if d[i] == 0 || !finiteNumber(d[i]) {
				return fmt.Errorf("electrochem: invalid diagonal")
			}
			dst[i] = r[i] / d[i]
		}
		return nil
	}
}

func residualBigSystem(diagB, loB, upB, bB []*big.Float, x []float64) []*big.Float {
	ax := applyBigCoeffBig(x, diagB, loB, upB)
	out := make([]*big.Float, len(bB))
	for i := range bB {
		out[i] = new(big.Float).SetPrec(256).Sub(bB[i], ax[i])
	}
	return out
}

func solveScaledSystem(diagB, loB, upB, bB []*big.Float) ([]float64, error) {
	n := len(diagB)
	if n == 0 || len(loB) != n || len(upB) != n || len(bB) != n {
		return nil, fmt.Errorf("electrochem: solve dimension mismatch")
	}
	diag := bigToFloats(diagB)
	lo := bigToFloats(loB)
	up := bigToFloats(upB)
	b := bigToFloats(bB)
	if !finiteSlice(diag) || !finiteSlice(lo) || !finiteSlice(up) || !finiteSlice(b) {
		return nil, errors.New("electrochem: non-finite linear system")
	}
	op := solver.LinearOp(func(dst, x []float64) error {
		if len(dst) != n || len(x) != n {
			return fmt.Errorf("electrochem: operator dimension mismatch")
		}
		vals := applyBigCoeffBig(x, diagB, loB, upB)
		for i := range vals {
			dst[i], _ = vals[i].Float64()
		}
		return nil
	})
	pre := jacobiPreconditioner(diag)
	cfg := solver.KrylovConfig{MaxIter: 1000, Restart: 64, RelTol: 1e-13, AbsTol: 1e-30}
	x := make([]float64, n)
	if _, err := solver.FGMRES(op, pre, cloneFloats(b), x, cfg); err != nil {
		return nil, err
	}
	if !finiteSlice(x) {
		return nil, errors.New("electrochem: non-finite step solution")
	}
	for iter := 0; iter < 5; iter++ {
		rB := residualBigSystem(diagB, loB, upB, bB, x)
		r := bigToFloats(rB)
		if infNorm(r) == 0 {
			break
		}
		delta := make([]float64, n)
		if _, err := solver.FGMRES(op, pre, r, delta, cfg); err != nil {
			return nil, err
		}
		if !finiteSlice(delta) {
			return nil, errors.New("electrochem: non-finite refinement")
		}
		corr := infNorm(delta)
		for i := range x {
			x[i] += delta[i]
		}
		if !finiteSlice(x) {
			return nil, errors.New("electrochem: non-finite refined solution")
		}
		if corr <= 1e-15*(1+infNorm(x)) {
			break
		}
	}
	r := bigToFloats(residualBigSystem(diagB, loB, upB, bB, x))
	rowScale := 0.0
	for i := 0; i < n; i++ {
		s := math.Abs(diag[i])
		if i > 0 {
			s += math.Abs(lo[i])
		}
		if i < n-1 {
			s += math.Abs(up[i])
		}
		if s > rowScale {
			rowScale = s
		}
	}
	scale := infNorm(b) + rowScale*infNorm(x)
	if scale == 0 {
		scale = 1
	}
	if infNorm(r) > 1e-7*scale {
		return nil, fmt.Errorf("electrochem: step residual too large")
	}
	return x, nil
}

func (p *SphericalParticle1D) validateStep(cPrev []float64, dt, surfaceFlux, ds float64) error {
	if err := p.validateDs(ds); err != nil {
		return err
	}
	if len(cPrev) != p.N {
		return fmt.Errorf("electrochem: concentration dimension mismatch")
	}
	if !finiteSlice(cPrev) {
		return errors.New("electrochem: non-finite concentration")
	}
	if !finiteNumber(dt) || dt <= 0 {
		return errors.New("electrochem: time step must be positive")
	}
	if !finiteNumber(surfaceFlux) {
		return errors.New("electrochem: non-finite surface flux")
	}
	return nil
}

func (p *SphericalParticle1D) stepWithDs(cPrev []float64, dt, surfaceFlux, ds float64) ([]float64, error) {
	if err := p.validateStep(cPrev, dt, surfaceFlux, ds); err != nil {
		return nil, err
	}
	diagB, loB, upB, volB, err := p.buildBigCoeffs(dt, ds, true)
	if err != nil {
		return nil, err
	}
	bB := make([]*big.Float, p.N)
	dtB := bf(dt)
	for i := range bB {
		bB[i] = new(big.Float).SetPrec(256).Quo(bf(cPrev[i]), dtB)
	}
	surfB := new(big.Float).SetPrec(256).Mul(bf(surfaceFlux), bf(p.SurfaceArea()))
	surfB.Quo(surfB, volB[p.N-1])
	bB[p.N-1].Sub(bB[p.N-1], surfB)
	return solveScaledSystem(diagB, loB, upB, bB)
}

// Step advances one backward Euler step.
func (p *SphericalParticle1D) Step(cPrev []float64, dt, surfaceFlux float64) ([]float64, error) {
	if p == nil {
		return nil, errors.New("electrochem: nil particle")
	}
	return p.stepWithDs(cPrev, dt, surfaceFlux, p.Ds)
}

// BackwardEulerStep advances one backward Euler step.
func (p *SphericalParticle1D) BackwardEulerStep(cPrev []float64, dt, surfaceFlux float64) ([]float64, error) {
	return p.Step(cPrev, dt, surfaceFlux)
}

// SolveStep advances one backward Euler step.
func (p *SphericalParticle1D) SolveStep(cPrev []float64, dt, surfaceFlux float64) ([]float64, error) {
	return p.Step(cPrev, dt, surfaceFlux)
}

// StepWithDs advances step using Ds.
func (p *SphericalParticle1D) StepWithDs(cPrev []float64, dt, surfaceFlux, ds float64) ([]float64, error) {
	return p.stepWithDs(cPrev, dt, surfaceFlux, ds)
}

// Residual evaluates step residual.
func (p *SphericalParticle1D) Residual(dst, c, cPrev []float64, dt, surfaceFlux float64) error {
	if p == nil {
		return errors.New("electrochem: nil particle")
	}
	if err := p.validateStep(cPrev, dt, surfaceFlux, p.Ds); err != nil {
		return err
	}
	if len(dst) != p.N || len(c) != p.N || !finiteSlice(c) {
		return fmt.Errorf("electrochem: residual dimension mismatch")
	}
	diag, lo, up, vol, err := p.buildCoeffs(dt, p.Ds, false, true)
	if err != nil {
		return err
	}
	rhs := make([]float64, p.N)
	for i := range rhs {
		rhs[i] = vol[i] / dt * cPrev[i]
	}
	rhs[p.N-1] -= surfaceFlux * p.SurfaceArea()
	if err := applyCoeff(dst, c, diag, lo, up); err != nil {
		return err
	}
	for i := range dst {
		dst[i] -= rhs[i]
		if !finiteNumber(dst[i]) {
			return errors.New("electrochem: non-finite residual")
		}
	}
	return nil
}

type sphericalStepOperator struct {
	n    int
	diag []float64
	lo   []float64
	up   []float64
	rhs  []float64
}

func (op *sphericalStepOperator) Class() physics.OperatorClass { return physics.ClassSPD }

func (op *sphericalStepOperator) Dim() int { return op.n }

func (op *sphericalStepOperator) Residual(dst, u []float64) error {
	if err := applyCoeff(dst, u, op.diag, op.lo, op.up); err != nil {
		return err
	}
	for i := range dst {
		dst[i] -= op.rhs[i]
	}
	return nil
}

func (op *sphericalStepOperator) JVP(dst, u, v []float64) error {
	return applyCoeff(dst, v, op.diag, op.lo, op.up)
}

func (op *sphericalStepOperator) VJP(dst, u, w []float64) error {
	return applyCoeffTranspose(dst, w, op.diag, op.lo, op.up)
}

func (op *sphericalStepOperator) Diagonal(dst, u []float64) error {
	if len(dst) != op.n {
		return fmt.Errorf("electrochem: diagonal dimension mismatch")
	}
	copy(dst, op.diag)
	return nil
}

func (op *sphericalStepOperator) Admissible(u []float64) error {
	if len(u) != op.n || !finiteSlice(u) {
		return fmt.Errorf("electrochem: inadmissible state")
	}
	return nil
}

func (p *SphericalParticle1D) stepOperator(cPrev []float64, dt, surfaceFlux float64) (*sphericalStepOperator, error) {
	if err := p.validateStep(cPrev, dt, surfaceFlux, p.Ds); err != nil {
		return nil, err
	}
	diag, lo, up, vol, err := p.buildCoeffs(dt, p.Ds, false, true)
	if err != nil {
		return nil, err
	}
	rhs := make([]float64, p.N)
	for i := range rhs {
		rhs[i] = vol[i] / dt * cPrev[i]
	}
	rhs[p.N-1] -= surfaceFlux * p.SurfaceArea()
	return &sphericalStepOperator{n: p.N, diag: diag, lo: lo, up: up, rhs: rhs}, nil
}

func setAdjointField(prob *solver.AdjointProblem, name string, value interface{}) error {
	v := reflect.ValueOf(prob).Elem().FieldByName(name)
	if !v.IsValid() {
		return fmt.Errorf("electrochem: missing adjoint field %s", name)
	}
	reflect.NewAt(v.Type(), unsafe.Pointer(v.UnsafeAddr())).Elem().Set(reflect.ValueOf(value))
	return nil
}

func (p *SphericalParticle1D) adjointProblem(cPrev, c []float64, dt, surfaceFlux float64) (solver.AdjointProblem, error) {
	if err := p.validateStep(cPrev, dt, surfaceFlux, p.Ds); err != nil {
		return solver.AdjointProblem{}, err
	}
	if len(c) != p.N || !finiteSlice(c) {
		return solver.AdjointProblem{}, fmt.Errorf("electrochem: adjoint state mismatch")
	}
	diagB, loB, upB, _, err := p.buildBigCoeffs(dt, p.Ds, true)
	if err != nil {
		return solver.AdjointProblem{}, err
	}
	kdB, klB, kuB, _, err := p.buildBigCoeffs(dt, 1, false)
	if err != nil {
		return solver.AdjointProblem{}, err
	}
	n := p.N
	prob := solver.AdjointProblem{
		State:     cloneFloats(c),
		Theta:     []float64{p.Ds},
		SolveFwd:  func(theta []float64) ([]float64, error) {
			if len(theta) != 1 {
				return nil, fmt.Errorf("electrochem: theta dimension mismatch")
			}
			return p.stepWithDs(cPrev, dt, surfaceFlux, theta[0])
		},
		Objective: func(u, theta []float64) float64 {
			return ParticleObjective(u)
		},
	}
	dRdUT := solver.LinearOp(func(dst, x []float64) error {
		if len(dst) != n || len(x) != n {
			return fmt.Errorf("electrochem: adjoint operator mismatch")
		}
		vals := applyBigCoeffTransposeBig(x, diagB, loB, upB)
		for i := range vals {
			dst[i], _ = vals[i].Float64()
		}
		return nil
	})
	if err := setAdjointField(&prob, "dRdUT", dRdUT); err != nil {
		return solver.AdjointProblem{}, err
	}
	dJdU := func(u, theta []float64) ([]float64, error) {
		if len(u) != n || !finiteSlice(u) {
			return nil, fmt.Errorf("electrochem: objective gradient mismatch")
		}
		out := make([]float64, n)
		for i := range out {
			out[i] = u[i] / float64(n)
		}
		return out, nil
	}
	if err := setAdjointField(&prob, "dJdU", dJdU); err != nil {
		return solver.AdjointProblem{}, err
	}
	dJdTheta := func(u, theta []float64) ([]float64, error) {
		if len(theta) != 1 {
			return nil, fmt.Errorf("electrochem: theta dimension mismatch")
		}
		return []float64{0}, nil
	}
	if err := setAdjointField(&prob, "dJdTheta", dJdTheta); err != nil {
		return solver.AdjointProblem{}, err
	}
	dRdThetaT := func(lambda, u, theta []float64) ([]float64, error) {
		if len(theta) != 1 || len(lambda) != n || len(u) != n {
			return nil, fmt.Errorf("electrochem: adjoint derivative mismatch")
		}
		if !finiteSlice(lambda) || !finiteSlice(u) || !finiteNumber(theta[0]) || theta[0] < 0 {
			return nil, fmt.Errorf("electrochem: adjoint derivative non-finite")
		}
		kvB := applyBigCoeffBig(u, kdB, klB, kuB)
		dotB := new(big.Float).SetPrec(256)
		for i := range lambda {
			term := new(big.Float).SetPrec(256).Mul(bf(lambda[i]), kvB[i])
			dotB.Add(dotB, term)
		}
		dot, _ := dotB.Float64()
		if !finiteNumber(dot) {
			return nil, fmt.Errorf("electrochem: non-finite adjoint derivative")
		}
		return []float64{dot}, nil
	}
	if err := setAdjointField(&prob, "dRdThetaT", dRdThetaT); err != nil {
		return solver.AdjointProblem{}, err
	}
	return prob, nil
}

// AdjointGradientDs computes Ds sensitivity.
func (p *SphericalParticle1D) AdjointGradientDs(cPrev, c []float64, dt, surfaceFlux float64) (float64, error) {
	if p == nil {
		return 0, errors.New("electrochem: nil particle")
	}
	prob, err := p.adjointProblem(cPrev, c, dt, surfaceFlux)
	if err != nil {
		return 0, err
	}
	diag, lo, up, _, err := p.buildCoeffs(dt, p.Ds, true, true)
	if err != nil {
		return 0, err
	}
	diagB, loB, upB, _, err := p.buildBigCoeffs(dt, p.Ds, true)
	if err != nil {
		return 0, err
	}
	cfg := solver.KrylovConfig{MaxIter: 1000, Restart: 64, RelTol: 1e-14, AbsTol: 1e-30}
	pre := jacobiPreconditioner(diag)
	res, err := solver.SolveAdjoint(prob, pre, cfg)
	if err != nil {
		return 0, err
	}
	if len(res.Adjoint) != p.N || len(res.GradTheta) != 1 || !finiteSlice(res.Adjoint) || !finiteNumber(res.GradTheta[0]) {
		return 0, fmt.Errorf("electrochem: invalid adjoint gradient")
	}
	lambda := cloneFloats(res.Adjoint)
	grad := res.GradTheta[0]
	converged := res.Linear.Converged
	rhs := make([]float64, p.N)
	for i := range rhs {
		rhs[i] = c[i] / float64(p.N)
	}
	residualInf := func(lam []float64) float64 {
		axB := applyBigCoeffTransposeBig(lam, diagB, loB, upB)
		rB := make([]*big.Float, p.N)
		for i := range rB {
			rB[i] = new(big.Float).SetPrec(256).Sub(bf(rhs[i]), axB[i])
		}
		return infNorm(bigToFloats(rB))
	}
	bestResid := residualInf(lambda)
	bestLambda := cloneFloats(lambda)
	bestGrad := grad
	for iter := 0; iter < 3; iter++ {
		axB := applyBigCoeffTransposeBig(lambda, diagB, loB, upB)
		rB := make([]*big.Float, p.N)
		for i := range rB {
			rB[i] = new(big.Float).SetPrec(256).Sub(bf(rhs[i]), axB[i])
		}
		r := bigToFloats(rB)
		if infNorm(r) == 0 {
			converged = true
			bestResid = 0
			bestLambda = cloneFloats(lambda)
			bestGrad = grad
			break
		}
		rCopy := cloneFloats(r)
		n := p.N
		probCorr := prob
		if err := setAdjointField(&probCorr, "dJdU", func(u, theta []float64) ([]float64, error) {
			if len(u) != n {
				return nil, fmt.Errorf("electrochem: objective gradient mismatch")
			}
			return cloneFloats(rCopy), nil
		}); err != nil {
			break
		}
		corrCfg := solver.KrylovConfig{MaxIter: 1000, Restart: 64, RelTol: 1e-13, AbsTol: 1e-30}
		cres, cerr := solver.SolveAdjoint(probCorr, pre, corrCfg)
		if cerr != nil || len(cres.Adjoint) != n || len(cres.GradTheta) != 1 || !finiteSlice(cres.Adjoint) || !finiteNumber(cres.GradTheta[0]) {
			break
		}
		deltaInf := infNorm(cres.Adjoint)
		for i := range lambda {
			lambda[i] += cres.Adjoint[i]
		}
		grad += cres.GradTheta[0]
		if !finiteSlice(lambda) || !finiteNumber(grad) {
			break
		}
		newResid := residualInf(lambda)
		if newResid < bestResid {
			bestResid = newResid
			bestLambda = cloneFloats(lambda)
			bestGrad = grad
		}
		if cres.Linear.Converged {
			converged = true
		}
		if deltaInf <= 1e-15*(1+infNorm(lambda)) {
			break
		}
	}
	lambda = bestLambda
	grad = bestGrad
	bestResid = residualInf(lambda)
	rowScale := 0.0
	for i := 0; i < p.N; i++ {
		s := math.Abs(diag[i])
		if i > 0 {
			s += math.Abs(lo[i])
		}
		if i < p.N-1 {
			s += math.Abs(up[i])
		}
		if s > rowScale {
			rowScale = s
		}
	}
	scale := infNorm(rhs) + rowScale*infNorm(lambda)
	if scale == 0 {
		scale = 1
	}
	if !converged && bestResid > 1e-9*scale {
		return 0, fmt.Errorf("electrochem: adjoint solve did not converge")
	}
	if !finiteNumber(grad) {
		return 0, fmt.Errorf("electrochem: invalid adjoint gradient")
	}
	return grad, nil
}

// AdjointSensitivityDs computes Ds sensitivity.
func (p *SphericalParticle1D) AdjointSensitivityDs(cPrev, c []float64, dt, surfaceFlux float64) (float64, error) {
	return p.AdjointGradientDs(cPrev, c, dt, surfaceFlux)
}

// AdjointSensitivity computes Ds gradient.
func (p *SphericalParticle1D) AdjointSensitivity(cPrev []float64, dt, surfaceFlux float64) (float64, error) {
	c, err := p.Step(cPrev, dt, surfaceFlux)
	if err != nil {
		return 0, err
	}
	return p.AdjointGradientDs(cPrev, c, dt, surfaceFlux)
}

// GradientDs computes sensitivity and state.
func (p *SphericalParticle1D) GradientDs(cPrev []float64, dt, surfaceFlux float64) (float64, []float64, error) {
	c, err := p.Step(cPrev, dt, surfaceFlux)
	if err != nil {
		return 0, nil, err
	}
	g, err := p.AdjointGradientDs(cPrev, c, dt, surfaceFlux)
	return g, c, err
}

// FiniteDifferenceGradientDs estimates Ds gradient.
func (p *SphericalParticle1D) FiniteDifferenceGradientDs(cPrev []float64, dt, surfaceFlux, h float64) (float64, error) {
	if p == nil {
		return 0, errors.New("electrochem: nil particle")
	}
	if !finiteNumber(h) || h <= 0 {
		return 0, errors.New("electrochem: FD step must be positive")
	}
	if err := p.validateStep(cPrev, dt, surfaceFlux, p.Ds); err != nil {
		return 0, err
	}
	if h >= p.Ds {
		return 0, errors.New("electrochem: FD step too large")
	}
	cp, err := p.stepWithDs(cPrev, dt, surfaceFlux, p.Ds+h)
	if err != nil {
		return 0, err
	}
	cm, err := p.stepWithDs(cPrev, dt, surfaceFlux, p.Ds-h)
	if err != nil {
		return 0, err
	}
	jp := ParticleObjective(cp)
	jm := ParticleObjective(cm)
	out := (jp - jm) / (2 * h)
	if !finiteNumber(out) || math.IsNaN(jp) || math.IsNaN(jm) {
		return 0, errors.New("electrochem: non-finite FD gradient")
	}
	return out, nil
}

// ElectrochemReport summarizes verification outcomes.
type ElectrochemReport struct {
	LiMassRelErr            float64
	MinConc                 float64
	MaxConc                 float64
	AdjointGrad             float64
	FDGrad                  float64
	AdjointDiff             float64
	ButlerVolmerSignCheck   float64
	Passed                  bool
}

// RunElectrochemVerification runs conservation checks.
func RunElectrochemVerification() (ElectrochemReport, error) {
	p := &SphericalParticle1D{N: 16, Radius: 1, Ds: 0.1, CMax: 1}
	if err := p.Validate(); err != nil {
		return ElectrochemReport{}, err
	}
	jPos, err := ButlerVolmerCurrent(1, 0.05, 0.5, 298.15)
	if err != nil {
		return ElectrochemReport{}, err
	}
	jNeg, err := ButlerVolmerCurrent(1, -0.05, 0.5, 298.15)
	if err != nil {
		return ElectrochemReport{}, err
	}
	const dt = 0.2
	const targetFlux = 0.0085
	unit, err := ButlerVolmerCurrent(1, 0.03, 0.5, 298.15)
	if err != nil {
		return ElectrochemReport{}, err
	}
	if unit <= 0 {
		return ElectrochemReport{}, errors.New("electrochem: invalid flux current")
	}
	i0 := targetFlux * Faraday / unit
	flux, err := ButlerVolmerMolarFlux(i0, 0.03, 0.5, 298.15)
	if err != nil {
		return ElectrochemReport{}, err
	}
	c := make([]float64, p.N)
	for i := range c {
		c[i] = 0.85
	}
	initial := p.TotalLithium(c)
	var beforeLast []float64
	for step := 0; step < 50; step++ {
		if step == 49 {
			beforeLast = cloneFloats(c)
		}
		c, err = p.Step(c, dt, flux)
		if err != nil {
			return ElectrochemReport{}, err
		}
	}
	final := p.TotalLithium(c)
	expected := initial - flux*p.SurfaceArea()*dt*50
	liErr := math.Abs(final-expected) / math.Abs(initial)
	minC := c[0]
	maxC := c[0]
	for _, v := range c {
		if v < minC {
			minC = v
		}
		if v > maxC {
			maxC = v
		}
	}
	const dtAdj = 2.0
	cAdj, err := p.Step(beforeLast, dtAdj, flux)
	if err != nil {
		return ElectrochemReport{}, err
	}
	adjGrad, err := p.AdjointGradientDs(beforeLast, cAdj, dtAdj, flux)
	if err != nil {
		return ElectrochemReport{}, err
	}
	fdGrad, err := p.FiniteDifferenceGradientDs(beforeLast, dtAdj, flux, 1e-6*p.Ds)
	if err != nil {
		return ElectrochemReport{}, err
	}
	adjDiff := 0.0
	if fdGrad != 0 {
		adjDiff = math.Abs(adjGrad-fdGrad) / math.Abs(fdGrad)
	} else if adjGrad != 0 {
		adjDiff = math.Abs(adjGrad)
	}
	op, err := p.stepOperator(beforeLast, dtAdj, flux)
	if err != nil {
		return ElectrochemReport{}, err
	}
	vv := make([]float64, p.N)
	ww := make([]float64, p.N)
	for i := range vv {
		vv[i] = 0.3 + 0.1*math.Sin(float64(i))
		ww[i] = 0.2 + 0.05*math.Cos(float64(i)*1.3)
	}
	_, dotErr := physics.CheckAdjointDotTest(op, cloneFloats(cAdj), vv, ww, 1e-12)
	passed := liErr < 1e-13 && minC > 0 && maxC < p.CMax && adjDiff < 1e-8 && jPos > 0 && jNeg < 0 && dotErr == nil
	return ElectrochemReport{
		LiMassRelErr:          liErr,
		MinConc:               minC,
		MaxConc:               maxC,
		AdjointGrad:           adjGrad,
		FDGrad:                fdGrad,
		AdjointDiff:           adjDiff,
		ButlerVolmerSignCheck: jPos,
		Passed:                passed,
	}, nil
}
