package water

import (
	"errors"
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/physics"
)

// Bernoulli computes B(x).
func Bernoulli(x float64) float64 {
	if math.Abs(x) < 1e-4 {
		return 1.0 - 0.5*x + x*x/12.0 - x*x*x*x/720.0
	}
	if x > 700 {
		return 0.0
	}
	if x < -700 {
		return -x
	}
	return x / math.Expm1(x)
}

// BernoulliDeriv computes derivative.
func BernoulliDeriv(x float64) float64 {
	if math.Abs(x) < 1e-4 {
		return -0.5 + x/6.0 - x*x*x/180.0
	}
	if x > 700 {
		return 0.0
	}
	if x < -700 {
		return -1.0
	}
	e := math.Expm1(x)
	return (e - x*math.Exp(x)) / (e * e)
}

func finitePNP(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

// PNP1D is operator.
type PNP1D struct {
	N      int
	Length float64
	Lambda float64
	DPos   float64
	DNeg   float64
	RhoF   []float64
}

// NewPNP1D creates operator.
func NewPNP1D(n int, length, lambda, dPos, dNeg float64, rhoF []float64) (*PNP1D, error) {
	if n < 2 {
		return nil, fmt.Errorf("water: N must be at least 2, got %d", n)
	}
	if !finitePNP(length) || length <= 0 {
		return nil, fmt.Errorf("water: Length must be positive and finite, got %g", length)
	}
	if !finitePNP(lambda) || lambda <= 0 {
		return nil, fmt.Errorf("water: Lambda must be positive and finite, got %g", lambda)
	}
	if !finitePNP(dPos) || dPos <= 0 {
		return nil, fmt.Errorf("water: DPos must be positive and finite, got %g", dPos)
	}
	if !finitePNP(dNeg) || dNeg <= 0 {
		return nil, fmt.Errorf("water: DNeg must be positive and finite, got %g", dNeg)
	}
	if len(rhoF) != n {
		return nil, fmt.Errorf("water: RhoF length %d does not match N %d", len(rhoF), n)
	}
	rho := make([]float64, n)
	for i, v := range rhoF {
		if !finitePNP(v) {
			return nil, fmt.Errorf("water: non-finite RhoF at %d", i)
		}
		rho[i] = v
	}
	return &PNP1D{N: n, Length: length, Lambda: lambda, DPos: dPos, DNeg: dNeg, RhoF: rho}, nil
}

func (p *PNP1D) step() float64 {
	return p.Length / float64(p.N)
}

func (p *PNP1D) checkShape() error {
	if p == nil {
		return errors.New("water: nil PNP1D operator")
	}
	if p.N < 1 {
		return fmt.Errorf("water: N must be positive, got %d", p.N)
	}
	if !finitePNP(p.Length) || p.Length <= 0 {
		return fmt.Errorf("water: Length must be positive and finite, got %g", p.Length)
	}
	if !finitePNP(p.Lambda) || !finitePNP(p.DPos) || !finitePNP(p.DNeg) {
		return errors.New("water: non-finite PNP1D parameter")
	}
	if len(p.RhoF) != 0 && len(p.RhoF) != p.N {
		return fmt.Errorf("water: RhoF length %d does not match N %d", len(p.RhoF), p.N)
	}
	return nil
}

func (p *PNP1D) checkVector(name string, u []float64) error {
	if len(u) != p.Dim() {
		return fmt.Errorf("water: %s length %d does not match dimension %d", name, len(u), p.Dim())
	}
	for i, v := range u {
		if !finitePNP(v) {
			return fmt.Errorf("water: non-finite %s at %d", name, i)
		}
	}
	return nil
}

func lapNeumann(v []float64) []float64 {
	n := len(v)
	out := make([]float64, n)
	for i := 0; i < n; i++ {
		switch {
		case n == 1:
			out[i] = 0
		case i == 0:
			out[i] = v[1] - v[0]
		case i == n-1:
			out[i] = v[n-2] - v[n-1]
		default:
			out[i] = v[i+1] - 2*v[i] + v[i-1]
		}
	}
	return out
}

type faceData struct {
	jp, jm         float64
	djpDDelta      float64
	djmDDelta      float64
	djpDcpL        float64
	djpDcpR        float64
	djmDcmL        float64
	djmDcmR        float64
	bp, bm         float64
}

func (p *PNP1D) face(u []float64, f int) faceData {
	n := p.N
	h := p.step()
	l := f
	r := f + 1
	delta := u[r] - u[l]
	bp := Bernoulli(delta)
	bm := Bernoulli(-delta)
	bpPrime := BernoulliDeriv(delta)
	bmPrime := BernoulliDeriv(-delta)
	cpL := u[n+l]
	cpR := u[n+r]
	cmL := u[2*n+l]
	cmR := u[2*n+r]
	return faceData{
		jp:        -(p.DPos / h) * (bm*cpR - bp*cpL),
		jm:        -(p.DNeg / h) * (bp*cmR - bm*cmL),
		djpDDelta: (p.DPos / h) * (bmPrime*cpR + bpPrime*cpL),
		djmDDelta: -(p.DNeg / h) * (bpPrime*cmR + bmPrime*cmL),
		djpDcpL:   (p.DPos / h) * bp,
		djpDcpR:   -(p.DPos / h) * bm,
		djmDcmL:   (p.DNeg / h) * bm,
		djmDcmR:   -(p.DNeg / h) * bp,
		bp:        bp,
		bm:        bm,
	}
}

func checkFiniteSlice(name string, u []float64) error {
	for i, v := range u {
		if !finitePNP(v) {
			return fmt.Errorf("water: non-finite %s at %d", name, i)
		}
	}
	return nil
}

// Class returns operator class.
func (p *PNP1D) Class() physics.OperatorClass {
	return physics.ClassNonsymmetric
}

// Dim returns dimension.
func (p *PNP1D) Dim() int {
	if p == nil || p.N <= 0 {
		return 0
	}
	return 3 * p.N
}

// FaceFluxes computes face fluxes.
func (p *PNP1D) FaceFluxes(u []float64) (jp, jm []float64, err error) {
	if err := p.checkShape(); err != nil {
		return nil, nil, err
	}
	if err := p.checkVector("state", u); err != nil {
		return nil, nil, err
	}
	m := p.N - 1
	if m < 0 {
		m = 0
	}
	jp = make([]float64, m)
	jm = make([]float64, m)
	for f := 0; f < m; f++ {
		fd := p.face(u, f)
		jp[f] = fd.jp
		jm[f] = fd.jm
	}
	if err := checkFiniteSlice("positive flux", jp); err != nil {
		return nil, nil, err
	}
	if err := checkFiniteSlice("negative flux", jm); err != nil {
		return nil, nil, err
	}
	return jp, jm, nil
}

// Residual computes residual.
func (p *PNP1D) Residual(dst, u []float64) error {
	if err := p.checkShape(); err != nil {
		return err
	}
	if err := p.checkVector("destination", dst); err != nil {
		return err
	}
	if err := p.checkVector("state", u); err != nil {
		return err
	}
	n := p.N
	h := p.step()
	out := make([]float64, 3*n)
	lap := lapNeumann(u[:n])
	lam2 := p.Lambda * p.Lambda
	for i := 0; i < n; i++ {
		rho := 0.0
		if len(p.RhoF) == n {
			rho = p.RhoF[i]
		}
		out[i] = -lam2*lap[i]/(h*h) - (u[n+i] - u[2*n+i]) - rho
	}
	jp := make([]float64, max(n-1, 0))
	jm := make([]float64, max(n-1, 0))
	for f := range jp {
		fd := p.face(u, f)
		jp[f] = fd.jp
		jm[f] = fd.jm
	}
	for i := 0; i < n; i++ {
		var jpR, jpL, jmR, jmL float64
		if i < n-1 {
			jpR = jp[i]
			jmR = jm[i]
		}
		if i > 0 {
			jpL = jp[i-1]
			jmL = jm[i-1]
		}
		out[n+i] = (jpR - jpL) / h
		out[2*n+i] = (jmR - jmL) / h
	}
	if err := checkFiniteSlice("residual", out); err != nil {
		return err
	}
	copy(dst, out)
	return nil
}

// JVP computes Jacobian action.
func (p *PNP1D) JVP(dst, u, v []float64) error {
	if err := p.checkShape(); err != nil {
		return err
	}
	if err := p.checkVector("destination", dst); err != nil {
		return err
	}
	if err := p.checkVector("state", u); err != nil {
		return err
	}
	if err := p.checkVector("direction", v); err != nil {
		return err
	}
	n := p.N
	h := p.step()
	out := make([]float64, 3*n)
	lap := lapNeumann(v[:n])
	lam2 := p.Lambda * p.Lambda
	for i := 0; i < n; i++ {
		out[i] = -lam2*lap[i]/(h*h) - v[n+i] + v[2*n+i]
	}
	djp := make([]float64, max(n-1, 0))
	djm := make([]float64, max(n-1, 0))
	for f := range djp {
		fd := p.face(u, f)
		l := f
		r := f + 1
		dDelta := v[r] - v[l]
		djp[f] = fd.djpDDelta*dDelta + fd.djpDcpL*v[n+l] + fd.djpDcpR*v[n+r]
		djm[f] = fd.djmDDelta*dDelta + fd.djmDcmL*v[2*n+l] + fd.djmDcmR*v[2*n+r]
	}
	for i := 0; i < n; i++ {
		var jpR, jpL, jmR, jmL float64
		if i < n-1 {
			jpR = djp[i]
			jmR = djm[i]
		}
		if i > 0 {
			jpL = djp[i-1]
			jmL = djm[i-1]
		}
		out[n+i] = (jpR - jpL) / h
		out[2*n+i] = (jmR - jmL) / h
	}
	if err := checkFiniteSlice("JVP result", out); err != nil {
		return err
	}
	copy(dst, out)
	return nil
}

// VJP computes transposed Jacobian action.
func (p *PNP1D) VJP(dst, u, w []float64) error {
	if err := p.checkShape(); err != nil {
		return err
	}
	if err := p.checkVector("destination", dst); err != nil {
		return err
	}
	if err := p.checkVector("state", u); err != nil {
		return err
	}
	if err := p.checkVector("weight", w); err != nil {
		return err
	}
	n := p.N
	h := p.step()
	out := make([]float64, 3*n)
	lapW := lapNeumann(w[:n])
	lam2 := p.Lambda * p.Lambda
	for i := 0; i < n; i++ {
		out[i] = -lam2 * lapW[i] / (h * h)
		out[n+i] = -w[i]
		out[2*n+i] = w[i]
	}
	for f := 0; f < n-1; f++ {
		fd := p.face(u, f)
		l := f
		r := f + 1
		alphaP := (w[n+l] - w[n+r]) / h
		alphaM := (w[2*n+l] - w[2*n+r]) / h
		out[l] += alphaP*(-fd.djpDDelta) + alphaM*(-fd.djmDDelta)
		out[r] += alphaP*fd.djpDDelta + alphaM*fd.djmDDelta
		out[n+l] += alphaP * fd.djpDcpL
		out[n+r] += alphaP * fd.djpDcpR
		out[2*n+l] += alphaM * fd.djmDcmL
		out[2*n+r] += alphaM * fd.djmDcmR
	}
	if err := checkFiniteSlice("VJP result", out); err != nil {
		return err
	}
	copy(dst, out)
	return nil
}

// Diagonal computes diagonal entries.
func (p *PNP1D) Diagonal(dst, u []float64) error {
	if err := p.checkShape(); err != nil {
		return err
	}
	if err := p.checkVector("destination", dst); err != nil {
		return err
	}
	if err := p.checkVector("state", u); err != nil {
		return err
	}
	n := p.N
	h := p.step()
	h2 := h * h
	out := make([]float64, 3*n)
	lam2 := p.Lambda * p.Lambda
	for i := 0; i < n; i++ {
		switch {
		case n == 1:
			out[i] = 0
		case i == 0 || i == n-1:
			out[i] = lam2 / h2
		default:
			out[i] = 2 * lam2 / h2
		}
	}
	bp := make([]float64, max(n-1, 0))
	bm := make([]float64, max(n-1, 0))
	for f := range bp {
		fd := p.face(u, f)
		bp[f] = fd.bp
		bm[f] = fd.bm
	}
	for i := 0; i < n; i++ {
		switch {
		case n == 1:
			out[n+i] = 0
			out[2*n+i] = 0
		case i == 0:
			out[n+i] = p.DPos * bp[0] / h2
			out[2*n+i] = p.DNeg * bm[0] / h2
		case i == n-1:
			out[n+i] = p.DPos * bm[n-2] / h2
			out[2*n+i] = p.DNeg * bp[n-2] / h2
		default:
			out[n+i] = p.DPos * (bp[i] + bm[i-1]) / h2
			out[2*n+i] = p.DNeg * (bm[i] + bp[i-1]) / h2
		}
	}
	if err := checkFiniteSlice("diagonal", out); err != nil {
		return err
	}
	copy(dst, out)
	return nil
}

// Admissible checks state admissibility.
func (p *PNP1D) Admissible(u []float64) error {
	if err := p.checkShape(); err != nil {
		return err
	}
	if err := p.checkVector("state", u); err != nil {
		return err
	}
	n := p.N
	for i := 0; i < n; i++ {
		if u[n+i] <= 0 {
			return fmt.Errorf("water: positive concentration must be positive at %d, got %g", i, u[n+i])
		}
		if u[2*n+i] <= 0 {
			return fmt.Errorf("water: negative concentration must be positive at %d, got %g", i, u[2*n+i])
		}
	}
	return nil
}

// PNPReport summarizes verification.
type PNPReport struct {
	PoissonRelErrors []float64
	Orders           []float64
	MaxEqFlux        float64
	AdjointDotErr    float64
	Passed           bool
}

// RunPNPVerification runs verification.
func RunPNPVerification() (PNPReport, error) {
	ns := []int{32, 64, 128, 256}
	report := PNPReport{
		PoissonRelErrors: make([]float64, len(ns)),
		Orders:           make([]float64, 0, len(ns)-1),
	}
	const length = 1.0
	const lambda = 0.1
	var lastOp *PNP1D
	var lastU []float64
	for idx, n := range ns {
		h := length / float64(n)
		u := make([]float64, 3*n)
		rhoF := make([]float64, n)
		for i := 0; i < n; i++ {
			x := (float64(i) + 0.5) * h
			phiVal := 0.5 * math.Cos(math.Pi*x)
			cpVal := math.Exp(-phiVal)
			cmVal := math.Exp(phiVal)
			u[i] = phiVal
			u[n+i] = cpVal
			u[2*n+i] = cmVal
			rhoF[i] = lambda*lambda*math.Pi*math.Pi*phiVal - (cpVal - cmVal)
		}
		op, err := NewPNP1D(n, length, lambda, 1, 1, rhoF)
		if err != nil {
			return report, err
		}
		res := make([]float64, 3*n)
		if err := op.Residual(res, u); err != nil {
			return report, err
		}
		var num, den float64
		for i := 0; i < n; i++ {
			num += res[i] * res[i]
			term := lambda * lambda * math.Pi * math.Pi * u[i]
			den += term * term
		}
		if den == 0 || !finitePNP(den) || !finitePNP(num) {
			return report, errors.New("water: invalid Poisson verification norm")
		}
		rel := math.Sqrt(num) / math.Sqrt(den)
		report.PoissonRelErrors[idx] = rel
		if idx > 0 {
			report.Orders = append(report.Orders, math.Log2(report.PoissonRelErrors[idx-1]/rel))
		}
		lastOp = op
		lastU = u
	}
	jp, jm, err := lastOp.FaceFluxes(lastU)
	if err != nil {
		return report, err
	}
	maxFlux := 0.0
	for _, v := range jp {
		if a := math.Abs(v); a > maxFlux {
			maxFlux = a
		}
	}
	for _, v := range jm {
		if a := math.Abs(v); a > maxFlux {
			maxFlux = a
		}
	}
	report.MaxEqFlux = maxFlux
	dim := lastOp.Dim()
	v := make([]float64, dim)
	w := make([]float64, dim)
	for k := range dim {
		t := float64(k + 1)
		v[k] = math.Sin(0.31*t) + 0.37*math.Cos(0.17*t)
		w[k] = math.Cos(0.23*t) - 0.29*math.Sin(0.13*t)
	}
	adjErr, err := physics.CheckAdjointDotTest(lastOp, lastU, v, w, 1e-11)
	report.AdjointDotErr = adjErr
	if err != nil {
		report.Passed = false
		return report, fmt.Errorf("water: adjoint verification failed: %w", err)
	}
	passed := report.MaxEqFlux <= 1e-12 && report.AdjointDotErr < 1e-11
	for _, order := range report.Orders {
		if !finitePNP(order) || order < 1.95 {
			passed = false
		}
	}
	for i := 1; i < len(report.PoissonRelErrors); i++ {
		if !(report.PoissonRelErrors[i] < report.PoissonRelErrors[i-1]) {
			passed = false
		}
	}
	report.Passed = passed
	return report, nil
}
