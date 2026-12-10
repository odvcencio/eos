package nedotrain

import (
	"math"
	"runtime"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/nedo"
)

// Optimizer is the hybrid of the Python MuonAdamW: Muon (Nesterov momentum
// orthogonalized by 5 Newton-Schulz steps) for weight matrices with both
// dimensions >= 16, and AdamW for everything else (biases, LayerNorm, and the
// small output projections dir.w2 and scale.w2).
type Optimizer struct {
	Momentum    float64 // Muon momentum (0.95)
	NSSteps     int     // Newton-Schulz iterations (5)
	Beta1       float64 // AdamW beta1 (0.9)
	Beta2       float64 // AdamW beta2 (0.999)
	Eps         float64 // AdamW epsilon (1e-8)
	WeightDecay float64

	// Per-tensor state in canonical tensor order. Exported for checkpoints.
	MuonBuf  [][]float32 // momentum buffers (nil for AdamW tensors)
	AdamM    [][]float32 // first moments (nil for Muon tensors)
	AdamV    [][]float32 // second moments (nil for Muon tensors)
	AdamStep []int
}

// NewOptimizer returns an optimizer with the Python defaults for weights of
// the given config.
func NewOptimizer(cfg nedo.Config, weightDecay float64) *Optimizer {
	refs := tensorRefs(NewZeroWeights(cfg))
	o := &Optimizer{
		Momentum: 0.95, NSSteps: 5, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8, WeightDecay: weightDecay,
		MuonBuf:  make([][]float32, len(refs)),
		AdamM:    make([][]float32, len(refs)),
		AdamV:    make([][]float32, len(refs)),
		AdamStep: make([]int, len(refs)),
	}
	for i, t := range refs {
		if usesMuon(t) {
			o.MuonBuf[i] = make([]float32, t.elements())
		} else {
			o.AdamM[i] = make([]float32, t.elements())
			o.AdamV[i] = make([]float32, t.elements())
		}
	}
	return o
}

func usesMuon(t tensorRef) bool { return t.Cols >= 16 && t.Rows >= 16 }

// Step applies one update with learning rate lr to w from the gradients g.
func (o *Optimizer) Step(w, g *nedo.Weights, lr float64) {
	params, grads := tensorRefs(w), tensorRefs(g)
	// Every tensor has its own optimizer state, so the tensors update in
	// parallel; the result does not depend on the number of goroutines.
	parallelFor(len(params), runtime.GOMAXPROCS(0), func(i int) {
		t := params[i]
		p := *t.Data
		grad := *grads[i].Data
		if usesMuon(t) {
			buf := o.MuonBuf[i]
			nesterov := make([]float32, len(p))
			mom := float32(o.Momentum)
			for j, gv := range grad {
				buf[j] = mom*buf[j] + gv
				nesterov[j] = gv + mom*buf[j]
			}
			ortho := newtonSchulz5(nesterov, t.Rows, t.Cols, o.NSSteps)
			var sq float64
			for _, v := range ortho {
				sq += float64(v) * float64(v)
			}
			rms := math.Max(math.Sqrt(sq/float64(len(ortho))), 1e-8)
			if o.WeightDecay != 0 {
				decay := float32(1 - lr*o.WeightDecay)
				for j := range p {
					p[j] *= decay
				}
			}
			step := float32(lr / rms)
			for j, v := range ortho {
				p[j] -= step * v
			}
			return
		}
		o.AdamStep[i]++
		m, v := o.AdamM[i], o.AdamV[i]
		b1, b2 := float32(o.Beta1), float32(o.Beta2)
		bc1 := 1 - math.Pow(o.Beta1, float64(o.AdamStep[i]))
		bc2 := 1 - math.Pow(o.Beta2, float64(o.AdamStep[i]))
		invSqrtBC2 := float32(1 / math.Sqrt(bc2))
		eps := float32(o.Eps)
		if o.WeightDecay != 0 {
			decay := float32(1 - lr*o.WeightDecay)
			for j := range p {
				p[j] *= decay
			}
		}
		step := float32(lr / bc1)
		for j, gv := range grad {
			m[j] = b1*m[j] + (1-b1)*gv
			v[j] = b2*v[j] + (1-b2)*gv*gv
			denom := float32(math.Sqrt(float64(v[j])))*invSqrtBC2 + eps
			p[j] -= step * m[j] / denom
		}
	})
}

// newtonSchulz5 returns the approximate orthogonal factor of the row-major
// [rows x cols] matrix g after the given number of quintic Newton-Schulz steps
// (coefficients 3.4445, -4.7750, 2.0315), as in the Python
// zeropower_via_newtonschulz5.
func newtonSchulz5(g []float32, rows, cols, steps int) []float32 {
	const a, b, c = 3.4445, -4.7750, 2.0315
	transposed := rows > cols
	x := append([]float32(nil), g...)
	r, k := rows, cols
	if transposed {
		x = transposeInto(nil, g, rows, cols)
		r, k = cols, rows
	}
	var sq float64
	for _, v := range x {
		sq += float64(v) * float64(v)
	}
	inv := float32(1 / (math.Sqrt(sq) + 1e-7))
	for i := range x {
		x[i] *= inv
	}
	aa := make([]float32, r*r)
	bb := make([]float32, r*r)
	xT := make([]float32, k*r)
	next := make([]float32, r*k)
	for s := 0; s < steps; s++ {
		// aa = x x^T (symmetric).
		for i := 0; i < r; i++ {
			for j := i; j < r; j++ {
				v := backend.DotF32(x[i*k:(i+1)*k], x[j*k:(j+1)*k])
				aa[i*r+j] = v
				aa[j*r+i] = v
			}
		}
		// bb = b aa + c aa aa (aa symmetric, so rows stand in for columns).
		for i := 0; i < r; i++ {
			for j := i; j < r; j++ {
				v := b*aa[i*r+j] + c*backend.DotF32(aa[i*r:(i+1)*r], aa[j*r:(j+1)*r])
				bb[i*r+j] = v
				bb[j*r+i] = v
			}
		}
		// x = a x + bb x.
		xT = transposeInto(xT, x, r, k)
		for i := 0; i < r; i++ {
			bi := bb[i*r : (i+1)*r]
			for j := 0; j < k; j++ {
				next[i*k+j] = a*x[i*k+j] + backend.DotF32(bi, xT[j*r:(j+1)*r])
			}
		}
		x, next = next, x
	}
	if transposed {
		return transposeInto(nil, x, r, k)
	}
	return x
}

// CosineLR is the Python cosine_lr: linear warmup, then cosine decay from
// lrMax to lrMin over the remaining steps.
func CosineLR(step, totalSteps int, lrMax, lrMin float64, warmupSteps int) float64 {
	if totalSteps <= 1 {
		return lrMax
	}
	if warmupSteps > 0 && step < warmupSteps {
		return lrMax * float64(step+1) / float64(warmupSteps)
	}
	denom := max(totalSteps-warmupSteps, 1)
	t := float64(min(max(step-warmupSteps, 0), denom)) / float64(denom)
	return lrMin + 0.5*(lrMax-lrMin)*(1+math.Cos(math.Pi*t))
}

// Horizons is the rollout horizon curriculum.
var Horizons = []int{1, 2, 4, 8, 16, 32, 64, 128}

// ActiveHorizonWindow returns the horizons unlocked at a training step: one
// more every interval steps, keeping the maxWindow longest.
func ActiveHorizonWindow(step, interval, maxWindow int) []int {
	unlocked := min(len(Horizons), 1+step/max(interval, 1))
	start := max(0, unlocked-maxWindow)
	return Horizons[start:unlocked]
}
