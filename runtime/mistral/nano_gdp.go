package mistral

import (
	"errors"
	"math"
)

// nanoGDP holds one stream's causal convolution history and recurrent state.
// Each Householder step has its own key and value channels, in [step,head,dim]
// order. The query, decay and output gate are shared across steps.
type nanoGDP struct {
	heads, keyDim, valueDim, steps, kernel int
	qHist, kHist, vHist                    []float32
	q, k, v, beta, decay                   []float32
	state, out                             []float32 // CPU only, [head,value,key] and [head,value]

	// A device recurrence owns its state and reset. Return S*q/sqrt(keyDim)
	// in writable storage for the output gate and grouped RMS normalization.
	recur func(q, k, v, beta, decay []float32) ([]float32, error)
}

func newNanoGDP(heads, keyDim, valueDim, steps, kernel int) (*nanoGDP, error) {
	if heads <= 0 || keyDim <= 0 || valueDim <= 0 || steps <= 0 || kernel <= 0 {
		return nil, errors.New("nano GDP dimensions must be positive")
	}
	// Bound the two largest shapes in bytes before multiplying dimensions.
	const maxFloats = math.MaxInt / 4
	if heads > maxFloats/keyDim/valueDim || heads > maxFloats/steps/max(keyDim, valueDim)/kernel {
		return nil, errors.New("nano GDP dimensions overflow")
	}
	qn, kn, vn := heads*keyDim, steps*heads*keyDim, steps*heads*valueDim
	return &nanoGDP{
		heads: heads, keyDim: keyDim, valueDim: valueDim, steps: steps, kernel: kernel,
		qHist: make([]float32, qn*(kernel-1)),
		kHist: make([]float32, kn*(kernel-1)),
		vHist: make([]float32, vn*(kernel-1)),
		q:     make([]float32, qn), k: make([]float32, kn), v: make([]float32, vn),
		beta: make([]float32, heads*steps), decay: make([]float32, heads),
	}, nil
}

func (g *nanoGDP) reset() {
	if g == nil {
		return
	}
	clear(g.state)
	clear(g.qHist)
	clear(g.kHist)
	clear(g.vHist)
}

func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func softplus(x float64) float64 {
	if x > 20 {
		return x
	}
	return math.Log1p(math.Exp(x))
}

// convolve advances every channel by exactly one token. Both the taps and
// each channel's raw history run from oldest to newest.
func (g *nanoGDP) convolve(dst, x, weights, history []float32) {
	width := g.kernel - 1
	for c, current := range x {
		w := weights[c*g.kernel : (c+1)*g.kernel]
		past := history[c*width : (c+1)*width]
		sum := current * w[width]
		for i, old := range past {
			sum += old * w[i]
		}
		if width > 0 {
			copy(past, past[1:])
			past[width-1] = current
		}
		dst[c] = sum * float32(sigmoid(float64(sum)))
	}
}

func (g *nanoGDP) normalizeKeys(x []float32) {
	for len(x) > 0 {
		row := x[:g.keyDim]
		var sum float64
		for _, z := range row {
			sum += float64(z) * float64(z)
		}
		scale := float32(1 / math.Sqrt(sum+1e-6))
		for i := range row {
			row[i] *= scale
		}
		x = x[g.keyDim:]
	}
}

// recurCPU updates one contiguous state row per value channel. Fuse the
// decay with the first prediction and each rank-one update with the next
// prediction (or the final query), visiting the row steps+1 times.
func (g *nanoGDP) recurCPU() []float32 {
	h, kd, vd := g.heads, g.keyDim, g.valueDim
	if g.state == nil {
		g.state = make([]float32, h*vd*kd)
		g.out = make([]float32, h*vd)
	}
	scale := float32(1 / math.Sqrt(float64(kd)))
	for head, alpha := range g.decay {
		query := g.q[head*kd : (head+1)*kd]
		first := g.k[head*kd : (head+1)*kd]
		for j := 0; j < vd; j++ {
			channel := head*vd + j
			row := g.state[channel*kd : (channel+1)*kd]
			var dot float32
			for d := range row {
				row[d] *= alpha
				dot += row[d] * first[d]
			}
			for step := 0; step < g.steps; step++ {
				i := step*h + head
				key := g.k[i*kd : (i+1)*kd]
				next := query
				if step+1 < g.steps {
					next = g.k[(i+h)*kd : (i+h+1)*kd]
				}
				update := g.beta[i] * (g.v[i*vd+j] - dot)
				dot = 0
				for d := range row {
					row[d] += key[d] * update
					dot += row[d] * next[d]
				}
			}
			g.out[channel] = dot * scale
		}
	}
	return g.out
}

// step consumes one token. The result is valid until the next call.
// An error invalidates the stream, including any device state.
func (g *nanoGDP) step(q, k, v, beta, decay, gate, convQ, convK, convV, aLog, dtBias, norm []float32, eps float64) ([]float32, error) {
	if g == nil {
		return nil, errors.New("nil nano GDP")
	}
	n := g.heads * g.valueDim
	if len(q) != len(g.q) || len(k) != len(g.k) || len(v) != len(g.v) ||
		len(beta) != len(g.beta) || len(decay) != g.heads || len(gate) != n ||
		len(convQ) != len(q)*g.kernel || len(convK) != len(k)*g.kernel || len(convV) != len(v)*g.kernel ||
		len(aLog) != g.heads || len(dtBias) != g.heads || len(norm) != n {
		return nil, errors.New("invalid nano GDP input shape")
	}
	if !(eps > 0) || math.IsInf(eps, 0) {
		return nil, errors.New("invalid nano GDP epsilon")
	}
	for _, x := range [][]float32{q, k, v, beta, decay, gate, convQ, convK, convV, aLog, dtBias, norm} {
		if !finiteVector(x) {
			return nil, errors.New("nonfinite nano GDP input")
		}
	}
	for head, x := range decay {
		g.decay[head] = float32(math.Exp(-math.Exp(float64(aLog[head])) * softplus(float64(x)+float64(dtBias[head]))))
		if !finite(g.decay[head]) {
			return nil, errors.New("nonfinite nano GDP decay")
		}
	}
	for i, x := range beta {
		g.beta[i] = float32(sigmoid(float64(x)))
	}
	g.convolve(g.q, q, convQ, g.qHist)
	g.convolve(g.k, k, convK, g.kHist)
	g.convolve(g.v, v, convV, g.vHist)
	g.normalizeKeys(g.q)
	g.normalizeKeys(g.k)
	var out []float32
	if g.recur == nil {
		out = g.recurCPU()
	} else {
		var err error
		out, err = g.recur(g.q, g.k, g.v, g.beta, g.decay)
		if err != nil {
			return nil, err
		}
		if len(out) != n {
			return nil, errors.New("invalid nano GDP recurrence output shape")
		}
	}
	for start := 0; start < n; start += g.valueDim {
		row := out[start : start+g.valueDim]
		var sum float64
		for j := range row {
			x := gate[start+j]
			row[j] *= x * float32(sigmoid(float64(x)))
			sum += float64(row[j]) * float64(row[j])
		}
		scale := 1 / math.Sqrt(sum/float64(g.valueDim)+eps)
		for j := range row {
			row[j] = float32(float64(row[j]) * scale * float64(norm[start+j]))
		}
	}
	if !finiteVector(out) {
		return nil, errors.New("nonfinite nano GDP result")
	}
	return out, nil
}
