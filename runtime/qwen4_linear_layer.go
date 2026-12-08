package eosruntime

import (
	"fmt"
	"math"
	"slices"
)

type qwen4Residual struct {
	norm           []float32
	mixDown, mixUp *LinearWeight
	inject         *LinearWeight
	streams        int
	eps            float32
}

func newQwen4Residual(cfg Qwen4TextConfig, read Qwen4TensorReader, prefix string, inject bool, format WeightQuantFormat) (qwen4Residual, error) {
	width := cfg.HiddenSize * cfg.ResidualStreams
	r := qwen4Residual{streams: cfg.ResidualStreams, eps: cfg.RMSNormEpsilon}
	var err error
	r.norm, err = qwen4Tensor(read, prefix+"hc_norm.weight", nil, int64(width))
	if err != nil {
		return r, err
	}
	for i := range r.norm {
		r.norm[i]++ // Qwen4 stores the affine weight relative to one.
	}
	r.mixDown, err = qwen4MatrixFormat(read, prefix+"input_mix_weight_down.weight", nil, cfg.ResidualRank, width, format)
	if err != nil {
		return r, err
	}
	r.mixUp, err = qwen4MatrixFormat(read, prefix+"input_mix_weight_up.weight", nil, width, cfg.ResidualRank, format)
	if err != nil {
		return r, err
	}
	if inject {
		r.inject, err = qwen4Matrix(read, prefix+"block_inject_weight.weight", nil, cfg.ResidualStreams, width)
	}
	return r, err
}

func (r qwen4Residual) mix(src, mixed, injection []float32) {
	normed := make([]float32, len(src))
	r.normalize(normed, src)
	low := make([]float32, r.mixDown.Rows)
	r.mixDown.MatVec(low, normed, nil)
	r.activate(low)
	weights := make([]float32, len(src))
	r.mixUp.MatVec(weights, low, nil)
	r.combine(mixed, normed, weights)
	if r.inject != nil {
		r.inject.MatVec(injection, normed, nil)
		r.gateInjection(injection)
	}
}

func (r qwen4Residual) normalize(dst, src []float32) {
	hidden := len(src) / r.streams
	for i := range r.streams {
		start, end := i*hidden, (i+1)*hidden
		rmsNormInto(dst[start:end], src[start:end], r.norm[start:end], r.eps)
	}
}

func (r qwen4Residual) activate(values []float32) {
	scale := float32(1) / float32(r.streams)
	for i, v := range values {
		x := v * scale
		values[i] = x * qwen4Sigmoid(x)
	}
}

func (r qwen4Residual) combine(mixed, normed, weights []float32) {
	clear(mixed)
	hidden := len(mixed)
	for stream := range r.streams {
		start, end := stream*hidden, (stream+1)*hidden
		input := normed[start:end]
		for i, w := range weights[start:end] {
			mixed[i] += qwen4Sigmoid(w) * input[i]
		}
	}
	scale := float32(1) / float32(r.streams)
	for i := range mixed {
		mixed[i] *= scale
	}
}

func (r qwen4Residual) gateInjection(injection []float32) {
	scale := float32(1) / float32(r.streams)
	for i, v := range injection {
		injection[i] = 2 * qwen4Sigmoid(v*scale)
	}
}

func qwen4Inject(streams, x, weights []float32) {
	for head, weight := range weights {
		for i, v := range x {
			streams[head*len(x)+i] += weight * v
		}
	}
}

type qwen4DeltaNet struct {
	qkv, z, a, b, out                  *LinearWeight
	conv, aLog, dtBias, norm           []float32
	keyHeads, valueHeads, keyW, valueW int
	keyDim, valueDim, convWidth        int
	eps                                float32
	outputGate                         string
}

func newQwen4DeltaNet(cfg Qwen4TextConfig, read Qwen4TensorReader, prefix string, format WeightQuantFormat) (qwen4DeltaNet, error) {
	d := qwen4DeltaNet{keyHeads: cfg.LinearKeyHeads, valueHeads: cfg.LinearValueHeads, keyW: cfg.LinearKeyWidth,
		valueW: cfg.LinearValueWidth, convWidth: cfg.LinearConvWidth, eps: cfg.RMSNormEpsilon, outputGate: cfg.LinearOutputGate}
	d.keyDim = d.keyHeads * d.keyW
	d.valueDim = d.valueHeads * d.valueW
	if d.outputGate == "" {
		d.outputGate = cfg.Activation
	}
	if d.outputGate != "silu" && d.outputGate != "sigmoid" {
		return d, fmt.Errorf("unsupported Qwen4 DeltaNet output gate %q", d.outputGate)
	}
	var err error
	for _, proj := range []struct {
		name       string
		rows, cols int
		dst        **LinearWeight
	}{
		{"in_proj_qkv", 2*d.keyDim + d.valueDim, cfg.HiddenSize, &d.qkv},
		{"in_proj_z", d.valueDim, cfg.HiddenSize, &d.z},
		{"in_proj_a", d.valueHeads, cfg.HiddenSize, &d.a},
		{"in_proj_b", d.valueHeads, cfg.HiddenSize, &d.b},
		{"out_proj", cfg.HiddenSize, d.valueDim, &d.out},
	} {
		*proj.dst, err = qwen4MatrixFormat(read, prefix+proj.name+".weight", nil, proj.rows, proj.cols, format)
		if err != nil {
			return d, err
		}
	}
	d.conv, err = qwen4Tensor(read, prefix+"conv1d.weight", nil, int64(d.qkv.Rows), 1, int64(d.convWidth))
	if err != nil {
		return d, err
	}
	d.aLog, err = qwen4Tensor(read, prefix+"A_log", nil, int64(d.valueHeads))
	if err != nil {
		return d, err
	}
	d.dtBias, err = qwen4Tensor(read, prefix+"dt_bias", nil, int64(d.valueHeads))
	if err != nil {
		return d, err
	}
	d.norm, err = qwen4Tensor(read, prefix+"norm.weight", nil, int64(d.valueW))
	return d, err
}

// Qwen4LinearLayer runs a Qwen4 layer with Gated DeltaNet and MoE. Each
// sequence owns independent convolution and recurrent state in Go memory.
type Qwen4LinearLayer struct {
	width, streams int
	attnMix        qwen4Residual
	moeMix         qwen4Residual
	attention      qwen4DeltaNet
	moe            *Qwen4MoE
}

type Qwen4LinearState struct {
	layer     *Qwen4LinearLayer
	conv      []float32
	recurrent []float32
	position  int
}

func NewQwen4LinearLayer(cfg Qwen4TextConfig, layer int, read Qwen4TensorReader, opts Qwen4MoEOptions) (*Qwen4LinearLayer, error) {
	if slices.Contains(cfg.PLELayers, layer+1) {
		return nil, fmt.Errorf("Qwen4 layer %d requires per-layer embeddings", layer)
	}
	return newQwen4LinearLayer(cfg, layer, read, opts, WeightFormatF32)
}

func newQwen4LinearLayer(cfg Qwen4TextConfig, layer int, read Qwen4TensorReader, opts Qwen4MoEOptions, format WeightQuantFormat) (*Qwen4LinearLayer, error) {
	if read == nil || layer < 0 || layer >= cfg.NumLayers || layer >= len(cfg.LayerTypes) || cfg.LayerTypes[layer] != "linear_attention" {
		return nil, fmt.Errorf("Qwen4 layer %d is outside the Gated DeltaNet path", layer)
	}
	if cfg.Activation != "silu" || cfg.RMSNormEpsilon <= 0 || cfg.HiddenSize <= 0 || cfg.ResidualStreams <= 0 || cfg.ResidualRank <= 0 ||
		cfg.LinearKeyHeads <= 0 || cfg.LinearValueHeads <= 0 || cfg.LinearValueHeads%cfg.LinearKeyHeads != 0 ||
		cfg.LinearKeyWidth <= 0 || cfg.LinearValueWidth <= 0 || cfg.LinearConvWidth <= 0 {
		return nil, fmt.Errorf("invalid Qwen4 linear layer geometry")
	}
	prefix := fmt.Sprintf("model.language_model.layers.%d.", layer)
	l := &Qwen4LinearLayer{width: cfg.HiddenSize, streams: cfg.ResidualStreams}
	var err error
	l.attnMix, err = newQwen4Residual(cfg, read, prefix+"attn_hyper_connection.", true, format)
	if err != nil {
		return nil, err
	}
	l.moeMix, err = newQwen4Residual(cfg, read, prefix+"mlp_hyper_connection.", true, format)
	if err != nil {
		return nil, err
	}
	l.attention, err = newQwen4DeltaNet(cfg, read, prefix+"linear_attn.", format)
	if err != nil {
		return nil, err
	}
	l.moe, err = NewQwen4MoE(cfg, layer, read, opts)
	if err != nil {
		return nil, err
	}
	return l, nil
}

func (l *Qwen4LinearLayer) NewState() *Qwen4LinearState {
	d := l.attention
	return &Qwen4LinearState{layer: l, conv: make([]float32, d.qkv.Rows*(d.convWidth-1)),
		recurrent: make([]float32, d.valueHeads*d.keyW*d.valueW)}
}

func (s *Qwen4LinearState) Position() int { return s.position }

func (s *Qwen4LinearState) Reset() {
	clear(s.conv)
	clear(s.recurrent)
	s.position = 0
}

// ForwardToken advances one layer for one token. src and dst each contain
// [residual streams, hidden size]. A failed expert read leaves state untouched.
func (l *Qwen4LinearLayer) ForwardToken(dst, src []float32, state *Qwen4LinearState) ([]Qwen4Route, error) {
	size := l.width * l.streams
	if len(dst) != size || len(src) != size || state == nil || state.layer != l {
		return nil, fmt.Errorf("Qwen4 linear layer requires state from this layer and %d-float residual input and output", size)
	}
	streams := slices.Clone(src)
	mixed, update := make([]float32, l.width), make([]float32, l.width)
	injection := make([]float32, l.streams)
	step := l.prepareMoE(streams, mixed, update, injection, state)
	routes, err := l.moe.Forward(update, mixed)
	if err != nil {
		return nil, err
	}
	qwen4Inject(streams, update, injection)
	l.attention.commit(state, step)
	copy(dst, streams)
	return routes, nil
}

func (l *Qwen4LinearLayer) prepareMoE(streams, mixed, update, injection []float32, state *Qwen4LinearState) qwen4DeltaStep {
	l.attnMix.mix(streams, mixed, injection)
	step := l.attention.prepare(update, mixed, state)
	qwen4Inject(streams, update, injection)
	l.moeMix.mix(streams, mixed, injection)
	return step
}

type qwen4DeltaStep struct {
	qkv, keys, errors, decay []float32
}

func (d qwen4DeltaNet) prepare(dst, x []float32, s *Qwen4LinearState) qwen4DeltaStep {
	qkv := make([]float32, d.qkv.Rows)
	d.qkv.MatVec(qkv, x, nil)
	a, b := make([]float32, d.valueHeads), make([]float32, d.valueHeads)
	d.a.MatVec(a, x, nil)
	d.b.MatVec(b, x, nil)
	z, out := make([]float32, d.valueDim), make([]float32, d.valueDim)
	d.z.MatVec(z, x, nil)
	step := d.applyRecurrent(out, qkv, a, b, z, s)
	d.out.MatVec(dst, out, nil)
	return step
}

func (d qwen4DeltaNet) applyRecurrent(out, qkv, a, b, z []float32, s *Qwen4LinearState) qwen4DeltaStep {
	conv := make([]float32, len(qkv))
	histWidth := d.convWidth - 1
	for ch, v := range qkv {
		weights := d.conv[ch*d.convWidth : (ch+1)*d.convWidth]
		sum := v * weights[histWidth]
		for j := 0; j < histWidth; j++ {
			sum += s.conv[ch*histWidth+j] * weights[j]
		}
		conv[ch] = sum * qwen4Sigmoid(sum)
	}
	query, key, value := conv[:d.keyDim], conv[d.keyDim:2*d.keyDim], conv[2*d.keyDim:]
	for head := range d.keyHeads {
		start, end := head*d.keyW, (head+1)*d.keyW
		qwen4L2Scale(query[start:end], 1/math.Sqrt(float64(d.keyW)))
		qwen4L2Scale(key[start:end], 1)
	}
	errByHead := make([]float32, d.valueDim)
	decay := make([]float32, d.valueHeads)
	for head := range d.valueHeads {
		decay[head] = float32(math.Exp(-math.Exp(float64(d.aLog[head])) * qwen4Softplus(float64(a[head]+d.dtBias[head]))))
		beta := qwen4Sigmoid(b[head])
		qHead := head / (d.valueHeads / d.keyHeads)
		q := query[qHead*d.keyW : (qHead+1)*d.keyW]
		k := key[qHead*d.keyW : (qHead+1)*d.keyW]
		begin, end := head*d.valueW, (head+1)*d.valueW
		prediction, result := errByHead[begin:end], out[begin:end]
		matrix := s.recurrent[head*d.keyW*d.valueW : (head+1)*d.keyW*d.valueW]
		var qDotK float32
		for i, ki := range k {
			qDotK += q[i] * ki
		}
		qwen4DeltaProjectState(prediction, result, matrix, q, k, decay[head])
		for j, pred := range prediction {
			delta := (value[begin+j] - pred) * beta
			prediction[j] = delta
			result[j] += qDotK * delta
		}
		rmsNormInto(result, result, d.norm, d.eps)
		for j, gate := range z[begin:end] {
			g := qwen4Sigmoid(gate)
			if d.outputGate == "silu" {
				g *= gate
			}
			result[j] *= g
		}
	}
	return qwen4DeltaStep{qkv: qkv, keys: key, errors: errByHead, decay: decay}
}

func (d qwen4DeltaNet) commit(s *Qwen4LinearState, step qwen4DeltaStep) {
	width := d.convWidth - 1
	if width > 0 {
		for i, v := range step.qkv {
			history := s.conv[i*width : (i+1)*width]
			copy(history, history[1:])
			history[width-1] = v
		}
	}
	for h, decay := range step.decay {
		keyHead := h / (d.valueHeads / d.keyHeads)
		key := step.keys[keyHead*d.keyW : (keyHead+1)*d.keyW]
		delta := step.errors[h*d.valueW : (h+1)*d.valueW]
		matrix := s.recurrent[h*d.keyW*d.valueW : (h+1)*d.keyW*d.valueW]
		qwen4DeltaUpdateState(matrix, key, delta, decay)
	}
	s.position++
}

func qwen4L2Scale(v []float32, scale float64) {
	var squares float64
	for _, x := range v {
		squares += float64(x) * float64(x)
	}
	inv := float32(scale / math.Sqrt(squares+1e-6))
	for i := range v {
		v[i] *= inv
	}
}

func qwen4Softplus(x float64) float64 {
	return max(x, 0) + math.Log1p(math.Exp(-math.Abs(x)))
}
