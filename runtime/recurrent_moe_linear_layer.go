package eosruntime

import (
	"fmt"
	"math"
	"slices"
)

type recurrentMoEResidual struct {
	norm           []float32
	mixDown, mixUp *LinearWeight
	inject         *LinearWeight
	streams        int
	eps            float32
}

func newRecurrentMoEResidual(cfg RecurrentMoETextConfig, read RecurrentMoETensorReader, prefix string, inject bool, format WeightQuantFormat) (recurrentMoEResidual, error) {
	width := cfg.HiddenSize * cfg.ResidualStreams
	r := recurrentMoEResidual{streams: cfg.ResidualStreams, eps: cfg.RMSNormEpsilon}
	var err error
	r.norm, err = recurrentMoETensor(read, prefix+"hc_norm.weight", nil, int64(width))
	if err != nil {
		return r, err
	}
	for i := range r.norm {
		r.norm[i]++ // RecurrentMoE stores the affine weight relative to one.
	}
	r.mixDown, err = recurrentMoEMatrixFormat(read, prefix+"input_mix_weight_down.weight", nil, cfg.ResidualRank, width, format)
	if err != nil {
		return r, err
	}
	r.mixUp, err = recurrentMoEMatrixFormat(read, prefix+"input_mix_weight_up.weight", nil, width, cfg.ResidualRank, format)
	if err != nil {
		return r, err
	}
	if inject {
		r.inject, err = recurrentMoEMatrix(read, prefix+"block_inject_weight.weight", nil, cfg.ResidualStreams, width)
	}
	return r, err
}

func (r recurrentMoEResidual) mix(src, mixed, injection []float32) {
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

func (r recurrentMoEResidual) normalize(dst, src []float32) {
	hidden := len(src) / r.streams
	for i := range r.streams {
		start, end := i*hidden, (i+1)*hidden
		rmsNormInto(dst[start:end], src[start:end], r.norm[start:end], r.eps)
	}
}

func (r recurrentMoEResidual) activate(values []float32) {
	scale := float32(1) / float32(r.streams)
	for i, v := range values {
		x := v * scale
		values[i] = x * recurrentMoESigmoid(x)
	}
}

func (r recurrentMoEResidual) combine(mixed, normed, weights []float32) {
	clear(mixed)
	hidden := len(mixed)
	for stream := range r.streams {
		start, end := stream*hidden, (stream+1)*hidden
		input := normed[start:end]
		for i, w := range weights[start:end] {
			mixed[i] += recurrentMoESigmoid(w) * input[i]
		}
	}
	scale := float32(1) / float32(r.streams)
	for i := range mixed {
		mixed[i] *= scale
	}
}

func (r recurrentMoEResidual) gateInjection(injection []float32) {
	scale := float32(1) / float32(r.streams)
	for i, v := range injection {
		injection[i] = 2 * recurrentMoESigmoid(v*scale)
	}
}

func recurrentMoEInject(streams, x, weights []float32) {
	for head, weight := range weights {
		for i, v := range x {
			streams[head*len(x)+i] += weight * v
		}
	}
}

type recurrentMoEDeltaNet struct {
	qkv, z, a, b, out                  *LinearWeight
	conv, aLog, dtBias, norm           []float32
	keyHeads, valueHeads, keyW, valueW int
	keyDim, valueDim, convWidth        int
	eps                                float32
	outputGate                         string
}

func newRecurrentMoEDeltaNet(cfg RecurrentMoETextConfig, read RecurrentMoETensorReader, prefix string, format WeightQuantFormat) (recurrentMoEDeltaNet, error) {
	d := recurrentMoEDeltaNet{keyHeads: cfg.LinearKeyHeads, valueHeads: cfg.LinearValueHeads, keyW: cfg.LinearKeyWidth,
		valueW: cfg.LinearValueWidth, convWidth: cfg.LinearConvWidth, eps: cfg.RMSNormEpsilon, outputGate: cfg.LinearOutputGate}
	d.keyDim = d.keyHeads * d.keyW
	d.valueDim = d.valueHeads * d.valueW
	if d.outputGate == "" {
		d.outputGate = cfg.Activation
	}
	if d.outputGate != "silu" && d.outputGate != "sigmoid" {
		return d, fmt.Errorf("unsupported RecurrentMoE DeltaNet output gate %q", d.outputGate)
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
		*proj.dst, err = recurrentMoEMatrixFormat(read, prefix+proj.name+".weight", nil, proj.rows, proj.cols, format)
		if err != nil {
			return d, err
		}
	}
	d.conv, err = recurrentMoETensor(read, prefix+"conv1d.weight", nil, int64(d.qkv.Rows), 1, int64(d.convWidth))
	if err != nil {
		return d, err
	}
	d.aLog, err = recurrentMoETensor(read, prefix+"A_log", nil, int64(d.valueHeads))
	if err != nil {
		return d, err
	}
	d.dtBias, err = recurrentMoETensor(read, prefix+"dt_bias", nil, int64(d.valueHeads))
	if err != nil {
		return d, err
	}
	d.norm, err = recurrentMoETensor(read, prefix+"norm.weight", nil, int64(d.valueW))
	return d, err
}

// RecurrentMoELinearLayer runs a RecurrentMoE layer with Gated DeltaNet and MoE. Each
// sequence owns independent convolution and recurrent state in Go memory.
type RecurrentMoELinearLayer struct {
	width, streams int
	attnMix        recurrentMoEResidual
	moeMix         recurrentMoEResidual
	attention      recurrentMoEDeltaNet
	moe            *RecurrentMoEMoE
}

type RecurrentMoELinearState struct {
	layer     *RecurrentMoELinearLayer
	conv      []float32
	recurrent []float32
	position  int
}

func NewRecurrentMoELinearLayer(cfg RecurrentMoETextConfig, layer int, read RecurrentMoETensorReader, opts RecurrentMoEMoEOptions) (*RecurrentMoELinearLayer, error) {
	if slices.Contains(cfg.PLELayers, layer+1) {
		return nil, fmt.Errorf("RecurrentMoE layer %d requires per-layer embeddings", layer)
	}
	return newRecurrentMoELinearLayer(cfg, layer, read, opts, WeightFormatF32)
}

func newRecurrentMoELinearLayer(cfg RecurrentMoETextConfig, layer int, read RecurrentMoETensorReader, opts RecurrentMoEMoEOptions, format WeightQuantFormat) (*RecurrentMoELinearLayer, error) {
	if read == nil || layer < 0 || layer >= cfg.NumLayers || layer >= len(cfg.LayerTypes) || cfg.LayerTypes[layer] != "linear_attention" {
		return nil, fmt.Errorf("RecurrentMoE layer %d is outside the Gated DeltaNet path", layer)
	}
	if cfg.Activation != "silu" || cfg.RMSNormEpsilon <= 0 || cfg.HiddenSize <= 0 || cfg.ResidualStreams <= 0 || cfg.ResidualRank <= 0 ||
		cfg.LinearKeyHeads <= 0 || cfg.LinearValueHeads <= 0 || cfg.LinearValueHeads%cfg.LinearKeyHeads != 0 ||
		cfg.LinearKeyWidth <= 0 || cfg.LinearValueWidth <= 0 || cfg.LinearConvWidth <= 0 {
		return nil, fmt.Errorf("invalid RecurrentMoE linear layer geometry")
	}
	basePrefix := ResolveRecurrentMoETensorPrefix(read, opts.TensorPrefix)
	prefix := fmt.Sprintf("%slayers.%d.", basePrefix, layer)
	l := &RecurrentMoELinearLayer{width: cfg.HiddenSize, streams: cfg.ResidualStreams}
	var err error
	l.attnMix, err = newRecurrentMoEResidual(cfg, read, prefix+"attn_hyper_connection.", true, format)
	if err != nil {
		return nil, err
	}
	l.moeMix, err = newRecurrentMoEResidual(cfg, read, prefix+"mlp_hyper_connection.", true, format)
	if err != nil {
		return nil, err
	}
	l.attention, err = newRecurrentMoEDeltaNet(cfg, read, prefix+"linear_attn.", format)
	if err != nil {
		return nil, err
	}
	l.moe, err = NewRecurrentMoEMoE(cfg, layer, read, opts)
	if err != nil {
		return nil, err
	}
	return l, nil
}

func (l *RecurrentMoELinearLayer) NewState() *RecurrentMoELinearState {
	d := l.attention
	return &RecurrentMoELinearState{layer: l, conv: make([]float32, d.qkv.Rows*(d.convWidth-1)),
		recurrent: make([]float32, d.valueHeads*d.keyW*d.valueW)}
}

func (s *RecurrentMoELinearState) Position() int { return s.position }

func (s *RecurrentMoELinearState) Reset() {
	clear(s.conv)
	clear(s.recurrent)
	s.position = 0
}

// ForwardToken advances one layer for one token. src and dst each contain
// [residual streams, hidden size]. A failed expert read leaves state untouched.
func (l *RecurrentMoELinearLayer) ForwardToken(dst, src []float32, state *RecurrentMoELinearState) ([]RecurrentMoERoute, error) {
	size := l.width * l.streams
	if len(dst) != size || len(src) != size || state == nil || state.layer != l {
		return nil, fmt.Errorf("RecurrentMoE linear layer requires state from this layer and %d-float residual input and output", size)
	}
	streams := slices.Clone(src)
	mixed, update := make([]float32, l.width), make([]float32, l.width)
	injection := make([]float32, l.streams)
	step := l.prepareMoE(streams, mixed, update, injection, state)
	routes, err := l.moe.Forward(update, mixed)
	if err != nil {
		return nil, err
	}
	recurrentMoEInject(streams, update, injection)
	l.attention.commit(state, step)
	copy(dst, streams)
	return routes, nil
}

func (l *RecurrentMoELinearLayer) prepareMoE(streams, mixed, update, injection []float32, state *RecurrentMoELinearState) recurrentMoEDeltaStep {
	l.attnMix.mix(streams, mixed, injection)
	step := l.attention.prepare(update, mixed, state)
	recurrentMoEInject(streams, update, injection)
	l.moeMix.mix(streams, mixed, injection)
	return step
}

type recurrentMoEDeltaStep struct {
	qkv, keys, errors, decay []float32
}

func (d recurrentMoEDeltaNet) prepare(dst, x []float32, s *RecurrentMoELinearState) recurrentMoEDeltaStep {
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

func (d recurrentMoEDeltaNet) applyRecurrent(out, qkv, a, b, z []float32, s *RecurrentMoELinearState) recurrentMoEDeltaStep {
	conv := make([]float32, len(qkv))
	histWidth := d.convWidth - 1
	for ch, v := range qkv {
		weights := d.conv[ch*d.convWidth : (ch+1)*d.convWidth]
		sum := v * weights[histWidth]
		for j := 0; j < histWidth; j++ {
			sum += s.conv[ch*histWidth+j] * weights[j]
		}
		conv[ch] = sum * recurrentMoESigmoid(sum)
	}
	query, key, value := conv[:d.keyDim], conv[d.keyDim:2*d.keyDim], conv[2*d.keyDim:]
	for head := range d.keyHeads {
		start, end := head*d.keyW, (head+1)*d.keyW
		recurrentMoEL2Scale(query[start:end], 1/math.Sqrt(float64(d.keyW)))
		recurrentMoEL2Scale(key[start:end], 1)
	}
	errByHead := make([]float32, d.valueDim)
	decay := make([]float32, d.valueHeads)
	for head := range d.valueHeads {
		decay[head] = float32(math.Exp(-math.Exp(float64(d.aLog[head])) * recurrentMoESoftplus(float64(a[head]+d.dtBias[head]))))
		beta := recurrentMoESigmoid(b[head])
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
		recurrentMoEDeltaProjectState(prediction, result, matrix, q, k, decay[head])
		for j, pred := range prediction {
			delta := (value[begin+j] - pred) * beta
			prediction[j] = delta
			result[j] += qDotK * delta
		}
		rmsNormInto(result, result, d.norm, d.eps)
		for j, gate := range z[begin:end] {
			g := recurrentMoESigmoid(gate)
			if d.outputGate == "silu" {
				g *= gate
			}
			result[j] *= g
		}
	}
	return recurrentMoEDeltaStep{qkv: qkv, keys: key, errors: errByHead, decay: decay}
}

func (d recurrentMoEDeltaNet) commit(s *RecurrentMoELinearState, step recurrentMoEDeltaStep) {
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
		recurrentMoEDeltaUpdateState(matrix, key, delta, decay)
	}
	s.position++
}

func recurrentMoEL2Scale(v []float32, scale float64) {
	var squares float64
	for _, x := range v {
		squares += float64(x) * float64(x)
	}
	inv := float32(scale / math.Sqrt(squares+1e-6))
	for i := range v {
		v[i] *= inv
	}
}

func recurrentMoESoftplus(x float64) float64 {
	return max(x, 0) + math.Log1p(math.Exp(-math.Abs(x)))
}
