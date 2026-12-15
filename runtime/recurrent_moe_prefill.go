package eosruntime

import (
	"context"
	"fmt"
	"runtime"
	"slices"
	"sync"

	"m31labs.dev/eos/runtime/backend"
)

// prefillBlock processes one causal block layer by layer. Attention and PLE
// still advance in token order within a layer, before its expert batch.
func (m *RecurrentMoETextModel) prefillBlock(ctx context.Context, tokens []int32, state *RecurrentMoETextState, logits []float32) error {
	if len(tokens) == 1 {
		return m.ForwardToken(int(tokens[0]), state, logits)
	}
	if len(tokens) == 0 || state == nil || state.model != m || state.failed ||
		state.position+len(tokens) > m.cfg.MaxPositions || len(tokens) > m.prefillBlockSize || (logits != nil && len(logits) != m.cfg.VocabSize) {
		return fmt.Errorf("invalid RecurrentMoE prefill block")
	}
	hidden, residuals := m.cfg.HiddenSize, m.cfg.ResidualStreams
	stride := hidden * residuals
	streams := make([]float32, len(tokens)*stride)
	mixed, update := make([]float32, len(tokens)*hidden), make([]float32, len(tokens)*hidden)
	injection := make([]float32, len(tokens)*residuals)
	for i, token := range tokens {
		if token < 0 || int(token) >= m.cfg.VocabSize {
			return fmt.Errorf("invalid RecurrentMoE prompt token %d at position %d", token, state.position+i)
		}
		if err := m.loadResiduals(streams[i*stride:(i+1)*stride], int(token)); err != nil {
			return err
		}
	}
	state.failed = true
	for i, layer := range m.layers {
		if err := ctx.Err(); err != nil {
			return err
		}
		s := &state.layers[i]
		attnMix, moeMix, moe := layer.attnMix, layer.moeMix, layer.moe
		if layer.linear != nil {
			attnMix, moeMix, moe = layer.linear.attnMix, layer.linear.moeMix, layer.linear.moe
		}
		if layer.ple != nil {
			for j, token := range tokens {
				stream := streams[j*stride : (j+1)*stride]
				if err := layer.ple.step(stream, int(token), &s.ple); err != nil {
					return fmt.Errorf("RecurrentMoE layer %d PLE: %w", i, err)
				}
			}
		}
		if err := m.mixPrefill(i, false, attnMix, streams, mixed, injection); err != nil {
			return fmt.Errorf("RecurrentMoE layer %d attention residual mixer: %w", i, err)
		}
		switch {
		case layer.linear != nil && m.deltaNetPrefill != nil:
			if err := m.deltaNetPrefill.ForwardDeltaNetPrefill(i, update, mixed, s.linear.conv, s.linear.recurrent); err != nil {
				return fmt.Errorf("RecurrentMoE layer %d DeltaNet prefill: %w", i, err)
			}
			s.linear.position += len(tokens)
		case layer.linear != nil:
			layer.linear.attention.prefill(update, mixed, s.linear)
		case m.indexedPrefill != nil:
			if err := layer.attention.prefillDevice(m.indexedPrefill, i, update, mixed, &s.attention); err != nil {
				return fmt.Errorf("RecurrentMoE layer %d indexed attention prefill: %w", i, err)
			}
		default:
			layer.attention.prefill(update, mixed, &s.attention)
		}
		for j := range tokens {
			stream := streams[j*stride : (j+1)*stride]
			in := injection[j*residuals : (j+1)*residuals]
			recurrentMoEInject(stream, update[j*hidden:(j+1)*hidden], in)
		}
		if err := m.mixPrefill(i, true, moeMix, streams, mixed, injection); err != nil {
			return fmt.Errorf("RecurrentMoE layer %d MLP residual mixer: %w", i, err)
		}
		if err := moe.forwardResidentBlock(update, mixed); err != nil {
			return fmt.Errorf("RecurrentMoE layer %d MoE: %w", i, err)
		}
		for j := range tokens {
			recurrentMoEInject(streams[j*stride:(j+1)*stride], update[j*hidden:(j+1)*hidden], injection[j*residuals:(j+1)*residuals])
		}
	}
	last := len(tokens) - 1
	if err := m.projectLogits(logits, streams[last*stride:], mixed[last*hidden:]); err != nil {
		return err
	}
	state.position += len(tokens)
	state.failed = false
	return nil
}

func (m *RecurrentMoETextModel) mixPrefill(layer int, mlp bool, mix recurrentMoEResidual, streams, mixed, injection []float32) error {
	if m.residualPrefill != nil {
		return m.residualPrefill.ForwardResidualMix(layer, mlp, mixed, injection, streams)
	}
	mix.mixBlock(streams, mixed, injection)
	return nil
}

func recurrentMoEQ4Projection(w *LinearWeight) (backend.Q4Projection, error) {
	if w.Format != WeightFormatQ4 || w.GroupSize != backend.RoutedQ4GroupSize {
		return backend.Q4Projection{}, fmt.Errorf("device prefill requires group-64 Q4 weights")
	}
	return backend.Q4Projection{Rows: w.Rows, Cols: w.Cols, Codes: w.Q4, Scales: w.Scales}, nil
}

func (r recurrentMoEResidual) loadPrefill(executor backend.ResidualMixExecutor, layer int, mlp bool) error {
	weights, err := r.prefillWeights()
	if err != nil {
		return err
	}
	return executor.LoadResidualMix(layer, mlp, weights)
}

func (r recurrentMoEResidual) prefillWeights() (backend.ResidualMixWeights, error) {
	down, err := recurrentMoEQ4Projection(r.mixDown)
	if err != nil {
		return backend.ResidualMixWeights{}, err
	}
	up, err := recurrentMoEQ4Projection(r.mixUp)
	if err != nil {
		return backend.ResidualMixWeights{}, err
	}
	var injection []float32
	if r.inject != nil {
		injection = r.inject.F32
	}
	return backend.ResidualMixWeights{Down: down, Up: up, Norm: r.norm,
		Injection: injection, Streams: r.streams, Epsilon: r.eps}, nil
}

func (r recurrentMoEResidual) mixBlock(src, mixed, injection []float32) {
	width := r.mixDown.Cols
	tokens := len(src) / width
	hidden := width / r.streams
	normed := make([]float32, len(src))
	visitRecurrentMoEPrefillTokens(tokens, func(token int) {
		start, end := token*width, (token+1)*width
		r.normalize(normed[start:end], src[start:end])
	})
	low := r.mixDown.projectBlock(normed)
	r.activate(low)
	weights := r.mixUp.projectBlock(low)
	visitRecurrentMoEPrefillTokens(tokens, func(token int) {
		start, end := token*width, (token+1)*width
		r.combine(mixed[token*hidden:(token+1)*hidden], normed[start:end], weights[start:end])
	})
	if r.inject != nil {
		r.inject.matVecBlock(injection, normed)
		r.gateInjection(injection)
	}
}

// The residual operations own disjoint token rows and preserve each row's
// reduction order. Dense projections use their own worker partitions.
func visitRecurrentMoEPrefillTokens(tokens int, visit func(int)) {
	workers := max(1, min(tokens, runtime.GOMAXPROCS(0)))
	chunk := (tokens + workers - 1) / workers
	run := func(first int) {
		for token := first; token < min(first+chunk, tokens); token++ {
			visit(token)
		}
	}
	var wg sync.WaitGroup
	for first := chunk; first < tokens; first += chunk {
		wg.Go(func() { run(first) })
	}
	run(0)
	wg.Wait()
}

func (w *LinearWeight) projectBlock(input []float32) []float32 {
	dst := make([]float32, len(input)/w.Cols*w.Rows)
	w.matVecBlock(dst, input)
	return dst
}

func (w *LinearWeight) matVecBlock(dst, input []float32) {
	switch w.Format {
	case WeightFormatF32:
		backend.MatVecF32Block(dst, w.F32, input, w.Rows, w.Cols)
	case WeightFormatQ4:
		backend.MatVecQ4Block(dst, w.Q4, w.Scales, input, w.Rows, w.Cols, w.GroupSize)
	default:
		for token := range len(input) / w.Cols {
			w.MatVec(dst[token*w.Rows:(token+1)*w.Rows], input[token*w.Cols:(token+1)*w.Cols], nil)
		}
	}
}

func (d recurrentMoEDeltaNet) prefill(dst, input []float32, state *RecurrentMoELinearState) {
	tokens := len(input) / d.qkv.Cols
	qkv, a, b, z := d.qkv.projectBlock(input), d.a.projectBlock(input), d.b.projectBlock(input), d.z.projectBlock(input)
	out := make([]float32, tokens*d.valueDim)
	for i := range tokens {
		values, heads := i*d.valueDim, i*d.valueHeads
		step := d.applyRecurrent(out[values:values+d.valueDim], qkv[i*d.qkv.Rows:(i+1)*d.qkv.Rows],
			a[heads:heads+d.valueHeads], b[heads:heads+d.valueHeads], z[values:values+d.valueDim], state)
		d.commit(state, step)
	}
	d.out.matVecBlock(dst, out)
}

func (d recurrentMoEDeltaNet) loadPrefill(executor backend.DeltaNetPrefillExecutor, layer int) error {
	projections := [5]backend.Q4Projection{}
	for i, w := range []*LinearWeight{d.qkv, d.z, d.a, d.b, d.out} {
		projection, err := recurrentMoEQ4Projection(w)
		if err != nil {
			return err
		}
		projections[i] = projection
	}
	return executor.LoadDeltaNetPrefillLayer(layer, backend.DeltaNetPrefillWeights{
		QKV: projections[0], Z: projections[1], A: projections[2], B: projections[3], Output: projections[4],
		Convolution: d.conv, DecayLog: d.aLog, TimeBias: d.dtBias, Norm: d.norm,
		KeyHeads: d.keyHeads, ValueHeads: d.valueHeads, KeyWidth: d.keyW, ValueWidth: d.valueW,
		ConvolutionWidth: d.convWidth, Epsilon: d.eps, SiLUOutputGate: d.outputGate == "silu",
	})
}

func (a *recurrentMoEAttention) prefill(dst, input []float32, state *recurrentMoEAttentionState) {
	tokens := len(input) / a.q.Cols
	q, k, v := a.q.projectBlock(input), a.k.projectBlock(input), a.v.projectBlock(input)
	rows := a.heads * a.headWidth
	out := make([]float32, tokens*rows)
	for i := range tokens {
		a.attend(out[i*rows:(i+1)*rows], input[i*a.q.Cols:(i+1)*a.q.Cols],
			q[i*a.q.Rows:(i+1)*a.q.Rows], k[i*a.stride:(i+1)*a.stride], v[i*a.stride:(i+1)*a.stride], state)
	}
	a.out.matVecBlock(dst, out)
}

func (a *recurrentMoEAttention) loadPrefill(executor backend.IndexedAttentionExecutor, layer int) error {
	return a.loadPrefillWithMaxVisible(executor, layer, a.budget+a.block-1)
}

func (a *recurrentMoEAttention) loadPrefillWithMaxVisible(executor backend.IndexedAttentionExecutor, layer, maxVisible int) error {
	weights, err := a.prefillWeights()
	if err != nil {
		return err
	}
	if maxVisible > weights.MaxVisible {
		weights.MaxVisible = maxVisible
	}
	return executor.LoadIndexedAttention(layer, weights)
}

func (a *recurrentMoEAttention) prefillWeights() (backend.IndexedAttentionWeights, error) {
	var projections [4]backend.Q4Projection
	for i, w := range []*LinearWeight{a.q, a.k, a.v, a.out} {
		projection, err := recurrentMoEQ4Projection(w)
		if err != nil {
			return backend.IndexedAttentionWeights{}, err
		}
		projections[i] = projection
	}
	w := backend.IndexedAttentionWeights{
		Q: projections[0], K: projections[1], V: projections[2], Output: projections[3],
		QueryNorm: a.qNorm, KeyNorm: a.kNorm, Heads: a.heads, KVHeads: a.kvHeads, Width: a.headWidth,
		RotaryHalf: len(a.invFrequency), MaxVisible: a.budget + a.block - 1, Epsilon: a.eps,
		IndexQueryNorm: a.indexQNorm, IndexKeyNorm: a.indexKNorm,
		IndexHeads: a.indexHeads, IndexWidth: a.indexWidth,
		IndexBlock: a.block, IndexBudget: a.budget,
		RotaryInvFreq: a.invFrequency,
	}
	if a.index != nil && len(a.index.F32) > 0 {
		w.IndexQK = a.index.F32
	}
	return w, nil
}

func (a *recurrentMoEAttention) prefillDevice(executor backend.IndexedAttentionExecutor, layer int, dst, input []float32, state *recurrentMoEAttentionState) error {
	tokens := len(input) / a.q.Cols
	projection := *a.index
	// A short block still needs index keys for later queries. Omit the query
	// rows when every token in this block can see all of its causal positions.
	if (state.position+tokens)/a.block <= a.budget/a.block {
		projection.Rows = a.indexWidth
		projection.F32 = projection.F32[(a.index.Rows-a.indexWidth)*a.index.Cols:]
	}
	index := projection.projectBlock(input)
	rotary := make([]float32, 0, tokens*2*len(a.invFrequency))
	offsets := make([]int32, tokens+1)
	var positions []int32
	for token := range tokens {
		sines, cosines := a.rotary(state.position)
		rotary = append(rotary, sines...)
		rotary = append(rotary, cosines...)
		for _, pos := range a.selectProjectedTokens(index[token*projection.Rows:(token+1)*projection.Rows], state, sines, cosines) {
			positions = append(positions, int32(pos))
		}
		offsets[token+1] = int32(len(positions))
		state.position++
	}
	if len(positions) == 0 {
		offsets = nil
	}
	rows := tokens * a.stride
	state.keys = slices.Grow(state.keys, rows)[:len(state.keys)+rows]
	state.values = slices.Grow(state.values, rows)[:len(state.values)+rows]
	return executor.ForwardIndexedAttention(layer, dst, input, state.keys, state.values, rotary, offsets, positions)
}

func (m *RecurrentMoEMoE) forwardResidentBlock(dst, input []float32) error {
	var forward func([]float32) error
	if m.routerPrefill != nil {
		forward = func(out []float32) error {
			return m.routerPrefill.ForwardResidentBlockWithRouter(m.layer, out, input, m.selectBlockRoutes)
		}
	} else {
		resident := m.resident.(backend.ResidentExpertBlockExecutor)
		routes, err := m.selectBlockRoutes(m.router.projectBlock(input))
		if err != nil {
			return err
		}
		forward = func(out []float32) error { return resident.ForwardResidentBlock(m.layer, out, input, routes) }
	}
	if m.deviceShared {
		return forward(dst)
	}

	// The shared expert has the same inputs and can run while CUDA evaluates
	// the routed experts. Each side writes its own output until the join.
	routed := make([]float32, len(input))
	done := make(chan error, 1)
	go func() { done <- forward(routed) }()
	gate, up := m.shared.gate.projectBlock(input), m.shared.up.projectBlock(input)
	for i, v := range gate {
		gate[i] = v * recurrentMoESigmoid(v) * up[i]
	}
	m.shared.down.matVecBlock(dst, gate)
	weights := m.sharedGate.projectBlock(input)
	if err := <-done; err != nil {
		return err
	}
	for token, score := range weights {
		weight := recurrentMoESigmoid(score)
		start, end := token*m.hidden, (token+1)*m.hidden
		for i := start; i < end; i++ {
			dst[i] = routed[i] + dst[i]*weight
		}
	}
	return nil
}

func (m *RecurrentMoEMoE) selectBlockRoutes(scores []float32) ([]RecurrentMoERoute, error) {
	experts := m.router.Rows
	if len(scores)%experts != 0 {
		return nil, fmt.Errorf("invalid RecurrentMoE block router scores")
	}
	routes := make([]RecurrentMoERoute, 0, len(scores)/experts*m.topK)
	for start := 0; start < len(scores); start += experts {
		selected, err := m.selectRoutes(scores[start : start+experts])
		if err != nil {
			return nil, err
		}
		slices.SortFunc(selected, func(a, b RecurrentMoERoute) int { return a.Expert - b.Expert })
		routes = append(routes, selected...)
	}
	return routes, nil
}
