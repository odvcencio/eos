package eosruntime

import (
	"context"
	"fmt"

	"m31labs.dev/eos/runtime/backend"
)

type recurrentMoEForcedPlan struct {
	ids     []int32
	root    *recurrentMoECopyNode
	grammar *recurrentMoEGrammar
	prefix  string
}

// forcedRun plans a run against a private cursor. Only forced's delimiter
// path can change the local root. The caller adopts it when accepting a run.
func (r recurrentMoESemanticReadout) forcedRun(
	prefix string,
	generated []int32,
	g *recurrentMoEGrammar,
	vocab int,
	end int32,
	stops []int32,
	limit int,
) recurrentMoEForcedPlan {
	if g == nil || limit <= 0 || g.complete {
		return recurrentMoEForcedPlan{root: r.root}
	}
	fg := g.fork()
	seq := make([]int32, len(generated), len(generated)+limit)
	copy(seq, generated)
	for len(seq)-len(generated) < limit {
		id, ok := r.forced(prefix, seq, fg, vocab, end, stops)
		if !ok {
			break
		}
		piece := r.tokenizer.DecodeWithOptions([]int32{id}, true)
		valid, complete := fg.advance(piece, true)
		if !valid {
			break
		}
		seq = append(seq, id)
		prefix += piece
		if complete {
			break
		}
	}
	return recurrentMoEForcedPlan{ids: seq[len(generated):], root: r.root, grammar: fg, prefix: prefix}
}

func (m *RecurrentMoETextModel) forwardResidentContinuation(ctx context.Context, tokens []int32, state *RecurrentMoETextState, device *recurrentMoEDeviceDecode, stack backend.RecurrentMoEResidentContinuationSession, lastStreams []float32) error {
	if state == nil || state.model != m || state.failed || device == nil || stack == nil {
		return fmt.Errorf("RecurrentMoE resident continuation: invalid sequence or backend")
	}
	if len(tokens) < 2 || len(tokens) > m.prefillBlockSize || len(tokens) > m.cfg.MaxPositions-state.position {
		return fmt.Errorf("invalid RecurrentMoE continuation length %d", len(tokens))
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	start := state.position

	input, err := m.gatherPrefillEmbeddings(m.read, tokens, make(map[int32][]float32))
	if err != nil {
		return fmt.Errorf("RecurrentMoE continuation embeddings: %w", err)
	}

	var rotary []float32
	if a := device.rotary; a != nil {
		half := len(a.invFrequency)
		rotary = resizePrefillFloats(device.verifyRotary, len(tokens)*2*half)
		device.verifyRotary = rotary
		for t := range tokens {
			off := t * 2 * half
			a.rotaryInto(start+t, rotary[off:off+half], rotary[off+half:off+2*half])
		}
	}

	// Once PLE history or device state advances, the sequence is not retryable.
	state.failed = true
	if m.prefetchPLE != nil {
		if err := m.stageResidentPrefillPLE(tokens, state, device.pleLayers); err != nil {
			return fmt.Errorf("prefetch continuation: %w", err)
		}
	}
	if len(device.verifyPLE) != len(device.pleLayers) {
		device.verifyPLE = make([][]float32, len(device.pleLayers))
	}
	embeddings := device.verifyPLE
	for i, layer := range device.pleLayers {
		p, boundary := m.layers[layer].ple, &state.layers[layer].ple
		width := p.embedWidth
		embeddings[i] = resizePrefillFloats(embeddings[i], len(tokens)*width)
		for t, token := range tokens {
			if err := p.readEmbeddingsCached(embeddings[i][t*width:(t+1)*width], int(token), boundary.tokens, nil); err != nil {
				return fmt.Errorf("RecurrentMoE layer %d continuation embedding: %w", layer, err)
			}
			p.recordToken(boundary, int(token))
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := stack.ForwardResidentContinuation(lastStreams, input, rotary, embeddings); err != nil {
		return fmt.Errorf("RecurrentMoE resident continuation: %w", err)
	}
	setResidentPosition(state, start+len(tokens))
	state.failed = false
	return nil
}

// Once the grammar is complete no more queries can consume the final
// hidden state. Only a branch returning to the shared archive can discard
// that update. Other requests may store a checkpoint of the final state.
func recurrentMoEFinalForwardSkippable(shared *recurrentMoESharedPrefix, device *recurrentMoEDeviceDecode, plan recurrentMoEForcedPlan) bool {
	return shared != nil && device != nil && shared.root.device == device &&
		plan.grammar != nil && plan.grammar.complete && len(plan.ids) > 0
}

// Advance one token for each future emission. The final pending token stays
// unconsumed so the ordinary loop can choose the next action. If a block
// reaches a new field, read the opener's hidden state directly from the
// batch and queue the first value token as well.
func (m *RecurrentMoETextModel) semanticContinuation(ctx context.Context, r *recurrentMoESemanticReadout, g *recurrentMoEGrammar,
	prefix string, generated []int32, limit int, end int32, stops []int32, logits []float32,
	state *RecurrentMoETextState, device *recurrentMoEDeviceDecode, stack backend.RecurrentMoEResidentContinuationSession, shared *recurrentMoESharedPrefix) ([]int32, error) {
	plan := r.forcedRun(prefix, generated, g, len(logits), end, stops, limit)
	n := len(plan.ids)
	if n == 0 {
		return nil, nil
	}
	if recurrentMoEFinalForwardSkippable(shared, device, plan) {
		// The pending path still advances the live grammar and emits every token.
		r.root = plan.root
		return plan.ids, nil
	}
	previous, opener := semanticHistory(plan.prefix)
	query := opener && !plan.grammar.complete && n < limit
	if n < 2 && !query {
		return nil, nil
	}
	var lastStreams []float32
	count := n
	if query {
		count++
		lastStreams = make([]float32, m.cfg.HiddenSize*m.cfg.ResidualStreams)
	}
	inputs := make([]int32, count)
	inputs[0] = generated[len(generated)-1]
	copy(inputs[1:], plan.ids)
	if err := m.forwardResidentContinuation(ctx, inputs, state, device, stack, lastStreams); err != nil {
		return nil, err
	}
	r.root = plan.root
	if !query {
		return plan.ids, nil
	}
	mixed := make([]float32, m.cfg.HiddenSize)
	m.mixer.mix(lastStreams, mixed, nil)
	if err := r.attend(mixed, previous); err != nil {
		return nil, err
	}
	r.start = len(generated) + n
	first, err := r.pickAttended(plan.grammar, logits, end, stops, func() error { return m.projectMixed(logits, mixed) })
	if err != nil {
		return nil, err
	}
	return append(plan.ids, first), nil
}
