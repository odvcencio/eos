package eosruntime

import (
	"context"

	"m31labs.dev/eos/runtime/backend"
)

// The first required literal ends at a string opener. Only a provable
// first copy permits tail planning. Map its relative row offsets back to
// the input starting at the first generated token, never a downstream row.
func (r recurrentMoESemanticReadout) planSemanticAnswer(g *recurrentMoEGrammar, vocab int, end int32, stops []int32,
	limit int, query func(field, offset int) []float32) (recurrentMoESemanticTail, error) {
	if g == nil || g.prog == nil || g.complete || query == nil || r.tokenizer == nil || r.memory == nil ||
		r.adapter == nil || vocab <= 0 || limit <= 0 {
		return recurrentMoESemanticTail{}, nil
	}
	limit = min(limit, 128)

	r.tree, r.paths = nil, nil
	r.root = nil
	r.start = 0
	r.null = 0

	run := r.forcedRun("", nil, g, vocab, end, stops, limit)
	if len(run.ids) == 0 || run.grammar == nil || run.grammar.complete {
		return recurrentMoESemanticTail{}, nil
	}
	previous, opening := semanticHistory(run.prefix)
	if !opening || len(previous) != 0 || len(run.ids) >= limit {
		return recurrentMoESemanticTail{}, nil
	}

	hidden := query(0, len(run.ids)-1)
	if hidden == nil {
		return recurrentMoESemanticTail{}, nil
	}

	if err := r.attend(hidden, previous); err != nil {
		return recurrentMoESemanticTail{}, err
	}
	if r.root == nil {
		return recurrentMoESemanticTail{}, nil
	}
	r.start = len(run.ids)

	fg := run.grammar
	id, ok := r.forcedCopy(r.root, fg, vocab, end, stops)
	if !ok {
		return recurrentMoESemanticTail{}, nil
	}
	piece := r.tokenizer.DecodeWithOptions([]int32{id}, true)
	if piece == "" {
		return recurrentMoESemanticTail{}, nil
	}
	valid, complete := fg.advance(piece, true)
	if !valid || complete {
		return recurrentMoESemanticTail{}, nil
	}

	generated := append(run.ids, id)
	remaining := limit - len(generated)
	if remaining <= 0 {
		return recurrentMoESemanticTail{}, nil
	}

	base := len(generated)
	tail, err := r.planSemanticTail(run.prefix+piece, generated, fg, vocab, end, stops, remaining, func(field, offset int) []float32 {
		if field < 0 || offset <= 0 {
			return nil
		}
		return query(field+1, base+offset-1)
	})
	if err != nil {
		return recurrentMoESemanticTail{}, err
	}
	if len(tail.ids) == 0 || len(tail.openers) == 0 {
		return recurrentMoESemanticTail{}, nil
	}

	ids := append(generated, tail.ids...)
	if len(ids) > limit {
		return recurrentMoESemanticTail{}, nil
	}

	openers := make([]int, 0, len(tail.openers)+1)
	openers = append(openers, len(run.ids)-1)
	for _, offset := range tail.openers {
		if offset <= 0 {
			return recurrentMoESemanticTail{}, nil
		}
		absolute := base + offset - 1
		if absolute <= openers[len(openers)-1] || absolute >= len(ids) {
			return recurrentMoESemanticTail{}, nil
		}
		openers = append(openers, absolute)
	}
	return recurrentMoESemanticTail{ids: ids, openers: openers}, nil
}

func semanticAnswerInputs(plan recurrentMoESemanticTail) ([]int32, bool) {
	if len(plan.ids) == 0 || len(plan.openers) < 2 {
		return nil, false
	}
	for i, o := range plan.openers {
		if o < 0 || o >= len(plan.ids)-1 || (i > 0 && o <= plan.openers[i-1]) {
			return nil, false
		}
	}
	last := plan.openers[len(plan.openers)-1]
	return plan.ids[:last+1], true
}

func (m *RecurrentMoETextModel) verifySemanticAnswer(ctx context.Context, r *recurrentMoESemanticReadout, g *recurrentMoEGrammar,
	limit, vocab int, end int32, stops []int32, state *RecurrentMoETextState, device *recurrentMoEDeviceDecode,
	stack backend.RecurrentMoEResidentContinuationSession, shared *recurrentMoESharedPrefix) ([]int32, error) {
	return m.verifySemanticDraft(ctx, r, g, "", nil, limit, vocab, end, stops, state, device, stack, shared, true)
}
