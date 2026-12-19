package eosruntime

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"m31labs.dev/eos/runtime/backend"
)

type recurrentMoESemanticTail struct {
	ids     []int32
	openers []int
}

// A planner owns the copy trie for a draft and its verification. Both passes
// read the same archive and tokenizer, so attend can reuse the paths while
// replacing every mass from the new hidden state. The live root is read-only.
type semanticDraftPlanner struct {
	work recurrentMoESemanticReadout
}

func (r recurrentMoESemanticReadout) draftPlanner() *semanticDraftPlanner {
	r.tree, r.paths = nil, nil
	return &semanticDraftPlanner{work: r}
}

// planSemanticTail copies the grammar cursor. The current field reads the
// existing trie. Later fields accumulate their masses in a private trie.
// Offsets index the continuation beginning with the last emitted token.
func (p *semanticDraftPlanner) planSemanticTail(prefix string, generated []int32, g *recurrentMoEGrammar,
	vocab int, end int32, stops []int32, limit int, query func(field, offset int) []float32) (recurrentMoESemanticTail, error) {
	r := &p.work
	if g == nil || g.prog == nil || g.complete || query == nil || r.tokenizer == nil || r.memory == nil ||
		r.adapter == nil || r.root == nil || r.start < 0 || len(generated) != r.start+1 || limit <= 0 {
		return recurrentMoESemanticTail{}, nil
	}
	limit = min(limit, 128)
	fg := g.fork()
	seq := make([]int32, len(generated), len(generated)+limit)
	copy(seq, generated)
	// A tail-only verification must start at the same live first field as
	// its proposal, even if the proposal advanced into later fields.
	root, start, null := r.root, r.start, r.null
	defer func() { r.root, r.start, r.null = root, start, null }()
	var openers []int
	for len(seq)-len(generated) < limit {
		var id int32
		var ok bool
		if previous, opening := semanticHistory(prefix); opening {
			field, offset := len(previous)-1, len(seq)-len(generated)
			if field != len(openers) || offset == 0 {
				return recurrentMoESemanticTail{}, nil
			}
			hidden := query(field, offset)
			if hidden == nil {
				return recurrentMoESemanticTail{}, nil
			}
			if err := r.attend(hidden, previous); err != nil {
				return recurrentMoESemanticTail{}, err
			}
			openers = append(openers, offset)
			r.start = len(seq)
			id, ok = r.forcedCopy(r.root, fg, vocab, end, stops)
		} else {
			id, ok = r.forced(prefix, seq, fg, vocab, end, stops)
		}
		if !ok {
			return recurrentMoESemanticTail{}, nil
		}
		piece := r.tokenizer.DecodeWithOptions([]int32{id}, true)
		valid, complete := fg.advance(piece, true)
		if !valid || piece == "" {
			break
		}
		seq = append(seq, id)
		prefix += piece
		if complete {
			if len(openers) == 0 {
				break
			}
			return recurrentMoESemanticTail{ids: seq[len(generated):], openers: openers}, nil
		}
	}
	return recurrentMoESemanticTail{}, nil
}

func semanticDraftInputs(generated []int32, tail recurrentMoESemanticTail) ([]int32, bool) {
	if len(generated) == 0 || len(tail.ids) == 0 || len(tail.openers) == 0 {
		return nil, false
	}
	for i, o := range tail.openers {
		if o <= 0 || o >= len(tail.ids) || (i > 0 && o <= tail.openers[i-1]) {
			return nil, false
		}
	}
	inputs := make([]int32, 1+tail.openers[len(tail.openers)-1])
	inputs[0] = generated[len(generated)-1]
	copy(inputs[1:], tail.ids)
	return inputs, true
}

type recurrentMoEAllStreamContinuation interface {
	ForwardResidentContinuationRows(allStreams, input, rotary []float32, embeddings [][]float32) error
}

type recurrentMoEAllStreamAdapter struct {
	rows recurrentMoEAllStreamContinuation
}

func (a recurrentMoEAllStreamAdapter) ForwardResidentContinuation(allStreams, input, rotary []float32, embeddings [][]float32) error {
	return a.rows.ForwardResidentContinuationRows(allStreams, input, rotary, embeddings)
}

var _ backend.RecurrentMoEResidentContinuationSession = recurrentMoEAllStreamAdapter{}

// Run only through the last value opener. A completed, verified tail
// returns to the immutable archive. A disagreement must restore every
// device cursor and the original Go sequence before regular decoding.
func (m *RecurrentMoETextModel) verifySemanticTail(ctx context.Context, r *recurrentMoESemanticReadout, g *recurrentMoEGrammar,
	prefix string, generated []int32, limit, vocab int, end int32, stops []int32,
	state *RecurrentMoETextState, device *recurrentMoEDeviceDecode, stack backend.RecurrentMoEResidentContinuationSession,
	shared *recurrentMoESharedPrefix) ([]int32, error) {
	return m.verifySemanticDraft(ctx, r, g, prefix, generated, limit, vocab, end, stops,
		state, device, stack, shared, false)
}

func (m *RecurrentMoETextModel) verifySemanticDraft(ctx context.Context, r *recurrentMoESemanticReadout, g *recurrentMoEGrammar,
	prefix string, generated []int32, limit, vocab int, end int32, stops []int32,
	state *RecurrentMoETextState, device *recurrentMoEDeviceDecode, stack backend.RecurrentMoEResidentContinuationSession,
	shared *recurrentMoESharedPrefix, whole bool) (ids []int32, runErr error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil || r.adapter == nil || state == nil || device == nil || shared == nil || shared.root.device != device {
		return nil, nil
	}
	rows, ok := stack.(recurrentMoEAllStreamContinuation)
	if !ok {
		return nil, nil
	}
	cp, ok := device.delta.(recurrentMoETurnCheckpointer)
	if !ok {
		return nil, nil
	}
	if whole && (len(r.adapter.DraftFirst) != m.cfg.HiddenSize || len(r.adapter.Draft) == 0) {
		return nil, nil
	}
	planner := r.draftPlanner()
	build := func(query func(field, offset int) []float32) (recurrentMoESemanticTail, error) {
		if whole {
			return planner.planSemanticAnswer(g, vocab, end, stops, limit, query)
		}
		return planner.planSemanticTail(prefix, generated, g, vocab, end, stops, limit, query)
	}
	plan, err := build(func(field, _ int) []float32 {
		if whole {
			if field == 0 {
				return r.adapter.DraftFirst
			}
			field--
		}
		if field >= len(r.adapter.Draft) {
			return nil
		}
		return r.adapter.Draft[field]
	})
	if err != nil {
		return nil, err
	}
	var inputs []int32
	if whole {
		inputs, ok = semanticAnswerInputs(plan)
	} else {
		inputs, ok = semanticDraftInputs(generated, plan)
	}
	if !ok || len(inputs) < 2 || len(inputs) > m.prefillBlockSize || state.position < 0 || len(inputs) > m.cfg.MaxPositions-state.position {
		return nil, nil
	}
	restore, release, err := cp.CheckpointResidentTurn(state.position)
	if err != nil {
		return nil, err
	}
	if release != nil {
		defer release()
	}
	if restore == nil || release == nil {
		return nil, fmt.Errorf("incomplete RecurrentMoE semantic checkpoint")
	}
	defer func() {
		// The tail backend treats an execution error as terminal. A complete
		// answer also restores the prompt when interrupted before emission.
		if len(ids) == 0 && (runErr == nil || whole) {
			if e := restore(); e != nil {
				runErr = errors.Join(runErr, fmt.Errorf("restore rejected semantic draft: %w", e))
			}
		}
	}()
	width := m.cfg.HiddenSize * m.cfg.ResidualStreams
	allStreams := make([]float32, len(inputs)*width)
	if err := m.forwardResidentContinuation(ctx, inputs, state.clonePromptState(), device, recurrentMoEAllStreamAdapter{rows}, allStreams); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	actual, err := build(func(field, offset int) []float32 {
		if field >= len(plan.openers) || offset != plan.openers[field] {
			return nil
		}
		row := allStreams[offset*width : (offset+1)*width]
		mixed := make([]float32, m.cfg.HiddenSize)
		m.mixer.mix(row, mixed, nil)
		return mixed
	})
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !slices.Equal(plan.ids, actual.ids) || !slices.Equal(plan.openers, actual.openers) {
		return nil, nil
	}
	return actual.ids, nil
}
