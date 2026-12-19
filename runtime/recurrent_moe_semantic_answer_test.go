package eosruntime

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
)

type semanticAnswerFakeStack struct {
	sign  float32
	err   error
	calls int
}

func (s *semanticAnswerFakeStack) ForwardResidentContinuation(_, _, _ []float32, _ [][]float32) error {
	return errors.New("unexpected ordinary continuation")
}

func (s *semanticAnswerFakeStack) ForwardResidentContinuationRows(all, _, _ []float32, _ [][]float32) error {
	s.calls++
	if s.err != nil {
		return s.err
	}
	clear(all)
	for row := 0; 2*row < len(all); row++ {
		all[2*row] = s.sign
	}
	return nil
}

func TestRecurrentMoESemanticAnswerVerify(t *testing.T) {
	errRestore := errors.New("restore rejected")
	errBackend := errors.New("backend failure")
	const want = `{"a":"Alice Johnson","b":"Alice Johnson"}`
	for _, tc := range []struct {
		name       string
		sign       float32
		cancel     bool
		restoreErr error
		backendErr error
		wantErr    error
		restored   bool
	}{
		{"accept", 1, false, nil, nil, nil, false},
		{"disagreement restores", -1, false, nil, nil, nil, true},
		{"restore failure", -1, false, errRestore, nil, errRestore, true},
		{"backend failure rolls back", 1, false, nil, errBackend, errBackend, true},
		{"canceled", 1, true, nil, nil, context.Canceled, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, g, tok, _ := semanticAnswerFixtureFor(t)
			vocab := int(tok.maxVocabID) + 1
			beforeCur := slices.Clone(g.cur)
			beforePending := len(g.pending)

			model := &RecurrentMoETextModel{prefillBlockSize: 128}
			model.cfg.HiddenSize = 2
			model.cfg.ResidualStreams = 1
			model.cfg.MaxPositions = 256
			model.cfg.VocabSize = vocab
			model.mixer = recurrentMoEResidual{streams: 1, eps: 1e-5, norm: []float32{1, 1}, mixDown: &LinearWeight{}, mixUp: &LinearWeight{}}
			model.read = func(name string, index *int64) (SafeTensorData, error) {
				if name != "model.language_model.embed_tokens.weight" || index == nil {
					t.Fatalf("unexpected tensor %q", name)
				}
				return SafeTensorData{DType: "F32", Shape: []int64{2}, Bytes: make([]byte, 8)}, nil
			}

			delta := &semanticTailFakeDelta{restoreErr: tc.restoreErr}
			stack := &semanticAnswerFakeStack{sign: tc.sign, err: tc.backendErr}
			device := &recurrentMoEDeviceDecode{delta: delta}
			state := &RecurrentMoETextState{model: model, position: 2}
			shared := &recurrentMoESharedPrefix{root: recurrentMoEResidentSnapshot{device: device}}

			ctx := t.Context()
			if tc.cancel {
				c, cancel := context.WithCancel(ctx)
				cancel()
				ctx = c
			}
			ids, err := model.verifySemanticAnswer(ctx, &r, g, 128, vocab, -1, nil, state, device, stack, shared)
			if tc.wantErr == nil {
				if err != nil {
					t.Fatalf("err = %v", err)
				}
			} else if !errors.Is(err, tc.wantErr) {
				t.Fatalf("err = %v, want %v", err, tc.wantErr)
			}

			accepted := tc.name == "accept"
			if accepted {
				if txt := tok.DecodeWithOptions(ids, true); txt != want {
					t.Fatalf("text = %q, ids = %v", txt, ids)
				}
			} else if ids != nil {
				t.Fatalf("ids = %v, err = %v", ids, err)
			}

			wantCalls := 1
			if tc.cancel {
				wantCalls = 0
			}
			if delta.calls != wantCalls || stack.calls != wantCalls {
				t.Fatalf("checkpoint calls = %d, stack calls = %d, want %d", delta.calls, stack.calls, wantCalls)
			}
			if delta.restored != tc.restored {
				t.Fatalf("restored = %v, want %v", delta.restored, tc.restored)
			}
			if tc.cancel {
				if delta.released {
					t.Fatal("released without checkpoint")
				}
			} else if !delta.released || delta.prefix != 2 {
				t.Fatalf("released = %v, checkpoint prefix = %d", delta.released, delta.prefix)
			}
			if state.position != 2 || state.failed {
				t.Fatalf("state mutated: position = %d, failed = %v", state.position, state.failed)
			}
			if !slices.Equal(g.cur, beforeCur) || g.complete || len(g.pending) != beforePending {
				t.Fatal("live grammar mutated")
			}
		})
	}
}

func semanticAnswerFixtureFor(t *testing.T) (recurrentMoESemanticReadout, *recurrentMoEGrammar, *HFBPETokenizer, *recurrentMoECopyNode) {
	t.Helper()
	tok := semanticTestTokenizer(t)
	x, _ := tok.TokenID("x")
	y, _ := tok.TokenID("y")

	// A single unambiguous lexical span is used at both boundaries.
	mem := newSemanticMemory("Alice Johnson", "")
	groups, _ := mem.groupSpans([]string{}, false)
	keyIDs := map[string]int{}
	for _, grp := range groups {
		for _, k := range grp.Features {
			if _, dup := keyIDs[k]; !dup {
				keyIDs[k] = 0
			}
		}
	}
	if len(keyIDs) == 0 {
		t.Fatal("no adapter features for semantic answer fixture")
	}
	adapter := &recurrentMoEEvidenceAdapter{
		Hidden:     2,
		W:          [][]float32{{1, 0}},
		keyIDs:     keyIDs,
		DraftFirst: []float32{1, 0},
		Draft:      [][]float32{{1, 0}},
	}
	root := draftTestCopyRoot(x, y)
	g, err := newRecurrentMoEGrammar(`\{"a":"[A-Z][a-z]+ [A-Z][a-z]*","b":"[A-Z][a-z]+ [A-Z][a-z]*"\}`)
	if err != nil {
		t.Fatal(err)
	}
	r := recurrentMoESemanticReadout{
		memory:    mem,
		tokenizer: tok,
		adapter:   adapter,
		root:      root,
		tree:      root,
		paths:     [][]*recurrentMoECopyNode{{root, root.children[x]}},
		null:      .25,
	}
	return r, g, tok, root
}

func TestRecurrentMoESemanticAnswerPlan(t *testing.T) {
	r, g, tok, root := semanticAnswerFixtureFor(t)
	beforeCur := slices.Clone(g.cur)
	beforePending := slices.Clone(g.pending)
	beforeNodes := draftSnapshot(root)
	beforeDraftFirst := slices.Clone(r.adapter.DraftFirst)
	planner := r.draftPlanner()
	var firstFieldTree *recurrentMoECopyNode

	litA := tok.Encode(`{"a":"`)
	valA := tok.Encode("Alice Johnson")
	delimiter, _ := tok.TokenID(`","`)
	litB := append([]int32{delimiter}, tok.Encode(`b":"`)...)
	valB := tok.Encode("Alice Johnson")
	closeID, _ := tok.TokenID(`"}`)
	litEnd := []int32{closeID}
	expected := make([]int32, 0, len(litA)+len(valA)+len(litB)+len(valB)+len(litEnd))
	expected = append(expected, litA...)
	expected = append(expected, valA...)
	expected = append(expected, litB...)
	expected = append(expected, valB...)
	expected = append(expected, litEnd...)
	if got, want := tok.DecodeWithOptions(expected, true), `{"a":"Alice Johnson","b":"Alice Johnson"}`; got != want {
		t.Fatalf("segmentwise expected IDs decode to %q, want %q", got, want)
	}

	query := func(field, _ int) []float32 {
		if field == 1 && firstFieldTree == nil {
			firstFieldTree = planner.work.tree
		}
		if field > 1 {
			return nil
		}
		return []float32{1, 0}
	}
	plan, err := planner.planSemanticAnswer(g, int(tok.maxVocabID)+1, -1, nil, 128, query)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(plan.ids, expected) {
		t.Fatalf("plan ids = %v, want %v", plan.ids, expected)
	}
	wantOpeners := []int{
		len(litA) - 1,
		len(litA) + len(valA) + len(litB) - 1,
	}
	if !slices.Equal(plan.openers, wantOpeners) {
		t.Fatalf("plan openers = %v, want absolute %v", plan.openers, wantOpeners)
	}
	for _, opener := range plan.openers {
		if txt := tok.DecodeWithOptions(plan.ids[:opener+1], true); !strings.HasSuffix(txt, `":"`) {
			t.Fatalf("opener %d cursor text = %q", opener, txt)
		}
	}

	// The exact limit succeeds; one token short cannot complete both fields.
	if exact, err := planner.planSemanticAnswer(g, int(tok.maxVocabID)+1, -1, nil, len(expected), query); err != nil || !slices.Equal(exact.ids, expected) {
		t.Fatalf("exact-limit plan = %+v err=%v", exact, err)
	}
	if firstFieldTree == nil || firstFieldTree == root || planner.work.tree != firstFieldTree {
		t.Fatal("expected a single private trie across both fields and verification")
	}
	// A fresh negative second query must reject the otherwise identical draft.
	rejected, err := planner.planSemanticAnswer(g, int(tok.maxVocabID)+1, -1, nil, 128, func(field, _ int) []float32 {
		if field == 1 {
			return []float32{-1, 0}
		}
		return []float32{1, 0}
	})
	if err != nil || len(rejected.ids) != 0 {
		t.Fatalf("stale mass after second query: plan=%+v err=%v", rejected, err)
	}
	for _, limit := range []int{0, 1, len(expected) - 1} {
		if short, err := planner.planSemanticAnswer(g, int(tok.maxVocabID)+1, -1, nil, limit, query); err != nil || len(short.ids) != 0 || len(short.openers) != 0 {
			t.Fatalf("limit %d plan = %+v err=%v", limit, short, err)
		}
	}

	if nilPlan, err := planner.planSemanticAnswer(g, int(tok.maxVocabID)+1, -1, nil, 128, nil); err != nil || len(nilPlan.ids) != 0 {
		t.Fatalf("nil-query plan = %+v err=%v", nilPlan, err)
	}
	if emptyPlan, err := planner.planSemanticAnswer(g, int(tok.maxVocabID)+1, -1, nil, 128, func(int, int) []float32 { return nil }); err != nil || len(emptyPlan.ids) != 0 {
		t.Fatalf("empty-query plan = %+v err=%v", emptyPlan, err)
	}

	if !slices.Equal(g.cur, beforeCur) || g.complete || !slices.Equal(g.pending, beforePending) {
		t.Fatal("incoming caller grammar mutated")
	}
	if r.root != root || r.tree != root || !slices.Equal(draftSnapshot(root), beforeNodes) {
		t.Fatal("incoming caller semantic tree mutated")
	}
	if !slices.Equal(r.adapter.DraftFirst, beforeDraftFirst) {
		t.Fatal("incoming DraftFirst mutated")
	}
}

func TestRecurrentMoESemanticAnswerAdapter(t *testing.T) {
	a := validSemanticAdapter(4)
	a.DraftFirst = []float32{1, 0, 0, 0}
	if err := a.validate(a.Revision, 4); err != nil {
		t.Fatal(err)
	}
	for _, v := range [][]float32{{}, {0, 1}, {0, 0, 0, float32(math.NaN())}, {0, float32(math.Inf(1)), 0, 0}, {1e5, 0, 0, 0}} {
		a.DraftFirst = v
		if err := a.validate(a.Revision, 4); err == nil {
			t.Fatalf("invalid first centroid accepted: %v", v)
		}
	}
	a.DraftFirst = []float32{1, 0, 0, 0}
	a.Draft = nil
	if err := a.validate(a.Revision, 4); err == nil {
		t.Fatal("first centroid accepted without tail")
	}
}

func TestRecurrentMoESemanticAnswerStopsAndOffsets(t *testing.T) {
	r, g, tok, _ := semanticAnswerFixtureFor(t)
	planner := r.draftPlanner()
	vocab := int(tok.maxVocabID) + 1
	query := func(int, int) []float32 { return []float32{1, 0} }
	p, err := planner.planSemanticAnswer(g, vocab, -1, nil, 128, query)
	if err != nil || len(p.openers) != 2 {
		t.Fatalf("plan=%v err=%v", p, err)
	}
	for _, stop := range []int32{p.ids[0], p.ids[p.openers[0]+1], p.ids[len(p.ids)-1]} {
		v, err := planner.planSemanticAnswer(g, vocab, -1, []int32{stop}, 128, query)
		if err != nil || len(v.ids) > 0 {
			t.Fatalf("ignored stop %d plan=%v err=%v", stop, v, err)
		}
	}
	for _, o := range [][]int{nil, {1}, {-1, 2}, {1, 1}, {4, 3}, {1, len(p.ids) - 1}, {1, len(p.ids)}} {
		if _, ok := semanticAnswerInputs(recurrentMoESemanticTail{ids: p.ids, openers: o}); ok {
			t.Fatalf("accepted bad offsets %v", o)
		}
	}
}
