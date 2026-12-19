package eosruntime

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
)

type draftTestFixture struct {
	tok       *HFBPETokenizer
	r         recurrentMoESemanticReadout
	g         *recurrentMoEGrammar
	root      *recurrentMoECopyNode
	x, y      int32
	vocab     int
	generated []int32
	prefix    string
}

func draftTestCopyRoot(x, y int32) *recurrentMoECopyNode {
	leaf := &recurrentMoECopyNode{extend: 50, terminal: 50, children: map[int32]*recurrentMoECopyNode{}}
	afterX := &recurrentMoECopyNode{extend: 51, children: map[int32]*recurrentMoECopyNode{x: leaf, y: {extend: 1}}}
	return &recurrentMoECopyNode{children: map[int32]*recurrentMoECopyNode{x: afterX, y: {extend: 1}}}
}

func draftTestFixtureFor(t *testing.T) draftTestFixture {
	t.Helper()
	tok := semanticTestTokenizer(t)
	x, _ := tok.TokenID("x")
	y, _ := tok.TokenID("y")
	mem := newSemanticMemory("Alice Johnson", "")
	groups, _ := mem.groupSpans([]string{"xx"}, false)
	keyIDs := map[string]int{}
	var w [][]float32
	for _, grp := range groups {
		for _, k := range grp.Features {
			if _, dup := keyIDs[k]; !dup {
				keyIDs[k] = len(w)
				w = append(w, []float32{1, 0})
			}
		}
	}
	if len(w) == 0 {
		t.Fatal("no adapter features for future field")
	}
	adapter := &recurrentMoEEvidenceAdapter{Hidden: 2, W: w, keyIDs: keyIDs, Draft: [][]float32{{1, 0}}}
	root := draftTestCopyRoot(x, y)
	g, err := newRecurrentMoEGrammar(`\{"a":"[a-z]*","b":"[A-Z][a-z]+ [A-Z][a-z]*"\}`)
	if err != nil {
		t.Fatal(err)
	}
	prefix := `{"a":"x`
	if ok, _ := g.advance(prefix, true); !ok {
		t.Fatal("bad test prefix")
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
	return draftTestFixture{tok: tok, r: r, g: g, root: root, x: x, y: y, vocab: int(tok.maxVocabID) + 1, generated: []int32{x}, prefix: prefix}
}

func draftTestQuery(row []float32) func(field, offset int) []float32 {
	return func(field, offset int) []float32 {
		if field != 0 {
			return nil
		}
		return row
	}
}

type draftNodeSnap struct{ extend, terminal float64 }

func draftSnapshot(root *recurrentMoECopyNode) []draftNodeSnap {
	var out []draftNodeSnap
	var walk func(*recurrentMoECopyNode)
	walk = func(n *recurrentMoECopyNode) {
		if n == nil {
			return
		}
		out = append(out, draftNodeSnap{n.extend, n.terminal})
		ids := make([]int, 0, len(n.children))
		for id := range n.children {
			ids = append(ids, int(id))
		}
		slices.Sort(ids)
		for _, id := range ids {
			walk(n.children[int32(id)])
		}
	}
	walk(root)
	return out
}

func TestRecurrentMoESemanticDraftPlan(t *testing.T) {
	f := draftTestFixtureFor(t)
	planner := f.r.draftPlanner()
	beforeCur := slices.Clone(f.g.cur)
	beforePending := len(f.g.pending)
	beforeNodes := draftSnapshot(f.root)
	draft, err := planner.planSemanticTail(f.prefix, f.generated, f.g, f.vocab, -1, nil, 128, draftTestQuery([]float32{1, 0}))
	if err != nil {
		t.Fatal(err)
	}
	if len(draft.ids) == 0 || len(draft.ids) > 128 || len(draft.openers) != 1 {
		t.Fatalf("draft = %+v", draft)
	}
	if txt := f.prefix + f.tok.DecodeWithOptions(draft.ids, true); txt != `{"a":"xx","b":"Alice Johnson"}` {
		t.Fatalf("draft text = %q", txt)
	}
	inputs, ok := semanticDraftInputs(f.generated, draft)
	opener := draft.openers[0]
	if !ok || inputs[0] != f.x || len(inputs) != opener+1 || inputs[opener] != draft.ids[opener-1] {
		t.Fatalf("inputs %v opener %d ok %v", inputs, opener, ok)
	}
	if txt := f.tok.DecodeWithOptions(inputs[1:], true); !strings.HasSuffix(txt, `":"`) {
		t.Fatalf("opener cursor text = %q", txt)
	}
	if !slices.Equal(f.g.cur, beforeCur) || f.g.complete || len(f.g.pending) != beforePending {
		t.Fatal("original grammar mutated")
	}
	if f.r.root != f.root || f.r.tree != f.root || !slices.Equal(draftSnapshot(f.root), beforeNodes) {
		t.Fatal("shared tree mutated")
	}
	tree := planner.work.tree
	for _, query := range [][]float32{{1, 0}, {-1, 0}, {1, 0}} {
		replay, err := planner.planSemanticTail(f.prefix, f.generated, f.g, f.vocab, -1, nil, 128, draftTestQuery(query))
		if tree == nil || tree == f.root || tree != planner.work.tree || planner.work.root != f.root {
			t.Fatal("tail replay must reuse the private trie and restore the live cursor")
		}
		if err != nil || slices.Equal(replay.ids, draft.ids) != (query[0] > 0) || slices.Equal(replay.openers, draft.openers) != (query[0] > 0) {
			t.Fatalf("row %v replay = %+v err=%v", query, replay, err)
		}
	}
}

func TestRecurrentMoESemanticDraftGuards(t *testing.T) {
	f := draftTestFixtureFor(t)
	planner := f.r.draftPlanner()
	if tail, err := planner.planSemanticTail(f.prefix, f.generated, f.g, f.vocab, -1, nil, 128, draftTestQuery([]float32{0, 1})); err != nil || len(tail.ids) != 0 {
		t.Fatalf("no confidence = %+v %v", tail, err)
	}
	if tail, err := planner.planSemanticTail(f.prefix, f.generated, f.g, f.vocab, -1, nil, 128, func(int, int) []float32 { return nil }); err != nil || len(tail.ids) != 0 {
		t.Fatalf("nil query = %+v %v", tail, err)
	}
	if tail, err := planner.planSemanticTail(f.prefix, f.generated, f.g, f.vocab, -1, []int32{f.x}, 128, draftTestQuery([]float32{1, 0})); err != nil || len(tail.ids) != 0 {
		t.Fatalf("stop = %+v %v", tail, err)
	}
	if tail, err := planner.planSemanticTail(f.prefix, f.generated, f.g, f.vocab, f.x, nil, 128, draftTestQuery([]float32{1, 0})); err != nil || len(tail.ids) != 0 {
		t.Fatalf("end = %+v %v", tail, err)
	}
	for _, limit := range []int{0, 1} {
		if tail, err := planner.planSemanticTail(f.prefix, f.generated, f.g, f.vocab, -1, nil, limit, draftTestQuery([]float32{1, 0})); err != nil || len(tail.ids) != 0 {
			t.Fatalf("limit %d = %+v %v", limit, tail, err)
		}
	}
	if tail, err := planner.planSemanticTail(f.prefix, f.generated, f.g, f.vocab, -1, nil, 999, draftTestQuery([]float32{1, 0})); err != nil || len(tail.ids) == 0 || len(tail.ids) > 128 {
		t.Fatalf("capped = %+v %v", tail, err)
	}
	if tail, err := planner.planSemanticTail(f.prefix, f.generated, nil, f.vocab, -1, nil, 128, draftTestQuery([]float32{1, 0})); err != nil || len(tail.ids) != 0 {
		t.Fatalf("nil grammar = %+v %v", tail, err)
	}
	if tail, err := planner.planSemanticTail(f.prefix, f.generated, &recurrentMoEGrammar{}, f.vocab, -1, nil, 128, draftTestQuery([]float32{1, 0})); err != nil || len(tail.ids) != 0 {
		t.Fatalf("invalid grammar = %+v %v", tail, err)
	}
}

type semanticTailFakeDelta struct {
	restoreErr         error
	calls, prefix      int
	restored, released bool
}

func (d *semanticTailFakeDelta) Close() error { return nil }

func (d *semanticTailFakeDelta) ForwardDeltaNetToken(layer int, dst, input []float32) error {
	return nil
}

func (d *semanticTailFakeDelta) CheckpointResidentTurn(prefix int) (func() error, func(), error) {
	d.calls++
	d.prefix = prefix
	return func() error { d.restored = true; return d.restoreErr }, func() { d.released = true }, nil
}

type semanticTailFakeStack struct {
	sign  float32
	err   error
	calls int
}

func (s *semanticTailFakeStack) ForwardResidentContinuation(lastStreams, input, rotary []float32, embeddings [][]float32) error {
	return errors.New("unexpected ordinary continuation")
}

func (s *semanticTailFakeStack) ForwardResidentContinuationRows(all, input, rotary []float32, embeddings [][]float32) error {
	s.calls++
	if s.err != nil {
		return s.err
	}
	clear(all)
	for row := range len(all) / 2 {
		v := -s.sign
		if row == len(all)/2-1 {
			v = s.sign
		}
		all[2*row] = v
	}
	return nil
}

func TestRecurrentMoESemanticTailVerify(t *testing.T) {
	errRestore := errors.New("restore rejected")
	errBackend := errors.New("backend failure")
	for _, tc := range []struct {
		name       string
		sign       float32
		cancel     bool
		restoreErr error
		backendErr error
		wantErr    error
		want       string
		restore    bool
	}{
		{"accept", 1, false, nil, nil, nil, `{"a":"xx","b":"Alice Johnson"}`, false},
		{"disagreement restores", -1, false, nil, nil, nil, "", true},
		{"restore failure", -1, false, errRestore, nil, errRestore, "", true},
		{"backend failure", 1, false, nil, errBackend, errBackend, "", false},
		{"canceled", 1, true, nil, nil, context.Canceled, "", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := draftTestFixtureFor(t)
			beforeCur := slices.Clone(f.g.cur)
			beforePending := len(f.g.pending)
			model := &RecurrentMoETextModel{prefillBlockSize: 128}
			model.cfg.HiddenSize = 2
			model.cfg.ResidualStreams = 1
			model.cfg.MaxPositions = 256
			model.cfg.VocabSize = f.vocab
			model.mixer = recurrentMoEResidual{streams: 1, eps: 1e-5, norm: []float32{1, 1}, mixDown: &LinearWeight{}, mixUp: &LinearWeight{}}
			model.read = func(name string, index *int64) (SafeTensorData, error) {
				if name != "model.language_model.embed_tokens.weight" || index == nil {
					t.Fatalf("unexpected tensor %q", name)
				}
				return SafeTensorData{DType: "F32", Shape: []int64{2}, Bytes: make([]byte, 8)}, nil
			}
			delta := &semanticTailFakeDelta{restoreErr: tc.restoreErr}
			stack := &semanticTailFakeStack{sign: tc.sign, err: tc.backendErr}
			device := &recurrentMoEDeviceDecode{delta: delta}
			state := &RecurrentMoETextState{model: model, position: 2}
			ctx := t.Context()
			if tc.cancel {
				c, cancel := context.WithCancel(ctx)
				cancel()
				ctx = c
			}
			ids, err := model.verifySemanticTail(ctx, &f.r, f.g, f.prefix, f.generated, 128, f.vocab, -1, nil, state, device, stack, &recurrentMoESharedPrefix{root: recurrentMoEResidentSnapshot{device: device}})
			if tc.wantErr == nil {
				if err != nil {
					t.Fatalf("err = %v", err)
				}
			} else if !errors.Is(err, tc.wantErr) {
				t.Fatalf("err = %v, want %v", err, tc.wantErr)
			}
			if tc.want != "" {
				if txt := f.prefix + f.tok.DecodeWithOptions(ids, true); txt != tc.want {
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
			if delta.restored != tc.restore {
				t.Fatalf("restored = %v, want %v", delta.restored, tc.restore)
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
			if !slices.Equal(f.g.cur, beforeCur) || f.g.complete || len(f.g.pending) != beforePending {
				t.Fatal("live grammar mutated")
			}
		})
	}
}

func validSemanticAdapter(hidden int) *recurrentMoEEvidenceAdapter {
	makeRow := func(v float32) []float32 {
		row := make([]float32, hidden)
		for i := range row {
			row[i] = v
		}
		return row
	}
	return &recurrentMoEEvidenceAdapter{
		Version:  2,
		Revision: "semantic-rev",
		Hidden:   hidden,
		Keys:     []string{"alpha", "beta"},
		W:        [][]float32{makeRow(0.1), makeRow(-0.1)},
		Draft:    [][]float32{makeRow(0.25)},
	}
}

func TestRecurrentMoESemanticDraftAdapterCompatibility(t *testing.T) {
	const hidden = 4
	const revision = "semantic-rev"
	a := validSemanticAdapter(hidden)
	if err := a.validate(revision, hidden); err != nil {
		t.Fatal(err)
	}
	a.Draft = nil
	if err := a.validate(revision, hidden); err != nil {
		t.Fatal(err)
	}
	for _, draft := range [][][]float32{
		{}, {{}}, {{1, 2, 3}}, {{float32(math.NaN()), 1, 1, 1}},
		{{1, float32(math.Inf(-1)), 1, 1}}, {{1, 1, 1, 10001}}, make([][]float32, 9),
	} {
		a.Draft = draft
		if err := a.validate(revision, hidden); err == nil {
			t.Fatalf("invalid draft accepted: %v", draft)
		}
	}
	a = validSemanticAdapter(hidden)
	a.Version = 1
	a.A = make([][]float32, 4)
	for i := range a.A {
		a.A[i] = make([]float32, hidden)
	}
	a.B = make([][]float32, 10)
	for i := range a.B {
		a.B[i] = make([]float32, len(a.A))
	}
	if err := a.validate(revision, hidden); err == nil {
		t.Fatal("numeric adapter accepted semantic draft")
	}
}

func TestRecurrentMoESemanticDraftAcceptAndLateStopRejectPreserveSharedInputs(t *testing.T) {
	f := draftTestFixtureFor(t)
	planner := f.r.draftPlanner()
	generated := make([]int32, 1, 144)
	generated[0] = f.x
	for i := 1; i < cap(generated); i++ {
		generated[:cap(generated)][i] = -1000 - int32(i)
	}
	backing := slices.Clone(generated[:cap(generated)])
	nodes := draftSnapshot(f.root)
	cur := slices.Clone(f.g.cur)
	pending := len(f.g.pending)
	unchanged := func(name string) {
		t.Helper()
		if f.r.root != f.root || !slices.Equal(draftSnapshot(f.root), nodes) ||
			!slices.Equal(f.g.cur, cur) || f.g.complete || len(f.g.pending) != pending ||
			!slices.Equal(generated[:cap(generated)], backing) {
			t.Fatalf("%s mutated shared inputs", name)
		}
	}

	accept, err := planner.planSemanticTail(f.prefix, generated, f.g, f.vocab, -1, nil, 128, draftTestQuery([]float32{1, 0}))
	if err != nil {
		t.Fatal(err)
	}
	if len(accept.ids) == 0 || len(accept.openers) != 1 ||
		f.prefix+f.tok.DecodeWithOptions(accept.ids, true) != `{"a":"xx","b":"Alice Johnson"}` {
		t.Fatalf("accept draft incomplete: %+v", accept)
	}
	unchanged("accept")

	stopAt := -1
	for i := len(accept.ids) - 2; i > accept.openers[0]; i-- {
		if slices.Index(accept.ids, accept.ids[i]) == i {
			stopAt = i
			break
		}
	}
	if stopAt < 0 {
		t.Fatalf("no unique late token in accept ids %v", accept.ids)
	}
	reject, err := planner.planSemanticTail(f.prefix, generated, f.g, f.vocab, -1, []int32{accept.ids[stopAt]}, 128, draftTestQuery([]float32{1, 0}))
	if err != nil {
		t.Fatal(err)
	}
	if len(reject.ids) != 0 || len(reject.openers) != 0 {
		t.Fatalf("late-stop draft = %+v", reject)
	}
	unchanged("reject")
}
