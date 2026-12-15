package eosruntime

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"slices"
	"testing"
)

func forcedRunGrammar(t *testing.T, pattern, prefix string) *recurrentMoEGrammar {
	t.Helper()
	g, err := newRecurrentMoEGrammar(pattern)
	if err != nil {
		t.Fatal(err)
	}
	if prefix != "" {
		if ok, _ := g.advance(prefix, true); !ok {
			t.Fatalf("test prefix %q rejected", prefix)
		}
	}
	return g
}

func forcedRunCopyChain(x, y int32, depth int) *recurrentMoECopyNode {
	if depth == 0 {
		return &recurrentMoECopyNode{children: map[int32]*recurrentMoECopyNode{}}
	}
	return &recurrentMoECopyNode{children: map[int32]*recurrentMoECopyNode{
		x: {extend: 4, children: forcedRunCopyChain(x, y, depth-1).children},
		y: {extend: 1},
	}}
}

func TestRecurrentMoESemanticForcedRun(t *testing.T) {
	tok := semanticTestTokenizer(t)
	x, _ := tok.TokenID("x")
	y, _ := tok.TokenID("y")
	vocab := int(tok.maxVocabID) + 1
	const pattern = `\{"a":"[a-z]*","b":"[a-z]*"\}`
	const prefix = `{"a":"x`
	g := forcedRunGrammar(t, pattern, prefix)
	root := forcedRunCopyChain(x, y, 4)
	r := recurrentMoESemanticReadout{memory: newSemanticMemory("TK-111", ""), tokenizer: tok, null: .25, root: root}
	before := slices.Clone(g.cur)
	seq := []int32{x, y, y, y}
	plan := r.forcedRun(prefix, seq[:1], g, vocab, -1, nil, 2)
	if !slices.Equal(plan.ids, []int32{x, x}) || plan.root != root || !slices.Equal(seq, []int32{x, y, y, y}) {
		t.Fatal("invalid or destructive lookahead", plan.ids, seq)
	}
	if plan := r.forcedRun(prefix, seq[:1], g, vocab, -1, []int32{x}, 3); len(plan.ids) > 0 {
		t.Fatal("forced stop token")
	}
	if plan := r.forcedRun(prefix, seq[:1], g, vocab, x, nil, 3); len(plan.ids) > 0 {
		t.Fatal("forced EOS")
	}
	root.children[y].extend = 4
	if plan := r.forcedRun(prefix, nil, g, vocab, -1, nil, 3); len(plan.ids) > 0 {
		t.Fatal("forced tie")
	}
	if !slices.Equal(g.cur, before) || g.complete || len(g.pending) > 0 || r.root != root {
		t.Fatal("mutated input")
	}
	// After the opening delimiter a fresh hidden query is mandatory. Do not
	// accidentally continue the previous value's copy tree.
	g = forcedRunGrammar(t, pattern, "")
	plan = r.forcedRun("", nil, g, vocab, -1, nil, 24)
	if txt := tok.DecodeWithOptions(plan.ids, true); txt != `{"a":"` || plan.root != nil || r.root != root {
		t.Fatalf("opening %q", txt)
	}
	for _, id := range plan.ids {
		if ok, _ := g.advance(tok.DecodeWithOptions([]int32{id}, true), true); !ok {
			t.Fatal("plan can't be committed")
		}
	}
	if plan := r.forcedRun(`{"a":"`, nil, g, vocab, -1, nil, 3); len(plan.ids) > 0 {
		t.Fatal("skipped opening query")
	}
	g = forcedRunGrammar(t, pattern, prefix)
	root.terminal = 50
	plan = r.forcedRun(prefix, nil, g, vocab, -1, nil, 24)
	if txt := tok.DecodeWithOptions(plan.ids, true); txt != `","b":"` || plan.root != nil || r.root != root {
		t.Fatalf("transition %q", txt)
	}
	g = forcedRunGrammar(t, pattern, `{"a":"x","b":"y`)
	plan = r.forcedRun(`{"a":"x","b":"y`, nil, g, vocab, -1, nil, 24)
	if txt := tok.DecodeWithOptions(plan.ids, true); txt != `"}` || g.complete {
		t.Fatalf("terminator %q", txt)
	}
}

type stubResidentContinuationStack struct {
	input []float32
	err   error
}

func (s *stubResidentContinuationStack) ForwardResidentContinuation(lastStreams, input, rotary []float32, embeddings [][]float32) error {
	s.input = slices.Clone(input)
	return s.err
}

func TestRecurrentMoESemanticContinuationState(t *testing.T) {
	model := &RecurrentMoETextModel{prefillBlockSize: 4}
	model.cfg.HiddenSize = 2
	model.cfg.VocabSize = 4
	model.cfg.MaxPositions = 16
	var rows []int64
	model.read = func(name string, index *int64) (SafeTensorData, error) {
		if name != "model.language_model.embed_tokens.weight" || index == nil {
			t.Fatal("unexpected tensor", name)
		}
		rows = append(rows, *index)
		data := make([]byte, 8)
		for i := range 2 {
			binary.LittleEndian.PutUint32(data[4*i:], math.Float32bits(float32(*index*10+int64(i))))
		}
		return SafeTensorData{DType: "F32", Shape: []int64{2}, Bytes: data}, nil
	}
	stack := &stubResidentContinuationStack{}
	state := &RecurrentMoETextState{model: model, position: 2}
	device := &recurrentMoEDeviceDecode{}
	tokens := []int32{2, 0, 2}
	run := func(ctx context.Context) error {
		return model.forwardResidentContinuation(ctx, tokens, state, device, stack, nil)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := run(ctx); !errors.Is(err, context.Canceled) || state.failed || len(rows) > 0 || state.position != 2 {
		t.Fatalf("pre-canceled: %v", err)
	}
	if err := run(t.Context()); err != nil {
		t.Fatal(err)
	}
	if state.failed || state.position != 5 || !slices.Equal(rows, []int64{2, 0}) || !slices.Equal(stack.input, []float32{20, 21, 0, 1, 20, 21}) {
		t.Fatalf("position %d, reads %v, output %v", state.position, rows, stack.input)
	}
	stack.err = errors.New("test backend failure")
	if err := run(t.Context()); !errors.Is(err, stack.err) || !state.failed || state.position != 5 {
		t.Fatalf("broken failure propagation: %v", err)
	}
	stack.err = nil
	if run(t.Context()) == nil {
		t.Fatal("failed sequence reused")
	}
}

func TestRecurrentMoESemanticPickAttended(t *testing.T) {
	tok := semanticTestTokenizer(t)
	x, _ := tok.TokenID("x")
	y, _ := tok.TokenID("y")
	invalid, _ := tok.TokenID("!")
	vocab := int(tok.maxVocabID) + 1
	projectionErr := errors.New("projection error")
	for _, tc := range []struct {
		name   string
		winner int32
		mass   float64
		stops  []int32
		fail   bool
		want   int32
		calls  int
	}{
		{"dominant", x, 100, nil, false, x, 0},
		{"tie", x, 1, nil, false, y, 1},
		{"masked", invalid, 100, nil, false, y, 1},
		{"stop", x, 100, []int32{x}, false, y, 1},
		{"error", x, 1, nil, true, 0, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := &recurrentMoECopyNode{children: map[int32]*recurrentMoECopyNode{tc.winner: {extend: tc.mass}, y: {extend: 1}}}
			r := recurrentMoESemanticReadout{tokenizer: tok, root: root, null: .25}
			g := forcedRunGrammar(t, `\{"a":"[a-z]*"\}`, `{"a":"`)
			logits := make([]float32, vocab)
			for i := range logits {
				logits[i] = float32(math.NaN())
			}
			calls := 0
			got, err := r.pickAttended(g, logits, -1, tc.stops, func() error {
				calls++
				if tc.fail {
					return projectionErr
				}
				clear(logits)
				logits[y] = 100
				return nil
			})
			if calls != tc.calls || (tc.fail && !errors.Is(err, projectionErr)) || (!tc.fail && (err != nil || got != tc.want)) {
				t.Fatalf("got %d with %d projections, err %v", got, calls, err)
			}
		})
	}
}

func TestRecurrentMoESemanticDelimiterExtremeLogit(t *testing.T) {
	logits := []float32{math.MaxFloat32, 0, math.MaxFloat32}
	preferSemanticToken(logits, 1)
	if logits[0] >= logits[1] || logits[1] != math.MaxFloat32 {
		t.Fatal("ambiguous preferred token")
	}
	logits[0] = float32(math.Inf(1))
	preferSemanticToken(logits, 1)
	if !math.IsInf(float64(logits[0]), 1) {
		t.Fatal("masked a nonfinite logit")
	}
}

func TestRecurrentMoESemanticCopyMixGiantFiniteLogits(t *testing.T) {
	newNode := func() *recurrentMoECopyNode {
		return &recurrentMoECopyNode{children: map[int32]*recurrentMoECopyNode{
			1: {extend: 1},
			2: {extend: 100},
		}}
	}
	for _, tc := range []struct {
		name   string
		logits []float32
	}{
		{"positive common offset", []float32{float32(1e20), float32(1e20), float32(1e20)}},
		{"negative common offset", []float32{float32(-1e15), float32(-1e15), float32(-1e15)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			newNode().mix(tc.logits, 0.25)
			if !(tc.logits[2] > tc.logits[1] && tc.logits[1] > tc.logits[0]) {
				t.Fatalf("copy winner lost: %v", tc.logits)
			}
		})
	}
	t.Run("extreme opposite signs", func(t *testing.T) {
		logits := []float32{-math.MaxFloat32, math.MaxFloat32, math.MaxFloat32}
		newNode().mix(logits, 0.25)
		if logits[0] != -math.MaxFloat32 || !(logits[2] > logits[1]) {
			t.Fatalf("extreme opposite signs mishandled: %v", logits)
		}
	})
	t.Run("nonfinite preserved", func(t *testing.T) {
		for _, bad := range []float32{float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN())} {
			logits := []float32{1e20, bad, 1e20}
			newNode().mix(logits, 0.25)
			if math.IsNaN(float64(bad)) {
				if !math.IsNaN(float64(logits[1])) {
					t.Fatalf("NaN logit hidden: %v", logits)
				}
			} else if logits[1] != bad {
				t.Fatalf("nonfinite logit hidden: %v", logits)
			}
		}
	})
}

func TestRecurrentMoESemanticFinalForwardSkippable(t *testing.T) {
	devA, devB := &recurrentMoEDeviceDecode{}, &recurrentMoEDeviceDecode{}
	complete := &recurrentMoEGrammar{complete: true}
	plan := recurrentMoEForcedPlan{ids: []int32{1}, grammar: complete}
	sharedB := &recurrentMoESharedPrefix{root: recurrentMoEResidentSnapshot{device: devB}}

	if recurrentMoEFinalForwardSkippable(nil, devA, plan) {
		t.Fatal("nil shared must never skip (ordinary cache may reuse final state)")
	}
	if recurrentMoEFinalForwardSkippable(sharedB, devA, plan) {
		t.Fatal("root device mismatch must not skip")
	}
	if recurrentMoEFinalForwardSkippable(&recurrentMoESharedPrefix{}, nil, plan) {
		t.Fatal("nil device must not skip even if root device is also nil")
	}
	if recurrentMoEFinalForwardSkippable(sharedB, devB, recurrentMoEForcedPlan{ids: []int32{1}, grammar: &recurrentMoEGrammar{}}) {
		t.Fatal("incomplete grammar must not skip")
	}
	if recurrentMoEFinalForwardSkippable(sharedB, devB, recurrentMoEForcedPlan{grammar: complete}) {
		t.Fatal("empty plan must not skip")
	}
	if !recurrentMoEFinalForwardSkippable(sharedB, devB, plan) {
		t.Fatal("shared-owned complete plan should skip")
	}
}

func TestRecurrentMoESemanticContinuationSkipsCompleteFinalForward(t *testing.T) {
	tok := semanticTestTokenizer(t)
	x, _ := tok.TokenID("x")
	y, _ := tok.TokenID("y")
	vocab := int(tok.maxVocabID) + 1
	const pattern = `\{"a":"[a-z]*","b":"[a-z]*"\}`
	const prefix = `{"a":"x","b":"y`
	g := forcedRunGrammar(t, pattern, prefix)
	root := forcedRunCopyChain(x, y, 4)
	root.terminal = 50 // same setup as the terminator case in TestRecurrentMoESemanticForcedRun
	r := recurrentMoESemanticReadout{memory: newSemanticMemory("TK-111", ""), tokenizer: tok, null: .25, root: root, start: 1}
	generated := []int32{y}
	before := slices.Clone(g.cur)

	expected := r.forcedRun(prefix, generated, g, vocab, -1, nil, 8)
	if !expected.grammar.complete || len(expected.ids) == 0 {
		t.Fatalf("fixture plan must complete, got %v complete=%v", expected.ids, expected.grammar.complete)
	}

	model := &RecurrentMoETextModel{prefillBlockSize: 8}
	model.cfg.HiddenSize, model.cfg.VocabSize, model.cfg.MaxPositions = 2, vocab, 64
	state := &RecurrentMoETextState{model: model, position: 11}
	device := &recurrentMoEDeviceDecode{}
	shared := &recurrentMoESharedPrefix{root: recurrentMoEResidentSnapshot{device: device}}
	stack := &stubResidentContinuationStack{}

	ids, err := model.semanticContinuation(context.Background(), &r, g, prefix, generated, 8,
		-1, nil, make([]float32, vocab), state, device, stack, shared)
	if err != nil {
		t.Fatal(err)
	}
	if stack.input != nil {
		t.Fatal("GPU continuation ran for a completed forced plan")
	}
	if !slices.Equal(ids, expected.ids) || r.root != expected.root {
		t.Fatal("ids/root differ from accepted plan", ids, expected.ids)
	}
	if state.position != 11 || state.failed {
		t.Fatal("skipped forward must not advance or fail resident state", state.position, state.failed)
	}
	if !slices.Equal(generated, []int32{y}) || g.complete || !slices.Equal(g.cur, before) {
		t.Fatal("input grammar/generated mutated by planning")
	}
	// Simulate the pending loop: host-only grammar commit reaches complete.
	for _, id := range ids {
		if ok, _ := g.advance(tok.DecodeWithOptions([]int32{id}, true), true); !ok {
			t.Fatal("queued token rejected by caller grammar")
		}
	}
	if !g.complete {
		t.Fatal("pending drain did not complete grammar")
	}
}
