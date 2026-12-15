package eosruntime

import (
	"context"
	"m31labs.dev/eos/runtime/backend"
	"slices"
	"testing"
)

func q4Advance(t *testing.T, g *recurrentMoEGrammar, piece string, commit, wantValid, wantComplete bool) {
	t.Helper()
	valid, complete := g.advance(piece, commit)
	if valid != wantValid || complete != wantComplete {
		t.Fatalf("advance(%q, commit=%v) = (%v, %v), want (%v, %v)",
			piece, commit, valid, complete, wantValid, wantComplete)
	}
}

func q4New(t *testing.T, pattern string) *recurrentMoEGrammar {
	t.Helper()
	g, err := newRecurrentMoEGrammar(pattern)
	if err != nil {
		t.Fatalf("newRecurrentMoEGrammar(%q): %v", pattern, err)
	}
	return g
}

func TestRecurrentMoEGrammarForkIndependentBranches(t *testing.T) {
	g := q4New(t, "a+b")
	q4Advance(t, g, "a", true, true, false)

	extra := g.fork()
	q4Advance(t, extra, "a", true, true, false) // "aa..."
	q4Advance(t, extra, "b", true, true, true)  // commit on fork only

	if g.complete {
		t.Fatalf("fork completing changed original complete flag")
	}
	q4Advance(t, g, "b", true, true, true) // original was still at "a"
}

func TestRecurrentMoEGrammarForkIllegalSuffix(t *testing.T) {
	g := q4New(t, "abc")
	q4Advance(t, g, "ab", true, true, false)
	curBefore := slices.Clone(g.cur)

	spec := g.fork()
	// Illegal suffix proposed speculatively: must be rejected...
	q4Advance(t, spec, "x", false, false, false)
	// ...and must not commit, even when the caller tries commit=true.
	q4Advance(t, spec, "x", true, false, false)
	// A legal piece checked without commit must not move the fork either.
	q4Advance(t, spec, "c", false, true, true)
	if !slices.Equal(spec.cur, curBefore) || spec.complete {
		t.Fatalf("non-committing advance mutated fork: cur %v vs %v, complete=%v",
			spec.cur, curBefore, spec.complete)
	}
	q4Advance(t, spec, "c", true, true, true)

	// The fork's illegal suffix never touched the committed grammar.
	if !slices.Equal(g.cur, curBefore) {
		t.Fatalf("speculative fork changed original cur: %v vs %v", g.cur, curBefore)
	}
	q4Advance(t, g, "c", true, true, true)
}

func TestRecurrentMoEGrammarForkPostAcceptToken(t *testing.T) {
	g := q4New(t, "ab")
	q4Advance(t, g, "ab", true, true, true)

	spec := g.fork()
	q4Advance(t, spec, "c", false, false, false)
	q4Advance(t, spec, "c", true, false, false)

	if !g.complete {
		t.Fatalf("post-accept fork rejection cleared original complete flag")
	}
	// Original remains in its accepting state.
	q4Advance(t, g, "", true, true, true)
}

func TestRecurrentMoEGrammarForkPartialUTF8(t *testing.T) {
	// "é" = 0xC3 0xA9. Each byte arrives as a separate speculative piece.
	g := q4New(t, ".")
	q4Advance(t, g, string([]byte{0xC3}), true, true, false)
	if !slices.Equal(g.pending, []byte{0xC3}) {
		t.Fatalf("pending = %v, want [0xc3]", g.pending)
	}

	spec := g.fork()
	if !slices.Equal(spec.pending, []byte{0xC3}) {
		t.Fatalf("fork pending = %v, want [0xc3]", spec.pending)
	}
	// Speculatively completing the rune must not commit the original.
	q4Advance(t, spec, string([]byte{0xA9}), false, true, true)
	if !slices.Equal(g.pending, []byte{0xC3}) || g.complete {
		t.Fatalf("non-committing completion mutated original: pending=%v complete=%v",
			g.pending, g.complete)
	}
	q4Advance(t, spec, string([]byte{0xA9}), true, true, true)
	if len(spec.pending) != 0 {
		t.Fatalf("fork pending after completion = %v, want empty", spec.pending)
	}
	// Original still holds only the first byte and can complete itself.
	if !slices.Equal(g.pending, []byte{0xC3}) {
		t.Fatalf("original pending = %v after fork commit, want [0xc3]", g.pending)
	}
	q4Advance(t, g, string([]byte{0xA9}), true, true, true)
}

// Inject a valid proposal followed by a bonus that may be masked. Verify
// advances both the fake device and the runtime's logical position.
type grammarDraftBackend struct {
	*checkpointFakeBackend
	invalid            bool
	verified, restored int
}

type grammarDraftSession struct {
	*checkpointFakeSession
	b *grammarDraftBackend
}

func (b *grammarDraftBackend) StartZeroDeltaNetDecode(bounds []int) (backend.DeltaNetDecodeSession, error) {
	s, err := b.checkpointFakeBackend.StartZeroDeltaNetDecode(bounds)
	if err != nil {
		return nil, err
	}
	return &grammarDraftSession{s.(*checkpointFakeSession), b}, nil
}
func (b *grammarDraftBackend) StartDeltaNetDecode(bounds []backend.DeltaNetBoundary) (backend.DeltaNetDecodeSession, error) {
	s, err := b.checkpointFakeBackend.StartDeltaNetDecode(bounds)
	if err != nil {
		return nil, err
	}
	return &grammarDraftSession{s.(*checkpointFakeSession), b}, nil
}
func (s *grammarDraftSession) CheckpointResidentPrompt() (func() error, error) {
	restore, err := s.checkpointFakeSession.CheckpointResidentPrompt()
	return func() error { s.b.restored++; return restore() }, err
}
func (s *grammarDraftSession) VerifyResidentDraft(input, _ []float32, _ [][]float32, draft []int32) ([]int32, error) {
	if len(draft) == 0 || draft[0] != 3 || s.b.verified != 0 {
		return nil, nil
	}
	s.b.verified++
	for _, v := range input[:2] {
		if err := s.ForwardRoutedDecodeToken([]float32{v}, nil, nil); err != nil {
			return nil, err
		}
	}
	if s.b.invalid {
		return []int32{3, 4}, nil
	}
	return []int32{3, 0}, nil
}

func TestRecurrentMoEGrammarMaskedDraftRollback(t *testing.T) {
	run := func(draft, invalid bool) GenerateResult {
		fb := &fakeRecurrentMoEBatchBackend{maxBatch: 1}
		model, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
		b := &grammarDraftBackend{checkpointFakeBackend: &checkpointFakeBackend{fb}, invalid: invalid}
		model.denseDecode = b
		model.prefillBlockSize = 4
		if draft {
			model.draftRead = model.read
		}
		res, err := model.Generate(context.Background(), []int32{0, 1, 2, 3, 0},
			GenerateOptions{Tokenizer: tok, MaxNewTokens: 8, recurrentMoEGrammar: q4New(t, "abcda")}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if (b.verified == 1) != draft || (b.restored == 1) != invalid || fb.lastPos != 9 {
			t.Fatalf("draft=%v invalid=%v verified=%d restore=%d position=%d", draft, invalid, b.verified, b.restored, fb.lastPos)
		}
		return res
	}
	reference := run(false, false)
	for _, invalid := range []bool{false, true} {
		got := run(true, invalid)
		if got.GeneratedText != "abcda" || !slices.Equal(got.GeneratedTokens, reference.GeneratedTokens) || got.StopReason != "eos" {
			t.Fatalf("masked=%v: result %+v, reference %+v", invalid, got, reference)
		}
	}
}
