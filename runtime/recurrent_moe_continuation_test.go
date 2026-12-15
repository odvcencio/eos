package eosruntime

import (
	"context"
	"fmt"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

// Continuation resumes the resident cache; a divergent prompt misses and replays identically.
func TestRecurrentMoEContinuationResume(t *testing.T) {
	fb := &fakeRecurrentMoEBatchBackend{maxBatch: 1}
	model, tok := newFakeRecurrentMoEBatchTestModel(t, fb)

	openSessions := func() int {
		fb.mu.Lock()
		defer fb.mu.Unlock()
		return fb.openSessions
	}
	generate := func(prompt []int32, cache *recurrentMoEPromptCache, maxNew int) GenerateResult {
		t.Helper()
		res, err := model.generate(context.Background(), slices.Clone(prompt), GenerateOptions{
			Tokenizer:    tok,
			MaxNewTokens: maxNew,
		}, func(string) error { return nil }, cache, nil)
		if err != nil {
			t.Fatalf("generate %v: %v", prompt, err)
		}
		return res
	}

	prompt := []int32{0, 1, 2} // "abc"
	cache := &recurrentMoEPromptCache{limit: 4096, moveOnly: true}

	first := generate(prompt, cache, 4)
	if len(first.GeneratedTokens) < 2 {
		t.Fatalf("first generation = %v, want at least 2 tokens to populate cache", first.GeneratedTokens)
	}
	if cache.resumed != 0 {
		t.Fatalf("cache.resumed after first generation = %d, want 0", cache.resumed)
	}
	sessionsAfterFirst := openSessions()

	// Append one new token to the actual prompt+generated ids.
	contPrompt := append(slices.Clone(prompt), first.GeneratedTokens...)
	contPrompt = append(contPrompt, 0)

	continued := generate(contPrompt, cache, 3)
	if cache.resumed != len(contPrompt)-2 {
		t.Fatalf("cache.resumed after continuation = %d, want %d", cache.resumed, len(contPrompt)-2)
	}
	replay := generate(contPrompt, nil, 3)
	if !slices.Equal(continued.GeneratedTokens, replay.GeneratedTokens) {
		t.Fatalf("continuation tokens %v != full replay %v", continued.GeneratedTokens, replay.GeneratedTokens)
	}

	// Divergent prompt: cache miss, still identical to full replay, no extra session.
	divergent := slices.Clone(contPrompt)
	if divergent[0] == 1 {
		divergent[0] = 2
	} else {
		divergent[0] = 1
	}
	diverged := generate(divergent, cache, 3)
	if cache.resumed != 0 {
		t.Fatalf("cache.resumed after divergent miss = %d, want zero", cache.resumed)
	}
	divReplay := generate(divergent, nil, 3)
	if !slices.Equal(diverged.GeneratedTokens, divReplay.GeneratedTokens) {
		t.Fatalf("divergent tokens %v != full replay %v", diverged.GeneratedTokens, divReplay.GeneratedTokens)
	}
	if got := openSessions(); got != sessionsAfterFirst {
		t.Fatalf("openSessions at end = %d, want %d (no extra sessions)", got, sessionsAfterFirst)
	}

	cache.close()
	if openSessions() != 0 {
		t.Fatal("leaked session")
	}
}

func TestRecurrentMoEMoveResident(t *testing.T) {
	for _, tc := range []struct {
		name     string
		prompt   []int32
		capacity int
		hit      bool
	}{
		{"extension", []int32{1, 2, 3}, 16, true},
		{"overflow", []int32{1, 2, 3}, 17, false},
		{"divergence", []int32{1, 3}, 16, false},
		{"no-logits", []int32{1, 2}, 16, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sess := &fakeResidentCloneSession{}
			c := &recurrentMoEPromptCache{limit: 1024, moveOnly: true}
			dev := &recurrentMoEDeviceDecode{delta: sess}
			state := &RecurrentMoETextState{position: 2}
			if c.rememberResident(nil, []int32{1, 2}, state, nil, dev, 16, 1025, false) {
				t.Fatal("ignored budget")
			}
			if !c.rememberResident(nil, []int32{1, 2}, state, nil, dev, 16, 512, false) {
				t.Fatal("device not retained")
			}
			snap := c.takeResident(tc.prompt, tc.capacity)
			c.close()
			if (snap != nil) != tc.hit || sess.closed == tc.hit || sess.clones != 0 {
				t.Fatalf("hit %v, session %+v", snap != nil, sess)
			}
			if tc.hit {
				if snap.device != dev || snap.state != state {
					t.Fatal("snapshot was copied")
				}
				snap.close()
				if !sess.closed {
					t.Fatal("detached session leaked")
				}
			}
		})
	}
}

type checkpointFakeBackend struct{ *fakeRecurrentMoEBatchBackend }
type checkpointFakeSession struct {
	*fakeRecurrentMoEBatchSession
	savedAcc, savedPos int
	saves, restores    int
}

func (b *checkpointFakeBackend) StartZeroDeltaNetDecode(bounds []int) (backend.DeltaNetDecodeSession, error) {
	s, err := b.fakeRecurrentMoEBatchBackend.StartZeroDeltaNetDecode(bounds)
	if err != nil {
		return nil, err
	}
	return &checkpointFakeSession{fakeRecurrentMoEBatchSession: s.(*fakeRecurrentMoEBatchSession)}, nil
}
func (b *checkpointFakeBackend) StartDeltaNetDecode(bounds []backend.DeltaNetBoundary) (backend.DeltaNetDecodeSession, error) {
	s, err := b.fakeRecurrentMoEBatchBackend.StartDeltaNetDecode(bounds)
	if err != nil {
		return nil, err
	}
	return &checkpointFakeSession{fakeRecurrentMoEBatchSession: s.(*fakeRecurrentMoEBatchSession)}, nil
}
func (s *checkpointFakeSession) CheckpointResidentPrompt() (func() error, error) {
	s.saves++
	s.savedAcc, s.savedPos = s.acc, s.pos
	acc, pos := s.savedAcc, s.savedPos
	return func() error {
		s.restores++
		s.acc, s.pos = acc, pos
		s.parent.lastAcc, s.parent.lastPos = acc, pos
		return nil
	}, nil
}

func (s *checkpointFakeSession) CheckpointResidentRetry(position int) (func() error, int, error) {
	if position != s.pos {
		return nil, 0, fmt.Errorf("retry checkpoint at %d on device position %d", position, s.pos)
	}
	restore, err := s.CheckpointResidentPrompt()
	return restore, 64, err
}

func TestRecurrentMoECheckpointBoundaryResume(t *testing.T) {
	fb := &fakeRecurrentMoEBatchBackend{maxBatch: 1}
	model, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
	model.denseDecode = &checkpointFakeBackend{fb}
	model.prefillBlockSize = 4

	cache := &recurrentMoEPromptCache{limit: 4096, moveOnly: true}
	defer cache.close()
	generate := func(prompt []int32, c *recurrentMoEPromptCache, maxNew int) GenerateResult {
		res, err := model.generate(context.Background(), slices.Clone(prompt),
			GenerateOptions{Tokenizer: tok, MaxNewTokens: maxNew}, func(string) error { return nil }, c, nil)
		if err != nil {
			t.Fatalf("generate %v: %v", prompt, err)
		}
		return res
	}

	prompt7 := []int32{0, 1, 2, 3, 4, 0, 1}
	generate(prompt7, cache, 3)
	if !slices.Equal(cache.resFull.tokens, prompt7[:4]) || cache.resFull.state.position != 4 {
		t.Fatal("partial tail was cached")
	}
	prompt10 := append(slices.Clone(prompt7), 2, 3, 4)
	continued := generate(prompt10, cache, 3)
	if cache.resumed != 4 {
		t.Fatalf("cache.resumed=%d, want 4 (tail 4..7 replayed)", cache.resumed)
	}
	if !slices.Equal(cache.resFull.tokens, prompt10[:8]) || cache.resFull.state.position != 8 {
		t.Fatalf("after 10: retained=%v, want prefix[:8] checkpointed", cache.resFull.tokens)
	}
	replay := generate(prompt10, nil, 3)
	if !slices.Equal(continued.GeneratedTokens, replay.GeneratedTokens) {
		t.Fatalf("checkpointed %v != cold %v", continued.GeneratedTokens, replay.GeneratedTokens)
	}
}
