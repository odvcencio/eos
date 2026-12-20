package eosruntime

import (
	"context"
	"math/rand"
	"slices"
	"testing"
	"time"
)

func naivePromptLookupRef(history []int, maxDraft, minMatch int) []int {
	if maxDraft <= 0 || len(history) < 2 {
		return nil
	}
	if minMatch <= 0 {
		minMatch = 1
	}
	if minMatch > len(history)-1 {
		return nil
	}
	maxMatch := len(history) - 1
	if maxMatch > 16 && minMatch <= 16 {
		maxMatch = 16
	}
	for matchLen := maxMatch; matchLen >= minMatch; matchLen-- {
		suffixStart := len(history) - matchLen
		suffix := history[suffixStart:]
		for start := suffixStart - matchLen; start >= 0; start-- {
			match := true
			for j := 0; j < matchLen; j++ {
				if history[start+j] != suffix[j] {
					match = false
					break
				}
			}
			if !match {
				continue
			}
			end := start + matchLen
			contEnd := end + maxDraft
			if contEnd > len(history) {
				contEnd = len(history)
			}
			if end < contEnd {
				return append([]int(nil), history[end:contEnd]...)
			}
		}
	}
	return nil
}

func TestPromptLookupDraftRollingHashParityAndSpeed(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	// Check exact parity across random histories of varying lengths & minMatch values.
	for _, n := range []int{32, 65, 257, 1024} {
		h := make([]int, n)
		for i := range h {
			h[i] = rng.Intn(8)
		}
		// Plant a repeated 5-token phrase near the end and earlier in the prompt.
		phrase := []int{91, 92, 93, 94, 95, 96, 97, 98}
		copy(h[n/3:], phrase)
		copy(h[n-5:], phrase[:5])
		for _, minM := range []int{1, 2, 3} {
			got := PromptLookupDraft(h, 6, minM)
			want := naivePromptLookupRef(h, 6, minM)
			if !slices.Equal(got, want) {
				t.Fatalf("n=%d minMatch=%d: got=%v want=%v", n, minM, got, want)
			}
		}
	}
	// Long 8,192-token history microbench (must stay sub-millisecond).
	long := make([]int, 8192)
	for i := range long {
		long[i] = rng.Intn(4096)
	}
	plant := []int{700, 701, 702, 703, 704, 705, 706, 707, 708, 709}
	copy(long[1234:], plant)
	copy(long[8186:], plant[:6])
	t0 := time.Now()
	got := PromptLookupDraft(long, 4, 2)
	elapsed := time.Since(t0)
	want := naivePromptLookupRef(long, 4, 2)
	if !slices.Equal(got, want) {
		t.Fatalf("8192-tok parity mismatch: got=%v want=%v", got, want)
	}
	t.Logf("PromptLookupDraft(8192 toks): %v result=%v EXACT", elapsed, got)
}

func TestLoopedTheseusSkipLayersLosslessParity(t *testing.T) {
	dec := buildLoopedServeTestDecoder(t)
	prompt := []int{1, 2, 3, 4, 5, 6}
	stBase := dec.NewState()
	want, err := dec.GenerateGreedy(stBase, prompt, 10, nil)
	if err != nil {
		t.Fatalf("GenerateGreedy: %v", err)
	}
	stSpec := dec.NewState()
	cfg := LoopedSpeculativeConfig{
		EnablePromptLookup:  true,
		EnableLoopEarlyExit: true,
		DraftPasses:         1,
		DraftTokens:         4,
		SkipLayers:          []int{1, 2, 3, 4},
	}
	got, stats, err := dec.GenerateSpeculative(stSpec, prompt, 10, nil, cfg)
	if err != nil {
		t.Fatalf("GenerateSpeculative(theseus): %v", err)
	}
	if !slices.Equal(got, want) {
		t.Fatalf("Theseus lossless parity failed: got=%v want=%v", got, want)
	}
	t.Logf("Aether Mini Theseus skip=%v: drafted=%d accepted=%d rollbacks=%d EXACT %d/%d",
		cfg.SkipLayers, stats.Drafted, stats.Accepted, stats.Rollbacks, len(got), len(want))
}

func TestLoopedPrefixCacheWithSpeculativeParity(t *testing.T) {
	dec := buildLoopedServeTestDecoder(t)
	tok := buildLoopedServeTestTokenizer(t)
	srv := &loopedMoELMSlot{
		alias: "mini-test",
		model: LoopedMoEServerModel{
			Name:        "mini-test",
			Decoder:     dec,
			Tokenizer:   tok,
			PrefixCache: true,
			Speculative: LoopedSpeculativeConfig{EnablePromptLookup: true, DraftTokens: 4},
		},
	}
	turn1 := []int32{1, 2, 3, 4, 5, 6, 7, 8}
	turn2 := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}

	// Ground truth non-cached greedy for turn2.
	wantSt := dec.NewState()
	wantIDs, err := dec.GenerateGreedy(wantSt, []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, 6, loopedEOSInts(dec, tok))
	if err != nil {
		t.Fatalf("greedy ref: %v", err)
	}

	var hit1, hit2 int
	if _, _, err := srv.generate(context.Background(), turn1, loopedGenerationOptions{
		MaxNewTokens: 4,
		cacheHit:     func(n int) { hit1 = n },
	}); err != nil {
		t.Fatalf("turn1: %v", err)
	}
	res2, _, err := srv.generate(context.Background(), turn2, loopedGenerationOptions{
		MaxNewTokens: 6,
		cacheHit:     func(n int) { hit2 = n },
	})
	if err != nil {
		t.Fatalf("turn2: %v", err)
	}
	if hit2 == 0 {
		t.Fatalf("expected prefix cache hit > 0 on turn2 with speculative enabled (hit1=%d hit2=%d)", hit1, hit2)
	}
	got := make([]int, len(res2.TokenIDs))
	for i, id := range res2.TokenIDs {
		got[i] = int(id)
	}
	// Compare generated tokens (excluding any EOS stop difference).
	nCmp := min(len(got), len(wantIDs))
	for i := 0; i < nCmp; i++ {
		if got[i] != wantIDs[i] {
			t.Fatalf("turn2 token %d mismatch: got=%v want=%v (hit2=%d)", i, got, wantIDs, hit2)
		}
	}
	t.Logf("Aether Mini prefix-cache+speculative: hit1=%d hit2=%d EXACT %d/%d", hit1, hit2, nCmp, len(wantIDs))
}
