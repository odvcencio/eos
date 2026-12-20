package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/museglimmer"
)

type mockBatchEngine struct {
	mu       sync.Mutex
	maxSlots int
	maxBatch int
	stepCall int
	genCall  int
	lastOpts museglimmer.GenerateOptions
	tokIDs   map[int]int
}

func (m *mockBatchEngine) Config() museglimmer.Config { return museglimmer.DefaultGlimmer15Config() }
func (m *mockBatchEngine) Stats() museglimmer.GenerateStats {
	return museglimmer.GenerateStats{DeviceName: "mock-batch", GPULayers: 52, MaxBatchSlots: m.maxSlots}
}
func (m *mockBatchEngine) Reset()                              {}
func (m *mockBatchEngine) ForwardToken(int) ([]float32, error) { return nil, nil }
func (m *mockBatchEngine) ForwardTokenGreedy(int) (int, error) { return 1, nil }
func (m *mockBatchEngine) Close() error                        { return nil }
func (m *mockBatchEngine) Generate(_ []int, opts museglimmer.GenerateOptions) ([]int, museglimmer.GenerateStats, error) {
	m.mu.Lock()
	m.genCall++
	m.lastOpts = opts
	m.mu.Unlock()
	st := m.Stats()
	if opts.Drafter != nil && opts.SpeculateLookup {
		st.SpecRounds = 2
		st.MeanCommitsPerRound = 6.5
	}
	return []int{glimmerEOT}, st, nil
}
func (m *mockBatchEngine) MaxBatchSlots() int  { return m.maxSlots }
func (m *mockBatchEngine) SlotContextCap() int { return 8192 }
func (m *mockBatchEngine) ResetSlot(slot int) {
	m.mu.Lock()
	delete(m.tokIDs, slot)
	m.mu.Unlock()
}
func (m *mockBatchEngine) PrefillSlot(slot int, promptIDs []int, overrides map[int][]float32) (int, error) {
	m.mu.Lock()
	if m.tokIDs == nil {
		m.tokIDs = map[int]int{}
	}
	m.tokIDs[slot] = 1
	m.mu.Unlock()
	time.Sleep(5 * time.Millisecond)
	return 100 + slot, nil
}
func (m *mockBatchEngine) StepBatchSlots(slots []int, tokenIDs []int) ([]int, error) {
	m.mu.Lock()
	m.stepCall++
	if len(slots) > m.maxBatch {
		m.maxBatch = len(slots)
	}
	out := make([]int, len(slots))
	for i, s := range slots {
		m.tokIDs[s]++
		if m.tokIDs[s] >= 4 {
			out[i] = glimmerEOT
		} else {
			out[i] = 100 + s
		}
	}
	m.mu.Unlock()
	time.Sleep(2 * time.Millisecond)
	return out, nil
}

func TestChatMessageMultimodalUnmarshal(t *testing.T) {
	raw := `{"role":"user","content":[{"type":"text","text":"Describe this"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}`
	var m chatMessage
	if err := json.Unmarshal([]byte(raw), &m); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if m.Content != "Describe this" || len(m.ImageURLs) != 1 {
		t.Fatalf("unexpected message: %+v", m)
	}
}

func TestServeContinuousBatchingConcurrent(t *testing.T) {
	eng := &mockBatchEngine{maxSlots: 4}
	// Minimal mock tokenizer built via test helper or empty vocab? Load real dir if present else skip.
	const modelDir = "/home/draco/work/eos/datasets/muse-glimmer-1.5-30b-nvfp4"
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(modelDir)
	if err != nil {
		t.Skipf("tokenizer unavailable: %v", err)
	}
	mux := newServeMuxWithOptions("muse-glimmer-test", eng, tok, 4, "")
	srv := httptest.NewServer(mux)
	defer srv.Close()

	var wg sync.WaitGroup
	errs := make(chan error, 4)
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			body := `{"model":"muse-glimmer-test","messages":[{"role":"user","content":"hi"}],"max_tokens":6,"stream":` +
				func() string {
					if idx%2 == 0 {
						return "true"
					}
					return "false"
				}() + `}`
			resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
			if err != nil {
				errs <- err
				return
			}
			defer resp.Body.Close()
			if resp.StatusCode != 200 {
				var b bytes.Buffer
				_, _ = b.ReadFrom(resp.Body)
				errs <- http.ErrAbortHandler
				t.Errorf("req %d status %d: %s", idx, resp.StatusCode, b.String())
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Fatalf("concurrent request failed: %v", e)
	}
	eng.mu.Lock()
	steps, maxB := eng.stepCall, eng.maxBatch
	eng.mu.Unlock()
	t.Logf("continuous batching: total_steps=%d max_concurrent_batch=%d", steps, maxB)
	if steps == 0 {
		t.Fatalf("expected StepBatchSlots to be called")
	}
	for _, stream := range []bool{true, false} {
		for limit, want := range map[int]string{1: "length", 3: "length", 4: "stop", 5: "stop"} {
			body, err := json.Marshal(map[string]any{
				"messages":   []map[string]string{{"role": "user", "content": "hi"}},
				"max_tokens": limit, "stream": stream,
			})
			if err != nil {
				t.Fatal(err)
			}
			w := httptest.NewRecorder()
			mux.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body)))
			if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"finish_reason":"`+want+`"`) {
				t.Fatalf("stream %v limit %d: got %s, want %s", stream, limit, w.Body, want)
			}
		}
	}
}

func TestFinishReason(t *testing.T) {
	for _, tc := range []struct {
		ids  []int
		want string
	}{
		{[]int{1, 2}, "length"},
		{[]int{1, glimmerEOT}, "stop"},
		{[]int{1, glimmerEOM}, "stop"},
		{[]int{1, glimmerEOS}, "stop"},
		{[]int{1}, "stop"},
		{nil, "stop"},
	} {
		if got := (batchResult{tokens: tc.ids}).finishReason(2, directStops); got != tc.want {
			t.Fatalf("%v: got %s, want %s", tc.ids, got, tc.want)
		}
	}
}

func TestSlotStatsChargeFirstTokenToPrefill(t *testing.T) {
	start := time.Unix(0, 0)
	a := activeSlotState{req: &batchRequest{promptIDs: make([]int, 12)}, gen: []int{1}, start: start, first: start.Add(500 * time.Millisecond)}
	base := museglimmer.GenerateStats{GeneratedTokens: 10, DecodeMS: 30, DecodeTokPerSec: 8}
	first := a.stats(base, a.first)
	if first.PromptTokens != 12 || first.GeneratedTokens != 1 || first.PrefillMS != 500 || first.PrefillTokPerSec != 24 || first.DecodeMS != 0 || first.DecodeTokPerSec != 0 {
		t.Fatalf("first token %+v", first)
	}
	a.gen = append(a.gen, 2, 3, 4)
	full := a.stats(base, a.first.Add(250*time.Millisecond))
	if full.GeneratedTokens != 4 || full.DecodeMS != 250 || full.DecodeTokPerSec != 12 {
		t.Fatalf("full reply %+v", full)
	}
}

func TestPinSpillFlagOrder(t *testing.T) {
	for _, args := range [][]string{
		{"generate", "--pin-spill-mib", "3000", "--speculate", "--json"},
		{"serve", "--pin-spill-mib", "3000", "--slot-prefill", "--max-batch", "2"},
	} {
		var stdout, stderr bytes.Buffer
		code := run(args, &stdout, &stderr)
		if code != 2 || !strings.Contains(stderr.String(), "usage: eos-glimmer "+args[0]) {
			t.Fatalf("flags %v: %d %s", args, code, stderr.String())
		}
	}
}

func TestServeSingleGreedyUsesDrafterAndConcurrentBatches(t *testing.T) {
	eng := &mockBatchEngine{maxSlots: 4}
	const modelDir = "/home/draco/work/eos/datasets/muse-glimmer-1.5-30b-nvfp4"
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(modelDir)
	if err != nil {
		t.Skipf("tokenizer unavailable: %v", err)
	}
	mux := newServeMuxWithDrafter("muse-glimmer-test", eng, tok, 4, "", mockDrafter{})

	// 1. Single greedy request routes through speculative Generate.
	body := `{"model":"muse-glimmer-test","messages":[{"role":"user","content":"hi"}],"max_tokens":6,"temperature":0}`
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
	if w.Code != http.StatusOK {
		t.Fatalf("single greedy status %d: %s", w.Code, w.Body.String())
	}
	if !strings.Contains(w.Body.String(), `"spec_rounds":2`) {
		t.Fatalf("expected spec_rounds in eos_stats, got %s", w.Body.String())
	}
	eng.mu.Lock()
	if eng.genCall != 1 || !eng.lastOpts.SpeculateLookup || !eng.lastOpts.ReusePrefix || eng.lastOpts.Drafter == nil || eng.stepCall != 0 {
		t.Fatalf("expected 1 speculative+reuse Generate and 0 StepBatchSlots, got gen=%d spec=%v reuse=%v drafter=%v steps=%d",
			eng.genCall, eng.lastOpts.SpeculateLookup, eng.lastOpts.ReusePrefix, eng.lastOpts.Drafter != nil, eng.stepCall)
	}
	eng.mu.Unlock()

	// 2. targetVRAMCapForDFlash reserves ~0.08 GiB for shared-staging auto on <17.5 GiB.
	if got := targetVRAMCapForDFlash(12.0, "auto", true); got < 11.9 || got > 11.93 {
		t.Fatalf("targetVRAMCapForDFlash(12, auto) = %.3f, want ~11.92", got)
	}
	if got := targetVRAMCapForDFlash(24.0, "auto", true); got < 22.2 || got > 22.25 {
		t.Fatalf("targetVRAMCapForDFlash(24, auto) = %.3f, want ~22.24", got)
	}
}

type mockReuseBatchEngine struct {
	mockBatchEngine
	lastReuse int
	lastSlot  int
	reuseCall int
	resetCall int
}

func (m *mockReuseBatchEngine) SlotSlidingCap() int { return 2048 }
func (m *mockReuseBatchEngine) ResetSlot(slot int) {
	m.mu.Lock()
	m.resetCall++
	m.mu.Unlock()
	m.mockBatchEngine.ResetSlot(slot)
}
func (m *mockReuseBatchEngine) PrefillSlotReuse(slot int, promptIDs []int, reuse int, overrides map[int][]float32) (int, error) {
	m.mu.Lock()
	m.reuseCall++
	m.lastReuse = reuse
	m.lastSlot = slot
	if m.tokIDs == nil {
		m.tokIDs = map[int]int{}
	}
	m.tokIDs[slot] = 1
	m.mu.Unlock()
	return 100 + slot, nil
}

func TestServeBatcherSlotPrefixReuseAndInvalidation(t *testing.T) {
	eng := &mockReuseBatchEngine{mockBatchEngine: mockBatchEngine{maxSlots: 2}}
	sb := newServeBatcherWithDrafter(eng, 2, mockDrafter{})
	defer sb.close()

	// Turn 1 (temperature > 0 routes through multi-slot batcher, populating slot affinity).
	r1 := sb.submit(&batchRequest{promptIDs: []int{10, 20, 30, 40}, maxTokens: 3, temperature: 0.7})
	if r1.err != nil {
		t.Fatalf("turn 1: %v", r1.err)
	}
	if r1.stats.PrefixCachedTokens != 0 {
		t.Fatalf("turn 1 expected 0 cached, got %d", r1.stats.PrefixCachedTokens)
	}

	// Turn 2 shares prompt [10,20,30,40] + 2 generated KV tokens.
	t2Prompt := append(append([]int(nil), 10, 20, 30, 40), r1.tokens[0], r1.tokens[1], 55)
	r2 := sb.submit(&batchRequest{promptIDs: t2Prompt, maxTokens: 2, temperature: 0.7})
	if r2.err != nil {
		t.Fatalf("turn 2: %v", r2.err)
	}
	if r2.stats.PrefixCachedTokens != 6 {
		t.Fatalf("turn 2 expected 6 cached tokens (4 prompt + 2 gen KV), got %d", r2.stats.PrefixCachedTokens)
	}
	eng.mu.Lock()
	if eng.reuseCall != 1 || eng.lastReuse != 6 || eng.resetCall != 0 {
		t.Fatalf("unexpected reuse state: reuseCall=%d lastReuse=%d resetCall=%d", eng.reuseCall, eng.lastReuse, eng.resetCall)
	}
	eng.mu.Unlock()

	// Single greedy DFlash-2 request clears slot prefix table so shared KV cannot go stale.
	r3 := sb.submit(&batchRequest{promptIDs: []int{10, 20, 30, 40}, maxTokens: 2, temperature: 0})
	if r3.err != nil {
		t.Fatalf("single greedy: %v", r3.err)
	}
	eng.mu.Lock()
	if !eng.lastOpts.ReusePrefix {
		t.Fatalf("expected ReusePrefix=true on single greedy DFlash-2")
	}
	eng.mu.Unlock()

	// Turn 4 after single greedy must NOT reuse cleared slot prefixes.
	r4 := sb.submit(&batchRequest{promptIDs: []int{10, 20, 30, 40, 55}, maxTokens: 2, temperature: 0.7})
	if r4.err != nil {
		t.Fatalf("turn 4: %v", r4.err)
	}
	if r4.stats.PrefixCachedTokens != 0 {
		t.Fatalf("turn 4 expected 0 cached after single-user invalidation, got %d", r4.stats.PrefixCachedTokens)
	}
}
